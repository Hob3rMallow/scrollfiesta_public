"""Estimate one turn offset per intact piece from native surface contacts.

The first constraints count likely layers between two nearby pieces. Weaker
radial constraints connect groups with few contacts. Exclude the same unordered
pairs from both systems and report agreement on those pairs separately.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg


def reserved(a, b, n):
    pair = np.minimum(a, b).astype("i8") * n + np.maximum(a, b)
    return ((pair * 2654435761) % 1000003) % 10 == 0


def grouped(a, b, d, w, n, digitize=True):
    # Convert per-contact estimates to equations X[a] - X[b] = d.
    t = a > b
    d = np.where(t, -d, d)
    key = np.minimum(a, b).astype("i8") * n + np.maximum(a, b)
    if digitize:
        key = key * 2048 + np.rint(d).astype("i8") + 1024
    k, i = np.unique(key, return_inverse=True)
    wt = np.bincount(i, w)
    diff = np.bincount(i, w * d) / wt
    if digitize:
        k = k // 2048
    return (k // n, k % n, diff, wt)


def contact_data(pair, n, pitch):
    i, o, e, d, c = (pair[k] for k in ("inner", "outer", "e", "d", "cell"))
    # Count a local vote at most once per pair and angular/height cell.
    key = (np.minimum(i, o).astype("i8") * n + np.maximum(i, o)) * 65536 + c
    _, ind, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[ind]
    test = reserved(i, o, n)
    number = np.where(d < 3.5, 0, np.maximum(1, np.rint(d / pitch)))
    # Downweight ambiguous transitions and non-nearest layers.
    conf = np.where(number == 0, 0.90, np.where(number == 1, 1.0, 0.42 / np.maximum(1, number - 1)))
    conf *= np.where((d >= 3) & (d < 6), 0.32, 1.0)
    conf *= np.where(d > pitch * 1.18, 0.53, 1.0)
    use = ~test
    a, b, r, weights = grouped(i[use], o[use], (number - e)[use], (w * conf)[use], n)
    equations = a, b, r, weights**0.83

    def check(X):
        result = {}
        k = X[i] - X[o] + e
        for kind, mask, target in [("adjacent", (d >= 5.5) & (d < 13), 1), ("coplanar", d < 3.5, 0)]:
            m = mask & test
            err = np.abs(k[m] - target)
            if not m.any():
                result[kind] = {"events": 0, "pairs": 0}
                continue
            result[kind] = {
                "events": int(m.sum()),
                "pairs": int(np.unique(key[m] // 65536).size),
                "exact": float(np.average(err == 0, weights=w[m])),
                "within_one": float(np.average(err <= 1, weights=w[m])),
                "median": float(np.median(err)),
            }
        return result

    return equations, check


def radial_ties(pc, obs, branch, n, spacing):
    # Weak non-local constraints between nearby rays keep separate contact
    # components in the same radial frame. Complete reserved pairs are omitted.
    phi, z, _, r, _ = obs.T
    cell = np.floor(phi * 256).astype("i8") * 256 + (z // 32).astype("i8")
    order = np.lexsort((r, cell))
    rng = np.random.default_rng(19)
    out = []
    for shift in [1, 3, 9, 24, 54]:
        if shift >= len(order):
            continue
        a = rng.integers(0, len(order) - shift, 180000)
        b = order[a + shift]
        a = order[a]
        dr = r[b] - r[a]
        use = (cell[a] == cell[b]) & (pc[a] != pc[b]) & (dr > 14) & (dr < 670) & ~reserved(pc[a], pc[b], n)
        a, b, dr = a[use], b[use], dr[use]
        target = dr / spacing - (branch[a] - branch[b])
        confidence = (1.0 + (dr / 60) ** 1.35) ** -1
        out.append((pc[a], pc[b], target, confidence))
    a, b, d, w = grouped(*(np.concatenate(v) for v in zip(*out)), n, digitize=False)
    return a, b, d, np.minimum(w**0.72, 7.0)


def solve(edges, radial, initial, prior, weight=0.06):
    n = len(initial)
    a, b, d, w = [np.concatenate((e, f)) for e, f in zip(edges, radial)]
    split = len(edges[0])
    w[split:] *= weight
    # Positive definite weighted graph Laplacian, with one very weak prior per
    # piece to fix the additive constant and locate completely isolated pieces.
    rows = np.r_[np.arange(len(a)), np.arange(len(a))]
    D = coo_matrix((np.r_[np.ones(len(a)), -np.ones(len(b))], (rows, np.r_[a, b])), shape=(len(a), n)).tocsr()
    Dt = D.T.tocsr()
    x = initial.copy()
    for scale in (50.0, 12.0, 5.0, 2.5, 1.5, 1.0, 0.8, 0.65, 0.6, 0.55, 0.50, 0.48, 0.47):
        err = D @ x - d
        robust = 1 / np.sqrt(1 + (err / scale) ** 2)
        robust[split:] = 1 / np.sqrt(1 + (err[split:] / (1.25 + np.abs(d[split:]) * 0.24)) ** 2)
        ww = w * robust
        mass = np.bincount(np.r_[a, b], np.r_[ww, ww], minlength=n)
        fix = 0.00012 + 0.003 * (mass < 0.1)
        h = Dt.multiply(ww[None, :]).tocsr() @ D + diags(fix)
        rhs = Dt @ (ww * d) + prior * fix
        inv = 1 / (mass + fix)
        M = LinearOperator((n, n), matvec=lambda v, inv=inv: v * inv)
        x, info = cg(h, rhs, x0=x, M=M, rtol=2.0e-7, maxiter=700)
        if info:
            raise RuntimeError(f"Contact graph solve failed ({info})")
    # Select the common rounding phase by agreement on the training contacts.
    a0, b0, d0, w0 = edges
    best = -np.inf
    for phase in np.arange(0, 1, 0.04):
        trial = np.floor(x + phase).astype(int)
        score = w0[(trial[a0] - trial[b0]) == d0].sum()
        if score > best:
            best, X = score, trial
    # Discrete relaxation. A one-layer error costs less than a distant mistake.
    adj = np.r_[a, b]
    nb = np.r_[b, a]
    dd = np.r_[d, -d]
    wt = np.r_[w, w]
    real = np.tile(np.arange(len(d)) < split, 2)
    order = np.argsort(adj)
    ptr = np.searchsorted(adj[order], np.arange(n + 1))
    rng = np.random.default_rng(72)
    for step in range(10):
        changes = 0
        for j in rng.permutation(n):
            m = order[ptr[j] : ptr[j + 1]]
            if not len(m):
                continue
            vals = X[nb[m]] + dd[m]
            trial = X[j] + np.array([0, -1, 1, -2, 2, -3, 3])
            err = np.abs(vals[:, None] - trial)
            cost = np.where(real[m, None], np.minimum(1.4, err**0.5) + err * 0.115, err * 0.47)
            loss = wt[m] @ cost + 0.005 * (trial - x[j]) ** 2
            nxt = trial[np.argmin(loss)]
            changes += int(nxt != X[j])
            X[j] = nxt
        if not changes:
            break
    return X, x


def mesh_contacts(zyx, normals, piece, psi, axis, direction=1, workers=1):
    """Contact events on oriented mesh samples. Coordinates and axis are native Z,Y,X.

    piece is a dense zero-based owner index per sample. psi is the unwrapped
    azimuth on that piece in turns, measured in the inward winding direction.
    The unknown integer per piece cancels when calculating its local branch.
    """
    from scipy.spatial import cKDTree

    xyz = np.asarray(zyx, dtype=float)
    norm = np.array(normals, dtype="f4", copy=True)
    k = np.asarray(piece, dtype=np.int32)
    axis = np.asarray(axis)
    if (
        not len(k)
        or xyz.shape != (len(k), 3)
        or norm.shape != xyz.shape
        or np.shape(psi) != k.shape
        or direction not in (-1, 1)
        or np.any(k < 0)
    ):
        raise ValueError("Expected one normal, piece and angle per point")
    az, ay, ax = axis.T
    z0 = az[0]
    z, y, x = xyz.T
    dy = y - np.interp(z, az, ay)
    dx = x - np.interp(z, az, ax)
    phi = np.remainder(direction * np.arctan2(dy, dx) / np.pi / 2, 1.0)
    angles = phi + np.rint(psi - phi)
    if not np.all(np.abs(angles - psi) < 0.01):
        raise ValueError("Piece azimuth and scanner frame disagree")
    norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1.0e-6)
    nr = (norm[:, 1] * dy + norm[:, 2] * dx) / np.hypot(dy, dx).clip(1)
    norm[nr < 0] *= -1
    tree = cKDTree(xyz, leafsize=24)
    if not np.any(np.abs(nr) > 0.40):
        raise ValueError("No radial surface samples")
    use = np.flatnonzero(np.abs(nr) > 0.40)
    rng = np.random.default_rng(452)
    use = rng.choice(use, min(3500000, len(use)), replace=False)
    # Each contact joins distinct pieces. Use a symmetric normal projection and
    # a bound on tangential separation to suppress spurious diagonal neighbours.
    rows = []
    for startidx in range(0, len(use), 80000):
        j = use[startidx : startidx + 80000]
        dist, idx = tree.query(xyz[j], k=26, workers=workers, distance_upper_bound=48.0)
        idx[idx == len(xyz)] = 0
        valid = (dist < 48) & (k[idx] != k[j, None]) & (np.abs(nr[idx]) > 0.33)
        i0, i1 = np.nonzero(valid)
        ia, ib = j[i0], idx[i0, i1]
        aa, bb = norm[ia], norm[ib]
        pp = xyz[ib] - xyz[ia]
        h1 = (aa * pp).sum(1)
        h2 = (bb * pp).sum(1)
        hh = 0.5 * (h1 + h2)
        lat = np.sqrt(np.maximum(0, dist[i0, i1] ** 2 - hh**2))
        good = ((aa * bb).sum(1) > 0.87) & (lat < 16) & (abs(h1 - h2) < 4.5) & (abs(hh) < 44)
        for side in [-1, 1]:
            choose = good & (side * hh >= 0)
            cost = np.full(dist.shape, np.inf, "f4")
            cost[i0[choose], i1[choose]] = abs(hh[choose]) + 0.16 * lat[choose]
            u0 = np.flatnonzero(np.isfinite(cost.min(1)))
            v0 = np.argmin(cost[u0], axis=1)
            pos = np.searchsorted(i0 * 26 + i1, u0 * 26 + v0)
            inner, outer = (ia[pos], ib[pos]) if side > 0 else (ib[pos], ia[pos])
            e = angles[inner] - angles[outer]
            ii = np.abs(e - np.rint(e)) < 0.12
            cell = (phi[inner] * 128).astype("i4") * 256 + ((z[inner] - z0) // 32).astype("i4")
            rows.append(
                (
                    k[inner[ii]],
                    k[outer[ii]],
                    np.rint(e[ii]).astype("i2"),
                    np.abs(hh[pos[ii]]).astype("f4"),
                    cell[ii],
                )
            )
    arr = dict(zip(("inner", "outer", "e", "d", "cell"), (np.concatenate(v) for v in zip(*rows))))
    return arr


def estimate(edges, piece, obs, branch, n, radial_spacing=17.0, radial_weight=0.025):
    """Return the integer bases and the continuous solution before rounding."""
    if len(piece) < 2 or radial_spacing <= 0 or radial_weight < 0 or not len(edges[0]):
        raise ValueError("Need contacts and a positive radial spacing")
    counts = np.bincount(piece, minlength=n)
    if len(counts) != n or not np.all(counts):
        raise ValueError("Missing or unknown piece")
    radial = radial_ties(piece, obs, branch, n, radial_spacing)
    initial = np.bincount(piece, -obs[:, 3] / radial_spacing - branch - obs[:, 0]) / counts
    initial -= np.mean(initial)
    return solve(edges, radial, initial, initial, radial_weight)
