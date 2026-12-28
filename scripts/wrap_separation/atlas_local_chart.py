"""Local metric charts and rigid placement for disconnected surface additions.

All world measurements use the original voxel scale. Solve in double precision
because packed reader coordinates can exceed ten million. Never move a measured
3-D vertex or borrow the UVs of an unrelated sheet.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Chart:
    uv: np.ndarray
    initial: np.ndarray
    area: float
    in_band: float
    initial_in_band: float
    rms: float
    initial_rms: float


def _jacobian(x, t):
    a, b, c = x[t].transpose(1, 0, 2)
    edge = b-a
    first = np.linalg.norm(edge, axis=1)
    double = np.linalg.norm(np.cross(edge, c-a), axis=1)
    if not (np.isfinite(double).all() and (double > 1.e-10).all()):
        raise ValueError('degenerate chart triangle')
    # Local isometric frame for each source triangle. Its two gradient
    # rows take three vertex values to derivatives along an orthonormal basis.
    along = np.sum((c-a)*edge, axis=1)/first
    inv = np.zeros((len(t), 2, 2))
    inv[:, 0, 0] = 1/first
    inv[:, 1, 0] = -along/double
    inv[:, 1, 1] = first/double
    return inv @ np.array([[-1., 1., 0.], [-1., 0., 1.]]), double*.5


def _measure(gradient, area, t, uv):
    local = gradient @ (uv[t]-uv[t[:, :1]])
    if not np.isfinite(local).all() or (np.linalg.det(local) <= 0).any():
        raise ValueError('folded projection')
    s = np.linalg.svd(local, compute_uv=False)
    ok = (s[:, 0] <= 1.1) & (s[:, 1] >= .9)
    return (float(area[ok].sum()/area.sum()),
            float(np.sqrt(np.average(np.mean((s-1)**2, axis=1), weights=area))))


def intersecting(a, b, *, same=False, padding=0.):
    """Whether nonzero triangle interiors overlap, using a separating-axis test.

    For a self-test pass the same triangle bank twice and set same=True.
    Shared edges or vertices may touch. Positive padding is conservative.
    """
    if not len(a) or not len(b):
        return False
    a, b = np.asarray(a, float), np.asarray(b, float)
    ac, bc = a.mean(1), b.mean(1)
    ar = np.linalg.norm(a-ac[:, None], axis=2).max(1)
    br = np.linalg.norm(b-bc[:, None], axis=2).max(1)
    tree = cKDTree(bc)
    for start in range(0, len(a), 128):
        nearby = tree.query_ball_point(ac[start:start+128], ar[start:start+128]+br.max()+padding)
        n = np.array([len(r) for r in nearby])
        if not n.sum():
            continue
        i = start+np.repeat(np.arange(len(n)), n)
        j = np.concatenate([r for r in nearby if r])
        if same:
            keep = i < j
            i, j = i[keep], j[keep]
        # Subtract a common origin to avoid cancellation at packed addresses.
        left, right = a[i]-ac[i, None], b[j]-ac[i, None]
        edges = np.concatenate([tri[:, [1, 2, 0]]-tri for tri in (left, right)], axis=1)
        axes = edges[:, :, ::-1]*np.array([-1., 1.])
        length = np.linalg.norm(axes, axis=2)
        lp = left @ axes.transpose(0, 2, 1)
        rp = right @ axes.transpose(0, 2, 1)
        depth = np.minimum(lp.max(1)-rp.min(1), rp.max(1)-lp.min(1))
        if ((depth > (1.e-8-padding)*length).all(1)).any():
            return True
    return False


def flatten(xyz, faces, iterations=15):
    """Area-weighted local/global rigid fit with a fixed origin and no rescaling."""
    x, t = np.asarray(xyz, float), np.asarray(faces)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or t.ndim != 2
            or t.shape[1] != 3 or t.dtype.kind not in 'iu' or not len(t)
            or not np.array_equal(np.unique(t), np.arange(len(x)))):
        raise ValueError('expected compact finite mesh')
    gradient, area = _jacobian(x, t)
    center = x-x.mean(0)
    _, _, axes = np.linalg.svd(center, full_matrices=False)
    start = center @ axes[:2].T
    if np.median(np.linalg.det(gradient @ start[t])) < 0:
        start[:, 1] *= -1
    start -= start[:1].copy()
    try:
        before = _measure(gradient, area, t, start)
    except ValueError:
        # On a narrow cylinder the second principal axis can point along
        # the sag of the bend. Use the oriented area when PCA folds over.
        normal = np.cross(x[t[:, 1]]-x[t[:, 0]], x[t[:, 2]]-x[t[:, 0]]).sum(0)
        if np.linalg.norm(normal) < 1.e-8*area.sum():
            raise
        normal /= np.linalg.norm(normal)
        tangent = axes[np.argmin(abs(axes @ normal))]
        second = np.cross(normal, tangent)
        second /= np.linalg.norm(second)
        start = (x-x[:1]) @ np.column_stack((np.cross(second, normal), second))
        before = _measure(gradient, area, t, start)
    factors = np.sqrt(area)[:, None, None]
    g = coo_matrix(((gradient*factors).ravel(), (np.repeat(np.arange(2*len(t)), 3),
                   np.repeat(t, 2, axis=0).ravel())), shape=(2*len(t), len(x))).tocsr()[:, 1:]
    try:
        solve = factorized((g.T @ g).tocsc())
    except RuntimeError as exc:
        raise ValueError('singular chart') from exc
    uv = start.copy()
    best, score = start, before
    for _ in range(iterations):
        left, _, right = np.linalg.svd(gradient @ uv[t])
        rhs = g.T @ ((left @ right)*factors).reshape(-1, 2)
        uv[1:] = solve(rhs)
        try:
            band, rms = _measure(gradient, area, t, uv)
        except ValueError:
            break
        if band >= before[0] and rms < score[1]:
            best, score = uv.copy(), (band, rms)
    if intersecting(best[t], best[t], same=True):
        raise ValueError('self-overlapping chart')
    return Chart(best, start, float(area.sum()), score[0], before[0], score[1], before[1])


def rigid(source, target):
    """Fit an orthogonal map and translation in the original coordinate units."""
    src, dst = np.asarray(source, float), np.asarray(target, float)
    if (src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 3
            or not np.isfinite(src).all() or not np.isfinite(dst).all()):
        raise ValueError('missing or invalid alignment evidence')
    a, b = src.mean(0), dst.mean(0)
    u, s, vh = np.linalg.svd((src-a).T @ (dst-b))
    if s[1] < 1.e-6*s[0] or s[0] <= 0:
        raise ValueError('collinear support')
    rotation = u @ vh
    return rotation, b-a @ rotation
