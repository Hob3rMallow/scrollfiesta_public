"""Order and pack already flattened reader pieces. Nothing here joins or warps surfaces."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'first_letters'))
import closeup_mesh_storage as storage
from trailfill_guard import mesh_info


@dataclass
class Piece:
    id: int
    source: tuple  # x0, y0, x1, y1 in the continuous ribbon
    area: int
    turn: str = 'none'
    score: float = 0.
    top: float = 0.
    samples: int = 0
    votes: int = 0
    agreement: float | None = None
    x: int = 0
    y: int = 0

    @property
    def w(self):
        return self.source[2] - self.source[0]

    @property
    def h(self):
        return self.source[3] - self.source[1]


def incident_samples(nv, faces, step):
    """A cut can leave unreferenced source vertices on either bank of a seam."""
    incident = np.zeros(nv, bool)
    for start in range(0, len(faces), 4_000_000):
        block = faces[start:start+4_000_000]
        if block.min() < 0 or block.max() >= nv:
            raise ValueError('Face index outside source mesh')
        incident[block.ravel()] = True
    return incident[::step].copy()


def sample_mesh(layout):
    """Only vertices of measured faces vote in the winding and height estimates."""
    path = storage.layout_reads(layout) / 'stage6_repaired.vmesh'
    nv, nf, vo, uo, fo = mesh_info(path)
    step = max(1, (nv + 5_199_999) // 5_200_000)
    keep = incident_samples(nv, np.memmap(path, '<i4', 'r', fo, (nf, 3)), step)
    uv = np.memmap(path, '<f8', 'r', uo, (nv, 2))[::step][keep]
    zyx = np.memmap(path, '<f4', 'r', vo, (nv, 3))[::step][keep]
    return uv, zyx


def radial_pairs(piece, u, z, angle, radius, min_gap=12):
    """Each short section gets one median radius per (height, azimuth) bin.

    Compare only locally co-visible sections and ignore near-ties. Long pieces can
    cross the same ray many times. Keep their individual horizontal offsets, so
    neither their innermost turn nor their outermost turn stands for the whole.
    """
    ray = np.floor((z - z.min()) / 192).astype(np.int64) * 96 + np.floor((angle / (2*np.pi) + .5) * 96).astype(np.int64) % 96
    section = np.floor(u / 2048).astype(np.int64)
    order = np.lexsort((radius, section, piece, ray))
    change = (np.diff(ray[order]) != 0) | (np.diff(piece[order]) != 0) | (np.diff(section[order]) != 0)
    edges = np.r_[0, np.flatnonzero(change) + 1, len(order)]
    mid = order[(edges[:-1] + np.diff(edges) // 2)[np.diff(edges) >= 2]]
    for ids in np.split(mid, np.flatnonzero(np.diff(ray[mid])) + 1):
        if len(ids) < 2:
            continue
        ids = ids[np.argsort(radius[ids])[::-1]]
        i, j = np.triu_indices(len(ids), 1)
        a, b = ids[i], ids[j]
        ok = (piece[a] != piece[b]) & (radius[a] - radius[b] > min_gap)
        yield a[ok], b[ok]


def comparisons(piece, u, z, angle, radius):
    """Aggregate all section votes and mean horizontal offsets per piece pair."""
    n = int(piece.max()) + 1
    pairs, offsets = [], []
    for a, b in radial_pairs(piece, u, z, angle, radius):
        pairs.append(piece[a] * n + piece[b])
        offsets.append((u[b] - u[a]).astype(np.float32))
    if not pairs:
        return (np.empty(0, np.int64),) * 4
    keys, back, count = np.unique(np.concatenate(pairs), return_inverse=True, return_counts=True)
    delta = np.bincount(back, np.concatenate(offsets)) / count
    return keys // n, keys % n, delta, count


def fit_order(prior, a, b, delta, count, length):
    """Regularized paired comparison fit. Smaller scores come first (outer end)."""
    if not len(a):
        return prior.copy()
    # Scores are fractions of a nominal unrolled length, not certified turn numbers.
    scale = .018
    du = delta / length

    def loss(s):
        gap = (s[b] - s[a] + du) / scale
        weight = count * expit(-gap)
        grad = np.bincount(a, weight, len(s)) - np.bincount(b, weight, len(s))
        pull = (s - prior) / scale
        value = np.sum(count * np.logaddexp(0, -gap)) + .5 * np.sum(pull**2)
        return value, (grad + pull) / scale

    result = minimize(loss, prior, method='L-BFGS-B', jac=True, options={'maxiter': 1000, 'ftol': 1e-8})
    if not result.success:
        raise ValueError(f'Winding order fit failed: {result.message}')
    return result.x


def order_pieces(pieces, uv, zyx, axis, top_to_bottom=True, *, compared=None, coverage=None):
    """Fit one position per piece. Infer its vertical origin from the median scan Z minus row."""
    bounds = np.array([p.source for p in pieces])
    if (bounds[1:, 0] < bounds[:-1, 2]).any():
        raise ValueError('Expected disjoint horizontal ribbon intervals in source order')
    if not np.all(np.diff(axis[:, 0]) > 0):
        raise ValueError('Axis Z must increase')
    u, v = uv.T
    i = np.searchsorted(bounds[:, 0], u, side='right') - 1
    inside = (i >= 0) & (u < bounds[i, 2]) & (v >= bounds[i, 1]) & (v < bounds[i, 3])
    if not inside.any():
        raise ValueError('No measured ribbon samples inside the selected pieces')
    j = np.flatnonzero(inside)
    j = j[np.argsort(i[j])]
    i = i[j]
    z, y, x = zyx[j].T
    if coverage is not None:
        # Chart bounds may include cut-away vertices. Count actual incident
        # samples separately, keyed by stable strip IDs after any reordering.
        contacts = {}
        margin = coverage['margin']
        for label, coord, offset in (('Y', y, 2), ('X', x, 4)):
            lo, hi = coverage['box_zyx'][offset:offset+2]
            for side, hit in [('low', coord <= lo+margin), ('high', coord >= hi-margin)]:
                count = np.bincount(i[hit], minlength=len(pieces))
                contacts[label+'_'+side] = {str(pieces[q].id): int(count[q]) for q in np.flatnonzero(count)}
        coverage['incident_samples_by_piece'] = contacts
    dx = x - np.interp(z, axis[:, 0], axis[:, 2])
    dy = y - np.interp(z, axis[:, 0], axis[:, 1])
    local = u[j] - bounds[i, 0]
    row = v[j] - bounds[i, 1]
    height = float(np.ptp(z))
    vertical = (z.astype(np.float64) - (float(z.min()) + height/2)) * (1 if top_to_bottom else -1)
    edges = np.searchsorted(i, np.arange(len(pieces)+1))
    for k, p in enumerate(pieces):
        sl = slice(edges[k], edges[k+1])
        p.samples = int(edges[k+1] - edges[k])
        if p.turn in ('rot180', 'flip_lr'):
            local[sl] = p.w - local[sl]
        if p.turn in ('rot180', 'flip_ud'):
            row[sl] = p.h - row[sl]
        p.top = float(np.median(vertical[sl] - row[sl])) if p.samples else -p.h/2
    a, b, delta, count = comparisons(i, local, z, np.arctan2(dy, dx), np.hypot(dy, dx))
    if compared is not None:
        compared.update((pieces[i].id, pieces[j].id) for i, j in zip(a, b))
    width = bounds[:, 2] - bounds[:, 0]
    delta = delta + (width[a] - width[b]) / 2
    size = np.array([p.area for p in pieces], dtype=np.float64)
    prior = (size.cumsum() - .5*size) / size.sum()
    length = size.sum() / max(1, height)
    score = fit_order(prior, a, b, delta, count, length)

    def support(weights):
        return np.bincount(a, weights, len(pieces)) + np.bincount(b, weights, len(pieces))

    votes = support(count)
    agree = support(count * (score[b] > score[a]))
    for k, p in enumerate(pieces):
        p.score, p.votes = float(score[k]), int(votes[k])
        p.agreement = float(agree[k]/votes[k]) if votes[k] else None
    return dict(ray_pairs=int(count.sum()), scan_height=height,
                scan_mid_z=float(z.min()) + height/2, z_top_to_bottom=bool(top_to_bottom),
                ribbon_agreement=float(count[b > a].sum()/count.sum()) if count.size else None,
                fitted_agreement=float(agree.sum()/votes.sum()) if count.size else None)


def outline(data):
    """Exact occupied [left,right) per row. An empty row never constrains placement."""
    h, w = data.shape
    left, right = np.empty((2, h), np.int64)
    for y in range(0, h, 256):
        on = data[y:y+256] != 0
        active = on.any(axis=1)
        left[y:y+256] = np.where(active, on.argmax(axis=1), w)
        right[y:y+256] = np.where(active, w - on[:, ::-1].argmax(axis=1), 0)
    return left, right


def pack(pieces, profiles, scan_height, gap, *, sequence=None):
    """Fix all axial offsets first, then find the leftmost legal X of each piece."""
    # All pieces share one origin. Grow the canvas around tilted or long
    # pieces, never clamp their individual positions or use Y to save width.
    scan_height = round(scan_height)
    origin = max(scan_height//2, -min(round(p.top) for p in pieces))
    height = origin + max(scan_height - scan_height//2, max(round(p.top) + p.h for p in pieces))
    edge = np.full(height, -gap, np.int64)
    twice_center = 0
    if sequence is None:
        sequence = sorted(pieces, key=lambda p: (p.score, p.id))
    for p in sequence:
        left, right = profiles[p.id]
        rows = np.flatnonzero(right)
        if not rows.size:
            raise ValueError(f'Piece {p.id} is empty')
        # Expand the occupied envelope in both directions. A later piece cannot
        # overwrite or even touch an earlier one, including at a diagonal.
        fence = maximum_filter1d(edge, 2*gap+1) + gap
        p.y = origin + round(p.top)
        # Keep centres monotone even when the pieces are at opposite ends in Z.
        minimum = max(0, (twice_center - p.w + 1)//2)
        p.x = max(minimum, int(np.max(fence[rows + p.y] - left[rows])))
        edge[rows + p.y] = p.x + right[rows]
        twice_center = 2*p.x + p.w
    return max(p.x + p.w for p in pieces), height, origin


def separation(a, b, profiles, gap):
    """Lower bound on X_b - X_a for ordered centres and disjoint silhouettes."""
    distance = (a.w - b.w + 1)//2
    top, bottom = max(a.y-gap, b.y), min(a.y+a.h+gap, b.y+b.h)
    if top >= bottom:
        return distance
    edge = maximum_filter1d(np.pad(profiles[a.id][1], gap), 2*gap+1)
    right = edge[top-a.y+gap:bottom-a.y+gap]
    left, end = profiles[b.id]
    rows = slice(top-b.y, bottom-b.y)
    shared = (right > 0) & (end[rows] > 0)
    if shared.any():
        distance = max(distance, int((right-left[rows])[shared].max())+gap)
    return distance


def compact_group(group, floor, profiles, gap, compared):
    """Search a small set of alternative orders without crossing any measured pair.

    Each state keeps the earliest X of every remaining piece. Once a subset
    has been laid down, retain its most promising order and at most 64 such
    subsets. Never replace the fitted order if it already uses less space.
    """
    n = len(group)
    bit = 1 << np.arange(n)
    need = np.zeros(n, np.int64)
    distance = np.zeros((n, n), np.int64)
    width = np.array([p.w for p in group])
    for i, a in enumerate(group):
        for j, b in enumerate(group):
            if j < i and ((a.id, b.id) in compared or (b.id, a.id) in compared):
                need[i] |= bit[j]
            if i != j:
                distance[i, j] = separation(a, b, profiles, gap)

    def extent(order):
        lower = floor.copy()
        edge = 0
        for i in order:
            edge = max(edge, lower[i]+width[i])
            lower = np.maximum(lower, lower[i]+distance[i])
        return edge

    taken = np.zeros(1, np.int64)
    pending = floor[None, :]
    seq = np.empty((1, 0), np.int64)
    end = np.zeros(1, np.int64)
    for k in range(n):
        prev, i = np.nonzero(((taken[:, None] & bit) == 0) & ((taken[:, None] & need) == need))
        flags = taken[prev] | bit[i]
        x = pending[prev, i]
        term = np.maximum(end[prev], x + width[i])
        if k == n-1:
            best = term.argmin()
            if term[best] >= extent(range(n)):
                return group
            return [group[j] for j in (*seq[prev[best]], i[best])]
        after = np.maximum(pending[prev], x[:, None]+distance[i])
        future = np.where((flags[:, None] & bit) == 0, after + width, 0)
        # Prefer shorter strips, then tighter intermediate bounds.
        cost = np.maximum(future.max(1), term) + .1*term + .25*future.mean(1)
        order = np.argsort(cost, kind='stable')
        _, best = np.unique(flags[order], return_index=True)
        keep = order[np.sort(best)[:64]]
        pending, taken, end = after[keep], flags[keep], term[keep]
        seq = np.column_stack((seq[prev[keep]], i[keep]))


def compact_pass(original, profiles, height, gap, compared, offset):
    edge = np.full(height, -gap, np.int64)
    twice_center = 0
    ordered = []
    for start in range(-offset, len(original), 16):
        group = original[max(0, start):start+16]
        fence = maximum_filter1d(edge, 2*gap+1) + gap
        floor = []
        for p in group:
            left, right = profiles[p.id]
            rows = np.flatnonzero(right)
            floor.append(max(0, (twice_center-p.w+1)//2, int((fence[p.y+rows]-left[rows]).max())))
        for p in compact_group(group, np.array(floor), profiles, gap, compared):
            left, right = profiles[p.id]
            rows = np.flatnonzero(right)
            fence = maximum_filter1d(edge, 2*gap+1) + gap
            p.x = max(0, (twice_center-p.w+1)//2, int((fence[p.y+rows]-left[rows]).max()))
            edge[p.y+rows] = p.x+right[rows]
            twice_center = 2*p.x+p.w
            ordered.append(p)
    return ordered, max(p.x+p.w for p in original)


def compact(pieces, profiles, scan_height, gap, compared):
    """Move only pieces with ambiguous relative order, at most 15 places."""
    original = sorted(pieces, key=lambda p: (p.score, p.id))
    width, height, _ = pack(pieces, profiles, scan_height, gap)
    ordered, best = original, width
    # Vary the group boundaries, always starting from the fitted order.
    # This avoids keeping an otherwise expensive split just at a boundary.
    for offset in ((0, 4, 8, 12) if len(original) > 16 else (0,)):
        order, size = compact_pass(original, profiles, height, gap, compared, offset)
        if size < best:
            ordered, best = order, size
    before = {p.id: i for i, p in enumerate(original)}
    after = {p.id: i for i, p in enumerate(ordered)}
    if any((before[a] < before[b]) != (after[a] < after[b]) for a, b in compared):
        raise ValueError('Compaction changed the order of a measured pair')
    return ordered, dict(uncompacted_width=width, moved=sum(before[i] != after[i] for i in before),
                         maximum_rank_change=max(abs(before[i]-after[i]) for i in before),
                         changed_comparisons=0)
