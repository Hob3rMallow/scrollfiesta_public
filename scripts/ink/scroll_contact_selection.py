"""Resolve alternative physical neighbours before occupying the comparison.

A long boundary shared with several sheets can have good contacts on several
of them. Test each fitted neighbour on its own source faces. Choose without
looking for empty pixels, then clip against the existing image. Refuse
contradictory supported poses even when only one would fit in the layout.
"""

import hashlib
from itertools import combinations

import numpy as np
import scroll_contact_layout as contact
import scroll_patch_registration as reg
from scipy import ndimage as ndi


def probe_set(row, anchor, field, probes, indices, distances, depths, cosines):
    """Select a population by distances alone, before inspecting the CT values.

    The 21-sample intensity profiles belong to reader cell centres. Use their
    measured positions, not the positions of nearby triangle vertices matched
    by the original search. Boundary cells can sit on a different layer.
    """
    k = np.asarray(indices, dtype=np.int64)
    if anchor['id'] != row['base'] or anchor['turn'] != 'none':
        raise ValueError('Unexpected anchor')
    if np.any(probes['p'][k] != row['id']) or np.any(probes['r'][k] != anchor['id']):
        raise ValueError('Mixed neighbour probes')
    if reg.corner_bound(field, row['grid_step']) > 0.0850001:
        raise ValueError('Excessive registration correction')
    if np.linalg.det(reg.check_rigid(row['matrix'])[:, :2]) < 0:
        raise ValueError('Reflected attachment')
    at = probes['y'][k] - anchor['source'][:2] + [anchor['x'], anchor['y']] - row['origin']
    projected = reg.inverse(at + 0.5, row['matrix'], row['origin'], field, row['grid_step'])
    source = probes['x'][k] - row['source']['source'][:2] + 0.5
    error = np.linalg.norm(projected - source, axis=1)
    # For comparing depth signals tolerate at most three voxels laterally
    # and less than one plane of normal displacement, on either source face.
    ok = (distances[k] <= 3.0) & (depths[k] <= 0.75) & (cosines[k] >= 0.91) & (error <= 12.0)
    return k[ok]


def independent_pairs(xy, xyz, normal, split, used, *, neighbours=16):
    """Pair visible rim pixels without using intensities or reusing nomination cells.

    xy holds the two original UV coordinates followed by the coordinates
    of the proposed layout. Rows before split are the fragment. Rows after
    split are the anchor. Both sides come from independently lifted masks.
    """
    from scipy.spatial import cKDTree

    if xy.ndim != 2 or xy.shape[1] < 4 or xyz.shape != (len(xy), 3) or normal.shape != xyz.shape:
        raise ValueError('Incompatible bank coordinates')
    if not 0 <= split <= len(xy) or neighbours < 1:
        raise ValueError('Invalid bank split or neighbour count')
    if used.ndim != 2 or used.shape[1] != 2:
        raise ValueError('Expected used UV coordinates')
    # Exclude every original sample used in discovery, including a new
    # pairing of one of those same endpoints.
    keys = xy[:, :2].astype(np.int64)
    active = np.isfinite(xyz).all(1) & np.isfinite(normal).all(1)
    if len(used):
        stride = int(max(keys[:, 1].max(initial=0), used[:, 1].max(initial=0))) + 1
        active &= ~np.isin(
            keys[:, 0] * stride + keys[:, 1], used[:, 0].astype(np.int64) * stride + used[:, 1], kind='sort'
        )
    a = np.flatnonzero(active[:split])
    b = np.flatnonzero(active[split:]) + split
    if not len(a) or not len(b):
        return np.empty((0, 2), np.int64)
    dist, idx = cKDTree(xyz[b]).query(xyz[a], k=list(range(1, neighbours + 1)), distance_upper_bound=5.0)
    i, j = np.nonzero(np.isfinite(dist))
    left, right = a[i], b[idx[i, j]]
    dx = xyz[left] - xyz[right]
    depths = np.maximum(*(np.abs(np.einsum('ij,ij->i', dx, normal[t])) for t in (left, right)))
    alignment = np.abs(np.einsum('ij,ij->i', normal[left], normal[right]))
    delta = np.linalg.norm(xy[left, 2:4] - xy[right, 2:4], axis=1)
    ok = contact.close_banks(dist[i, j], depths, alignment) & (delta <= 12)
    score = dist[i, j] + depths + 5 * (1 - alignment) + 0.15 * delta
    order = np.argsort(score[ok], kind='stable')
    pairs = np.column_stack((left[ok], right[ok]))[order]
    if not len(pairs):
        return pairs
    # A cluster of pixels touching one cell is one witness on that side.
    _, take = np.unique(xy[pairs[:, 0], :2], axis=0, return_index=True)
    pairs = pairs[np.sort(take)]
    _, take = np.unique(xy[pairs[:, 1], :2], axis=0, return_index=True)
    return pairs[np.sort(take)]


def evaluate(row, probes, ids):
    """Score all nonconstant profiles in a geometrically defined population."""
    if len(ids) < 12:
        return None
    valid, corr, reverse = reg.compare_profiles(probes['left'][ids], probes['right'][ids])
    pts = probes['x'][ids[valid]]
    bins = len(np.unique(pts // 12, axis=0))
    if (
        len(corr) < 12
        or bins < 4
        or min(len(np.unique(probes[k][ids[valid]], axis=0)) for k in ('x', 'y')) < 10
    ):
        return None
    med, low, opposite = float(np.median(corr)), float(np.quantile(corr, 0.1)), float(np.median(reverse))
    if med < 0.70 or low < 0.12 or med < opposite + 0.12:
        return None
    return {**row, 'ct': len(corr), 'ct_bins': bins, 'ct_median': med, 'ct_p10': low, 'reverse': opposite}


def verify_independent(row, anchor, index, discovery, held, layout):
    """Replay new profiles at different source and anchor cells after clipping."""
    from make_scroll_contact_cases import overlap_distances

    if anchor['id'] != row['base'] or anchor['turn'] != 'none':
        raise ValueError('Unexpected anchor')
    uv, data, positions = (held[k] for k in ('uv', 'data', 'positions'))
    n = len(uv)
    if uv.shape != (n, 2, 2) or data.shape != (n, 2, 21) or positions.shape != (n, 2):
        raise ValueError('Invalid independent observations')
    if not n or not np.issubdtype(uv.dtype, np.integer) or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError('Expected independent reader cell indices')
    k = discovery['p'] == row['id']
    if not k.any() or np.any(discovery['r'][k] != row['base']):
        raise ValueError('Wrong discovery evidence')
    for j, which in enumerate(['x', 'y']):
        used = discovery[which][k]
        if len(np.unique(np.vstack((uv[:, j], used)), axis=0)) != n + len(np.unique(used, axis=0)):
            raise ValueError('Reused discovery or validation cell')
    l, t, r, b = row['source']['source']
    x, y = positions.T
    u, v = (uv[:, 0] - [l, t]).T
    if (
        np.any(u < 0)
        or np.any(v < 0)
        or np.any(u >= r - l)
        or np.any(v >= b - t)
        or np.any(x < 0)
        or np.any(y < 0)
        or np.any(x >= index.shape[1])
        or np.any(y >= index.shape[0])
        or np.any(index[y, x] != v * (r - l) + u)
    ):
        raise ValueError('Observation outside visible donor')
    a, c, d, e = anchor['source']
    local = uv[:, 1] - [a, c]
    at = local + [anchor['x'], anchor['y']] - row['origin']
    if (
        np.any(local < 0)
        or np.any(local >= [d - a, e - c])
        or np.any(np.linalg.norm(at - positions, axis=1) > 12)
    ):
        raise ValueError('Observation outside anchor contact')
    _, dist, depth, cos = overlap_distances(layout, uv)
    if not np.all(contact.close_banks(dist, depth, cos)):
        raise ValueError('Independent banks are not adjacent')
    near = np.flatnonzero((dist <= 3) & (depth <= 0.75))
    profiles = {'left': data[:, 0], 'right': data[:, 1], 'x': uv[:, 0], 'y': uv[:, 1]}
    result = evaluate({}, profiles, near)
    if result is None:
        raise ValueError('Independent CT confirmation failed')
    labels, count = ndi.label(index >= 0, np.ones((3, 3), bool))
    components = []
    for i in range(1, count + 1):
        on = labels[y, x] == i
        _, score, _ = reg.compare_profiles(data[on, 0], data[on, 1])
        if np.count_nonzero(score >= 0.5) < 3 or np.median(score) <= 0.5:
            raise ValueError('An island lacks independent CT evidence')
        components.append({'probes': len(score), 'positive': int(np.sum(score >= 0.5))})
    return {**result, 'total': n, 'islands': components}


def compatible(left, right, tolerance=15.0):
    """Check agreement across the whole piece, including its far end."""
    if left['id'] != right['id'] or left['source']['source'] != right['source']['source']:
        raise ValueError('Poses must refer to one source piece')
    a, b, c, d = left['source']['source']
    corners = np.array([[0.0, 0.0], [c - a, 0.0], [0.0, d - b], [c - a, d - b]])
    delta = reg.check_rigid(left['matrix']) - reg.check_rigid(right['matrix'])
    return bool(np.max(np.linalg.norm(corners @ delta[:, :2].T + delta[:, 2], axis=1)) <= tolerance)


def select(rows):
    """Prefer broadly supported contacts. Never resolve a tie by available area."""
    if not rows:
        return None
    first = min(rows, key=lambda p: (-p['ct_bins'], -p['close3'], p['held_median'], p['base']))
    if not all(compatible(a, b) for a, b in combinations(rows, 2)):
        return None
    return first


def retain(row, mask, blocked, field, probes, anchor, *, min_area=1024, min_fraction=0.6):
    """Keep measured and independently supported islands without displacing existing pixels."""
    if tuple(row['shape']) != blocked.shape or blocked.dtype != np.bool_:
        raise ValueError('Expected the complete occupancy window')
    l, t, r, b = row['source']['source']
    if mask.shape != (b - t, r - l) or int(np.count_nonzero(mask)) != row['source']['area']:
        raise ValueError('Changed source mask')
    left, right = contact.paired_cells(row, probes, anchor)
    idx = reg.raster(blocked.shape, row['matrix'], row['origin'], field, row['grid_step'], mask.shape)
    kernel = np.ones((3, 3), bool)
    groups, n = ndi.label(mask != 0, kernel)
    labels = groups[left[:, 1], left[:, 0]]
    valid = (np.bincount(labels, minlength=n + 1) >= 3) & (
        np.bincount(groups.ravel(), minlength=n + 1) >= 128
    )
    valid[0] = False
    potential = (idx >= 0) & valid[groups.ravel()[idx]]
    mapped = int(potential.sum())
    if mapped < min_area:
        return None
    free = potential & ~blocked
    components, _ = ndi.label(free, kernel)
    free &= np.bincount(components.ravel())[components] >= 128
    idx[~free] = -1
    keep, pairs, details = contact.support(idx, mask.shape[1], left, right)
    idx[~keep] = -1
    added = int(keep.sum())
    if pairs < 5 or added < max(min_area, min_fraction * mapped):
        return None
    distinct = len(np.unique(idx[keep]))
    if distinct < min_area:
        return None
    return {
        **row,
        'added': added,
        'distinct': distinct,
        'paired_after': pairs,
        'component_evidence': details,
        'mapped': mapped,
        'base_contact': int((potential & blocked).sum()),
        'removed_after': int(free.sum() - added),
        'index_sha256': hashlib.sha256(idx.tobytes()).hexdigest(),
    }, idx
