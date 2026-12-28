"""Pick a join inside a measured overlap and test it on unused depth planes.

A handoff selects a complete 21-sample CT column at each pixel. There is no
cross-fading. Region membership comes from the parent mask, never the RGB
of a neighbouring piece. Blocking neighbours are a layout constraint.
"""

import numpy as np
from scipy import ndimage as ndi

N4 = ndi.generate_binary_structure(2, 1)


def attached(parent, complete, exterior, minimum=32):
    """Keep entire source components attached by a sustained contact."""
    labels, n = ndi.label(complete & exterior & ~parent, N4)
    rim = ndi.binary_dilation(parent, N4) & (labels > 0)
    # A staircase along a sloping boundary is eight-connected.
    parts, m = ndi.label(rim, np.ones((3, 3), bool))
    positive = np.flatnonzero(rim)
    if not len(positive):
        return np.zeros_like(parent), 0
    keys, counts = np.unique(
        labels.ravel()[positive].astype('i8') * (m + 1) + parts.ravel()[positive], return_counts=True
    )
    keep = np.zeros(n + 1, bool)
    keep[keys[counts >= minimum] // (m + 1)] = True
    return keep[labels], int(counts.max())


def unit(v):
    v = v.astype('f4')
    return (v - v.mean(0)) / np.maximum(v.std(0), 1)


def describe(values):
    if not values.size:
        return {'count': 0, 'p10': -1.0, 'median': -1.0, 'below_035': 1.0}
    p10, med = np.quantile(values, [0.1, 0.5])
    return {
        'count': int(values.size),
        'p10': float(p10),
        'median': float(med),
        'below_035': float((values < 0.35).mean()),
    }


def crossing_pairs(parent, use):
    """Pairs of directly adjacent columns on opposite sides, without array wrap-around."""
    old = parent & ~use
    for y, x in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = np.nonzero(use & np.roll(old, (-y, -x), axis=(0, 1)))
        ok = (a + y >= 0) & (a + y < old.shape[0]) & (b + x >= 0) & (b + x < old.shape[1])
        a, b = a[ok], b[ok]
        yield a, b, a + y, b + x


def weakest(reference, expanded, parent, use, radius=16, minimum=16):
    """Find the weakest local median so long shoulders cannot conceal a short break."""
    from scipy.spatial import cKDTree

    points, values = [], []
    for a, b, c, d in crossing_pairs(parent, use):
        points.append(np.c_[a, b])
        values.append((unit(expanded[:, a, b]) * unit(reference[:, c, d])).mean(0))
    points = np.vstack(points)
    scores = np.concatenate(values)
    tree = cKDTree(points)
    count, worst = 0, None
    for start in range(0, len(points), 1024):
        windows = tree.query_ball_point(points[start : start + 1024], radius)
        for j, indices in enumerate(windows):
            if len(indices) < minimum:
                continue
            count += 1
            local = scores[indices]
            if worst is None or np.median(local) < worst['median']:
                worst = {'yx': points[start + j].tolist(), **describe(local)}
    return {'windows': count, **worst} if worst is not None else None


def check_context(present, area, use):
    """Do not let a cropped projection conceal an unmeasured edge."""
    occupied = np.zeros_like(present)
    occupied[area] = use
    contact = ndi.binary_dilation(occupied, N4) & present
    contact[area] = False
    if contact.any():
        raise ValueError('Transition extends beyond the CT evaluation window')


def score(reference, expanded, parent, use, planes=slice(None)):
    """Measure both the coincident columns and the adjacent columns across every transition."""
    old = parent & ~use
    probe = ndi.binary_dilation(old, N4) & use & parent
    if not probe.any():
        probe = ndi.binary_dilation(use, N4) & old
    aligned = (unit(reference[planes][:, probe]) * unit(expanded[planes][:, probe])).mean(0)
    edges = []
    for a, b, c, d in crossing_pairs(parent, use):
        left = unit(expanded[planes][:, a, b])
        right = unit(reference[planes][:, c, d])
        edges.append((left * right).mean(0))
    return {'same_pixel': describe(aligned), 'across_edge': describe(np.concatenate(edges))}


def choose(reference, expanded, parent, exterior, minimum=32):
    """Choose a setback on alternating depths. Evaluate the other depths just once."""
    if (
        reference.shape != expanded.shape
        or reference.shape[0] != 21
        or parent.shape != exterior.shape
        or parent.shape != reference.shape[1:]
    ):
        raise ValueError('Expected two registered 21-plane stacks')
    complete = expanded.min(0) > 0
    extra, contact = attached(parent, complete, exterior, minimum)
    if not extra.any():
        raise ValueError('No continuous attachment')
    distance = ndi.distance_transform_edt(~extra)
    common = parent & complete & (reference.min(0) > 0)
    before = score(reference, expanded, parent, extra)
    for step in range(12, 65, 4):
        # Connected to a real new component, never overwrite a disjoint island.
        use = ndi.binary_propagation(extra, structure=N4, mask=extra | (common & (distance <= step)))
        train = score(reference, expanded, parent, use, slice(None, None, 2))
        same, edge = train['same_pixel'], train['across_edge']
        if (
            same['count'] >= minimum
            and same['median'] >= 0.94
            and same['p10'] >= 0.50
            and edge['median'] >= 0.85
            and edge['below_035'] < 0.10
        ):
            break
    else:
        raise ValueError('No reliable handoff on the common bank')
    hold = score(reference, expanded, parent, use, slice(1, None, 2))
    same, edge = hold['same_pixel'], hold['across_edge']
    if same['median'] < 0.90 or same['p10'] < 0.40 or edge['median'] < 0.75 or edge['below_035'] >= 0.10:
        raise ValueError('Held-out depth profiles disagree at the handoff')
    local = weakest(reference, expanded, parent, use)
    if local is None or local['median'] < 0.35:
        raise ValueError('Local discontinuity along the handoff')
    return (
        extra,
        use,
        {
            'contact': contact,
            'depth': step,
            'added': int(extra.sum()),
            'refit': int((use & parent).sum()),
            'baseline': before,
            'even': train,
            'odd': hold,
            'final': score(reference, expanded, parent, use),
        },
    )
