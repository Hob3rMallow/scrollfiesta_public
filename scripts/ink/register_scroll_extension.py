"""Register an independently fitted rim to a frozen comparison in scanner space.

Only incident source vertices may anchor a transform. A low residual on one
bank does not settle placement when another bank predicts a different position.
Export diagnostics, never alter or paint onto the original comparison.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scroll_comparison as sc
import scroll_comparison_insert as insert
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assemble'))
from check_assembly_seams import project
from retain_boundary_joins import source


def fit(a, b):
    """Orthogonal map including possible reflection. No scaling or shear."""
    u, v = a.mean(0), b.mean(0)
    x, _, y = np.linalg.svd((a - u).T @ (b - v))
    rot = x @ y
    return rot, v - u @ rot


def addresses(ps, uv):
    bounds = np.array([p.source for p in ps])
    u, v = uv.T
    i = np.searchsorted(bounds[:, 0], u, 'right') - 1
    ok = (i >= 0) & (u < bounds[i, 2]) & (v >= bounds[i, 1]) & (v < bounds[i, 3])
    ud = np.array([r.turn in ('rot180', 'flip_ud') for r in ps])[i]
    lr = np.array([r.turn in ('rot180', 'flip_lr') for r in ps])[i]
    x = np.array([r.x for r in ps])[i] + np.where(lr, bounds[i, 2] - u, u - bounds[i, 0])
    y = np.array([r.y for r in ps])[i] + np.where(ud, bounds[i, 3] - v, v - bounds[i, 1])
    return i, ok, np.c_[x, y]


def touches(anchors, base, mask):
    """Test the complete original masks in the proposed common frame."""
    chosen = [a for a in anchors if a['usable']]
    if len(chosen) < 2:
        return []
    chosen.sort(key=lambda a: -a['samples'])
    ref = chosen[0]
    first = base[ref['id']]

    def data(p):
        l, t, r, b = p.source
        return sc.orient(mask[t:b, l:r], p.turn)

    src = data(first)
    labels = []
    for alt in chosen[1:]:
        second = base[alt['id']]
        pts = data(second)
        collision = 0
        for top in range(0, len(pts), 128):
            y, x = np.nonzero(pts[top : top + 128])
            old = np.c_[x + second.x + 0.5, y + top + second.y + 0.5]
            local = (old - alt['offset']) @ np.array(alt['matrix']).T
            moved = local @ ref['matrix'] + ref['offset'] - [first.x + 0.5, first.y + 0.5]
            collision += int(
                np.count_nonzero(map_coordinates(src, moved[:, ::-1].T, order=0, mode='grid-constant'))
            )
        distance = float(np.linalg.norm(np.subtract(ref['prediction'], alt['prediction'])))
        labels.append(
            {
                'fixed': first.id,
                'moving': second.id,
                'disagreement': distance,
                'mask_overlap': collision,
                'smaller_fraction': collision / min(first.area, second.area),
            }
        )
    return labels


def register(report, review, catalog, mask, geometry, plane, axis):
    pieces = sorted(
        [insert.piece(p) for p in report['pieces'] + report.get('recovery', {}).get('pieces', [])],
        key=lambda p: p.source[0],
    )
    by_id = {p.id: p for p in pieces}
    _, tab, xyz, uv, tri, labels = source(review)
    origin, main = geometry
    active = np.all((main >= xyz.min(0)) & (main <= xyz.max(0)), axis=1)
    pos, ok, xy = addresses(pieces, origin[active])
    # Match locally, then require that the input is on the old side of the cut.
    pts = main[active]
    used = np.unique(tri)
    distance, index = cKDTree(xyz[used]).query(pts)
    index = used[index]
    hv = labels[np.searchsorted(tab['v1'], np.arange(len(xyz)), 'right')]
    reg = hv[index]
    axis_id = 'ZYX'.index(axis)
    valid = ok & (distance < 2) & (pts[:, axis_id] <= plane) & (xyz[index, axis_id] <= plane)
    high = xyz[:, axis_id] > plane + 0.002
    beyond = used[high[used]]
    counts = np.bincount(hv[beyond])
    centres = np.column_stack([np.bincount(hv[beyond], uv[beyond, j]) for j in range(2)])
    common = np.intersect1d(np.flatnonzero(counts), np.unique(hv[used[~high[used]]]))
    pairs = np.array([p for c in sc.read(catalog)['cases'] for p in c['pairs']])
    locations = project(review, pairs.reshape(-1, 3), 0.002)
    support = Counter()
    for pair, a, b in zip(pairs, locations[::2], locations[1::2], strict=True):
        length = np.linalg.norm(pair[0] - pair[1])
        if a and b and a[0] == b[0] and length > 0 and 0.9 <= np.linalg.norm(a[1] - b[1]) / length <= 1.1:
            support[a[0]] += 1
    rows = []
    for g in common:
        centre = centres[g] / counts[g]
        anchors = []
        for k, n in Counter(pos[valid & (reg == g)]).most_common():
            if n < 4:
                continue
            selected = valid & (reg == g) & (pos == k)
            a, b = uv[index[selected]], xy[selected]
            matrix, delta = fit(a, b)
            err = np.linalg.norm(a @ matrix + delta - b, axis=1)
            # Refine on the close observations, score against every original match.
            close = err < 5
            if close.sum() > 5:
                matrix, delta = fit(a[close], b[close])
                err = np.linalg.norm(a @ matrix + delta - b, axis=1)
            spread = np.linalg.svd(a - a.mean(0), compute_uv=False) / np.sqrt(len(a))
            med, p95 = np.quantile(err, [0.5, 0.95])
            usable = n >= 20 and spread[-1] > 12 and p95 <= 3 and support[g] > 0
            anchors.append(
                {
                    'id': pieces[k].id,
                    'samples': n,
                    'usable': bool(usable),
                    'median': float(med),
                    'p95': float(p95),
                    'minor_spread': float(spread[-1]),
                    'matrix': matrix.tolist(),
                    'offset': delta.tolist(),
                    'prediction': (centre @ matrix + delta).tolist(),
                }
            )
        comparisons = touches(anchors, by_id, mask)
        rows.append(
            {
                'region': int(g),
                'supported_samples': support[g],
                'anchors': anchors,
                'comparisons': comparisons,
            }
        )
    return {
        'schema': 'scroll-rim-registration-v1',
        'matched': int(valid.sum()),
        'in_comparison': int(ok.sum()),
        'sheet': report['sheet'],
        'review': str(review),
        'axis': axis,
        'plane': plane,
        'regions': rows,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('--axis', choices='ZYX', required=True)
    parser.add_argument('--plane', type=float, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = sc.read(args.manifest)
    data = register(
        report,
        args.review,
        args.catalog,
        insert.source_masks(report, args.workspace),
        sc.sample_mesh(report['layout_directory']),
        args.plane,
        args.axis,
    )
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
