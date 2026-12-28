"""Quantify original surface on both sides of a scanner cut in an assembled review.

Use only incident triangles in the source mesh. The growth and hole-fill
meshes are excluded. Report native 3-D areas independently of raster area.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from check_assembly_seams import chart_index, mesh_info


def metric(xyz, uv):
    """Principal stretches of the per-face scanner-to-page map."""
    e, d = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    length = np.linalg.norm(e, axis=1)
    twice = np.linalg.norm(np.cross(e, d), axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        along = np.sum(e * d, axis=1) / length
        height = twice / length
        first = (uv[:, 1] - uv[:, 0]) / length[:, None]
        second = (uv[:, 2] - uv[:, 0] - along[:, None] * first) / height[:, None]
        a, c = first.T
        b, d = second.T
        hi = 0.5 * (np.hypot(a + d, c - b) + np.hypot(a - d, c + b))
        lo = np.abs(a * d - b * c) / hi
    valid = np.isfinite(hi) & np.isfinite(lo) & (lo > 0) & (twice > 0)
    return 0.5 * twice, valid, (lo >= 0.9 - 1.0e-8) & (hi <= 1.1 + 1.0e-8) & valid


def fraction(coords, plane):
    """Triangle area fraction above a plane. Clip on the two crossing edges."""
    a, b, c = np.sort(coords - plane, axis=1).T
    area = (a >= 0).astype(float)
    tip = (b <= 0) & (c > 0)
    tail = (a < 0) & (b > 0)
    area[tip] = (c[tip] / (c[tip] - a[tip])) * (c[tip] / (c[tip] - b[tip]))
    area[tail] = 1 - (a[tail] / (a[tail] - b[tail])) * (a[tail] / (a[tail] - c[tail]))
    area[c <= 0] = 0.0
    return area


def audit(layout, axis, plane):
    mesh, table, _, _ = chart_index(layout)
    nv, nf, vo, uo, fo = mesh_info(mesh)
    v = np.memmap(mesh, '<f4', 'r', vo, (nv, 3))
    u = np.memmap(mesh, '<f8', 'r', uo, (nv, 2))
    faces = np.memmap(mesh, '<i4', 'r', fo, (nf, 3))
    if table['f0'][0] or table['f1'][-1] != nf or (table['f0'][1:] != table['f1'][:-1]).any():
        raise ValueError('Chart index does not cover source faces')
    with (layout / 'region_pack.csv').open(newline='') as f:
        regions = {int(r['chart']): int(r['protected_region']) for r in csv.DictReader(f)}
    rid = np.array([regions[i] for i in table['id']])
    if min(rid) < 0 or max(rid) > 10_000_000:
        raise ValueError('Invalid region labels')
    n = len(table)
    area = np.zeros(n)
    within = np.zeros(n)
    high = np.zeros(n)
    invalid = 0
    for start in range(0, nf, 150000):
        f = faces[start : start + 150000]
        slot = np.searchsorted(table['f1'], np.arange(start, start + len(f)), side='right')
        if (f < table['v0'][slot, None]).any() or (f >= table['v1'][slot, None]).any():
            raise ValueError('Source face crosses chart boundary')
        p = v[f].astype(float)
        weight, valid, ok = metric(p, u[f])
        if not np.isfinite(weight).all():
            raise ValueError('Invalid source coordinates')
        invalid += int((~valid).sum())
        side = fraction(p[:, :, 'ZYX'.index(axis)], plane)
        for out, values in ((area, weight), (within, weight * ok), (high, weight * side)):
            first = int(slot[0])
            counts = np.bincount(slot - first, values)
            out[first : first + len(counts)] += counts
    outer = np.bincount(rid, high)
    inner = np.bincount(rid, area - high)
    joined = (outer > 1.0e-6) & (inner > 1.0e-6)
    ratio = np.divide(within, area, out=np.zeros_like(area), where=area > 0)
    return {
        'schema': 'source-boundary-area-v1',
        'layout': str(layout),
        'axis': axis,
        'plane': plane,
        'source_faces': nf,
        'source_area': float(area.sum()),
        'above_area': float(high.sum()),
        'regions': int(np.count_nonzero(inner + outer)),
        'crossing_regions': int(joined.sum()),
        'crossing_above_area': float(outer[joined].sum()),
        'separate_above_area': float(outer[~joined].sum()),
        'invalid': int(invalid),
        'charts': n,
        'min_within10': float(ratio.min()),
        'under_90': table['id'][ratio < 0.9 - 1.0e-8].tolist(),
        'within10_area': float(within.sum()),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout', type=Path)
    parser.add_argument('axis', choices='ZYX')
    parser.add_argument('plane', type=float)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.layout, args.axis, args.plane)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report)
