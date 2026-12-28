"""Retain complete source regions after grow/join, with conservative rollback.

A diagnostic source-only assembly. Each connected region is either kept with
its fitted joins or replaced by ALL of its original components. No generated
fill, interpolated vertices, or parts of two different solves inside a region.
The output is for seam and area replay, not a reader handoff.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from check_assembly_seams import (
    INDEX,
    assess,
    chart_index,
    mesh_info,
    project,
    screen_contacts,
)
from check_boundary_fit import audit


def source(path):
    mesh, table, _, _ = chart_index(path)
    nv, nf, vo, uo, fo = mesh_info(mesh)
    xyz = np.memmap(mesh, '<f4', 'r', vo, (nv, 3))
    uv = np.memmap(mesh, '<f8', 'r', uo, (nv, 2))
    tri = np.memmap(mesh, '<i4', 'r', fo, (nf, 3))
    with (path / 'region_pack.csv').open(newline='') as file:
        regions = {int(r['chart']): int(r['protected_region']) for r in csv.DictReader(file)}
    return mesh, table, xyz, uv, tri, np.array([regions[c] for c in table['id']])


def rollback_groups(old, new, charts, under, broken):
    parent = {}
    for before, after in zip(old, new, strict=True):
        if parent.setdefault(int(before), int(after)) != after:
            raise ValueError('Grow split a protected source component')
    reg = dict(zip(map(int, charts), map(int, new), strict=True))
    return {reg[c] for c in under} | {parent[k] for k in broken}


def regressions(before, after, candidates):
    cases = screen_contacts(json.loads(candidates.read_bytes()))
    pts = np.array([p for case in cases for p in case['pairs']]).reshape(-1, 3)
    old = project(before, pts, 0.002)
    new = project(after, pts, 0.002)
    i = 0
    regress = []
    for pre, post in zip(assess(cases, pts, old), assess(cases, pts, new), strict=True):
        missed = {f['witness'] for f in pre['failures']}
        for fail in post['failures']:
            if fail['witness'] not in missed:
                regress.append(dict(region=int(old[i + 2 * fail['witness']][0]), name=pre['name'], **fail))
        i += 2 * pre['checked']
    return regress


def emit(before, after, out, candidates):
    old = source(before)
    new = source(after)
    mesh, table, xyz, _, _, prev = old
    following = new[5]
    for field in ['id', 'v0', 'v1']:
        if not np.array_equal(table[field], new[1][field]):
            raise ValueError('Source chart identities changed')
    for k in range(0, len(xyz), 2_000_000):
        if not np.array_equal(xyz[k : k + 2_000_000], new[2][k : k + 2_000_000]):
            raise ValueError('Source vertex positions changed')
    for postfix in ('chart', 'source_vertex', 'cube'):
        name = 'stage6_repaired_' + postfix + '.i32'
        a = np.memmap(before / name, 'i4', 'r')
        b = np.memmap(after / name, 'i4', 'r')
        if len(a) != len(xyz) or not np.array_equal(a, b):
            raise ValueError('Source mapping changed')
    probe = json.loads(candidates.read_bytes())
    src = audit(before, probe['axis'], probe['plane'])
    grown = audit(after, probe['axis'], probe['plane'])
    if src['under_90'] or src['invalid'] or grown['invalid']:
        raise ValueError('Invalid source geometry')
    lost = regressions(before, after, candidates)
    rollback = rollback_groups(prev, following, table['id'], grown['under_90'], [r['region'] for r in lost])
    keep = ~np.isin(following, list(rollback))
    # Independent protected regions are spaced apart, never re-fitted in UV.
    _, labels = np.unique(np.where(keep, following, prev + following.max() + 1), return_inverse=True)
    labels = labels.ravel()
    result = table.copy()
    result[keep] = new[1][keep]
    nf = result['f1'] - result['f0']
    result['f1'] = np.cumsum(nf)
    result['f0'] = result['f1'] - nf
    lo = np.full(labels.max() + 1, np.inf)
    hi = np.full(labels.max() + 1, -np.inf)
    np.minimum.at(lo, labels, result['uvlo'][:, 0])
    np.maximum.at(hi, labels, result['uvhi'][:, 0])
    dx = (np.r_[0.0, np.cumsum((hi - lo + 16.0)[:-1])] + 8.0 - lo)[labels]
    result['uvlo'][:, 0] += dx
    result['uvhi'][:, 0] += dx
    out.mkdir(parents=True, exist_ok=False)
    dest = out / mesh.name
    with mesh.open('rb') as stream:
        header = bytearray(stream.read(64))
    count = int(nf.sum())
    header[32:40] = count.to_bytes(8, 'little')
    with dest.open('xb') as f:
        f.write(header)
        xyz.tofile(f)
        for i, t in enumerate(result):
            uv = (new if keep[i] else old)[3][int(t['v0']) : int(t['v1'])].copy()
            uv[:, 0] += dx[i]
            uv.tofile(f)
        for i, use in enumerate(keep):
            s = new if use else old
            row = s[1][i]
            s[4][int(row['f0']) : int(row['f1'])].tofile(f)
    for name in ['stage6_repaired_' + n + '.i32' for n in ('chart', 'source_vertex', 'cube')]:
        shutil.copyfile(before / name, out / name)
    with (out / 'region_pack.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chart', 'protected_region', 'source', 'input_region', 'shift_u'])
        for i, c in enumerate(result['id']):
            writer.writerow(
                [c, labels[i], 'fit' if keep[i] else 'assembly', following[i] if keep[i] else prev[i], dx[i]]
            )
    raw = INDEX.pack(
        b'VMCHIDX1',
        1,
        3,
        len(xyz),
        count,
        dest.stat().st_size,
        len(xyz) * 4,
        int(dest.stat().st_mtime),
        len(table),
    )
    Path(str(dest) + '.chartidx').write_bytes(raw + result.tobytes())
    checked = audit(out, probe['axis'], probe['plane'])
    if checked['under_90'] or checked['invalid'] or regressions(before, out, candidates):
        raise ValueError('Final metric or seam regression')
    report = {
        'schema': 'source-region-selection-v1',
        'assembly': src,
        'growth': grown,
        'review': checked,
        'regressions': lost,
        'rollback': sorted(rollback),
        'retained_joins': src['regions'] - checked['regions'],
    }
    (out / 'source_join_selection.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assembly', type=Path)
    parser.add_argument('growth', type=Path)
    parser.add_argument('candidates', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(emit(args.assembly, args.growth, args.out, args.candidates)['review'])
