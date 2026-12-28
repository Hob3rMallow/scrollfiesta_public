"""Export provisional measured contact witnesses for check_assembly_seams.py.

Take opposite interior samples beside surviving paired CT profiles. A hypothesis
is useful for regression triage, but is not an approved join by itself.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scroll_comparison as sc
import scroll_comparison_insert as ins
import scroll_contact_layout as contact
import scroll_patch_registration as reg
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from trailfill_guard import chart_index, mesh_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assemble'))
import check_assembly_seams as seams


def _many_faces(queries, ids, faces, xyz, uv, result, normals, multiple):
    """Look up triangle bounds in the local query tree for dense mask audits."""
    tree = cKDTree(queries[ids])
    for start in range(0, len(faces), 4096):
        part = faces[start : start + 4096]
        tri = uv[part]
        low = tri.min(1) - 1.0e-8
        high = tri.max(1) + 1.0e-8
        radius = 0.5 * (high - low).max(1)
        near = tree.query_ball_point(0.5 * (low + high), radius + 1.0e-8, p=np.inf)
        counts = np.fromiter(map(len, near), dtype=np.int64, count=len(part))
        if not counts.any():
            continue
        i = ids[np.concatenate([q for q in near if q])]
        j = np.repeat(np.arange(len(part)), counts)
        valid = ((queries[i] >= low[j]) & (queries[i] <= high[j])).all(1)
        i, j = i[valid], j[valid]
        if not len(i):
            continue
        a, b, c = tri[j].transpose(1, 0, 2)
        u, v, p = b - a, c - a, queries[i] - a

        def cross(x, y):
            return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

        det = cross(u, v)
        valid = np.abs(det) >= 1.0e-9
        s = cross(p, v)[valid] / det[valid]
        t = cross(u, p)[valid] / det[valid]
        i, j = i[valid], j[valid]
        weights = np.column_stack([1.0 - s - t, s, t])
        hit = (weights >= -1.0e-7).all(1)
        if not hit.any():
            continue
        # Handle duplicate hits in original face order. Even one differing
        # prediction at a shared UV point disqualifies that reader cell.
        i = i[hit]
        triangle = xyz[part[j[hit]]]
        point = np.einsum('ij,ijk->ik', weights[hit], triangle)
        order = np.argsort(i, kind='stable')
        idx = i[order]
        first = np.r_[True, np.diff(idx) != 0]
        prev = np.roll(point[order], 1, axis=0)
        prev[first] = result[idx[first]]
        disagree = np.linalg.norm(point[order] - prev, axis=1) > 0.01
        multiple[idx[disagree]] = True
        take = order[np.r_[first[1:], True]]
        result[i[take]] = point[take]
        if normals is not None:
            a, b, c = triangle[take].transpose(1, 0, 2)
            n = np.cross(b - a, c - a)
            length = np.linalg.norm(n, axis=1)
            normals[i[take]] = n / np.where(length > 1.0e-8, length, np.nan)[:, None]


def lift(layout, queries, *, with_normals=False, dense=False):
    """Barycentrically lift reader cell centres on actual source triangles."""
    mesh, rows, _, _ = chart_index(layout)
    nv, nf, vo, uo, fo = mesh_info(mesh)
    xyz = np.memmap(mesh, '<f4', 'r', vo, (nv, 3))
    uv = np.memmap(mesh, '<f8', 'r', uo, (nv, 2))
    tri = np.memmap(mesh, '<i4', 'r', fo, (nf, 3))
    tree = cKDTree(queries)
    result = np.full((len(queries), 3), np.nan)
    normals = np.full_like(result, np.nan) if with_normals else None
    multiple = np.zeros(len(queries), bool)
    for start in range(0, len(rows), 32768):
        chunk = rows[start : start + 32768]
        lo, hi = chunk['uvlo'], chunk['uvhi']
        groups = tree.query_ball_point((lo + hi) * 0.5, (hi - lo).max(1) * 0.5 + 0.001, p=np.inf)
        for row, ids in zip(chunk, groups, strict=True):
            if not ids:
                continue
            q = queries[ids]
            valid = ((q >= row['uvlo'] - 0.001) & (q <= row['uvhi'] + 0.001)).all(1)
            if not valid.any():
                continue
            faces = tri[int(row['f0']) : int(row['f1'])]
            if dense and valid.sum() >= 8:
                _many_faces(queries, np.asarray(ids)[valid], faces, xyz, uv, result, normals, multiple)
                continue
            bounds = uv[faces]
            low = bounds.min(1) - 1.0e-8
            high = bounds.max(1) + 1.0e-8
            for i in np.asarray(ids)[valid]:
                pts = queries[i]
                ix = np.flatnonzero(((low <= pts) & (high >= pts)).all(1))
                for j in ix:
                    a, b, c = bounds[j]
                    mat = np.column_stack((b - a, c - a))
                    if abs(np.linalg.det(mat)) < 1.0e-9:
                        continue
                    v, w = np.linalg.solve(mat, pts - a)
                    if min(1.0 - v - w, v, w) < -1.0e-7:
                        continue
                    triangle = xyz[faces[j]]
                    value = np.array([1.0 - v - w, v, w]) @ triangle
                    if np.isfinite(result[i]).all() and np.linalg.norm(value - result[i]) > 0.01:
                        multiple[i] = True
                    result[i] = value
                    if with_normals:
                        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                        length = np.linalg.norm(normal)
                        normals[i] = normal / length if length > 1e-8 else np.nan
    result[multiple] = np.nan
    if with_normals:
        normals[multiple] = np.nan
        return result, normals
    return result


def overlap_distances(layout, cells):
    """Measure the physical disagreement of two source pixels on one output cell.

    Missing or ambiguous faces stay unmeasured. The larger of the two
    normal projections helps distinguish tangential error from a depth step.
    """
    if cells.ndim != 3 or cells.shape[1:] != (2, 2):
        raise ValueError('Expected pairs of source coordinates')
    xyz, normals = lift(layout, cells.reshape(-1, 2) + 0.5, with_normals=True)
    xyz = xyz.reshape(-1, 2, 3)
    normals = normals.reshape(-1, 2, 3)
    delta = xyz[:, 1] - xyz[:, 0]
    depth = np.abs(np.einsum('ijk,ik->ij', normals, delta))
    alignment = np.abs(np.einsum('ij,ij->i', normals[:, 0], normals[:, 1]))
    return xyz, np.linalg.norm(delta, axis=1), depth.max(axis=1), alignment


def inside(mask, cells):
    y, x = cells.T[::-1]
    return (
        (x >= 0)
        & (y >= 0)
        & (x < mask.shape[1])
        & (y < mask.shape[0])
        & (mask[y.clip(0, mask.shape[0] - 1), x.clip(0, mask.shape[1] - 1)] != 0)
    )


def shoulders(index, width, parent_mask, left, right, offset, rotation):
    """A pair must remain on opposite material banks and have measured backing."""
    y, x = np.nonzero(index >= 0)
    flat = index[y, x]
    tree = cKDTree(np.column_stack((3 * (flat % width), 3 * (flat // width), x, y)))
    d, _ = tree.query(np.column_stack((left * 3, right)))
    keep = np.flatnonzero(d <= 12)
    theta = np.arange(24) * (np.pi / 12)
    steps = np.rint(10 * np.column_stack((np.cos(theta), np.sin(theta)))).astype(int)
    depth = ndi.distance_transform_edt(index >= 0)
    chosen = []
    for j in keep:
        if any(np.linalg.norm(left[j] - l) < 16 for l, r in chosen):
            continue
        targets = left[j] + np.rint(steps @ rotation).astype(int)
        dist, ix = tree.query(np.column_stack((3 * targets, right[j] + steps)))
        actual = flat[ix]
        src = np.column_stack((actual % width, actual // width))
        bank = right[j] - steps + offset
        ok = (dist <= 12) & (depth[y[ix], x[ix]] >= 3)
        for delta in [(0, 0), (0, 2), (2, 0), (0, -2), (-2, 0)]:
            ok &= inside(parent_mask, bank + delta)
        if not ok.any():
            continue
        k = np.argmin(np.where(ok, dist, np.inf))
        chosen.append((src[k], bank[k]))
        if len(chosen) >= 10:
            break
    return chosen


def main_contacts(row, samples, anchor):
    """Keep the CT witnesses local to one proposed source / anchor pair."""
    take = (samples['p'] == row['id']) & (samples['r'] == row['base'])
    local = {k: samples[k][take] for k in ('p', 'r', 'left', 'right', 'x', 'y')}
    return contact.paired_cells(row, local, anchor)


def main_projections(directory, main, masks, samples):
    """Test pairs in isolation, even if moving a whole piece would overwrite others.

    Only the two original masks participate. The projection is a local frame
    for finding witnesses, never an instruction to erase or render a piece.
    """
    positions = [row for row in sc.read(directory / 'positions.json') if not row['veto']]
    unique = {(row['id'], row['base']) for row in positions}
    if len(unique) != len(positions):
        raise ValueError('Duplicate source and anchor fit')
    occurrences = Counter(row['id'] for row in positions)
    with np.load(directory / 'position_fields.npz') as fields:
        for row in positions:
            source, anchor = main[row['id']], main[row['base']]
            if source['turn'] != 'none' or anchor['turn'] != 'none':
                continue
            l, t, r, b = source['source']
            a, c, d, e = anchor['source']
            key = f'{row["id"]}_{row["base"]}'
            if key not in fields and occurrences[row['id']] == 1:
                key = str(row['id'])
            grid = fields[key]
            step = row['grid_step']
            mat = reg.check_rigid(row['matrix'])
            if np.linalg.det(mat[:, :2]) < 0 or reg.corner_bound(grid, step) > 0.0850001:
                raise ValueError('Invalid contact fit')
            index = reg.raster(tuple(row['shape']), mat, row['origin'], grid, step, (b - t, r - l))
            valid = index >= 0
            y, x = np.nonzero(valid)
            targets = np.column_stack((x, y)) + row['origin'] - [anchor['x'], anchor['y']]
            live = (masks[t:b, l:r].ravel()[index[valid]] != 0) & ~inside(masks[c:e, a:d], targets)
            index[y[~live], x[~live]] = -1
            p = dict(row, source=source)
            left, right = main_contacts(p, samples, anchor)
            keep, n, _ = contact.support(index, r - l, left, right)
            if n >= 5:
                index[~keep] = -1
                yield dict(p, paired_after=n), index


def prepare(manifest, directory, workspace, output, moves=None, main_pairs=False):
    doc = sc.read(manifest)
    main = {r['id']: r for r in doc['pieces']}
    tray = {r['id']: r for r in doc['recovery']['pieces']}
    samples = dict(np.load(directory / 'profiles.npz'))
    raw = ins.source_masks(doc, workspace)

    def retained():
        proof = sc.read(directory / 'recovered/selection.json')
        if proof['inputs']['manifest'] != contact.rec.sha(manifest):
            raise ValueError('Changed base comparison')
        with np.load(directory / 'recovered/indices.npz') as data:
            for row in proof['selected']:
                yield row, data[str(row['id'])]
        if moves:
            for row in sc.read(moves):
                i = row['id']
                p = tray[i]
                l, t, r, b = p['source']
                image = np.fromfile(
                    Path(doc['recovery']['prediction_cache']) / 'predicted' / f'{i}.bin', '<u2'
                ).reshape(b - t, r - l)
                old, _ = contact.realignment(p, image, row, samples, main[row['base']])
                y, x = np.nonzero(old)
                dest = (
                    contact.rigid_cells(np.column_stack((x, y)), row['matrix'], row['pivot']) - row['origin']
                )
                index = np.full(tuple(dest.max(0)[::-1] + 1), -1, 'i4')
                index[dest[:, 1], dest[:, 0]] = y * (r - l) + x
                yield dict(row, source=p, paired_after=row['pairs']), index

    pairs, owners, proposals = [], [], []
    projections = main_projections(directory, main, raw, samples) if main_pairs else retained()
    for row, index in projections:
        proposals.append(row)
        anchor = main[row['base']]
        get_contacts = main_contacts if main_pairs else contact.paired_cells
        left, right = get_contacts(row, samples, anchor)
        a, b, c, d = anchor['source']
        x0, y0, x1, _ = row['source']['source']
        offset = np.asarray(row['origin']) - [anchor['x'], anchor['y']]
        choice = shoulders(
            index, x1 - x0, raw[b:d, a:c], left, right, offset, reg.check_rigid(row['matrix'])[:, :2]
        )
        for source, target in choice:
            pairs.append([source + [x0, y0], target + [a, b]])
            owners.append(len(proposals) - 1)
    if not pairs:
        raise ValueError('No supported witness pairs')
    print('[orch] status Lifting', len(pairs), 'opposing contact samples', flush=True)
    layout = Path(doc['layout_directory'])
    points = lift(layout, np.array(pairs).reshape(-1, 2) + 0.5).reshape(-1, 2, 3)
    cases = []
    for proposal, row in enumerate(proposals):
        i = row['id']
        selected = points[np.asarray(owners) == proposal]
        length = np.linalg.norm(selected[:, 0] - selected[:, 1], axis=1)
        chosen = selected[(length >= 16) & (length <= 24)]
        if len(chosen) < 3:
            continue
        cases.append(
            {
                'name': f'reader {i} to {row["base"]}',
                'expect': 'continuous',
                'pairs': chosen.tolist(),
                'source_id': i,
                'anchor_id': row['base'],
                'grow_verdict': row['history'],
                'surviving_ct_pairs': row['paired_after'],
                'ct_median': row['ct_median'],
            }
        )
    if not cases:
        raise ValueError('No resolved witnesses')
    catalog = {
        'schema': 'assembly-seam-cases-v1',
        'scroll': doc['sheet'].split('_')[0],
        'source': (
            'Provisional main-piece contacts tested in isolation. No moves applied. Require independent review.'
            if main_pairs
            else 'Review hypotheses from retained reader contacts. Require independent review before promotion.'
        ),
        'manifest_sha256': contact.rec.sha(manifest),
        'cases': cases,
    }
    output.write_text(json.dumps(catalog, indent=2, allow_nan=False) + '\n')
    print('[orch] status Replaying', len(cases), 'hypotheses on the original mesh', flush=True)
    result = seams.run(output, layout)
    output.with_suffix('.replay.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(
        '[orch] status',
        sum(bool(r['failures']) for r in result['cases']),
        'cases still unresolved in the original review',
        flush=True,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'directory', 'workspace', 'output'):
        parser.add_argument(name, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--moves', type=Path)
    group.add_argument('--main-pairs', action='store_true', help='Probe deferred main fits independently')
    prepare(**vars(parser.parse_args()))
