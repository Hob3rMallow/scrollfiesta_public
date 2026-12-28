"""Register an audited source-only boundary review and predict ink on attached CT.

Run 'register' (CPU), then 'joint' (reader GPU), using the same new cache.
The manifest is the base comparison with recovered tray material. The
review comes from retain_boundary_joins.py. Its CT catalog is the output
of trace_seam_ct.py --supported-out against the same grid.
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import recover_scroll_comparison as rec
import register_scroll_extension as registration
import scan_surface_extension as fit
import scroll_comparison as sc
import scroll_comparison_insert as insert
import tifffile
import trace_seam_ct as ct
from retain_boundary_joins import source


def depth_stack(scan, pos, normal):
    """Group sample requests by scanner chunk to keep interpolation windows small."""
    active = np.isfinite(pos).all(2)
    data = np.zeros((21, *active.shape), 'u1')
    points = pos[active]
    normals = normal[active]
    if not len(points):
        return data
    chunks = np.floor(points / 128).astype(int)
    order = np.lexsort(chunks.T[::-1])
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(chunks[order], axis=0), axis=1)) + 1, len(order)]
    output = np.zeros((21, len(points)), 'u1')
    for start, end in itertools.pairwise(edges):
        for begin in range(start, end, 20000):
            ix = order[begin : min(end, begin + 20000)]
            request = points[ix] + np.arange(-10, 11)[:, None, None] * normals[ix]
            output[:, ix] = np.nan_to_num(scan.sample(request)).round().astype('u1')
    data[:, active] = output
    return data


def reference(p, vol, l, t, w, h):
    """Read the old depth stack in the same orientation as the comparison."""
    x, y, r, b = p.source
    a, c = max(l - p.x, 0), max(t - p.y, 0)
    right, bottom = min(l - p.x + w, p.w), min(t - p.y + h, p.h)
    native = np.zeros((21, h, w), 'u1')
    if a >= right or c >= bottom:
        return native
    lr = p.turn in ('rot180', 'flip_lr')
    ud = p.turn in ('rot180', 'flip_ud')
    left, end = (r - right, r - a) if lr else (x + a, x + right)
    top, stop = (b - bottom, b - c) if ud else (y + c, y + bottom)
    original = vol[:, top:stop, left:end]
    ox, oy = p.x + a - l, p.y + c - t
    native[:, oy : oy + bottom - c, ox : ox + right - a] = sc.orient(
        original.transpose(1, 2, 0), p.turn
    ).transpose(2, 0, 1)
    return native


def render(args, doc, records, layout):
    import readerv2_annotate as reader

    cache = args.cache
    ws = args.workspace
    name = doc['pieces'][0]['fragments'][0]['region']
    reg = next(r for r in sc.read(ws / 'workspace.json')['regions'] if r['name'] == name)
    entry = sc.read(ws / reg['dir'] / 'region.json')
    vol = reader.open_volume(entry)
    if (
        vol.shape[0] != 21
        or entry['centre'] != 10
        or entry['sheet'] != doc['sheet']
        or entry['checks']['base_sha256'] != doc['base_sha256']
        or entry.get('model_sampling')
        or entry['checks'].get('base_sheet_colour_mask')
    ):
        raise ValueError('Unsupported reader input')
    scan = ct.Scan(args.staged / 'raw.zarr/0', sc.read(args.staged / 'staged.json'))
    axis = np.loadtxt(doc['axis'], delimiter=',', skiprows=1)
    _, tab, v, u, f, regions = source(args.review)
    by_id = {p['id']: insert.piece(p) for p in doc['pieces'] + doc['recovery']['pieces']}
    plane = layout['review']['plane']
    rejected = []
    proposed = []
    for row in records['regions']:
        candidates = [a for a in row['anchors'] if a['usable']]
        if len(candidates) != 1 or row['comparisons']:
            rejected.append([row['region'], 'no unique anchor'])
            continue
        proposed.append((row['region'], candidates[0]))
    multiplicity = Counter(a['id'] for _, a in proposed)
    registered = []
    with tifffile.TiffFile(args.manifest.parent / doc['tiff']) as tif:
        for g, a in proposed:
            i = a['id']
            p = by_id[i]
            if multiplicity[i] > 1:
                rejected.append([g, 'multiple independent fits to one piece'])
                continue
            indices = np.flatnonzero(regions == g)
            faces = np.concatenate([f[int(tab['f0'][j]) : int(tab['f1'][j])] for j in indices])
            ids, inverse = np.unique(faces, return_inverse=True)
            target = u[ids] @ a['matrix'] + a['offset']
            size = np.ceil(target.max(0)) - np.floor(target.min(0))
            if (
                size.min() < 128
                or np.prod(size) > 30000000
                or (target.min(0) < 0).any()
                or (target.max(0) > [doc['width'], doc['height']]).any()
            ):
                rejected.append([g, 'extent outside single reader evaluation'])
                continue
            l, t, pos, ns, overlaps = fit.sample_grid(inverse.reshape(faces.shape), v[ids], target, axis)
            h, w = pos.shape[:2]
            old = fit.crop(tif.pages[0], l, t, w, h)
            native = reference(p, vol, l, t, w, h)
            data = depth_stack(scan, pos, ns)
            valid = np.isfinite(pos).all(2)
            high = pos[:, :, 1] > plane
            try:
                reverse, corr, n = fit.reader_direction(data, native, valid & (pos[:, :, 1] < plane - 7))
            except ValueError as e:
                rejected.append([g, str(e)])
                continue
            if getattr(args, 'legacy_clipped', False):
                allow, rims = fit.admissible(old, native, data, high)
                contact = max(rims, default=0)
            else:
                from extension_seam import attached

                # The old canvas can overlap an unrelated neighbour. The layout
                # must make space for the full CT component or withhold it.
                allow, contact = attached(native.any(0), data.min(0) > 0, high)
            if not allow.any():
                rejected.append([g, 'no attached complete pixels'])
                continue
            target = cache / f'{i}.npz'
            np.savez_compressed(target, old=old, raw=data, xyz=pos, reference=native, inside=valid, high=high)
            registered.append(
                {
                    'piece': i,
                    'region': g,
                    'area': int(allow.sum()),
                    'origin': [int(l), int(t)],
                    'shape': [h, w],
                    'controls': n,
                    'correlations': corr,
                    'reverse': reverse,
                    'p95': a['p95'],
                    'overlaps': overlaps,
                    'input_sha256': rec.sha(target),
                    'contact': contact,
                }
            )
            print('Registered', i, int(allow.sum()), 'pixels', flush=True)
    return registered, rejected


def register(args, doc):
    args.cache.mkdir(parents=True, exist_ok=True)
    selection = args.review / 'source_join_selection.json'
    layout = sc.read(selection)
    review = layout['review']
    if (
        review['axis'] != 'Y'
        or review['under_90']
        or review['invalid']
        or 'extension' in doc
        or 'recovery' not in doc
        or sc.read(args.catalog)['candidates_sha256']
        != sc.read(args.review / 'rim_screen.json')['cases_sha256']
    ):
        raise ValueError('Incompatible source audit or case catalog')
    geometry = sc.sample_mesh(doc['layout_directory'])
    records = registration.register(
        doc,
        args.review,
        args.catalog,
        insert.source_masks(doc, args.workspace),
        geometry,
        review['plane'],
        review['axis'],
    )
    (args.cache / 'registration.json').write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')
    accepted, rejected = render(args, doc, records, layout)
    data = {
        'base': doc['verification']['native_rgb_tile_sha256'],
        'model': doc['base_sha256'],
        'layout': rec.sha(selection),
        'additions': accepted,
        'rejected': rejected,
    }
    if not getattr(args, 'legacy_clipped', False):
        data['attachment'] = 'whole'
    (args.cache / 'scan.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print('Registered', len(accepted), 'regions. Held', len(rejected), 'for review.', flush=True)


def infer(args, doc):
    import readerv2_annotate as reader
    import torch

    d = args.cache
    spec = sc.read(d / 'scan.json')
    if spec.get('attachment') == 'whole' or not getattr(args, 'legacy_clipped', False):
        raise ValueError('Use joint for current fits. Clipped inference is reserved for legacy replay.')
    checkpoint = Path(sc.read(args.workspace / 'workspace.json')['checkpoint'])
    if (
        rec.sha(checkpoint) != doc['base_sha256']
        or spec['model'] != doc['base_sha256']
        or doc['verification']['native_rgb_tile_sha256'] != spec['base']
        or rec.sha(args.review / 'source_join_selection.json') != spec['layout']
    ):
        raise ValueError('Source identity changed')
    device = reader.gpu()
    model, _, _ = reader.F.load_model(checkpoint, device)
    model.eval()
    accepted = []
    boxes = []
    for row in sorted(spec['additions'], key=lambda r: (-r['area'], r['piece'])):
        i = row['piece']
        file = d / f'{i}.npz'
        if rec.sha(file) != row['input_sha256']:
            raise ValueError('Native samples changed')
        x, y = row['origin']
        h, w = row['shape']
        if any(x + w + 16 > a and x < c + 16 and y + h + 16 > b and y < e + 16 for a, b, c, e in boxes):
            spec['rejected'].append([row['region'], 'intersecting extension windows'])
            continue
        with np.load(file) as ar:
            data = ar['raw']
            native = ar['reference']
            allow, _ = fit.admissible(ar['old'], native, data, ar['high'])
            volume = data[::-1].copy() if row['reverse'] else data.copy()
            prior = native.any(0)
            volume[:, prior] = native[:, prior]
            valid = (ar['inside'] & (data[10] > 0)) | prior
        rect = [0, 0, w, h]
        with torch.no_grad():
            ink = reader.predict_crop(
                model, volume, [{'crop': rect, 'source': rect, 'piece': i}], rect, device, valid=valid
            )
        if not np.all((ink[allow] >= 0) & (ink[allow] <= 1)) or int(allow.sum()) != row['area']:
            raise ValueError('Invalid predictions or measured surface')
        codes = np.where(allow, ink.astype('<f2').view('<u2') + 1, 0).astype('<u2')
        target = d / f'{i}.bin'
        target.write_bytes(codes.tobytes())
        boxes.append((x, y, x + w, y + h))
        accepted.append(dict(**row, output_sha256=rec.sha(target)))
    spec['additions'] = accepted
    (d / 'ink.json').write_text(json.dumps(spec, indent=2, allow_nan=False) + '\n')
    print(
        '[orch] status',
        sum(r['area'] for r in accepted),
        'measured pixels on',
        len(accepted),
        'extensions',
        flush=True,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'joint', 'infer'))
    parser.add_argument(
        '--legacy-clipped', action='store_true', help='Reproduce the old fixed-layout experiment'
    )
    for field in ('manifest', 'review', 'staged', 'catalog', 'workspace', 'cache'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == 'joint':
        from joint_scroll_reader import run

        run(
            args.manifest,
            args.workspace,
            args.cache / 'scan.json',
            args.review / 'source_join_selection.json',
            args.cache / 'joint',
        )
    else:
        (register if args.action == 'register' else infer)(args, sc.read(args.manifest))
