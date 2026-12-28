"""Measure depth conflicts at retained contacts and the excluded crossings.

The contact and overlap populations are deliberately separate. Two samples
that land on one comparison cell need not represent the same CT layer.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scroll_comparison as sc
import scroll_comparison_insert as ins
import scroll_contact_layout as contact
import scroll_patch_registration as reg
from make_scroll_contact_cases import inside, overlap_distances
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def samples(p, main, field, masks, retained, markers, limit):
    """Return opposing CT cells at the surviving seam and at obstructed locations."""
    if limit < 1:
        raise ValueError('Expected a positive sample count')
    l, t, r, b = p['source']['source']
    a, u, c, d = main['source']
    shift = np.asarray(p['origin']) - [main['x'], main['y']]
    left, right = contact.paired_cells(p, markers, main)
    y, x = np.nonzero(retained >= 0)
    observed = retained[y, x]
    tree = cKDTree(np.column_stack((3 * (observed % (r - l)), 3 * (observed // (r - l)), x, y)))
    keep = tree.query(np.column_stack((left * 3, right)))[0] <= 12
    if int(keep.sum()) != p['paired_after']:
        raise ValueError('Wrong retained contact count')
    edge = np.stack((left[keep] + [l, t], right[keep] + shift + [a, u]), axis=1)
    index = reg.raster(retained.shape, p['matrix'], p['origin'], field, p['grid_step'], (b - t, r - l))
    if not np.array_equal(index[y, x], observed):
        raise ValueError('Changed source projection')
    # Restrict overlap checks to connected parts with actual visible pixels.
    label, _ = ndi.label(masks[t:b, l:r] != 0, np.ones((3, 3), bool))
    ids = label.ravel()[observed]
    if ids.min() <= 0:
        raise ValueError('Missing measured source')
    y, x = np.nonzero((index >= 0) & np.isin(label.ravel()[index], np.unique(ids)))
    bank = np.column_stack([x, y]) + shift
    occupied = inside(masks[u:d, a:c], bank)
    v = index[y[occupied], x[occupied]]
    conflicts = np.stack(
        (np.column_stack((v % (r - l), v // (r - l))) + [l, t], bank[occupied] + [a, u]), axis=1
    )
    for name, points in [('edge', edge), ('overlap', conflicts)]:
        n = len(points)
        # Even spacing through a reproducible scan in y then x.
        if n > limit:
            sort = np.lexsort((points[:, 1, 0], points[:, 1, 1]))
            points = points[sort[np.floor((np.arange(limit) + 0.5) * n / limit).astype(int)]]
        yield name, n, points


def measure(distance, depth, cos):
    valid = np.isfinite(depth) & np.isfinite(distance) & np.isfinite(cos)
    close = valid & contact.close_banks(distance, depth, cos)
    step = valid & (depth > 4) & (cos >= 0.91)

    def quant(z):
        return np.percentile(z[valid], [10, 50, 90]).tolist() if valid.any() else None

    return {
        'sampled': len(distance),
        'resolved': int(valid.sum()),
        'unresolved': int((~valid).sum()),
        'close': int(close.sum()),
        'parallel_step': int(step.sum()),
        'other': int((valid & ~(close | step)).sum()),
        'separation': quant(distance),
        'normal_gap': quant(depth),
        'abs_cosine': quant(cos),
    }


def audit(manifest, directory, workspace, output, limit=160):
    doc = sc.read(manifest)
    table = sc.read(directory / 'recovered/selection.json')
    if table['inputs']['manifest'] != contact.rec.sha(manifest):
        raise ValueError('Wrong base comparison')
    masks = ins.source_masks(doc, workspace)
    anchors = {p['id']: p for p in doc['pieces']}
    markers = dict(np.load(directory / 'profiles.npz'))
    parts = []
    info = []
    cursor = 0
    with np.load(directory / 'recovered/indices.npz') as kept, np.load(directory / 'fields.npz') as fields:
        for p in table['selected']:
            key = str(p['id'])
            row = {
                k: p[k]
                for k in ('id', 'base', 'distinct', 'paired_after', 'base_contact', 'mapped', 'ct_median')
            }
            info.append(row)
            for name, total, points in samples(
                p, anchors[p['base']], fields[key], masks, kept[key], markers, limit
            ):
                row[name] = {'total': total, 'start': cursor, 'end': cursor + len(points)}
                parts.append(points)
                cursor += len(points)
    uv = np.concatenate(parts)
    print('[orch] status Measuring', len(uv), 'pairs on original source triangles', flush=True)
    xyz, distance, depth, cos = overlap_distances(Path(doc['layout_directory']), uv)
    for row in info:
        for name in ('edge', 'overlap'):
            item = row[name]
            s = slice(item['start'], item['end'])
            item.update(measure(distance[s], depth[s], cos[s]))
    report = {
        'schema': 'comparison-bank-review-v1',
        'manifest_sha256': contact.rec.sha(manifest),
        'selection_sha256': contact.rec.sha(directory / 'recovered/selection.json'),
        'sample_limit': limit,
        'quantiles': ['p10', 'p50', 'p90'],
        'rows': info,
    }
    np.savez_compressed(output.with_suffix('.npz'), uv=uv, zyx=xyz, distance=distance, depth=depth, cos=cos)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for name in ['edge', 'overlap']:
        print(
            name,
            {
                k: sum(p[name][k] for p in info)
                for k in ['total', 'sampled', 'resolved', 'close', 'parallel_step']
            },
            flush=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'directory', 'workspace', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--limit', type=int, default=160)
    audit(**vars(parser.parse_args()))
