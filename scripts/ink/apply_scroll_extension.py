"""Publish scanner-supported additions without changing an existing comparison pixel."""

import argparse
import copy
import json
import uuid
from pathlib import Path

import numpy as np
import recover_scroll_comparison as recovery
import scan_surface_extension as scan
import scroll_comparison as sc
import tifffile


def load(parent, inputs, selection, directory):
    proof = sc.read(inputs)
    fit = sc.read(selection)
    if (
        'extension' in parent
        or not proof['additions']
        or proof['base'] != parent['verification']['native_rgb_tile_sha256']
        or proof['model'] != parent['base_sha256']
        or proof['layout'] != recovery.sha(selection)
        or fit['review']['under_90']
        or fit['review']['invalid']
    ):
        raise ValueError('Extension source, geometry or model changed')
    plane = fit['review']['plane']
    axis = 'ZYX'.index(fit['review']['axis'])
    rows = []
    images = {}
    groups = set()
    ids = {p['id'] for p in parent['pieces']}
    with tifffile.TiffFile(directory / parent['tiff']) as tif:
        for info in proof['additions']:
            pid = info['piece']
            group = info['region']
            if group in groups or pid in images or pid not in ids:
                raise ValueError('Duplicate or unknown extension')
            groups.add(group)
            x, y = info['origin']
            h, w = info['shape']
            if min(x, y) < 0 or x + w > parent['width'] or y + h > parent['height'] or info['p95'] > 3:
                raise ValueError('Out of bounds or misregistered surface')
            data = inputs.parent / f'{pid}.npz'
            codes = inputs.parent / f'{pid}.bin'
            if recovery.sha(data) != info['input_sha256'] or recovery.sha(codes) != info['output_sha256']:
                raise ValueError('Changed native projection')
            image = np.fromfile(codes, '<u2').reshape(h, w)
            with np.load(data) as raster:
                depth = raster['xyz'][:, :, axis]
                raw = raster['raw']
                native = raster['reference']
                old = scan.crop(tif.pages[0], x, y, w, h)
                side, similar, n = scan.reader_direction(raw, native, raster['inside'] & (depth < plane - 7))
                valid, contact = scan.admissible(old, native, raw, depth > plane)
                if (
                    not np.array_equal(old, raster['old'])
                    or side != info['reverse']
                    or n != info['controls']
                    or not np.allclose(similar, info['correlations'])
                    or max(contact, default=0) != info['contact']
                    or not np.array_equal(valid, image != 0)
                    or int(valid.sum()) != info['area']
                    or not valid.any()
                    or image.max() > 0x3C01
                ):
                    raise ValueError('Mismatch in CT support or pixel mask')
            rows.append({'id': pid, 'source': [0, 0, w, h], 'x': x, 'y': y, 'area': info['area']})
            images[pid] = image
    return proof, rows, images


def score(parent, rows, images):
    measure = copy.deepcopy(parent['recovery']['coverage'])
    width = measure['native_row_width']
    added = np.zeros(parent['width'], 'i8')
    for row in rows:
        im = images[row['id']]
        x = row['x']
        added[x : x + im.shape[1]] += np.count_nonzero(im, axis=0)
    for row, delta in zip(
        measure['rows'], np.add.reduceat(added, np.arange(0, len(added), width)), strict=True
    ):
        row['extension'] = int(delta)
        row['surface'] += int(delta)
        size = row['width'] * parent['height']
        row['canvas_fraction'] = row['surface'] / size
        row['missing_to_exceed_53'] = max(0, size * 53 // 100 + 1 - row['surface'])
    return measure


def publish(manifest, inputs, selection, target, folded):
    doc = sc.read(manifest)
    proof, rows, images = load(doc, inputs, selection, manifest.parent)
    paths = target, target.with_suffix('.png'), target.with_suffix('.json')
    if target.suffix.lower() not in ('.tif', '.tiff') or any(f.exists() for f in paths):
        raise ValueError('Use a fresh TIFF filename')
    tag = uuid.uuid4().hex
    pending, png, record = [p.with_name(f'.{p.stem}-{tag}{p.suffix}') for p in paths]
    before = doc['verification']
    meta = {k: doc[k] for k in ('schema', 'sheet', 'base_sha256', 'voxel_um', 'levels', 'source')}
    meta.update(
        layout='Fixed winding comparison with measured local extensions. See placement manifest.',
        placements=paths[2].name,
    )
    shape = doc['height'], doc['width']
    with sc.selftest_scratch.scratch('rim_export', root=target.parent) as temp:
        tiles = recovery.composite(manifest.parent / doc['tiff'], doc, rows, images)
        digest = sc.write_pyramid(pending, png, shape, tiles, temp, meta)
    extra = sum(r['area'] for r in rows)
    result = sc.verify(pending, shape, before['verified_pixels'] + extra, digest)
    result.update(
        source_pixels=before['source_pixels'] + extra, tinted_hole_pixels=before['tinted_hole_pixels']
    )
    measure = score(doc, rows, images)
    if sum(r['surface'] for r in measure['rows']) != result['source_pixels']:
        raise ValueError('Extension counts disagree with native masks')
    doc.update(
        meta,
        tiff=target.name,
        preview=paths[1].name,
        bytes=pending.stat().st_size,
        verification=result,
        extension={
            'parent': str(manifest.resolve()),
            'parent_sha256': recovery.sha(manifest),
            'inputs': str(inputs.resolve()),
            'selection': str(selection.resolve()),
            'coverage': measure,
            'source_pixels': extra,
            'proof': proof,
        },
    )
    record.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n')
    for a, b in zip((pending, png, record), paths, strict=True):
        a.replace(b)
    print(f'[orch] status Verified {extra:,} native additions beyond the old cut', flush=True)
    if folded:
        sc.scaled_copy(target, downsample=4, row_width=8192, target=folded)


def verify(report, tiff):
    """Rebuild the expected full native image and compare every pixel to the decoded file."""
    spec = report['extension']
    manifest = Path(spec['parent'])
    parent = sc.read(manifest)
    if recovery.sha(manifest) != spec['parent_sha256'] or any(
        report[k] != v
        for k, v in parent.items()
        if k not in ('tiff', 'preview', 'placements', 'bytes', 'verification', 'layout')
    ):
        raise ValueError('Comparison changed outside its extensions')
    proof, rows, images = load(parent, Path(spec['inputs']), Path(spec['selection']), manifest.parent)
    if proof != spec['proof'] or score(parent, rows, images) != spec['coverage']:
        raise ValueError('Extension replay failed')
    extra = sum(row['area'] for row in rows)
    if (
        spec['source_pixels'] != extra
        or parent['verification']['source_pixels'] + extra != report['verification']['source_pixels']
        or parent['verification']['tinted_hole_pixels'] != report['verification']['tinted_hole_pixels']
    ):
        raise ValueError('Wrong measured area')
    expected = recovery.composite(manifest.parent / parent['tiff'], parent, rows, images)
    with tifffile.TiffFile(tiff) as f:
        for (y, x, image), (tile, (_, _, yy, xx, _), _) in zip(
            expected, f.pages[0].segments(maxworkers=4), strict=True
        ):
            h, w = image.shape[:2]
            if (y, x) != (yy, xx) or not np.array_equal(image, tile[0, :h, :w]):
                raise ValueError(f'Extension pixel mismatch at {x},{y}')
    return parent, manifest.parent / parent['tiff'], extra


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'inputs', 'selection', 'target']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--folded', type=Path)
    args = parser.parse_args()
    publish(args.manifest, args.inputs, args.selection, args.target, args.folded)
