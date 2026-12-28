"""Render measured, order-checked additions to an existing comparison.

Example
    python scripts/ink/recover_scroll_comparison.py base.json recovered.tif \
        --workspace path/to/workspace --cache work --folded quarter.tif

The base TIFF and placements stay immutable. Reuse prediction crops only
against their sealed ledger, checkpoint, native validity and crop digests.
No unmeasured holes contribute to any surface count.
"""

import argparse
import hashlib
import json
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
import scroll_comparison as sc
import scroll_comparison_insert as insert
import scroll_comparison_tray as tray
import tifffile


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def validate(report, ledger, rows):
    seen = {p['id'] for p in report['pieces']}
    origin = report['order']['scan_mid_y']
    g = report['gap']
    for row in rows:
        p = insert.piece(row)
        if not 0 <= p.id < len(ledger['piece_list']) or p.id in seen:
            raise ValueError(f'Unknown or duplicate ID {p.id}')
        seen.add(p.id)
        l, r, t, b, n, _, is_tray = ledger['piece_list'][p.id]
        if not is_tray or [l, t, r, b] != p.source or p.area != n or n <= 0:
            raise ValueError(f'Wrong source rectangle on {p.id}')
        if (
            p.votes < 32
            or not 0.99 <= p.agreement <= 1
            or p.samples < 15
            or not 0 <= row['span'] <= 16384
            or abs(row['anchor'] - p.x) > 4096
            or p.y != origin + round(p.top)
        ):
            raise ValueError(f'Unsupported placement of {p.id}')
        if not (g <= p.x <= report['width'] - p.w - g and g <= p.y <= report['height'] - p.h - g):
            raise ValueError(f'Outside canvas at {p.id}')


def maps(report, rows, validity, cache, *, workspace=None):
    """Produce or verify each native crop, including valid zero predictions."""
    cache.mkdir(exist_ok=True, parents=True)
    identity = {'ledger': sha(report['ledger']), 'model': report['base_sha256']}
    receipt = cache / 'tray_verified.json'
    if receipt.exists():
        data = sc.read(receipt)
        if any(data[k] != v for k, v in identity.items()):
            raise ValueError('Prediction cache identity differs from comparison')
        saved = data['pieces']
    else:
        if workspace is None:
            raise ValueError('Verified predictions required')
        saved = {}
    raw = cache / 'predicted'
    raw.mkdir(exist_ok=True)
    predict = None
    images = {}
    for row in sorted(rows, key=lambda p: p['source'][0]):
        p = insert.piece(row)
        key = str(p.id)
        file = raw / f'{p.id}.bin'
        if key not in saved:
            if workspace is None:
                raise ValueError(f'No record for crop {p.id}')
            if predict is None:
                predict = tray.predictor(report, workspace)
            image = predict(p.id, p.source, p.area)
            with file.open('xb') as f:
                f.write(image.astype('<u2', copy=False).tobytes())
            saved[key] = {'sha256': sha(file), 'area': p.area}
            pending = receipt.with_suffix('.pending')
            pending.write_text(json.dumps(dict(**identity, pieces=saved), indent=1))
            pending.replace(receipt)
        code = file.read_bytes()
        digest = hashlib.sha256(code).hexdigest()
        image = np.frombuffer(code, '<u2').reshape(p.h, p.w)
        if (
            digest != saved[key]['sha256']
            or image.max() > 0x3C01
            or np.count_nonzero(image) != p.area
            or insert.mask_hash(image) != validity[key]
        ):
            raise ValueError(f'Tray prediction or validity mismatch for {p.id}')
        row.update(prediction_sha256=digest, mask_sha256=validity[key])
        images[p.id] = sc.orient(image, p.turn)
    return images


def palette(levels):
    codes = np.arange(0x3C01, dtype='<u2').view('<f2')[None, :]
    valid = np.ones_like(codes, bool)
    dark, _ = sc.ink_display.darkness(codes.astype(float), valid, levels)
    return np.vstack((np.zeros((1, 3), np.uint8), sc.ink_display.ink_page(dark, valid)[0]))


def overlays(rows, images):
    by_tile = defaultdict(list)
    size = sc.TILE
    for row in rows:
        p = insert.piece(row)
        for y in range(p.y // size * size, p.y + p.h, size):
            for x in range(p.x // size * size, p.x + p.w, size):
                l, t = max(x, p.x), max(y, p.y)
                r, b = min(x + size, p.x + p.w), min(y + size, p.y + p.h)
                data = images[p.id][t - p.y : b - p.y, l - p.x : r - p.x]
                if data.any():
                    by_tile[y, x].append((np.s_[t - y : b - y, l - x : r - x], data))
    return by_tile


def composite(source, report, rows, images):
    lut = palette(report['levels'])
    h, w = report['height'], report['width']
    expected = sum(r['area'] for r in rows)
    count = 0
    original = hashlib.sha256()
    blocks = overlays(rows, images)
    with tifffile.TiffFile(source) as f:
        page = f.pages[0]
        if page.shape != (h, w, 3) or (page.tilewidth, page.tilelength) != (sc.TILE, sc.TILE):
            raise ValueError('Unexpected base image')
        for tile, (_, _, y, x, _), _ in page.segments(maxworkers=4):
            rgb = tile[0, : h - y, : w - x]
            original.update(np.ascontiguousarray(rgb))
            if (y, x) in blocks:
                rgb = rgb.copy()
                for box, data in blocks.pop((y, x)):
                    mask = data != 0
                    if rgb[box][mask].any():
                        raise ValueError(f'Overlap with existing surface or another addition near {x},{y}')
                    rgb[box][mask] = lut[data[mask]]
                    count += np.count_nonzero(mask)
            yield y, x, rgb
    if (
        blocks
        or count != expected
        or original.hexdigest() != report['verification']['native_rgb_tile_sha256']
    ):
        raise ValueError('Source TIFF changed or new pixels missing')


def coverage(report, rows, images, columns, row_width=32768):
    """Count each measured native pixel once. The last partial row keeps its actual width."""
    h, w = report['height'], report['width']
    if columns.shape != (w,) or int(columns.sum()) != report['verification']['source_pixels']:
        raise ValueError('Invalid native base coverage')
    added = np.zeros(w, 'i8')
    for row in rows:
        p = insert.piece(row)
        added[p.x : p.x + p.w] += np.count_nonzero(images[p.id], axis=0)
    if (columns < 0).any() or (added + columns > h).any():
        raise ValueError('Invalid native column count')
    result = []
    for x in range(0, w, row_width):
        span = min(w - x, row_width)
        base = int(columns[x : x + span].sum())
        extra = int(added[x : x + span].sum())
        size = h * span
        result.append(
            {
                'row': len(result) + 1,
                'width': span,
                'base': base,
                'added': extra,
                'surface': base + extra,
                'canvas_fraction': (base + extra) / size,
                'missing_to_exceed_53': max(0, size * 53 // 100 + 1 - base - extra),
            }
        )
    return {'native_row_width': row_width, 'native_height': h, 'rows': result}


def publish(manifest, target, cache, selection, *, workspace=None, folded=None):
    report = sc.read(manifest)
    if report.get('recovery') or report['schema'] != 'scroll-comparison-v1':
        raise ValueError('Use an original comparison')
    rows, rejected, columns, validity = selection
    if not rows:
        raise ValueError('No admissible new surfaces')
    validate(report, sc.read(report['ledger']), rows)
    paths = [target, target.with_suffix('.png'), target.with_suffix('.json')]
    if target.suffix.lower() not in ('.tif', '.tiff') or any(p.exists() for p in paths):
        raise ValueError('Choose a fresh TIFF name')
    target.parent.mkdir(parents=True, exist_ok=True)
    images = maps(report, rows, validity, cache, workspace=workspace)
    measure = coverage(report, rows, images, columns)
    before = report['verification']
    extra = sum(r['area'] for r in rows)
    metadata = {k: report[k] for k in ('schema', 'sheet', 'base_sha256', 'voxel_um', 'levels', 'source')}
    metadata.update(
        layout='Frozen main placements plus independently inferred tray material. Proximity is not a join.',
        placements=paths[-1].name,
    )
    tag = uuid.uuid4().hex
    pending, preview, record = [p.with_name(f'.{p.stem}-{tag}{p.suffix}') for p in paths]
    shape = report['height'], report['width']
    source = manifest.parent / report['tiff']
    with sc.selftest_scratch.scratch('insertion', root=target.parent) as scratch:
        digest = sc.write_pyramid(
            pending, preview, shape, composite(source, report, rows, images), scratch, metadata
        )
    verified = sc.verify(pending, shape, before['verified_pixels'] + extra, digest)
    verified.update(
        source_pixels=before['source_pixels'] + extra, tinted_hole_pixels=before['tinted_hole_pixels']
    )
    recovery = {
        'parent': str(manifest.resolve()),
        'parent_sha256': sha(manifest),
        'ledger_sha256': sha(report['ledger']),
        'rejected': rejected,
        'prediction_cache': str(cache.resolve()),
        'source_pixels': extra,
        'placement': 'Local radius comparisons, at least 99% agreement, fixed scan height',
        'coverage': measure,
        'pieces': rows,
    }
    report.update(
        metadata,
        tiff=target.name,
        preview=paths[1].name,
        bytes=pending.stat().st_size,
        main_piece_count=len(report['pieces']),
        piece_count=len(report['pieces']) + len(rows),
        tray_pieces_excluded=report['tray_pieces_excluded'] - len(rows),
        tray_area_vox2=report['tray_area_vox2'] - extra,
        verification=verified,
        recovery=recovery,
    )
    record.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for src, dst in zip([pending, preview, record], paths):
        src.replace(dst)
    print(f'Verified {len(rows):,} added pieces, {extra:,} valid pixels', flush=True)
    if folded:
        sc.scaled_copy(target, downsample=4, row_width=8192, target=folded)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--folded', type=Path)
    args = parser.parse_args()
    selection = insert.propose(sc.read(args.manifest), args.workspace, evidence=args.cache / 'placement')
    publish(args.manifest, args.target, args.cache, selection, workspace=args.workspace, folded=args.folded)


if __name__ == '__main__':
    main()
