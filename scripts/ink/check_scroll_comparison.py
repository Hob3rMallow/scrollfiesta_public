"""Check a native comparison and its folded TIFF/PNG against the reader.

Optionally supply the same reconstruction's guarded winding correspondence data.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scroll_comparison as sc
import tifffile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def locate(fragment, piece, valid, prob):
    """Prefer a high-contrast pixel, falling back to a full search of sparse masks."""
    x, y, x1, y1 = fragment['crop']
    rows = np.unique(np.linspace(y, y1-1, 13, dtype=int))
    samples = prob[rows, x:x1]
    for k in np.argpartition(samples.ravel(), -min(8, samples.size))[-8:]:
        iy, ix = np.unravel_index(k, samples.shape)
        yy, xx = int(rows[iy]), x+int(ix)
        if valid[yy, xx]:
            break
    else:
        for top in range(y, y1, 128):
            mask = np.asarray(valid[top:min(top+128, y1), x:x1])
            if mask.any():
                iy, ix = np.unravel_index(np.argmax(mask), mask.shape)
                yy, xx = top+int(iy), x+int(ix)
                break
        else:
            raise ValueError(f"Empty crop in {fragment['region']} on piece {piece['id']}")
    value = prob[yy, xx]
    for sub in fragment['subrects']:
        l, top, r, b = sub['rect']
        if l <= xx < r and top <= yy < b:
            if sub['t'] in ('rot180', 'flip_lr'):
                xx = r+l-1-xx
            if sub['t'] in ('rot180', 'flip_ud'):
                yy = b+top-1-yy
    a, b, c, d = piece['source']
    dx, dy = xx-x+fragment['source'][0]-a, yy-y+fragment['source'][1]-b
    if piece['turn'] in ('rot180', 'flip_lr'):
        dx = c-a-1-dx
    if piece['turn'] in ('rot180', 'flip_ud'):
        dy = d-b-1-dy
    return piece['y']+dy, piece['x']+dx, value


def reader_samples(report, workspace, tiff):
    folders = {row['name']: workspace/row['dir'] for row in sc.read(workspace/'workspace.json')['regions']
               if row['sheet'] == report['sheet']}
    groups = defaultdict(list)
    for p in report['pieces']:
        require(p['fragments'], f"Missing reader source for {p['id']}")
        for f in p['fragments']:
            groups[f['region']].append((p, f))
    require(len(groups) == report['line_count'], 'Incomplete reader line list')
    samples = []
    for name, requests in groups.items():
        folder = folders[name]
        meta = sc.read(folder/'region.json')
        require(meta['name'] == name and meta['sheet'] == report['sheet']
                and meta['checks']['base_sha256'] == report['base_sha256']
                and Path(meta['ledger']).samefile(report['ledger']), f'Source mismatch on {name}')
        prob = np.load(folder/'base_prob.npy', mmap_mode='r')
        with sc.ink_mask_view.open_validity(dict(meta, path=folder)) as valid:
            samples.extend(locate(f, p, valid, prob) for p, f in requests)
    y, x, values = map(np.array, zip(*samples))
    mask = np.ones((1, len(samples)), bool)
    darkness = sc.ink_display.darkness(values[None, :], mask, report['levels'])[0]
    expected = sc.ink_display.ink_page(darkness, mask)[0]
    actual = np.empty_like(expected)
    with tifffile.TiffFile(tiff) as native:
        page = native.pages[0]
        require(page.shape == (report['height'], report['width'], 3) and page.is_tiled, 'Native image mismatch')
        h, w = page.tilelength, page.tilewidth
        tiles = y//h*((page.shape[1]+w-1)//w)+x//w
        for i in np.unique(tiles):
            native.filehandle.seek(page.dataoffsets[i])
            block = page.decode(native.filehandle.read(page.databytecounts[i]), int(i))[0][0]
            k = tiles == i
            actual[k] = block[y[k] % h, x[k] % w]
    require(np.array_equal(actual, expected), 'Reader pixel differs from panorama')
    return len(samples)


def verify_wrap(tiff, folded, level, width):
    with tifffile.TiffFile(folded) as tif, tifffile.TiffFile(tiff) as src:
        info = json.loads(tif.pages[0].description)
        require(len(tif.pages) == 1 and info['source'] == tiff.name, 'Wrong global image source')
        shaped = tif.pages[0].asarray(maxworkers=4)
        native = src.series[0].levels[level].asarray(maxworkers=4)
        h, w = native.shape[:2]
        last = (w-1) % width+1
        rows = (w+width-1)//width
        require(info['panorama_width'] == w and info['row_height'] == h and info['rows'] == rows
                and shaped.shape == (rows*h, width, 3), 'Wrong scale or wrapping')
        require(not shaped[-h:, last:].any(), 'Nonempty final-row padding')
        for k, x in enumerate(range(0, w, width)):
            strip = native[:, x:x+width]
            require(np.array_equal(shaped[k*h:(k+1)*h, :strip.shape[1]], strip), f'Row {k+1} changed')
        del native
    png = sc.imagecodecs.png_decode(folded.with_suffix('.png').read_bytes())
    require(np.array_equal(shaped, png), 'Global PNG differs from global TIFF')
    return dict(**info, image=folded.name, width=width, height=shaped.shape[0], last_row_width=last,
                pyramid_level=level, all_rows_match=True, tiff_png_equal=True)


def winding_positions(reference, alignment, report, digest, *, moved=None):
    ref = sc.read(reference/'reference.json')
    require(digest == ref['ledger_hash'], 'The winding reference belongs to a different ledger')
    q = np.load(reference/'query.npy')
    a = np.load(reference/'located.npz')
    r = np.load(alignment/'render.npz')
    reason = np.load(alignment/'reason.npy')
    numbers = {e['index']: int(e['id'].split('-w')[1].split('_')[0])
               for e in ref['entries'] if '-w' in e['id']}
    require(len(numbers) >= 2, 'Need numbered windings')
    selected = ((reason == 0) & (r['dist'] <= 3) & (abs(r['cos']) >= .8)
                & (q[:, 10] > 0) & np.isin(q[:, 6], list(numbers)))
    pieces = a['piece'][selected]
    u = np.floor(a['match']['u'][selected]).astype(int)
    pos = np.full(len(u), np.nan)
    order = np.argsort(pieces)
    ids = pieces[order]
    n_changed = 0
    for piece in report['pieces']:
        i = piece['id']
        k = order[np.searchsorted(ids, i):np.searchsorted(ids, i+1)]
        l, _, right, _ = piece['source']
        turn = piece['turn'] in ('rot180', 'flip_lr')
        pos[k] = piece['x']+(right-1-u[k] if turn else u[k]-l)
        if moved and i in moved and len(k):
            original, revised = moved[i]
            v = np.floor(a['match']['v'][selected][k]).astype(int)
            top, bottom = piece['source'][1::2]
            y = piece['y']+(bottom-1-v if piece['turn'] in ('rot180', 'flip_ud') else v-top)
            old = original[:, 0].astype('i8')*report['height'] + original[:, 1]
            key = pos[k].astype('i8')*report['height'] + y
            order2 = np.argsort(old)
            idx = order2[np.minimum(old[order2].searchsorted(key), len(old)-1)]
            require(np.array_equal(old[idx], key), 'Missing revised winding reference')
            pos[k] = revised[idx, 0]
            n_changed += len(k)
    require(np.isfinite(pos).all(), 'Guarded reference points outside the main sheet')
    indices = q[selected, 6]
    rows = []
    for index, number in sorted(numbers.items(), key=lambda item: -item[1]):
        x = pos[indices == index]
        require(len(x), f'No guarded matches for winding {number}')
        p10, median, p90 = np.percentile(x, [10, 50, 90])
        rows.append(dict(winding=number, points=len(x), p10=p10, median=median, p90=p90))
    require(all(a['median'] < b['median'] for a, b in zip(rows, rows[1:])), 'Winding median reversal')
    extra = {'relocated_reference_points': n_changed} if moved else {}
    return dict(**extra, winding_reference=str(reference/'reference.json'), numbered_windings=len(rows),
                aligned_grid_points=len(u), positions_full_scale=rows,
                ordering='Outer-to-inner winding medians strictly increase. Individual joins remain unverified.')


def replay_recovery(report, tiff, ledger, digest, workspace):
    """Verify all inserted masks and every changed tile against the original TIFF."""
    import recover_scroll_comparison as rec
    import scroll_comparison_insert as insert

    extra = report['recovery']
    parent = Path(extra['parent'])
    base = sc.read(parent)
    require(rec.sha(parent) == extra['parent_sha256'] and digest == extra['ledger_sha256']
            and all(base[k] == report[k] for k in ('pieces', 'order', 'ledger', 'sheet', 'base_sha256',
                                                   'levels', 'width', 'height', 'gap')), 'Source changed')
    rows = extra['pieces']
    rec.validate(report, ledger, rows)
    native = insert.source_masks(report, workspace)
    validity = {}
    for row in sorted(rows, key=lambda r: r['source'][0]):
        l, t, r, b = row['source']
        key = str(row['id'])
        validity[key] = insert.mask_hash(native[t:b, l:r])
        require(validity[key] == row['mask_sha256'], f'Source mask differs for {key}')
    seen = [row['prediction_sha256'] for row in rows]
    images = rec.maps(report, rows, validity, Path(extra['prediction_cache']))
    require(seen == [row['prediction_sha256'] for row in rows], 'Changed prediction map')
    lut = rec.palette(base['levels'])
    blocks = rec.overlays(rows, images)
    verified = 0
    width = sc.TILE
    added = np.zeros(report['width'], np.int64)
    with tifffile.TiffFile(parent.parent/base['tiff']) as src, tifffile.TiffFile(tiff) as dst:
        for (y, x), inserts in sorted(blocks.items()):
            i = y//width * ((report['width']+width-1)//width) + x//width
            pair = []
            for file in (src, dst):
                page = file.pages[0]
                require(page.tilewidth == page.tilelength == width, 'Wrong tile dimensions')
                file.filehandle.seek(page.dataoffsets[i])
                block = page.decode(file.filehandle.read(page.databytecounts[i]), i)[0][0]
                pair.append(block)
            expected = pair[0].copy()
            for box, data in inserts:
                mask = data != 0
                require(not expected[box][mask].any(), 'Overlap in additions')
                expected[box][mask] = lut[data[mask]]
                verified += int(np.count_nonzero(mask))
                added[x+box[1].start:x+box[1].stop] += mask.sum(axis=0)
            require(np.array_equal(expected, pair[1]), f'Changed tile at {x}, {y}')
    score = extra['coverage']
    require(verified == extra['source_pixels'] == sum(r['area'] for r in rows)
            and report['piece_count'] == len(rows)+len(report['pieces']), 'Missing tray material')
    size = score['native_row_width']
    require([r['added'] for r in score['rows']] == list(np.add.reduceat(added, np.arange(0, len(added), size)))
            and sum(r['surface'] for r in score['rows']) == report['verification']['source_pixels'],
            'Wrong per-row coverage')
    return dict(recovered_pieces=len(rows), checked_tiles=len(blocks), checked_added_pixels=verified)


def coverage_target(report, first_rows=4, percent=53):
    """Require the specified fraction on every complete target row, using integer arithmetic."""
    measured = report.get('extension') or report['recovery']
    data = measured['coverage']
    h, w = data['native_height'], data['native_row_width']
    rows = data['rows']
    require(h == report['height'] and w > 0 and h > 0 and 0 <= percent < 100 and first_rows > 0,
            'Invalid coverage target')
    require(len(rows) == (report['width']+w-1)//w and first_rows*w <= report['width'],
            'Target needs complete rows')
    result = []
    for k, row in enumerate(rows):
        span = min(w, report['width']-k*w)
        total = row['surface']
        require(row['row'] == k+1 and row['width'] == span and 0 <= total <= span*h
                and total == row['base']+row['added']+row.get('extension', 0),
                'Inconsistent row ledger')
        if k < first_rows:
            needed = max(0, (span*h*percent)//100+1-total)
            result.append(dict(row=k+1, measured_pixels=total, capacity=span*h, fraction=total/(span*h),
                               additional_pixels_required=needed))
    require(sum(r['surface'] for r in rows) == report['verification']['source_pixels'],
            'Native row count changed')
    missing = sum(r['additional_pixels_required'] for r in result)
    return dict(strictly_above_percent=percent, rows=result, additional_pixels_required=missing,
                passed=missing == 0)


def check(manifest, folded, workspace, *, level=2, width=8192, reference=None, alignment=None):
    require((reference is None) == (alignment is None), 'Supply both winding reference and alignment')
    require(level >= 1 and width > 0, 'Invalid pyramid level or wrap width')
    report = sc.read(manifest)
    if report['schema'] == 'reader-pose-revision-v1':
        import scroll_layout_revision as revision
        require(level == 2 and width == 8192 and
                (manifest.parent/report['folded']).resolve() == folded.resolve(),
                'Unexpected folded comparison')
        result = revision.replay(manifest)
        if reference:
            base, plan, source, target = revision.load(Path(report['parent']), Path(report['plan']))
            parent = sc.read(Path(base['base']))
            require(revision.digest(Path(base['base'])) == base['base_sha256'], 'Changed ordering base')
            digest = revision.digest(Path(parent['ledger']))
            moved = {i: (source[a:b],target[a:b]) for i,a,b in plan['spans']}
            result.update(winding_positions(reference, alignment, parent, digest, moved=moved))
        return result
    if report['schema'] in ('contact-comparison-v1', 'contact-comparison-v2'):
        import scroll_contact_layout
        require(level == 2 and width == 8192 and
                (manifest.parent/report['folded']).resolve() == folded.resolve(),
                'Unexpected folded comparison')
        result = scroll_contact_layout.verify(manifest)
        if reference:
            # The contact layer only moves secondary inserts. Main placements
            # used by the numbered winding references remain those of its base.
            parent = sc.read(Path(report['base']))
            digest = hashlib.sha256(Path(parent['ledger']).read_bytes()).hexdigest()
            result.update(winding_positions(reference, alignment, parent, digest))
        return result
    require(report['schema'] == 'scroll-comparison-v1', 'Unexpected manifest format')
    tiff = manifest.parent/report['tiff']
    raw = Path(report['ledger']).read_bytes()
    ledger = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    pieces = report['pieces']
    base, image, extended = report, tiff, 0
    if 'reflow' in report:
        import reflow_scroll_comparison
        base, image, extended = reflow_scroll_comparison.verify(report, tiff, workspace)
    elif 'extension' in report:
        import apply_scroll_extension
        base, image, extended = apply_scroll_extension.verify(report, tiff)
    extra = replay_recovery(base, image, ledger, digest, workspace) if 'recovery' in base else {}
    if extended:
        extra['checked_extension_pixels'] = extended
    correct = base['verification']['source_pixels'] - extra.get('checked_added_pixels', 0)
    require(len(pieces) == len({p['id'] for p in pieces}) == ledger['main_pieces']
            and sum(p['area'] for p in pieces) == correct == ledger['main_area_vox2'],
            'Reader pieces or area lost')
    order = report['order']
    require(order['max_vertical_shift_px'] <= .5 and not order.get('compaction', {}).get('changed_comparisons'),
            'Compaction changed physical placement')
    if 'reflow' in report:
        # The full reflow replay checks the joint reader predictions and every moved pixel.
        # Check the original reader samples at their pre-fit coordinates as well.
        n = reader_samples(base, workspace, image)
        extra.update(checked_original_reader_image=image.name,
                     checked_reflow_pairs=report['reflow']['checked_pairs'],
                     checked_native_pixels=report['width']*report['height'])
    else:
        n = reader_samples(report, workspace, tiff)
    print(n, 'reader samples verified', flush=True)
    result = dict(**extra, sheet=report['sheet'], comparison=tiff.name, ledger_sha256=digest,
                  checked_reader_fragments=n, exact_rgb_matches=n,
                  global_image=verify_wrap(tiff, folded, level, width))
    if reference:
        result.update(winding_positions(reference, alignment, report, digest))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('folded', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--level', type=int, default=2)
    parser.add_argument('--row-width', type=int, default=8192)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--alignment', type=Path)
    parser.add_argument('--target-rows', type=int, help='Also enforce a surface target on this many initial rows')
    parser.add_argument('--above-percent', type=int, default=53)
    args = parser.parse_args()
    ws = args.workspace or Path(sc.read(sc.ROOT/'configs/annotator_ssd.json')['workspace'])
    result = check(args.manifest, args.folded, ws, level=args.level, width=args.row_width,
                   reference=args.reference, alignment=args.alignment)
    if args.target_rows is not None:
        report = sc.read(args.manifest)
        data = (report.get('extension') or report.get('recovery') or {}).get('coverage', {})
        if data.get('native_row_width') != args.row_width * (2**args.level):
            parser.error('Measured row ledger missing or incompatible with requested wrap')
        result['target'] = coverage_target(report, args.target_rows, args.above_percent)
    args.out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print('Verified', args.folded, 'and matching PNG')
    if args.target_rows is not None and not result['target']['passed']:
        raise SystemExit(f"Target missed by {result['target']['additional_pixels_required']:,} native pixels")


if __name__ == '__main__':
    main()
