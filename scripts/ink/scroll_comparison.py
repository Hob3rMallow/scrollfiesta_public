"""Make one native-scale, zoomable ink panorama of a reader sheet in approximate winding order.

    python scripts/ink/scroll_comparison.py PHerc0139
    python scripts/ink/scroll_comparison.py output/scroll_comparison/PHerc0139_comparison.tif --width 50000
    python scripts/ink/scroll_comparison.py output/scroll_comparison/PHerc0139_comparison.tif --downsample 10 --row-width 8192

The comparison is a display layout. The sidecar retains reader locations, evidence
for the order and translations. No annotation, source image or mesh is modified.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import uuid

import imagecodecs
import numpy as np
from PIL import Image
from scipy import ndimage
import tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/first_letters'), str(ROOT/'scripts/ink')]
import ink_display
import ink_mask_view
import selftest_scratch
from scroll_comparison_layout import Piece, compact, order_pieces, outline, pack, sample_mesh


def read(path):
    return json.loads(Path(path).read_bytes())


def choose_sheet(scroll, sheet, workspace, config):
    candidates = {s['sheet']: s for s in read(config)['sheets']
                  if s.get('scroll', '').casefold() == scroll.casefold()
                  and (not sheet or sheet in (s['sheet'], s['prefix']))}
    groups = defaultdict(list)
    for r in read(workspace/'workspace.json')['regions']:
        spec = candidates.get(r.get('sheet'))
        if (spec and r.get('line') is not None
                and r['name'] == f"{spec['prefix']}_line{r['line']+1:02d}"):
            groups[r['sheet']].append(r)
    if not groups:
        raise ValueError(f'No published reader lines for {sheet or scroll}')
    # Compare one reconstruction, never mix alternate versions of the same sheet.
    def priority(name):
        r = read(workspace/groups[name][0]['dir']/'region.json')
        ledger = read(r['ledger'])
        composed = (Path(ledger['layout'])/'segment_compose.json').is_file()
        return composed, ledger['main_area_vox2']
    name = max(groups, key=priority)
    spec = candidates[name]
    lines = []
    for r in sorted(groups[name], key=lambda r: r['line']):
        path = (workspace / r['dir']).resolve(strict=True)
        info = read(path/'region.json')
        if any(info[k] != r[k] for k in ('sheet', 'name', 'line', 'width', 'height')):
            raise ValueError(f'{path}: region differs from workspace')
        lines.append(dict(info, path=path))
    return spec, lines


def sources(lines, ledger):
    """Require all main fragments exactly once. The uninked tray has no comparison pixels."""
    if ledger['schema'] != 'vesuvius-sheet-strip-v1' or (ledger['params']['du'], ledger['params']['dv']) != (1, 1):
        raise ValueError('Expected a native 1:1 sheet strip')
    if len({Path(r['ledger']).resolve() for r in lines}) != 1:
        raise ValueError('Reader lines use different strip ledgers')
    pieces = {i: Piece(i, (x0, y0, x1, y1), n)
              for i, (x0, x1, y0, y1, n, _, tray) in enumerate(ledger['piece_list']) if not tray}
    expected = {(i, line, x0, y0, x1, y1) for i, line, x0, x1, y0, y1, _ in ledger['fragment_list'] if i in pieces}
    turns = defaultdict(set)
    inputs = []
    for r in lines:
        if ledger['line_list'][r['line']][2]:
            continue
        view = r.get('view') or {}
        if view.get('rotate', 0) not in (0, 180):
            raise ValueError(f"{r['name']}: unsupported reader orientation")
        whole = 3 if view.get('rotate') else 0
        names = ('none', 'flip_lr', 'flip_ud', 'rot180')
        for f in r['fragments']:
            i = f['piece']
            key = (i, r['line'], *f['source'])
            if key not in expected or f.get('turn'):
                raise ValueError(f"{r['name']}: unexpected, duplicated or turned fragment {key}")
            expected.remove(key)
            x, y, x1, y1 = f['crop']
            a, b, c, d = f['source']
            p = pieces[i]
            if not (0 <= x < x1 <= r['width'] and 0 <= y < y1 <= r['height']
                    and p.source[0] <= a < c <= p.source[2] and p.source[1] <= b < d <= p.source[3]
                    and (x1-x, y1-y) == (c-a, d-b)):
                raise ValueError(f'Invalid crop for piece {i}')
            turn = whole
            for t in view.get('pieces', []):
                if t['piece'] == i and t['rect'] == f['crop']:
                    turn ^= names.index(t['t'])
            turns[i].add(names[turn])
        inputs.append(r)
    if expected or not pieces or set(turns) != set(pieces):
        raise ValueError(f'Incomplete reader sheet ({len(expected)} missing main fragments)')
    for i, options in turns.items():
        if len(options) != 1:
            raise ValueError(f'Conflicting reading orientations on piece {i}')
        pieces[i].turn = options.pop()
    models = {r['checks']['base_sha256'] for r in inputs}
    if len(models) != 1:
        raise ValueError('Reader lines use different base models')
    return list(pieces.values()), inputs


def orient(data, turn):
    if turn in ('flip_ud', 'rot180'):
        data = data[::-1]
    if turn in ('flip_lr', 'rot180'):
        data = data[:, ::-1]
    if turn not in ('none', 'flip_lr', 'flip_ud', 'rot180'):
        raise ValueError(f'Unsupported turn {turn}')
    return data


def stage(pieces, lines, scratch):
    """Reassemble the original piece rectangles on disk, including offset line splits.

    Code zero is off-sheet. Positive IEEE half probabilities sort by their bits.
    Adding one distinguishes valid p=0 from off-sheet and permits an exact global
    histogram without ever sorting billions of pixels or allocating a full RGB strip.
    """
    by_id = {p.id: p for p in pieces}
    data = {p.id: np.memmap(scratch/f'{p.id}.bin', '<u2', 'w+', shape=(p.h, p.w)) for p in pieces}
    hist = np.zeros(0x3c01, np.int64)  # 0 ... half(1)
    for k, r in enumerate(lines, 1):
        path = r['path']/'base_prob.npy'
        stamp = path.stat()
        prob = np.load(path, mmap_mode='r')
        if prob.shape != (r['height'], r['width']) or prob.dtype != np.float16:
            raise ValueError(f'{path}: expected reader float16 base map matching the region')
        total = 0
        with ink_mask_view.open_validity(r, cache_dir=scratch/'mask') as valid:
            for f in r['fragments']:
                p = by_id[f['piece']]
                a, b, c, d = f['source']
                x, y, x1, y1 = f['crop']
                dest = data[p.id][b-p.source[1]:d-p.source[1], a-p.source[0]:c-p.source[0]]
                band = max(32, 8_000_000 // (x1-x))
                for top in range(y, y1, band):
                    box = np.s_[top:min(top+band, y1), x:x1]
                    on = valid[box] != 0
                    codes = prob[box].view(np.uint16)
                    values = codes[on]
                    if values.size and values.max() >= len(hist):
                        raise ValueError(f'{path}: invalid probability on papyrus')
                    hist += np.bincount(values, minlength=len(hist))
                    total += values.size
                    dest[top-y:top-y+len(on)] = np.where(on, codes + np.uint16(1), np.uint16(0))
                # Some older packs contain smaller flipped subrectangles within a piece.
                for t in (r.get('view') or {}).get('pieces', []):
                    if t['piece'] == p.id and t['rect'] != f['crop']:
                        l, t0, right, bottom = t['rect']
                        if not (x <= l < right <= x1 and y <= t0 < bottom <= y1):
                            raise ValueError(f'Invalid orientation rectangle on {p.id}')
                        rect = dest[t0-y:bottom-y, l-x:right-x]
                        rect[:] = orient(rect, t['t']).copy()
        if total != r['surface_px'] or stamp.st_mtime_ns != path.stat().st_mtime_ns:
            raise ValueError(f'{path}: coverage mismatch or base changed during export')
        if k % 10 == 0 or k == len(lines):
            print(f'Copied {k}/{len(lines)} reader lines, {hist.sum():,} valid pixels', flush=True)
    return {p.id: orient(data[p.id], p.turn) for p in pieces}, hist


def palette(hist):
    """Same median to p99.9 ink display for every piece. Keep unmapped pixels black."""
    acc = np.cumsum(hist, dtype=np.int64)
    if acc[-1] == 0:
        raise ValueError('No valid ink predictions')
    values = np.arange(len(hist), dtype=np.uint16).view(np.float16).astype(np.float64)

    def percentile(q):
        index = q * (acc[-1] - 1)
        lo, hi = np.searchsorted(acc, [int(index), int(np.ceil(index))], side='right')
        return float(values[lo] + (values[hi]-values[lo]) * (index-int(index)))

    levels = percentile(.5), percentile(.999)
    on = np.ones((1, len(hist)), bool)
    darkness, _ = ink_display.darkness(values[None], on, levels)
    rgb = ink_display.ink_page(darkness, on)[0]
    tint = (ink_display.PAGE * .87).astype(np.uint8)
    return np.vstack([np.zeros((1, 3), np.uint8), rgb, tint]), levels


def mark_holes(data, code):
    """Tint only enclosed gaps smaller than the reader's A3 limit, never a torn edge.

    A component with fewer than N pixels cannot cross an N-pixel halo.
    Labelling in overlapping windows keeps the working set bounded on long pieces.
    """
    h, w = data.shape
    limit = ink_display.HOLE_PX
    total = 0
    for y in range(0, h, 4096):
        for x in range(0, w, 4096):
            t, l = max(y-limit, 0), max(x-limit, 0)
            view = data[t:y+4096+limit, l:x+4096+limit]
            labels, n = ndimage.label(view == 0)
            if not n:
                continue
            small = np.bincount(labels.ravel()) < limit
            small[0] = False
            small[labels[[0, -1], :]] = False
            small[labels[:, [0, -1]]] = False
            fill = small[labels[y-t:y-t+4096, x-l:x-l+4096]]
            data[y:y+4096, x:x+4096][fill] = code
            total += int(np.count_nonzero(fill))
    return total


TILE = 512


def native_tiles(pieces, data, palette, shape):
    """Composite only foreground. Any collision is a layout error, never a blending decision."""
    height, width = shape
    for y in range(0, height, TILE):
        band = [p for p in pieces if p.y < y+TILE and p.y+p.h > y]
        for x in range(0, width, TILE):
            codes = np.zeros((min(TILE, height-y), min(TILE, width-x)), np.uint16)
            for p in band:
                left, right = max(x, p.x), min(x+TILE, p.x+p.w)
                if left >= right:
                    continue
                top, bottom = max(y, p.y), min(y+TILE, p.y+p.h)
                src = data[p.id][top-p.y:bottom-p.y, left-p.x:right-p.x]
                dst = codes[top-y:bottom-y, left-x:right-x]
                if np.any((dst != 0) & (src != 0)):
                    raise ValueError(f'Collision at piece {p.id}, tile {x},{y}')
                np.maximum(src, dst, out=dst)
            yield y, x, palette[codes] if codes.any() else np.zeros((*codes.shape, 3), np.uint8)


def overview_tiles(image):
    for y in range(0, image.shape[0], TILE):
        for x in range(0, image.shape[1], TILE):
            yield y, x, image[y:y+TILE, x:x+TILE]


def pyramid_shapes(shape):
    levels = [shape]
    while max(levels[-1]) > 2048:
        levels.append(tuple((n+1)//2 for n in levels[-1]))
    return levels


def folded_preview(image, rows):
    """Stack consecutive portions of a small overview for a quick look on ordinary screens."""
    h, w = image.shape[:2]
    width = (w+rows-1)//rows
    pad = max(4, h//12)
    out = Image.new('RGB', (width+2*pad, rows*(h+pad)+pad))
    for i, x in enumerate(range(0, w, width)):
        out.paste(Image.fromarray(image[:, x:x+width]), (pad, pad+i*(h+pad)))
    out.thumbnail((4600, 3400), Image.Resampling.LANCZOS)
    return out


def write_pyramid(path, preview, shape, base_tiles, scratch, description, *, bigtiff=True):
    """Write a tiled TIFF. Each SubIFD averages 2x2 blocks of the previous level."""
    shapes = pyramid_shapes(shape)
    rows = max(1, round(np.sqrt(shape[1] / shape[0] / 1.65)))
    preview_level = next((i for i, (h, w) in enumerate(shapes) if w <= 8000*rows and h*rows <= 6000), len(shapes)-1)
    digest = hashlib.sha256()
    levels = []
    with tifffile.TiffWriter(path, bigtiff=bigtiff) as writer:
        for k, (h, w) in enumerate(shapes):
            print(f'Writing level {k+1}/{len(shapes)} at {w:,} x {h:,}', flush=True)
            if k < len(shapes)-1:
                levels.append(np.memmap(scratch/f'level{k+1}.rgb', np.uint8, 'w+', shape=(*shapes[k+1], 3)))
            if k == 0 and preview_level == 0:
                small = np.zeros((h, w, 3), np.uint8)

            def tiles():
                source = base_tiles if k == 0 else overview_tiles(levels[k-1])
                for y, x, rgb in source:
                    rgb = np.ascontiguousarray(rgb)
                    if k == 0:
                        digest.update(rgb)
                        if preview_level == 0:
                            small[y:y+TILE, x:x+TILE] = rgb
                    if k+1 < len(shapes):
                        reduced = Image.fromarray(rgb).reduce(2)
                        levels[k][y//2:(y+TILE)//2, x//2:(x+TILE)//2] = np.asarray(reduced)
                    yield rgb

            meta = dict(axes='YXS', shape=[h, w, 3], **(description if k == 0 else {}))
            writer.write(tiles(), shape=(h, w, 3), dtype=np.uint8, photometric='rgb',
                         tile=(TILE, TILE), compression='deflate', compressionargs={'level': 1},
                         subifds=len(shapes)-1 if not k else None, subfiletype=1 if k else 0,
                         metadata=None, description=json.dumps(meta), maxworkers=6)
            if k == preview_level:
                folded_preview(levels[k-1] if k else small, rows).save(preview)
    return digest.hexdigest()


def verify(path, shape, expected_pixels, digest):
    """Read the actual file back, including edge tiles. Check every native RGB value."""
    print('Checking the TIFF pyramid and every full-resolution tile', flush=True)
    check = hashlib.sha256()
    pixels = 0
    with tifffile.TiffFile(path) as tif:
        shapes = [level.shape for level in tif.series[0].levels]
        if (not tif.is_bigtiff or len(tif.pages) != 1 or not tif.pages[0].is_tiled
                or shapes != [(*hw, 3) for hw in pyramid_shapes(shape)]):
            raise ValueError(f'Invalid pyramid: {shapes}')
        for tile, (_, _, y, x, _), _ in tif.pages[0].segments(maxworkers=4):
            rgb = tile[0, :shape[0]-y, :shape[1]-x]
            check.update(np.ascontiguousarray(rgb))
            pixels += np.count_nonzero(rgb[:, :, 0])
    if check.hexdigest() != digest or pixels != expected_pixels:
        raise ValueError(f'TIFF pixel verification failed, {pixels:,} of {expected_pixels:,} foreground pixels')
    return dict(levels=shapes, verified_pixels=int(pixels), native_rgb_tile_sha256=digest)


def publish(target, spec, ledger, pieces, lines, metrics, data, hist, scratch, gap, *, compared=None):
    profiles = {p.id: outline(data[p.id]) for p in pieces}
    ordered = sorted(pieces, key=lambda p: (p.score, p.id))
    if compared is not None:
        ordered, stats = compact(pieces, profiles, metrics['scan_height'], gap, compared)
        metrics = dict(metrics, compaction=stats)
    width, height, origin = pack(pieces, profiles, metrics['scan_height'], gap, sequence=ordered)
    margin = max(8, gap)
    shape = (height+2*margin, width+2*margin)
    for p in pieces:
        p.x += margin
        p.y += margin
    origin += margin
    drift = max(abs(p.y - origin - p.top) for p in pieces)
    if drift > .5:
        raise ValueError(f'Packing moved a piece vertically by {drift:.2f} pixels')
    metrics = dict(metrics, scan_mid_y=origin, max_vertical_shift_px=drift,
                   vertical_placement='Fixed median scan offset, rounded to the nearest pixel')
    lut, levels = palette(hist)
    print(f'Packed {width:,} x {height:,}. Checking enclosed gaps', flush=True)
    with ThreadPoolExecutor(4) as pool:
        tinted = sum(pool.map(lambda image: mark_holes(image, len(lut)-1), data.values()))
    preview = target.with_suffix('.png')
    receipt = target.with_suffix('.json')
    paths = target, preview, receipt
    if any(p.exists() for p in paths):
        raise FileExistsError(f'Choose a new TIFF name. Output already exists for {target}')
    tag = uuid.uuid4().hex
    pending, png, manifest = (p.with_name(f'.{p.stem}-{tag}{p.suffix}') for p in paths)
    description = dict(schema='scroll-comparison-v1', sheet=spec['sheet'],
                       layout='Approximate outer to inner winding order. Proximity does not establish a join.',
                       source='reader base ink probability', base_sha256=lines[0]['checks']['base_sha256'],
                       voxel_um=spec['closeup']['voxel_um'], levels=levels, placements=receipt.name)
    digest = write_pyramid(pending, png, shape, native_tiles(pieces, data, lut, shape), scratch, description)
    checked = verify(pending, shape, int(hist.sum()) + tinted, digest)
    checked.update(source_pixels=int(hist.sum()), tinted_hole_pixels=tinted)
    source = defaultdict(list)
    for r in lines:
        for f in r['fragments']:
            source[f['piece']].append(dict(region=r['name'], crop=f['crop'], source=f['source'],
                                           subrects=[t for t in (r.get('view') or {}).get('pieces', [])
                                                     if t['piece'] == f['piece'] and t['rect'] != f['crop']]))
    record = dict(**description, tiff=target.name, bytes=pending.stat().st_size,
                  preview=preview.name, width=shape[1], height=shape[0], gap=gap,
                  ledger=lines[0]['ledger'], layout_directory=ledger['layout'], axis=spec['closeup']['axis'],
                  line_count=len(lines), piece_count=len(pieces), split_pieces=sum(len(v)>1 for v in source.values()),
                  tray_pieces_excluded=ledger['tray_pieces'], tray_area_vox2=ledger['tray_area_vox2'],
                  order=metrics, verification=checked,
                  coordinates='Half-open xyxy sources. Apply subrect turns in the reader crop, reassemble by source, '
                              'then apply the piece turn. x,y are the output top left. Scores are relative, not winding IDs.',
                  pieces=[dict(**asdict(p), fragments=source[p.id]) for p in ordered])
    manifest.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for src, dst in zip((pending, png, manifest), paths):
        src.replace(dst)
    print(f"Verified {checked['verified_pixels']:,} foreground pixels in {target}", flush=True)
    return record


def export(scroll, target, workspace, config, *, sheet=None, gap=16, scratch_root=None, tighten=False,
           source_job=None):
    if gap < 1 or target.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError('Supply a TIFF output name and a positive pixel gap')
    target.parent.mkdir(parents=True, exist_ok=True)
    for path in (target, target.with_suffix('.png'), target.with_suffix('.json')):
        if path.exists():
            raise FileExistsError(f'Choose a new output name, {path} already exists')
    spec, lines = choose_sheet(scroll, sheet, workspace, config)
    ledger = read(lines[0]['ledger'])
    pieces, lines = sources(lines, ledger)
    coverage = None
    if source_job is not None:
        from assemble.check_lateral_coverage import audit

        job = read(source_job)
        if (job['scroll'].casefold() != spec['scroll'].casefold()
                or not np.isclose(job['voxel_um'], spec['closeup']['voxel_um'])):
            raise ValueError('Source job and reader need the same scroll and voxel size')
        coverage = audit(Path(source_job), ledger['layout'], 6)
        if coverage['crop_risk']:
            print('Check the prediction box before reusing it. Lateral chart contacts',
                  coverage['contacts'], flush=True)
    print(f"{spec['sheet']}: {len(pieces):,} pieces from {len(lines)} lines", flush=True)
    axis = np.loadtxt(spec['closeup']['axis'], delimiter=',', skiprows=1, ndmin=2)
    compared = set() if tighten else None
    metrics = order_pieces(pieces, *sample_mesh(ledger['layout']), axis, spec['z_top_to_bottom'],
                           compared=compared, coverage=coverage)
    if coverage is not None:
        metrics['lateral_coverage'] = coverage
    print(f"Compared {metrics['ray_pairs']:,} local pairs", flush=True)
    with selftest_scratch.scratch('comparison', root=scratch_root or target.parent) as scratch:
        data, hist = stage(pieces, lines, scratch)
        record = publish(target, spec, ledger, pieces, lines, metrics, data, hist, scratch, gap,
                         compared=compared)
        del data
    return record


def stack_rows(strip, row_width):
    """Cut after filtering. Exactly one copy of each pixel, in reading order."""
    h, w, channels = strip.shape
    if not row_width or row_width >= w:
        return strip
    rows = (w + row_width - 1) // row_width
    out = np.zeros((rows*h, row_width, channels), strip.dtype)
    for row, x in enumerate(range(0, w, row_width)):
        part = strip[:, x:x+row_width]
        out[row*h:(row+1)*h, :part.shape[1]] = part
    return out


def scaled_copy(source, width=None, target=None, *, downsample=None, row_width=None):
    """Resize the completed panorama, optionally wrapping it to a fixed row width."""
    if (width is None) == (downsample is None):
        raise ValueError('Choose one of width or downsample')
    if (downsample is not None and downsample < 2) or (row_width is not None and row_width < 1):
        raise ValueError('Invalid reduction or row width')
    suffix = f'1in{downsample}' if downsample else str(width)
    if row_width:
        suffix += f'_rows{row_width}'
    target = target or source.with_name(f'{source.stem}_{suffix}.tif')
    png = target.with_suffix('.png')
    if target.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError('Supply a TIFF name')
    if target.exists() or png.exists():
        raise FileExistsError(f'Choose a new output name for {target}')
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        h, w, channels = series.shape
        if downsample:
            width = round(w/downsample)
        if channels != 3 or series.dtype != np.uint8 or not 0 < width < w:
            raise ValueError('Expected a wider RGB comparison image')
        height = max(1, round(h/downsample if downsample else h*width/w))
        # Exact pyramid reductions retain the partial right/bottom blocks and
        # avoid loading a multi-gigapixel intermediate for a redundant resize.
        exact = next((lev for i, lev in enumerate(series.levels) if downsample == 2**i
                      and lev.shape[:2] == ((h+downsample-1)//downsample, (w+downsample-1)//downsample)), None)
        if exact is not None:
            strip = exact.asarray(maxworkers=4)
            height, width = strip.shape[:2]
        else:
            # Retain at least two samples per output pixel for the final Lanczos pass.
            k = max(i for i, level in enumerate(series.levels) if i == 0 or level.shape[1] >= 2*width)
            image = Image.fromarray(series.levels[k].asarray(maxworkers=4))
            strip = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS,
                                            box=(0, 0, w/2**k, h/2**k)))
    target.parent.mkdir(parents=True, exist_ok=True)
    pixels = stack_rows(strip, row_width)
    del strip
    description = dict(source=source.name, panorama_width=width, row_height=height,
                       rows=pixels.shape[0]//height, order='left to right, top to bottom')
    large = pixels.nbytes >= 512 << 20
    if large:
        preview = target.with_name(target.stem + '_preview.png')
        if preview.exists():
            raise FileExistsError(preview)
    if row_width and pixels.nbytes < (3840 << 20):
        # A quarter-scale panorama can exceed signed 32-bit *raw* size and
        # still fit in classic TIFF. Reserve space for strips and Deflate
        # overhead. IrfanView displays this single-resolution layout reliably.
        tifffile.imwrite(target, pixels, bigtiff=False, photometric='rgb', metadata=None,
                         description=json.dumps(description), rowsperstrip=32, predictor=2,
                         compression='adobe_deflate', compressionargs={'level': 2}, maxworkers=4)
        if large:
            step = max(1, (max(pixels.shape[:2]) + 4799)//4800)
            folded_preview(pixels[::step, ::step], 1).save(preview)
    elif large:
        with selftest_scratch.scratch('scaled', root=target.parent) as scratch:
            write_pyramid(target, preview, pixels.shape[:2], overview_tiles(pixels), scratch, description,
                          bigtiff=pixels.nbytes >= 2**31)
    else:
        tifffile.imwrite(target, pixels, photometric='rgb', compression='deflate',
                         metadata=None, description=json.dumps(description))
    if large:
        png.write_bytes(imagecodecs.png_encode(pixels, level=3))
    else:
        Image.fromarray(pixels).save(png)
    if not np.array_equal(tifffile.imread(target), pixels) or not np.array_equal(imagecodecs.png_decode(png.read_bytes()), pixels):
        raise ValueError('Scaled image readback failed')
    print(f'Verified {pixels.shape[1]:,} x {pixels.shape[0]:,} copies in {target} and {png}', flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='Scroll name or an existing panorama TIFF')
    parser.add_argument('--sheet', help='Exact sheet name or prefix. Default prefers joined sheets, then main area.')
    parser.add_argument('--out', type=Path, help='New .tif path, also writes .png')
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--width', type=int, help='Width of the scaled TIFF and PNG before wrapping')
    size.add_argument('--downsample', type=int, help='Reduce each dimension by this factor, e.g. 10')
    parser.add_argument('--row-width', type=int, help='Wrap the scaled strip every N pixels, e.g. 8192')
    parser.add_argument('--gap', type=int, default=16, help='Minimum black gap in native pixels (default 16)')
    parser.add_argument('--compact', action='store_true',
                        help='Allow local reorderings only between pieces with no direct winding comparison')
    parser.add_argument('--workspace', type=Path, help='Annotator workspace, defaults to configs/annotator_ssd.json')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/ink/readerv2_annotate.json')
    parser.add_argument('--scratch', type=Path, help='Temporary rasters, defaults to output directory')
    parser.add_argument('--source-job', type=Path, help='Check lateral coverage against a source job.json')
    args = parser.parse_args()
    if args.width is not None and args.width <= 0:
        parser.error('--width must be positive')
    if args.downsample is not None and args.downsample < 2:
        parser.error('--downsample must be at least 2')
    if args.row_width is not None and args.row_width <= 0:
        parser.error('--row-width must be positive')
    existing = Path(args.source).suffix.lower() in ('.tif', '.tiff')
    size_args = dict(width=args.width, downsample=args.downsample, row_width=args.row_width)
    if (existing or args.row_width) and not (args.width or args.downsample):
        parser.error('Specify --width or --downsample')
    if existing:
        if args.compact or args.source_job:
            parser.error('--compact and --source-job require the original scroll name')
        scaled_copy(Path(args.source), target=args.out, **size_args)
        return
    ws = args.workspace or Path(read(ROOT/'configs/annotator_ssd.json')['workspace'])
    target = args.out or ROOT/'output/scroll_comparison'/f'{args.source}_comparison.tif'
    export(args.source, target, ws, args.config, sheet=args.sheet, gap=args.gap,
           scratch_root=args.scratch, tighten=args.compact, source_job=args.source_job)
    if args.width or args.downsample:
        scaled_copy(target, **size_args)


if __name__ == '__main__':
    main()
