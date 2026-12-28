"""Generate and inspect candidates from the small-piece tray, outside the panorama.

Every candidate has a strip piece index, source rectangle and a measured
validity mask. This output is a contact sheet. It does not authorize joins.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scroll_comparison as sc


def source_rows(ledger, candidates):
    with candidates.open(newline='', encoding='utf-8-sig') as stream:
        ids = [int(row['piece']) for row in csv.DictReader(stream)]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Expected distinct candidate IDs')
    for i in ids:
        if not 0 <= i < len(ledger['piece_list']):
            raise ValueError(f'Unknown candidate {i}')
        x, right, y, bottom, count, _, tray = ledger['piece_list'][i]
        if not tray or count <= 0:
            raise ValueError(f'Piece {i} is not a nonempty tray piece')
        yield i, (x, y, right, bottom), int(count)


def predictor(report, workspace):
    """Use the frozen reader volume and matching base model on native crops."""
    import readerv2_annotate as reader
    import torch
    info = sc.read(workspace/'workspace.json')
    checkpoint = Path(info['checkpoint']).resolve(strict=True)
    with checkpoint.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != report['base_sha256']:
            raise ValueError('Base model differs from the panorama')
    name = report['pieces'][0]['fragments'][0]['region']
    entry = next(r for r in info['regions'] if r['name'] == name)
    region = sc.read(workspace/entry['dir']/'region.json')
    if (region['sheet'] != report['sheet'] or region['checks']['base_sha256'] != report['base_sha256']
            or Path(region['ledger']).resolve() != Path(report['ledger']).resolve()
            or region.get('model_sampling') or region['checks'].get('base_sheet_colour_mask')):
        raise ValueError('Expected the same unconditioned, native reader input as the panorama')
    layers = Path(region['layers_report'])
    if not layers.name.endswith('_layers_report.json'):
        raise ValueError('Cannot identify the strip layer mask')
    mask = reader.raster(layers.with_name(layers.name.removesuffix('_report.json')+'_mask.tif'))
    volume = reader.open_volume(region)
    device = reader.gpu()
    model, _, _ = reader.F.load_model(checkpoint, device)
    model.eval()

    @torch.no_grad()
    def infer(i, rect, count):
        x, y, r, b = rect
        crop = [0, 0, r-x, b-y]
        valid = mask[y:b, x:r] > 0
        if int(valid.sum()) != count:
            raise ValueError(f'Mask differs from the ledger at {i}')
        fragment = dict(piece=i, crop=crop, source=list(rect))
        prob = reader.predict_crop(model, volume, [fragment], crop, device, valid=valid)
        if not np.all((prob[valid] >= 0) & (prob[valid] <= 1)):
            raise ValueError(f'Invalid prediction on {i}')
        return np.where(valid, prob.astype('<f2').view('<u2') + np.uint16(1), np.uint16(0))

    return infer


def font(size):
    try:
        return ImageFont.truetype('segoeui.ttf', size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def atlas(report, rows, cache, target, *, workspace=None, width=6144):
    """Keep 1:1 size, common contrast and a black surround for every source."""
    jobs = []
    predict = None
    x, y, h = 40, 172, 0
    for i, rect, count in sorted(rows, key=lambda item: (item[1][1]-item[1][3], item[0])):
        l, top, r, b = rect
        w, height = r-l, b-top
        path = cache/f'{i}.bin'
        if not path.exists():
            if workspace is None:
                raise FileNotFoundError(f'{path} missing. Supply --predict with the original reader workspace.')
            if predict is None:
                predict = predictor(report, workspace)
            codes = predict(i, rect, count)
            cache.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as file:
                file.write(codes.astype('<u2', copy=False).tobytes())
        cell = max(105, w+24)
        if cell+80 > width:
            raise ValueError(f'Increase --width for piece {i}')
        if x+cell > width-40:
            x, y, h = 40, y+h+80, 0
        jobs.append((i, path, count, x, y, w, height))
        x += cell
        h = max(h, height)
    page = Image.new('RGB', (width, y+h+58))
    draw = ImageDraw.Draw(page)
    label = font(22)
    draw.text((40, 20), f"{report['sheet'].split('_')[0]}   /   {len(jobs)} excluded fragments",
              font=font(52), fill='#fff4d8')
    draw.text((42, 95), 'Native reader scale. Sorted by height. Numbers are strip piece IDs. '
              'Relative positions and joins are unverified.', font=font(28), fill='#bfc6cf')
    codes = np.arange(0x3c01, dtype='<u2').view('<f2')[None, :]
    valid = np.ones_like(codes, bool)
    dark, _ = sc.ink_display.darkness(codes.astype(float), valid, report['levels'])
    lut = np.vstack((np.zeros((1, 3), np.uint8), sc.ink_display.ink_page(dark, valid)[0]))
    for i, path, count, x, y, w, h in jobs:
        tile = np.fromfile(path, '<u2').reshape(h, w)
        if np.count_nonzero(tile) != count or tile.max() >= len(lut):
            raise ValueError(f'Invalid code map for {i}')
        draw.text((x, y), str(i), font=label, fill='#82ccdc')
        page.paste(Image.fromarray(lut[tile]), (x, y+36))
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open('xb') as file:
        page.save(file, format='PNG', compress_level=3)
    with Image.open(target) as check:
        if not np.array_equal(np.asarray(check), np.asarray(page)):
            raise ValueError('Tray atlas failed readback')
    print(f'{target}  {page.width} x {page.height}, {sum(j[2] for j in jobs):,} valid pixels')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, help='Panorama JSON')
    parser.add_argument('candidates', type=Path, help='CSV with one strip piece ID per row in the piece column')
    parser.add_argument('target', type=Path, help='New PNG')
    parser.add_argument('--cache', type=Path, help='Map directory, defaults to tray beside the CSV')
    parser.add_argument('--predict', type=Path, metavar='WORKSPACE', help='Infer missing maps from this reader')
    parser.add_argument('--width', type=int, default=6144)
    args = parser.parse_args()
    if args.target.suffix.lower() != '.png' or args.target.exists():
        parser.error('Choose a new PNG')
    report = sc.read(args.report)
    rows = list(source_rows(sc.read(report['ledger']), args.candidates))
    atlas(report, rows, args.cache or args.candidates.parent/'tray', args.target,
          workspace=args.predict, width=args.width)


if __name__ == '__main__':
    main()
