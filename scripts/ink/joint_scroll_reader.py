"""Evaluate the original and extended bank on one shared grid of reader patches."""

import json
from pathlib import Path

import extension_seam as seam
import fit_scroll_extensions as fit
import numpy as np
import readerv2_annotate as reader
import scan_surface_extension as ext
import scroll_comparison as sc
import scroll_comparison_insert as insert
import tifffile as tf
import torch
from ink import ink_context as context
from recover_scroll_comparison import palette, sha
from scipy import ndimage as ndi
from scroll_comparison import read


def predict(record, p, volume, validity, page, model, gpu, lookup, src, out, plane):
    i = p.id
    patch, stride = context.geometry(model)
    x, y = record['origin']
    h, w = record['shape']
    source = src / f'{i}.npz'
    if sha(source) != record['input_sha256']:
        raise ValueError('Changed projection')
    with np.load(source) as ar:
        data = {k: ar[k] for k in ('reference', 'raw', 'high', 'xyz')}
    r = data['reference']
    raw = data['raw'][::-1] if record['reverse'] else data['raw']
    m = validity[p.source[1] : p.source[3], p.source[0] : p.source[2]] > 0
    if int(m.sum()) != p.area:
        raise ValueError('Wrong native area')
    m = sc.orient(m, p.turn)
    # Continue the same tiling in both directions, leaving space for the new surface.
    sx, sy = (
        reader.origins(p.source[0], p.source[2], volume.shape[2], patch, stride)[0],
        reader.origins(p.source[1], p.source[3], volume.shape[1], patch, stride)[0],
    )
    gx = p.x + (p.source[2] - sx - patch if p.turn in ('rot180', 'flip_lr') else sx - p.source[0])
    gy = p.y + (p.source[3] - sy - patch if p.turn in ('rot180', 'flip_ud') else sy - p.source[1])
    left = gx + ((x - gx - 2 * patch) // stride) * stride
    top = gy + ((y - gy - 2 * patch) // stride) * stride
    width = ((x + w - left + 2 * patch + stride - 1) // stride) * stride
    height = ((y + h - top + 2 * patch + stride - 1) // stride) * stride
    if min(left, top) < 0 or left + width > page.shape[1] or top + height > page.shape[0]:
        raise ValueError('Full reader context outside comparison')
    old = ext.crop(page, left, top, width, height)
    area = np.s_[y - top : y - top + h, x - left : x - left + w]
    ref = fit.reference(p, volume, left, top, width, height)
    if not np.array_equal(ref[:, area[0], area[1]], r):
        raise ValueError('Changed parent volume')
    present = np.zeros((height, width), bool)
    x0, y0 = max(p.x, left), max(p.y, top)
    x1, y1 = min(p.x + p.w, left + width), min(p.y + p.h, top + height)
    present[y0 - top : y1 - top, x0 - left : x1 - left] = m[y0 - p.y : y1 - p.y, x0 - p.x : x1 - p.x]
    if not np.all(old[present, 0]) or not np.array_equal(r.any(0), present[area]):
        raise ValueError('Parent membership mismatch')
    added, use, details = seam.choose(r, raw, present[area], data['high'])
    seam.check_context(present, area, use)
    details['weakest'] = seam.weakest(r, raw, present[area], use)
    if not np.all(data['xyz'][:, :, 1][added] > plane):
        raise ValueError('Wrong boundary')
    new = ref.copy()
    new[:, area[0], area[1]][:, use] = raw[:, use]
    extra = np.zeros_like(present)
    extra[area] = added
    filled = present | extra
    # Only reader patches whose CT input changed may alter existing predictions.
    changed = np.any(new != ref, axis=0)
    affected = ndi.maximum_filter(changed, 2 * patch - 1, mode='constant')
    active = filled & affected

    def process(v, on):
        with torch.no_grad():
            # Keep the original model orientation even for a reflected layout.
            native = sc.orient(v.transpose(1, 2, 0), p.turn).transpose(2, 0, 1)
            result = reader.predict_blocked(
                model,
                np.ascontiguousarray(native),
                0,
                height,
                0,
                width,
                gpu,
                valid=np.ascontiguousarray(sc.orient(on, p.turn)),
            )
            return sc.orient(result, p.turn)

    initial = process(ref, present)
    final = process(new, filled)
    if not np.all((final[active] >= 0) & (final[active] <= 1)):
        raise ValueError('Invalid ink prediction')
    codes = np.where(active, final.astype('<f2').view('<u2') + 1, 0).astype('<u2')
    first = lookup[initial.astype('<f2').view('<u2') + 1]
    err = abs(first[:, :, 0].astype(float) - old[:, :, 0])
    control = present & ~affected
    edge = present & ~affected & ndi.binary_dilation(active)
    for label, mask in [('control', control), ('edge', edge), ('affected', present & affected)]:
        if mask.any():
            details[label] = [int(mask.sum()), *np.quantile(err[mask], [0.50, 0.95, 0.99, 1]).tolist()]
    if control.any():
        # GPU reduction order can change at sub-half precision. These pixels
        # are controls only, never replaced in the published image.
        details['control_max_probability_change'] = float(np.max(abs(initial - final)[control]))
        if details['control_max_probability_change'] > np.finfo('f2').eps:
            raise ValueError('Reader effect outside patch context')
    result = out / f'{i}.npz'
    np.savez_compressed(
        result,
        area=np.array([x - left, y - top, w, h]),
        old=old,
        present=present,
        extra=extra,
        use=use,
        codes=codes,
    )
    return {
        'piece': i,
        'origin': [left, top],
        'shape': [height, width],
        'sha256': sha(result),
        'refit': details,
        'reader_patch': patch,
        'reader_stride': stride,
        'changed_existing': int((active & present).sum()),
        'new': int(extra.sum()),
        'region': record['region'],
    }


def run(source, ws, inputs, selection, out):
    """Run only on fresh outputs. Keep rejected candidates with their reasons."""
    cfg = read(source)
    workspace = read(ws / 'workspace.json')
    checkpoint = Path(workspace['checkpoint'])
    info = read(inputs)
    review = read(selection)['review']
    if (
        info['model'] != cfg['base_sha256']
        or sha(checkpoint) != cfg['base_sha256']
        or info['base'] != cfg['verification']['native_rgb_tile_sha256']
        or info['layout'] != sha(selection)
        or review['axis'] != 'Y'
        or review['under_90']
        or review['invalid']
    ):
        raise ValueError('Changed model, image or source layout')
    name = cfg['pieces'][0]['fragments'][0]['region']
    reg = next(r for r in workspace['regions'] if r['name'] == name)
    entry = read(ws / reg['dir'] / 'region.json')
    if entry['checks']['base_sha256'] != cfg['base_sha256'] or entry['ledger'] != cfg['ledger']:
        raise ValueError('Wrong reader source')
    volume = reader.open_volume(entry)
    mask = insert.source_masks(cfg, ws)
    device = reader.gpu()
    model, _, _ = reader.F.load_model(checkpoint, device)
    model.eval()
    pp = {r['id']: insert.piece(r) for r in cfg['pieces'] + cfg['recovery']['pieces']}
    out.mkdir(parents=True, exist_ok=True)
    result = out / 'joints.json'
    if result.exists():
        raise FileExistsError(result)
    rows = []
    rejected = list(info['rejected'])
    with tf.TiffFile(source.parent / cfg['tiff']) as t:
        for r in info['additions']:
            try:
                row = predict(
                    r,
                    pp[r['piece']],
                    volume,
                    mask,
                    t.pages[0],
                    model,
                    device,
                    palette(cfg['levels']),
                    inputs.parent,
                    out,
                    review['plane'],
                )
            except ValueError as e:
                rejected.append([r['region'], str(e)])
                print('Held', r['region'], str(e), flush=True)
            else:
                rows.append(row)
                print('Measured', row['piece'], row['new'], flush=True)
    result.write_text(
        json.dumps(
            {
                'manifest': sha(source),
                'input': sha(inputs),
                'reader': sha(checkpoint),
                'additions': rows,
                'rejected': rejected,
            },
            indent=2,
            allow_nan=False,
        )
        + '\n'
    )
    print('[orch] status', len(rows), 'joint predictions,', len(rejected), 'held for review', flush=True)
