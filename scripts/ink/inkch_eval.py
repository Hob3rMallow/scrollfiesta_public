"""Ink challenger: the reader-v2 evaluation suite (github.com/DomRusso2/reader-v2, scripts/v2_run.evaluate +
hecate_eval.py) rebuilt on the team's PUBLISHED native renders, so every model is scored on identical data here.

Tests (data from inkch_fetch.py):
  0841     never-seen scroll, 3 segments: AUC vs the team map (ink >= 128 vs <= 40) and vs human labels (ink vs
           supervision | validation not ink); masks resized onto the native canvas with INTER_AREA (>= 128)
  0009B    116 keV, 4 held-out segments: AUC vs team map; human labels on 20250919125754
  0500P2 / 0343P / 0172   held-out segments: AUC vs team map
  113keV   PHerc0139 w047 (ink): two non-overlapping 2048^2 crops with the most confident reference ink; w053
           (known blank): two crops with the most surface; auc78_w047 and blank_flag_w053 = share of w053 surface at or
           above the 20th percentile of w047's ink scores (80% ink recall). Crops chosen from the reference / the
           surface only, never from a model. (reader-v2 used its own re-renders here; we use the published ones.)
  0500P2h / 0814h   BLIND human-label checks (pre-registered 2026-10-02): one segment each, in no training set,
           scored as the 0009B human test
  sf21C    OUR apron render of PHerc0139 (w034 w036 w037 w038, held out from reader-v2): AUC vs the team map carried
           through 3-D (configs/ink/ink_denoise.json validation window)
Valid = the render's middle layer > 0. AUC = exact Mann-Whitney on all valid px.

Models: readerv2 (plain: koine centred window, overlap .5, hann -- the published command), hecate (released 9.6 um,
whole render resampled to 9.6 um: INTER_AREA per slice + linear z, central 16 planes, map resized back INTER_LINEAR),
ens = mean(readerv2, hecate), and challengers (a Hecate-architecture state dict: --ckpt).

    python/.venv/Scripts/python.exe scripts/ink/inkch_eval.py infer <model> [ckpt] | score | selftest
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402
import inkdn_census as CE  # noqa: E402

EXP = C.ROOT / 'output/ink_challenger_20261002'
DATA = EXP / 'data'
READERV2 = C.ROOT / 'output/ink9um_models/reader_v2/reader-v2-step040000.pth'
UM = {'0841': 9.366, '0500P2': 9.362, '0343P': 8.64, '0172': 7.91, '0009B': 8.64, '113keV': 9.362,
      '0500P2h': 9.362, '0814h': 9.362}
# reader-v2's published numbers (its results/ens_hecate.json and 040000.json) for the scoreboard
PUBLISHED = {
    'readerv2': {'0841_map': 0.8578, '0841_human': 0.8237, '0009B_map': 0.8342, '0009B_human': 0.9266,
                 'w047': 0.8928, 'blank_w053': 0.1042},
    'hecate': {'0841_map': 0.848, '0841_human': 0.8551, '0009B_map': 0.7248, '0009B_human': 0.8842,
               'w047': 0.7772, 'blank_w053': 0.5784},
    'ens': {'0841_map': 0.8847, '0841_human': 0.8663, '0009B_map': 0.8273, '0009B_human': 0.9354, 'w047': 0.8679,
            'blank_w053': 0.3181},
}


def items():
    return [i for i in C.read_json(DATA / 'plan.json') if i['kind'] == 'eval' and 'error' not in i]


def item_dir(it):
    return DATA / it['object'] / it['segment'][:60]


def open_sv(it):
    import zarr
    return zarr.open(str(item_dir(it) / 'sv.zarr' / '0'), mode='r')


def valid_mask(v):
    return np.asarray(v[v.shape[0] // 2]) > 0


def resize_area(a, shape):
    import cv2
    return cv2.resize(np.asarray(a), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def map_on_canvas(it, shape):
    """The team map resized (INTER_AREA) onto the native canvas (reader-v2's map_on_canvas)."""
    cache = item_dir(it) / 'map_on_canvas.npy'
    if cache.exists():
        return np.load(cache, mmap_mode='r')
    import tifffile
    m = tifffile.imread(str(item_dir(it) / 'map.tif'))
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != tuple(shape):
        m = resize_area(m, shape)
    np.save(cache, m.astype(np.uint8))
    return np.load(cache, mmap_mode='r')


_VOLUME_ID = re.compile(r'volume-(\d{14})')


def volume_id(path):
    """The 14-digit scan volume id in a surface-volume or label-set path ('...-volume-20250728140407...'), else None."""
    m = _VOLUME_ID.search(str(path or ''))
    return m.group(1) if m else None


def human_label_set(it, cross_scan_ok=False):
    """The folder of the item's human label set under item_dir(it)/human (inklabels.zarr, with its supervision /
    validation .zarr beside it): the set whose volume dir is the render's own volume (it['sv']). None when the item has
    no human labels. Several sets for the render's volume raise. No set for it raises too, unless cross_scan_ok and the
    item holds exactly one set: that set is used, plain-scaled across scans, and one line says so.
    2026-11-19: before this, a name-keyed rglob took each zarr from whichever set was listed LAST. That was the native
    set on NTFS by luck, and it merged h_0139 w044's 2.399 um validation.zarr into its 9.362 um labels (corpus v1/v2:
    239,102 px of 2.399 um validation area trained as not-ink, 65,909 of them ink in the 2.399 um labels)."""
    hd = item_dir(it) / 'human'
    sets = sorted({p.parent for p in hd.rglob('inklabels.zarr')}) if hd.exists() else []
    if not sets:
        return None
    name = f"{it.get('object')}/{it.get('segment')}"
    rv = volume_id(it.get('sv'))
    if rv is None:
        raise ValueError(f"{name}: the render's volume id is not in sv={it.get('sv')!r}: cannot choose its human label set")
    rel = [str(s.relative_to(hd)) for s in sets]
    match = [s for s in sets if volume_id(s.relative_to(hd)) == rv]
    if len(match) == 1:
        return match[0]
    if len(match) > 1:
        raise ValueError(f'{name}: {len(match)} human label sets for render volume {rv}: {rel}')
    if cross_scan_ok and len(sets) == 1:
        print(f'{name}: human labels from volume {volume_id(rel[0])} plain-scaled onto render volume {rv} '
              f'(cross-scan, ~60-90 um off)', flush=True)
        return sets[0]
    raise ValueError(f'{name}: no human label set for render volume {rv} (sets {rel})'
                     + ('; cross_scan_ok takes a lone set only' if cross_scan_ok else ''))


def human_masks(it, shape, cross_scan_ok=False):
    """(ink, reviewed) on the canvas from the item's human label set (human_label_set: the render's own volume; strict
    unless cross_scan_ok): inklabels; supervision | validation, each area-resized onto the canvas (>= 128).
    (None, None) when the item has no human labels."""
    import zarr
    d = human_label_set(it, cross_scan_ok)
    if d is None:
        return None, None

    def m(p):
        g = zarr.open(str(p), mode='r')
        a = g['0'] if hasattr(g, 'keys') and '0' in g else g
        a = np.asarray(a)
        while a.ndim > 2:
            a = a[0]
        return resize_area((a > 0).astype(np.uint8) * 255, shape) >= 128
    ink = m(d / 'inklabels.zarr')
    rev = np.zeros(shape, bool)
    for nm in ('supervision.zarr', 'validation.zarr'):
        if (d / nm).exists():
            rev |= m(d / nm)
    return ink, rev


# ------------------------------------------------------------------------------------------------- inference
def pred_path(it, model):
    return item_dir(it) / f'pred_{model}.tif'


def koine(volume, mask, ckpt, out, pci, layers=None):
    """The published koine command on one render (atomic via .partial); layers = (start, end) for a depth window."""
    env = dict(os.environ, PYTHONPATH=str(C.ROOT / 'python/src'), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=pci, OMP_NUM_THREADS='4')
    code = ('import sys; from scrollunwrap.ink9um import run_vendored_inference; '
            'sys.exit(run_vendored_inference(sys.argv[1:]))')
    extra = ['--layer-start', str(layers[0]), '--layer-end', str(layers[1])] if layers else []
    part = out.with_suffix('.partial.tif')
    with open(str(out) + '.log', 'w') as lf:
        rc = subprocess.run([str(C.PY), '-c', code, str(volume), str(ckpt), str(part), '--mask-path', str(mask),
                             '--overlap', '0.5', '--blend-mode', 'hann', '--direction', 'forward', '--no-compile',
                             '--gpus', '0', '--batch-size', '32', '--num-workers', '6', *extra],
                            stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(C.ROOT)).returncode
    if rc:
        raise RuntimeError(f'koine failed: {out}.log')
    part.replace(out)


def bq_windows(depth):
    """reader-v2's scripts/infer_best_quality.py: three 17-layer windows starting at mid + o - 8, o in -2/0/+2
    (clamped inside the render: koine wraps a negative start)."""
    mid = depth // 2
    return [(o, min(max(0, mid + o - 8), depth - 17)) for o in (-2, 0, 2)]


def koine_bq(volume, depth, mask, ckpt, out, pci):
    """Best-quality mode: the mean of the three depth windows, rounded to uint8 (as the published script)."""
    import tifffile
    preds = []
    for o, s in bq_windows(depth):
        w = out.with_name(out.stem + f'.w{o:+d}.tif')
        if not w.exists():
            koine(volume, mask, ckpt, w, pci, (s, s + 17))
        preds.append(tifffile.imread(str(w)).astype(np.float32))
    C.write_u8(out, np.round(np.mean(preds, 0)).clip(0, 255).astype(np.uint8))
    for o, _ in bq_windows(depth):
        out.with_name(out.stem + f'.w{o:+d}.tif').unlink(missing_ok=True)


def infer_koine(it, ckpt, out, pci, bq=False):
    v = open_sv(it)
    mask = item_dir(it) / 'valid_mask.tif'
    if not mask.exists():
        C.write_u8(mask, valid_mask(v).astype(np.uint8) * 255)
    vol = item_dir(it) / 'sv.zarr' / '0'
    if bq:
        koine_bq(vol, v.shape[0], mask, ckpt, out, pci)
    else:
        koine(vol, mask, ckpt, out, pci)


def resample_96_cv2(v, um):
    """hecate_eval.resample_96: whole render, XY INTER_AREA per slice, Z linear."""
    import cv2
    f = um / 9.6
    nz, ny, nx = v.shape
    oy, ox, oz = int(round(ny * f)), int(round(nx * f)), int(round(nz * f))
    xy = np.stack([cv2.resize(np.asarray(v[k]), (ox, oy), interpolation=cv2.INTER_AREA) for k in range(nz)])
    zs = (np.arange(oz) + 0.5) / f - 0.5
    z0 = np.clip(np.floor(zs).astype(int), 0, nz - 1)
    z1 = np.clip(z0 + 1, 0, nz - 1)
    w = np.clip(zs - z0, 0, 1)
    out = np.empty((oz, oy, ox), np.uint8)
    for k in range(oz):
        out[k] = np.round((1 - w[k]) * xy[z0[k]] + w[k] * xy[z1[k]]).astype(np.uint8)
    return out


def hecate_model(ckpt, dev):
    import torch
    import hecate3d_probe as HP
    HM = HP.hecate_module()
    m = HM.load_model(str(HP.CKPT), dev)
    if ckpt:                                              # a challenger: same architecture, our weights
        st = torch.load(str(ckpt), map_location='cpu', weights_only=False)
        m.load_state_dict(st['model'] if 'model' in st else st, strict=True)
        m.requires_grad_(False).eval()
    return m, HM


def infer_hecate(it, model, HM, out, dev, um=None):
    import cv2
    v = open_sv(it)
    v96 = resample_96_cv2(v, um or UM[it['object']])
    o = np.zeros(v96.shape[1:], np.uint8)
    HM.predict(model, v96, o, batch_size=16, precision='bf16' if dev.type == 'cuda' else 'fp32')
    p = cv2.resize(o, (v.shape[2], v.shape[1]), interpolation=cv2.INTER_LINEAR)
    C.write_u8(out, p)


def infer_generic(it, model, out, dev, bq):
    """inkcx_infer.predict_canvas on the item's native render: 128-px patches at stride 64, Hann blend, the model's
    TTA (four flips for koine models, D4 for inkcx), bq = the three depth windows averaged."""
    import inkcx_infer as GI
    v = open_sv(it)
    p = GI.predict_canvas(model, v, dev, valid=valid_mask(v), windows='bq' if bq else 'mid')
    C.write_u8(out, C.prob_to_u8(p))


def infer_sf21c_generic(model_name, ckpt, dev, bq):
    import inkcx_infer as GI
    import zarr
    out = sf21c_pred_path(model_name)
    if out.exists():
        return
    spec = C.sheet_spec('sf21C', C.cfg())
    vol = zarr.open(str(spec['layers'] / '0'), mode='r')
    mask = C.read_tif(spec['mask']) > 0
    model = GI.load(ckpt, dev)
    p = GI.predict_canvas(model, vol, dev, valid=mask, windows='bq' if bq else 'mid', log=C.log)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_u8(out, C.prob_to_u8(p))


SF21C_PRED = {'readerv2': C.ROOT / 'output/ink_sf21_control_20260929/pred/sf21C_readerv2.tif',      # plain koine
              'hecate': C.ROOT / 'output/ink_hecate3d_20261001/hecate/sf21C_hec2d.tif'}


def sf21c_pred_path(model):
    return SF21C_PRED.get(model, EXP / 'sf21C' / f'pred_{model}.tif')


def infer_sf21c(model, ckpt, dev):
    """A Hecate-architecture model on OUR apron render of sf21C (21 layers, 9.362 um): hecate3d_probe's tiling
    (8192-column tiles + 512 px context, resample_96, hecate.predict blend), 2-D map on our grid."""
    import zarr
    import hecate3d_probe as HP
    out = sf21c_pred_path(model)
    if out.exists():
        return
    c = C.cfg()
    spec = C.sheet_spec('sf21C', c)
    vol = zarr.open(str(spec['layers'] / '0'), mode='r')
    D, H, W = vol.shape
    mask = C.read_tif(spec['mask']) > 0
    net, HM = hecate_model(ckpt, dev)
    m2 = np.zeros((H, W), np.uint8)
    for x0 in range(0, W, HP.TILE):
        x1 = min(W, x0 + HP.TILE)
        if not mask[:, x0:x1].any():
            continue
        a0, a1 = max(0, x0 - HP.PAD), min(W, x1 + HP.PAD)
        v96, _ = HP.resample_96(np.asarray(vol[:, :, a0:a1]))
        p2, _, _ = HP.predict_both(net, v96, dev, HM)
        m2[:, x0:x1] = C.prob_to_u8(HP.resize_back(p2, (H, a1 - a0))[:, x0 - a0:x1 - a0]) * mask[:, x0:x1]
    C.write_u8(out, m2)


def score_sf21c(model):
    import tifffile
    c = C.cfg()
    if model in ('ens', 'gmean') or model.startswith('ens:'):
        a, b = (sf21c_pred_path(m) for m in pair_of(model))
        if not (a.exists() and b.exists()):
            return None
        p = combine(model, tifffile.imread(str(a)).astype(np.float32), tifffile.imread(str(b)).astype(np.float32))
    else:
        pp = sf21c_pred_path(model)
        if not pp.exists():
            return None
        p = tifffile.imread(str(pp)).astype(np.float32)
    lab = C.read_tif(C.rel(c['calibration']['labels_dir']) / 'sf21C_team_labels.tif')
    mask = C.read_tif(C.sheet_spec('sf21C', c)['mask']) > 0
    sup = mask & (lab > 0)
    return CE.auc_float(p[sup], lab[sup] == 2)


def declared_turn_mask(ckpt):
    """A checkpoint's payload['turn_mask'] (scripts/ink/turnmask.py, 2026-10-12), None for an unmasked one."""
    if not ckpt:
        return None
    import torch
    return torch.load(str(ckpt), map_location='cpu', weights_only=False).get('turn_mask')


def stage_infer(model, ckpt=None):
    c = C.cfg()
    C.pin_gpu(c)
    bq_ = model.endswith('_bq')
    base_ = model[:-3] if bq_ else model
    if (base_ == 'readerv2' or base_.startswith('rv2')) and declared_turn_mask(ckpt):
        # the koine subprocess (vendored inference) never applies a turn mask: it would read a masked checkpoint
        # unmasked and score it out of distribution. The generic in-process path masks it (inkcx_infer.turn_spec).
        raise SystemExit(f'{model}: {ckpt} declares a turn mask; run it as gp_{base_}{"_bq" if bq_ else ""} '
                         '(inkcx_infer.predict_canvas applies the mask), not through the koine subprocess')
    pci = '1' if os.environ.get('INKDN_GPU', '').startswith('GPU-3043') else '0'
    dev = None
    net = HM = None
    only = [o for o in os.environ.get('INKCH_ONLY', '').split(',') if o]      # learning-curve looks: a subset
    for it in items():
        if only and it['object'] not in only:
            continue
        if not (item_dir(it) / 'fetched.json').exists():
            C.log(f"{it['segment'][:50]}: not fetched yet")
            continue
        out = pred_path(it, model)
        if out.exists():
            continue
        t = time.time()
        bq = model.endswith('_bq')                        # reader-v2's best-quality mode (3 depth windows)
        base = model[:-3] if bq else model
        if base == 'readerv2':
            infer_koine(it, READERV2, out, pci, bq)
        elif base.startswith('rv2'):                      # a reader-v2-architecture challenger: the same command
            infer_koine(it, ckpt, out, pci, bq)
        elif base.startswith(('cnx', 'mdx', 'gp_')):      # the generic in-process path (inkcx_infer, 2026-10-07):
            if net is None:                               # an inkcx checkpoint, or gp_<x> = a koine checkpoint
                import inkcx_infer as GI                  # through the same path (like-for-like reference)
                dev = C.device(c)
                net, HM = GI.load(ckpt, dev), 'generic'
            infer_generic(it, net, out, dev, bq)
        else:
            if net is None:
                dev = C.device(c)
                net, HM = hecate_model(ckpt, dev)
            infer_hecate(it, net, HM, out, dev)
        C.log(f"{model} {it['object']} {it['segment'][:50]}: {time.time() - t:.0f} s")
    if model not in SF21C_PRED and not sf21c_pred_path(model).exists() and (not only or 'sf21C' in only):
        t = time.time()
        bq = model.endswith('_bq')
        base = model[:-3] if bq else model
        if base == 'readerv2' or base.startswith('rv2'):  # koine on our apron render of sf21C (21 layers)
            import zarr
            spec = C.sheet_spec('sf21C', C.cfg())
            out = sf21c_pred_path(model)
            out.parent.mkdir(parents=True, exist_ok=True)
            ck = READERV2 if base == 'readerv2' else ckpt
            vol = spec['layers'] / '0'
            if bq:
                koine_bq(vol, zarr.open(str(vol), mode='r').shape[0], spec['mask'], ck, out, pci)
            else:
                koine(vol, spec['mask'], ck, out, pci)
        elif base.startswith(('cnx', 'mdx', 'gp_')):
            infer_sf21c_generic(model, ckpt, dev if dev is not None else C.device(c), bq)
        else:
            infer_sf21c(model, ckpt, dev if dev is not None else C.device(c))
        C.log(f'{model} sf21C (our apron render): {time.time() - t:.0f} s')


# ---------------------------------------------------------------------------------------------------- score
def crops_113(it, valid, ref, n=2, size=2048, step=256):
    """reader-v2's crop rule on the published render: w047 = the n non-overlapping size^2 windows with the most
    confident reference ink (>= 128); w053 = the n with the most surface. Never chosen from a model."""
    w047 = 'w047' in it['segment']
    score_px = (valid & (np.asarray(ref) >= 128)) if w047 else valid
    ii = np.cumsum(np.cumsum(np.pad(score_px.astype(np.int64), ((1, 0), (1, 0))), 0), 1)
    H, W = valid.shape
    cand = []
    for y in range(0, max(1, H - size + 1), step):
        for x in range(0, max(1, W - size + 1), step):
            y1, x1 = min(H, y + size), min(W, x + size)
            cand.append((int(ii[y1, x1] - ii[y, x1] - ii[y1, x] + ii[y, x]), y, x))
    cand.sort(reverse=True)
    pick = []
    for s, y, x in cand:
        if all(abs(y - py) >= size or abs(x - px) >= size for _, py, px in pick):
            pick.append((s, y, x))
        if len(pick) == n:
            break
    return [(y, x) for _, y, x in pick]


def combine(model, a, b):
    """Fixed, untuned two-model combinations (uint8 scale): 'ens' / 'ens:<x>+<y>' = mean, 'gmean' = geometric."""
    if model == 'ens' or model.startswith('ens:'):
        return (a + b) / 2
    if model == 'gmean':                                   # disagreement pulls the score down (false alarms)
        return np.sqrt(a * b)
    raise ValueError(model)


def pair_of(model):
    """The two member models of a combination ('ens' = reader-v2 + Hecate; 'ens:x+y')."""
    if model.startswith('ens:'):
        return model[4:].split('+')
    return ['readerv2', 'hecate']


def preds_of(it, model):
    import tifffile
    if model in ('ens', 'gmean') or model.startswith('ens:'):
        a, b = (pred_path(it, m) for m in pair_of(model))
        if not (a.exists() and b.exists()):
            return None
        return combine(model, tifffile.imread(str(a)).astype(np.float32), tifffile.imread(str(b)).astype(np.float32))
    p = pred_path(it, model)
    return tifffile.imread(str(p)).astype(np.float32) if p.exists() else None


def score_model(model):
    res = {}
    pos47 = neg47 = blank53 = None
    for it in items():
        p = preds_of(it, model)
        if p is None:
            continue
        v = open_sv(it)
        valid = valid_mask(v)
        ref = map_on_canvas(it, v.shape[1:])
        t = it['object']
        if t == '113keV':
            crops = crops_113(it, valid, ref)
            m = np.zeros_like(valid)
            for y, x in crops:
                m[y:y + 2048, x:x + 2048] = True
            if 'w047' in it['segment']:
                pos47, neg47 = p[m & valid & (np.asarray(ref) >= 128)], p[m & valid & (np.asarray(ref) <= 40)]
            else:
                blank53 = p[m & valid]
            continue
        y = np.asarray(ref)
        pos, neg = valid & (y >= 128), valid & (y <= 40)
        row = dict(seg=it['segment'], auc_map=CE.auc_float(np.concatenate([p[pos], p[neg]]),
                                                           np.concatenate([np.ones(pos.sum(), bool),
                                                                           np.zeros(neg.sum(), bool)])))
        ink, rev = human_masks(it, valid.shape, cross_scan_ok=True)      # eval items: fine labels, coarse render
        if ink is not None:
            hp, hn = valid & rev & ink, valid & rev & ~ink
            if hp.sum() > 100 and hn.sum() > 100:
                row['auc_human'] = CE.auc_float(np.concatenate([p[hp], p[hn]]),
                                                np.concatenate([np.ones(hp.sum(), bool), np.zeros(hn.sum(), bool)]))
        res.setdefault(t, []).append(row)
    if pos47 is not None and blank53 is not None:
        y = np.concatenate([np.ones(len(pos47), bool), np.zeros(len(neg47), bool)])
        res['113keV'] = dict(auc78_w047=CE.auc_float(np.concatenate([pos47, neg47]), y),
                             blank_flag_w053=float((blank53 >= np.percentile(pos47, 20)).mean()))
    mean = lambda rows, k: (float(np.mean([r[k] for r in rows if r.get(k) is not None]))  # noqa: E731
                            if any(r.get(k) is not None for r in rows) else None)
    res['summary'] = {'0841_map': mean(res.get('0841', []), 'auc_map'),
                      '0841_human': mean(res.get('0841', []), 'auc_human'),
                      '0009B_map': mean(res.get('0009B', []), 'auc_map'),
                      '0009B_human': mean(res.get('0009B', []), 'auc_human'),
                      '0500P2_map': mean(res.get('0500P2', []), 'auc_map'),
                      '0343P_map': mean(res.get('0343P', []), 'auc_map'),
                      '0172_map': mean(res.get('0172', []), 'auc_map'),
                      '0500P2h_human': mean(res.get('0500P2h', []), 'auc_human'),
                      '0814h_human': mean(res.get('0814h', []), 'auc_human'),
                      'w047': res.get('113keV', {}).get('auc78_w047'),
                      'blank_w053': res.get('113keV', {}).get('blank_flag_w053'),
                      'sf21C_ours': score_sf21c(model)}
    return res


def stage_score(models=None):
    models = models or sorted({p.stem[5:] for it in items() for p in item_dir(it).glob('pred_*.tif')
                               if not p.stem.endswith('partial')} | {'ens', 'gmean'})
    out = {}
    for m in models:
        out[m] = score_model(m)
        C.write_json(EXP / 'results' / f'{m}.json', out[m])
    keys = ['0841_map', '0841_human', '0009B_map', '0009B_human', 'w047', 'blank_w053', '0500P2_map', '0343P_map',
            '0172_map', 'sf21C_ours', '0500P2h_human', '0814h_human']
    lines = ['| model | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 1) + '|']
    for m in models:
        s = out[m]['summary']
        lines.append(f'| {m} | ' + ' | '.join('-' if s.get(k) is None else f'{s[k]:.4f}' for k in keys) + ' |')
        if m in PUBLISHED:
            pb = PUBLISHED[m]
            lines.append(f'| {m} (published) | ' + ' | '.join(f'{pb[k]:.4f}' if k in pb else '-' for k in keys) + ' |')
    (EXP / 'results').mkdir(parents=True, exist_ok=True)
    (EXP / 'results' / 'scoreboard.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def selftest():
    ok = 0
    v = np.zeros((5000, 6000), bool)
    v[100:4000, 200:5000] = True
    ref = np.zeros((5000, 6000), np.uint8)
    ref[3000:3500, 3000:5000] = 200
    it = dict(segment='x-w047_1')
    cr = crops_113(it, v, ref)
    assert len(cr) == 2 and all(abs(a[0] - b[0]) >= 2048 or abs(a[1] - b[1]) >= 2048 for a in cr for b in cr if a != b)
    y, x = cr[0]
    covered = (ref[y:y + 2048, x:x + 2048] >= 128).sum() / (ref >= 128).sum()
    assert covered >= 0.9, covered                       # the best grid window holds nearly all the ink
    ok += 1
    st = (np.random.default_rng(0).random((10, 40, 50)) * 255).astype(np.uint8)
    r = resample_96_cv2(st, 9.6)
    assert r.shape == st.shape and np.array_equal(r, st)
    ok += 1
    assert bq_windows(28) == [(-2, 4), (0, 6), (2, 8)]          # infer_best_quality.py: mid + o - 8
    assert bq_windows(21) == [(-2, 0), (0, 2), (2, 4)]
    assert all(0 <= s <= d - 17 for d in (17, 18, 21, 28, 65) for _, s in bq_windows(d))
    ok += 1
    # 2026-10-12: a checkpoint declaring a turn mask is refused on the koine subprocess path (it would be read
    # unmasked); an unmasked one passes the check
    import torch
    sys.path.insert(0, str(C.ROOT / 'scripts'))
    import selftest_scratch as SS
    with SS.scratch('inkch_eval') as d:
        torch.save(dict(turn_mask=dict(module='scripts/ink/turnmask.py')), d / 'masked.pth')
        torch.save(dict(config={}), d / 'plain.pth')
        assert declared_turn_mask(d / 'masked.pth') and declared_turn_mask(d / 'plain.pth') is None
        assert declared_turn_mask(None) is None
        try:
            stage_infer('rv2tm_bq', d / 'masked.pth')
            raise AssertionError('a masked checkpoint passed the koine path')
        except SystemExit as e:
            assert 'gp_rv2tm_bq' in str(e), str(e)
    ok += 1
    # 2026-11-19: human_masks takes the label set of the render's own volume (strict); cross_scan_ok relaxes only
    # "no set for the render volume", and only for a lone set
    import zarr
    global DATA
    saved = DATA
    with SS.scratch('inkch_eval_human') as d:
        DATA = d
        try:
            def put(seg, vdir, ink, sup, val=None, date='20260918'):
                for nm, v in (('inklabels.zarr', ink), ('supervision.zarr', sup), ('validation.zarr', val)):
                    if v is not None:
                        z = zarr.open(str(d / 'o' / seg / 'human' / vdir / date / nm), mode='w', shape=(8, 8), dtype='u1')
                        z[:] = v
            top = np.zeros((8, 8), np.uint8)
            top[:4] = 255
            sv = 'x/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr'
            put('two', '2.399um-volume-20260102150214', 0, 0, val=255)        # the other scan's set, validation all over
            put('two', '9.362um-volume-20250728140407', 255, top)             # the render's own set
            ink, rev = human_masks(dict(object='o', segment='two', sv=sv), (4, 4))
            assert ink.all() and rev[:2].all() and not rev[2:].any(), (ink, rev)   # own set only, no foreign validation
            for kw in ({}, dict(cross_scan_ok=True)):                         # two sets, none for the render: raise
                try:
                    human_masks(dict(object='o', segment='two', sv=sv.replace('20250728140407', '20990101000000')),
                                (4, 4), **kw)
                    raise AssertionError(f'no matching set passed {kw}')
                except ValueError as e:
                    assert 'no human label set' in str(e), e
            put('one', '2.403um-volume-20260319124803', 255, 255)             # a lone set of another scan
            one = dict(object='o', segment='one', sv=sv)
            try:
                human_masks(one, (4, 4))
                raise AssertionError('a cross-scan set passed the strict path')
            except ValueError as e:
                assert 'no human label set for render volume 20250728140407' in str(e), e
            ink, rev = human_masks(one, (4, 4), cross_scan_ok=True)
            assert ink.all() and rev.all()
            put('dup', '9.362um-volume-20250728140407', 255, 255)             # two sets of the render's volume
            put('dup', '9.362um-volume-20250728140407', 0, 255, date='20261001')
            for kw in ({}, dict(cross_scan_ok=True)):
                try:
                    human_masks(dict(object='o', segment='dup', sv=sv), (4, 4), **kw)
                    raise AssertionError(f'two sets of one volume passed {kw}')
                except ValueError as e:
                    assert '2 human label sets' in str(e), e
            try:
                human_masks(dict(object='o', segment='two'), (4, 4))            # no sv: no way to choose
                raise AssertionError('an item without sv passed')
            except ValueError as e:
                assert "render's volume id" in str(e), e
            assert human_masks(dict(object='o', segment='none', sv=sv), (4, 4)) == (None, None)
            assert volume_id('a/2.399um-volume-20260102150214/20260918') == '20260102150214' and volume_id('x') is None
        finally:
            DATA = saved
    ok += 1
    print(f'inkch_eval selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    if a[0] == 'infer':
        stage_infer(a[1], a[2] if len(a) > 2 else None)
    elif a[0] == 'score':
        stage_score(a[1:] or None)
    else:
        selftest()


if __name__ == '__main__':
    main()
