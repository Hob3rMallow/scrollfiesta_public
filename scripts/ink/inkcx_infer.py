"""inkcx (2026-10-07): the generic canvas predictor -- any fl10_ink_finetune.load_model-able checkpoint (the reader-v2
family or inkcx) on a (D, H, W) uint8 render, so a new model and the incumbent are scored through ONE path.

128-px patches at stride 64, Hann-blended (fl10_ink_finetune.hann2d, the annotator's blend), per-patch robust norm,
the model's own test-time augmentation (inkcx_aug.tta_ops: the four flips for koine models, D4 for inkcx), depth
windows 'bq' (the three 17-layer windows at mid + {-2, 0, +2} - 8 of reader-v2's best-quality mode, averaged) or
'mid' (one centred window); 'reverse' flips the layer order (the one-sided-ink control). Row bands bound the
memory on big canvases; patches without any data are skipped; the output is 0 off the valid mask.

Used by inkch_eval (model names cnx* / mdx* / gp_*: gp_<x> = a koine checkpoint through this path, for a like-for-
like reference) and by the PHerc1447 test `1447h` (Youssef Nader's w058 / w060 labels on his 24-layer renders, a
prize scroll held out from every training set).

    python/.venv/Scripts/python.exe scripts/ink/inkcx_infer.py canvas <ckpt> <layers.zarr | dir of NN.tif> <out.tif>
        [--mask <mask.tif>] [--windows bq|mid] [--reverse]
    python/.venv/Scripts/python.exe scripts/ink/inkcx_infer.py test1447 <name> <ckpt> [--windows bq|mid]
    python/.venv/Scripts/python.exe scripts/ink/inkcx_infer.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'first_letters'))
import inkdn_common as C  # noqa: E402
import inkcx_aug as AUG  # noqa: E402
import ink_context as IC

ROOT = C.ROOT
P, STRIDE, Z = 128, 64, 17
BAND = 1024                                    # rows per band (plus the patch overlap)


def origins(lo, hi, n, patch=P, stride=STRIDE):
    """Patch starts (stride STRIDE) whose union covers [lo, hi) inside [0, n) (fl10_ink_finetune.origins)."""
    if n <= patch:
        return [0]
    first = max(0, min(lo, n - patch))
    o = list(range(first, max(first, min(hi, n) - patch) + 1, stride))
    last = min(hi, n) - patch
    if last > o[-1]:
        o.append(last)
    return [min(x, n - patch) for x in o]


def bq_windows(depth):
    """reader-v2's best-quality windows: 17-layer starts at mid + o - 8, o in -2 / 0 / +2 (inkch_eval.bq_windows)."""
    mid = depth // 2
    return [min(max(0, mid + o - 8), depth - Z) for o in (-2, 0, 2)]


def turn_spec(model, D):
    """A model's declared turn mask (2026-10-12, scripts/ink/turnmask.py) for a D-layer render: (kc, params, z0, depth)
    with the mask run on the declared-depth stack centred on the render's middle plane (z0 = D//2 - kc), the stack
    readerv2_annotate.turn_conditioned masks (21 layers, kc 10); None for an unmasked model."""
    tm = getattr(model, 'turn_mask', None)
    if not tm:
        return None
    import turnmask as TMK
    chk = TMK.check_declaration(tm)
    z0 = D // 2 - chk['kc']
    if z0 < 0 or z0 + chk['depth'] > D:
        raise ValueError(f"turn mask declared for {chk['depth']} layers around kc {chk['kc']}: a {D}-layer render "
                         'cannot hold it')
    return chk['kc'], dict(chk['params'], NOISE_KIND='hash'), z0, chk['depth']


def predict_canvas(model, vol, dev, valid=None, windows='bq', reverse=False, batch=32, log=None):
    """(H, W) float32 probability of the render vol (D >= 17, H, W; zarr or numpy) by the model. A model that
    declares a turn mask reads every band through it: the full declared stack (21 layers) is read, masked on the
    model's device with position-hashed fill noise (so the map does not depend on banding), THEN reversed for the
    layer-reversed control, then cut into the 17-layer windows -- readerv2_annotate.turn_conditioned's order."""
    import torch
    import fl10_ink_finetune as F
    import ink_depth_position as DP
    P, stride = IC.geometry(model)
    batch = min(batch, IC.norm_batch(P, batch))
    D, H, W = vol.shape
    if D < Z:
        raise ValueError(f'render has {D} layers < {Z}')
    if isinstance(windows, (list, tuple)):               # explicit 17-layer window starts (e.g. one bq window alone)
        starts = [int(s) for s in windows]
        if any(s < 0 or s + Z > D for s in starts):
            raise ValueError(f'window starts {starts} outside the {D}-layer render')
    else:
        starts = bq_windows(D) if windows == 'bq' else [max(0, D // 2 - Z // 2)]
    zlo, zhi = min(starts), max(starts) + Z
    spec = turn_spec(model, D)
    if spec is not None:
        if zlo < spec[2] or zhi > spec[2] + spec[3]:
            raise ValueError(f'windows {starts} reach outside the masked stack [{spec[2]}, {spec[2] + spec[3]})')
        zlo, zhi = spec[2], spec[2] + spec[3]            # the mask needs the whole declared stack, e.g. for 'mid'
        import turnmask as TMK
    # Track the actual surface through this predictor's read-band reversal,
    # including even-depth renders and asymmetric explicit window selections.
    target_in_block = D // 2 - zlo
    if reverse:
        target_in_block = zhi - zlo - 1 - target_in_block
    ops = AUG.tta_ops(model)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    wt = F.hann2d(P)
    model.eval()
    t0 = time.time()
    n_patches = 0
    ys_all = origins(0, H, H, P, stride)      # one lattice across all bands
    xs = origins(0, W, W, P, stride)
    for r0 in range(0, H, BAND):
        r1 = min(H, r0 + BAND)
        ys = [y for y in ys_all if r0 <= y < r1]
        if not ys:
            continue
        ya, yb = ys[0], ys[-1] + P
        block = np.asarray(vol[zlo:zhi, ya:yb, :])
        vb = valid[ya:yb] if valid is not None else (block[(zhi - zlo) // 2] > 0)
        if spec is not None:                              # mask first (on the model's card), then reverse
            block = TMK.turn_mask_block(block, spec[0], spec[1], device=dev if dev.type == 'cuda' else None,
                                        origin=(ya, 0))
        if reverse:
            block = np.ascontiguousarray(block[::-1])
        block = IC.pad_block(block, yb-ya, max(W, P))
        pos = [(y, x) for y in ys for x in xs if vb[y - ya:y - ya + P, x:x + P].any()]
        for i in range(0, len(pos), batch):
            chunk = pos[i:i + batch]
            xb = torch.from_numpy(np.stack([block[:, y - ya:y - ya + P, x:x + P] for y, x in chunk])).to(dev).float()
            p = 0
            for s in starts:
                xt = F.robust_norm(xb[:, s - zlo:s - zlo + Z].contiguous())[:, None]
                xt = DP.add_coordinates(model, xt, target_in_block - (s - zlo))
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                    for fwd, inv in ops:
                        pi = torch.sigmoid(F.logits_full(model, fwd(xt)).float())[:, 0]
                        p = p + inv(pi)
            p = (p / (len(starts) * len(ops))).cpu().numpy()
            for (y, x), pp in zip(chunk, p):
                h, w = min(P, H-y), min(P, W-x)
                acc[y:y+h, x:x+w] += pp[:h, :w] * wt[:h, :w]
                wsum[y:y+h, x:x+w] += wt[:h, :w]
            n_patches += len(chunk)
        if log:
            log(f'  rows {r0}-{r1} of {H}: {n_patches} patches ({time.time() - t0:.0f} s)')
    prob = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), 0).astype(np.float32)
    if valid is not None:
        prob *= valid
    return prob


def load(ckpt, dev):
    import fl10_ink_finetune as F
    m, _, _ = F.load_model(Path(ckpt), dev)
    m.eval()
    return m


def open_layers(path):
    """A (D, H, W) uint8 array-like from a zarr (its '0' level) or a directory of NN.tif layers (loaded)."""
    path = Path(path)
    if path.is_dir() and not any((path / name).exists() for name in ('.zarray', '.zgroup', 'zarr.json')):
        import tifffile
        tifs = sorted(path.glob('*.tif'))
        return np.stack([tifffile.imread(str(t)) for t in tifs])
    import zarr
    g = zarr.open(str(path), mode='r')
    return g['0'] if hasattr(g, 'keys') and '0' in g else g


# ------------------------------------------------------------------------------------------------- 1447h
def test_1447(name, ckpt, windows='bq', c=None):
    """AUC of the model on Youssef Nader's PHerc1447 w058 / w060 labels (inklabels >= 128 vs < 128 inside mask > 0),
    forward and layer-reversed; -> <exp>/results/<name>_1447h.json."""
    import inkcx_data as D
    from inkdn_census import auc_float
    from PIL import Image
    c = c or D.cfg()
    Image.MAX_IMAGE_PIXELS = None
    sd = C.rel(c['data']['pherc1447_dir'])
    outd = C.rel(c['experiment']) / 'results'
    C.pin_gpu(c) if not os.environ.get('ORCH_JOB_ID') else None
    dev = C.device(c)
    model = load(ckpt, dev)
    res = {}
    for w in ('w058', 'w060'):
        vol = open_layers(sd / w / 'layers')
        ink = np.asarray(Image.open(sd / w / 'labels' / 'inklabels.png'))
        if ink.ndim == 3:
            ink = ink[..., 0]
        mask = np.asarray(Image.open(sd / w / 'labels' / 'mask.png'))
        if mask.ndim == 3:
            mask = mask[..., 0]
        valid = (mask > 0) & (np.asarray(vol[vol.shape[0] // 2]) > 0)
        row = {}
        for rev in (False, True):
            t = time.time()
            p = predict_canvas(model, vol, dev, valid=valid, windows=windows, reverse=rev, log=C.log)
            pos, neg = valid & (ink >= 128), valid & (ink < 128)
            key = 'reversed' if rev else 'forward'
            row[key] = dict(auc=auc_float(np.concatenate([p[pos], p[neg]]),
                                          np.concatenate([np.ones(pos.sum(), bool), np.zeros(neg.sum(), bool)])),
                            share_ge05=float((p[valid] >= 0.5).mean()), n_ink=int(pos.sum()), n_not=int(neg.sum()),
                            seconds=round(time.time() - t, 1))
            C.write_u8(outd / f'{name}_1447h_{w}{"_rev" if rev else ""}.tif', C.prob_to_u8(p))
            C.log(f'{name} 1447h {w} {key}: {row[key]}')
        res[w] = row
    res['summary'] = dict(auc_forward=float(np.mean([res[w]['forward']['auc'] for w in ('w058', 'w060')])),
                          auc_reversed=float(np.mean([res[w]['reversed']['auc'] for w in ('w058', 'w060')])))
    C.write_json(outd / f'{name}_1447h.json', dict(model=name, ckpt=str(ckpt), windows=windows, **res))
    print(json.dumps(res['summary']))
    return res


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    import torch
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('ORCH_JOB_ID', 'selftest')
    import inkcx_models as X
    ok = 0
    assert origins(0, 300, 300) == [0, 64, 128, 172] and origins(0, 100, 100) == [0] and origins(1000, 1100, 1300)[0] == 1000
    assert origins(0, 256, 256) == [0, 64, 128] and bq_windows(21) == [0, 2, 4] and bq_windows(28) == [4, 6, 8]
    assert bq_windows(24) == [2, 4, 6]
    ok += 1
    # a D4-TTA inkcx model on a square canvas whose patch grid is symmetric: the prediction is exactly
    # D4-equivariant (prediction(rot(vol)) == rot(prediction(vol))), and the layer-reversed control differs
    torch.manual_seed(0)
    m = X.build(X.model_config('inkcx_cnx', 't', width=8, stem_ch=4))
    rng = np.random.default_rng(0)
    vol = (rng.random((21, 256, 256)) * 254 + 1).astype(np.uint8)
    vol[:, :, :40] = 0                                   # a blank strip: no data
    dev = torch.device('cpu')
    valid = vol[10] > 0
    p = predict_canvas(m, vol, dev, valid=valid, windows='mid', batch=8)
    assert p.shape == (256, 256) and p.dtype == np.float32 and 0 <= p.min() and p.max() <= 1
    assert (p[:, :40] == 0).all() and p[:, 100:].std() > 0
    p_nomask = predict_canvas(m, vol, dev, windows='mid', batch=8)          # no mask: the strip is predicted too
    assert np.allclose(p_nomask[:, 40:], p[:, 40:]) and p_nomask[:, :40].std() > 0
    vr = np.ascontiguousarray(np.rot90(vol, 1, axes=(1, 2)))
    pr = predict_canvas(m, vr, dev, valid=np.ascontiguousarray(np.rot90(valid, 1)), windows='mid', batch=8)
    assert np.allclose(pr, np.rot90(p, 1), atol=2e-3), float(np.abs(pr - np.rot90(p, 1)).max())
    prev = predict_canvas(m, vol, dev, valid=valid, windows='mid', reverse=True, batch=8)
    assert not np.allclose(prev, p)
    pbq = predict_canvas(m, vol, dev, windows='bq', batch=8, valid=valid)
    assert pbq.shape == p.shape and (pbq[:, :40] == 0).all()
    pw = [predict_canvas(m, vol, dev, windows=[s], batch=8, valid=valid) for s in bq_windows(21)]
    assert np.allclose(np.mean(pw, 0), pbq, atol=1e-5)                    # bq == the mean of its three windows
    # the band size must not change the map (one lattice; patches straddle band edges): 64-row bands == one band
    global BAND
    band0 = BAND
    try:
        BAND = 64
        p_small = predict_canvas(m, vol, dev, valid=valid, windows='mid', batch=8)
    finally:
        BAND = band0
    assert np.allclose(p_small, p, atol=1e-6), float(np.abs(p_small - p).max())
    ok += 1
    # a koine-like model (no .tta) gets the four flips; the generic path matches a direct patch evaluation at a
    # single interior patch position when the grid has one patch
    class Toy(torch.nn.Module):
        def forward(self, x):
            return x[:, :, 8] * 0.01
    toy = Toy()
    assert len(AUG.tta_ops(toy)) == 4 and len(AUG.tta_ops(m)) == 8
    small = (rng.random((17, 128, 128)) * 255).astype(np.uint8)
    ps = predict_canvas(toy, small, dev, windows='mid', batch=4)
    import fl10_ink_finetune as F
    xt = F.robust_norm(torch.from_numpy(small).float()[None])[:, None]
    ref = torch.sigmoid(toy(xt)[:, 0]).numpy()[0]
    assert np.allclose(ps, ref, atol=1e-5)
    ok += 1
    # 2026-10-12 (worker ink model): a model that declares a turn mask reads every band masked -- the full declared stack,
    # position-hashed fill noise -- BEFORE the layer reversal. Its map must equal its unmasked twin's map of the volume
    # pre-masked in one piece (forward and reversed, 'mid' and 'bq', small bands), and on a 28-layer render the mask
    # sits on the middle 21 layers.
    import turnmask as TMK
    yy, xx = np.mgrid[0:192, 0:192]
    prof = np.full((21, 192, 192), 40.0)
    prof[8:12] = 150 + 20 * np.sin(yy / 9.0)[None]          # our sheet around the surface layer 10
    prof[12:16] = 30                                        # the gap
    prof[16:20] = 140 + 25 * np.cos(xx / 7.0)[None]         # the next inner turn
    vol21 = np.clip(prof + rng.normal(0, 6, prof.shape), 1, 255).astype(np.uint8)
    decl = TMK.declaration(dict(MODE='cap2'))
    chk = TMK.check_declaration(decl)
    hp = dict(chk['params'], NOISE_KIND='hash')
    pre21 = TMK.turn_mask_block(vol21, chk['kc'], hp, device=None, origin=(0, 0))
    assert (pre21 != vol21).any()                           # the next turn really is masked here
    band0 = BAND
    try:
        BAND = 64
        for win in ('mid', 'bq'):
            for rev in (False, True):
                m.turn_mask = decl
                pm = predict_canvas(m, vol21, dev, windows=win, reverse=rev, batch=8)
                m.turn_mask = None
                pu = predict_canvas(m, pre21, dev, windows=win, reverse=rev, batch=8)
                assert np.allclose(pm, pu, atol=1e-5), (win, rev, float(np.abs(pm - pu).max()))
        vol28 = np.concatenate([np.full((4, 192, 192), 35, np.uint8), vol21, np.full((3, 192, 192), 35, np.uint8)])
        pre28 = vol28.astype(np.float32)
        pre28[4:25] = TMK.turn_mask_block(vol28[4:25], chk['kc'], hp, device=None, origin=(0, 0))
        m.turn_mask = decl
        pm = predict_canvas(m, vol28, dev, windows='bq', batch=8)
        m.turn_mask = None
        pu = predict_canvas(m, pre28, dev, windows='bq', batch=8)
        assert np.allclose(pm, pu, atol=1e-5), float(np.abs(pm - pu).max())
        assert turn_spec(m, 28) is None
        m.turn_mask = decl
        assert turn_spec(m, 28)[2] == 4 and turn_spec(m, 21)[2] == 0
        try:
            turn_spec(m, 17)
            raise AssertionError('a 17-layer render cannot hold the 21-layer mask')
        except ValueError:
            pass
    finally:
        BAND = band0
        m.turn_mask = None
    ok += 1
    print(f'inkcx_infer selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['canvas', 'test1447', 'selftest'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--mask', default=None)
    ap.add_argument('--windows', default='bq', choices=('bq', 'mid'))
    ap.add_argument('--reverse', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        return selftest()
    if a.cmd == 'test1447':
        return test_1447(a.args[0], a.args[1], a.windows)
    ckpt, layers, out = a.args[:3]
    import inkcx_data as D
    c = D.cfg()
    C.pin_gpu(c) if not os.environ.get('ORCH_JOB_ID') else None
    dev = C.device(c)
    model = load(ckpt, dev)
    vol = open_layers(layers)
    valid = (C.read_tif(a.mask) > 0) if a.mask else None
    p = predict_canvas(model, vol, dev, valid=valid, windows=a.windows, reverse=a.reverse, log=C.log)
    C.write_u8(out, C.prob_to_u8(p))
    C.log(f'wrote {out}')


if __name__ == '__main__':
    main()
