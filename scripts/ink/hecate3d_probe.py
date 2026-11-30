"""Hecate 3-D depth probe on the PHerc0139 21^3 calibration windows (2026-10-01; goal: a better ink detector than the
state of the art, loosely following Giorgio's program: best 2-D labels -> ink labelled in 3-D -> Hecate refined with
2-D + 3-D supervision).

Question (pre-registered in output/ink_hecate3d_20261001/NOTES.md before any number was looked at): does the DEPTH
of Hecate's 3-D ink response, relative to our sheet surface, separate real ink (team 2.4 um map carried through 3-D)
from false positives -- i.e. is it a 3-D labelling / curation signal on our renders?

  infer    Hecate 9.6 um (output/ink9um_models/hecate, MIT) on our apron renders of sf21A/B/C (21 layers, 1 vox,
           index inward, depth 0 = our surface at layer 10), resampled to 9.6 um in all axes exactly as
           other_models_region.resample_96; 2-D AND 3-D outputs from ONE forward (they share the backbone: the
           released forward / forward_3d replicated, checked equal in the selftest); 64 px patches at stride 32,
           floored Hann blend as hecate.predict; column tiles of TILE px with PAD px of context, resized back to our
           grid. -> <exp>/hecate/<s>_hec2d.tif (uint8) + <s>_hec3d.zarr (uint8 [16, H, W]) + <s>_planes.json
           (each plane's depth in our voxels, + inward)
  analyze  fit windows: depth profiles of Hecate's 3-D response for reader-v2's true / false positives and
           negatives; per-feature AUC (true ink vs false positive among reader-v2-flagged px); a logistic model on
           (reader-v2, Hecate 2-D, depth features) fitted on FIT, scored on VALIDATION with the yardstick of
           inkdn_eval (yes / no precision at equal coverage vs raw reader-v2; blank-tile control)
  selftest

    python/.venv/Scripts/python.exe scripts/ink/hecate3d_probe.py infer|analyze|selftest

Analysis/ML side: Python (user 2026-09-29). Nothing here feeds a deliverable.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402

HEC_DIR = C.ROOT / 'output/ink9um_models/hecate'
CKPT = HEC_DIR / 'hecate_9.6um.pth'
EXP = C.ROOT / 'output/ink_hecate3d_20261001'
UM = 9.362                    # PHerc0139 native voxel
TILE = 8192                   # our-grid columns per inference tile ...
PAD = 512                     # ... plus this much context each side (discarded)
STRIDE = 32                   # Hecate's own default (half a patch)
BATCH = 16
CENTRE = 10                   # our surface's layer in the 21-layer render


def hecate_module():
    sys.path.insert(0, str(HEC_DIR))
    import hecate as HM
    return HM


def resample_96(stack, um=UM):
    """other_models_region.resample_96 (copied: XY area average, Z linear) -- 9.362 um -> 9.6 um in all axes."""
    from PIL import Image
    f = um / 9.6
    nz, ny, nx = stack.shape
    oy, ox, oz = int(round(ny * f)), int(round(nx * f)), int(round(nz * f))
    xy = np.stack([np.asarray(Image.fromarray(stack[k]).resize((ox, oy), Image.BOX)) for k in range(nz)])
    zs = (np.arange(oz) + 0.5) / f - 0.5
    z0 = np.clip(np.floor(zs).astype(int), 0, nz - 1)
    z1 = np.clip(z0 + 1, 0, nz - 1)
    w = np.clip(zs - z0, 0, 1)
    return np.stack([np.round((1 - w[k]) * xy[z0[k]] + w[k] * xy[z1[k]]).astype(np.uint8) for k in range(oz)]), zs


def both_logits(model, image, valid):
    """Hecate's 2-D logits (forward) and 3-D logits (forward_3d) from ONE features pass. image B1ZYX normalised,
    valid B1ZYX bool. Mirrors hecate.Hecate.forward / forward_3d line for line (9.6 um: margin 0, xy_stride 1)."""
    import torch
    import torch.nn.functional as F
    features, logits = model.features_logits(image)
    full = F.interpolate(logits, size=(model.patch_size[0] - 2 * model.margin, *image.shape[-2:]),
                         mode='trilinear', align_corners=False)
    l3 = F.pad(full, (0, 0, 0, 0, model.margin, model.margin), value=-20.)
    scores = model.canonical.decoder.depth_collapse.attn_conv(features).float()
    half = scores.shape[2] // 2
    z = (torch.arange(scores.shape[2], device=scores.device, dtype=torch.float32) - half) / half
    scores = scores + model.depth_coordinate_scale * z.view(1, 1, -1, 1, 1)
    support = F.max_pool3d(valid[:, :, model.margin:model.patch_size[0] - model.margin].float(),
                           (1, model.xy_stride, model.xy_stride)).bool()
    weights = scores.masked_fill(~support, -1e4).softmax(2) * support
    weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-8)
    prob = F.interpolate((weights * logits).sum(2).sigmoid(), size=image.shape[-2:], mode='bilinear',
                         align_corners=False)
    eps = torch.finfo(torch.float32).eps
    return torch.logit(prob.clamp(eps, 1 - eps)), l3


def predict_both(model, vol, dev, HM, stride=STRIDE, batch=BATCH):
    """2-D (h, w) and 3-D (16, h, w) probabilities of a (depth, h, w) uint8 9.6 um stack: hecate.predict's tiling
    (central planes, axis_starts, floored Hann, empty patches count in the weight), both outputs at once."""
    import torch
    d, p, _ = model.patch_size
    depth, h, w = vol.shape
    z0 = depth // 2 - d // 2
    win = torch.hann_window(p, periodic=False)
    win = win[:, None] * win[None, :]
    win = (win / win.max().clamp_min(torch.finfo(torch.float32).eps)).clamp_min(.001)
    window = win.numpy()
    win = win.to(dev)
    num2 = np.zeros((h, w), np.float32)
    num3 = np.zeros((d, h, w), np.float32)
    den = np.zeros((h, w), np.float32)
    origins = [(y, x) for y in HM.axis_starts(h, p, stride) for x in HM.axis_starts(w, p, stride)]
    with torch.inference_mode():
        for s in range(0, len(origins), batch):
            act, pats = [], []
            for y, x in origins[s:s + batch]:
                ph, pw = min(p, h - y), min(p, w - x)
                den[y:y + ph, x:x + pw] += window[:ph, :pw]
                raw = np.asarray(vol[z0:z0 + d, y:y + ph, x:x + pw])
                if not raw.any():
                    continue
                pa = np.zeros((d, p, p), np.uint8)
                pa[:, :ph, :pw] = raw
                pats.append(pa)
                act.append((y, x, ph, pw))
            if not pats:
                continue
            raw = torch.from_numpy(np.stack(pats)).to(dev)
            support = raw.any(1)
            image = (raw.float() / model.divisor)[:, None]
            valid = support[:, None, None].expand(-1, 1, d, -1, -1)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                l2, l3 = both_logits(model, image, valid)
            p2 = (l2.float().sigmoid()[:, 0] * support * win).cpu().numpy()
            p3 = (l3.float().sigmoid()[:, 0] * support[:, None] * win).cpu().numpy()
            for a2, a3, (y, x, ph, pw) in zip(p2, p3, act):
                num2[y:y + ph, x:x + pw] += a2[:ph, :pw]
                num3[:, y:y + ph, x:x + pw] += a3[:, :ph, :pw]
    den = np.maximum(den, 1e-9)
    return num2 / den, num3 / den[None], z0


def resize_back(a, shape):
    """Bilinear resize of a 2-D float map to (H, W) (PIL)."""
    from PIL import Image
    return np.asarray(Image.fromarray(a.astype(np.float32), mode='F').resize((shape[1], shape[0]), Image.BILINEAR))


def stage_infer(windows=None):
    import torch
    import zarr
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    HM = hecate_module()
    model = HM.load_model(str(CKPT), dev)
    out = EXP / 'hecate'
    out.mkdir(parents=True, exist_ok=True)
    import inkdn_census as CE                                   # take_lock: per-tile claims (several workers)
    for s in windows or (c['calibration']['fit'] + c['calibration']['validation']):
        if (out / f'{s}_hec2d.tif').exists():
            C.log(f'{s}: exists')
            continue
        spec = C.sheet_spec(s, c)
        vol = zarr.open(str(spec['layers'] / '0'), mode='r')
        D, H, W = vol.shape
        mask = C.read_tif(spec['mask']) > 0
        zp = out / f'{s}_hec3d.zarr'
        if not (zp / '.zarray').exists() and CE.take_lock(out / f'{s}_create.lock'):
            zarr.open(str(zp), mode='w', shape=(16, H, W), chunks=(16, 256, 256), dtype='u1', zarr_format=2)
        while not (zp / '.zarray').exists():
            time.sleep(2)
        z3 = zarr.open(str(zp), mode='r+')
        tdir = out / f'{s}_tiles'
        tdir.mkdir(exist_ok=True)
        t0 = time.time()
        tiles = [x0 for x0 in range(0, W, TILE) if mask[:, x0:min(W, x0 + TILE)].any()]
        for x0 in tiles:                                       # TILE is a multiple of the zarr chunk: no shared chunk
            x1 = min(W, x0 + TILE)
            if (tdir / f'x{x0}.npy').exists() or not CE.take_lock(tdir / f'x{x0}.lock'):
                continue
            a0, a1 = max(0, x0 - PAD), min(W, x1 + PAD)
            t = time.time()
            stack = np.asarray(vol[:, :, a0:a1])
            v96, zs = resample_96(stack)
            p2, p3, z0 = predict_both(model, v96, dev, HM)
            q2 = resize_back(p2, (H, a1 - a0))[:, x0 - a0:x1 - a0]
            m = mask[:, x0:x1]
            q3 = np.stack([resize_back(p3[k], (H, a1 - a0))[:, x0 - a0:x1 - a0] for k in range(16)])
            z3[:, :, x0:x1] = (C.prob_to_u8(q3) * m[None]).astype(np.uint8)
            np.save(tdir / f'x{x0}.part.npy', (C.prob_to_u8(q2) * m).astype(np.uint8))
            (tdir / f'x{x0}.part.npy').replace(tdir / f'x{x0}.npy')         # the tile's done marker
            C.write_json(out / f'{s}_planes.json', dict(window=s, planes_depth_vox=[float(zs[z0 + k] - CENTRE)
                                                                                     for k in range(16)],
                                                        centre_layer=CENTRE, um=UM,
                                                        sign='+ = inward (layer index inward, the recto side)'))
            (tdir / f'x{x0}.lock').unlink(missing_ok=True)
            C.log(f'{s}: cols {x0}-{x1} in {time.time() - t:.0f} s')
        if all((tdir / f'x{x0}.npy').exists() for x0 in tiles):
            hec2 = np.zeros((H, W), np.uint8)
            for x0 in tiles:
                hec2[:, x0:min(W, x0 + TILE)] = np.load(tdir / f'x{x0}.npy')
            C.write_u8(out / f'{s}_hec2d.tif', hec2)
            C.preview(out / f'{s}_hec2d_preview.png', hec2)
            C.log(f'{s}: assembled ({time.time() - t0:.0f} s in this process)')
        else:
            C.log(f'{s}: tiles left to other workers')
    _ = torch


def selftest():
    import torch
    HM = hecate_module()
    ok = 0
    model = HM.load_model(str(CKPT), 'cpu')
    g = torch.Generator().manual_seed(0)
    raw = (torch.rand((2, 1, 16, 64, 64), generator=g) * 255).round()
    raw[0, :, :, :, :10] = 0                                   # an empty column band
    image = raw / model.divisor
    valid = (raw > 0).any(2, keepdim=True).expand(-1, 1, 16, -1, -1)
    with torch.inference_mode():
        l2, l3 = both_logits(model, image, valid)
        r2 = model(image, valid)
        r3 = model.forward_3d(image)
    assert torch.allclose(l2, r2, atol=1e-5) and torch.allclose(l3, r3, atol=1e-5), \
        (float((l2 - r2).abs().max()), float((l3 - r3).abs().max()))
    ok += 1
    # predict_both == hecate.predict (2-D and 3-D) on a small random stack (CPU, fp32)
    vol = (np.random.default_rng(1).random((20, 96, 130)) * 255).astype(np.uint8)
    vol[:, :, :20] = 0
    p2, p3, z0 = predict_both(model, vol, torch.device('cpu'), HM, batch=4)
    o2 = np.zeros((96, 130), np.uint8)
    o3 = np.zeros((20, 96, 130), np.uint8)
    HM.predict(model, vol, o2, batch_size=4)
    HM.predict(model, vol, o3, batch_size=4, three_d=True)
    assert np.abs(C.prob_to_u8(p2).astype(int) - o2).max() <= 1
    assert np.abs(C.prob_to_u8(p3).astype(int) - o3[z0:z0 + 16]).max() <= 1
    ok += 1
    # resample keeps the centre layer at the centre (the planes' depths straddle 0)
    st = np.zeros((21, 40, 40), np.uint8)
    st[10] = 200
    v, zs = resample_96(st)
    k = int(np.argmax(v[:, 20, 20]))
    assert abs(zs[k] - 10) < 1.0 and v.shape[0] == 20
    ok += 1
    print(f'hecate3d_probe selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['infer', 'analyze', 'selftest'])
    ap.add_argument('windows', nargs='*', help='infer: only these calibration windows (default all)')
    a = ap.parse_args()
    if a.stage == 'analyze':
        from hecate3d_analyze import analyze
        analyze()
    elif a.stage == 'infer':
        stage_infer(a.windows)
    else:
        selftest()


if __name__ == '__main__':
    main()
