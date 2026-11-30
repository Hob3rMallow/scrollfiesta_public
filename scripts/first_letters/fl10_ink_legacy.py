"""Legacy (2023-24) 7.9 um-class ink detectors on the ink-hunt windows (SCREENING ONLY; no letters claimed).

Models (scrollprize on Hugging Face; weights verified against the HF LFS sha256 in legacy_release.json):
  tsf_gp     timesformer_GP_scroll1              Grand Prize 2023 TimeSformer, Scroll 1 (PHerc Paris 4), 7.91 um
  tsf_large  timesformer_large_scroll1_01122024  16-layer TimeSformer, Scroll 1
  tsf_s5     timesformer_scroll5_27112024        PHerc 172 (Scroll 5), pretrained on Scroll 1 (Lightning ckpt)
  tsf_s5jr   timesformer_scroll5_july_retreat    PHerc 172, papyrologist labels (Lightning ckpt)
  r3d50_79   resnet50_7.9um_scroll1_frags        ResNet3D-50 + 2-D decoder, fragments + hidden layers, 256 px tiles
Input: render 'l791f', a 65-layer surface volume at 7.91 um in-plane AND along the normal (layer 32 on the mesh,
normals inward), rendered from the same window tifxyz with the ink9um adapter's canvas mapping (the review maps it
back exactly) and enclosed holes <= 1024 px filled.  Preprocessing as the models' original training/inference code
(younader Grand Prize inference_timesformer.py): clip to [0, 200], divide by 255; TimeSformers read layers 17..42
(26, the GP default), the ResNet3D 23..40 (18, centred; its card says n_layers=18); fwd = canonical inward order,
rev = the 65-stack reversed before selection.  Sigmoid, bilinear up to the tile, Hann-weighted overlap-add.

    python fl10_ink_legacy.py render REGION        (called by fl10_ink_hunt.py render for 65-layer variants)
    python fl10_ink_legacy.py infer REGION MODEL OUT_DIR BATCH
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl10_ink_hunt as H  # noqa: E402

LEGACY = Path('G:/Vesuvius/first_letters_20260912/models/legacy')
PYDEPS = H.EXP / 'pydeps'
DEPTH = 65
CENTRE = 32
TARGET_UM = 7.91
TILE_ROWS = 256
MODELS = {
    'tsf_gp': dict(kind='tsf_hf', dir='timesformer_GP_scroll1', file='model.safetensors', tile=64, stride=16,
                   layers=(17, 43)),
    'tsf_large': dict(kind='tsf_hf', dir='timesformer_large_scroll1_01122024', file='model.safetensors', tile=64,
                      stride=16, layers=(17, 43)),
    'tsf_s5': dict(kind='tsf_pl', dir='timesformer_scroll5_27112024',
                   file='timesformer_scroll5_27112024_20241108111522_epoch=19.ckpt', tile=64, stride=16,
                   layers=(17, 43)),
    'tsf_s5jr': dict(kind='tsf_pl', dir='timesformer_scroll5_july_retreat',
                     file='timesformer_scroll5_july_retreat_20241113070770_frepoch=9.ckpt', tile=64, stride=16,
                     layers=(17, 43)),
    'r3d50_79': dict(kind='r3d_hf', dir='resnet50_7.9um_scroll1_frags', file='model.safetensors', tile=256,
                     stride=64, layers=(23, 41)),
}


# ------------------------------------------------------------------------------------------------ render
_SOURCE = None


def _render_tile(task):
    global _SOURCE
    out_dir, y0, y1, x0, x1, offsets = task
    if _SOURCE is None:        # one LRU chunk cache per worker process: neighbouring tiles share RAW chunks
        _SOURCE = H.CachedRawSource(H.RAW, H.VOXEL_UM, cache_chunks=600)
    from scrollunwrap.ink9um import _sample_trilinear
    pos = np.load(out_dir / 'positions.npy', mmap_mode='r')[y0:y1, x0:x1]
    nrm = np.load(out_dir / 'normals.npy', mmap_mode='r')[y0:y1, x0:x1]
    val = np.load(out_dir / 'valid.npy', mmap_mode='r')[y0:y1, x0:x1]
    if not val.any():
        return 0
    stack = np.load(out_dir / 'stack.npy', mmap_mode='r+')
    complete = np.load(out_dir / 'complete.npy', mmap_mode='r+')
    p = np.asarray(pos[val], np.float32)
    n = np.asarray(nrm[val], np.float32)
    ea, eb = p + offsets[0] * n, p + offsets[-1] * n
    lo = np.floor(np.minimum(ea, eb).min(0)).astype(np.int64)
    hi = np.floor(np.maximum(ea, eb).max(0)).astype(np.int64) + 2
    src = _SOURCE.read_bbox(lo, hi)
    ok = np.ones(len(p), bool)
    for k, off in enumerate(offsets):
        vals, _, comp = _sample_trilinear(src.data, src.available, p + off * n - src.origin_zyx)
        plane = np.zeros(val.shape, np.uint8)
        plane[val] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
        stack[k, y0:y1, x0:x1] = plane
        ok &= comp
    c = np.zeros(val.shape, bool)
    c[val] = ok
    complete[y0:y1, x0:x1] = c
    stack.flush()
    complete.flush()
    return int(ok.sum())


def render(region, variant='l791f', workers=6):
    import tifffile
    from scrollunwrap.ink9um import load_surface_map, _orient_surface_normal, resolve_surface_sampling
    spec = H.RENDERS[variant]
    out = H.render_dir(region, variant)
    receipt = out / 'surface_receipt.json'
    if receipt.exists():
        return H.read(receipt)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    samp = resolve_surface_sampling(H.VOXEL_UM, target_voxel_um=spec['target_voxel_um'])
    tdir = H.tifxyz_dir(region)
    surf = load_surface_map(tdir, fill_holes=spec['fill_holes'], render_scale=float(samp['render_scale']))
    census = H.read(H.EXP / 'render' / f'{region}_orientation.json')
    axis_yx = H.axis_yx_at(census['median_z'])
    orient = _orient_surface_normal(surf, orientation='inward', axis_yx=axis_yx, diagnostic_flip=False)
    hh, ww = surf.valid.shape
    np.save(out / 'positions.npy', surf.positions_zyx.astype(np.float32))
    np.save(out / 'normals.npy', surf.normals_zyx.astype(np.float32))
    np.save(out / 'valid.npy', surf.valid)
    np.lib.format.open_memmap(out / 'stack.npy', mode='w+', dtype=np.uint8, shape=(DEPTH, hh, ww)).flush()
    np.lib.format.open_memmap(out / 'complete.npy', mode='w+', dtype=bool, shape=(hh, ww)).flush()
    offsets = ((np.arange(DEPTH, dtype=np.float32) - CENTRE) * np.float32(samp['normal_step_voxels']))
    # column-major tile order with large chunks: each worker walks a contiguous strip, so its chunk cache hits
    tasks = [(out, y0, min(hh, y0 + TILE_ROWS), x0, min(ww, x0 + TILE_ROWS), offsets)
             for x0 in range(0, ww, TILE_ROWS) for y0 in range(0, hh, TILE_ROWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = sum(pool.map(_render_tile, tasks, chunksize=max(1, len(tasks) // (4 * workers))))
    complete = np.load(out / 'complete.npy')
    inference_mask = complete & surf.valid
    output_mask = inference_mask & surf.output_valid
    tifffile.imwrite(out / 'surface_inference_mask.tif', (inference_mask * 255).astype(np.uint8))
    tifffile.imwrite(out / 'surface_mask.tif', (output_mask * 255).astype(np.uint8))
    prep = dict(schema='fl10-legacy-stack-v1', shape_dyx=[DEPTH, hh, ww], layer_centre=CENTRE,
                layer_offsets_voxels=[float(v) for v in offsets], sampling_contract=samp,
                tifxyz_output_canvas_yx=list(surf.output_shape_yx), render_crop_yxhw=[0, 0, hh, ww],
                output_inference_mask=str(out / 'surface_inference_mask.tif'),
                output_mask=str(out / 'surface_mask.tif'), complete_pixels=int(output_mask.sum()),
                inference_pixels=int(inference_mask.sum()), filled_hole_pixels=surf.filled_hole_count,
                normal_orientation=orient, sampled_complete=done)
    rec = dict(region=region, variant=variant, why=spec['why'], tifxyz=str(tdir), crop=H.REGIONS[region]['crop'],
               window=H.REGIONS[region]['window'], axis_yx=axis_yx, orientation_census=census, prepare=prep,
               surface_stack=str(out / 'stack.npy'), seconds=round(time.time() - t0, 1), created_utc=H.now(),
               screening_only=True)
    for f in ('positions.npy', 'normals.npy', 'valid.npy', 'complete.npy'):
        (out / f).unlink()
    H.write(receipt, rec)
    print(f'[{region} {variant}] rendered in {time.time() - t0:.0f} s: {DEPTH}x{hh}x{ww}, '
          f'inference px {prep["inference_pixels"]}', flush=True)
    return rec


# ------------------------------------------------------------------------------------------------ models
class _Stub(dict):
    """Stands in for Lightning/other classes pickled into a checkpoint's metadata (weights stay plain tensors)."""

    def __init__(self, *a, **k):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return _Stub


_PICKLE = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, loads=pickle.loads, __name__='pickle')


def build(model_id, device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    spec = MODELS[model_id]
    d = LEGACY / spec['dir']
    if str(PYDEPS) not in sys.path:
        sys.path.insert(0, str(PYDEPS))
    if spec['kind'] in ('tsf_hf', 'tsf_pl'):
        from timesformer_pytorch import TimeSformer
        if spec['kind'] == 'tsf_hf':
            from safetensors.torch import load_file
            cfg = json.loads((d / 'config.json').read_text())
            sd = load_file(str(d / spec['file']))
            hp = dict(dim=cfg['dim'], depth=cfg['depth'], heads=cfg['n_heads'], frames=cfg['num_frames'],
                      image=cfg['window_size'], patch=cfg['patch_size'], classes=cfg['num_classes'])
            norm = None
        else:
            ck = __import__('torch').load(str(d / spec['file']), map_location='cpu', weights_only=False,
                                          pickle_module=_PICKLE)
            sd = ck['state_dict']
            hp = dict(dim=512, depth=8, heads=6, frames=26, image=64, patch=16, classes=16)
            norm = 'normalization.weight' in sd
        net = TimeSformer(dim=hp['dim'], image_size=hp['image'], patch_size=hp['patch'], num_frames=hp['frames'],
                          num_classes=hp['classes'], channels=1, depth=hp['depth'], heads=hp['heads'], dim_head=64,
                          attn_dropout=0.1, ff_dropout=0.1)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = net
                if norm:
                    self.normalization = nn.BatchNorm3d(num_features=1)

            def forward(self, x):                      # x (B, 1, D, H, W)
                if norm:
                    x = self.normalization(x)
                x = self.backbone(x.permute(0, 2, 1, 3, 4))
                return x.view(-1, 1, 4, 4)

        model = Net()
        keys = {k: v for k, v in sd.items() if k.startswith(('backbone.', 'normalization.'))}
        model.load_state_dict(keys, strict=True)
    else:
        from safetensors.torch import load_file
        sys.path.insert(0, str(d))
        from resnetall import generate_model
        cfg = json.loads((d / 'config.json').read_text())

        class Decoder(nn.Module):
            def __init__(self, encoder_dims, upscale):
                super().__init__()
                self.convs = nn.ModuleList([nn.Sequential(
                    nn.Conv2d(encoder_dims[i] + encoder_dims[i - 1], encoder_dims[i - 1], 3, 1, 1, bias=False),
                    nn.BatchNorm2d(encoder_dims[i - 1]), nn.ReLU(inplace=True)) for i in range(1, len(encoder_dims))])
                self.logit = nn.Conv2d(encoder_dims[0], 1, 1, 1, 0)
                self.up = nn.Upsample(scale_factor=upscale, mode='bilinear')

            def forward(self, feature_maps):
                for i in range(len(feature_maps) - 1, 0, -1):
                    f_up = F.interpolate(feature_maps[i], scale_factor=2, mode='bilinear')
                    f = torch.cat([feature_maps[i - 1], f_up], dim=1)
                    feature_maps[i - 1] = self.convs[i - 1](f)
                return self.up(self.logit(feature_maps[0]))

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = generate_model(model_depth=cfg['model_depth'], n_input_channels=1,
                                               forward_features=True, n_classes=cfg['n_classes'])
                with torch.no_grad():
                    dims = [x.size(1) for x in self.backbone(torch.rand(1, 1, 20, 256, 256))]
                self.decoder = Decoder(encoder_dims=dims, upscale=1)

            def forward(self, x):
                feats = self.backbone(x)
                return self.decoder([torch.max(f, dim=2)[0] for f in feats])

        model = Net()
        model.load_state_dict(load_file(str(d / spec['file'])), strict=True)
    return model.to(device).eval(), spec


def hann2d(n):
    w = np.hanning(n + 2)[1:-1].astype(np.float32)
    return np.outer(w, w)


def infer(region, model_id, out_dir, batch):
    import tifffile
    import torch
    import torch.nn.functional as F
    out_dir = Path(out_dir)
    rec = H.read(H.render_dir(region, 'l791f') / 'surface_receipt.json')
    stack = np.load(rec['surface_stack'], mmap_mode='r')
    mask = tifffile.imread(rec['prepare']['output_inference_mask']) > 0
    device = torch.device('cuda')
    import os
    if os.environ.get('FL10_GPU_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['FL10_GPU_FRACTION']), 0)
    torch.backends.cudnn.benchmark = True
    model, spec = build(model_id, device)
    t, s = spec['tile'], spec['stride']
    a, b = spec['layers']
    hh, ww = mask.shape
    weight = torch.from_numpy(hann2d(t)).to(device)
    ys = list(range(0, max(1, hh - t + 1), s))
    xs = list(range(0, max(1, ww - t + 1), s))
    if ys[-1] != hh - t and hh > t:
        ys.append(hh - t)
    if xs[-1] != ww - t and ww > t:
        xs.append(ww - t)
    tiles = [(y, x) for y in ys for x in xs if mask[y:y + t, x:x + t].any()]
    stats = {}
    for direction, name in (('fwd', 'ink.tif'), ('rev', 'ink_reverse.tif')):
        t0 = time.time()
        sel = np.asarray(stack[a:b]) if direction == 'fwd' else np.asarray(stack[DEPTH - b:DEPTH - a])[::-1]
        sel = np.ascontiguousarray(sel)
        acc = torch.zeros((hh, ww), device=device)
        wsum = torch.zeros((hh, ww), device=device)
        for i in range(0, len(tiles), batch):
            chunk = tiles[i:i + batch]
            x = np.stack([sel[:, y:y + t, xx:xx + t] for y, xx in chunk]).astype(np.float32)
            np.clip(x, 0, 200, out=x)
            x /= 255.0
            xt = torch.from_numpy(x[:, None]).to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                logits = model(xt)
            p = torch.sigmoid(logits.float())
            p = F.interpolate(p, size=(t, t), mode='bilinear', align_corners=False)[:, 0] * weight
            for k, (y, xx) in enumerate(chunk):
                acc[y:y + t, xx:xx + t] += p[k]
                wsum[y:y + t, xx:xx + t] += weight
        pred = (acc / wsum.clamp_min(1e-6)).cpu().numpy()
        pred[~mask] = 0
        tifffile.imwrite(out_dir / name, np.clip(np.rint(pred * 255), 0, 255).astype(np.uint8))
        vals = pred[mask]
        stats[direction] = dict(seconds=round(time.time() - t0, 1), tiles=len(tiles), p50=float(np.median(vals)),
                                p99=float(np.quantile(vals, .99)), frac_gt_half=float((vals > .5).mean()))
        print(f'{region} {model_id} {direction}: {len(tiles)} tiles in {time.time() - t0:.0f} s; '
              f'p50 {stats[direction]["p50"]:.3f} p99 {stats[direction]["p99"]:.3f}', flush=True)
    H.write(out_dir / 'legacy_stats.json', dict(model=model_id, spec=spec, stats=stats,
                                                preprocessing='clip [0,200], /255', blend='hann overlap-add'))
    return 0


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        render(sys.argv[2])
    elif sys.argv[1] == 'infer':
        sys.exit(infer(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])))
