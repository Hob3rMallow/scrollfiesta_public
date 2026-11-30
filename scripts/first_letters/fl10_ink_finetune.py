"""Fine-tune the 9 um ink detector on the user's explorer labels and measure, on held-out sites, whether it wins.

SCREENING / ANALYSIS ONLY: no letters are claimed from any of this.

Labels    <EXP>/labels/<R>_edits.jsonl replayed stroke by stroke with the explorer's own rasteriser (checked against
          the saved masks), so every ink pixel keeps the depth it was painted at (view.k; the sheet view = 0).
          Background = explicit 'not ink' strokes, plus the ring RING_PX sheet px from complete letters at their depth
          (the user paints the letters they see, so the gaps beside them are background); 'unsure' strokes and the
          band closer than RING_PX[0] are ignored. The stroke log has no region field: 2026-09-27 strokes were
          painted on R2 (the mesh surface), measured by their contrast (R2 vs R2s views, 15/18 strokes).
Inputs    the contract render moved to the painted depth (fl10_ink_hunt RENDERS c9596f / c9596f_kNN, nearest
          depth; the stack spans +-15 vox around it), forward layer order, centre 17 of 28 with the recipe's +-2
          layer jitter in training, per-patch robust MAD (koine 'tifxyz_robust', computed on the GPU, --selftest
          checks it against koine's normalize_robust), random rot90 / flips in-plane.
Model     the vendored koine builder + checkpoint (BASE_MODEL: the seed-42 A4 soup), trained end to end with SGD at
          a tenth of the recipe's step and the recipe's loss (BCE with label smoothing .5 + Dice) on labelled
          pixels only; the output keeps the released calibration (no ink ~ .25, ink ~ .75).
Protocol  fixed before any score was seen: painted strokes linked within SITE_LINK_PX form sites; leave-one-site-out
          folds each train on the other sites (labels within BUFFER_PX of the held-out site dropped) and score the
          held-out site against the untouched base checkpoint through the same inference code (ROC AUC, average
          precision, balanced accuracy at p = .5). Headline: the pooled cross-validated score. The 'all' model
          (every label) only makes maps for eyes, never a claim.

Runs      each `run` is a new folder <EXP>/finetune/rNN holding a snapshot of the labels as they were at its start
          (labels_snapshot/), so later painting never changes a finished run; maps carry the run id.

    python fl10_ink_finetune.py run               # new rNN: snapshot, labels, folds, eval, 'all', maps
    python fl10_ink_finetune.py labels|eval|maps [--run rNN]      # one stage of an existing run (default latest)
    python fl10_ink_finetune.py train --fold <site>|all [--run rNN]
    python fl10_ink_finetune.py selftest
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
import fl10_ink_hunt as H  # noqa: E402
import toolchain_env as TE  # noqa: E402  -- is the machine file's card on this machine?

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
if not os.environ.get('ORCH_JOB_ID'):      # an orchestrator job keeps the card it was given (docs/orchestrator.md)
    _explain = H.role_uuid('explain')      # the machine file's explain card (SPICYBOY: the PRO 4000; the PRO 6000 is reserved for baking)
    if _explain and TE.card_missing(_explain):
        # 2026-10-13: a pin to a card this machine does not have hides every card (torch then runs on the CPU unseen);
        # importers that never use the explain card (readerv2_annotate undoes this pin) must not fail for it
        print(f'fl10_ink_finetune: the machine file\'s explain card {_explain} is not on this machine; not pinning it '
              '(configs/machine.local.json, python scripts/toolchain/detect_machine.py)', file=sys.stderr)
    elif _explain:
        os.environ['CUDA_VISIBLE_DEVICES'] = _explain

import tifffile  # noqa: E402
import zarr  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
Image.MAX_IMAGE_PIXELS = None   # our own trusted rasters: a line of the PHerc0211 21^3 squares sheet is 5,628 x 34,274 = 193 Mpx (> PIL's 179 Mpx bomb guard)
from scipy import ndimage  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BASE = 'R2'
LABELS_LIVE = H.EXP / 'labels'
FT_ROOT = H.EXP / 'finetune'
OUT: Path = FT_ROOT             # the run folder (use_run)
LABELS: Path = LABELS_LIVE      # that run's label snapshot (use_run)
BASE_MODEL = 's42_soupA4'
DEPTH_TOLERANCE = 2             # vox: a stroke is trained/scored on a render at most this far from its painted depth


def available_renders():
    """{depth: render} for every contract render of BASE on disk: c9596f and its depth-shifted twins."""
    out = {}
    for d in (H.EXP / 'render').glob(f'{BASE}_c9596f*'):
        name = d.name[len(BASE) + 1:]
        if (name == 'c9596f' or re.fullmatch(r'c9596f_km?\d+', name)) and (d / 'surface_receipt.json').exists():
            out[int(round(H.read(d / 'surface_receipt.json')['prepare'].get('normal_offset_voxels', 0.0)))] = name
    return dict(sorted(out.items()))


DEPTH_RENDERS = available_renders()
CLASSES = {'ink': 1, 'notink': 2, 'unsure': 3, 'letter': 4}
RING_PX = (20.0, 48.0)          # background ring around complete letters only (sheet px)
SITE_LINK_PX = 300              # painted strokes this close belong to one site
BUFFER_PX = 128                 # training labels this close to a held-out site are dropped
PATCH = 128
Z_START, Z_DEPTH, Z_JITTER = H.DEFAULT_START, 17, 2
STEPS, BATCH, LR, MOMENTUM, WD, WARMUP, CLIP = 400, 16, 1e-3, 0.9, 3e-5, 40, 1.0
# 2026-10-13 (user: "switch everything to AdamW"; scripts/ink/readerv2_annotate.py OPTIMIZER has the measurements and a
# correction of the argument made for it): this loop's optimizer; 'sgd' (LR, MOMENTUM, Nesterov) keeps the earlier runs
# reproducible
OPTIMIZER, LR_ADAMW = 'adamw', 1e-4
LABEL_SMOOTHING = 0.5
SEED = 42
GPU_FRACTION = 0.5
INFER_STRIDE, INFER_BATCH = 64, 24


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def runs():
    return sorted(p.name for p in FT_ROOT.glob('r[0-9][0-9]') if p.is_dir())


def use_run(run):
    global OUT, LABELS
    OUT = FT_ROOT / run
    LABELS = OUT / 'labels_snapshot'
    if not LABELS.is_dir():
        raise SystemExit(f'{run}: no label snapshot at {LABELS}')
    return run


def new_run():
    """Next rNN with a copy of the live labels (edit logs + masks) as they are now."""
    run = f'r{1 + max([int(r[1:]) for r in runs()] or [0]):02d}'
    snap = FT_ROOT / run / 'labels_snapshot'
    snap.mkdir(parents=True)
    for p in sorted(LABELS_LIVE.iterdir()):
        if p.suffix in ('.jsonl', '.png') and '.part' not in p.name:
            shutil.copy2(p, snap / p.name)
    return use_run(run)


def set_status(stage, **kw):
    """<run>/status.json: what the run is doing (read by the explorer's fine-tune panel)."""
    st = OUT / 'status.json'
    cur = H.read(st) if st.exists() else dict(run=OUT.name, started_utc=H.now(), done=False)
    cur.update(stage=stage, updated_utc=H.now(), **kw)
    H.write(st, cur)


def render_centres(depths, have):
    """Depths to render so every painted depth has a render within DEPTH_TOLERANCE (`have`: existing depths)."""
    todo = sorted({int(k) for k in depths if not have or min(abs(int(k) - d) for d in have) > DEPTH_TOLERANCE})
    centres = []
    while todo:
        grp = [k for k in todo if k - todo[0] <= 2 * DEPTH_TOLERANCE]
        centres.append((grp[0] + grp[-1]) // 2)
        todo = [k for k in todo if k not in grp]
    return centres


def ensure_renders(depths):
    """Render (CPU, in parallel) a depth-shifted contract render for every painted depth with none within
    DEPTH_TOLERANCE; painted depths closer than 2 * DEPTH_TOLERANCE share one render at their middle."""
    global DEPTH_RENDERS
    centres = render_centres(depths, DEPTH_RENDERS)
    if not centres:
        return []
    log(f'rendering the painted depths without a render: {centres}')
    env = dict(os.environ, PYTHONPATH=str(H.ROOT / 'python/src'), PYTHONUNBUFFERED='1')
    procs = []
    for c in centres:
        v = H.ft_render(c)
        f = (OUT / f'render_{v}.log').open('w')
        procs.append((c, v, f, subprocess.Popen([str(H.PY), str(Path(H.__file__).resolve()), 'render', '--regions',
                                                 BASE, '--variants', v], cwd=str(H.ROOT), env=env, stdout=f,
                                                stderr=subprocess.STDOUT,
                                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))))
    for c, v, f, pr in procs:
        rc = pr.wait()
        f.close()
        if rc:
            raise RuntimeError(f'render {v} failed (exit {rc}): {OUT / f"render_{v}.log"}')
        log(f'rendered {v}')
    DEPTH_RENDERS = available_renders()
    return centres


def map_path(g, tag):
    return H.EXP / 'review' / BASE / 'ft_maps' / f'{BASE}_k{g:+03d}_{tag}_{BASE_MODEL}_tta_fwd.tif'


# --------------------------------------------------------------------------------------------------- labels
def runs_mask(pts, shape):
    """Exact pixel runs: consecutive point pairs [x0, y], [x1, y] paint row y from x0 to x1 inclusive (crop px).
    A malformed run list (odd length, a pair on two rows, x1 < x0) is an error, never a guess."""
    m = np.zeros(shape, bool)
    q = np.asarray(pts, np.int64).reshape(-1, 2)
    if len(q) % 2:
        raise ValueError(f'pixel runs need point pairs, got {len(q)} points')
    q = q.reshape(-1, 2, 2)
    if (q[:, 0, 1] != q[:, 1, 1]).any() or (q[:, 1, 0] < q[:, 0, 0]).any():
        raise ValueError('a pixel run must stay on one row and run left to right')
    ch, cw = shape
    for (x0, y), (x1, _) in q:
        if 0 <= y < ch:
            m[y, max(0, x0):min(cw, x1 + 1)] = True
    return m


def raster(pts, rad, shape, turns=None):
    """The explorer's stroke footprint (fl10_ink_explorer.Labels.stroke): PIL line of width 2r + end discs. turns: a
    stroke painted on a region shown with per-piece turns (its log entry's 'turns', [[x0, y0, x1, y1, t]]) was drawn
    on the screen; its footprint goes back to the crop frame through them (fl10_ink_hunt.turn_img).
    Radius 0 (2026-10-05, scripts/ink/label_port.py): pts are exact pixel runs instead (runs_mask), so labels ported
    from another sheet replay pixel for pixel; no brush stroke has radius 0 (the explorer's brush starts at 1)."""
    ch, cw = shape
    if float(rad) <= 0:
        m = runs_mask(pts, shape)
        return H.turn_img(m, [tuple(t) for t in turns]) if turns else m
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    rad = max(1, int(round(rad)))
    x0 = int(max(0, np.floor(pts[:, 0].min()) - rad - 1)); x1 = int(min(cw, np.ceil(pts[:, 0].max()) + rad + 2))
    y0 = int(max(0, np.floor(pts[:, 1].min()) - rad - 1)); y1 = int(min(ch, np.ceil(pts[:, 1].max()) + rad + 2))
    m = np.zeros(shape, bool)
    if x1 <= x0 or y1 <= y0:
        return m
    patch = Image.new('L', (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(patch)
    q = [(float(x - x0), float(y - y0)) for x, y in pts]
    if len(q) > 1:
        d.line(q, fill=255, width=2 * rad, joint='curve')
    for x, y in q:
        d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=255)
    m[y0:y1, x0:x1] = np.asarray(patch) > 0
    return H.turn_img(m, [tuple(t) for t in turns]) if turns else m


def painted_depth(view):
    return 0 if view.get('f', 'sheet') == 'sheet' else int(view.get('k', 0))


def depth_group(k):
    return min(DEPTH_RENDERS, key=lambda d: (abs(d - k), d))


def replay(base):
    """Per crop pixel: class (0 none, 1 ink, 2 not ink, 3 unsure), painted depth, stroke index."""
    _, _, cw, ch = H.REGIONS[base]['crop']
    cls = np.zeros((ch, cw), np.uint8)
    depth = np.zeros((ch, cw), np.int16)
    stroke = np.full((ch, cw), -1, np.int32)
    edits = [json.loads(s) for s in (LABELS / f'{base}_edits.jsonl').read_text(encoding='utf-8').splitlines() if s]
    for i, e in enumerate(edits):
        m = raster(e['pts'], e['radius'], (ch, cw), e.get('turns'))
        if e['erase']:
            cls[m], stroke[m] = 0, -1
            continue
        cls[m], depth[m], stroke[m] = CLASSES[e['cls']], painted_depth(e.get('view', {})), i
    return cls, depth, stroke, edits


def build_labels(base=BASE):
    """Replay -> positives/negatives with depth groups and sites on the crop grid (npz + json + QA figure)."""
    OUT.mkdir(parents=True, exist_ok=True)
    cls, depth, stroke, edits = replay(base)
    check = {}
    for c, cid in CLASSES.items():
        p = LABELS / f'{base}_{c}.png'
        saved = np.asarray(Image.open(p)) > 0 if p.exists() else np.zeros(cls.shape, bool)
        check[c] = dict(saved=int(saved.sum()), replayed=int((cls == cid).sum()),
                        mismatch=int(((cls == cid) != saved).sum()))
    log(f'replay vs saved masks: {check}')
    ink = (cls == 1) | (cls == 4)
    if not ink.any():
        raise SystemExit('no ink labels to train on')
    group = np.vectorize(depth_group, otypes=[np.int16])(depth)
    letter = cls == 4
    ring = np.zeros(cls.shape, bool)
    gl = group.copy()
    if letter.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(~letter, return_indices=True)
        ring = (dist >= RING_PX[0]) & (dist <= RING_PX[1]) & (cls == 0)
        gl = np.where(ring, group[iy, ix], group).astype(np.int16)
    pos = ink.copy()
    neg = ring | (cls == 2)
    # sites: ink linked within SITE_LINK_PX; background follows its nearest ink (explicit 'not ink' its own link)
    near = ndimage.distance_transform_edt(~ink) <= SITE_LINK_PX / 2.0
    comp, nsite = ndimage.label(near)
    site = comp.astype(np.int16)  # SITE_LINK_PX / 2 covers every letter ring
    sites = []
    order = sorted(range(1, nsite + 1), key=lambda s: np.nonzero(comp == s)[1].mean())
    remap = {old: new for new, old in enumerate(order, 1)}
    site = np.vectorize(lambda s: remap.get(int(s), 0), otypes=[np.int16])(site)
    for s in range(1, nsite + 1):
        m = (site == s) & (pos | neg)
        ys, xs = np.nonzero(m)
        strokes = sorted({int(v) for v in np.unique(stroke[(site == s) & pos])})
        sites.append(dict(site=s, bbox_xywh=[int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                                             int(ys.max() - ys.min() + 1)],
                          strokes=strokes, painted_depths=sorted({painted_depth(edits[i]['view']) for i in strokes}),
                          groups={int(g): dict(ink=int(((gl == g) & pos & (site == s)).sum()),
                                               background=int(((gl == g) & neg & (site == s)).sum()))
                                  for g in np.unique(gl[m])}))
    np.savez_compressed(OUT / f'labels_{base}.npz', pos=pos, neg=neg, group=gl, site=site, depth=depth,
                        stroke=stroke)
    summary = dict(base=base, created_utc=H.now(), replay_check=check, strokes=len(edits),
                   ring_px=RING_PX, site_link_px=SITE_LINK_PX, buffer_px=BUFFER_PX, depth_renders=DEPTH_RENDERS,
                   stroke_depth_to_group={str(k): int(depth_group(k)) for k in sorted(
                       {painted_depth(e.get('view', {})) for e in edits if not e['erase']})},
                   ink_px=int(pos.sum()), background_px=int(neg.sum()), sites=sites,
                   region_note='stroke log has no region; R2 (mesh surface) by stroke contrast, 15/18 strokes')
    H.write(OUT / f'labels_{base}.json', summary)
    for s in sites:
        log(f"site {s['site']}: bbox {s['bbox_xywh']} strokes {s['strokes']} depths {s['painted_depths']} "
            f"groups {s['groups']}")
    labels_figure(base, pos, neg, gl, site, sites)
    return summary


def labels_figure(base, pos, neg, gl, site, sites):
    """QA: each site's depth-sweep view at its main painted depth (max +-4, raw, as painted) with the positives
    (red) and background ring (cyan) the training uses."""
    rec = H.read(H.render_dir(base, 'd864') / 'surface_receipt.json')
    st = np.load(rec['surface_stack'], mmap_mode='r')
    idx = H.read(H.tifxyz_root(base) / 'tifxyz_index.json')['pieces'][0]
    cx, cy, _, _ = H.REGIONS[base]['crop']
    ox, oy = cx - int(round(idx['origin_uv'][0])), cy - int(round(idx['origin_uv'][1]))
    tiles = []
    for s in sites:
        x, y, w, h = s['bbox_xywh']
        x0, y0 = max(0, x - 40), max(0, y - 40)
        x1, y1 = min(pos.shape[1], x + w + 40), min(pos.shape[0], y + h + 40)
        g = max(s['groups'], key=lambda k: s['groups'][k]['ink'])
        k = int(g)
        v = np.asarray(st[max(0, 32 + k - 4):min(st.shape[0], 32 + k + 5), oy + y0:oy + y1, ox + x0:ox + x1]).max(0)
        rgb = np.repeat(v[..., None], 3, axis=2).astype(np.float32)
        sel = (site[y0:y1, x0:x1] == s['site']) & (gl[y0:y1, x0:x1] == g)
        p, n = pos[y0:y1, x0:x1] & sel, neg[y0:y1, x0:x1] & sel
        edge_p = p & ~ndimage.binary_erosion(p, iterations=2)
        rgb[edge_p] = (255, 40, 60)
        rgb[n] = rgb[n] * 0.7 + np.array((40, 210, 255)) * 0.3
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        ImageDraw.Draw(im).text((4, 4), f"site {s['site']}  view depth {k:+d}", fill=(255, 255, 0))
        tiles.append(im)
    W = sum(t.width for t in tiles) + 8 * (len(tiles) - 1)
    Hh = max(t.height for t in tiles)
    canvas = Image.new('RGB', (W, Hh), (0, 0, 0))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + 8
    canvas.save(OUT / f'labels_{base}_sites.png')


# -------------------------------------------------------------------------------------------------- geometry
class Geo:
    """Sheet crop pixel <-> render canvas pixel for one render (fl10_ink_review.sheet_sampler and its inverse)."""

    def __init__(self, base, render):
        rec = H.read(H.render_dir(base, render) / 'surface_receipt.json')
        prep = rec['prepare']
        if list(prep['render_crop_yxhw'][:2]) != [0, 0]:
            raise ValueError('cropped renders are not expected here')
        self.render = render
        self.rs = float(prep['sampling_contract']['render_scale'])
        self.ho, self.wo = prep['tifxyz_output_canvas_yx']
        idx = H.read(H.tifxyz_root(base) / 'tifxyz_index.json')['pieces'][0]
        self.hn, self.wn = idx['height'], idx['width']
        self.u0, self.v0 = idx['origin_uv']
        self.cx, self.cy, self.cw, self.ch = H.REGIONS[base]['crop']
        self.zarr = rec['surface_zarr']
        self.inference_mask = prep['output_inference_mask']
        self.offsets = prep['layer_offsets_voxels']

    def sheet_to_render(self, i, j):
        s = self.cx + np.asarray(i, np.float64) + 0.5 - self.u0
        t = self.cy + np.asarray(j, np.float64) + 0.5 - self.v0
        return (s - self.wn / 2.0) * self.rs + 0.5 * (self.wo - 1), (t - self.hn / 2.0) * self.rs + 0.5 * (self.ho - 1)

    def render_to_sheet(self, c, r):
        s = (np.asarray(c, np.float64) - 0.5 * (self.wo - 1)) / self.rs + self.wn / 2.0
        t = (np.asarray(r, np.float64) - 0.5 * (self.ho - 1)) / self.rs + self.hn / 2.0
        return s - 0.5 + self.u0 - self.cx, t - 0.5 + self.v0 - self.cy

    def same_grid(self, other):
        return (self.rs, self.ho, self.wo) == (other.rs, other.ho, other.wo)


def render_labels(geo, lab, r0, r1, c0, c1):
    """Nearest-sheet-pixel label for render rows r0:r1, cols c0:c1 (lab: crop-grid int8, -1 = ignore)."""
    cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    i, j = geo.render_to_sheet(cc, rr)
    i, j = np.rint(i).astype(np.int64), np.rint(j).astype(np.int64)
    inside = (i >= 0) & (i < lab.shape[1]) & (j >= 0) & (j < lab.shape[0])
    out = np.full(cc.shape, -1, np.int8)
    out[inside] = lab[j[inside], i[inside]]
    return out


def sample_to_sheet(geo, prob, r0, c0, mask):
    """Bilinear render-window probability at the centres of the crop pixels in `mask` -> (values, (ys, xs))."""
    ys, xs = np.nonzero(mask)
    c, r = geo.sheet_to_render(xs, ys)
    r, c = r - r0, c - c0
    h, w = prob.shape
    r_ = np.clip(r, 0, h - 1.000001)
    c_ = np.clip(c, 0, w - 1.000001)
    a, b = np.floor(r_).astype(np.int64), np.floor(c_).astype(np.int64)
    fr, fc = r_ - a, c_ - b
    v = (prob[a, b] * (1 - fr) * (1 - fc) + prob[a + 1, b] * fr * (1 - fc) + prob[a, b + 1] * (1 - fr) * fc
         + prob[a + 1, b + 1] * fr * fc)
    return v.astype(np.float32), (ys, xs)


# ------------------------------------------------------------------------------------------------ model / torch
def _load_inkcx(payload, ckpt, device):
    """The inkcx family (scripts/ink/inkcx_models.py, 2026-10-07: a from-scratch ConvNeXt-block U-Net on the same
    17-layer robust-norm contract): built from the payload's own config, strict load of 'model' (the EMA weights
    when the trainer saved them), the same (model, payload, info) triple as the koine path. The vendored koine
    runtime is not touched."""
    import sys
    from pathlib import Path
    ink_dir = str(Path(__file__).resolve().parents[1] / 'ink')
    if ink_dir not in sys.path:
        sys.path.insert(0, ink_dir)
    import inkcx_models as X
    cfg = payload['config']
    if int(cfg.get('in_depth', Z_DEPTH)) != Z_DEPTH:
        raise RuntimeError(f'{ckpt}: inkcx in_depth {cfg.get("in_depth")} != the {Z_DEPTH}-layer contract')
    model = X.build(cfg)
    key = 'model' if 'model' in payload else 'model_raw'
    model.model.load_state_dict(payload[key], strict=True)
    model.eval()
    # 2026-10-12 (worker ink model): an inkcx checkpoint trained on turn-masked inputs declares it exactly as a koine one
    # does (load_model below); without this line every reader path would read it unmasked.
    model.turn_mask = payload.get('turn_mask')
    model.sheet_colour_mask = payload.get('sheet_colour_mask')
    return model.to(device), payload, dict(state_key=key, unexpected_keys=0, family='inkcx')


def load_model(ckpt, device):
    import torch
    payload = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    return load_payload(payload, ckpt, device)


def load_payload(payload, ckpt, device):
    """The same loader for a standalone reader or self-contained veto members."""
    from ink import ink_context
    if (payload.get('config') or {}).get('model_type') == 'vesuvius_spatial_patch_depth_veto_v1':
        from ink import ink_spatial_patch_veto
        return ink_spatial_patch_veto.load(payload, ckpt, device, load_payload)
    if (payload.get('config') or {}).get('model_type') == 'vesuvius_patch_depth_veto_v1':
        from ink import ink_patch_veto
        return ink_patch_veto.load(payload, ckpt, device, load_payload)
    if (payload.get('config') or {}).get('model_type') == 'vesuvius_depth_profile_veto_v1':
        from ink import ink_depth_veto
        return ink_depth_veto.load(payload, ckpt, device, load_payload)
    if (payload.get('config') or {}).get('model_type') in ('vesuvius_ink_suppression_v1','vesuvius_ink_suppression_target_depth_v2'):
        from ink import ink_suppression
        return ink_suppression.load(payload, ckpt, device, load_payload)
    if str((payload.get('config') or {}).get('model_type', '')).startswith('inkcx'):
        model, payload, info = _load_inkcx(payload, ckpt, device)
        ink_context.bind(model, payload['config'])
        return model, payload, info
    from scrollunwrap.ink9um import activate_vendored_runtime
    activate_vendored_runtime()
    from koine_machines.inference import infer as I
    from koine_machines.models.input_padding import configured_input_pad_depth
    from koine_machines.models.make_model import make_model
    from ink import ink_surface_band as SB
    cfg = I.normalize_training_config_for_inference(SB.builder_config(payload['config']))
    cfg = I.resolve_tifxyz_pretrained_backbone_config(cfg, checkpoint_path=ckpt)
    from ink import ink_depth_position as DP
    net = DP.install(make_model(DP.builder_config(cfg)), cfg)
    if payload.get('activation'):                     # a declared activation (ink/ink_activation.py); none: as built
        from ink import ink_activation
        ink_activation.install(net, payload['activation'])
    key, sd = I.extract_state_dict_entry_from_payload(payload, ckpt, prefer_ema=True)
    inc = net.load_state_dict(sd, strict=False)
    DP.check_loaded_state(inc, cfg)
    if I.inference_preprocessing_from_config(cfg) != 'tifxyz_robust' or I.inference_depth_from_config(cfg) != Z_DEPTH:
        raise RuntimeError('this fine-tune assumes the tifxyz_robust 17-layer ink_9um contract')
    model = I.TargetHeadWrapper(net, target_name=I.infer_target_name_from_config(cfg),
                                input_pad_depth_to=configured_input_pad_depth(cfg))
    # 2026-10-12: a checkpoint trained on turn-masked inputs (scripts/ink/turnmask*.py) declares it; every reader path
    # (readerv2_annotate.patch_prob, its fine-tunes) applies the same mask. None for every earlier checkpoint.
    model.turn_mask = payload.get('turn_mask')
    model.sheet_colour_mask = payload.get('sheet_colour_mask')
    ink_context.bind(model, cfg)
    DP.bind(model, cfg.get('target_depth_position'))
    SB.bind(model, payload['config'])
    return model.to(device), payload, dict(state_key=key, unexpected_keys=len(inc.unexpected_keys))


def robust_norm(x):
    """koine normalize_robust per sample on the GPU: clip to the 1/99 percentiles, (x - median) / (1.4826 MAD),
    with its fallbacks (pre-clip std, half the percentile span, 1) when the MAD vanishes. x: (B, ...) float32."""
    import torch
    b = x.shape[0]
    f = x.reshape(b, -1)
    q = torch.quantile(f, torch.tensor([0.01, 0.99], device=f.device, dtype=f.dtype), dim=1)
    lo, hi = q[0][:, None], q[1][:, None]
    std_pre = f.std(dim=1, unbiased=False, keepdim=True)
    g = torch.minimum(torch.maximum(f, lo), hi)
    med = torch.quantile(g, 0.5, dim=1, keepdim=True)
    mad = 1.4826 * torch.quantile((g - med).abs(), 0.5, dim=1, keepdim=True)
    span = (hi - lo) / 2.0
    one = torch.ones_like(mad)
    scale = torch.where(mad >= 1e-6, mad, torch.where(std_pre >= 1e-6, std_pre, torch.where(span >= 1e-6, span, one)))
    return torch.nan_to_num((g - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).reshape(x.shape)


def logits_full(model, x):
    import torch.nn.functional as F
    logits = model(x)
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits.float(), size=x.shape[-2:], mode='bilinear', align_corners=False)
    return logits


def masked_loss(logits, lab):
    import torch
    import torch.nn.functional as F
    m = (lab >= 0).float()
    y = (lab == 1).float()
    t = y * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING
    z = logits[:, 0].float()
    bce = (F.binary_cross_entropy_with_logits(z, t, reduction='none') * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * y * m).sum() + 1) / ((p * m).sum() + (y * m).sum() + 1)
    return bce + dice, bce, dice


def class_losses(logits, lab):
    """Diagnostics only, no gradient (2026-10-13, user: "for fine-tuning, separate the loss function into loss_ink and
    loss_notink for diagnostics, please" -- the fine-tunes painted MORE of the user's not-ink strokes than their base):
    masked_loss's BCE split by label class (each class's mean, against the same smoothed targets it optimizes), each
    class's mean probability, its share at p >= .5, and the pixel counts. None for a class with no pixel."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        z = logits[:, 0].float()
        ink, bg = lab == 1, lab == 0
        t = ink.float() * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING
        b = F.binary_cross_entropy_with_logits(z, t, reduction='none')
        p = torch.sigmoid(z)
        out = {}
        for k, sel in (('ink', ink), ('notink', bg)):
            n = int(sel.sum())
            out[f'n_{k}'] = n
            out[f'loss_{k}'] = float(b[sel].mean()) if n else None
            out[f'p_{k}'] = float(p[sel].mean()) if n else None
            out[f'ge05_{k}'] = float((p[sel] >= 0.5).float().mean()) if n else None
    return out


def hann2d(n):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
    return np.maximum(np.outer(w, w), 1e-3).astype(np.float32)


def origins(lo, hi, n):
    """Patch starts (stride INFER_STRIDE) whose union covers [lo, hi) inside [0, n)."""
    a = max(0, min(lo - PATCH // 4, n - PATCH))
    b = max(0, min(hi - PATCH + PATCH // 4, n - PATCH))
    out = list(range(a, b + 1, INFER_STRIDE))
    if out[-1] != b:
        out.append(b)
    return out


def predict_window(model, vol, r0, r1, c0, c1, device, tta=True):
    """Blended probability over render rows r0:r1, cols c0:c1 of a (28, H, W) render: forward layer order, layers
    Z_START..+17, 128 px patches at stride 64, Hann weights, 4-way mirror TTA."""
    import torch
    n_h, n_w = vol.shape[1:]
    ys, xs = origins(r0, r1, n_h), origins(c0, c1, n_w)
    ya, yb, xa, xb = ys[0], ys[-1] + PATCH, xs[0], xs[-1] + PATCH
    block = np.asarray(vol[Z_START:Z_START + Z_DEPTH, ya:yb, xa:xb])
    acc = np.zeros((yb - ya, xb - xa), np.float32)
    wsum = np.zeros_like(acc)
    wt = hann2d(PATCH)
    pos = [(y, x) for y in ys for x in xs if block[:, y - ya:y - ya + PATCH, x - xa:x - xa + PATCH].any()]
    flips = [(), (-1,), (-2,), (-2, -1)] if tta else [()]
    for i in range(0, len(pos), INFER_BATCH):
        chunk = pos[i:i + INFER_BATCH]
        x = np.stack([block[:, y - ya:y - ya + PATCH, x_ - xa:x_ - xa + PATCH] for y, x_ in chunk])
        xt = robust_norm(torch.from_numpy(x).to(device).float())[:, None]
        p = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for f in flips:
                xi = torch.flip(xt, f) if f else xt
                pi = torch.sigmoid(logits_full(model, xi).float())[:, 0]
                p = p + (torch.flip(pi, f) if f else pi)
        p = (p / len(flips)).cpu().numpy()
        for (y, x_), pp in zip(chunk, p):
            acc[y - ya:y - ya + PATCH, x_ - xa:x_ - xa + PATCH] += pp * wt
            wsum[y - ya:y - ya + PATCH, x_ - xa:x_ - xa + PATCH] += wt
    prob = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), 0).astype(np.float32)
    return prob[r0 - ya:r1 - ya, c0 - xa:c1 - xa]


# --------------------------------------------------------------------------------------------------- training
def load_label_arrays(base=BASE):
    z = np.load(OUT / f'labels_{base}.npz')
    return {k: z[k] for k in z.files}, H.read(OUT / f'labels_{base}.json')


def fold_mask(L, fold):
    """Crop-grid label map for training: 1 ink, 0 background, -1 ignore; held-out site (+BUFFER_PX) removed."""
    lab = np.full(L['pos'].shape, -1, np.int8)
    lab[L['neg']] = 0
    lab[L['pos']] = 1
    if fold != 'all':
        held = L['site'] == int(fold)
        held &= L['pos'] | L['neg']
        near = ndimage.distance_transform_edt(~held) <= BUFFER_PX
        lab[near] = -1
    return lab


class DepthWindow:
    """One depth group's render window around its training labels, in RAM."""

    def __init__(self, geo, lab_crop, group_mask):
        ys, xs = np.nonzero(group_mask & (lab_crop >= 0))
        c, r = geo.sheet_to_render(xs, ys)
        m = PATCH
        self.r0 = int(max(0, np.floor(r.min()) - m)); self.r1 = int(min(geo.ho, np.ceil(r.max()) + m + 1))
        self.c0 = int(max(0, np.floor(c.min()) - m)); self.c1 = int(min(geo.wo, np.ceil(c.max()) + m + 1))
        self.vol = np.asarray(zarr.open(geo.zarr, mode='r')['0'][:, self.r0:self.r1, self.c0:self.c1])
        gl = np.where(group_mask, lab_crop, -1).astype(np.int8)
        self.lab = render_labels(geo, gl, self.r0, self.r1, self.c0, self.c1)
        self.pos = np.argwhere(self.lab == 1)
        self.neg = np.argwhere(self.lab == 0)
        self.render = geo.render


def training_windows(fold):
    L, meta = load_label_arrays()
    lab = fold_mask(L, fold)
    wins = []
    ref = Geo(BASE, DEPTH_RENDERS[0])
    for g, render in DEPTH_RENDERS.items():
        gm = L['group'] == g
        if not (gm & (lab >= 0)).any():
            continue
        geo = Geo(BASE, render)
        if not geo.same_grid(ref):
            raise RuntimeError(f'{render}: not on the {ref.render} grid')
        w = DepthWindow(geo, lab, gm)
        if len(w.pos) == 0 or len(w.neg) == 0:
            continue
        wins.append(w)
        log(f'fold {fold}: depth {g:+d} ({render}) window {w.vol.shape} ink {len(w.pos)} background {len(w.neg)} '
            f'render px')
    return wins


def sample_batch(wins, rng):
    weights = np.array([len(w.pos) + len(w.neg) for w in wins], np.float64)
    x = np.zeros((BATCH, Z_DEPTH, PATCH, PATCH), np.uint8)
    y = np.full((BATCH, PATCH, PATCH), -1, np.int8)
    for b in range(BATCH):
        w = wins[rng.choice(len(wins), p=weights / weights.sum())]
        pts = w.pos if rng.random() < 0.5 else w.neg
        pr, pc = pts[rng.integers(len(pts))]
        hh, ww = w.lab.shape
        r = int(np.clip(pr - rng.integers(PATCH // 4, 3 * PATCH // 4), 0, max(0, hh - PATCH)))
        c = int(np.clip(pc - rng.integers(PATCH // 4, 3 * PATCH // 4), 0, max(0, ww - PATCH)))
        z = Z_START + int(rng.integers(-Z_JITTER, Z_JITTER + 1))
        xi = w.vol[z:z + Z_DEPTH, r:r + PATCH, c:c + PATCH]
        yi = w.lab[r:r + PATCH, c:c + PATCH]
        k = int(rng.integers(4))
        xi, yi = np.rot90(xi, k, axes=(1, 2)), np.rot90(yi, k)
        if rng.random() < 0.5:
            xi, yi = xi[:, :, ::-1], yi[:, ::-1]
        x[b, :, :xi.shape[1], :xi.shape[2]] = xi
        y[b, :yi.shape[0], :yi.shape[1]] = yi
    return x, y


def train(fold):
    import torch
    out = OUT / f'fold_{fold}'
    if (out / 'receipt.json').exists():
        log(f'fold {fold}: trained already')
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    dev = torch.device('cuda')
    ckpt = H.models()[BASE_MODEL]
    model, payload, info = load_model(ckpt, dev)
    if payload.get('turn_mask'):
        raise SystemExit(f'{ckpt} reads turn-masked inputs; tune it with readerv2_annotate (it masks its windows)')
    wins = training_windows(fold)
    model.train()
    if OPTIMIZER == 'adamw':
        lr0 = LR_ADAMW
        opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=WD)
    elif OPTIMIZER == 'sgd':
        lr0 = LR
        opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=MOMENTUM, nesterov=True, weight_decay=WD)
    else:
        raise ValueError(f'fine-tune optimizer {OPTIMIZER!r} (adamw | sgd)')
    scaler = torch.amp.GradScaler('cuda')
    t0 = time.time()
    hist = []
    with (out / 'train_log.jsonl').open('w') as flog:
        for step in range(STEPS):
            lr = lr0 * min(1.0, (step + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
            for g in opt.param_groups:
                g['lr'] = lr
            xb, yb = sample_batch(wins, rng)
            x = robust_norm(torch.from_numpy(xb).to(dev).float())[:, None]
            lab = torch.from_numpy(yb).to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = logits_full(model, x)
            loss, bce, dice = masked_loss(logits.float(), lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP))
            scaler.step(opt)
            scaler.update()
            rec = dict(step=step, lr=lr, loss=float(loss), bce=float(bce), dice=float(dice), grad_norm=gn,
                       s=round(time.time() - t0, 1))
            hist.append(rec)
            flog.write(json.dumps(rec) + '\n')
            if step % 25 == 0 or step == STEPS - 1:
                m = np.mean([h['loss'] for h in hist[-25:]])
                log(f'fold {fold} step {step:4d} lr {lr:.2e} loss {m:.4f} (bce {float(bce):.4f} dice '
                    f'{float(dice):.4f}) |g| {gn:.2f} {time.time() - t0:.0f}s '
                    f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
    torch.save(dict(model=model.model.state_dict(), config=payload['config'], step=STEPS,
                    finetune=dict(base=str(ckpt), fold=fold, steps=STEPS, batch=BATCH, lr=lr0, seed=SEED,
                                  optimizer=OPTIMIZER)),
               out / 'model.pth')
    H.write(out / 'receipt.json', dict(fold=fold, base_checkpoint=str(ckpt), base_sha256=H.sha256(ckpt), load=info,
                                       windows=[dict(render=w.render, shape=list(w.vol.shape), ink=len(w.pos),
                                                     background=len(w.neg)) for w in wins],
                                       steps=STEPS, batch=BATCH, lr=lr0, optimizer=OPTIMIZER,
                                       momentum=MOMENTUM if OPTIMIZER == 'sgd' else None, weight_decay=WD,
                                       warmup=WARMUP, clip=CLIP, label_smoothing=LABEL_SMOOTHING, seed=SEED,
                                       z_start=Z_START, z_jitter=Z_JITTER, seconds=round(time.time() - t0, 1),
                                       final_loss_mean25=float(np.mean([h['loss'] for h in hist[-25:]])),
                                       first_loss_mean25=float(np.mean([h['loss'] for h in hist[:25]])),
                                       gpu=H.role_uuid('explain') or os.environ.get('CUDA_VISIBLE_DEVICES', ''),
                                       created_utc=H.now(), screening_only=True))
    del model
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------------- scoring
def auc(p, y):
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(p, y):
    if y.sum() == 0:
        return float('nan')
    o = np.argsort(-p, kind='mergesort')
    ps, ys = p[o], y[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]          # the end of each tie group = one threshold
    prec = tp[last] / (tp[last] + fp[last])
    rec = tp[last] / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def scores(p, y):
    pred = p >= 0.5
    tpr = float((pred & y).sum() / max(1, y.sum()))
    tnr = float((~pred & ~y).sum() / max(1, (~y).sum()))
    return dict(n_ink=int(y.sum()), n_background=int((~y).sum()), auc=auc(p, y), ap=average_precision(p, y),
                balanced_accuracy=(tpr + tnr) / 2, ink_mean=float(p[y].mean()), background_mean=float(p[~y].mean()))


def site_predictions(model, dev, L, s, cache):
    """Held-out pixels of site s: probability of `model` at each pixel's depth render, label."""
    ps, ys = [], []
    for g, render in DEPTH_RENDERS.items():
        sel = (L['site'] == s) & (L['group'] == g) & (L['pos'] | L['neg'])
        if not sel.any():
            continue
        geo = Geo(BASE, render)
        yy, xx = np.nonzero(sel)
        c, r = geo.sheet_to_render(xx, yy)
        r0, r1 = int(max(0, np.floor(r.min()) - 2)), int(min(geo.ho, np.ceil(r.max()) + 3))
        c0, c1 = int(max(0, np.floor(c.min()) - 2)), int(min(geo.wo, np.ceil(c.max()) + 3))
        if render not in cache:
            cache[render] = zarr.open(geo.zarr, mode='r')['0']
        prob = predict_window(model, cache[render], r0, r1, c0, c1, dev)
        v, (ys_, xs_) = sample_to_sheet(geo, prob, r0, c0, sel)
        ps.append(v)
        ys.append(L['pos'][ys_, xs_])
    return np.concatenate(ps), np.concatenate(ys)


def evaluate():
    import torch
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    dev = torch.device('cuda')
    L, meta = load_label_arrays()
    sites = [s['site'] for s in meta['sites']]
    cache = {}
    base, _, _ = load_model(H.models()[BASE_MODEL], dev)
    base.eval()
    res = dict(base_model=BASE_MODEL, created_utc=H.now(), sites={}, protocol=__doc__.split('Protocol')[1].split(
        '\n\n')[0].strip(), screening_only=True)
    pooled = {'base': ([], []), 'finetuned': ([], [])}
    for s in sites:
        if not (OUT / f'fold_{s}' / 'model.pth').exists():
            log(f'site {s}: fold not trained, skipped')
            continue
        pb, yb = site_predictions(base, dev, L, s, cache)
        ft, _, _ = load_model(OUT / f'fold_{s}' / 'model.pth', dev)
        ft.eval()
        pf, yf = site_predictions(ft, dev, L, s, cache)
        del ft
        torch.cuda.empty_cache()
        assert np.array_equal(yb, yf)
        res['sites'][str(s)] = dict(base=scores(pb, yb), finetuned=scores(pf, yf))
        pooled['base'][0].append(pb); pooled['base'][1].append(yb)
        pooled['finetuned'][0].append(pf); pooled['finetuned'][1].append(yf)
        np.savez_compressed(OUT / f'eval_site{s}.npz', base=pb, finetuned=pf, ink=yb)
        b, f = res['sites'][str(s)]['base'], res['sites'][str(s)]['finetuned']
        log(f"site {s}: ink {b['n_ink']} bg {b['n_background']} | AUC base {b['auc']:.3f} -> ft {f['auc']:.3f} | "
            f"AP {b['ap']:.3f} -> {f['ap']:.3f} | bal.acc {b['balanced_accuracy']:.3f} -> {f['balanced_accuracy']:.3f}")
    if pooled['base'][0]:
        res['pooled'] = {k: scores(np.concatenate(v[0]), np.concatenate(v[1])) for k, v in pooled.items()}
        b, f = res['pooled']['base'], res['pooled']['finetuned']
        log(f"POOLED held-out: AUC base {b['auc']:.3f} -> ft {f['auc']:.3f} | AP {b['ap']:.3f} -> {f['ap']:.3f} | "
            f"bal.acc {b['balanced_accuracy']:.3f} -> {f['balanced_accuracy']:.3f}")
    H.write(OUT / 'eval.json', res)
    return res


# ------------------------------------------------------------------------------------------------------ maps
def region_maps():
    """Full-region maps of the base and the 'all' model at every depth render, on the sheet crop grid."""
    import torch
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    dev = torch.device('cuda')
    (H.EXP / 'review' / BASE / 'ft_maps').mkdir(parents=True, exist_ok=True)
    tags = [('base', H.models()[BASE_MODEL]), (f'ftall-{OUT.name}', OUT / 'fold_all' / 'model.pth')]
    for tag, ckpt in tags:
        if not Path(ckpt).exists():
            log(f'{tag}: no checkpoint, skipped')
            continue
        model = None
        for g, render in DEPTH_RENDERS.items():
            path = map_path(g, tag)
            if path.exists():
                continue
            if model is None:
                model, _, _ = load_model(ckpt, dev)
                model.eval()
            geo = Geo(BASE, render)
            t0 = time.time()
            vol = zarr.open(geo.zarr, mode='r')['0']
            prob = predict_window(model, vol, 0, geo.ho, 0, geo.wo, dev)
            inf = tifffile.imread(geo.inference_mask) > 0
            prob[~inf] = 0
            rows, cols = sheet_rows_cols(geo)
            sheet = bilinear(prob, rows, cols)
            tifffile.imwrite(path, np.clip(np.rint(sheet * 255), 0, 255).astype(np.uint8), compression='zlib')
            log(f'map {path.name}: {time.time() - t0:.0f} s')
        del model
        torch.cuda.empty_cache()


def sheet_rows_cols(geo):
    cols, rows = geo.sheet_to_render(np.arange(geo.cw), np.arange(geo.ch))
    return rows, cols


def bilinear(img, rows, cols):
    h, w = img.shape
    r0 = np.clip(np.floor(rows).astype(np.int64), 0, h - 1)
    c0 = np.clip(np.floor(cols).astype(np.int64), 0, w - 1)
    r1, c1 = np.clip(r0 + 1, 0, h - 1), np.clip(c0 + 1, 0, w - 1)
    fr = np.clip(rows - np.floor(rows), 0, 1).astype(np.float32)[:, None]
    fc = np.clip(cols - np.floor(cols), 0, 1).astype(np.float32)[None, :]
    top = img[r0][:, c0] * (1 - fc) + img[r0][:, c1] * fc
    bot = img[r1][:, c0] * (1 - fc) + img[r1][:, c1] * fc
    return top * (1 - fr) + bot * fr


# --------------------------------------------------------------------------------------------------- selftest
def selftest():
    import torch
    rng = np.random.default_rng(0)
    # scoring
    y = np.array([1, 1, 0, 0, 1, 0], bool)
    assert abs(auc(np.array([.9, .8, .7, .1, .6, .2]), y) - 8 / 9) < 1e-9
    assert auc(np.array([.5] * 6), y) == 0.5
    assert abs(average_precision(np.array([.9, .8, .7, .1, .6, .2]), y) - (1 + 1 + 3 / 4) / 3) < 1e-9
    # robust normalisation against koine's
    from scrollunwrap.ink9um import activate_vendored_runtime
    activate_vendored_runtime()
    from vesuvius.image_proc.intensity.normalization import normalize_robust
    for trial in range(3):
        x = rng.integers(0, 256, (2, 17, 32, 32)).astype(np.float32)
        if trial == 2:
            x[1] = 7.0                                            # constant patch: the MAD fallback
        got = robust_norm(torch.from_numpy(x)).numpy()
        for b in range(2):
            ref = normalize_robust(x[b].copy())
            assert np.allclose(got[b], ref, atol=1e-4), (trial, b, np.abs(got[b] - ref).max())
    # class_losses (2026-10-13): masked_loss's BCE split by class -- the count-weighted mean of the two class losses is
    # masked_loss's BCE; probabilities and shares per class; an ignored pixel (-1) counts nowhere; an empty class -> None
    lg = torch.tensor([[[[2.0, -2.0], [0.0, 3.0]]]])                  # (B=1, C=1, 2, 2)
    lb = torch.tensor([[[1, 0], [0, -1]]], dtype=torch.int8)
    cl = class_losses(lg, lb)
    _, bce_all, _ = masked_loss(lg, lb)
    assert (cl['n_ink'], cl['n_notink']) == (1, 2), cl
    assert abs((cl['loss_ink'] * 1 + cl['loss_notink'] * 2) / 3 - float(bce_all)) < 1e-5, (cl, float(bce_all))
    assert abs(cl['p_ink'] - float(torch.sigmoid(torch.tensor(2.0)))) < 1e-6 and cl['ge05_ink'] == 1.0
    assert abs(cl['p_notink'] - float((torch.sigmoid(torch.tensor(-2.0)) + 0.5) / 2)) < 1e-6 and cl['ge05_notink'] == 0.5
    cl0 = class_losses(lg, torch.full((1, 2, 2), -1, dtype=torch.int8))
    assert cl0['n_ink'] == 0 and cl0['loss_ink'] is None and cl0['p_notink'] is None
    # stroke raster = the explorer's PIL footprint: a width-6 line (rows 8..13) capped by radius-3 discs (7..13)
    m = raster([[10, 10], [20, 10]], 3, (30, 40))
    assert m[:, 15].sum() == 6 and m[:, 10].sum() == 7 and m[10].sum() == 17 and m[10, 7:24].all()
    # radius 0: exact pixel runs (ported labels), clipped to the crop, malformed lists refused
    m0 = raster([[3, 2], [5, 2], [0, 7], [0, 7], [38, 29], [45, 29]], 0, (30, 40))
    assert m0.sum() == 3 + 1 + 2 and m0[2, 3:6].all() and m0[7, 0] and m0[29, 38:40].all()
    for bad in ([[1, 1], [2, 1], [3, 1]], [[1, 1], [2, 2]], [[4, 1], [2, 1]]):
        try:
            raster(bad, 0, (30, 40))
            raise AssertionError(f'malformed runs accepted: {bad}')
        except ValueError:
            pass
    # a stroke drawn on a region shown with per-piece turns replays through them into the crop frame
    tr = [[10, 5, 20, 15, 'flip_lr']]
    mt = raster([[12, 8]], 2, (30, 40), tr)
    assert np.array_equal(mt, H.turn_img(raster([[12, 8]], 2, (30, 40)), [tuple(tr[0])])) and mt[8, 17] and not mt[8, 12]
    # depth groups (2026-10-10: on a synthetic render table -- the real one is the PHerc0175A ink-hunt experiment's
    # renders, which the September clean-up removed, and the test failed on an empty table ever since)
    global DEPTH_RENDERS
    saved_renders = DEPTH_RENDERS
    DEPTH_RENDERS = {-28: 'k28', -9: 'k9', 0: 'c', 4: 'k4', 16: 'k16'}
    try:
        assert depth_group(3) == 4 and depth_group(15) == 16 and depth_group(17) == 16 and depth_group(0) == 0
        assert depth_group(-9) == -9 and depth_group(-5) == -9 and depth_group(-30) == -28 and depth_group(-3) == 0
    finally:
        DEPTH_RENDERS = saved_renders
    # missing-depth renders: covered depths need none; neighbours within 2 * tolerance share one render
    assert render_centres([3, 5, -8, 0], [-9, 0, 4]) == []
    assert render_centres([-15, -14, -12, 20, 12], [0, 4, 16]) == [-14, 12, 20]
    assert render_centres([7, 11, 12], [0]) == [9, 12] and render_centres([5], []) == [5]
    # sheet <-> render round trip on the real render geometry (when that experiment's render is on disk)
    geo = Geo(BASE, DEPTH_RENDERS[0]) if 0 in DEPTH_RENDERS else None
    if geo is None:
        print(f'  skipped: the render geometry checks (no {BASE} render under {H.EXP / "render"})', flush=True)
    i, j = (rng.uniform(0, geo.cw, 100), rng.uniform(0, geo.ch, 100)) if geo else (None, None)
    if geo:
        c, r = geo.sheet_to_render(i, j)
        i2, j2 = geo.render_to_sheet(c, r)
        assert np.allclose(i, i2) and np.allclose(j, j2)
    # patch origins cover the window
    for lo, hi, n in ((0, 1776, 1776), (500, 700, 1776), (0, 100, 1776), (1700, 1776, 1776)):
        o = origins(lo, hi, n)
        cov = np.zeros(n, bool)
        for a in o:
            cov[a:a + PATCH] = True
        assert cov[lo:hi].all() and o[0] >= 0 and o[-1] + PATCH <= n, (lo, hi, o)
    # bilinear sampling of a linear ramp is exact
    if geo:
        ramp = np.add.outer(np.arange(50.0), 2 * np.arange(60.0)).astype(np.float32)
        msk = np.zeros((geo.ch, geo.cw), bool)
        msk[100:103, 200:204] = True
        cc, rr = geo.sheet_to_render(np.array([200.0]), np.array([100.0]))
        r0, c0 = int(np.floor(rr[0])) - 5, int(np.floor(cc[0])) - 5
        v, (ys, xs) = sample_to_sheet(geo, ramp, r0, c0, msk)
        c_, r_ = geo.sheet_to_render(xs, ys)
        assert np.allclose(v, (r_ - r0) + 2 * (c_ - c0), atol=1e-3)
    # 2026-10-12: an inkcx checkpoint that declares a turn mask exposes it after loading (like a koine one);
    # an undeclared one reads None
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / 'ink'))
    import inkcx_models as X
    import selftest_scratch as SS
    cfg = X.model_config('inkcx_cnx', 't', width=8, stem_ch=4)
    net = X.build(cfg)
    decl = dict(module='scripts/ink/turnmask.py', kc=10, depth=21, params=dict(MODE='cap2'))
    with SS.scratch('fl10_ink_finetune') as d:
        torch.save(dict(model=net.model.state_dict(), config=dict(net.cfg), turn_mask=decl), d / 'masked.pth')
        torch.save(dict(model=net.model.state_dict(), config=dict(net.cfg)), d / 'plain.pth')
        mm, _, info = load_model(d / 'masked.pth', torch.device('cpu'))
        assert info['family'] == 'inkcx' and mm.turn_mask == decl
        mp, _, _ = load_model(d / 'plain.pth', torch.device('cpu'))
        assert mp.turn_mask is None
    print('fine-tune selftest: OK', flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['labels', 'train', 'eval', 'maps', 'run', 'selftest'])
    ap.add_argument('--fold', default='all')
    ap.add_argument('--run', default=None, help='an existing rNN (default: the latest); `run` always starts a new one')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        return selftest()
    if a.cmd == 'run':
        log(f'new run {new_run()}: labels snapshot {sorted(p.name for p in LABELS.iterdir())}')
    elif a.run or runs():
        use_run(a.run or runs()[-1])
    else:
        raise SystemExit('no fine-tune run yet: use `run`')
    if a.cmd == 'labels':
        build_labels()
    elif a.cmd == 'train':
        train(a.fold)
    elif a.cmd == 'eval':
        evaluate()
    elif a.cmd == 'maps':
        region_maps()
    elif a.cmd == 'run':
        try:
            set_status('renders')
            cls, depth, _, _ = replay(BASE)
            ensure_renders(np.unique(depth[(cls == 1) | (cls == 2) | (cls == 4)]))
            set_status('labels')
            meta = build_labels()
            for s in meta['sites']:
                set_status(f"fold {s['site']} of {len(meta['sites'])}")
                train(str(s['site']))
            set_status('held-out evaluation')
            evaluate()
            set_status('model on all labels')
            train('all')
            set_status('maps')
            region_maps()
            set_status('controls')
            import fl10_ink_finetune_controls as C      # its own copy of this module: point it at this run
            C.F.use_run(OUT.name)
            C.main()
            C.maps_vs_brightness()
            C.heldout_figure()
            set_status('done', done=True, finished_utc=H.now())
        except BaseException as e:
            set_status('failed', done=True, error=f'{type(e).__name__}: {e}', finished_utc=H.now())
            raise
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
