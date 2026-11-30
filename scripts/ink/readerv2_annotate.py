"""Reader-v2 annotation workspace: explorer region packs for boxes picked on an ink strip page, and the fine-tune
loop of reader-v2 on the user's labels. SCREENING / ANALYSIS ONLY: no letters are claimed from any of this.

Regions   a box (x, y, w, h) on <sheet>_readerv2_bestquality_ink_strip.tif is mapped back to the big sheet through
          the strip ledger (page pixel (x, y) of fragment f on line l shows source pixel
          (f.sx0 + x - margin - f.dx, f.sy0 + y - l.dy)). Its pack is that page crop of the 21-layer surface volume
          (sheet_layers: layer index inward, depth 0 = the mesh, 1 px = 1 voxel), the layer mask, the CT bake and
          every map of the region, so the explorer shows exactly the user's view and every painted pixel maps to
          one source pixel.
Labels    <WS>/labels/<R>_edits.jsonl replayed stroke by stroke with the explorer's rasteriser (checked against the
          saved masks): ink + complete letters, explicit 'not ink', and the ring RING_PX from letters as background;
          'unsure' strokes, the band nearer than RING_PX[0] and pixels off the surface are ignored.
Model     ONE MODEL PER SCROLL (user 2026-09-29: ink models are per scroll): each scroll's labels fine-tune their
          own copy of reader-v2-step040000 (the model that found the regions), end to end on 17-of-21 layer windows
          with the recipe's +-2 jitter (the windows of its best-quality mode), per-patch robust MAD, random rot90 /
          flips, BCE (label smoothing .5) + Dice on labelled pixels, SGD at a tenth of the recipe's step. A region's
          scroll is its spec's 'scroll', else its box up to the first '_' (PHerc0343_c -> PHerc0343).
Protocol  fixed before any score is seen, per scroll: labelled strokes linked within SITE_LINK_PX form sites. A
          site VERIFIES when the user painted ink or not ink inside the scroll's verification area (config
          'verify_areas', user 2026-09-29: annotate anywhere, verify only there; every site of a scroll without an
          area). Leave-one-site-out folds hold out each verifying site, train on the scroll's other labels wherever
          they are (labels within BUFFER_PX of the held-out site dropped), and score the site's labelled pixels
          inside the area against the untouched base checkpoint through the same inference on the same crop (mean
          of the three best-quality windows, 4-way flip TTA): ROC AUC, average precision, balanced accuracy at
          p = .5, pooled over the scroll's verifying sites. Control: the CT brightness the user painted in (max over
          +-4 layers about the painted depth) at the same pixels. The scroll's 'all' model (every label of that
          scroll) only makes maps of the area (of all the scroll's regions without one) for eyes, never a claim.
Runs      each `run` (every scroll with ink, or `--scroll S` only: the explorer's Retrain passes the scroll on
          screen) is a new <WS>/finetune/rNN with a snapshot of the labels at its start and one folder per scroll it
          trains (<run>/<scroll>/fold_*, eval.json, controls.json, heldout_sites.png); its status.json feeds the
          explorer's fine-tune panel (one row per scroll), which starts runs with the Retrain button.
Device    the config's 'gpu' {uuid, fraction} pins one card and caps this process's share of it (the build machine
          shares its PRO 6000); without it: the caller's CUDA_VISIBLE_DEVICES, the first CUDA device torch sees, or
          else the CPU (about 25x slower than a GPU).

    python/.venv/Scripts/python.exe scripts/ink/readerv2_annotate.py build        # region packs + base maps
    python/.venv/Scripts/python.exe scripts/ink/readerv2_annotate.py run          # new rNN on the labels now
    python/.venv/Scripts/python.exe scripts/ink/readerv2_annotate.py workspace    # workspace.json only (turns, areas)
    python/.venv/Scripts/python.exe scripts/ink/readerv2_annotate.py selftest
Viewer:   python/.venv/Scripts/python.exe scripts/first_letters/fl10_ink_explorer.py --workspace <WS>
Checks:   python/.venv/Scripts/python.exe scripts/ink/label_consistency.py oof | lolo --target LINE   (which labels the
          rest contradict, which line pulls a target the wrong way); scripts/ink/stroke_review.py applies the decisions
Hand-off: python/.venv/Scripts/python.exe scripts/ink/annotation_zip.py export | install <zip>   (lines, labels and
          fine-tuned models in one zip for another machine; `adopt-labels --from <its workspace>` takes its labels)

Regions are strip-page boxes ('page_box', mapped through the strip ledger) or sheet-grid boxes ('source_box'
[x, y, w, h] on the big sheet, one fragment). A WHOLE SHEET (config 'sheets', user 2026-09-29: "let me annotate
*all* of pherc211 and pherc343") is served as one region per line of its strip page (<prefix>_lineNN, the line's
page box tight to its fragments), so every covered page pixel is in exactly one region and each region stays the
size the explorer draws quickly. A box region superseded by its whole sheet moves to 'retired_regions': the build
moves its painted strokes onto the lines (migrate_labels: exact whole-pixel shifts, masks replayed from the moved
log, old files archived in labels/migrated/) and carries its comparison maps onto the lines it reaches. Every
region gets a layer-reversed reader-v2 control built here, the
v8-in maps that exist in ink_outs/v8in, and the config's 'overlays' (sheet-grid rasters for the eyes: the team's
2.4 um ink maps and labels carried onto the PHerc0139 sheet). `build --only R ...` builds some regions and keeps the
others; `build --refresh-maps` rewrites the map catalogues from their sources without new stacks or base maps.
RV2A_GPU=<uuid|index> pins a build to another card than the config's.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]      # the repo, or the folder of a packed annotator
sys.path.insert(0, str(ROOT / 'scripts'))
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names
# this machine's config: $RV2A_CONFIG, else configs/ink/readerv2_annotate.local.json (gitignored: a new box's
# own workspace and sheets, docs/toolchain-port.md), else the tracked one (SPICYBOY's live workspace)
CONFIG = TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG')
_CALLER_GPUS = os.environ.get('CUDA_VISIBLE_DEVICES')     # F pins the fl10 loop's card at import: restored below
sys.path.insert(0, str(ROOT / 'scripts/first_letters'))
import fl10_ink_finetune as F  # noqa: E402  -- the fl10 loop's rasteriser, normalisation, loss, scores, loader
import fl10_ink_hunt as H  # noqa: E402
import line_stack as LS  # noqa: E402  -- a pack's stack: stack.npy or its window into the sheet volume (2026-10-21)
import fragment_turn as FT  # noqa: E402  -- a fragment's turn (2026-10-24): its crop is its source block turned

GPU = H.read(CONFIG).get('gpu') or {}            # {uuid | role, fraction}: see gpu_pin() and gpu(); torch is not up yet
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'


def gpu_pin(cfg_gpu, env, role_uuid=None):
    """The CUDA_VISIBLE_DEVICES this process runs with, or None to leave the caller's environment as it is.
    A job of the workload orchestrator (ORCH_JOB_ID; docs/orchestrator.md) keeps the card the orchestrator gave it
    ('' = no card for a CPU job), so neither the config's card nor RV2A_GPU may move it; RV2A_GPU pins another card
    for this process only (a build on another card); then the config's gpu.uuid; then the card of the config's
    gpu.role (default 'annotation') from the machine file, configs/machine.json (fl10_ink_hunt.role_uuid,
    2026-10-10: a clone on another box names its cards there, not here); else the caller's."""
    if env.get('ORCH_JOB_ID'):
        return env.get('CUDA_VISIBLE_DEVICES') or ''
    if env.get('RV2A_GPU'):
        return env['RV2A_GPU']
    if cfg_gpu.get('uuid'):
        return cfg_gpu['uuid']
    u = (role_uuid or H.role_uuid)(cfg_gpu.get('role') or 'annotation')
    if u:
        return u
    return env.get('CUDA_VISIBLE_DEVICES')


_env = {k: v for k, v in os.environ.items() if k != 'CUDA_VISIBLE_DEVICES'}   # the caller's, with F's import-time pin undone
if _CALLER_GPUS is not None:
    _env['CUDA_VISIBLE_DEVICES'] = _CALLER_GPUS
_pin = gpu_pin(GPU, _env)
if not _env.get('ORCH_JOB_ID') and not _env.get('RV2A_GPU'):
    # a card the config or the machine file names must exist (2026-10-13: SPICYBOY's uuid in the tracked config hid
    # every card on other machines); an orchestrator job's card and RV2A_GPU are the caller's own choice
    TE.check_card(_pin if _pin and _pin == (GPU.get('uuid') or H.role_uuid(GPU.get('role') or 'annotation')) else None,
                  'readerv2_annotate (configs/ink/readerv2_annotate.json gpu, or the machine file\'s '
                  f'{GPU.get("role") or "annotation"} role)')
if _pin is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    # '' = no card. On Windows assigning '' DELETES the variable from the process environment (the CRT's
    # _wputenv("X=")) while os.environ still shows '', and CUDA then sees every card: 2026-10-13, a CPU-only accept's
    # strip rebuild inferred on a busy card, hit CUDA OOM and hung in the driver (job 6981). '-1' = no device.
    os.environ['CUDA_VISIBLE_DEVICES'] = _pin or '-1'

import tifffile  # noqa: E402
import zarr  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CLASSES = {'ink': 1, 'notink': 2, 'unsure': 3, 'letter': 4}
LABEL_POLICY = 'letter-ring-v1'  # legacy ink remains positive, without inferred background
RING_PX = (20.0, 48.0)          # background ring around complete letters only (sheet px)
SITE_LINK_PX = 300              # labelled strokes this close belong to one site
BUFFER_PX = 128                 # training labels this close to a held-out site are dropped
PATCH = F.PATCH                 # 128
Z_DEPTH = 17                    # the model's layers: 17 of the volume's 21
WINDOWS = (0, 2, 4)             # best quality: the centred window [2, 19) and +-2 layers (= the recipe's jitter)
STEPS, BATCH, LR, MOMENTUM, WD, WARMUP, CLIP = 400, 16, 1e-3, 0.9, 3e-5, 40, 1.0
# 2026-10-13 (user: "OK, switch everything to AdamW"): the fine-tune's optimizer. SGD (LR, MOMENTUM, Nesterov) was the
# koine-style recipe copied into this loop; with it the fine-tunes did not fit the user's NOT-ink strokes (r67 painted
# 26.5% of the 2.6 M not-ink px it trained on at cand5, its base TM3R 18.9%; label smoothing 0.1 / 1600 steps barely
# moved it). CORRECTION (2026-10-13 ~24:00 UTC): the switch was argued from "G12k was trained with AdamW" -- wrong:
# G12k's receipt names inkch_train_rv2.py, which is SGD (inkch_train.py is the AdamW trainer). Measured on cand5 the
# switch is neutral at 1e-4 (not-ink 25.8% vs r67's 26.5%) and breaks the back face at 1e-3 (34%). 'sgd' keeps the old
# recipe reproducible. LR_ADAMW: the fine-tune's peak AdamW rate, 1e-4 (the 10-13 trial: 3e-4 back face 1.7%, 1e-3 34%)
OPTIMIZER = 'adamw'
LR_ADAMW = 1e-4
# 2026-10-13 (user: "add to the list: try LoRA"): None = every weight trains; 'lora' = scripts/ink/ink_lora.py adapters
# on every 2-D convolution (rank LORA_RANK, scale LORA_ALPHA / LORA_RANK; the base frozen; peak rate LR_LORA), folded
# into the convolutions before the save, so a LoRA tune is an ordinary checkpoint for every reader
ADAPTER = None
LORA_RANK, LORA_ALPHA, LR_LORA = 8, 16, 1e-3
# 2026-10-13 (user: "we also like a perfectly clean back face"): the share of a fine-tune's patches seen with the
# depth order reversed and labelled not-ink wherever there is data (reverse_negatives: TM3R's reversed negatives). The
# user's strokes teach the front face only: AdamW tunes of the clean-back-face TM3RO read 0.1-1.7% of cand5's band
# layer-reversed (TM3RO 0.0%). 0 = off
REV_SHARE = 0.0
# 2026-10-13 (user: "I think investigate all robust training options presented" -- the standard ways to fine-tune on
# labels some of which are wrong; the user: "We do not expect to get *every* annotation correct"). All OFF by default:
# the production recipe is bit-identical until an arm wins its A/B (bakes + eyes). labelled_loss / edge_ignored:
#   loss         'bce' = fl10_ink_finetune.masked_loss (BCE on LABEL_SMOOTHING targets + Dice); 'gce' generalized cross
#                entropy (Zhang & Sabuncu 2018, gce_q); 'sce' symmetric cross entropy (Wang et al. 2019: sce_alpha CE +
#                sce_beta reverse CE, log 0 := sce_a); 'boot_soft' / 'boot_hard' bootstrapping (Reed et al. 2014: the
#                target mixes the label with the model's own reading; boot_beta on the label, default .95 / .8). The
#                Dice term is the same in every arm
#   trim         small-loss selection (co-teaching's mechanism on one network): after trim_warmup steps the batch's
#                highest-loss labelled pixels are left out of both terms, the share ramping to `trim` over trim_ramp
#                steps; trim_class 'all' (standard) or 'ink' (only ink pixels are left out: the not-ink strokes keep
#                their full weight -- the deliberate corrections are the minority the standard rule would drop)
#   edge_ignore  the segmentation trimap: the outer edge_ignore px of every ink stroke are ignored (a generously
#                painted stroke is least likely right at its border); edge_ignore_out the not-ink within that of ink
#   save_at      early stopping: the model is also saved at these steps (model_step<N>.pth; full tunes only)
#   gmm          DivideMix's sample division (Li et al. 2020) on one batch: a two-component 1-D Gaussian mixture fitted
#                to the labelled pixels' losses (after trim_warmup); each pixel weighted by its posterior of the
#                low-loss component (trim_class 'ink': not-ink pixels keep weight 1). The semi-supervised half of
#                DivideMix is not here: the anchor already treats unlabelled papyrus
#   elr_lambda   early-learning regularization (Liu et al. 2020): elr_lambda x mean log(1 - <t, p>) over the labelled
#                pixels, t = each window pixel's EMA (elr_beta) of the model's own reading -- holds the model to what it
#                learned before it could memorize wrong labels
#   l2rw         learning to reweight (Ren et al. 2018), per pixel, against a TRUSTED set of windows (train()'s
#                `trusted`): one virtual SGD step (l2rw_lr) on the eps-weighted batch loss, each pixel's weight =
#                max(0, -d trusted loss / d eps), normalized to mean 1 -- the pixels whose gradient agrees with the
#                trusted labels'
#   dice         the Dice term's weight (1 = the recipe; 2026-10-13: mid-tune the model painted far more of the user's
#                not-ink -- cand5 21.8% -> 46.7% at step 100 -> 25.8% at 400 -- and the only arm that helped left out
#                the ink pixels the model reads lowest, where the Dice gradient is largest)
#   pos_share    the share of patches centred on ink (sample_batch; 0.5 = the recipe). A reviewer's point (relayed
#                by the user 2026-10-13): half the patches are centred on ink whatever was corrected
#   corr_weight  the weight of the user's DELIBERATE not-ink pixels (a not-ink label with a stroke id; the derived ring
#                has stroke -1) relative to every other labelled pixel (1 = the recipe)
#   centre_corr  the not-ink-centred patches centre on the deliberate not-ink (where a window has any), not the ring
#   dice_ease    the user, 2026-10-13: "start with dice and then give it an easing schedule": None = the weight `dice`
#                throughout; 'linear' / 'cosine' = from `dice` at step 0 to dice_end at the last step
#   coteach      co-teaching (Han et al. 2018): a second network (the base with weight noise coteach_noise x each
#                tensor's std) trains beside the first; each keeps the other's small-loss pixels (trim, trim_warmup,
#                trim_ramp, trim_class); the first is saved
ROBUST = dict(loss='bce', gce_q=0.7, sce_alpha=0.1, sce_beta=1.0, sce_a=-4.0, boot_beta=None, trim=0.0, trim_class='all',
              trim_warmup=100, trim_ramp=200, edge_ignore=0, edge_ignore_out=0, save_at=(), gmm=False, elr_lambda=0.0,
              elr_beta=0.7, l2rw=False, l2rw_lr=1e-3, coteach=False, coteach_noise=0.01, dice=1.0, dice_ease=None,
              dice_end=0.0, pos_share=0.5, corr_weight=1.0, centre_corr=False)
ROBUST_DEFAULT = dict(ROBUST)
SEED = 42
# fine-tune recipes (workspace.json finetune.recipe) -> anchor weight. 'plain' = the labels alone (r01, 2026-09-29:
# held-out AUC 0.846 -> 0.772 and 4x more of the surface at p >= .5). 'anchored' adds ANCHOR x BCE toward the frozen
# base model's probability on every unlabelled surface pixel of the batch, so a few labels move the model where they
# are without re-calibrating it everywhere else. Weight fixed at 1 (the labelled term's scale) before any A/B score.
RECIPES = {'plain': 0.0, 'anchored': 1.0, 'ceiling': 1.0}
# 2026-10-13 (the goal "for negative ink to actually affect change"): an anchored tune did not learn the user's not-ink
# strokes, whatever the optimizer -- the anchor pulls every unlabelled pixel toward the base's reading, the base's phantom
# ink included, against what the strokes teach. A CEILING recipe's anchor only pulls DOWN: on unlabelled papyrus the
# base's probability is an upper limit, not a target, so the tune may read less ink there than the base, never more
# (the anchor's purpose since r01: no paint spreading where nobody labelled)
CEILING_RECIPES = {'ceiling'}
INFER_STRIDE = 64
INFER_BATCH = 32                # x 17 x 128^2 stays under torch.quantile's 2^24-element limit
TTA = [(), (-1,), (-2,), (-2, -1)]
MAP_TAG = 'readerv2bq'          # ft_maps/<R>_k+00_<base|ftall-rNN>_readerv2bq.tif: the explorer's follow-depth naming


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def config():
    return H.read(CONFIG)


def ws_dir(arg=None):
    return Path(arg) if arg else ROOT / config()['workspace']


def recipe(ws, run_dir=None):
    """The run's recipe, pinned in <run>/recipe.json when the run starts (a workspace edit during a run must not
    change its later folds: r02, 2026-09-29, trained fold 1 plain and the rest anchored); else the workspace's."""
    pinned = run_dir / 'recipe.json' if run_dir is not None else None
    if pinned is not None and pinned.exists():
        return H.read(pinned)['recipe']
    name = H.read(ws / 'workspace.json').get('finetune', {}).get('recipe', 'plain')
    if name not in RECIPES:
        raise SystemExit(f'unknown fine-tune recipe {name!r} (known: {sorted(RECIPES)})')
    return name


def anchor_weight(rname, run_dir=None):
    """The anchor's weight: the recipe's (RECIPES), or for an 'anchored' run the weight it pinned in its recipe.json
    "anchor_weight" (0 < w <= 1; 2026-11-16, the user relaying Ben's 'all in' settings: "anchor=0.5, filter off, ring
    off, gmm off"). Every recipe.json written before pins the recipe's own weight, so those runs train as they did."""
    w = RECIPES[rname]
    pinned = run_dir / 'recipe.json' if run_dir is not None else None
    if rname == 'anchored' and pinned is not None and pinned.exists():
        v = H.read(pinned).get('anchor_weight')
        if v is not None:
            v = float(v)
            if not 0.0 < v <= 1.0:
                raise SystemExit(f'{pinned}: anchor_weight {v} (an anchored run takes 0 < w <= 1; plain is the 0)')
            w = v
    return w


def workspace_robust(ws):
    """The workspace's ROBUST options for the next runs (workspace.json finetune.robust; {} = the recipe as it is).
    2026-10-14: a production run's options are pinned into its recipe.json from here, like the recipe itself."""
    return dict(H.read(ws / 'workspace.json').get('finetune', {}).get('robust') or {})


def workspace_mask_options(ws):
    """An explicit training-only mask policy, pinned with every new run's recipe."""
    noise = H.read(ws / 'workspace.json').get('finetune', {}).get('training_turn_mask_noise')
    if noise is None:
        return {}
    if noise not in ('rng', 'hash'):
        raise ValueError(f'unknown training_turn_mask_noise {noise!r}')
    return dict(training_turn_mask_noise=noise)


def pinned_robust(run_dir):
    """The ROBUST options pinned in <run>/recipe.json ('robust'), or None when the run pins none (an experiment that
    sets readerv2_annotate.ROBUST itself)."""
    pinned = run_dir / 'recipe.json' if run_dir is not None else None
    if pinned is None or not pinned.exists():
        return None
    rob = H.read(pinned).get('robust')
    if rob is not None:
        unknown = sorted(set(rob) - set(ROBUST_DEFAULT))
        if unknown:
            raise SystemExit(f'{pinned}: unknown ROBUST options {unknown}')
    return rob


def ws_regions(ws):
    """Workspace regions with their pack's region.json merged in. A close-up preview (scripts/first_letters/
    closeup_splice.py: a strip as it would be with a close-up packed in, shown before the user accepts it) is left
    out: nothing trains on, scores or ports from a preview."""
    spec = H.read(ws / 'workspace.json')
    out = []
    for r in spec['regions']:
        if r.get('preview') or r.get('pipeline_preview') or r.get('exploration', {}).get('draft'):
            continue
        reg = dict(r, **H.read(TE.local_path(r['dir'], base=ws) / 'region.json'), path=TE.local_path(r['dir'], base=ws))
        # Publication lives in workspace.json; the immutable revision pack stays a draft.
        if r.get('exploration'):
            reg['exploration'] = r['exploration']
        reg['training_exclusions'] = [p['excludes'][r['name']] for p in spec.get('exploration_publications', [])
                                      if r['name'] in p.get('excludes', {})]
        out.append(reg)
    return out


def scroll_of(reg):
    """The scroll whose model a region's labels train (ink models are per scroll): the spec's 'scroll', else the box
    up to its first '_' (PHerc0343_c -> PHerc0343)."""
    return reg.get('scroll') or reg['box'].split('_')[0]


def region_scroll(info):
    """scroll_of for a region record that may name neither its scroll nor its box (a synthetic pack): None then,
    i.e. the default base."""
    return scroll_of(info) if (info.get('scroll') or info.get('box')) else None


def scroll_plan(summary):
    """[(scroll, the site numbers it holds out one by one)] for every scroll with painted ink, in name order: one
    model per scroll. Only the sites inside the scroll's verification area are held out (all of them without an
    area); a site on a held-out area (no_train_areas) needs no fold of its own: no model ever trains on it, and the
    scroll's 'all' model scores it."""
    if 'scrolls' not in summary:
        raise SystemExit('this run predates per-scroll models (one model on every scroll): start a new run')
    return [(s, [x['site'] for x in summary['sites'] if x['scroll'] == s and x.get('verify', True)
                 and not x.get('no_train')])
            for s in sorted(summary['scrolls']) if summary['scrolls'][s]['ink_px'] > 0]


def verify_areas(ws):
    """The scrolls' verification areas (config 'verify_areas'; user 2026-09-29: "I may want to *annotate* everywhere.
    I only want to verify on those areas"): the workspace's copy (write_workspace), else the config's."""
    spec = H.read(ws / 'workspace.json')
    return spec['verify_areas'] if 'verify_areas' in spec else config().get('verify_areas', [])


def area_name(scroll, areas):
    return ' + '.join(a['name'] for a in areas if a['scroll'] == scroll) or None


def verify_rects(reg, areas):
    """A region's part of its scroll's verification area as crop rects [x0, y0, x1, y1]: None when the scroll has no
    area (it verifies everywhere), [] when the area misses the region. An area is a page box on its sheet's strip
    page, and a line region's crop grid is its own page box."""
    mine = [a for a in areas if a['scroll'] == scroll_of(reg)]
    if not mine:
        return None
    out = []
    for a in mine:
        if not reg.get('page_box') or reg.get('sheet') != a['sheet']:
            continue
        (ax, ay, aw, ah), (rx, ry, rw, rh) = a['page_box'], reg['page_box']
        x0, y0, x1, y1 = max(ax, rx), max(ay, ry), min(ax + aw, rx + rw), min(ay + ah, ry + rh)
        if x0 < x1 and y0 < y1:
            out.append([x0 - rx, y0 - ry, x1 - rx, y1 - ry])
    return out


def area_mask(reg, areas):
    """The crop pixels of the region inside its scroll's verification area (all of them without an area)."""
    rects = verify_rects(reg, areas)
    if rects is None:
        return np.ones((reg['height'], reg['width']), bool)
    m = np.zeros((reg['height'], reg['width']), bool)
    for x0, y0, x1, y1 in rects:
        m[y0:y1, x0:x1] = True
    return m


def no_train_areas(ws):
    """The held-out areas (config 'no_train_areas'; user 2026-10-03: "when training models, we should only ever do
    annotation on the areas *not* on the dragon"): whole pieces of a box ({scroll, name, box, pieces}) whose labels
    may score a model but never train one -- the workspace's copy (write_workspace), else the config's."""
    spec = H.read(ws / 'workspace.json')
    return spec['no_train_areas'] if 'no_train_areas' in spec else config().get('no_train_areas', [])


def no_train_parts(reg, areas):
    """A region's fragments on a held-out area's pieces: [(area name, crop rect, source rect)], [x0, y0, x1, y1]. A
    held-out piece is held out whole, on every line the strip page wraps it onto (the dragon, PHerc0343_c piece 9,
    runs from PHerc0343c_line01 onto the start of line02)."""
    return [(a['name'], list(f['crop']), list(f['source'])) for a in areas if a['box'] == reg.get('box')
            for f in reg.get('fragments', []) if f.get('piece') in a['pieces']]


def no_train_zones(ws, scroll):
    """{sheet: [source rects]} of every held-out piece of the scroll, gathered over all its regions: a label on
    another line can sit next to a held-out piece on the sheet grid."""
    areas, out = no_train_areas(ws), {}
    if areas:
        for reg in ws_regions(ws):
            if scroll_of(reg) == scroll:
                for _, _, src in no_train_parts(reg, areas):
                    out.setdefault(reg['sheet'], []).append(src)
    return out


# --------------------------------------------------------------------------------------------------- geometry
def fragments(ledger, box):
    """Every strip fragment inside the page box, clipped to it: page rect, crop rect (box origin) and source rect,
    each [x0, y0, x1, y1]."""
    j = ledger if isinstance(ledger, dict) else H.read(ledger)
    lines = [dict(zip(j['line_fields'], v)) for v in j['line_list']]
    turns = j.get('fragment_turns') or [None] * len(j['fragment_list'])   # per fragment [rot, flip] (sheet_strip
    x, y, w, h = box                                                       # --repack, 2026-10-24); absent = identity
    out = []
    for fr, tn in zip(j['fragment_list'], turns):
        f = dict(zip(j['fragment_fields'], fr))
        turn = FT.normalize(*tn) if tn else FT.IDENTITY
        fh, fw = FT.turned_shape(f['sy1'] - f['sy0'], f['sx1'] - f['sx0'], turn)   # the fragment's page size
        px0, py0 = j['margin'] + f['dx'], lines[f['line']]['dy']
        px1, py1 = px0 + fw, py0 + fh
        ax0, ay0, ax1, ay1 = max(px0, x), max(py0, y), min(px1, x + w), min(py1, y + h)
        if ax0 >= ax1 or ay0 >= ay1:
            continue
        whole = dict(crop=[px0, py0, px1, py1], source=[f['sx0'], f['sy0'], f['sx1'], f['sy1']], turn=FT.turn_json(turn))
        src = list(LS.source_rect(whole, ax0, ay0, ax1, ay1))        # the clipped part's source rect, through the turn
        out.append(dict(piece=f['piece'], line=f['line'], page=[ax0, ay0, ax1, ay1],
                        crop=[ax0 - x, ay0 - y, ax1 - x, ay1 - y], source=src,
                        **({'turn': FT.turn_json(turn)} if not FT.is_identity(turn) else {})))
    return out


def fragment_components(f, components):
    """Clip display identities to their storage fragment; keep its source mapping."""
    out = []
    a,b,c,d = f['crop']
    for part in components:
        x0,y0,x1,y1 = part['crop']
        x0,y0,x1,y1 = max(a,x0),max(b,y0),min(c,x1),min(d,y1)
        if x0 < x1 and y0 < y1:
            sx,sy = f['source'][0]-a,f['source'][1]-b
            out.append(dict(id=part['id'],crop=[x0,y0,x1,y1],source=[x0+sx,y0+sy,x1+sx,y1+sy]))
    return out


def clip_fragment(f, cut):
    """A fragment minus the crop rect cut [x0, y0, x1, y1]: up to four parts (above, below, left, right of it), each
    with its page and source rects moved with its crop rect."""
    c0, r0, c1, r1 = f['crop']
    x0, y0, x1, y1 = cut
    if x1 <= c0 or c1 <= x0 or y1 <= r0 or r1 <= y0:
        return [f]
    m0, m1 = max(r0, y0), min(r1, y1)
    parts = []
    for a0, b0, a1, b1 in ((c0, r0, c1, y0), (c0, y1, c1, r1), (c0, m0, x0, m1), (x1, m0, c1, m1)):
        if a0 < a1 and b0 < b1:
            dx, dy = a0 - c0, b0 - r0
            g = dict(f, crop=[a0, b0, a1, b1], source=list(LS.source_rect(f, a0, b0, a1, b1)))   # through the turn
            if f.get('page'):
                p0, q0 = f['page'][:2]
                g['page'] = [p0 + dx, q0 + dy, p0 + dx + a1 - a0, q0 + dy + b1 - b0]
            if 'display_components' in f:
                g['display_components'] = fragment_components(g,f['display_components'])
            parts.append(g)
    return parts


def apply_patches(frs, patches, box, line=None):
    """A region's fragments with close-ups packed into its strip (scripts/first_letters/closeup_splice.py,
    2026-10-09; user: "select a box in the annotator and run ink_closeup on it. then pack it back into the strip" --
    "remove the old piece (and its annotations) from the existing ribbon - just mask it. That way we don't double
    train"). A patch shows a close-up's window, appended to the sheet grid past the sheet's own columns ('source'
    [u0, v0, u1, v1]), in its page rect [x0, y0, x1, y1] (strip page px); the fragments under it are clipped away and
    its 'drop_pieces' leave the strip altogether. box: the region's page box [x, y, w, h]. line: the region's strip
    line -- another line's patch takes its pieces off here too but shows its window only on its own line (2026-10-09:
    a line grown by its close-up reaches 15-30 rows into the next line's band, and the neighbours' close-ups showed
    there, clipping the line's own papyrus)."""
    if not patches:
        return frs
    x, y, w, h = box
    out = list(frs)
    for p in patches:
        if p.get('detached'):              # a re-pack (chart_turn.py) could not re-anchor it: its pieces stay shown
            continue
        drop = set(p.get('drop_pieces', []))
        replaced = set(p.get('replaces_closeups', []))
        out = [f for f in out if f.get('closeup') not in replaced
               and (f.get('closeup') or f.get('piece') not in drop)]
        if line is not None and p.get('line_index') is not None and p['line_index'] != line:
            continue
        if p.get('whole_region') and line is not None and p.get('line_index') == line:
            # A repacked whole line supersedes earlier patches even if its canvas is smaller.
            # Their geometry and region/label snapshots remain in revision history.
            out = []
        # An expanded crop may need a free destination below stationary pieces.
        # Its original selection is still replaced, without duplicating that papyrus.
        if p.get('replace_page_rect'):
            X0,Y0,X1,Y1 = p['replace_page_rect']
            cut = [max(X0,x)-x,max(Y0,y)-y,min(X1,x+w)-x,min(Y1,y+h)-y]
            if cut[0] < cut[2] and cut[1] < cut[3]:
                out = [g for f in out for g in clip_fragment(f,cut)]
        X0, Y0, X1, Y1 = p['page_rect']
        a0, b0, a1, b1 = max(X0, x), max(Y0, y), min(X1, x + w), min(Y1, y + h)
        if a0 >= a1 or b0 >= b1:
            continue
        cut = [a0 - x, b0 - y, a1 - x, b1 - y]
        out = [g for f in out for g in clip_fragment(f, cut)]
        if p.get('turn'):                  # a patch re-packed with its turned piece (chart_turn.py): its window
            whole = dict(crop=p['page_rect'], source=p['source'], turn=p['turn'])   # lies turned on the page
            src = list(LS.source_rect(whole, a0, b0, a1, b1))
        else:
            su, sv = p['source'][0] + a0 - X0, p['source'][1] + b0 - Y0
            src = [su, sv, su + a1 - a0, sv + b1 - b0]
        f = dict(piece=-1, line=p.get('line_index', -1), page=[a0, b0, a1, b1], crop=cut, source=src, closeup=p['id'],
                 **({'turn': p['turn']} if p.get('turn') else {}))
        if 'display_components' in p:
            parts = [dict(id=q['id'],crop=[q['rect'][0]+X0-x,q['rect'][1]+Y0-y,
                                           q['rect'][2]+X0-x,q['rect'][3]+Y0-y]) for q in p['display_components']]
            f['display_components'] = fragment_components(f,parts)
        out.append(f)
    return out


def pixel_maps(frs, w, h):
    """Per crop pixel: fragment index (-1 = none), source column and source row (-1 = none); a turned fragment
    (fragment_turn, 2026-10-24) through its turn."""
    fid = np.full((h, w), -1, np.int16)
    sx = np.full((h, w), -1, np.int32)
    sy = np.full((h, w), -1, np.int32)
    for i, f in enumerate(frs):
        c0, r0, c1, r1 = f['crop']
        fid[r0:r1, c0:c1] = i
        if FT.is_identity(FT.turn_of(f)):
            s0, t0 = f['source'][:2]
            sx[r0:r1, c0:c1] = (s0 + np.arange(c1 - c0, dtype=np.int32))[None, :]
            sy[r0:r1, c0:c1] = (t0 + np.arange(r1 - r0, dtype=np.int32))[:, None]
        else:
            yy, xx = np.mgrid[r0:r1, c0:c1]
            us, vs = FT.crop_to_source(f, xx.ravel(), yy.ravel())
            sx[r0:r1, c0:c1] = us.reshape(yy.shape).astype(np.int32)
            sy[r0:r1, c0:c1] = vs.reshape(yy.shape).astype(np.int32)
    return fid, sx, sy


def pixel_sources(frs, ys, xs):
    """Map selected crop pixels only, preserving pixel_maps' last-fragment-wins rule.

    Training and bad-pixel masking need coordinates at labelled pixels, not
    three coordinate rasters across every unlabelled pixel of a scroll strip.
    Use int64 for source coordinates and fragment indices at scroll scale.
    """
    fid = np.full(ys.shape, -1, np.int64)
    sx = np.full(ys.shape, -1, np.int64)
    sy = np.full(ys.shape, -1, np.int64)
    order = np.argsort(xs, kind='stable')
    columns = xs[order]
    for i, f in enumerate(frs):
        c0, r0, c1, r1 = f['crop']
        left, right = np.searchsorted(columns, [c0, c1])
        selected = order[left:right]
        selected = selected[(ys[selected] >= r0) & (ys[selected] < r1)]
        if len(selected):
            fid[selected] = i
            sx[selected], sy[selected] = FT.crop_to_source(f, xs[selected], ys[selected])
    return fid, sx, sy


def to_crop(src, frs, w, h):
    """A source-grid array ([..., H, W]) moved onto the crop grid through the fragments (each source block turned by
    its fragment's turn); zero elsewhere. A fragment past the array's own extent (a packed close-up's columns in a
    raster without its '.closeups.json' window: a map nobody made for the close-up) gets zeros there."""
    out = np.zeros(src.shape[:-2] + (h, w), src.dtype)
    sh, sw = src.shape[-2], src.shape[-1]
    for f in frs:
        c0, r0, c1, r1 = f['crop']
        s0, t0, s1, t1 = f['source']
        a1, b1 = min(s1, sw), min(t1, sh)
        if not (s0 < a1 and t0 < b1):
            continue
        turn = FT.turn_of(f)
        if FT.is_identity(turn):
            out[..., r0:r0 + b1 - t0, c0:c0 + a1 - s0] = src[..., t0:b1, s0:a1]
        else:                                           # the whole source block (zeros past the array), turned
            block = np.zeros(src.shape[:-2] + (t1 - t0, s1 - s0), src.dtype)
            block[..., :b1 - t0, :a1 - s0] = src[..., t0:b1, s0:a1]
            out[..., r0:r1, c0:c1] = FT.apply(block, turn)
    return out


def open_volume(reg, *, sheet_colours=False):
    import sheet_colour_mask as SCM
    vol = SCM.Context(zarr.open(str(TE.local_path(reg['zarr'])), mode='r'), reg)
    return SCM.wrap(vol, reg) if sheet_colours else vol


# -------------------------------------------------------------------------------------------------- inference
def origins(lo, hi, n, patch=None, stride=None):
    """Patch starts (stride INFER_STRIDE) whose union covers [lo, hi) inside [0, n): fl10's plan, plus one centred
    patch for a span too short for it (a sliver of a piece cut by the box edge)."""
    patch = PATCH if patch is None else patch
    stride = INFER_STRIDE if stride is None else stride
    a = max(0, min(lo - patch // 4, n - patch))
    b = max(0, min(hi - patch + patch // 4, n - patch))
    if b < a:
        return [max(0, min((lo + hi) // 2 - patch // 2, n - patch))]
    out = list(range(a, b + 1, stride))
    if out[-1] != b:
        out.append(b)
    return out


def predict(model, vol, r0, r1, c0, c1, dev, reverse=False):
    """Probability over source rows r0:r1, cols c0:c1 of the (21, H, W) volume: mean over the best-quality windows
    and 4-way flip TTA of each 128 px patch (stride 64), Hann-blended. reverse: the layer order reversed (the side
    test: recto ink should vanish, papyrus texture should not)."""
    n_h, n_w = vol.shape[1:]
    from ink import ink_context as IC
    patch, stride = IC.geometry(model)
    ys, xs = origins(r0, r1, n_h, patch, stride), origins(c0, c1, n_w, patch, stride)
    prob, ya, xa = patch_prob(model, vol, ys, xs, dev, reverse)
    return prob[r0 - ya:r1 - ya, c0 - xa:c1 - xa]


def prediction_block_shape(cols, patch, block=2048, max_pixels=None):
    """The established inference block shape, shared by array and streamed output."""
    budget = PREDICT_BLOCK_PX if max_pixels is None else max_pixels
    if type(budget) is not int or budget < 4*patch*patch or block <= 0:
        raise ValueError('inference tile budget must fit four patches, with a positive block width')
    halo = 2*(patch-1)
    width = min(block, max(1, budget//(halo+1)-halo))
    rows = max(1, budget//(min(width, cols)+halo)-halo)
    return rows, width


def predict_blocked(model, vol, r0, r1, c0, c1, dev, reverse=False, block=2048, progress=None, max_pixels=None):
    """predict() in two-dimensional tiles with the SAME patch grid: the patch grid is the whole
    span's, and block [a, b) is blended from every grid patch that overlaps it, so each pixel sums exactly the
    patches a whole-span predict() gives it, in the same order.  2026-10-06: fl_submission.py's ink stage predicted
    2,048-column blocks as independent spans (patches reached only 32 px past a block edge), which left a hard seam
    at every multiple of 2,048 columns in every map (12-23x the column-to-column change, reversed controls too).
    Optional progress(completed, total) observes completed blocks without changing inference."""
    n_h, n_w = vol.shape[1:]
    from ink import ink_context as IC
    patch, stride = IC.geometry(model)
    ys, xs = origins(r0, r1, n_h, patch, stride), origins(c0, c1, n_w, patch, stride)
    out = np.zeros((r1 - r0, c1 - c0), np.float32)
    # Include the complete halo of every overlapping patch in the memory bound.
    # A scroll-height fragment is tiled in rows too; narrowing columns alone
    # cannot bound a whole-scroll read.
    rows, width = prediction_block_shape(c1-c0, patch, block, max_pixels)
    total = ((c1-c0+width-1)//width)*((r1-r0+rows-1)//rows)
    if progress is not None:
        progress(0,total)
    done = 0
    for a in range(c0, c1, width):
        b = min(c1, a + width)
        sub = [x for x in xs if x < b and x + patch > a]
        for top in range(r0, r1, rows):
            bottom = min(r1, top+rows)
            sub_y = [y for y in ys if y < bottom and y+patch > top]
            prob, ya, xa = patch_prob(model, vol, sub_y, sub, dev, reverse)
            out[top-r0:bottom-r0, a-c0:b-c0] = prob[top-ya:bottom-ya, a-xa:b-xa]
            done += 1
            if progress is not None:
                progress(done,total)
    return out


def tta_ops(model):
    """The test-time augmentation of a model as (forward, inverse) pairs on the last two dims: the four flips
    (TTA) for the reader-v2 family; the eight D4 ops (rot90 x mirror, scripts/ink/inkcx_aug.py) for a model that
    declares tta == 'd4' (the inkcx family, 2026-10-07). The flips are built here (the same lambdas as
    inkcx_aug.tta_ops), so the reader-v2 family needs no inkcx module: that lane is discontinued (2026-10-08) and
    its modules are not part of the toolchain commits (2026-10-10)."""
    import torch
    if getattr(model, 'exploration_fast', False):
        return [(lambda x: x, lambda x: x)]
    if getattr(model, 'tta', 'flip4') == 'd4':
        import inkcx_aug as AUG
        return AUG.tta_ops(model, TTA)
    return [((lambda x, f=f: torch.flip(x, f) if f else x), (lambda x, f=f: torch.flip(x, f) if f else x)) for f in TTA]


def turn_declaration(payload):
    """What a fine-tune of `payload` saves as its turn_mask: the base's declaration made complete (turnmask
    upgrade_declaration, every constant, the TM3-era shim applied), or None for an unmasked base."""
    tm = payload.get('turn_mask') if isinstance(payload, dict) else None
    if not tm:
        return None
    import turnmask as TMK
    return TMK.upgrade_declaration(tm)


def turn_conditioned(model, vol, block, origin=None):
    """The (D, h, w) block as a turn-masked model must see it (2026-10-12, scripts/ink/turnmask.py): a checkpoint
    trained on turn-masked inputs declares payload['turn_mask'] (fl10_ink_finetune.load_model -> model.turn_mask) and
    reads every block through the same per-pixel depth-profile mask (the other turns' layers -> the gap level), so the
    whole-scroll, annotator and fine-tune paths cannot skip it. A volume that is already a masked view (turnmask
    TurnMasked / turnmask_geo GeoMasked: turn_masked = True, e.g. with SF mesh cuts) is left alone. Earlier checkpoints
    declare nothing: unconfigured surfaces pass unchanged; configured ownership requires preprocessing metadata.
    The declaration goes through turnmask.check_declaration (every
    constant; the TM3-era shim; anything malformed raises). origin (ya, xa), the block's position in vol: the fill
    noise is then drawn from each voxel's position (NOISE_KIND 'hash'), so the map does not depend on blocking."""
    if getattr(vol, 'turn_masked', False):
        if getattr(model,'surface_band',None)!=getattr(vol,'surface_band',None):
            raise ValueError('premasked input has a different mesh-normal band contract')
        return block
    import sheet_colour_mask as SCM
    declaration=getattr(model,'sheet_colour_mask',None)
    if declaration and declaration.get('policy')!=SCM.POLICY:
        raise ValueError('unsupported checkpoint sheet ownership policy')
    # Resolve the configured surface for legacy checkpoints too. Training and
    # ordinary inference must not depend on requesting a special map overlay.
    explicit = hasattr(vol, 'colour_cuts')
    owner = None if explicit else SCM.for_model(vol, model)
    tm = getattr(model, 'turn_mask', None)
    if not tm and (explicit or owner is not None or getattr(model, 'sheet_colour_mask', None)):
        raise ValueError('sheet colour masking requires a checkpoint declaring the turn-mask preprocessing')
    if not tm:
        return block
    import turnmask as TMK
    chk = TMK.check_declaration(tm)
    if block.shape[0] != chk['depth']:
        raise ValueError(f"turn mask declared for {chk['depth']}-layer stacks, got a {block.shape[0]}-layer block")
    params = dict(chk['params'], NOISE_KIND='hash') if origin is not None else chk['params']
    try:
        dev = next(model.parameters()).device             # on a GPU reader the mask runs on its card (turn_mask_torch,
    except (StopIteration, AttributeError):               # identical masks to the numpy rule), not in this thread
        dev = None
    cuts = {}
    if explicit:
        if origin is None:
            raise ValueError('sheet colour masking requires the source block origin')
        ci, co = vol.colour_cuts(origin, block.shape[1:])
        cuts = dict(cut_in=ci, cut_out=co)
    elif owner is not None:
        if origin is None:raise ValueError('sheet ownership requires a source origin')
        ci, co = owner.cuts(origin, block.shape[1:])
        cuts = dict(cut_in=ci, cut_out=co)
    if getattr(model,'surface_band',None) is not None:
        from ink import ink_surface_band as SB
        cuts=SB.cuts(model.surface_band,block.shape[1:],**cuts)
    return TMK.turn_mask_block(block, chk['kc'], params, device=dev, origin=origin, **cuts)


INFER_IMPL = os.environ.get('RV2A_INFER', 'fast')       # 'reference': patch_prob_reference, the loop before 2026-10-12
_FAST = None


def patch_prob(model, vol, ys, xs, dev, reverse=False):
    """The Hann-blended probability of the patch grid ys x xs (starts; 128 px patches): (prob, ya, xa) with prob over
    rows [ys[0], ys[-1] + PATCH) and cols [xs[0], xs[-1] + PATCH); patches over empty volume are skipped.  Since
    2026-10-12 (user: "adopt the fast path") scripts/ink/ink_fast_infer.py does the work: patch_prob_reference's
    arithmetic in its order, batched on the device -- bit-identical on the CPU, +-1 grey level on ~0.1-0.3% of px on a
    GPU (cuDNN picks its kernels per batch shape), 2-5x faster (output/worker_ink_r60_20261012).  RV2A_INFER=reference,
    or a copy of this file without ink_fast_infer.py beside it, runs patch_prob_reference."""
    global _FAST
    if INFER_IMPL != 'reference' and _FAST is None:
        try:
            import ink_fast_infer
            _FAST = ink_fast_infer
        except ImportError:
            _FAST = False
            log('ink_fast_infer.py is not beside readerv2_annotate.py: patch_prob_reference')
    if INFER_IMPL == 'reference' or not _FAST:
        return patch_prob_reference(model, vol, ys, xs, dev, reverse)
    from ink import ink_context as IC
    patch, _ = IC.geometry(model)
    block = np.asarray(vol[:, ys[0]:ys[-1] + patch, xs[0]:xs[-1] + patch])
    return _FAST.block_prob(sys.modules[__name__], model, vol, block, ys, xs, dev, reverse)


def patch_prob_reference(model, vol, ys, xs, dev, reverse=False):
    """patch_prob's reference loop (synchronous: CPU patch stacking, INFER_BATCH patches x 12 forward calls, CPU
    blending): the Hann-blended probability of the patch grid ys x xs, patches over empty volume skipped. The
    test-time augmentation comes from tta_ops(model) (flips, or D4 for the inkcx family)."""
    import torch
    from ink import ink_context as IC
    patch, _ = IC.geometry(model)
    group = IC.norm_batch(patch, INFER_BATCH)
    ops = tta_ops(model)
    ya, yb, xa, xb = ys[0], ys[-1] + patch, xs[0], xs[-1] + patch
    block = np.asarray(vol[:, ya:yb, xa:xb])
    block = turn_conditioned(model, vol, block, origin=(ya, xa))   # fill noise from position: blocking-independent
    block = IC.pad_block(block, yb-ya, xb-xa)
    if reverse:
        block = np.ascontiguousarray(block[::-1])
    acc = np.zeros((yb - ya, xb - xa), np.float32)
    wsum = np.zeros_like(acc)
    wt = F.hann2d(patch)
    pos = [(y, x) for y in ys for x in xs if block[:, y - ya:y - ya + patch, x - xa:x - xa + patch].any()]
    for i in range(0, len(pos), group):
        chunk = pos[i:i + group]
        x = torch.from_numpy(np.stack([block[:, y - ya:y - ya + patch, x_ - xa:x_ - xa + patch] for y, x_ in chunk]))
        x = x.to(dev).float()
        p = 0
        for z0 in WINDOWS:
            xt = F.robust_norm(x[:, z0:z0 + Z_DEPTH].contiguous())[:, None]
            from ink import ink_depth_position as DP
            xt = DP.add_coordinates(model, xt, block.shape[0]//2-z0)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                for fwd, inv in ops:
                    pi = torch.sigmoid(F.logits_full(model, fwd(xt)).float())[:, 0]
                    p = p + inv(pi)
        p = (p / (len(WINDOWS) * len(ops))).cpu().numpy()
        for (y, x_), pp in zip(chunk, p):
            acc[y - ya:y - ya + patch, x_ - xa:x_ - xa + patch] += pp * wt
            wsum[y - ya:y - ya + patch, x_ - xa:x_ - xa + patch] += wt
    prob = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), 0).astype(np.float32)
    return prob, ya, xa


def predict_crop(model, vol, frs, rect, dev, reverse=False):
    """Probability on the crop rect [x0, y0, x1, y1]: each fragment's part predicted on the source grid (its own
    sheet context) and moved back; zero off the fragments."""
    x0, y0, x1, y1 = rect
    out = np.zeros((y1 - y0, x1 - x0), np.float32)
    for f in frs:
        c0, r0, c1, r1 = f['crop']
        a0, b0, a1, b1 = max(c0, x0), max(r0, y0), min(c1, x1), min(r1, y1)
        if a0 >= a1 or b0 >= b1:
            continue
        s0, t0, s1, t1 = LS.source_rect(f, a0, b0, a1, b1)     # the crop part's source rect (through the turn)
        # predict_blocked: the same result in 2,048-column blocks. 2026-10-12: a whole-fragment block of PHerc0211
        # line11 (one 38,500 px wide fragment) was ~3.7 GB of uint8 and ~15 GB once turn-masked, and the base-map
        # job died at its memory cap. 2026-10-25: narrower blocks for a tall source (block_cols), the same result
        out[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = FT.apply(predict_blocked(model, vol, t0, t1, s0, s1, dev, reverse,
                                                                         block=block_cols(t1 - t0)),
                                                        FT.turn_of(f))
    return out


PREDICT_BLOCK_PX = 2048 * 16384   # a predict_blocked block's source pixels at most (2,048 columns of 16,384 rows)


def block_cols(rows):
    """predict_blocked's block width for a source `rows` tall: 2,048 columns up to 16,384 rows, narrower above, so a
    block's volume read and its turn-masked float copies stay bounded (the PHerc0358 32^3's pieces are up to 42,027
    rows: 2.6x the 2,048-column block's memory). The result does not depend on the width (predict_blocked blends each
    block from every grid patch over it, in the same order)."""
    return int(max(256, min(2048, PREDICT_BLOCK_PX // max(1, int(rows)))))


def gpu():
    """The device for training and maps: CUDA when torch sees a card (capped at the config's gpu.fraction), else the
    CPU."""
    import torch
    if not torch.cuda.is_available():
        log('no CUDA device: running on the CPU (slow)')
        return torch.device('cpu')
    frac = os.environ.get('RV2A_GPU_FRACTION', GPU.get('fraction'))   # env: this process's share of the card it
    # holds (user 2026-10-09: "you can ink on pro4000": the config's 0.25 of the PRO 6000 is 6 GB on the PRO 4000);
    # '0' or 'none' = no cap (a card the orchestrator gave this job alone)
    if frac not in (None, '', '0', 'none') and float(frac) > 0:
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
    return torch.device('cuda')


def base_spec(scroll=None, cfg=None):
    """The base model a scroll's base maps and runs start from: config 'model', overridden for one scroll by
    'model_by_scroll' (2026-10-12, user: "get pherc0211 TM3 into the annotator": PHerc0211 reads with TM3, the
    turn-masked G12k, while the other scrolls keep G12k). Returns dict(checkpoint, sha256, label)."""
    cfg = cfg or config()
    spec = dict(cfg['model'])
    over = (cfg.get('model_by_scroll') or {}).get(scroll) if scroll else None
    if over:
        spec.update(over)
    return spec


def base_checkpoint(scroll=None):
    return ROOT / base_spec(scroll)['checkpoint']


def check_bases(cfg=None):
    """Every configured base (the default and each scroll's own) is still the file its sha256 names."""
    cfg = cfg or config()
    for scroll in [None] + sorted(cfg.get('model_by_scroll') or {}):
        spec = base_spec(scroll, cfg)
        if H.sha256(ROOT / spec['checkpoint']) != spec['sha256']:
            raise SystemExit(f"base checkpoint identity changed{' for ' + scroll if scroll else ''}: "
                             f"{ROOT / spec['checkpoint']}")


BASE_BAND_ROWS = 512   # rows per band of a line's post-processing (zeroing, the uint8 map): no full-size temporaries


def zero_off_surface(prob, valid, band=BASE_BAND_ROWS):
    """prob[~valid] = 0, band by band: the same values without a full-size ~valid temporary (2026-10-25)."""
    for y in range(0, prob.shape[0], band):
        p = prob[y:y + band]
        p[~valid[y:y + band]] = 0
    return prob


def write_map(path, prob, valid, band=BASE_BAND_ROWS):
    # 2026-10-25: band by band -- the whole-array form held three float32 temporaries of the line (prob * 255, rint,
    # clip: 12 bytes a pixel) and, beside the line's own arrays, took the PHerc0358 32^3 base maps (lines of 4.4-13.7
    # G px) to 126 GB and the box's commit to zero ("The Incident"); the same bytes
    a = np.empty(prob.shape, np.uint8)
    for y in range(0, prob.shape[0], band):
        b = np.clip(np.rint(prob[y:y + band] * 255), 0, 255).astype(np.uint8)
        b[~valid[y:y + band]] = 0
        a[y:y + band] = b
    path.parent.mkdir(parents=True, exist_ok=True)     # an exploration pack has no ft_maps until its first base map
    tmp = path.with_suffix('.partial')                 # not a *.tif: the explorer never lists a half-written map
    tifffile.imwrite(tmp, a, compression='zlib')
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------------- build
_RASTERS: OrderedDict = OrderedDict()   # path -> whole-sheet raster, read once per build instead of once per region
# 2026-10-08: 64 GB (was 16 GB, "~4 GB on the largest (PHerc0343_c)"): a 21^3 sheet's mask, CT, best-quality and plain
# maps are ~6 GB each and its strip page ~4 GB, so at 16 GB every line evicted and re-decoded them (100-300 s a line on
# the PHerc0211 fix sheet)
RASTER_BUDGET = 64 << 30
_RASTER_LOCK = threading.Lock()         # build makes lines on parallel threads: each raster is read once
BUILD_THREADS = 4                       # lines built at once (each holds its ~5 GB stack)
# 2026-10-21 (the user: "optimize intake, prep and ink steps for sequential disk reads on mechanical hard drives"): the
# lines of one sheet volume are read in ONE pass over its chunk files, in their on-disk order, at most this many bytes
# of line stacks held at a time (stacks_one_pass); PHerc0358's 21^3 sheet is 12 lines, ~47 GB of stacks
STACK_PASS_BYTES = 64 << 30
STACK_PASS_THREADS = 8                  # chunk files read at once, in on-disk order


class Appended:
    """A sheet-grid raster with close-up windows appended past its own columns (scripts/first_letters/
    closeup_splice.py; its '<raster>.closeups.json' sidecar: blocks [{col0, path}], each window from row 0): zero
    where neither is. Read-only slicing, as to_crop and the page check use it."""

    def __init__(self, base, blocks):
        self.base, self.blocks = base, blocks
        self.shape = base.shape[:-2] + (max([base.shape[-2]] + [b.shape[-2] for _, b in blocks]),
                                        max([base.shape[-1]] + [c + b.shape[-1] for c, b in blocks]))
        self.dtype, self.nbytes = base.dtype, base.nbytes + sum(b.nbytes for _, b in blocks)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        key = key[1:] if key and key[0] is Ellipsis else key
        rs, cs = (list(key) + [slice(None), slice(None)])[:2]
        r0, r1, _ = rs.indices(self.shape[-2])
        c0, c1, _ = cs.indices(self.shape[-1])
        out = np.zeros(self.base.shape[:-2] + (max(0, r1 - r0), max(0, c1 - c0)), self.dtype)
        for col0, a in [(0, self.base)] + list(self.blocks):
            a0, a1, b1 = max(c0, col0), min(c1, col0 + a.shape[-1]), min(r1, a.shape[-2])
            if a0 < a1 and r0 < b1:
                out[..., :b1 - r0, a0 - c0:a1 - c0] = a[..., r0:b1, a0 - col0:a1 - col0]
        return out


RASTER_LAZY_BYTES = 16 << 30   # a page above this as an array (the PHerc0358 32^3 mask: 150 GB) is read window by window


class LazyRaster:
    """A TIFF page read window by window through tifffile's zarr view (only the tiles or strips a slice touches are
    decoded; 2026-10-25: tifffile.imread of the PHerc0358 32^3 mask page was 150 GB). shape and dtype as the array,
    nbytes 0 (nothing is held, so the cache budget ignores it). Read-only slicing, as to_crop and Appended use."""

    def __init__(self, path):
        self._tf = tifffile.TiffFile(str(path))
        self._z = zarr.open(self._tf.aszarr(), mode='r')
        self.shape, self.dtype, self.nbytes = tuple(self._z.shape), np.dtype(self._z.dtype), 0
        self._lock = threading.Lock()

    def __getitem__(self, key):
        with self._lock:
            return np.asarray(self._z[key])

    def close(self):
        self._tf.close()


def raster_array_bytes(path):
    """The page's size as an array, from the TIFF header alone."""
    with tifffile.TiffFile(str(path)) as tf:
        s = tf.series[0]
        return int(np.prod(s.shape)) * np.dtype(s.dtype).itemsize


def raster(path):
    """tifffile.imread through the build's small cache (the line regions of a sheet all crop the same sheet-wide
    maps). Callers must not modify the array. A raster with a '<path>.closeups.json' sidecar also holds the packed
    close-ups' windows past its own columns (Appended). A page past RASTER_LAZY_BYTES comes as a LazyRaster."""
    key = str(path)
    with _RASTER_LOCK:
        if key in _RASTERS:
            _RASTERS.move_to_end(key)
            return _RASTERS[key]
        blocks = Path(f'{path}.blocks.json')
        if blocks.is_file():
            from block_mask import BlockMask
            a = BlockMask(blocks)
        else:
            a = LazyRaster(path) if raster_array_bytes(path) > RASTER_LAZY_BYTES else tifffile.imread(path)
        side = Path(f'{path}.closeups.json')
        if side.is_file():
            a = Appended(a, [(int(b['col0']), tifffile.imread(ROOT / b['path'])) for b in H.read(side)['blocks']])
        _RASTERS[key] = a
        while len(_RASTERS) > 1 and sum(v.nbytes for v in _RASTERS.values()) > RASTER_BUDGET:
            _RASTERS.popitem(last=False)
        return a


def read_rect(zpath, vol, r0, r1, c0, c1, threads=16):
    """vol[:, r0:r1, c0:c1] of a 3-D Zarr v2 array (zpath its directory).  An uncompressed uint8 one with whole-depth
    chunks (the sheet volumes) is read chunk file by chunk file on `threads` threads (2026-10-08: a 21^3 sheet's line
    is ~15,000 chunks, which zarr reads one after another); anything else (a v3 array, compressed chunks) through zarr."""
    if not (Path(zpath) / '.zarray').exists():
        return np.asarray(vol[:, r0:r1, c0:c1])
    meta = H.read(Path(zpath) / '.zarray')
    D, ch, cw = meta['chunks'] if len(meta['chunks']) == 3 else (0, 0, 0)
    if (meta.get('compressor') is not None or meta.get('filters') or len(meta['shape']) != 3 or
            np.dtype(meta['dtype']) != np.uint8 or D != meta['shape'][0] or meta.get('order', 'C') != 'C'):
        return np.asarray(vol[:, r0:r1, c0:c1])
    sep = meta.get('dimension_separator', '.')
    out = np.full((D, r1 - r0, c1 - c0), meta.get('fill_value') or 0, np.uint8)
    keys = [(cy, cx) for cy in range(r0 // ch, (r1 - 1) // ch + 1) for cx in range(c0 // cw, (c1 - 1) // cw + 1)]

    def one(key):
        cy, cx = key
        p = Path(zpath) / f'0{sep}{cy}{sep}{cx}'
        if not p.exists():
            return                                      # an absent chunk: the fill value
        a = np.fromfile(p, np.uint8).reshape(D, ch, cw)
        y0, y1, x0, x1 = max(r0, cy * ch), min(r1, cy * ch + ch), max(c0, cx * cw), min(c1, cx * cw + cw)
        out[:, y0 - r0:y1 - r0, x0 - c0:x1 - c0] = a[:, y0 - cy * ch:y1 - cy * ch, x0 - cx * cw:x1 - cx * cw]
    if r1 > r0 and c1 > c0:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, keys))
    return out


SAVE_STEP = 64 << 20                    # save_npy's write size: whole sectors, sequential on the drive


def save_npy_banded(path, a, dtype, band=BASE_BAND_ROWS):
    """np.save(path, a.astype(dtype)), the same bytes, converted band by band into an np.lib.format memmap (its header is
    np.save's: the same sorted dict, padded alike) -- never a full-size converted copy."""
    import numpy.lib.format as npf
    out = npf.open_memmap(str(path), mode='w+', dtype=np.dtype(dtype), shape=a.shape)
    rows = a.shape[0] if a.ndim else 0
    if a.ndim == 0:
        out[...] = a
    for y in range(0, rows, band):
        out[y:y + band] = a[y:y + band]                       # the cast astype makes (round half to even)
    out.flush()
    del out


def save_npy(path, a, dtype=None):
    """np.save(path, a), the same bytes, written as large sequential unbuffered writes (FILE_FLAG_NO_BUFFERING |
    FILE_FLAG_WRITE_THROUGH, SAVE_STEP-sized sector-aligned chunks) and truncated to the exact length. 2026-10-21: a
    line's 4-8 GB stack.npy went through the file cache at 31-42 MB/s to durable on the mechanical D: under load (the
    lazy writer's small I/Os among everyone else's; 123 s of a 149 s line build) against 153 MB/s for the same bytes
    unbuffered (output/hdd_io_20261021/write_bench.json). np.save off Windows, for a non-contiguous array, or when a
    direct write fails; the written file is checked (header, shape, sampled rows) before it is used.
    dtype (2026-10-25): np.save(path, a.astype(dtype))'s bytes, each SAVE_STEP chunk converted as it is written --
    never a full-size converted copy (the PHerc0358 32^3 base maps: 27 GB of float16 per 13.7 G px line)."""
    import numpy.lib.format as npf
    path = Path(path)
    if dtype is not None and np.dtype(dtype) == a.dtype:
        dtype = None
    if os.name != 'nt' or not a.flags.c_contiguous:
        if dtype is None:
            np.save(path, a)
        else:
            save_npy_banded(path, a, dtype)
        return
    import ctypes
    from ctypes import wintypes
    head = io.BytesIO()
    out_dtype = np.dtype(dtype) if dtype is not None else a.dtype
    hd = npf.header_data_from_array_1_0(a)
    hd['descr'] = npf.dtype_to_descr(out_dtype)                 # the header np.save writes for a.astype(dtype)
    npf.write_array_header_1_0(head, hd)
    head = head.getvalue()
    isz = out_dtype.itemsize
    src_flat = a.reshape(-1)                                    # a view (C-contiguous)
    flat = src_flat.view(np.uint8) if dtype is None else None
    total = len(head) + src_flat.size * isz
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    k32.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                              ctypes.c_void_p]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.CreateFileW(str(path), 0x40000000, 0, None, 2, 0x20000000 | 0x80000000, None)   # CREATE_ALWAYS, direct
    if h is None or h == ctypes.c_void_p(-1).value:
        np.save(path, a)
        return
    buf = k32.VirtualAlloc(None, SAVE_STEP, 0x3000, 0x04)       # page-aligned (sector-aligned) staging buffer
    ok = buf is not None
    try:
        done, pos = wintypes.DWORD(0), 0                        # pos: bytes of the file already written
        while ok and pos < total:
            n = min(SAVE_STEP, total - pos)
            at = 0
            if pos < len(head):                                 # the first chunk carries the header
                ctypes.memmove(buf, head, len(head))
                at = len(head)
            src = pos + at - len(head)
            if flat is not None:
                ctypes.memmove(buf + at, flat.ctypes.data + src, n - at)
            else:                                               # this chunk's elements, converted (offsets are
                part = src_flat[src // isz:(src + n - at) // isz].astype(out_dtype)   # whole items: 64-byte header)
                ctypes.memmove(buf + at, part.ctypes.data, n - at)
            padded = (n + 4095) // 4096 * 4096
            if padded > n:
                ctypes.memset(buf + n, 0, padded - n)
            ok = bool(k32.WriteFile(h, buf, padded, ctypes.byref(done), None)) and done.value == padded
            pos += n
    finally:
        k32.CloseHandle(h)
        if buf:
            k32.VirtualFree(buf, 0, 0x8000)                     # MEM_RELEASE
    if ok:
        os.truncate(path, total)                                # the last sector's padding off
        m = np.load(path, mmap_mode='r')
        rows = sorted({0, a.shape[0] // 2, a.shape[0] - 1}) if a.ndim and a.shape[0] else []
        ok = m.shape == a.shape and m.dtype == out_dtype and all(np.array_equal(m[r], a[r].astype(out_dtype))
                                                                 for r in rows)
        del m
    if not ok:                                                  # any doubt: the ordinary buffered write
        log(f'{path.name}: the direct write failed or did not verify; written with np.save instead')
        if dtype is None:
            np.save(path, a)
        else:
            save_npy_banded(path, a, dtype)


def one_pass_ready(zpath):
    """The chunk layout stacks_one_pass reads, or None: an uncompressed uint8 3-D zarr v2 array in C order whose
    chunks hold the whole depth (the sheet volumes); anything else is read through read_rect."""
    try:
        meta = H.read(Path(zpath) / '.zarray')
    except (OSError, ValueError):
        return None
    if (meta.get('compressor') is not None or meta.get('filters') or len(meta.get('shape', ())) != 3 or
            np.dtype(meta['dtype']) != np.uint8 or meta.get('order', 'C') != 'C' or len(meta['chunks']) != 3 or
            meta['chunks'][0] != meta['shape'][0]):
        return None
    return meta


def stacks_one_pass(zpath, jobs, threads=STACK_PASS_THREADS, ct_only=False):
    """{name: stack} for several lines of ONE sheet volume (one_pass_ready), each stack[:, crop] = vol[:, source] for
    every fragment, exactly what build_region's per-fragment read_rect assembles. Every chunk file is read once, in
    on-disk order (its NTFS file index = the order the block renders wrote it, the sheet chunks being hard links to
    them), on `threads` threads, and scattered into every line that takes it. jobs: [(name, h, w, frs)].
    2026-10-21: per-line reads (16 threads x 4 lines) kept D: at a queue of ~20 moving ~32 MB/s with the CPU idle.
    ct_only (2026-10-25): {name: CT view} instead -- each line's max over the 9 centre layers (h x w), what
    write_ct_view takes from a stack -- for window-mode lines, which keep no stack: the PHerc0358 32^3's lines are
    189-267 GB of stack each (777 GB for one sheet) against 1/21 of that as CT views."""
    meta = one_pass_ready(zpath)
    if meta is None:
        raise ValueError(f'{zpath}: not a sheet volume stacks_one_pass can read')
    D, ch, cw = meta['chunks']
    c = D // 2
    sep = meta.get('dimension_separator', '.')
    fill = meta.get('fill_value') or 0
    stacks = {name: np.full((h, w) if ct_only else (D, h, w), fill, np.uint8) for name, h, w, _ in jobs}
    lead = () if ct_only else (slice(None),)             # the layers axis of a stack; a CT view has none
    need = {}
    for name, h, w, frs in jobs:
        for f in frs:
            c0, r0, _, _ = f['crop']
            s0, t0, s1, t1 = f['source']
            turn = FT.turn_of(f)
            for cy in range(t0 // ch, (t1 - 1) // ch + 1):
                for cx in range(s0 // cw, (s1 - 1) // cw + 1):
                    need.setdefault((cy, cx), []).append((name, c0, r0, s0, t0, s1, t1, turn))
    order = []
    for key in need:
        p = Path(zpath) / f'0{sep}{key[0]}{sep}{key[1]}'
        try:
            order.append((os.stat(p).st_ino, key, p))
        except FileNotFoundError:
            pass                                        # an absent chunk: the fill value, already in place
    order.sort()

    def one(item):
        _, (cy, cx), p = item
        a = np.fromfile(p, np.uint8).reshape(D, ch, cw)
        for name, c0, r0, s0, t0, s1, t1, turn in need[(cy, cx)]:
            y0, y1 = max(t0, cy * ch), min(t1, cy * ch + ch)
            x0, x1 = max(s0, cx * cw), min(s1, cx * cw + cw)
            if not (y0 < y1 and x0 < x1):
                continue
            part = a[:, y0 - cy * ch:y1 - cy * ch, x0 - cx * cw:x1 - cx * cw]
            if ct_only:
                part = part[max(0, c - 4):c + 5].max(0)
            if FT.is_identity(turn):
                stacks[name][lead + (slice(r0 + y0 - t0, r0 + y1 - t0), slice(c0 + x0 - s0, c0 + x1 - s0))] = part
            else:                                       # the chunk's part of the source block lands turned
                f = dict(crop=[c0, r0, c0 + FT.turned_shape(t1 - t0, s1 - s0, turn)[1],
                               r0 + FT.turned_shape(t1 - t0, s1 - s0, turn)[0]], source=[s0, t0, s1, t1],
                         turn=FT.turn_json(turn))
                xs, ys = FT.source_to_crop(f, [x0, x1 - 1, x0, x1 - 1], [y0, y0, y1 - 1, y1 - 1])
                stacks[name][lead + (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))] = FT.apply(part, turn)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, order))
    return stacks


def stack_source(spec, cfg):
    """(zarr path, h, w, frs) of a region build_region would read, when stacks_one_pass can read it; else None."""
    try:
        c = sheet_cfg(cfg, spec)
        _, w, h, frs = region_fragments(spec, c)
        zpath = sheet_input(c, spec, 'volume')
    except Exception:                                   # noqa: BLE001 -- build_region reports its own failure
        return None
    if one_pass_ready(zpath) is None or not frs or not crops_disjoint(frs):
        return None
    return zpath, h, w, frs


def window_mode(cfg, spec):
    """True when the region's sheet keeps its lines as windows into the sheet volume (line_stack.WINDOW): no stack."""
    return sheet_cfg(cfg, spec).get('line_stacks') == LS.WINDOW


# 2026-10-25 (the PHerc0358 32^3: lines of 9-12.7 G px): what the lines built at once may hold beside the batch's
# one-pass arrays -- each line's CT view, valid mask and two same-size temporaries (valid.png, the CT view's mask)
BUILD_BUDGET_BYTES = 96 << 30


def line_build_bytes(spec, cfg):
    """What build_region holds for one line beside the one-pass arrays: window mode (no stack) the CT view, the
    valid mask and two same-size temporaries; else its stack, one fragment read of up to the same size, and those."""
    src = stack_source(spec, cfg)
    if src is None:
        return 0
    return (4 if window_mode(cfg, spec) else 2 * 21 + 3) * src[1] * src[2]


def lines_at_once(part, cfg):
    """Lines of a batch built in parallel: BUILD_THREADS, or fewer so that many lines' arrays fit BUILD_BUDGET_BYTES
    (the PHerc0358 32^3's largest line, 12.7 G px, builds alone)."""
    big = max([line_build_bytes(spec, cfg) for fn, spec in part if fn is build_region], default=0)
    return max(1, min(BUILD_THREADS, BUILD_BUDGET_BYTES // big)) if big else BUILD_THREADS


def stack_batches(todo, cfg):
    """todo split into consecutive runs whose one-pass stacks (CT views for window-mode lines) fit STACK_PASS_BYTES
    (a larger line alone)."""
    parts, part, held = [], [], 0
    for item in todo:
        size = 0
        if item[0] is build_region:
            src = stack_source(item[1], cfg)
            size = 0 if src is None else (1 if window_mode(cfg, item[1]) else 21) * src[1] * src[2]
        if part and held + size > STACK_PASS_BYTES:
            parts.append(part)
            part, held = [], 0
        part.append(item)
        held += size
    if part:
        parts.append(part)
    return parts


def one_pass_stacks(part, cfg):
    """{name: stack} for the build_region items of one batch, one stacks_one_pass per sheet volume."""
    groups, modes = {}, {}
    for fn, spec in part:
        if fn is not build_region:
            continue
        src = stack_source(spec, cfg)
        if src is not None:
            groups.setdefault(src[0], []).append((spec['name'], src[1], src[2], src[3]))
            modes.setdefault(src[0], set()).add(window_mode(cfg, spec))
    out = {}
    for zpath, jobs in groups.items():
        t = time.time()
        if len(modes[zpath]) != 1:
            raise RuntimeError(f'{zpath.parent.name}: its lines mix window-mode and stack-mode packs')
        ct_only = modes[zpath] == {True}
        out.update(stacks_one_pass(zpath, jobs, ct_only=ct_only))
        gb = sum((1 if ct_only else 21) * h * w for _, h, w, _ in jobs) / 2 ** 30
        log(f'{len(jobs)} line {"CT view(s)" if ct_only else "stack(s)"} of {zpath.parent.name}: one ordered pass over '
            f'the sheet volume, {gb:.1f} GB ({time.time() - t:.0f}s)')
    return out


PREFETCH_THREADS = 8                    # chunk files a read-ahead reads at once, in on-disk order
PREFETCH_MARGIN = 256                   # px past each fragment's source rect: the inference's patches reach past it


def chunk_files(zpath, rects):
    """The existing chunk files of a sheet volume (one_pass_ready layout) under source rects [(r0, r1, c0, c1)], in
    on-disk order (NTFS file index, as stacks_one_pass reads them); [] for any other layout."""
    meta = one_pass_ready(zpath)
    if meta is None:
        return []
    _, ch, cw = meta['chunks']
    _, n_h, n_w = meta['shape']
    sep = meta.get('dimension_separator', '.')
    keys = set()
    for r0, r1, c0, c1 in rects:
        r0, r1, c0, c1 = max(0, r0), min(n_h, r1), max(0, c0), min(n_w, c1)
        if r0 >= r1 or c0 >= c1:
            continue
        keys.update((cy, cx) for cy in range(r0 // ch, (r1 - 1) // ch + 1) for cx in range(c0 // cw, (c1 - 1) // cw + 1))
    found = []
    for cy, cx in keys:
        p = Path(zpath) / f'0{sep}{cy}{sep}{cx}'
        try:
            found.append((os.stat(p).st_ino, p))
        except FileNotFoundError:
            pass                                        # an absent chunk: the fill value, nothing to read
    return [p for _, p in sorted(found)]


def prefetch_region(info):
    """Read every chunk file a region's inference reads (its fragments' source rects + PREFETCH_MARGIN) once, in
    on-disk order on PREFETCH_THREADS threads, so predict_crop's chunk-by-chunk zarr reads come from the file cache.
    2026-10-21: the bk2ff base maps read D: at 5 MB/s (32 reads/s) with both cards idle.  An unreadable file is left to
    the inference to report.  Returns (files, bytes, seconds)."""
    t, m = time.time(), PREFETCH_MARGIN
    rects = [(f['source'][1] - m, f['source'][3] + m, f['source'][0] - m, f['source'][2] + m) for f in info['fragments']]
    paths = chunk_files(TE.local_path(info['zarr']), rects)

    def one(p):
        try:
            with open(p, 'rb') as fh:
                return len(fh.read())
        except OSError:
            return 0
    with ThreadPoolExecutor(PREFETCH_THREADS) as ex:
        n = sum(ex.map(one, paths))
    return len(paths), n, time.time() - t


def crops_disjoint(frs):
    """True when no two fragments' crop rectangles overlap (then the one-pass scatter equals the per-fragment
    assembly, in which a later fragment overwrites an earlier one)."""
    rects = sorted(tuple(f['crop']) for f in frs)
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            if b[0] >= a[2]:
                break
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                return False
    return True


def pub_label(cfg):
    """Name label of the published maps: <sheet>_<label>_ink.tif, _bestquality_ink.tif, _bestquality_ink_strip.*
    ('readerv2'; the context-apron set in ink_outs/apron publishes 'readerv2_apron')."""
    return cfg.get('publish_label', 'readerv2')


# 'ct_view' (2026-10-13, user: "get rid of the big CT TIFF and just do the annotator strips first"): a sheet entry whose
# lines take their CT view from their own stack ('stack') instead of a published whole-sheet CT page
SHEET_KEYS = ('ink_outs', 'publish_label', 'model_tag', 'published_model', 'ct_view', 'line_stacks', 'inputs')
# 'line_stacks': 'window' (2026-10-21, lines as windows): the sheet's line packs write no stack.npy; region.json says
# "stack": "window" and every reader goes through the sheet volume (scripts/ink/line_stack.py)


def sheet_cfg(cfg, spec):
    """The config as one sheet's regions see it: a 'sheets' entry (and its line regions, which carry the keys) may
    name its own published set -- 'ink_outs' (strip ledger, CT page, maps), 'publish_label', 'model_tag' (the box
    folder's <tag>_<model_tag>_w0.tif depth windows) and 'published_model' (the explorer's name for those maps).
    2026-10-03: the dragon job's sheet, G12k on vc renders in ink_sheets_xyz/G12k, beside the reader-v2 set.
    2026-10-22 (user: "turn on windows for pherc0358"): the config's 'line_stacks_by_scroll' {scroll: 'window'} is the
    'line_stacks' of every sheet of that scroll that names none itself, sheets an intake adds later included."""
    over = {k: spec[k] for k in SHEET_KEYS if spec.get(k)}
    if 'line_stacks' not in over and (cfg.get('line_stacks_by_scroll') or {}).get(spec.get('scroll')):
        over['line_stacks'] = cfg['line_stacks_by_scroll'][spec['scroll']]
    return dict(cfg, **over) if over else cfg


def sheet_input(cfg, spec, kind):
    """An exact input-file reference. Legacy sheets retain their original naming convention.

    New sheet entries carry inputs {volume, mask, report, strip_ledger}; those
    files can be independently named and live on any drive. Line packs carry
    the resolved volume/report/ledger paths onward to annotation and inference.
    """
    spec = dict(box=spec) if isinstance(spec, str) else spec
    entry = next((s for s in cfg.get('sheets', []) if s.get('box') == spec.get('box') and
                  (not spec.get('sheet') or s.get('sheet') == spec['sheet'])), {})
    spec = dict(entry, **spec)
    refs = {**(entry.get('inputs') or {}), **(cfg.get('inputs') or {}), **(spec.get('inputs') or {})}
    if kind in refs:
        if not isinstance(refs[kind], str) or not refs[kind]:
            raise ValueError(f'{kind}: sheet input must be a nonempty file path')
        return ROOT / refs[kind]
    if refs:
        if kind in ('tifxyz', 'tifxyz_ledger'):
            return None                        # geometry is referenced by the explicit report
        raise ValueError(f'{spec.get("box")}: missing explicit sheet input {kind}')
    if kind == 'strip_ledger':
        cs = sheet_cfg(cfg, spec)
        return ROOT / cs['ink_outs'] / 'strips' / f"{spec['sheet']}_{pub_label(cs)}_bestquality_ink_strip.json"
    base = ROOT / cfg['experiment'] / 'boxes' / spec['box']
    tag = spec['box'].lower()
    suffix = dict(volume=f'{tag}_layers.zarr/0', mask=f'{tag}_layers_mask.tif', report=f'{tag}_layers_report.json',
                  tifxyz=f'{tag}_tifxyz', tifxyz_ledger=f'{tag}_tifxyz_ledger.json')
    return base / suffix[kind]


def checks_dir(cfg):
    """Where the region checks' comparison maps live (default: <experiment>/region_checks)."""
    return ROOT / cfg.get('region_checks', str(Path(cfg['experiment']) / 'region_checks'))


V8IN_GROUP = 'ink-8um v8-in (Youssef Nader)'
V8IN_LABELS = {'v8in': 'v8-in base model', 'v8in1447': 'v8-in, PHerc1447 fine-tune (w058+w060; w062 held out)'}


def v8in_label(tag):
    """Catalogue label of a v8-in map tag: <model>, <model>_reverse / <model>reverse, or <model>rev (v8in_bonanza's
    depth-reversed maps, e.g. v8in1447rev) = that model with the layer order reversed."""
    rev = 'reverse' in tag or tag.endswith('rev')
    base = tag.replace('_reverse', '').replace('reverse', '')
    if base.endswith('rev'):
        base = base[:-3]
    return V8IN_LABELS.get(base, base) + (', layer order reversed (control)' if rev else '')


def region_maps_catalog(spec, cfg):
    """(id, group, label, source-grid tif, scale) of every existing map of the region: the published reader-v2 maps,
    its depth windows, the region check's comparison models, and the v8-in maps (<v8in_outs>/<sheet>_v8in*_ink.tif:
    plain probabilities). scale = how the explorer stretches the map: 'ink9um' undoes the ink_9um label smoothing
    (.25..75 -> 0..1), 'prob' shows 0..255 as 0..1."""
    cfg = sheet_cfg(cfg, spec)
    exp, outs, lab = ROOT / cfg['experiment'], ROOT / cfg['ink_outs'], pub_label(cfg)
    box, sheet, tag = spec['box'], spec['sheet'], spec['box'].lower()
    chk = checks_dir(cfg) / spec.get('region_check', '')
    grp, mt = f"{cfg.get('published_model', 'reader-v2')} (published)", cfg.get('model_tag', 'readerv2')
    items = [('rv2_bq', grp, 'best quality (mean of 3 windows)', outs / f'{sheet}_{lab}_bestquality_ink.tif',
              'ink9um'),
             ('rv2_plain', grp, 'plain command (centred window)', outs / f'{sheet}_{lab}_ink.tif', 'ink9um'),
             ('rv2_w0', grp, 'window -2 layers', exp / 'boxes' / box / f'{tag}_{mt}_w0.tif', 'ink9um'),
             ('rv2_w4', grp, 'window +2 layers', exp / 'boxes' / box / f'{tag}_{mt}_w4.tif', 'ink9um'),
             ('rv2_reverse', 'region check', 'reader-v2, layer order reversed', chk / 'readerv2_w2_reverse.tif',
              'ink9um'),
             ('ink9um_s42', 'region check', 'ink_9um seed 42 (released)', chk / 'ink9um_seed42_w2.tif', 'ink9um')]
    # a line region carries the ink_9um comparison of the retired boxes it holds (computed for those boxes only; the
    # region check's reversed reader-v2 is NOT carried: the line's own reverse control covers the whole line)
    for k, c in enumerate(c for c in spec.get('carried', []) if c.get('region_check')):
        items.append((f"ink9um_s42{f'_{k}' if k else ''}", 'region check',
                      f"ink_9um seed 42 (released; computed for the old {c['name']} box only)",
                      checks_dir(cfg) / c['region_check'] / 'ink9um_seed42_w2.tif', 'ink9um'))
    v8 = cfg.get('v8in_outs', 'ink_outs/v8in')         # null: no v8-in maps (they are rendered by our renderer)
    for q in sorted((ROOT / v8).glob(f'{sheet}_v8in*_ink.tif')) if v8 else []:
        t = q.name[len(sheet) + 1:-len('_ink.tif')]
        items.append((t, V8IN_GROUP, v8in_label(t), q, 'prob'))
    return [it for it in items if it[3].is_file()]


def extra_overlays(spec, frs, w, h):
    """Config region key 'overlays': rasters on the SOURCE sheet grid moved onto the crop through the fragments,
    for the eyes (never trained on): kind 'map' (0..255 as they are), 'labels' (0/1/2 -> 0/40/255: not ink faint,
    ink full), 'segments' (255 where the raster's value is in 'indices'). Returns (id, group, label, crop map,
    source, scale) per existing file."""
    out = []
    for o in spec.get('overlays', []):
        src = ROOT / o['source']
        if not src.is_file():
            log(f"overlay {o['id']}: {src} is missing, skipped")
            continue
        a = to_crop(raster(src), frs, w, h)
        kind = o.get('kind', 'map')
        if kind == 'labels':
            a = np.where(a == 2, 255, np.where(a == 1, 40, 0)).astype(np.uint8)
        elif kind == 'segments':
            a = np.where(np.isin(a, list(o.get('indices', []))), 255, 0).astype(np.uint8)
        else:
            a = a.astype(np.uint8)
        out.append((o['id'], o.get('group', 'reference'), o['label'], a, str(src), o.get('scale', 'prob')))
    return out


def hecate_sources(spec):
    """(Hecate source, label suffix) of every Hecate map of a region: its own ('hecate') and those carried from the
    retired boxes it holds, where a map on the old box's crop grid becomes a page-grid map at that box."""
    out = [(spec['hecate'], '')] if spec.get('hecate') else []
    for c in spec.get('carried', []):
        hs = c.get('hecate')
        if hs:
            if hs.get('grid', 'crop') == 'crop':
                hs = dict(hs, grid='page', page_box=c['page_box'])
            out.append((hs, f" (computed around the old {c['name']} box only)"))
    return out


def hecate_maps(spec, frs, w, h):
    """Hecate 9.6 um overlays of a region (config region key 'hecate', and those carried from retired boxes): its
    forward map and the layer-reversed control, as the region checks store them -- uint8 = round(255 p) PNGs on
    Hecate's 9.6 um grid of the region's own page crop ('grid': 'crop'), of a strip-page box ('grid': 'page',
    'page_box': [x, y, w, h], placed by the region's own page box) or of a source-grid window ('grid': 'source',
    'window': [x, y, w, h]). Resized back (bilinear, as other_models_region.py does) and moved onto the crop.
    Returns (id, group, label, crop-grid uint8 map, source path) per existing PNG."""
    out = []
    for n, (hs, suffix) in enumerate(hecate_sources(spec)):
        for key, mid, label in (('png', 'hecate96', 'Hecate 9.6 um (team model, context-apron render)'),
                                ('reverse_png', 'hecate96_reverse', 'Hecate 9.6 um, layer order reversed (control)')):
            p = ROOT / hs[key] if hs.get(key) else None
            if p is None or not p.is_file():
                continue
            a = np.asarray(Image.open(p))
            a = (a[..., 0] if a.ndim == 3 else a).astype(np.uint8)
            grid = hs.get('grid', 'crop')
            if grid == 'crop':
                img = np.asarray(Image.fromarray(a).resize((w, h), Image.BILINEAR))
            elif grid == 'page':
                hx, hy, hw, hh = hs['page_box']
                rx, ry = spec['page_box'][:2]
                full = np.asarray(Image.fromarray(a).resize((hw, hh), Image.BILINEAR))
                img = np.zeros((h, w), np.uint8)
                x0, y0, x1, y1 = max(hx, rx), max(hy, ry), min(hx + hw, rx + w), min(hy + hh, ry + h)
                if x0 < x1 and y0 < y1:
                    img[y0 - ry:y1 - ry, x0 - rx:x1 - rx] = full[y0 - hy:y1 - hy, x0 - hx:x1 - hx]
            else:
                wx, wy, ww, wh = hs['window']
                win = np.asarray(Image.fromarray(a).resize((ww, wh), Image.BILINEAR))
                img = np.zeros((h, w), np.uint8)
                for f in frs:
                    c0, r0, c1, r1 = f['crop']
                    s0, t0, s1, t1 = f['source']
                    x0, y0, x1, y1 = max(s0, wx), max(t0, wy), min(s1, wx + ww), min(t1, wy + wh)
                    if x0 >= x1 or y0 >= y1:
                        continue                                    # this fragment lies outside Hecate's window
                    img[r0 + y0 - t0:r0 + y1 - t0, c0 + x0 - s0:c0 + x1 - s0] = win[y0 - wy:y1 - wy, x0 - wx:x1 - wx]
            if not img.any():
                continue                                            # a carried box that only grazes this line
            out.append((mid + (f'_{n}' if n else ''), 'Hecate (team model)', label + suffix, img, str(p)))
    return out


REVERSE_ID = 'rv2_reverse_local'
# reader-v2-step040000: the base of every base map made before region.json recorded checks.base_sha256 (2026-10-03)
LEGACY_BASE_SHA256 = '654ec5acec2b6c4788d9cb326e2f0b8c2c730584949a934ef775db7f6ab5d3a6'
# the ink run's model registry (published maps name their model there) and the base_source of a base map taken
# from it (base_maps, 2026-10-06)
INK_MODELS = ROOT / 'configs/ink/region_ink_all_models.json'
BASE_FROM_INK_RUN = 'published best-quality map of the ink run (the same checkpoint; not re-inferred)'


def base_label(cfg, scroll=None):
    """The base model's name in the explorer and the run panel: config model.label (reader-v2 before 2026-10-03), or
    the scroll's own (model_by_scroll)."""
    if scroll and scroll in (cfg.get('model_by_scroll') or {}):
        return base_spec(scroll, cfg).get('label', 'reader-v2')
    return cfg.get('model', {}).get('label', 'reader-v2')


def base_display(cfg):
    """The explorer's base label: the default base, then each scroll that reads with its own."""
    extra = [f'{s}: {base_label(cfg, s)}' for s in sorted(cfg.get('model_by_scroll') or {})]
    return base_label(cfg) + (' | ' + '; '.join(extra) if extra else '')


def bases_by_scroll(cfg):
    """workspace.json's record of the per-scroll bases: {scroll: {label, checkpoint, sha256}}."""
    return {s: dict(label=base_label(cfg, s), checkpoint=str(ROOT / base_spec(s, cfg)['checkpoint']),
                    sha256=base_spec(s, cfg)['sha256'])
            for s in sorted(cfg.get('model_by_scroll') or {})}


def base_reverse_ids(sha):
    """Catalogue ids that hold the base model's layer-reversed control: reader-v2's are the region check's and the
    one built here; any other base's carries its checkpoint hash, so a control is never shown under a model that did
    not make it. The first id is the one base_maps writes."""
    return (REVERSE_ID, 'rv2_reverse') if sha == LEGACY_BASE_SHA256 else (f'base_reverse_{sha[:12]}',)


def base_made_by(info):
    """sha256 of the checkpoint that made the region's base map: recorded since 2026-10-03; a map made before then
    (its inference check is present) is reader-v2's; None when the region has none."""
    checks = info.get('checks', {})
    if checks.get('base_sha256'):
        return checks['base_sha256']
    return LEGACY_BASE_SHA256 if checks.get('base_vs_published_bq_pearson') is not None else None


def unserved_lines(ws, names):
    """The names not in workspace.json. 2026-10-21: `basemaps --only` skipped a requested line that was built but never
    registered (an interrupted intake) without a word, and it stayed un-inked (PHerc0358 bk2ff lines 01-07); basemaps
    now makes the served lines and then fails naming these."""
    served = {r['name'] for r in H.read(ws / 'workspace.json')['regions']}
    return sorted(set(names or []) - served)


def basemap_regions(ws, only=None, scroll=None):
    """Select mutable packs before retiring any maps; archived snapshots are read-only."""
    def readonly(info):
        preview = info.get('pipeline_preview') or {}
        return preview.get('kind') == 'history' or preview.get('readonly', False)

    selected = []
    for entry in H.read(ws / 'workspace.json')['regions']:
        if (only is not None and entry['name'] not in only) or (scroll and entry.get('scroll') != scroll):
            continue
        if readonly(entry):
            continue
        path = TE.local_path(entry['dir'], base=ws) / 'region.json'
        if not path.exists():
            continue
        info = H.read(path)
        if not readonly(info):
            selected.append(info | dict(dir=entry['dir']))
    return selected


_BASE_PREPROCESS_UNSET = object()


def retire_base(d, info, sha, preprocessing=_BASE_PREPROCESS_UNSET):
    """Move a region's base map that another checkpoint made (base_prob.npy, ft_maps/*_base_*) to
    superseded_base/<its hash>/ -- outside ft_maps, so the explorer never shows it under the new base's name and
    'Remove all runs' never touches it -- and clear its checks. Returns the moved file names."""
    made = base_made_by(info)
    old_preprocessing=info.get('checks',{}).get('base_sheet_colour_mask')
    changed = preprocessing is not _BASE_PREPROCESS_UNSET and preprocessing!=old_preprocessing
    # A carried interim display has no probability array: base_maps will infer it anew. Keep its
    # same-checkpoint pixels visible until that inference publishes, even when conditioning changes.
    if made == sha and (info.get('checks', {}).get('base_fit') or {}).get('exact') is False and not (d / 'base_prob.npy').exists():
        return []
    if made == sha and not changed:
        return []
    files = [d / 'base_prob.npy'] + sorted((d / 'ft_maps').glob(f"{info['name']}_k*_base_*.tif"))
    files = [p for p in files if p.is_file()]
    # A preprocessing change can share the checkpoint SHA. Preserve the old
    # reverse control too; it cannot stand in for the newly conditioned input.
    cat_p=d/'maps/catalog.json'
    cat=H.read(cat_p) if changed and cat_p.exists() else None
    reverse_ids=set(base_reverse_ids(made)) if changed and made else set()
    if cat is not None:
        for entry in cat:
            if entry.get('id') in reverse_ids:
                p=d/'maps'/entry['file']
                if p.is_file():files.append(p)
    if files:
        dest = d / 'superseded_base' / (made[:12] if made else 'unknown')
        if changed:
            import sheet_colour_mask as SCM
            dest=dest/('ownership-'+SCM.digest(old_preprocessing)[:12] if old_preprocessing else 'unmasked')
        if any((dest/p.name).exists() for p in files):dest=dest/H.now().replace(':','').replace('-','')
        dest.mkdir(parents=True, exist_ok=True)
        for p in files:
            p.replace(dest / p.name)
    if cat is not None:H.write(cat_p,[e for e in cat if e.get('id') not in reverse_ids])
    for k in ('base_sha256', 'base_sheet_colour_mask', 'base_vs_published_bq_pearson', 'forward_share_ge_05'):
        info.get('checks', {}).pop(k, None)
    return [p.name for p in files]


def stamp_base(ws, cfg):
    """workspace.json names the base the explorer shows and runs start from (config 'model'), so switching the
    base relabels a served workspace without rebuilding its packs."""
    wj = H.read(ws / 'workspace.json')
    wj.update(base_model_label=base_display(cfg), checkpoint=str(base_checkpoint()), base_sha256=cfg['model']['sha256'],
              base_by_scroll=bases_by_scroll(cfg), title=cfg.get('title', wj.get('title')))
    H.write(ws / 'workspace.json', wj)


def region_fragments(spec, cfg):
    """The crop's fragments: a strip-page box through the ledger ('page_box'), or a sheet-grid box as one
    fragment ('source_box' [x, y, w, h] on the big sheet). Returns (ledger or None, w, h, fragments)."""
    cfg = sheet_cfg(cfg, spec)
    outs, sheet = ROOT / cfg['ink_outs'], spec['sheet']
    if 'source_box' in spec:
        x, y, w, h = spec['source_box']
        return None, w, h, [dict(piece=-1, line=-1, page=None, crop=[0, 0, w, h], source=[x, y, x + w, y + h])]
    x, y, w, h = spec['page_box']
    ledger = sheet_input(cfg, spec, 'strip_ledger')
    frs = line_fragments(ledger, spec['page_box'], spec.get('line'))
    return ledger, w, h, apply_patches(frs, spec.get('patches'), spec['page_box'], spec.get('line'))


def line_fragments(ledger, box, line=None):
    """fragments() of a page box, only the given strip line's when it names one: a line grown by a close-up taller than
    it (closeup_splice.py) reaches into the next line's rows and must not take that line's fragments."""
    frs = fragments(ledger, box)
    return frs if line is None else [f for f in frs if f['line'] == line]


def patched_height(i, box, patches):
    """A strip line's page-box height grown to its close-ups (patches of this line, 'line_index' i): they keep the
    close-up's whole height below the box (user 2026-10-09: "it feels like they seem to be cropping at the bottom of the
    box. if they need to extend in an axis to get more space, they should do so")."""
    bottoms = [p['page_rect'][3] for p in patches or [] if p.get('line_index') == i]
    return max([box[3]] + [b - box[1] for b in bottoms])


def patched_width(i, box, patches):
    """A complete replacement keeps its native canvas width instead of clipping it to the old line."""
    rights=[p['page_rect'][2] for p in patches or [] if p.get('line_index')==i]
    return max([box[2]]+[r-box[0] for r in rights])


# ------------------------------------------------------------------------------------------------ whole sheets
def boxes_meet(a, b):
    """Two [x, y, w, h] boxes share at least one pixel."""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def held_pieces(cfg, sheet_spec):
    """The sheet's First Letters lead pieces: every no_train_areas entry on its box, and every 'lead_areas' entry -- lead
    pieces kept in the annotator WITHOUT being held out of training (user 2026-10-07: "annotate everything and see where
    letters go, then as a post-process specify no-train regions"), so their kibble tray lines stay served."""
    return {int(p) for a in cfg.get('no_train_areas', []) + cfg.get('lead_areas', []) if a.get('box') == sheet_spec['box']
            for p in a.get('pieces', [])}


def keeps_line(line, pieces, carried, held):
    """Whether a strip line becomes an annotator region.  The kibble tray (the strip page's small pieces, line 'tray')
    is left out (user 2026-10-06: "in order to make retraining/ingestion faster - do not bother feeding the 'kibble'
    section of the unwrap into the ink annotator or looking for strokes there"), except a tray line that holds a lead
    piece (no_train_areas) or carries an old box's labels."""
    return not line.get('tray') or bool(carried) or bool(set(pieces) & held)


def line_regions(sheet_spec, cfg, ledger=None):
    """A whole sheet (config 'sheets' entry: prefix, box, scroll, sheet) as one region per line of its best-quality
    ink strip page: the line's page box [x, y, w, h] tight to its fragments (x from the first fragment's left edge to
    the last one's right edge, y = the line's dy and h), so each fragment -- and each covered page pixel -- is in
    exactly one region. A retired box of the same sheet whose page box meets the line is 'carried': its comparison
    maps come along (hecate_sources, region_maps_catalog) and its labels move there (migrate_labels). The sheet's
    'overlays' (sheet-grid rasters, e.g. other models run on one box) go to every line; a line where one has nothing
    on its surface does not list it (write_maps). Each line carries the sheet's own published set (sheet_cfg)."""
    cfg = sheet_cfg(cfg, sheet_spec)
    led = ledger if isinstance(ledger, dict) else H.read(ledger or sheet_input(cfg, sheet_spec, 'strip_ledger'))
    lines = [dict(zip(led['line_fields'], v)) for v in led['line_list']]
    frs = [dict(zip(led['fragment_fields'], v)) for v in led['fragment_list']]
    for f, tn in zip(frs, led.get('fragment_turns') or [None] * len(frs)):      # a turned fragment's page width
        f['page_w'] = FT.turned_shape(f['sy1'] - f['sy0'], f['sx1'] - f['sx0'], FT.normalize(*tn) if tn else FT.IDENTITY)[1]
    retired = [r for r in cfg.get('retired_regions', []) if r['sheet'] == sheet_spec['sheet'] and 'page_box' in r]
    out = []
    for i, ln in enumerate(lines):
        fl = [f for f in frs if f['line'] == i]
        if not fl:
            continue
        x0 = min(led['margin'] + f['dx'] for f in fl)
        x1 = max(led['margin'] + f['dx'] + f['page_w'] for f in fl)
        box = [int(x0), int(ln['dy']), int(x1 - x0), int(ln['h'])]
        box[3] = patched_height(i, box, sheet_spec.get('patches'))
        box[2] = patched_width(i, box, sheet_spec.get('patches'))
        carried = [dict(name=r['name'], page_box=r['page_box'], hecate=r.get('hecate'),
                        region_check=r.get('region_check')) for r in retired if boxes_meet(r['page_box'], box)]
        pieces = sorted({int(f['piece']) for f in fl})
        if not keeps_line(ln, pieces, carried, held_pieces(cfg, sheet_spec)):
            continue
        note = (f"{sheet_spec['sheet']}: strip page line {i + 1} of {len(lines)} "
                f"({'kibble tray' if ln['tray'] else 'spiral order'}), {len(pieces)} pieces"
                + ''.join(f"; holds part of the old {c['name']} box" for c in carried))
        out.append(dict(name=f"{sheet_spec['prefix']}_line{i + 1:02d}", box=sheet_spec['box'],
                        scroll=sheet_spec.get('scroll') or sheet_spec['box'].split('_')[0], sheet=sheet_spec['sheet'],
                        page_box=box, line=i, lines=len(lines), tray=bool(ln['tray']), pieces=pieces,
                        carried=carried, overlays=sheet_overlays(sheet_spec), note=note, view=sheet_spec.get('view'),
                        z_top_to_bottom=sheet_spec.get('z_top_to_bottom'),
                        **({'patches': sheet_spec['patches']} if sheet_spec.get('patches') else {}),
                        **{k: sheet_spec[k] for k in SHEET_KEYS if sheet_spec.get(k)}))
    return out


VIEW_ROTATIONS = (0, 180)
TURN_BITS = {'none': 0, 'flip_lr': 1, 'flip_ud': 2, 'rot180': 3}   # the axis-keeping turns: a group under XOR
TURN_NAMES = {v: k for k, v in TURN_BITS.items()}


def turn_in_crop(t, turn):
    """A display turn t (none | rot180 | flip_lr | flip_ud, measured on the source frame) as the crop frame of a
    fragment turned by `turn` needs it: T D T^-1 (back to the source, the display turn, forward again), which stays
    axis-keeping."""
    d = FT.LEGACY[t]
    c = FT.compose(FT.compose(FT.inverse(turn), d), turn)
    return next(k for k, v in FT.LEGACY.items() if v == c)
DZ_ROW_STEP = 4                  # row pairs sampled per piece when measuring its row direction in z


def piece_turns(box, cfg, z_top_to_bottom, cache=None, fragments=None):
    """Per vc piece of a box (its tifxyz ledger and grid, <experiment>/boxes/<box>/): the turn that reads it the
    right way round, [{col0, col1, row0, row1, reflected, dz_drow, t}] (user 2026-10-03: "make sure we also have
    the right flip ... such that the epsilon is actually oriented correctly"). A team-handed piece (ledger
    'reflected' 0) is a turn of its reading page, a mirror-handed one (1: the vc mapper reflected it to render and
    put it back on the sheet grid) a reflection, and which one follows from the piece's rows: page up is the
    scroll's top when its rows run toward the scroll's bottom, i.e. (median dz/drow > 0) == the scan's
    z_direction_is_top_to_bottom (scrollprize catalog). Team: rot180 when page up is the bottom, else none; mirror:
    flip_ud when page up is the bottom, else flip_lr. Measured 2026-10-03 (one sign per piece, |median| ~0.9-1.0):
    PHerc0343_c team rot180 / mirror flip_lr (the dragon, piece 9: rot180, as the blind letter test read it),
    PHerc0211 and the PHerc0139 / PHerc1447 controls the same, PHerc0343_r2 team none / mirror flip_ud. None when
    the box has no tifxyz grid."""
    t = sheet_input(cfg, box, 'tifxyz')
    led_p = sheet_input(cfg, box, 'tifxyz_ledger')
    if not (t is not None and led_p is not None and led_p.exists() and (t / 'z.tif').exists()):
        from block_orientation import piece_turns as block_piece_turns
        return block_piece_turns(sheet_input(cfg, box, 'report'),
                                 z_top_to_bottom,cache,fragments)
    key = (str(t), bool(z_top_to_bottom))
    if cache is not None and key in cache:
        return cache[key]
    led = H.read(led_p)
    z = tifffile.imread(t / 'z.tif')
    m = tifffile.imread(t / 'mask.tif') > 0 if (t / 'mask.tif').exists() else np.isfinite(z)
    rows = np.arange(0, z.shape[0] - 1, DZ_ROW_STEP)
    dz = z[rows + 1].astype(np.float32) - z[rows].astype(np.float32)
    ok = m[rows + 1] & m[rows] & np.isfinite(dz)
    out = []
    for q in (dict(zip(led['piece_fields'], v)) for v in led['pieces']):
        v = dz[:, q['col0']:q['col1']][ok[:, q['col0']:q['col1']]]
        med = float(np.median(v)) if v.size else 0.0
        up_is_bottom = (med > 0) != bool(z_top_to_bottom)
        tq = ('flip_ud' if up_is_bottom else 'flip_lr') if q['reflected'] else ('rot180' if up_is_bottom else 'none')
        out.append(dict(col0=q['col0'], col1=q['col1'], row0=q['row0'], row1=q['row1'], reflected=int(q['reflected']),
                        dz_drow=round(med, 4), t=tq))
    if cache is not None:
        cache[key] = out
    return out


def region_view(spec, info=None, cfg=None, cache=None):
    """How the explorer shows a region (display only: packs, labels, logs, runs and maps keep the crop frame):
    {rotate: 0 | 180 (the whole view), note, pieces: [{piece, rect: [x0, y0, x1, y1] crop px, t}] (the parts that
    still need a turn of their own after it: t = flip_lr | flip_ud | rot180 in place)}. A config 'view' is taken as
    it is; else, for a region whose spec names its scan's z_direction_is_top_to_bottom ('z_top_to_bottom', from the
    scrollprize catalog) and whose box has a tifxyz grid, each fragment is cut by each vc piece's sheet box
    (columns [col0 - 1, col1), rows [row0 - 1, row1)) and takes its piece_turns turn; the whole view takes the turn
    most of the team-handed area needs, and each part keeps the rest (turns compose by XOR). None: as built."""
    v = spec.get('view')
    if v:
        if v.get('rotate', 0) not in VIEW_ROTATIONS:
            raise SystemExit(f"{spec['name']}: view rotate {v.get('rotate')!r} is not one of {VIEW_ROTATIONS}")
        return v
    if info is None or cfg is None or spec.get('z_top_to_bottom') is None:
        return None
    cfg = sheet_cfg(cfg, spec)
    if not cfg.get('experiment') and not cfg.get('inputs'):
        return None
    pt = piece_turns(info['box'], cfg, spec['z_top_to_bottom'], cache,info.get('fragments',[]))
    if pt is None:
        return None
    parts = []
    for f in info.get('fragments', []):
        s0, t0, s1, t1 = f['source']
        turn = FT.turn_of(f)
        for q in pt:
            a0, a1 = max(s0, q['col0'] - 1), min(s1, q['col1'])
            b0, b1 = max(t0, q['row0'] - 1), min(t1, q['row1'])
            if a0 < a1 and b0 < b1:
                # the piece's part of the fragment on the crop (a rect through the turn), and its measured turn
                # conjugated into the crop frame (a left-right mirror of a chart turned 90 degrees is up-down there)
                xs, ys = FT.source_to_crop(f, [a0, a1 - 1, a0, a1 - 1], [b0, b0, b1 - 1, b1 - 1])
                rect = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                qq = q if FT.is_identity(turn) else dict(q, t=turn_in_crop(q['t'], turn))
                parts.append((f.get('piece'), rect, qq))
    if not parts:
        return None
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])                                     # noqa: E731
    team = {'none': 0, 'rot180': 0}
    for _, rect, q in parts:
        if not q['reflected']:
            team[q['t']] += area(rect)
    if any(team.values()):
        whole = max(team, key=team.get)
    else:                       # mirror-handed only: leave them upright mirrored (flip_lr), not upside down
        flips = {'flip_lr': 0, 'flip_ud': 0}
        for _, rect, q in parts:
            flips[q['t']] += area(rect)
        whole = 'rot180' if flips['flip_ud'] > flips['flip_lr'] else 'none'
    # A larger accepted patch must not turn the whole line (and reverse its
    # chart order). Keep the published whole-view basis; newly added fragments
    # still receive their own measured residual turn below.
    pinned = spec.get('view_rotate', (info.get('view') or {}).get('rotate'))
    if pinned in VIEW_ROTATIONS:
        whole = 'rot180' if pinned == 180 else 'none'
    rest = [dict(piece=pc, rect=rect, t=TURN_NAMES[TURN_BITS[whole] ^ TURN_BITS[q['t']]]) for pc, rect, q in parts
            if TURN_BITS[whole] != TURN_BITS[q['t']]]
    ttb = 'top-to-bottom' if spec['z_top_to_bottom'] else 'bottom-to-top'
    note = (f"scan z {ttb}; {'turned 180 deg: ' if whole == 'rot180' else ''}team-handed pieces read upright"
            + (f", {len(rest)} part{'s' if len(rest) != 1 else ''} turned on their own" if rest else ''))
    return dict(rotate=180 if whole == 'rot180' else 0, note=note, pieces=rest)


def sheet_overlays(sheet_spec):
    """A whole sheet's overlays: its own 'overlays', plus the entries of each JSON in 'overlays_from' whose 'sheet'
    is this sheet (vesuvius-c-f2's ink_sheets_xyz/models/overlays.json, 2026-09-29: every model run on the vc
    render of one area of interest; a list, or a dict with 'entries'). Read at build time, so a newer file flows
    into the next build or --refresh-maps."""
    out = list(sheet_spec.get('overlays', []))
    for src in sheet_spec.get('overlays_from', []):
        j = H.read(ROOT / src)
        out += [e for e in (j['entries'] if isinstance(j, dict) else j) if e.get('sheet') == sheet_spec['sheet']]
    return out


def region_specs(cfg):
    """Every region the workspace serves, in the explorer's order: the whole sheets' line regions, then the config's
    own regions (the controls), then the close-up previews (closeup_splice.py; never trained on, see ws_regions)."""
    out = []
    for s in cfg.get('sheets', []):
        out += line_regions(s, cfg)
    return out + cfg['regions'] + cfg.get('closeup_previews', [])


def migrate_labels(ws, cfg, specs, stamp=None):
    """Move the strokes painted on each retired box (config 'retired_regions') onto the line regions of its sheet.
    A stroke's points shift by whole pixels (the old box's page origin minus the line's), so it rasterises onto the
    same page pixels; a stroke goes to every line its footprint (F.raster's box) meets, and one that meets none (in
    the gap between lines: off the papyrus) is counted as dropped. Moved strokes go before any the line already has
    (they are older), the line's masks are replayed from its new log (saved == replayed), and the old files move to
    labels/migrated/<old>_<UTC>/ with migration.json, so a second build finds nothing to move. Returns the receipts.
    The explorer must be stopped (it holds the masks in memory)."""
    lab = ws / 'labels'
    stamp = stamp or f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}"
    receipts = []
    for old in cfg.get('retired_regions', []):
        log_p = lab / f"{old['name']}_edits.jsonl"
        files = [lab / f"{old['name']}_{c}.png" for c in CLASSES] + [log_p]
        if not log_p.exists():
            if any(p.exists() for p in files):
                log(f"{old['name']}: label masks without a stroke log: not migrated (left in {lab})")
            continue
        targets = [s for s in specs if s.get('sheet') == old['sheet'] and s.get('line') is not None]
        if not targets:
            log(f"{old['name']}: no line region of {old['sheet']} in this workspace: labels left where they are")
            continue
        ox, oy, ow, oh = old['page_box']
        edits = [json.loads(s) for s in log_p.read_text(encoding='utf-8').splitlines() if s]
        moved = {s['name']: [] for s in targets}
        dropped = []
        for i, e in enumerate(edits):
            pts = np.asarray(e['pts'], np.float64).reshape(-1, 2)
            rad = max(1, int(round(e['radius'])))
            fx0, fy0 = np.floor(pts.min(0)) - rad - 1 + (ox, oy)            # F.raster's footprint, on the page
            fx1, fy1 = np.ceil(pts.max(0)) + rad + 2 + (ox, oy)
            hit = False
            for s in targets:
                bx, by, bw, bh = s['page_box']
                if not (fx0 < bx + bw and bx < fx1 and fy0 < by + bh and by < fy1):
                    continue
                dx, dy = ox - bx, oy - by
                tn = {}
                if e.get('turns'):                                          # its screen boxes move with it
                    tn['turns'] = [[x0 + dx, y0 + dy, x1 + dx, y1 + dy, t] for x0, y0, x1, y1, t in e['turns']]
                moved[s['name']].append(dict(e, **tn, pts=[[round(x + dx, 4), round(y + dy, 4)] for x, y in pts.tolist()],
                                             view=dict(e.get('view', {}), region=s['name'],
                                                       migrated_from=old['name'], migrated_shift=[dx, dy])))
                hit = True
            if not hit:
                dropped.append(i)
        old_masks = {c: (np.asarray(Image.open(lab / f"{old['name']}_{c}.png")) > 0
                         if (lab / f"{old['name']}_{c}.png").exists() else np.zeros((oh, ow), bool)) for c in CLASSES}
        rec = dict(old=old['name'], old_page_box=old['page_box'], strokes=len(edits), dropped_strokes=dropped,
                   created_utc=H.now(), lines={})
        for s in targets:
            name, (bx, by, bw, bh) = s['name'], s['page_box']
            if not moved[name]:
                continue
            p = lab / f'{name}_edits.jsonl'
            have = [json.loads(t) for t in p.read_text(encoding='utf-8').splitlines() if t] if p.exists() else []
            tmp = p.with_name(p.name + '.part')
            tmp.write_text(''.join(json.dumps(e) + '\n' for e in moved[name] + have), encoding='utf-8')
            tmp.replace(p)
            cls, _, _, _ = replay(lab, name, (bh, bw))
            # agreement with the old masks where the old box and the line overlap; 'spill' = moved strokes painting
            # past the old box's edge (it clipped them)
            x0, y0, x1, y1 = max(ox, bx), max(oy, by), min(ox + ow, bx + bw), min(oy + oh, by + bh)
            per = {}
            for c, cid in CLASSES.items():
                m = cls == cid
                q = lab / f'{name}_{c}.part.png'
                Image.fromarray((m * 255).astype(np.uint8)).save(q)
                q.replace(lab / f'{name}_{c}.png')
                inside = np.zeros_like(m)
                agree = differ = 0
                if x0 < x1 and y0 < y1:
                    inside[y0 - by:y1 - by, x0 - bx:x1 - bx] = True
                    a = m[y0 - by:y1 - by, x0 - bx:x1 - bx]
                    b = old_masks[c][y0 - oy:y1 - oy, x0 - ox:x1 - ox]
                    agree, differ = int((a & b).sum()), int((a ^ b).sum())
                per[c] = dict(px=int(m.sum()), same_as_old=agree, differ_from_old=differ, spill=int((m & ~inside).sum()))
            rec['lines'][name] = dict(strokes=len(moved[name]), shift=[ox - bx, oy - by], had_strokes=len(have), **per)
            log(f"labels {old['name']} -> {name}: {len(moved[name])} strokes, shift {[ox - bx, oy - by]}; " +
                ', '.join(f"{c} {v['px']} px ({v['differ_from_old']} differ, {v['spill']} spill)" for c, v in per.items()))
        # every old labelled pixel must have landed on some line (or be off every line: between lines)
        for c in CLASSES:
            landed = np.zeros((oh, ow), bool)
            for s in targets:
                bx, by, bw, bh = s['page_box']
                pm = lab / f"{s['name']}_{c}.png"
                x0, y0, x1, y1 = max(ox, bx), max(oy, by), min(ox + ow, bx + bw), min(oy + oh, by + bh)
                if pm.exists() and x0 < x1 and y0 < y1:
                    landed[y0 - oy:y1 - oy, x0 - ox:x1 - ox] |= (np.asarray(Image.open(pm)) > 0)[y0 - by:y1 - by,
                                                                                                 x0 - bx:x1 - bx]
            rec.setdefault('old_px_not_on_any_line', {})[c] = int((old_masks[c] & ~landed).sum())
        dest = lab / 'migrated' / f"{old['name']}_{stamp}"
        dest.mkdir(parents=True, exist_ok=True)
        for p in files:
            if p.exists():
                p.replace(dest / p.name)
        H.write(dest / 'migration.json', rec)
        log(f"labels {old['name']}: {len(edits)} strokes moved onto {sum(1 for v in moved.values() if v)} lines "
            f"({len(dropped)} off every line); old px on no line {rec['old_px_not_on_any_line']}; archived in {dest}")
        receipts.append(rec)
    return receipts


def adopt_labels(ws_from, ws_to, stamp=None):
    """Carry the labels of another workspace built on the same sheet grids and strip ledgers (the same sheets
    rendered another way: villa's vc_render_tifxyz, 2026-09-29) into this one. A region's stroke log is copied when
    the region exists in both with the same size and fragments -- every crop pixel is then the same source pixel --
    and its masks are replayed from the log (saved == replayed; the difference from the other workspace's saved
    masks is recorded, as a server stopped within 3 s of a stroke has not saved it yet). A region already labelled
    here is left alone. Writes labels/adopted_<UTC>.json; the explorer serving ws_to must be stopped."""
    stamp = stamp or f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}"
    theirs = {r['name']: r for r in ws_regions(ws_from)}
    lab_from, lab_to = ws_from / 'labels', ws_to / 'labels'
    lab_to.mkdir(parents=True, exist_ok=True)
    rec = dict(source=str(ws_from), created_utc=H.now(), regions={}, skipped={})
    for r in ws_regions(ws_to):
        name = r['name']
        p = lab_from / f'{name}_edits.jsonl'
        if not p.exists():
            continue
        t = theirs.get(name)
        if t is None or (t['width'], t['height']) != (r['width'], r['height']) or \
                [(f['crop'], f['source']) for f in t['fragments']] != [(f['crop'], f['source']) for f in r['fragments']]:
            rec['skipped'][name] = 'not the same crop grid in both workspaces'
            continue
        if (lab_to / f'{name}_edits.jsonl').exists():
            rec['skipped'][name] = 'already labelled here'
            continue
        shutil.copy2(p, lab_to / p.name)
        cls, _, _, edits = replay(lab_to, name, (r['height'], r['width']))
        per = {}
        for c, cid in CLASSES.items():
            m = cls == cid
            q = lab_to / f'{name}_{c}.part.png'
            Image.fromarray((m * 255).astype(np.uint8)).save(q)
            q.replace(lab_to / f'{name}_{c}.png')
            saved = lab_from / f'{name}_{c}.png'
            sm = np.asarray(Image.open(saved)) > 0 if saved.exists() else np.zeros_like(m)
            per[c] = dict(px=int(m.sum()), differ_from_their_saved=int((m ^ sm).sum()))
        badrec = {}
        bp = lab_from / f'{name}_bad_edits.jsonl'            # its bad pixels come with it (same crop grid)
        if bp.exists() and not (lab_to / bp.name).exists():
            shutil.copy2(bp, lab_to / bp.name)
            bm = replay_bad(lab_to, name, (r['height'], r['width']))
            q = lab_to / f'{name}_bad.part.png'
            Image.fromarray((bm * 255).astype(np.uint8)).save(q)
            q.replace(lab_to / f'{name}_bad.png')
            badrec = dict(bad_px=int(bm.sum()))
            log(f"labels {name}: its bad pixels adopted too ({int(bm.sum()):,} px)")
        rec['regions'][name] = dict(strokes=len(edits), **per, **badrec)
        log(f"labels {name}: {len(edits)} strokes adopted from {ws_from.name}; "
            + ', '.join(f"{c} {v['px']} px ({v['differ_from_their_saved']} differ from their saved mask)"
                        for c, v in per.items()))
    for name, why in rec['skipped'].items():
        log(f'labels {name}: NOT adopted: {why}')
    H.write(lab_to / f'adopted_{stamp}.json', rec)
    return rec


def write_maps(spec, cfg, d, frs, w, h, valid):
    """maps/<name>_<id>.tif and maps/catalog.json of a region pack from every source: the published and comparison
    maps, Hecate, the config's overlays, and a reverse control built here earlier. Returns (catalog, checks, the
    published best-quality crop)."""
    cfg = sheet_cfg(cfg, spec)
    name, sheet = spec['name'], spec['sheet']
    outs = ROOT / cfg['ink_outs']
    catalog, checks, bq = [], {}, None
    held = []

    def V():
        """valid, or what the function the native path passes reads (2026-10-28: only when a map needs it)."""
        if not held:
            held.append(valid() if callable(valid) else valid)
        return held[0]
    for mid, group, label, src, scale in region_maps_catalog(spec, cfg):
        a = to_crop(raster(src), frs, w, h)
        if mid == 'rv2_bq':
            strip_tif = outs / f'{sheet}_{pub_label(cfg)}_bestquality_ink_strip.tif'
            # 2026-10-08 (user: the annotator and the whole-sheet TIFF "can be performed independently (and should
            # be)"): a line built before the ink run has written its strip page skips this comparison
            if spec.get('patches'):
                checks['strip_page'] = 'not compared: close-ups are packed into this strip (closeup_splice.py)'
            elif 'page_box' in spec and strip_tif.is_file():
                # the crop must be the user's own view: the same pixels as the best-quality strip page in the box
                x, y = spec['page_box'][:2]
                page = raster(outs / f'{sheet}_{pub_label(cfg)}_bestquality_ink_strip.tif')[y:y + h, x:x + w]
                both = (page > 0) & (a > 0)
                checks['strip_page_px_compared'] = int(both.sum())
                checks['strip_page_px_differ'] = int((page[both] != a[both]).sum())
                checks['strip_page_px_outside_fragments'] = int(((page > 0) & (pixel_maps(frs, w, h)[0] < 0)).sum())
            bq = a
        a[~V()] = 0
        tifffile.imwrite(d / 'maps' / f'{name}_{mid}.tif', a, compression='zlib')
        catalog.append(dict(id=mid, file=f'{name}_{mid}.tif', group=group, label=label, source=str(src),
                            scale=scale))
    for mid, group, label, a, src in hecate_maps(spec, frs, w, h):
        a = a.copy()
        a[~V()] = 0
        if not a.any():
            continue                                    # a carried Hecate map with nothing on this region's surface
        tifffile.imwrite(d / 'maps' / f'{name}_{mid}.tif', a, compression='zlib')
        catalog.append(dict(id=mid, file=f'{name}_{mid}.tif', group=group, label=label, source=src, scale='prob'))
    for mid, group, label, a, src, scale in extra_overlays(spec, frs, w, h):
        a = a.copy()
        a[~V()] = 0
        if spec.get('line') is not None and not a.any():
            continue                                    # a sheet overlay (e.g. one box's models) off this line
        tifffile.imwrite(d / 'maps' / f'{name}_{mid}.tif', a, compression='zlib')
        catalog.append(dict(id=mid, file=f'{name}_{mid}.tif', group=group, label=label, source=src, scale=scale))
    if (d / 'maps' / f'{name}_{REVERSE_ID}.tif').is_file() and not any(c['id'] == 'rv2_reverse' for c in catalog):
        catalog.append(reverse_entry(name))
    cat_p = d / 'maps' / 'catalog.json'
    catalog += carried_rows(H.read(cat_p) if cat_p.exists() else [], d / 'maps', {c['id'] for c in catalog})
    H.write(cat_p, catalog)
    return catalog, checks, bq


def carried_rows(old, maps_dir, have=()):
    """The rows of a pack's old catalogue that a rebuild keeps when their file still exists: another base's reversed
    control (built by base_maps) and maps DERIVED from the pack's own maps by another tool (row 'derived': true,
    e.g. scripts/ink/fpclean.py's cleaned maps, 2026-10-06), unless the rebuild made a row with that id."""
    out = []
    for c in old:
        if not (maps_dir / c['file']).is_file():
            continue
        if c['id'].startswith('base_reverse_') or (c.get('derived') and c['id'] not in have):
            out.append(c)
    return out


def reverse_entry(name, sha=LEGACY_BASE_SHA256, label='reader-v2'):
    rid = base_reverse_ids(sha)[0]
    e = dict(id=rid, file=f'{name}_{rid}.tif', group='region check',
             label=f'{label}, layer order reversed (built here: best quality + flips)',
             source='readerv2_annotate.py base_maps', scale='ink9um')
    return e if sha == LEGACY_BASE_SHA256 else dict(e, checkpoint_sha256=sha)


def write_ct_view(cfg, d, sheet, frs, w, h, valid, stack, ct=None):
    """The region's reference ('sheet') view, sheet_ct.tif: the set's own CT page <ink_outs>/ct/<sheet>_ct.tif
    (ct_view 'page'; 'bake', the default, is the same rule under its old name: our sets' pages are obj_bake_raw
    bakes, the vc set's are vc_render_tifxyz max composites with the bake's display window), or the max over +-4
    layers about depth 0 of the region's own volume, as the bake takes it along the normal (ct_view 'stack': for a
    render set without a CT page of its own, which must not borrow our renderer's bake -- villa's vc_render_tifxyz,
    2026-09-29: "get *only* vc renders into the annotator"). Returns the ct_view used."""
    ct_view = cfg.get('ct_view', 'bake')
    if ct_view not in ('page', 'bake', 'stack'):
        raise SystemExit(f'unknown ct_view {ct_view!r} (page, bake or stack)')
    if ct_view == 'stack':
        if ct is None:                                  # else the max over the 9 centre layers came in (window mode)
            c = stack.shape[0] // 2
            ct = np.asarray(stack[c - 4:c + 5]).max(0)
        np.multiply(ct, valid, out=ct)                  # zero off the surface, in place (no h x w temporary)
    else:
        ct = to_crop(raster(ROOT / cfg['ink_outs'] / 'ct' / f'{sheet}_ct.tif'), frs, w, h)
    tmp = d / 'sheet_ct.tif.partial'                    # not a *.tif while it is being written
    tifffile.imwrite(tmp, ct, compression='zlib')
    tmp.replace(d / 'sheet_ct.tif')
    return ct_view


# 2026-10-28 (the C port of the generation pipeline, vesuvius-c-3b): a pack's pixel work -- the sheet volume's one
# ordered pass, the valid mask, stack.npy, valid.png, valid.tif, sheet_ct.tif -- by sheet_layers --annotator-pack
# (src/common/annotator_pack.c) once the annotator_pack role has an engine of record; the same pixels (the deflate
# streams are not byte-compared), so blit_line / blit_stack and every reader see the same packs
NATIVE_PACK_ROLE = 'annotator_pack'


def native_pack_tool():
    """The native pack builder (the annotator_pack role's record), or None: build_region's pixel work stays here."""
    import engine_audit as EA
    try:
        return Path(EA.resolve(NATIVE_PACK_ROLE)['path'])
    except (KeyError, RuntimeError):
        return None


def native_raster(path):
    """raster(path)'s sources as the native job's RASTER -- {tiff} or a block mask's {blocks}, with a close-up
    sidecar's windows as 'appended' -- or None when the native builder cannot read them (not a 2-D uint8 page)."""
    path = Path(path)
    blocks = Path(f'{path}.blocks.json')
    if blocks.is_file():
        doc = H.read(blocks)
        if doc.get('schema') != 'sheet-block-mask-v1':
            return None
        spec = dict(blocks=dict(shape=[int(n) for n in doc['shape']],
                                blocks=[[int(b['col0']), int(b['shape'][0]), int(b['shape'][1]),
                                         str(blocks.parent / b['path'])] for b in doc['blocks']]))
    else:
        try:
            with tifffile.TiffFile(str(path)) as tf:
                s = tf.series[0]
                if s.dtype != np.uint8 or len(s.shape) != 2:
                    return None
        except Exception:                               # noqa: BLE001 -- unreadable here: the Python path reports it
            return None
        spec = dict(tiff=str(path))
    side = Path(f'{path}.closeups.json')
    if side.is_file():
        spec['appended'] = [[int(b['col0']), str(ROOT / b['path'])] for b in H.read(side)['blocks']]
    return spec


def check_volume(name, zpath, report_path):
    """The opened sheet volume, when it is the 21-layer, 1-voxel, depth-0-centred reader-v2 volume (else raises)."""
    rep = H.read(report_path)
    vol = zarr.open(str(zpath), mode='r')
    if vol.shape[0] != 21 or abs(rep['offset_vox']) > 1e-6 or abs(rep['step_vox'] - 1.0) > 1e-6:
        raise RuntimeError(f'{name}: not the 21-layer, 1-voxel, depth-0-centred reader-v2 volume')
    return vol


def native_pack_region(spec, cfg, ws):
    """build_region's pixel inputs as an annotator-pack-job-v1 region, or None for the Python path: a sheet volume
    the one pass reads (one_pass_ready; none needed for a window line with a page CT view), rasters the native
    builder reads, at least one fragment.  Raises what build_region would raise first (the volume check)."""
    c = sheet_cfg(cfg, spec)
    name = spec['name']
    d = ws / 'regions' / name
    _, w, h, frs = region_fragments(spec, c)
    zpath = sheet_input(c, spec, 'volume')
    check_volume(name, zpath, sheet_input(c, spec, 'report'))
    window = c.get('line_stacks') == LS.WINDOW
    ct_view = c.get('ct_view', 'bake')
    if not frs or ct_view not in ('page', 'bake', 'stack'):
        return None
    if one_pass_ready(zpath) is None and (not window or ct_view == 'stack'):
        return None
    mask = native_raster(sheet_input(c, spec, 'mask'))
    page = None if ct_view == 'stack' else native_raster(ROOT / c['ink_outs'] / 'ct' / f"{spec['sheet']}_ct.tif")
    if mask is None or (ct_view != 'stack' and page is None):
        return None
    for sub in ('maps', 'ft_maps'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return dict(name=name, dir=str(d), w=int(w), h=int(h), volume=str(zpath), mode='window' if window else 'stack',
                ct_view=ct_view, ct_page=page, mask=mask, disjoint=crops_disjoint(frs),
                fragments=[[*(int(v) for v in f['crop']), *(int(v) for v in f['source']), *FT.turn_of(f)]
                           for f in frs])


def native_pack(tool, regions, ws):
    """{name: result} of `tool --annotator-pack` on these native_pack_region jobs (one ordered pass over each sheet
    volume they read; their pixel files written)."""
    fd, job = tempfile.mkstemp(prefix='.native_pack_', suffix='.json', dir=str(ws))
    os.close(fd)
    try:
        Path(job).write_text(json.dumps(dict(schema='annotator-pack-job-v1', pass_threads=STACK_PASS_THREADS,
                                             regions=regions)), encoding='utf-8')
        r = subprocess.run([str(tool), '--annotator-pack', job], capture_output=True, text=True)
    finally:
        Path(job).unlink(missing_ok=True)
    if r.returncode:
        raise RuntimeError(f'native pack builder {tool} exit {r.returncode}: {r.stderr[-4000:]}')
    out = json.loads(r.stdout)
    p = out['pass']
    if p['chunks']:
        log(f"{len(regions)} line(s) natively: one ordered pass over the sheet volume, {p['chunks']:,} chunk files, "
            f"{p['bytes'] / 2 ** 30:.1f} GB ({p['seconds']:.0f}s); {out['seconds']:.0f}s in all")
    return {x['name']: x for x in out['regions']}


def build_region(spec, cfg, ws, stack=None, native=None):
    """One region pack. stack: the region's stack when build read it with its sheet's other lines (stacks_one_pass);
    else read here, fragment by fragment.  native: the native builder's result for this region (build ran it for the
    batch: its pixel files are written), False for the Python pixel work, or None: native when the annotator_pack
    role has an engine of record and native_pack_region takes the region (build_checked_preview's packs too)."""
    if native is None and stack is None:
        tool = native_pack_tool()
        job = native_pack_region(spec, cfg, ws) if tool is not None else None
        native = native_pack(tool, [job], ws)[spec['name']] if job is not None else False
    cfg = sheet_cfg(cfg, spec)
    name, box, sheet, tag = spec['name'], spec['box'], spec['sheet'], spec['box'].lower()
    d = ws / 'regions' / name
    for sub in ('maps', 'ft_maps'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    ledger, w, h, frs = region_fragments(spec, cfg)
    zpath = sheet_input(cfg, spec, 'volume')
    report_path = sheet_input(cfg, spec, 'report')
    vol = check_volume(name, zpath, report_path)
    t0 = time.time()
    window = cfg.get('line_stacks') == LS.WINDOW
    if native:
        surface = int(native['surface_px'])
        validity = dict(path='valid.tif', source_png_sha256=native['valid_png_sha256'])
        ct_view = native['ct_view']

        def valid():
            return tifffile.imread(d / 'valid.tif') > 0     # for the maps only: none on an annotator-first line
        log(f'{name}: {len(frs)} fragments, stack {(int(vol.shape[0]), h, w)}, {surface:,} surface px (native '
            f'{sum(native["seconds"].values()):.0f}s)')
        return build_region_info(spec, cfg, ws, d, ledger, w, h, frs, vol, zpath, report_path, window, ct_view,
                                 validity, surface, valid)
    valid = to_crop(raster(sheet_input(cfg, spec, 'mask')), frs, w, h) > 0
    c = int(vol.shape[0]) // 2
    ct = None
    if window:
        # 2026-10-25: a window-mode line never holds its 21-layer stack (the PHerc0358 32^3's lines are 189-267 GB
        # each): the one-pass reader hands over its CT view (the max over the 9 centre layers, h x w; the `stack`
        # argument then), or it is read here fragment by fragment. The sheet volume is the stack: nothing written.
        ct, stack = stack, None
        if ct is not None and ct.shape != (h, w):
            raise RuntimeError(f'{name}: the one-pass CT view is {ct.shape}, the region {(h, w)}')
        if ct is None:
            ct = np.zeros((h, w), np.uint8)
            for f in frs:
                c0, r0, c1, r1 = f['crop']
                s0, t0_, s1, t1 = f['source']
                ct[r0:r1, c0:c1] = FT.apply(read_rect(zpath, vol, t0_, t1, s0, s1)[max(0, c - 4):c + 5].max(0),
                                            FT.turn_of(f))
        for old in (d / 'stack.npy', d / 'stack.part.npy'):
            old.unlink(missing_ok=True)                 # a rebuilt pack keeps no stale copy (region.json decides)
    else:
        if stack is not None:
            if stack.shape != (vol.shape[0], h, w):
                raise RuntimeError(f'{name}: the one-pass stack is {stack.shape}, the region {(vol.shape[0], h, w)}')
        else:
            stack = np.zeros((vol.shape[0], h, w), np.uint8)
            for f in frs:
                c0, r0, c1, r1 = f['crop']
                s0, t0_, s1, t1 = f['source']
                stack[:, r0:r1, c0:c1] = FT.apply(read_rect(zpath, vol, t0_, t1, s0, s1), FT.turn_of(f))
        save_npy(d / 'stack.part.npy', stack)          # 2026-10-21: unbuffered sequential writes (save_npy)
        (d / 'stack.part.npy').replace(d / 'stack.npy')
    # np.multiply with the dtype, not `valid * 255`: numpy promotes a bool array to int64, eight times the page
    Image.fromarray(np.multiply(valid, 255, dtype=np.uint8)).save(d / 'valid.png')
    from ink_mask_view import write_validity
    validity = write_validity(d / 'valid.tif', d / 'valid.png', valid)
    validity['path'] = 'valid.tif'  # relative to this region; the reference is portable with its pack
    ct_view = write_ct_view(cfg, d, sheet, frs, w, h, valid, stack, ct)
    del ct
    surface = int(valid.sum())
    log(f'{name}: {len(frs)} fragments, stack {(int(vol.shape[0]), h, w)}, {surface:,} surface px '
        f'({time.time() - t0:.0f}s)')
    return build_region_info(spec, cfg, ws, d, ledger, w, h, frs, vol, zpath, report_path, window, ct_view, validity,
                             surface, valid)


def build_region_info(spec, cfg, ws, d, ledger, w, h, frs, vol, zpath, report_path, window, ct_view, validity,
                      surface, valid):
    """The rest of build_region once the pixel files are written (either path): the maps, region.json.  valid: the
    crop's valid mask, or a function reading it (the native path: only maps need it)."""
    name, box, sheet = spec['name'], spec['box'], spec['sheet']
    catalog, checks, bq = write_maps(spec, cfg, d, frs, w, h, valid)
    info = dict(name=name, box=box, scroll=scroll_of(spec), sheet=sheet, page_box=spec.get('page_box'),
                source_box=spec.get('source_box'), note=spec.get('note', ''), width=w, height=h,
                depth=int(vol.shape[0]), centre=int(vol.shape[0]) // 2, zarr=str(zpath),
                layers_report=str(report_path), validity=validity,
                ledger=str(ledger) if ledger else None, fragments=frs, surface_px=surface, checks=checks,
                line=spec.get('line'), carried=[c['name'] for c in spec.get('carried', [])], ct_view=ct_view,
                published_model=cfg.get('published_model', 'reader-v2'), built_utc=H.now(),
                **({'closeups': [p['id'] for p in spec['patches']]} if spec.get('patches') else {}),
                **({'preview': spec['preview']} if spec.get('preview') else {}),
                **({'stack': LS.WINDOW} if window else {}))
    previous = H.read(ws / 'workspace.json') if (ws / 'workspace.json').exists() else {}
    source_name = (spec.get('preview') or {}).get('line', name)
    served = next((r for r in previous.get('regions', []) if r['name'] == source_name), {})
    if served.get('view'):
        info['view'] = dict(rotate=served['view'].get('rotate', 0))
    view = region_view(spec, info, cfg)
    if view:
        info['view'] = view
    H.write(d / 'region.json', info)
    return info, bq, valid


def refresh_region(spec, cfg, ws):
    """--refresh-maps: the map catalogue and the reference view of a built region from their sources again (no new
    stack, base map or labels): for maps and CT pages that land after the build (v8-in, region checks, a render
    set's own CT page)."""
    cfg = sheet_cfg(cfg, spec)
    d = ws / 'regions' / spec['name']
    info = H.read(d / 'region.json')
    valid = np.asarray(Image.open(d / 'valid.png')) > 0
    info['ct_view'] = write_ct_view(cfg, d, spec['sheet'], info['fragments'], info['width'], info['height'], valid,
                                    LS.open_line(d, info))          # a stack.npy, or a windowed pack's sheet volume
    _, checks, bq = write_maps(spec, cfg, d, info['fragments'], info['width'], info['height'], valid)
    info['checks'].update(checks)
    info['note'] = spec.get('note', info.get('note', ''))
    info['refreshed_utc'] = H.now()
    H.write(d / 'region.json', info)
    log(f"{spec['name']}: maps refreshed ({len(H.read(d / 'maps' / 'catalog.json'))} entries)")
    return info, bq, valid


def sharpmap(ws, ckpt, scroll, mid, label, only=None, reverse=True):
    """Maps of another checkpoint (a per-scroll stroke-resolution fine-tune, sfgap_finetune.py recipe S/T) for
    the workspace regions of ONE scroll, as overlays for the eyes: maps/<name>_<mid>.tif (+ the layer-reversed
    control <mid>_reverse) with scale 'prob' (no label smoothing in those recipes) in the region's catalogue.
    The per-scroll rule: a model made from one scroll's labels only ever maps that scroll's regions."""
    ckpt = Path(ckpt) if Path(ckpt).is_absolute() else ROOT / ckpt
    dev = gpu()
    model, _, info = F.load_model(ckpt, dev)
    model.eval()
    log(f'sharpmap: {ckpt.name} loads ({info}); scroll {scroll}, id {mid}')
    done = []
    for r in ws_regions(ws):
        if r.get('scroll') != scroll or (only and r['name'] not in only):
            continue
        d = TE.local_path(r['dir'], base=ws)
        reg = H.read(d / 'region.json')
        valid = np.asarray(Image.open(d / 'valid.png')) > 0
        vol = open_volume(reg)
        rect = [0, 0, reg['width'], reg['height']]
        t0 = time.time()
        prob = predict_crop(model, vol, reg['fragments'], rect, dev)
        prob[~valid] = 0
        write_map(d / 'maps' / f"{r['name']}_{mid}.tif", prob, valid)
        cat_p = d / 'maps' / 'catalog.json'
        cat = [c for c in (H.read(cat_p) if cat_p.exists() else []) if c['id'] not in (mid, f'{mid}_reverse')]
        group = 'stroke-resolution fine-tunes (per scroll; for the eyes)'
        cat.append(dict(id=mid, file=f"{r['name']}_{mid}.tif", group=group, label=label, source=str(ckpt),
                        scale='prob', checkpoint_sha256=H.sha256(ckpt)))
        shares = dict(forward_share_ge_05=float((prob[valid] >= 0.5).mean()) if valid.any() else 0.0)
        if reverse:
            rev = predict_crop(model, vol, reg['fragments'], rect, dev, reverse=True)
            rev[~valid] = 0
            write_map(d / 'maps' / f"{r['name']}_{mid}_reverse.tif", rev, valid)
            cat.append(dict(id=f'{mid}_reverse', file=f"{r['name']}_{mid}_reverse.tif", group=group,
                            label=label + ', layer order reversed (control)', source=str(ckpt), scale='prob',
                            checkpoint_sha256=H.sha256(ckpt)))
            shares['reverse_share_ge_05'] = float((rev[valid] >= 0.5).mean()) if valid.any() else 0.0
        H.write(cat_p, cat)
        reg.setdefault('checks', {})[f'{mid}_shares'] = shares
        H.write(d / 'region.json', reg)
        log(f"{r['name']}: {mid} {time.time() - t0:.0f}s; p >= .5 on {100 * shares['forward_share_ge_05']:.1f}% forward"
            + (f" vs {100 * shares['reverse_share_ge_05']:.1f}% reversed" if reverse else ''))
        done.append(r['name'])
    if not done:
        raise SystemExit(f'no built region of scroll {scroll!r} in {ws}')
    return 0


def workspace_regions(specs, infos):
    order = [r['name'] for r in specs]
    infos = sorted(infos, key=lambda i: order.index(i['name']) if i['name'] in order else len(order))
    return [dict(name=i['name'], dir=f"regions/{i['name']}", width=i['width'], height=i['height'], depth=i['depth'],
                 centre=i['centre'], box=i['box'], scroll=i['scroll'], sheet=i['sheet'], page_box=i.get('page_box'),
                 source_box=i.get('source_box'), note=i.get('note', ''), line=i.get('line'),
                 **({'view': i['view']} if i.get('view') else {}),
                 **({'preview': i['preview']} if i.get('preview') else {}),
                 **({'pipeline_preview': i['pipeline_preview']} if i.get('pipeline_preview') else {})) for i in infos]


def pack_built(d):
    """A region pack --refresh-maps can refresh (2026-10-21: its stack a stack.npy or a window, line_stack.has_stack):
    build_region writes region.json last (after stack.npy, valid.png and
    sheet_ct.tif), so a pack a stopped build left without it is built again, not refreshed (2026-10-13: lead_intake's
    CT-first intake refreshes the packs of its own `build --no-maps`)."""
    return LS.has_stack(d) and (d / 'region.json').exists()


def build(ws, only=None, refresh_maps=False, maps=True, migrate=True):
    """Build the workspace: every region (region_specs: the whole sheets' lines, then the config's regions), or
    --only these, the others kept as they are; --refresh-maps rewrites built regions' map catalogues from their
    sources instead of rebuilding them. The workspace is listed (and servable) before the base maps and reverse
    controls, which come last (maps=False: leave them to a later `build --only ...` or `basemaps`). Labels of
    retired boxes move onto their sheet's lines (migrate_labels) once those lines are built."""
    cfg = config()
    if maps:
        check_bases(cfg)  # CT packing has no checkpoint dependency
    ws.mkdir(parents=True, exist_ok=True)
    (ws / 'labels').mkdir(exist_ok=True)
    (ws / 'finetune').mkdir(exist_ok=True)
    specs = region_specs(cfg)
    names = [s['name'] for s in specs]
    unknown = sorted(set(only or []) - set(names))
    if unknown:
        raise SystemExit(f'--only names no region: {unknown}')
    if len(set(names)) != len(names):
        raise SystemExit('two regions share a name')
    todo, kept = [], []
    for spec in specs:
        d = ws / 'regions' / spec['name']
        chosen = not only or spec['name'] in only
        if chosen and (not refresh_maps or not pack_built(d)):
            todo.append((build_region, spec))
        elif chosen:
            todo.append((refresh_region, spec))
        elif (d / 'region.json').exists():
            kept.append(H.read(d / 'region.json'))
        else:
            log(f"{spec['name']}: not built (not in --only)")
    # 2026-10-08 (user: "it should be *instant* to get stuff into the annotator"): BUILD_THREADS regions at once (a
    # 21^3 sheet's 12 lines took 41 min one by one); results in the specs' order
    # 2026-10-21: the stacks of each batch of lines come from one ordered pass over their sheet volume (stacks_one_pass)
    # 2026-10-28: with an annotator_pack engine of record, each batch's lines that native_pack_region takes are built by
    # it in one call (its own ordered pass over the sheet volume); the rest as before
    tool = native_pack_tool()
    built = []
    for part in stack_batches(todo, cfg):
        natives = {}
        if tool is not None:
            jobs = [native_pack_region(spec, cfg, ws) for fn, spec in part if fn is build_region]
            jobs = [j for j in jobs if j is not None]
            if jobs:
                natives = native_pack(tool, jobs, ws)
        stacks = one_pass_stacks([t for t in part if t[1]['name'] not in natives], cfg)

        def one(t):
            fn, spec = t
            if fn is not build_region:
                return fn(spec, cfg, ws)
            if spec['name'] in natives:
                return build_region(spec, cfg, ws, native=natives[spec['name']])
            return build_region(spec, cfg, ws, stacks.pop(spec['name'], None), native=False)
        with ThreadPoolExecutor(lines_at_once(part, cfg)) as ex:
            built += list(ex.map(one, part))
    infos = [i for i, _, _ in built] + kept
    write_workspace(ws, cfg, specs, infos, updated_names=only or None)
    if migrate:
        migrate_labels(ws, cfg, [s for s in specs if (ws / 'regions' / s['name'] / 'region.json').exists()])
    _RASTERS.clear()
    if maps:
        base_maps(ws, [i for i, _, _ in built], {i['name']: (bq, v) for i, bq, v in built})
    write_bat(ws)


# 2026-11-20 (the user: "close-ups should not fail waiting on the lock and call it something else!"): every close-up
# accept / discard rebuilds the workspace through write_workspace (`workspace --only`).  With 19 discards in a row, one
# waited longer than the lock's 30 s default and its discard failed (cu20261120T071914Z_931f09, LockBusy at 11:04 EST).
# A writer waits for its turn without a limit and says that it is waiting.
WORKSPACE_LOCK_WAIT_S = None


@contextlib.contextmanager
def workspace_writer_lock(ws, every_s=30.0):
    """The workspace writer lock (explorations/workspace.lock), waiting for its turn (WORKSPACE_LOCK_WAIT_S): an
    '[orch] status' line when a wait starts and every every_s seconds of it, and one when the turn comes."""
    from workspace_lock import locked
    t0, said = time.monotonic(), [None]

    def waiting(path):
        now = time.monotonic()
        if said[0] is None or now - said[0] >= every_s:
            said[0] = now
            print(f'[orch] status Waiting for its turn at {Path(path).name} ({int(now - t0)} s)', flush=True)
    with locked(ws / 'explorations/workspace.lock', timeout=WORKSPACE_LOCK_WAIT_S, on_wait=waiting):
        if said[0] is not None:
            print(f'[orch] status Got its turn at workspace.lock after {int(time.monotonic() - t0)} s', flush=True)
        yield


def write_workspace(ws, cfg, specs, infos, updated_names=None):
    """workspace.json: the explorer's regions, each with its part of its scroll's verification area ('verify':
    name + crop rects, drawn as an outline; absent when the scroll has none) and the areas themselves (runs read
    them from here, so a workspace verifies where its explorer says it does)."""
    if updated_names is not None:
        # Only owned entries are merged below. Inspecting every other region's
        # geometry here can block a small publication on unrelated large grids.
        updated = set(updated_names)
        specs = [s for s in specs if s['name'] in updated]
        infos = [i for i in infos if i['name'] in updated]
    areas = cfg.get('verify_areas', [])
    regions = workspace_regions(specs, infos)
    by_name, turns = {i['name']: i for i in infos}, {}
    views = {s['name']: region_view(s, by_name.get(s['name']), cfg, turns) for s in specs}
    for r in regions:
        rects = verify_rects(r, areas)
        if rects is not None:
            r['verify'] = dict(name=area_name(scroll_of(r), areas), rects=rects)
        if views.get(r['name']):
            r['view'] = views[r['name']]
        hold = [a for a in cfg.get('no_train_areas', []) if a['scroll'] == scroll_of(r)]
        if hold:                                  # every region of the scroll names it; rects where it lies
            r['no_train'] = dict(name=' + '.join(a['name'] for a in hold),
                                 rects=[c for _, c, _ in no_train_parts(by_name.get(r['name'], {}), hold)])
    # Exploration packs are independent of the legacy sheet builder and survive its refreshes.
    with workspace_writer_lock(ws):
        previous = H.read(ws / 'workspace.json') if (ws / 'workspace.json').exists() else {}
        # A checked preview may have landed while this build packed an unrelated line.
        # Keep it from the fresh config, but let acceptance/discard retire it normally.
        fresh_cfg = config()
        checked = {p['name'] for p in fresh_cfg.get('closeup_previews', [])}
        def still_served(r):
            kind = r.get('pipeline_preview', {}).get('kind')
            review = kind == 'checked' or (r.get('preview') and not kind)
            return not review or r['name'] in checked
        if updated_names is not None:
            # Another region may finish while this pack is built. Never publish that region's old dimensions,
            # fragments or views from this worker's startup snapshot. Acceptance/discard retire checked previews
            # from the fresh config; histories and unrelated new publications survive this merge.
            updated = set(updated_names)
            replacements = {r['name']: r for r in regions if r['name'] in updated and still_served(r)}
            regions = []
            for old in previous.get('regions', []):
                if old['name'] in replacements:
                    regions.append(replacements.pop(old['name']))
                elif old['name'] not in updated and still_served(old):
                    regions.append(old)
            regions += list(replacements.values())
            cfg = fresh_cfg
            areas = cfg.get('verify_areas', [])
        else:
            regions += [r for r in previous.get('regions', []) if (r.get('exploration') or r.get('pipeline_preview')) and
                        still_served(r) and r['name'] not in {g['name'] for g in regions}]
        H.write(ws / 'workspace.json', dict(
            schema='ink-explorer-workspace-v1', created_utc=H.now(), config=str(CONFIG),
            scroll_groups=cfg.get('scroll_groups', previous.get('scroll_groups', [])),
            title=cfg.get('title', 'Reader-v2 candidate blocks'),
            hint=cfg.get('hint', 'Your two strip-page boxes (PHerc0211 rows, PHerc0343_c dragon tip), exactly as on the '
                                 'strip page. Screening only; no letters are claimed.'),
            surface_note='depth 0 = the review mesh; the stack holds the 21 layers reader-v2 reads (-10..+10 vox)',
            base_model_label=base_display(cfg), checkpoint=str(base_checkpoint()),
            base_sha256=cfg.get('model', {}).get('sha256'), base_by_scroll=bases_by_scroll(cfg),
            # the annotator's retrain button: one OOF + GMM/DivideMix round on every strip of the scroll on screen
            # (scripts/ink/ink_round.py; the user 2026-10-16). `run` (per-site evaluation folds) stays a command here.
            finetune=dict(script='scripts/ink/ink_round.py', args=['round'],
                          recipe=cfg.get('finetune_recipe', 'plain'),
                          **({'robust': cfg['finetune_robust']} if cfg.get('finetune_robust') else {})), verify_areas=areas,
            no_train_areas=cfg.get('no_train_areas', []), regions=regions,
            exploration_publications=previous.get('exploration_publications', [])))


def write_bat(ws):
    """The old browser explorer's launcher (fl10_ink_explorer.py, before annotator.exe) beside the workspace, for
    this checkout (2026-10-13: it named D:\\work\\vesuvius-c on every machine). Windows only."""
    if os.name != 'nt':
        log(f'workspace ready: {ws}')
        return
    bs, nl = chr(92), chr(13) + chr(10)
    bat = ws / 'start_annotator.bat'
    bat.write_text('@echo off' + nl + f'cd /d {ROOT}' + nl + f'set PYTHONPATH={ROOT}{bs}python{bs}src' + nl
                   + f'python{bs}.venv{bs}Scripts{bs}python.exe scripts{bs}first_letters{bs}fl10_ink_explorer.py --workspace '
                   + f'{ws} --port 8765' + nl + 'pause' + nl)
    log(f'workspace ready: {ws}  (start: {bat})')


def published_sha(info):
    """sha256 of the checkpoint behind a region's published best-quality map: its published_model in the ink run's
    registry (configs/ink/region_ink_all_models.json); None when the registry has no model of that name (the legacy
    'reader-v2' sheets)."""
    name = info.get('published_model')
    if not INK_MODELS.exists():                       # a packed annotator carries no registry
        return None
    return next((m['sha256'] for m in H.read(INK_MODELS)['models'] if m['id'] == name), None)


def base_vs_published(prob, bq, valid, published):
    """A line's base map against its published best-quality map: (Pearson r -- None when undefined: NaN is invalid strict
    JSON and broke close-up accepts on 2026-10-13, sheet_record audit non_finite_json -- and how the log reads it).  An
    annotator-first (CT-only) line has no published map with content, so there is nothing to compare and no model to
    name (2026-10-22, the user on 'r = nan against the published G12k best-quality map': "why do we even HAVE that log
    line?" -- the sheet entry's G12k tags name its published set's folders, not a model that inked the line)."""
    if bq is None or not np.any(bq[valid]):
        return None, 'no published ink map to compare (annotator-first)'
    r = float(np.corrcoef(prob[valid], bq[valid].astype(np.float32))[0, 1])
    return (r if np.isfinite(r) else None), f'r = {r:.3f} against the published {published} best-quality map'


def base_maps(ws, infos, published=None, reverse=True):
    """The untouched checkpoint through this module's inference: the base map the explorer shows (a check of the
    inference path against the published best-quality map; runs score their own base arm, see evaluate), and, for a
    region without a region-check reverse map, the layer-reversed control (the side test) built the same way.
    A region whose published best-quality map the base checkpoint itself made (a G12k sheet from the block ink run)
    takes that map as its base map instead of inferring it again (user 2026-10-06, "reuse the ink run's G12k map
    please": the second inference cost ~3.5 min per 55k-px line on the PHerc1203 z-tall and agreed with the ink run's
    map to r 0.95); such a region gets no reverse control here (the ink run publishes none; checks.reverse_control).
    Resumable: a region whose base map (made by THIS checkpoint: checks.base_sha256) and reverse control are done
    (region.json, catalog) is not redone; a base map another checkpoint made is retired first (retire_base).
    published: {name: (best-quality crop, _)}; else the pack's own maps/<R>_rv2_bq.tif.
    Each region reads with ITS scroll's base (base_spec; model_by_scroll). reverse=False leaves the layer-reversed
    controls for a later call (base maps first: a switched scroll is viewable sooner)."""
    import sheet_colour_mask as SCM
    cfg = config()
    check_bases(cfg)
    nets = {}
    ownership={}
    def conditioning(info):
        if info['name'] not in ownership:ownership[info['name']]=SCM.inference_identity(info)
        return ownership[info['name']]
    def current(info):
        return (base_made_by(info)==base_spec(region_scroll(info),cfg)['sha256'] and
                info.get('checks',{}).get('base_sheet_colour_mask')==conditioning(info))

    def model(spec):
        """A base checkpoint on the GPU, loaded only when a region needs inference (one per distinct base)."""
        if spec['sha256'] not in nets:
            dev = gpu()
            m, _, _ = F.load_model(ROOT / spec['checkpoint'], dev)
            m.eval()
            nets[spec['sha256']] = (m, dev)
        return nets[spec['sha256']]

    # 2026-10-21 (the user: "optimize ... ink steps for sequential disk reads on mechanical hard drives"): each region's
    # sheet-volume chunks are read ahead in on-disk order (prefetch_region), the next region's while this one infers
    warmer, warm = ThreadPoolExecutor(1), {}

    def ahead(k, force=False):
        """infos[k]'s read-ahead (submitted once): when its base map is not this checkpoint's yet, or force."""
        if 0 <= k < len(infos) and k not in warm:
            i = infos[k]
            d_ = ws / i['dir'] if 'dir' in i else ws / 'regions' / i['name']
            done = (d_ / 'base_prob.npy').exists() and current(i)
            if force or not done:
                warm[k] = warmer.submit(prefetch_region, i)
        return warm.get(k)

    def read_ahead(k):
        """Wait for infos[k]'s chunks (and start the next region's)."""
        f = ahead(k, force=True)
        ahead(k + 1)
        nf, nb, s = f.result()
        if s >= 1:
            log(f"{infos[k]['name']}: {nf} chunk files ({nb / 2 ** 30:.1f} GB) read in on-disk order ({s:.0f}s)")

    try:
        for n, info in enumerate(infos, 1):
            spec = base_spec(region_scroll(info), cfg)
            sha, label = spec['sha256'], spec.get('label', 'reader-v2')
            d = ws / info['dir'] if 'dir' in info else ws / 'regions' / info['name']
            # 2026-10-25: the previous line's arrays go BEFORE this line's are made (they lived until rebound, so a
            # 32^3 line's map was allocated beside the previous line's: 137 GB projected for PHerc0358 line03)
            prob = valid = rev = None
            valid = np.asarray(Image.open(d / 'valid.png')) > 0
            rect = [0, 0, info['width'], info['height']]
            info.setdefault('checks', {})
            expected_ownership=conditioning(info)
            if (d / 'base_prob.npy').exists() and current(info):
                # a map refresh keeps the base map: read memory-mapped (float16 -> float32 is exact, so the checks
                # below see the same values; was a full float32 copy of the line, 36 GB on a 9 G px line)
                prob = np.load(d / 'base_prob.npy', mmap_mode='r')
            else:
                moved = retire_base(d, info, sha,expected_ownership)
                if moved:
                    log(f"{info['name']}: preserved the base map from different weights or preprocessing ({', '.join(moved)})")
                t0 = time.time()
                if published and info['name'] in published:
                    bq = published[info['name']][0]
                else:
                    bq_p = d / 'maps' / f"{info['name']}_rv2_bq.tif"
                    bq = tifffile.imread(bq_p) if bq_p.exists() else None
                if bq is not None and published_sha(info) == sha and expected_ownership is None:
                    prob = bq.astype(np.float32) / 255.0                         # write_map's own encoding, inverted
                    info['checks']['base_source'] = BASE_FROM_INK_RUN
                else:
                    read_ahead(n - 1)
                    m, dev = model(spec)
                    prob = predict_crop(m, open_volume(info), info['fragments'], rect, dev)
                    info['checks']['base_source'] = 'inferred here (readerv2_annotate.py predict_crop)'
                # 2026-10-25: banded zeroing and a chunk-wise float16 save (no full-size ~valid or float16 copies):
                # a line now holds its float32 map, its mask and its uint8 map -- 6 bytes a pixel, was 13
                zero_off_surface(prob, valid)
                save_npy(d / 'base_prob.part.npy', prob, dtype=np.float16)    # np.save(prob.astype(f2))'s bytes
                (d / 'base_prob.part.npy').replace(d / 'base_prob.npy')
                write_map(d / 'ft_maps' / f"{info['name']}_k+00_base_{MAP_TAG}.tif", prob, valid)
                r, how_bq = base_vs_published(prob, bq, valid, info.get('published_model', 'reader-v2'))
                info['checks']['base_vs_published_bq_pearson'] = r          # null when undefined (base_vs_published)
                info['checks']['base_sha256'] = sha
                info['checks']['base_sheet_colour_mask'] = expected_ownership
                how = ('the ink run\'s own map, not re-inferred' if info['checks']['base_source'] == BASE_FROM_INK_RUN
                       else how_bq)
                log(f"{info['name']}: {label} base map {time.time() - t0:.0f}s; {how}")
            info['checks']['forward_share_ge_05'] = float((prob[valid] >= 0.5).mean()) if valid.any() else 0.0
            cat_p = d / 'maps' / 'catalog.json'
            cat = H.read(cat_p) if cat_p.exists() else []
            if info['checks'].get('base_source') == BASE_FROM_INK_RUN:
                info['checks']['reverse_control'] = 'not built: the base map is the ink run\'s, which publishes no reversed map'
            elif reverse and not any(c.get('id') in base_reverse_ids(sha) for c in cat):
                t0 = time.time()
                read_ahead(n - 1)
                m, dev = model(spec)
                rev = predict_crop(m, open_volume(info), info['fragments'], rect, dev,
                                  reverse=True)
                zero_off_surface(rev, valid)
                write_map(d / 'maps' / f"{info['name']}_{base_reverse_ids(sha)[0]}.tif", rev, valid)
                cat.append(reverse_entry(info['name'], sha, label))
                H.write(cat_p, cat)
                info['checks']['reverse_share_ge_05'] = float((rev[valid] >= 0.5).mean()) if valid.any() else 0.0
                log(f"{info['name']}: reverse control {time.time() - t0:.0f}s; p >= .5 on "
                    f"{100 * info['checks']['forward_share_ge_05']:.1f}% forward vs "
                    f"{100 * info['checks']['reverse_share_ge_05']:.1f}% reversed")
            H.write(d / 'region.json', info)
    finally:
        warmer.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------------------------------------------ labels
def pixel_runs(pts, shape):
    """The exact pixel runs of a radius-0 stroke as (row, x0, x1) slices, clipped to the crop: the rows and spans
    fl10_ink_finetune.runs_mask would paint, with its checks (point pairs, one row per pair, left to right)."""
    q = np.asarray(pts, np.int64).reshape(-1, 2)
    if len(q) % 2:
        raise ValueError(f'pixel runs need point pairs, got {len(q)} points')
    q = q.reshape(-1, 2, 2)
    if (q[:, 0, 1] != q[:, 1, 1]).any() or (q[:, 1, 0] < q[:, 0, 0]).any():
        raise ValueError('a pixel run must stay on one row and run left to right')
    ch, cw = shape
    out = []
    for (x0, y), (x1, _) in q:
        if 0 <= y < ch:
            out.append((int(y), int(max(0, x0)), int(min(cw, x1 + 1))))
    return out


def replay(lab_dir, name, shape):
    """Per crop pixel: class (0 none, 1 ink, 2 not ink, 3 unsure, 4 letter), depth, stroke index.
    2026-10-09 (user: the label replay "is bananas ... slower than training"): a radius-0 stroke (the annotator's
    strokes, ported labels) is painted run by run into the arrays; only a brush stroke or a stroke drawn through
    per-piece turns rasterises a whole-frame footprint (fl10_ink_finetune.raster), as every stroke did before."""
    cls = np.zeros(shape, np.uint8)
    depth = np.zeros(shape, np.int16)
    stroke = np.full(shape, -1, np.int32)
    p = lab_dir / f'{name}_edits.jsonl'
    edits = [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s] if p.exists() else []
    for i, e in enumerate(edits):
        erase = bool(e['erase'])
        c = 0 if erase else CLASSES[e['cls']]
        k = 0 if erase else F.painted_depth(e.get('view', {}))
        if float(e['radius']) <= 0 and not e.get('turns'):
            for y, x0, x1 in pixel_runs(e['pts'], shape):
                if x1 <= x0:
                    continue
                cls[y, x0:x1] = c
                stroke[y, x0:x1] = -1 if erase else i
                if not erase:
                    depth[y, x0:x1] = k
            continue
        m = F.raster(e['pts'], e['radius'], shape, e.get('turns'))
        if erase:
            cls[m], stroke[m] = 0, -1
            continue
        cls[m], depth[m], stroke[m] = c, k, i
    return cls, depth, stroke, edits


def replay_bad(lab_dir, name, shape):
    """A region's BAD PIXELS (annotator.exe's bad layer; user 2026-10-08: geometry too distorted to read -- "take them
    out of training AND inference"): <R>_bad_edits.jsonl replayed in order (cls "bad"; an erase stroke clears), crop
    frame, True = bad. No log: none. A line that does not decode (a stroke being written) is left out."""
    bad = np.zeros(shape, bool)
    p = Path(lab_dir) / f'{name}_bad_edits.jsonl'
    if not p.exists():
        return bad
    for line in p.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = F.raster(e['pts'], e.get('radius', 0), shape, e.get('turns'))
        bad[m] = not e.get('erase', False)
    return bad


def bad_source_pixels(frs, bad):
    """The source-grid (rows, cols) of a region's bad crop pixels, as pixel_maps maps them (a later fragment
    overwrites an earlier one), from the bad pixels alone (no full-size maps: a line can be 250 M px)."""
    ys, xs = np.nonzero(bad)
    fid, sx, sy = pixel_sources(frs, ys, xs)
    k = fid >= 0
    return sy[k], sx[k]


def bad_for_inference(lab_dir, reg, vol, valid):
    """The region's bad pixels out of inference: its volume read with them zeroed (as training zeroes them) and its
    valid mask without them (write_map writes 0 there). Without bad pixels: vol and valid unchanged, so the map is
    byte-identical. Returns (vol, valid, bad px)."""
    bad = replay_bad(lab_dir, reg['name'], (reg['height'], reg['width']))
    if not bad.any():
        return vol, valid, 0
    return BadZeroed(vol, *bad_source_pixels(reg['fragments'], bad)), valid & ~bad, int(bad.sum())


class BadZeroed:
    """A (layers, H, W) source volume read with the region's bad pixels zero in every layer: the model never sees them
    (inference treats them as unrendered papyrus, as training does). Reads are vol[:, y0:y1, x0:x1], as predict and
    Window make them."""

    def __init__(self, vol, ys, xs):
        self.vol, self.ys, self.xs = vol, np.asarray(ys, np.int64), np.asarray(xs, np.int64)
        self.shape = vol.shape
        self.dtype = getattr(vol, 'dtype', np.uint8)

    def __getitem__(self, key):
        a = np.array(self.vol[key])
        if not (isinstance(key, tuple) and len(key) == 3 and all(isinstance(k, slice) for k in key[1:])):
            raise TypeError('BadZeroed reads [:, y0:y1, x0:x1] only')
        y0 = key[1].start or 0
        x0 = key[2].start or 0
        y1 = key[1].stop if key[1].stop is not None else self.shape[1]
        x1 = key[2].stop if key[2].stop is not None else self.shape[2]
        m = (self.ys >= y0) & (self.ys < y1) & (self.xs >= x0) & (self.xs < x1)
        if m.any():
            a[..., self.ys[m] - y0, self.xs[m] - x0] = 0
        return a


def column_windows(cols, margin):
    """[(c0, c1)] column windows of a frame: every run of True in `cols` (a column has a label) grown by `margin` on
    each side, overlapping or touching windows merged. A label of one window is more than margin columns from any
    pixel of another, so a distance transform thresholded at <= margin is exact window by window."""
    idx = np.flatnonzero(cols)
    if idx.size == 0:
        return []
    w = int(cols.size)
    brk = np.flatnonzero(np.diff(idx) > 2 * margin)          # a gap wider than 2 margins separates two windows
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.r_[idx[brk], idx[-1]]
    return [(int(max(0, s - margin)), int(min(w, e + margin + 1))) for s, e in zip(starts, ends)]


def label_region(cls, depth, valid):
    """Positives (ink + letter), background (letter ring + explicit not ink), depth (ring: nearest letter's) and site
    components (labelled pixels linked within SITE_LINK_PX) of one region.
    2026-10-09: the distance transforms run on column windows around the labels (column_windows: labels plus a
    margin wider than both the ring and the site link), not on the 250 M px frame; the masks are the same, the
    component ids are numbered window by window (build_labels orders sites by column anyway)."""
    ink = ((cls == 1) | (cls == 4)) & valid
    letter = (cls == 4) & valid
    notink = (cls == 2) & valid
    ring = np.zeros_like(ink)
    dep = depth.astype(np.int16)
    comp = np.zeros(cls.shape, np.int32)
    n = 0
    lab = ink | notink
    if not lab.any():
        return ink, ring | notink, dep, comp, 0
    margin = int(max(RING_PX[1], SITE_LINK_PX / 2.0)) + 2
    for c0, c1 in column_windows(lab.any(0), margin):
        sl = (slice(None), slice(c0, c1))
        ink_w, notink_w = ink[sl], notink[sl]
        if letter[sl].any():
            dist, (iy, ix) = ndimage.distance_transform_edt(~letter[sl], return_indices=True)
            ring_w = (dist >= RING_PX[0]) & (dist <= RING_PX[1]) & (cls[sl] == 0) & valid[sl]
            ring[sl] = ring_w
            dep[sl] = np.where(ring_w, depth[sl][iy, ix], depth[sl]).astype(np.int16)
        near_w = ndimage.distance_transform_edt(~(ink_w | notink_w)) <= SITE_LINK_PX / 2.0
        comp_w, n_w = ndimage.label(near_w)
        if n_w:
            comp[sl] = np.where(comp_w > 0, comp_w + n, 0)
            n += n_w
    pos, neg = ink, ring | notink
    return pos, neg, dep, np.where(pos | neg, comp, 0), n


def save_npz(path, **arrays):
    """labels_<R>.npz as np.savez_compressed writes it (a zip of .npy members, np.load reads it), with deflate level
    1 instead of 6: the arrays are mostly zeros, level 1 packs them nearly as small and several times faster."""
    import zipfile
    path = Path(path)
    tmp = path.with_name(path.name + '.partial')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        for k, v in arrays.items():
            with zf.open(k + '.npy', 'w', force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(v), allow_pickle=False)
    tmp.replace(path)


def exploration_mask(value, reg, shape):
    """Reject publication masks after a source pack is rebuilt, even at the same size."""
    from workspace_lock import geometry_identity
    path = value['path'] if isinstance(value, dict) else value
    if isinstance(value, dict) and value['geometry'] != geometry_identity(reg):
        raise ValueError(f"{reg['name']}: stale exploration mapping; republish the exploration")
    mask = np.asarray(Image.open(path)) > 0
    if mask.shape != shape:
        raise ValueError(f"{reg['name']}: stale exploration exclusion {path}; republish the exploration")
    return mask


def no_label_inputs(lab_dir, name):
    """No replay events and no saved masks to reconcile in this label snapshot."""
    lab_dir = Path(lab_dir)
    if any((lab_dir / f'{name}_{cls}.png').exists() for cls in CLASSES):
        return False
    for suffix in ('_edits.jsonl', '_bad_edits.jsonl'):
        p = lab_dir / f'{name}{suffix}'
        if p.exists() and p.stat().st_size:
            return False
    return True


def _region_labels(reg, lab_dir, areas, hold):
    """One region's replayed labels, build_labels' per-region work (a worker process runs it): the arrays with the
    sites numbered 1..n in column order (build_labels renumbers them across regions), the per-site records and the
    summary fields. Every per-site count is taken on the site's bounding box (ndimage.find_objects), not the frame."""
    name, shape, scroll = reg['name'], (reg['height'], reg['width']), scroll_of(reg)
    if (no_label_inputs(lab_dir, name) and not reg.get('training_exclusions') and
            not reg.get('physical_no_train')):
        # An unpainted strip contributes no samples. Do not decode its validity
        # image or allocate a dozen full-strip rasters to rediscover that fact.
        check = {cls: dict(saved=0, replayed=0, mismatch=0) for cls in CLASSES}
        region = dict(scroll=scroll, strokes=0, ink_px=0, background_px=0, replay_check=check,
                      painted_depths=[], off_surface_px=0, verify_rects=verify_rects(reg, areas),
                      no_train_rects=[c for _, c, _ in no_train_parts(reg, hold)], empty=True)
        return dict(name=name, scroll=scroll, sites=[], region=region, arrays=None, strokes=0,
                    ink_px=0, background_px=0, empty=True, check=check)
    valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
    for exclusion in reg.get('training_exclusions', []):
        valid &= ~exploration_mask(exclusion, reg, valid.shape)
    aoi = area_mask(reg, areas)
    held = np.zeros(shape, bool)                              # on a held-out area: never trains
    for _, (x0, y0, x1, y1), _ in no_train_parts(reg, hold):
        held[y0:y1, x0:x1] = True
    if reg.get('physical_no_train'):
        held |= exploration_mask(reg['physical_no_train'], reg, shape)
    cls, depth, stroke, edits = replay(lab_dir, name, shape)
    bad = replay_bad(lab_dir, name, shape)            # the annotator's bad pixels: never trained on
    check = {}
    for c, cid in CLASSES.items():
        p = lab_dir / f'{name}_{c}.png'
        saved = np.asarray(Image.open(p)) > 0 if p.exists() else np.zeros(shape, bool)
        check[c] = dict(saved=int(saved.sum()), replayed=int((cls == cid).sum()),
                        mismatch=int(((cls == cid) != saved).sum()))
    # a region with nothing ink or not ink painted on it trains nothing: no rings, no labels_<R>.npz (2026-10-08:
    # 20 of PHerc0211's 32 lines -- whole superseded sheets -- held no strokes); load_region_labels reads it as empty
    empty = not bool((((cls == 1) | (cls == 2) | (cls == 4)) & ~bad).any())
    if empty:
        pos = neg = np.zeros(shape, bool)
        dep, comp, n = None, None, 0
    else:
        pos, neg, dep, comp, n = label_region(cls, depth, valid & ~bad)   # no label, no ring on a bad pixel
    painted_in = ((cls == 1) | (cls == 2) | (cls == 4)) & valid & aoi & ~bad   # explicit strokes, not rings
    site = np.zeros(shape, np.int16)
    sites = []
    if n:
        objs = ndimage.find_objects(comp)

        def col_mean(s):
            sl = objs[s - 1]
            return (np.nonzero(comp[sl] == s)[1] + sl[1].start).mean() if sl is not None else np.inf
        k = 0
        for s in sorted(range(1, n + 1), key=col_mean):
            sl = objs[s - 1]
            if sl is None:
                continue
            m = comp[sl] == s
            if not m.any():
                continue
            k += 1
            site[sl][m] = k
            ys, xs = np.nonzero(m)
            ys, xs = ys + sl[0].start, xs + sl[1].start
            st = sorted({int(v) for v in np.unique(stroke[sl][m & (stroke[sl] >= 0)])})
            sites.append(dict(site=k, region=name, scroll=scroll, bbox_xywh=[int(xs.min()), int(ys.min()),
                                                                            int(xs.max() - xs.min() + 1),
                                                                            int(ys.max() - ys.min() + 1)],
                              strokes=st, ink=int((m & pos[sl]).sum()), background=int((m & neg[sl]).sum()),
                              painted_depths=sorted({F.painted_depth(edits[i].get('view', {})) for i in st}),
                              verify=bool((m & painted_in[sl]).any()), verify_ink=int((m & pos[sl] & aoi[sl]).sum()),
                              verify_background=int((m & neg[sl] & aoi[sl]).sum()), no_train=bool((m & held[sl]).any())))
    painted = sorted({F.painted_depth(e.get('view', {})) for e in edits if not e['erase']})
    region = dict(scroll=scroll, strokes=len(edits), ink_px=int(pos.sum()),
                  background_px=int(neg.sum()), replay_check=check, painted_depths=painted,
                  off_surface_px=int(((cls == 1) | (cls == 2) | (cls == 4)).sum() - (pos | (cls == 2) & valid).sum()),
                  verify_rects=verify_rects(reg, areas),
                  no_train_rects=[c for _, c, _ in no_train_parts(reg, hold)], empty=empty,
                  **(dict(bad_px=int(bad.sum()), labels_on_bad_px=int((((cls == 1) | (cls == 2) | (cls == 4)) & valid & bad).sum()))
                     if bad.any() else {}))
    arrays = None if empty else dict(pos=pos, neg=neg, depth=dep, site=site, stroke=stroke, aoi=aoi,
                                     **(dict(bad=bad) if bad.any() else {}))   # bad only with bad pixels (byte-identical otherwise)
    return dict(name=name, scroll=scroll, sites=sites, region=region, arrays=arrays, strokes=len(edits),
                ink_px=int(pos.sum()), background_px=int(neg.sum()), empty=empty, check=check)


def label_replay_workers(regs, requested, *, windows=None):
    """Keep large label rasters out of Windows' bounded multiprocessing pipe writes."""
    workers = max(1, min(requested, len(regs)))
    # pos/neg/aoi/bad: four bools; depth/site: two int16; stroke: one int32.
    # Leave room for pickle metadata below a conservative 2 GiB message limit.
    if (os.name == 'nt' if windows is None else windows) and any(
            int(r['width']) * int(r['height']) * 12 >= (1 << 31) - (1 << 20) for r in regs):
        workers = 1
    return workers


def _region_labels_sparse(reg, lab_dir, areas, hold):
    import ink_sparse_replay
    return ink_sparse_replay.region_labels(sys.modules[__name__], reg, lab_dir, areas, hold)


def build_labels(ws, run_dir, only=None, *, compact=False):
    """Replay the strokes of every region (of scroll `only`, if given) -> labels_<R>.npz + labels.json (global site
    numbers, each site tagged with its region's scroll and whether it verifies: painted ink or not-ink inside the
    scroll's verification area; per-region and per-scroll summaries).
    2026-10-09 (user: a 12-18 min replay "slower than training" is "bananas"): the regions are replayed in parallel
    worker processes (RV2A_LABEL_WORKERS, default 3; 1 = in this process), _region_labels does the work on windows
    and bounding boxes instead of whole frames, and the npz files are compressed on a thread while the next region
    arrives. Large Windows rasters stay in this process to avoid WinError 87 when returning arrays through the
    multiprocessing pipe. Compact rounds keep only labelled pixels and use bounded
    thread workers, avoiding both whole-frame rasters and large pipe messages."""
    from concurrent.futures import ProcessPoolExecutor
    from collections import deque
    lab_dir = run_dir / 'labels_snapshot'
    regs = [r for r in ws_regions(ws) if only is None or scroll_of(r) == only]
    if not regs:
        raise SystemExit(f'no region of scroll {only!r} in this workspace')
    areas, hold = verify_areas(ws), no_train_areas(ws)
    replay_region = _region_labels_sparse if compact else _region_labels
    summary = dict(created_utc=H.now(), label_policy=LABEL_POLICY, ring_classes=['letter'],
                   ring_px=RING_PX, site_link_px=SITE_LINK_PX, buffer_px=BUFFER_PX, regions={},
                   scrolls={}, strokes=0, ink_px=0, background_px=0, sites=[], only_scroll=only,
                   no_train_areas=hold)
    requested = int(os.environ.get('RV2A_LABEL_WORKERS', '3'))
    workers = max(1,min(requested,len(regs))) if compact else label_replay_workers(regs, requested)
    if workers == 1 and requested > 1 and len(regs) > 1:
        log('large label rasters: replaying in this process to avoid Windows multiprocessing pipe limits')
    savers = ThreadPoolExecutor(max_workers=2)
    saves = []
    state = dict(nxt=1)

    def finish(res):
        """The region's part of the summary in region order: global site numbers, the npz, the counts, the log line."""
        name, scroll = res['name'], res['scroll']
        first = state['nxt']
        for s in res['sites']:
            s['site'] += first - 1
            summary['sites'].append(s)
        state['nxt'] = first + len(res['sites'])
        if res['arrays'] is not None:
            arrays = res['arrays']
            if len(res['sites']) and first > 1:
                site = arrays['site']
                site[site > 0] += first - 1
            saves.append(savers.submit(save_npz, run_dir / f'labels_{name}.npz', **arrays))
        summary['regions'][name] = res['region']
        sc = summary['scrolls'].setdefault(scroll, dict(regions=[], strokes=0, ink_px=0, background_px=0, sites=[],
                                                        verify_area=area_name(scroll, areas), verify_sites=[],
                                                        no_train_area=area_name(scroll, hold)))
        sc['regions'].append(name)
        sc['sites'] += [s['site'] for s in summary['sites'] if s['region'] == name]
        sc['verify_sites'] += [s['site'] for s in summary['sites'] if s['region'] == name and s['verify']]
        for tot in (summary, sc):
            tot['strokes'] += res['strokes']
            tot['ink_px'] += res['ink_px']
            tot['background_px'] += res['background_px']
        log(f"{name} ({scroll}): {res['strokes']} strokes, ink {res['ink_px']:,} px, background {res['background_px']:,} px; "
            f"replay vs saved {res['check']}" + ('; nothing painted: no labels file' if res['empty'] else ''))

    try:
        if workers == 1:
            for reg in regs:
                finish(replay_region(reg, lab_dir, areas, hold))
        else:
            executor = ThreadPoolExecutor if compact else ProcessPoolExecutor
            with executor(max_workers=workers) as ex:
                todo = iter(regs)
                pending = deque(ex.submit(replay_region,next(todo),lab_dir,areas,hold) for _ in range(workers))
                while pending:
                    # Retain region order, but never accumulate an entire scroll
                    # of completed label arrays behind one slower region.
                    finish(pending.popleft().result())
                    reg = next(todo,None)
                    if reg is not None:
                        pending.append(ex.submit(replay_region,reg,lab_dir,areas,hold))
        for f in saves:
            f.result()
    finally:
        savers.shutdown(wait=True)
    for s in summary['sites']:
        area, hold_n = summary['scrolls'][s['scroll']]['verify_area'], summary['scrolls'][s['scroll']]['no_train_area']
        log(f"site {s['site']} ({s['region']}, {s['scroll']}): bbox {s['bbox_xywh']} ink {s['ink']} "
            f"background {s['background']} depths {s['painted_depths']}; "
            + (('on ' + hold_n + ': never trains, ') if s['no_train'] else '')
            + (('scores nothing (outside ' + area + ')' if s['no_train'] else 'trains only (outside ' + area + ')')
               if not s['verify'] else
               f"verifies{' in ' + area if area else ''} (ink {s['verify_ink']}, background {s['verify_background']})"))
    H.write(run_dir / 'labels.json', summary)
    if summary['ink_px'] == 0:
        raise SystemExit(f"no ink labels{' on ' + only if only else ''} to train on: paint some ink (1) and some not "
                         'ink (2) first')
    return summary


def load_region_labels(run_dir, name, shape):
    """A region's replayed labels (labels_<R>.npz). A region the run skipped -- nothing ink or not ink painted on it
    (build_labels, 2026-10-08) -- reads as empty labels of its shape, with build_labels' keys and dtypes."""
    p = Path(run_dir) / f'labels_{name}.npz'
    if p.exists():
        return dict(np.load(p))
    return dict(pos=np.zeros(shape, bool), neg=np.zeros(shape, bool), depth=np.zeros(shape, np.int16),
                site=np.zeros(shape, np.int16), stroke=np.full(shape, -1, np.int32), aoi=np.ones(shape, bool))


def painted_sheets(summary, regs):
    """The sheets with something ink or not ink painted on them, from a run's labels.json summary: the maps of a run
    are made on these sheets only (a sheet nobody painted -- one superseded by a later run of its box -- gets none)."""
    out = set()
    for reg in regs:
        r = summary.get('regions', {}).get(reg['name'])
        if r and (r.get('ink_px', 0) or r.get('background_px', 0)):
            out.add(reg.get('sheet'))
    return out


def load_labels(ws, run_dir):
    """The run's replayed labels: every region it replayed (a one-scroll run replays only that scroll's)."""
    return {r['name']: dict(np.load(run_dir / f"labels_{r['name']}.npz")) for r in ws_regions(ws)
            if (run_dir / f"labels_{r['name']}.npz").exists()}


def fold_mask(L, fold, buffer=BUFFER_PX):
    """Crop-grid training labels of one region: 1 ink, 0 background, -1 ignore; the held-out site and every label
    within BUFFER_PX of it removed."""
    lab = np.full(L['pos'].shape, -1, np.int8)
    lab[L['neg']] = 0
    lab[L['pos']] = 1
    if 'indices' in L:
        if fold != 'all':
            import ink_label_data as LD
            lab[LD.near_held(L, {int(fold)}, buffer)] = -1
        return lab
    if fold != 'all':
        held = (L['site'] == int(fold)) & (L['pos'] | L['neg'])
        if held.any():
            lab[ndimage.distance_transform_edt(~held) <= buffer] = -1
    return lab


# ---------------------------------------------------------------------------------------------------- training
class Window:
    """A source-grid block of one region's volume around its labels, in RAM, with every region label inside."""

    def __init__(self, vol, r0, r1, c0, c1, sy, sx, val):
        self.r0, self.c0 = r0, c0
        self.vol = np.asarray(vol[:, r0:r1, c0:c1])
        self.lab = np.full((r1 - r0, c1 - c0), -1, np.int8)
        inside = (sy >= r0) & (sy < r1) & (sx >= c0) & (sx < c1)
        self.lab[sy[inside] - r0, sx[inside] - c0] = val[inside]
        self.pos = np.argwhere(self.lab == 1)
        self.neg = np.argwhere(self.lab == 0)

    def blank_pixels(self, ys, xs):
        """Zero these source pixels (a region's bad pixels) in every layer and unlabel them: never input, never
        trained, out of the anchor (it sees only pixels with signal). The number inside the window."""
        m = (ys >= self.r0) & (ys < self.r0 + self.vol.shape[1]) & (xs >= self.c0) & (xs < self.c0 + self.vol.shape[2])
        if not m.any():
            return 0
        if not self.vol.flags.owndata or not self.vol.flags.writeable:
            self.vol = np.array(self.vol)                 # never write through to the caller's volume
        yy, xx = ys[m] - self.r0, xs[m] - self.c0
        self.vol[:, yy, xx] = 0
        self.lab[yy, xx] = -1
        self.pos = np.argwhere(self.lab == 1)
        self.neg = np.argwhere(self.lab == 0)
        return int(m.sum())

    def blank(self, rects):
        """Zero the source rects (held-out pieces) inside the window, every layer: never input, never a label.
        Returns the voxel columns zeroed."""
        n = 0
        for x0, y0, x1, y1 in rects:
            a0, b0 = max(x0, self.c0) - self.c0, max(y0, self.r0) - self.r0
            a1 = min(x1, self.c0 + self.vol.shape[2]) - self.c0
            b1 = min(y1, self.r0 + self.vol.shape[1]) - self.r0
            if a0 < a1 and b0 < b1:
                if not self.vol.flags.owndata or not self.vol.flags.writeable:
                    self.vol = np.array(self.vol)                 # never write through to the caller's volume
                self.vol[:, b0:b1, a0:a1] = 0
                self.lab[b0:b1, a0:a1] = -1
                n += (a1 - a0) * (b1 - b0)
        if n:
            self.pos = np.argwhere(self.lab == 1)
            self.neg = np.argwhere(self.lab == 0)
        return n


def training_windows(ws, labels, fold, scroll, patch=PATCH, *, bounded=False):
    """RAM windows around the labels of the scroll's regions (other scrolls never train this scroll's model). A
    held-out area (no_train_areas; user 2026-10-03: never train on the dragon) never trains: its labels and every
    label within BUFFER_PX of it on the sheet grid are dropped, and its pixels are zeroed in every window, so it is
    not even input context (the anchor term only sees pixels with signal)."""
    buffer = max(BUFFER_PX, patch)
    import ink_label_data as LD
    import ink_training_window as TW
    wins = []
    cache = TW.VolumeCache(int(os.environ.get('RV2A_TRAIN_CACHE_MB','512'))<<20) if bounded else None
    sources = {}
    zones = no_train_zones(ws, scroll)
    for reg in ws_regions(ws):
        if scroll_of(reg) != scroll:
            continue
        if reg['name'] not in labels:          # nothing painted on it: build_labels wrote no labels_<R>.npz (2026-10-09:
            continue                           # r41 died here on PHerc0211c21fix2_line06, a served line with no strokes)
        L = labels[reg['name']]
        lab = fold_mask(L, fold, buffer)
        compact = 'indices' in L
        if compact:
            slots = np.flatnonzero(lab >= 0)
            py, px = np.divmod(L['indices'][slots], LD.shape(L)[1])
            vals = lab[slots]
        else:
            py, px = np.nonzero(lab >= 0)
            vals = lab[py, px]
        if not len(py):
            continue
        fid, sx, sy = pixel_sources(reg['fragments'], py, px)
        sel = fid >= 0
        zr = zones.get(reg.get('sheet'), [])
        if zr and sel.any():
            near = np.zeros(sel.shape, bool)
            for x0, y0, x1, y1 in zr:
                near |= (sx >= x0 - buffer) & (sx < x1 + buffer) & (sy >= y0 - buffer) & (sy < y1 + buffer)
            dropped = int((sel & near).sum())
            sel &= ~near
            if dropped:
                log(f"{scroll} fold {fold}: {reg['name']}: {dropped:,} labelled px on a held-out area or within "
                    f"{buffer} px of it never train")
        if not sel.any():
            continue
        import sheet_colour_mask as SCM
        source_path = str(TE.local_path(reg['zarr'])) if reg.get('zarr') else None
        owner_spec = SCM.setting(reg)
        source_key = (source_path or id(reg), SCM.digest(owner_spec) if owner_spec else None)
        if source_key not in sources:
            source = open_volume(reg)
            source = TW.plain_source(source_path,source) if bounded and source_path else source
            if owner_spec is not None:source = SCM.wrap(source,reg)
            sources[source_key] = source
        vol = sources[source_key]
        by, bx = LD.bad_pixels(L)
        bad_y = bad_x = None
        if len(by):
            bf, bsx, bsy = pixel_sources(reg['fragments'], by, bx)
            bad_y, bad_x = bsy[bf >= 0], bsx[bf >= 0]
        strk = L.get('stroke')
        deliberate = strk[slots] >= 0 if compact and strk is not None else (
            strk[py, px] >= 0 if strk is not None else None)
        py, px = py[sel], px[sel]
        s_y, s_x, val, fr = sy[sel], sx[sel], vals[sel], fid[sel]
        ex = (val == 0) & deliberate[sel] if deliberate is not None else None
        for i in np.unique(fr):
            m = fr == i
            r0, r1 = max(0, int(s_y[m].min()) - patch), min(vol.shape[1], int(s_y[m].max()) + patch + 1)
            c0, c1 = max(0, int(s_x[m].min()) - patch), min(vol.shape[2], int(s_x[m].max()) + patch + 1)
            w = TW.Window(vol, r0, r1, c0, c1, s_y, s_x, val, cache) if bounded else Window(vol, r0, r1, c0, c1, s_y, s_x, val)
            if hasattr(vol,'colour_cuts'):
                w.sheet_colour_source=vol.source
                w.sheet_colour_box=reg['box']
            if ex is not None and bounded:
                w.set_explicit(s_y,s_x,ex)
            elif ex is not None:
                w.expl = np.zeros(w.lab.shape, bool)
                inn = ex & (s_y >= r0) & (s_y < r1) & (s_x >= c0) & (s_x < c1)
                w.expl[s_y[inn] - r0, s_x[inn] - c0] = True
            if zr:
                w.blank(zr)
            if bad_y is not None:
                nb = w.blank_pixels(bad_y, bad_x)
                if nb:
                    log(f"{scroll} fold {fold}: {reg['name']} piece {reg['fragments'][i]['piece']}: {nb:,} bad px zeroed")
            if len(w.pos) or len(w.neg):
                wins.append(w)
                log(f"{scroll} fold {fold}: {reg['name']} piece {reg['fragments'][i]['piece']} window {w.vol.shape} "
                    f"ink {len(w.pos)} background {len(w.neg)} px")
    return wins


def turn_mask_windows(wins, tm, surface_band=None):
    """A fine-tune of a turn-masked base trains on what it will read: each window's 21-layer block masked once, exactly
    as turn_conditioned() masks an inference block (the rule is per pixel, so a window and a patch agree)."""
    import sheet_colour_mask as SCM
    tm = SCM.training_mask(tm,any(getattr(w,'sheet_colour_source',None) is not None for w in wins))
    if not tm:
        if any(getattr(w,'sheet_colour_source',None) is not None for w in wins):
            raise ValueError('sheet-aware training requires turn-mask preprocessing')
        return
    import turnmask as TMK
    from ink_training_window import WindowVolume, HashMaskedVolume
    chk = TMK.check_declaration(tm)
    n = 0
    sources = {}
    for w in wins:
        if getattr(w, 'turn_masked', False):
            if getattr(w,'surface_band',None)!=surface_band:
                raise ValueError('training window has a different mesh-normal band contract')
            continue
        if isinstance(w.vol,WindowVolume):
            if chk['params']['NOISE_KIND']!='hash':
                raise ValueError('turn masking needs a materialized training window; bounded masking is not qualified')
            source=w.vol.source
            if id(source) not in sources:
                sources[id(source)]=HashMaskedVolume(source,tm,surface_band=surface_band)
            w.vol.source=sources[id(source)]
            w.vol.dtype=np.dtype(w.vol.source.dtype)
            w.turn_masked=True
            w.surface_band=surface_band
            n+=1
            continue
        if w.vol.shape[0] != chk['depth']:
            raise ValueError(f"turn mask declared for {chk['depth']}-layer stacks, got a {w.vol.shape[0]}-layer window")
        cuts = {}
        if getattr(w,'sheet_colour_source',None) is not None:
            ci,co=w.sheet_colour_source.cuts((w.r0,w.c0),w.vol.shape[1:])
            cuts=dict(cut_in=ci,cut_out=co)
        if surface_band is not None:
            from ink import ink_surface_band as SB
            cuts=SB.cuts(surface_band,w.vol.shape[1:],**cuts)
        m = TMK.turn_mask_rows(w.vol, chk['kc'], np.random.default_rng(0), chk['params'],
                              origin=(w.r0,w.c0) if chk['params']['NOISE_KIND']=='hash' else None, **cuts)
        w.vol = np.asarray(m,dtype=np.float32)
        w.turn_masked = True
        w.surface_band = surface_band
        n += 1
    log(f"turn mask {chk['params']['MODE']}/{chk['params']['NOISE_KIND']} ({chk['schema']}{', shim ' + ','.join(chk['shim']) if chk['shim'] else ''}): "
        f"{n} training windows masked like the base reads them")


def anchor_loss(z, target, free, ceiling=False):
    """The anchor term: BCE of the tune's logits `z` toward the frozen base's probabilities `target`, averaged over the
    `free` (unlabelled surface) pixels. `ceiling` (CEILING_RECIPES): only where the tune reads MORE than the base, so
    the term pulls down and never up."""
    import torch
    a = torch.nn.functional.binary_cross_entropy_with_logits(z, target, reduction='none')
    if ceiling:
        a = a * (torch.sigmoid(z.detach()) > target).float()
    return (a * free).sum() / free.sum().clamp(min=1)


def robust_on():
    """True when any ROBUST option departs from the production recipe."""
    return {k: v for k, v in ROBUST.items() if k != 'save_at'} != {k: v for k, v in ROBUST_DEFAULT.items() if k != 'save_at'}


def trim_share(step, c=None):
    """ROBUST trim: the share of the batch's labelled pixels left out at `step` (0 before the warm-up, then a ramp)."""
    c = c or ROBUST
    if c['trim'] <= 0 or step < c['trim_warmup']:
        return 0.0
    return c['trim'] * min(1.0, (step - c['trim_warmup'] + 1) / max(c['trim_ramp'], 1))


def pixel_loss(z, lab, c=None):
    """ROBUST loss: the per-pixel labelled loss (B, h, w) of logits z (unlabelled pixels carry values; reduce_loss
    masks them)."""
    import torch
    import torch.nn.functional as Fn
    c = c or ROBUST
    y = (lab == 1).float()
    kind = c['loss']
    if kind == 'bce':
        t = y * (1 - F.LABEL_SMOOTHING) + 0.5 * F.LABEL_SMOOTHING
        return Fn.binary_cross_entropy_with_logits(z, t, reduction='none')
    p = torch.sigmoid(z)
    if kind == 'gce':
        py = torch.where(lab == 1, p, 1 - p).clamp(min=1e-6)
        return (1 - py ** c['gce_q']) / c['gce_q']
    if kind == 'sce':
        ce = Fn.binary_cross_entropy_with_logits(z, y, reduction='none')
        return c['sce_alpha'] * ce + c['sce_beta'] * (-c['sce_a']) * torch.abs(y - p)      # reverse CE of a 0/1 label
    if kind in ('boot_soft', 'boot_hard'):
        beta = c['boot_beta'] if c['boot_beta'] is not None else (0.95 if kind == 'boot_soft' else 0.8)
        own = p.detach() if kind == 'boot_soft' else (p.detach() > 0.5).float()
        return Fn.binary_cross_entropy_with_logits(z, beta * y + (1 - beta) * own, reduction='none')
    raise ValueError(f"ROBUST loss {kind!r} (bce | gce | sce | boot_soft | boot_hard)")


def small_loss_keep(per, lab, share, cls='all'):
    """Small-loss selection: the labelled pixels kept when the `share` highest-loss candidates (cls 'all' = every
    labelled pixel, 'ink' = ink pixels only) are left out."""
    import torch
    m = lab >= 0
    if share <= 0:
        return m
    cand = m & (lab == 1) if cls == 'ink' else m
    k = int(share * int(cand.sum()))
    if k <= 0:
        return m
    thr = torch.topk(per.detach()[cand], k).values.min()
    return m & ~(cand & (per.detach() >= thr))


def gmm_clean(per, lab, cls='all', iters=12):
    """DivideMix's division on one batch: weights (B, h, w) = each candidate pixel's posterior of the low-loss
    component of a two-component 1-D Gaussian mixture fitted by EM to the candidates' min-max normalized losses;
    other labelled pixels 1, unlabelled 0."""
    import math
    import torch
    m = lab >= 0
    cand = m & (lab == 1) if cls == 'ink' else m
    w = m.float()
    v = per.detach()[cand].float()
    if v.numel() < 16:
        return w
    v = (v - v.min()) / (v.max() - v.min()).clamp(min=1e-8)
    mu = torch.tensor([0.1, 0.9], device=v.device)
    var = torch.tensor([0.02, 0.02], device=v.device)
    pi = torch.tensor([0.5, 0.5], device=v.device)
    r = None
    for _ in range(iters):
        lp = -0.5 * (v[:, None] - mu) ** 2 / var - 0.5 * torch.log(2 * math.pi * var) + torch.log(pi)
        r = torch.softmax(lp, 1)
        nk = r.sum(0).clamp(min=1e-6)
        mu = (r * v[:, None]).sum(0) / nk
        var = (r * (v[:, None] - mu) ** 2).sum(0) / nk + 1e-4
        pi = nk / nk.sum()
    w[cand] = r[:, int(torch.argmin(mu))]
    return w


def dice_weight(step, c=None):
    """ROBUST dice / dice_ease: the Dice term's weight at `step` of STEPS."""
    c = c or ROBUST
    if not c['dice_ease']:
        return c['dice']
    t = min(1.0, step / max(STEPS - 1, 1))
    f = 1 - t if c['dice_ease'] == 'linear' else 0.5 * (1 + math.cos(math.pi * t))
    if c['dice_ease'] not in ('linear', 'cosine'):
        raise ValueError(f"ROBUST dice_ease {c['dice_ease']!r} (None | linear | cosine)")
    return c['dice_end'] + (c['dice'] - c['dice_end']) * f


def reduce_loss(z, per, lab, w, dice_w=1.0):
    """(loss, ce, dice, kept share): per-pixel weights w (0 = left out) over the CE and the Dice term (weighted
    dice_w); with w = the labelled mask and dice_w 1 this is fl10_ink_finetune.masked_loss's arithmetic."""
    import torch
    p = torch.sigmoid(z)
    y = (lab == 1).float()
    ce = (per * w).sum() / w.sum().clamp(min=1)
    dice = 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)
    return ce + dice_w * dice, ce, dice, float(w.sum() / (lab >= 0).float().sum().clamp(min=1))


def labelled_loss(z, lab, step, c=None, weight=None, keep=None):
    """The labelled term of a fine-tune under ROBUST (2026-10-13): (loss, ce, dice, kept share). z: (B, h, w) logits,
    lab: 1 ink, 0 not ink, -1 ignored. keep: a selection made elsewhere (co-teaching's peer); weight: per-pixel weights
    (learning to reweight). With every option off this is fl10_ink_finetune.masked_loss's arithmetic."""
    c = c or ROBUST
    per = pixel_loss(z, lab, c)
    if keep is not None:
        w = keep.float()
    elif c['gmm'] and step >= c['trim_warmup']:
        w = gmm_clean(per, lab, c['trim_class'])
    else:
        w = small_loss_keep(per, lab, trim_share(step, c), c['trim_class']).float()
    if weight is not None:
        w = w * weight
    return reduce_loss(z, per, lab, w, dice_weight(step, c))


class ELR:
    """ROBUST elr_lambda (Liu et al. 2020) for the patch sampler: per window pixel the EMA (elr_beta) of the model's
    own reading, kept in window orientation (sample_batch's `where` places each patch), and the regularizer
    elr_lambda x mean log(1 - <t, p>) over the batch's labelled pixels that have a target."""

    def __init__(self, wins, beta, lam):
        self.beta, self.lam = beta, lam
        self.t = [np.full(w.lab.shape, np.nan, np.float32) for w in wins]
        self.labs = [w.lab for w in wins]

    def targets(self, pd, where, skip=None):
        """Update the EMAs with this batch's readings pd (B, P, P; numpy) and return the batch's targets (nan where
        none). skip: patches left alone (the reversed negatives read the flipped stack)."""
        tgt = np.full(pd.shape, np.nan, np.float32)
        for b, (wi, r, c, k, flip, h, w) in enumerate(where):
            if skip is not None and skip[b]:
                continue
            hr, wr = (h, w) if k % 2 == 0 else (w, h)
            pb = pd[b, :hr, :wr]
            if flip:
                pb = pb[:, ::-1]
            pw = np.rot90(pb, -k)
            T = self.t[wi][r:r + h, c:c + w]
            lab = self.labs[wi][r:r + h, c:c + w] >= 0
            T[lab] = np.where(np.isnan(T), pw, self.beta * T + (1 - self.beta) * pw)[lab]
            tb = np.rot90(T, k)
            if flip:
                tb = tb[:, ::-1]
            tgt[b, :hr, :wr] = tb
        return tgt

    def term(self, p, lab, where, skip=None):
        import torch
        t = torch.from_numpy(self.targets(p.detach().float().cpu().numpy(), where, skip)).to(p.device)
        ok = (lab >= 0) & ~torch.isnan(t)
        if not bool(ok.any()):
            return p.sum() * 0
        tt, pp = t[ok], p[ok]
        return self.lam * torch.log((1 - (tt * pp + (1 - tt) * (1 - pp))).clamp(min=1e-4)).mean()


class swapped_params:
    """Every module slot holding one of `model`'s parameters reads new_by_id[id(parameter)] inside the block; the
    Parameter objects are put back on exit. (2026-10-13: torch.func.functional_call left 244 of the koine reader's
    weights replaced by the virtual step's graph tensors -- its blocks hold each convolution twice -- and the next
    backward failed; a slot-by-slot swap restores exactly what was there.)"""

    def __init__(self, model, new_by_id):
        self.model, self.new, self.slots = model, new_by_id, []

    def __enter__(self):
        for mod in self.model.modules():
            for name, q in list(mod._parameters.items()):
                if q is not None and id(q) in self.new:
                    self.slots.append((mod, name, q))
                    mod._parameters[name] = self.new[id(q)]
        return self.model

    def __exit__(self, *exc):
        for mod, name, q in self.slots:
            mod._parameters[name] = q
        self.slots = []
        return False


def l2rw_weights(model, x, lab, xt, labt, step_lr, c=None):
    """ROBUST l2rw (Ren et al. 2018), per pixel: one virtual SGD step on the eps-weighted batch loss, the trusted
    batch's masked_loss after it, and the weights max(0, -d trusted / d eps) normalized to mean 1 over the labelled
    pixels (every labelled pixel 1 when no gradient agrees). float32, no autocast."""
    import torch
    named = [q for q in model.parameters() if q.requires_grad]
    eps = torch.zeros(lab.shape, device=x.device, requires_grad=True)
    m = (lab >= 0).float()
    z = F.logits_full(model, x)[:, 0].float()
    meta = (eps * pixel_loss(z, lab, c) * m).sum() / m.sum().clamp(min=1)
    grads = torch.autograd.grad(meta, named, create_graph=True, allow_unused=True)
    new = {id(q): (q - step_lr * g if g is not None else q) for q, g in zip(named, grads)}
    with swapped_params(model, new):
        zt = F.logits_full(model, xt)
    g_eps, = torch.autograd.grad(F.masked_loss(zt.float(), labt)[0], eps)
    w = torch.clamp(-g_eps, min=0) * m
    total = w.sum()
    return (w / total * m.sum()).detach() if float(total) > 0 else m


def perturbed(model, noise, seed):
    """Co-teaching's second network: `model` with Gaussian noise of `noise` x each tensor's std added to every weight
    tensor of more than one element (seeded), in place; returns it."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        for q in model.parameters():
            if q.numel() > 1:
                sd = float(q.float().std())
                if sd > 0:
                    q.add_((torch.randn(q.shape, generator=g) * sd * noise).to(q.device, q.dtype))
    return model


def edge_ignored(wins, k_in, k_out=0):
    """ROBUST edge_ignore: copies of the windows (each volume shared, never written) whose labels ignore the ink within
    k_in px of its stroke border and the not-ink within k_out px of ink (the segmentation trimap)."""
    import copy
    out = []
    for w in wins:
        v = copy.copy(w)
        lab = w.lab.copy()
        ink = lab == 1
        if ink.any():
            if k_in > 0:
                lab[ink & (ndimage.distance_transform_edt(ink) <= k_in)] = -1
            if k_out > 0:
                lab[(lab == 0) & (ndimage.distance_transform_edt(~ink) <= k_out)] = -1
        v.lab = lab
        v.pos, v.neg = np.argwhere(lab == 1), np.argwhere(lab == 0)
        out.append(v)
    return out


def class_means(hist):
    """The receipt's class losses: each fl10_ink_finetune.class_losses field averaged over the first and the last 25
    steps (None where no step had that class)."""
    keys = ('loss_ink', 'loss_notink', 'p_ink', 'p_notink', 'ge05_ink', 'ge05_notink')
    out = {}
    for part, hs in (('first', hist[:25]), ('final', hist[-25:])):
        out[part] = {}
        for k in keys:
            v = [h[k] for h in hs if h.get(k) is not None]
            out[part][k] = float(np.mean(v)) if v else None
    return out


def reverse_negatives(x, y, rrng, share):
    """TM3R's reversed negatives in the fine-tune (REV_SHARE): `share` of the batch's patches is seen with its depth
    order reversed (after the turn mask, as inference reverses a masked block) and labelled not-ink wherever it has data
    -- ink is one-sided. Its own rng, so the other draws do not move. In place; returns the reversed patches' flags."""
    rev = np.zeros(len(x), bool)
    if share <= 0:
        return rev
    for b in range(len(x)):
        if rrng.random() < share:
            x[b] = x[b][::-1].copy()
            y[b] = np.where(x[b].max(0) > 0, 0, -1).astype(np.int8)
            rev[b] = True
    return rev


def plan_training_batch(wins, rng, pos_share=0.5, centre_corr=False, patch=PATCH):
    """The sampler's original draws, separated from I/O so a batch can read its chunks together."""
    wp = np.array([len(w.pos) for w in wins], np.float64)
    wn = np.array([len(w.neg) for w in wins], np.float64)
    wx = np.array([len(getattr(w, 'negx', ())) for w in wins], np.float64) if centre_corr else None
    if wx is not None and wx.sum() == 0:
        wx = None
    plan = []
    for b in range(BATCH):
        want_pos = rng.random() < pos_share and wp.sum() > 0 or wn.sum() == 0
        weights = wp if want_pos else (wx if wx is not None else wn)
        wi = rng.choice(len(wins), p=weights / weights.sum())
        w = wins[wi]
        pts = w.pos if want_pos else (w.negx if wx is not None else w.neg)
        pr, pc = pts[rng.integers(len(pts))]
        hh, ww = w.lab.shape
        r = int(np.clip(pr - rng.integers(patch // 4, 3 * patch // 4), 0, max(0, hh - patch)))
        c = int(np.clip(pc - rng.integers(patch // 4, 3 * patch // 4), 0, max(0, ww - patch)))
        z = int(rng.integers(0, w.vol.shape[0] - Z_DEPTH + 1))       # the recipe's +-2 layer jitter
        k = int(rng.integers(4))
        flip = rng.random() < 0.5
        plan.append((int(wi),r,c,z,k,bool(flip)))
    return plan


def read_training_batch(wins, plan, where=None, expl=None, patch=PATCH):
    """Materialize the planned batch without quantizing conditioned floating CT."""
    from ink_training_window import WindowVolume
    requests = {}
    for wi,r,c,z,k,flip in plan:
        vol = wins[wi].vol
        if isinstance(vol,WindowVolume):
            y0,_,x0,_ = vol.bounds
            requests.setdefault(vol.cache,[]).append((vol.source,y0+r,y0+min(r+patch,vol.shape[1]),
                                                     x0+c,x0+min(c+patch,vol.shape[2])))
    for cache,reads in requests.items():
        cache.prefetch(reads)
    # Raw CT is byte data, but sheet/turn conditioning produces floating gap
    # values. Casting those to uint8 here made training see different samples
    # from inference, and wrapped any negative fill values to bright voxels.
    floating = any(np.issubdtype(np.dtype(getattr(wins[wi].vol, 'dtype', np.uint8)), np.floating)
                   for wi, *_ in plan)
    x = np.zeros((len(plan), Z_DEPTH, patch, patch), np.float32 if floating else np.uint8)
    y = np.full((len(plan), patch, patch), -1, np.int8)
    if expl is not None:
        expl[:] = False
    for b,(wi,r,c,z,k,flip) in enumerate(plan):
        w = wins[wi]
        xi = w.vol[z:z + Z_DEPTH, r:r + patch, c:c + patch]
        yi = w.lab[r:r + patch, c:c + patch]
        hh_, ww_ = yi.shape
        xi, yi = np.rot90(xi, k, axes=(1, 2)), np.rot90(yi, k)
        if flip:
            xi, yi = xi[:, :, ::-1], yi[:, ::-1]
        x[b, :, :xi.shape[1], :xi.shape[2]] = xi
        y[b, :yi.shape[0], :yi.shape[1]] = yi
        if where is not None:
            where.append((int(wi), r, c, k, bool(flip), hh_, ww_))
        if expl is not None and getattr(w, 'expl', None) is not None:
            ei = np.rot90(w.expl[r:r + patch, c:c + patch], k)
            if flip:
                ei = ei[:, ::-1]
            expl[b, :ei.shape[0], :ei.shape[1]] = ei
    return x, y


def sample_batch(wins, rng, where=None, expl=None, pos_share=0.5, centre_corr=False, patch=PATCH):
    """BATCH patches (x uint8 (B, Z, P, P), y int8 (B, P, P)), `pos_share` centred on ink (0.5: the recipe).
    `where` appends (window index, r, c, rot k, flip, h, w) for ELR; `expl` receives the deliberate not-ink mask.
    centre_corr centres negative patches on deliberate not-ink when present. The RNG sequence is unchanged.
    """
    plan = plan_training_batch(wins,rng,pos_share,centre_corr,patch)
    return read_training_batch(wins,plan,where,expl,patch)


def normalize_training_batch(batch, dev):
    """The training recipe's exact byte normalization without voxel-wide sorts."""
    import torch
    from ink import ink_context as IC
    x = torch.from_numpy(batch).to(dev)
    if x.dtype == torch.uint8 and os.environ.get('RV2A_UINT8_NORM', '1') != '0':
        from ink_uint8_norm import robust_norm_uint8
        return IC.normalize(x, robust_norm_uint8)[:, None]
    return IC.normalize(x.float(), F.robust_norm)[:, None]


def train(ws, run_dir, labels, fold, scroll, wins=None, trusted=None):
    """One model of the scroll: `fold` = a held-out site of that scroll, or 'all' (every label of the scroll).
    wins: training windows built by the caller (an experiment with its own folds, e.g. scripts/ink/ink_usernegs.py's
    leave-one-line-out); None = this workspace's (training_windows). The recipe is the same either way. trusted:
    the windows of ROBUST l2rw's trusted labels (required when it is on). ROBUST options pinned in the run's
    recipe.json apply to this run only."""
    global ROBUST
    pin = pinned_robust(run_dir)
    if pin is None:
        return _train(ws, run_dir, labels, fold, scroll, wins, trusted)
    keep = ROBUST
    ROBUST = dict(ROBUST_DEFAULT, **pin)
    try:
        return _train(ws, run_dir, labels, fold, scroll, wins, trusted)
    finally:
        ROBUST = keep


def _train(ws, run_dir, labels, fold, scroll, wins=None, trusted=None):
    import torch
    from ink import ink_context as IC
    out = run_dir / scroll / f'fold_{fold}'
    if (out / 'receipt.json').exists():
        log(f'{scroll} fold {fold}: trained already')
        return True
    torch.manual_seed(SEED)
    dev = gpu()
    ckpt = base_checkpoint(scroll)
    model, payload, info = F.load_model(ckpt, dev)
    patch, _ = IC.geometry(model)
    pinned = H.read(run_dir/'recipe.json') if (run_dir/'recipe.json').exists() else {}
    mask_noise = pinned.get('training_turn_mask_noise')
    if mask_noise is not None:
        if mask_noise not in ('rng','hash'):
            raise ValueError(f'unknown training_turn_mask_noise {mask_noise!r}')
        if payload.get('turn_mask'):
            import turnmask as TMK
            tm = TMK.check_declaration(payload['turn_mask'])
            payload = dict(payload,turn_mask=TMK.declaration(dict(tm['params'],NOISE_KIND=mask_noise),tm['kc'],tm['depth']))
    import sheet_colour_mask as SCM
    sheet_aware = (any(getattr(w,'sheet_colour_source',None) is not None for w in wins) if wins is not None else
                   any(SCM.setting(r) is not None for r in ws_regions(ws)
                       if scroll_of(r)==scroll and r['name'] in labels))
    if sheet_aware:
        if mask_noise=='rng':raise ValueError('sheet-aware training requires the coordinate fill used by inference; recipe pins rng')
        payload=dict(payload,turn_mask=SCM.training_mask(payload.get('turn_mask'),True))
        mask_noise='hash'
        model.turn_mask=payload['turn_mask']
    coordinate_mask = bool(payload.get('turn_mask') and payload['turn_mask'].get('params',{}).get('NOISE_KIND')=='hash')
    if wins is None:
        bounded = not ((payload.get('turn_mask') and not coordinate_mask) or ROBUST['edge_ignore'] or ROBUST['edge_ignore_out'] or ROBUST['elr_lambda'])
        wins = training_windows(ws, labels, fold, scroll, patch=patch, bounded=bounded)
    npos, nneg = sum(len(w.pos) for w in wins), sum(len(w.neg) for w in wins)
    colour_boxes=sorted({w.sheet_colour_box for w in wins if getattr(w,'sheet_colour_source',None) is not None})
    if colour_boxes:
        payload=dict(payload,turn_mask=SCM.training_mask(payload.get('turn_mask'),True),
                     sheet_colour_mask=dict(policy=SCM.POLICY,boxes=colour_boxes))
        model.turn_mask=payload['turn_mask'];model.sheet_colour_mask=payload['sheet_colour_mask']
        mask_noise='hash'
    if npos == 0 or nneg == 0:
        log(f'{scroll} fold {fold}: skipped (training labels: ink {npos}, background {nneg})')
        return False
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rrng = np.random.default_rng(SEED + 2)          # the reversal draws only (REV_SHARE)
    turn_mask_windows(wins, payload.get('turn_mask'),getattr(model,'surface_band',None))
    if ROBUST['edge_ignore'] > 0 or ROBUST['edge_ignore_out'] > 0:
        n0 = sum(len(w.pos) for w in wins), sum(len(w.neg) for w in wins)
        wins = edge_ignored(wins, ROBUST['edge_ignore'], ROBUST['edge_ignore_out'])
        log(f"{scroll} fold {fold}: edge band ignored (ink {ROBUST['edge_ignore']} px in, not-ink "
            f"{ROBUST['edge_ignore_out']} px out): ink {n0[0]:,} -> {sum(len(w.pos) for w in wins):,}, not-ink "
            f"{n0[1]:,} -> {sum(len(w.neg) for w in wins):,}")
    if ROBUST['l2rw']:
        if not trusted:
            raise ValueError('ROBUST l2rw needs trusted windows')
        turn_mask_windows(trusted, payload.get('turn_mask'),getattr(model,'surface_band',None))
        trng = np.random.default_rng(SEED + 3)              # the trusted batches' own draws
    model.train()
    rname = recipe(ws, run_dir)
    anchor = anchor_weight(rname, run_dir)
    ceiling = rname in CEILING_RECIPES
    teacher = None
    if anchor > 0:                                   # the untouched checkpoint, frozen: the anchor's targets
        teacher, _, _ = F.load_model(ckpt, dev)
        teacher.eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    if ADAPTER == 'lora':
        import ink_lora as LORA
        params = LORA.attach(model.model, LORA_RANK, LORA_ALPHA)
    elif ADAPTER is None:
        params = list(model.parameters())
    else:
        raise ValueError(f'fine-tune adapter {ADAPTER!r} (None | lora)')
    if OPTIMIZER == 'adamw':
        lr0 = LR_LORA if ADAPTER == 'lora' else LR_ADAMW
        opt = torch.optim.AdamW(params, lr=lr0, weight_decay=WD)
    elif OPTIMIZER == 'sgd':
        lr0 = LR_LORA if ADAPTER == 'lora' else LR
        opt = torch.optim.SGD(params, lr=lr0, momentum=MOMENTUM, nesterov=True, weight_decay=WD)
    else:
        raise ValueError(f'fine-tune optimizer {OPTIMIZER!r} (adamw | sgd)')
    adapter = dict(adapter='lora', lora_rank=LORA_RANK, lora_alpha=LORA_ALPHA) if ADAPTER == 'lora' else {}
    peer = None
    if ROBUST['coteach']:                            # co-teaching: the second network and its optimizer
        peer = perturbed(F.load_model(ckpt, dev)[0], ROBUST['coteach_noise'], SEED + 4)
        peer.train()
        peer_params = LORA.attach(peer.model, LORA_RANK, LORA_ALPHA) if ADAPTER == 'lora' else list(peer.parameters())
        peer_opt = type(opt)(peer_params, **{k: v for k, v in opt.defaults.items() if k in
                                             ('lr', 'weight_decay', 'momentum', 'nesterov', 'betas', 'eps')})
    elr = ELR(wins, ROBUST['elr_beta'], ROBUST['elr_lambda']) if ROBUST['elr_lambda'] > 0 else None
    if ROBUST['centre_corr']:
        for w in wins:
            w.negx = w.explicit_negatives() if hasattr(w,'explicit_negatives') else (
                np.argwhere(w.expl & (w.lab == 0)) if getattr(w, 'expl', None) is not None else np.zeros((0, 2), int))
    expl_np = np.zeros((BATCH, patch, patch), bool) if ROBUST['corr_weight'] != 1.0 else None
    if expl_np is not None and not any(getattr(w, 'expl', None) is not None for w in wins):
        raise ValueError('ROBUST corr_weight needs windows with the deliberate not-ink (training_windows of labels with '
                         'stroke ids)')
    log(f'{scroll} fold {fold}: recipe {rname} (anchor weight {anchor}{", a ceiling" if ceiling else ""}), '
        f'{OPTIMIZER} lr {lr0:g}, {STEPS} steps'
        + (f', LoRA rank {LORA_RANK} alpha {LORA_ALPHA} ({sum(q.numel() for q in params):,} weights train)'
           if adapter else '')
        + f' on {dev}')
    amp = dev.type == 'cuda'                        # float16 autocast + loss scaling on a GPU; float32 on the CPU
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    t0 = time.time()
    hist = []
    with (out / 'train_log.jsonl').open('w') as flog:
        for step in range(STEPS):
            lr = lr0 * min(1.0, (step + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
            for g in opt.param_groups + (peer_opt.param_groups if peer is not None else []):
                g['lr'] = lr
            where = [] if elr is not None else None
            xb, yb = sample_batch(wins, rng, where=where, expl=expl_np, pos_share=ROBUST['pos_share'],
                                  centre_corr=ROBUST['centre_corr'], patch=patch)
            rev = reverse_negatives(xb, yb, rrng, REV_SHARE)
            x = normalize_training_batch(xb, dev)
            lab = torch.from_numpy(yb).to(dev)
            weight, extra = None, {}
            if expl_np is not None:                  # the user's deliberate not-ink weighs corr_weight
                expl_np[rev] = False
                weight = 1 + (ROBUST['corr_weight'] - 1) * torch.from_numpy(expl_np).to(dev).float()
            if ROBUST['l2rw']:                       # learning to reweight: this batch's pixel weights first
                xt_, yt_ = sample_batch(trusted, trng, patch=patch)
                xt = normalize_training_batch(xt_, dev)
                wl2 = l2rw_weights(model, x, lab, xt, torch.from_numpy(yt_).to(dev), ROBUST['l2rw_lr'])
                weight = wl2 if weight is None else weight * wl2
                wl = wl2[lab >= 0]
                extra.update(w_zero=float((wl == 0).float().mean()), w_max=float(wl.max()))
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = F.logits_full(model, x)
                logits_b = F.logits_full(peer, x) if peer is not None else None
            if peer is not None:                     # co-teaching: each network keeps the other's small-loss pixels
                per_a = pixel_loss(logits.float()[:, 0], lab)
                per_b = pixel_loss(logits_b.float()[:, 0], lab)
                share = trim_share(step)
                keep_a = small_loss_keep(per_a, lab, share, ROBUST['trim_class'])
                keep_b = small_loss_keep(per_b, lab, share, ROBUST['trim_class'])
                wa, wb = keep_b.float(), keep_a.float()
                if weight is not None:
                    wa, wb = wa * weight, wb * weight
                loss, bce, dice, kept = reduce_loss(logits.float()[:, 0], per_a, lab, wa, dice_weight(step))
                loss_b = reduce_loss(logits_b.float()[:, 0], per_b, lab, wb, dice_weight(step))[0]
                extra['disagree'] = float(((keep_a != keep_b) & (lab >= 0)).float().sum() /
                                          (lab >= 0).float().sum().clamp(min=1))
            elif robust_on():
                loss, bce, dice, kept = labelled_loss(logits.float()[:, 0], lab, step, weight=weight)
            else:
                (loss, bce, dice), kept = F.masked_loss(logits.float(), lab), 1.0
            if elr is not None:
                e = elr.term(torch.sigmoid(logits.float()[:, 0]), lab, where, skip=rev)
                loss = loss + e
                extra['elr'] = float(e.detach())
            anc = 0.0
            if teacher is not None:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    target = torch.sigmoid(F.logits_full(teacher, x).float())[:, 0]
                free = ((lab < 0) & torch.from_numpy(xb.max(axis=1) > 0).to(dev)).float()   # unlabelled surface
                a = anchor_loss(logits[:, 0].float(), target, free, ceiling)
                loss = loss + anchor * a
                anc = float(a.detach())
                if peer is not None:
                    loss_b = loss_b + anchor * anchor_loss(logits_b[:, 0].float(), target, free, ceiling)
            opt.zero_grad(set_to_none=True)
            if peer is not None:
                peer_opt.zero_grad(set_to_none=True)
                scaler.scale(loss + loss_b).backward()
                scaler.unscale_(peer_opt)
                torch.nn.utils.clip_grad_norm_(peer.parameters(), CLIP)
            else:
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP))
            scaler.step(opt)
            if peer is not None:
                scaler.step(peer_opt)
            scaler.update()
            rec = dict(step=step, lr=lr, loss=float(loss.detach()), bce=float(bce.detach()), dice=float(dice.detach()),
                       anchor=anc, grad_norm=gn, kept=kept, s=round(time.time() - t0, 1), **extra)
            if step + 1 in ROBUST['save_at'] and step + 1 < STEPS and not adapter:   # early stopping: read it later
                torch.save(dict(model=model.model.state_dict(), config=payload['config'], step=step + 1,
                                finetune=dict(base=str(ckpt), scroll=scroll, fold=fold, steps=step + 1, lr=lr0,
                                              recipe=rname, optimizer=OPTIMIZER, robust=dict(ROBUST),training_turn_mask_noise=mask_noise),
                                turn_mask=turn_declaration(payload),sheet_colour_mask=payload.get('sheet_colour_mask')), out / f'model_step{step + 1}.pth')
            # the BCE split by class (2026-10-13, user: "separate the loss function into loss_ink and loss_notink for
            # diagnostics"): the batch's ink / not-ink loss, mean probability and share at p >= .5 -- logged, never
            # trained on
            if hasattr(F, 'class_losses') and not rev.all():   # the user's strokes only: the reversed patches left out
                keep = torch.from_numpy(~rev).to(dev)
                rec.update(F.class_losses(logits.detach().float()[keep], lab[keep]))
            hist.append(rec)
            flog.write(json.dumps(rec) + '\n')
            if step % 50 == 0 or step == STEPS - 1:
                cls = ''
                if 'loss_ink' in rec:
                    def m50(k):
                        v = [h[k] for h in hist[-50:] if h.get(k) is not None]
                        return float(np.mean(v)) if v else float('nan')
                    cls = (f' | ink {m50("loss_ink"):.4f} (p {m50("p_ink"):.2f}) notink {m50("loss_notink"):.4f} '
                           f'(p {m50("p_notink"):.2f}, >=.5 {100 * m50("ge05_notink"):.0f}%)')
                kp = f' kept {100 * np.mean([h["kept"] for h in hist[-50:]]):.0f}%' if robust_on() else ''
                for key, fmt in (('disagree', ' peers disagree {:.1%}'), ('elr', ' elr {:.4f}'),
                                 ('w_zero', ' weight 0 on {:.0%}')):
                    if key in rec:
                        kp += fmt.format(np.mean([h[key] for h in hist[-50:] if key in h]))
                log(f'{scroll} fold {fold} step {step:4d} lr {lr:.2e} '
                    f'loss {np.mean([h["loss"] for h in hist[-50:]]):.4f} '
                    f'(anchor {np.mean([h["anchor"] for h in hist[-50:]]):.4f}){cls}{kp} |g| {gn:.2f} '
                    f'{time.time() - t0:.0f}s')
    if adapter:
        log(f'{scroll} fold {fold}: {LORA.merge(model.model)} LoRA adapters folded into their convolutions')
    torch.save(dict(model=model.model.state_dict(), config=payload['config'], step=STEPS,
                    finetune=dict(base=str(ckpt), scroll=scroll, fold=fold, steps=STEPS, batch=BATCH, lr=lr0, seed=SEED,
                                  recipe=rname, anchor_weight=anchor, anchor_ceiling=ceiling, rev_share=REV_SHARE,
                                  optimizer=OPTIMIZER, training_turn_mask_noise=mask_noise, **adapter, **({'robust': dict(ROBUST)} if robust_on() else {})),
                    turn_mask=turn_declaration(payload),sheet_colour_mask=payload.get('sheet_colour_mask')),
               out / 'model.pth')
    import ink_evidence as evidence
    H.write(out / 'receipt.json', dict(scroll=scroll, fold=fold, base_checkpoint=str(ckpt),
                                       base_sha256=base_spec(scroll)['sha256'],
                                       load=info, windows=evidence.window_records(wins,progress=lambda done,total:
                                           log(f'{scroll} fold {fold}: fingerprinted training inputs {done}/{total}')),
                                       recipe=rname, anchor_weight=anchor, anchor_ceiling=ceiling, rev_share=REV_SHARE,
                                       robust=(dict(ROBUST, save_at=list(ROBUST['save_at']))
                                               if robust_on() or ROBUST['save_at'] else None),
                                       never_trained_on=[a['name'] for a in no_train_areas(ws) if a['scroll'] == scroll],
                                       steps=STEPS, batch=BATCH, patch=patch, lr=lr0, optimizer=OPTIMIZER, **adapter,
                                       momentum=MOMENTUM if OPTIMIZER == 'sgd' else None, weight_decay=WD,
                                       warmup=WARMUP, clip=CLIP, label_smoothing=F.LABEL_SMOOTHING, seed=SEED,
                                       windows_z=list(WINDOWS), seconds=round(time.time() - t0, 1),
                                       first_loss_mean25=float(np.mean([h['loss'] for h in hist[:25]])),
                                       final_loss_mean25=float(np.mean([h['loss'] for h in hist[-25:]])),
                                       class_losses_mean25=class_means(hist),
                                       device=str(dev), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                       training_turn_mask_noise=mask_noise,created_utc=H.now(), screening_only=True))
    del model, teacher
    torch.cuda.empty_cache()
    return True


# -------------------------------------------------------------------------------------------------- evaluation
def brightness(stack, centre, ys, xs, depth):
    """The view the user painted in: max over +-4 layers about each pixel's painted depth."""
    out = np.zeros(len(ys), np.float32)
    for k in np.unique(depth):
        m = depth == k
        lo, hi = max(0, centre + int(k) - 4), min(stack.shape[0], centre + int(k) + 5)
        out[m] = LS.points(stack, slice(lo, hi), ys[m], xs[m]).max(0) if hi > lo else 0
    return out


def stretch(a, lo, hi):
    return np.clip((a - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)


def evaluate(ws, run_dir, labels, summary, scroll):
    """Held-out scores of the scroll's verifying sites (each by the fold model of that scroll that never saw it) on
    their labelled pixels inside the scroll's verification area, against the base and the brightness control ->
    <run>/<scroll>/{eval.json, controls.json, eval_site*.npz, heldout_sites.png}. The base arm is the untouched
    checkpoint run here on the same crop as the fold model, so the two arms differ only in their weights and a run
    never waits for the region's base map (`basemaps`, the explorer's view)."""
    import torch
    dev = gpu()
    out = run_dir / scroll
    out.mkdir(parents=True, exist_ok=True)
    regs = {r['name']: r for r in ws_regions(ws)}
    area = summary['scrolls'].get(scroll, {}).get('verify_area')
    res = dict(scroll=scroll, base_model=str(base_checkpoint(scroll)), recipe=recipe(ws, run_dir), created_utc=H.now(),
               sites={}, screening_only=True, protocol=__doc__.split('Protocol')[1].split('\nRuns')[0].strip(),
               base_arm='the untouched checkpoint through the same inference on the same crop as the fold model',
               verify_area=area, scored=('the labelled pixels of each site inside ' + area) if area else
               'every labelled pixel of each site')
    pooled = {k: ([], []) for k in ('base', 'finetuned', 'brightness')}
    tiles = []
    base = None
    for s in summary['sites']:
        if s['scroll'] != scroll or not s.get('verify', True):
            continue
        sid, reg = s['site'], regs[s['region']]
        mp = out / ('fold_all' if s.get('no_train') else f'fold_{sid}') / 'model.pth'   # 'all' never saw a held-out area
        if not mp.exists():
            log(f'{scroll} site {sid}: no {"model of the labels off the held-out area" if s.get("no_train") else "fold model"}'
                ' (its training set lacked ink or background), not scored')
            continue
        L = labels[reg['name']]
        sel = (L['site'] == sid) & (L['pos'] | L['neg']) & (L['aoi'] if 'aoi' in L else True)
        if not sel.any():
            log(f'{scroll} site {sid}: no labelled pixel inside {area}, not scored')
            continue
        ys, xs = np.nonzero(sel)
        y = L['pos'][ys, xs]
        x0, y0 = max(0, int(xs.min()) - 48), max(0, int(ys.min()) - 48)
        x1, y1 = min(reg['width'], int(xs.max()) + 49), min(reg['height'], int(ys.max()) + 49)
        vol, rect = open_volume(reg), [x0, y0, x1, y1]
        ft, _, _ = F.load_model(mp, dev)
        ft.eval()
        pf_img = predict_crop(ft, vol, reg['fragments'], rect, dev)
        del ft
        torch.cuda.empty_cache()
        if base is None:
            base, _, _ = F.load_model(base_checkpoint(scroll), dev)
            base.eval()
        base_img = predict_crop(base, vol, reg['fragments'], rect, dev)
        on = np.asarray(Image.open(reg['path'] / 'valid.png'))[y0:y1, x0:x1] > 0      # the maps' surface mask
        base_img[~on], pf_img[~on] = 0, 0
        pb, pf = base_img[ys - y0, xs - x0], pf_img[ys - y0, xs - x0]
        stack = LS.open_line(reg['path'])                  # a stack.npy, or a windowed pack's sheet volume
        br = brightness(stack, reg['centre'], ys, xs, L['depth'][ys, xs])
        r = dict(region=reg['name'], base=F.scores(pb, y), finetuned=F.scores(pf, y),
                 brightness=dict(auc=F.auc(br, y), ap=F.average_precision(br, y)), model=mp.parent.name)
        res['sites'][str(sid)] = r
        for k, v in (('base', pb), ('finetuned', pf), ('brightness', br)):
            pooled[k][0].append(v)
            pooled[k][1].append(y)
        np.savez_compressed(out / f'eval_site{sid}.npz', base=pb, finetuned=pf, brightness=br, ink=y)
        log(f"{scroll} site {sid} ({reg['name']}): ink {int(y.sum())} bg {int((~y).sum())} | "
            f"AUC base {r['base']['auc']:.3f} -> ft {r['finetuned']['auc']:.3f} | brightness {r['brightness']['auc']:.3f}")
        tiles.append(site_tile(reg, sid, [x0, y0, x1, y1], base_img, pf_img, sel, L, r))
    if pooled['base'][0]:
        yy = np.concatenate(pooled['base'][1])
        res['pooled'] = {k: F.scores(np.concatenate(pooled[k][0]), yy) for k in ('base', 'finetuned')}
        bv = np.concatenate(pooled['brightness'][0])
        res['pooled']['brightness'] = dict(auc=F.auc(bv, yy), ap=F.average_precision(bv, yy))
        b, f, c = res['pooled']['base'], res['pooled']['finetuned'], res['pooled']['brightness']
        log(f"{scroll} POOLED held-out: AUC base {b['auc']:.3f} -> ft {f['auc']:.3f} (brightness {c['auc']:.3f}) | "
            f"AP {b['ap']:.3f} -> {f['ap']:.3f} | bal.acc {b['balanced_accuracy']:.3f} -> {f['balanced_accuracy']:.3f}")
        H.write(out / 'controls.json', dict(pooled=dict(view_max=res['pooled']['brightness'])))
    elif area and not any(s['scroll'] == scroll and s.get('verify') for s in summary['sites']):
        log(f'{scroll}: no held-out score: no labels inside {area} yet (paint there to verify; labels anywhere '
            'else still train)')
    else:
        log(f'{scroll}: no held-out score: needs at least two sites on this scroll (strokes more than ~300 px '
            'apart), each fold with ink and background left to train on')
    del base
    torch.cuda.empty_cache()
    H.write(out / 'eval.json', res)
    if tiles:
        wmax = max(t.width for t in tiles)
        fig = Image.new('RGB', (wmax, sum(t.height for t in tiles) + 6 * (len(tiles) - 1)), (0, 0, 0))
        yy_ = 0
        for t in tiles:
            fig.paste(t, (0, yy_))
            yy_ += t.height + 6
        if fig.width > 3000:
            fig = fig.resize((3000, round(fig.height * 3000 / fig.width)), Image.LANCZOS)
        fig.save(out / 'heldout_sites.png')
    return res


def site_tile(reg, sid, rect, base_img, ft_img, sel, L, r):
    """One held-out site: CT (the TIFF view) | base | its fold model, labels outlined (ink red, background cyan)."""
    x0, y0, x1, y1 = rect
    ct = tifffile.imread(reg['path'] / 'sheet_ct.tif')[y0:y1, x0:x1].astype(np.float32)
    v = ct[ct > 0]
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0, 255)
    pos, neg = (L['pos'] & sel)[y0:y1, x0:x1], (L['neg'] & sel)[y0:y1, x0:x1]
    edge = pos & ~ndimage.binary_erosion(pos, iterations=2)
    panels = []
    for title, img in (('CT', stretch(ct, lo, hi)), (f"base AUC {r['base']['auc']:.3f}", stretch(base_img, .25, .75)),
                       (f"held-out fine-tune AUC {r['finetuned']['auc']:.3f}", stretch(ft_img, .25, .75))):
        rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
        rgb[neg] = rgb[neg] * 0.75 + np.array((40, 210, 255)) * 0.25
        rgb[edge] = (255, 40, 60)
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        ImageDraw.Draw(im).text((4, 4), f"site {sid} {reg['name']}: {title}", fill=(255, 255, 0))
        panels.append(im)
    out = Image.new('RGB', (sum(p.width for p in panels) + 12, panels[0].height), (0, 0, 0))
    for i, p in enumerate(panels):
        out.paste(p, (i * (p.width + 6), 0))
    return out


# -------------------------------------------------------------------------------------------------------- maps
def run_maps(ws, run_dir, scroll, only=None, source_stamps=None):
    """The scroll's 'all' model over its verification area (over all its regions without one), for eyes: the
    explorer's 'fine-tuned, latest run' overlay. A map is region-sized and 0 outside the area; it carries the run
    id, and its region names the scroll."""
    import torch
    import ink_evidence as evidence
    mp = run_dir / scroll / 'fold_all' / 'model.pth'
    if not mp.exists():
        return
    dev = gpu()
    model, _, _ = F.load_model(mp, dev)
    model.eval()
    model_sha = evidence.sha256(mp)
    # A staged publisher may already have stamped these inputs before inference.
    source_stamps = {} if source_stamps is None else source_stamps
    areas = verify_areas(ws)
    regs = ws_regions(ws)
    summary = H.read(run_dir / 'labels.json') if (run_dir / 'labels.json').exists() else None
    sheets = painted_sheets(summary, regs) if summary else None
    for reg in regs:
        if scroll_of(reg) != scroll:
            continue
        if only is not None and reg['name'] not in only:
            continue
        if sheets is not None and reg.get('sheet') not in sheets:
            log(f"map {reg['name']}: none -- nothing is painted on its sheet {reg.get('sheet')} (a fresh line on a "
                'painted sheet still gets one)')
            continue
        rects = verify_rects(reg, areas)
        if rects == []:
            continue                                  # the scroll's area misses this region: no map
        t0 = time.time()
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        vol = open_volume(reg)
        bad = replay_bad(ws / 'labels', reg['name'], valid.shape)
        source_path = str(TE.local_path(reg['zarr']))
        if source_path not in source_stamps:
            source_stamps[source_path] = evidence.volume_stamp(source_path)
        input_valid = valid
        nbad = int(bad.sum())
        if nbad:
            vol = BadZeroed(vol, *bad_source_pixels(reg['fragments'], bad))
            valid = valid & ~bad
        if nbad:
            log(f"{reg['name']}: {nbad:,} bad px: zeroed in the input, 0 on the map")
        prob = np.zeros((reg['height'], reg['width']), np.float32)
        for x0, y0, x1, y1 in rects or [[0, 0, reg['width'], reg['height']]]:
            prob[y0:y1, x0:x1] = predict_crop(model, vol, reg['fragments'], [x0, y0, x1, y1], dev)
        path = reg['path'] / 'ft_maps' / f"{reg['name']}_k+00_ftall-{run_dir.name}_{MAP_TAG}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_map(path, prob, valid)
        evidence.write_map_evidence(path, reg, rects or [[0, 0, reg['width'], reg['height']]], input_valid, bad,
                                    mp, model_sha, source_stamps[source_path])
        seen = valid & area_mask(reg, areas)
        base_p = reg['path'] / 'base_prob.npy'
        base = np.load(base_p, mmap_mode='r') if base_p.exists() else None
        log(f"map {path.name}{' (' + area_name(scroll, areas) + ' only)' if rects else ''}: {time.time() - t0:.0f}s; "
            "share >= .5: base "
            + (f"{100 * float((base[seen] >= .5).mean()):.1f}%" if base is not None else '(not built yet)')
            + f" -> tuned {100 * float((prob[seen] >= .5).mean()):.1f}%")
    del model
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------------------- runs
def runs(ws):
    return sorted(p.name for p in (ws / 'finetune').glob('r[0-9][0-9]') if p.is_dir())


def new_run(ws):
    """The next rNN, numbered past every run the workspace ever had, removed ones included (finetune/removed/*/runs/,
    the explorer's 'Remove all runs'), so a number never names two different runs."""
    removed = [p.name for p in (ws / 'finetune' / 'removed').glob('*/runs/r[0-9][0-9]') if p.is_dir()]
    run = f"r{1 + max([int(r[1:]) for r in runs(ws) + removed] or [0]):02d}"
    snap = ws / 'finetune' / run / 'labels_snapshot'
    snap.mkdir(parents=True)
    for p in sorted((ws / 'labels').iterdir()):
        if p.suffix in ('.jsonl', '.png') and '.part' not in p.name:
            shutil.copy2(p, snap / p.name)
    return ws / 'finetune' / run


def set_status(run_dir, stage, **kw):
    st = run_dir / 'status.json'
    cur = H.read(st) if st.exists() else dict(run=run_dir.name, started_utc=H.now(), done=False)
    cur.update(stage=stage, updated_utc=H.now(), **kw)
    H.write(st, cur)


def run(ws, only=None):
    """A new run on the labels as they are now: every scroll with ink, or only scroll `only` (the explorer's Retrain
    passes the scroll on screen: user 2026-09-29, "if I am currently on pherc211, assume I only want to annotate
    pherc 211")."""
    run_dir = new_run(ws)
    H.write(run_dir / 'recipe.json', dict(recipe=recipe(ws), anchor_weight=RECIPES[recipe(ws)], pinned_utc=H.now(),
                                          **({'robust': workspace_robust(ws)} if workspace_robust(ws) else {}),
                                          **workspace_mask_options(ws),
                                          only_scroll=only))
    log(f"new run {run_dir.name} ({only or 'every scroll'}): recipe {recipe(ws, run_dir)}; labels "
        f'{sorted(p.name for p in (run_dir / "labels_snapshot").iterdir())}')
    try:
        set_status(run_dir, 'labels', only_scroll=only)
        summary = build_labels(ws, run_dir, only)
        labels = load_labels(ws, run_dir)
        plan = scroll_plan(summary)
        set_status(run_dir, 'planned', scrolls=[s for s, _ in plan],
                   verify={s: summary['scrolls'][s]['verify_area'] for s, _ in plan})
        log('one model per scroll: ' + '; '.join(
            f"{s} ({len(sites)} of {len(summary['scrolls'][s]['sites'])} sites held out"
            + (f" in {summary['scrolls'][s]['verify_area']})" if summary['scrolls'][s]['verify_area'] else ')')
            for s, sites in plan))
        for scroll, sites in plan:
            for i, s in enumerate(sites, 1):
                set_status(run_dir, f'{scroll}: fold {i} of {len(sites)}')
                train(ws, run_dir, labels, str(s), scroll)
            held = summary['scrolls'][scroll].get('no_train_area')
            set_status(run_dir, f'{scroll}: model on all its labels' + (f' off {held}' if held else ''))
            train(ws, run_dir, labels, 'all', scroll)              # first: it scores the held-out-area sites
            set_status(run_dir, f'{scroll}: held-out evaluation')
            evaluate(ws, run_dir, labels, summary, scroll)
            set_status(run_dir, f'{scroll}: maps')
            run_maps(ws, run_dir, scroll)
        set_status(run_dir, 'done', done=True, finished_utc=H.now(), scrolls=[s for s, _ in plan])
    except BaseException as e:
        set_status(run_dir, 'failed', done=True, error=f'{type(e).__name__}: {e}', finished_utc=H.now())
        raise


# ----------------------------------------------------------------------------------------------------- selftest
def selftest():
    import selftest_scratch as SS
    # test-time augmentation per model family (2026-10-07): the four flips for koine models, the eight D4 ops for
    # a model declaring tta 'd4' (inkcx); every op inverts exactly
    import torch

    class _D4:
        tta = 'd4'

    class _Koine:
        pass
    _t = torch.randn(2, 1, 17, 16, 16)
    try:
        import inkcx_aug  # noqa: F401  -- the discontinued inkcx lane's module: present on SPICYBOY, not in the commits
        _d4 = tta_ops(_D4())
    except ModuleNotFoundError:
        _d4 = []
        print('tta: no inkcx_aug module here, the D4 family untested (the reader-v2 flips do not need it)', flush=True)
    assert len(tta_ops(_Koine())) == len(TTA) == 4 and len(_d4) in (0, 8)
    for _fwd, _inv in _d4 + tta_ops(_Koine()):
        assert torch.equal(_inv(_fwd(_t)), _t)
    assert torch.equal(tta_ops(_Koine())[3][0](_t), torch.flip(_t, (-2, -1)))      # the fourth flip is both axes
    # strip-ledger mapping on a synthetic page: margin 5, two lines, three fragments
    led = dict(margin=5, line_fields=['dy', 'h', 'tray'], line_list=[[5, 10, 0], [20, 8, 0]],
               fragment_fields=['piece', 'line', 'sx0', 'sx1', 'sy0', 'sy1', 'dx'],
               fragment_list=[[0, 0, 100, 120, 3, 13, 0], [1, 0, 150, 160, 0, 7, 25], [2, 1, 300, 330, 1, 9, 2]])
    box = (8, 6, 30, 20)                                     # page x 8..38, y 6..26
    frs = fragments(led, box)
    assert [f['piece'] for f in frs] == [0, 1, 2], frs
    assert frs[0]['page'] == [8, 6, 25, 15] and frs[0]['source'] == [103, 4, 120, 13], frs[0]
    assert frs[1]['page'] == [30, 6, 38, 12] and frs[1]['source'] == [150, 1, 158, 7], frs[1]
    assert frs[2]['page'] == [8, 20, 37, 26] and frs[2]['source'] == [301, 1, 330, 7], frs[2]
    src = np.arange(20 * 400, dtype=np.int32).reshape(20, 400)
    crop = to_crop(src, frs, 30, 20)
    fid, sx, sy = pixel_maps(frs, 30, 20)
    on = fid >= 0
    assert np.array_equal(crop[on], src[sy[on], sx[on]]) and (crop[~on] == 0).all()
    # the rule itself: page (x, y) in fragment f shows (f.sx0 + x - margin - f.dx, f.sy0 + y - l.dy)
    for f_, (px, py) in ((0, (12, 9)), (1, (33, 7)), (2, (20, 24))):
        p, l, sx0, _, sy0, _, dx = led['fragment_list'][f_]
        assert (sx[py - 6, px - 8], sy[py - 6, px - 8]) == (sx0 + px - 5 - dx, sy0 + py - led['line_list'][l][0])
    # patch plans cover every span, down to a one-pixel sliver
    for lo, hi, n in ((0, 1776, 1776), (500, 700, 1776), (0, 100, 1776), (1700, 1776, 1776), (900, 901, 1776),
                      (0, 1, 1776), (1775, 1776, 1776), (40, 90, 1776)):
        o = origins(lo, hi, n)
        cov = np.zeros(n, bool)
        for a in o:
            cov[a:a + PATCH] = True
        assert cov[lo:hi].all() and o[0] >= 0 and o[-1] + PATCH <= n, (lo, hi, o)
    # column blocks: predict_blocked == one whole-span predict (a stub net with 9x9 spatial context, so patch edges
    # matter); the old way -- each block an independent span -- differs at the seams (the 2026-10-06 2,048-px seams)
    import torch

    class _Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(7)
            self.k = torch.nn.Parameter(torch.randn(1, 1, 9, 9, generator=g) * 0.05, requires_grad=False)

        def forward(self, x):                                        # (B, 1, Z, h, w) -> (B, 1, h, w)
            return torch.nn.functional.conv2d(x.mean(dim=2), self.k, padding=4)

    rng = np.random.default_rng(3)
    vol_t = rng.integers(1, 255, size=(21, 200, 650), dtype=np.uint8)
    vol_t[:, :, 600:] = 0                                            # an empty tail: skipped patches
    cpu = torch.device('cpu')
    whole = predict(_Stub(), vol_t, 10, 190, 0, 650, cpu)
    blocked = predict_blocked(_Stub(), vol_t, 10, 190, 0, 650, cpu, block=192)
    assert whole.shape == blocked.shape and np.abs(whole - blocked).max() < 1e-5, np.abs(whole - blocked).max()
    # 2026-10-25: block_cols narrows the block for tall sources; any width gives the whole-span map
    assert block_cols(100) == 2048 and block_cols(16384) == 2048 and block_cols(42027) == 798
    assert block_cols(10 ** 9) == 256 and block_cols(0) == 2048
    narrow = predict_blocked(_Stub(), vol_t, 10, 190, 0, 650, cpu, block=97)
    assert np.abs(whole - narrow).max() < 1e-5, np.abs(whole - narrow).max()
    # 2026-10-12: patch_prob runs ink_fast_infer; patch_prob_reference is the old loop -- the same maps on the CPU
    global INFER_IMPL
    impl, INFER_IMPL = INFER_IMPL, 'reference'
    try:
        old_loop = predict(_Stub(), vol_t, 10, 190, 0, 650, cpu)
    finally:
        INFER_IMPL = impl
    assert impl == 'reference' or np.abs(whole - old_loop).max() < 1e-5, ('patch_prob (ink_fast_infer) vs '
                                                                           'patch_prob_reference', impl)
    # 2026-10-12 turn conditioning: a model declaring turn_mask reads masked blocks; an already masked view is not
    # masked twice; an undeclared model reads the block unchanged; a tune's windows are masked once
    import turnmask as TMK
    col = np.full(21, 120.0)
    col[12:15], col[15:], col[9] = 60.0, 125.0, 140.0                 # our sheet, the gap, the next inner turn
    vm = np.repeat(np.repeat(col[:, None, None], 140, 1), 140, 2).astype(np.uint8)
    seen = {}

    class _Rec(_Stub):
        def forward(self, x):
            seen.setdefault('x', x.detach().clone())
            return super().forward(x)
    rec = _Rec()
    rec.turn_mask = TMK.declaration(dict(MODE='cap2'))
    legacy_tm = dict(module='scripts/ink/turnmask.py', kc='surface layer (10 of 21)',
                     params=dict(HALF=10, MIN_GAP=25.0, MIN_GAP_OUT=60.0, MIN_RISE=25.0, MIN_RISE_FRAC=0.5, KEEP_IN=3,
                                 OUT_TROUGH_MIN=5, NOISE=4.0, CAP_IN=6, MODE='cap2'))      # TM3's own (era) declaration
    rec_l = _Rec()
    rec_l.turn_mask = legacy_tm
    assert np.array_equal(turn_conditioned(rec_l, vm, vm.copy()), turn_conditioned(rec, vm, vm.copy())), 'TM3 shim'
    up = turn_declaration(dict(turn_mask=legacy_tm))
    assert up['schema'] == TMK.SCHEMA and set(up['params']) == set(TMK.DEFAULTS) and turn_declaration({}) is None
    # an origin: the fill noise follows the voxel's position (a block read whole == read in two parts)
    whole_h = turn_conditioned(rec, vm, vm.copy(), origin=(50, 60))
    part_h = turn_conditioned(rec, vm, vm[:, 70:].copy(), origin=(120, 60))
    assert np.array_equal(whole_h[:, 70:], part_h) and not np.array_equal(whole_h, turn_conditioned(rec, vm, vm.copy()))
    blk = turn_conditioned(rec, vm, vm.copy())
    _, other = TMK.turn_mask(vm, 10, params=dict(MODE='cap2'))
    inner = other.copy()
    inner[:11] = False                                                # the inner side's fill = the inner gap's level
    assert other[15:].all() and np.allclose(blk[inner], 60.0, atol=25) and np.array_equal(blk[~other], vm[~other].astype(np.float32))
    tv = TMK.TurnMasked(vm, params=dict(MODE='cap2'))
    assert np.array_equal(turn_conditioned(rec, tv, tv[:, 0:140, 0:140]), tv[:, 0:140, 0:140]), 'masked twice'
    assert turn_conditioned(_Stub(), vm, vm) is vm, 'an undeclared model must read the block unchanged'
    predict(rec, vm, 6, 134, 6, 134, cpu)
    assert float(seen['x'][0, 0, -1].std()) < 10.0, 'the masked layers reached the net as the gap fill'

    class _W:
        pass
    w_ = _W()
    w_.vol = vm.copy()
    turn_mask_windows([w_], rec.turn_mask)
    first = w_.vol.copy()
    turn_mask_windows([w_], rec.turn_mask)
    assert w_.turn_masked and np.array_equal(first, w_.vol) and (np.abs(first[15:].astype(int) - 60) < 25).all()
    old = np.concatenate([predict(_Stub(), vol_t, 10, 190, a, min(650, a + 192), cpu) for a in range(0, 650, 192)], 1)
    assert np.abs(whole - old)[:, 150:600].max() > 1e-3, 'the seam test lost its sensitivity'
    rev_w = predict(_Stub(), vol_t, 10, 190, 0, 650, cpu, reverse=True)
    rev_b = predict_blocked(_Stub(), vol_t, 10, 190, 0, 650, cpu, reverse=True, block=192)
    assert np.abs(rev_w - rev_b).max() < 1e-5
    # replay + labels: two ink strokes 600 px apart, a not-ink stroke near the second, erasing part of the first
    # a fresh folder per run under <repo>/selftest/ (2026-10-13: the fixed %TEMP%\readerv2_annotate_selftest made two
    # concurrent selftests delete each other's files); removed below once this part has passed, kept on a failure
    import selftest_scratch as SS
    tmp = SS.make('readerv2_annotate')
    ed = [dict(cls='letter', erase=False, radius=4, pts=[[100, 100], [140, 100]], view=dict(f='sheet', k=5)),
          dict(cls='letter', erase=False, radius=4, pts=[[700, 100], [720, 110]], view=dict(f='raw', k=3)),
          dict(cls='notink', erase=False, radius=6, pts=[[760, 160]], view=dict(f='raw', k=3)),
          dict(cls='ink', erase=True, radius=3, pts=[[140, 100]], view=dict(f='sheet', k=0))]
    (tmp / 'T_edits.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in ed), encoding='utf-8')
    cls, depth, stroke, _ = replay(tmp, 'T', (300, 900))
    assert cls[100, 100] == 4 and cls[100, 140] == 0 and cls[160, 760] == 2 and depth[100, 100] == 0
    assert depth[105, 710] == 3 and stroke[100, 120] == 0 and stroke[160, 760] == 2
    valid = np.ones((300, 900), bool)
    valid[:, 850:] = False
    pos, neg, dep, comp, n = label_region(cls, depth, valid)
    assert n == 2 and comp[100, 100] != comp[105, 710] and comp[160, 760] == comp[105, 710], n
    d_ring = neg & (cls == 0)
    assert d_ring.any() and not (d_ring & ~valid).any() and dep[100, 100 - 30] == 0 and dep[110, 750] == 3
    ink_d = ndimage.distance_transform_edt(~pos)
    assert (ink_d[d_ring] >= RING_PX[0]).all() and (ink_d[d_ring] <= RING_PX[1]).all()
    # folds drop the held-out site and a buffer around it
    L = dict(pos=pos, neg=neg, site=comp.astype(np.int16))
    lab = fold_mask(L, str(int(comp[100, 100])))
    assert (lab[80:120, 60:160] == -1).all() and (lab[pos & (comp == comp[105, 710])] == 1).all()
    # sampling returns labelled patches with the 17-layer jitter inside the 21-layer volume
    vol = np.random.default_rng(0).integers(0, 255, (21, 300, 900), dtype=np.uint8)
    lab = fold_mask(L, 'all')
    yy, xx = np.nonzero(lab >= 0)
    wins = [Window(vol, 0, 300, 0, 900, yy, xx, lab[yy, xx])]
    assert len(wins[0].pos) == int(pos.sum()) and len(wins[0].neg) == int(neg.sum())
    # a held-out piece inside a window (2026-10-03, never train on the dragon): zeroed in every layer, no label left
    # there, the caller's volume untouched
    wb = Window(vol, 0, 300, 0, 900, yy, xx, lab[yy, xx])
    nb = wb.blank([[100, 50, 300, 120], [880, 290, 990, 400]])
    assert nb == 200 * 70 + 20 * 10 and not wb.vol[:, 50:120, 100:300].any() and (wb.lab[50:120, 100:300] == -1).all()
    assert vol[:, 50:120, 100:300].any() and wb.vol[:, :50].any()
    assert len(wb.pos) == int((wb.lab == 1).sum()) and len(wb.neg) == int((wb.lab == 0).sum())
    xb, yb = sample_batch(wins, np.random.default_rng(1))
    assert xb.shape == (BATCH, 17, PATCH, PATCH) and (yb >= 0).any() and (yb == 1).any()
    # brightness control = max +-4 layers about the painted depth
    st = np.zeros((21, 4, 4), np.uint8)
    st[10 + 3 + 4, 1, 1] = 200
    st[10 + 3 + 5, 1, 2] = 250                               # one layer beyond the band
    b = brightness(st, 10, np.array([1, 1]), np.array([1, 2]), np.array([3, 3]))
    assert b.tolist() == [200.0, 0.0], b
    # one model per scroll: a region's scroll, the run plan, and training windows that never cross scrolls, on a
    # two-scroll workspace (scroll A: two sites, scroll B: one) with its own small volumes
    assert scroll_of(dict(box='PHerc0343_c')) == 'PHerc0343' and scroll_of(dict(box='PHerc0211')) == 'PHerc0211'
    assert scroll_of(dict(box='PHerc0343_c', scroll='PHerc0343')) == 'PHerc0343'
    ws = tmp / 'ws'
    rng = np.random.default_rng(2)
    vols = {}
    for name, box, sx0, sheet_t, pbox_t in (('A_rows', 'PHercA', 40, 'SA', [1000, 500, 700, 200]),
                                            ('B_tip', 'PHercB_c', 90, 'SB', [0, 0, 700, 200])):
        d = ws / 'regions' / name
        (d / 'ft_maps').mkdir(parents=True)                  # as build_region makes it
        z = zarr.open(str(d / 'layers.zarr'), mode='w', shape=(21, 300, 900), chunks=(21, 128, 128), dtype='u1')
        vols[name] = rng.integers(1, 255, (21, 300, 900), dtype=np.uint8)
        z[:] = vols[name]
        valid_t = np.full((200, 700), 255, np.uint8)
        valid_t[:, 690:] = 0                                 # an off-surface strip: the maps and site figures are 0 there
        Image.fromarray(valid_t).save(d / 'valid.png')
        frs_r = [dict(piece=0, line=0, page=[0, 0, 700, 200], crop=[0, 0, 700, 200], source=[sx0, 50, sx0 + 700, 250])]
        np.save(d / 'stack.npy', to_crop(vols[name], frs_r, 700, 200))
        tifffile.imwrite(d / 'sheet_ct.tif', to_crop(vols[name][10], frs_r, 700, 200))
        H.write(d / 'region.json', dict(name=name, box=box, width=700, height=200, depth=21, centre=10,
                                        zarr=str(d / 'layers.zarr'), fragments=frs_r, sheet=sheet_t, page_box=pbox_t))
    H.write(ws / 'workspace.json', dict(regions=[dict(name='A_rows', dir='regions/A_rows', box='PHercA'),
                                                 dict(name='B_tip', dir='regions/B_tip', box='PHercB_c')],
                                        verify_areas=[]))
    (ws / 'labels').mkdir()

    def ink_stroke(x, y):
        # These fixtures exercise positive AND derived-background sampling.
        return json.dumps(dict(cls='letter', erase=False, radius=4, pts=[[x, y], [x + 40, y]], view=dict(f='sheet'))) + '\n'
    (ws / 'labels' / 'A_rows_edits.jsonl').write_text(ink_stroke(60, 100) + ink_stroke(560, 100), encoding='utf-8')
    (ws / 'labels' / 'B_tip_edits.jsonl').write_text(ink_stroke(300, 90), encoding='utf-8')
    rd = new_run(ws)
    summ = build_labels(ws, rd)
    plan = scroll_plan(summ)
    assert [(s, len(v)) for s, v in plan] == [('PHercA', 2), ('PHercB', 1)], plan
    assert {x['region']: x['scroll'] for x in summ['sites']} == {'A_rows': 'PHercA', 'B_tip': 'PHercB'}
    assert summ['scrolls']['PHercB']['regions'] == ['B_tip'] and summ['scrolls']['PHercA']['sites'] == plan[0][1]
    labs = load_labels(ws, rd)
    for (s, reg), sx0 in zip((('PHercA', 'A_rows'), ('PHercB', 'B_tip')), (40, 90)):
        wins = training_windows(ws, labs, 'all', s)
        assert len(wins) == 1 and len(wins[0].pos) == int(labs[reg]['pos'].sum()) > 0, s
        assert len(wins[0].neg) == int(labs[reg]['neg'].sum()) > 0, s
        ys, xs = np.nonzero(labs[reg]['pos'] | labs[reg]['neg'])     # crop px -> source px: +50 rows, +sx0 cols
        r0, r1 = max(0, ys.min() + 50 - PATCH), min(300, ys.max() + 50 + PATCH + 1)
        c0, c1 = max(0, xs.min() + sx0 - PATCH), min(900, xs.max() + sx0 + PATCH + 1)
        assert np.array_equal(wins[0].vol, vols[reg][:, r0:r1, c0:c1]), s          # its own scroll's volume
    held = training_windows(ws, labs, str(plan[0][1][0]), 'PHercA')
    assert 0 < sum(len(w.pos) for w in held) < int(labs['A_rows']['pos'].sum())     # the held-out site left out
    assert scroll_plan(dict(summ, scrolls={**summ['scrolls'], 'PHercC': dict(ink_px=0)})) == plan   # no ink, no model
    (ws / 'finetune' / 'removed' / '20260929T000000Z' / 'runs' / 'r07').mkdir(parents=True)    # 'Remove all runs'
    assert rd.name == 'r01' and new_run(ws).name == 'r08'          # numbers continue past removed runs
    # a whole run on regions with NO base map (2026-09-29: r02 and r03 were refused while `basemaps` was still
    # building the labelled lines): the held-out base arm is the untouched checkpoint on the fold's own crop, so a
    # fold model holding the base's weights must score exactly like it
    import torch
    bm, bm_payload, _ = F.load_model(base_checkpoint(), torch.device('cpu'))

    def base_weights_fold(ws_, run_dir, labels_, fold, scroll):      # train()'s skip rule, then the base's weights
        wins_ = training_windows(ws_, labels_, fold, scroll)
        if not sum(len(w.pos) for w in wins_) or not sum(len(w.neg) for w in wins_):
            return False
        (run_dir / scroll / f'fold_{fold}').mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=bm.model.state_dict(), config=bm_payload['config'], step=0,
                        turn_mask=bm_payload.get('turn_mask')),      # as train() saves it: a masked base's fold reads
                   run_dir / scroll / f'fold_{fold}' / 'model.pth')   # masked too
        return True
    real_train = globals()['train']
    globals()['train'] = base_weights_fold
    try:
        run(ws)
    finally:
        globals()['train'] = real_train
    rr = ws / 'finetune' / 'r09'
    st = H.read(rr / 'status.json')
    assert st['stage'] == 'done' and st['scrolls'] == ['PHercA', 'PHercB'], st
    assert not list((ws / 'regions').glob('*/base_prob.npy'))
    ev = H.read(rr / 'PHercA' / 'eval.json')
    assert sorted(ev['sites']) == ['1', '2'] and 'pooled' in ev, ev
    worst = 0.0
    for sid, r in ev['sites'].items():
        e = np.load(rr / 'PHercA' / f'eval_site{sid}.npz')
        worst = max(worst, float(np.abs(e['base'] - e['finetuned']).max()))
        assert abs(r['base']['auc'] - r['finetuned']['auc']) < 1e-6, (sid, r)
    assert worst < 1e-4, worst                                       # same weights, same crop, same inference
    assert 'pooled' not in H.read(rr / 'PHercB' / 'eval.json')      # one site: its fold had nothing to train on
    for name in ('A_rows', 'B_tip'):
        m = tifffile.imread(ws / 'regions' / name / 'ft_maps' / f'{name}_k+00_ftall-r09_{MAP_TAG}.tif')
        assert m.shape == (200, 700) and not m[:, 690:].any() and m[:, :690].any(), name
    print(f'a run without base maps: done; base arm == base-weight folds (max |dp| {worst:.1e}), maps written',
          flush=True)
    # one scroll, verified on its area only (user 2026-09-29: the scroll on screen trains alone; annotate anywhere,
    # verify only in the area): A_rows sits at page (1000, 500) of sheet SA, the area covers page x >= 1400, so
    # site 2 (strokes at x 560-600) verifies and site 1 (x 60-100) only trains
    areas_t = [dict(scroll='PHercA', name='the right box', sheet='SA', page_box=[1400, 500, 300, 200])]
    assert verify_rects(dict(box='PHercA', sheet='SA', page_box=[1000, 500, 700, 200]), areas_t) == [[400, 0, 700, 200]]
    assert verify_rects(dict(box='PHercA', sheet='SX', page_box=[1000, 500, 700, 200]), areas_t) == []   # other sheet
    assert verify_rects(dict(box='PHercA', source_box=[0, 0, 9, 9]), areas_t) == []                     # no page box
    assert verify_rects(dict(box='PHercB_c', sheet='SA', page_box=[1000, 500, 700, 200]), areas_t) is None  # no area
    assert scroll_plan(dict(scrolls={'A': dict(ink_px=5)}, sites=[dict(site=1, scroll='A', verify=False),
                                                                   dict(site=2, scroll='A', verify=True)])) == [('A', [2])]
    assert scroll_plan(dict(scrolls={'A': dict(ink_px=5)}, sites=[dict(site=1, scroll='A')])) == [('A', [1])]  # old runs
    H.write(ws / 'workspace.json', dict(H.read(ws / 'workspace.json'), verify_areas=areas_t))
    globals()['train'] = base_weights_fold
    try:
        run(ws, only='PHercA')
        try:
            run(ws, only='PHercZ')
            raise AssertionError('a scroll with no region must be refused')
        except SystemExit as e:
            assert 'PHercZ' in str(e), e
    finally:
        globals()['train'] = real_train
    r1 = ws / 'finetune' / 'r10'
    st = H.read(r1 / 'status.json')
    assert st['stage'] == 'done' and st['scrolls'] == ['PHercA'] and st['only_scroll'] == 'PHercA', st
    assert H.read(ws / 'finetune' / 'r11' / 'status.json')['stage'] == 'failed'
    lj = H.read(r1 / 'labels.json')
    assert list(lj['scrolls']) == ['PHercA'] and not (r1 / 'labels_B_tip.npz').exists(), lj['scrolls']
    assert [(s['site'], s['verify']) for s in lj['sites']] == [(1, False), (2, True)], lj['sites']
    assert lj['scrolls']['PHercA']['verify_sites'] == [2] and lj['scrolls']['PHercA']['verify_area'] == 'the right box'
    assert lj['regions']['A_rows']['verify_rects'] == [[400, 0, 700, 200]]
    assert (r1 / 'PHercA' / 'fold_2').exists() and not (r1 / 'PHercA' / 'fold_1').exists()   # site 1 never held out
    assert (r1 / 'PHercA' / 'fold_all').exists() and not (r1 / 'PHercB').exists()
    ev = H.read(r1 / 'PHercA' / 'eval.json')
    s2 = lj['sites'][1]
    assert sorted(ev['sites']) == ['2'] and ev['verify_area'] == 'the right box', ev
    n2 = ev['sites']['2']['base']
    assert (n2['n_ink'], n2['n_background']) == (s2['verify_ink'], s2['verify_background']) and n2['n_ink'] > 0, n2
    m = tifffile.imread(ws / 'regions' / 'A_rows' / 'ft_maps' / f'A_rows_k+00_ftall-r10_{MAP_TAG}.tif')
    assert not m[:, :400].any() and m[:, 400:690].any() and not m[:, 690:].any()           # the area only
    assert not (ws / 'regions' / 'B_tip' / 'ft_maps' / f'B_tip_k+00_ftall-r10_{MAP_TAG}.tif').exists()
    print('one scroll on screen, verified on its area: 1 of 2 sites held out, scored and mapped inside the area only',
          flush=True)
    # a held-out piece (user 2026-10-03: "when training models, we should only ever do annotation on the areas *not*
    # on the dragon"): A_rows as two pieces with the same pixels, piece 1 (crop x >= 350) held out. Its site never
    # trains -- no label on it or within BUFFER_PX of it on the sheet grid in any window -- takes no fold of its own,
    # and is scored by the 'all' model of the rest
    info_a = H.read(ws / 'regions' / 'A_rows' / 'region.json')
    info_a['fragments'] = [dict(piece=0, line=0, page=[0, 0, 350, 200], crop=[0, 0, 350, 200], source=[40, 50, 390, 250]),
                           dict(piece=1, line=0, page=[350, 0, 700, 200], crop=[350, 0, 700, 200],
                                source=[390, 50, 740, 250])]
    H.write(ws / 'regions' / 'A_rows' / 'region.json', info_a)
    hold_t = [dict(scroll='PHercA', name='the tail', box='PHercA', pieces=[1])]
    H.write(ws / 'workspace.json', dict(H.read(ws / 'workspace.json'), no_train_areas=hold_t))
    assert no_train_zones(ws, 'PHercA') == {'SA': [[390, 50, 740, 250]]} and no_train_zones(ws, 'PHercB') == {}
    globals()['train'] = base_weights_fold
    try:
        run(ws, only='PHercA')
    finally:
        globals()['train'] = real_train
    r12 = ws / 'finetune' / 'r12'
    st = H.read(r12 / 'status.json')
    assert st['stage'] == 'done' and st['scrolls'] == ['PHercA'], st
    lj = H.read(r12 / 'labels.json')
    assert [(s_['site'], s_['verify'], s_['no_train']) for s_ in lj['sites']] == [(1, False, False), (2, True, True)]
    assert lj['scrolls']['PHercA']['no_train_area'] == 'the tail' and scroll_plan(lj) == [('PHercA', [])]
    assert lj['regions']['A_rows']['no_train_rects'] == [[350, 0, 700, 200]]
    labs12 = load_labels(ws, r12)
    w12 = training_windows(ws, labs12, 'all', 'PHercA')
    kept = [w.c0 + px for w in w12 for px in np.concatenate([w.pos, w.neg])[:, 1]]
    assert kept and max(kept) < 390 - BUFFER_PX                     # nothing on the piece or within BUFFER_PX of it
    assert 0 < sum(len(w.pos) for w in w12) < int(labs12['A_rows']['pos'].sum())
    assert not (r12 / 'PHercA' / 'fold_2').exists() and (r12 / 'PHercA' / 'fold_all').exists()
    ev12 = H.read(r12 / 'PHercA' / 'eval.json')
    assert sorted(ev12['sites']) == ['2'] and ev12['sites']['2']['model'] == 'fold_all', ev12['sites']
    assert abs(ev12['sites']['2']['base']['auc'] - ev12['sites']['2']['finetuned']['auc']) < 1e-6   # base weights
    print("a held-out piece: never trains (labels, BUFFER_PX margin, window pixels), no fold of its own, scored by the "
          "model of the rest", flush=True)
    # workspace.json carries the areas (runs read them there) and each region's part of its scroll's area (the
    # explorer's outline): rects on a region it meets, [] on one it misses, nothing for a scroll without an area
    info_t = dict(width=700, height=200, depth=21, centre=10, note='', line=0)
    infos_t = [dict(info_t, name='L1', box='PHercA', scroll='PHercA', sheet='SA', page_box=[1000, 500, 700, 200]),
               dict(info_t, name='L2', box='PHercA', scroll='PHercA', sheet='SA', page_box=[0, 0, 700, 200]),
               dict(info_t, name='C1', box='PHercQ', scroll='PHercQ', sheet='SQ', page_box=None)]
    ws_t = tmp / 'ws_json'
    ws_t.mkdir()
    write_workspace(ws_t, dict(verify_areas=areas_t), [dict(name=i['name']) for i in infos_t], infos_t)
    wj = H.read(ws_t / 'workspace.json')
    assert wj['verify_areas'] == areas_t and verify_areas(ws_t) == areas_t
    assert [r.get('verify') for r in wj['regions']] == [dict(name='the right box', rects=[[400, 0, 700, 200]]),
                                                        dict(name='the right box', rects=[]), None], wj['regions']
    assert wj['base_model_label'] == 'reader-v2'                     # a config without a model label
    write_workspace(ws_t, dict(verify_areas=[], model=dict(label='G12k')), [], [])
    assert H.read(ws_t / 'workspace.json')['base_model_label'] == 'G12k'
    # switching the base (2026-10-03, reader-v2 -> G12k): a base map is the checkpoint's that made it; another
    # checkpoint's map leaves ft_maps (so it is never shown under the new base's name) for superseded_base/<hash>/,
    # and the new base gets its own reversed control id, carried through a catalogue refresh
    new_sha = 'ab' * 32
    assert base_made_by(dict(checks=dict(base_vs_published_bq_pearson=0.9))) == LEGACY_BASE_SHA256   # pre-10-03 map
    assert base_made_by(dict(checks={})) is None and base_made_by(dict(checks=dict(base_sha256=new_sha))) == new_sha
    assert base_reverse_ids(LEGACY_BASE_SHA256) == (REVERSE_ID, 'rv2_reverse')
    assert base_reverse_ids(new_sha) == ('base_reverse_abababababab',)
    rd_t = tmp / 'ws_base' / 'regions' / 'R1'
    (rd_t / 'ft_maps').mkdir(parents=True)
    (rd_t / 'maps').mkdir()
    np.save(rd_t / 'base_prob.npy', np.zeros((2, 2), np.float16))
    for n in ('R1_k+00_base_readerv2bq.tif', 'R1_k+00_ftall-r01_readerv2bq.tif'):
        (rd_t / 'ft_maps' / n).write_bytes(b'x')
    info_b = dict(name='R1', checks=dict(base_vs_published_bq_pearson=0.95, forward_share_ge_05=0.1, other=1))
    assert retire_base(rd_t, dict(info_b, checks=dict(base_sha256=LEGACY_BASE_SHA256)), LEGACY_BASE_SHA256) == []
    assert sorted(retire_base(rd_t, info_b, new_sha)) == ['R1_k+00_base_readerv2bq.tif', 'base_prob.npy']
    gone = rd_t / 'superseded_base' / LEGACY_BASE_SHA256[:12]
    assert (gone / 'base_prob.npy').exists() and (gone / 'R1_k+00_base_readerv2bq.tif').exists()
    assert [p.name for p in (rd_t / 'ft_maps').iterdir()] == ['R1_k+00_ftall-r01_readerv2bq.tif']   # runs stay
    assert info_b['checks'] == dict(other=1) and not (rd_t / 'base_prob.npy').exists()
    e = reverse_entry('R1', new_sha, 'G12k')
    assert e['id'] == 'base_reverse_abababababab' and e['label'].startswith('G12k, ') and e['checkpoint_sha256'] == new_sha
    assert reverse_entry('R1') == dict(id=REVERSE_ID, file=f'R1_{REVERSE_ID}.tif', group='region check',
                                       label='reader-v2, layer order reversed (built here: best quality + flips)',
                                       source='readerv2_annotate.py base_maps', scale='ink9um')
    (rd_t / 'maps' / e['file']).write_bytes(b'x')
    H.write(rd_t / 'maps' / 'catalog.json', [e, dict(e, id='base_reverse_000000000000', file='R1_missing.tif')])
    cat_w, _, _ = write_maps(dict(name='R1', box='PHercZ', sheet='SZ'), dict(experiment=str(tmp), ink_outs=str(tmp)),
                             rd_t, [], 2, 2, np.ones((2, 2), bool))
    assert cat_w == [e] and H.read(rd_t / 'maps' / 'catalog.json') == [e]     # kept while its file exists
    print('base switch: maps of another checkpoint retired, runs kept, the new base\'s reversed control carried',
          flush=True)
    del bm
    SS.remove(tmp)
    # Hecate overlays: a 9.6 um map of a source-grid window lands on the crop through the fragments (one fragment
    # inside the window, one outside it stays zero); a crop-grid map is resized straight onto the crop
    import tempfile
    with SS.scratch('readerv2_annotate') as td:
        ramp = (np.arange(10)[:, None] * 20 + np.arange(20)[None, :]).astype(np.uint8)
        Image.fromarray(ramp).save(Path(td) / 'h.png')
        rel = str(Path(td) / 'h.png')
        frs_t = [dict(crop=[2, 1, 12, 6], source=[105, 6, 115, 11]), dict(crop=[14, 0, 18, 3], source=[500, 0, 504, 3])]
        got = hecate_maps(dict(hecate=dict(png=rel, grid='source', window=[100, 5, 20, 10])), frs_t, 20, 8)
        assert len(got) == 1 and got[0][0] == 'hecate96' and 'hecate' in got[0][0]
        img = got[0][3]
        assert np.array_equal(img[1:6, 2:12], ramp[1:6, 5:15]) and img[0:3, 14:18].sum() == 0
        assert int(img.astype(np.int64).sum()) == int(ramp[1:6, 5:15].astype(np.int64).sum())
        got = hecate_maps(dict(hecate=dict(png=rel, reverse_png=rel, grid='crop')), [], 20, 10)
        assert [g[0] for g in got] == ['hecate96', 'hecate96_reverse'] and np.array_equal(got[0][3], ramp)
        # a crop-grid map carried to a page-grid one: identical on its own box, shifted by whole pixels elsewhere
        own = hecate_maps(dict(page_box=[40, 30, 20, 10], carried=[dict(name='OLD', page_box=[40, 30, 20, 10],
                                                                         hecate=dict(png=rel, grid='crop'))]), [], 20, 10)
        assert own[0][0] == 'hecate96' and np.array_equal(own[0][3], ramp) and 'OLD' in own[0][2]
        line = hecate_maps(dict(page_box=[35, 34, 30, 12], carried=[dict(name='OLD', page_box=[40, 30, 20, 10],
                                                                          hecate=dict(png=rel, grid='crop'))]), [], 30, 12)
        assert np.array_equal(line[0][3][0:6, 5:25], ramp[4:10, :]) and line[0][3][6:].sum() == 0
        assert line[0][3][:, :5].sum() == 0 and line[0][3][:, 25:].sum() == 0
        assert hecate_maps(dict(page_box=[0, 0, 30, 12], carried=[dict(name='OLD', page_box=[40, 30, 20, 10],
                                                                       hecate=dict(png=rel, grid='crop'))]), [], 30, 12) == []
    print('hecate overlays: window, crop and carried page grids map onto the crop', flush=True)
    # whole sheets: one region per strip-page line, tight to its fragments; every fragment in exactly one line
    cfg_t = dict(ink_outs='ink_outs', retired_regions=[dict(name='OLD', sheet='S', page_box=[8, 6, 30, 20],
                                                            region_check='rc', hecate=dict(png='h.png', grid='crop'))])
    lines_t = line_regions(dict(prefix='T', box='TB_c', sheet='S'), cfg_t, ledger=led)
    assert [s['name'] for s in lines_t] == ['T_line01', 'T_line02'] and [s['scroll'] for s in lines_t] == ['TB'] * 2
    assert lines_t[0]['page_box'] == [5, 5, 35, 10] and lines_t[1]['page_box'] == [7, 20, 30, 8], lines_t
    assert [len(s['carried']) for s in lines_t] == [1, 1] and lines_t[0]['carried'][0]['region_check'] == 'rc'
    got_f = [(f['piece'], f['source']) for s in lines_t for f in fragments(led, s['page_box'])]
    assert sorted(got_f) == sorted((f[0], [f[2], f[4], f[3], f[5]]) for f in led['fragment_list']), got_f
    assert [k[0] for k in region_maps_catalog(dict(lines_t[0], box='TB_c', sheet='S'), dict(
        experiment='x', ink_outs='x', region_checks=str(Path(tempfile.gettempdir()))))] == []   # no files: none listed
    assert v8in_label('v8in1447rev').endswith('(control)') and v8in_label('v8in1447rev').startswith(V8IN_LABELS['v8in1447'])
    # a sheet's on-screen turn (user 2026-10-03: PHerc0343's z runs bottom-to-top, its pages read upside down) goes
    # to every line and into workspace.json; a sheet without one and an unsupported turn are not carried
    turn = dict(rotate=180, note='scan z bottom-to-top')
    lines_v = line_regions(dict(prefix='T', box='TB_c', sheet='S', view=turn), cfg_t, ledger=led)
    assert [s['view'] for s in lines_v] == [turn, turn] and [s['view'] for s in lines_t] == [None, None]
    assert region_view(lines_v[0]) == turn and region_view(lines_t[0]) is None
    try:
        region_view(dict(name='X', view=dict(rotate=90)))
        raise AssertionError('a quarter turn was accepted')
    except SystemExit as e:
        assert 'rotate 90' in str(e), e
    with SS.scratch('readerv2_annotate') as td:
        info_v = [dict(name=s['name'], width=35, height=10, depth=21, centre=10, box='TB_c', scroll='TB', sheet='S',
                       page_box=s['page_box']) for s in lines_v]
        write_workspace(Path(td), dict(verify_areas=[]), lines_v[:1] + lines_t[1:], info_v)
        wr = H.read(Path(td) / 'workspace.json')['regions']
        assert wr[0]['view'] == turn and 'view' not in wr[1], wr
        # reading turns per vc piece (2026-10-03): on a scan whose z runs bottom-to-top, a team-handed piece whose
        # rows run +z reads upside down (rot180) and a mirror-handed one whose rows run -z reads left-right
        # reversed (flip_lr); the view turns 180 deg for the team area and the mirror part keeps a top-to-bottom
        # flip of its own; a sheet-grid window over both is cut at the piece's sheet columns
        exp_t = Path(td) / 'exp'
        tx = exp_t / 'boxes' / 'TB_c' / 'tb_c_tifxyz'
        tx.mkdir(parents=True)
        zt = np.zeros((25, 170), np.float32)
        zt[:, 103:121] = -np.arange(25, dtype=np.float32)[:, None]        # piece 0 (mirror): rows run -z
        zt[:, 150:159] = np.arange(25, dtype=np.float32)[:, None]         # piece 1 (team): rows run +z
        tifffile.imwrite(tx / 'z.tif', zt)
        tifffile.imwrite(tx / 'mask.tif', np.full(zt.shape, 255, np.uint8))
        H.write(exp_t / 'boxes' / 'TB_c' / 'tb_c_tifxyz_ledger.json', dict(
            piece_fields=['col0', 'col1', 'row0', 'row1', 'px_team', 'px_mirror', 'reflected'],
            pieces=[[104, 121, 1, 20, 0, 9, 1], [151, 159, 1, 10, 9, 0, 0]]))
        cfg_m = dict(experiment=str(exp_t), verify_areas=[])
        pt = piece_turns('TB_c', cfg_m, False)
        assert [(q['t'], q['dz_drow']) for q in pt] == [('flip_lr', -1.0), ('rot180', 1.0)], pt
        assert [q['t'] for q in piece_turns('TB_c', cfg_m, True)] == ['flip_ud', 'none']      # a top-to-bottom scan
        assert piece_turns('TX_c', cfg_m, False) is None                                         # no tifxyz grid
        frs_m = [dict(piece=0, crop=[8, 6, 25, 15], source=[103, 4, 120, 13]),
                 dict(piece=1, crop=[30, 6, 38, 12], source=[150, 1, 158, 7])]
        spec_m = dict(lines_t[0], z_top_to_bottom=False)
        got_v = region_view(spec_m, dict(box='TB_c', fragments=frs_m), cfg_m)
        assert got_v['rotate'] == 180 and got_v['pieces'] == [dict(piece=0, rect=[8, 6, 25, 15], t='flip_ud')], got_v
        win = region_view(spec_m, dict(box='TB_c', fragments=[dict(crop=[0, 0, 70, 10], source=[100, 0, 170, 10])]),
                          cfg_m)                                                   # a window over both pieces
        assert win['rotate'] == 180 and win['pieces'] == [dict(piece=None, rect=[3, 0, 21, 10], t='flip_ud')], win
        only_m = region_view(spec_m, dict(box='TB_c', fragments=frs_m[:1]), cfg_m)       # mirror-handed only
        assert only_m['rotate'] == 0 and only_m['pieces'] == [dict(piece=0, rect=[8, 6, 25, 15], t='flip_lr')], only_m
        assert region_view(dict(lines_t[0]), dict(box='TB_c', fragments=frs_m), cfg_m) is None   # z direction unknown
        assert all(TURN_NAMES[TURN_BITS[a] ^ TURN_BITS[b]] == c for a, b, c in (
            ('rot180', 'flip_lr', 'flip_ud'), ('rot180', 'flip_ud', 'flip_lr'), ('rot180', 'rot180', 'none'),
            ('flip_lr', 'flip_ud', 'rot180'), ('none', 'flip_lr', 'flip_lr')))
        write_workspace(Path(td), cfg_m, [spec_m], [dict(info_v[0], fragments=frs_m)])
        assert H.read(Path(td) / 'workspace.json')['regions'][0]['view'] == got_v
    # label migration: strokes of the old box [8, 6, 30, 20] (page) land on the two lines by whole-pixel shifts
    with SS.scratch('readerv2_annotate') as td:
        ws_t = Path(td)
        lab = ws_t / 'labels'
        lab.mkdir()
        old_ed = [dict(cls='ink', erase=False, radius=2, pts=[[3.25, 3.5], [12.75, 4.0]], view=dict(f='raw', k=2)),
                  dict(cls='notink', erase=False, radius=2, pts=[[10.5, 16.25], [16.0, 17.0]], view=dict(f='sheet')),
                  dict(cls='ink', erase=False, radius=1, pts=[[20.0, 11.0]], view=dict(f='sheet')),     # the gap
                  dict(cls='ink', erase=True, radius=1, pts=[[8.0, 3.75]], view=dict(f='sheet')),
                  dict(cls='unsure', erase=False, radius=3, pts=[[27.0, 1.0]], view=dict(f='sheet')),    # edge spill
                  dict(cls='notink', erase=False, radius=1, pts=[[24.0, 16.0]], view=dict(f='sheet'),      # drawn on
                       turns=[[22, 14, 28, 20, 'flip_ud']])]                                  # a turned box
        (lab / 'OLD_edits.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in old_ed), encoding='utf-8')
        cls_o, _, _, _ = replay(lab, 'OLD', (20, 30))
        for c, cid in CLASSES.items():
            Image.fromarray(((cls_o == cid) * 255).astype(np.uint8)).save(lab / f'OLD_{c}.png')
        rec = migrate_labels(ws_t, cfg_t, lines_t, stamp='T0')
        assert len(rec) == 1 and rec[0]['dropped_strokes'] == [2], rec
        assert rec[0]['lines']['T_line01']['strokes'] == 3 and rec[0]['lines']['T_line02']['strokes'] == 2, rec
        assert cls_o[18, 24] == CLASSES['notink'] and cls_o[15, 24] == 0              # replayed through its turn
        for name, (bx, by, bw, bh) in (('T_line01', (5, 5, 35, 10)), ('T_line02', (7, 20, 30, 8))):
            new = {c: np.asarray(Image.open(lab / f'{name}_{c}.png')) > 0 for c in CLASSES}
            cls_n, _, _, eds = replay(lab, name, (bh, bw))
            assert all(np.array_equal(new[c], cls_n == cid) for c, cid in CLASSES.items())      # saved == replayed
            assert all(e['view']['region'] == name and e['view']['migrated_from'] == 'OLD' for e in eds)
            assert [e['turns'] for e in eds if 'turns' in e] == ([[[23, 0, 29, 6, 'flip_ud']]] if name == 'T_line02'
                                                                  else [])         # moved with it by (1, -14)
            x0, y0, x1, y1 = max(8, bx), max(6, by), min(38, bx + bw), min(26, by + bh)
            for c, cid in CLASSES.items():                                                      # exact on the overlap
                assert np.array_equal(new[c][y0 - by:y1 - by, x0 - bx:x1 - bx], (cls_o == cid)[y0 - 6:y1 - 6, x0 - 8:x1 - 8])
            assert all(v['differ_from_old'] == 0 for c, v in rec[0]['lines'][name].items() if c in CLASSES)
        assert rec[0]['lines']['T_line01']['unsure']['spill'] > 0                    # the old box clipped the edge stroke
        assert rec[0]['old_px_not_on_any_line']['ink'] == int((cls_o == 1)[9:14, :].sum()) > 0   # the gap's pixels
        assert not (lab / 'OLD_edits.jsonl').exists() and (lab / 'migrated' / 'OLD_T0' / 'migration.json').exists()
        assert migrate_labels(ws_t, cfg_t, lines_t, stamp='T1') == []                # nothing left to move
        # adopting labels from a workspace on the same grids: logs copied, masks replayed (a stroke the other
        # server had not saved yet is recovered and counted), a region with other fragments is refused
        ws_b = ws_t / 'other'
        for w_, frs_b in ((ws_t, lines_t), (ws_b, lines_t)):
            regs = []
            for s in frs_b:
                bx, by, bw, bh = s['page_box']
                fr = [dict(f, crop=[f['page'][0] - bx, f['page'][1] - by, f['page'][2] - bx, f['page'][3] - by])
                      for f in fragments(led, s['page_box'])]
                if w_ is ws_b and s['name'] == 'T_line02':
                    fr[0] = dict(fr[0], source=[f + 1 for f in fr[0]['source']])      # not the same pixels
                (w_ / 'regions' / s['name']).mkdir(parents=True, exist_ok=True)
                H.write(w_ / 'regions' / s['name'] / 'region.json', dict(width=bw, height=bh, fragments=fr))
                regs.append(dict(name=s['name'], dir=f"regions/{s['name']}"))
            H.write(w_ / 'workspace.json', dict(regions=regs))
        with open(lab / 'T_line01_edits.jsonl', 'a', encoding='utf-8') as f:            # painted, masks not saved
            f.write(json.dumps(dict(cls='notink', erase=False, radius=2, pts=[[30.0, 5.0]], view={})) + '\n')
        got_a = adopt_labels(ws_t, ws_b, stamp='A0')
        assert list(got_a['regions']) == ['T_line01'] and 'same crop grid' in got_a['skipped']['T_line02'], got_a
        assert got_a['regions']['T_line01']['notink']['differ_from_their_saved'] > 0
        cls_b, _, _, _ = replay(ws_b / 'labels', 'T_line01', (10, 35))
        assert all(np.array_equal(np.asarray(Image.open(ws_b / 'labels' / f'T_line01_{c}.png')) > 0, cls_b == cid)
                   for c, cid in CLASSES.items())
        assert adopt_labels(ws_t, ws_b, stamp='A1')['skipped']['T_line01'] == 'already labelled here'
    # a render set without our CT bake: the reference view is the max over +-4 layers of the region's own volume;
    # no v8-in maps; a sheet overlay with nothing on a line's surface is not listed there
    with SS.scratch('readerv2_annotate') as td:
        td = Path(td)
        bdir = td / 'exp' / 'boxes' / 'PHercV'
        bdir.mkdir(parents=True)
        vol_v = np.random.default_rng(7).integers(0, 255, (21, 40, 90), dtype=np.uint8)
        zv = zarr.open(str(bdir / 'phercv_layers.zarr' / '0'), mode='w', shape=vol_v.shape, chunks=(21, 16, 16), dtype='u1')
        zv[:] = vol_v
        H.write(bdir / 'phercv_layers_report.json', dict(offset_vox=0.0, step_vox=1.0))
        mv = np.zeros((40, 90), np.uint8)
        mv[5:35, 10:80] = 255
        tifffile.imwrite(bdir / 'phercv_layers_mask.tif', mv)
        cfg_v = dict(experiment=str(td / 'exp'), ink_outs=str(td / 'outs'), ct_view='stack', v8in_outs=None)
        info_v, bq_v, valid_v = build_region(dict(name='V_box', box='PHercV', sheet='PHercV_s', source_box=[20, 3, 50, 30]),
                                             cfg_v, td / 'ws')
        ct_v = tifffile.imread(td / 'ws' / 'regions' / 'V_box' / 'sheet_ct.tif')
        want_v = vol_v[6:15, 3:33, 20:70].max(0)
        want_v[mv[3:33, 20:70] == 0] = 0
        assert np.array_equal(ct_v, want_v) and info_v['ct_view'] == 'stack' and bq_v is None
        assert H.read(td / 'ws' / 'regions' / 'V_box' / 'maps' / 'catalog.json') == []
        # a CT page that lands after the build (the set's own): a map refresh puts it in, no new stack
        ctf = (np.arange(40 * 90) % 251).astype(np.uint8).reshape(40, 90)
        (td / 'outs' / 'ct').mkdir(parents=True)
        tifffile.imwrite(td / 'outs' / 'ct' / 'PHercV_s_ct.tif', ctf)
        info_r, _, _ = refresh_region(dict(name='V_box', box='PHercV', sheet='PHercV_s', source_box=[20, 3, 50, 30]),
                                      dict(cfg_v, ct_view='bake'), td / 'ws')
        assert info_r['ct_view'] == 'bake'
        assert np.array_equal(tifffile.imread(td / 'ws' / 'regions' / 'V_box' / 'sheet_ct.tif'), ctf[3:33, 20:70])
        tifffile.imwrite(td / 'zero.tif', np.zeros((40, 90), np.uint8))
        some = np.zeros((40, 90), np.uint8)
        some[10, 30] = 200
        tifffile.imwrite(td / 'some.tif', some)
        ovs = [dict(id='o_zero', label='z', source=str(td / 'zero.tif')), dict(id='o_some', label='s', source=str(td / 'some.tif'))]
        frs_v = info_v['fragments']
        for line_v, want_ids in ((0, ['o_some']), (None, ['o_zero', 'o_some'])):
            cat_v, _, _ = write_maps(dict(name='V_box', box='PHercV', sheet='PHercV_s', line=line_v, overlays=ovs), cfg_v,
                                     td / 'ws' / 'regions' / 'V_box', frs_v, 50, 30, valid_v)
            assert [c['id'] for c in cat_v] == want_ids, (line_v, cat_v)
        _RASTERS.clear()
    # a sheet's overlays: its own plus the entries of an overlays_from JSON that name this sheet
    with SS.scratch('readerv2_annotate') as td:
        oj = Path(td) / 'overlays.json'
        H.write(oj, dict(entries=[dict(id='a_m1', sheet='S1', source='x.tif'), dict(id='b_m1', sheet='S2', source='y.tif')]))
        got_o = sheet_overlays(dict(sheet='S1', overlays=[dict(id='own', source='z.tif')], overlays_from=[str(oj)]))
        assert [o['id'] for o in got_o] == ['own', 'a_m1'], got_o
        H.write(oj, [dict(id='c', sheet='S2', source='w.tif')])
        assert [o['id'] for o in sheet_overlays(dict(sheet='S2', overlays_from=[str(oj)]))] == ['c']
    print('whole sheets: line regions, carried maps, label migration and adoption, stack CT view OK', flush=True)
    # the real regions: fragments agree with the region check's independent mapping of the same boxes
    # sheet-box regions are one fragment; overlay kinds: labels 0/1/2 -> 0/40/255, segments -> 255 on the indices
    _, w_, h_, frs_s = region_fragments(dict(source_box=[100, 20, 30, 10], sheet='X'), dict(ink_outs='ink_outs'))
    assert (w_, h_) == (30, 10) and frs_s[0]['source'] == [100, 20, 130, 30] and frs_s[0]['crop'] == [0, 0, 30, 10]
    with SS.scratch('readerv2_annotate') as td:
        lab_ = np.zeros((40, 200), np.uint8)
        lab_[25, 110] = 2
        lab_[26, 111] = 1
        tifffile.imwrite(Path(td) / 'lab.tif', lab_)
        seg_ = np.zeros((40, 200), np.uint8)
        seg_[22:28, 100:130] = 7
        tifffile.imwrite(Path(td) / 'seg.tif', seg_)
        ov = extra_overlays(dict(overlays=[
            dict(id='l', label='l', source=str(Path(td) / 'lab.tif'), kind='labels'),
            dict(id='s', label='s', source=str(Path(td) / 'seg.tif'), kind='segments', indices=[7]),
            dict(id='m', label='m', source=str(Path(td) / 'missing.tif'))]), frs_s, 30, 10)
        assert [o[0] for o in ov] == ['l', 's'] and ov[0][3][5, 10] == 255 and ov[0][3][6, 11] == 40
        assert ov[1][3][5, 10] == 255 and ov[1][3][0, 0] == 0 and ov[0][5] == 'prob'
    assert v8in_label('v8in1447_reverse').endswith('(control)') and v8in_label('v8in') == V8IN_LABELS['v8in']
    base_c = dict(experiment='expx', ink_outs='outsx', publish_label='readerv2_vcrender')
    sp = dict(name='D_line01', box='PHercD_x', sheet='SD', ink_outs='outsx/G12k', publish_label='G12k_vcrender',
              model_tag='G12k', published_model='G12k')
    assert sheet_cfg(base_c, dict(name='other')) is base_c and sheet_cfg(base_c, sp)['ink_outs'] == 'outsx/G12k'
    assert base_c['ink_outs'] == 'outsx'                                            # the config is not modified
    with SS.scratch('readerv2_annotate') as td:
        tdp = Path(td)
        cfg_o = dict(experiment=str(tdp / 'exp'), ink_outs=str(tdp / 'outs'), publish_label='readerv2_vcrender',
                     v8in_outs=None)
        (tdp / 'outs' / 'G12k').mkdir(parents=True)
        (tdp / 'exp' / 'boxes' / 'PHercD_x').mkdir(parents=True)
        for f in (tdp / 'outs' / 'G12k' / 'SD_G12k_vcrender_bestquality_ink.tif',
                  tdp / 'outs' / 'SD_readerv2_vcrender_bestquality_ink.tif',
                  tdp / 'exp' / 'boxes' / 'PHercD_x' / 'phercd_x_G12k_w0.tif',
                  tdp / 'exp' / 'boxes' / 'PHercD_x' / 'phercd_x_readerv2_w4.tif'):
            f.write_bytes(b'x')
        sp_o = dict(sp, ink_outs=str(tdp / 'outs' / 'G12k'))
        got = {i[0]: (i[1], i[3].name) for i in region_maps_catalog(sp_o, cfg_o)}
        assert got == {'rv2_bq': ('G12k (published)', 'SD_G12k_vcrender_bestquality_ink.tif'),
                       'rv2_w0': ('G12k (published)', 'phercd_x_G12k_w0.tif')}, got
        got_r = {i[0]: (i[1], i[3].name) for i in region_maps_catalog(dict(name='R', box='PHercD_x', sheet='SD'), cfg_o)}
        assert got_r == {'rv2_bq': ('reader-v2 (published)', 'SD_readerv2_vcrender_bestquality_ink.tif'),
                         'rv2_w4': ('reader-v2 (published)', 'phercd_x_readerv2_w4.tif')}, got_r
        led_d = dict(margin=4, line_fields=['dy', 'h', 'tray'], line_list=[[0, 10, 0]],
                     fragment_fields=['piece', 'line', 'sx0', 'sx1', 'sy0', 'sy1', 'dx'],
                     fragment_list=[[2, 0, 5, 25, 0, 10, 0]])
        lr = line_regions(dict(sp, prefix='PHercD', scroll='PHercD'), cfg_o, ledger=led_d)
        assert len(lr) == 1 and lr[0]['ink_outs'] == 'outsx/G12k' and lr[0]['model_tag'] == 'G12k'
        assert 'ink_outs' not in line_regions(dict(prefix='PHercE', box='PHercE', sheet='SE'), cfg_o, ledger=led_d)[0]
        (tdp / 'outs' / 'G12k' / 'strips').mkdir()
        H.write(tdp / 'outs' / 'G12k' / 'strips' / 'SD_G12k_vcrender_bestquality_ink_strip.json', led_d)
        assert region_fragments(dict(sp_o, page_box=[4, 0, 20, 10]), cfg_o)[3][0]['source'] == [5, 0, 25, 10]
    print('per-sheet published sets (sheet_cfg): OK', flush=True)
    print('sheet-box regions, overlay kinds and v8-in labels: OK', flush=True)
    cfg = config()
    for spec in cfg['regions'] + cfg.get('retired_regions', []):
        chk = checks_dir(cfg) / spec.get('region_check', '') / 'region.json'
        if chk.exists() and 'page_box' in spec:
            mine = fragments(ROOT / cfg['ink_outs'] / 'strips' /
                             f"{spec['sheet']}_{pub_label(cfg)}_bestquality_ink_strip.json", spec['page_box'])
            theirs = H.read(chk)['fragments']
            assert [(f['piece'], f['page'], f['source'][:2]) for f in mine] == \
                   [(f['piece'], f['page'], f['source'][:2]) for f in theirs], spec['name']
            print(f"{spec['name']}: {len(mine)} fragments, same as the region check", flush=True)
    # the real whole sheets: their lines hold every fragment of the strip page once, unclipped, and each retired
    # box is carried by some line of its sheet
    names = [s['name'] for s in cfg['regions']]
    for sh in cfg.get('sheets', []):
        sc = sheet_cfg(cfg, sh)
        led_p = ROOT / sc['ink_outs'] / 'strips' / f"{sh['sheet']}_{pub_label(sc)}_bestquality_ink_strip.json"
        if not led_p.exists():
            print(f"{sh['sheet']}: no strip ledger here (a packed annotator?): skipped", flush=True)
            continue
        led_r = H.read(led_p)
        mine = line_regions(sh, cfg, ledger=led_r)
        names += [s['name'] for s in mine]
        got = sorted((f['piece'], tuple(f['source'])) for s in mine                # each line's own (as the builder:
                     for f in line_fragments(led_r, s['page_box'], s.get('line')))  # a grown line reaches the next's rows)
        kept = {s['line'] for s in mine}
        want = sorted((f[0], (f[2], f[4], f[3], f[5])) for f in led_r['fragment_list'] if f[1] in kept)
        assert got == want, sh['sheet']
        tray_i = led_r['line_fields'].index('tray')
        held_s = held_pieces(sheet_cfg(cfg, sh), sh)
        for i, ln in enumerate(led_r['line_list']):          # only kibble tray lines without a lead piece are left out
            if i not in kept and any(f[1] == i for f in led_r['fragment_list']):
                assert ln[tray_i] and not {f[0] for f in led_r['fragment_list'] if f[1] == i} & held_s, (sh['sheet'], i)
        for r in cfg.get('retired_regions', []):
            if r['sheet'] == sh['sheet']:
                assert any(c['name'] == r['name'] for s in mine for c in s['carried']), r['name']
        print(f"{sh['sheet']}: {len(mine)} line regions (kibble tray left out) hold their {len(want)} fragments once, "
              f"{sum(s['page_box'][2] * s['page_box'][3] for s in mine) / 1e6:.0f} Mpx", flush=True)
    assert len(set(names)) == len(names), 'two regions share a name'
    # the base map against the published one (2026-10-22): an annotator-first line (no published map, or an all-zero
    # one) has nothing to compare -- no r, no model named; a published map with content gets its r
    v_c = np.ones((2, 2), bool); p_c = np.array([[0.1, 0.9], [0.2, 0.8]], np.float32)
    assert base_vs_published(p_c, None, v_c, 'G12k') == (None, 'no published ink map to compare (annotator-first)')
    assert base_vs_published(p_c, np.zeros((2, 2), np.uint8), v_c, 'G12k')[0] is None
    r_c, how_c = base_vs_published(p_c, np.array([[25, 230], [51, 204]], np.uint8), v_c, 'G12k')
    assert r_c is not None and r_c > 0.99 and how_c.startswith('r = 1.000 against the published G12k'), (r_c, how_c)
    print('base vs published: no comparison without a published map; r against one with content', flush=True)
    # a base map from the ink run (2026-10-06): a region whose published map the base checkpoint made takes it (no
    # model, no volume, no reverse control); a region published by another model (or by no registry model) infers
    base_sha = config()['model']['sha256']
    same = next((m['id'] for m in H.read(INK_MODELS)['models'] if m['sha256'] == base_sha), None)
    if same is None:
        print('base map from the ink run: no registry model is the base checkpoint here: skipped', flush=True)
    else:
        import tempfile
        real_gpu = globals()['gpu']

        def no_gpu():
            raise RuntimeError('inference asked for')
        globals()['gpu'] = no_gpu
        try:
            with SS.scratch('readerv2_annotate') as td:
                ws_t = Path(td)
                rd = ws_t / 'regions' / 'R'
                (rd / 'maps').mkdir(parents=True)
                (rd / 'ft_maps').mkdir()
                Image.fromarray(np.array([[255, 255, 0], [255, 255, 255]], np.uint8)).save(rd / 'valid.png')
                tifffile.imwrite(rd / 'maps' / 'R_rv2_bq.tif', np.array([[0, 128, 90], [200, 255, 7]], np.uint8))
                info_t = dict(name='R', dir='regions/R', zarr='absent.zarr', width=3, height=2, fragments=[],
                              published_model=same)
                base_maps(ws_t, [info_t])
                got = np.load(rd / 'base_prob.npy').astype(np.float32)
                want = np.array([[0, 128, 0], [200, 255, 7]], np.float32) / 255.0
                assert np.abs(got - want).max() < 1e-3, got
                reg = H.read(rd / 'region.json')
                assert reg['checks']['base_source'] == BASE_FROM_INK_RUN and reg['checks']['base_sha256'] == base_sha
                assert reg['checks']['reverse_control'].startswith('not built')
                assert tifffile.imread(rd / 'ft_maps' / f'R_k+00_base_{MAP_TAG}.tif').tolist() == [[0, 128, 0],
                                                                                                    [200, 255, 7]]
                base_maps(ws_t, [reg | dict(dir='regions/R')])          # resumable: kept, still no inference
                (rd / 'base_prob.npy').unlink()
                try:                                                    # published by another model: inference
                    base_maps(ws_t, [dict(info_t, published_model='reader-v2-not-in-registry')])
                    raise AssertionError('a map of another model was taken as the base map')
                except RuntimeError as e:
                    assert str(e) == 'inference asked for', e
        finally:
            globals()['gpu'] = real_gpu
        print(f'base map from the ink run: {same} sheets take their published map; other sheets infer', flush=True)
    # card pinning at import: an orchestrator job (ORCH_JOB_ID) keeps the CUDA_VISIBLE_DEVICES it was given ('' for
    # a CPU job), even against RV2A_GPU and the config's card; outside the orchestrator nothing changes
    import subprocess
    # the probe prints os.environ's value AND the process environment's (what CUDA reads): on Windows they part when
    # '' is assigned (2026-10-13, job 6981), so a CPU job must carry '-1'
    probe = ('import os, sys\nsys.path.insert(0, sys.argv[1])\nimport readerv2_annotate\n'
             'real = os.environ.get("CUDA_VISIBLE_DEVICES")\n'
             'if os.name == "nt":\n'
             '    import ctypes\n'
             '    b = ctypes.create_unicode_buffer(256)\n'
             '    real = b.value if ctypes.windll.kernel32.GetEnvironmentVariableW("CUDA_VISIBLE_DEVICES", b, 256) else None\n'
             'print(repr(os.environ.get("CUDA_VISIBLE_DEVICES")), repr(real))')
    for env_add, want in (({'ORCH_JOB_ID': '7', 'CUDA_VISIBLE_DEVICES': '1', 'RV2A_GPU': 'GPU-x'}, "'1' '1'"),
                          ({'ORCH_JOB_ID': '7', 'CUDA_VISIBLE_DEVICES': ''}, "'-1' '-1'"),
                          ({'RV2A_GPU': 'GPU-x', 'CUDA_VISIBLE_DEVICES': '1'}, "'GPU-x' 'GPU-x'")):
        env = {k: v for k, v in os.environ.items() if k not in ('ORCH_JOB_ID', 'RV2A_GPU', 'CUDA_VISIBLE_DEVICES')}
        env.update(env_add)
        got = subprocess.run([sys.executable, '-c', probe, str(Path(__file__).resolve().parent)], env=env,
                             capture_output=True, text=True, timeout=300).stdout.strip().splitlines()[-1]
        assert got == want, (env_add, got)
    # a card the CONFIG names that this machine does not have is an error at import, never a silent CPU run
    # (2026-10-13, the toolchain port); it can only be told where nvidia-smi answers
    if TE.gpu_uuids() is not None:
        import selftest_scratch as SS               # scratch under <repo>/selftest/, removed after the block passes
        with SS.scratch('rv2a_cardcheck') as td:
            cfg_x = Path(td) / 'rv2a.json'
            cfg_x.write_text(json.dumps(dict(H.read(CONFIG), gpu=dict(uuid='GPU-not-on-this-machine'))), encoding='utf-8')
            env = {k: v for k, v in os.environ.items() if k not in ('ORCH_JOB_ID', 'RV2A_GPU', 'CUDA_VISIBLE_DEVICES')}
            env['RV2A_CONFIG'] = str(cfg_x)
            r = subprocess.run([sys.executable, '-c', probe, str(Path(__file__).resolve().parent)], env=env,
                               capture_output=True, text=True, timeout=300)
            assert r.returncode != 0 and 'is not on this machine' in r.stderr, (r.returncode, r.stderr[-400:])
        print('gpu pin: a configured card this machine does not have is refused at import', flush=True)
    # the pin as a function (2026-10-10, the machine file): the config's role resolves through the machine file, a
    # uuid wins over the role, the orchestrator's card over both, and nothing is pinned without a card
    role = {'annotation': 'GPU-ann', 'explain': 'GPU-exp'}.get
    assert gpu_pin({'role': 'annotation'}, {}, role) == 'GPU-ann'
    assert gpu_pin({}, {}, role) == 'GPU-ann'                                   # the default role
    assert gpu_pin({'role': 'explain', 'uuid': 'GPU-u'}, {}, role) == 'GPU-u'
    assert gpu_pin({'uuid': 'GPU-u'}, {'RV2A_GPU': 'GPU-x'}, role) == 'GPU-x'
    assert gpu_pin({'uuid': 'GPU-u'}, {'ORCH_JOB_ID': '1', 'CUDA_VISIBLE_DEVICES': '1', 'RV2A_GPU': 'GPU-x'}, role) == '1'
    assert gpu_pin({'uuid': 'GPU-u'}, {'ORCH_JOB_ID': '1'}, role) == ''
    assert gpu_pin({'role': 'any'}, {}, lambda r: None) is None
    assert gpu_pin({}, {'CUDA_VISIBLE_DEVICES': '0'}, lambda r: None) == '0'
    assert H.role_uuid('nosuch') is None
    print('gpu pin: orchestrator card > RV2A_GPU > config uuid > machine-file role > the caller', flush=True)
    # a rebuilt catalogue keeps base_reverse_* rows and rows flagged derived (fpclean) whose file exists
    cdir = SS.make('rv2a_carried')
    for fn in ('R_base_reverse_abc.tif', 'R_fpclean_r2_v1.tif', 'R_fpclean_r0_v1.tif'):
        (cdir / fn).write_bytes(b'x')
    old = [dict(id='base_reverse_abc', file='R_base_reverse_abc.tif'), dict(id='rv2_bq', file='R_rv2_bq.tif'),
           dict(id='fpclean_r2_v1', file='R_fpclean_r2_v1.tif', derived=True),
           dict(id='fpclean_gone_v1', file='R_fpclean_gone_v1.tif', derived=True),
           dict(id='fpclean_r0_v1', file='R_fpclean_r0_v1.tif', derived=True),
           dict(id='sharp_x', file='R_fpclean_r0_v1.tif')]
    kept = [c['id'] for c in carried_rows(old, cdir, {'fpclean_r0_v1'})]
    assert kept == ['base_reverse_abc', 'fpclean_r2_v1'], kept
    SS.remove(cdir)
    # the checkpoint loads under the fine-tune's contract (tifxyz_robust, 17 layers) with no missing keys
    import torch
    model, payload, info = F.load_model(base_checkpoint(), torch.device('cpu'))
    print(f'reader-v2 loads: {info}', flush=True)
    selftest_build_io()
    selftest_workspace_lock()
    selftest_base_by_scroll()
    selftest_empty_regions()
    selftest_bad_pixels()
    selftest_closeup_patches()
    selftest_robust()
    selftest_train_recipes()
    print('readerv2_annotate selftest: OK', flush=True)
    return 0


def selftest_workspace_lock():
    """A workspace writer waits for its turn and says so (2026-11-20: a close-up discard failed after the lock's 30 s
    default while other discards rebuilt the workspace).  Another holder keeps the lock ~1.5 s; the writer gets it once
    it is released, without LockBusy, after a 'Waiting for its turn' and a 'Got its turn' status line."""
    import selftest_scratch as SS
    from workspace_lock import locked
    assert WORKSPACE_LOCK_WAIT_S is None, WORKSPACE_LOCK_WAIT_S
    with SS.scratch('rv2a_ws_lock') as td:
        ws = Path(td)
        held, release = threading.Event(), threading.Event()

        def holder():
            with locked(ws / 'explorations/workspace.lock', timeout=10):
                held.set()
                release.wait(20)
        t = threading.Thread(target=holder, daemon=True)
        t.start()
        assert held.wait(10), 'the holder never took the lock'
        threading.Timer(1.5, release.set).start()
        buf, t0 = io.StringIO(), time.monotonic()
        with contextlib.redirect_stdout(buf):
            with workspace_writer_lock(ws, every_s=0.5):
                waited = time.monotonic() - t0
        t.join(10)
        out = buf.getvalue()
        assert waited >= 1.0, waited
        assert 'Waiting for its turn at workspace.lock' in out and 'Got its turn at workspace.lock' in out, out
        # a writer that finds the lock free says nothing
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with workspace_writer_lock(ws):
                pass
        assert buf.getvalue() == '', buf.getvalue()
    print('  workspace lock (a writer waits for its turn and says so): ok', flush=True)


def selftest_robust():
    """ROBUST (2026-10-13): off = fl10_ink_finetune.masked_loss exactly; each robust loss finite with a gradient; the
    trim ramp and its two classes; the edge band on copies only."""
    import torch
    global ROBUST
    keep = dict(ROBUST)
    try:
        g = torch.Generator().manual_seed(0)
        z = torch.randn(2, 32, 32, generator=g, requires_grad=True)
        lab = torch.randint(-1, 2, (2, 32, 32), generator=g).to(torch.int8)
        ref = F.masked_loss(z[:, None], lab)
        got = labelled_loss(z, lab, 0)
        assert not robust_on() and all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(ref, got[:3])) and got[3] == 1.0
        for kind in ('gce', 'sce', 'boot_soft', 'boot_hard'):
            ROBUST = dict(keep, loss=kind)
            assert robust_on()
            loss = labelled_loss(z, lab, 0)[0]
            gz, = torch.autograd.grad(loss, z)
            assert torch.isfinite(loss) and float(gz.abs().sum()) > 0, kind
        ROBUST = dict(keep, dice=0.0)                                         # no Dice: the loss is the CE alone
        l0, ce0, _, _ = labelled_loss(z, lab, 0)
        assert robust_on() and abs(float(l0) - float(ce0)) < 1e-7
        for ease in ('linear', 'cosine'):                                     # Dice eased out: 1 at the start, 0 at the end
            ROBUST = dict(keep, dice_ease=ease)
            ws_ = [dice_weight(k) for k in range(STEPS)]
            assert abs(ws_[0] - 1) < 1e-9 and abs(ws_[-1]) < 1e-9 and all(a >= b for a, b in zip(ws_, ws_[1:])), ease
        ROBUST = dict(keep, dice_ease='linear')
        l1, ce1, d1, _ = labelled_loss(z, lab, STEPS - 1)
        assert abs(float(l1) - float(ce1)) < 1e-6, 'at the last step the eased Dice weighs nothing'
        ROBUST = dict(keep, loss='sce', sce_alpha=0.0, sce_beta=1.0)            # reverse CE alone = 4 |y - p|
        zz = torch.zeros(1, 1, 2)
        ll = torch.tensor([[[1, 0]]], dtype=torch.int8)
        assert abs(float(labelled_loss(zz, ll, 0)[1]) - 2.0) < 1e-6
        ROBUST = dict(keep, trim=0.2, trim_warmup=10, trim_ramp=10)
        assert trim_share(5) == 0.0 and abs(trim_share(14) - 0.1) < 1e-9 and abs(trim_share(40) - 0.2) < 1e-9
        kept = labelled_loss(z, lab, 40)[3]
        assert 0.78 <= kept <= 0.81, kept
        ROBUST = dict(keep, trim=0.5, trim_warmup=0, trim_ramp=1, trim_class='ink')
        m = lab >= 0
        n_ink, n_lab = int((lab == 1).sum()), int(m.sum())
        kept = labelled_loss(z, lab, 5)[3]
        assert abs(kept - (n_lab - int(0.5 * n_ink)) / n_lab) < 0.01, kept      # only ink pixels were left out
        ROBUST = dict(keep)
        lab2 = np.full((40, 40), -1, np.int8)
        yy, xx = np.mgrid[0:40, 0:40]
        r = np.hypot(yy - 20, xx - 20)
        lab2[r < 10] = 1
        lab2[(r >= 12) & (r < 18)] = 0
        w = Window(np.zeros((21, 40, 40), np.uint8), 0, 40, 0, 40, yy[lab2 >= 0], xx[lab2 >= 0], lab2[lab2 >= 0])
        v, = edge_ignored([w], 3, 0)
        assert (w.lab == lab2).all() and v.vol is w.vol, 'the original window is untouched, its volume shared'
        assert (v.lab[r < 6.5] == 1).all() and (v.lab[(r > 7.5) & (r < 10)] == -1).all(), 'the ink border ignored'
        assert (v.lab[(r >= 12) & (r < 18)] == 0).all() and len(v.pos) < len(w.pos)
        v2, = edge_ignored([w], 0, 4)
        assert (v2.lab[(r >= 12) & (r < 13.5)] == -1).all() and (v2.lab[(r >= 14.5) & (r < 18)] == 0).all()
        # DivideMix's division: the low-loss mode weighted ~1, the high-loss mode ~0; 'ink' leaves not-ink at 1
        per = torch.cat([torch.full((1, 1, 300), 0.1), torch.full((1, 1, 100), 2.0)], 2) + \
            0.02 * torch.randn(1, 1, 400, generator=g)
        labg = torch.zeros(1, 1, 400, dtype=torch.int8)
        labg[..., 200:] = 1
        wg = gmm_clean(per, labg)
        assert float(wg[..., :300].mean()) > 0.95 and float(wg[..., 300:].mean()) < 0.05, wg
        wi_ = gmm_clean(per, labg, 'ink')
        assert (wi_[..., :200] == 1).all() and float(wi_[..., 300:].mean()) < 0.05
        # ELR: a reading goes back to its window pixels through the patch's rotation and flip, and comes out again
        elr = ELR([Window(np.zeros((21, 8, 8), np.uint8), 0, 8, 0, 8, yy[:8, :8].ravel(), xx[:8, :8].ravel(),
                          np.zeros(64, np.int8))], 0.7, 1.0)
        pd1 = np.arange(64, dtype=np.float32).reshape(1, 8, 8) / 64
        t1 = elr.targets(pd1, [(0, 0, 0, 1, True, 8, 8)])
        assert np.allclose(t1, pd1) and np.allclose(elr.t[0], np.rot90(pd1[0][:, ::-1], -1))
        pd2 = np.full((1, 8, 8), 0.5, np.float32)
        t2 = elr.targets(pd2, [(0, 0, 0, 2, False, 8, 8)])
        assert np.allclose(t2[0], np.rot90(0.7 * np.rot90(pd1[0][:, ::-1], -1) + 0.3 * 0.5, 2))
        assert np.isnan(elr.targets(pd2, [(0, 0, 0, 0, False, 8, 8)], skip=[True])).all(), 'a skipped patch'
        # learning to reweight on a toy reader: weights >= 0, mean 1 over the labelled pixels, 0 where unlabelled
        class _Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = torch.nn.Conv3d(1, 1, (17, 3, 3), padding=(0, 1, 1))

            def forward(self, x):
                return self.c(x)[:, :, 0]
        toy = _Toy()
        xx_ = torch.randn(2, 1, 17, 16, 16, generator=g)
        lb = torch.randint(-1, 2, (2, 16, 16), generator=g).to(torch.int8)
        wt = l2rw_weights(toy, xx_, lb, torch.randn(2, 1, 17, 16, 16, generator=g),
                          torch.randint(0, 2, (2, 16, 16), generator=g).to(torch.int8), 1e-2)
        mlab = lb >= 0
        assert (wt >= 0).all() and (wt[~mlab] == 0).all() and abs(float(wt[mlab].mean()) - 1) < 1e-4, wt
        # the virtual step leaves the reader's own Parameters in place -- also a convolution held twice (koine)
        class _Twice(_Toy):
            def __init__(self):
                super().__init__()
                self.again = torch.nn.Sequential(self.c)

            def forward(self, x):
                return self.again(x)[:, :, 0]
        tw = _Twice()
        ids = [id(q) for q in tw.parameters()]
        l2rw_weights(tw, xx_, lb, torch.randn(2, 1, 17, 16, 16, generator=g),
                     torch.randint(0, 2, (2, 16, 16), generator=g).to(torch.int8), 1e-2)
        assert [id(q) for q in tw.parameters()] == ids and all(q.is_leaf for q in tw.parameters())
        assert tw.again[0] is tw.c and tw.c.weight.is_leaf
        tw(xx_).sum().backward()                                 # the next backward works
        noisy = perturbed(_Toy(), 0.0, 1)
        assert all(torch.equal(a, b) for a, b in zip(noisy.parameters(), noisy.parameters()))
        # the sampler: the explicit map does not move the draws; it follows each patch's rotation and flip; centre_corr
        # centres the not-ink patches on the deliberate not-ink only
        rng_v = np.random.default_rng(9)
        vol = rng_v.integers(1, 255, (21, 300, 300), dtype=np.uint8)
        y3, x3 = np.mgrid[0:300, 0:300]
        lab3 = np.full((300, 300), -1, np.int8)
        lab3[(y3 - 150) ** 2 + (x3 - 150) ** 2 < 30 ** 2] = 1
        lab3[(x3 < 60)] = 0                                        # a ring-like strip (no stroke)
        lab3[(x3 > 240)] = 0                                       # the deliberate not-ink
        sel3 = lab3 >= 0
        w3 = Window(vol, 0, 300, 0, 300, y3[sel3], x3[sel3], lab3[sel3])
        w3.expl = (lab3 == 0) & (x3 > 240)
        xa, ya = sample_batch([w3], np.random.default_rng(1))
        e = np.zeros((BATCH, PATCH, PATCH), bool)
        xb_, yb_ = sample_batch([w3], np.random.default_rng(1), expl=e)
        assert (xa == xb_).all() and (ya == yb_).all(), 'the explicit map does not move the draws'
        assert e.any() and (yb_[e] == 0).all(), 'the explicit map sits on not-ink labels after rotation and flip'
        w3.negx = np.argwhere(w3.expl & (w3.lab == 0))
        where = []
        sample_batch([w3], np.random.default_rng(2), where=where, pos_share=0.0, centre_corr=True)
        assert all(c_ + PATCH // 4 > 240 - PATCH for (_, r_, c_, *_r) in where), where   # every centre in the strip
        print('robust options: OK', flush=True)
    finally:
        ROBUST = keep


def selftest_train_recipes():
    """train() end to end (2026-10-13: the AdamW switch, LoRA, the class-loss log): three steps on one synthetic window
    from PHerc0211's configured base, full AdamW and LoRA. The receipt names the optimizer (and the adapter) and carries
    the class losses; the saved model loads as an ordinary checkpoint; the LoRA tune has exactly the base's keys, its
    adapters folded into the 2-D convolutions (those moved, every other weight exactly the base's)."""
    import torch
    import selftest_scratch as SS
    global STEPS, BATCH, WARMUP, ADAPTER, OPTIMIZER, REV_SHARE, ROBUST
    keep = (STEPS, BATCH, WARMUP, ADAPTER, OPTIMIZER, REV_SHARE, ROBUST)
    scroll = 'PHerc0211'
    cpu = torch.device('cpu')
    try:
        with SS.scratch('rv2a_train_recipes') as root:
            ws = root / 'ws'
            ws.mkdir()
            H.write(ws / 'workspace.json', dict(regions=[], no_train_areas=[]))
            rng = np.random.default_rng(3)
            vol = rng.integers(1, 255, (21, 160, 160), dtype=np.uint8)
            yy, xx = np.mgrid[0:160, 0:160]
            r = np.hypot(yy - 80, xx - 80)
            val = np.where(r < 20, 1, np.where((r > 30) & (r < 45), 0, -1)).astype(np.int8)
            sel = val >= 0
            base, _, _ = F.load_model(base_checkpoint(scroll), cpu)
            bsd = {k: v.detach().clone() for k, v in base.model.state_dict().items()}
            convs = {n + '.weight' for n, m in base.model.named_modules(remove_duplicate=False)   # koine holds a block's
                     if isinstance(m, torch.nn.Conv2d)}                                       # conv twice: both paths
            del base
            for i, (adapter, rname, rob) in enumerate((
                    (None, 'anchored', None), ('lora', 'anchored', None), (None, 'ceiling', None),
                                        (None, 'anchored', dict(loss='gce', trim=0.5, trim_warmup=0, trim_ramp=1,
                                                                trim_class='ink', edge_ignore=2, save_at=(2,))),
                                        (None, 'anchored', dict(coteach=True, trim=0.3, trim_warmup=0, trim_ramp=1,
                                                                elr_lambda=3.0, l2rw=True, corr_weight=3.0,
                                                                pos_share=0.25, centre_corr=True)),
                    (None, 'anchored', dict(pinned=True)),
                    (None, 'anchored', dict(anchor=0.5)))):            # a pinned anchor weight (2026-11-16)
                STEPS, BATCH, WARMUP, ADAPTER, OPTIMIZER = 3, 2, 1, adapter, 'adamw'
                REV_SHARE = 0.5 if rname == 'ceiling' else 0.0
                ROBUST = dict(ROBUST_DEFAULT, **{k: v for k, v in (rob or {}).items() if k not in ('pinned', 'anchor')})
                run = root / f'run{i}_{adapter or "full"}_{rname}{"_robust" if rob else ""}'
                run.mkdir()
                H.write(run / 'recipe.json', dict(recipe=rname, **({'robust': dict(gmm=True, trim_class='ink', trim_warmup=0)}
                                                                   if rob and rob.get('pinned') else {}),
                                                  **({'anchor_weight': rob['anchor']} if rob and 'anchor' in rob else {})))
                win = Window(vol, 0, 160, 0, 160, yy[sel], xx[sel], val[sel])
                win.expl = (win.lab == 0) & (xx > 80)                 # half of the ring counts as the user's strokes
                trusted = [Window(vol, 0, 160, 0, 160, yy[sel], xx[sel], val[sel])] if rob and rob.get('l2rw') else None
                assert train(ws, run, {}, 'all', scroll, wins=[win], trusted=trusted)
                fold = run / scroll / 'fold_all'
                rec = H.read(fold / 'receipt.json')
                assert rec['optimizer'] == 'adamw' and rec['momentum'] is None and rec['steps'] == 3, rec
                assert (rec.get('adapter') == 'lora') == (adapter == 'lora'), rec.get('adapter')
                assert rec['anchor_ceiling'] == (rname == 'ceiling') and rec['recipe'] == rname, rec['recipe']
                assert rec['rev_share'] == REV_SHARE, rec['rev_share']
                assert rec['anchor_weight'] == (rob['anchor'] if rob and 'anchor' in rob else RECIPES[rname]), rec['anchor_weight']
                if rob and 'anchor' in rob:
                    assert rec['robust'] is None, 'a pinned anchor weight changes nothing else'
                elif rob and rob.get('pinned'):
                    assert rec['robust']['gmm'] and rec['robust']['trim_class'] == 'ink', rec['robust']
                    assert ROBUST == ROBUST_DEFAULT, 'the pinned options apply to that run only'
                elif rob and rob.get('coteach'):
                    log_ = [json.loads(x) for x in (fold / 'train_log.jsonl').read_text().splitlines()]
                    assert rec['robust']['coteach'] and all(k in log_[-1] for k in ('disagree', 'elr', 'w_zero')), log_[-1]
                    assert rec['robust']['corr_weight'] == 3.0 and rec['robust']['centre_corr'], rec['robust']
                elif rob:
                    assert rec['robust']['loss'] == 'gce' and (fold / 'model_step2.pth').exists(), rec['robust']
                    log_ = [json.loads(x) for x in (fold / 'train_log.jsonl').read_text().splitlines()]
                    assert log_[-1]['kept'] < 1.0, 'the ink trim left pixels out'
                else:
                    assert rec['robust'] is None and not (fold / 'model_step2.pth').exists()
                fin = rec['class_losses_mean25']['final']
                assert all(fin[k] is not None for k in ('loss_ink', 'loss_notink', 'p_ink', 'p_notink')), fin
                m, payload, info = F.load_model(fold / 'model.pth', cpu)    # strict: a missing key raises
                assert payload['finetune']['optimizer'] == 'adamw', payload['finetune']
                sd = payload['model']
                assert sorted(sd) == sorted(bsd), 'the tune saves exactly the base keys'
                moved = {k for k in sd if not torch.equal(sd[k].float(), bsd[k].float())}
                if adapter == 'lora':
                    assert moved and moved <= convs, f'LoRA moved non-convolution weights: {sorted(moved - convs)[:4]}'
                else:
                    assert moved - convs, 'a full tune moves more than the convolutions'
                del m
                print(f'train() {adapter or "full"} AdamW {rname}: {len(moved)} tensors moved, final loss_notink '
                      f'{fin["loss_notink"]:.4f}', flush=True)
            # the pinned weight: an anchored run's own (0 < w <= 1); the recipe's without one and for every other recipe
            for rn, pin, want in (('anchored', None, 1.0), ('anchored', 0.25, 0.25), ('plain', 0.5, 0.0), ('ceiling', 0.5, 1.0)):
                d = root / f'aw_{rn}_{pin}'
                d.mkdir()
                if pin is not None:
                    H.write(d / 'recipe.json', dict(recipe=rn, anchor_weight=pin))
                assert anchor_weight(rn, d) == want and anchor_weight(rn) == RECIPES[rn], (rn, pin)
            for bad in (0.0, 1.5, -1):
                d = root / f'aw_bad_{bad}'
                d.mkdir()
                H.write(d / 'recipe.json', dict(recipe='anchored', anchor_weight=bad))
                try:
                    anchor_weight('anchored', d)
                    raise AssertionError(f'anchor_weight {bad} accepted')
                except SystemExit:
                    pass
            # the ceiling's gradient: zero where the tune reads below the base, pulling down where it reads above
            z = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
            t = torch.tensor([0.5, 0.5, 0.5])
            anchor_loss(z, t, torch.ones(3), ceiling=True).backward()
            g = z.grad.tolist()
            assert g[0] == 0.0 and g[1] == 0.0 and g[2] > 0, f'ceiling gradient {g}'
            z.grad = None
            anchor_loss(z, t, torch.ones(3)).backward()
            assert z.grad[0] < 0 < z.grad[2], f'the two-sided anchor pulls both ways {z.grad.tolist()}'
        # reversed negatives: the share's patches flipped in depth and labelled not-ink where there is data
        g = np.random.default_rng(1)
        x = g.integers(1, 255, (6, 17, 8, 8)).astype(np.uint8)
        x[2, :, :3] = 0                                     # off the sheet: no data, stays unlabelled
        y = g.integers(-1, 2, (6, 8, 8)).astype(np.int8)
        x0, y0 = x.copy(), y.copy()
        assert not reverse_negatives(x, y, np.random.default_rng(0), 0.0).any() and (x == x0).all() and (y == y0).all()
        rev = reverse_negatives(x, y, np.random.default_rng(0), 1.0)
        assert rev.all() and (x == x0[:, ::-1]).all(), 'every patch reversed in depth'
        assert (y[2, :3] == -1).all() and (y[2, 3:] == 0).all() and (y[0] == 0).all(), 'not-ink wherever there is data'
        x, y = x0.copy(), y0.copy()
        rev = reverse_negatives(x, y, np.random.default_rng(4), 0.5)
        assert 0 < rev.sum() < 6 and (x[~rev] == x0[~rev]).all() and (y[~rev] == y0[~rev]).all(), rev
    finally:
        STEPS, BATCH, WARMUP, ADAPTER, OPTIMIZER, REV_SHARE, ROBUST = keep


def selftest_closeup_patches():
    """Close-ups packed into a strip (closeup_splice.py, 2026-10-09): clip_fragment keeps every pixel of a fragment
    outside the cut exactly once with its source moved alike; apply_patches puts the window's columns under the page
    rect, clips what it covers and drops the named pieces everywhere; Appended serves a raster's own columns, the
    appended windows from row 0 and zeros between them."""
    f = dict(piece=7, line=0, page=[100, 10, 140, 40], crop=[100, 10, 140, 40], source=[5000, 200, 5040, 230])
    parts = clip_fragment(f, [110, 20, 120, 30])
    cover = np.zeros((50, 160), np.int8)
    for g in parts:
        c0, r0, c1, r1 = g['crop']
        cover[r0:r1, c0:c1] += 1
        assert [g['source'][0] - c0, g['source'][1] - r0] == [4900, 190] == [g['source'][0] - g['page'][0] + 0, 190]
    want = np.zeros((50, 160), np.int8)
    want[10:40, 100:140] = 1
    want[20:30, 110:120] = 0
    assert np.array_equal(cover, want) and len(parts) == 4, parts
    assert clip_fragment(f, [0, 0, 50, 50]) == [f]                                  # no overlap: untouched
    frs = [f, dict(piece=8, line=0, page=[150, 10, 190, 40], crop=[150, 10, 190, 40], source=[6000, 0, 6040, 30])]
    p = dict(id='cuT', page_rect=[105, 5, 125, 25], source=[9000, 0, 9020, 20], drop_pieces=[8])
    out = apply_patches(frs, [p], [0, 0, 200, 50])
    assert not any(g['piece'] == 8 for g in out)                                    # the dropped piece is gone
    cu = [g for g in out if g.get('closeup') == 'cuT']
    assert len(cu) == 1 and cu[0]['crop'] == [105, 5, 125, 25] and cu[0]['source'] == [9000, 0, 9020, 20], cu
    covered = np.zeros((50, 200), np.int8)
    for g in out:
        c0, r0, c1, r1 = g['crop']
        covered[r0:r1, c0:c1] += 1
    assert covered.max() == 1 and covered[5:25, 105:125].all()                      # one fragment per pixel
    clipped = apply_patches(frs, [dict(p, drop_pieces=[])], [110, 8, 80, 40])       # a region that cuts the patch
    cu = [g for g in clipped if g.get('closeup')][0]
    assert cu['crop'] == [0, 0, 15, 17] and cu['source'] == [9005, 3, 9020, 20], cu
    assert apply_patches(frs, None, [0, 0, 200, 50]) == frs
    # another line's patch reaching into this line's box: its pieces leave, its window stays on its own line
    other = apply_patches(frs, [dict(p, line_index=1)], [0, 0, 200, 50], line=0)
    assert not any(g.get('closeup') for g in other) and not any(g['piece'] == 8 for g in other) and len(other) == 1
    own = apply_patches(frs, [dict(p, line_index=0)], [0, 0, 200, 50], line=0)
    assert [g['crop'] for g in own if g.get('closeup')] == [[105, 5, 125, 25]]
    base = np.arange(6 * 10, dtype=np.uint8).reshape(6, 10)
    blk = np.full((3, 4), 200, np.uint8)
    ap = Appended(base, [(13, blk)])
    assert ap.shape == (6, 17) and ap.dtype == np.uint8 and ap.nbytes == base.nbytes + blk.nbytes
    got = ap[..., 1:5, 8:17]
    exp = np.zeros((4, 9), np.uint8)
    exp[:, :2] = base[1:5, 8:10]
    exp[:2, 5:9] = 200                                                              # rows 1, 2 of the block
    assert np.array_equal(got, exp), got
    assert np.array_equal(to_crop(ap, [dict(crop=[0, 0, 4, 3], source=[13, 0, 17, 3])], 4, 3), blk)
    # a page past RASTER_LAZY_BYTES comes from raster() as a LazyRaster (2026-10-25: the 32^3 mask page is 150 GB):
    # the same slices and crops as the array, nothing held; an Ellipsis slice, a slice past the edge, the cache
    global RASTER_LAZY_BYTES
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as SS
    page = (np.random.default_rng(3).random((300, 700)) < 0.1).astype(np.uint8) * 255
    with SS.scratch('readerv2_lazy_raster') as td:
        tifffile.imwrite(td / 'page.tif', page, tile=(128, 128), compression='zlib')
        keep = RASTER_LAZY_BYTES
        RASTER_LAZY_BYTES = 1000
        try:
            lz = raster(td / 'page.tif')
            assert isinstance(lz, LazyRaster) and lz.shape == (300, 700) and lz.dtype == np.uint8 and lz.nbytes == 0
            assert raster(td / 'page.tif') is lz                                    # cached
            assert np.array_equal(lz[..., 10:200, 600:900], page[10:200, 600:700])
            assert np.array_equal(lz[5:9, 3:8], page[5:9, 3:8])
            fr = [dict(crop=[0, 0, 60, 40], source=[650, 270, 710, 310])]       # past the page's edge: zeros there
            assert np.array_equal(to_crop(lz, fr, 60, 40), to_crop(page, fr, 60, 40))
            lz.close()                                                          # the scratch can go (Windows)
        finally:
            RASTER_LAZY_BYTES = keep
            with _RASTER_LOCK:
                _RASTERS.pop(str(td / 'page.tif'), None)
        assert isinstance(raster(td / 'page.tif'), np.ndarray)                      # below the limit: the array
        with _RASTER_LOCK:
            _RASTERS.pop(str(td / 'page.tif'), None)
    # a line grown by a tall close-up keeps its own fragments only (closeup_splice.py, 2026-10-09)
    led = dict(margin=10, line_fields=['dy', 'h', 'tray'], line_list=[[0, 100, 0], [120, 100, 0]],
               fragment_fields=['line', 'piece', 'dx', 'sx0', 'sx1', 'sy0', 'sy1'],
               fragment_list=[[0, 1, 0, 0, 200, 0, 100], [1, 2, 0, 300, 500, 0, 100]])
    tall = dict(id='cuH', line_index=0, page_rect=[20, 50, 120, 180], source=[9000, 0, 9100, 130])
    hh = patched_height(0, [10, 0, 200, 100], [tall])
    assert hh == 180 and patched_height(1, [10, 120, 200, 100], [tall]) == 100, hh
    assert [f['piece'] for f in fragments(led, [10, 0, 200, hh])] == [1, 2]       # the grown box reaches line 1 ...
    assert [f['piece'] for f in line_fragments(led, [10, 0, 200, hh], 0)] == [1]  # ... whose fragment it leaves out
    assert len(line_fragments(led, [10, 0, 200, hh])) == 2                        # no line named: as before
    # a raster without the close-up's window (a map nobody made for it): zeros there, the rest as before
    got = to_crop(base, [dict(crop=[0, 0, 4, 2], source=[8, 0, 12, 2]), dict(crop=[0, 2, 4, 4], source=[13, 0, 17, 2])], 4, 4)
    assert np.array_equal(got[:2, :2], base[:2, 8:10]) and not got[:2, 2:].any() and not got[2:].any(), got
    print('closeup patches: OK', flush=True)


def selftest_build_io():
    """read_rect (2026-10-08) equals the array on uncompressed sheet-format volumes ('.' and '/' keys, an absent
    chunk, rectangles straddling chunks and edges) and through zarr on a compressed one; raster() reads a file once
    when two threads ask for it together."""
    import selftest_scratch as SS
    import numcodecs
    rng = np.random.default_rng(3)
    a = rng.integers(0, 255, (3, 300, 400), dtype=np.uint8)
    a[:, :128, 128:256] = 0
    with SS.scratch('readerv2_build_io') as td:
        # Zarr v2 written as the C converter writes it (.zarray + whole chunks, the all-zero chunk absent), plain and
        # '/'-keyed, and once blosc-compressed (read through zarr)
        for i, (sep, codec) in enumerate((('.', None), ('/', None), ('.', numcodecs.Blosc(cname='lz4')))):
            zp = Path(td) / f'v{i}.zarr'
            zp.mkdir()
            (zp / '.zarray').write_text(json.dumps(dict(
                zarr_format=2, shape=list(a.shape), chunks=[3, 128, 128], dtype='|u1', fill_value=0, order='C',
                filters=None, compressor=codec.get_config() if codec else None, dimension_separator=sep)))
            for cy in range(3):
                for cx in range(4):
                    if (cy, cx) == (0, 1):
                        continue
                    c = np.zeros((3, 128, 128), np.uint8)
                    part = a[:, cy * 128:cy * 128 + 128, cx * 128:cx * 128 + 128]
                    c[:, :part.shape[1], :part.shape[2]] = part
                    p = zp / f'0{sep}{cy}{sep}{cx}'
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(codec.encode(c.tobytes()) if codec else c.tobytes())
            z = zarr.open(str(zp), mode='r')
            for r0, r1, c0, c1 in ((0, 300, 0, 400), (5, 131, 120, 260), (299, 300, 399, 400), (127, 129, 127, 129)):
                got = read_rect(zp, z, r0, r1, c0, c1, threads=3)
                assert np.array_equal(got, a[:, r0:r1, c0:c1]), ('read_rect', sep, comp, r0, r1, c0, c1)
        tif = Path(td) / 'r.tif'
        tifffile.imwrite(tif, a[0])
        reads, orig = [], tifffile.imread

        def counting(p, *x, **k):
            reads.append(str(p))
            return orig(p, *x, **k)
        tifffile.imread = counting
        try:
            with ThreadPoolExecutor(2) as ex:
                got = list(ex.map(raster, [tif, tif]))
        finally:
            tifffile.imread = orig
            _RASTERS.pop(str(tif), None)
        assert got[0] is got[1] and reads == [str(tif)], reads
        pk = Path(td) / 'pack'                         # refreshable only once build_region wrote region.json (last)
        pk.mkdir()
        assert not pack_built(pk)
        np.save(pk / 'stack.npy', a[:, :2, :2])
        assert not pack_built(pk)
        H.write(pk / 'region.json', dict(name='R'))
        assert pack_built(pk)
    # a sheet entry may set its lines' CT view (annotator-first sheets: the max of each line's own stack)
    assert sheet_cfg(dict(ct_view='bake'), dict(ct_view='stack'))['ct_view'] == 'stack'
    assert sheet_cfg(dict(ct_view='bake'), dict(name='x'))['ct_view'] == 'bake'
    # a scroll's default line stacks (2026-10-22): its sheets and their lines take it unless they name their own
    by_scroll = dict(line_stacks_by_scroll=dict(PHercW=LS.WINDOW))
    assert sheet_cfg(by_scroll, dict(name='x', scroll='PHercW'))['line_stacks'] == LS.WINDOW
    assert sheet_cfg(by_scroll, dict(name='x', scroll='PHercO')) is by_scroll
    assert sheet_cfg(by_scroll, dict(name='x')) is by_scroll
    assert sheet_cfg(by_scroll, dict(name='x', scroll='PHercW', line_stacks='stack'))['line_stacks'] == 'stack'
    print('  build io (read_rect, raster cache, refreshable packs): ok', flush=True)


def selftest_empty_regions():
    """A region with nothing painted gets no labels file and reads as empty; a painted one is unchanged; the maps
    go to painted sheets only, a fresh line on a painted sheet included (2026-10-08)."""
    import selftest_scratch as SS
    ws = SS.make('rv2a_empty')
    try:
        specs = [('P', 'S1'), ('E', 'S2'), ('F', 'S1')]          # painted; on an unpainted sheet; fresh on a painted one
        for name, sheet in specs:
            d = ws / 'regions' / name
            d.mkdir(parents=True)
            Image.fromarray(np.full((100, 300), 255, np.uint8)).save(d / 'valid.png')
            H.write(d / 'region.json', dict(name=name, box='PHercZ', width=300, height=100, depth=21, centre=10, sheet=sheet,
                                            fragments=[dict(piece=0, line=0, page=[0, 0, 300, 100], crop=[0, 0, 300, 100],
                                                            source=[0, 0, 300, 100])]))
        H.write(ws / 'workspace.json', dict(regions=[dict(name=n, dir=f'regions/{n}', box='PHercZ') for n, _ in specs],
                                            verify_areas=[]))
        (ws / 'labels').mkdir()

        def stroke(c, x, y):
            return json.dumps(dict(cls=c, erase=False, radius=4, pts=[[x, y], [x + 40, y]], view=dict(f='sheet'))) + '\n'
        (ws / 'labels' / 'P_edits.jsonl').write_text(stroke('ink', 60, 50) + stroke('notink', 200, 50), encoding='utf-8')
        (ws / 'labels' / 'E_edits.jsonl').write_text(stroke('unsure', 60, 50), encoding='utf-8')   # unsure only: empty
        rd = new_run(ws)
        summ = build_labels(ws, rd)
        assert (rd / 'labels_P.npz').exists() and not (rd / 'labels_E.npz').exists() and not (rd / 'labels_F.npz').exists()
        assert summ['regions']['P']['empty'] is False and summ['regions']['E']['empty'] is True
        assert summ['regions']['F']['empty'] is True and summ['regions']['E']['strokes'] == 1
        assert set(load_labels(ws, rd)) == {'P'}
        L = load_region_labels(rd, 'E', (100, 300))
        full = dict(np.load(rd / 'labels_P.npz'))
        assert set(L) == set(full) and all(L[k].shape == full[k].shape and L[k].dtype == full[k].dtype for k in L)
        assert not L['pos'].any() and not L['neg'].any() and (L['stroke'] == -1).all()
        assert load_region_labels(rd, 'P', (100, 300))['pos'].sum() == full['pos'].sum() > 0
        assert painted_sheets(summ, ws_regions(ws)) == {'S1'}                # maps on P and F, none on E
    finally:
        if sys.exc_info()[0] is None:
            SS.remove(ws)
    print('readerv2_annotate selftest: empty regions skipped, read as empty; maps on painted sheets only', flush=True)


def selftest_base_by_scroll():
    """Per-scroll base readers (2026-10-12, PHerc0211 on TM3): model_by_scroll overrides 'model' for its scroll only;
    labels and the workspace record follow it; check_bases refuses a changed file for ANY configured base; retire_base
    with a scroll's own hash moves only a base another checkpoint made."""
    if str(ROOT / 'scripts') not in sys.path:
        sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as SS
    d = SS.make('rv2a_base_by_scroll')
    a_p, b_p = d / 'a.pth', d / 'b.pth'
    a_p.write_bytes(b'base A')
    b_p.write_bytes(b'base B')
    cfg = dict(model=dict(checkpoint=str(a_p), sha256=H.sha256(a_p), label='base A'),
               model_by_scroll=dict(S2=dict(checkpoint=str(b_p), sha256=H.sha256(b_p), label='base B')))
    assert base_spec(None, cfg)['sha256'] == H.sha256(a_p) and base_spec('S1', cfg)['sha256'] == H.sha256(a_p)
    assert base_spec('S2', cfg) == dict(checkpoint=str(b_p), sha256=H.sha256(b_p), label='base B')
    assert base_label(cfg) == 'base A' and base_label(cfg, 'S1') == 'base A' and base_label(cfg, 'S2') == 'base B'
    assert base_display(cfg) == 'base A | S2: base B' and base_display(dict(model=cfg['model'])) == 'base A'
    rec = bases_by_scroll(cfg)
    assert list(rec) == ['S2'] and rec['S2']['sha256'] == H.sha256(b_p) and rec['S2']['label'] == 'base B'
    assert region_scroll(dict(scroll='S2')) == 'S2' and region_scroll(dict(box='S2_c')) == 'S2'
    assert region_scroll(dict(name='synthetic')) is None
    check_bases(cfg)
    b_p.write_bytes(b'base B, retrained')                     # a changed per-scroll base is refused, not used
    try:
        check_bases(cfg)
        raise AssertionError('check_bases accepted a changed per-scroll base')
    except SystemExit as e:
        assert 'for S2' in str(e)
    # a region of S2 holding the default base's map: switching S2 to its own base retires it; S1's region keeps its
    r2, r1 = d / 'R2', d / 'R1'
    for r, nm in ((r2, 'R2'), (r1, 'R1')):
        (r / 'ft_maps').mkdir(parents=True)
        (r / 'base_prob.npy').write_bytes(b'x')
        (r / 'ft_maps' / f'{nm}_k+00_base_readerv2bq.tif').write_bytes(b'x')
        (r / 'ft_maps' / f'{nm}_k+00_ftall-r01_readerv2bq.tif').write_bytes(b'x')
    i2 = dict(name='R2', scroll='S2', checks=dict(base_sha256=H.sha256(a_p)))
    i1 = dict(name='R1', scroll='S1', checks=dict(base_sha256=H.sha256(a_p)))
    new_b = 'f' * 64
    assert sorted(retire_base(r2, i2, base_spec('S2', dict(cfg, model_by_scroll=dict(S2=dict(sha256=new_b))))['sha256'])) \
        == ['R2_k+00_base_readerv2bq.tif', 'base_prob.npy']
    assert retire_base(r1, i1, base_spec('S1', cfg)['sha256']) == []
    assert (r1 / 'base_prob.npy').exists() and (r2 / 'ft_maps' / 'R2_k+00_ftall-r01_readerv2bq.tif').exists()
    assert (r2 / 'superseded_base' / H.sha256(a_p)[:12] / 'base_prob.npy').exists()
    SS.remove(d)
    print('base by scroll: OK', flush=True)


def selftest_bad_pixels():
    """The annotator's bad pixels (2026-10-08) out of training and inference, on a one-region workspace (two
    fragments, the second overlapping the first on the crop grid): replay (paint, erase, a half-written last line);
    labels and rings never on a bad pixel; a log whose bad pixels are all erased builds labels byte-identical to no log;
    training windows zero the bad voxels (never the volume on disk) and unlabel them; inference reads the volume with
    them zeroed and writes 0 there; the source pixels follow pixel_maps (a later fragment wins)."""
    import selftest_scratch as SS
    import torch
    ws = SS.make('rv2a_bad')
    try:
        d = ws / 'regions' / 'A'
        d.mkdir(parents=True)
        rng = np.random.default_rng(5)
        vol = rng.integers(1, 255, (21, 300, 900), dtype=np.uint8)
        z = zarr.open(str(d / 'layers.zarr'), mode='w', shape=vol.shape, chunks=(21, 128, 128), dtype='u1')
        z[:] = vol
        Image.fromarray(np.full((200, 700), 255, np.uint8)).save(d / 'valid.png')
        frs = [dict(piece=0, line=0, page=[0, 0, 500, 200], crop=[0, 0, 500, 200], source=[40, 50, 540, 250]),
               dict(piece=1, line=0, page=[450, 0, 700, 200], crop=[450, 0, 700, 200], source=[600, 60, 850, 260])]
        H.write(d / 'region.json', dict(name='A', box='PHercA', width=700, height=200, depth=21, centre=10,
                                        zarr=str(d / 'layers.zarr'), fragments=frs, sheet='SA'))
        H.write(ws / 'workspace.json', dict(regions=[dict(name='A', dir='regions/A', box='PHercA')], verify_areas=[]))
        lab = ws / 'labels'
        lab.mkdir()

        def st(c, x, y, r=4, erase=False, n=40):
            return json.dumps(dict(cls=c, erase=erase, radius=r, pts=[[x, y], [x + n, y]], view=dict(f='sheet'))) + '\n'
        (lab / 'A_edits.jsonl').write_text(st('ink', 60, 100) + st('ink', 300, 100) + st('notink', 470, 100),
                                           encoding='utf-8')
        # 1. no bad log: the reference labels
        rd0 = new_run(ws)
        s0 = build_labels(ws, rd0)
        L0 = dict(np.load(rd0 / 'labels_A.npz'))
        assert 'bad' not in L0 and 'bad_px' not in s0['regions']['A']
        # 2. a bad log whose pixels are all erased (and a half-written last line): byte-identical labels
        (lab / 'A_bad_edits.jsonl').write_text(st('bad', 300, 100, r=6, n=60) + st('bad', 280, 100, r=20, erase=True, n=100)
                                               + '{"cls": "bad", "era', encoding='utf-8')
        assert not replay_bad(lab, 'A', (200, 700)).any()
        rd1 = new_run(ws)
        s1 = build_labels(ws, rd1)
        assert (rd1 / 'labels_A.npz').read_bytes() == (rd0 / 'labels_A.npz').read_bytes()
        assert 'bad_px' not in s1['regions']['A']
        # 3. bad pixels over the second ink stroke and over the not-ink stroke where the fragments overlap
        (lab / 'A_bad_edits.jsonl').write_text(st('bad', 300, 100, r=6, n=60) + st('bad', 460, 100, r=6, n=30)
                                               + st('bad', 340, 100, r=3, erase=True, n=10), encoding='utf-8')
        bad = replay_bad(lab, 'A', (200, 700))
        assert bad[100, 300] and bad[100, 470] and not bad[100, 345] and not bad[100, 60] and not bad[100, 600]
        rd2 = new_run(ws)
        s2 = build_labels(ws, rd2)
        L2 = dict(np.load(rd2 / 'labels_A.npz'))
        assert np.array_equal(L2['bad'], bad)
        assert not (L2['pos'] & bad).any() and not (L2['neg'] & bad).any()          # no label, no ring on them
        assert np.array_equal(L2['pos'], L0['pos'] & ~bad) and L2['pos'][100, 342] and L2['pos'][100, 60]   # erased: x 337..353
        assert s2['regions']['A']['bad_px'] == int(bad.sum()) and s2['regions']['A']['labels_on_bad_px'] > 0
        # the source pixels: a later fragment wins where the crops overlap (crop x 450..499 -> fragment 1)
        by, bx = bad_source_pixels(frs, bad)
        fid, sx_m, sy_m = pixel_maps(frs, 700, 200)
        want = {(int(a), int(b)) for a, b in zip(sy_m[bad & (fid >= 0)], sx_m[bad & (fid >= 0)])}
        assert {(int(a), int(b)) for a, b in zip(by, bx)} == want and len(by) == int(bad.sum())
        assert (60 + 100, 600 + 470 - 450) in want and (50 + 100, 40 + 470) not in want
        # 4. training windows (sized around the labels left, so they may shrink): the bad voxels zeroed in every
        # layer and unlabelled, every other voxel the volume's; without bad pixels, the volume's exactly; the volume
        # on disk untouched
        wins = training_windows(ws, load_labels(ws, rd2), 'all', 'PHercA')
        wins0 = training_windows(ws, load_labels(ws, rd0), 'all', 'PHercA')
        assert len(wins) == len(wins0) == 2
        for w0 in wins0:
            assert np.array_equal(w0.vol, vol[:, w0.r0:w0.r0 + w0.vol.shape[1], w0.c0:w0.c0 + w0.vol.shape[2]])
        zeroed = 0
        for w in wins:
            m = (by >= w.r0) & (by < w.r0 + w.vol.shape[1]) & (bx >= w.c0) & (bx < w.c0 + w.vol.shape[2])
            yy, xx = by[m] - w.r0, bx[m] - w.c0
            ref = vol[:, w.r0:w.r0 + w.vol.shape[1], w.c0:w.c0 + w.vol.shape[2]].copy()
            ref[:, yy, xx] = 0
            assert np.array_equal(w.vol, ref) and (w.lab[yy, xx] == -1).all()
            assert len(w.pos) == int((w.lab == 1).sum()) and len(w.neg) == int((w.lab == 0).sum())
            zeroed += int(m.sum())
        assert zeroed > 0 and np.array_equal(np.asarray(zarr.open(str(d / 'layers.zarr'), mode='r')[:]), vol)
        # 5. inference: the volume read with the bad pixels zeroed; 0 on the map there; unchanged without them
        reg = ws_regions(ws)[0]
        valid = np.ones((200, 700), bool)
        v_in = open_volume(reg)
        v2, val2, nb = bad_for_inference(lab, reg, v_in, valid)
        assert nb == int(bad.sum()) and np.array_equal(val2, valid & ~bad)
        ref = vol.copy()
        ref[:, by, bx] = 0
        assert np.array_equal(v2[:, 0:300, 0:900], ref) and np.array_equal(v2[:, 100:180, 590:700], ref[:, 100:180, 590:700])

        class _Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                g = torch.Generator().manual_seed(11)
                self.k = torch.nn.Parameter(torch.randn(1, 1, 9, 9, generator=g) * 0.05, requires_grad=False)

            def forward(self, x):
                return torch.nn.functional.conv2d(x.mean(dim=2), self.k, padding=4)
        cpu = torch.device('cpu')
        got = predict_crop(_Stub(), v2, frs, [0, 0, 700, 200], cpu)
        exp = predict_crop(_Stub(), ref, frs, [0, 0, 700, 200], cpu)
        assert np.abs(got - exp).max() < 1e-6
        v3, val3, nb3 = bad_for_inference(ws / 'nolabels', reg, v_in, valid)        # no log: the same objects
        assert v3 is v_in and val3 is valid and nb3 == 0
        # 6. adopt-labels carries a region's bad log with its stroke log
        ws2 = SS.make('rv2a_bad_to')
        try:
            shutil.copytree(ws / 'regions', ws2 / 'regions')
            shutil.copy2(ws / 'workspace.json', ws2 / 'workspace.json')
            adopt_labels(ws, ws2, stamp='T')
            assert (ws2 / 'labels' / 'A_bad_edits.jsonl').read_bytes() == (lab / 'A_bad_edits.jsonl').read_bytes()
            assert np.array_equal(np.asarray(Image.open(ws2 / 'labels' / 'A_bad.png')) > 0, bad)
        finally:
            if sys.exc_info()[0] is None:
                SS.remove(ws2)
    finally:
        if sys.exc_info()[0] is None:
            SS.remove(ws)
    print('readerv2_annotate selftest: bad pixels out of the labels, the windows and the maps; none = byte-identical',
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build', 'basemaps', 'workspace', 'adopt-labels', 'run', 'labels', 'eval', 'maps',
                                    'sharpmap', 'selftest'])
    ap.add_argument('--from', dest='from_ws', default=None,
                    help='adopt-labels: the workspace whose labels to carry (built on the same sheet grids)')
    ap.add_argument('--workspace', default=None, help='the workspace folder (default: the config\'s)')
    ap.add_argument('--run', default=None, help='labels|eval|maps: an existing rNN (default: the latest)')
    ap.add_argument('--only', nargs='*', default=None, help='build: only these regions; the others stay as built')
    ap.add_argument('--ckpt', default=None, help='sharpmap: the checkpoint (a per-scroll fine-tune)')
    ap.add_argument('--scroll', default=None, help='run: train only this scroll\'s model (the explorer passes the '
                                                    'scroll on screen); sharpmap: the scroll whose regions get the maps; '
                                                    'basemaps: only this scroll\'s regions')
    ap.add_argument('--no-reverse', action='store_true',
                    help='basemaps: base maps only; the layer-reversed controls on a later call')
    ap.add_argument('--id', default=None, help='sharpmap: the catalogue id, e.g. rv2_sharp')
    ap.add_argument('--label', default=None, help='sharpmap: the catalogue label')
    ap.add_argument('--sheet-colours', action='store_true', help='sharpmap: native sheet-colour mask, separate resumable overlay')
    ap.add_argument('--refresh-maps', action='store_true',
                    help='build: rewrite built regions\' map catalogues from their sources (no new stacks or base maps)')
    ap.add_argument('--no-maps', action='store_true',
                    help='build: packs, workspace and label migration only; `basemaps` adds the base maps later')
    ap.add_argument('--no-migrate-labels', action='store_true',
                    help='build: leave retired-box label migration to a whole-workspace build')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        return selftest()
    ws = ws_dir(a.workspace)
    if a.cmd == 'build':
        return build(ws, only=a.only, refresh_maps=a.refresh_maps, maps=not a.no_maps, migrate=not a.no_migrate_labels)
    if a.cmd == 'basemaps':                          # resumable: regions already done are skipped
        cfg = config()
        check_bases(cfg)
        regs = basemap_regions(ws, only=a.only, scroll=a.scroll)
        for info in regs:          # a switched base: only the requested mutable packs may retire old maps
            d = TE.local_path(info['dir'], base=ws)
            if retire_base(d, info, base_spec(region_scroll(info), cfg)['sha256']):
                H.write(d / 'region.json', info)
                log(f"{info['name']}: retired the base map another checkpoint made")
        stamp_base(ws, cfg)
        todo = sorted(regs, key=lambda i: i['width'] * i['height'])
        unserved = unserved_lines(ws, a.only)
        rc = base_maps(ws, todo, reverse=not a.no_reverse)    # small regions first: viewable sooner
        if unserved:
            raise SystemExit(f'basemaps --only: {len(unserved)} requested line(s) are not in workspace.json (built but '
                             f'never registered? readerv2_annotate.py workspace --only ...): {", ".join(unserved)}')
        return rc
    if a.cmd == 'workspace':                         # workspace.json from the config + built packs (no pack touched)
        cfg = config()
        specs = region_specs(cfg)
        if a.only is not None:
            specs = [s for s in specs if s['name'] in a.only]
        built = [ws / 'regions' / s['name'] / 'region.json' for s in specs]
        write_workspace(ws, cfg, specs, [H.read(p) for p in built if p.exists()], updated_names=a.only)
        wr = H.read(ws / 'workspace.json')['regions']
        log(f"workspace.json rewritten: {len(wr)} regions, {sum((r.get('view') or {}).get('rotate', 0) == 180 for r in wr)}"
            f" turned 180 deg, {sum(len((r.get('view') or {}).get('pieces', [])) for r in wr)} parts turned on their own")
        return 0
    if a.cmd == 'adopt-labels':
        if not a.from_ws:
            raise SystemExit('adopt-labels needs --from <workspace>')
        rec = adopt_labels(Path(a.from_ws) if Path(a.from_ws).is_absolute() else ROOT / a.from_ws, ws)
        return 1 if any(v != 'already labelled here' for v in rec['skipped'].values()) else 0
    if a.cmd == 'sharpmap':
        if not (a.ckpt and a.scroll and a.id):
            raise SystemExit('sharpmap needs --ckpt, --scroll and --id')
        if a.sheet_colours:
            import ink_colour_overlay
            return ink_colour_overlay.run(sys.modules[__name__], ws, a.ckpt, a.scroll, a.id, a.label or a.id, only=a.only)
        return sharpmap(ws, a.ckpt, a.scroll, a.id, a.label or a.id, only=a.only)
    if a.cmd == 'run':
        return run(ws, only=a.scroll)
    have = runs(ws)
    if not have:
        raise SystemExit('no run yet: use `run`')
    run_dir = ws / 'finetune' / (a.run or have[-1])
    if a.cmd == 'labels':
        build_labels(ws, run_dir)
        return 0
    summary = H.read(run_dir / 'labels.json')
    for scroll, _ in scroll_plan(summary):
        if a.cmd == 'eval':
            evaluate(ws, run_dir, load_labels(ws, run_dir), summary, scroll)
        else:
            run_maps(ws, run_dir, scroll)
    st = H.read(run_dir / 'status.json') if (run_dir / 'status.json').exists() else {}
    if a.cmd == 'maps' and not st.get('done') and str(st.get('stage', '')).endswith(': maps'):
        # a run whose job stopped in its maps stage (2026-10-08: r40, stopped there to finish its maps with the
        # empty-sheet skip) is complete once its maps are: the 'done' run() would have written
        set_status(run_dir, 'done', done=True, finished_utc=H.now(), scrolls=[s for s, _ in scroll_plan(summary)],
                   maps_finished_by='readerv2_annotate maps')
    return 0


if __name__ == '__main__':
    import orch_failfast                                  # an uncaught error ends the job at once (user 2026-10-13)
    orch_failfast.install()
    sys.exit(main() or 0)
