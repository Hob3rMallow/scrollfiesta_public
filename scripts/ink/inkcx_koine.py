"""Train the ScrollFiesta ink reader with the Koine recipe.

Trains G12k's architecture -- vesuvius_unet_3d_stem_2d: LocalDepthFusionStem + a 2-D ResEnc U-Net, ~34.5 M params,
built from a template checkpoint's config -- from random weights (villa's InitWeights_He(0.2), as its trainer) or
from a checkpoint (init), with reader-v2's own recipe (read from its payload config):
  draws     per-step seeded batches: a fixed per-batch count per scroll (fixed_scroll_prior_stratified), a segment
            of that scroll weighted by its supervised area, a supervised pixel uniformly, the 21 x P x P window
            around it from the inkcx corpus (scripts/ink/inkcx_data.py: 21-layer uint8 caches, optional label shifts)
  mask      optional own-turn mask (scripts/ink/turnmask.py turn_mask on the full 21-layer window, its own noise
            seed), BEFORE the z cut; declared in every checkpoint (payload['turn_mask']) so every reader applies it
  z cut     the 17-layer window at offset +-z_jitter around the middle
  norm      robust MAD per sample (fl10_ink_finetune.robust_norm), THEN villa's 'default' augmentation preset
            (vendored: vendor/villa-ink-runtime/VENDORED_AUGMENTATION.md), applied to image and labels together
  loss      BCE (label smoothing .5) + soft Dice on labelled px (fl10_ink_finetune.masked_loss)
  optimiser SGD lr .01, momentum .99, Nesterov, weight decay 3e-5; diffusers cosine with linear warmup; grad clip 1;
            fp16 autocast + GradScaler (overflow steps are skipped by the scaler and counted, not fatal)
Batches depend on (seed, step) alone, so a resumed run sees exactly the batches it would have seen and two arms with
the same seed see the same draws (the mask noise has its own seed). Checkpoints load through
fl10_ink_finetune.load_model's koine branch, so every reader (annotator, inkcx_accept, the suite) can use them.

    python scripts/ink/inkcx_koine.py train <config.json> <tag>
    python scripts/ink/inkcx_koine.py chain <chain.json>      stages in order, each in its own process; a stage whose
                                                              result exists is skipped, so a relaunch resumes
    python scripts/ink/inkcx_koine.py feedrate <config.json> [batches]   one worker's batch time (CPU only; the
                                                              trainer needs workers >= rate x seconds per batch)
    python scripts/ink/inkcx_koine.py selftest
A chain (JSON) is {log_dir, steps: [{train: config, tag[, optional: true]} | {accept: {out, ref, models: {name: ckpt},
only}}]}: an optional train step that fails is logged and the chain goes on (a sweep arm that diverges), and an accept
step leaves out the models whose checkpoint does not exist; train
runs this trainer, accept runs scripts/ink/inkcx_accept.py on the frozen eval pack (pack: chain key, default
output/ink-training/eval_pack). Progress goes out as [orch] lines (scripts/pipeline_progress.py).
Config (JSON): experiment (where train/<tag>/ goes), corpus (an inkcx_data config: experiment + data block),
template (checkpoint whose config gives the architecture), init (optional), seed, steps, batch, counts {scroll:
n per batch}, sources (inkcx item sources to use), lr, momentum, nesterov, weight_decay, warmup, grad_clip, amp,
patch, depth, keep, z_jitter, augmentation ('default' | 'none'), turn_mask (null | params), workers, prefetch,
save_every, ckpt_every, log_every, compile; stop (the step this run ends at, default steps: the schedule
spans steps), source_by_scroll ({scroll key: [sources]}), drill_nan_steps (the overflow drill: NaN losses at
these steps, which the scaler must skip and the log must count); reverse_neg_frac (TM3R's reversed negatives,
turnmask_train.sample: that share of the patches, by its own seed, reversed in depth AFTER masking -- as inference
reverses a masked block -- with an all-zero target wherever the unmasked window has data; ink is one-sided); schedule ('cosine' = diffusers cosine with warmup,
the lineage's; 'wsd' = linear warmup, constant, then a linear decay to 0 over the last decay_frac of `steps`);
keep_states (steps at which the full training state -- model, optimiser, scaler -- is kept as state_stepNNNNNN.pth, the
branch points of a WSD run); init_state (a kept state to continue from: a cool-down BRANCH starts there with its own
schedule, e.g. 'wsd' with steps = the branch point + its decay and decay_frac = decay / steps); anchor (default 0 =
off: the challenger E/G recipe's anchor, inkch_train_rv2.py -- anchor x BCE toward the FROZEN init checkpoint's
probability on the unlabelled px (labels < 0), both fed the same masked input; reader-v2 + that anchor at lr 1e-3,
momentum .9, batch 32 for 12k steps is G12k); optimizer ('sgd', the default and the lineage's -- G12k and reader-v2
were both SGD, inkch_train_rv2.py; 'adamw' -- the user, 2026-10-13: "switch everything to AdamW", "there is no reason
to use SGD in this day and age" -- with betas, eps and weight_decay on the weights only, never
on biases or norm affines); label_smoothing (None = fl10_ink_finetune's inherited .5; the BCE targets are 1 - ls/2
and ls/2); gmm_ink (DivideMix's sample division on the INK labels only, from step gmm_warmup: each batch's ink px
weighted by their posterior of the low-loss component of a 2-component GMM fitted by EM to their BCE -- the generous
stroke borders and ink the rest of the data contradicts count less; not-ink keeps weight 1; the user's choice 10-13).
The log carries each class's loss, mean p and share >= .5 at every log step (fl10's class_losses). label_override
({segment name: uint8 canvas map tif} or a JSON file of it; Track C 2026-10-13): those segments' labels come from the
map (ink >= 128, not-ink <= 64, cut at the cache's origin) while their draw centres stay the control's, so a label arm
and its control see the same windows. micro_batch (0 = off): the step's batch forwarded / backwarded in
micro-batches of that size, gradients accumulated, one optimiser step -- the same draws on a smaller card (the PRO
4000's 24 GB holds batch 32 of koine, not 64; InstanceNorm3d, so no batch statistics change; the BCE accumulates
exactly, the Dice term becomes the mean of per-micro-batch Dice -- an arm and its control share the setting).
activation (null = the network as built, LeakyReLU; {"kind": "sine", "w0": 1, "first_w0": 1} = SIREN's sin(w0 x) in
place of every LeakyReLU, scripts/ink/ink_activation.py; the user, 2026-11-10: "pilot using SIREN for our ink detection,
as opposed to leakyrelu"): declared in the checkpoint (payload['activation']) so every reader installs it; from random
weights only, or continuing a checkpoint that declares the same.
The model's initial weights come from torch.manual_seed(seed): arms with one seed start from the same weights.
gutter_separation optionally compares weak human-labelled ink with strong guarded human negatives.
It requires gutter_batch_normalize and adds no gradient on unknown or non-human-labelled pixels.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import signal
import sys
import time
from pathlib import Path

import numpy as np
import ink_context

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / 'scripts', ROOT / 'scripts' / 'first_letters', ROOT / 'vendor' / 'villa-ink-runtime',
          ROOT / 'python' / 'src'):              # allow a checkout without an editable scrollunwrap installation
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEFAULTS = dict(seed=42, batch=64, lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5, warmup=500, grad_clip=1.0,
                amp='fp16', patch=128, depth=17, keep=21, z_jitter=2, augmentation='default', turn_mask=None,
                workers=24, prefetch=4, save_every=1000, ckpt_every=5000, log_every=50, compile=False, init=None,
                sources=None, source_by_scroll=None, label_shift=None, stop=None, drill_nan_steps=None,
                schedule='cosine', decay_frac=0.2, keep_states=None, init_state=None, exclude_items=None,
                require_items=None, reverse_neg_frac=0.0, anchor=0.0, optimizer='sgd', betas=(0.9, 0.999), eps=1e-8, label_smoothing=None, gmm_ink=False, gmm_warmup=100,
                gmm_iters=12, label_override=None, micro_batch=0, gutter=None, background_floor=False, gutter_batch_normalize=False, target_depth_position=None, depth_position_lr_scale=1., gutter_separation=None, activation=None,
                human_edge_fill=0, dice_weight=1.0)
# 2026-11-14 (the user, relaying another competitor's recipe: "about half of every training batch is hand-traced data, with
# background labeled right up to the stroke edges, so the model gets punished for bleeding ... also no dice loss, and trained
# from scratch"; and "we should train on the entire dang corpus"):
#   counts keys '<scroll>:human' / '<scroll>:dense' draw only that group's segments of the scroll (human = kind human or ir,
#             the hand-traced sets; dense = the teacher / paired / pseudo maps); a plain '<scroll>' key draws from all of them
#             by supervised area, as before. So "half of every batch hand-traced" is a count, not a hope.
#   human_edge_fill (px, 0 = off): on hand-traced segments, papyrus within this many px of supervised ink that is unsupervised
#             and not ink becomes supervised BACKGROUND (the anti-aliased edge band and the small gaps a tracing leaves
#             round its strokes): a model that bleeds past the stroke edge is punished. Dense maps keep their ignored band.
#   dice_weight (1 = the lineage's BCE + soft Dice; 0 = BCE alone).


def group_of(s):
    """'human' for the hand-traced kinds (human, ir), 'dense' for the dense label maps (teacher, pseudo)."""
    return 'human' if getattr(s, 'kind', None) in ('human', 'ir') else 'dense'


def segment_paper(s):
    """(H, W) bool: where the segment's central layer has data (dense: vol; tiled: painted tiles)."""
    mid = int(s.D) // 2
    if getattr(s, 'tiles', None) is None:
        return np.asarray(s.vol[mid]) > 0
    paper = np.zeros((int(s.H), int(s.W)), bool)
    for (ty, tx), t in s.tmap.items():
        paper[ty * 128:(ty + 1) * 128, tx * 128:(tx + 1) * 128] = s.cov[t] & (np.asarray(s.tiles[t, mid]) > 0)
    return paper


def edge_fill(s, radius):
    """Background right up to the stroke edges on one segment: papyrus within `radius` px (a disk) of its supervised ink
    that is unsupervised and not ink becomes supervised background. Returns the pixels added (the draw pool is rebuilt)."""
    from scipy import ndimage as ndi
    radius = int(radius)
    ink = s.ink & s.sup
    if radius <= 0 or not ink.any():
        return 0
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    near = ndi.binary_dilation(ink, structure=(yy * yy + xx * xx) <= radius * radius)
    add = near & ~s.sup & ~s.ink & segment_paper(s)
    n = int(add.sum())
    if n:
        s.sup = s.sup | add
        s.finish(int(getattr(s, 'sup_stride', 1) or 1))
    return n


def extra_segments(k, c, DATA):
    """Captured annotation corpora beside the corpus (2026-11-15, task #1: "build a new 'our model' ink model with all of
    the extra data we can scrape up"): config "extra_manifests" = [{"manifest": path, "um": default, "scroll": override,
    "exclude": [item names]}]. A manifest's items (scripts/ink/label_capture.py, or the Studio import) are inkcx_data
    seg_cache files in <manifest dir>/seg_cache, loaded like the corpus's own (its sup_stride and mmap); name, scroll,
    kind and source come from the manifest item; a missing um takes the entry's default."""
    out = []
    st = int(c.get('data', {}).get('sup_stride', 1))
    mm = bool(c.get('data', {}).get('mmap', False))
    for e in k.get('extra_manifests') or ():
        e = dict(manifest=e) if isinstance(e, str) else dict(e)
        mp = rel(e['manifest'])
        man = read_json(mp)
        d = mp.parent / (man.get('cache_dir') or 'seg_cache')
        skip = set(e.get('exclude') or ())
        n0 = len(out)
        for it in man['items']:
            if it['name'] in skip:
                continue
            stem = it['lab'][:-len('.lab.npz')]
            paths = dict(vol=d / it['vol'] if it.get('vol') else d / f'{stem}.vol.npy', lab=d / it['lab'],
                         tiles=d / f'{stem}.tiles.npy', tidx=d / f'{stem}.tidx.npy', cov=d / f'{stem}.cov.npy')
            s = DATA.load_seg(paths, st, mmap=mm)
            s.name, s.kind = it['name'], it.get('kind') or s.kind
            s.scroll = e.get('scroll') or it.get('scroll') or s.scroll
            s.obj = it.get('obj') or s.obj
            um = it.get('um')
            s.um = float(um if um is not None else (e.get('um') if e.get('um') is not None else s.um))
            s.ink_label_source = it.get('source') or man.get('source') or 'extra'
            out.append(s)
        log(f"extra manifest {mp}: {len(out) - n0} segments ({sum(int(x.sup.sum()) for x in out[n0:]):,} supervised px)")
    return out


FL_STATUS = 'configs/ink/fl_prize_status.json'


def fl_prize_gate(segs, k, status_path=FL_STATUS):
    """The user, 2026-11-15: "0358 labels cannot be in the mega-ink corpus as 0358 has not - yet! - gotten a first letters
    prize." A run refuses any segment on a scroll that configs/ink/fl_prize_status.json lists in_contention, unless its
    config names that scroll in allow_in_contention (a reader of that scroll's own submission, never a base model).
    Returns the in-contention scroll keys."""
    p = rel(status_path)
    if not p.exists():
        raise SystemExit(f'{p} is missing: a run cannot check its corpus against the First Letters prize status')
    held = {scroll_key(x) for x in read_json(p).get('in_contention', ())}
    allow = {scroll_key(x) for x in (k.get('allow_in_contention') or ())}
    bad = sorted(({scroll_key(s.scroll) for s in segs} & held) - allow)
    if bad:
        names = [s.name for s in segs if scroll_key(s.scroll) in bad][:6]
        raise SystemExit(f'the corpus holds scrolls still in First Letters contention: {bad} (e.g. {names}); their labels '
                         f'stay out until the scroll wins ({status_path})')
    return held


def corpus_summary(segs, k, fill_stats=None):
    """What a run trained on, for its run.json and its checkpoint: segments, supervised and ink px per source / group /
    scroll, and the per-batch composition its counts ask for."""
    rows = {}
    for s in segs:
        key = f"{getattr(s, 'ink_label_source', '?')}|{group_of(s)}|{scroll_key(s.scroll)}"
        r = rows.setdefault(key, dict(segments=0, supervised_px=0, ink_px=0))
        r['segments'] += 1
        r['supervised_px'] += int(s.sup.sum())
        r['ink_px'] += int((s.ink & s.sup).sum())
    per_group = {}
    for key, n in k['counts'].items():
        g = key.split(':', 1)[1] if ':' in key else 'any'
        per_group[g] = per_group.get(g, 0) + int(n)
    return dict(by_source_group_scroll=rows, batch_counts=dict(k['counts']), batch_by_group=per_group,
                human_edge_fill=dict(radius=int(k.get('human_edge_fill') or 0), added_px=fill_stats or {}),
                dice_weight=float(k.get('dice_weight', 1.0)))


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def rel(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, p)


def scroll_key(scroll):
    """'PHerc0139' / 'PHercParis4' -> '0139' / 'Paris4' (reader-v2's fixed_scroll_prior keys)."""
    return str(scroll).replace('PHerc', '')


def lr_mult(step, steps, warmup):
    """diffusers get_cosine_schedule_with_warmup (num_cycles .5): linear warmup, then cosine to 0."""
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, steps - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * prog)))


def lr_mult_wsd(step, steps, warmup, decay_frac):
    """Warmup-stable-decay: linear warmup, 1 until the last decay_frac of the run, then linear to 0 at `steps`."""
    if step < warmup:
        return step / max(1, warmup)
    d0 = steps - int(round(decay_frac * steps))
    if step < d0:
        return 1.0
    return max(0.0, (steps - step) / max(1, steps - d0))


def schedule_mult(k, step, steps):
    if k.get('schedule', 'cosine') == 'wsd':
        return lr_mult_wsd(step, steps, k['warmup'], float(k['decay_frac']))
    return lr_mult(step, steps, k['warmup'])


def step_seed(seed, step, salt=0):
    """A 32-bit seed from (seed, step, salt) for the global RNGs of the worker that builds this batch."""
    h = hashlib.blake2b(f'{seed}:{step}:{salt}'.encode(), digest_size=4).digest()
    return int.from_bytes(h, 'little')


# ------------------------------------------------------------------------------------------- normalisation
def _quantiles(a, qs):
    """torch.quantile(a, qs) (interpolation 'linear', float32 ranks and weights) of a 1-D float32 array by O(n)
    partitions instead of torch's full sort."""
    n = a.size
    ranks = [np.float32(q) * np.float32(n - 1) for q in qs]
    lows = [int(np.floor(r)) for r in ranks]
    idx = sorted(set(lows) | {min(n - 1, lo + 1) for lo in lows})
    part = np.partition(a, idx)
    out = []
    for r, lo in zip(ranks, lows):
        hi = min(n - 1, lo + 1)
        w = np.float32(r - np.float32(lo))
        out.append(np.float32(part[lo] + w * (part[hi] - part[lo])))
    return out


def robust_norm_np(x):
    """fl10_ink_finetune.robust_norm (koine normalize_robust per sample) in numpy for the CPU loader workers: the
    same clip to the 1/99 percentiles, (x - median) / (1.4826 MAD) and fallbacks, by partitions. torch.quantile's
    three sorts per sample were 91% of a worker's time on the worker (2.41 of 2.65 s per batch of 64, 2026-10-12)."""
    x = np.asarray(x, np.float32)
    b = x.shape[0]
    f = x.reshape(b, -1)
    out = np.empty_like(f)
    for i in range(b):
        fi = f[i]
        lo, hi = _quantiles(fi, (0.01, 0.99))
        std_pre = np.float32(fi.std())
        g = np.minimum(np.maximum(fi, lo), hi)
        med = _quantiles(g, (0.5,))[0]
        mad = np.float32(1.4826) * _quantiles(np.abs(g - med), (0.5,))[0]
        span = (hi - lo) / np.float32(2.0)
        scale = mad if mad >= 1e-6 else (std_pre if std_pre >= 1e-6 else (span if span >= 1e-6 else np.float32(1.0)))
        with np.errstate(divide='ignore', invalid='ignore'):
            out[i] = np.nan_to_num((g - med) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    return out.reshape(x.shape)


# --------------------------------------------------------------------------------------------------- batches
class Batches:
    """Map-style batch source: batch(step) depends on (seed, step) only. Holds the corpus segments grouped by scroll
    (memory-mapped caches are shared with DataLoader workers by fork on Linux)."""

    def __init__(self, segs, counts, k):
        self.k = k
        self.counts = {s: int(n) for s, n in sorted(counts.items())}
        self.groups = {}
        for s in segs:
            self.groups.setdefault(scroll_key(s.scroll), []).append(s)
            self.groups.setdefault(f'{scroll_key(s.scroll)}:{group_of(s)}', []).append(s)   # '0139:human', '0139:dense'
        missing = [s for s in self.counts if s not in self.groups]
        if missing:
            raise ValueError(f'batch counts name scrolls with no segment in the corpus: {missing}')
        self.weights = {}
        for key, lst in self.groups.items():
            w = np.array([max(1, len(s.sup_idx)) for s in lst], np.float64)
            self.weights[key] = w / w.sum()
        self.aug = None
        self.mask_params = k['turn_mask']

    def __len__(self):
        return 1 << 40

    def _augmenter(self):
        if self.aug is None and self.k['augmentation'] != 'none':
            from vesuvius.ink_detection.data.augmentations import build_augmentations
            self.aug = build_augmentations(self.k['augmentation'], (self.k['depth'], self.k['patch'], self.k['patch']),
                                           rotation_axes=(0,))
        return self.aug

    def draws(self, step):
        """The batch's draws (segment, y0, x0, z offset) from the draw RNG alone."""
        rng = np.random.default_rng([int(self.k['seed']), int(step)])
        P, J = self.k['patch'], self.k['z_jitter']
        out = []
        for key, n in self.counts.items():
            lst, w = self.groups[key], self.weights[key]
            for _ in range(n):
                s = lst[int(rng.choice(len(lst), p=w))]
                cy, cx = s.sup_idx[int(rng.integers(len(s.sup_idx)))]
                out.append((s, int(cy) - P // 2, int(cx) - P // 2, int(rng.integers(-J, J + 1))))
        return out

    def raw(self, step):
        """(X uint8 (B, keep, P, P), Y int8 (B, P, P)) before masking: the windows of the batch's draws."""
        P, keep = self.k['patch'], self.k['keep']
        d = self.draws(step)
        X = np.zeros((len(d), keep, P, P), np.uint8)
        Y = np.full((len(d), P, P), -1, np.int8)
        for i, (s, y0, x0, _) in enumerate(d):
            x, lab = s.window(0, keep, y0, x0, P)
            X[i], Y[i] = x, lab
        if self.k.get('gutter'):
            import ink_gutter as G
            return X, Y, [z for *_, z in d], np.array([G.trusted_segment(s) for s, *_ in d], bool)
        return X, Y, [z for *_, z in d]

    def __getitem__(self, step):
        import random
        import torch
        import fl10_ink_finetune as F
        torch.set_num_threads(1)
        raw = self.raw(step)
        X, Y, zoff = raw[:3]
        trusted = raw[3] if len(raw) == 4 else None
        X0 = X                                            # as rendered (uint8): where the window has data
        if self.mask_params is not None:                  # own-turn mask on the FULL 21-layer window, own noise seed
            import turnmask as TMK
            mrng = np.random.default_rng([int(self.k['seed']) + 1, int(step)])
            Xm = np.empty(X.shape, np.float32)
            for i in range(len(X)):
                Xm[i], _ = TMK.turn_mask(X[i], self.k['keep'] // 2, rng=mrng, params=self.mask_params)
            X = Xm
        D, keep = self.k['depth'], self.k['keep']
        mid = (keep - D) // 2
        Xz = np.stack([X[i, mid + z:mid + z + D] for i, z in enumerate(zoff)]).astype(np.float32)
        reversed_samples = np.zeros(len(Xz), dtype=bool)
        rev = float(self.k.get('reverse_neg_frac') or 0.0)
        if rev > 0:                                       # TM3R's reversed negatives, their own draws
            rrng = np.random.default_rng([int(self.k['seed']) + 2, int(step)])
            for i in np.nonzero(rrng.random(len(Xz)) < rev)[0]:
                Xz[i] = Xz[i][::-1].copy()
                reversed_samples[i] = True
                data = X0[i, mid + zoff[i]:mid + zoff[i] + D].max(0) > 0
                Y[i] = np.where(data, 0, -1).astype(np.int8)
                if trusted is not None:
                    trusted[i] = False  # reverse negatives are not human-annotated blank gutters
        xt = torch.from_numpy(robust_norm_np(Xz))             # (B, D, P, P), per sample (== F.robust_norm)
        yt = torch.from_numpy(Y.astype(np.float32))
        aug = self._augmenter()
        if aug is not None:
            seed = step_seed(self.k['seed'], step, 2)
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            outx, outy = [], []
            for i in range(len(xt)):
                lab = yt[i][None, None].expand(1, D, *yt.shape[1:]).clone()
                o = aug(image=xt[i][None].clone(), lab=lab)
                outx.append(o['image'][0])
                outy.append(o['lab'][0, 0])
            xt, yt = torch.stack(outx), torch.stack(outy)
        result = xt[:, None].contiguous(), yt.round().to(torch.int64)
        flags = torch.from_numpy(trusted) if trusted is not None else None
        if self.k.get('target_depth_position'):
            import ink_depth_position as DP
            return (*result, flags, DP.training_planes(D, keep, zoff, reversed_samples))
        return (*result, flags) if flags is not None else result


def worker_ignores_term(_):
    """A stop TERMs the job's whole process group. A worker that died of it fires torch's SIGCHLD handler in the
    trainer, which raised 'DataLoader worker killed' in the middle of the TERM save (job 6107, 2026-10-12). Workers
    ignore TERM; the trainer finishes its step, saves, exits and shuts them down (remote_run KILLs after 30 s)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def loader(batches, start, steps, k):
    """The DataLoader over steps start..steps-1 (Linux: fork workers share the memory-mapped corpus)."""
    import torch
    W = int(k['workers'])
    kw = dict(batch_size=None, sampler=range(start, steps), num_workers=W, pin_memory=torch.cuda.is_available())
    if W > 0:
        kw.update(prefetch_factor=int(k['prefetch']), persistent_workers=True, worker_init_fn=worker_ignores_term,
                  multiprocessing_context='fork' if platform.system() != 'Windows' else 'spawn')
    return torch.utils.data.DataLoader(batches, **kw)


# ----------------------------------------------------------------------------------------------------- model
def template_config(template):
    if Path(template).suffix.lower() == '.json':
        return read_json(rel(template))
    import torch
    return torch.load(str(rel(template)), map_location='cpu', weights_only=False)['config']


def build(cfg_raw, dev, init=None, activation=None):
    """The koine network of a (raw) training config: villa's InitWeights_He(0.2) on every conv, or an init
    checkpoint's weights; wrapped for the 2-D ink logits. Returns (net, wrapper). activation: a declared activation
    in place of the built LeakyReLU (scripts/ink/ink_activation.py; None = the network as built, or the init
    checkpoint's own declaration), installed before any weights."""
    import torch
    from scrollunwrap.ink9um import activate_vendored_runtime
    activate_vendored_runtime()
    from koine_machines.inference import infer as I
    from koine_machines.models.input_padding import configured_input_pad_depth
    from koine_machines.models.make_model import make_model
    cfg = I.normalize_training_config_for_inference(cfg_raw)
    import ink_depth_position as DP
    net = DP.install(make_model(DP.builder_config(cfg)), cfg)
    import ink_activation as ACT
    if init:
        payload = torch.load(str(rel(init)), map_location='cpu', weights_only=False)
        declared = ACT.declaration(payload.get('activation'))
        if activation is not None and ACT.declaration(activation) != declared:
            raise ValueError(f'activation {activation!r} differs from the init checkpoint\'s {declared!r}: weights do not carry over')
        ACT.install(net, declared)
        _, sd = I.extract_state_dict_entry_from_payload(payload, rel(init), prefer_ema=True)
        inc = net.load_state_dict(sd, strict=False)
        DP.check_loaded_state(inc, cfg, payload['config'])
    else:
        ACT.install(net, activation)
        he_init(net, ACT.init_gain(activation))
    wrap = I.TargetHeadWrapper(net, target_name=I.infer_target_name_from_config(cfg),
                               input_pad_depth_to=configured_input_pad_depth(cfg))
    DP.bind(wrap, cfg.get('target_depth_position'))
    return net.to(dev), wrap.to(dev)


def he_init(net, neg_slope=0.2):
    """villa's InitWeights_He(neg_slope) (vesuvius.models.utils, as its ink trainer applies it): kaiming normal on every
    Conv2d / Conv3d / ConvTranspose weight that requires grad (unless marked _skip_weight_init), zero biases."""
    import torch.nn as nn
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            if getattr(m, '_skip_weight_init', False) or not m.weight.requires_grad:
                continue
            nn.init.kaiming_normal_(m.weight, a=neg_slope)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def declaration(params):
    if params is None:
        return None
    import turnmask as TMK
    return TMK.declaration(params)


def payload_of(net, cfg_raw, step, k, tag, extra=None):
    import ink_depth_position as DP
    return dict(model=net.state_dict(), config=DP.checkpoint_config(cfg_raw), step=int(step), turn_mask=declaration(k['turn_mask']),
                activation=getattr(net, 'declared_activation', None),     # None: the network as built (ink_activation.py)
                train=dict(tag=tag, trainer='scripts/ink/inkcx_koine.py', recipe={x: k[x] for x in sorted(k)
                           if x not in ('corpus',)}, **(extra or {})))


# ----------------------------------------------------------------------------------------------------- train
def merged(conf):
    k = dict(DEFAULTS)
    k.update(conf)
    if k.get('target_depth_position'):
        import ink_depth_position as DP
        k['target_depth_position'] = DP.validate(k['target_depth_position'])
        if not math.isfinite(k['depth_position_lr_scale']) or k['depth_position_lr_scale'] <= 0:
            raise ValueError('Depth-position learning-rate scale must be positive and finite')
        if k['depth'] != 17 or k['keep'] != 21 or not 0 <= k['z_jitter'] <= 2:
            raise ValueError('Depth-position training requires 17 of 21 layers with jitter <= 2')
        if k['augmentation'] not in ('none', 'default', 'spatial_only', 'spatial_intensity_no_clip'):
            raise ValueError('Unknown depth-coordinate behavior for this augmentation')
    if not isinstance(k['background_floor'], bool):
        raise ValueError('background_floor must be an explicit boolean')
    if k['background_floor'] and not k.get('gutter'):
        raise ValueError('background_floor requires the guarded gutter objective')
    if not isinstance(k['gutter_batch_normalize'], bool):
        raise ValueError('gutter_batch_normalize must be an explicit boolean')
    if k['gutter_batch_normalize'] and not k.get('gutter'):
        raise ValueError('gutter_batch_normalize requires the guarded gutter objective')
    if k.get('gutter'):
        import ink_gutter as G
        G.validate(k['gutter'])
        if k.get('gmm_ink') or k.get('label_override'):
            raise ValueError('gutter supervision cannot use GMM or replaced/pseudo human labels')
    if k.get('gutter_separation') is not None:
        import ink_gutter_separation as GS
        GS.validate(k['gutter_separation'])
        if not k.get('gutter') or not k['gutter_batch_normalize']:
            raise ValueError('gutter_separation requires guarded, batch-normalized human supervision')
    return k


def gutter_batch_terms(labels, trusted, k, micro_count):
    """Precompute guards and the tail denominator over the full optimizer batch.

    The trainer divides each microbatch loss by micro_count. Dividing the
    eligible sample count by the same factor here makes every eligible sample
    contribute equally, including when some microbatches have no guarded blank.
    Disabled recipes preserve their original arithmetic.
    """
    if not k.get('gutter_batch_normalize'):
        return None, None
    if not isinstance(micro_count, int) or isinstance(micro_count, bool) or micro_count < 1:
        raise ValueError('micro_count must be a positive integer')
    import torch
    import ink_gutter as G
    blank = G.blank_mask(labels, trusted, int(k['gutter']['guard_px']))
    eligible = blank.flatten(1).any(1).sum().clamp(min=1)
    denominator = eligible.to(dtype=torch.float32)/micro_count
    return blank, denominator


def load_segments(k):
    import inkcx_data as DATA
    c = read_json(rel(k['corpus'])) if isinstance(k['corpus'], str) else dict(k['corpus'])
    if k.get('label_shift') is not None:
        c.setdefault('data', {})['label_shift'] = k['label_shift']
    segs = DATA.load_corpus(c, log=False)
    plan = {it['name']: it for it in DATA.read_plan(c)['items']}
    segs = select(segs, {n: it.get('source') for n, it in plan.items()}, k.get('sources'), k.get('source_by_scroll'),
                  k.get('exclude_items'))
    for s in segs:
        s.ink_label_source = plan[s.name].get('source')
    segs += extra_segments(k, c, DATA)
    fl_prize_gate(segs, k)
    fill = int(k.get('human_edge_fill') or 0)
    k['_edge_fill_stats'] = {}
    if fill > 0:                        # 2026-11-14: background right up to the stroke edges on the hand-traced sets
        for s in segs:
            if group_of(s) == 'human':
                n = edge_fill(s, fill)
                key = s.ink_label_source or '?'
                k['_edge_fill_stats'][key] = k['_edge_fill_stats'].get(key, 0) + n
        log(f'human_edge_fill {fill} px: background added round the strokes of the hand-traced sets: '
            + ', '.join(f'{src} {n:,} px' for src, n in sorted(k['_edge_fill_stats'].items())))
    ov = k.get('label_override')
    if ov:                              # Track C (2026-10-13): {segment name: canvas map tif} or a JSON file of it;
        ov = read_json(rel(ov)) if isinstance(ov, str) else dict(ov)       # the draws stay the control's
        hit = [s for s in segs if s.name in ov]
        for s in hit:
            st = DATA.override_labels(s, rel(ov[s.name]))
            log(f"{s.name}: labels overridden by {Path(ov[s.name]).name}: sup {st['sup']:,} ink {st['ink']:,}, "
                f"{100 * st['drawn_supervised']:.1f}% of the {st['draws']:,} draw centres supervised")
        missing = sorted(set(ov) - {s.name for s in hit})
        if missing:
            log(f'label_override: {len(missing)} names not in this stage\'s segments: {", ".join(missing[:6])}')
        if not hit:
            raise SystemExit('label_override names none of the loaded segments')
    return segs


def select(segs, source_of, sources=None, source_by_scroll=None, exclude=None):
    """The segments a stage draws from: sources = the inkcx item sources allowed for every scroll; source_by_scroll =
    {scroll key: [sources]} for a stage whose scrolls draw from different sources (B0 stage 2: 0139 from its human
    sets only, 0009B from its teacher maps)."""
    out = []
    exclude = set(exclude or ())                      # e.g. the sparse human twins of the dense pseudo wraps
    for s in segs:
        src = source_of.get(s.name)
        if s.name in exclude:
            continue
        if sources and src not in set(sources):
            continue
        if source_by_scroll is not None:
            allowed = source_by_scroll.get(scroll_key(s.scroll))
            if allowed is None or src not in set(allowed):
                continue
        out.append(s)
    return out


def make_optimizer(net, k):
    """SGD (momentum, Nesterov, weight decay on every parameter: the koine lineage's) or AdamW (decoupled weight decay on
    the weights -- ndim >= 2 -- only, none on biases and norm affines, the usual AdamW practice)."""
    import torch
    params = [q for q in net.parameters() if q.requires_grad]
    kind = str(k.get('optimizer') or 'sgd').lower()
    if k.get('target_depth_position'):
        import ink_depth_position as DP
        groups = DP.parameter_groups(net, k['weight_decay'], kind, k['depth_position_lr_scale'])
        if kind == 'sgd':
            return torch.optim.SGD(groups, lr=k['lr'], momentum=k['momentum'], nesterov=bool(k['nesterov']))
        return torch.optim.AdamW(groups, lr=k['lr'], betas=tuple(k['betas']), eps=float(k['eps']))
    if kind == 'sgd':
        return torch.optim.SGD(params, lr=k['lr'], momentum=k['momentum'], nesterov=bool(k['nesterov']),
                               weight_decay=k['weight_decay'])
    if kind != 'adamw':
        raise SystemExit(f'unknown optimizer {kind!r} (sgd | adamw)')
    decay = [q for q in params if q.ndim >= 2]
    rest = [q for q in params if q.ndim < 2]
    return torch.optim.AdamW([dict(params=decay, weight_decay=float(k['weight_decay'])), dict(params=rest, weight_decay=0.0)],
                             lr=k['lr'], betas=tuple(float(b) for b in (k.get('betas') or (0.9, 0.999))),
                             eps=float(k.get('eps') or 1e-8))


def gmm_ink_weights(per, lab, iters=12):
    """Per-pixel weights (B, h, w): ink px = posterior of the low-loss component of a two-component 1-D Gaussian
    mixture fitted by EM to the ink px's min-max-normalised losses; not-ink px 1; unlabelled 0 (readerv2_annotate
    .gmm_clean, cls='ink')."""
    import math as _m
    import torch
    m = lab >= 0
    cand = m & (lab == 1)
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
        lp = -0.5 * (v[:, None] - mu) ** 2 / var - 0.5 * torch.log(2 * _m.pi * var) + torch.log(pi)
        r = torch.softmax(lp, 1)
        nk = r.sum(0).clamp(min=1e-6)
        mu = (r * v[:, None]).sum(0) / nk
        var = (r * (v[:, None] - mu) ** 2).sum(0) / nk + 1e-4
        pi = nk / nk.sum()
    w[cand] = r[:, int(torch.argmin(mu))]
    return w


def gmm_ink_loss(logits, lab, ls, iters=12):
    """(loss, bce, dice) of fl10's masked_loss arithmetic (BCE on the smoothed targets + soft Dice) with the ink-only
    GMM weights on both terms."""
    import torch
    import torch.nn.functional as Fn
    z = logits[:, 0].float()
    y = (lab == 1).float()
    per = Fn.binary_cross_entropy_with_logits(z, y * (1 - ls) + 0.5 * ls, reduction='none')
    w = gmm_ink_weights(per, lab, iters)
    p = torch.sigmoid(z)
    bce = (per * w).sum() / w.sum().clamp(min=1)
    dice = 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)
    return bce + dice, bce, dice


def anchor_loss(logits, teacher_logits, lab):
    """The E/G recipe's anchor: BCE of the student's logits toward the frozen teacher's probability, averaged over the
    unlabelled px (lab < 0). Its gradient is zero where the student equals the teacher."""
    import torch
    import torch.nn.functional as Fn
    free = (lab < 0).float()
    t = torch.sigmoid(teacher_logits.float()[:, 0])
    a = Fn.binary_cross_entropy_with_logits(logits.float()[:, 0], t, reduction='none')
    return (a * free).sum() / free.sum().clamp(min=1)


def micro_cuts(B, mb):
    """The start of each micro-batch of a B-sample step: one cut (the whole batch) unless 0 < mb < B."""
    return list(range(0, B, mb)) if 0 < mb < B else [0]


def train(conf_path, tag):
    import torch
    k = merged(read_json(conf_path))
    out = rel(k['experiment']) / 'train' / tag
    (out / 'ckpt').mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    if not torch.cuda.is_available():
        raise SystemExit('no CUDA device: refusing to train on the CPU (check RV2A_GPU / CUDA_VISIBLE_DEVICES)')
    if k.get('cuda_memory_fraction'):
        torch.cuda.set_per_process_memory_fraction(float(k['cuda_memory_fraction']), 0)
    cfg_raw = template_config(k['template'])
    if k.get('target_depth_position'):
        cfg_raw['target_depth_position'] = dict(k['target_depth_position'])
    elif cfg_raw.get('target_depth_position'):
        raise ValueError('A positioned template requires an explicit training coordinate contract')
    torch.manual_seed(int(k['seed']))                 # the initial weights: one seed, one init across arms
    net, model = build(cfg_raw, dev, k['init'], k.get('activation'))
    cfg_raw = ink_context.training_config(cfg_raw, net, k)
    ink_context.bind(model, cfg_raw)
    if sum(int(v) for v in k['counts'].values()) != int(k['batch']):
        raise ValueError('batch must equal the sum of per-scroll counts')
    params = [p for p in net.parameters() if p.requires_grad]
    opt = make_optimizer(net, k)
    scaler = torch.amp.GradScaler('cuda', enabled=k['amp'] == 'fp16')
    amp_dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(k['amp'])
    start, overflow, nonfinite = 0, 0, 0
    rp = out / 'resume.pth'
    if not rp.exists() and k.get('init_state'):        # a branch: continue a kept training state, own schedule
        waited, limit = 0, int(k.get('wait_init_state_s') or 0)
        while not rel(k['init_state']).exists() and waited < limit:     # a branch queued beside its parent run
            if waited % 600 == 0:
                log(f"{tag}: waiting for the branch point {k['init_state']} ({waited // 60} min)")
            time.sleep(30)
            waited += 30
        st = torch.load(str(rel(k['init_state'])), map_location='cpu', weights_only=False)
        net.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        scaler.load_state_dict(st['scaler'])
        start, overflow, nonfinite = int(st['step']), int(st.get('overflow', 0)), int(st.get('nonfinite', 0))
        log(f"{tag}: branch from {k['init_state']} at step {start}")
    if rp.exists():
        st = torch.load(str(rp), map_location='cpu', weights_only=False)
        net.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        scaler.load_state_dict(st['scaler'])
        start, overflow, nonfinite = int(st['step']), int(st.get('overflow', 0)), int(st.get('nonfinite', 0))
        log(f'{tag}: resuming from step {start}')
    segs = load_segments(k)
    missing = sorted(set(k.get('require_items') or ()) - {s.name for s in segs})
    if missing:                                       # load_corpus skips uncached items silently: never train
        raise SystemExit(f'{tag}: required items not in the loaded corpus (not cached / gated?): {missing}')
    batches = Batches(segs, k['counts'], k)
    import pipeline_progress as PP
    PP.report(stage=f'train {tag}', text=f'steps {start}..{int(k.get("stop") or k["steps"])}')
    log(f"{tag}: {len(segs)} segments, per-batch counts {batches.counts}, {sum(p.numel() for p in params):,} params, "
        f"{'init ' + str(k['init']) if k['init'] else 'random init (He 0.2)'}, mask {k['turn_mask']}")
    summary = corpus_summary(segs, k, k.pop('_edge_fill_stats', None))
    run_info = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host=platform.node(), tag=tag,
                    config=k, config_path=str(conf_path), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                    segments=sorted(s.name for s in segs), corpus_summary=summary)
    write_json(out / 'run.json', run_info)
    dice_weight = float(k.get('dice_weight', 1.0))
    if dice_weight != 1.0:
        log(f'{tag}: dice weight {dice_weight:g} (0 = BCE alone)')
    # Each positioned run has a fixed context and microbatch. Avoid speculative
    # symbolic shapes when a process checks both 384px and 128px models.
    compile_kw = {'dynamic': False} if k.get('target_depth_position') else {}
    fwd = torch.compile(model, **compile_kw) if k['compile'] else model
    aw = float(k.get('anchor') or 0)
    if aw:                                            # the frozen teacher = the init checkpoint, built the same way
        if not k['init']:
            raise SystemExit(f'{tag}: an anchor needs an init checkpoint (the frozen teacher)')
        _, teacher = build(cfg_raw, dev, k['init'], k.get('activation'))
        teacher.eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
        tfwd = torch.compile(teacher, **compile_kw) if k['compile'] else teacher
        log(f"{tag}: anchor {aw} toward the frozen {k['init']} on unlabelled px")
    import fl10_ink_finetune as F
    if k.get('label_smoothing') is not None:             # one process per train stage: the module constant is ours
        F.LABEL_SMOOTHING = float(k['label_smoothing'])
        log(f"{tag}: label smoothing {F.LABEL_SMOOTHING} (BCE targets {1 - F.LABEL_SMOOTHING / 2:g} / {F.LABEL_SMOOTHING / 2:g})")
    # steps = the schedule's length; stop = where this run ends (dense9um-all7-step075000: step 75,000 of 78,125)
    steps = int(k['steps'])
    stop = int(k.get('stop') or steps)
    t0, tl, wait = time.time(), time.time(), 0.0
    drill = set(int(s) for s in k.get('drill_nan_steps') or ())      # the overflow drill: a NaN loss at these steps
    keep = set(int(s) for s in k.get('keep_states') or ())
    logf = open(out / 'log.jsonl', 'a')
    it = iter(loader(batches, start, stop, k))
    model.train()
    bad = torch.zeros((), device=dev)                 # non-finite losses since the last log step (no per-step sync)
    scale_seen, last = scaler.get_scale(), start
    term = []                                         # orchestrator stop = TERM to the job's group: finish the step,
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))   # save, exit 143 (a handler never runs mid-update)

    def save_resume(at):
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=at,
                        overflow=overflow, nonfinite=nonfinite + int(float(bad))), str(rp) + '.tmp')
        os.replace(str(rp) + '.tmp', rp)
    mb = int(k.get('micro_batch') or 0)
    if 0 < mb < int(k['batch']) and int(k['batch']) % mb:
        raise ValueError('micro_batch must divide batch so accumulated losses have equal sample weights')
    supervised_pixels, gpu_seconds = 0, 0.0
    gpu_events = []
    for step in range(start, stop):
        tw = time.time()
        batch = next(it)
        xb, yb = batch[:2]
        trusted = batch[2].to(dev, non_blocking=True) if len(batch) >= 3 and batch[2] is not None else None
        supervised_pixels += int((yb >= 0).sum())
        xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
        if k.get('target_depth_position'):
            import ink_depth_position as DP
            xb = DP.add_coordinates(model, xb, batch[3])
        wait += time.time() - tw
        if k.get('measure_gpu_time'):
            ge0, ge1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ge0.record()
        for g in opt.param_groups:
            g['lr'] = k['lr'] * schedule_mult(k, step, steps) * g.get('lr_scale', 1.)
        opt.zero_grad(set_to_none=True)
        cuts = micro_cuts(int(xb.shape[0]), mb)
        n_mb = len(cuts)
        gutter_blank, gutter_denominator = gutter_batch_terms(yb, trusted, k, n_mb)
        separation_denominator = None
        if k.get('gutter_separation'):
            import ink_gutter_separation as GS
            separation_denominator = GS.batch_denominator(
                yb, trusted, gutter_blank, k['gutter_separation'], n_mb)
        loss = bce = dice = 0.0
        gutter_stats = {}
        step_bad = torch.zeros((), device=dev)
        for c0 in cuts:                                 # micro-batches: the gradients accumulate, one step
            xs_, ys_ = (xb[c0:c0 + mb], yb[c0:c0 + mb]) if n_mb > 1 else (xb, yb)
            with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = F.logits_full(fwd, xs_)
                if aw:
                    with torch.no_grad():
                        tlog = F.logits_full(tfwd, xs_)
            if k.get('gutter'):
                import ink_gutter as G
                ts_ = trusted[c0:c0 + mb] if n_mb > 1 else trusted
                bs_ = None if gutter_blank is None else (gutter_blank[c0:c0 + mb] if n_mb > 1 else gutter_blank)
                loss_i, bce_i, dice_i, gi = G.masked_loss(logits, ys_, ts_, k['gutter'], F.LABEL_SMOOTHING,
                                                          background_floor=k['background_floor'],
                                                          blank=bs_, tail_denominator=gutter_denominator)
                if k.get('gutter_separation'):
                    separation, si = GS.loss(logits, ys_, ts_, bs_, k['gutter_separation'],
                                              denominator=separation_denominator)
                    loss_i = loss_i + k['gutter_separation']['weight'] * separation
                    gi.update(si)
                for key, value in gi.items():
                    gutter_stats[key] = gutter_stats.get(key, 0) + value
            elif k.get('gmm_ink') and step >= int(k.get('gmm_warmup') or 0):
                loss_i, bce_i, dice_i = gmm_ink_loss(logits.float(), ys_, F.LABEL_SMOOTHING, int(k.get('gmm_iters') or 12))
            else:
                loss_i, bce_i, dice_i = F.masked_loss(logits.float(), ys_)
            if dice_weight != 1.0:                       # every path's loss carries the Dice term at weight 1
                loss_i = loss_i - (1.0 - dice_weight) * dice_i
            if aw:
                loss_i = loss_i + aw * anchor_loss(logits, tlog, ys_)
            if step in drill:
                loss_i = loss_i * float('nan')
            step_bad = torch.maximum(step_bad, (~torch.isfinite(loss_i.detach())).float())
            scaler.scale(loss_i / n_mb).backward()
            loss, bce, dice = loss + loss_i.detach() / n_mb, bce + bce_i.detach() / n_mb, dice + dice_i.detach() / n_mb
        yb = ys_                                        # the last micro-batch: class_losses' diagnostics below
        bad += step_bad
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, k['grad_clip'])
        scaler.step(opt)                       # skipped by the scaler when the gradients are not finite (fp16 overflow
        scaler.update()                        # or a non-finite loss): counted, as villa's trainer tolerates them
        if k.get('measure_gpu_time'):
            ge1.record()
            gpu_events.append((ge0, ge1))
        nxt = step + 1
        if term:
            save_resume(nxt)
            try:
                log(f'{tag}: TERM at step {nxt}: resume state saved, exiting 143')
            except OSError:
                pass                                  # the reader of our stdout may be gone already
            raise SystemExit(143)
        if nxt % k['log_every'] == 0 or nxt == stop:
            if gpu_events:
                gpu_events[-1][1].synchronize()
                gpu_seconds += sum(a.elapsed_time(b) for a, b in gpu_events) / 1000
                gpu_events.clear()
            nb, win = int(float(bad)), nxt - last
            bad.zero_()
            nonfinite += nb
            if nb == win:
                raise SystemExit(f'{tag}: every loss of steps {last}..{nxt - 1} was non-finite: diverged')
            sc = scaler.get_scale()                       # scaler halvings since the last log = overflowed steps
            if scaler.is_enabled() and sc < 1.0:          # every step overflows: the FORWARD leaves fp16's range
                raise SystemExit(f'{tag}: diverged at step {nxt}: the fp16 loss scale collapsed to {sc:g} (persistent '
                                 'overflow in the forward); train in bf16 or at a lower lr')
            overflow += max(0, int(round(math.log2(scale_seen / sc)))) if sc < scale_seen else 0
            scale_seen = sc
            dt = time.time() - tl
            cls = F.class_losses(logits, yb)              # per class, this step's (last micro-)batch (no gradient)
            rec = dict(step=nxt, loss=float(loss), bce=float(bce), dice=float(dice), **cls,
                       grad_norm=float(gn),
                       lr=opt.param_groups[0]['lr'], scale=float(scaler.get_scale()), overflow=overflow,
                       nonfinite=nonfinite, s_per_step=dt / win, samples_per_s=k['batch'] * win / max(dt, 1e-9),
                       data_wait_s=wait, gpu_peak_mb=torch.cuda.max_memory_allocated() // 2**20,
                       sec=round(time.time() - t0, 1))
            rec.update(patch=int(k['patch']), processed_xy_pixels=(nxt-start)*int(k['batch'])*int(k['patch'])**2,
                       supervised_pixels=supervised_pixels, counter_start_step=start,
                       gpu_stream_seconds=round(gpu_seconds, 3) if k.get('measure_gpu_time') else None)
            if gutter_stats:
                rec['human_blank_pixels'] = int(gutter_stats['blank_pixels'])
                rec['human_blank_mean_p'] = (float(gutter_stats['blank_probability_sum']) /
                                             max(1, rec['human_blank_pixels']))
                rec['human_blank_hard_loss'] = float(gutter_stats['hard_loss']) / n_mb
                if 'separation_loss' in gutter_stats:
                    rec['human_separation_loss'] = float(gutter_stats['separation_loss']) / n_mb
                    rec['human_separation_samples'] = int(gutter_stats['separation_samples'])
                    denom = max(1, rec['human_separation_samples'])
                    rec['human_separation_logit_gap'] = float(gutter_stats['separation_gap_sum']) / denom
                    rec['human_separation_ink_mean_p'] = float(gutter_stats['separation_ink_probability_sum']) / denom
                    rec['human_separation_blank_mean_p'] = float(gutter_stats['separation_blank_probability_sum']) / denom
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            log(f"{tag} step {nxt}/{stop}: loss {rec['loss']:.4f} (bce {rec['bce']:.4f} dice {rec['dice']:.4f}) "
                f"lr {rec['lr']:.2e} {rec['samples_per_s']:.0f} samples/s, data wait {wait:.1f} s, "
                f"overflows {overflow}, non-finite {nonfinite}")
            tl, wait, last = time.time(), 0.0, nxt
            PP.report(completed=nxt, total=stop)
        if nxt % k['save_every'] == 0 and nxt < stop:
            save_resume(nxt)
        if (nxt % k['ckpt_every'] == 0 or nxt in (k.get('checkpoint_steps') or [])) and nxt < stop:
            torch.save(payload_of(net, cfg_raw, nxt, k, tag), str(out / 'ckpt' / f'step{nxt:06d}.pth'))
        if nxt in keep:                                   # a WSD branch point: the full state, kept
            save_resume(nxt)
            kp = out / f'state_step{nxt:06d}.pth'
            torch.save(torch.load(str(rp), map_location='cpu', weights_only=False), str(kp) + '.tmp')
            os.replace(str(kp) + '.tmp', kp)
    final = payload_of(net, cfg_raw, stop, k, tag, dict(seconds=round(time.time() - t0, 1), overflow_steps=overflow,
                                                         nonfinite_steps=nonfinite, corpus_summary=summary,
                                                         segments=sorted(s.name for s in segs)))
    torch.save(final, str(out / 'model.pth') + '.tmp')
    os.replace(str(out / 'model.pth') + '.tmp', out / 'model.pth')       # last: its existence means 'complete'
    if rp.exists():
        rp.unlink()
    log(f'{tag}: done, {stop} steps -> {out / "model.pth"}')


# ----------------------------------------------------------------------------------------------------- chain
def chain_plan(ch):
    """The chain's steps as (kind, name, argv tail, done path): done = the file whose existence means the step is
    complete (a train stage's model.pth, an accept run's run.json with every model scored)."""
    out = []
    pack = ch.get('pack', 'output/ink-training/eval_pack')
    for i, st in enumerate(ch['steps']):
        if 'train' in st:
            k = merged(read_json(rel(st['train'])))
            done = rel(k['experiment']) / 'train' / st['tag'] / 'model.pth'
            out.append(('train', st['tag'], ['train', st['train'], st['tag']], done))
        elif 'accept' in st:
            a = st['accept']
            tail = ['run', '--pack', pack, '--gpu', str(a.get('gpu', '0')), '--out', a['out']]
            if a.get('ref'):
                tail += ['--ref', a['ref']]
            if a.get('only'):
                tail += ['--only', a['only']]
            if a.get('vs'):                                  # extra references: an A/B against a sweep's winner
                tail += ['--vs', ','.join(a['vs'])]
            tail += [f'{n}={c}' for n, c in a['models'].items()]
            out.append(('accept', Path(a['out']).name, tail, rel(a['out']) / 'run.json'))
        else:
            raise ValueError(f'chain step {i}: neither train nor accept: {st}')
    return out


def spec_exists(spec):
    """A model spec's checkpoint exists -- for an ensemble (members joined by '+', each with an optional '*weight',
    inkcx_accept 2026-10-15) every member's."""
    return all(rel(m.partition('*')[0]).exists() for m in str(spec).split('+') if m)


def existing_models(tail):
    """An accept step's argv tail without the name=checkpoint entries whose checkpoint does not exist (an optional arm
    that failed), and the names it left out; an ensemble spec stays when every member exists."""
    keep, gone = [], []
    for t in tail:
        if '=' in t and not t.startswith('-') and not spec_exists(t.split('=', 1)[1]):
            gone.append(t.split('=', 1)[0])
        else:
            keep.append(t)
    return keep, gone


def accept_done(path, names, ref=None):
    """An accept run is complete when every model is scored and, with a reference, every other model has its
    verdict (run.json is rewritten after each model, the verdicts come last)."""
    try:
        r = read_json(path)
    except (OSError, ValueError):
        return False
    if not set(names) <= set(r.get('models', {})):
        return False
    return not ref or set(n for n in names if n != ref) <= set(r.get('verdicts', {}))


def chain(chain_path):
    import pipeline_progress as PP
    term = []                       # a no-op Python handler, not SIG_IGN: the stage (exec'd) gets TERM's default
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))     # back and saves on it; the chain then stops
    ch = read_json(chain_path)
    plan = chain_plan(ch)
    logs = rel(ch.get('log_dir', 'output/ink-training/logs'))
    optional = {st['tag'] for st in ch['steps'] if 'train' in st and st.get('optional')}
    for i, (kind, name, tail, done) in enumerate(plan):
        if kind == 'accept':
            tail, gone = existing_models(tail)
            if gone:
                log(f'chain: accept {name} leaves out {", ".join(gone)} (no checkpoint)')
        names = [t.split('=', 1)[0] for t in tail if '=' in t and not t.startswith('-')]
        ref = tail[tail.index('--ref') + 1] if '--ref' in tail else None
        if done.exists() and (kind == 'train' or accept_done(done, names, ref)):
            log(f'chain: {kind} {name} already done ({done}), skipped')
            continue
        PP.report(stage=f'{kind} {name}', text=f'chain step {i + 1}/{len(plan)}', completed=i, total=len(plan))
        script = HERE / ('inkcx_koine.py' if kind == 'train' else 'inkcx_accept.py')
        t0 = time.time()
        code = PP.run_logged([sys.executable, '-u', script] + tail, logs / f'{kind}_{name}.log', cwd=ROOT, check=False)
        if term:
            log(f'chain: TERM received; {kind} {name} exited {code}; stopping (a relaunch resumes)')
            raise SystemExit(143)
        if code and kind == 'train' and name in optional:
            log(f'chain: optional {kind} {name} failed (exit {code}); going on; log {logs / f"{kind}_{name}.log"}')
            continue
        if code:
            raise SystemExit(f'chain: {kind} {name} failed (exit {code}); log {logs / f"{kind}_{name}.log"}')
        log(f'chain: {kind} {name} done in {(time.time() - t0) / 60:.1f} min')
    PP.report(completed=len(plan), total=len(plan))
    log('chain: complete')


# -------------------------------------------------------------------------------------------------- feedrate
def feedrate(conf_path, n=6):
    """Seconds per batch for ONE loader worker (the trainer's __getitem__, single-threaded torch, CPU only), split
    into the window cut, the mask and the rest (norm + augmentation): workers needed = samples/s x s/batch / batch."""
    import torch
    k = merged(read_json(conf_path))
    segs = load_segments(k)
    B = Batches(segs, k['counts'], k)
    torch.set_num_threads(1)
    B[0]                                              # warm-up: imports, augmentation build, page cache
    t_raw, t_all = [], []
    for st in range(1, n + 1):
        t = time.time()
        B.raw(st)
        t_raw.append(time.time() - t)
        t = time.time()
        B[st]
        t_all.append(time.time() - t)
    per = float(np.median(t_all))
    rec = dict(config=str(conf_path), batch=k['batch'], masked=k['turn_mask'] is not None,
               s_per_batch=round(per, 3), s_window_cut=round(float(np.median(t_raw)), 3),
               samples_per_s_per_worker=round(k['batch'] / per, 1),
               workers_for_900_samples_per_s=int(math.ceil(900 * per / k['batch'])))
    log(json.dumps(rec))
    return rec


# -------------------------------------------------------------------------------------------------- selftest
def selftest():
    import torch
    import selftest_scratch as SS
    import inkcx_data as DATA
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    ok = 0
    # schedule: diffusers cosine with warmup
    assert lr_mult(0, 100, 10) == 0 and abs(lr_mult(5, 100, 10) - .5) < 1e-12 and abs(lr_mult(10, 100, 10) - 1) < 1e-12
    assert abs(lr_mult(55, 100, 10) - .5) < 1e-12 and lr_mult(100, 100, 10) == 0
    assert lr_mult_wsd(5, 100, 10, .2) == .5 and lr_mult_wsd(10, 100, 10, .2) == 1 and lr_mult_wsd(79, 100, 10, .2) == 1
    assert lr_mult_wsd(80, 100, 10, .2) == 1 and abs(lr_mult_wsd(90, 100, 10, .2) - .5) < 1e-12
    assert lr_mult_wsd(100, 100, 10, .2) == 0
    # a branch from step 300 of a 1000-step WSD run: stable until 300, then its own linear decay over 60 steps
    kb = dict(schedule='wsd', warmup=10, decay_frac=60 / 360)
    assert schedule_mult(kb, 299, 360) == 1 and abs(schedule_mult(kb, 330, 360) - .5) < 1e-12
    assert schedule_mult(dict(schedule='cosine', warmup=10), 55, 100) == lr_mult(55, 100, 10)
    assert scroll_key('PHercParis4') == 'Paris4' and scroll_key('PHerc0139') == '0139'
    # the numpy normalisation equals fl10's torch one: random CT-like patches, a constant patch (every fallback),
    # a patch that is mostly zero (MAD from the papyrus edge), and odd sizes for the quantile ranks
    import fl10_ink_finetune as F
    r = np.random.default_rng(3)
    cases = [r.integers(0, 256, (3, 17, 128, 128)).astype(np.float32),
             np.full((1, 17, 128, 128), 77, np.float32),
             np.where(r.random((2, 17, 128, 128)) < .97, 0, r.integers(1, 255, (2, 17, 128, 128))).astype(np.float32),
             r.normal(90, 30, (2, 5, 7, 11)).astype(np.float32)]
    for xc in cases:
        a = robust_norm_np(xc)
        b = F.robust_norm(torch.from_numpy(xc)).numpy()
        assert a.shape == b.shape and np.abs(a - b).max() < 1e-4, (xc.shape, float(np.abs(a - b).max()))

    class _S:
        def __init__(self, name, scroll):
            self.name, self.scroll = name, scroll
    pool = [_S('h1', 'PHerc0139'), _S('t1', 'PHerc0139'), _S('t9', 'PHerc0009B'), _S('a6', 'PHerc1667')]
    src = dict(h1='ink9um', t1='teacher', t9='teacher', a6='ink9um')
    assert [s.name for s in select(pool, src)] == ['h1', 't1', 't9', 'a6']
    assert [s.name for s in select(pool, src, sources=['ink9um'])] == ['h1', 'a6']
    by = {'0139': ['ink9um'], '0009B': ['teacher']}
    assert [s.name for s in select(pool, src, source_by_scroll=by)] == ['h1', 't9']   # 1667 not listed: none
    assert [s.name for s in select(pool, src, exclude=['t1', 'a6'])] == ['h1', 't9']
    # chain: steps parse to argv tails and completion files; an accept run is done only with every verdict
    with SS.scratch('inkcx_koine_chain') as d_:
        conf = d_ / 'stage.json'
        conf.write_text(json.dumps(dict(experiment=str(d_ / 'exp'), steps=10)))
        ch = dict(steps=[dict(train=str(conf), tag='s1'),
                         dict(accept=dict(out=str(d_ / 'runs' / 'a1'), ref='ref', models=dict(ref='r.pth', s1='s.pth')))])
        plan = chain_plan(ch)
        assert [(k_, n_) for k_, n_, _, _ in plan] == [('train', 's1'), ('accept', 'a1')]
        assert plan[0][2] == ['train', str(conf), 's1'] and plan[0][3] == d_ / 'exp' / 'train' / 's1' / 'model.pth'
        assert plan[1][2][:2] == ['run', '--pack'] and plan[1][2][-2:] == ['ref=r.pth', 's1=s.pth']
        rj = d_ / 'runs' / 'a1' / 'run.json'
        write_json(rj, dict(models=dict(ref={}, s1={}), verdicts={}))
        assert not accept_done(rj, ['ref', 's1'], 'ref')
        write_json(rj, dict(models=dict(ref={}, s1={}), verdicts=dict(s1={})))
        assert accept_done(rj, ['ref', 's1'], 'ref') and not accept_done(rj, ['ref', 's1', 's2'], 'ref')
    ok += 1
    # synthetic corpus: two scrolls, dense segments with supervised px; per-step determinism, exact counts,
    # mask before the z cut, labels stay valid and move with the image under the augmentation

    def seg(name, scroll, H=300, W=320, seed=0):
        s = DATA.Seg()
        r = np.random.default_rng(seed)
        s.name, s.obj, s.scroll, s.kind, s.um, s.D, s.H, s.W = name, scroll, scroll, 'human', 9.362, 21, H, W
        prof = np.full((21, H, W), 40.0)
        prof[8:12] = 150
        prof[12:16] = 30
        prof[16:20] = 140
        s.vol = np.clip(prof + r.normal(0, 6, prof.shape), 1, 255).astype(np.uint8)
        s.ink = r.random((H, W)) < .2
        s.sup = r.random((H, W)) < .6
        return s.finish(1)
    segs = [seg('a', 'PHerc0139', seed=1), seg('b', 'PHerc0139', seed=2), seg('c', 'PHercParis4', seed=3)]
    k = merged(dict(batch=6, counts={'0139': 4, 'Paris4': 2}, workers=0))
    B = Batches(segs, k['counts'], k)
    x1, y1 = B[7]
    x2, y2 = B[7]
    x3, _ = B[8]
    assert x1.shape == (6, 1, 17, 128, 128) and y1.shape == (6, 128, 128) and y1.dtype == torch.int64
    assert torch.equal(x1, x2) and torch.equal(y1, y2) and not torch.equal(x1, x3)       # (seed, step) only
    d = B.draws(7)
    assert [scroll_key(s.scroll) for s, *_ in d] == ['0139'] * 4 + ['Paris4'] * 2
    assert set(torch.unique(y1).tolist()) <= {-1, 0, 1} and (y1 >= 0).any()
    km = merged(dict(batch=6, counts={'0139': 4, 'Paris4': 2}, workers=0, turn_mask=dict(MODE='cap2')))
    Bm = Batches(segs, km['counts'], km)
    assert [(s.name, a, b, z) for s, a, b, z in Bm.draws(7)] == [(s.name, a, b, z) for s, a, b, z in d]  # same draws
    k0 = merged(dict(batch=6, counts={'0139': 4, 'Paris4': 2}, workers=0, augmentation='none'))
    km0 = merged(dict(batch=6, counts={'0139': 4, 'Paris4': 2}, workers=0, augmentation='none',
                      turn_mask=dict(MODE='cap2')))
    xa, ya = Batches(segs, k0['counts'], k0)[7]
    xm, _ = Batches(segs, km0['counts'], km0)[7]
    assert not torch.equal(xa, xm)                       # the next turn (layers 16-19) is masked before the z cut
    # reversed negatives: every patch at frac 1 = the plain patch reversed in depth, labelled 0 where there is data;
    # at frac 0 nothing moves; the other draws never move
    kr = merged(dict(batch=6, counts={'0139': 4, 'Paris4': 2}, workers=0, augmentation='none', reverse_neg_frac=1.0))
    xr, yr = Batches(segs, kr['counts'], kr)[7]
    assert torch.allclose(xr, xa.flip(2)) and not (yr == 1).any() and ((yr == 0) | (yr == -1)).all()
    assert not ((ya >= 0) & (yr != 0)).any()              # every supervised px has data: now a negative
    assert (yr == 0).sum() >= (ya >= 0).sum() > 0          # data covers at least the supervised px
    kr0 = dict(kr, reverse_neg_frac=0.0)
    xr0, yr0 = Batches(segs, kr0['counts'], kr0)[7]
    assert torch.equal(xr0, xa) and torch.equal(yr0, ya)
    kq = dict(kr, reverse_neg_frac=0.25)
    rr = np.random.default_rng([int(kq['seed']) + 2, 7]).random(6) < 0.25
    xq, yq = Batches(segs, kq['counts'], kq)[7]
    for i in range(6):
        assert torch.allclose(xq[i], xa[i].flip(1) if rr[i] else xa[i]), i
    # augmentation keeps image / label geometry: an image whose every layer is the label pattern stays aligned.
    # The preset inverts intensities sometimes, so the test is |corr| (a geometric misalignment would give ~0).
    from scipy.ndimage import gaussian_filter
    s1 = seg('p', 'PHerc0139', seed=4)
    field = gaussian_filter(np.random.default_rng(5).normal(size=(s1.H, s1.W)), 8)
    s1.ink = field > np.percentile(field, 75)                 # spatially coherent 'strokes' (blur / low-res keep them)
    s1.sup = np.ones((s1.H, s1.W), bool)
    s1.finish(1)
    s1.vol[:] = np.where(s1.ink, 200, 60).astype(np.uint8)[None]
    ka = merged(dict(batch=16, counts={'0139': 16}, workers=0))
    xb, yb = Batches([s1], ka['counts'], ka)[3]
    cors = []
    for i in range(16):
        img, lab = xb[i, 0].mean(0), yb[i]
        m = lab >= 0
        if (lab == 1).any() and (lab == 0).any():
            cors.append(abs(float(np.corrcoef(img[m].numpy(), (lab[m] == 1).float().numpy())[0, 1])))
    assert cors and min(cors) > 0.3, cors
    ok += 1
    # model: random init builds G12k's architecture; a 2-step CPU run of the real loop machinery is too heavy for a
    # selftest, so: forward/backward on a batch, payload loads through fl10_ink_finetune.load_model with the mask
    template = ROOT / 'output/ink_challenger_20261002/train/G12k/model.pth'
    if template.exists():
        import fl10_ink_finetune as F
        cfg_raw = template_config(template)
        net, model = build(cfg_raw, torch.device('cpu'))
        n = sum(p.numel() for p in net.parameters())
        assert 30e6 < n < 40e6, n
        stem_attn = [m for name, m in net.named_modules() if name.endswith('attention_logits')]
        assert stem_attn and float(stem_attn[0].weight.abs().sum()) > 0          # He init reached it (as villa)
        xb_, yb_ = Batches(segs, k['counts'], k)[1]
        logits = F.logits_full(model, xb_[:2])
        loss, _, _ = F.masked_loss(logits.float(), yb_[:2])
        loss.backward()
        assert torch.isfinite(loss) and logits.shape == (2, 1, 128, 128)
        with SS.scratch('inkcx_koine') as d_:
            torch.save(payload_of(net, cfg_raw, 2, km, 'selftest'), d_ / 'model.pth')
            m2, pay, info = F.load_model(d_ / 'model.pth', torch.device('cpu'))
            assert info['unexpected_keys'] == 0 and pay['step'] == 2
            assert m2.turn_mask and m2.turn_mask['params']['MODE'] == 'cap2'
            with torch.no_grad():
                a = F.logits_full(model.eval(), xb_[:1])
                b = F.logits_full(m2.eval(), xb_[:1])
            assert torch.allclose(a, b, atol=1e-5)
            assert pay.get('activation') is None and not any(type(m_).__name__ == 'Sine' for m_ in m2.modules())
            # a declared activation (ink_activation.py): sines in the trainer's network and in the reader's, the same logits
            net_s, model_s = build(cfg_raw, torch.device('cpu'), None, dict(kind='sine', first_w0=6.0))
            n_sine = sum(type(m_).__name__ == 'Sine' for m_ in net_s.modules())
            assert n_sine > 10 and not any(isinstance(m_, torch.nn.LeakyReLU) for m_ in net_s.modules()), n_sine
            assert sorted(net_s.state_dict()) == sorted(net.state_dict())          # the same parameters: only the function changed
            torch.save(payload_of(net_s, cfg_raw, 3, km, 'selftest_sine'), d_ / 'sine.pth')
            m3, pay3, _ = F.load_model(d_ / 'sine.pth', torch.device('cpu'))
            assert pay3['activation'] == dict(kind='sine', w0=1.0, first_w0=6.0)
            assert sum(type(m_).__name__ == 'Sine' for m_ in m3.modules()) == n_sine
            with torch.no_grad():
                a3 = F.logits_full(model_s.eval(), xb_[:1])
                b3 = F.logits_full(m3.eval(), xb_[:1])
            assert torch.allclose(a3, b3, atol=1e-5) and not torch.allclose(a3, a, atol=1e-3)
            try:                                       # an init checkpoint's activation is its own: another one is refused
                build(cfg_raw, torch.device('cpu'), d_ / 'model.pth', dict(kind='sine'))
                raise AssertionError('a sine over LeakyReLU weights was accepted')
            except ValueError:
                pass
            net_r, _ = build(cfg_raw, torch.device('cpu'), d_ / 'sine.pth')        # a declared init carries its activation
            assert net_r.declared_activation == pay3['activation']
        ok += 1
    else:
        print(f'  skipped: the model group (no template at {template})')
    # ink-only GMM: bimodal ink losses -> the high-loss ink px get low weight; not-ink 1; unlabelled 0
    gen = torch.Generator().manual_seed(1)
    lab_g = torch.full((2, 16, 16), 0, dtype=torch.long)
    lab_g[:, :8] = 1
    lab_g[:, 15] = -1
    per_g = torch.rand(2, 16, 16, generator=gen) * .05
    per_g[:, :4] += 2.0                                  # half of the ink rows: losses far above the rest
    wg = gmm_ink_weights(per_g, lab_g)
    assert float(wg[:, :4].mean()) < .05 and float(wg[:, 4:8].mean()) > .95
    assert torch.all(wg[:, 8:15] == 1) and torch.all(wg[:, 15] == 0)
    lg, bg_, dg_ = gmm_ink_loss(torch.zeros(2, 1, 16, 16), lab_g, .5)
    assert torch.isfinite(lg) and float(bg_) > 0
    # micro-batches: the cuts, and the accumulation principle -- the gradient of a mean over equal micro-batches,
    # accumulated as sum(loss_i / n), equals the full-batch gradient (InstanceNorm: no batch statistics)
    assert micro_cuts(6, 2) == [0, 2, 4] and micro_cuts(6, 0) == [0] and micro_cuts(6, 8) == [0] and micro_cuts(6, 6) == [0]
    assert micro_cuts(64, 32) == [0, 32] and micro_cuts(7, 3) == [0, 3, 6]
    g_ = torch.Generator().manual_seed(3)
    toy = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 3, padding=1), torch.nn.InstanceNorm2d(3, affine=True), torch.nn.Conv2d(3, 1, 1))
    xt = torch.randn(6, 2, 8, 8, generator=g_)
    lt = torch.where(torch.rand(6, 8, 8, generator=g_) < .3, 1, 0).to(torch.int64)
    toy.zero_grad()
    F.masked_loss(toy(xt), lt)[1].backward()                        # the BCE term (every px labelled: equal cuts)
    g_full = [q.grad.clone() for q in toy.parameters()]
    toy.zero_grad()
    cuts_ = micro_cuts(6, 2)
    for c0 in cuts_:
        (F.masked_loss(toy(xt[c0:c0 + 2]), lt[c0:c0 + 2])[1] / len(cuts_)).backward()
    g_acc = [q.grad.clone() for q in toy.parameters()]
    gmax = max(float(a.abs().max()) for a in g_full)
    dmax = max(float((a - b).abs().max()) for a, b in zip(g_full, g_acc))
    assert dmax < 1e-5 * gmax, (dmax, gmax)                         # the Dice term is per micro-batch by design
    ok += 1
    # an accept step leaves out models whose checkpoint is missing (a failed optional arm)
    with SS.scratch('inkcx_koine_accept') as da:
        (da / 'a.pth').write_bytes(b'x')
        t_ = ['run', '--out', 'o', '--ref', 'r', f'a={(da / "a.pth").as_posix()}', f'b={(da / "b.pth").as_posix()}']
        kept, gone = existing_models(t_)
        assert gone == ['b'] and kept == t_[:6] and kept[-1].startswith('a=')
        # an ensemble spec (members '+'-joined, '*weight' optional) stays when every member exists, goes when one is
        # missing (2026-10-15)
        aa = (da / 'a.pth').as_posix()
        e_ = ['run', f'e={aa}*3+{aa}*1', f'f={aa}*1+{(da / "b.pth").as_posix()}*1']
        kept, gone = existing_models(e_)
        assert kept == e_[:2] and gone == ['f'] and spec_exists(f'{aa}+{aa}') and not spec_exists(f'{aa}+{da / "b.pth"}')
    # the optimiser: SGD by default (the lineage's); AdamW decays the weights only; both step and round-trip their state
    tiny = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 3), torch.nn.InstanceNorm2d(3, affine=True), torch.nn.Conv2d(3, 1, 1))
    base = dict(lr=1e-3, momentum=.9, nesterov=True, weight_decay=.05)
    o1 = make_optimizer(tiny, base)
    assert isinstance(o1, torch.optim.SGD) and len(o1.param_groups) == 1
    o2 = make_optimizer(tiny, dict(base, optimizer='adamw', betas=[.9, .95]))
    assert isinstance(o2, torch.optim.AdamW) and [g['weight_decay'] for g in o2.param_groups] == [.05, 0.0]
    assert all(q.ndim >= 2 for q in o2.param_groups[0]['params']) and all(q.ndim < 2 for q in o2.param_groups[1]['params'])
    assert o2.param_groups[0]['betas'] == (.9, .95)
    w0 = tiny[0].weight.detach().clone()
    tiny(torch.randn(2, 2, 8, 8)).mean().backward()
    o2.step()
    assert not torch.equal(w0, tiny[0].weight) and len(o2.state_dict()['state']) > 0
    o3 = make_optimizer(tiny, dict(base, optimizer='adamw'))
    o3.load_state_dict(o2.state_dict())
    try:
        make_optimizer(tiny, dict(base, optimizer='lion'))
        raise AssertionError('an unknown optimiser was accepted')
    except SystemExit:
        pass
    ok += 1
    # the anchor (E/G recipe): zero gradient where the student equals its teacher; labelled px never count; a pull back
    # toward the teacher where they differ
    g = torch.Generator().manual_seed(0)
    tl_ = torch.randn(2, 1, 8, 8, generator=g)
    lab_ = torch.full((2, 8, 8), -1, dtype=torch.long)
    lab_[:, :4] = 1
    x_ = tl_.clone().requires_grad_(True)
    anchor_loss(x_, tl_, lab_).backward()
    assert float(x_.grad.abs().max()) == 0.0
    y_ = (tl_ + 1.0).requires_grad_(True)
    la = anchor_loss(y_, tl_, lab_)
    la.backward()
    assert float(y_.grad[:, 0, :4].abs().max()) == 0.0 and float(y_.grad[:, 0, 4:].min()) > 0
    assert float(la.detach()) > float(anchor_loss(tl_, tl_, lab_)) and DEFAULTS['anchor'] == 0.0
    ok += 1
    # 2026-11-14 (another competitor's recipe): group counts draw only that group's segments; the edge fill supervises the
    # unsupervised non-ink papyrus round a hand-traced stroke and nothing else; dice_weight 0 leaves the BCE alone
    hseg, dseg, pseg = seg('h', 'PHerc0139', seed=11), seg('d', 'PHerc0139', seed=12), seg('p', 'PHercParis4', seed=13)
    dseg.kind = 'teacher'
    kg = merged(dict(batch=6, counts={'0139:human': 3, '0139:dense': 2, 'Paris4': 1}, workers=0, augmentation='none'))
    Bg = Batches([hseg, dseg, pseg], kg['counts'], kg)
    for st_ in range(5):
        names = sorted(s.name for s, *_ in Bg.draws(st_))
        assert names == ['d', 'd', 'h', 'h', 'h', 'p'], names
    assert group_of(hseg) == 'human' and group_of(dseg) == 'dense'
    try:
        Batches([hseg, dseg], dict(kg['counts']), kg)
        raise AssertionError('a count naming a group with no segment must be refused')
    except ValueError:
        pass
    e = DATA.Seg()
    e.name, e.obj, e.scroll, e.kind, e.um, e.D, e.H, e.W = 'e', 'o', 'PHerc0139', 'human', 9.362, 21, 60, 60
    e.vol = np.full((21, 60, 60), 90, np.uint8)
    e.vol[:, :, 55:] = 0                                       # no papyrus here: never filled
    e.ink = np.zeros((60, 60), bool)
    e.ink[20:30, 20:30] = True                                 # a stroke
    e.ink[5, 5] = True                                         # ink outside the supervision: stays unsupervised
    e.sup = np.zeros((60, 60), bool)
    e.sup[20:30, 20:30] = True
    e.sup[:, 40:] = True                                       # traced background, away from the stroke
    e.ink[22, 52] = True
    e.sup[22, 52] = True                                       # a second stroke pixel next to the no-papyrus edge
    e.finish(1)
    before = e.sup.copy()
    n_add = edge_fill(e, 2)
    ring = np.zeros((60, 60), bool)
    ring[18:32, 18:32] = True
    ring[20:30, 20:30] = False
    added = e.sup & ~before
    assert n_add == int(added.sum()) > 0 and not (added & e.ink).any()
    assert added[19, 25] and added[18, 25] and not added[17, 25]          # 2 px out from the stroke, not 3
    assert not added[5, 5] and not added[:, 55:].any()                      # unsupervised ink and no-papyrus stay out
    assert len(e.sup_idx) == int(e.sup.sum())                               # the draw pool rebuilt
    x_ = torch.randn(3, 1, 16, 16, generator=g)
    lab_ = torch.from_numpy(np.random.default_rng(5).integers(-1, 2, (3, 16, 16))).long()
    loss_, bce_, dice_ = F.masked_loss(x_.float(), lab_)
    assert torch.allclose(loss_ - (1.0 - 0.0) * dice_, bce_) and float(dice_) > 0
    assert DEFAULTS['dice_weight'] == 1.0 and DEFAULTS['human_edge_fill'] == 0
    kk = merged(dict(batch=6, counts={'0139:human': 3, '0139:dense': 2, 'Paris4': 1}, human_edge_fill=3, dice_weight=0.0))
    cs = corpus_summary([hseg, dseg, pseg], kk, {'ink9um': 5})
    assert cs['batch_by_group'] == {'human': 3, 'dense': 2, 'any': 1} and cs['human_edge_fill'] == dict(radius=3, added_px={'ink9um': 5})
    # 2026-11-15: a captured annotation corpus beside the corpus (extra_manifests): items load like the corpus's own,
    # metadata from the manifest, a missing um from the entry, excluded names left out
    with SS.scratch('inkcx_koine_extra') as d_:
        sc = d_ / 'cap' / 'seg_cache'
        sc.mkdir(parents=True)
        items = []
        for i in range(2):
            g_ = seg(f'x{i}', 'PHerc9999', H=140, W=150, seed=20 + i)
            stem = f'inkcx__cap__x{i}__k21_s8'
            paths = dict(vol=sc / f'{stem}.vol.npy', lab=sc / f'{stem}.lab.npz', tiles=sc / f'{stem}.tiles.npy',
                         tidx=sc / f'{stem}.tidx.npy', cov=sc / f'{stem}.cov.npy')
            orig_cache_dir = DATA.cache_dir
            DATA.cache_dir = lambda c=None: sc
            try:
                DATA.save_seg(g_, paths)
            finally:
                DATA.cache_dir = orig_cache_dir
            items.append(dict(name=f'cap_x{i}', source='cap_src', kind='human', scroll='PHerc0343', obj='0343', um=None,
                              vol=f'{stem}.vol.npy', lab=f'{stem}.lab.npz'))
        write_json(d_ / 'cap' / 'manifest.json', dict(source='cap_src', items=items))
        got = extra_segments(dict(extra_manifests=[dict(manifest=str(d_ / 'cap' / 'manifest.json'), um=8.64, exclude=['cap_x1'])]),
                             dict(data=dict(sup_stride=1)), DATA)
        assert [s.name for s in got] == ['cap_x0'] and got[0].scroll == 'PHerc0343' and abs(got[0].um - 8.64) < 1e-9
        assert got[0].kind == 'human' and got[0].ink_label_source == 'cap_src' and group_of(got[0]) == 'human'
        assert np.array_equal(got[0].ink, seg('x0', 'PHerc9999', H=140, W=150, seed=20).ink) and got[0].vol.shape[0] == 21
        # the First Letters prize gate (the user, 2026-11-15): an in-contention scroll's segment stops the run unless the
        # config names that scroll; won scrolls and non-contenders pass; a missing status file stops it too
        st_ = d_ / 'fl_prize_status.json'
        write_json(st_, dict(in_contention=['PHerc0358', 'PHerc1203'], won={'PHerc0343': '2026-10-08'}))
        assert fl_prize_gate(got, {}, st_) == {'0358', '1203'}
        bad_ = seg('b0', 'PHerc0358', H=40, W=40, seed=3)
        for args in (([*got, bad_], {}, st_), (got, {}, d_ / 'missing.json')):
            try:
                fl_prize_gate(*args)
                raise AssertionError(f'the gate let through {args[1:]}')
            except SystemExit:
                pass
        fl_prize_gate([*got, bad_], dict(allow_in_contention=['0358']), st_)
        real = {scroll_key(x) for x in read_json(rel(FL_STATUS))['in_contention']}
        assert {'0358', '1203'} <= real and not real & {'0343', '0814', '0841', '0009B', '0139'}, real
    ok += 1
    # TERM to the whole process group mid-iteration (an orchestrator stop): the fork workers must survive it, or
    # torch's SIGCHLD handler raises 'worker killed' inside the trainer's save (job 6107). Linux only (fork).
    if platform.system() == 'Linux':
        import subprocess
        r = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '_termprobe'], start_new_session=True,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0 and 'termprobe: OK' in r.stdout, (r.returncode, r.stdout[-500:], r.stderr[-1500:])
        ok += 1
    else:
        print('  skipped: the TERM-to-group probe (Linux only)')
    print(f'inkcx_koine selftest: {ok} groups passed')


def _termprobe():
    """Child of the selftest, in its own session: 4 fork workers over a synthetic corpus, a TERM to the whole
    group after 2 batches, then 3 more batches must arrive and the flag must be set."""
    import torch
    import inkcx_data as DATA
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    segs = []
    for i in range(2):
        sg = DATA.Seg()
        r = np.random.default_rng(i)
        sg.name, sg.obj, sg.scroll, sg.kind, sg.um, sg.D, sg.H, sg.W = f's{i}', 'o', 'PHerc0139', 'human', 9.362, 21, 300, 300
        sg.vol = r.integers(1, 255, (21, 300, 300), dtype=np.uint8)
        sg.ink, sg.sup = r.random((300, 300)) < .2, np.ones((300, 300), bool)
        segs.append(sg.finish(1))
    k = merged(dict(batch=4, counts={'0139': 4}, workers=4, prefetch=2, augmentation='none'))
    term = []
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))
    it = iter(loader(Batches(segs, k['counts'], k), 0, 50, k))
    got = 0
    for _ in range(2):
        next(it)
        got += 1
    os.killpg(os.getpgid(0), signal.SIGTERM)          # the whole group, workers included
    time.sleep(2)
    for _ in range(3):
        xb, _ = next(it)
        got += 1
    torch.save(dict(x=xb), os.devnull)                # a save after the TERM: must not be interrupted
    assert term and got == 5, (term, got)
    print('termprobe: OK', flush=True)
    os._exit(0)                                       # do not wait on the persistent workers' shutdown


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else 'selftest'
    if cmd == 'train':
        train(rel(a[1]), a[2])
    elif cmd == 'chain':
        chain(rel(a[1]))
    elif cmd == 'feedrate':
        feedrate(rel(a[1]), int(a[2]) if len(a) > 2 else 6)
    elif cmd == 'selftest':
        selftest()
    elif cmd == '_termprobe':
        _termprobe()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
