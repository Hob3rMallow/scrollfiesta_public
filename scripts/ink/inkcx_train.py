"""inkcx (2026-10-07): train the ConvNeXt-block ink detector FROM SCRATCH on the public annotations.

  model     scripts/ink/inkcx_models.py (config 'model': inkcx_cnx | inkcx_mdx, size n | m, ...), freshly initialised
  data      the inkcx_data.py segment cache (plan + gate: the public matched pairs, held-out tests and prize scrolls
            excluded, teacher-map twins dropped). Draws: config train.mix -- a share from the annotated (human / ir)
            segments and a share from the teacher-map segments; within a group each scroll's share is proportional
            to its supervised area, capped at scroll_cap of the group; within a scroll proportional to the segment's
            supervised area. A draw = a supervised pixel (ink_centred of them an ink pixel) jittered uniformly by
            +-jitter_px (the I24k placement rule), a 17-layer window at the segment's centre +- z_jitter.
  input     a source_px (192) window of raw uint8 layers -> inkcx_aug.augment on the GPU (full O(2): any angle,
            mirrors, half the draws exact 90-degree multiples) -> the centre 128 px -> fl10_ink_finetune.robust_norm
            (per patch, the reader-v2 contract). The network never sees more than 128 x 128 px (First Letters).
  loss      fl10_ink_finetune.masked_loss: BCE with label smoothing .5 + Dice on labelled pixels (-1 ignored); deep
            supervision through inkcx_models.ds_loss when the model has it. NO teacher: w_distill 0 is the user's
            call ("we don't really want to distil an existing model"); the knob exists for a later ablation (BCE
            toward a frozen I24k on unlabelled papyrus, the lineage's anchor term).
  optim     AdamW (no weight decay on biases / norm / GRN parameters), bf16 autocast, grad-clip, a warmup-stable-
            decay schedule (warmup -> constant lr -> cosine cool-down over the last `cooldown` steps, so a run can be
            extended by raising train.steps and resuming), an EMA of the weights (the evaluated weights).
  output    <exp>/train/<tag>/{model.pth, ckpt/stepNNNNNN.pth, ckpt/stepNNNNNN.state.pth, resume.pth, log.jsonl,
            run.json}. Checkpoints are the koine-like payload {model (EMA), model_raw, config (the model config,
            model_type 'inkcx_*'), step, train {...}}: fl10_ink_finetune.load_model dispatches on config.model_type,
            so the annotator, ink_variant_eval, the LOLO screen and inkcx_infer load them unchanged.
  cool      `cool <tag> <step>` branches a cool-down (train.cooldown steps, lr 1 -> .03 cosine) from the full state
            saved at that checkpoint into train/<tag>_cool<step>: the learning-curve points of a WSD run.

    python/.venv/Scripts/python.exe scripts/ink/inkcx_train.py train <tag> | cool <tag> <step> | selftest
    (INKCX_CONFIG=<config> overrides configs/ink/inkcx.json; the orchestrator's card is kept under ORCH_JOB_ID)

ML / analysis side (user 2026-09-29): Python; the deliverable lane stays C.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'first_letters'))
import inkdn_common as C  # noqa: E402
import inkcx_aug as AUG  # noqa: E402
import inkcx_data as DATA  # noqa: E402
import inkcx_models as X  # noqa: E402

ROOT = C.ROOT
CONFIG = ROOT / os.environ.get('INKCX_CONFIG', 'configs/ink/inkcx.json')
Z = 17
P = 128


def cfg():
    return C.read_json(CONFIG)


def pin_for(c):
    """Pin this process to the config's card unless the workload orchestrator assigned one (ORCH_JOB_ID set)."""
    if os.environ.get('ORCH_JOB_ID'):
        return False
    C.pin_gpu(c)
    return True


def import_F(c):
    """fl10_ink_finetune pins a card at import: import it, then re-pin to this config's card before CUDA starts."""
    import fl10_ink_finetune as F
    pin_for(c)
    return F


# --------------------------------------------------------------------------------------------------- sampling
def scroll_shares(area, cap):
    """{scroll: share} proportional to area with every share capped at `cap` (water-filling: a capped scroll is
    fixed at the cap and the remaining mass is split among the others in proportion). When the cap cannot be met
    (fewer than 1 / cap scrolls) the proportional shares stand -- the earlier version oscillated there (review
    2026-10-07)."""
    tot = float(sum(area.values()))
    prop = {k: v / tot for k, v in area.items()}
    if cap >= 1.0 or len(prop) * cap < 1.0 - 1e-9:
        return prop
    fixed = {}
    for _ in range(len(prop)):
        free = {k: v for k, v in area.items() if k not in fixed}
        mass = 1.0 - sum(fixed.values())
        ft = float(sum(free.values()))
        share = {k: mass * v / ft for k, v in free.items()}
        over = {k for k, v in share.items() if v > cap + 1e-9}
        if not over:
            return {**fixed, **share}
        for k in over:
            fixed[k] = cap
    return prop


class Sampler:
    """Segment draw probabilities from train.mix (annotated vs teacher), the per-scroll cap and supervised area."""

    def __init__(self, segs, tc, rng):
        self.segs, self.rng = segs, rng
        mix = tc.get('mix', {})
        cap = float(mix.get('scroll_cap', 1.0))
        groups = {'annotated': [s for s in segs if s.kind in ('human', 'ir')],
                  'teacher': [s for s in segs if s.kind == 'teacher']}
        gp = {'annotated': float(mix.get('annotated', 0.7)), 'teacher': float(mix.get('teacher', 0.3))}
        for g, lst in groups.items():
            if not lst:
                gp[g] = 0.0
        tot = sum(gp.values())
        if tot <= 0:
            raise ValueError('no segments to draw from')
        gp = {g: v / tot for g, v in gp.items()}
        w = np.zeros(len(segs))
        self.report = {}
        for g, lst in groups.items():
            if not lst:
                continue
            area = {}
            for s in lst:
                area[s.scroll] = area.get(s.scroll, 0) + s.n_sup
            sh = scroll_shares(area, cap)
            self.report[g] = dict(p=gp[g], scrolls=sh)
            for s in lst:
                w[segs.index(s)] = gp[g] * sh[s.scroll] * s.n_sup / area[s.scroll]
        self.p = w / w.sum()

    def pick(self):
        return self.segs[self.rng.choice(len(self.segs), p=self.p)]


def papyrus_fraction(Xw, out=P):
    """Share of the window's centre out x out crop with data on the middle layer (the patch the network will see,
    up to the rotation)."""
    S = Xw.shape[-1]
    o = (S - out) // 2
    return float((Xw[Xw.shape[0] // 2, o:o + out, o:o + out] > 0).mean())


def sample_batch(sampler, B, rng, tc):
    """B source windows: (B, 17, S, S) uint8 layers and (B, S, S) int8 labels (1 ink / 0 not / -1 ignore). A window
    whose centre patch holds less than train.min_papyrus of data is redrawn (up to max_redraws times): such a patch
    collapses to a constant under the robust norm, and an exactly constant input makes the LayerNorm stack's
    backward overflow (2026-10-07). Redraws are counted on the sampler."""
    S = int(tc.get('source_px', AUG.SRC))
    zj, jp = int(tc['z_jitter']), int(tc.get('jitter_px', 64))
    minp, tries = float(tc.get('min_papyrus', 0.05)), int(tc.get('max_redraws', 8))
    X_ = np.zeros((B, Z, S, S), np.uint8)
    Y_ = np.full((B, S, S), -1, np.int8)
    for b in range(B):
        for attempt in range(tries + 1):
            s = sampler.pick()
            pool = s.ink_idx if (rng.random() < tc['ink_centred'] and len(s.ink_idx)) else s.sup_idx
            cy, cx = pool[rng.integers(len(pool))]
            jy, jx = rng.integers(-jp, jp + 1, 2)
            zc = s.D // 2 + int(rng.integers(-zj, zj + 1))
            z0 = min(max(0, zc - Z // 2), s.D - Z)
            Xw, Yw = s.window(z0, Z, int(cy + jy) - S // 2, int(cx + jx) - S // 2, S)
            if papyrus_fraction(Xw) >= minp or attempt == tries:
                break
            sampler.redraws = getattr(sampler, 'redraws', 0) + 1
        X_[b], Y_[b] = Xw, Yw
    return X_, Y_


def neutralise_constant(xb, Ya, thr=1e-4):
    """Samples whose robust-normalised patch has (near) zero variance -- a saturated or empty window the norm
    collapsed to a constant -- get every label set to -1: their loss and therefore their whole backward are exactly
    zero, so the LayerNorm stack's 1/sqrt(eps) amplification never meets a non-zero gradient. Returns (Ya, n)."""
    import torch
    sd = xb.detach().flatten(1).float().std(dim=1)
    bad = sd < thr
    n = int(bad.sum())
    if n:
        Ya = Ya.clone()
        Ya[bad] = -1
    return Ya, n


# --------------------------------------------------------------------------------------------------- schedule
def lr_mult(step, steps, warmup, cooldown, floor=0.03):
    """Warmup-stable-decay: linear warm-up, constant, then a cosine cool-down to `floor` over the last steps."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    start = steps - cooldown
    if step < start or cooldown <= 0:
        return 1.0
    t = min(1.0, (step - start) / cooldown)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def param_groups(model, wd):
    """AdamW groups: weight decay on conv / linear weights only; none on biases, norm parameters and the GRN gamma /
    beta (shape (1, C, 1, 1), so the ndim rule alone would decay them -- review 2026-10-07)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or '.grn.' in n or n.endswith('.gamma') or n.endswith('.beta'):
            no_decay.append(p)
        else:
            decay.append(p)
    return [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]


def jf(x):
    """A float for log.jsonl: non-finite -> null (json.dumps would emit the invalid token NaN)."""
    x = float(x)
    return x if math.isfinite(x) else None


def cfg_rel():
    return str(CONFIG.relative_to(ROOT)) if CONFIG.is_relative_to(ROOT) else str(CONFIG)


def save_atomic(obj, path):
    import torch
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, str(tmp))
    os.replace(tmp, path)


def step_ok(total, gn=None):
    """A step is applied only when its loss and (after clipping) its gradient norm are finite: one bad batch must
    not poison the weights (cnx1 went NaN at step 8625 of 48000 on 2026-10-07 with no loss spike before it)."""
    import torch
    if not bool(torch.isfinite(total.detach()).all()):
        return False
    if gn is not None and not bool(torch.isfinite(torch.as_tensor(gn)).all()):
        return False
    return True


def weights_finite(model):
    import torch
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def ema_update(ema, model, decay):
    import torch
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm.detach(), 1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def payload_of(model, ema, step, tag, c, extra=None):
    st = dict(model=ema.model.state_dict(), model_raw=model.model.state_dict(), config=dict(model.cfg), step=int(step),
              train=dict(tag=tag, config=c, config_path=cfg_rel(), **(extra or {})))
    return st


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


# -------------------------------------------------------------------------------------------------------- run
def run(tag, c, segs, F, dev, steps, sched, init_state=None, log_prefix=''):
    """The training loop. sched(step) -> lr multiplier. init_state = a full state dict to branch from (cool)."""
    import torch
    tc, mc = c['train'], c['model']
    out = C.rel(c['experiment']) / 'train' / tag
    (out / 'ckpt').mkdir(parents=True, exist_ok=True)
    seed = int(tc['seed'])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model_cfg = X.model_config(mc['model_type'], mc.get('size', 'm'),
                               **{k: v for k, v in mc.items() if k not in ('model_type', 'size')})
    model = X.build(model_cfg).to(dev)
    model.return_ds = True                                 # the trainer wants the deep-supervision heads (if any)
    ema = copy.deepcopy(model).eval()
    ema.return_ds = False
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    teacher = None
    wd_ = float(tc.get('w_distill', 0.0))
    if wd_ > 0:
        teacher, _, _ = F.load_model(C.rel(tc['distill_ckpt']), dev)
        teacher.eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
    model.train()
    params = [p_ for p_ in model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(param_groups(model, float(tc['wd'])), lr=float(tc['lr']),
                            betas=tuple(float(b) for b in tc.get('betas', (0.9, 0.999))))
    lrs = torch.optim.lr_scheduler.LambdaLR(opt, sched)
    amp = str(tc.get('amp', 'bf16'))
    use_amp = dev.type == 'cuda' and amp in ('bf16', 'fp16')
    amp_dtype = torch.bfloat16 if amp == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and amp == 'fp16')
    sampler = Sampler(segs, tc, rng)
    C.log(f'{tag}: {len(segs)} segments; draws {json.dumps(sampler.report)}')
    start = 0
    resume = out / 'resume.pth'
    state = None
    if resume.exists():
        state = torch.load(str(resume), map_location='cpu', weights_only=False)
        C.log(f'{tag}: resuming from step {state["step"]}')
    elif init_state is not None:
        state = init_state
        state = dict(state, step=0)
        C.log(f'{tag}: branched from a saved state')
    if state is not None:
        model.model.load_state_dict(state['model'])
        ema.model.load_state_dict(state['ema'])
        if resume.exists() or init_state is not None and state.get('keep_opt', True):
            opt.load_state_dict(state['opt'])
        if resume.exists():
            lrs.load_state_dict(state['lrs'])
        # the data stream continues from the saved state for a resume AND for a branch (a cool-down must see
        # fresh draws, not the parent's first batches again -- review 2026-10-07)
        rng.bit_generator.state = state['rng']
        torch.set_rng_state(state['torch_rng'])
        if dev.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(state['cuda_rng'])
        start = int(state['step'])
    logf = open(out / 'log.jsonl', 'a')
    t0, tl = time.time(), time.time()
    ema_decay = float(tc['ema'])
    aug_cfg = dict(AUG.DEFAULT, **tc.get('aug', {}), source_px=int(tc.get('source_px', AUG.SRC)))
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    def full_state(step):
        return dict(model=model.model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                    lrs=lrs.state_dict(), rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if dev.type == 'cuda' else None, step=int(step))

    def save_state(path, step):
        tmp = path.with_name(path.name + '.tmp')
        torch.save(full_state(step), str(tmp))
        os.replace(tmp, path)

    skipped = 0
    max_skips = int(tc.get('max_skipped_steps', 50))
    const_thr = float(tc.get('const_std_thr', 1e-4))
    n_const = 0
    sampler.redraws = 0
    for step in range(start, steps):
        Xs, Ys = sample_batch(sampler, int(tc['batch']), rng, tc)
        Xa, Ya, _ = AUG.augment_np(Xs, Ys, rng, aug_cfg, dev)
        xb = F.robust_norm(Xa)[:, None]
        Ya, nc = neutralise_constant(xb, Ya, const_thr)
        n_const += nc
        with torch.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            outs = model(xb)
            tl_ = None
            if teacher is not None:
                with torch.no_grad():
                    tl_ = F.logits_full(teacher, xb)
        outs = [o.float() for o in outs] if isinstance(outs, list) else outs.float()
        loss, bce, dice = X.ds_loss(outs, Ya, F.masked_loss)
        total = loss
        distill = torch.zeros((), device=dev)
        if teacher is not None:
            main = outs[0] if isinstance(outs, list) else outs
            free = ((Ya < 0) & (Xa.amax(1) > 0)).float()
            distill = (torch.nn.functional.binary_cross_entropy_with_logits(
                main[:, 0], torch.sigmoid(tl_.float()[:, 0]), reduction='none') * free).sum() / free.sum().clamp(min=1)
            total = total + wd_ * distill
        opt.zero_grad(set_to_none=True)
        gn = torch.zeros(())
        unscaled = False
        ok = step_ok(total)
        if ok:
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            unscaled = True
            gn = torch.nn.utils.clip_grad_norm_(params, float(tc.get('clip', 1.0)))
            ok = step_ok(total, gn)
        if ok:
            scaler.step(opt)
            scaler.update()
            ema_update(ema, model, ema_decay)
        else:                                               # a non-finite loss or gradient: the step is skipped
            skipped += 1
            if unscaled and scaler.is_enabled():            # fp16: let the scaler see the inf and back off its scale
                scaler.step(opt)                            # (skips the update itself on found_inf)
                scaler.update()
            opt.zero_grad(set_to_none=True)
            logf.write(json.dumps(dict(step=step, skipped=True, loss=jf(loss), grad_norm=jf(gn))) + '\n')
            logf.flush()
            C.log(f'{log_prefix}{tag} step {step}: non-finite loss / gradient, step skipped ({skipped} so far)')
            if skipped > max_skips:
                raise RuntimeError(f'{tag}: more than {max_skips} non-finite steps; the run is unstable')
        lrs.step()
        nxt = step + 1
        if step % int(tc.get('log_every', 25)) == 0 or nxt == steps:
            now = time.time()
            rec = dict(step=step, loss=jf(loss), bce=jf(bce), dice=jf(dice), distill=jf(distill),
                       grad_norm=jf(gn), skipped=skipped, const_dropped=n_const, redraws=sampler.redraws,
                       lr=lrs.get_last_lr()[0], sec=round(now - t0, 1),
                       s_per_step=round((now - tl) / max(1, int(tc.get('log_every', 25))), 3),
                       gpu_peak_mb=(round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == 'cuda' else None))
            tl = now
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            if step % (10 * int(tc.get('log_every', 25))) == 0 or nxt == steps:
                C.log(f'{log_prefix}{tag} step {step}/{steps}: loss {float(loss):.4f} bce {float(bce):.4f} dice '
                      f'{float(dice):.4f} lr {rec["lr"]:.2e} {rec["s_per_step"]} s/step '
                      f'{"" if rec["gpu_peak_mb"] is None else str(rec["gpu_peak_mb"]) + " MB"} ({now - t0:.0f} s)')
        if nxt % int(tc.get('save_every', 1000)) == 0 and nxt < steps:
            save_state(resume, nxt)
        if nxt % int(tc.get('ckpt_every', 6000)) == 0 and nxt < steps:
            if not (weights_finite(model) and weights_finite(ema)):
                raise RuntimeError(f'{tag}: non-finite weights at step {nxt}; aborting before a bad checkpoint')
            save_atomic(payload_of(model, ema, nxt, tag, c), out / 'ckpt' / f'step{nxt:06d}.pth')
            save_state(out / 'ckpt' / f'step{nxt:06d}.state.pth', nxt)
    if not (weights_finite(model) and weights_finite(ema)):
        raise RuntimeError(f'{tag}: non-finite weights at the end; no model.pth written')
    final = payload_of(model, ema, steps, tag, c, dict(seconds=round(time.time() - t0, 1),
                                                       plan_sha=sha_file(DATA.data_dir(c) / 'plan.json'),
                                                       gate_sha=sha_file(DATA.data_dir(c) / 'gate.json')))
    save_state(out / 'ckpt' / f'step{steps:06d}.state.pth', steps)
    save_atomic(final, out / 'model.pth')                   # last: its existence means 'complete'
    rec = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), tag=tag, steps=steps,
               config=cfg_rel(), config_sha256=sha_file(CONFIG),
               script_sha256=sha_file(__file__), segments=[s.name for s in segs], draws=sampler.report,
               params=X.n_params(model), seconds=round(time.time() - t0, 1))
    C.write_json(out / 'run.json', rec)
    if resume.exists():
        resume.unlink()
    C.log(f'{tag}: done, {steps} steps ({time.time() - t0:.0f} s) -> {out / "model.pth"}')
    return out / 'model.pth'


def train(tag):
    import torch
    c = cfg()
    tc = c['train']
    F = import_F(c)
    dev = C.device(c)
    torch.set_num_threads(int(tc.get('threads', 8)))
    out = C.rel(c['experiment']) / 'train' / tag
    if (out / 'model.pth').exists():
        C.log(f'{tag}: model.pth exists -> nothing to do')
        return
    segs = DATA.load_corpus(c)
    if not segs:
        raise RuntimeError('no cached segments: run inkcx_data.py plan, fetch, gate, labels first')
    steps, warm, cool = int(tc['steps']), int(tc['warmup']), int(tc.get('cooldown', 0))
    run(tag, c, segs, F, dev, steps, lambda s: lr_mult(s, steps, warm, cool))


def cool(tag, step):
    """Branch a cool-down from train/<tag>/ckpt/step<step>.state.pth into train/<tag>_cool<step>."""
    import torch
    c = cfg()
    tc = c['train']
    F = import_F(c)
    dev = C.device(c)
    torch.set_num_threads(int(tc.get('threads', 8)))
    src = C.rel(c['experiment']) / 'train' / tag / 'ckpt' / f'step{int(step):06d}.state.pth'
    if (C.rel(c['experiment']) / 'train' / f'{tag}_cool{int(step)}' / 'model.pth').exists():
        C.log(f'{tag}_cool{int(step)}: model.pth exists -> nothing to do')
        return
    st = torch.load(str(src), map_location='cpu', weights_only=False)
    segs = DATA.load_corpus(c)
    cool_steps = int(tc.get('cooldown', 6000))
    run(f'{tag}_cool{int(step)}', c, segs, F, dev, cool_steps, lambda s: lr_mult(s, cool_steps, 0, cool_steps),
        init_state=st, log_prefix='[cool] ')


# ---------------------------------------------------------------------------------------------------- torture
def torture(dev=None, amp='bf16', steps=60, size='m', seed=0, log=True):
    """Degenerate batches through the REAL training step (window -> O(2) augmentation -> robust norm -> autocast
    forward -> masked BCE + Dice -> backward -> clip -> AdamW): all-zero windows, saturated 255, constant grey, a
    single bright spike in zeros, two-valued, random; labels all -1 (nothing supervised), all 0, all 1, random;
    plus a block driven into GELU saturation (the cnx1 NaN mechanism). Every loss, gradient norm and weight must
    stay finite for `steps` optimiser steps; returns the extremes seen. On CUDA this runs the bf16 path used in
    training; the selftest runs it on the CPU with the toy size."""
    import torch
    import fl10_ink_finetune as F
    dev = dev or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = X.model_config('inkcx_cnx', size, **({} if size != 't' else dict(width=8, stem_ch=4)))
    model = X.build(cfg).to(dev)
    model.return_ds = True
    model.train()
    with torch.no_grad():                                  # one expanded channel of the first block saturated
        blk = model.model.enc[0][0]
        blk.expand.weight[0].zero_()
        blk.expand.bias[0] = -8.0
    opt = torch.optim.AdamW(param_groups(model, 0.05), lr=1e-4)
    use_amp = dev.type == 'cuda' and amp in ('bf16', 'fp16')
    amp_dtype = torch.bfloat16 if amp == 'bf16' else torch.float16
    S, B = 192, 8
    kinds = ['zeros', 'sat255', 'const128', 'spike', 'twoval', 'random', 'random', 'random']
    worst = dict(max_abs_logit=0.0, max_grad_norm=0.0, max_abs_weight=0.0, min_loss=float('inf'),
                 max_loss=0.0, non_finite=0)
    for step in range(steps):
        Xs = np.zeros((B, Z, S, S), np.uint8)
        Ys = np.full((B, S, S), -1, np.int8)
        for b, kind in enumerate(kinds):
            if kind == 'sat255':
                Xs[b] = 255
            elif kind == 'const128':
                Xs[b] = 128
            elif kind == 'spike':
                Xs[b, 8, S // 2, S // 2] = 255
            elif kind == 'twoval':
                Xs[b] = np.where(rng.random((Z, S, S)) < 0.5, 7, 9).astype(np.uint8)
            elif kind == 'random':
                Xs[b] = (rng.random((Z, S, S)) * 255).astype(np.uint8)
            lab = step % 4
            if lab == 1:
                Ys[b] = 0
            elif lab == 2:
                Ys[b] = 1
            elif lab == 3:
                Ys[b] = rng.integers(-1, 2, (S, S)).astype(np.int8)
        Xa, Ya, _ = AUG.augment_np(Xs, Ys, rng, dict(rotation='o2', exact_share=0.5, mirror_p=0.5), dev)
        xb = F.robust_norm(Xa)[:, None]
        assert bool(torch.isfinite(xb).all()), 'robust_norm produced a non-finite value'
        Ya, nc = neutralise_constant(xb, Ya)                 # the trainer's own rule: constant patches carry no loss
        worst['const_dropped'] = worst.get('const_dropped', 0) + nc
        assert nc >= 4, f'the four constant kinds (zeros, sat255, const128, spike) must be neutralised, got {nc}'
        with torch.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            outs = model(xb)
        outs = [o.float() for o in outs] if isinstance(outs, list) else outs.float()
        main = outs[0] if isinstance(outs, list) else outs
        loss, _, _ = X.ds_loss(outs, Ya, F.masked_loss)
        opt.zero_grad(set_to_none=True)
        fwd_ok = bool(torch.isfinite(main).all())
        ok_ = fwd_ok and step_ok(loss)
        gn = torch.zeros(())
        if ok_:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
            ok_ = step_ok(loss, gn)
        if not ok_:
            worst['non_finite'] += 1
            if 'diagnosis' not in worst:                   # once: which samples, which module, and fp32 on the same batch
                worst['diagnosis'] = diagnose(model, xb, Ya, kinds, main, use_amp, amp_dtype, F)
                if log:
                    print(json.dumps(dict(step=step, forward_finite=fwd_ok, **worst['diagnosis'])))
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        worst['max_abs_logit'] = max(worst['max_abs_logit'], float(main.abs().max()))
        worst['max_grad_norm'] = max(worst['max_grad_norm'], float(gn))
        worst['min_loss'], worst['max_loss'] = min(worst['min_loss'], float(loss)), max(worst['max_loss'], float(loss))
    worst['max_abs_weight'] = max(float(p.detach().abs().max()) for p in model.parameters())
    worst['weights_finite'] = weights_finite(model)
    worst['device'], worst['amp'] = str(dev), amp if use_amp else 'fp32'
    worst['passed'] = worst['non_finite'] == 0 and worst['weights_finite']
    if log:
        print(json.dumps(worst))
    return worst


def diagnose(model, xb, Ya, kinds, main, use_amp, amp_dtype, F):
    """Name the trouble: per-sample finite / non-finite logits by window kind; the first module (forward order)
    whose output holds a non-finite value under the training precision; and whether the same batch is finite in
    fp32 (forward and backward)."""
    import torch
    out = {}
    bad = ~torch.isfinite(main.detach().flatten(1)).all(1)
    out['non_finite_samples'] = [k for k, b in zip(kinds, bad.tolist()) if b]
    first = []

    def hook(name):
        def f(mod, inp, o):
            t = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(t) and not first and not bool(torch.isfinite(t).all()):
                first.append(dict(module=name, dtype=str(t.dtype), n_nonfinite=int((~torch.isfinite(t)).sum()),
                                  in_max=float(max(float(i.detach().abs().max()) for i in inp if torch.is_tensor(i)) if inp else 0.0)))
        return f
    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if n]
    with torch.no_grad(), torch.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        model(xb)
    for h in hs:
        h.remove()
    out['first_non_finite_module'] = first[0] if first else None
    # the same batch in fp32
    model.zero_grad(set_to_none=True)
    o32 = model(xb.float())
    o32 = [o.float() for o in o32] if isinstance(o32, list) else o32.float()
    m32 = o32[0] if isinstance(o32, list) else o32
    l32, _, _ = X.ds_loss(o32, Ya, F.masked_loss)
    fwd32 = bool(torch.isfinite(m32).all()) and bool(torch.isfinite(l32))
    bwd32 = None
    if fwd32:
        l32.backward()
        bwd32 = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    out['fp32_forward_finite'], out['fp32_backward_finite'] = fwd32, bwd32
    out['logit_abs_max_fp32'] = float(m32.detach().abs().max()) if fwd32 else None
    # per sample (fp32): which window kinds give a non-finite backward on their own
    per = {}
    for i, k in enumerate(kinds):
        model.zero_grad(set_to_none=True)
        oi = model(xb[i:i + 1].float())
        oi = [o.float() for o in oi] if isinstance(oi, list) else oi.float()
        li, _, _ = X.ds_loss(oi, Ya[i:i + 1], F.masked_loss)
        if not bool(torch.isfinite(li)):
            per[f'{i}:{k}'] = 'loss non-finite'
            continue
        li.backward()
        per[f'{i}:{k}'] = bool(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
    out['per_sample_backward_finite_fp32'] = per
    # the operation: PyTorch's anomaly mode names the backward function that first returned a non-finite value
    model.zero_grad(set_to_none=True)
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            oa = model(xb.float())
            oa = [o.float() for o in oa] if isinstance(oa, list) else oa.float()
            la, _, _ = X.ds_loss(oa, Ya, F.masked_loss)
            la.backward()
        out['anomaly'] = 'none raised'
    except RuntimeError as e:
        out['anomaly'] = str(e).splitlines()[0][:300]
    model.zero_grad(set_to_none=True)
    return out


# --------------------------------------------------------------------------------------------------- selftest
def selftest():
    import tempfile
    import torch
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('ORCH_JOB_ID', 'selftest')
    ok = 0
    rng = np.random.default_rng(0)
    # 1: the schedule and the parameter groups
    assert abs(lr_mult(0, 100, 10, 20) - 0.1) < 1e-9 and lr_mult(9, 100, 10, 20) == 1.0 and lr_mult(50, 100, 10, 20) == 1.0
    assert abs(lr_mult(99, 100, 10, 20) - (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * 0.95)))) < 1e-9
    assert lr_mult(80, 100, 10, 20) == 1.0 and 0.03 < lr_mult(90, 100, 10, 20) < 1.0
    sh = scroll_shares({'a': 80, 'b': 10, 'c': 10}, 0.35)
    assert abs(sh['a'] - 0.35) < 1e-9 and abs(sh['b'] - 0.325) < 1e-9 and abs(sum(sh.values()) - 1) < 1e-9
    sh2 = scroll_shares({'a': 50, 'b': 50}, 0.35)
    assert sh2 == {'a': 0.5, 'b': 0.5}
    sh3 = scroll_shares({'a': 90, 'b': 10}, 0.35)                 # infeasible cap: proportional, no oscillation
    assert abs(sh3['a'] - 0.9) < 1e-9 and abs(sh3['b'] - 0.1) < 1e-9
    sh4 = scroll_shares({'a': 60, 'b': 30, 'c': 5, 'd': 5}, 0.35)   # two rounds of water-filling
    assert abs(sh4['a'] - 0.35) < 1e-9 and abs(sh4['b'] - 0.35) < 1e-9 and abs(sh4['c'] - 0.15) < 1e-9
    toy = X.build(X.model_config('inkcx_cnx', 't', width=8, stem_ch=4))
    pg = param_groups(toy, 0.05)
    assert pg[0]['weight_decay'] == 0.05 and pg[1]['weight_decay'] == 0.0
    no_decay_ids = {id(p) for p in pg[1]['params']}
    for n, p in toy.named_parameters():
        if '.grn.' in n or p.ndim <= 1:
            assert id(p) in no_decay_ids, n                         # GRN gamma / beta, biases, norms: no decay
        else:
            assert id(p) not in no_decay_ids, n
    assert sum(p.numel() for g in pg for p in g['params']) == sum(p.numel() for p in toy.parameters())
    ok += 1
    # 2: the sampler: mix and caps on stub segments; windows of the right shape from dense and tiled segments

    def dense(name, scroll, kind, n_ink=200):
        s = DATA.Seg()
        s.name, s.obj, s.scroll, s.kind, s.um = name, scroll, scroll, kind, 9.362
        s.vol = (rng.random((21, 260, 300)) * 255).astype(np.uint8)
        s.D, s.H, s.W = 21, 260, 300
        s.ink = np.zeros((260, 300), bool)
        s.ink[100:110, 100:100 + n_ink // 10] = True
        s.sup = np.ones((260, 300), bool)
        return s.finish(1)
    segs = [dense('h1', 'PHerc0139', 'human'), dense('h2', 'PHercParis4', 'human'), dense('t1', 'PHerc0139', 'teacher'),
            dense('t2', 'PHerc0814', 'teacher')]
    tc = dict(mix=dict(annotated=0.7, teacher=0.3, scroll_cap=0.6), ink_centred=0.5, z_jitter=2, jitter_px=64,
              source_px=192, batch=4)
    smp = Sampler(segs, tc, np.random.default_rng(1))
    assert abs(smp.p[:2].sum() - 0.7) < 1e-9 and abs(smp.p[2:].sum() - 0.3) < 1e-9
    counts = np.zeros(4)
    for _ in range(2000):
        counts[segs.index(smp.pick())] += 1
    assert abs(counts[:2].sum() / 2000 - 0.7) < 0.05
    Xs, Ys = sample_batch(smp, 6, np.random.default_rng(2), tc)
    assert Xs.shape == (6, 17, 192, 192) and Ys.shape == (6, 192, 192) and Xs.dtype == np.uint8 and Ys.dtype == np.int8
    assert (Ys == 1).any() and (Ys == 0).any()
    only_t = Sampler(segs[2:], tc, np.random.default_rng(1))
    assert abs(only_t.p.sum() - 1) < 1e-9 and 'annotated' not in only_t.report
    ok += 1
    # 3: a short CPU run on the toy model: finite, logs, resume.pth + checkpoint + model.pth written; the model
    # loads through fl10_ink_finetune.load_model and forwards; a resumed run reproduces the un-interrupted one
    F = import_F(dict(gpu={}))
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as td_b:
        c = dict(experiment=td, gpu={}, model=dict(model_type='inkcx_cnx', size='t', width=8, stem_ch=4),
                 train=dict(seed=3, steps=6, warmup=2, cooldown=2, batch=2, lr=1e-3, wd=0.05, clip=1.0, amp='none',
                            ema=0.9, ink_centred=0.5, z_jitter=2, jitter_px=64, source_px=192,
                            aug=dict(rotation='o2', exact_share=0.5, mirror_p=0.5), mix=tc['mix'], w_distill=0.0,
                            save_every=3, ckpt_every=4, log_every=1, threads=2))
        dev = torch.device('cpu')
        run('toy', c, segs, F, dev, 6, lambda s: lr_mult(s, 6, 2, 2))
        out = Path(td) / 'train' / 'toy'
        recs = [json.loads(l) for l in (out / 'log.jsonl').read_text().splitlines()]
        assert len(recs) == 6 and all(np.isfinite(r['loss']) for r in recs)
        assert (out / 'model.pth').exists() and (out / 'ckpt' / 'step000004.pth').exists() and not (out / 'resume.pth').exists()
        m, payload, info = F.load_model(out / 'model.pth', dev)
        assert info['family'] == 'inkcx' and payload['step'] == 6 and m.tta == 'd4'
        with torch.no_grad():
            assert m(torch.randn(1, 1, 17, 128, 128)).shape == (1, 1, 128, 128)
        # interrupted at step 3 (resume.pth was written there) -> the continuation reproduces steps 3..5
        full = [r['loss'] for r in recs]
        c2 = dict(c, experiment=td_b)
        run('toy2', c2, segs, F, dev, 3, lambda s: lr_mult(s, 6, 2, 2))      # stops after 3 steps: writes model.pth
        # emulate an interruption: rebuild the resume state from the 3-step run's final full state
        out2 = Path(td_b) / 'train' / 'toy2'
        st = torch.load(str(out2 / 'ckpt' / 'step000003.state.pth'), map_location='cpu', weights_only=False)
        (out2 / 'model.pth').unlink()
        torch.save(st, str(out2 / 'resume.pth'))
        run('toy2', c2, segs, F, dev, 6, lambda s: lr_mult(s, 6, 2, 2))
        recs2 = [json.loads(l) for l in (out2 / 'log.jsonl').read_text().splitlines()]
        cont = [r['loss'] for r in recs2 if r['step'] >= 3]
        assert len(cont) == 3 and all(abs(a - b) < 1e-5 for a, b in zip(full[3:], cont)), (full, cont)
        # cool-down branch from the step-4 state runs, writes its own model.pth, and CONTINUES the data stream:
        # its first batch equals what the parent drew at step 4 (same RNG state), not the parent's first batch
        st4 = torch.load(str(out / 'ckpt' / 'step000004.state.pth'), map_location='cpu', weights_only=False)
        rng_probe = np.random.default_rng(0)
        rng_probe.bit_generator.state = st4['rng']
        smp_probe = Sampler(segs, c['train'], rng_probe)
        Xp, _ = sample_batch(smp_probe, 2, rng_probe, c['train'])
        run('toy_cool4', c, segs, F, dev, 2, lambda s: lr_mult(s, 2, 0, 2), init_state=st4)
        assert (Path(td) / 'train' / 'toy_cool4' / 'model.pth').exists()
        rng_fresh = np.random.default_rng(int(c['train']['seed']))
        smp_fresh = Sampler(segs, c['train'], rng_fresh)
        Xf, _ = sample_batch(smp_fresh, 2, rng_fresh, c['train'])
        assert not np.array_equal(Xp, Xf)                           # the branch's stream differs from a fresh start
    ok += 1
    # 4a: the constant-patch rules: a window with too little papyrus is redrawn; a normalised patch with zero
    # variance loses its labels (so its backward is exactly zero); real-looking patches are untouched
    sparse = dense('sp', 'PHerc0139', 'human')
    sparse.vol[:] = 0
    sparse.vol[:, 128:132, 128:132] = 200                   # a 4x4 island of papyrus = 0.1 % of a 128 patch
    sparse.ink[:] = False
    sparse.ink[129, 129] = True
    sparse.sup[:] = False
    sparse.sup[128:132, 128:132] = True
    sparse.finish(1)
    assert papyrus_fraction(sparse.window(0, 17, 130 - 96, 130 - 96, 192)[0]) < 0.001
    assert papyrus_fraction(segs[0].window(0, 17, 0, 0, 192)[0]) > 0.98      # random uint8 holds a few exact zeros
    sp_s = Sampler([sparse], tc, np.random.default_rng(7))
    sample_batch(sp_s, 4, np.random.default_rng(7), dict(tc, min_papyrus=0.05, max_redraws=3))
    assert sp_s.redraws == 4 * 3, sp_s.redraws                      # every draw exhausted its redraws
    xb_c = torch.zeros(3, 1, 17, 128, 128)
    xb_c[1] = torch.randn(1, 17, 128, 128)
    xb_c[2] = 0.5                                             # constant non-zero: also zero variance
    Yc = torch.zeros(3, 128, 128, dtype=torch.long)
    Yn, nbad = neutralise_constant(xb_c, Yc)
    assert nbad == 2 and (Yn[0] == -1).all() and (Yn[2] == -1).all() and (Yn[1] == 0).all() and (Yc[0] == 0).all()
    ok += 1
    # 4: the non-finite guard: finite -> applied; NaN / inf loss or gradient norm -> skipped; weights check
    fin = torch.tensor(1.2)
    assert step_ok(fin) and step_ok(fin, torch.tensor(3.0)) and step_ok(fin, 0.5)
    assert not step_ok(torch.tensor(float('nan'))) and not step_ok(torch.tensor(float('inf')))
    assert not step_ok(fin, torch.tensor(float('nan'))) and not step_ok(fin, float('inf'))
    assert weights_finite(toy)
    bad = copy.deepcopy(toy)
    with torch.no_grad():
        next(bad.parameters()).fill_(float('nan'))
    assert not weights_finite(bad)
    ok += 1
    # 5: the torture loop on the CPU (toy size, fp32): degenerate windows and labels through the real step, no
    # non-finite loss / gradient, weights finite
    w = torture(torch.device('cpu'), amp='none', steps=12, size='t', log=False)
    assert w['non_finite'] == 0 and w['weights_finite'] and w['max_grad_norm'] > 0 and np.isfinite(w['max_abs_logit'])
    ok += 1
    # 6: the EMA update is a lerp
    a, b = copy.deepcopy(toy), copy.deepcopy(toy)
    with torch.no_grad():
        for p_ in b.parameters():
            p_.add_(1.0)
    ema_update(a, b, 0.9)
    pa, pb = next(a.parameters()), next(toy.parameters())
    assert torch.allclose(pa, pb + 0.1), float((pa - pb).mean())
    ok += 1
    print(f'inkcx_train selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    if not a or a[0] == 'selftest':
        selftest()
    elif a[0] == 'train':
        train(a[1])
    elif a[0] == 'cool':
        cool(a[1], int(a[2]))
    elif a[0] == 'torture':                                 # torture [steps] [size] [amp] [cpu]: exit 1 unless it passes
        import torch
        dev = torch.device('cpu' if (len(a) > 4 and a[4] == 'cpu') or not torch.cuda.is_available() else 'cuda')
        w = torture(dev, a[3] if len(a) > 3 else 'bf16', int(a[1]) if len(a) > 1 else 60, a[2] if len(a) > 2 else 'm')
        if not w['passed']:
            raise SystemExit(1)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
