"""A faster readerv2_annotate.predict_crop for big GPUs: the same per-patch arithmetic, batched and kept on the device.

The reference loop (readerv2_annotate.patch_prob) is synchronous single-thread Python/numpy: per 32-patch batch it
stacks patches on the CPU, runs 12 small forward calls (3 z windows x 4 flips) and Hann-blends on the CPU.  On the
benchmark GPU that pinned one CPU core while the card ran ~58% SM time at ~1% of its FP16 peak.
This path keeps the arithmetic and its order and changes where it runs:

  * the block (all layers of a fragment's patch grid) is read once (the next one prefetched on a thread) and sent to
    the device once; patches are gathered there;
  * the empty-patch test (any nonzero in any layer) is a summed-area table instead of a .any() per patch;
  * robust_norm runs on the reference's 32-patch groups (identical rows; torch.quantile's 2^24-element limit);
  * the 12 window x flip inputs of PATCHES patches go through the model in forward batches of up to FWD samples,
    and their sigmoids are summed in the reference's order (window-major, then flip) before the division;
  * the Hann blend runs on the device patch by patch in the reference's order, as separate float32 multiply and
    add (no fused multiply-add), and the normalisation is the reference's float32 division.

So the only expected difference from the reference is the model's own fp16 arithmetic at another batch size (cuDNN
picks its algorithms per shape).  Knobs: RV2A_FAST_PATCHES (patches per batch, a multiple of 32) and RV2A_FAST_FWD
(samples per forward call); defaults 128 x 384 on Linux, 32 x 32 on Windows (DEFAULTS: WDDM counts VRAM as the
process's commit, so big batches break claims sized for the old loop).  384, not more: on the worker (torch 2.13 /
cuDNN 9.20) the
model runs 3,970 samples/s at 384 but ~2,200 at 768-3072, because cuDNN moves the network's input Conv3d from an
fp16 tensor-core kernel to a TF32 one at 768 (11.5x its time; output/worker_ink_r60_20261012/worker/model_bench*.json,
profiles).  RV2A_FAST_FIXED=1 pads every forward call to RV2A_FAST_FWD samples with zeros (dropped after): one input
shape -- automatic for a torch.compile'd model, which then builds once (ink_map_replay.py run --impl fast --compile:
1.75x the eager model at 384 on the worker).  A/B with ink_map_replay.py run --impl fast.

    python scripts/ink/ink_fast_infer.py --selftest
"""
from __future__ import annotations

import inspect
import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import ink_context as IC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Default (patches per batch, samples per forward call) by platform.  Linux (the worker): 128 x 384, the measured best.
# Windows (SPICYBOY): 32 x 32, the reference loop's own per-call batch -- under WDDM a process's CUDA allocations
# count in its commit, so 128 x 384 (~20 GB of VRAM) showed as 25 GB of HOST memory and crossed a 24 GB orchestrator
# claim sized for the old loop's ~7.5 GB (vesuvius-c-3e, job 6045, 2026-10-12 18:52).  A job with the claim for it
# raises them with RV2A_FAST_PATCHES / RV2A_FAST_FWD.
DEFAULTS = (32, 32) if os.name == 'nt' else (128, 384)


def knobs(group, patch=128):
    """(patches per batch, samples per forward call); group = the reference's batch (readerv2_annotate.INFER_BATCH),
    whose rows robust_norm normalises together."""
    scale = (patch / 128) ** 2
    forward_default = DEFAULTS[1]
    if os.name == 'nt' and os.environ.get('RV2A_FAST_PROFILE') == 'scroll' and patch == 128:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 48 << 30:
            # main_p30m on the PRO 6000: 1.65 -> 0.93 s per 1024-square
            # crop at 32x64; larger batches were slower. Keep 32 on the 4000.
            forward_default = 64
    patches = int(os.environ.get('RV2A_FAST_PATCHES', str(max(group, int(DEFAULTS[0] / scale) // group * group))))
    fwd = int(os.environ.get('RV2A_FAST_FWD', str(max(1, int(forward_default / scale)))))
    if patches <= 0 or patches % group:
        raise ValueError(f'RV2A_FAST_PATCHES must be a positive multiple of {group}, not {patches}')
    return patches, max(1, fwd)


def nonempty(nz, ys, xs, ya, xa, patch):
    """[(y, x)] of the patch grid ys x xs (row-major, as the reference lists them) whose patch has any nonzero voxel:
    nz is the (H, W) any-layer mask of the block starting at (ya, xa).  A summed-area table, exact."""
    import torch
    s = torch.zeros((nz.shape[0] + 1, nz.shape[1] + 1), dtype=torch.int64, device=nz.device)
    s[1:, 1:] = nz.to(torch.int64).cumsum(0).cumsum(1)
    ty = torch.as_tensor([y - ya for y in ys], device=nz.device)[:, None]
    tx = torch.as_tensor([x - xa for x in xs], device=nz.device)[None, :]
    total = s[ty + patch, tx + patch] - s[ty, tx + patch] - s[ty + patch, tx] + s[ty, tx]
    keep = (total > 0).cpu().numpy()
    return [(y, x) for i, y in enumerate(ys) for j, x in enumerate(xs) if keep[i, j]]


def block_prob(A, model, vol, block, ys, xs, dev, reverse=False):
    """readerv2_annotate.patch_prob on a block already read (vol[:, ys[0]:ys[-1]+PATCH, xs[0]:xs[-1]+PATCH]):
    (prob, ya, xa).  See the module docstring for what is kept and what moves to the device.  The block goes through
    the reference module's own turn_conditioned first (2026-10-12: a checkpoint declaring turn_mask reads masked
    blocks), so a model the reference masks is masked here too.  A CUDA out-of-memory restarts the block with both
    batches halved, down to the reference's own (INFER_BATCH patches, INFER_BATCH samples per call): a card under a
    memory cap (the config's gpu.fraction, 6 GB on the PRO 4000) degrades instead of failing."""
    import torch
    patch, _ = IC.geometry(model)
    group = IC.norm_batch(patch, A.INFER_BATCH)
    per_batch, fwd_max = knobs(group, patch)
    while True:
        try:
            return _block_prob(A, model, vol, block, ys, xs, dev, reverse, per_batch, fwd_max)
        except torch.cuda.OutOfMemoryError:
            if per_batch <= group and fwd_max <= 1:
                raise
            torch.cuda.empty_cache()
            per_batch = max(group, per_batch // 2 // group * group)
            fwd_max = max(1, fwd_max // 2)
            print(f'[ink_fast_infer] CUDA out of memory: the block again at {per_batch} patches, {fwd_max} samples '
                  'per forward call', file=sys.stderr, flush=True)


def _block_prob(A, model, vol, block, ys, xs, dev, reverse, per_batch, fwd_max):
    import torch
    F = A.F
    patch, _ = IC.geometry(model)
    windows, group = A.WINDOWS, IC.norm_batch(patch, A.INFER_BATCH)
    ops = A.tta_ops(model)
    n_ops = len(windows) * len(ops)
    # a torch.compile'd model (OptimizedModule: _orig_mod) or RV2A_FAST_FIXED=1: pad the last forward call to fwd_max
    fixed = os.environ.get('RV2A_FAST_FIXED') == '1' or getattr(model, '_orig_mod', None) is not None
    ya, xa = ys[0], xs[0]
    conditioned = getattr(A, 'turn_conditioned', None)     # absent in readerv2_annotate before 2026-10-12 16:45
    if conditioned is not None:
        # origin = this block's true position in vol on every path (predict, predict_blocked's column blocks,
        # predict_crop_fast's fragments): the fill noise is then drawn from each voxel's position (turnmask
        # NOISE_KIND 'hash', 2026-10-12 ~20:00), so a map does not depend on blocking; a readerv2_annotate older than
        # that takes no origin
        if 'origin' in inspect.signature(conditioned).parameters:
            block = conditioned(model, vol, block, origin=(ya, xa))
        else:
            block = conditioned(model, vol, block)
    block = IC.pad_block(block, ys[-1]-ya+patch, xs[-1]-xa+patch)
    if reverse:
        block = np.ascontiguousarray(block[::-1])
    blk = torch.from_numpy(np.ascontiguousarray(block)).to(dev)
    hb, wb = blk.shape[1:]
    acc = torch.zeros((hb, wb), dtype=torch.float32, device=dev)
    wsum = torch.zeros_like(acc)
    wt = torch.from_numpy(F.hann2d(patch)).to(dev)
    pos = nonempty((blk != 0).any(dim=0), ys, xs, ya, xa, patch)
    ar = torch.arange(patch, device=dev)
    for i in range(0, len(pos), per_batch):
        chunk = pos[i:i + per_batch]
        ty = torch.as_tensor([y - ya for y, _ in chunk], device=dev)
        tx = torch.as_tensor([x - xa for _, x in chunk], device=dev)
        x = blk[:, (ty[:, None] + ar)[:, :, None], (tx[:, None] + ar)[:, None, :]].permute(1, 0, 2, 3)
        # Byte CT has only 256 possible values. Its exact histogram quantiles
        # avoid sorting 278,528 voxels per sample, three times per patch.
        if x.dtype == torch.uint8 and os.environ.get('RV2A_UINT8_NORM', '1') != '0':
            from ink_uint8_norm import robust_norm_uint8
            normalize = robust_norm_uint8
        else:
            x = x.float()
            if os.environ.get('RV2A_FLOAT_NORM', '1') != '0':
                from ink_float_norm import robust_norm_float
                normalize = robust_norm_float
            else:
                normalize = F.robust_norm
        inputs = []
        for z0 in windows:
            xt = torch.cat([normalize(x[g:g + group, z0:z0 + A.Z_DEPTH].contiguous())
                            for g in range(0, len(chunk), group)])[:, None]
            import ink_depth_position as DP
            xt = DP.add_coordinates(model, xt, block.shape[0]//2-z0)
            inputs += [fwd(xt) for fwd, _ in ops]
        big = torch.cat(inputs)
        parts = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            for k in range(0, big.shape[0], fwd_max):
                part = big[k:k + fwd_max]
                n = len(part)
                if fixed and n < fwd_max:          # one input shape, so a compiled model builds once; every op of
                    part = torch.cat([part, part.new_zeros((fwd_max - n,) + tuple(part.shape[1:]))])  # the net is per
                parts.append(F.logits_full(model, part)[:n])                                         # sample
        logits = torch.cat(parts)
        pis = torch.sigmoid(logits.float())[:, 0].reshape(n_ops, len(chunk), patch, patch)
        p = 0
        for k, (_, (_, inv)) in enumerate(itertools.product(windows, ops)):    # the reference's summation order
            p = p + inv(pis[k])
        p = p / n_ops
        for (y, x_), pp in zip(chunk, p):                                      # the reference's blend order
            sl = (slice(y - ya, y - ya + patch), slice(x_ - xa, x_ - xa + patch))
            acc[sl] += pp * wt
            wsum[sl] += wt
    prob = torch.where(wsum > 0, acc / torch.clamp(wsum, min=1e-9), torch.zeros_like(acc))
    return prob.cpu().numpy(), ya, xa


def predict_crop_fast(A, model, vol, frs, rect, dev, reverse=False):
    """readerv2_annotate.predict_crop with block_prob, the next fragment's block read on a thread meanwhile."""
    x0, y0, x1, y1 = rect
    out = np.zeros((y1 - y0, x1 - x0), np.float32)
    n_h, n_w = vol.shape[1:]
    patch, stride = IC.geometry(model)
    jobs = []
    for f in frs:
        c0, r0, c1, r1 = f['crop']
        a0, b0, a1, b1 = max(c0, x0), max(r0, y0), min(c1, x1), min(r1, y1)
        if a0 >= a1 or b0 >= b1:
            continue
        s0, t0 = f['source'][0] + a0 - c0, f['source'][1] + b0 - r0
        ys, xs = A.origins(t0, t0 + b1 - b0, n_h, patch, stride), A.origins(s0, s0 + a1 - a0, n_w, patch, stride)
        jobs.append(((b0, b1, a0, a1), (t0, t0 + b1 - b0, s0, s0 + a1 - a0), ys, xs))

    def read(job):
        ys, xs = job[2], job[3]
        return np.asarray(vol[:, ys[0]:ys[-1] + patch, xs[0]:xs[-1] + patch])

    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(read, jobs[0]) if jobs else None
        for k, job in enumerate(jobs):
            block = nxt.result()
            if k + 1 < len(jobs):
                nxt = ex.submit(read, jobs[k + 1])
            (b0, b1, a0, a1), (r0, r1, c0, c1), ys, xs = job
            prob, ya, xa = block_prob(A, model, vol, block, ys, xs, dev, reverse)
            out[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = prob[r0 - ya:r1 - ya, c0 - xa:c1 - xa]
    return out


# ----------------------------------------------------------------------------------------------------- selftest
def selftest():
    """On the CPU with a per-sample stub model (so batch size cannot matter): the summed-area empty-patch test equals
    the reference's .any() list (off-grid last origins, an empty band, an all-empty block), and block_prob /
    predict_crop_fast equal patch_prob / predict_crop bit for bit, at patch batches that do and do not divide the
    patch count and forward batches smaller than the 12 x batch input."""
    os.environ['RV2A_GPU'] = '-1'                     # the CPU: a selftest takes no card
    import readerv2_annotate as A
    import torch

    class Stub(torch.nn.Module):
        def forward(self, x):                         # (B, 1, Z, H, W) -> (B, 1, H, W), depth-dependent, per sample
            w = torch.linspace(-1.0, 1.0, x.shape[2], dtype=x.dtype, device=x.device)
            return (x * w[None, None, :, None, None]).mean(dim=2) * 3.0

    cpu, stub, fails = torch.device('cpu'), Stub(), []

    def check(cond, what):
        if not cond:
            fails.append(what)
            print(f'FAIL {what}', flush=True)

    rng = np.random.default_rng(11)
    vol = rng.integers(0, 256, (21, 420, 980), dtype=np.uint8)
    vol[:, 150:330, 300:520] = 0                      # an empty region: patches fully inside it are skipped
    vol[:, :, 900:] = 0
    n_h, n_w = vol.shape[1:]
    for r0, r1, c0, c1 in ((10, 400, 20, 950), (0, 140, 0, 130), (160, 320, 310, 510)):
        ys, xs = A.origins(r0, r1, n_h), A.origins(c0, c1, n_w)
        blk = vol[:, ys[0]:ys[-1] + A.PATCH, xs[0]:xs[-1] + A.PATCH]
        ref = [(y, x) for y in ys for x in xs
               if blk[:, y - ys[0]:y - ys[0] + A.PATCH, x - xs[0]:x - xs[0] + A.PATCH].any()]
        got = nonempty(torch.from_numpy(blk != 0).any(dim=0), ys, xs, ys[0], xs[0], A.PATCH)
        check(got == ref, f'nonempty == reference .any() list on [{r0}:{r1}, {c0}:{c1}] ({len(got)} vs {len(ref)})')

    frs = [dict(piece=1, crop=[0, 0, 400, 300], source=[40, 30, 440, 330]),
           dict(piece=2, crop=[380, 20, 800, 380], source=[480, 40, 900, 400])]
    rect = [0, 0, 800, 380]
    want = A.predict_crop(stub, vol, frs, rect, cpu)
    for patches, fwd, fixed in (('128', '1536', '0'), ('32', '100', '0'), ('96', '384', '0'), ('64', '100', '1')):
        os.environ['RV2A_FAST_PATCHES'], os.environ['RV2A_FAST_FWD'] = patches, fwd
        os.environ['RV2A_FAST_FIXED'] = fixed             # '1': the padded fixed-shape forward of a compiled model
        got = predict_crop_fast(A, stub, vol, frs, rect, cpu)
        check(np.array_equal(got, want), f'predict_crop_fast == predict_crop bit for bit at patches {patches}, fwd '
              f'{fwd}, fixed {fixed} (max |d| {float(np.abs(got - want).max()):.3g})')
    os.environ.pop('RV2A_FAST_FIXED', None)

    class Picky(Stub):                                # a card that runs out of memory above 64 samples per call
        def forward(self, x):
            if x.shape[0] > 64:
                raise torch.cuda.OutOfMemoryError('selftest: more than 64 samples')
            return super().forward(x)
    os.environ['RV2A_FAST_PATCHES'], os.environ['RV2A_FAST_FWD'] = '128', '384'
    got = predict_crop_fast(A, Picky(), vol, frs, rect, cpu)
    check(np.array_equal(got, want), 'out of memory: the block retries at smaller batches with the same result')
    if hasattr(A, 'turn_conditioned'):                # a checkpoint declaring turn_mask (2026-10-12): masked blocks
        import turnmask as TMK

        class Masked(Stub):
            turn_mask = TMK.declaration(dict(MODE='cap2'))
        masked = Masked()
        os.environ['RV2A_FAST_PATCHES'], os.environ['RV2A_FAST_FWD'] = '64', '500'
        want_m = A.predict_crop(masked, vol, frs, rect, cpu)
        got_m = predict_crop_fast(A, masked, vol, frs, rect, cpu)
        check(np.array_equal(got_m, want_m), 'a turn-masked model: predict_crop_fast == predict_crop bit for bit')
        print(f'turn-masked case: the mask changed {100 * float((want_m != want).mean()):.1f}% of the map', flush=True)
    else:
        print('this readerv2_annotate has no turn_conditioned: the turn-masked case is skipped', flush=True)
    ys, xs = A.origins(5, 410, n_h), A.origins(10, 960, n_w)
    blk = vol[:, ys[0]:ys[-1] + A.PATCH, xs[0]:xs[-1] + A.PATCH]
    p_ref, ya, xa = A.patch_prob(stub, vol, ys, xs, cpu)
    p_got, yb, xb = block_prob(A, stub, vol, blk, ys, xs, cpu)
    check((ya, xa) == (yb, xb) and np.array_equal(p_ref, p_got), 'block_prob == patch_prob bit for bit')
    p_ref, _, _ = A.patch_prob(stub, vol, ys, xs, cpu, reverse=True)
    p_got, _, _ = block_prob(A, stub, vol, blk, ys, xs, cpu, reverse=True)
    check(np.array_equal(p_ref, p_got), 'block_prob == patch_prob reversed')
    empty = np.zeros((21, 300, 300), np.uint8)
    ys, xs = A.origins(0, 300, 300), A.origins(0, 300, 300)
    p_got, _, _ = block_prob(A, stub, empty, empty, ys, xs, cpu)
    check(not p_got.any(), 'an all-empty block gives zeros')
    os.environ['RV2A_FAST_PATCHES'] = '48'
    try:
        knobs(A.INFER_BATCH)
        check(False, 'RV2A_FAST_PATCHES not a multiple of INFER_BATCH is refused')
    except ValueError:
        pass
    os.environ.pop('RV2A_FAST_PATCHES', None)
    os.environ.pop('RV2A_FAST_FWD', None)
    if fails:
        raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
    print('ink_fast_infer selftest: PASS (summed-area empty-patch test, bit-identical to the reference loop on the '
          'CPU at 4 batch shapes incl. the padded fixed-shape forward, a turn-masked model, reversed layers, an empty '
          'block, knob validation)', flush=True)
    return 0


if __name__ == '__main__':
    if '--selftest' in sys.argv[1:]:
        sys.exit(selftest())
    print(__doc__)
    sys.exit(2)
