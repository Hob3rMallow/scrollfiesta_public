"""Saturation guard for ink maps (research, 2026-11-09): fade a map where its own output is saturated.

Measured on PHerc0211 line 25 (output/pherc0211_bleedthrough_rootcause_20261109): the large
"splodges" are zones where the reader answers "ink" over most of the area (64% of a 7 x 15 mm
window above the painted letters' median strength). They are not other pages seen in depth and no
depth cut separates them from letters; inside them the map carries no stroke structure. Writing is
sparse: around the user's painted letters the map's local mean stays low.

The guard acts on the map alone, with no threshold on any pixel:

    d = the display-of-record darkness, clip((p - median) / (p99.9 - median), 0, 1) over the sheet
    c = the local mean of d (normalised Gaussian, SIGMA_MM)
    w = 1 where c <= C0, falling smoothly (smoothstep) to 0 at c >= C1
    out = median + (p - median) * w

so a stroke in sparse writing is untouched (w = 1), a saturated zone fades to the page, and the
change is continuous in between. Darkness is affine in p, so a model with a uniform bias gets the
same guard. It removes; it never adds or moves ink.

`level` is the gentler variant (user review of line 35, where letters were read INSIDE a saturated zone):
in log-odds, subtract only the excess of a soft local minimum of the map (the zone's pedestal) over the
sheet's typical one. Sparse writing has no excess and is untouched; a saturated zone keeps whatever
stands above its own floor. Also continuous and removal-only.

    python scripts/ink/ink_saturation_guard.py --selftest
"""
from __future__ import annotations

import sys

import numpy as np
from scipy import ndimage

SIGMA_MM = 1.5          # the scale of "local": about half a letter height
C0, C1 = 0.33, 0.78     # local mean darkness where the fade starts / is complete
STEP = 8                # the local mean is computed on a 1/STEP grid (it is smooth at SIGMA_MM)
LEVEL_BETA = 2.0        # sharpness of the soft local minimum (per unit of log-odds)
LEVEL_INNER_MM = 0.4    # the soft minimum looks this far for the floor between strokes; its result is then averaged over SIGMA_MM
LEVEL_REF_Q = 0.75      # the sheet's reference floor: this quantile of the local floor over the sheet. The median lowers
#                         38% of line 25's painted pixels by more than 0.25 log-odds; 0.75 lowers 13% and still takes the
#                         splodge window from 64% to 25% above letter strength; 0.90 touches no paint and leaves 46%
P_CLIP = 1.0 / 255.0    # log-odds are taken of p clipped to [P_CLIP, 1 - P_CLIP]: a uint8 map's own resolution


def levels(p, valid):
    """(median, p99.9) of the map over the sheet: the display of record's two levels. A uint8 map (value / 255)
    is read from its histogram, exactly."""
    p = np.asarray(p)
    if p.dtype == np.uint8:
        hist = np.zeros(256, np.int64)
        for y in range(0, p.shape[0], 2048):
            hist += np.bincount(p[y:y + 2048][np.asarray(valid[y:y + 2048])], minlength=256)
        n = int(hist.sum())
        if n == 0:
            return 0.0, 1.0
        cum = np.cumsum(hist)
        return (float(np.searchsorted(cum, 0.5 * n)) / 255.0, float(np.searchsorted(cum, 0.999 * n)) / 255.0)
    v = p[valid].astype(np.float32)
    if v.size == 0:
        return 0.0, 1.0
    return float(np.percentile(v, 50)), float(np.percentile(v, 99.9))


def _unit(p):
    """A band of the map as float32 probabilities (a uint8 map is value / 255)."""
    p = np.asarray(p)
    return p.astype(np.float32) / 255.0 if p.dtype == np.uint8 else p.astype(np.float32)


def local_darkness_coarse(p, valid, voxel_um, sigma_mm=SIGMA_MM, lv=None, step=STEP):
    """(c on the 1/step grid, levels): the normalised Gaussian local mean of the display darkness."""
    lo, hi = levels(p, valid) if lv is None else lv
    h, w = valid.shape
    hh, ww = (h + step - 1) // step, (w + step - 1) // step
    num = np.zeros((hh, ww), np.float32)
    den = np.zeros((hh, ww), np.float32)
    band = step * 256
    for y in range(0, h, band):                                   # banded: a line can be 40,000 px wide
        ys = slice(y, min(h, y + band))
        v = np.asarray(valid[ys])
        d = np.where(v, np.clip((_unit(p[ys]) - lo) / max(hi - lo, 1e-9), 0, 1), 0).astype(np.float32)
        bh, bw = (d.shape[0] + step - 1) // step, ww
        pad = ((0, bh * step - d.shape[0]), (0, bw * step - w))
        num[y // step:y // step + bh] = np.pad(d, pad).reshape(bh, step, bw, step).sum((1, 3))
        den[y // step:y // step + bh] = np.pad(v.astype(np.float32), pad).reshape(bh, step, bw, step).sum((1, 3))
    sigma = sigma_mm * 1000.0 / voxel_um / step
    num = ndimage.gaussian_filter(num, sigma, mode='constant')
    den = ndimage.gaussian_filter(den, sigma, mode='constant')
    c = num / np.maximum(den, 1e-6)
    c[den < 1e-3] = 0
    return c, (lo, hi)


def upsample(c, shape, step=STEP):
    """The coarse field at full resolution, bilinear with pixel-centre alignment."""
    import cv2
    full = cv2.resize(c, (c.shape[1] * step, c.shape[0] * step), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(full[:shape[0], :shape[1]])


def sample(c, ys, xs, step=STEP):
    """The coarse field at given full-resolution pixels (bilinear, the same alignment as upsample)."""
    yy = (np.asarray(ys, np.float32) + 0.5) / step - 0.5
    xx = (np.asarray(xs, np.float32) + 0.5) / step - 0.5
    return ndimage.map_coordinates(c, [yy, xx], order=1, mode='nearest').astype(np.float32)


def local_darkness(p, valid, voxel_um, sigma_mm=SIGMA_MM, lv=None, step=STEP):
    """c: the normalised local mean of the display darkness, at full resolution."""
    c, lv = local_darkness_coarse(p, valid, voxel_um, sigma_mm, lv, step)
    return upsample(c, valid.shape, step), lv


def weight(c, c0=C0, c1=C1):
    t = np.clip((np.asarray(c, np.float32) - c0) / (c1 - c0), 0, 1)
    return (1 - t * t * (3 - 2 * t)).astype(np.float32)           # smoothstep down: C1 continuous


def guard(p, valid, voxel_um, sigma_mm=SIGMA_MM, c0=C0, c1=C1):
    """(guarded map, weight, levels). Off-sheet pixels are returned unchanged."""
    c, (lo, hi) = local_darkness(p, valid, voxel_um, sigma_mm)
    w = weight(c, c0, c1)
    p = _unit(p)
    out = np.where(valid & (p > lo), lo + (p - lo) * w, p).astype(np.float32)     # below the median: nothing to fade
    return out, w, (lo, hi)


def _logit(p):
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def floor_coarse(p, valid, voxel_um, sigma_mm=SIGMA_MM, beta=LEVEL_BETA, step=STEP, inner_mm=LEVEL_INNER_MM):
    """The map's local floor in log-odds on the 1/step grid, in two scales: a soft minimum over inner_mm finds the level
    between strokes, -log(G_inner * exp(-beta L)) / beta, and its mean over sigma_mm makes it a zone's property. (One
    soft minimum over sigma_mm alone sees the page outside a zone through the Gaussian's tails and never levels it.)"""
    h, w = valid.shape
    hh, ww = (h + step - 1) // step, (w + step - 1) // step
    num = np.zeros((hh, ww), np.float64)
    den = np.zeros((hh, ww), np.float32)
    band = step * 256
    for y in range(0, h, band):
        ys = slice(y, min(h, y + band))
        v = np.asarray(valid[ys])
        e = np.where(v, np.exp(-beta * _logit(_unit(p[ys]))), 0).astype(np.float32)
        bh = (e.shape[0] + step - 1) // step
        pad = ((0, bh * step - e.shape[0]), (0, ww * step - w))
        num[y // step:y // step + bh] = np.pad(e, pad).reshape(bh, step, ww, step).sum((1, 3))
        den[y // step:y // step + bh] = np.pad(v.astype(np.float32), pad).reshape(bh, step, ww, step).sum((1, 3))
    inner = inner_mm * 1000.0 / voxel_um / step
    n1 = ndimage.gaussian_filter(num, inner, mode='constant')
    d1 = ndimage.gaussian_filter(den, inner, mode='constant')
    near = (-np.log(np.maximum(n1, 1e-30) / np.maximum(d1, 1e-6)) / beta).astype(np.float32)
    on = (den > 0).astype(np.float32)
    outer = sigma_mm * 1000.0 / voxel_um / step
    floor = ndimage.gaussian_filter(near * on, outer, mode='constant') / np.maximum(ndimage.gaussian_filter(on, outer, mode='constant'), 1e-6)
    return floor.astype(np.float32), den


def reference_floor(floor, den, ref_q=LEVEL_REF_Q):
    on = den > 0.5
    return float(np.quantile(floor[on], ref_q)) if on.any() else 0.0


def level(p, valid, voxel_um, sigma_mm=SIGMA_MM, beta=LEVEL_BETA, b0=None, ref_q=LEVEL_REF_Q):
    """(levelled map, the excess removed in log-odds at full resolution, b0). b0: the sheet's reference floor (the
    ref_q quantile of the local floor over the sheet) unless given; pass a line's own b0 when levelling a crop of it."""
    floor, den = floor_coarse(p, valid, voxel_um, sigma_mm, beta)
    if b0 is None:
        b0 = reference_floor(floor, den, ref_q)
    excess = upsample(np.maximum(floor - b0, 0).astype(np.float32), valid.shape)
    q = _unit(p)
    out = np.where(valid, 1.0 / (1.0 + np.exp(-(_logit(q) - excess))), q).astype(np.float32)
    return out, excess, b0


STRONG = (0.25, 0.60)   # the stronger fade ramp of `combined` (line 25: splodge 64% -> 1.6%; paint -5.5%, none by half)


def combined(p, valid, voxel_um, c0=C0, c1=C1, b0=None, ref_q=LEVEL_REF_Q):
    """Level, then fade what is STILL saturated: (map, fade weight, levels, b0).

    The fade measures darkness at the ORIGINAL map's levels, on the levelled map. Letters read inside a saturated
    zone survive the levelling and bring its local mean down, so the fade passes them; a zone with nothing above its
    floor stays saturated after levelling and fades. Line 25: 64% -> 11% of the splodge window above letter strength
    with the default ramp and no painted pixel faded by a tenth; -> 1.6% with STRONG."""
    lv = levels(p, valid)
    lev, _, b0 = level(p, valid, voxel_um, b0=b0, ref_q=ref_q)
    c, _ = local_darkness(lev, valid, voxel_um, lv=lv)
    w = weight(c, c0, c1)
    out = np.where(valid & (lev > lv[0]), lv[0] + (lev - lv[0]) * w, lev).astype(np.float32)
    return out, w, lv, b0


def selftest():
    rng = np.random.default_rng(3)
    h, w = 900, 2100
    valid = np.ones((h, w), bool)
    valid[:, :40] = False
    p = np.full((h, w), 0.2, np.float32) + rng.normal(0, 0.01, (h, w)).astype(np.float32)
    # sparse writing: strokes 40 px wide every 300 px (13% cover)
    for x in range(100, 700, 300):
        p[100:800, x:x + 40] = 0.9
    # a saturated zone, 7.5 x 8.4 mm at 9.362 um (the measured splodges are larger)
    p[50:850, 1100:2000] = 0.9
    out, wt, lv = guard(p, valid, 9.362)
    stroke = np.zeros((h, w), bool)
    stroke[300:600, 100:140] = True
    blob = np.zeros((h, w), bool)
    blob[350:550, 1400:1700] = True
    assert wt[stroke].min() > 0.999, wt[stroke].min()             # sparse strokes are untouched
    assert np.abs(out[stroke] - p[stroke]).max() < 1e-3
    assert wt[blob].max() < 0.02, wt[blob].max()                  # the saturated zone fades to the page
    assert np.abs(out[blob] - lv[0]).max() < 0.02
    assert np.array_equal(out[~valid], p[~valid])
    assert (out <= p + 1e-6).all(), 'the guard may only remove'
    # continuity: no step larger than the map's own steps anywhere
    assert np.abs(np.diff(wt, axis=1)).max() < 0.02 and np.abs(np.diff(wt, axis=0)).max() < 0.02
    # a uniform bias in logit space leaves the weight nearly unchanged (darkness is rank-like in the levels)
    q = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + 0.5)))
    _, wq, _ = guard(q, valid, 9.362)
    assert np.abs(wq[stroke] - wt[stroke]).max() < 0.01 and wq[blob].max() < 0.05
    assert weight(np.array([0.0, C0, (C0 + C1) / 2, C1, 1.0])).round(3).tolist() == [1.0, 1.0, 0.5, 0.0, 0.0]
    # levelling: sparse strokes untouched; a saturated zone loses its pedestal and keeps the strokes inside it
    p2 = p.copy()
    p2[380:520, 1500:1540] = 0.97                               # a stroke read inside the saturated zone
    lev, excess, b0 = level(p2, valid, 9.362, ref_q=0.5)        # the test zone is 38% of its sheet: the median is its page level
    inner = np.zeros((h, w), bool)
    inner[380:520, 1500:1540] = True
    around = blob & ~ndimage.binary_dilation(inner, iterations=30)
    assert np.abs(lev[stroke] - p2[stroke]).max() < 0.02, np.abs(lev[stroke] - p2[stroke]).max()
    assert lev[around].mean() < 0.5 and lev[inner].mean() > lev[around].mean() + 0.2, (lev[around].mean(), lev[inner].mean())
    assert (lev <= p2 + 1e-6).all() and np.array_equal(lev[~valid], p2[~valid])
    assert np.abs(np.diff(excess, axis=1)).max() < 0.1 and excess[stroke].max() < 0.1
    same, _, _ = level(p2[:, :900], valid[:, :900], 9.362, b0=b0)            # a crop with the line's b0: no zone, no change
    assert np.abs(same[300:600, 100:140] - p2[300:600, 100:140]).max() < 0.02
    # combined: the zone with a stroke inside keeps the stroke; removal only; sparse writing untouched
    com, wc, _, _ = combined(p2, valid, 9.362, ref_q=0.5)
    assert np.abs(com[stroke] - p2[stroke]).max() < 0.02 and (com <= p2 + 1e-6).all()
    assert com[inner].mean() > com[around].mean() + 0.15 and com[around].mean() <= lev[around].mean() + 1e-6
    print('ink_saturation_guard: sparse strokes kept, saturated zone faded, off-sheet unchanged, removal only, '
          'continuous, bias-stable; levelling keeps strokes inside a zone PASS', flush=True)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        print(__doc__)
