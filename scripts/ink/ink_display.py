"""The ink display of record (the user, 2026-11-02: "We should use their threshold from now on. Use *exactly* their threshold and also
their display standards (black text on white.)").  It is the PHerc0306B First Letters winners' display, copied exactly from their
code (github.com/SirProdigle/pherc0306b-first-letters @ 3f60827, MIT; submission/code/make_claim_image_v2.py + claimlib_v2.py, the
pre-registered "grey rule" of their claim image, and overlay_v5.py, their ink over the CT shown faint):

  darkness   d = clip((f - median) / (p99.9 - median), 0, 1), the median and 99.9th percentile taken over the on-sheet pixels of the
             context shown (the whole displayed image); linear, NO threshold.  Affine in f, so a z-scored map gives the same image.
  ink only   pixel = PAGE (1 - d) + INK d with PAGE (243, 236, 222) and INK (22, 20, 18): black text on a plain page.  Off-sheet is
             BLACK; a data hole smaller than 300 px inside the papyrus is plain page (PAGE x 0.87), so no data gap can look like an
             ink mark (their A3).
  over CT    the CT layer stretched from its 1st to its 99.5th percentile over the on-sheet pixels, compressed to a faint pale grey
             205..245, the same ink on top: pixel = g (1 - d) + INK d; off-sheet BLACK.
Off-sheet is ours, not theirs (their blue-greys (150, 160, 175) and (182, 190, 200)): the user, 2026-11-02 evening, "make sure that
our backgrounds are black, not.. light blue??" and "black backgrounds should apply to the report and figure images as well as the
annotator".  It replaces our fixed 0.25..0.75 window (the 10-09 graded orange overlay) for every ink image.  RGB uint8 out.  Reading
orientation is the caller's business (their render rasters run bottom-up and are flipped before display).

    python ink_display.py --selftest"""
import sys

import numpy as np
from scipy import ndimage

PAGE = np.array([243, 236, 222], np.float32)
INK = np.array([22, 20, 18], np.float32)
OFF_PAGE = np.array([0, 0, 0], np.float32)            # off-sheet, ink-only view: black (the user, 11-02 evening; theirs blue-grey)
OFF_CT = np.array([0, 0, 0], np.float32)              # off-sheet, over-CT view: black (theirs (182, 190, 200))
HOLE_PX = 300                                         # their A3: smaller data holes inside the papyrus show as plain page
CT_LO, CT_HI = 205.0, 245.0                           # the faint CT's grey range


def levels(f, valid):
    """(median, p99.9) of the map over the context's on-sheet pixels: their grey rule's two levels."""
    v = np.asarray(f, np.float64)[valid]
    if v.size == 0:
        return 0.0, 1.0
    return float(np.percentile(v, 50)), float(np.percentile(v, 99.9))


def darkness(f, valid, lv=None):
    """Their grey-rule darkness d in 0..1 (0 off-sheet) and the levels used."""
    lo, hi = levels(f, valid) if lv is None else lv
    f = np.asarray(f, np.float32)
    d = np.where(valid, np.clip((np.nan_to_num(f, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1), 0).astype(np.float32)
    return d, (lo, hi)


def ink_page(d, valid, hole_px=HOLE_PX):
    """Black text on a plain page (their claim image): PAGE (1 - d) + INK d; off-sheet black, small holes plain page."""
    out = PAGE[None, None] * (1 - d[..., None]) + INK[None, None] * d[..., None]
    inv = ~valid
    lab, n = ndimage.label(inv)
    out[inv] = OFF_PAGE
    if n:
        sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        out[np.isin(lab, np.where(sz < hole_px)[0] + 1)] = PAGE * 0.87
    return np.clip(out, 0, 255).astype(np.uint8)


def ink_over_ct(d, ct, valid):
    """The same ink over the CT shown faint (their overlay_v5 view A): CT p1..p99.5 -> grey 205..245, INK on top."""
    ct = np.asarray(ct, np.float32)
    x = ct[valid]
    lo, hi = (float(np.percentile(x, 1)), float(np.percentile(x, 99.5))) if x.size else (0.0, 1.0)
    t = np.clip((ct - lo) / max(hi - lo, 1e-9), 0, 1)
    g = (CT_LO + (CT_HI - CT_LO) * t)[..., None]
    out = g * (1 - d[..., None]) + INK[None, None] * d[..., None]
    out[~valid] = OFF_CT
    return np.clip(out, 0, 255).astype(np.uint8)


def show(f, valid, ct=None):
    """One call: the map f (probability, product or z) as their display, ink only or over the faint CT; returns (rgb, levels)."""
    d, lv = darkness(f, valid)
    return (ink_page(d, valid) if ct is None else ink_over_ct(d, ct, valid)), lv


def heat(d, valid, ct=None, opacity=None):
    """Annotator hot-colour shader, using the SAME linear darkness as the page look.

    CT is an already contrast-stretched uint8 raster. Map-only uses a black
    background and full opacity; overlays use the annotator's 0.55 opacity.
    """
    d = np.asarray(d, np.float32)
    opacity = (1.0 if ct is None else .55) if opacity is None else float(opacity)
    if not 0 <= opacity <= 1:
        raise ValueError('Heat opacity must be in [0,1]')
    colour = np.clip(3*d[..., None] - np.arange(3, dtype=np.float32), 0, 1)*255
    alpha = (np.clip(1.4*d, 0, 1)*opacity)[..., None]
    background = 0 if ct is None else np.asarray(ct, np.float32)[..., None]
    result = background*(1-alpha) + colour*alpha
    result[~valid] = 0
    return np.clip(result, 0, 255).astype(np.uint8)


def selftest():
    rng = np.random.default_rng(0)
    f = rng.random((64, 96)).astype(np.float32)
    valid = np.ones(f.shape, bool)
    valid[:, :8] = False                               # a big off-sheet band
    valid[30:33, 50:53] = False                        # a 9 px hole inside the papyrus
    d, (lo, hi) = darkness(f, valid)
    assert abs(lo - np.percentile(f[valid], 50)) < 1e-6 and abs(hi - np.percentile(f[valid], 99.9)) < 1e-6
    assert d[~valid].max() == 0 and d.max() <= 1 and d.min() >= 0
    m = valid & (f <= lo)
    assert d[m].max() == 0                              # at or below the median: no ink (no threshold above it)
    k = np.argwhere(valid & (f > lo) & (f < hi))[0]
    assert abs(d[tuple(k)] - (f[tuple(k)] - lo) / (hi - lo)) < 1e-6   # linear between the levels
    z = (f - f[valid].mean()) / f[valid].std()          # affine: a z-scored map gives the same darkness
    assert np.abs(darkness(z, valid)[0] - d).max() < 1e-5
    rgb = ink_page(d, valid)
    assert tuple(rgb[0, 0]) == (0, 0, 0)                # off-sheet band: black
    assert tuple(rgb[31, 51]) == tuple(np.clip(PAGE * 0.87, 0, 255).astype(np.uint8))   # small hole: plain page
    one = np.zeros_like(d)
    one[10, 20] = 1.0
    assert tuple(ink_page(one, valid)[10, 20]) == (22, 20, 18) and tuple(ink_page(one, valid)[10, 21]) == (243, 236, 222)
    ct = (rng.random(f.shape) * 200).astype(np.float32)
    o = ink_over_ct(np.zeros_like(d), ct, valid)
    assert o[valid].min() >= 205 and o[valid].max() <= 245 and tuple(o[0, 0]) == (0, 0, 0)
    assert tuple(ink_over_ct(one, ct, valid)[10, 20]) == (22, 20, 18)
    e = np.zeros((4, 4), np.float32)
    rgb, lv = show(e, np.zeros(e.shape, bool))          # empty input: no crash, all off-sheet
    assert rgb.shape == (4, 4, 3)
    print('ink_display selftest: OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        print(__doc__)
