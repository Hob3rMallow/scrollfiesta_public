"""Ink label denoiser, stage 2a: the noise simulator (configs/ink/ink_denoise.json 'work', 'sim', 'fit').

Turns a clean ink label tile into what reader-v2 would show: a FORWARD map and a LAYER-REVERSED map (the side
test), both on the working grid (bank / sheet pixels box-averaged by work.downsample). Every spatially varying
error is Perlin fBm (the user's pick, 2026-10-01), with its parameters FITTED so that simulated maps of the real
PHerc0139 ground truth reproduce the real maps' statistics on the fit windows:

  signal   clean ink fraction g -> warp (fBm displacement) -> soft threshold with an fBm-varying level (local
           erode / dilate) -> fBm dropout (patchy misses) -> fBm gain
  texture  fBm in logit units, a SHARED part written into both channels (papyrus texture reads from both sides)
           and an independent part per channel (one-sided junk)
  ghost    another clean tile, blurred and attenuated, in either channel (leakage from a neighbouring wrap)
  rims     logit bump decaying with the distance to the mask edge, fBm-modulated
  values   p = lo + (hi - lo) * sigmoid(z) after a final blur; 0 off the mask

  fit       Nelder-Mead on log-parameters: simulated vs real statistics (class-conditional value histograms of fwd
            and rev, fwd/rev correlation, blank-tile spectra and fwd/rev coherence, text residual spectrum, the
            response across stroke edges, miss rate and false-positive blob sizes at the 10% false-alarm
            threshold, AUC of fwd and rev) on the SAME ground-truth tiles -> <exp>/sim/sim_params.json + panels
  preview   simulated vs real tiles side by side -> <exp>/sim/preview_*.png
  selftest

    python/.venv/Scripts/python.exe scripts/ink/inkdn_sim.py fit|preview|selftest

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

# parameter vector of the simulator: name -> (default, fitted?) ; lengths in working-grid px, amplitudes in logits
PARAMS = {
    'sig_gain': 3.0,      # logit gain of the clean signal
    'bias_f': -1.0,       # forward logit bias
    'bias_r': -1.0,       # reversed logit bias
    'rev_ink': 0.15,      # share of the signal that reaches the reversed channel
    'edge_sigma': 1.5,    # softness of stroke edges before the threshold (px)
    'width_amp': 0.12,    # amplitude of the fBm threshold level (erode / dilate)
    'warp_amp': 1.0,      # fBm displacement amplitude (px)
    'drop_frac': 0.25,    # share of the area whose ink is attenuated
    'drop_depth': 0.6,    # attenuation there
    'gain_amp': 0.2,      # fBm gain amplitude
    'tex_floor': 0.3,     # v3: forward texture floor std (logits) -- the narrow baseline peak
    'tex_peak': 2.0,      # v3: forward amplitude of the soft-thresholded texture peaks (sparse false-positive blobs)
    'tex_floor_r': 0.3,   # v3: reversed floor
    'tex_peak_r': 1.0,    # v3: reversed peaks
    'tex_thresh': 1.5,    # v3: peak threshold (std of the texture field)
    'tex_cell': 24.0,     # Perlin cell of the texture's first octave (px)
    'tex_pers': 0.55,     # persistence between octaves
    'tex_aniso': 1.5,     # cell_x / cell_y: false-positive blobs run along the rows (fibres; census 2026-10-01)
    'tex_split': 10.0,    # octaves finer than this (px) are shared between the channels, coarser ones independent
    'tex_shared': 0.9,    # share of the fine octaves' variance common to both channels
    'ghost_amp': 0.4,     # ghost text amplitude (logits)
    'ghost_sigma': 2.0,   # ghost blur (px)
    'rim_amp': 0.5,       # rim logit at the mask edge
    'rim_len': 6.0,       # rim decay length (px)
    'out_lo': 0.2,        # value range of the maps
    'out_hi': 0.8,
    'out_blur': 1.5,      # final smoothing (px)
}
FIXED = dict(tex_oct=4, width_cell=48.0, warp_cell=96.0, drop_cell=40.0, gain_cell=160.0, rim_cell=32.0)
POSITIVE = {'sig_gain', 'edge_sigma', 'width_amp', 'warp_amp', 'drop_depth', 'gain_amp', 'tex_amp', 'tex_amp_r',
            'tex_floor', 'tex_peak', 'tex_floor_r', 'tex_peak_r',
            'tex_cell', 'tex_aniso', 'tex_split', 'ghost_amp', 'ghost_sigma', 'rim_amp', 'rim_len', 'out_blur'}
WARM = ('sig_gain', 'bias_f', 'bias_r', 'rev_ink', 'edge_sigma', 'width_amp', 'warp_amp', 'drop_frac', 'drop_depth',
        'gain_amp', 'ghost_amp', 'ghost_sigma', 'rim_amp', 'rim_len', 'out_lo', 'out_hi', 'out_blur',
        'tex_cell', 'tex_pers', 'tex_aniso', 'tex_split', 'tex_shared')
UNIT = {'rev_ink', 'drop_frac', 'tex_pers', 'tex_shared', 'out_lo', 'out_hi'}


# --------------------------------------------------------------------------------------------------- noise
def perlin(B, H, W, cell, gen, dev, aniso=1.0):
    """2-D gradient (Perlin) noise, (B, H, W), lattice spacing `cell` px (geometric mean of the two axes; aniso =
    cell_x / cell_y, > 1 = features elongated along x, i.e. along the rows / fibres), quintic fade; roughly
    unit-free in [-0.7, 0.7]."""
    import torch
    cy = max(float(cell) / math.sqrt(aniso), 1.5)
    cx = max(float(cell) * math.sqrt(aniso), 1.5)
    gy, gx = int(math.ceil(H / cy)) + 2, int(math.ceil(W / cx)) + 2
    ang = torch.rand((B, gy, gx), generator=gen, device=dev) * (2 * math.pi)
    gvx, gvy = torch.cos(ang), torch.sin(ang)
    off = torch.rand((2,), generator=gen, device=dev)                  # random lattice phase
    ys = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / cy + off[0]
    xs = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / cx + off[1]
    y0, x0 = ys.floor().long(), xs.floor().long()
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]

    def corner(dy, dx):
        iy, ix = (y0 + dy)[:, None], (x0 + dx)[None, :]
        return gvx[:, iy, ix] * (fx - dx) + gvy[:, iy, ix] * (fy - dy)
    fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)  # noqa: E731
    u, v = fade(fx), fade(fy)
    n0 = corner(0, 0) + u * (corner(0, 1) - corner(0, 0))
    n1 = corner(1, 0) + u * (corner(1, 1) - corner(1, 0))
    return n0 + v * (n1 - n0)


def fbm(B, H, W, cell, octaves, pers, gen, dev, aniso=1.0):
    """Fractal sum of Perlin octaves (cell halves, amplitude x pers per octave), standardised per field."""
    import torch
    out = torch.zeros((B, H, W), device=dev)
    a = 1.0
    for o in range(int(octaves)):
        c = cell / (2 ** o)
        if c < 1.5:
            break
        out = out + a * perlin(B, H, W, c, gen, dev, aniso)
        a *= pers
    m = out.mean((1, 2), keepdim=True)
    s = out.std((1, 2), keepdim=True).clamp_min(1e-6)
    return (out - m) / s


def texture_pair(B, H, W, q, gen, dev):
    """The two channels' texture: octaves coarser than tex_split px are INDEPENDENT per channel (the census: forward
    and reversed blob-scale texture are incoherent), finer octaves share tex_shared of their variance (coherence
    > .9 below ~35 full-res px). Anisotropic (tex_aniso) along the rows. Each channel standardised per tile."""
    import torch
    tf = torch.zeros((B, H, W), device=dev)
    tr = torch.zeros((B, H, W), device=dev)
    sh = min(max(q['tex_shared'], 0.0), 1.0)
    a = 1.0
    for o in range(int(q['tex_oct'])):
        c = q['tex_cell'] / (2 ** o)
        if c < 1.5:
            break
        nf = perlin(B, H, W, c, gen, dev, q['tex_aniso'])
        nr = perlin(B, H, W, c, gen, dev, q['tex_aniso'])
        if c < q['tex_split']:
            ns = perlin(B, H, W, c, gen, dev, q['tex_aniso'])
            nf = math.sqrt(sh) * ns + math.sqrt(1 - sh) * nf
            nr = math.sqrt(sh) * ns + math.sqrt(1 - sh) * nr
        tf = tf + a * nf
        tr = tr + a * nr
        a *= q['tex_pers']
    z = lambda t: (t - t.mean((1, 2), keepdim=True)) / t.std((1, 2), keepdim=True).clamp_min(1e-6)  # noqa: E731
    return z(tf), z(tr)


def gauss_blur(x, sigma):
    """Separable Gaussian blur of (B, H, W) with reflect padding."""
    import torch
    import torch.nn.functional as Fn
    if sigma <= 0.05:
        return x
    r = int(math.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum())
    y = x[:, None]
    y = Fn.conv2d(Fn.pad(y, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1))
    y = Fn.conv2d(Fn.pad(y, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1))
    return y[:, 0]


def warp(x, dx, dy):
    """Sample x (B, H, W) at (col + dx, row + dy) bilinearly (border clamp)."""
    import torch
    import torch.nn.functional as Fn
    B, H, W = x.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device, dtype=torch.float32),
                            torch.arange(W, device=x.device, dtype=torch.float32), indexing='ij')
    gx = (xx[None] + dx) / max(W - 1, 1) * 2 - 1
    gy = (yy[None] + dy) / max(H - 1, 1) * 2 - 1
    grid = torch.stack([gx, gy], -1)
    return Fn.grid_sample(x[:, None], grid, mode='bilinear', padding_mode='border', align_corners=True)[:, 0]


def edge_distance(mask):
    """Distance (px) to the nearest off-mask pixel, (B, H, W) torch from a numpy/torch bool mask, via scipy."""
    import torch
    from scipy import ndimage
    m = mask.detach().cpu().numpy() if hasattr(mask, 'detach') else np.asarray(mask)
    d = np.stack([ndimage.distance_transform_edt(mi) for mi in m]).astype(np.float32)
    return torch.from_numpy(d).to(mask.device if hasattr(mask, 'device') else 'cpu')


# ----------------------------------------------------------------------------------------------- simulator
def simulate(g, mask, P, gen, dev, ghost=None, dist=None):
    """g: (B, H, W) clean ink fraction in [0, 1]; mask: (B, H, W) bool (on the sheet); P: parameter dict;
    ghost: (B, 2, H, W) other clean tiles for the forward / reversed ghosts (or None); dist: edge distance.
    Returns (fwd, rev) maps (B, H, W) in [0, 1], 0 off the mask."""
    import torch
    B, H, W = g.shape
    q = dict(FIXED, **P)
    # signal: warp -> soft threshold at an fBm-varying level -> dropout -> gain
    if q['warp_amp'] > 0.01:
        dx = q['warp_amp'] * fbm(B, H, W, q['warp_cell'], 3, 0.5, gen, dev)
        dy = q['warp_amp'] * fbm(B, H, W, q['warp_cell'], 3, 0.5, gen, dev)
        g = warp(g, dx, dy)
    s = gauss_blur(g, q['edge_sigma'])
    lvl = 0.5 + q['width_amp'] * fbm(B, H, W, q['width_cell'], 3, 0.5, gen, dev)
    sig = torch.sigmoid((s - lvl) / 0.08)
    drop = fbm(B, H, W, q['drop_cell'], 3, 0.5, gen, dev)
    thr = torch.quantile(drop.reshape(B, -1)[:, ::17], 1 - min(max(q['drop_frac'], 0.0), 1.0), dim=1).view(B, 1, 1)
    keep = 1 - q['drop_depth'] * torch.sigmoid((drop - thr) / 0.15)
    gain = 1 + q['gain_amp'] * fbm(B, H, W, q['gain_cell'], 2, 0.5, gen, dev)
    S = sig * keep * gain
    # texture: independent blob scales, shared fine scales, anisotropic along the rows
    t_f, t_r = texture_pair(B, H, W, q, gen, dev)
    if 'tex_peak' in q:
        # v3 SPARSE texture: a small Gaussian floor (the narrow baseline peak of real maps) plus soft-thresholded
        # peaks of the same field (the sparse heavy tail of false-positive blobs)
        sp = lambda t: 0.25 * torch.nn.functional.softplus((t - q['tex_thresh']) / 0.25)  # noqa: E731
        Tf = q['tex_floor'] * t_f + q['tex_peak'] * sp(t_f)
        Tr = q['tex_floor_r'] * t_r + q['tex_peak_r'] * sp(t_r)
    else:                                                     # v2 parameter files: Gaussian texture
        Tf = q['tex_amp'] * t_f
        Tr = q['tex_amp_r'] * t_r
    zf = q['sig_gain'] * S + Tf + q['bias_f']
    zr = q['sig_gain'] * q['rev_ink'] * S + Tr + q['bias_r']
    if ghost is not None and q['ghost_amp'] > 0.01:
        zf = zf + q['ghost_amp'] * gauss_blur(ghost[:, 0], q['ghost_sigma'] + q['edge_sigma'])
        zr = zr + q['ghost_amp'] * gauss_blur(ghost[:, 1], q['ghost_sigma'] + q['edge_sigma'])
    if q['rim_amp'] > 0.01:
        if dist is None:
            dist = edge_distance(mask)
        rim = q['rim_amp'] * torch.exp(-dist / max(q['rim_len'], 0.5)) * \
            (1 + 0.5 * fbm(B, H, W, q['rim_cell'], 2, 0.5, gen, dev))
        zf, zr = zf + rim, zr + rim
    lo, hi = min(q['out_lo'], q['out_hi'] - 0.05), q['out_hi']
    f = lo + (hi - lo) * torch.sigmoid(gauss_blur(zf, q['out_blur']))
    r = lo + (hi - lo) * torch.sigmoid(gauss_blur(zr, q['out_blur']))
    m = mask.float()
    return f * m, r * m


# ------------------------------------------------------------------------------------------- real tiles
def downsample(a, k, how='mean'):
    """Box mean (or max) by k of a 2-D array, cropping to a multiple of k."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    a = a[:h, :w].reshape(h // k, k, w // k, k)
    return a.max((1, 3)) if how == 'max' else a.astype(np.float32).mean((1, 3))


def work_window(c, s, need_rev=True):
    """A calibration window on the working grid: fwd, rev (prob), g (ink fraction), sup (supervised fraction),
    mask (bool: every full-res pixel of the cell on the mask)."""
    import inkdn_census as CE
    k = int(c['work']['downsample'])
    f, r, lab, mask = CE.load_window(c, s, need_rev)
    out = dict(fwd=downsample(f, k) / 255.0, g=downsample(lab == 2, k), sup=downsample(lab > 0, k),
               mask=downsample(mask, k) > 0.999)
    if need_rev:
        out['rev'] = downsample(r, k) / 255.0
    return out


def sample_tiles(win, n, size, rng, min_sup=0.7):
    """Up to n tile origins with >= min_sup supervised and fully on the mask (blank and text both)."""
    H, W = win['g'].shape
    cand = []
    for y in range(0, H - size + 1, size // 2):
        for x in range(0, W - size + 1, size // 2):
            if win['sup'][y:y + size, x:x + size].mean() >= min_sup and win['mask'][y:y + size, x:x + size].mean() > 0.97:
                cand.append((y, x))
    rng.shuffle(cand)
    return cand[:n]


# ------------------------------------------------------------------------------------------------ statistics
def stats(f, r, g, sup, mask, t10=None):
    """The fit's statistics of maps (numpy, working grid) against clean ink fraction g. Pixels: mask & sup >= .5;
    ink = g >= .5, not ink = g <= .1."""
    import inkdn_census as CE
    m = mask & (sup >= 0.5)
    ink, no = m & (g >= 0.5), m & (g <= 0.1)
    fi, fn, ri, rn = f[ink], f[no], r[ink], r[no]
    bins = np.linspace(0, 1, 41)
    hist = lambda a: np.histogram(a, bins)[0] / max(len(a), 1)  # noqa: E731
    if t10 is None:
        t10 = float(np.quantile(fn, 0.9)) if len(fn) else 0.5
    st = dict(h_fi=hist(fi), h_fn=hist(fn), h_ri=hist(ri), h_rn=hist(rn), t10=t10,
              miss=float((fi < t10).mean()) if len(fi) else np.nan,
              fp=float((fn >= t10).mean()) if len(fn) else np.nan,
              rev_fp=float((rn >= t10).mean()) if len(rn) else np.nan,
              corr_n=float(np.corrcoef(fn[::5], rn[::5])[0, 1]) if len(fn) > 100 else np.nan,
              corr_i=float(np.corrcoef(fi[::3], ri[::3])[0, 1]) if len(fi) > 100 else np.nan)
    y = np.concatenate([np.ones(len(fi), bool), np.zeros(len(fn), bool)])
    st['auc_f'] = CE.auc_float(np.concatenate([fi, fn]), y) if len(fi) > 100 else np.nan
    st['auc_r'] = CE.auc_float(np.concatenate([ri, rn]), y) if len(fi) > 100 else np.nan
    return st


def aniso_index(tiles, k_lo=4, k_hi=64):
    """log(power with |ky| > |kx| / power with |kx| > |ky|) over k_lo <= |k| <= k_hi cycles per tile of the
    standardised, Hann-windowed square tiles: > 0 = features elongated along x (the rows / fibres)."""
    n = tiles[0].shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    k = np.fft.fftfreq(n) * n
    KY, KX = np.meshgrid(k, k, indexing='ij')
    R = np.sqrt(KX ** 2 + KY ** 2)
    band = (R >= k_lo) & (R <= k_hi)
    sy = band & (np.abs(KY) > np.abs(KX))
    sx = band & (np.abs(KX) > np.abs(KY))
    py = px = 0.0
    for t in tiles:
        a = (t - t.mean()) / max(t.std(), 1e-9) * win
        P = np.abs(np.fft.fft2(a)) ** 2
        py += P[sy].sum()
        px += P[sx].sum()
    return float(np.log(py / max(px, 1e-30)))


def spectra_stats(F_tiles, R_tiles, G_tiles):
    """Blank-tile spectra of fwd and rev, their coherence and the fwd anisotropy; text-tile residual spectrum and
    anisotropy; spectra in log10 at fixed k."""
    import inkdn_census as CE
    blank = [i for i, g in enumerate(G_tiles) if g.mean() < 0.005]
    text = [i for i, g in enumerate(G_tiles) if g.mean() >= 0.03]
    out = {}
    ks = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    if blank:
        k, pf, pr, coh = CE.tile_spectra([F_tiles[i] for i in blank], [R_tiles[i] for i in blank])
        out['spec_bf'] = np.log10(np.maximum(pf[ks], 1e-12))
        out['spec_br'] = np.log10(np.maximum(pr[ks], 1e-12))
        out['coh_b'] = coh[ks]
        out['aniso_bf'] = aniso_index([F_tiles[i] for i in blank])
    if text:
        res = []
        for i in text:
            g = G_tiles[i]
            ink = g >= 0.5
            f = F_tiles[i]
            mi = f[ink].mean() if ink.any() else 0
            mn = f[~ink].mean()
            res.append(f - np.where(ink, mi, mn))
        k, pres, _, _ = CE.tile_spectra(res)
        out['spec_tr'] = np.log10(np.maximum(pres[ks], 1e-12))
        out['aniso_tr'] = aniso_index(res)
    return out


def edge_profile(f, g, sup, mask):
    """Mean fwd vs signed distance to the clean ink boundary (-6..6 working px, + outside)."""
    from scipy import ndimage
    ink = g >= 0.5
    sd = np.where(ink, -ndimage.distance_transform_edt(ink), ndimage.distance_transform_edt(~ink))
    m = mask & (sup >= 0.5)
    out = []
    for b in range(-6, 7):
        sel = m & (np.abs(sd - b) < 0.5)
        out.append(float(f[sel].mean()) if sel.sum() > 50 else np.nan)
    return np.array(out)


def blob_p50(f, g, sup, mask, t10):
    """Median area (working px) of false-positive components at t10 on clean not-ink."""
    from scipy import ndimage
    m = mask & (sup >= 0.5) & (g <= 0.1)
    lab, n = ndimage.label((f >= t10) & m)
    if n == 0:
        return 0.0
    return float(np.median(np.bincount(lab.ravel())[1:]))


def all_stats(F, R, G, S, M, t10=None):
    """Pooled statistics over a list of tiles."""
    cat = lambda L: np.concatenate([a.ravel() for a in L])  # noqa: E731
    st = stats(cat(F), cat(R), cat(G), cat(S), cat(M).astype(bool), t10)
    st.update(spectra_stats(F, R, G))
    prof = np.nanmean(np.stack([edge_profile(f, g, s, m) for f, g, s, m in zip(F, G, S, M)]), 0)
    st['edge'] = prof
    st['blob_p50'] = float(np.median([blob_p50(f, g, s, m, st['t10']) for f, g, s, m in zip(F, G, S, M)]))
    return st


def distance(a, b):
    """Weighted mismatch of two statistics dicts (sim a vs real b)."""
    d = 0.0
    for k in ('h_fi', 'h_fn', 'h_ri', 'h_rn'):                         # value distributions: 1-D Wasserstein
        d += 8.0 * np.abs(np.cumsum(a[k]) - np.cumsum(b[k])).sum() / len(a[k])   # x2 from v3 (v2 missed them)
    for k, w in (('miss', 2.0), ('rev_fp', 2.0), ('corr_n', 1.0), ('corr_i', 0.5), ('auc_f', 4.0), ('auc_r', 2.0)):
        if np.isfinite(a.get(k, np.nan)) and np.isfinite(b.get(k, np.nan)):
            d += w * (a[k] - b[k]) ** 2 * 10
    for k, w in (('spec_bf', 0.5), ('spec_br', 0.5), ('spec_tr', 0.5)):    # log10 spectra
        if k in a and k in b:
            d += w * np.mean((a[k] - b[k]) ** 2)
    if 'coh_b' in a and 'coh_b' in b:
        d += 1.0 * np.mean((a['coh_b'] - b['coh_b']) ** 2) * 10
    for k in ('aniso_bf', 'aniso_tr'):                                  # orientation of the texture / residual
        if k in a and k in b:
            d += 2.0 * (a[k] - b[k]) ** 2
    e = np.isfinite(a['edge']) & np.isfinite(b['edge'])
    if e.any():
        d += 2.0 * np.mean((a['edge'][e] - b['edge'][e]) ** 2) * 100
    if b['blob_p50'] > 0:
        d += 0.5 * (np.log((a['blob_p50'] + 1) / (b['blob_p50'] + 1))) ** 2
    return float(d)


# ------------------------------------------------------------------------------------------------------- fit
def to_vec(P, names):
    v = []
    for n in names:
        x = P[n]
        if n in POSITIVE:
            v.append(math.log(max(x, 1e-4)))
        elif n in UNIT:
            x = min(max(x, 1e-4), 1 - 1e-4)
            v.append(math.log(x / (1 - x)))
        else:
            v.append(x)
    return np.array(v)


def from_vec(v, names, base):
    P = dict(base)
    for n, x in zip(names, v):
        if n in POSITIVE:
            P[n] = math.exp(x)
        elif n in UNIT:
            P[n] = 1 / (1 + math.exp(-x))
        else:
            P[n] = float(x)
    return P


def fit_tiles(c, rng):
    """Real ground-truth tiles of the fit windows on the working grid (fwd, rev, g, sup, mask, ghost partners)."""
    fc = c['fit']
    size = int(fc['tile'])
    T = dict(F=[], R=[], G=[], S=[], M=[])
    for s in c['calibration']['fit']:
        win = work_window(c, s)
        for y, x in sample_tiles(win, int(fc['tiles_per_window']), size, rng):
            sl = (slice(y, y + size), slice(x, x + size))
            T['F'].append(win['fwd'][sl])
            T['R'].append(win['rev'][sl])
            T['G'].append(win['g'][sl])
            T['S'].append(win['sup'][sl])
            T['M'].append(win['mask'][sl])
        C.log(f'{s}: {len(T["F"])} fit tiles so far')
    return T


def sim_tiles(T, P, seed, dev, ghost_pool):
    import torch
    gen = torch.Generator(device=dev).manual_seed(seed)
    G = torch.from_numpy(np.stack(T['G'])).to(dev)
    M = torch.from_numpy(np.stack(T['M'])).to(dev)
    gh = torch.from_numpy(ghost_pool).to(dev)
    f, r = simulate(G, M, P, gen, dev, ghost=gh, dist=T.get('_dist'))
    return list(f.cpu().numpy()), list(r.cpu().numpy())


def stage_fit():
    import torch
    from scipy.optimize import minimize
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    out = C.exp_dir(c) / 'sim'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(c['fit']['seed']))
    t0 = time.time()
    T = fit_tiles(c, rng)
    n = len(T['F'])
    # ghost partners: other tiles' clean ink (a different tile, randomly flipped), fixed for the whole fit
    perm = rng.permutation(n)
    ghost = np.stack([np.stack([T['G'][perm[i]][:, ::-1], T['G'][perm[(i + 1) % n]][::-1]]) for i in range(n)])
    ghost = ghost.astype(np.float32)
    T['_dist'] = edge_distance(torch.from_numpy(np.stack(T['M'])).to(dev))
    real = all_stats(T['F'], T['R'], T['G'], T['S'], T['M'])
    C.log(f"real: AUC f {real['auc_f']:.4f} r {real['auc_r']:.4f} miss {real['miss']:.3f} corr_n "
          f"{real['corr_n']:.3f} blob_p50 {real['blob_p50']:.0f} ({n} tiles, {time.time() - t0:.0f} s)")
    names = list(c['fit']['free'])
    base = dict(PARAMS, **c['sim'].get('init', {}))
    prev = out / 'sim_params.json'
    if prev.exists():                         # warm start the signal / value parameters from the last fit
        pp = C.read_json(prev)
        base.update({k: v for k, v in pp['params'].items() if k in WARM})
        C.write_json(out / f"sim_params_prev_{time.strftime('%Y%m%dT%H%M%S')}.json", pp)
        C.log(f'warm start from {prev.name} (distance {pp.get("distance")}): ' +
              ', '.join(f'{k}={base[k]:.3g}' for k in WARM))
    hist = []

    def obj(v):
        P = from_vec(v, names, base)
        F_, R_ = sim_tiles(T, P, int(c['fit']['seed']), dev, ghost)
        st = all_stats(F_, R_, T['G'], T['S'], T['M'], t10=None)
        d = distance(st, real)
        hist.append(d)
        if len(hist) % 25 == 1:
            C.log(f'eval {len(hist)}: {d:.4f} (AUC f {st["auc_f"]:.3f} r {st["auc_r"]:.3f} miss {st["miss"]:.3f} '
                  f'corr_n {st["corr_n"]:.3f})')
        return d
    v0 = to_vec(base, names)
    method = c['fit'].get('method', 'Nelder-Mead')
    opts = dict(maxfev=int(c['fit']['max_evals']), xtol=1e-3, ftol=1e-4) if method == 'Powell' else \
        dict(maxfev=int(c['fit']['max_evals']), xatol=1e-3, fatol=1e-4, adaptive=True)
    res = minimize(obj, v0, method=method, options=opts)
    P = from_vec(res.x, names, base)
    F_, R_ = sim_tiles(T, P, int(c['fit']['seed']) + 1, dev, ghost)      # a fresh noise draw for the report
    st = all_stats(F_, R_, T['G'], T['S'], T['M'])
    rep = dict(params=P, fixed=FIXED, free=names, evals=len(hist), distance=float(res.fun),
               distance_fresh_draw=distance(st, real), seconds=round(time.time() - t0, 1),
               real={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in real.items()},
               sim={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in st.items()})
    C.write_json(out / 'sim_params.json', rep)
    C.receipt(out / 'fit_run.json', __file__, stage='fit', evals=len(hist), distance=float(res.fun),
              seconds=rep['seconds'])
    panels(out, T, F_, R_, real, st)
    C.log(f'fit: distance {res.fun:.4f} after {len(hist)} evals ({rep["seconds"]} s): ' +
          ', '.join(f'{k}={v:.3g}' for k, v in P.items()))


def panels(out, T, F_, R_, real, st):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    x = np.linspace(0, 1, 41)[:-1] + 0.0125
    for i, (k, lab) in enumerate((('h_fi', 'fwd | ink'), ('h_fn', 'fwd | not ink'), ('h_ri', 'rev | ink'),
                                  ('h_rn', 'rev | not ink'))):
        a = ax[0, 0] if i < 2 else ax[0, 1]
        a.plot(x, real[k], label=f'real {lab}')
        a.plot(x, st[k], '--', label=f'sim {lab}')
        a.legend(fontsize=8)
    ax[0, 0].set_title('value distributions, fwd')
    ax[0, 1].set_title('value distributions, rev')
    ks = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    for k, lab in (('spec_bf', 'blank fwd'), ('spec_br', 'blank rev'), ('spec_tr', 'text residual')):
        if k in real and k in st:
            ax[0, 2].semilogx(ks, real[k], 'o-', label=f'real {lab}')
            ax[0, 2].semilogx(ks, st[k], 'x--', label=f'sim {lab}')
    ax[0, 2].set_title('log10 power (cycles per tile)')
    ax[0, 2].legend(fontsize=7)
    ax[1, 0].plot(range(-6, 7), real['edge'], 'o-', label='real')
    ax[1, 0].plot(range(-6, 7), st['edge'], 'x--', label='sim')
    ax[1, 0].set_title('fwd across clean stroke edges (working px, + outside)')
    ax[1, 0].legend()
    if 'coh_b' in real and 'coh_b' in st:
        ax[1, 1].semilogx(ks, real['coh_b'], 'o-', label='real')
        ax[1, 1].semilogx(ks, st['coh_b'], 'x--', label='sim')
        ax[1, 1].set_ylim(0, 1)
        ax[1, 1].set_title('fwd/rev coherence, blank tiles')
        ax[1, 1].legend()
    keys = ['auc_f', 'auc_r', 'miss', 'fp', 'rev_fp', 'corr_n', 'corr_i']
    ax[1, 2].bar(np.arange(len(keys)) - 0.2, [real[k] for k in keys], 0.4, label='real')
    ax[1, 2].bar(np.arange(len(keys)) + 0.2, [st[k] for k in keys], 0.4, label='sim')
    ax[1, 2].set_xticks(range(len(keys)))
    ax[1, 2].set_xticklabels(keys, rotation=30)
    ax[1, 2].legend()
    ax[1, 2].set_title(f"blob p50 real {real['blob_p50']:.0f} sim {st['blob_p50']:.0f} px; aniso blank "
                       f"{real.get('aniso_bf', np.nan):.2f}/{st.get('aniso_bf', np.nan):.2f} text "
                       f"{real.get('aniso_tr', np.nan):.2f}/{st.get('aniso_tr', np.nan):.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fit_panels.png', dpi=105)
    plt.close(fig)
    # side-by-side tiles: real fwd | sim fwd | real rev | sim rev | clean
    rows = []
    order = np.argsort([g.mean() for g in T['G']])
    for i in list(order[:2]) + list(order[-3:]):
        rows.append(np.concatenate([T['F'][i], F_[i], T['R'][i], R_[i], T['G'][i]], 1))
    C.preview(out / 'fit_tiles.png', np.concatenate(rows, 0), 5000, 5000)


def stage_preview():
    import torch
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    rep = C.read_json(C.exp_dir(c) / 'sim' / 'sim_params.json')
    rng = np.random.default_rng(5)
    T = fit_tiles(dict(c, fit=dict(c['fit'], tiles_per_window=6)), rng)
    n = len(T['F'])
    ghost = np.stack([np.stack([T['G'][(i + 1) % n][:, ::-1], T['G'][(i + 2) % n][::-1]]) for i in range(n)])
    F_, R_ = sim_tiles(T, rep['params'], 99, dev, ghost.astype(np.float32))
    rows = [np.concatenate([T['F'][i], F_[i], T['R'][i], R_[i], T['G'][i]], 1) for i in range(n)]
    C.preview(C.exp_dir(c) / 'sim' / 'preview_tiles.png', np.concatenate(rows, 0), 5000, 8000)
    _ = torch


# --------------------------------------------------------------------------------------------------- selftest
def selftest():
    import torch
    import inkdn_census as CE
    dev = torch.device('cpu')
    gen = torch.Generator(device=dev).manual_seed(0)
    ok = 0
    # Perlin: zero at lattice points of its own grid (phase aside), bounded, smooth (neighbour diff small)
    p = perlin(2, 128, 128, 16.0, gen, dev)
    assert p.abs().max() < 1.0 and (p[:, :, 1:] - p[:, :, :-1]).abs().max() < 0.25
    ok += 1
    # fBm: standardised; a larger first cell puts more power at low k (steeper spectrum)
    f1 = fbm(8, 256, 256, 64.0, 4, 0.5, gen, dev).numpy()
    f2 = fbm(8, 256, 256, 8.0, 4, 0.5, gen, dev).numpy()
    assert abs(f1.std() - 1) < 0.05 and abs(f1.mean()) < 0.05
    k, p1, _, _ = CE.tile_spectra(list(f1))
    _, p2, _, _ = CE.tile_spectra(list(f2))
    assert p1[2:6].sum() > 3 * p2[2:6].sum(), (p1[2:6].sum(), p2[2:6].sum())
    ok += 1
    # simulator: shapes, value range, zero off-mask, ink separable, shared texture correlates fwd and rev
    g = torch.zeros((4, 128, 128))
    g[:, 40:60, 20:110] = 1.0
    mask = torch.ones((4, 128, 128), dtype=torch.bool)
    mask[:, :, :8] = False
    P = dict(PARAMS, tex_shared=0.95, tex_split=1000.0, ghost_amp=0.0, tex_amp_r=1.0)   # every octave shared
    f, r = simulate(g, mask, P, gen, dev)
    assert f.shape == g.shape and float(f.max()) <= P['out_hi'] + 1e-5 and float(f[:, :, :8].abs().max()) == 0
    inside = mask & (g < 0.5)
    assert float(f[g > 0.5].mean()) > float(f[inside].mean()) + 0.05
    cc = np.corrcoef(f[inside].numpy(), r[inside].numpy())[0, 1]
    P0 = dict(P, tex_split=0.0)                                          # no octave shared
    f0, r0 = simulate(g, mask, P0, gen, dev)
    cc0 = np.corrcoef(f0[inside].numpy(), r0[inside].numpy())[0, 1]
    assert cc > cc0 + 0.3, (cc, cc0)
    ok += 1
    # anisotropy: cells longer along x give features elongated along the rows (aniso index > 0), and vice versa
    qa = dict(PARAMS, tex_aniso=4.0)
    ta, _ = texture_pair(6, 128, 128, dict(FIXED, **qa), gen, dev)
    tb, _ = texture_pair(6, 128, 128, dict(FIXED, **dict(qa, tex_aniso=0.25)), gen, dev)
    assert aniso_index(list(ta.numpy())) > 0.5 and aniso_index(list(tb.numpy())) < -0.5
    ok += 1
    # deterministic under a seed
    a = simulate(g, mask, P, torch.Generator().manual_seed(3), dev)[0]
    b = simulate(g, mask, P, torch.Generator().manual_seed(3), dev)[0]
    assert torch.equal(a, b)
    ok += 1
    # parameter vector round trip
    names = list(PARAMS)
    back = from_vec(to_vec(PARAMS, names), names, PARAMS)
    assert all(abs(back[n] - PARAMS[n]) < 1e-6 for n in names)
    ok += 1
    print(f'inkdn_sim selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['fit', 'preview', 'selftest'])
    a = ap.parse_args()
    dict(fit=stage_fit, preview=stage_preview, selftest=selftest)[a.stage]()


if __name__ == '__main__':
    main()
