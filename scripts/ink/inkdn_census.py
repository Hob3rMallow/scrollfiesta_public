"""Ink label denoiser, stage 1: reader-v2's REAL errors on PHerc0139 (configs/ink/ink_denoise.json; plan 2026-10-01).

  maps      reader-v2 best quality, forward and with the layer order reversed, on the calibration windows
            (configs/ink/sf21_control.json: apron renders of our 21^3 sheet). Exactly readerv2_annotate.predict
            (windows 0/2/4 x 4-way flip TTA, 128 px patches at stride 64, Hann blend) on the window's own global
            patch grid, computed in column bands from every patch that touches a band, so the banding never changes
            a pixel; finished bands are kept across restarts. Units (window, direction) are claimed with a lock
            file, so a second process on another card takes the units nobody holds.
            -> <exp>/real/<window>_{fwd,rev}.tif (uint8 round(255 p), 0 off the window's mask) + _preview.png
  census    the measured noise of those maps against the team's ground truth on the FIT windows only (the
            validation window is never read here) -> <exp>/census/noise_census.json + panels/*.png:
            separability (AUC of fwd, rev, fwd - rev), calibration tables P(ink | fwd[, rev]), class-conditional
            value histograms, two-sidedness (corr and spectral coherence of fwd and rev), spatial spectra of the
            false-positive texture (blank tiles) and of the residual on text tiles (Perlin octaves / slope),
            false-positive blobs and misses at the 10% false-alarm threshold (sizes, elongation, orientation),
            the response across GT stroke edges, and false alarms / misses against the distance to the mask edge.
  selftest  banded maps == readerv2_annotate.predict (stub model, CPU); spectrum, coherence and AUC estimators on
            synthetic fields; unit locks.

    python/.venv/Scripts/python.exe scripts/ink/inkdn_census.py maps|census|selftest

Analysis/ML side: Python (user 2026-09-29). Nothing here feeds a deliverable.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402

DIRS = ('fwd', 'rev')


# ------------------------------------------------------------------------------------------------------- units
def real_dir(c):
    d = C.exp_dir(c) / 'real'
    d.mkdir(parents=True, exist_ok=True)
    return d


def unit_paths(c, s, d):
    b = str(real_dir(c) / f'{s}_{d}')
    return dict(tif=Path(b + '.tif'), npy=Path(b + '.u8.npy'), bands=Path(b + '.bands.json'),
                lock=Path(b + '.lock'), png=Path(b + '_preview.png'), run=Path(b + '.run.json'))


def pid_alive(pid):
    """Windows: is the process still running (OpenProcess + GetExitCodeProcess == STILL_ACTIVE)? Never os.kill
    (on Windows it TERMINATES the target)."""
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))            # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == 259


def take_lock(p):
    """Claim a unit: create its lock file exclusively; a lock whose owner process is gone is taken over."""
    for _ in range(2):
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                owner = int(Path(p).read_text().strip() or 0)
            except (OSError, ValueError):
                owner = 0
            if owner and pid_alive(owner):
                return False
            try:
                os.remove(p)
            except OSError:
                return False
    return False


# -------------------------------------------------------------------------------------------------------- maps
def band_prob(model, vol, X0, X1, ys, xs, dev, reverse, R, F):
    """readerv2_annotate.predict's probability on output columns [X0, X1) of the whole (21, H, W) volume, from
    every patch of the GLOBAL grid (ys, xs) that touches those columns. Returns (prob[H, X1 - X0], patches)."""
    import torch
    P = R.PATCH
    sel = [x for x in xs if x < X1 and x + P > X0]
    H = vol.shape[1]
    if not sel:
        return np.zeros((H, X1 - X0), np.float32), 0
    xa, xb = sel[0], sel[-1] + P
    block = np.asarray(vol[:, :, xa:xb])
    if reverse:
        block = np.ascontiguousarray(block[::-1])
    acc = np.zeros((H, xb - xa), np.float32)
    wsum = np.zeros_like(acc)
    wt = F.hann2d(P)
    pos = [(y, x) for y in ys for x in sel if block[:, y:y + P, x - xa:x - xa + P].any()]
    for i in range(0, len(pos), R.INFER_BATCH):
        chunk = pos[i:i + R.INFER_BATCH]
        x0 = torch.from_numpy(np.stack([block[:, y:y + P, x - xa:x - xa + P] for y, x in chunk])).to(dev).float()
        p = 0
        for z0 in R.WINDOWS:
            xt = F.robust_norm(x0[:, z0:z0 + R.Z_DEPTH].contiguous())[:, None]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                for fl in R.TTA:
                    xi = torch.flip(xt, fl) if fl else xt
                    pi = torch.sigmoid(F.logits_full(model, xi).float())[:, 0]
                    p = p + (torch.flip(pi, fl) if fl else pi)
        p = (p / (len(R.WINDOWS) * len(R.TTA))).cpu().numpy()
        for (y, x), pp in zip(chunk, p):
            acc[y:y + P, x - xa:x - xa + P] += pp * wt
            wsum[y:y + P, x - xa:x - xa + P] += wt
    prob = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), 0).astype(np.float32)
    return prob[:, X0 - xa:X1 - xa], len(pos)


def run_unit(c, s, d, model, dev, R, F):
    import zarr
    up = unit_paths(c, s, d)
    spec = C.sheet_spec(s, c)
    vol = zarr.open(str(spec['layers'] / '0'), mode='r')
    D, H, W = vol.shape
    if D != 21:
        raise SystemExit(f'{s}: {D} layers, the reader-v2 contract is 21')
    mask = C.read_tif(spec['mask']) > 0
    if mask.shape != (H, W):
        raise SystemExit(f'{s}: mask {mask.shape} != volume {(H, W)}')
    ys, xs = R.origins(0, H, H), R.origins(0, W, W)
    bc = int(c['maps']['band_cols'])
    bands = [(x0, min(W, x0 + bc)) for x0 in range(0, W, bc)]
    out = np.lib.format.open_memmap(up['npy'], mode='r+' if up['npy'].exists() else 'w+', dtype=np.uint8,
                                    shape=(H, W))
    st = C.read_json(up['bands']) if up['bands'].exists() else dict(done=[], patches=0, seconds=0.0)
    done = set(st['done'])
    t_unit = time.time()
    for i, (X0, X1) in enumerate(bands):
        if i in done:
            continue
        t = time.time()
        m = mask[:, X0:X1]
        if m.any():
            prob, n = band_prob(model, vol, X0, X1, ys, xs, dev, d == 'rev', R, F)
            a = C.prob_to_u8(prob)
            a[~m] = 0
        else:
            a, n = np.zeros((H, X1 - X0), np.uint8), 0
        out[:, X0:X1] = a
        out.flush()
        done.add(i)
        st['done'] = sorted(done)
        st['patches'] += n
        st['seconds'] += time.time() - t
        C.write_json(up['bands'], st)
        C.log(f'{s} {d}: band {i + 1}/{len(bands)} cols {X0}-{X1}: {n} patches in {time.time() - t:.0f} s')
    C.write_u8(up['tif'], np.asarray(out))
    C.preview(up['png'], np.asarray(out))
    inside = np.asarray(out)[mask]
    C.receipt(up['run'], __file__, stage='maps', window=s, direction=d, shape_hw=[H, W], bands=len(bands),
              band_cols=bc, patches=st['patches'], gpu_seconds=round(st['seconds'], 1),
              wall_this_process=round(time.time() - t_unit, 1), mask_px=int(mask.sum()),
              mean_u8_in_mask=float(inside.mean()), share_ge_128=float((inside >= 128).mean()),
              checkpoint=c['maps']['checkpoint'], checkpoint_sha256=C.sha256_file(C.rel(c['maps']['checkpoint'])))
    del out
    up['npy'].unlink()
    C.log(f'{s} {d}: done -> {up["tif"].name} (share p>=.5 {(inside >= 128).mean():.4f})')


def stage_maps():
    c = C.cfg()
    C.pin_gpu(c)
    import readerv2_annotate as R       # after pin_gpu: R honours RV2A_GPU
    F = R.F
    dev = C.device(c)
    units = [(s, d) for s in c['calibration']['fit'] + c['calibration']['validation'] for d in DIRS]
    model = None
    for s, d in units:
        up = unit_paths(c, s, d)
        if up['tif'].exists():
            C.log(f'{s} {d}: exists')
            continue
        if not take_lock(up['lock']):
            C.log(f'{s} {d}: held by another process')
            continue
        try:
            if model is None:
                model, _, info = F.load_model(C.rel(c['maps']['checkpoint']), dev)
                model.eval()
                C.log(f'reader-v2 loaded on {dev} ({info})')
            run_unit(c, s, d, model, dev, R, F)
        finally:
            try:
                os.remove(up['lock'])
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------- estimators
def auc_u8(score, y):
    """Exact Mann-Whitney AUC (ties = 1/2) of a uint8 score by histogram."""
    y = np.asarray(y, bool)
    s = np.asarray(score, np.uint8)
    n1 = np.bincount(s[y], minlength=256).astype(np.float64)
    n0 = np.bincount(s[~y], minlength=256).astype(np.float64)
    N1, N0 = n1.sum(), n0.sum()
    if N1 < 1 or N0 < 1:
        return float('nan')
    below0 = np.concatenate([[0.0], np.cumsum(n0)[:-1]])
    return float((n1 * (below0 + 0.5 * n0)).sum() / (N1 * N0))


def auc_float(score, y, bins=1024):
    """AUC of a float score through a uint16 quantisation over its own range (ties = 1/2)."""
    y = np.asarray(y, bool)
    a = np.asarray(score, np.float64)
    lo, hi = float(a.min()), float(a.max())
    q = np.zeros(a.shape, np.int64) if hi <= lo else np.clip(((a - lo) / (hi - lo) * (bins - 1)).round(), 0,
                                                                  bins - 1).astype(np.int64)
    n1 = np.bincount(q[y], minlength=bins).astype(np.float64)
    n0 = np.bincount(q[~y], minlength=bins).astype(np.float64)
    N1, N0 = n1.sum(), n0.sum()
    if N1 < 1 or N0 < 1:
        return float('nan')
    below0 = np.concatenate([[0.0], np.cumsum(n0)[:-1]])
    return float((n1 * (below0 + 0.5 * n0)).sum() / (N1 * N0))


def radial_bins(n):
    k = np.fft.fftfreq(n) * n
    kk = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    return np.rint(kk).astype(np.int64)


def tile_spectra(tiles_a, tiles_b=None):
    """Radially averaged power spectra of square tiles (each standardised, Hann-windowed) and, with a second set,
    their cross-spectral coherence per radius. Returns (k, P_a, P_b, coherence) with k in cycles per tile."""
    n = tiles_a[0].shape[0]
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float64)
    rb = radial_bins(n)
    nb = n // 2
    Paa = np.zeros(n * n)
    Pbb = np.zeros(n * n)
    Pab = np.zeros(n * n, np.complex128)
    for i, ta in enumerate(tiles_a):
        a = (ta - ta.mean()) / max(ta.std(), 1e-9) * win
        Fa = np.fft.fft2(a).ravel()
        Paa += np.abs(Fa) ** 2
        if tiles_b is not None:
            tb = tiles_b[i]
            b = (tb - tb.mean()) / max(tb.std(), 1e-9) * win
            Fb = np.fft.fft2(b).ravel()
            Pbb += np.abs(Fb) ** 2
            Pab += Fa * np.conj(Fb)
    r = rb.ravel()
    keep = r <= nb
    cnt = np.bincount(r[keep], minlength=nb + 1).astype(np.float64)
    pa = np.bincount(r[keep], weights=Paa[keep], minlength=nb + 1) / np.maximum(cnt, 1) / len(tiles_a)
    if tiles_b is None:
        return np.arange(nb + 1), pa, None, None
    pb = np.bincount(r[keep], weights=Pbb[keep], minlength=nb + 1) / np.maximum(cnt, 1) / len(tiles_a)
    cr = np.bincount(r[keep], weights=Pab.real[keep], minlength=nb + 1)
    ci = np.bincount(r[keep], weights=Pab.imag[keep], minlength=nb + 1)
    sa = np.bincount(r[keep], weights=Paa[keep], minlength=nb + 1)
    sb = np.bincount(r[keep], weights=Pbb[keep], minlength=nb + 1)
    coh = (cr ** 2 + ci ** 2) / np.maximum(sa * sb, 1e-30)
    return np.arange(nb + 1), pa, pb, coh


def spectral_slope(k, p, k_lo, k_hi):
    """beta of P(k) ~ k^-beta fitted in log-log over k_lo <= k <= k_hi."""
    m = (k >= k_lo) & (k <= k_hi) & (p > 0)
    if m.sum() < 3:
        return float('nan')
    return float(-np.polyfit(np.log(k[m]), np.log(p[m]), 1)[0])


def blob_stats(binary, weights_area=True):
    """Connected components (8-conn) of a boolean image: areas, elongation sqrt(l1/l2) and the major axis angle
    (rad, [0, pi)) from second moments."""
    from scipy import ndimage
    lab, n = ndimage.label(binary, structure=np.ones((3, 3), bool))
    if n == 0:
        return dict(n=0)
    yy, xx = np.nonzero(lab)
    L = lab[yy, xx]
    area = np.bincount(L, minlength=n + 1)[1:].astype(np.float64)
    sx = np.bincount(L, weights=xx, minlength=n + 1)[1:]
    sy = np.bincount(L, weights=yy, minlength=n + 1)[1:]
    sxx = np.bincount(L, weights=xx.astype(np.float64) ** 2, minlength=n + 1)[1:]
    syy = np.bincount(L, weights=yy.astype(np.float64) ** 2, minlength=n + 1)[1:]
    sxy = np.bincount(L, weights=xx.astype(np.float64) * yy, minlength=n + 1)[1:]
    mx, my = sx / area, sy / area
    cxx = sxx / area - mx ** 2 + 1 / 12
    cyy = syy / area - my ** 2 + 1 / 12
    cxy = sxy / area - mx * my
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-6)
    elong = np.sqrt(l1 / l2)
    ang = (0.5 * np.arctan2(2 * cxy, cxx - cyy)) % np.pi
    q = lambda a, w=None: {f'p{int(p)}': float(np.percentile(a, p)) for p in (10, 50, 90, 99)}  # noqa: E731
    big = area >= 4
    hist, _ = np.histogram(ang[big], bins=12, range=(0, np.pi), weights=area[big])
    return dict(n=int(n), area=q(area), area_mean=float(area.mean()), elongation=q(elong[big]) if big.any() else {},
                orientation_hist_area=(hist / max(hist.sum(), 1)).round(4).tolist(),
                area_weighted_mean_area=float((area ** 2).sum() / area.sum()))


# ------------------------------------------------------------------------------------------------------ census
def load_window(c, s, need_rev=True):
    spec = C.sheet_spec(s, c)
    lab_dir = C.rel(c['calibration']['labels_dir'])
    f = C.read_tif(unit_paths(c, s, 'fwd')['tif'])
    r = C.read_tif(unit_paths(c, s, 'rev')['tif']) if need_rev else None
    lab = C.read_tif(lab_dir / f'{s}_team_labels.tif')
    mask = C.read_tif(spec['mask']) > 0
    return f, r, lab, mask


def census_window(c, s, t10, out_panels):
    """Per-window measurements that need the whole image (blobs, distances, tiles)."""
    from scipy import ndimage
    f, r, lab, mask = load_window(c, s)
    sup = mask & (lab > 0)
    ink = sup & (lab == 2)
    notink = sup & (lab == 1)
    res = dict(window=s, mask_px=int(mask.sum()), supervised_px=int(sup.sum()), ink_px=int(ink.sum()))
    # false-positive blobs and misses at the fit split's 10% false-alarm threshold
    res['fp_blobs'] = blob_stats((f >= t10) & notink)
    res['miss_blobs'] = blob_stats((f < t10) & ink)
    res['rev_fp_blobs'] = blob_stats((r >= t10) & notink)
    # response across GT stroke edges: signed distance to the ink boundary (+ outside), supervised px only
    d_in = ndimage.distance_transform_edt(lab == 2)
    d_out = ndimage.distance_transform_edt(lab != 2)
    sd = np.where(lab == 2, -d_in, d_out)
    prof = {}
    for b in range(-12, 13):
        m = sup & (np.abs(sd - b) < 0.5)
        if m.sum() > 100:
            prof[b] = dict(n=int(m.sum()), fwd=float(f[m].mean()) / 255, rev=float(r[m].mean()) / 255)
    res['stroke_edge_profile'] = prof
    del d_in, d_out, sd
    # false alarms and misses against the distance to the mask edge
    dm = ndimage.distance_transform_edt(mask)
    edges = [0, 4, 8, 16, 32, 64, 128, 1e9]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (dm > lo) & (dm <= hi)
        ni, ii = notink & band, ink & band
        rows.append(dict(lo=lo, hi=hi if hi < 1e9 else None, notink_px=int(ni.sum()), ink_px=int(ii.sum()),
                         fp_rate=float((f[ni] >= t10).mean()) if ni.any() else None,
                         miss_rate=float((f[ii] < t10).mean()) if ii.any() else None,
                         mean_fwd_notink=float(f[ni].mean()) / 255 if ni.any() else None,
                         auc=auc_u8(f[band & sup], lab[band & sup] == 2) if (ii.sum() > 100 and ni.sum() > 100)
                         else None))
    res['mask_edge'] = rows
    del dm
    # tiles: blank (texture-only false positives) and text (residual structure)
    n = 512
    blank_f, blank_r, text_res, text_f, text_g = [], [], [], [], []
    H, W = f.shape
    mu_i = float(f[ink].mean()) if ink.any() else 0.0
    mu_n = float(f[notink].mean())
    for y in range(0, H - n + 1, n):
        for x in range(0, W - n + 1, n):
            sp = sup[y:y + n, x:x + n]
            if sp.mean() < 0.9:
                continue
            ik = ink[y:y + n, x:x + n].mean()
            ft = f[y:y + n, x:x + n].astype(np.float64)
            if ik < 0.005:
                blank_f.append(ft)
                blank_r.append(r[y:y + n, x:x + n].astype(np.float64))
            elif ik >= 0.05:
                g = (lab[y:y + n, x:x + n] == 2)
                text_res.append(ft - np.where(g, mu_i, mu_n))
                text_f.append(ft)
                text_g.append(g.astype(np.float64))
    res['tiles'] = dict(size=n, blank=len(blank_f), text=len(text_res))
    spec = {}
    if blank_f:
        k, pf, pr, coh = tile_spectra(blank_f, blank_r)
        spec['blank'] = dict(k=k.tolist(), fwd=pf.tolist(), rev=pr.tolist(), coherence=coh.tolist(),
                             std_fwd=float(np.mean([t.std() for t in blank_f])) / 255,
                             std_rev=float(np.mean([t.std() for t in blank_r])) / 255,
                             mean_fwd=float(np.mean([t.mean() for t in blank_f])) / 255,
                             mean_rev=float(np.mean([t.mean() for t in blank_r])) / 255)
    if text_res:
        k, pres, pg, coh = tile_spectra(text_res, text_g)
        spec['text'] = dict(k=k.tolist(), residual=pres.tolist(), gt=pg.tolist(), coherence_res_gt=coh.tolist())
    res['_spectra'] = spec
    # a few example tiles for the panels
    if out_panels is not None:
        ex = []
        if blank_f:
            ex.append(('blank', blank_f[len(blank_f) // 2], blank_r[len(blank_r) // 2], None))
        if text_f:
            j = len(text_f) // 2
            ex.append(('text', text_f[j], None, text_g[j]))
        res['_examples'] = ex
    return res


def stage_census():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = C.cfg()
    fit = c['calibration']['fit']
    out = C.exp_dir(c) / 'census'
    pan = out / 'panels'
    pan.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # pooled pixel statistics over the fit windows
    F_, R_, Y_ = [], [], []
    for s in fit:
        f, r, lab, mask = load_window(c, s)
        sup = mask & (lab > 0)
        F_.append(f[sup])
        R_.append(r[sup])
        Y_.append(lab[sup] == 2)
        C.log(f'{s}: {int(sup.sum()):,} supervised px, {int(Y_[-1].sum()):,} ink')
    f, r, y = np.concatenate(F_), np.concatenate(R_), np.concatenate(Y_)
    del F_, R_, Y_
    t10 = int(np.percentile(f[~y], 90))           # 10% false alarms on not-ink, as the sf21 control scores
    cen = dict(fit_windows=fit, supervised_px=int(len(y)), ink_px=int(y.sum()), ink_fraction=float(y.mean()),
               threshold_u8_fpr10=t10, recall_fpr10=float((f[y] >= t10).mean()))
    sep = dict(auc_fwd=auc_u8(f, y), auc_rev=auc_u8(r, y),
               auc_fwd_minus_rev=auc_float(f.astype(np.float32) - r.astype(np.float32), y))
    # a two-feature logistic fit (fwd, rev, fwd*rev) on even px, scored on odd px: does rev add information?
    from sklearn.linear_model import LogisticRegression
    X = np.stack([f / 255.0, r / 255.0, (f / 255.0) * (r / 255.0)], 1).astype(np.float32)
    ev = np.arange(len(y)) % 2 == 0
    sub = np.nonzero(ev)[0][:: max(1, ev.sum() // 2_000_000)]
    lr = LogisticRegression(max_iter=500).fit(X[sub], y[sub])
    sep['auc_logistic_fwd_rev_heldout_px'] = auc_float(lr.decision_function(X[~ev]), y[~ev])
    sep['logistic_coef_fwd_rev_prod'] = lr.coef_[0].round(4).tolist()
    cen['separability'] = sep
    # calibration and value distributions
    hf1 = np.bincount(f[y], minlength=256)
    hf0 = np.bincount(f[~y], minlength=256)
    hr1 = np.bincount(r[y], minlength=256)
    hr0 = np.bincount(r[~y], minlength=256)
    cen['hist'] = dict(fwd_ink=hf1.tolist(), fwd_notink=hf0.tolist(), rev_ink=hr1.tolist(), rev_notink=hr0.tolist())
    fb, rb = f // 16, r // 16
    tab_n = np.bincount(fb.astype(np.int64) * 16 + rb, minlength=256).reshape(16, 16)
    tab_i = np.bincount((fb.astype(np.int64) * 16 + rb)[y], minlength=256).reshape(16, 16)
    cen['p_ink_given_fwd_rev16'] = dict(n=tab_n.tolist(), ink=tab_i.tolist())
    # two-sidedness
    ff, rr = f.astype(np.float32), r.astype(np.float32)
    cen['two_sided'] = dict(corr_notink=float(np.corrcoef(ff[~y][::7], rr[~y][::7])[0, 1]),
                            corr_ink=float(np.corrcoef(ff[y][::3], rr[y][::3])[0, 1]),
                            mean_fwd_ink=float(ff[y].mean()) / 255, mean_fwd_notink=float(ff[~y].mean()) / 255,
                            mean_rev_ink=float(rr[y].mean()) / 255, mean_rev_notink=float(rr[~y].mean()) / 255,
                            rev_ge_t10_on_ink=float((r[y] >= t10).mean()),
                            rev_ge_t10_on_notink=float((r[~y] >= t10).mean()),
                            both_ge_t10_share_of_fwd_fp=float(((f >= t10) & (r >= t10) & ~y).sum()
                                                              / max(((f >= t10) & ~y).sum(), 1)))
    del ff, rr, X
    # per-window image statistics
    wins = [census_window(c, s, t10, pan) for s in fit]
    cen['windows'] = [{k: v for k, v in w.items() if not k.startswith('_')} for w in wins]
    # pooled spectra (tile-count weighted)
    def pool(key, field):
        rows = [(w['_spectra'][key][field], w['tiles']['blank' if key == 'blank' else 'text'])
                for w in wins if key in w['_spectra']]
        if not rows:
            return None
        tot = sum(n for _, n in rows)
        return (np.sum([np.asarray(v) * n for v, n in rows], 0) / tot).tolist()
    k = np.asarray(wins[0]['_spectra'].get('blank', wins[0]['_spectra'].get('text'))['k'])
    spec = dict(k_cycles_per_512px=k.tolist())
    for key, fields in (('blank', ('fwd', 'rev', 'coherence')), ('text', ('residual', 'gt', 'coherence_res_gt'))):
        for fl in fields:
            v = pool(key, fl)
            if v is not None:
                spec[f'{key}_{fl}'] = v
    for key in ('blank_fwd', 'blank_rev', 'text_residual'):
        if key in spec:
            p = np.asarray(spec[key])
            spec[f'{key}_slope_k4_64'] = spectral_slope(k, p, 4, 64)
            spec[f'{key}_slope_k64_200'] = spectral_slope(k, p, 64, 200)
    if 'blank_fwd' in spec:
        spec['blank_std_fwd'] = float(np.mean([w['_spectra']['blank']['std_fwd'] for w in wins if 'blank' in w['_spectra']]))
        spec['blank_std_rev'] = float(np.mean([w['_spectra']['blank']['std_rev'] for w in wins if 'blank' in w['_spectra']]))
    cen['spectra'] = spec
    cen['seconds'] = round(time.time() - t0, 1)
    C.write_json(out / 'noise_census.json', cen)
    C.receipt(out / 'run.json', __file__, stage='census', seconds=cen['seconds'])
    # ------------------------------------------------------------------------------------------------ panels
    v = np.arange(256) / 255
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(v, hf1 / hf1.sum(), label='fwd | ink')
    ax[0].plot(v, hf0 / hf0.sum(), label='fwd | not ink')
    ax[0].plot(v, hr1 / hr1.sum(), '--', label='rev | ink')
    ax[0].plot(v, hr0 / hr0.sum(), '--', label='rev | not ink')
    ax[0].axvline(t10 / 255, color='k', lw=0.6)
    ax[0].set_title('reader-v2 value distributions (fit windows)')
    ax[0].legend()
    pc = np.where(tab_n > 200, tab_i / np.maximum(tab_n, 1), np.nan)
    im = ax[1].imshow(pc, origin='lower', extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap='magma')
    ax[1].set_xlabel('rev')
    ax[1].set_ylabel('fwd')
    ax[1].set_title('P(ink | fwd, rev)')
    plt.colorbar(im, ax=ax[1])
    calib = np.where(hf0 + hf1 > 200, hf1 / np.maximum(hf0 + hf1, 1), np.nan)
    ax[2].plot(v, calib)
    ax[2].set_title(f"P(ink | fwd); AUC fwd {sep['auc_fwd']:.3f} rev {sep['auc_rev']:.3f} "
                    f"logit(f,r) {sep['auc_logistic_fwd_rev_heldout_px']:.3f}")
    fig.tight_layout()
    fig.savefig(pan / 'values_calibration.png', dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for key, lab_ in (('blank_fwd', 'blank fwd'), ('blank_rev', 'blank rev'), ('text_residual', 'text residual'),
                      ('text_gt', 'text GT')):
        if key in spec:
            ax[0].loglog(k[1:], np.asarray(spec[key])[1:], label=lab_)
    ax[0].set_xlabel('cycles per 512 px')
    ax[0].set_title('radial power spectra (standardised tiles)')
    ax[0].legend()
    if 'blank_coherence' in spec:
        ax[1].semilogx(k[1:], np.asarray(spec['blank_coherence'])[1:], label='fwd vs rev, blank tiles')
    if 'text_coherence_res_gt' in spec:
        ax[1].semilogx(k[1:], np.asarray(spec['text_coherence_res_gt'])[1:], label='residual vs GT, text tiles')
    ax[1].set_ylim(0, 1)
    ax[1].set_title('coherence')
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(pan / 'spectra.png', dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for w in wins:
        prof = w['stroke_edge_profile']
        bb = sorted(prof)
        ax[0].plot(bb, [prof[b]['fwd'] for b in bb], label=f"{w['window']} fwd")
        ax[0].plot(bb, [prof[b]['rev'] for b in bb], '--', label=f"{w['window']} rev")
        me = w['mask_edge']
        x = [f"{int(m['lo'])}-{int(m['hi']) if m['hi'] else 'inf'}" for m in me]
        ax[1].plot(x, [m['fp_rate'] or np.nan for m in me], 'o-', label=f"{w['window']} false alarms")
        ax[1].plot(x, [m['miss_rate'] or np.nan for m in me], 's--', label=f"{w['window']} misses")
        oh = w['fp_blobs'].get('orientation_hist_area')
        if oh:
            ax[2].plot(np.arange(12) * 15 + 7.5, oh, 'o-', label=f"{w['window']} FP blob axis (area)")
    ax[0].axvline(0, color='k', lw=0.6)
    ax[0].set_title('response across GT stroke edges (px, + outside)')
    ax[0].legend(fontsize=7)
    ax[1].set_title('vs distance to the mask edge (px)')
    ax[1].legend(fontsize=7)
    ax[1].tick_params(axis='x', rotation=45)
    ax[2].set_title('false-positive blob orientation (deg, 0 = along columns)')
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(pan / 'edges_blobs.png', dpi=110)
    plt.close(fig)
    for w in wins:
        for name, ft, rt, gt in w.get('_examples', []):
            parts = [ft / 255]
            if rt is not None:
                parts.append(rt / 255)
            if gt is not None:
                parts.append(gt)
            C.preview(pan / f"example_{w['window']}_{name}.png", np.concatenate(parts, 1))
    C.log(f"census: AUC fwd {sep['auc_fwd']:.4f} rev {sep['auc_rev']:.4f} fwd-rev {sep['auc_fwd_minus_rev']:.4f} "
          f"logistic(f,r) {sep['auc_logistic_fwd_rev_heldout_px']:.4f}; t10 {t10}; corr(f,r) not-ink "
          f"{cen['two_sided']['corr_notink']:.3f}; slopes blank fwd {spec.get('blank_fwd_slope_k4_64', float('nan')):.2f} "
          f"text residual {spec.get('text_residual_slope_k4_64', float('nan')):.2f}; {cen['seconds']} s")


# ---------------------------------------------------------------------------------------------------- selftest
def powerlaw_field(n, beta, rng):
    """A random field whose radial power spectrum falls as k^-beta (spectral synthesis)."""
    k = np.fft.fftfreq(n)
    kk = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    with np.errstate(divide='ignore'):
        amp = np.where(kk > 0, kk ** (-beta / 2), 0.0)
    ph = np.fft.fft2(rng.standard_normal((n, n)))
    return np.real(np.fft.ifft2(ph * amp))


def selftest():
    import torch
    rng = np.random.default_rng(7)
    ok = 0
    # 1. estimators: AUC by histogram == rank AUC; perfect separation == 1
    from scipy.stats import rankdata
    s = rng.integers(0, 256, 20000).astype(np.uint8)
    yv = rng.random(20000) < 0.3 + 0.4 * (s / 255.0)
    rk = rankdata(s)
    ref = (rk[yv].sum() - yv.sum() * (yv.sum() + 1) / 2) / (yv.sum() * (~yv).sum())
    assert abs(auc_u8(s, yv) - ref) < 1e-9, (auc_u8(s, yv), ref)
    assert abs(auc_float(s.astype(np.float32), yv) - ref) < 1e-3
    assert auc_u8(np.where(yv, 200, 10).astype(np.uint8), yv) == 1.0
    ok += 1
    # 2. spectral slope recovers the synthesis exponent; coherence 1 for identical, ~0 for independent fields
    for beta in (2.0, 3.0):
        tiles = [powerlaw_field(256, beta, rng) for _ in range(12)]
        k, p, _, _ = tile_spectra(tiles)
        est = spectral_slope(k, p, 4, 64)
        assert abs(est - beta) < 0.35, (beta, est)
    a = [powerlaw_field(256, 2.5, rng) for _ in range(12)]
    b = [powerlaw_field(256, 2.5, rng) for _ in range(12)]
    _, _, _, coh_same = tile_spectra(a, a)
    _, _, _, coh_ind = tile_spectra(a, b)
    assert np.nanmean(coh_same[2:100]) > 0.999 and np.nanmean(coh_ind[2:100]) < 0.15, (coh_same[5], coh_ind[5])
    ok += 1
    # 3. blobs: a known rectangle (area 200, elongation 20/10 -> sqrt(l1/l2) ~ 2, axis along x -> angle ~ 0)
    im = np.zeros((64, 64), bool)
    im[10:20, 5:25] = True
    bs = blob_stats(im)
    assert bs['n'] == 1 and abs(bs['area']['p50'] - 200) < 1e-6 and abs(bs['elongation']['p50'] - 2.0) < 0.05
    assert bs['orientation_hist_area'][0] > 0.99 or bs['orientation_hist_area'][-1] > 0.99
    ok += 1
    # 4. banded maps == readerv2_annotate.predict on the whole volume (stub model, CPU)
    os.environ['RV2A_GPU'] = ''                        # no card for the selftest
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import readerv2_annotate as R
    F = R.F

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(3)
            self.w = torch.nn.Parameter(torch.randn(17, generator=g) * 0.1)

        def forward(self, x):                          # (B, 1, 17, 128, 128) -> (B, 1, 128, 128)
            return (x[:, 0] * self.w[None, :, None, None]).sum(1, keepdim=True) + 0.05 * x[:, 0, 8:9]

    model = Stub().eval()
    vol = rng.integers(0, 256, (21, 300, 700)).astype(np.uint8)
    vol[:, :, 400:520] = 0                             # an empty band: its patches are skipped
    dev = torch.device('cpu')
    for rev in (False, True):
        whole = R.predict(model, vol, 0, 300, 0, 700, dev, reverse=rev)
        ys, xs = R.origins(0, 300, 300), R.origins(0, 700, 700)
        banded = np.concatenate([band_prob(model, vol, x0, min(700, x0 + 256), ys, xs, dev, rev, R, F)[0]
                                 for x0 in range(0, 700, 256)], 1)
        d = float(np.abs(whole - banded).max())
        assert d < 1e-5, (rev, d)
    ok += 1
    # 5. unit locks: claim, refuse while the owner lives, take over from a dead owner
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import selftest_scratch as ST
    tmp = ST.make('inkdn_census')                       # <repo>/selftest: removed after a pass, kept on failure
    lk = tmp / 'u.lock'
    if lk.exists():
        lk.unlink()
    assert take_lock(lk) and not take_lock(lk)          # held by this (live) process
    lk.write_text('999999')                             # a pid that does not run
    assert take_lock(lk) and lk.read_text() == str(os.getpid())
    lk.unlink()
    ST.remove(tmp)
    ok += 1
    print(f'inkdn_census selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['maps', 'census', 'selftest'])
    a = ap.parse_args()
    dict(maps=stage_maps, census=stage_census, selftest=selftest)[a.stage]()


if __name__ == '__main__':
    main()
