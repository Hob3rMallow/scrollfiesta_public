"""Analysis of the Hecate 3-D depth probe (scripts/ink/hecate3d_probe.py; pre-registration in
output/ink_hecate3d_20261001/NOTES.md). Run as `hecate3d_probe.py analyze`.

Per supervised pixel of each calibration window: reader-v2 forward f, Hecate 2-D h2, and features of Hecate's 3-D
profile p(z) over its 16 planes (depths from <s>_planes.json, + = inward / recto side):
  pmax, z_argmax, z_mean (p-weighted), sharp = max / sum, m_in = share of the mass at z >= 0, m_core = share within
  |z| <= 2 vox.
Pre-registered test on reader-v2-flagged px (f >= t10 of the FIT split): the best single depth feature on FIT
(AUC TP vs FP, either sign) must reach AUC >= 0.60 on VALIDATION; a logistic model on (f + depth features) fitted on
FIT must raise BOTH yes and no precision at equal coverage over raw f on VALIDATION, blank-tile control not worse.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402
import inkdn_census as CE  # noqa: E402
import inkdn_eval as EV  # noqa: E402

EXP = C.ROOT / 'output/ink_hecate3d_20261001'
FEATS = ['pmax', 'z_argmax', 'z_mean', 'sharp', 'm_in', 'm_core']
CHUNK = 4_000_000


def window_px(c, s):
    """Supervised px of a window: f, h2, label (bool ink), depth features (dict of float32), and the tile index of
    each px (256 px tiles) for the blank-tile control."""
    import zarr
    spec = C.sheet_spec(s, c)
    lab = C.read_tif(C.rel(c['calibration']['labels_dir']) / f'{s}_team_labels.tif')
    mask = C.read_tif(spec['mask']) > 0
    sup = mask & (lab > 0)
    f = C.read_tif(C.exp_dir(c) / 'real' / f'{s}_fwd.tif')
    h2 = C.read_tif(EXP / 'hecate' / f'{s}_hec2d.tif')
    d = np.asarray(C.read_json(EXP / 'hecate' / f'{s}_planes.json')['planes_depth_vox'], np.float32)
    z3 = np.asarray(zarr.open(str(EXP / 'hecate' / f'{s}_hec3d.zarr'), mode='r')[:])     # (16, H, W) uint8
    ys, xs = np.nonzero(sup)
    n = len(ys)
    feats = {k: np.zeros(n, np.float32) for k in FEATS}
    for i in range(0, n, CHUNK):
        yy, xx = ys[i:i + CHUNK], xs[i:i + CHUNK]
        P = z3[:, yy, xx].astype(np.float32) / 255.0                     # (16, m)
        s_ = np.maximum(P.sum(0), 1e-6)
        k = P.argmax(0)
        feats['pmax'][i:i + CHUNK] = P.max(0)
        feats['z_argmax'][i:i + CHUNK] = d[k]
        feats['z_mean'][i:i + CHUNK] = (P * d[:, None]).sum(0) / s_
        feats['sharp'][i:i + CHUNK] = P.max(0) / s_
        feats['m_in'][i:i + CHUNK] = P[d >= 0].sum(0) / s_
        feats['m_core'][i:i + CHUNK] = P[np.abs(d) <= 2].sum(0) / s_
    tile = (ys // 256) * ((lab.shape[1] + 255) // 256) + xs // 256
    out = dict(f=f[sup].astype(np.float32) / 255.0, h2=h2[sup].astype(np.float32) / 255.0, y=lab[sup] == 2,
               tile=tile.astype(np.int64), feats=feats, depths=d)
    # mean profiles per class need the raw profiles: keep a subsample
    rng = np.random.default_rng(0)
    sub = rng.choice(n, min(n, 2_000_000), replace=False)
    out['prof_sub'] = z3[:, ys[sub], xs[sub]].astype(np.float32) / 255.0
    out['sub'] = sub
    return out


def cat(ws, key):
    return np.concatenate([w[key] for w in ws])


def catf(ws, k):
    return np.concatenate([w['feats'][k] for w in ws])


def analyze():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    c = C.cfg()
    t0 = time.time()
    fitw = [window_px(c, s) for s in c['calibration']['fit']]
    valw = [window_px(c, s) for s in c['calibration']['validation']]
    C.log(f'loaded {sum(len(w["y"]) for w in fitw):,} fit px, {sum(len(w["y"]) for w in valw):,} validation px')
    rep = dict(prereg='output/ink_hecate3d_20261001/NOTES.md', depths=fitw[0]['depths'].tolist())
    fF, yF = cat(fitw, 'f'), cat(fitw, 'y')
    fV, yV = cat(valw, 'f'), cat(valw, 'y')
    t10 = float(np.quantile(fF[~yF], 0.9))
    rep['t10_fit'] = t10
    # 0. Hecate 2-D vs reader-v2
    for name, F_, Y_, H_ in (('fit', fF, yF, cat(fitw, 'h2')), ('validation', fV, yV, cat(valw, 'h2'))):
        tq = float(np.quantile(H_[~Y_], 0.9))
        rep[f'models_{name}'] = dict(readerv2_auc=CE.auc_float(F_, Y_), hecate2d_auc=CE.auc_float(H_, Y_),
                                     readerv2_recall_fpr10=float((F_[Y_] >= np.quantile(F_[~Y_], 0.9)).mean()),
                                     hecate2d_recall_fpr10=float((H_[Y_] >= tq).mean()),
                                     corr_readerv2_hecate=float(np.corrcoef(F_[::13], H_[::13])[0, 1]))
    # 1. depth features among reader-v2-flagged px: TP vs FP
    flF, flV = fF >= t10, fV >= t10
    aucs = {}
    for k in FEATS:
        a = CE.auc_float(catf(fitw, k)[flF], yF[flF])
        aucs[k] = dict(fit_auc=a, sign=1 if a >= 0.5 else -1)
    best = max(FEATS, key=lambda k: abs(aucs[k]['fit_auc'] - 0.5))
    for k in FEATS:
        a = CE.auc_float(aucs[k]['sign'] * catf(valw, k)[flV], yV[flV])
        aucs[k]['validation_auc'] = a
    rep['depth_feature_auc_tp_vs_fp'] = aucs
    rep['best_feature_on_fit'] = best
    crit1 = aucs[best]['validation_auc'] >= 0.60
    # 2. logistic (f + depth features) vs raw f: yes / no precision at equal coverage
    def X(ws, fsel=None):
        cols = [cat(ws, 'f')] + [catf(ws, k) for k in FEATS]
        return np.stack(cols, 1).astype(np.float32)
    XF, XV = X(fitw), X(valw)
    mu, sd = XF.mean(0), XF.std(0) + 1e-6
    rng = np.random.default_rng(1)
    sub = rng.choice(len(yF), min(len(yF), 3_000_000), replace=False)
    lr = LogisticRegression(max_iter=1000).fit((XF[sub] - mu) / sd, yF[sub])
    sF = lr.decision_function((XF - mu) / sd)
    sV = lr.decision_function((XV - mu) / sd)
    ec = c['eval']
    th_c = EV.pick_thresholds(sF, yF, float(ec['precision_yes']), float(ec['precision_no']))
    th_r = EV.pick_thresholds(fF, yF, float(ec['precision_yes']), float(ec['precision_no']))
    cur_c = EV.apply_thresholds(sV, yV, th_c)
    cur_r = EV.apply_thresholds(fV, yV, th_r)
    raw_eq = EV.raw_at_coverage(fV, yV, cur_c['yes']['coverage'], cur_c['no']['coverage'])
    yes_up = cur_c['yes']['precision'] is not None and raw_eq.get('yes_precision') is not None and \
        cur_c['yes']['precision'] > raw_eq['yes_precision']
    no_up = cur_c['no']['precision'] is not None and raw_eq.get('no_precision') is not None and \
        cur_c['no']['precision'] > raw_eq['no_precision']
    # blank-tile control: share of auto-yes on validation tiles with (almost) no GT ink, combined vs raw
    tV = cat(valw, 'tile')
    cnt = np.bincount(tV)
    ink = np.bincount(tV, weights=yV.astype(np.float64), minlength=len(cnt))
    blank_tiles = (cnt >= 0.9 * 256 * 256) & (ink / np.maximum(cnt, 1) < 0.002)
    bl = blank_tiles[tV]
    share_c = float((sV[bl] >= (th_c['t_yes'] if th_c['t_yes'] is not None else np.inf)).mean()) if bl.any() else None
    share_r = float((fV[bl] >= (th_r['t_yes'] if th_r['t_yes'] is not None else np.inf)).mean()) if bl.any() else None
    crit2 = bool(yes_up and no_up and (share_c is None or share_r is None or share_c <= share_r))
    rep['logistic'] = dict(features=['f'] + FEATS, coef=lr.coef_[0].round(4).tolist(),
                           auc_fit=CE.auc_float(sF, yF), auc_validation=CE.auc_float(sV, yV),
                           raw_auc_validation=CE.auc_float(fV, yV), thresholds=th_c, curated_validation=cur_c,
                           raw_curated_validation=cur_r, raw_at_equal_coverage=raw_eq,
                           blank_tiles=int(blank_tiles.sum()), blank_yes_share_combined=share_c,
                           blank_yes_share_raw=share_r)
    rep['verdict'] = dict(criterion1_depth_auc_ge_060=bool(crit1), criterion2_precision_up_both=crit2,
                          passed=bool(crit1 and crit2))
    rep['seconds'] = round(time.time() - t0, 1)
    C.write_json(EXP / 'report.json', rep)
    # panels: mean depth profiles per class (fit windows), depth feature histograms TP vs FP
    d = fitw[0]['depths']
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    P = np.concatenate([w['prof_sub'] for w in fitw], 1)
    fs = np.concatenate([w['f'][w['sub']] for w in fitw])
    ys_ = np.concatenate([w['y'][w['sub']] for w in fitw])
    for name, m in (('TP (flagged, ink)', (fs >= t10) & ys_), ('FP (flagged, not ink)', (fs >= t10) & ~ys_),
                    ('FN (missed ink)', (fs < t10) & ys_), ('TN', (fs < t10) & ~ys_)):
        if m.any():
            ax[0].plot(d, P[:, m].mean(1), 'o-', label=f'{name} n={int(m.sum()):,}')
    ax[0].axvline(0, color='k', lw=0.6)
    ax[0].set_xlabel('depth (vox, + inward / recto side)')
    ax[0].set_title('Hecate 3-D mean profile (fit windows)')
    ax[0].legend(fontsize=7)
    zf, ztp = catf(fitw, 'z_argmax'), None
    for name, m in (('TP', flF & yF), ('FP', flF & ~yF)):
        ax[1].hist(zf[m], bins=np.arange(-8.5, 8.6, 1.0), density=True, histtype='step', label=name)
    ax[1].set_title('depth of the 3-D maximum, reader-v2-flagged px (fit)')
    ax[1].legend()
    keys = FEATS
    ax[2].bar(np.arange(len(keys)) - 0.2, [abs(aucs[k]['fit_auc'] - 0.5) + 0.5 for k in keys], 0.4, label='fit')
    ax[2].bar(np.arange(len(keys)) + 0.2, [aucs[k]['validation_auc'] for k in keys], 0.4, label='validation (fit sign)')
    ax[2].axhline(0.6, color='k', lw=0.6)
    ax[2].set_xticks(range(len(keys)))
    ax[2].set_xticklabels(keys, rotation=30)
    ax[2].set_ylim(0.4, 1.0)
    ax[2].set_title('AUC TP vs FP among flagged px')
    ax[2].legend()
    fig.tight_layout()
    (EXP / 'panels').mkdir(exist_ok=True)
    fig.savefig(EXP / 'panels' / 'depth_probe.png', dpi=110)
    plt.close(fig)
    C.log(f"models validation: {rep['models_validation']}")
    C.log(f"depth AUC TP vs FP (best on fit = {best}): " +
          ', '.join(f"{k} {v['fit_auc']:.3f}/{v['validation_auc']:.3f}" for k, v in aucs.items()))
    C.log(f"logistic: val AUC {rep['logistic']['auc_validation']:.4f} vs raw {rep['logistic']['raw_auc_validation']:.4f}; "
          f"yes {cur_c['yes']} no {cur_c['no']}; raw at equal coverage {raw_eq}; blank yes share {share_c} vs raw {share_r}")
    C.log(f"VERDICT: {rep['verdict']}")
