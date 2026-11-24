"""Ink label denoiser, stage 2c: evaluation (configs/ink/ink_denoise.json 'eval'; bars pre-registered 2026-10-01).

  twosample  the simulator's realism: a small CNN learns to tell REAL (fwd, rev, clean) tiles of the fit windows
             from SIMULATED ones on the same clean tiles; its AUC on held-out tiles is the sim-to-real gap
             (bar <= eval.twosample_auc_max) -> <exp>/eval/twosample.json
  fit        every trained model (train/<arm>_s<seed>/model.pth) on the FIT windows: denoised maps, AUC, the yes /
             no thresholds that meet the precision targets with the most coverage, the same for raw reader-v2,
             and the arm ranking (coverage at the targets) -> <exp>/eval/fit.json
  validate   ONE read of the validation window with the fit thresholds: AUC and recall at 10% false alarms
             (denoised vs raw), yes / no precision and coverage vs raw thresholding at EQUAL coverage, and the
             hallucination controls (forward and reversed swapped; pure simulated noise; GT-blank tiles) ->
             <exp>/eval/report.json with every bar marked pass / fail + panels
  selftest

    python/.venv/Scripts/python.exe scripts/ink/inkdn_eval.py twosample|fit|validate|selftest

Analysis/ML side: Python (user 2026-09-29). Nothing here feeds a deliverable.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402
import inkdn_sim as SIM  # noqa: E402
import inkdn_train as TR  # noqa: E402


# ------------------------------------------------------------------------------------------------- inference
def infer(model, arm, fwd, rev, mask, dev, tile=384, stride=192, batch=16):
    """Denoised probability on a working-grid window: training-size tiles, Hann-blended (GroupNorm statistics as in
    training), 0 off the mask."""
    import torch
    H, W = fwd.shape
    edge = TR.edge_channel(mask) if 'edge' in TR.ARMS[arm] else None
    chans = {'fwd': fwd, 'rev': rev, 'mask': mask.astype(np.float32), 'edge': edge}
    X = np.stack([chans[k].astype(np.float32) for k in TR.ARMS[arm]])
    ph, pw = max(0, tile - H), max(0, tile - W)
    if ph or pw:
        X = np.pad(X, ((0, 0), (0, ph), (0, pw)))
    Hp, Wp = X.shape[1:]
    ys = list(range(0, Hp - tile + 1, stride))
    xs = list(range(0, Wp - tile + 1, stride))
    if ys[-1] != Hp - tile:
        ys.append(Hp - tile)
    if xs[-1] != Wp - tile:
        xs.append(Wp - tile)
    w1 = np.hanning(tile + 2)[1:-1]
    wt = np.maximum(np.outer(w1, w1), 1e-3).astype(np.float32)
    acc = np.zeros((Hp, Wp), np.float32)
    ws = np.zeros((Hp, Wp), np.float32)
    pos = [(y, x) for y in ys for x in xs if X[TR.ARMS[arm].index('mask'), y:y + tile, x:x + tile].any()]
    with torch.no_grad():
        for i in range(0, len(pos), batch):
            ch = pos[i:i + batch]
            xb = torch.from_numpy(np.stack([X[:, y:y + tile, x:x + tile] for y, x in ch])).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                p = torch.sigmoid(model(xb).float()).cpu().numpy()
            for (y, x), pp in zip(ch, p):
                acc[y:y + tile, x:x + tile] += pp * wt
                ws[y:y + tile, x:x + tile] += wt
    out = np.where(ws > 0, acc / np.maximum(ws, 1e-9), 0)[:H, :W].astype(np.float32)
    return out * mask


def models(c):
    d = C.exp_dir(c) / 'train'
    return sorted(p for p in d.glob('*_s*/model.pth')) if d.exists() else []


# --------------------------------------------------------------------------------------------- thresholds
def pick_thresholds(p, y, prec_yes, prec_no):
    """t_yes = the lowest score whose 'p >= t' set is >= prec_yes ink; t_no = the highest whose 'p <= t' set is
    >= prec_no not ink (on 512 quantile levels). Returns dict with thresholds and fit-split coverages."""
    qs = np.unique(np.quantile(p, np.linspace(0, 1, 513)))
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    cum_ink = np.cumsum(ys[::-1])[::-1]                     # ink at or above index i
    n = len(ps)
    t_yes, cov_yes, pr_yes = None, 0.0, None
    for t in qs:
        i = np.searchsorted(ps, t, 'left')
        k = n - i
        if k < 100:
            continue
        pr = cum_ink[i] / k
        if pr >= prec_yes:
            t_yes, cov_yes, pr_yes = float(t), k / n, float(pr)
            break
    t_no, cov_no, pr_no = None, 0.0, None
    cum_not = np.cumsum(~ys)
    for t in qs[::-1]:
        i = np.searchsorted(ps, t, 'right')
        if i < 100:
            continue
        pr = cum_not[i - 1] / i
        if pr >= prec_no:
            t_no, cov_no, pr_no = float(t), i / n, float(pr)
            break
    return dict(t_yes=t_yes, t_no=t_no, cov_yes=cov_yes, cov_no=cov_no, prec_yes=pr_yes, prec_no=pr_no)


def apply_thresholds(p, y, th):
    """Precision and coverage of the yes / no sets (None thresholds = empty sets)."""
    n = len(p)
    out = {}
    for side, t in (('yes', th.get('t_yes')), ('no', th.get('t_no'))):
        if t is None:
            out[side] = dict(coverage=0.0, precision=None, n=0)
            continue
        s = p >= t if side == 'yes' else p <= t
        k = int(s.sum())
        prec = float((y[s] if side == 'yes' else ~y[s]).mean()) if k else None
        out[side] = dict(coverage=k / n, precision=prec, n=k)
    out['unsure'] = 1.0 - out['yes']['coverage'] - out['no']['coverage']
    return out


def raw_at_coverage(f, y, cov_yes, cov_no):
    """Raw-map precision at the SAME coverage: top cov_yes of f as yes, bottom cov_no as no."""
    n = len(f)
    o = np.argsort(f)
    res = {}
    if cov_yes > 0:
        k = max(1, int(round(cov_yes * n)))
        res['yes_precision'] = float(y[o[-k:]].mean())
    if cov_no > 0:
        k = max(1, int(round(cov_no * n)))
        res['no_precision'] = float((~y[o[:k]]).mean())
    return res


def supervised(win):
    m = win['mask'] & (win['sup'] >= 0.5)
    return m, (win['g'] >= 0.5)


# ------------------------------------------------------------------------------------------------- twosample
def stage_twosample():
    import torch
    import torch.nn as nn
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    ec = c['eval']
    rng = np.random.default_rng(11)
    P = C.read_json(C.exp_dir(c) / 'sim' / 'sim_params.json')['params']
    tiles = []
    for s in c['calibration']['fit']:
        win = SIM.work_window(c, s)
        for y, x in SIM.sample_tiles(win, int(ec['twosample_tiles_per_window']), 128, rng, 0.7):
            sl = (slice(y, y + 128), slice(x, x + 128))
            tiles.append({k: win[k][sl] for k in ('fwd', 'rev', 'g', 'mask')})
    n = len(tiles)
    gen = torch.Generator(device=dev).manual_seed(5)
    G = torch.from_numpy(np.stack([t['g'] for t in tiles]).astype(np.float32)).to(dev)
    M = torch.from_numpy(np.stack([t['mask'] for t in tiles])).to(dev)
    gh = torch.stack([torch.roll(G, 1, 0).flip(-1), torch.roll(G, 2, 0).flip(-2)], 1)
    fs, rs = SIM.simulate(G, M, P, gen, dev, ghost=gh)
    real = np.stack([np.stack([t['fwd'], t['rev'], t['g']]) for t in tiles]).astype(np.float32)
    sim = np.stack([fs.cpu().numpy(), rs.cpu().numpy(), G.cpu().numpy()], 1).astype(np.float32)
    X = np.concatenate([real, sim])
    Y = np.concatenate([np.ones(n), np.zeros(n)]).astype(np.float32)
    idx = rng.permutation(n)
    tr_t, te_t = idx[: n // 2], idx[n // 2:]                 # split by TILE (a tile's real and sim stay together)
    tr = np.concatenate([tr_t, tr_t + n])
    te = np.concatenate([te_t, te_t + n])
    net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                        nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt = torch.from_numpy(X).to(dev)
    Yt = torch.from_numpy(Y).to(dev)
    for ep in range(int(ec['twosample_steps'])):
        b = rng.choice(tr, 64)
        xb = Xt[b]
        k = int(rng.integers(0, 4))
        xb = torch.rot90(xb, k, (2, 3))
        loss = nn.functional.binary_cross_entropy_with_logits(net(xb)[:, 0], Yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = torch.cat([net(Xt[te[i:i + 256]])[:, 0] for i in range(0, len(te), 256)]).cpu().numpy()
    import inkdn_census as CE
    auc = CE.auc_float(s, Y[te] > 0.5)
    rep = dict(tiles=n, test_tiles=len(te_t), auc=auc, bar=float(ec['twosample_auc_max']),
               passed=bool(auc <= float(ec['twosample_auc_max'])))
    C.write_json(C.exp_dir(c) / 'eval' / 'twosample.json', rep)
    C.log(f'two-sample: real vs simulated AUC {auc:.3f} on {len(te_t)} held-out tile pairs (bar <= '
          f'{ec["twosample_auc_max"]}): {"PASS" if rep["passed"] else "FAIL"}')


# -------------------------------------------------------------------------------------------------------- fit
def stage_fit():
    import torch
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    ec = c['eval']
    wins = {s: SIM.work_window(c, s) for s in c['calibration']['fit']}
    rows = {}
    # raw reader-v2 baseline
    F_ = np.concatenate([w['fwd'][supervised(w)[0]] for w in wins.values()])
    Y_ = np.concatenate([supervised(w)[1][supervised(w)[0]] for w in wins.values()])
    import inkdn_census as CE
    th_raw = pick_thresholds(F_, Y_, float(ec['precision_yes']), float(ec['precision_no']))
    rows['raw_readerv2'] = dict(auc=CE.auc_float(F_, Y_), thresholds=th_raw, t_fpr10=float(np.quantile(F_[~Y_], 0.9)))
    for mp in models(c):
        name = mp.parent.name
        arm = name.split('_')[0]
        model, st = TR.load_denoiser(mp, dev)
        P_ = []
        for s, w in wins.items():
            p = infer(model, arm, w['fwd'], w['rev'], w['mask'], dev, tile=int(c['train']['tile']))
            P_.append(p[supervised(w)[0]])
            np.save(C.exp_dir(c) / 'eval' / f'fit_{name}_{s}.npy', p.astype(np.float16))
        p = np.concatenate(P_)
        th = pick_thresholds(p, Y_, float(ec['precision_yes']), float(ec['precision_no']))
        rows[name] = dict(arm=arm, auc=CE.auc_float(p, Y_), thresholds=th,
                          coverage_at_targets=th['cov_yes'] + th['cov_no'], in_sample=arm == 'R')
        C.log(f"{name}: fit AUC {rows[name]['auc']:.4f} (raw {rows['raw_readerv2']['auc']:.4f}); coverage at targets "
              f"yes {th['cov_yes']:.3f} no {th['cov_no']:.3f} (raw {th_raw['cov_yes']:.3f} / {th_raw['cov_no']:.3f})")
        del model
        torch.cuda.empty_cache() if dev.type == 'cuda' else None
    sim_arms = {k: v for k, v in rows.items() if k != 'raw_readerv2' and not v['in_sample']}
    best = max(sim_arms, key=lambda k: sim_arms[k]['coverage_at_targets']) if sim_arms else None
    # seed ensembles (mean of the seeds' maps) of every arm with >= 2 seeds: their own thresholds on the fit windows
    by_arm = {}
    for name, v in rows.items():
        if name != 'raw_readerv2':
            by_arm.setdefault(v['arm'], []).append(name)
    chosen_ens = None
    for arm, names in by_arm.items():
        if len(names) < 2:
            continue
        P_ = []
        for s, w in wins.items():
            m = supervised(w)[0]
            P_.append(np.mean([np.load(C.exp_dir(c) / 'eval' / f'fit_{n}_{s}.npy').astype(np.float32)[m]
                               for n in names], 0))
        p = np.concatenate(P_)
        th = pick_thresholds(p, Y_, float(ec['precision_yes']), float(ec['precision_no']))
        key = f'{arm}_ens'
        rows[key] = dict(arm=arm, members=sorted(names), auc=CE.auc_float(p, Y_), thresholds=th,
                         coverage_at_targets=th['cov_yes'] + th['cov_no'], in_sample=arm == 'R')
        C.log(f"{key}: fit AUC {rows[key]['auc']:.4f}; coverage yes {th['cov_yes']:.3f} no {th['cov_no']:.3f}")
        if best is not None and arm == rows[best]['arm']:
            chosen_ens = key
    C.write_json(C.exp_dir(c) / 'eval' / 'fit.json', dict(rows=rows, chosen=best, chosen_ensemble=chosen_ens,
                                                         rule='most yes+no coverage at the precision targets on '
                                                              'the fit windows, simulator arms only (single seeds); '
                                                              'the chosen arm\'s seed ensemble when it exists'))
    C.log(f'chosen on the fit windows: {best} (ensemble {chosen_ens})')


# --------------------------------------------------------------------------------------------------- validate
def hallucination_noise(c, nets, arm, dev, rng):
    """Pure simulated noise (no ink anywhere) through the denoiser (mean of nets): share of p >= .5 vs the input's
    f >= t10."""
    import torch
    P = C.read_json(C.exp_dir(c) / 'sim' / 'sim_params.json')['params']
    masks = TR.load_masks(c)
    size = int(c['train']['tile'])
    gen = torch.Generator(device=dev).manual_seed(77)
    shares_in, shares_out = [], []
    t10 = float(C.read_json(C.exp_dir(c) / 'eval' / 'fit.json')['rows']['raw_readerv2']['t_fpr10'])
    for i in range(int(c['eval']['noise_batches'])):
        _, _, M = TR.bank_batch([('none', np.zeros((size * 2, size * 2), np.float16),
                                  np.ones((size * 2, size * 2), np.float16))], np.array([1.0]), masks, 8, size, rng)
        Mt = torch.from_numpy(M).to(dev)
        G = torch.zeros(Mt.shape, device=dev)
        f, r = SIM.simulate(G, Mt, TR.jitter(P, float(c['train']['jitter_sigma']), rng), gen, dev,
                            ghost=torch.zeros((G.shape[0], 2) + G.shape[1:], device=dev))
        for b in range(G.shape[0]):
            fb, rb, mb = f[b].cpu().numpy(), r[b].cpu().numpy(), M[b]
            p = np.mean([infer(n, arm, fb, rb, mb, dev, tile=size) for n in nets], 0)
            shares_in.append(float((fb[mb] >= t10).mean()) if mb.any() else 0.0)
            shares_out.append(float((p[mb] >= 0.5).mean()) if mb.any() else 0.0)
    return dict(input_share=float(np.mean(shares_in)), output_share=float(np.mean(shares_out)))


def stage_validate():
    import torch
    import inkdn_census as CE
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    ec = c['eval']
    fitj = C.read_json(C.exp_dir(c) / 'eval' / 'fit.json')
    rng = np.random.default_rng(13)
    out = dict(validation=c['calibration']['validation'], bars=dict(precision_yes=ec['precision_yes'],
                                                                   precision_no=ec['precision_no'],
                                                                   noise_output_share_max=ec['noise_output_share_max']))
    vw = {s: SIM.work_window(c, s) for s in c['calibration']['validation']}
    m_all = {s: supervised(w) for s, w in vw.items()}
    F_ = np.concatenate([w['fwd'][m_all[s][0]] for s, w in vw.items()])
    R_ = np.concatenate([w['rev'][m_all[s][0]] for s, w in vw.items()])
    Y_ = np.concatenate([m_all[s][1][m_all[s][0]] for s in vw])
    fpr_t = float(np.quantile(F_[~Y_], 0.9))
    out['raw_readerv2'] = dict(auc=CE.auc_float(F_, Y_), recall_fpr10=float((F_[Y_] >= fpr_t).mean()),
                               curated=apply_thresholds(F_, Y_, fitj['rows']['raw_readerv2']['thresholds']))
    blank_tiles = []
    for s, w in vw.items():
        for y, x in SIM.sample_tiles(w, 400, 128, rng, 0.9):
            if w['g'][y:y + 128, x:x + 128].mean() < 0.002:
                blank_tiles.append((s, y, x))
    out['models'] = {}
    units = [(mp.parent.name, [mp]) for mp in models(c) if mp.parent.name in fitj['rows']]
    units += [(k, [C.exp_dir(c) / 'train' / n / 'model.pth' for n in v['members']])
              for k, v in fitj['rows'].items() if k.endswith('_ens')]
    for name, mps in units:
        arm = name.split('_')[0]
        nets = [TR.load_denoiser(mp, dev)[0] for mp in mps]
        model = nets[0]
        res = {}
        Ps, Psw = [], []
        for s, w in vw.items():
            p = np.mean([infer(n, arm, w['fwd'], w['rev'], w['mask'], dev, tile=int(c['train']['tile']))
                         for n in nets], 0)
            np.save(C.exp_dir(c) / 'eval' / f'val_{name}_{s}.npy', p.astype(np.float16))
            Ps.append(p[m_all[s][0]])
            psw = np.mean([infer(n, arm, w['rev'], w['fwd'], w['mask'], dev, tile=int(c['train']['tile']))
                           for n in nets], 0)                                                          # swapped
            Psw.append(psw)
        p = np.concatenate(Ps)
        th = fitj['rows'][name]['thresholds']
        cur = apply_thresholds(p, Y_, th)
        raw_eq = raw_at_coverage(F_, Y_, cur['yes']['coverage'], cur['no']['coverage'])
        tq = float(np.quantile(p[~Y_], 0.9))
        res.update(auc=CE.auc_float(p, Y_), recall_fpr10=float((p[Y_] >= tq).mean()), curated=cur,
                   raw_at_equal_coverage=raw_eq)
        # hallucination controls
        sw_in = float((R_ >= fpr_t).mean())
        sw_out = float(np.mean(np.concatenate([psw_[m_all[s][0]] for psw_, s in zip(Psw, vw)]) >= 0.5))
        bl_in, bl_out = [], []
        for s, y, x in blank_tiles:
            w = vw[s]
            sl = (slice(y, y + 128), slice(x, x + 128))
            pv = np.load(C.exp_dir(c) / 'eval' / f'val_{name}_{s}.npy')[sl].astype(np.float32)
            mm = w['mask'][sl]
            bl_in.append(float((w['fwd'][sl][mm] >= fpr_t).mean()))
            bl_out.append(float((pv[mm] >= 0.5).mean()))
        noise = hallucination_noise(c, nets, arm, dev, rng)
        res['controls'] = dict(swapped=dict(input_share=sw_in, output_share=sw_out, passed=sw_out <= sw_in),
                               blank_tiles=dict(tiles=len(blank_tiles), input_share=float(np.mean(bl_in)) if bl_in else None,
                                                output_share=float(np.mean(bl_out)) if bl_out else None,
                                                passed=(np.mean(bl_out) <= np.mean(bl_in)) if bl_in else None),
                               pure_noise=dict(noise, passed=noise['output_share'] <= float(ec['noise_output_share_max'])
                                               and noise['output_share'] <= max(noise['input_share'], 1e-9)))
        y_ok = cur['yes']['precision'] is not None and cur['yes']['precision'] >= float(ec['precision_yes'])
        n_ok = cur['no']['precision'] is not None and cur['no']['precision'] >= float(ec['precision_no'])
        beats = (raw_eq.get('yes_precision') is None or (cur['yes']['precision'] or 0) > raw_eq['yes_precision']) and \
            (raw_eq.get('no_precision') is None or (cur['no']['precision'] or 0) > raw_eq['no_precision'])
        ctrl = all(v['passed'] in (True, None) for v in res['controls'].values())
        res['bars'] = dict(precision_yes=y_ok, precision_no=n_ok, beats_raw_at_equal_coverage=beats, controls=ctrl,
                           all=bool(y_ok and n_ok and beats and ctrl))
        out['models'][name] = res
        C.log(f"{name}: val AUC {res['auc']:.4f} (raw {out['raw_readerv2']['auc']:.4f}); yes {cur['yes']} no "
              f"{cur['no']}; raw at equal coverage {raw_eq}; controls {res['controls']}; bars {res['bars']}")
        del model, nets
    ts = C.exp_dir(c) / 'eval' / 'twosample.json'
    out['twosample'] = C.read_json(ts) if ts.exists() else None
    out['chosen_on_fit'] = fitj.get('chosen')
    C.write_json(C.exp_dir(c) / 'eval' / 'report.json', out)
    panels(c, vw, out)


def panels(c, vw, out):
    """Validation strips: raw fwd | rev | each model | clean, on the window's densest-ink stretch."""
    s = next(iter(vw))
    w = vw[s]
    H, W = w['g'].shape
    col = np.convolve(w['g'].mean(0), np.ones(1500) / 1500, mode='same')
    x0 = int(max(0, min(W - 1500, np.argmax(col) - 750)))
    sl = (slice(0, H), slice(x0, x0 + 1500))
    rows = [w['fwd'][sl], w['rev'][sl]]
    for name in out['models']:
        p = np.load(C.exp_dir(c) / 'eval' / f'val_{name}_{s}.npy')[sl].astype(np.float32)
        rows.append(p)
    rows.append(w['g'][sl])
    C.preview(C.exp_dir(c) / 'eval' / f'val_strip_{s}.png', np.concatenate(rows, 0), 6000, 9000)


# --------------------------------------------------------------------------------------------------- selftest
def selftest():
    ok = 0
    rng = np.random.default_rng(0)
    y = rng.random(20000) < 0.2
    p = np.where(y, rng.uniform(0.4, 1.0, 20000), rng.uniform(0.0, 0.6, 20000))
    th = pick_thresholds(p, y, 0.9, 0.97)
    a = apply_thresholds(p, y, th)
    assert a['yes']['precision'] >= 0.9 - 1e-9 and a['no']['precision'] >= 0.97 - 1e-9
    assert abs(a['yes']['coverage'] - th['cov_yes']) < 1e-9
    # p > 0.6 is pure ink, p < 0.4 pure not ink: thresholds land near there
    assert th['t_yes'] <= 0.62 and th['t_no'] >= 0.38, th
    ok += 1
    r = raw_at_coverage(p, y, 0.1, 0.5)
    assert r['yes_precision'] == 1.0 and r['no_precision'] > 0.97
    ok += 1
    # tiled inference covers the window and respects the mask (stub model: sigmoid of the fwd channel)
    import torch

    class Stub(torch.nn.Module):
        def forward(self, x):
            return x[:, 0] * 0 + 2.0
    m = np.ones((300, 500), bool)
    m[:, :50] = False
    out = infer(Stub(), 'A', np.zeros((300, 500), np.float32), None, m, torch.device('cpu'), tile=128, stride=64)
    assert out.shape == (300, 500) and np.allclose(out[:, :50], 0) and np.allclose(out[:, 60:], 1 / (1 + np.exp(-2)), atol=1e-5)
    ok += 1
    print(f'inkdn_eval selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['twosample', 'fit', 'validate', 'selftest'])
    a = ap.parse_args()
    dict(twosample=stage_twosample, fit=stage_fit, validate=stage_validate, selftest=selftest)[a.stage]()


if __name__ == '__main__':
    main()
