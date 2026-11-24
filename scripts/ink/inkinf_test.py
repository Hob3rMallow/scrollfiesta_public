"""Tests of scripts/ink/inkinf.py (stroke influence for the ink fine-tunes; docs/inkaudit.md).

selftest  unit tests, CPU, synthetic data and a toy model with the koine model's interface (model.model.network.
          task_heads['ink'], (B, 1, 17, H, W) -> (B, 1, H, W) logits):
  U1  eta_eff == torch SGD (Nesterov, weight decay, varying lr, skipped steps): the displacement decomposition
  U2  pixel runs encode / decode round trip, malformed runs refused
  U3  make_plan + batch_arrays == readerv2_annotate.sample_batch, bit for bit, every step
  U4  source parts on a replayed synthetic region: painted ink / not ink, overpaint, erase, unsure, rings owned by
      the nearest ink stroke (brute force)
  U5  build_windows == readerv2_annotate.training_windows on a synthetic workspace with a held-out piece
  U6  head decomposition: sum over sources of c_i [phi_i; 1] == autograd's head gradient; per source == explicit
  U7  JVP decomposition: sum_i c_i <dz_i/dtheta, v> == <v, g>; per source == explicit per-source gradients
  U8  replay invariants on a toy fine-tune (clipping active, weight decay): head rollback vectors sum to h_T - h_0;
      TracIn (constant v) sums to <v, theta_T - theta_0>; Remark 3.3 per-step identities; closure vs the real
      change shrinks with the learning rate
  U9  last-layer influence function == exact leave-one-group-out retraining on a convex head problem
  U10 the mark's value through query_pass == readerv2_annotate.predict_crop over two fragments; head-feature value
      and gradient == the network's
  U11 protocol: request validation, atomic writes, status, result ordering for fp / fn, contract fields
  U12 planted influence: a stroke that labels the marked texture as ink is the top fp culprit in all three engines
  U13 an aliased model (modules registered twice, as koine's all_modules): the JVP leaves every parameter in place
      and exact; a TracIn replay on it keeps the identity and trains every parameter
  U14 a mark on an exemplar pack (its own zarr, outside workspace.json) reads like predict() on that zarr
  U15 leave-one-out: the exemplar's footprint on the sheet grid, the snapshot masks cleared by the trainer's box rule,
      the receipt's hold_out_zones in zones_of

ftest <name> <args>: functional tests on real runs (GPU; evidence in output/ink_influence_20261008/ftest_*):
  windows <run>        rebuilt windows == training_windows byte for byte; plan == sample_batch for all 400 steps
  replay <run>         the replay vs the run's own model; head decomposition error per step
  closure <run> [n]    tracin with refresh 1 on n automatic marks: closure, Remark 3.3 correlation
  counterfactual <run> [n] [k]  top-k culprits removed and retrained vs k random strokes removed
  mislabel <run> [frac]  strokes flipped ink <-> not ink; self-influence recovers them (TracIn paper Section 4.1)
  explain <run> [n]    an end-to-end request on automatic marks; result files checked against the contract
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import inkinf as I  # noqa: E402
import selftest_scratch as ST

R, F = I.R, I.F


# ------------------------------------------------------------------------------------------------- toy model
def toy_model(seed=0, alias=False):
    """alias: dw and norm registered a second time under all_modules, as koine's ConvDropoutNormReLU does (264
    parameters under 508 names in G12k) -- the structure torch.func.functional_call fails to restore."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv3d(1, 2, 3, padding=1)
            self.mix = nn.Conv2d(2 * R.Z_DEPTH, 32, 1)
            self.dw = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.norm = nn.InstanceNorm2d(32, affine=True)
            self.act = nn.LeakyReLU(0.01)
            self.task_heads = nn.ModuleDict({'ink': nn.Conv2d(32, 1, 1)})
            if alias:
                self.all_modules = nn.Sequential(self.dw, self.norm)

        def forward(self, x):
            b, _, d, hh, ww = x.shape
            h = self.act(self.stem(x)).reshape(b, 2 * d, hh, ww)
            h = self.act(self.norm(self.dw(self.act(self.mix(h)))))
            return self.task_heads['ink'](h)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = Net()

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Holder()

        def forward(self, x):
            return self.model.network(x)

    torch.manual_seed(seed)
    m = Wrap()
    with torch.no_grad():
        m.model.network.task_heads['ink'].weight.mul_(4.0)
    return m


@contextlib.contextmanager
def patched(mod, **kw):
    old = {k: getattr(mod, k) for k in kw}
    for k, v in kw.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)) /
                 max(np.linalg.norm(np.asarray(b, np.float64)), 1e-30))


# ------------------------------------------------------------------------------------------------------ U1
def u1_eta_eff():
    import torch
    rng = np.random.default_rng(1)
    for trial in range(4):
        T, mu, wd = 37, 0.9, 3e-3
        lrs = rng.uniform(1e-3, 5e-2, T)
        taken = rng.random(T) > (0.0 if trial == 0 else 0.15)
        p = torch.nn.Parameter(torch.tensor(rng.normal(size=20), dtype=torch.float64))
        opt = torch.optim.SGD([p], lr=0.1, momentum=mu, nesterov=True, weight_decay=wd)
        p0 = p.detach().clone()
        d_list = []
        for t in range(T):
            g = torch.tensor(rng.normal(size=20))
            if not taken[t]:
                d_list.append(None)
                continue
            for gr in opt.param_groups:
                gr['lr'] = float(lrs[t])
            d_list.append((g + wd * p.detach()).clone())
            p.grad = g.clone()
            opt.step()
        eta = I.eta_eff(lrs, mu, taken)
        recon = -sum(eta[t] * d_list[t] for t in range(T) if taken[t])
        err = rel((p.detach() - p0).numpy(), recon.numpy())
        check(err < 1e-12, f'U1 trial {trial}: eta_eff displacement rel err {err:.2e}')
        check(all(eta[t] == 0 for t in range(T) if not taken[t]), 'U1: a skipped step has eta 0')
    return 'eta_eff == torch SGD (Nesterov, wd, skips) to 1e-12'


# ------------------------------------------------------------------------------------------------------ U2
def u2_runs():
    rng = np.random.default_rng(2)
    for _ in range(20):
        m = rng.random((30, 50)) < rng.uniform(0.05, 0.6)
        ys, xs = np.nonzero(m)
        pts = I.runs_from_pixels(ys, xs)
        y2, x2 = I.pixels_from_runs(pts)
        m2 = np.zeros_like(m)
        m2[y2, x2] = True
        check((m == m2).all(), 'U2: round trip')
        check(len(y2) == m.sum(), 'U2: no duplicates')
    check(I.runs_from_pixels([], []) == [], 'U2: empty')
    check(I.runs_from_pixels([3, 3, 3], [5, 5, 6]) == [[5, 3], [6, 3]], 'U2: duplicates collapse')
    for bad in ([[0, 0]], [[0, 1], [3, 2]], [[5, 1], [3, 1]]):
        try:
            I.pixels_from_runs(bad)
        except ValueError:
            continue
        raise AssertionError(f'U2: malformed runs accepted: {bad}')
    return 'pixel runs round trip; malformed refused'


# ------------------------------------------------------------------------------------------------------ U3
def synth_windows(rng, n=4):
    wins, srcs = [], []
    for i in range(n):
        hh, ww = int(rng.integers(90, 400)), int(rng.integers(90, 400))
        vol = rng.integers(0, 255, (21, hh, ww), dtype=np.uint8)
        lab = np.full((hh, ww), -1, np.int8)
        k = rng.random((hh, ww))
        lab[k < 0.05] = 1
        lab[(k >= 0.05) & (k < 0.2)] = 0
        sy, sx = np.nonzero(lab >= 0)
        val = lab[sy, sx]
        w = R.Window(vol, 0, hh, 0, ww, sy, sx, val)
        src = np.where(lab >= 0, rng.integers(0, 50, (hh, ww)) * 2 + (lab == 0), I.IGNORE).astype(np.int64)
        wins.append(w)
        srcs.append(src)
    return wins, srcs


def u3_plan():
    rng = np.random.default_rng(3)
    wins, srcs = synth_windows(rng)
    plan = I.make_plan(wins, steps=60, batch=R.BATCH)
    r2 = np.random.default_rng(R.SEED)
    for t in range(60):
        xa, ya = R.sample_batch(wins, r2)
        xb, yb, sb = I.batch_arrays(wins, srcs, plan[t])
        check(np.array_equal(xa, xb) and np.array_equal(ya, yb), f'U3: step {t} differs from sample_batch')
        check(np.array_equal(sb >= 0, yb >= 0), f'U3: step {t}: sources and labels disagree')
        # a source's part tells its label: odd ids were labelled background in synth_windows
        lab_from_src = np.where(sb >= 0, 1 - (sb % 2), -1)
        check(np.array_equal(lab_from_src, yb), f'U3: step {t}: turned sources do not follow the labels')
    return 'plan + batch_arrays == sample_batch for 60 steps (x, labels; sources turned with them)'


# ------------------------------------------------------------------------------------------------------ U4
def stroke_runs(y0, y1, x0, x1):
    pts = []
    for y in range(y0, y1):
        pts += [[x0, y], [x1 - 1, y]]
    return pts


def u4_sources():
    tmp = ST.make('inkinf_u4')
    try:
        name, shape = 'SYN_line01', (220, 640)
        edits = [
            dict(t='a', cls='letter', erase=False, radius=0, pts=stroke_runs(40, 52, 60, 120), view={}),     # 0
            dict(t='b', cls='letter', erase=False, radius=0, pts=stroke_runs(150, 160, 300, 380), view={}),  # 1
            dict(t='c', cls='notink', erase=False, radius=0, pts=stroke_runs(20, 120, 140, 260), view={}),   # 2
            dict(t='d', cls='unsure', erase=False, radius=0, pts=stroke_runs(170, 200, 500, 560), view={}),  # 3
            dict(t='e', cls='ink', erase=False, radius=0, pts=stroke_runs(45, 50, 100, 170), view={}),       # 4
            dict(t='f', cls='ink', erase=True, radius=0, pts=stroke_runs(150, 160, 360, 380), view={}),      # 5
            dict(t='g', cls='notink', erase=False, radius=0, pts=stroke_runs(140, 210, 420, 470), view={}),  # 6
        ]
        (tmp / f'{name}_edits.jsonl').write_text('\n'.join(json.dumps(e) for e in edits) + '\n', encoding='utf-8')
        cls, depth, stroke, ed = R.replay(tmp, name, shape)
        valid = np.ones(shape, bool)
        pos, neg, dep, comp, n = R.label_region(cls, depth, valid)
        src = I.Sources()
        ys, xs, val, part = I.region_sources(dict(pos=pos, neg=neg, stroke=stroke), ed, name, src)
        check(np.array_equal(val == 1, pos[ys, xs]), 'U4: values')
        check(len(ys) == int((pos | neg).sum()), 'U4: every labelled pixel has a source')
        rows = part // 2
        kinds = part % 2
        idx = np.array(src.index)[rows]
        m_p = kinds == I.PAINTED
        check(np.array_equal(idx[m_p], stroke[ys[m_p], xs[m_p]]), 'U4: painted parts = the last painter')
        # overpaint: stroke 4 repainted part of stroke 0 and runs into the not-ink stroke 2
        check(stroke[47, 110] == 4 and pos[47, 110], 'U4: overpaint')
        check(not pos[155, 370] and stroke[155, 370] == -1, 'U4: erase removed ink')
        check(not (pos | neg)[180, 520], 'U4: unsure is no label')
        # Ordinary ink can be closer, but only complete letters generated the ring.
        iy, ix = np.nonzero((cls == R.CLASSES['letter']) & valid)
        m_r = kinds == I.RING
        check(m_r.sum() > 1000, 'U4: rings exist')
        pick = np.random.default_rng(4).choice(np.nonzero(m_r)[0], 300, replace=False)
        for i in pick:
            d2 = (iy - ys[i]) ** 2 + (ix - xs[i]) ** 2
            best = d2 == d2.min()
            owners = set(stroke[iy[best], ix[best]].tolist())
            check(int(idx[i]) in owners, f'U4: ring pixel ({ys[i]},{xs[i]}) owned by {idx[i]}, nearest ink {owners}')
        check(set(np.unique(idx[m_r]).tolist()) == {0, 1}, 'U4: only complete letters own current rings')
        old_edits = [dict(e, cls='ink') if e.get('cls') == 'letter' else e for e in ed]
        old_sources = I.Sources()
        _, _, _, old_parts = I.region_sources(dict(pos=pos, neg=neg, stroke=stroke), old_edits, name, old_sources)
        old_owners = np.array(old_sources.index)[old_parts[m_r] // 2]
        check(4 in old_owners, 'U4: historical all-ink rings still admit ordinary ink owners')
        painted_neg = neg[ys, xs] & m_p
        check(set(np.unique(idx[painted_neg]).tolist()) <= {2, 6}, 'U4: painted background = not-ink strokes')
    finally:
        if sys.exc_info()[0] is None:
            ST.remove(tmp)
    return 'sources: painted (last painter), overpaint, erase, unsure, rings to the nearest ink (brute force)'


# ------------------------------------------------------------------------------------------------------ U5
def synth_workspace(tmp, rng, with_zone=True):
    """A two-region workspace on one sheet: workspace.json, region packs, a zarr layer volume, a run dir with the
    labels npz and snapshot; returns (ws, run)."""
    import zarr
    ws = tmp / 'ws'
    (ws / 'regions').mkdir(parents=True)
    vol_path = tmp / 'layers.zarr'
    SH, SW = 900, 3000
    z = zarr.open(str(vol_path), mode='w', shape=(21, SH, SW), chunks=(21, 256, 256), dtype=np.uint8)
    base = rng.integers(20, 200, (21, SH, SW), dtype=np.uint8)
    base[:, :, 2600:2700] = 0                                 # an empty band: patches there are skipped
    z[:] = base
    regions = []
    frs_all = {
        'SYN_line01': [dict(piece=11, line=0, page=[0, 0, 0, 0], crop=[0, 0, 700, 300], source=[100, 50, 800, 350]),
                       dict(piece=12, line=0, page=[0, 0, 0, 0], crop=[700, 0, 1400, 300],
                            source=[1200, 400, 1900, 700])],
        'SYN_line02': [dict(piece=13, line=1, page=[0, 0, 0, 0], crop=[0, 0, 900, 260],
                            source=[2000, 100, 2900, 360])],
    }
    labels, edits_all = {}, {}
    run_dir = ws / 'finetune' / 'r01'
    (run_dir / 'labels_snapshot').mkdir(parents=True)
    summary = dict(regions={}, no_train_areas=[], scrolls={})
    for name, frs in frs_all.items():
        w, h = max(f['crop'][2] for f in frs), max(f['crop'][3] for f in frs)
        d = ws / 'regions' / name
        d.mkdir()
        from PIL import Image
        valid = np.ones((h, w), bool)
        valid[:, 690:705] = False
        Image.fromarray((valid * 255).astype(np.uint8)).save(d / 'valid.png')
        rj = dict(name=name, box='SYNBOX', scroll='SYN', sheet='SYNSHEET', width=w, height=h, depth=21, centre=10,
                  zarr=str(vol_path / ''), fragments=frs, page_box=[0, 0, w, h])
        (d / 'region.json').write_text(json.dumps(rj), encoding='utf-8')
        regions.append(dict(name=name, dir=f'regions/{name}', width=w, height=h, scroll='SYN', box='SYNBOX',
                            sheet='SYNSHEET'))
        edits = []
        for k in range(14):
            y0 = int(rng.integers(5, h - 40))
            x0 = int(rng.integers(5, w - 90))
            cls = 'ink' if k % 3 else 'notink'
            edits.append(dict(t=f'{name}-{k}', cls=cls, erase=False, radius=0,
                              pts=stroke_runs(y0, y0 + int(rng.integers(6, 30)), x0, x0 + int(rng.integers(20, 80))),
                              view=dict(overlay='@base')))
        (run_dir / 'labels_snapshot' / f'{name}_edits.jsonl').write_text(
            '\n'.join(json.dumps(e) for e in edits) + '\n', encoding='utf-8')
        cls_, depth, stroke, ed = R.replay(run_dir / 'labels_snapshot', name, (h, w))
        pos, neg, dep, comp, n = R.label_region(cls_, depth, valid)
        site = np.where(pos | neg, comp, 0).astype(np.int16)
        np.savez_compressed(run_dir / f'labels_{name}.npz', pos=pos, neg=neg, depth=dep, site=site, stroke=stroke,
                            aoi=np.ones_like(pos))
        labels[name] = dict(pos=pos, neg=neg, depth=dep, site=site, stroke=stroke)
        edits_all[name] = ed
        summary['regions'][name] = dict(scroll='SYN', verify_rects=None)
    zone = [dict(name='held', scroll='SYN', box='SYNBOX', pieces=[12])] if with_zone else []
    summary['no_train_areas'] = zone
    (ws / 'workspace.json').write_text(json.dumps(dict(regions=regions, no_train_areas=zone)), encoding='utf-8')
    (run_dir / 'labels.json').write_text(json.dumps(summary), encoding='utf-8')
    (run_dir / 'recipe.json').write_text(json.dumps(dict(recipe='anchored')), encoding='utf-8')
    regs = {r['name']: r for r in R.ws_regions(ws)}
    run = I.Run(ws=ws, name='r01', dir=run_dir, scroll='SYN', regions=regs, names=list(frs_all), summary=summary,
                receipt={}, recipe='anchored', anchor=1.0, base_ckpt=None, model_path=None, edits=edits_all)
    return ws, run, labels


def u5_windows():
    tmp = ST.make('inkinf_u5')
    try:
        rng = np.random.default_rng(5)
        ws, run, labels = synth_workspace(tmp, rng)
        src = I.Sources()
        pix = I.labelled_pixels(run, src)
        wins, srcs = I.build_windows(run, pix)
        ref = R.training_windows(ws, labels, 'all', 'SYN')
        check(len(wins) == len(ref), f'U5: {len(wins)} windows vs training_windows {len(ref)}')
        for a, b in zip(wins, ref):
            check((a.r0, a.c0) == (b.r0, b.c0) and a.vol.shape == b.vol.shape, 'U5: window extents')
            check(np.array_equal(np.asarray(a.vol), np.asarray(b.vol)), 'U5: window volume bytes')
            check(np.array_equal(a.lab, b.lab), 'U5: window labels')
            check(np.array_equal(a.pos, b.pos) and np.array_equal(a.neg, b.neg), 'U5: pos / neg lists')
        blanked = sum(int((w.vol == 0).all(axis=0).sum()) for w in ref)
        check(blanked > 0, 'U5: the held-out piece blanked something (zone exercised)')
        # the same zones given explicitly (the ledger's held-out candidate + piece) == the trainer's own
        zones = I.zones_of(run)
        summ = run.summary
        run.summary = dict(summ, no_train_areas=[])
        wins2, _ = I.build_windows(run, pix, zones=zones)
        run.summary = summ
        check(len(wins2) == len(ref) and all(np.array_equal(np.asarray(a.vol), np.asarray(b.vol)) and np.array_equal(a.lab, b.lab)
                                             for a, b in zip(wins2, ref)), 'U5: explicit zones == the trainer\'s held-out pieces')
        receipt = dict(windows=[dict(shape=list(w.vol.shape), ink=len(w.pos), background=len(w.neg)) for w in ref])
        I.check_windows(wins, receipt)
        bad = dict(windows=receipt['windows'][:-1])
        try:
            I.check_windows(wins, bad)
        except SystemExit:
            pass
        else:
            raise AssertionError('U5: a receipt mismatch was accepted')
    finally:
        if sys.exc_info()[0] is None:
            ST.remove(tmp)
    return f'build_windows == training_windows ({len(wins)} windows, a held-out piece blanked); receipt check'


def u16_bad_pixels():
    """U16 bad pixels (the annotator's bad layer, 2026-10-08): the run's labels carry a 'bad' mask (labels dropped
    there, as build_labels drops them); build_windows == training_windows byte for byte (the bad voxels zeroed and
    unlabelled after the held-out piece); a query's volume reads them as zero and a mark on them is left out."""
    tmp = ST.make('inkinf_u16')
    try:
        rng = np.random.default_rng(16)
        ws, run, labels = synth_workspace(tmp, rng)
        name = 'SYN_line01'
        h, w = labels[name]['pos'].shape
        bad = np.zeros((h, w), bool)
        bad[40:140, 100:400] = True                      # over labels and beside them, fragment 0
        bad[200:260, 900:1000] = True                    # inside the held-out piece (fragment 1)
        L = dict(np.load(run.dir / f'labels_{name}.npz'))
        check((L['pos'] | L['neg'])[bad].any(), 'U16: the bad block covers labels (exercised)')
        for k in ('pos', 'neg'):
            L[k] = L[k] & ~bad
        L['site'] = np.where(L['pos'] | L['neg'], L['site'], 0).astype(L['site'].dtype)
        L['bad'] = bad
        np.savez_compressed(run.dir / f'labels_{name}.npz', **L)
        labels[name] = {k: L[k] for k in ('pos', 'neg', 'depth', 'site', 'stroke', 'bad')}
        I._BAD.clear()
        src = I.Sources()
        pix = I.labelled_pixels(run, src)
        wins, _ = I.build_windows(run, pix)
        ref = R.training_windows(ws, labels, 'all', 'SYN')
        check(len(wins) == len(ref), f'U16: {len(wins)} windows vs training_windows {len(ref)}')
        for a, b in zip(wins, ref):
            check((a.r0, a.c0) == (b.r0, b.c0) and a.vol.shape == b.vol.shape, 'U16: window extents')
            check(np.array_equal(np.asarray(a.vol), np.asarray(b.vol)), 'U16: window volume bytes')
            check(np.array_equal(a.lab, b.lab) and np.array_equal(a.pos, b.pos) and np.array_equal(a.neg, b.neg),
                  'U16: window labels')
        by, bx = R.bad_source_pixels(run.regions[name]['fragments'], bad)
        hit = 0
        for b in ref:
            m = (by >= b.r0) & (by < b.r0 + b.vol.shape[1]) & (bx >= b.c0) & (bx < b.c0 + b.vol.shape[2])
            hit += int(m.sum())
            check(not np.asarray(b.vol)[:, by[m] - b.r0, bx[m] - b.c0].any(), 'U16: bad voxels zeroed')
        check(hit > 0, 'U16: a window holds bad pixels (exercised)')
        vols = {}
        v = I.region_volume(run, name)
        blk = v[:, 40 + 50:140 + 50, 100 + 100:400 + 100]               # fragment 0: source = crop + (100, 50)
        check(not np.asarray(blk).any(), 'U16: the query volume reads the bad pixels as zero')
        check(np.asarray(v[:, 0:40, 0:100]).any(), 'U16: and the rest as the volume')
        y0, y1, x0, x1 = 120, 160, 300, 500                                # half on bad pixels
        mark = dict(qid='q', region=name, kind='fp', pts=stroke_runs(y0, y1, x0, x1))
        q = I.build_query(run, mark, vols)
        n_bad = int(bad[y0:y1, x0:x1].sum())
        check(n_bad > 0 and len(q.ys) == (y1 - y0) * (x1 - x0) - n_bad,
              f'U16: a mark on bad pixels counts only the others ({len(q.ys)} of {(y1 - y0) * (x1 - x0)} px, {n_bad} bad)')
    finally:
        I._BAD.clear()
        if sys.exc_info()[0] is None:
            ST.remove(tmp)
    return f'bad pixels: build_windows == training_windows ({len(wins)} windows), query volume and marks'


# ------------------------------------------------------------------------------------------------------ U6/U7
def toy_batch(rng, B=3, n_parts=7):
    import torch
    xb = rng.integers(0, 255, (B, R.Z_DEPTH, R.PATCH, R.PATCH), dtype=np.uint8)
    xb[0, :, :20, :] = 0                                        # no signal: neither label nor anchor
    yb = np.full((B, R.PATCH, R.PATCH), -1, np.int8)
    k = rng.random((B, R.PATCH, R.PATCH))
    yb[k < 0.1] = 1
    yb[(k >= 0.1) & (k < 0.3)] = 0
    yb[0, :20, :] = -1
    sb = np.where(yb >= 0, rng.integers(0, n_parts, yb.shape) * 2 + (yb == 0), I.IGNORE).astype(np.int64)
    return xb, yb, sb, torch


def u6_u7_decompositions():
    import torch
    rng = np.random.default_rng(6)
    dev = torch.device('cpu')
    model, teacher = toy_model(1), toy_model(2)
    teacher.eval()
    xb, yb, sb, _ = toy_batch(rng)
    anchor_id = 999
    tap = I.HeadTap(model)
    x, lab, logits, loss, _ = I.loss_and_logits(model, teacher, 1.0, xb, yb, dev, amp=False)
    feat = tap.feat.detach()
    cap = {}
    logits.register_hook(lambda g: cap.__setitem__('g', g))
    model.zero_grad()
    loss.backward()
    c = cap['g'].float()
    ids = torch.from_numpy(I.batch_ids(xb, yb, sb, anchor_id).reshape(-1))
    phi1 = torch.cat([feat.float(), torch.ones_like(feat[:, :1])], 1)
    u, sums = I.group_sums(ids, (phi1 * c).permute(0, 2, 3, 1).reshape(-1, I.HEAD_DIM))
    head = I.head_module(model)
    hg = np.r_[head.weight.grad.double().numpy().ravel(), head.bias.grad.double().numpy().ravel()]
    e6 = rel(sums.sum(0).numpy(), hg)
    # fp32 sums in another order than autograd's: 1.59e-6 on a 2-vCPU CI runner (2026-10-25); the per-source
    # check below has always allowed 1e-5
    check(e6 < 1e-5, f'U6: head decomposition rel err {e6:.2e}')
    check(int(anchor_id) in u.tolist(), 'U6: the anchor is a source')
    ign = (I.batch_ids(xb, yb, sb, anchor_id) == I.IGNORE)
    check(float(c[:, 0][torch.from_numpy(ign)].abs().max()) == 0.0, 'U6: ignored pixels carry no gradient')
    # per source vs explicit autograd of sum_{i in k} c_i z_i
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    g_full = [p.grad.detach().clone() for p in params]
    pick = [int(v) for v in u[:4]] + [anchor_id]
    explicit = {}
    for k in pick:
        x2, _, lg2, _, _ = I.loss_and_logits(model, teacher, 1.0, xb, yb, dev, amp=False)
        mask = (ids == k).reshape(lg2[:, 0].shape).float()
        val = (lg2[:, 0] * c[:, 0].detach() * mask).sum()
        explicit[k] = torch.autograd.grad(val, params)
        hk = np.r_[explicit[k][-2].double().numpy().ravel(), explicit[k][-1].double().numpy().ravel()]
        row = int((u == k).nonzero()[0, 0])
        check(rel(sums[row].numpy(), hk) < 1e-5, f'U6: per-source head gradient of {k}')
    # U7: JVP along a random v
    v = [torch.randn_like(p) for p in params]
    dz = I.jvp_logits(model, x, v)
    r = (dz[:, 0].reshape(-1) * c[:, 0].reshape(-1))[:, None]
    u2, s2 = I.group_sums(ids, r)
    direct = float(sum((vi.double() * gi.double()).sum() for vi, gi in zip(v, g_full)))
    e7 = abs(float(s2.sum()) - direct) / abs(direct)
    check(e7 < 1e-4, f'U7: sum_i c_i D_i vs <v, g> (fp32 production path): rel err {e7:.2e}')
    for k in pick:
        exp_dot = float(sum((vi.double() * gi.double()).sum() for vi, gi in zip(v, explicit[k])))
        row = int((u2 == k).nonzero()[0, 0])
        check(abs(float(s2[row, 0]) - exp_dot) <= 1e-3 * max(abs(exp_dot), 1e-12) + 1e-9,
              f'U7: per-source JVP dot of {k} (fp32): {float(s2[row, 0]):.6e} vs {exp_dot:.6e}')
    tap.close()
    # the same identities in float64 (a double toy, a double loss of the same form): the algebra is exact, the fp32
    # path's ~1e-5 is rounding
    m64 = toy_model(1).double()
    tap64 = I.HeadTap(m64)
    x64 = x.detach().double()
    z64 = m64(x64)
    lab_t = torch.from_numpy(yb)
    msk = (lab_t >= 0).double()
    tgt = (lab_t == 1).double() * 0.5 + 0.25
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z64[:, 0], tgt, reduction='none')
    p64 = torch.sigmoid(z64[:, 0])
    loss64 = (bce * msk).sum() / msk.sum() + 1 - (2 * (p64 * (lab_t == 1).double() * msk).sum() + 1) / \
        ((p64 * msk).sum() + ((lab_t == 1).double() * msk).sum() + 1)
    c64 = torch.autograd.grad(loss64, z64, retain_graph=True)[0]
    params64 = list(m64.parameters())
    g64 = torch.autograd.grad(loss64, params64)
    feat64 = tap64.feat.detach()
    tap64.close()
    phi64 = torch.cat([feat64, torch.ones_like(feat64[:, :1])], 1)
    _, sums64 = I.group_sums(ids, (phi64 * c64).permute(0, 2, 3, 1).reshape(-1, I.HEAD_DIM))
    hg64 = np.r_[g64[-2].numpy().ravel(), g64[-1].numpy().ravel()]
    e6d = rel(sums64.sum(0).numpy(), hg64)
    check(e6d < 1e-12, f'U6 (float64): head decomposition rel err {e6d:.2e}')
    v64 = [torch.randn_like(p) for p in params64]
    dz64 = I.jvp_logits(m64, x64, v64)
    lhs = float((dz64[:, 0] * c64[:, 0]).sum())
    rhs = float(sum((vi * gi).sum() for vi, gi in zip(v64, g64)))
    e7d = abs(lhs - rhs) / abs(rhs)
    check(e7d < 1e-10, f'U7 (float64): sum_i c_i D_i vs <v, g>: rel err {e7d:.2e}')
    r64 = (dz64[:, 0].reshape(-1) * c64[:, 0].reshape(-1))[:, None]
    u64, s64 = I.group_sums(ids, r64)
    worst = 0.0
    for k in pick:
        z2 = m64(x64)
        mask = (ids == k).reshape(z2[:, 0].shape).double()
        gk = torch.autograd.grad((z2[:, 0] * c64[:, 0].detach() * mask).sum(), params64)
        exp_dot = float(sum((vi * gi).sum() for vi, gi in zip(v64, gk)))
        row = int((u64 == k).nonzero()[0, 0])
        worst = max(worst, abs(float(s64[row, 0]) - exp_dot) / max(abs(exp_dot), 1e-30))
    check(worst < 1e-10, f'U7 (float64): per-source JVP dots vs explicit per-source gradients: rel err {worst:.2e}')
    return (f'head decomposition rel err {e6:.1e} fp32 / {e6d:.1e} fp64; JVP decomposition {e7:.1e} fp32 / '
            f'{e7d:.1e} fp64; per-source == explicit gradients')


# ------------------------------------------------------------------------------------------------------ U8
def toy_setup(rng, n_win=3):
    wins, srcs = synth_windows(rng, n_win)
    n_rows = int(max(s.max() for s in srcs) // 2 + 1)
    src = I.Sources()
    for i in range(n_rows):
        src.row('SYN', i)
    return wins, srcs, src


def toy_query(rng, block=None):
    """A mark of 24 x 24 px at the centre of one 128 px patch: value = mean of the blended map there."""
    if block is None:
        block = rng.integers(0, 255, (21, R.PATCH, R.PATCH), dtype=np.uint8)
    yy, xx = np.mgrid[52:76, 52:76]
    sy, sx = yy.ravel(), xx.ravel()
    coef = np.ones((1, sy.size)) / sy.size
    g = I.QGroup(ya=0, xa=0, block=block, patches=[(0, 0)], sy=sy, sx=sx, coef=coef)
    return I.Query(qid='q', region='SYN', kind='fp', ys=sy, xs=sx, groups=[g], px_marked=sy.size)


def toy_run():
    return I.Run(ws=Path('.'), name='toy', dir=Path('.'), scroll='SYN', regions={}, names=[], summary={},
                 receipt={}, recipe='anchored', anchor=1.0, base_ckpt=None, model_path=None)


def u8_replay():
    import torch
    rng = np.random.default_rng(8)
    dev = torch.device('cpu')
    wins, srcs, src = toy_setup(rng)
    q = toy_query(rng)
    run = toy_run()
    out = {}
    for lr in (0.02, 0.005):
        with patched(R, STEPS=24, WARMUP=3, LR=lr, CLIP=0.27, BATCH=4):
            plan = I.make_plan(wins, steps=24, batch=4)
            # constant v (refresh past the end): exact identities
            rep = I.replay(run, wins, srcs, plan, src, dev, queries=[q], tracin=True, refresh=10 ** 6,
                           model_factory=lambda: toy_model(3), step_values=True)
            n_ids = 2 * src.n + 1
            U, U_wd = I.rollback_vectors(rep, n_ids)
            e_rb = rel(U.sum(0) + U_wd, rep.hT - rep.h0)
            check(e_rb < 1e-5, f'U8 lr {lr}: head rollback vectors do not sum to h_T - h_0 (rel {e_rb:.2e})')
            check(min(rep.clip) < 1.0, f'U8: clipping inactive: {np.round(rep.clip, 3)}')
            out[f'clipped_{lr}'] = int(sum(c_ < 1.0 for c_ in rep.clip))
            per, wd = I.tracin_scores(rep, 0, n_ids)
            # <v, theta_T - theta_0> with v at theta_0
            m0 = toy_model(3)
            v = I.query_pass(m0, q, dev, grad=True)['grads']
            dth = [p.detach().double() - p0.detach().double() for p, p0 in zip(rep.model.parameters(),
                                                                                 m0.parameters())]
            inner = float(sum((vi.double() * d).sum() for vi, d in zip(v, dth)))
            e_tr = abs(per.sum() + wd - inner) / abs(inner)
            check(e_tr < 1e-4, f'U8 lr {lr}: TracIn total {per.sum() + wd:.6e} vs <v, dtheta> {inner:.6e} '
                               f'(rel {e_tr:.2e})')
            fo = np.array([f[0] for f in rep.tr_first_order])
            e_fo = abs(fo.sum() - inner) / abs(inner)
            check(e_fo < 1e-4, f'U8 lr {lr}: Remark 3.3 steps sum {fo.sum():.6e} vs <v, dtheta> {inner:.6e}')
            dirs = np.array([d[0] for d in rep.tr_direct])
            e_dir = float(np.max(np.abs(dirs[:, 0] - dirs[:, 1])) / np.max(np.abs(dirs[:, 1])))
            check(e_dir < 1e-4, f'U8: per-step JVP decomposition err / max |<v, g_t>| {e_dir:.2e}')
            sv = np.array([s[0] for s in rep.step_values])
            actual = sv[-1] - sv[0]
            out[lr] = abs(actual - inner) / abs(actual)
            # refresh every step: Remark 3.3 per-step agreement
            rep1 = I.replay(run, wins, srcs, plan, src, dev, queries=[q], tracin=True, refresh=1,
                            model_factory=lambda: toy_model(3), step_values=True)
            sv1 = np.array([s[0] for s in rep1.step_values])
            fo1 = np.array([f[0] for f in rep1.tr_first_order])
            corr = float(np.corrcoef(np.diff(sv1), fo1)[0, 1])
            check(corr > 0.95, f'U8 lr {lr}: Remark 3.3 per-step Pearson {corr:.3f}')
            per1, wd1 = I.tracin_scores(rep1, 0, n_ids)
            check(abs(per1.sum() + wd1 - fo1.sum()) < max(1e-7, abs(fo1.sum()) * 2e-5),
                  f'U8: refreshed query momentum is not conserved: {per1.sum() + wd1} vs {fo1.sum()}')
            out[f'refresh1_{lr}'] = abs((per1.sum() + wd1) - (sv1[-1] - sv1[0])) / abs(sv1[-1] - sv1[0])
            out[f'corr_{lr}'] = corr
    check(out[0.005] < out[0.02], f'U8: closure residual should shrink with the learning rate: {out}')
    check(out['refresh1_0.005'] < 0.05, f'U8: closure with refresh 1 at lr .005: {out}')
    return (f'rollback closes h_T - h_0; TracIn == <v, dtheta> exactly; first-order residual {out[0.02]:.3f} '
            f'(lr .02) -> {out[0.005]:.3f} (lr .005), refresh 1: {out["refresh1_0.005"]:.3f}; Remark 3.3 '
            f'per-step r {out["corr_0.005"]:.3f}')


# ------------------------------------------------------------------------------------------------------ U9
def u9_influence_function():
    rng = np.random.default_rng(9)
    n, d, groups, lam = 600, 32, 60, 0.5
    Phi = rng.normal(size=(n, d))
    w_true = rng.normal(size=d) * 0.7
    y = (rng.random(n) < 1 / (1 + np.exp(-(Phi @ w_true)))).astype(float)
    gid = np.repeat(np.arange(groups), n // groups)
    X = np.c_[Phi, np.ones(n)]

    def fit(keep):
        h = np.zeros(d + 1)
        for _ in range(60):
            s = 1 / (1 + np.exp(-(X[keep] @ h)))
            g = X[keep].T @ (s - y[keep]) + lam * h
            Hm = (X[keep] * (s * (1 - s))[:, None]).T @ X[keep] + lam * np.eye(d + 1)
            h -= np.linalg.solve(Hm, g)
        return h
    hh = fit(np.ones(n, bool))
    s = 1 / (1 + np.exp(-(X @ hh)))
    G = np.zeros((groups, d + 1))
    np.add.at(G, gid, X * (s - y)[:, None])
    Hm = (X * (s * (1 - s))[:, None]).T @ X + lam * np.eye(d + 1)
    xq = rng.normal(size=d)
    zq = xq @ hh[:-1] + hh[-1]
    vq = 1 / (1 + np.exp(-zq))
    gq = np.r_[xq, 1.0] * vq * (1 - vq)
    score = I.if_scores(dict(H=Hm, G=G), gq, damping=0.0)
    actual = []
    for k in range(groups):
        h2 = fit(gid != k)
        actual.append(1 / (1 + np.exp(-(xq @ h2[:-1] + h2[-1]))) - vq)
    actual = np.array(actual)
    r = float(np.corrcoef(-score, actual)[0, 1])
    check(r > 0.98, f'U9: IF vs leave-one-group-out Pearson {r:.4f}')
    check(np.mean(np.sign(-score) == np.sign(actual)) > 0.9, 'U9: sign agreement')
    return f'last-layer IF vs exact leave-one-group-out: Pearson {r:.4f}'


# ------------------------------------------------------------------------------------------------------ U10
def u10_query():
    import torch
    tmp = ST.make('inkinf_u10')
    try:
        rng = np.random.default_rng(10)
        ws, run, _ = synth_workspace(tmp, rng, with_zone=False)
        dev = torch.device('cpu')
        model = toy_model(4)
        model.eval()
        name = 'SYN_line01'
        reg = run.regions[name]
        # a mark across both fragments (crop x 660..740, the invalid band 690..705 inside it)
        ys, xs = np.mgrid[100:130, 660:740]
        m = dict(qid='u10', region=name, kind='fp', pts=I.runs_from_pixels(ys.ravel(), xs.ravel()))
        vols = {}
        q = I.build_query(run, m, vols)
        check(len(q.ys) == 30 * (80 - 15), f'U10: valid mark pixels {len(q.ys)}')
        check(len(q.groups) == 2, 'U10: two fragment groups')
        val = I.query_pass(model, q, dev)['value']
        vol = R.open_volume(reg)
        full = R.predict_crop(model, vol, reg['fragments'], [0, 0, reg['width'], reg['height']], dev)
        ref = float(full[q.ys, q.xs].astype(np.float64).mean())
        check(abs(val - ref) < 1e-6, f'U10: query value {val:.8f} vs predict_crop {ref:.8f}')
        r_ = I.query_pass(model, q, dev, grad=True, head=True)
        hv = I.head_vector(model)
        hval = float(I.head_value(r_['Fq'], r_['aq'], hv)[0])
        check(abs(hval - val) < 1e-6, f'U10: head-feature value {hval:.8f} vs {val:.8f}')
        g_head = I.head_value_grad(r_['Fq'], r_['aq'], hv)
        head = I.head_module(model)
        ps = list(model.parameters())
        iw = [i for i, p in enumerate(ps) if p is head.weight][0]
        ib = [i for i, p in enumerate(ps) if p is head.bias][0]
        g_net = np.r_[r_['grads'][iw].double().numpy().ravel(), r_['grads'][ib].double().numpy().ravel()]
        e = rel(g_head, g_net)
        check(e < 1e-5, f'U10: head gradient from features vs autograd: rel {e:.2e}')
        # the value in one graph == the chunked accumulation
        q2 = I.query_pass(model, q, dev, grad=True, chunk=1)
        # one norm over all parameters (a conv bias in front of an InstanceNorm has an analytically zero gradient, so
        # per-tensor relative errors there compare two roundings of nothing)
        flat = lambda gs: np.concatenate([g_.double().numpy().ravel() for g_ in gs])
        e2 = rel(flat(q2['grads']), flat(r_['grads']))
        check(e2 < 1e-4, f'U10: chunked gradients differ (fp32) {e2:.2e}')
        check(abs(q2['value'] - r_['value']) < 1e-6, 'U10: chunked value differs')
        m64 = toy_model(4).double().eval()
        a64 = I.query_pass(m64, q, dev, grad=True, chunk=1)
        b64 = I.query_pass(m64, q, dev, grad=True, chunk=8)
        e64 = rel(flat(a64['grads']), flat(b64['grads']))
        check(e64 < 1e-10, f'U10: chunked gradients differ (fp64) {e64:.2e}')
        # a mark on the empty band: no patch -> value 0 there
        ys2, xs2 = np.mgrid[10:20, 600:620]
        m2 = dict(qid='u10b', region='SYN_line02', kind='fn', pts=I.runs_from_pixels(ys2.ravel(), xs2.ravel()))
        qb = I.build_query(run, m2, vols)
        reg2 = run.regions['SYN_line02']
        full2 = R.predict_crop(model, R.open_volume(reg2), reg2['fragments'], [0, 0, reg2['width'], reg2['height']],
                               dev)
        vb = I.query_pass(model, qb, dev)['value']
        check(abs(vb - float(full2[qb.ys, qb.xs].mean())) < 1e-6, 'U10: empty-band mark')
    finally:
        if sys.exc_info()[0] is None:
            ST.remove(tmp)
    return 'query value == predict_crop across 2 fragments + an invalid band; head features reproduce value and gradient'


# ------------------------------------------------------------------------------------------------------ U11
def u11_protocol():
    tmp = ST.make('inkinf_u11')
    try:
        (tmp / 'requests').mkdir()
        good = dict(format=I.REQUEST_FORMAT, id='a20261008T000000Z_0001', run='r01', scroll='SYN',
                    workspace=str(tmp), queries=[dict(qid='m1', region='X', kind='fp', pts=[[1, 2], [5, 2]])])
        p = tmp / 'requests' / 'a.json'
        I.write_json(p, good)
        check(not (tmp / 'requests' / 'a.json.tmp').exists(), 'U11: tmp left behind')
        q = I.read_request(p)
        check(q['engines'] == list(I.ENGINES) and q['top'] == 40, 'U11: defaults')
        for patch, why in ((dict(format='x'), 'format'), (dict(engines=['magic']), 'engine'),
                           (dict(queries=[dict(qid='m', region='X', kind='maybe', pts=[])]), 'kind'),
                           (dict(queries=[dict(qid='m', region='X', kind='fp', pts=[[0, 0]])]), 'runs'),
                           (dict(queries=[dict(qid='m', region='X', kind='fp', pts=[]),
                                          dict(qid='m', region='X', kind='fn', pts=[])]), 'dup'),
                           (dict(queries=[]), 'empty')):
            bad = dict(good, **patch)
            I.write_json(p, bad)
            try:
                I.read_request(p)
            except ValueError:
                continue
            raise AssertionError(f'U11: bad request accepted ({why})')
        st = I.Status(p, 'a20261008T000000Z_0001', job='7')
        st.set(stage='x', progress=0.5)
        sd = I.read_json(tmp / 'results' / 'a20261008T000000Z_0001.status.json')
        check(sd['state'] == 'running' and sd['progress'] == 0.5 and sd['job'] == '7', 'U11: status')
        # ordering: fp -> positive scores toward the error; fn -> negative
        src = I.Sources()
        for i in range(6):
            src.row('X', i)
        run = toy_run()
        run.edits = {'X': [dict(t=f't{i}', cls='ink' if i % 2 else 'notink', view=dict(overlay='@base'))
                           for i in range(6)]}
        run.dir = tmp
        stroke = np.full((10, 10), -1, np.int32)
        pos = np.zeros((10, 10), bool)
        for i in range(6):
            stroke[i, :3] = i
            pos[i, :3] = True
        np.savez(tmp / 'labels_X.npz', stroke=stroke, pos=pos, neg=np.zeros_like(pos))
        tot = np.array([0.3, -0.2, 0.0, 0.5, -0.4, 0.1])
        qq = I.Query(qid='m1', region='X', kind='fp', ys=np.zeros(4, int), xs=np.zeros(4, int), groups=[])
        rec = I.query_record(run, src, qq, 'tracin', tot, tot, np.zeros(6), 0.01, -0.002, 0.4, 0.7, 3)
        check([s['index'] for s in rec['toward_error']] == [3, 0, 5], f'U11: fp toward {rec["toward_error"]}')
        check([s['index'] for s in rec['against_error']] == [4, 1], 'U11: fp against')
        check(abs(rec['explained'] - (0.3 + 0.008)) < 1e-12 and abs(rec['residual'] - (0.3 - 0.308)) < 1e-12,
              'U11: explained / residual')
        check(rec['toward_error'][0]['runs'] == [[0, 3], [2, 3]] and rec['toward_error'][0]['bbox'] == [0, 3, 3, 4],
              'U11: footprint runs / bbox')
        qq.kind = 'fn'
        rec = I.query_record(run, src, qq, 'tracin', tot, tot, np.zeros(6), 0.0, 0.0, 0.4, 0.7, 3)
        check([s['index'] for s in rec['toward_error']] == [4, 1], 'U11: fn toward')
        check(rec['totals']['strokes_toward_error'] < 0 < rec['totals']['strokes_against_error'], 'U11: fn totals')
        for k in ('rank', 'region', 'index', 't', 'cls', 'overlay', 'px', 'bbox', 'score', 'parts', 'runs'):
            check(k in rec['toward_error'][0], f'U11: source field {k}')
        doc = I.result_doc(dict(id='a'), run, 'tracin', 'n', [rec])
        for k in ('format', 'request', 'engine', 'run', 'scroll', 'model', 'units', 'engine_note', 'queries'):
            check(k in doc, f'U11: result field {k}')
    finally:
        if sys.exc_info()[0] is None:
            ST.remove(tmp)
    return 'request validation (6 refusals), atomic writes, status, fp/fn ordering, contract fields'


# ------------------------------------------------------------------------------------------------------ U12
def u12_planted():
    """Stroke 0 labels a distinctive texture as INK; the mark (an fp) sits on the same texture. Every engine must put
    stroke 0 at the top of 'toward the error'."""
    import torch
    rng = np.random.default_rng(12)
    dev = torch.device('cpu')
    texture = (128 + 100 * np.sin(np.arange(R.PATCH)[None, :] / 2.0) * np.cos(np.arange(R.PATCH)[:, None] / 3.0))
    texture = np.clip(texture, 0, 255).astype(np.uint8)
    wins, srcs = [], []
    for i in range(3):
        hh, ww = 200, 200
        vol = rng.integers(60, 120, (21, hh, ww), dtype=np.uint8)
        lab = np.full((hh, ww), -1, np.int8)
        src = np.full((hh, ww), I.IGNORE, np.int64)
        if i == 0:
            vol[:, 36:164, 36:164] = texture[None]
            lab[60:140, 60:140] = 1
            src[60:140, 60:140] = 0 * 2 + I.PAINTED                        # stroke 0
            lab[0:30, :] = 0
            src[0:30, :] = 1 * 2 + I.PAINTED                               # stroke 1 (not ink, plain papyrus)
        else:
            k = rng.random((hh, ww))
            lab[k < 0.1] = 1
            lab[(k >= 0.1) & (k < 0.4)] = 0
            src[lab >= 0] = (2 + i) * 2 + I.PAINTED                         # strokes 2, 3
        sy, sx = np.nonzero(lab >= 0)
        wins.append(R.Window(vol, 0, hh, 0, ww, sy, sx, lab[sy, sx]))
        srcs.append(src)
    src_t = I.Sources()
    for i in range(4):
        src_t.row('SYN', i)
    block = rng.integers(60, 120, (21, R.PATCH, R.PATCH), dtype=np.uint8)
    block[:] = texture[None]
    q = toy_query(rng, block)
    run = toy_run()
    n_ids = 2 * src_t.n + 1
    with patched(R, STEPS=30, WARMUP=3, LR=0.02, CLIP=1.0, BATCH=4):
        plan = I.make_plan(wins, steps=30, batch=4)
        rep = I.replay(run, wins, srcs, plan, src_t, dev, queries=[q], tracin=True, refresh=5,
                       model_factory=lambda: toy_model(5))
        per, wd = I.tracin_scores(rep, 0, n_ids)
        tr_tot = I.stroke_scores_from_ids(per, src_t)[0]
        U, U_wd = I.rollback_vectors(rep, n_ids)
        rq = I.query_pass(rep.model, q, dev, head=True)
        rows = U[0:2 * src_t.n:2] + U[1:2 * src_t.n:2]
        vT = float(I.head_value(rq['Fq'], rq['aq'], rep.hT)[0])
        rb_tot = vT - I.head_value(rq['Fq'], rq['aq'], rep.hT[None] - rows)
        hp = I.head_pass(run, wins, srcs, plan, src_t, dev, rep.model, teacher=toy_model(5))
        gq = I.head_value_grad(rq['Fq'], rq['aq'], rep.hT)
        if_tot = I.stroke_scores_from_ids(I.if_scores(hp, gq), src_t)[0]
    for name, tot in (('tracin', tr_tot), ('rollback', rb_tot), ('lastlayer', if_tot)):
        check(int(np.argmax(tot)) == 0 and tot[0] > 0, f'U12: {name} scores {np.round(tot, 5)}: stroke 0 not the top '
                                                         'fp culprit')
    return (f'planted ink stroke = top fp culprit in tracin {tr_tot[0]:.4f}, rollback {rb_tot[0]:.4f}, '
            f'lastlayer {if_tot[0]:.4f}')


# ------------------------------------------------------------------------------------------------------ U13
def u13_aliased_model():
    """The real model's structure: modules registered twice. jvp_logits must leave every parameter (every name)
    exactly as it found it, stay exact, and a TracIn replay must keep its identities on such a model."""
    import torch
    rng = np.random.default_rng(13)
    dev = torch.device('cpu')
    m = toy_model(21, alias=True)
    n_unique = len(list(m.parameters()))
    n_names = len(list(m.named_parameters(remove_duplicate=False)))
    check(n_names > n_unique, 'U13: the toy has aliased parameters')
    fp0 = I.params_fingerprint(m)
    xb, yb, sb, _ = toy_batch(rng)
    x = F.robust_norm(torch.from_numpy(xb).float())[:, None]
    lab = torch.from_numpy(yb)
    z = F.logits_full(m, x)
    loss, _, _ = F.masked_loss(z.float(), lab)
    c = torch.autograd.grad(loss, z, retain_graph=True)[0]
    g = torch.autograd.grad(loss, list(m.parameters()))
    v = [torch.randn_like(p) for p in m.parameters()]
    for k in range(3):
        dz = I.jvp_logits(m, x, v)
        check(I.params_fingerprint(m) == fp0, f'U13: call {k}: jvp_logits changed the parameters')
        lhs = float((dz * c).sum())
        rhs = float(sum((vi.double() * gi.double()).sum() for vi, gi in zip(v, g)))
        check(abs(lhs - rhs) / abs(rhs) < 1e-4, f'U13: aliased JVP identity {lhs:.6e} vs {rhs:.6e}')
    m.zero_grad()
    F.masked_loss(F.logits_full(m, x).float(), lab)[0].backward()
    check(all(p.grad is not None for p in m.parameters()), 'U13: every parameter still trains after the JVPs')
    # the full replay path on the aliased model: constant v -> TracIn total == <v, dtheta>, and the model trains
    wins, srcs, src = toy_setup(rng)
    q = toy_query(rng)
    run = toy_run()
    with patched(R, STEPS=12, WARMUP=3, LR=0.02, CLIP=1.0, BATCH=4):
        plan = I.make_plan(wins, steps=12, batch=4)
        rep = I.replay(run, wins, srcs, plan, src, dev, queries=[q], tracin=True, refresh=10 ** 6,
                       model_factory=lambda: toy_model(22, alias=True))
        n_ids = 2 * src.n + 1
        per, wd = I.tracin_scores(rep, 0, n_ids)
        m0 = toy_model(22, alias=True)
        v0 = I.query_pass(m0, q, dev, grad=True)['grads']
        dth = [p.detach().double() - p0.detach().double() for p, p0 in zip(rep.model.parameters(), m0.parameters())]
        inner = float(sum((vi.double() * d).sum() for vi, d in zip(v0, dth)))
        check(abs(per.sum() + wd - inner) / abs(inner) < 1e-4, f'U13: aliased replay TracIn {per.sum() + wd:.6e} vs '
                                                                f'{inner:.6e}')
        moved = [float((p.detach() - p0.detach()).abs().max()) for p, p0 in zip(rep.model.parameters(), m0.parameters())]
        check(min(moved) > 0, 'U13: every parameter moved during the aliased replay')
    return f'aliased model ({n_unique} parameters under {n_names} names): JVP restores and stays exact; replay identity holds'


# ------------------------------------------------------------------------------------------------------ U14
def u14_exemplar():
    """A mark on an exemplar pack (make_exemplar.py: its own 21-layer zarr, one identity fragment, outside
    workspace.json) reads the best-quality value of predict() on that zarr."""
    import torch
    import zarr
    from PIL import Image
    tmp = ST.make('inkinf_u14')
    try:
        rng = np.random.default_rng(14)
        ws, run, _ = synth_workspace(tmp, rng, with_zone=False)
        ex = tmp / 'audit' / 'exemplars' / 'EXEMPLAR'
        ex.mkdir(parents=True)
        hh, ww = 300, 420
        zp = tmp / 'ex_l21.zarr'
        z = zarr.open(str(zp), mode='w', shape=(21, hh, ww), chunks=(21, 128, 128), dtype=np.uint8)
        vol = rng.integers(20, 220, (21, hh, ww), dtype=np.uint8)
        vol[:, :, :30] = 0
        z[:] = vol
        Image.fromarray(((vol.max(0) > 0) * 255).astype(np.uint8)).save(ex / 'valid.png')
        (ex / 'region.json').write_text(json.dumps(dict(
            name='EXEMPLAR', box='EXEMPLAR', scroll='SYN', sheet='SYNSHEET', width=ww, height=hh, depth=21, centre=10,
            zarr=str(zp), fragments=[dict(piece=1, line=0, page=[0, 0, ww, hh], crop=[0, 0, ww, hh], source=[0, 0, ww, hh])])))
        regs = I.exemplar_regions(tmp / 'audit' / 'exemplars')
        check(list(regs) == ['EXEMPLAR'] and regs['EXEMPLAR']['path'] == ex, 'U14: the pack is found')
        run.regions.update(regs)
        ys, xs = np.mgrid[100:140, 10:60]                   # straddles the empty band at x < 30
        m = dict(qid='u14', region='EXEMPLAR', kind='fp', pts=I.runs_from_pixels(ys.ravel(), xs.ravel()))
        q = I.build_query(run, m, {})
        check(len(q.ys) == 40 * 30, f'U14: valid mark px {len(q.ys)}')
        model = toy_model(14)
        model.eval()
        dev = torch.device('cpu')
        val = I.query_pass(model, q, dev)['value']
        full = R.predict(model, np.asarray(z[:]), 0, hh, 0, ww, dev)
        ref = float(full[q.ys, q.xs].astype(np.float64).mean())
        check(abs(val - ref) < 1e-6, f'U14: exemplar mark {val:.8f} vs predict on its zarr {ref:.8f}')
        try:
            I.build_query(run, dict(m, region='NOPE'), {})
        except SystemExit:
            pass
        else:
            raise AssertionError('U14: a mark on an unknown line was accepted')
    finally:
        if sys.exc_info()[0] is None:
            ST.remove(tmp)
    return 'an exemplar pack (own zarr, identity fragment) reads like predict() on it; unknown lines refused'


# ------------------------------------------------------------------------------------------------------ U15
def u15_leave_one_out():
    """The leave-one-out run's zone: the exemplar canvas on the sheet grid through its line's fragment offset; the
    snapshot masks cleared by the trainer's box rule (zone + BUFFER_PX); the receipt's zones reach zones_of."""
    line = dict(name='L', sheet='S', fragments=[dict(crop=[100, 0, 300, 50], source=[5000, 7, 5200, 57]),
                                                dict(crop=[300, 0, 400, 50], source=[9000, 0, 9100, 50])])
    ex = dict(width=120, height=60, labels_from=dict(region='L', dx=150, dy=0))
    z = I.footprint_of(ex, line)
    check(z == {'S': [[5050, 7, 5170, 67]]}, f'U15: footprint through the fragment offset {z}')
    ex2 = dict(width=200, height=50, labels_from=dict(region='L', dx=250, dy=0))      # straddles both fragments
    z2 = I.footprint_of(ex2, line)
    check(z2 == {'S': [[5150, 7, 5350, 57], [8950, 0, 9150, 50]]}, f'U15: one rect per overlapped fragment {z2}')
    m = np.ones((50, 400), np.uint8) * 255
    n = I.blank_held_out(m, line, {'S': [[5100, 20, 5110, 25]]}, buffer=5)
    want = np.ones((50, 400), bool)
    want[8:23, 195:215] = False                     # zone + 5 = [5095, 15, 5115, 30]; crop = source - (4900, 7)
    check(np.array_equal(m > 0, want) and n == 15 * 20, f'U15: masks cleared by the box rule ({n} px)')
    check(I.blank_held_out(np.ones((5, 5), np.uint8), line, {'OTHER': [[0, 0, 9, 9]]}) == 0,
          "U15: another sheet's zone clears nothing")
    run = I.Run(ws=Path('.'), name='x', dir=Path('.'), scroll='P', regions={}, names=[], summary=dict(no_train_areas=[]),
                receipt=dict(hold_out_zones={'S': [[1, 2, 3, 4]]}), recipe='anchored', anchor=1.0, base_ckpt=None,
                model_path=None)
    check(I.zones_of(run) == {'S': [[1, 2, 3, 4]]}, "U15: the receipt's hold_out_zones reach zones_of")
    return 'exemplar footprint, mask clearing by the box rule, receipt zones in zones_of'


# ------------------------------------------------------------------------------------------------------ runner
def u17_momentum_queries():
    # Two gradients, a changing query direction, Nesterov: -0.19*1 -0.081*3 = -0.433.
    coeff, _ = I.momentum_query_coefficients([0.1], 0.9, [True])
    tail = 0.1 * 3.0
    attributed = -(coeff[0, 0] * 1.0 + coeff[0, 1] * tail)
    check(abs(attributed + 0.433) < 1e-12, f'U17: {attributed} != -0.433')
    # Skips must not advance the momentum clock; compare the adjoint to explicit per-source buffers.
    rng = np.random.default_rng(17)
    gradients = rng.normal(size=(9, 4, 3))
    directions = rng.normal(size=(9, 3))
    lr = rng.uniform(0, 0.1, 9)
    taken = np.array([True, False, True, True, False, True, True, True, False])
    buf = np.zeros((4, 3))
    expected = np.zeros(4)
    for t in range(9):
        if taken[t]:
            buf = 0.9 * buf + gradients[t]
            expected -= lr[t] * ((gradients[t] + 0.9 * buf) @ directions[t])
    tail = np.zeros(3)
    actual = np.zeros(4)
    for t in reversed(range(9)):
        coeff, (a, b) = I.momentum_query_coefficients(lr[t:t+1], 0.9, taken[t:t+1])
        actual -= gradients[t] @ (coeff[0, 0] * directions[t] + coeff[0, 1] * tail)
        tail = a * directions[t] + b * tail
    check(np.allclose(actual, expected, atol=1e-12), 'U17: changing queries / skipped steps differ from source buffers')
    return 'changing query gradients and skipped steps conserve each source momentum contribution'


def u18_evidence():
    import ink_evidence as E
    with ST.scratch('inkinf_evidence') as tmp:
        d = Path(tmp)
        (d / 'ft_maps').mkdir()
        volume = d / 'volume'
        volume.mkdir()
        (volume / '0').write_bytes(b'voxels')
        model = d / 'model.pth'
        model.write_bytes(b'model')
        m = d / 'ft_maps' / 'map.tif'
        m.write_bytes(b'map')
        reg = dict(name='L', width=4, height=3, zarr=str(volume), fragments=[])
        valid = np.ones((3, 4), bool)
        bad = np.zeros_like(valid)
        bad[1, 2] = True
        E.write_map_evidence(m, reg, [[0, 0, 4, 3]], valid, bad, model, E.sha256(model), E.volume_stamp(volume))
        doc, frozen, v, b = E.load_map_evidence(m, model, d)
        check(np.array_equal(b, bad) and np.array_equal(v, valid), 'U18: inference mask snapshot changed')
        (volume / '0').write_bytes(b'changed voxels')
        try:
            E.load_map_evidence(m, model, d)
        except ValueError:
            pass
        else:
            raise AssertionError('U18: changed volume accepted')
        m.write_bytes(b'changed map')
        try:
            E.load_map_evidence(m, model, d)
        except ValueError:
            pass
        else:
            raise AssertionError('U18: changed map accepted')
    q = toy_query(np.random.default_rng(18))
    q.evidence = {'format': 'test'}
    q.map_value = 0.6
    pi = dict(weights_rel_diff_vs_run=1e-5, head_rollback_closure_rel_err=1e-5)
    check(I.validation(q, 0.6, 0.601, pi, 0.1, 0.1)['state'] == 'verified', 'U18: matching evidence rejected')
    batch = I.failed_batch_records([q, q], [0.5, 0.5], [0.6, 0.8], [I.validation(q, 0.6), I.validation(q, 0.8)])
    check(all(r['validation']['state'] == 'failed' for r in batch), 'U18: aborted batch claimed an unchecked replay was verified')
    for checks in (I.validation(q, 0.8), I.validation(q, 0.6, 0.9, pi),
                   I.validation(q, 0.6, 0.6, pi, 0.1, 0.3), I.validation(q, float('nan'))):
        r = I.enforce_validation(dict(toward_error=[1], against_error=[2]), checks)
        check(checks['state'] == 'failed' and not r['toward_error'] and not r['against_error'], 'U18: invalid ranking shown')
    return 'inference masks round-trip; changed inputs, map/replay mismatch, NaN, and failed conservation reject rankings'


def u19_inference_mask():
    import ink_evidence as E
    with ST.scratch('inkinf_mapmask') as tmp:
        d = Path(tmp)
        maps = d / 'ft_maps'
        maps.mkdir()
        volume = d / 'volume'
        volume.write_bytes(b'volume identity')
        model = d / 'model.pth'
        model.write_bytes(b'model identity')
        name = 'L'
        run = toy_run()
        run.name, run.dir, run.model_path, run.scroll = 'r1', d, model, 'P'
        reg = dict(name=name, width=128, height=128, path=d, zarr=str(volume), scroll='P',
                   fragments=[dict(crop=[0, 0, 128, 128], source=[0, 0, 128, 128])])
        run.regions, run.summary = {name: reg}, dict(regions={})
        mpath = maps / f'{name}_k+00_ftall-r1_{R.MAP_TAG}.tif'
        mpath.write_bytes(b'map identity')
        valid = np.ones((128, 128), bool)
        training_bad = np.zeros_like(valid)
        training_bad[20, 20] = True
        np.savez(d / 'labels_L.npz', bad=training_bad)
        inference_bad = np.zeros_like(valid)
        inference_bad[40, 40] = True
        E.write_map_evidence(mpath, reg, [[0, 0, 128, 128]], valid, inference_bad, model,
                             E.sha256(model), E.volume_stamp(volume))
        raw = np.full((21, 128, 128), 80, np.uint8)
        training_raw = raw.copy()
        training_raw[:, 20, 20] = 0
        cache = {name: I.VolCache(training_raw)}  # must never be reused for the inference query
        with patched(R, open_volume=lambda reg: raw):
            q = I.build_query(run, dict(qid='q', region=name, kind='fp', pts=[[50, 50], [50, 50]]), cache,
                              require_evidence=True)
        block = q.groups[0].block
        check(np.all(block[:, 40, 40] == 0) and np.all(block[:, 20, 20] == 80),
              'U19: query used the training mask or training volume cache instead of inference inputs')
    return 'query uses the map mask and a separate volume cache, even when the training mask differs'


def u20_explain_and_removal():
    """Exercise the production explain/check-stroke entry points with real toy training, files, and map snapshots."""
    import torch
    import tifffile
    from PIL import Image
    import ink_evidence as E
    dev = torch.device('cpu')
    with ST.scratch('inkinf_workflow') as tmp, patched(R, STEPS=4, WARMUP=2, BATCH=2, LR=0.005):
        ws, run, _ = synth_workspace(Path(tmp), np.random.default_rng(20), with_zone=False)
        run.base_ckpt = Path(tmp) / 'base.pth'
        run.base_ckpt.write_bytes(b'toy base identity')
        run.model_path = run.dir / 'model.pth'
        run.model_path.write_bytes(b'toy trained identity')
        sources = I.Sources()
        pix = I.labelled_pixels(run, sources)
        wins, parts = I.build_windows(run, pix)
        plan = I.make_plan(wins)
        run.receipt = dict(base_sha256=E.sha256(run.base_ckpt), windows=[E.window_record(w) for w in wins])
        original = I.replay(run, wins, parts, plan, sources, dev, model_factory=lambda: toy_model(3)).model
        original_state = {k: v.clone() for k, v in original.state_dict().items()}
        region = run.names[0]
        mark = dict(qid='workflow_mark', region=region, kind='fp', pts=[[200, 100], [200, 100]])
        query = I.build_query(run, mark, {})
        value = I.query_pass(original, query, dev)['value']
        reg = run.regions[region]
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        mp = reg['path'] / 'ft_maps' / f'{region}_k+00_ftall-{run.name}_{R.MAP_TAG}.tif'
        mp.parent.mkdir()
        tifffile.imwrite(mp, np.full(valid.shape, int(round(value * 255)), np.uint8))
        E.write_map_evidence(mp, reg, [[0, 0, reg['width'], reg['height']]], valid, np.zeros_like(valid),
                             run.model_path, E.sha256(run.model_path), E.volume_stamp(reg['zarr']))
        request = ws / 'audit/requests/workflow.json'
        req = dict(format=I.REQUEST_FORMAT, id='workflow', workspace=str(ws), run=run.name, scroll=run.scroll,
                   engines=list(I.ENGINES), top=5, queries=[mark])
        I.write_json(request, req)
        base_seed = [3]

        def load(path, device):
            model = toy_model(base_seed[0] if Path(path) == run.base_ckpt else 3)
            if Path(path) == run.model_path:
                model.load_state_dict(original_state)
            return model.to(device), {}, {}

        with patched(I, load_run=lambda *a, **k: run), patched(F, load_model=load):
            I.explain(request, refresh=2)
            for engine in I.ENGINES:
                result = I.read_json(I.results_dir(request) / f'workflow.{engine}.json')
                check(result['queries'][0]['validation']['state'] == 'verified', f'U20: {engine} not verified')
            tr = I.read_json(I.results_dir(request) / 'workflow.tracin.json')
            qr = tr['queries'][0]
            source = (qr['toward_error'] + qr['against_error'])[0]
            I.check_stroke(request, 'tracin', mark['qid'], source['region'], source['index'], tr['result_id'])
            trial = I.read_json(I.results_dir(request) / 'workflow.loo.json')['checks'][0]
            check(trial['state'] == 'done' and abs(trial['actual'] - (trial['after'] - trial['before'])) < 1e-12
                  and trial['predicted'] == -source['score'], 'U20: measured/predicted stroke removal mismatch')
            # Same displayed model and map, but an irreproducible trajectory: all three engines must refuse rankings.
            base_seed[0] = 4
            I.explain(request, refresh=2)
            for engine in I.ENGINES:
                q = I.read_json(I.results_dir(request) / f'workflow.{engine}.json')['queries'][0]
                check(q['validation']['state'] == 'failed' and not q['toward_error'] and not q['against_error'],
                      f'U20: {engine} released a ranking after a failed replay')
            Path(str(mp) + '.evidence.json').unlink()
            try:
                I.explain(request, refresh=2)
            except ValueError:
                pass
            else:
                raise AssertionError('U20: missing inference snapshot accepted on retry')
            for engine in I.ENGINES:
                result = I.read_json(I.results_dir(request) / f'workflow.{engine}.json')
                check(not result['queries'], f'U20: stale {engine} result survived a failed retry')
    return 'all three engines verify; selected-stroke removal is measured; an irreproducible trajectory hides every ranking'


# ------------------------------------------------------------------------------------------------------ U21
def u21_fast_attribution():
    """The 2026-10-09 TracIn bookkeeping (docs/inkinf_tracin_cost_handoff_20261009.md: the Remark 3.3 first-order term
    moved out of the replay pass into the attribution pass, the marks' vectors as flat (M, P) matrices, every dot a
    chunked float64 GEMV, the values read once per interval) against the 2026-10-08 form (replay(reference=True)) on
    the toy run: two marks, refresh 4 and 1, clipping and weight decay active -- every per-step, per-mark quantity
    the same final weights; the first-order term (float64 dots of identical fp32 vectors) equal to 1e-10; every
    quantity along a mark's direction W_t (attribution rows, <W, theta>, <W, g>, scores) equal to fp32 rounding,
    1e-5 -- the in-place momentum accumulation on one flat tensor rounds a last bit differently from the per-parameter
    tensors (measured 1e-8 .. 4e-7; U7/U8's fp32 tolerance is 1e-4)."""
    import torch
    rng = np.random.default_rng(21)
    dev = torch.device('cpu')
    wins, srcs, src = toy_setup(rng)
    q1, q2 = toy_query(rng), toy_query(rng)
    run = toy_run()
    n_ids = 2 * src.n + 1

    def rel_arr(a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(a))) if a.size else 0.0, 1e-30)) if a.size else 0.0

    worst, worst_fo, n_fo = 0.0, 0.0, 0
    with patched(R, STEPS=16, WARMUP=3, LR=0.02, CLIP=0.27, BATCH=4):
        plan = I.make_plan(wins, steps=16, batch=4)
        for refresh in (4, 1):
            old, new = (I.replay(run, wins, srcs, plan, src, dev, queries=[q1, q2], tracin=True, refresh=refresh,
                                 model_factory=lambda: toy_model(5), reference=ref) for ref in (True, False))
            check(min(old.clip) < 1.0, f'U21: clipping inactive {np.round(old.clip, 3)}')
            check(len(new.tr) == len(old.tr) == 16 and None not in new.tr_first_order,
                  'U21: the attribution pass left steps unfilled')
            check(I.weights_diff(old.model, new.model)['max_abs'] == 0.0, 'U21: the two replays differ in weights')
            for t in range(16):
                for m in range(2):
                    uo, so = old.tr[t][m]
                    un, sn = new.tr[t][m]
                    check(np.array_equal(uo, un), f'U21: step {t} mark {m}: the attribution rows\' sources differ')
                    worst = max(worst, rel_arr(so, sn), rel_arr([old.tr_wd[t][m]], [new.tr_wd[t][m]]),
                                rel_arr(old.tr_direct[t][m], new.tr_direct[t][m]))
                    fo_o, fo_n = old.tr_first_order[t][m], new.tr_first_order[t][m]
                    worst_fo = max(worst_fo, rel_arr([fo_o], [fo_n]))
                    n_fo += fo_o != 0.0
            for m in range(2):
                po, wo = I.tracin_scores(old, m, n_ids)
                pn, wn = I.tracin_scores(new, m, n_ids)
                worst = max(worst, rel_arr(po, pn), rel_arr([wo], [wn]))
    check(worst_fo < 1e-10, f'U21: the moved first-order term differs from the replay pass\'s: rel {worst_fo:.2e}')
    check(worst < 1e-5, f'U21: the fast attribution differs from the 2026-10-08 form: worst rel {worst:.2e}')
    check(n_fo > 0, 'U21: no first-order term was compared')
    return (f'first-order term moved to the attribution pass == the replay pass\'s (rel {worst_fo:.1e}); flat (M, P) '
            f'attribution == the 2026-10-08 form to fp32 rounding (worst rel {worst:.1e} over rows, <W, theta>, '
            f'<W, g> and scores; refresh 4 and 1)')


TESTS = [('U1', u1_eta_eff), ('U2', u2_runs), ('U3', u3_plan), ('U4', u4_sources), ('U5', u5_windows),
         ('U6+U7', u6_u7_decompositions), ('U8', u8_replay), ('U9', u9_influence_function), ('U10', u10_query),
         ('U11', u11_protocol), ('U12', u12_planted), ('U13', u13_aliased_model), ('U14', u14_exemplar),
         ('U15', u15_leave_one_out), ('U16', u16_bad_pixels), ('U17', u17_momentum_queries), ('U18', u18_evidence),
         ('U19', u19_inference_mask), ('U20', u20_explain_and_removal), ('U21', u21_fast_attribution)]


def selftest(only=None):
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    n_ok, t_all = 0, time.time()
    for name, fn in TESTS:
        if only and name not in only:
            continue
        t0 = time.time()
        with mock.patch.dict(os.environ, {'INKINF_TEMP_DIR': str(ST.DIR)}):
            msg = fn()
        n_ok += 1
        print(f'  {name}: ok ({time.time() - t0:.1f}s) {msg}', flush=True)
    print(f'inkinf selftest: {n_ok} groups passed ({time.time() - t_all:.0f}s)', flush=True)


def ftest(name, args):
    import inkinf_ftest
    getattr(inkinf_ftest, 'ft_' + name)(*args)


if __name__ == '__main__':
    selftest(sys.argv[1:] or None)
