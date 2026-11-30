"""Functional tests of inkinf on real fine-tune runs (GPU; run them as orchestrator jobs on the RTX PRO 4000).

    python/.venv/Scripts/python.exe scripts/ink/inkinf.py ftest <name> [args]

Evidence: output/ink_influence_20261008/ftest_<name>_<run>/ (result.json; the log is the orchestrator's).

  windows <run>                 the rebuilt windows == readerv2_annotate.training_windows, byte for byte; the plan's
                                batches == sample_batch for all 400 steps
  replay <run>                  the replay vs the run: per-step loss vs its train_log.jsonl, final weights vs its
                                model.pth, the head decomposition error per step, the marks' values
  closure <run> [n]             tracin on n automatic marks with the mark gradient refreshed EVERY step: closure
                                (explained vs tuned - base), Remark 3.3 per-step correlation; then refresh 10 (the
                                default) on the same marks: rank agreement with refresh 1
  counterfactual <run> [n] [k]  per mark: retrain without the top-k culprits of each engine, without the top-k
                                fighters, without k random strokes (anywhere / on the same line); actual vs predicted
                                change of the marked value
  mislabel <run> [frac] [seed]  flip frac of the strokes (ink <-> not ink), retrain, rank strokes by self-influence
                                (head TracIn, head IF) and by loss; recovery of the flipped strokes (TracIn Sec. 4.1)
  explain <run> [n]             an end-to-end request on automatic marks, results checked against docs/inkaudit.md
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import inkinf as I  # noqa: E402

R, F = I.R, I.F
log = I.log
SCROLL = 'PHerc0211'
MARK_R = 12


def out_dir(name, run):
    d = I.EVID / f'ftest_{name}_{run}'
    d.mkdir(parents=True, exist_ok=True)
    return d


def ws():
    return R.ws_dir()


class LazyLabels(dict):
    """training_windows' labels argument, loaded one region at a time (32 dense regions do not fit together)."""

    def __init__(self, run_dir, names):
        super().__init__()
        self.run_dir, self.names = run_dir, names

    def __getitem__(self, k):
        if k not in self.names:                   # a region added after the run: nothing labelled there
            reg = {r['name']: r for r in R.ws_regions(R.ws_dir())}[k]
            z = np.zeros((reg['height'], reg['width']), bool)
            return dict(pos=z, neg=z, site=np.zeros(z.shape, np.int16))
        L = np.load(self.run_dir / f'labels_{k}.npz')
        return {kk: L[kk] for kk in ('pos', 'neg', 'site')}

    def __contains__(self, k):
        return k in self.names


# ------------------------------------------------------------------------------------------------- marks
def disc(cy, cx, r=MARK_R):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    m = yy * yy + xx * xx <= r * r
    return cy + yy[m], cx + xx[m]


def auto_marks(run, n, seed=0, regions=None):
    """n marks where the run's tune changed the map most: half 'fp' where it ADDED ink (tuned >> base), half 'fn'
    where it REMOVED ink (base >> tuned); discs of MARK_R px on valid papyrus, centres > 200 px apart."""
    import tifffile
    from PIL import Image
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    cands = []
    names = regions or [nm for nm in run.names if (run.regions[nm]['path'] / 'ft_maps' /
                                                   f'{nm}_k+00_ftall-{run.name}_{R.MAP_TAG}.tif').exists()]
    for nm in names:
        reg = run.regions[nm]
        ft = tifffile.imread(str(reg['path'] / 'ft_maps' / f'{nm}_k+00_ftall-{run.name}_{R.MAP_TAG}.tif'))
        base = np.load(reg['path'] / 'base_prob.npy', mmap_mode='r')
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        st = 8
        ftd = ft[::st, ::st].astype(np.float32) / 255.0
        bd = np.asarray(base[::st, ::st], np.float32)
        vd = valid[::st, ::st]
        vd = ndimage.binary_erosion(vd, iterations=6)
        d = ndimage.uniform_filter(ftd - bd, 3)
        for kind, score in (('fp', d), ('fn', -d)):
            s = np.where(vd, score, -np.inf)
            flat = np.argsort(s.ravel())[::-1][:200]
            for f_ in flat:
                y, x = divmod(int(f_), s.shape[1])
                if not np.isfinite(s[y, x]):
                    break
                cands.append((float(s[y, x]), kind, nm, y * st, x * st))
    cands.sort(key=lambda c: -c[0])
    out, per_kind = [], {'fp': 0, 'fn': 0}
    want = {'fp': (n + 1) // 2, 'fn': n // 2}
    for sc, kind, nm, cy, cx in cands:
        if per_kind[kind] >= want[kind]:
            continue
        if any(o['region'] == nm and abs(o['cy'] - cy) < 200 and abs(o['cx'] - cx) < 200 for o in out):
            continue
        ys, xs = disc(cy, cx)
        out.append(dict(qid=f'auto{len(out)}_{kind}', region=nm, kind=kind, pts=I.runs_from_pixels(ys, xs), cy=cy,
                        cx=cx, change=sc))
        per_kind[kind] += 1
        if len(out) == n:
            break
    for m in out:
        log(f'auto mark {m["qid"]}: {m["region"]} ({m["cy"]}, {m["cx"]}), tuned - base {m["change"]:+.3f}')
    return out


def exemplar_marks(run, n, sep=200):
    """n marks on the user's exemplar (user 2026-10-08: "we just want to run it on the most recent r25 cleaned
    pherc0211 'good geometry' exemplar"): half 'fp' where the user PAINTED not-ink and the run's map says ink
    (>= .6), half 'fn' where the user painted ink and the map misses it (<= .4). Discs of MARK_R px at the densest
    disagreement, inside the papyrus, > sep px apart. Spots the user painted AFTER the run trained (its own
    labels_snapshot of the exemplar's source line, shifted) come first: those are the run's errors the user found by
    looking at its map. [] when the run has no exemplar map."""
    import tifffile
    from PIL import Image
    from scipy import ndimage
    import ink_round_ledger as LG
    out = []
    for nm, reg in run.regions.items():
        if not reg.get('exemplar'):
            continue
        mp = reg['path'] / 'ft_maps' / f'{nm}_k+00_ftall-{run.name}_{R.MAP_TAG}.tif'
        if not mp.exists():
            continue
        p = tifffile.imread(str(mp)).astype(np.float32) / 255.0
        cls = np.load(reg['path'] / 'labels.npz')['cls']
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        inner = ndimage.binary_erosion(valid, iterations=MARK_R + 8)
        then = np.zeros(cls.shape, np.uint8)            # the source line's labels when the run trained, on the canvas
        lf = reg.get('labels_from') or {}
        if lf.get('region') in run.edits:
            src = run.regions[lf['region']]
            c9 = LG.replay_fast(run.edits[lf['region']], (src['height'], src['width']))
            hh, ww = cls.shape
            hc, wc = min(hh, c9.shape[0] - lf['dy']), min(ww, c9.shape[1] - lf['dx'])
            then[:hc, :wc] = c9[lf['dy']:lf['dy'] + hc, lf['dx']:lf['dx'] + wc]
        want = {'fp': (n + 1) // 2, 'fn': n // 2}
        for kind, code, wrong in (('fp', 2, p >= 0.6), ('fn', 1, p <= 0.4)):
            bad = (cls == code) & wrong & valid
            new = bad & (then != code)
            got = 0
            for tag, m in (('after the run', new), ('before the run', bad)):
                dens = ndimage.uniform_filter(m.astype(np.float32), 2 * MARK_R + 1)
                dens[~inner] = 0
                order = np.argsort(dens[::4, ::4].ravel())[::-1]
                w4 = dens[::4, ::4].shape[1]
                for f_ in order[:20000]:
                    if got >= want[kind]:
                        break
                    cy, cx = 4 * (int(f_) // w4), 4 * (int(f_) % w4)
                    if dens[cy, cx] < 0.5:                   # at least half the disc is this disagreement
                        break
                    if any(o['region'] == nm and abs(o['cy'] - cy) < sep and abs(o['cx'] - cx) < sep for o in out):
                        continue
                    ys, xs = disc(cy, cx)
                    out.append(dict(qid=f'ex{len(out)}_{kind}', region=nm, kind=kind, pts=I.runs_from_pixels(ys, xs),
                                    cy=cy, cx=cx, change=float(dens[cy, cx]), map_value=float(p[ys, xs].mean()),
                                    painted=tag))
                    got += 1
    for m in out:
        log(f'exemplar mark {m["qid"]}: {m["region"]} ({m["cy"]}, {m["cx"]}), painted {"not ink" if m["kind"] == "fp" else "ink"} '
            f'{m["painted"]}, map {m["map_value"]:.3f}, disagreement {m["change"]:.2f} of the disc')
    return out


def setup(run_name, need_prepare=True):
    import torch
    run = I.load_run(ws(), run_name, SCROLL, exemplars_dir=ws() / 'audit' / 'exemplars')
    dev = I.device()
    log(f'{run_name}: {len(run.names)} regions, recipe {run.recipe}, base {run.base_ckpt}; device '
        f'{torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}')
    if not need_prepare:
        return run, dev
    sources, pix, vols, wins, srcs, plan = I.prepare(run)
    return run, dev, sources, pix, vols, wins, srcs, plan


# ------------------------------------------------------------------------------------------------- windows
def ft_windows(run_name='r25'):
    od = out_dir('windows', run_name)
    run, dev, sources, pix, vols, wins, srcs, plan = setup(run_name)
    t0 = time.time()
    labels = LazyLabels(run.dir, run.names)
    # training_windows iterates the CURRENT workspace's regions: the run's are all still there (load_run checked)
    ref = R.training_windows(run.ws, labels, 'all', run.scroll)
    log(f'training_windows: {len(ref)} windows ({time.time() - t0:.0f}s)')
    I.check_windows(ref, run.receipt)
    if len(ref) != len(wins):
        raise AssertionError(f'{len(wins)} rebuilt windows vs {len(ref)}')
    n_bytes = 0
    for i, (a, b) in enumerate(zip(wins, ref)):
        if (a.r0, a.c0) != (b.r0, b.c0) or not np.array_equal(np.asarray(a.vol), np.asarray(b.vol)) or \
                not np.array_equal(a.lab, b.lab) or not np.array_equal(a.pos, b.pos) or not np.array_equal(a.neg, b.neg):
            raise AssertionError(f'window {i} differs')
        n_bytes += np.asarray(a.vol).nbytes
    log(f'windows identical: {len(wins)} windows, {n_bytes / 2 ** 30:.2f} GB of layers, labels and pos / neg lists')
    rng = np.random.default_rng(R.SEED)
    for t in range(len(plan)):
        xa, ya = R.sample_batch(ref, rng)
        xb, yb, sb = I.batch_arrays(wins, srcs, plan[t])
        if not (np.array_equal(xa, xb) and np.array_equal(ya, yb)):
            raise AssertionError(f'step {t}: the plan\'s batch differs from sample_batch')
        if not np.array_equal(sb >= 0, yb >= 0):
            raise AssertionError(f'step {t}: sources and labels disagree')
    log(f'plan: all {len(plan)} batches == sample_batch, bit for bit')
    # sources cover every labelled pixel; parts by class
    parts = np.concatenate([p for _, _, _, p in pix.values()])
    vals = np.concatenate([v for _, _, v, _ in pix.values()])
    kinds = parts % 2
    res = dict(run=run_name, windows=len(wins), layer_gb=n_bytes / 2 ** 30, steps=len(plan), strokes=sources.n,
               labelled_px=int(len(parts)), ink_px=int((vals == 1).sum()), ring_px=int((kinds == I.RING).sum()),
               painted_background_px=int(((kinds == I.PAINTED) & (vals == 0)).sum()), identical=True,
               seconds=round(time.time() - t0, 1))
    I.write_json(od / 'result.json', res)
    log(f'FTEST windows {run_name}: PASS {res}')


# -------------------------------------------------------------------------------------------------- replay
def ft_replay(run_name='r25', n_marks='2'):
    od = out_dir('replay', run_name)
    run, dev, sources, pix, vols, wins, srcs, plan = setup(run_name)
    marks = auto_marks(run, int(n_marks))
    queries = [I.build_query(run, m, vols) for m in marks]
    orig = F.load_model(run.model_path, dev)[0]
    rep = I.replay(run, wins, srcs, plan, sources, dev, queries=queries, tracin=False)
    tl = [json.loads(s) for s in (run.model_path.parent / 'train_log.jsonl').read_text().splitlines() if s]
    run_loss = np.array([r['loss'] for r in tl])
    my_loss = np.array(rep.loss)
    dl = np.abs(run_loss - my_loss)
    wd = I.weights_diff(rep.model, orig)
    vals = []
    for q in queries:
        a = I.query_pass(rep.model, q, dev)['value']
        b = I.query_pass(orig, q, dev)['value']
        mf = I.map_file_value(run, q)
        vals.append(dict(qid=q.qid, replay=a, run_model=b, map_file=mf))
    n_ids = 2 * sources.n + 1
    U, U_wd = I.rollback_vectors(rep, n_ids)
    rb = float(np.linalg.norm(U.sum(0) + U_wd - (rep.hT - rep.h0)) / np.linalg.norm(rep.hT - rep.h0))
    res = dict(run=run_name, steps=len(rep.lrs), skipped=int(len(rep.taken) - sum(rep.taken)),
               loss_step0=[float(run_loss[0]), float(my_loss[0])], loss_absdiff_first10=float(dl[:10].max()),
               loss_absdiff_max=float(dl.max()), loss_absdiff_median=float(np.median(dl)),
               loss_corr=float(np.corrcoef(run_loss, my_loss)[0, 1]),
               weights_max_abs_diff=wd['max_abs'], weights_rel_diff=wd['rel'],
               head_err_max=float(max(rep.head_err)), head_err_median=float(np.median(rep.head_err)),
               head_rollback_closure_rel=rb, clipped_steps=int(sum(c < 1 for c in rep.clip)),
               mark_values=vals, seconds=round(rep.seconds, 1))
    I.write_json(od / 'result.json', res)
    ok = (res['loss_absdiff_first10'] < 2e-3 and res['weights_rel_diff'] < 5e-3 and res['head_err_max'] < 2e-2
          and rb < 2e-2 and all(abs(v['replay'] - v['run_model']) < 5e-3 for v in vals))
    log(f'FTEST replay {run_name}: {"PASS" if ok else "FAIL"} {json.dumps(res)}')
    if not ok:
        raise SystemExit(1)


# ------------------------------------------------------------------------------------------------- closure
def ft_closure(run_name='r25', n_marks='2'):
    from scipy.stats import spearmanr
    od = out_dir('closure', run_name)
    run, dev, sources, pix, vols, wins, srcs, plan = setup(run_name)
    marks = auto_marks(run, int(n_marks))
    queries = [I.build_query(run, m, vols) for m in marks]
    base = F.load_model(run.base_ckpt, dev)[0]
    base_v = [I.query_pass(base, q, dev)['value'] for q in queries]
    del base
    n_ids = 2 * sources.n + 1
    out = []
    reps = {}
    for refresh in (1, I.REFRESH):
        rep = I.replay(run, wins, srcs, plan, sources, dev, queries=queries, tracin=True, refresh=refresh,
                       step_values=(refresh == 1))
        reps[refresh] = [I.stroke_scores_from_ids(I.tracin_scores(rep, qi, n_ids)[0], sources)[0]
                         for qi in range(len(queries))]
        for qi, q in enumerate(queries):
            per, wd = I.tracin_scores(rep, qi, n_ids)
            tuned = I.query_pass(rep.model, q, dev)['value']
            explained = float(per.sum() + wd)
            change = tuned - base_v[qi]
            fo = np.array([f[qi] for f in rep.tr_first_order])
            dirs = np.array([d[qi] for d in rep.tr_direct])
            rec = dict(refresh=refresh, qid=q.qid, kind=q.kind, base=base_v[qi], tuned=tuned, change=change,
                       explained=explained, residual=change - explained,
                       residual_frac=abs(change - explained) / max(abs(change), 1e-12),
                       first_order_total=float(fo.sum()),
                       decomposition_err=float(np.max(np.abs(dirs[:, 0] - dirs[:, 1])) / np.max(np.abs(dirs[:, 1]))))
            if refresh == 1:
                sv = np.array([s[qi] for s in rep.step_values])
                dv = np.diff(sv)
                rec['remark33_pearson'] = float(np.corrcoef(dv, fo)[0, 1])
                rec['remark33_slope'] = float(np.polyfit(fo, dv, 1)[0])
                rec['value_path_end_minus_start'] = float(sv[-1] - sv[0])
            out.append(rec)
            log(f'closure refresh {refresh} {q.qid}: change {change:+.5f} explained {explained:+.5f} residual frac '
                f'{rec["residual_frac"]:.3f} ' + (f'Remark 3.3 r {rec["remark33_pearson"]:.4f}' if refresh == 1 else ''))
        del rep
    agree = []
    for qi, q in enumerate(queries):
        a, b = reps[1][qi], reps[I.REFRESH][qi]
        top = np.argsort(-np.abs(a))[:50]
        agree.append(dict(qid=q.qid, spearman_top50=float(spearmanr(a[top], b[top])[0]),
                          top10_overlap=len(set(np.argsort(-np.abs(a))[:10]) & set(np.argsort(-np.abs(b))[:10]))))
    res = dict(run=run_name, marks=[{k: m[k] for k in ('qid', 'region', 'kind', 'cy', 'cx', 'change')} for m in marks],
               records=out, refresh_agreement=agree)
    I.write_json(od / 'result.json', res)
    r1 = [r for r in out if r['refresh'] == 1]
    ok = all(r['remark33_pearson'] > 0.9 for r in r1) and all(r['residual_frac'] < 0.25 for r in r1)
    log(f'FTEST closure {run_name}: {"PASS" if ok else "FAIL"} {json.dumps(agree)}')


# -------------------------------------------------------------------------------------------- counterfactual
def cf_labels(run, remove):
    """Label arrays of the run's regions with the strokes in `remove` ({(region, index)}) never drawn: the snapshot's
    edits without those lines, replayed and labelled exactly as build_labels does."""
    from PIL import Image
    by = {}
    for region, idx in remove:
        by.setdefault(region, set()).add(int(idx))
    cache = {}

    def labels_of(name):
        if name not in by:
            return np.load(run.dir / f'labels_{name}.npz')
        if name in cache:
            return cache[name]
        import ink_round_ledger as LG                    # replay_fast / labels_fast == replay / label_region (selftest)
        reg = run.regions[name]
        kept = [e for i, e in enumerate(run.edits[name]) if i not in by[name]]
        cls = LG.replay_fast(kept, (reg['height'], reg['width']))
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        pos, neg = LG.labels_fast(cls, valid)
        cache[name] = dict(pos=pos, neg=neg, stroke=np.full(pos.shape, 0, np.int32))
        return cache[name]
    return labels_of


def replay_stroke_index(edits, shape):
    """readerv2_annotate.replay's stroke array (the index of the last edit that painted each pixel, -1 where an erase
    left it unpainted), radius-0 strokes by row slices, brush strokes through fl10's rasteriser."""
    st = np.full(shape, -1, np.int32)
    hh, ww = shape
    for i, e in enumerate(edits):
        v = -1 if e.get('erase') else i
        if float(e.get('radius', 0)) <= 0 and not e.get('turns'):
            q = np.asarray(e['pts'], np.int64).reshape(-1, 2, 2)
            for (x0, y), (x1, _) in q:
                if 0 <= y < hh:
                    st[y, max(0, x0):min(ww, x1 + 1)] = v
        else:
            st[F.raster(e['pts'], e['radius'], shape, e.get('turns'))] = v
    return st


def cf_pixels(run, labels_of):
    out = {}
    for n in run.names:
        L = labels_of(n)
        pos, neg = np.asarray(L['pos']), np.asarray(L['neg'])
        ys, xs = np.nonzero(pos | neg)
        out[n] = (ys, xs, pos[ys, xs].astype(np.int8), np.zeros(len(ys), np.int64))
    return out


def cf_train(run, remove, vols, dev):
    """The recipe retrained without the strokes `remove`: labels re-replayed, windows rebuilt, a fresh plan."""
    pix = cf_pixels(run, cf_labels(run, remove))
    wins, srcs = I.build_windows(run, pix, vols)
    plan = I.make_plan(wins)
    dummy = I.Sources()
    dummy.row('-', 0)
    rep = I.replay(run, wins, srcs, plan, dummy, dev, check_head=False)
    return rep.model


def ft_counterfactual(run_name='r25', n_marks='2', k='10', where='exemplar'):
    """Do the engines' top strokes, removed and the run retrained, move the marked value as predicted? where:
    'exemplar' (default since 2026-10-08, the user's scope) = the run's real errors on the exemplar, 'auto' = where
    the tune changed the map most on the lines."""
    from scipy.stats import pearsonr
    k = int(k)
    od = out_dir('counterfactual', run_name)
    run, dev, sources, pix, vols, wins, srcs, plan = setup(run_name)
    marks = exemplar_marks(run, int(n_marks)) if where == 'exemplar' else []
    if not marks:
        if where == 'exemplar':
            log('no exemplar marks for this run: auto marks on the lines instead')
        marks = auto_marks(run, int(n_marks))
    queries = [I.build_query(run, m, vols) for m in marks]
    n_ids = 2 * sources.n + 1
    orig = F.load_model(run.model_path, dev)[0]
    base = F.load_model(run.base_ckpt, dev)[0]
    orig_q = [I.query_pass(orig, q, dev, head=True) for q in queries]
    hp = I.head_pass(run, wins, srcs, plan, sources, dev, orig, base if run.anchor > 0 else None)
    del base
    scores = {}
    hv = I.head_vector(orig)
    for qi, q in enumerate(queries):
        gq = I.head_value_grad(orig_q[qi]['Fq'], orig_q[qi]['aq'], hv)
        scores[('lastlayer', qi)] = I.stroke_scores_from_ids(I.if_scores(hp, gq), sources)[0]
    rep = I.replay(run, wins, srcs, plan, sources, dev, queries=queries, tracin=True, refresh=I.REFRESH)
    full_model = rep.model
    full_v = [I.query_pass(full_model, q, dev)['value'] for q in queries]
    U, U_wd = I.rollback_vectors(rep, n_ids)
    rows = U[0:2 * sources.n:2] + U[1:2 * sources.n:2]
    for qi, q in enumerate(queries):
        scores[('tracin', qi)] = I.stroke_scores_from_ids(I.tracin_scores(rep, qi, n_ids)[0], sources)[0]
        rq = I.query_pass(full_model, q, dev, head=True)
        vT = float(I.head_value(rq['Fq'], rq['aq'], rep.hT)[0])
        scores[('rollback', qi)] = vT - I.head_value(rq['Fq'], rq['aq'], rep.hT[None] - rows)
    del rep
    rng = np.random.default_rng(7)
    trials = []
    for qi, q in enumerate(queries):
        sign = 1.0 if q.kind == 'fp' else -1.0
        sets = []
        for eng in ('tracin', 'rollback', 'lastlayer'):
            sc = scores[(eng, qi)]
            sets.append((f'top{k}_{eng}', [int(i) for i in np.argsort(-sign * sc)[:k]]))
        sets.append((f'fighters{k}_tracin', [int(i) for i in np.argsort(sign * scores[('tracin', qi)])[:k]]))
        line = (run.regions[q.region].get('labels_from') or {}).get('region', q.region)   # an exemplar: its source line
        same = [i for i in range(sources.n) if sources.region[i] == line]
        for d in range(2):
            sets.append((f'random{k}_line_{d}', [int(i) for i in rng.choice(same, size=min(k, len(same)),
                                                                             replace=False)]))
            sets.append((f'random{k}_any_{d}', [int(i) for i in rng.choice(sources.n, size=k, replace=False)]))
        for name, rows_ in sets:
            t0 = time.time()
            remove = {(sources.region[r], sources.index[r]) for r in rows_}
            m = cf_train(run, remove, vols, dev)
            v = I.query_pass(m, q, dev)['value']
            pred = {eng: float(-scores[(eng, qi)][rows_].sum()) for eng in ('tracin', 'rollback', 'lastlayer')}
            tr = dict(qid=q.qid, kind=q.kind, set=name, strokes=rows_, full=full_v[qi], cf=v, actual=v - full_v[qi],
                      predicted=pred, seconds=round(time.time() - t0, 1))
            trials.append(tr)
            log(f'cf {q.qid} {name}: actual {tr["actual"]:+.5f} | predicted tracin {pred["tracin"]:+.5f} rollback '
                f'{pred["rollback"]:+.5f} lastlayer {pred["lastlayer"]:+.5f} ({tr["seconds"]:.0f}s)')
            I.write_json(od / 'trials.json', trials)
            del m
    summary = {}
    for eng in ('tracin', 'rollback', 'lastlayer'):
        a = np.array([t['actual'] for t in trials])
        p = np.array([t['predicted'][eng] for t in trials])
        summary[eng] = dict(pearson=float(pearsonr(p, a)[0]) if len(a) > 2 else None,
                            sign_agreement=float(np.mean(np.sign(p) == np.sign(a))))
    eff = {}
    for qi, q in enumerate(queries):
        sign = 1.0 if q.kind == 'fp' else -1.0
        tq = [t for t in trials if t['qid'] == q.qid]
        err_fix = {t['set']: -sign * t['actual'] for t in tq}      # > 0: the error shrank (fp: value went down)
        eff[q.qid] = err_fix
    res = dict(run=run_name, k=k, marks=[{kk: m[kk] for kk in ('qid', 'region', 'kind', 'cy', 'cx', 'change')}
                                         for m in marks],
               full_values=full_v, correlation=summary, error_reduction=eff, trials=trials)
    I.write_json(od / 'result.json', res)
    log(f'FTEST counterfactual {run_name}: {json.dumps(summary)}; error reduction {json.dumps(eff)}')


# -------------------------------------------------------------------------------------------------- mislabel
def ft_mislabel(run_name='r25', frac='0.1', seed='0'):
    """TracIn Section 4.1 on our data: flip frac of the strokes' classes (ink <-> not ink), retrain, and rank the
    strokes by self-influence; the flipped ones should come first."""
    od = out_dir('mislabel', run_name)
    run, dev = setup(run_name, need_prepare=False)
    rng = np.random.default_rng(int(seed))
    # the strokes that label something in this run
    sources0 = I.Sources()
    I.labelled_pixels(run, sources0)
    cand = [r for r in range(sources0.n)]
    n_flip = int(round(float(frac) * len(cand)))
    flip_rows = set(int(i) for i in rng.choice(cand, size=n_flip, replace=False))
    flipped = {(sources0.region[r], sources0.index[r]) for r in flip_rows}
    for (region, idx) in flipped:
        e = run.edits[region][idx]
        e['cls'] = 'notink' if e['cls'] == 'ink' else 'ink'
    # re-replay the flipped regions' labels from the edited snapshot (classes changed, indices kept)
    from PIL import Image
    regions = {r for r, _ in flipped}
    relab = {}
    import ink_round_ledger as LG                        # replay_fast / labels_fast == replay / label_region (selftest)
    for name in regions:
        reg = run.regions[name]
        shape = (reg['height'], reg['width'])
        cls = LG.replay_fast(run.edits[name], shape)
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        pos, neg = LG.labels_fast(cls, valid)
        relab[name] = dict(pos=pos, neg=neg, stroke=replay_stroke_index(run.edits[name], shape))
    sources = I.Sources()
    pix = I.labelled_pixels(run, sources, labels_of=lambda n: relab[n] if n in relab else
                            np.load(run.dir / f'labels_{n}.npz'))
    vols = {}
    wins, srcs = I.build_windows(run, pix, vols)
    plan = I.make_plan(wins)
    rep = I.replay(run, wins, srcs, plan, sources, dev)
    n_ids = 2 * sources.n + 1
    # head TracIn self-influence: sum_t eta_t s_t |G_t(stroke)|^2 (both parts of a stroke together)
    self_tr = np.zeros(sources.n)
    for t, (u, sums) in enumerate(rep.G):
        if rep.eta[t] == 0:
            continue
        g = np.zeros((n_ids, I.HEAD_DIM))
        g[u] = sums
        gs = g[0:2 * sources.n:2] + g[1:2 * sources.n:2]
        self_tr += rep.eta[t] * rep.clip[t] * (gs * gs).sum(1)
    base = F.load_model(run.base_ckpt, dev)[0]
    hp = I.head_pass(run, wins, srcs, plan, sources, dev, rep.model, base if run.anchor > 0 else None)
    Gs = hp['G'][0:2 * sources.n:2] + hp['G'][1:2 * sources.n:2]
    Hm = hp['H'] + I.DAMPING * float(np.mean(np.diag(hp['H']))) * np.eye(I.HEAD_DIM)
    self_if = np.einsum('ij,ij->i', Gs, np.linalg.solve(Hm, Gs.T).T)
    lsum = hp['loss_sum'][0:2 * sources.n:2] + hp['loss_sum'][1:2 * sources.n:2]
    lcnt = hp['loss_cnt'][0:2 * sources.n:2] + hp['loss_cnt'][1:2 * sources.n:2]
    loss = lsum / np.maximum(lcnt, 1)
    is_flip = np.array([(sources.region[r], sources.index[r]) in flipped for r in range(sources.n)])
    curves = {}
    for name, sc in (('self_tracin_head', self_tr), ('self_if_head', self_if), ('mean_loss', loss),
                     ('random', rng.random(sources.n))):
        order = np.argsort(-sc)
        found = np.cumsum(is_flip[order]) / max(is_flip.sum(), 1)
        xs = (np.arange(1, sources.n + 1)) / sources.n
        curves[name] = dict(auc=float(np.trapezoid(found, xs)),
                            found_at={str(p): float(found[max(0, int(math.ceil(p * sources.n)) - 1)])
                                      for p in (0.05, 0.1, 0.2, 0.3, 0.5)})
        log(f'mislabel {name}: recovery AUC {curves[name]["auc"]:.3f}, found at 10% {curves[name]["found_at"]["0.1"]:.3f}'
            f', 20% {curves[name]["found_at"]["0.2"]:.3f}')
    res = dict(run=run_name, frac=float(frac), seed=int(seed), strokes=sources.n, flipped=int(is_flip.sum()),
               curves=curves)
    I.write_json(od / f'result_seed{seed}.json', res)
    log(f'FTEST mislabel {run_name}: {json.dumps(curves)}')


# --------------------------------------------------------------------------------------------------- explain
def ft_explain(run_name='r25', n_marks='2'):
    od = out_dir('explain', run_name)
    run = I.load_run(ws(), run_name, SCROLL)
    marks = auto_marks(run, int(n_marks))
    req_id = 'a' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_f7e5'
    req = dict(format=I.REQUEST_FORMAT, id=req_id, created_utc=I.now_utc(), workspace=str(run.ws), run=run_name,
               scroll=SCROLL, engines=list(I.ENGINES), top=25,
               queries=[{k: m[k] for k in ('qid', 'region', 'kind', 'pts')} for m in marks])
    rp = od / 'requests' / f'{req_id}.json'
    I.write_json(rp, req)
    I.explain(rp)
    rd = I.results_dir(rp)
    st = I.read_json(rd / f'{req_id}.status.json')
    if st['state'] != 'done':
        raise AssertionError(f'status {st}')
    checks = {}
    for eng in I.ENGINES:
        doc = I.read_json(rd / f'{req_id}.{eng}.json')
        for k in ('format', 'request', 'engine', 'run', 'scroll', 'model', 'units', 'engine_note', 'queries'):
            assert k in doc, (eng, k)
        assert doc['format'] == I.RESULT_FORMAT and doc['engine'] == eng and len(doc['queries']) == len(marks)
        for qd in doc['queries']:
            for k in ('qid', 'region', 'kind', 'px', 'map_value', 'base_value', 'tuned_value', 'explained', 'residual',
                      'totals', 'toward_error', 'against_error'):
                assert k in qd, (eng, k)
            sgn = 1 if qd['kind'] == 'fp' else -1
            te = [sgn * s['score'] for s in qd['toward_error']]
            ae = [sgn * s['score'] for s in qd['against_error']]
            assert all(x > 0 for x in te) and te == sorted(te, reverse=True), (eng, 'toward order')
            assert all(x < 0 for x in ae) and ae == sorted(ae), (eng, 'against order')
            for s in qd['toward_error'][:5]:
                ys, xs = I.pixels_from_runs(s['runs'])
                assert len(ys) == s['px'] and (s['bbox'] is None or (xs.min() == s['bbox'][0] and ys.min() == s['bbox'][1]))
                e = run.edits[s['region']][s['index']]
                assert e.get('t') == s['t'] and e.get('cls') == s['cls'], 'stroke identity'
            if qd['map_value'] is not None:
                assert abs(qd['map_value'] - qd.get('run_model_value', qd['tuned_value'])) < 0.02, (
                    eng, 'map file vs model', qd['map_value'], qd.get('run_model_value'), qd['tuned_value'])
            checks.setdefault(eng, []).append(dict(qid=qd['qid'], residual=qd['residual'],
                                                   change=qd['tuned_value'] - qd['base_value'],
                                                   top=[(s['region'], s['index'], round(s['score'], 6))
                                                        for s in qd['toward_error'][:5]]))
        if eng in ('rollback', 'tracin'):
            rp_ = doc['replay']
            assert rp_['weights_rel_diff_vs_run'] < 5e-3, rp_
            assert rp_['head_rollback_closure_rel_err'] < 2e-2, rp_
    I.write_json(od / 'result.json', dict(run=run_name, request=req_id, checks=checks))
    log(f'FTEST explain {run_name}: PASS {json.dumps(checks)[:3000]}')
