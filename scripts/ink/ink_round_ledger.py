"""The annotation round ledger (user 2026-10-08: "Is there any way we can measure the efficiency of each round of
annotations at reducing noise/improving signal?" -> "Do that.").

A ROUND is one sitting of the stroke log: strokes cut where the log pauses for more than GAP_MIN minutes (all lines of
the scroll together). Per round:

  offered   what the round's labels told the model it did not already believe: every painted pixel's percentile in
            the base map (G12k) of its line. Ink in the top decile and not-ink in the bottom half CONFIRM the map;
            ink in the bottom half and not-ink in the top decile CORRECT it. (The map the user was viewing per stroke
            is in output/ink_annotation_value_20261008/strokes.csv.)
  absorbed  the stock fine-tune (readerv2_annotate.train's recipe, replayed exactly by inkinf) on every label up to
            the round, minus a FROZEN test split, scored on the test tiles' CURRENT labels: AP, AUC, false ink at
            matched recall (recall .5 and .8); calibration separately (mean probability on ink and on background,
            share >= .5 of background); a paired block bootstrap (blocks = test tiles) for every round vs the one
            before and vs the base; the last round retrained with other batch seeds = the noise floor.
  (generalised -- front vs the rendered back face on unlabelled papyrus -- needs the deep renders; not in this file.)

The test split: the lines are cut into TILE_W-column tiles; a tile with at least MIN_PX ink and MIN_PX background in
the CURRENT labels is eligible; TEST_FRAC of the eligible tiles are chosen by a hash of (line, tile) -- nobody picks
them. Training never sees a label within BUFFER_PX of a test tile, in any round. The split lives in this analysis
only (never in the config's no_train_areas: annotate everything, user 2026-10-07).

    python/.venv/Scripts/python.exe scripts/ink/ink_round_ledger.py exemplar <pack dir>      (the user's scope, 10-08)
    python/.venv/Scripts/python.exe scripts/ink/ink_round_ledger.py run [--scroll PHerc0211] [--out DIR]
    python/.venv/Scripts/python.exe scripts/ink/ink_round_ledger.py selftest

GPU: the RTX PRO 4000 (inkinf's pin); an orchestrator job keeps its card.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import inkinf as I  # noqa: E402

R, F = I.R, I.F
log = I.log
GAP_MIN = 45
TILE_W = 1024
MIN_PX = 500
TEST_FRAC = 0.2
BUFFER_PX = R.BUFFER_PX
NOISE_SEEDS = (43, 44)
OUT = I.ROOT / 'output/ink_round_ledger_20261008'
CLS = {'ink': 1, 'notink': 2, 'unsure': 3, 'letter': 4}


def ts(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


# ---------------------------------------------------------------------------------------------- label states
def replay_fast(edits, shape, upto=None):
    """readerv2_annotate.replay's class codes (0 none, 1 ink, 2 not ink, 3 unsure) after the first `upto` edits, without
    a full-size mask per stroke: radius-0 runs paint row slices; a brush stroke (radius > 0) or a turned stroke goes
    through fl10's rasteriser as the trainer does."""
    cls = np.zeros(shape, np.uint8)
    hh, ww = shape
    for e in edits[:upto]:
        code = 0 if e.get('erase') else CLS[e['cls']]
        if float(e.get('radius', 0)) <= 0 and not e.get('turns'):
            q = np.asarray(e['pts'], np.int64).reshape(-1, 2, 2)
            for (x0, y), (x1, _) in q:
                if 0 <= y < hh:
                    cls[y, max(0, x0):min(ww, x1 + 1)] = code
        else:
            m = F.raster(e['pts'], e['radius'], shape, e.get('turns'))
            cls[m] = code
    return cls


def labels_fast(cls, valid, band=2048, margin=64):
    """readerv2_annotate.label_region's pos / neg without a whole-line distance transform: ink = painted ink on valid
    papyrus; background = painted not ink, plus the ring 20..48 px from letters on unpainted valid papyrus (the distance in
    column bands with a margin beyond the ring's reach, exact there)."""
    from scipy import ndimage
    ink = ((cls == 1) | (cls == 4)) & valid
    letter = (cls == 4) & valid
    notink = (cls == 2) & valid
    ring = np.zeros(cls.shape, bool)
    lo, hi = R.RING_PX
    ww = cls.shape[1]
    for a in range(0, ww, band):
        b = min(ww, a + band)
        a0, b0 = max(0, a - margin), min(ww, b + margin)
        sub = letter[:, a0:b0]
        if not sub.any():
            continue
        d = ndimage.distance_transform_edt(~sub)[:, a - a0:a - a0 + (b - a)]
        ring[:, a:b] = (d >= lo) & (d <= hi)
    ring &= (cls == 0) & valid
    return ink, ring | notink


# -------------------------------------------------------------------------------------------------- rounds
def round_cutoffs(edits_by_region, gap_min=GAP_MIN):
    """[(round number, first t, last t, strokes)] for the scroll's stroke log, sessions cut at pauses > gap_min."""
    times = sorted(ts(e['t']) for es in edits_by_region.values() for e in es if e.get('t'))
    rounds, start, prev = [], None, None
    for t in times:
        if prev is not None and t - prev > gap_min * 60:
            rounds.append((start, prev))
            start = t
        if start is None:
            start = t
        prev = t
    if prev is not None:
        rounds.append((start, prev))
    return rounds


def prefix_upto(edits, cutoff):
    """How many leading edits were painted by `cutoff` (the log is chronological; a later line with an earlier time is
    counted where it stands, and reported)."""
    n, back = 0, 0
    last = -1e18
    for i, e in enumerate(edits):
        t = ts(e['t']) if e.get('t') else last
        if t < last:
            back += 1
        last = max(last, t)
        if t <= cutoff:
            n = i + 1
    return n, back


# ------------------------------------------------------------------------------------------------ test split
def tile_hash(region, k):
    return int(hashlib.sha1(f'{region}:{k}'.encode()).hexdigest()[:8], 16) / 2 ** 32


def choose_tiles(now_labels, frac=TEST_FRAC, tile_w=TILE_W, min_px=MIN_PX):
    """{region: [(x0, x1)]} test tiles among the eligible ones, by hash; and how many were eligible."""
    out, eligible = {}, 0
    for region, (pos, neg) in now_labels.items():
        ww = pos.shape[1]
        for k in range(0, (ww + tile_w - 1) // tile_w):
            x0, x1 = k * tile_w, min(ww, (k + 1) * tile_w)
            if pos[:, x0:x1].sum() >= min_px and neg[:, x0:x1].sum() >= min_px:
                eligible += 1
                if tile_hash(region, k) < frac:
                    out.setdefault(region, []).append((x0, x1))
    return out, eligible


def held_mask(shape, tiles, buffer=BUFFER_PX):
    m = np.zeros(shape, bool)
    for x0, x1 in tiles:
        m[:, max(0, x0 - buffer):min(shape[1], x1 + buffer)] = True
    return m


# ------------------------------------------------------------------------------------------------- metrics
def matched_false_ink(p, y, recall):
    pos = np.sort(p[y])[::-1]
    if len(pos) == 0:
        return float('nan')
    thr = pos[min(len(pos) - 1, int(math.ceil(recall * len(pos))) - 1)]
    return float((p[~y] >= thr).mean())


def metrics(p, y):
    y = y.astype(bool)
    return dict(auc=float(F.auc(p, y)), ap=float(F.average_precision(p, y)),
                false_ink_at_recall50=matched_false_ink(p, y, 0.5), false_ink_at_recall80=matched_false_ink(p, y, 0.8),
                mean_p_ink=float(p[y].mean()), mean_p_background=float(p[~y].mean()),
                background_share_ge_half=float((p[~y] >= 0.5).mean()), ink_share_ge_half=float((p[y] >= 0.5).mean()),
                n_ink=int(y.sum()), n_background=int((~y).sum()))


METRIC_ONE = dict(auc=lambda p, y: float(F.auc(p, y)), ap=lambda p, y: float(F.average_precision(p, y)),
                  false_ink_at_recall50=lambda p, y: matched_false_ink(p, y, 0.5),
                  false_ink_at_recall80=lambda p, y: matched_false_ink(p, y, 0.8))


def bootstrap_delta(blocks_a, blocks_b, key, reps=1000, seed=0):
    """Paired block bootstrap of metric(b) - metric(a): blocks = [(p, y)] per test tile, the same tiles in both. Only
    the requested metric is computed (== metrics(...)[key]; the selftest checks it)."""
    rng = np.random.default_rng(seed)
    one = METRIC_ONE[key]
    n = len(blocks_a)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        pa = np.concatenate([blocks_a[i][0] for i in idx])
        pb = np.concatenate([blocks_b[i][0] for i in idx])
        yy = np.concatenate([blocks_a[i][1] for i in idx]).astype(bool)
        if yy.all() or not yy.any():
            continue
        vals.append(one(pb, yy) - one(pa, yy))
    vals = np.array(vals)
    return dict(mean=float(vals.mean()), lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))


# --------------------------------------------------------------------------------------------------- the run
def scroll_regions(ws, scroll):
    return [r for r in R.ws_regions(ws) if R.scroll_of(r) == scroll]


def make_run(ws, scroll, regions, base):
    regs = {r['name']: r for r in R.ws_regions(ws)}
    return I.Run(ws=Path(ws), name='ledger', dir=Path('.'), scroll=scroll, regions=regs,
                 names=[r['name'] for r in regions], summary=dict(no_train_areas=[], regions={}), receipt={},
                 recipe='anchored', anchor=float(R.RECIPES['anchored']), base_ckpt=base, model_path=None)


def train_state(run, pix, vols, dev, seed=None, zones=None):
    wins, srcs = I.build_windows(run, pix, vols, zones=zones)
    plan = I.make_plan(wins, seed=seed)
    dummy = I.Sources()
    dummy.row('-', 0)
    rep = I.replay(run, wins, srcs, plan, dummy, dev, check_head=False)
    return rep.model, dict(windows=len(wins), ink=int(sum(len(w.pos) for w in wins)),
                           background=int(sum(len(w.neg) for w in wins)), seconds=round(rep.seconds, 1))


def evaluate(model, run, test, dev, margin=64):
    """Per test tile: the best-quality map (predict_crop: windows x flips, Hann blend) over the box of its labelled
    pixels, read at those pixels -> [(p, y)]."""
    blocks = []
    for region, items in test.items():
        reg = run.regions[region]
        vol = R.open_volume(reg)
        for (x0, x1), (ys, xs, y) in items:
            bx0, bx1 = max(0, int(xs.min()) - margin), min(reg['width'], int(xs.max()) + margin + 1)
            by0, by1 = max(0, int(ys.min()) - margin), min(reg['height'], int(ys.max()) + margin + 1)
            prob = R.predict_crop(model, vol, reg['fragments'], [bx0, by0, bx1, by1], dev)
            blocks.append((prob[ys - by0, xs - bx0].astype(np.float64), y))
    return blocks


def run_ledger(scroll='PHerc0211', out=OUT):
    import torch
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    ws = R.ws_dir()
    dev = I.device()
    t_all = time.time()
    regions = scroll_regions(ws, scroll)
    # 1. a frozen copy of the stroke logs (the user may be painting)
    snap = out / 'labels_snapshot'
    snap.mkdir(exist_ok=True)
    edits = {}
    for r in regions:
        src = ws / 'labels' / f'{r["name"]}_edits.jsonl'
        if src.exists():
            shutil.copy2(src, snap / src.name)
            edits[r['name']] = I.load_edits(snap / src.name)
    regions = [r for r in regions if edits.get(r['name'])]
    log(f'{scroll}: {len(regions)} lines with strokes, {sum(len(v) for v in edits.values())} log lines')
    rounds = round_cutoffs(edits)
    log(f'{len(rounds)} rounds: ' + '; '.join(f'{datetime.utcfromtimestamp(a).strftime("%m-%d %H:%M")}..'
                                              f'{datetime.utcfromtimestamp(b).strftime("%H:%M")}' for a, b in rounds))
    # 2. the current labels -> the test split
    valid = {r['name']: np.asarray(Image.open(r['path'] / 'valid.png')) > 0 for r in regions}
    now = {}
    for r in regions:
        cls = replay_fast(edits[r['name']], (r['height'], r['width']))
        now[r['name']] = labels_fast(cls, valid[r['name']])
    tiles, eligible = choose_tiles(now)
    test = {}
    for region, tl in tiles.items():
        pos, neg = now[region]
        items = []
        for x0, x1 in tl:
            m = np.zeros(pos.shape, bool)
            m[:, x0:x1] = True
            ys, xs = np.nonzero((pos | neg) & m)
            items.append(((x0, x1), (ys, xs, pos[ys, xs])))
        test[region] = items
    n_t = sum(len(v) for v in tiles.values())
    log(f'test split: {n_t} of {eligible} eligible tiles ({TILE_W} columns; >= {MIN_PX} px of each class), '
        f'{sum(len(it[1][0]) for v in test.values() for it in v):,} labelled px')
    held = {r['name']: held_mask((r['height'], r['width']), tiles.get(r['name'], [])) for r in regions}
    run = make_run(ws, scroll, regions, Path(R.base_checkpoint()))
    vols = {}
    # 3. offered, per round, against the base map
    base_q = {}
    for r in regions:
        bp = np.load(r['path'] / 'base_prob.npy', mmap_mode='r')
        smp = np.sort(np.asarray(bp[::4, ::4])[valid[r['name']][::4, ::4]])
        base_q[r['name']] = (bp, smp)
    ledger = dict(scroll=scroll, created_utc=I.now_utc(), gap_min=GAP_MIN, tile_w=TILE_W, test_frac=TEST_FRAC,
                  min_px=MIN_PX, buffer_px=BUFFER_PX, test_tiles={k: v for k, v in tiles.items()},
                  eligible_tiles=eligible, rounds=[])
    # 4. the base (round 0) on the test tiles
    base_model = F.load_model(R.base_checkpoint(), dev)[0]
    blocks_base = evaluate(base_model, run, test, dev)
    del base_model
    torch.cuda.empty_cache()
    pb = np.concatenate([b[0] for b in blocks_base])
    yb = np.concatenate([b[1] for b in blocks_base])
    ledger['base'] = metrics(pb, yb)
    log(f'base: {json.dumps(ledger["base"])}')
    prev_blocks = blocks_base
    for k, (a, b) in enumerate(rounds, 1):
        t0 = time.time()
        pix, info_off, n_strokes = {}, dict(ink=[0, 0, 0], notink=[0, 0, 0]), 0
        for r in regions:
            name = r['name']
            n_up, back = prefix_upto(edits[name], b)
            n_prev, _ = prefix_upto(edits[name], a - 1e-6)
            cls = replay_fast(edits[name], (r['height'], r['width']), n_up)
            pos, neg = labels_fast(cls, valid[name])
            keep = (pos | neg) & ~held[name]
            ys, xs = np.nonzero(keep)
            pix[name] = (ys, xs, pos[ys, xs].astype(np.int8), np.zeros(len(ys), np.int64))
            # offered: the strokes painted in this round, their painted pixels against the base map
            bp, smp = base_q[name]
            for e in edits[name][n_prev:n_up]:
                if e.get('erase') or e.get('cls') not in ('ink', 'notink', 'letter') or float(e.get('radius', 0)) > 0 or e.get('turns'):
                    continue
                yy, xx = I.pixels_from_runs(e['pts'])
                ok = (yy >= 0) & (yy < r['height']) & (xx >= 0) & (xx < r['width'])
                yy, xx = yy[ok], xx[ok]
                ok = valid[name][yy, xx]
                yy, xx = yy[ok], xx[ok]
                if not len(yy):
                    continue
                n_strokes += 1
                q = np.searchsorted(smp, np.asarray(bp[yy, xx]), side='right') / len(smp)
                c = info_off['ink' if e['cls'] == 'letter' else e['cls']]
                c[0] += len(q)
                c[1] += int((q >= 0.9).sum())
                c[2] += int((q < 0.5).sum())
        offered = {kk: dict(px=v[0], top_decile=v[1] / max(v[0], 1), bottom_half=v[2] / max(v[0], 1))
                   for kk, v in info_off.items()}
        offered['corrections_px'] = info_off['notink'][1] + info_off['ink'][2]
        offered['strokes'] = n_strokes
        model, tinfo = train_state(run, pix, vols, dev)
        blocks = evaluate(model, run, test, dev)
        del model
        torch.cuda.empty_cache()
        p = np.concatenate([bb[0] for bb in blocks])
        y = np.concatenate([bb[1] for bb in blocks])
        rec = dict(round=k, start_utc=datetime.utcfromtimestamp(a).isoformat(), end_utc=datetime.utcfromtimestamp(b).isoformat(),
                   offered=offered, training=tinfo, metrics=metrics(p, y),
                   delta_vs_previous=dict(ap=bootstrap_delta(prev_blocks, blocks, 'ap'),
                                          false_ink_at_recall50=bootstrap_delta(prev_blocks, blocks, 'false_ink_at_recall50')),
                   delta_vs_base=dict(ap=bootstrap_delta(blocks_base, blocks, 'ap'),
                                      auc=bootstrap_delta(blocks_base, blocks, 'auc')),
                   seconds=round(time.time() - t0, 1))
        ledger['rounds'].append(rec)
        I.write_json(out / 'ledger.json', ledger)
        log(f'round {k} ({rec["start_utc"][5:16]}..{rec["end_utc"][11:16]}): {n_strokes} strokes, corrections '
            f'{offered["corrections_px"]:,} px | AP {rec["metrics"]["ap"]:.4f} (vs prev {rec["delta_vs_previous"]["ap"]["mean"]:+.4f} '
            f'[{rec["delta_vs_previous"]["ap"]["lo"]:+.4f}, {rec["delta_vs_previous"]["ap"]["hi"]:+.4f}]) false ink @r.5 '
            f'{rec["metrics"]["false_ink_at_recall50"]:.4f} | {rec["seconds"]:.0f}s')
        prev_blocks = blocks
        last_pix = pix
    # 5. the noise floor: the last round with other batch seeds
    ledger['noise'] = []
    for sd in NOISE_SEEDS:
        model, tinfo = train_state(run, last_pix, vols, dev, seed=sd)
        blocks = evaluate(model, run, test, dev)
        del model
        torch.cuda.empty_cache()
        p = np.concatenate([bb[0] for bb in blocks])
        y = np.concatenate([bb[1] for bb in blocks])
        ledger['noise'].append(dict(seed=sd, metrics=metrics(p, y)))
        log(f'noise seed {sd}: AP {ledger["noise"][-1]["metrics"]["ap"]:.4f}')
    ledger['seconds'] = round(time.time() - t_all, 1)
    I.write_json(out / 'ledger.json', ledger)
    log(f'LEDGER done in {ledger["seconds"]:.0f}s: {out / "ledger.json"}')


# ------------------------------------------------------------------------------------------- the exemplar
PIECE_RECT = [1475487, 1, 1475487 + 2418, 1 + 2939]     # piece 2012 on the fix sheet grid (piece2012_backface.py)
C1 = 'c20261007T234155626387Z'                          # First Letters candidate 1 (the user's, 10-07)
A_COLS, B_COLS = (0, 1081), (1209, 2418)                 # the exemplar's halves (piece2012_backface.py)


def predict_canvas(model, vol, dev):
    return R.predict(model, vol, 0, vol.shape[1], 0, vol.shape[2], dev)


def decoy(pf, pb, rendered, back_ok, rng, n=200000):
    """Front vs the rendered back face on the exemplar's papyrus: shares at .4/.5/.6, the excess, and the label-free
    separability AUC P(front > back) over random pixels."""
    out = {}
    for name, cols in (('all', (0, pf.shape[1])), ('A', A_COLS), ('B', B_COLS)):
        m = np.zeros(pf.shape, bool)
        m[:, cols[0]:cols[1]] = True
        f = pf[m & rendered]
        b = pb[m & back_ok]
        if len(f) < 100 or len(b) < 100:
            continue
        fs = rng.choice(f, min(n, len(f)), replace=False)
        bs = rng.choice(b, min(n, len(b)), replace=False)
        auc = float(F.auc(np.r_[fs, bs], np.r_[np.ones(len(fs), bool), np.zeros(len(bs), bool)]))
        out[name] = dict(front_ge_50=float((f >= 0.5).mean()), back_ge_50=float((b >= 0.5).mean()),
                         front_ge_40=float((f >= 0.4).mean()), back_ge_40=float((b >= 0.4).mean()),
                         front_ge_60=float((f >= 0.6).mean()), back_ge_60=float((b >= 0.6).mean()),
                         excess_50=float((f >= 0.5).mean() - (b >= 0.5).mean()), front_vs_back_auc=auc)
    return out


def split_rounds(rounds, t):
    """Rounds [(a, b)] with the one that straddles time t split at t: (a, t), (t + 1e-6, b)."""
    out = []
    for a, b in rounds:
        if a <= t < b:
            out += [(a, t), (t + 1e-6, b)]
        else:
            out.append((a, b))
    return out


def exemplar_blocks(p, pos, neg, rendered, tile=256, cap=1500):
    """[(p, y)] per 256-px tile of the exemplar's labelled papyrus (the bootstrap's blocks). A tile keeps at most cap
    of its labelled pixels, chosen by the tile's position only, so every model is read at the same pixels (paired)."""
    out = []
    hh, ww = p.shape
    for y0 in range(0, hh, tile):
        for x0 in range(0, ww, tile):
            sl = (slice(y0, y0 + tile), slice(x0, x0 + tile))
            lab = (pos[sl] | neg[sl]) & rendered[sl]
            if lab.sum() >= 200 and pos[sl][lab].any() and neg[sl][lab].any():
                pv, yv = p[sl][lab].astype(np.float64), pos[sl][lab]
                if len(pv) > cap:
                    keep = np.sort(np.random.default_rng([y0, x0]).choice(len(pv), cap, replace=False))
                    pv, yv = pv[keep], yv[keep]
                out.append((pv, yv))
    return out


def run_exemplar_ledger(pack, out=None, rows='PHerc0211c21fix', seeds=NOISE_SEEDS):
    """The ledger on the user's exemplar (2026-10-08: "we just want to run it on the most recent r25 cleaned
    pherc0211 'good geometry' exemplar"): every round's model trains on the scroll's rows (r25's label set: the
    c21fix rows carry all PHerc0211 labels) with candidate 1 and the whole of piece 2012 held out (the piece-2012
    experiments' rule: labels within BUFFER_PX dropped, voxels zeroed), and is scored on the exemplar's own render
    against the user's CURRENT labels there (absorbed), and front vs back face on its papyrus (generalised)."""
    import torch
    import zarr
    from PIL import Image
    pack = Path(pack)
    ex = json.loads((pack / 'region.json').read_text(encoding='utf-8'))
    out = Path(out) if out else OUT / f'exemplar_{ex["name"]}'
    out.mkdir(parents=True, exist_ok=True)
    ws = R.ws_dir()
    dev = I.device()
    rng = np.random.default_rng(0)
    t_all = time.time()
    regions = [r for r in R.ws_regions(ws) if r['name'].startswith(rows + '_line')]
    snap = out / 'labels_snapshot'
    snap.mkdir(exist_ok=True)
    edits = {}
    for r in regions:
        src = ws / 'labels' / f'{r["name"]}_edits.jsonl'
        if src.exists():
            shutil.copy2(src, snap / src.name)
            edits[r['name']] = I.load_edits(snap / src.name)
    regions = [r for r in regions if edits.get(r['name'])]
    # r25's label set is the stroke logs up to its labels.json time (checked line by line against its labels_snapshot
    # on 2026-10-08: every line's prefix == the snapshot); a round that straddles it is split there, so one ledger
    # point is exactly r25's labels (with the exemplar held out)
    r25_pin = json.loads((ws / 'finetune' / 'r25' / 'labels.json').read_text(encoding='utf-8'))['created_utc']
    r25_t = datetime.fromisoformat(r25_pin).timestamp()
    rounds = split_rounds(round_cutoffs(edits), r25_t)
    cands = json.loads((ws / 'submission_candidates.json').read_text(encoding='utf-8'))['candidates']
    c = next(q for q in cands if q['id'] == C1)
    zones = {c['sheet']: [list(s['sheet_rect']) for s in c['sheet_rects']] + [PIECE_RECT]}
    log(f'{rows}: {len(regions)} lines, {sum(len(v) for v in edits.values())} log lines, {len(rounds)} rounds; held out: '
        f'candidate 1 + piece 2012 on {c["sheet"]} ({len(zones[c["sheet"]])} rects, buffer {BUFFER_PX} px); r25 pinned {r25_pin}')
    log('rounds: ' + '; '.join(f'{datetime.utcfromtimestamp(a).strftime("%m-%d %H:%M")}..'
                               f'{datetime.utcfromtimestamp(b).strftime("%H:%M")}' + ('' if b <= r25_t else ' (after r25)')
                               for a, b in rounds))
    front = np.asarray(zarr.open(ex['zarr'], mode='r')[:])
    back = np.asarray(zarr.open(ex['back_zarr'], mode='r')[:])
    rendered = np.asarray(Image.open(pack / 'valid.png')) > 0
    back_ok = back.max(0) > 0
    L = np.load(pack / 'labels.npz')
    pos, neg = L['pos'] & rendered, L['neg'] & rendered
    lab = pos | neg
    log(f'exemplar {ex["name"]}: {int(rendered.sum()):,} px of papyrus; test labels ink {int(pos.sum()):,} / background '
        f'{int(neg.sum()):,} px')
    valid = {r['name']: np.asarray(Image.open(r['path'] / 'valid.png')) > 0 for r in regions}
    run = make_run(ws, 'PHerc0211', regions, Path(R.base_checkpoint()))
    vols = {}
    base_q = {}
    for r in regions:
        bp = np.load(r['path'] / 'base_prob.npy', mmap_mode='r')
        base_q[r['name']] = (bp, np.sort(np.asarray(bp[::4, ::4])[valid[r['name']][::4, ::4]]))

    def score(model, tag):
        pf = predict_canvas(model, front, dev)
        pb = predict_canvas(model, back, dev)
        blocks = exemplar_blocks(pf, pos, neg, rendered)
        met = metrics(pf[lab].astype(np.float64), pos[lab])
        dec = decoy(pf, pb, rendered, back_ok, rng)
        log(f'{tag}: AP {met["ap"]:.4f} AUC {met["auc"]:.4f} false ink @r.5 {met["false_ink_at_recall50"]:.4f} | front/back '
            f'>=.5 {dec["all"]["front_ge_50"]:.3f}/{dec["all"]["back_ge_50"]:.3f} (A {dec["A"]["front_ge_50"]:.3f}/'
            f'{dec["A"]["back_ge_50"]:.3f}, B {dec["B"]["front_ge_50"]:.3f}/{dec["B"]["back_ge_50"]:.3f}) front-vs-back AUC '
            f'{dec["all"]["front_vs_back_auc"]:.3f}')
        return met, dec, blocks
    ledger = dict(exemplar=ex['name'], rows=rows, created_utc=I.now_utc(), r25_pinned_utc=r25_pin, gap_min=GAP_MIN,
                  held_out=dict(candidate=C1, zones=zones, buffer_px=BUFFER_PX),
                  test=dict(ink_px=int(pos.sum()), background_px=int(neg.sum()), labels_built=json.loads(
                      (pack / 'labels.json').read_text(encoding='utf-8'))), rounds=[])
    base_model = F.load_model(R.base_checkpoint(), dev)[0].eval()
    ledger['base'], ledger['base_decoy'], blocks_base = score(base_model, 'base G12k')
    del base_model
    torch.cuda.empty_cache()
    prev_blocks, last_pix = blocks_base, None
    for k, (a, b) in enumerate(rounds, 1):
        t0 = time.time()
        pix, info_off, n_strokes = {}, dict(ink=[0, 0, 0], notink=[0, 0, 0]), 0
        for r in regions:
            name = r['name']
            n_up, _ = prefix_upto(edits[name], b)
            n_prev, _ = prefix_upto(edits[name], a - 1e-6)
            cls = replay_fast(edits[name], (r['height'], r['width']), n_up)
            p_, n_ = labels_fast(cls, valid[name])
            ys, xs = np.nonzero(p_ | n_)
            pix[name] = (ys, xs, p_[ys, xs].astype(np.int8), np.zeros(len(ys), np.int64))
            bp, smp = base_q[name]
            for e in edits[name][n_prev:n_up]:
                if e.get('erase') or e.get('cls') not in ('ink', 'notink', 'letter') or float(e.get('radius', 0)) > 0 or e.get('turns'):
                    continue
                yy, xx = I.pixels_from_runs(e['pts'])
                ok = (yy >= 0) & (yy < r['height']) & (xx >= 0) & (xx < r['width'])
                yy, xx = yy[ok], xx[ok]
                ok = valid[name][yy, xx]
                yy, xx = yy[ok], xx[ok]
                if not len(yy):
                    continue
                n_strokes += 1
                q = np.searchsorted(smp, np.asarray(bp[yy, xx]), side='right') / len(smp)
                cc = info_off['ink' if e['cls'] == 'letter' else e['cls']]
                cc[0] += len(q)
                cc[1] += int((q >= 0.9).sum())
                cc[2] += int((q < 0.5).sum())
        offered = {kk: dict(px=v[0], top_decile=v[1] / max(v[0], 1), bottom_half=v[2] / max(v[0], 1)) for kk, v in info_off.items()}
        offered['corrections_px'] = info_off['notink'][1] + info_off['ink'][2]
        offered['strokes'] = n_strokes
        model, info = train_state(run, pix, vols, dev, zones=zones)
        met, dec, blocks = score(model, f'round {k}')
        rec = dict(round=k, start_utc=datetime.utcfromtimestamp(a).isoformat(), end_utc=datetime.utcfromtimestamp(b).isoformat(),
                   includes_r25_labels_only=bool(b <= r25_t), offered=offered, training=info, metrics=met, decoy=dec,
                   delta_vs_previous=dict(ap=bootstrap_delta(prev_blocks, blocks, 'ap'),
                                          false_ink_at_recall50=bootstrap_delta(prev_blocks, blocks, 'false_ink_at_recall50')),
                   delta_vs_base=dict(ap=bootstrap_delta(blocks_base, blocks, 'ap'), auc=bootstrap_delta(blocks_base, blocks, 'auc')),
                   seconds=round(time.time() - t0, 1))
        ledger['rounds'].append(rec)
        I.write_json(out / 'ledger.json', ledger)
        log(f'round {k} ({rec["start_utc"][5:16]}..{rec["end_utc"][11:16]}): {n_strokes} strokes, corrections '
            f'{offered["corrections_px"]:,} px; {rec["training"]["ink"]:,} ink / {rec["training"]["background"]:,} bg px train | '
            f'AP vs prev {rec["delta_vs_previous"]["ap"]["mean"]:+.4f} [{rec["delta_vs_previous"]["ap"]["lo"]:+.4f}, '
            f'{rec["delta_vs_previous"]["ap"]["hi"]:+.4f}] | {rec["seconds"]:.0f}s')
        prev_blocks, last_pix = blocks, pix
        del model
        torch.cuda.empty_cache()
    # the floor: the last round again with other batch orders (what a re-train alone moves)
    ledger['noise'] = []
    if last_pix is not None:
        for sd in seeds:
            model, info = train_state(run, last_pix, vols, dev, seed=sd, zones=zones)
            met, dec, blocks = score(model, f'last round, batch seed {sd}')
            ledger['noise'].append(dict(seed=sd, metrics=met, decoy=dec, training=info,
                                        delta_vs_last=dict(ap=bootstrap_delta(prev_blocks, blocks, 'ap'))))
            del model
            torch.cuda.empty_cache()
    ledger['seconds'] = round(time.time() - t_all, 1)
    I.write_json(out / 'ledger.json', ledger)
    log(f'EXEMPLAR LEDGER done in {ledger["seconds"]:.0f}s: {out / "ledger.json"}')


# ------------------------------------------------------------------------------------------------- selftest
def selftest():
    import tempfile
    rng = np.random.default_rng(1)
    ok = 0
    # replay_fast == readerv2_annotate.replay (codes), incl. erase, overpaint, unsure, a brush stroke
    tmp = Path(tempfile.mkdtemp(prefix='ledger_st_'))
    try:
        shape = (180, 520)
        edits = []
        for k in range(30):
            y0, x0 = int(rng.integers(0, 160)), int(rng.integers(0, 480))
            pts = []
            for y in range(y0, y0 + int(rng.integers(3, 20))):
                pts += [[x0, y], [x0 + int(rng.integers(5, 40)), y]]
            edits.append(dict(t=f'2026-10-08T0{k % 10}:00:00+00:00', cls=['ink', 'notink', 'unsure', 'letter'][k % 4],
                              erase=bool(k % 7 == 6), radius=0, pts=pts, view={}))
        edits.append(dict(t='2026-10-08T09:30:00+00:00', cls='ink', erase=False, radius=5, pts=[[20, 20], [80, 60]], view={}))
        (tmp / 'X_edits.jsonl').write_text('\n'.join(json.dumps(e) for e in edits) + '\n')
        cls_r, depth, stroke, ed = R.replay(tmp, 'X', shape)
        cls_f = replay_fast(ed, shape)
        assert np.array_equal(cls_r, cls_f), 'replay_fast differs from readerv2_annotate.replay'
        cls_p = replay_fast(ed, shape, 12)
        assert (cls_p != cls_f).any() and np.array_equal(cls_p, replay_fast(ed[:12], shape)), 'prefix replay'
        ok += 1
        # labels_fast == label_region's pos / neg (bands narrower than the line: the margin path)
        valid = rng.random(shape) > 0.05
        pos_r, neg_r, _, _, _ = R.label_region(cls_r, depth, valid)
        pos_f, neg_f = labels_fast(cls_r, valid, band=97)
        assert np.array_equal(pos_r, pos_f) and np.array_equal(neg_r, neg_f), \
            f'labels_fast differs: pos {int((pos_r != pos_f).sum())} neg {int((neg_r != neg_f).sum())} px'
        ok += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # rounds: pauses > 45 min cut sessions
    ev = {'A': [dict(t='2026-10-08T01:00:00+00:00'), dict(t='2026-10-08T01:20:00+00:00')],
          'B': [dict(t='2026-10-08T03:00:00+00:00'), dict(t='2026-10-08T01:40:00+00:00')]}
    rr = round_cutoffs(ev)
    assert len(rr) == 2 and rr[0][1] == ts('2026-10-08T01:40:00+00:00'), rr
    n, back = prefix_upto(ev['B'], ts('2026-10-08T02:00:00+00:00'))
    assert n == 2 and back == 1, (n, back)              # the out-of-order line counted where it stands
    ok += 1
    # the split: deterministic, only eligible tiles, buffers
    pos = np.zeros((50, 5000), bool)
    neg = np.zeros((50, 5000), bool)
    pos[:, 100:4900:7] = True
    neg[:, 103:4900:5] = True
    t1, e1 = choose_tiles({'L1': (pos, neg)}, frac=0.5, tile_w=500, min_px=100)
    t2, e2 = choose_tiles({'L1': (pos, neg)}, frac=0.5, tile_w=500, min_px=100)
    assert t1 == t2 and e1 == 10 and 0 < len(t1.get('L1', [])) < 10, (t1, e1)
    hm = held_mask((50, 5000), [(1000, 1500)], buffer=20)
    assert hm[:, 980:1520].all() and not hm[:, 979].any() and not hm[:, 1520].any(), 'held mask = tile + buffer'
    ok += 1
    # metrics: matched false ink and the paired bootstrap on a known shift
    y = np.r_[np.ones(100, bool), np.zeros(400, bool)]
    p1 = np.r_[np.linspace(0.6, 1.0, 100), np.linspace(0.0, 0.7, 400)]
    m1 = metrics(p1, y)
    assert abs(m1['false_ink_at_recall50'] - float((p1[~y] >= p1[y][np.argsort(-p1[y])][49]).mean())) < 1e-12
    p2 = np.r_[p1[:100], p1[100:] * 0.5]
    blocks1 = [(p1[i::5], y[i::5]) for i in range(5)]
    blocks2 = [(p2[i::5], y[i::5]) for i in range(5)]
    d = bootstrap_delta(blocks1, blocks2, 'ap', reps=200)
    assert d['lo'] > 0 and d['mean'] > 0, d
    assert split_rounds([(0, 10), (20, 30)], 25) == [(0, 10), (20, 25), (25 + 1e-6, 30)]
    assert split_rounds([(0, 10), (20, 30)], 15) == [(0, 10), (20, 30)]
    for k, one in METRIC_ONE.items():                    # the bootstrap's single-metric path == metrics()
        assert abs(one(p2, y) - metrics(p2, y)[k]) < 1e-12, k
    # the exemplar's blocks: deterministic per-tile subsample, the same pixels for any p (pairing holds)
    rs = np.random.default_rng(3)
    posx = rs.random((600, 700)) < 0.2
    negx = ~posx & (rs.random((600, 700)) < 0.8)
    rend = np.ones((600, 700), bool)
    ba = exemplar_blocks(rs.random((600, 700)), posx, negx, rend, cap=500)
    bb = exemplar_blocks(rs.random((600, 700)), posx, negx, rend, cap=500)
    assert len(ba) == len(bb) == 9 and all(len(a[0]) == 500 and np.array_equal(a[1], b[1]) for a, b in zip(ba, bb))
    pp = rs.random((600, 700))
    bc = exemplar_blocks(pp, posx, negx, rend, cap=10 ** 9)
    assert sum(len(a[0]) for a in bc) == int((posx | negx).sum()), 'uncapped blocks cover every label'
    ok += 1
    print(f'ink_round_ledger selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('run')
    a.add_argument('--scroll', default='PHerc0211')
    a.add_argument('--out', default=str(OUT))
    a = sub.add_parser('exemplar')
    a.add_argument('pack')
    a.add_argument('--out')
    sub.add_parser('selftest')
    args = ap.parse_args()
    if args.cmd == 'selftest':
        selftest()
    elif args.cmd == 'exemplar':
        run_exemplar_ledger(args.pack, args.out)
    else:
        run_ledger(args.scroll, Path(args.out))


if __name__ == '__main__':
    main()
