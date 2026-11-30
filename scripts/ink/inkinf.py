"""Stroke influence for the ink fine-tunes: which training strokes pushed a marked spot of a run's map toward a false
positive or a false negative? Contract with the C++ tool inkaudit.exe: docs/inkaudit.md.

User 2026-10-08: "start bringing up tracin gradient rollback, please, and a last-layer influence diagnostic tool ...
have it give me a list of strokes that contributed to the false positive/negative classification" and "unit and
functional test the heck out of it". TracIn: Pruthi, Liu, Kale, Sundararajan, "Estimating Training Data Influence by
Tracing Gradient Descent", NeurIPS 2020 (arXiv 2002.08484).

A fine-tune here is readerv2_annotate.train: 400 SGD steps (Nesterov momentum .9, weight decay, gradient clipping,
fp16 autocast with loss scaling) from the base checkpoint on batches of 16 patches drawn from the run's label windows,
loss = masked BCE (label smoothing .5) + soft Dice + (anchored recipe) BCE toward the frozen base on unlabelled
papyrus. Every labelled pixel belongs to one SOURCE PART: the pixels a stroke painted, or the 20-48 px background
ring the trainer puts around a complete letter (around ordinary ink in legacy snapshots). The nearest eligible
stroke owns each ring pixel. The anchor pixels are one more source.

Engines (each writes <results>/<req>.<engine>.json):
  lastlayer  An influence function on the output head (task_heads.ink, a 1x1 conv: 33 parameters) of the run's own
             model: the exact head Hessian over every patch the run trained on (BCE and anchor curvature, the
             features frozen), G_k = the head gradient of each stroke's pixels over those patches; the predicted
             change of the marked value from removing stroke k is gq H^-1 G_k (Koh & Liang 2017, restricted to the
             last layer as TracIn's paper does for its influence-function baseline).
  rollback   The run's 400 steps REPLAYED exactly (its windows, the same seed and batches, momentum, clipping, loss
             scaling; checked against the run's own model). The head update each source caused is accumulated with
             its momentum carried forward (eta_eff); the marked value is recomputed at the final features with that
             update rolled back. Exact for the head: the per-source updates sum to the head's whole trajectory.
  tracin     TracIn over the same replay on the WHOLE network (34.5 M parameters): at every step each pixel's loss
             gradient is projected by one forward-mode JVP onto a momentum-weighted sum of current and FUTURE
             mark gradients. A second replay revisits checkpointed refresh intervals backwards to carry that future
             direction without storing a whole-network momentum buffer per source. Nesterov momentum, clipping,
             weight decay and skipped fp16 steps are included. The mark gradient is refreshed every `refresh` steps.
             Source contributions must conserve the independent optimizer first-order account; the separate
             nonlinear/refresh residual measures how that account differs from the actual probability change.

    python/.venv/Scripts/python.exe scripts/ink/inkinf.py explain <request.json> [--refresh N]
    python/.venv/Scripts/python.exe scripts/ink/inkinf.py check-stroke <request.json> <engine> <qid> <region> <index>
    python/.venv/Scripts/python.exe scripts/ink/inkinf.py runs [--workspace W]
    python/.venv/Scripts/python.exe scripts/ink/inkinf.py selftest            (unit tests: scripts/ink/inkinf_test.py)
    python/.venv/Scripts/python.exe scripts/ink/inkinf.py ftest <name> ...    (functional tests on real runs, GPU)

GPU: an orchestrator job keeps its card (ORCH_JOB_ID); a direct run pins the card the machine file's 'explain' role names
(configs/machine.json; on SPICYBOY the RTX PRO 4000, never the annotation card), or nothing without a machine file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / 'scripts' / 'first_letters', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import fl10_ink_hunt as H0  # noqa: E402  -- the machine file (configs/machine.json): the explain card, by role
EXPLAIN_GPU = H0.role_uuid('explain')     # None without a machine file: the caller's card, or whatever CUDA offers
PRO4000 = EXPLAIN_GPU                     # the name the tests know (SPICYBOY: the RTX PRO 4000, never the annotation card)
if EXPLAIN_GPU and not os.environ.get('ORCH_JOB_ID'):
    os.environ.setdefault('RV2A_GPU', EXPLAIN_GPU)
import readerv2_annotate as R  # noqa: E402
import ink_evidence as E  # noqa: E402

R.GPU = {}                           # no per-process memory fraction: that cap is the shared PRO 6000's
F, H = R.F, R.H
ROOT = R.ROOT
EVID = ROOT / 'output/ink_influence_20261008'
ENGINES = ('lastlayer', 'rollback', 'tracin')
PAINTED, RING = 0, 1
PART_NAMES = ('painted', 'ring')
IGNORE = -1
HEAD_DIM = 33                        # task_heads.ink: 32 weights + bias
REFRESH = 10                         # tracin: the mark's gradient is recomputed every REFRESH steps
DAMPING = 1e-3                       # lastlayer: H + DAMPING * mean(diag H) * I
MAP_TOL = 0.02                      # uint8 map + fp16 inference vs differentiable fp32 query
REPLAY_VALUE_TOL = 0.005
REPLAY_WEIGHTS_TOL = 0.005
HEAD_CLOSURE_TOL = 0.02
REQUEST_FORMAT, RESULT_FORMAT = 'inkaudit_request_v1', 'inkaudit_result_v1'


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ----------------------------------------------------------------------------------------------------- protocol
def now_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime())


def write_json(path, obj):
    """Atomic (tmp + rename), retried while a reader holds the target (WinError 5/32 on this machine)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf-8')
    for i in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 49:
                raise
            time.sleep(0.1)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def runs_from_pixels(ys, xs):
    """Pixels -> radius-0 pixel runs [[x0, y], [x1, y], ...] (row-major, the annotator's stroke convention)."""
    ys, xs = np.asarray(ys, np.int64), np.asarray(xs, np.int64)
    if ys.size == 0:
        return []
    order = np.lexsort((xs, ys))
    ys, xs = ys[order], xs[order]
    keep = np.r_[True, (np.diff(ys) != 0) | (np.diff(xs) != 0)]          # duplicates collapse
    ys, xs = ys[keep], xs[keep]
    brk = np.nonzero((np.diff(ys) != 0) | (np.diff(xs) != 1))[0]
    starts, ends = np.r_[0, brk + 1], np.r_[brk, ys.size - 1]
    out = []
    for s, e in zip(starts, ends):
        out.append([int(xs[s]), int(ys[s])])
        out.append([int(xs[e]), int(ys[e])])
    return out


def pixels_from_runs(pts):
    """Radius-0 pixel runs -> (ys, xs). A malformed run list is an error, never a guess."""
    q = np.asarray(pts, np.int64).reshape(-1, 2)
    if len(q) % 2:
        raise ValueError(f'pixel runs need point pairs, got {len(q)} points')
    q = q.reshape(-1, 2, 2)
    if len(q) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if (q[:, 0, 1] != q[:, 1, 1]).any() or (q[:, 1, 0] < q[:, 0, 0]).any():
        raise ValueError('a pixel run must stay on one row and run left to right')
    lens = q[:, 1, 0] - q[:, 0, 0] + 1
    ys = np.repeat(q[:, 0, 1], lens)
    starts = np.repeat(q[:, 0, 0] - np.r_[0, np.cumsum(lens)[:-1]], lens)
    xs = starts + np.arange(lens.sum())
    return ys, xs


def results_dir(request_path):
    """W/audit/requests/<req>.json -> W/audit/results/ (a test can put its requests anywhere)."""
    return Path(request_path).resolve().parent.parent / 'results'


class Status:
    def __init__(self, request_path, req_id, job=None):
        self.path = results_dir(request_path) / f'{req_id}.status.json'
        self.d = dict(request=req_id, state='running', stage='starting', progress=0.0, engines_done=[], message='',
                      updated_utc=now_utc(), job=job)
        self.t_last = 0.0

    def set(self, force=True, **kw):
        self.d.update(kw, updated_utc=now_utc())
        if force or time.time() - self.t_last > 5:
            write_json(self.path, self.d)
            self.t_last = time.time()


def read_request(path, ws_override=None):
    q = read_json(path)
    if q.get('format') != REQUEST_FORMAT:
        raise ValueError(f'{path}: format {q.get("format")!r}, expected {REQUEST_FORMAT!r}')
    for k in ('id', 'run', 'scroll', 'queries'):
        if k not in q:
            raise ValueError(f'{path}: missing {k!r}')
    q['engines'] = [e for e in (q.get('engines') or list(ENGINES))]
    bad = [e for e in q['engines'] if e not in ENGINES]
    if bad:
        raise ValueError(f'{path}: unknown engines {bad} (known: {list(ENGINES)})')
    q['top'] = int(q.get('top', 40))
    q['workspace'] = str(ws_override or q.get('workspace') or R.ws_dir())
    seen = set()
    for i, m in enumerate(q['queries']):
        for k in ('qid', 'region', 'kind', 'pts'):
            if k not in m:
                raise ValueError(f'{path}: query {i} lacks {k!r}')
        if m['kind'] not in ('fp', 'fn'):
            raise ValueError(f'{path}: query {m["qid"]}: kind {m["kind"]!r} (fp or fn)')
        if m['qid'] in seen:
            raise ValueError(f'{path}: duplicate qid {m["qid"]}')
        seen.add(m['qid'])
        pixels_from_runs(m['pts'])                        # validates
    if not q['queries']:
        raise ValueError(f'{path}: no queries')
    return q


# ---------------------------------------------------------------------------------------------------- the run
@dataclass
class Run:
    ws: Path
    name: str
    dir: Path
    scroll: str
    regions: dict                     # name -> workspace region (region.json merged)
    names: list                       # the run's regions of this scroll, in workspace order
    summary: dict                     # labels.json
    receipt: dict                     # <scroll>/fold_all/receipt.json
    recipe: str
    anchor: float
    base_ckpt: Path
    model_path: Path
    edits: dict = field(default_factory=dict)       # region -> the snapshot's edit lines


def standard_recipe_problems(receipt):
    """Why a run is NOT the stock readerv2_annotate.train recipe (empty = replayable)."""
    want = dict(steps=R.STEPS, batch=R.BATCH, lr=R.LR, momentum=R.MOMENTUM, weight_decay=R.WD, warmup=R.WARMUP,
                clip=R.CLIP, label_smoothing=F.LABEL_SMOOTHING, seed=R.SEED)
    out = []
    # 2026-10-13: readerv2_annotate.train switched to AdamW (user: "switch everything to AdamW"); a receipt from before
    # names no optimizer = momentum SGD. The exact replay below (TracIn's momentum coefficients, the rollback) is derived
    # for momentum SGD only, so an AdamW run is refused here with that reason -- never replayed as if it were SGD
    opt = receipt.get('optimizer') or 'sgd'
    if opt != 'sgd':
        out.append(f'optimizer {opt}: the exact replay (TracIn / rollback) is derived for momentum SGD')
        return out
    if 'windows' not in receipt:
        out.append('its receipt lists no windows (a custom training loop)')
    for k, v in want.items():
        if k not in receipt:
            out.append(f'its receipt has no {k}')
        elif not math.isclose(float(receipt[k]), float(v), rel_tol=1e-9):
            out.append(f'{k} {receipt[k]} != the stock {v}')
    rec = receipt.get('recipe')
    if rec not in R.RECIPES:
        out.append(f'recipe {rec!r} unknown')
    elif not math.isclose(float(receipt.get('anchor_weight', -1)), R.RECIPES[rec]):
        out.append(f'anchor weight {receipt.get("anchor_weight")} != {R.RECIPES[rec]} of {rec}')
    if list(receipt.get('windows_z', R.WINDOWS)) != list(R.WINDOWS):
        out.append(f'windows_z {receipt.get("windows_z")} != {list(R.WINDOWS)}')
    return out


def exemplar_regions(exemplars_dir):
    """Exemplar packs (scripts/inkaudit/make_exemplar.py: <audit>/exemplars/<name>/region.json): extra lines a mark can
    sit on -- the user's cleaned "good geometry" (user 2026-10-08) -- outside the annotator's workspace.json."""
    out = {}
    d = Path(exemplars_dir) if exemplars_dir else None
    if d and d.is_dir():
        for rj in sorted(d.glob('*/region.json')):
            reg = read_json(rj)
            reg['path'] = rj.parent
            out[reg['name']] = reg
    return out


def stock_receipt(ws, run_dir, scroll):
    """The receipt readerv2_annotate.train would write for a run's 'all' model, before any window is known: the stock
    recipe (an untrained run that make_loo(into_run=True) trains)."""
    rec = R.recipe(ws, run_dir)
    return dict(scroll=scroll, fold='all', steps=R.STEPS, batch=R.BATCH, lr=R.LR, momentum=R.MOMENTUM, weight_decay=R.WD,
                warmup=R.WARMUP, clip=R.CLIP, label_smoothing=F.LABEL_SMOOTHING, seed=R.SEED, recipe=rec,
                anchor_weight=R.RECIPES[rec], windows_z=list(R.WINDOWS), windows=[],
                base_checkpoint=str(R.base_checkpoint()), base_sha256=(R.config().get('model') or {}).get('sha256'))


def load_run(ws, run, scroll, exemplars_dir=None, untrained=False):
    ws = Path(ws)
    d = ws / 'finetune' / run
    if not d.is_dir() and (ws / 'audit' / 'runs' / run).is_dir():
        d = ws / 'audit' / 'runs' / run                 # a leave-one-out run (make_loo): the audit's own, not the annotator's
    if not d.is_dir():
        raise SystemExit(f'run {run}: no {d}')
    model_path = d / scroll / 'fold_all' / 'model.pth'
    rp = d / scroll / 'fold_all' / 'receipt.json'
    if untrained and not rp.exists():
        receipt = stock_receipt(ws, d, scroll)            # labels, no model yet: make_loo(into_run=True) trains it
    elif not model_path.exists() or not rp.exists():
        raise SystemExit(f'run {run}: no {scroll}/fold_all model + receipt (a run trains one model per scroll)')
    else:
        receipt = read_json(rp)
    probs = standard_recipe_problems(receipt)
    if probs:
        raise SystemExit(f'run {run} cannot be replayed by inkinf: ' + '; '.join(probs))
    summary = read_json(d / 'labels.json')
    regs = {r['name']: r for r in R.ws_regions(ws)}
    for n, reg in exemplar_regions(exemplars_dir).items():          # marks only: exemplars carry no training labels
        regs.setdefault(n, reg)
    want = [n for n, s in summary['regions'].items() if s['scroll'] == scroll]
    gone = [n for n in want if n not in regs]
    if gone:
        raise SystemExit(f'run {run}: its regions {gone} are no longer in the workspace (retired): cannot rebuild its '
                         'windows')
    names = [n for n in regs if n in want and (d / f'labels_{n}.npz').exists()]
    missing = [n for n in want if not (d / f'labels_{n}.npz').exists()       # a region with nothing painted has none
               and (summary['regions'][n].get('ink_px', 0) or summary['regions'][n].get('background_px', 0))]
    if missing:
        raise SystemExit(f'run {run}: labels_<region>.npz missing for {missing}')
    base = R.TE.local_path(receipt.get('base_checkpoint') or R.base_checkpoint())   # a receipt's absolute path, re-based
    rec = receipt['recipe']
    if (d / 'recipe.json').exists() and read_json(d / 'recipe.json')['recipe'] != rec:
        raise ValueError('the pinned recipe differs from the training receipt')
    out = Run(ws=ws, name=run, dir=d, scroll=scroll, regions=regs, names=names, summary=summary, receipt=receipt,
              recipe=rec, anchor=float(R.RECIPES[rec]), base_ckpt=base, model_path=model_path)
    for n in names:
        out.edits[n] = load_edits(d / 'labels_snapshot' / f'{n}_edits.jsonl')
    return out


def load_edits(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s] if path.exists() else []


def zones_of(run):
    """{sheet: [source rects]} held out when the run trained: its labels.json's no_train_areas (the workspace's then),
    resolved over the run's regions exactly as readerv2_annotate.no_train_zones does."""
    areas, out = run.summary.get('no_train_areas') or [], {}
    if areas:
        for n, reg in run.regions.items():
            if R.scroll_of(reg) == run.scroll:
                for _, _, src in R.no_train_parts(reg, areas):
                    out.setdefault(reg['sheet'], []).append(src)
    for sheet, rects in ((run.receipt or {}).get('hold_out_zones') or {}).items():   # a leave-one-out run's own zones
        out.setdefault(sheet, []).extend([list(r) for r in rects])
    return out


# ------------------------------------------------------------------------------------------------------ sources
@dataclass
class Sources:
    region: list = field(default_factory=list)
    index: list = field(default_factory=list)
    key: dict = field(default_factory=dict)          # (region, index) -> row

    @property
    def n(self):
        return len(self.region)

    @property
    def anchor(self):
        return 2 * self.n                            # the anchor's id, after every part

    def row(self, region, index):
        k = (region, int(index))
        if k not in self.key:
            self.key[k] = len(self.region)
            self.region.append(region)
            self.index.append(int(index))
        return self.key[k]


def ring_owner(pos, stroke, ring, tile=2048, margin=64):
    """The stroke index of the nearest painted-ink pixel for every ring pixel (column bands with a margin past the
    ring's 48 px reach, so a band's EDT is exact for its interior)."""
    from scipy import ndimage
    hh, ww = pos.shape
    owner = np.full(int(ring.sum()), -1, np.int64)
    ry, rx = np.nonzero(ring)
    for a in range(0, ww, tile):
        b = min(ww, a + tile)
        sel = (rx >= a) & (rx < b)
        if not sel.any():
            continue
        a0, b0 = max(0, a - margin), min(ww, b + margin)
        ink = pos[:, a0:b0]
        if not ink.any():
            raise AssertionError('ring pixels without ink within the margin')
        _, (iy, ix) = ndimage.distance_transform_edt(~ink, return_indices=True)
        yy, xx = ry[sel], rx[sel] - a0
        owner[sel] = stroke[:, a0:b0][iy[yy, xx], ix[yy, xx]]
    if (owner < 0).any():
        raise AssertionError('a ring pixel whose nearest ink has no stroke')
    return owner


def region_sources(L, edits, region, sources):
    """One region's labelled pixels (crop frame) and their source part ids: (ys, xs, val (1 ink / 0 background),
    part ids). Painted ink and painted not-ink -> the painting stroke's PAINTED part; ring pixels -> the RING part of
    the nearest complete-letter stroke, or the nearest ink stroke in a legacy all-ink snapshot."""
    pos, neg, stroke = np.asarray(L['pos']), np.asarray(L['neg']), np.asarray(L['stroke'])
    if (pos & neg).any():
        raise AssertionError(f'{region}: a pixel is both ink and background')
    if (pos & (stroke < 0)).any():
        raise AssertionError(f'{region}: an ink label pixel no stroke painted')
    painted_neg = neg & (stroke >= 0)
    ring = neg & (stroke < 0)
    for m, want in ((pos, ('ink', 'letter')), (painted_neg, ('notink',))):
        idx = np.unique(stroke[m])
        wrong = [int(i) for i in idx if edits[int(i)].get('cls') not in want or edits[int(i)].get('erase')]
        if wrong:
            raise AssertionError(f'{region}: {want} label pixels painted by strokes {wrong[:5]} of another class')
    ys, xs = np.nonzero(pos | neg)
    val = pos[ys, xs].astype(np.int8)
    part = np.full(ys.size, IGNORE, np.int64)
    st = stroke[ys, xs]
    painted = st >= 0
    rows = {int(i): sources.row(region, int(i)) for i in np.unique(st[painted])}
    lut_idx = np.array(sorted(rows), np.int64)
    lut_row = np.array([rows[i] for i in lut_idx], np.int64)
    part[painted] = 2 * lut_row[np.searchsorted(lut_idx, st[painted])] + PAINTED
    if ring.any():
        # Complete-letter strokes generate rings in current snapshots. Older
        # snapshots stored rings around ordinary ink before that class existed.
        letter_ids = [i for i, edit in enumerate(edits) if edit.get('cls') == 'letter' and not edit.get('erase')]
        letters = pos & np.isin(stroke, letter_ids) if letter_ids else None
        own = ring_owner(letters if letters is not None and letters.any() else pos, stroke, ring)
        rmask = ring[ys, xs]                          # same row-major order as np.nonzero(ring)
        rows_r = np.array([sources.row(region, int(i)) for i in own], np.int64)
        part[rmask] = 2 * rows_r + RING
    if (part < 0).any():
        raise AssertionError(f'{region}: {int((part < 0).sum())} labelled pixels without a source')
    return ys, xs, val, part


# ---------------------------------------------------------------------------------------------------- windows
class VolCache:
    """A region volume that serves reads from blocks already read (counterfactual retrains re-cut the same
    windows); anything else goes to the zarr."""

    def __init__(self, vol):
        self.vol, self.blocks = vol, []
        self.shape = vol.shape

    def __getitem__(self, key):
        _, rs, cs = key
        for (r0, r1, c0, c1), a in self.blocks:
            if r0 <= rs.start and rs.stop <= r1 and c0 <= cs.start and cs.stop <= c1:
                return a[:, rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0]
        a = np.asarray(self.vol[:, rs, cs])
        self.blocks.append(((rs.start, rs.stop, cs.start, cs.stop), a))
        return a


def labelled_pixels(run, sources, labels_of=None):
    """Per region of the run: crop-frame labelled pixels with values and source parts. labels_of(name) -> the
    label arrays (default: the run's labels_<region>.npz; a counterfactual passes re-replayed labels)."""
    out = {}
    for n in run.names:
        L = labels_of(n) if labels_of else np.load(run.dir / f'labels_{n}.npz')
        out[n] = region_sources({k: L[k] for k in ('pos', 'neg', 'stroke')}, run.edits[n], n, sources)
    return out


_BAD = {}


def bad_of(run, n):
    """The bad pixels region n's training left out (annotator.exe's bad layer, 2026-10-08): (crop mask, source rows,
    source cols) from the run's labels_<n>.npz 'bad' (build_labels' snapshot), or None. The trainer zeroes them in its
    windows and the maps zero them in the input; the rebuilt windows and the queries read the volume the same way."""
    k = (str(run.dir), n)
    if k not in _BAD:
        b = None
        p = run.dir / f'labels_{n}.npz'
        if p.exists():
            with np.load(p) as L:
                m = L['bad'] if 'bad' in L.files else None
            if m is not None and m.any():
                b = (m,) + tuple(R.bad_source_pixels(run.regions[n]['fragments'], m))
        _BAD[k] = b
    return _BAD[k]


def region_volume(run, n):
    """Region n's volume behind a block cache, its bad pixels (bad_of) read as zero."""
    b = bad_of(run, n)
    vol = R.open_volume(run.regions[n])
    return VolCache(R.BadZeroed(vol, b[1], b[2]) if b else vol)


def build_windows(run, pix, vols=None, drop_parts=None, zones=None):
    """readerv2_annotate.training_windows(fold 'all') rebuilt from sparse labelled pixels, with a parallel source-part
    array per window. pix: {region: (ys, xs, val, part)}; drop_parts: part ids whose pixels are unlabelled here;
    zones: {sheet: [source rects]} held out (labels within BUFFER_PX dropped, voxels zeroed), default the run's own.
    Order, extents, blanking and labels are the trainer's exactly (ftest windows checks it byte for byte)."""
    zones = zones_of(run) if zones is None else zones
    wins, srcs = [], []
    vols = {} if vols is None else vols
    for n in run.names:
        reg = run.regions[n]
        ys, xs, val, part = pix[n]
        if drop_parts is not None and len(drop_parts):
            keep = ~np.isin(part, drop_parts)
            ys, xs, val, part = ys[keep], xs[keep], val[keep], part[keep]
        frs = reg['fragments']
        fid = np.full(ys.size, -1, np.int64)
        sx = np.full(ys.size, -1, np.int64)
        sy = np.full(ys.size, -1, np.int64)
        for i, f in enumerate(frs):                   # pixel_maps: a later fragment overwrites an earlier one
            c0, r0, c1, r1 = f['crop']
            m = (xs >= c0) & (xs < c1) & (ys >= r0) & (ys < r1)
            fid[m] = i
            sx[m] = f['source'][0] + xs[m] - c0
            sy[m] = f['source'][1] + ys[m] - r0
        sel = fid >= 0
        zr = zones.get(reg.get('sheet'), [])
        if zr and sel.any():
            near = np.zeros(ys.size, bool)
            for x0, y0, x1, y1 in zr:
                near |= (sx >= x0 - R.BUFFER_PX) & (sx < x1 + R.BUFFER_PX) & (sy >= y0 - R.BUFFER_PX) & \
                        (sy < y1 + R.BUFFER_PX)
            sel &= ~near
        if not sel.any():
            continue
        if n not in vols:
            vols[n] = region_volume(run, n)
        vol = vols[n]
        bad = bad_of(run, n)
        # training_windows takes the selected pixels in row-major crop order (np.nonzero(sel))
        o = np.lexsort((xs[sel], ys[sel]))
        s_y, s_x, v, fr, pt = sy[sel][o], sx[sel][o], val[sel][o].astype(np.int8), fid[sel][o], part[sel][o]
        for i in np.unique(fr):
            m = fr == i
            r0, r1 = max(0, int(s_y[m].min()) - R.PATCH), min(vol.shape[1], int(s_y[m].max()) + R.PATCH + 1)
            c0, c1 = max(0, int(s_x[m].min()) - R.PATCH), min(vol.shape[2], int(s_x[m].max()) + R.PATCH + 1)
            w = R.Window(vol, r0, r1, c0, c1, s_y, s_x, v)
            ws_ = np.full(w.lab.shape, IGNORE, np.int64)
            inside = (s_y >= r0) & (s_y < r1) & (s_x >= c0) & (s_x < c1)
            ws_[s_y[inside] - r0, s_x[inside] - c0] = pt[inside]
            if zr:
                w.blank(zr)
                ws_[w.lab < 0] = IGNORE
            if bad is not None and w.blank_pixels(bad[1], bad[2]):     # the trainer's order: zones, then bad pixels
                ws_[w.lab < 0] = IGNORE
            if len(w.pos) or len(w.neg):
                if ((ws_ >= 0) != (w.lab >= 0)).any():
                    raise AssertionError(f'{n}: window labels and sources disagree')
                wins.append(w)
                srcs.append(ws_)
    return wins, srcs


def check_windows(wins, receipt):
    """The rebuilt windows must be the run's: same count, order, shapes and label counts (receipt.json)."""
    want = receipt['windows']
    have = [E.window_record(w, format=want[i].get('format')) if i < len(want) and 'sha256' in want[i] else
            dict(shape=list(w.vol.shape), ink=len(w.pos), background=len(w.neg)) for i, w in enumerate(wins)]
    if have != want:
        diff = next((i for i, (a, b) in enumerate(zip(have, want)) if a != b), min(len(have), len(want)))
        raise SystemExit(f'the rebuilt windows are not the run\'s ({len(have)} vs {len(want)}; first difference at '
                         f'window {diff}: {have[diff] if diff < len(have) else None} vs '
                         f'{want[diff] if diff < len(want) else None}): its labels or regions changed since, or it '
                         'trained with in-process hold-outs')


# ------------------------------------------------------------------------------------------------- batch plan
def make_plan(wins, steps=None, batch=None, seed=None):
    """readerv2_annotate.sample_batch's draws, step by step, as (window, row, col, layer, rot90 k, mirror): the same
    rng calls in the same order, so batch_arrays(plan[t]) is sample_batch's t-th batch bit for bit."""
    steps, batch, seed = steps or R.STEPS, batch or R.BATCH, R.SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    wp = np.array([len(w.pos) for w in wins], np.float64)
    wn = np.array([len(w.neg) for w in wins], np.float64)
    plan = np.zeros((steps, batch, 6), np.int64)
    for t in range(steps):
        for b in range(batch):
            want_pos = rng.random() < 0.5 and wp.sum() > 0 or wn.sum() == 0
            weights = wp if want_pos else wn
            wi = int(rng.choice(len(wins), p=weights / weights.sum()))
            w = wins[wi]
            pts = w.pos if want_pos else w.neg
            pr, pc = pts[rng.integers(len(pts))]
            hh, ww = w.lab.shape
            r = int(np.clip(pr - rng.integers(R.PATCH // 4, 3 * R.PATCH // 4), 0, max(0, hh - R.PATCH)))
            c = int(np.clip(pc - rng.integers(R.PATCH // 4, 3 * R.PATCH // 4), 0, max(0, ww - R.PATCH)))
            z = int(rng.integers(0, w.vol.shape[0] - R.Z_DEPTH + 1))
            k = int(rng.integers(4))
            flip = int(rng.random() < 0.5)
            plan[t, b] = (wi, r, c, z, k, flip)
    return plan


def batch_arrays(wins, srcs, plan_t):
    """One step's batch from the plan: x (B, 17, 128, 128) uint8, labels (B, 128, 128) int8, source parts
    (B, 128, 128) int64 (-1 = unlabelled), cut and turned exactly as sample_batch does."""
    b_ = len(plan_t)
    x = np.zeros((b_, R.Z_DEPTH, R.PATCH, R.PATCH), np.uint8)
    y = np.full((b_, R.PATCH, R.PATCH), -1, np.int8)
    s = np.full((b_, R.PATCH, R.PATCH), IGNORE, np.int64)
    for b, (wi, r, c, z, k, flip) in enumerate(plan_t):
        w = wins[wi]
        xi = w.vol[z:z + R.Z_DEPTH, r:r + R.PATCH, c:c + R.PATCH]
        yi = w.lab[r:r + R.PATCH, c:c + R.PATCH]
        si = srcs[wi][r:r + R.PATCH, c:c + R.PATCH]
        xi, yi, si = np.rot90(xi, k, axes=(1, 2)), np.rot90(yi, k), np.rot90(si, k)
        if flip:
            xi, yi, si = xi[:, :, ::-1], yi[:, ::-1], si[:, ::-1]
        x[b, :, :xi.shape[1], :xi.shape[2]] = xi
        y[b, :yi.shape[0], :yi.shape[1]] = yi
        s[b, :si.shape[0], :si.shape[1]] = si
    return x, y, s


def batch_ids(xb, yb, sb, anchor_id):
    """Per batch pixel: its source part, the anchor (unlabelled papyrus: the anchored recipe's pixels), or IGNORE."""
    free = (yb < 0) & (xb.max(axis=1) > 0)
    return np.where(yb >= 0, sb, np.where(free, anchor_id, IGNORE))


# ------------------------------------------------------------------------------------------- optimizer algebra
def lr_at(step, steps=None, base=None, warmup=None):
    steps, base, warmup = steps or R.STEPS, base or R.LR, warmup or R.WARMUP
    return base * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))


def eta_eff(lrs, momentum, taken):
    """torch SGD (nesterov, dampening 0): over the TAKEN steps j, buf_j = mu buf_(j-1) + d_j and
    p -= lr_j (d_j + mu buf_j), so d_s enters the total displacement with lr_s (1 + mu) + sum_(j>s) lr_j mu^(j-s+1)
    = lr_s (1 + mu) + mu^2 A_(s+1), A_s = lr_s + mu A_(s+1). Skipped steps (fp16 overflow) neither move nor decay."""
    lrs, taken = np.asarray(lrs, np.float64), np.asarray(taken, bool)
    out = np.zeros(len(lrs))
    a_next = 0.0
    for t in range(len(lrs) - 1, -1, -1):
        if not taken[t]:
            continue
        out[t] = lrs[t] * (1 + momentum) + momentum * momentum * a_next
        a_next = lrs[t] + momentum * a_next
    return out


def momentum_query_coefficients(lrs, momentum, taken):
    """Within one query-gradient interval, W_t = alpha_t v + beta_t A_after.

    A_t = lr_t v_t + mu A_next; W_t = lr_t (1+mu) v_t + mu^2 A_next.
    <g_t, W_t> attributes g_t at ALL steps where its momentum is applied, using those
    steps' query gradients. Skipped optimizer steps neither contribute nor decay A.
    Returns the per-step coefficients and A_before's coefficients in (v, A_after).
    """
    coeff = np.zeros((len(lrs), 2), np.float64)
    a, b = 0.0, 1.0
    for t in range(len(lrs) - 1, -1, -1):
        if taken[t]:
            coeff[t] = (lrs[t] * (1 + momentum) + momentum ** 2 * a, momentum ** 2 * b)
            a, b = lrs[t] + momentum * a, momentum * b
    return coeff, (a, b)


# ------------------------------------------------------------------------------------------------------ model
def head_module(model):
    return model.model.network.task_heads['ink']


def head_vector(model):
    h = head_module(model)
    return np.r_[h.weight.detach().double().cpu().numpy().ravel(), h.bias.detach().double().cpu().numpy().ravel()]


def check_head_only_param_path(model):
    """The decompositions need logits = head(features) at full resolution, no batch-dependent layers."""
    import torch
    h = head_module(model)
    if not (isinstance(h, torch.nn.Conv2d) and h.kernel_size == (1, 1) and h.out_channels == 1
            and h.in_channels == HEAD_DIM - 1 and h.bias is not None):
        raise AssertionError(f'unexpected ink head {h}')
    bad = [type(m).__name__ for m in model.modules() if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm,
                                                                         torch.nn.Dropout))]
    if bad:
        raise AssertionError(f'batch-dependent layers in the model: {sorted(set(bad))}')


class HeadTap:
    """Captures the ink head's input features on every forward."""

    def __init__(self, model):
        self.feat = None
        self.h = head_module(model).register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.feat = inp[0]

    def close(self):
        self.h.remove()


def jvp_logits(model, x, tangents):
    """d logits / d theta . v for every pixel at once (forward-mode AD): (B, 1, H, W). tangents: one tensor per
    model.parameters(), in that order. Each unique module's parameters are swapped for dual tensors and the original
    Parameter objects put back. NOT torch.func.functional_call: the koine model registers 264 parameters under 508
    names (ConvDropoutNormReLU.all_modules re-registers conv/norm), and functional_call (torch 2.13, tie_weights either
    way) left 244 of them replaced by detached tensors after one call -- the training would silently stop updating
    them (2026-10-08, ftest explain / closure; unit test U13)."""
    import torch.autograd.forward_ad as fwAD
    tan = {id(p): t for p, t in zip(model.parameters(), tangents)}
    swaps = []
    with fwAD.dual_level():
        try:
            for mod in model.modules():
                for name, p in list(mod._parameters.items()):
                    if p is None:
                        continue
                    swaps.append((mod, name, p))
                    mod._parameters[name] = fwAD.make_dual(p.detach(), tan[id(p)])
            out = model(x)
            return fwAD.unpack_dual(out).tangent
        finally:
            for mod, name, p in swaps:
                mod._parameters[name] = p


def params_fingerprint(model):
    """(id, requires_grad) of every parameter under every name: what a JVP must leave exactly as it found."""
    return [(n, id(p), bool(p.requires_grad)) for n, p in model.named_parameters(remove_duplicate=False)]


def group_sums(ids, vals):
    """ids (N,) int64 (IGNORE dropped), vals (N, D) -> (unique ids (U,), float64 sums (U, D)), on the device."""
    import torch
    keep = ids >= 0
    u, inv = torch.unique(ids[keep], return_inverse=True)
    out = torch.zeros((len(u), vals.shape[1]), dtype=torch.float64, device=vals.device)
    out.index_add_(0, inv, vals[keep].double())
    return u, out


def loss_and_logits(model, teacher, anchor, xb, yb, dev, amp):
    """readerv2_annotate.train's forward and loss, verbatim (fp16 autocast on a GPU)."""
    import torch
    x = F.robust_norm(torch.from_numpy(xb).to(dev).float())[:, None]
    lab = torch.from_numpy(yb).to(dev)
    with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        logits = F.logits_full(model, x)
    loss, bce, dice = F.masked_loss(logits.float(), lab)
    anc = 0.0
    if teacher is not None:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            target = torch.sigmoid(F.logits_full(teacher, x).float())[:, 0]
        free = ((lab < 0) & torch.from_numpy(xb.max(axis=1) > 0).to(dev)).float()
        a = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0].float(), target, reduction='none')
        a = (a * free).sum() / free.sum().clamp(min=1)
        loss = loss + anchor * a
        anc = float(a.detach())
    return x, lab, logits, loss, dict(bce=float(bce.detach()), dice=float(dice.detach()), anchor=anc)


# ------------------------------------------------------------------------------------------------------ queries
@dataclass
class QGroup:
    ya: int
    xa: int
    block: np.ndarray                  # (21, h, w) uint8: the source volume under the covering patches
    patches: list                      # [(y, x)] source starts of the non-empty patches covering the mark
    sy: np.ndarray                     # mark pixels (source rows/cols) of this group
    sx: np.ndarray
    coef: np.ndarray                   # (P, n) Hann weight / wsum / n_mark (0 where the patch misses the pixel)


@dataclass
class Query:
    qid: str
    region: str
    kind: str
    ys: np.ndarray                     # the mark's valid pixels (crop frame)
    xs: np.ndarray
    groups: list
    map_value: float | None = None     # the run's map (uint8 / 255) over ys, xs
    px_marked: int = 0
    evidence: dict = field(default_factory=dict)

    @property
    def target(self):
        return 0.0 if self.kind == 'fp' else 1.0


def map_rects(run, region):
    """The crop rects the run's maps were predicted over (run_maps: the scroll's verification rects, else the whole
    region), as recorded in labels.json."""
    reg = run.regions[region]
    vr = run.summary['regions'].get(region, {}).get('verify_rects')
    return [list(r) for r in vr] if vr else [[0, 0, reg['width'], reg['height']]]


def build_query(run, m, vols, require_evidence=False, evidence_cache=None):
    """A mark (request query) -> its valid pixels and, per (map rect, fragment), the best-quality patch grid that
    predict() used there, the patches covering the mark and their blend weights."""
    from PIL import Image
    region = m['region']
    if region not in run.regions:
        raise SystemExit(f'query {m["qid"]}: region {region} is not in the workspace')
    reg = run.regions[region]
    path = reg['path'] / 'ft_maps' / f'{region}_k+00_ftall-{run.name}_{R.MAP_TAG}.tif'
    provenance = {}
    rects = map_rects(run, region)
    if require_evidence or Path(str(path) + '.evidence.json').exists():
        provenance, frozen, valid, bad_mask = E.load_map_evidence(path, run.model_path, ROOT, evidence_cache)
        for key in ('name', 'width', 'height', 'fragments', 'zarr'):
            if E.json_region(reg).get(key) != frozen.get(key):
                raise ValueError(f'{region}: {key} changed since inference; regenerate this map')
        reg, rects = frozen, provenance['rects']
        key = ('inference', region, provenance['masks_sha256'])
        if key not in vols:
            raw = R.open_volume(reg)
            vols[key] = VolCache(R.BadZeroed(raw, *R.bad_source_pixels(reg['fragments'], bad_mask))
                                 if bad_mask.any() else raw)
        vol = vols[key]
        valid = valid & ~bad_mask
    else:
        # Legacy diagnostic tests may reconstruct old maps, but explain() requires the inference snapshot.
        valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
        bad = bad_of(run, region)
        if bad is not None:
            valid &= ~bad[0]
        if region not in vols:
            vols[region] = region_volume(run, region)
        vol = vols[region]
    if R.scroll_of(reg) != run.scroll:
        raise SystemExit(f'query {m["qid"]}: {region} is {R.scroll_of(reg)}, the run is per {run.scroll}')
    ys, xs = pixels_from_runs(m['pts'])
    n_marked = len(ys)
    inb = (ys >= 0) & (ys < reg['height']) & (xs >= 0) & (xs < reg['width'])
    ys, xs = ys[inb], xs[inb]
    ok = valid[ys, xs]
    ys, xs = ys[ok], xs[ok]
    n_h, n_w = vol.shape[1:]
    assign = np.full(len(ys), -1, np.int64)            # (rect, fragment) group of each mark pixel; last wins
    specs = []
    for x0, y0, x1, y1 in rects:
        for f in reg['fragments']:
            c0, r0, c1, r1 = f['crop']
            a0, b0, a1, b1 = max(c0, x0), max(r0, y0), min(c1, x1), min(r1, y1)
            if a0 >= a1 or b0 >= b1:
                continue
            m_ = (xs >= a0) & (xs < a1) & (ys >= b0) & (ys < b1)
            if not m_.any():
                continue
            s0, t0 = f['source'][0] + a0 - c0, f['source'][1] + b0 - r0
            specs.append((s0 - a0, t0 - b0, R.origins(t0, t0 + b1 - b0, n_h), R.origins(s0, s0 + a1 - a0, n_w)))
            assign[m_] = len(specs) - 1
    on = assign >= 0
    ys, xs, assign = ys[on], xs[on], assign[on]
    n_total = len(ys)
    if n_total == 0:
        raise SystemExit(f'query {m["qid"]}: no mapped papyrus under the mark ({n_marked} px marked)')
    wt = F.hann2d(R.PATCH)
    groups = []
    for gi, (dx, dy, ys_g, xs_g) in enumerate(specs):
        m_ = assign == gi
        if not m_.any():
            continue
        sy, sx = ys[m_] + dy, xs[m_] + dx
        cand = [(y, x) for y in ys_g for x in xs_g
                if y <= sy.max() and y + R.PATCH > sy.min() and x <= sx.max() and x + R.PATCH > sx.min()]
        ya, xa = min(y for y, _ in cand), min(x for _, x in cand)
        yb, xb = max(y for y, _ in cand) + R.PATCH, max(x for _, x in cand) + R.PATCH
        block = np.asarray(vol[:, ya:yb, xa:xb])
        patches = [(y, x) for y, x in cand if block[:, y - ya:y - ya + R.PATCH, x - xa:x - xa + R.PATCH].any()]
        wmat = np.zeros((len(patches), len(sy)), np.float64)
        for p, (y, x) in enumerate(patches):
            inside = (sy >= y) & (sy < y + R.PATCH) & (sx >= x) & (sx < x + R.PATCH)
            wmat[p, inside] = wt[sy[inside] - y, sx[inside] - x]
        wsum = wmat.sum(0)
        coef = np.where(wsum[None] > 0, wmat / np.maximum(wsum[None], 1e-30), 0.0) / n_total
        groups.append(QGroup(ya=ya, xa=xa, block=block, patches=patches, sy=sy, sx=sx, coef=coef))
    return Query(qid=m['qid'], region=region, kind=m['kind'], ys=ys, xs=xs, groups=groups,
                 px_marked=n_marked, evidence=provenance)


def map_file_value(run, q):
    """The run's own map file (uint8 / 255) averaged over the query's pixels, or None without a map."""
    import tifffile
    p = run.regions[q.region]['path'] / 'ft_maps' / f'{q.region}_k+00_ftall-{run.name}_{R.MAP_TAG}.tif'
    if not p.exists():
        return None
    a = tifffile.imread(str(p))
    return float(a[q.ys, q.xs].astype(np.float64).mean() / 255.0)


def _op_maps(ops):
    """For each TTA op: (rows, cols) such that the op's output at (rows[i, j], cols[i, j]) is the input pixel
    (i, j) (flip ops: their own inverse)."""
    import torch
    idx = torch.arange(R.PATCH * R.PATCH).reshape(1, 1, R.PATCH, R.PATCH)
    out = []
    for fwd, _ in ops:
        moved = fwd(idx)[0, 0].numpy()                    # moved[r, c] = the input index at output (r, c)
        pos = np.empty(R.PATCH * R.PATCH, np.int64)
        pos[moved.ravel()] = np.arange(R.PATCH * R.PATCH)
        out.append(((pos // R.PATCH).reshape(R.PATCH, R.PATCH), (pos % R.PATCH).reshape(R.PATCH, R.PATCH)))
    return out


def query_inputs(q):
    """[(group, patch)] in a fixed order, each a 21-layer source block."""
    return [(g, p) for g, grp in enumerate(q.groups) for p in range(len(grp.patches))]


def query_pass(model, q, dev, grad=False, head=False, chunk=8, fp16=False):
    """The best-quality map value of the mark (patch_prob's windows x TTA, Hann blend) through `model`.
    grad: also d value / d theta (list, model.parameters() order); head: also the head features at the mark pixels
    (Fq (n, 32) and weights aq (n,), value = sum aq * sigmoid(Fq w + b))."""
    import torch
    modes = [(m, m.training) for m in model.modules()]
    model.eval()  # queries describe inference; do not update training buffers or sample dropout masks
    ops = R.tta_ops(model)
    omap = _op_maps(ops)
    n_w, n_o = len(R.WINDOWS), len(ops)
    tap = HeadTap(model) if head else None
    params = [p for p in model.parameters()]
    grads = [torch.zeros_like(p) for p in params] if grad else None
    # the value accumulates on the device in float64, added in the same order as the old per-(window, op) Python sum
    # (2026-10-10: one host sync per pass instead of one per window x op; the indices and weights go to the card once
    # per chunk, not once per patch x window x op -- the values are unchanged)
    total = torch.zeros((), dtype=torch.float64, device=dev)
    feats, weights = [], []
    try:
        items = query_inputs(q)
        for i0 in range(0, len(items), chunk):
            part = items[i0:i0 + chunk]
            raw = torch.from_numpy(np.stack([
                q.groups[g].block[:, y - q.groups[g].ya:y - q.groups[g].ya + R.PATCH,
                                  x - q.groups[g].xa:x - q.groups[g].xa + R.PATCH]
                for g, p in part for (y, x) in [q.groups[g].patches[p]]])).to(dev).to(params[0].dtype)
            sel = []
            for g, p in part:
                grp = q.groups[g]
                y, x = grp.patches[p]
                nz = np.nonzero(grp.coef[p])[0]
                ry, rx, w_np = grp.sy[nz] - y, grp.sx[nz] - x, grp.coef[p][nz] / (n_w * n_o)
                sel.append((ry, rx, w_np, torch.from_numpy(np.ascontiguousarray(ry, np.int64)).to(dev),
                            torch.from_numpy(np.ascontiguousarray(rx, np.int64)).to(dev), torch.from_numpy(w_np).to(dev)))
            for z0 in R.WINDOWS:
                xt = F.robust_norm(raw[:, z0:z0 + R.Z_DEPTH].contiguous())[:, None]
                for oi, (fwd, inv) in enumerate(ops):
                    # one forward (and backward) per window x op: bounded memory on the 26 GB card
                    with torch.set_grad_enabled(grad):
                        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16 and dev.type == 'cuda'):
                            z = F.logits_full(model, fwd(xt)).float()
                        prob = inv(torch.sigmoid(z))[:, 0]            # (b, 128, 128) in the patch frame
                        val = 0.0
                        for j, (ry, rx, w_np, ry_t, rx_t, w_t) in enumerate(sel):
                            val = val + (prob[j, ry_t, rx_t].double() * w_t).sum()
                    if head:
                        orr, occ = omap[oi]
                        for j, (ry, rx, w_np, *_dev) in enumerate(sel):
                            feats.append(tap.feat[j, :, orr[ry, rx], occ[ry, rx]].detach().float().T.cpu())
                            weights.append(w_np)
                    if grad:
                        gs = torch.autograd.grad(val, params, allow_unused=True)
                        for a, b in zip(grads, gs):
                            if b is not None:
                                a += b
                    total = total + (val.detach() if hasattr(val, 'detach') else float(val))
    finally:
        if tap is not None:
            tap.close()
        for m, training in modes:
            m.training = training
    out = dict(value=float(total))
    if grad:
        out['grads'] = grads
    if head:
        out['Fq'] = torch.cat(feats).double().numpy() if feats else np.zeros((0, HEAD_DIM - 1))
        out['aq'] = np.concatenate(weights) if weights else np.zeros(0)
    return out


def head_value(Fq, aq, h, chunk=128):
    """sum aq * sigmoid(Fq w + b) for one head h (33,) or many (K, 33): (K,), in chunks of heads (Fq can hold
    ~50 rows per marked pixel)."""
    h = np.atleast_2d(h)
    out = np.zeros(len(h))
    for a in range(0, len(h), chunk):
        hh = h[a:a + chunk]
        z = Fq @ hh[:, :-1].T + hh[:, -1][None]
        out[a:a + chunk] = (aq[:, None] / (1 + np.exp(-np.clip(z, -60, 60)))).sum(0)
    return out


def head_value_grad(Fq, aq, h):
    z = Fq @ h[:-1] + h[-1]
    s = 1 / (1 + np.exp(-z))
    w = aq * s * (1 - s)
    return np.r_[(w[:, None] * Fq).sum(0), w.sum()]


# ------------------------------------------------------------------------------------------------------- replay
@dataclass
class Replay:
    model: object = None
    h0: np.ndarray = None
    hT: np.ndarray = None
    lrs: list = field(default_factory=list)
    taken: list = field(default_factory=list)
    clip: list = field(default_factory=list)          # s_t = min(1, CLIP / (|g| + 1e-6))
    gn: list = field(default_factory=list)
    scale: list = field(default_factory=list)
    loss: list = field(default_factory=list)
    heads: list = field(default_factory=list)          # h_t before the step
    G: list = field(default_factory=list)              # per step: (ids, (U, 33) float64) head gradient per source
    head_err: list = field(default_factory=list)       # per step: |sum G - head grad| / |head grad|
    tr: list = field(default_factory=list)             # per step: per query (ids, (U,) <g_part, W_t>)
    tr_wd: list = field(default_factory=list)          # per step: per query <W_t, theta_t>
    tr_direct: list = field(default_factory=list)      # per step: per query (sum of parts, <v, g_t> direct)
    tr_first_order: list = field(default_factory=list) # per step: per query -lr (<v, d_t> + mu <v, buf_t>)
    qvals: dict = field(default_factory=dict)          # step -> [query value at theta_step]
    qheads: dict = field(default_factory=dict)         # step -> [(head grad of the query at theta_step)]
    step_values: list = field(default_factory=list)    # per step (opt-in): query values at theta_step
    eta: np.ndarray = None
    seconds: float = 0.0


def replay(run, wins, srcs, plan, sources, dev, queries=(), tracin=False, refresh=REFRESH, head_queries=True,
           check_head=True, step_values=False, model_factory=None, status=None, progress=(0.0, 1.0),
           steps=None, reference=False):
    """reference=True: the 2026-10-08 TracIn bookkeeping (the first-order term from per-parameter float64 loops in the
    replay pass, _momentum_projections_v1) -- kept to pin the faster default against it (unit test U21)."""
    if refresh < 1:
        raise ValueError('refresh must be positive')
    args = (run, wins, srcs, plan, sources, dev, queries, tracin, refresh, head_queries,
            check_head, step_values, model_factory, status, progress, steps)
    if not tracin:
        return _replay(*args)
    scratch = Path(os.environ.get('INKINF_TEMP_DIR', ROOT / 'output' / 'inkinf_tmp'))
    scratch.mkdir(parents=True, exist_ok=True)
    import selftest_scratch as ST
    with ST.scratch('momentum', root=scratch) as tmp:
        return _replay(*args, checkpoint_dir=Path(tmp), reference=reference)


def _replay(run, wins, srcs, plan, sources, dev, queries=(), tracin=False, refresh=REFRESH, head_queries=True,
            check_head=True, step_values=False, model_factory=None, status=None, progress=(0.0, 1.0),
            steps=None, checkpoint_dir=None, reference=False):
    """readerv2_annotate.train re-run on the run's windows and plan, with the bookkeeping of the engines. The
    trajectory is the trainer's: the same calls in the same order; every extra read happens between them and changes
    no state (ftest replay checks the final weights against the run's model).

    TracIn (2026-10-09, the explain cost hand-off docs/inkinf_tracin_cost_handoff_20261009.md): this pass only replays
    and saves the interval checkpoints; every per-mark quantity -- the attribution rows, <W_t, theta_t>, the direct
    <W_t, g_t> and the Remark 3.3 first-order term -- comes from _momentum_projections, which revisits every step from
    the exact optimizer state with the same query gradient.  Here a refresh point needs only the query VALUES (and
    head features); reference=True keeps the old per-step float64 dots here."""
    import torch
    steps = steps or len(plan)
    t0 = time.time()
    torch.manual_seed(R.SEED)
    load = model_factory or (lambda: F.load_model(run.base_ckpt, dev)[0])
    model = load()
    model.train()
    check_head_only_param_path(model)
    teacher = None
    if run.anchor > 0:
        teacher = load()
        teacher.eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=R.LR, momentum=R.MOMENTUM, nesterov=True, weight_decay=R.WD)
    amp = dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    tap = HeadTap(model)
    head = head_module(model)
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    out = Replay(model=model, h0=head_vector(model))
    vq = None
    fingerprint = params_fingerprint(model) if tracin else None
    for step in range(steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g['lr'] = lr
        if tracin and step % refresh == 0:
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(dev) if amp else None),
                       checkpoint_dir / f'{step}.pt')
        if queries and (tracin or head_queries) and step % refresh == 0:
            vals, hgs, vq_new = [], [], []
            for q in queries:
                r_ = query_pass(model, q, dev, grad=tracin and reference, head=head_queries)
                vals.append(r_['value'])
                if head_queries:
                    hgs.append(head_value_grad(r_['Fq'], r_['aq'], head_vector(model)))
                if tracin and reference:
                    vq_new.append([gi.detach() for gi in r_['grads']])
            out.qvals[step] = vals
            if head_queries:
                out.qheads[step] = hgs
            if tracin and reference:
                vq = vq_new
        if step_values and queries:
            out.step_values.append([query_pass(model, q, dev)['value'] for q in queries])
        xb, yb, sb = batch_arrays(wins, srcs, plan[step])
        x, lab, logits, loss, parts = loss_and_logits(model, teacher, run.anchor, xb, yb, dev, amp)
        feat = tap.feat.detach()
        cap = {}
        logits.register_hook(lambda g_: cap.__setitem__('g', g_))
        out.heads.append(head_vector(model))
        opt.zero_grad(set_to_none=True)
        scale0 = float(scaler.get_scale()) if amp else 1.0
        scaler.scale(loss).backward()
        c = cap['g'].float() / scale0                                   # dL/dz per pixel (B, 1, 128, 128)
        scaler.unscale_(opt)
        ids_np = batch_ids(xb, yb, sb, sources.anchor)
        ids = torch.from_numpy(ids_np.reshape(-1)).to(dev)
        cflat = c[:, 0].reshape(-1)
        phi1 = torch.cat([feat.float(), torch.ones_like(feat[:, :1]).float()], 1)       # (B, 33, H, W)
        vals_ = (phi1 * c).permute(0, 2, 3, 1).reshape(-1, HEAD_DIM)
        u, sums = group_sums(ids, vals_)
        out.G.append((u.cpu().numpy(), sums.cpu().numpy()))
        if check_head:
            hg = np.r_[head.weight.grad.double().cpu().numpy().ravel(), head.bias.grad.double().cpu().numpy().ravel()]
            denom = max(np.linalg.norm(hg), 1e-30)
            out.head_err.append(float(np.linalg.norm(sums.sum(0).cpu().numpy() - hg) / denom))
        if tracin and reference:
            gvec = [p.grad.detach() if p.grad is not None else torch.zeros_like(p) for p in params]
            rows, wds, dirs = [], [], []
            for v in vq:
                direct = float(sum((vi.double() * gi.double()).sum() for vi, gi in zip(v, gvec)))
                dirs.append((direct, direct))  # replaced by the independent JVP check in the attribution pass
                wds.append(float(sum((vi.double() * p.detach().double()).sum() for vi, p in zip(v, params))))
            out.tr.append(rows)
            out.tr_wd.append(wds)
            out.tr_direct.append(dirs)
        elif tracin:                         # filled per step by _momentum_projections
            out.tr.append(None)
            out.tr_wd.append(None)
            out.tr_direct.append(None)
            out.tr_first_order.append(None)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), R.CLIP))
        s_t = min(1.0, R.CLIP / (gn + 1e-6)) if math.isfinite(gn) else 0.0
        if tracin and reference:
            fo = []
            for qi, v in enumerate(vq):
                # TracIn Remark 3.3, the step's own first-order change: d_t = s_t g_t + wd theta_t,
                # buf_t = mu buf_(t-1) + d_t, theta_(t+1) - theta_t = -lr (d_t + mu buf_t)
                #   => <v, dtheta> = -lr ((1 + mu) <v, d_t> + mu^2 <v, buf_(t-1)>)
                d_dot = s_t * out.tr_direct[-1][qi][1] + R.WD * out.tr_wd[-1][qi]
                buf_dot = 0.0
                for vi, p in zip(v, params):
                    st_ = opt.state.get(p, {})
                    if st_.get('momentum_buffer') is not None:
                        buf_dot += float((vi.double() * st_['momentum_buffer'].double()).sum())
                fo.append(-lr * ((1 + R.MOMENTUM) * d_dot + R.MOMENTUM ** 2 * buf_dot))
            out.tr_first_order.append(fo)
        scaler.step(opt)
        scaler.update()
        taken = (float(scaler.get_scale()) >= scale0) if amp else True
        if tracin and reference and not taken:
            out.tr_first_order[-1] = [0.0] * len(vq)
        out.lrs.append(lr)
        out.taken.append(bool(taken))
        out.clip.append(s_t)
        out.gn.append(gn)
        out.scale.append(scale0)
        out.loss.append(float(loss.detach()))
        if status is not None and step % 10 == 0:
            a, b = progress
            status.set(force=False, progress=a + (b - a) * (step + 1) / steps * (0.5 if tracin else 1.0),
                       stage=f'{"tracin" if tracin else "rollback"}: replaying step {step + 1}/{steps}')
        if step % 50 == 0 or step == steps - 1:
            log(f'replay step {step:4d} lr {lr:.2e} loss {float(loss.detach()):.4f} |g| {gn:.2f} scale {scale0:g} '
                f'{"head err %.1e" % out.head_err[-1] if out.head_err else ""} {time.time() - t0:.0f}s')
    tap.close()
    if queries and (tracin or head_queries):
        vals, hgs = [], []
        for q in queries:
            r_ = query_pass(model, q, dev, head=head_queries)
            vals.append(r_['value'])
            if head_queries:
                hgs.append(head_value_grad(r_['Fq'], r_['aq'], head_vector(model)))
        out.qvals[steps] = vals
        if head_queries:
            out.qheads[steps] = hgs
    if step_values and queries:
        out.step_values.append([query_pass(model, q, dev)['value'] for q in queries])
    out.hT = head_vector(model)
    out.eta = eta_eff(out.lrs, R.MOMENTUM, out.taken)
    t_rep = time.time() - t0
    log(f'replay pass ({"tracin" if tracin else "no-query" if not queries else "rollback"}): {steps} steps, '
        f'{len(queries)} marks in {t_rep:.0f}s ({t_rep / max(steps, 1):.3f} s/step)')
    if tracin:
        (_momentum_projections_v1 if reference else _momentum_projections)(
            out, wins, srcs, plan, sources, dev, queries, refresh, teacher, run.anchor,
            opt, scaler, checkpoint_dir, head_queries, status, progress)
    out.seconds = time.time() - t0
    return out


def _dots64(A, vecs, chunk=1 << 23):
    """A (M, P) fp32 against each (P,) fp32 vector -> (M, len(vecs)) float64: the exact fp32 products summed in float64,
    column chunk by column chunk (the per-parameter float64 loops' value up to the order of the sum); ~10 launches per
    8 M columns instead of ~1,000 per dot."""
    import torch
    out = torch.zeros((A.shape[0], len(vecs)), dtype=torch.float64, device=A.device)
    for a in range(0, A.shape[1], chunk):
        Ac = A[:, a:a + chunk].double()
        for k, v in enumerate(vecs):
            out[:, k] += Ac @ v[a:a + chunk].double()
    return out


def _flat(tensors):
    """One (P,) fp32 vector of a parameter-ordered list (None -> zeros of the parameter's size is the caller's job)."""
    import torch
    return torch.cat([t.reshape(-1) for t in tensors])


def _momentum_projections(rep, wins, srcs, plan, sources, dev, queries, refresh, teacher, anchor,
                          opt, scaler, checkpoint_dir, head_queries, status, progress):
    """Revisit refresh intervals backwards, replaying each interval forwards from its exact optimizer state; per step
    and mark: the attribution rows (one JVP of W_t = alpha_t v + beta_t A_after), <W_t, theta_t>, the direct
    <W_t, g_t> and the Remark 3.3 first-order term -lr ((1 + mu) (s_t <v, g_t> + wd <v, theta_t>) + mu^2 <v, buf_(t-1)>)
    with v the interval's query gradient (the replay pass's v: same checkpoint, eval mode).

    2026-10-09 (the explain cost hand-off): the marks' vectors are flat (M, P) matrices -- V (the interval's query
    gradients) and FUTURE (A_after); every dot is a float64-accumulated chunked GEMV (_dots64); a mark's direction is
    built in fp32 exactly as before (v * alpha + f * beta) and handed to the JVP as zero-copy views; the values stay on
    the card until the interval ends (no per-mark syncs).  _momentum_projections_v1 is the previous form (U21 pins
    this one against it)."""
    import torch
    model = rep.model
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    shapes = [p.shape for p in params]
    final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_rng = torch.get_rng_state()
    amp = dev.type == 'cuda'
    final_cuda_rng = torch.cuda.get_rng_state(dev) if amp else None
    M, P = len(queries), sum(sizes)
    future = torch.zeros((M, P), dtype=torch.float32, device=dev)
    fingerprint = params_fingerprint(model)
    steps = len(rep.lrs)
    for name in ('tr', 'tr_wd', 'tr_direct', 'tr_first_order'):
        if len(getattr(rep, name)) != steps:
            setattr(rep, name, [None] * steps)
    t0, t_query = time.time(), 0.0
    try:
        for start in reversed(range(0, steps, refresh)):
            end = min(start + refresh, steps)
            cp = checkpoint_dir / f'{start}.pt'
            state = torch.load(cp, map_location=dev, weights_only=True)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            scaler.load_state_dict(state['scaler'])
            torch.set_rng_state(state['rng'].cpu())
            if amp:
                torch.cuda.set_rng_state(state['cuda_rng'].cpu(), dev)
            del state
            tq = time.time()
            V = torch.empty((M, P), dtype=torch.float32, device=dev)
            for m, q in enumerate(queries):
                V[m] = _flat(query_pass(model, q, dev, grad=True)['grads'])
            t_query += time.time() - tq
            coeff, (a, b) = momentum_query_coefficients(rep.lrs[start:end], R.MOMENTUM, rep.taken[start:end])
            kept = []                                       # per step: device tensors, read once the interval ends
            for step in range(start, end):
                for group in opt.param_groups:
                    group['lr'] = rep.lrs[step]
                xb, yb, sb = batch_arrays(wins, srcs, plan[step])
                x, lab, logits, loss, _ = loss_and_logits(model, teacher, anchor, xb, yb, dev, amp)
                cap = {}
                logits.register_hook(lambda g: cap.__setitem__('g', g))
                opt.zero_grad(set_to_none=True)
                scale = float(scaler.get_scale()) if amp else 1.0
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                c = cap['g'].float().reshape(-1) / scale
                ids = torch.from_numpy(batch_ids(xb, yb, sb, sources.anchor).reshape(-1)).to(dev)
                alpha, beta = coeff[step - start]
                rec = None
                if rep.taken[step] and M:
                    g = _flat([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
                    th = _flat([p.detach() for p in params])
                    buf = _flat([opt.state.get(p, {}).get('momentum_buffer') if
                                 opt.state.get(p, {}).get('momentum_buffer') is not None else torch.zeros_like(p)
                                 for p in params])
                    vdots = _dots64(V, [g, th, buf])                     # (M, 3): <v, g_t>, <v, theta_t>, <v, buf>
                    dz_all = torch.empty((c.numel(), M), dtype=torch.float32, device=dev)
                    wdots = torch.empty((M, 2), dtype=torch.float64, device=dev)
                    for m in range(M):
                        d = V[m] * alpha + future[m] * beta              # fp32, as v * alpha + f * beta always was
                        dz = jvp_logits(model, x, [t.view(s) for t, s in zip(torch.split(d, sizes), shapes)])
                        dz_all[:, m] = dz[:, 0].float().reshape(-1)
                        wdots[m] = _dots64(d[None], [g, th])[0]          # <W_t, g_t>, <W_t, theta_t>
                        del d, dz
                    if params_fingerprint(model) != fingerprint:
                        raise AssertionError('the attribution JVP changed the model parameters')
                    u, sums = group_sums(ids, dz_all * c[:, None])       # (U,), (U, M) float64
                    rec = (u, sums, vdots, wdots)
                    del g, th, buf, dz_all
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), R.CLIP))
                clip = min(1.0, R.CLIP / (norm + 1e-6)) if math.isfinite(norm) else 0.0
                scaler.step(opt)
                scaler.update()
                taken = float(scaler.get_scale()) >= scale if amp else True
                if taken != rep.taken[step] or not np.isclose(clip, rep.clip[step], rtol=1e-5, atol=1e-7):
                    raise RuntimeError(f'attribution replay diverged at optimizer step {step}')
                kept.append((step, clip, rec))
            for step, clip, rec in kept:                        # one read of the interval's values
                if rec is None:
                    rep.tr[step] = [(np.zeros(0, np.int64), np.zeros(0)) for _ in range(M)]
                    rep.tr_wd[step] = [0.0] * M
                    rep.tr_direct[step] = [(0.0, 0.0)] * M
                    rep.tr_first_order[step] = [0.0] * M
                    continue
                u, sums, vdots, wdots = (t.cpu().numpy() for t in rec)
                lr = rep.lrs[step]
                rep.tr[step] = [(u, sums[:, m]) for m in range(M)]
                rep.tr_wd[step] = [float(wdots[m, 1]) for m in range(M)]
                rep.tr_direct[step] = [(float(sums[:, m].sum()), float(wdots[m, 0])) for m in range(M)]
                rep.tr_first_order[step] = [
                    -lr * ((1 + R.MOMENTUM) * (clip * float(vdots[m, 0]) + R.WD * float(vdots[m, 1])) +
                           R.MOMENTUM ** 2 * float(vdots[m, 2])) for m in range(M)]
            del kept
            future.mul_(b).add_(V, alpha=a)
            del V
            cp.unlink()
            if status:
                lo, hi = progress
                status.set(force=False, progress=lo + (hi - lo) * (0.5 + 0.5 * (steps - start) / steps),
                           stage=f'tracin: momentum attribution {steps - start}/{steps}')
        dt = time.time() - t0
        log(f'tracin attribution pass: {steps} steps x {M} marks in {dt:.0f}s ({dt / max(steps, 1):.3f} s/step, '
            f'{dt / max(steps, 1) / max(M, 1):.3f} s/step/mark; query gradients {t_query:.0f}s)')
    finally:
        model.load_state_dict(final)
        torch.set_rng_state(final_rng)
        if amp:
            torch.cuda.set_rng_state(final_cuda_rng, dev)


def _momentum_projections_v1(rep, wins, srcs, plan, sources, dev, queries, refresh, teacher, anchor,
                             opt, scaler, checkpoint_dir, head_queries, status, progress):
    """Revisit refresh intervals backwards, replaying each interval forwards from its exact optimizer state.

    Only the current/future query directions occupy RAM. Checkpoints live in a temporary directory and are
    removed as intervals finish. No per-source whole-network momentum buffers are needed.
    (2026-10-08 form; the reference of U21 since 2026-10-09.)
    """
    import torch
    model = rep.model
    params = list(model.parameters())
    final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_rng = torch.get_rng_state()
    amp = dev.type == 'cuda'
    final_cuda_rng = torch.cuda.get_rng_state(dev) if amp else None
    future = [[torch.zeros_like(p) for p in params] for _ in queries]
    fingerprint = params_fingerprint(model)
    steps = len(rep.lrs)
    try:
        for start in reversed(range(0, steps, refresh)):
            end = min(start + refresh, steps)
            cp = checkpoint_dir / f'{start}.pt'
            state = torch.load(cp, map_location=dev, weights_only=True)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            scaler.load_state_dict(state['scaler'])
            torch.set_rng_state(state['rng'].cpu())
            if amp:
                torch.cuda.set_rng_state(state['cuda_rng'].cpu(), dev)
            del state
            vq = [query_pass(model, q, dev, grad=True, head=head_queries)['grads'] for q in queries]
            coeff, (a, b) = momentum_query_coefficients(rep.lrs[start:end], R.MOMENTUM, rep.taken[start:end])
            for step in range(start, end):
                for group in opt.param_groups:
                    group['lr'] = rep.lrs[step]
                xb, yb, sb = batch_arrays(wins, srcs, plan[step])
                x, lab, logits, loss, _ = loss_and_logits(model, teacher, anchor, xb, yb, dev, amp)
                cap = {}
                logits.register_hook(lambda g: cap.__setitem__('g', g))
                opt.zero_grad(set_to_none=True)
                scale = float(scaler.get_scale()) if amp else 1.0
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                c = cap['g'].float().reshape(-1) / scale
                ids = torch.from_numpy(batch_ids(xb, yb, sb, sources.anchor).reshape(-1)).to(dev)
                rows, wds, dirs = [], [], []
                alpha, beta = coeff[step - start]
                for v, tail in zip(vq, future):
                    if rep.taken[step]:
                        direction = [vi * alpha + fi * beta for vi, fi in zip(v, tail)]
                        dz = jvp_logits(model, x, direction)
                        if params_fingerprint(model) != fingerprint:
                            raise AssertionError('the attribution JVP changed the model parameters')
                        u, sums = group_sums(ids, (dz[:, 0].float().reshape(-1) * c)[:, None])
                        direct = float(sum((di.double() * p.grad.double()).sum()
                                           for di, p in zip(direction, params) if p.grad is not None))
                        wds.append(float(sum((di.double() * p.detach().double()).sum()
                                             for di, p in zip(direction, params))))
                        dirs.append((float(sums.sum()), direct))
                        rows.append((u.cpu().numpy(), sums[:, 0].cpu().numpy()))
                    else:
                        rows.append((np.zeros(0, np.int64), np.zeros(0)))
                        wds.append(0.0)
                        dirs.append((0.0, 0.0))
                rep.tr[step], rep.tr_wd[step], rep.tr_direct[step] = rows, wds, dirs
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), R.CLIP))
                clip = min(1.0, R.CLIP / (norm + 1e-6)) if math.isfinite(norm) else 0.0
                scaler.step(opt)
                scaler.update()
                taken = float(scaler.get_scale()) >= scale if amp else True
                if taken != rep.taken[step] or not np.isclose(clip, rep.clip[step], rtol=1e-5, atol=1e-7):
                    raise RuntimeError(f'attribution replay diverged at optimizer step {step}')
            for v, tail in zip(vq, future):
                for vi, fi in zip(v, tail):
                    fi.mul_(b).add_(vi, alpha=a)
            cp.unlink()
            if status:
                lo, hi = progress
                status.set(force=False, progress=lo + (hi - lo) * (0.5 + 0.5 * (steps - start) / steps),
                           stage=f'tracin: momentum attribution {steps - start}/{steps}')
    finally:
        model.load_state_dict(final)
        torch.set_rng_state(final_rng)
        if amp:
            torch.cuda.set_rng_state(final_cuda_rng, dev)


def rollback_vectors(rep, n_ids):
    """Per source id: the head displacement it caused, U_k = -sum_t eta_t s_t G_t(k); and weight decay's,
    -sum_t eta_t wd h_t. Their sum is h_T - h_0 (up to the fp16 head-gradient rounding: rep.head_err)."""
    U = np.zeros((n_ids, HEAD_DIM))
    for t, (u, sums) in enumerate(rep.G):
        if rep.eta[t] == 0:
            continue
        U[u] -= rep.eta[t] * rep.clip[t] * sums
    U_wd = -sum(rep.eta[t] * R.WD * rep.heads[t] for t in range(len(rep.heads)))
    return U, U_wd


def stroke_scores_from_ids(per_id, sources):
    """(n_ids,) per source id -> per stroke row: (total, painted, ring), and the anchor's."""
    k = sources.n
    painted, ring = per_id[0:2 * k:2], per_id[1:2 * k:2]
    return painted + ring, painted, ring, float(per_id[2 * k])


def tracin_scores(rep, qi, n_ids):
    """First-order account with future query gradients included in W_t (the learning rates are already in it)."""
    per = np.zeros(n_ids)
    wd = 0.0
    for t, rows in enumerate(rep.tr):
        if rep.eta[t] == 0:
            continue
        u, s = rows[qi]
        per[u] -= rep.clip[t] * s
        wd -= R.WD * rep.tr_wd[t][qi]
    return per, wd


def head_tracin_scores(rep, qi, n_ids, refresh):
    """TracIn on the head only (the paper's CIFAR / ImageNet setting): -sum_t eta_t s_t <G_t(id), gq_head(t)>,
    gq_head from the latest refresh."""
    per = np.zeros(n_ids)
    keys = sorted(rep.qheads)
    future = np.zeros_like(rep.qheads[keys[0]][qi])
    for t in reversed(range(len(rep.G))):
        if not rep.taken[t]:
            continue
        u, sums = rep.G[t]
        kk = max(k for k in keys if k <= t)
        gq = rep.qheads[kk][qi]
        direction = rep.lrs[t] * (1 + R.MOMENTUM) * gq + R.MOMENTUM ** 2 * future
        per[u] -= rep.clip[t] * (sums @ direction)
        future = rep.lrs[t] * gq + R.MOMENTUM * future
    return per


# -------------------------------------------------------------------------------------------- last-layer IF
def head_pass(run, wins, srcs, plan, sources, dev, model, teacher=None, status=None, progress=(0.0, 1.0)):
    """The run's batches through a FIXED model: per source id the head gradient of the loss summed over every batch
    (G, (n_ids, 33)), the head Hessian of the summed loss (BCE + anchor curvature, Dice's left out), and per source
    the summed BCE / pixel count (a loss baseline)."""
    import torch
    n_ids = 2 * sources.n + 1
    G = np.zeros((n_ids, HEAD_DIM))
    Hs = np.zeros((HEAD_DIM, HEAD_DIM))
    lsum, lcnt = np.zeros(n_ids), np.zeros(n_ids)
    tap = HeadTap(model)
    amp = dev.type == 'cuda'
    model.eval()
    try:
        for t in range(len(plan)):
            xb, yb, sb = batch_arrays(wins, srcs, plan[t])
            x = F.robust_norm(torch.from_numpy(xb).to(dev).float())[:, None]
            lab = torch.from_numpy(yb).to(dev)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = F.logits_full(model, x)
            feat = tap.feat.float()
            z = logits.float().detach().requires_grad_(True)
            loss, _, _ = F.masked_loss(z, lab)
            free = ((lab < 0) & torch.from_numpy(xb.max(axis=1) > 0).to(dev)).float()
            target = None
            if teacher is not None and run.anchor > 0:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    target = torch.sigmoid(F.logits_full(teacher, x).float())[:, 0]
                a = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], target, reduction='none')
                loss = loss + run.anchor * (a * free).sum() / free.sum().clamp(min=1)
            c = torch.autograd.grad(loss, z)[0][:, 0]                      # (B, H, W)
            ids = torch.from_numpy(batch_ids(xb, yb, sb, sources.anchor).reshape(-1)).to(dev)
            phi1 = torch.cat([feat, torch.ones_like(feat[:, :1])], 1).permute(0, 2, 3, 1).reshape(-1, HEAD_DIM)
            u, s = group_sums(ids, phi1 * c.reshape(-1, 1))
            G[u.cpu().numpy()] += s.cpu().numpy()
            sg = torch.sigmoid(z[:, 0].detach())
            m = (lab >= 0).float()
            curv = sg * (1 - sg) * m / m.sum().clamp(min=1)
            if target is not None:
                curv = curv + run.anchor * sg * (1 - sg) * free / free.sum().clamp(min=1)
            wv = curv.reshape(-1, 1).sqrt() * phi1
            Hs += (wv.double().T @ wv.double()).cpu().numpy()
            yy = (lab == 1).float()
            tgt = yy * (1 - F.LABEL_SMOOTHING) + 0.5 * F.LABEL_SMOOTHING
            bce = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0].detach(), tgt, reduction='none')
            u3, s3 = group_sums(ids, torch.stack([bce.reshape(-1), torch.ones_like(bce.reshape(-1))], 1))
            uu = u3.cpu().numpy()
            lsum[uu] += s3[:, 0].cpu().numpy()
            lcnt[uu] += s3[:, 1].cpu().numpy()
            if status is not None and t % 10 == 0:
                a_, b_ = progress
                status.set(force=False, progress=a_ + (b_ - a_) * (t + 1) / len(plan),
                           stage=f'lastlayer: batch {t + 1}/{len(plan)} through the run\'s model')
    finally:
        tap.close()
    return dict(G=G, H=Hs, loss_sum=lsum, loss_cnt=lcnt)


def if_scores(hp, gq, damping=DAMPING):
    """Score (push toward ink) per source id = -(predicted change of the value from removing it)
    = -gq . (H + lambda I)^-1 G_k."""
    Hm = hp['H']
    lam = damping * float(np.mean(np.diag(Hm)))
    xq = np.linalg.solve(Hm + lam * np.eye(HEAD_DIM), gq)
    return -(hp['G'] @ xq)


# ----------------------------------------------------------------------------------------------- results
def stroke_meta(run, sources, row):
    region, index = sources.region[row], sources.index[row]
    e = run.edits[region][index]
    return dict(region=region, index=int(index), t=e.get('t'), cls=e.get('cls'),
                overlay=(e.get('view') or {}).get('overlay'), radius=e.get('radius'))


def footprints(run, sources, rows):
    """Painted footprints (crop frame) of the listed strokes, from the run's replayed labels: pixels whose last
    painter is the stroke and that carry its label."""
    by_region = {}
    for r in rows:
        by_region.setdefault(sources.region[r], []).append(r)
    out = {}
    for region, rs in by_region.items():
        L = np.load(run.dir / f'labels_{region}.npz')
        stroke, lab = L['stroke'], L['pos'] | L['neg']
        want = np.array([sources.index[r] for r in rs], np.int64)
        ys, xs = np.nonzero(np.isin(stroke, want) & lab)
        st = stroke[ys, xs]
        for r in rs:
            m = st == sources.index[r]
            out[r] = (ys[m], xs[m])
    return out


def query_record(run, sources, q, engine, total, painted, ring, anchor, wd, base_value, tuned_value, top, extra=None):
    """One query's entry of a result file: the stroke ranking toward / against the error (docs/inkaudit.md)."""
    sign = 1.0 if q.kind == 'fp' else -1.0
    err = sign * total
    order_t = [int(i) for i in np.argsort(-err) if err[i] > 0][:top]
    order_a = [int(i) for i in np.argsort(err) if err[i] < 0][:top]
    fps = footprints(run, sources, order_t + order_a)

    def item(rank, r):
        d = stroke_meta(run, sources, r)
        ys, xs = fps.get(r, (np.zeros(0, int), np.zeros(0, int)))
        d.update(rank=rank, px=int(len(ys)), score=float(total[r]),
                 parts=dict(painted=float(painted[r]), ring=float(ring[r])),
                 bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(ys) else None,
                 runs=runs_from_pixels(ys, xs))
        if extra is not None:
            d.update({k: float(v[r]) for k, v in extra.items()})
        return d
    explained = float(total.sum() + anchor + wd)
    rec = dict(qid=q.qid, region=q.region, kind=q.kind, px=int(len(q.ys)), px_marked=int(q.px_marked),
               map_value=q.map_value, base_value=base_value, tuned_value=tuned_value,
               explained=explained,
               residual=(None if base_value is None or tuned_value is None else
                         float((tuned_value - base_value) - explained)),
               totals=dict(strokes_toward_error=float(total[err > 0].sum()),
                           strokes_against_error=float(total[err < 0].sum()),
                           anchor=float(anchor), weight_decay=float(wd)),
               n_strokes_toward=int((err > 0).sum()), n_strokes_against=int((err < 0).sum()),
               toward_error=[item(i + 1, r) for i, r in enumerate(order_t)],
               against_error=[item(i + 1, r) for i, r in enumerate(order_a)])
    rec['query_sha256'] = query_signature(q)
    rec['input_evidence'] = {k: q.evidence.get(k) for k in ('model_sha256', 'map_sha256', 'masks_sha256')}
    return rec


def query_signature(q):
    h = hashlib.sha256(json.dumps([q.region, q.kind]).encode())
    h.update(np.column_stack([q.ys, q.xs]).astype('<i8').tobytes())
    return h.hexdigest()


def result_doc(req, run, engine, note, queries, replay_info=None):
    return dict(format=RESULT_FORMAT, request=req['id'], engine=engine, run=run.name, scroll=run.scroll,
                model=str(run.model_path), units='probability', engine_note=note, created_utc=now_utc(),
                replay=replay_info, queries=queries, attribution_version=2, result_id=uuid.uuid4().hex)


def validation(q, original, replay_value=None, replay_info=None, attributed=None, first_order=None):
    """Keep reproduction, optimizer conservation, and nonlinear residual separate. NaNs always fail."""
    reasons = []
    out = dict(inputs_verified=bool(q.evidence), map_tolerance=MAP_TOL)
    if not q.evidence:
        reasons.append('missing inference input snapshot')

    def check(name, error, tolerance, description):
        finite = error is not None and math.isfinite(error)
        out[name] = float(error) if finite else None
        out[name + '_tolerance'] = tolerance
        if not finite or error > tolerance:
            reasons.append(description)

    check('map_error', abs(q.map_value - original) if q.map_value is not None else None,
          MAP_TOL, 'original model does not reproduce the displayed map')
    if replay_info is not None:
        check('weights_error', replay_info['weights_rel_diff_vs_run'], REPLAY_WEIGHTS_TOL,
              'replayed weights differ from the original model')
        check('replay_error', abs(replay_value - original), REPLAY_VALUE_TOL,
              'replayed query differs from the original model')
        check('head_closure_error', replay_info['head_rollback_closure_rel_err'], HEAD_CLOSURE_TOL,
              'head updates do not conserve the replayed displacement')
    if first_order is not None:
        check('conservation_error', abs(attributed - first_order), max(5e-4, abs(first_order) * 0.02),
              'source contributions do not conserve the optimizer first-order account')
    out.update(state='failed' if reasons else 'verified', reasons=reasons)
    return out


def enforce_validation(rec, checks):
    rec['validation'] = checks
    if checks['state'] != 'verified':
        rec['toward_error'] = []
        rec['against_error'] = []
        rec['n_strokes_toward'] = rec['n_strokes_against'] = 0
    return rec


def diagnostic_record(q, base_value, original):
    return dict(qid=q.qid, region=q.region, kind=q.kind, px=len(q.ys), map_value=q.map_value,
                base_value=base_value, tuned_value=original, run_model_value=original,
                residual=None, toward_error=[], against_error=[])


def failed_batch_records(queries, base_values, originals, checks):
    records = []
    for q, b, o, c in zip(queries, base_values, originals, checks):
        if c['state'] == 'verified':
            c = dict(c, state='failed', reasons=['No ranking computed: another mark failed verification.'])
        records.append(enforce_validation(diagnostic_record(q, b, o), c))
    return records


# ------------------------------------------------------------------------------------------------------ explain
def device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def prepare(run, status=None):
    """Sources, windows (checked against the run's receipt) and the batch plan of a run."""
    t0 = time.time()
    sources = Sources()
    if status:
        status.set(stage='labels: sources of every labelled pixel')
    pix = labelled_pixels(run, sources)
    log(f'{run.name}: {sources.n} strokes carry labels; {sum(len(v[0]) for v in pix.values()):,} labelled px '
        f'({time.time() - t0:.0f}s)')
    if status:
        status.set(stage='windows: reading the run\'s label windows')
    vols = {}
    wins, srcs = build_windows(run, pix, vols)
    check_windows(wins, run.receipt)
    plan = make_plan(wins)
    log(f'{run.name}: {len(wins)} windows == the receipt; plan {plan.shape} ({time.time() - t0:.0f}s)')
    return sources, pix, vols, wins, srcs, plan


def explain(request_path, refresh=REFRESH, ws_override=None):
    import torch
    req = read_request(request_path, ws_override)
    st = Status(request_path, req['id'], job=os.environ.get('ORCH_JOB_ID'))
    st.set(state='running', stage='loading the run')
    try:
        # A retry must never leave an earlier verified ranking visible if this attempt fails before inference.
        for eng in req['engines']:
            write_json(results_dir(request_path) / f'{req["id"]}.{eng}.json',
                       dict(format=RESULT_FORMAT, request=req['id'], run=req['run'], scroll=req['scroll'],
                            engine=eng, attribution_version=2, result_id=uuid.uuid4().hex, queries=[],
                            engine_note='Verifying inputs and replay.'))
        run = load_run(req['workspace'], req['run'], req['scroll'],
                       exemplars_dir=Path(request_path).resolve().parent.parent / 'exemplars')
        if not run.receipt.get('base_sha256') or E.sha256(run.base_ckpt) != run.receipt['base_sha256']:
            raise ValueError('base checkpoint does not match the training receipt')
        dev = device()
        log(f'explain {req["id"]}: run {run.name} ({run.scroll}, recipe {run.recipe}), {len(req["queries"])} marks, '
            f'engines {req["engines"]} on {dev}')
        evidence_cache = {}
        query_vols = {}
        queries = [build_query(run, m, query_vols, require_evidence=True, evidence_cache=evidence_cache)
                   for m in req['queries']]
        del query_vols
        for q in queries:
            q.map_value = map_file_value(run, q)
        base = F.load_model(run.base_ckpt, dev)[0]
        orig = F.load_model(run.model_path, dev)[0]
        base_v = [query_pass(base, q, dev)['value'] for q in queries]
        orig_q = [query_pass(orig, q, dev, head=True) for q in queries]
        orig_v = [r['value'] for r in orig_q]
        checks = [validation(q, v) for q, v in zip(queries, orig_v)]
        if any(c['state'] != 'verified' for c in checks):
            for eng in req['engines']:
                recs = failed_batch_records(queries, base_v, orig_v, checks)
                write_json(results_dir(request_path) / f'{req["id"]}.{eng}.json',
                           result_doc(req, run, eng, 'Input verification failed; no ranking was computed.', recs))
            st.set(state='failed', stage='map verification', message='Map agreement failed; see the query diagnostics.')
            return
        sources, pix, vols, wins, srcs, plan = prepare(run, st)
        n_ids = 2 * sources.n + 1
        # Even last-layer IF uses this run's training inputs. Verify a trajectory before releasing ANY ranking.
        preflight = replay(run, wins, srcs, plan, sources, dev, queries=queries, status=st, progress=(0.0, 0.15))
        pdiff = weights_diff(preflight.model, orig)
        pu, pwd = rollback_vectors(preflight, n_ids)
        pinfo = dict(weights_rel_diff_vs_run=pdiff['rel'], weights_max_abs_diff_vs_run=pdiff['max_abs'],
                     head_rollback_closure_rel_err=float(np.linalg.norm(pu.sum(0) + pwd - (preflight.hT - preflight.h0)) /
                                                        max(np.linalg.norm(preflight.hT - preflight.h0), 1e-30)))
        checks = [validation(q, o, query_pass(preflight.model, q, dev)['value'], pinfo)
                  for q, o in zip(queries, orig_v)]
        if any(c['state'] != 'verified' for c in checks):
            for eng in req['engines']:
                recs = failed_batch_records(queries, base_v, orig_v, checks)
                write_json(results_dir(request_path) / f'{req["id"]}.{eng}.json',
                           result_doc(req, run, eng, 'Replay verification failed; no ranking was computed.', recs, pinfo))
            st.set(state='failed', stage='replay verification', message='The replay differs from this run; rankings are hidden.')
            return
        for q, b, o in zip(queries, base_v, orig_v):
            log(f'  mark {q.qid} ({q.kind}, {q.region}, {len(q.ys)} px): map file {q.map_value} | base {b:.4f} | '
                f'run model {o:.4f}')
        engines = req['engines']
        n_eng = len(engines)
        done = []
        failed_validation = False
        for ei, eng in enumerate(engines):
            prog = (ei / n_eng, (ei + 1) / n_eng)
            if eng == 'lastlayer':
                st.set(stage='lastlayer: the run\'s batches through its own model', progress=prog[0])
                teacher = base if run.anchor > 0 else None
                hp = head_pass(run, wins, srcs, plan, sources, dev, orig, teacher, st, prog)
                hv = head_vector(orig)
                recs = []
                for qi, q in enumerate(queries):
                    gq = head_value_grad(orig_q[qi]['Fq'], orig_q[qi]['aq'], hv)
                    per = if_scores(hp, gq)
                    tot, pa, ri, anc = stroke_scores_from_ids(per, sources)
                    rec = query_record(run, sources, q, eng, tot, pa, ri, anc, 0.0, base_v[qi], orig_v[qi], req['top'])
                    rec['residual'] = None  # influence estimates do not add up to a training trajectory
                    rec['run_model_value'] = orig_v[qi]
                    recs.append(enforce_validation(rec, checks[qi]))
                note = ('influence function on the output head of the run\'s model (33 parameters, features frozen): '
                        'score = minus the predicted change of the marked value from removing the stroke; the IF '
                        'does not add up to the fine-tune\'s change, so a trajectory residual is not reported')
                write_json(results_dir(request_path) / f'{req["id"]}.{eng}.json',
                           result_doc(req, run, eng, note, recs, dict(pinfo, damping=DAMPING)))
            elif eng in ('rollback', 'tracin'):
                tr = eng == 'tracin'
                # INKINF_TRACIN_REFERENCE=1: the 2026-10-08 attribution (A/B timing and agreement on identical inputs)
                ref = tr and os.environ.get('INKINF_TRACIN_REFERENCE') == '1'
                rep = (replay(run, wins, srcs, plan, sources, dev, queries=queries, tracin=True, refresh=refresh,
                              status=st, progress=prog, reference=ref) if tr else preflight)
                wdiff = weights_diff(rep.model, orig)
                info = dict(steps=len(rep.lrs), skipped_steps=int(len(rep.taken) - sum(rep.taken)),
                            weights_max_abs_diff_vs_run=wdiff['max_abs'], weights_rel_diff_vs_run=wdiff['rel'],
                            head_decomposition_max_rel_err=float(max(rep.head_err)) if rep.head_err else None,
                            seconds=round(rep.seconds, 1), refresh=refresh if tr else None,
                            attribution=('2026-10-08 reference' if ref else '2026-10-09 flat') if tr else None)
                recs = []
                U, U_wd = rollback_vectors(rep, n_ids)
                info['head_rollback_closure_rel_err'] = float(
                    np.linalg.norm(U.sum(0) + U_wd - (rep.hT - rep.h0)) / max(np.linalg.norm(rep.hT - rep.h0), 1e-30))
                for qi, q in enumerate(queries):
                    rq = query_pass(rep.model, q, dev, head=True)
                    tuned = rq['value']
                    if tr:
                        per, wd = tracin_scores(rep, qi, n_ids)
                        tot, pa, ri, anc = stroke_scores_from_ids(per, sources)
                        dirs = np.array([d[qi] for d in rep.tr_direct])
                        fo = np.array([f[qi] for f in rep.tr_first_order])
                        steps_v = rep.step_values
                        extra_q = dict(
                            decomposition_err=float(np.max(np.abs(dirs[:, 0] - dirs[:, 1])) /
                                                    max(float(np.max(np.abs(dirs[:, 1]))), 1e-30)),
                            first_order_total=float(fo.sum()),
                            value_by_step={str(k): v[qi] for k, v in sorted(rep.qvals.items())})
                    else:
                        fq, aq = rq['Fq'], rq['aq']
                        hT = rep.hT
                        v_T = float(head_value(fq, aq, hT)[0])
                        rolled = head_value(fq, aq, hT[None] - U)                   # every id rolled back alone
                        per = v_T - rolled
                        wd = float(v_T - head_value(fq, aq, hT - U_wd)[0])
                        tot_rows = U[0:2 * sources.n:2] + U[1:2 * sources.n:2]      # a stroke = both its parts
                        tot = v_T - head_value(fq, aq, hT[None] - tot_rows)
                        _, pa, ri, anc = stroke_scores_from_ids(per, sources)
                        htr = head_tracin_scores(rep, qi, n_ids, refresh)
                        ht_tot, _, _, _ = stroke_scores_from_ids(htr, sources)
                        extra_q = dict(head_value_final=v_T, head_value_all_rolled_back=float(
                            head_value(fq, aq, rep.h0)[0]))
                    rec = query_record(run, sources, q, eng, tot, pa, ri, anc, wd, base_v[qi], tuned, req['top'],
                                       extra=None if tr else dict(tracin_head=ht_tot))
                    rec['run_model_value'] = orig_v[qi]
                    rec.update(extra_q)
                    check = validation(q, orig_v[qi], tuned, info, rec['explained'],
                                       extra_q.get('first_order_total'))
                    failed_validation |= check['state'] != 'verified'
                    enforce_validation(rec, check)
                    recs.append(rec)
                if tr:
                    note = ('TracIn over the exact replay, whole network: score = the stroke\'s first-order push on '
                            'the marked probability over the fine-tune (JVP per step, Nesterov/clip/wd accounted); '
                            'explained + residual = tuned - base')
                else:
                    note = ('gradient rollback of the output head over the exact replay: score = the marked value '
                            'with the final head minus the value with the stroke\'s accumulated head update rolled '
                            'back (final features); tracin_head = head-only TracIn for comparison')
                write_json(results_dir(request_path) / f'{req["id"]}.{eng}.json',
                           result_doc(req, run, eng, note, recs, info))
                del rep
                torch.cuda.empty_cache()
            done.append(eng)
            st.set(engines_done=list(done), progress=prog[1], stage=f'{eng} done')
        st.set(state='failed' if failed_validation else 'done', stage='validation failed' if failed_validation else 'done',
               message='One or more replay/attribution checks failed; their rankings are hidden.' if failed_validation else '',
               progress=1.0)
        log(f'explain {req["id"]}: done ({", ".join(done)})')
    except BaseException as e:
        st.set(state='failed', message=f'{type(e).__name__}: {e}'[:500])
        raise


def weights_diff(a, b):
    import torch
    mx, num, den = 0.0, 0.0, 0.0
    for (_, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        d = (p.detach().double() - q.detach().double())
        mx = max(mx, float(d.abs().max()))
        num += float((d * d).sum())
        den += float((q.detach().double() ** 2).sum())
    return dict(max_abs=mx, rel=math.sqrt(num / max(den, 1e-30)))


def list_runs(ws):
    ws = Path(ws)
    for d in sorted((ws / 'finetune').glob('r[0-9][0-9]')):
        for rp in sorted(d.glob('*/fold_all/receipt.json')):
            probs = standard_recipe_problems(read_json(rp))
            print(f'{d.name} {rp.parent.parent.name}: ' + ('replayable' if not probs else 'NOT: ' + '; '.join(probs)))


# ----------------------------------------------------------------------------------------------- leave-one-out
def counterfactual_pixels(run, remove):
    """Rebuild affected label masks from the frozen stroke log, including its bad-pixel exclusion and rings."""
    import ink_round_ledger as LG
    from PIL import Image
    out = {}
    for name in run.names:
        removed = {i for n, i in remove if n == name}
        if removed:
            reg = run.regions[name]
            kept = [e for i, e in enumerate(run.edits[name]) if i not in removed]
            cls = LG.replay_fast(kept, (reg['height'], reg['width']))
            valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
            bad = bad_of(run, name)
            if bad is not None:
                valid &= ~bad[0]
            pos, neg = LG.labels_fast(cls, valid)
        else:
            with np.load(run.dir / f'labels_{name}.npz') as labels:
                pos, neg = labels['pos'], labels['neg']
        ys, xs = np.nonzero(pos | neg)
        out[name] = (ys, xs, pos[ys, xs].astype(np.int8), np.zeros(len(ys), np.int64))
    return out


def check_stroke(request_path, engine, qid, region, index, result_id=None):
    """A selected ranking's one-stroke counterfactual. Runs only when requested, through the orchestrator."""
    import torch
    req = read_request(request_path)
    path = results_dir(request_path) / f'{req["id"]}.loo.json'
    index = int(index)
    entry = dict(qid=qid, region=region, index=index, engine=engine, state='running', message='',
                 job=os.environ.get('ORCH_JOB_ID'), started_utc=now_utc(), result_id=result_id or '')

    def publish():
        doc = read_json(path) if path.exists() else dict(format='inkaudit_loo_v1', request=req['id'], checks=[])
        doc['checks'] = [c for c in doc['checks'] if (c['qid'], c['region'], c['index'], c['engine']) !=
                         (qid, region, index, engine)] + [entry]
        write_json(path, doc)

    publish()
    try:
        if engine not in ENGINES:
            raise ValueError('unknown attribution engine')
        result = read_json(results_dir(request_path) / f'{req["id"]}.{engine}.json')
        if result_id and result.get('result_id') != result_id:
            raise ValueError('the explanation changed while the measurement was queued; select the stroke again')
        entry['result_id'] = result.get('result_id', '')
        publish()
        record = next(q for q in result['queries'] if q['qid'] == qid)
        if result.get('attribution_version', 0) < 2 or record.get('validation', {}).get('state') != 'verified':
            raise ValueError('Explain and verify this mark before measuring stroke removal')
        source = next(s for s in record['toward_error'] + record['against_error']
                      if s['region'] == region and s['index'] == index)
        run = load_run(req['workspace'], req['run'], req['scroll'],
                       exemplars_dir=Path(request_path).resolve().parent.parent / 'exemplars')
        if not run.receipt.get('base_sha256') or E.sha256(run.base_ckpt) != run.receipt['base_sha256']:
            raise ValueError('base checkpoint differs from the training receipt')
        if run.edits[region][index].get('t') != source['t']:
            raise ValueError('the selected stroke identity changed')
        q = build_query(run, next(m for m in req['queries'] if m['qid'] == qid), {}, require_evidence=True)
        if query_signature(q) != record.get('query_sha256') or any(
                q.evidence.get(k) != record.get('input_evidence', {}).get(k)
                for k in ('model_sha256', 'map_sha256', 'masks_sha256')):
            raise ValueError('the mark or its input evidence changed; rerun Explain')
        q.map_value = map_file_value(run, q)
        dev = device()
        original = F.load_model(run.model_path, dev)[0]
        before = query_pass(original, q, dev)['value']
        if validation(q, before)['state'] != 'verified':
            raise ValueError('the original model no longer reproduces the marked map')
        sources, _, vols, wins, srcs, plan = prepare(run)
        baseline = replay(run, wins, srcs, plan, sources, dev, head_queries=False)
        weights_error = weights_diff(baseline.model, original)['rel']
        value_error = abs(query_pass(baseline.model, q, dev)['value'] - before)
        if (not math.isfinite(weights_error) or weights_error > REPLAY_WEIGHTS_TOL or
                not math.isfinite(value_error) or value_error > REPLAY_VALUE_TOL):
            raise ValueError('baseline replay changed; rerun Explain')
        del baseline, original
        torch.cuda.empty_cache()
        pix = counterfactual_pixels(run, {(region, index)})
        changed, parts = build_windows(run, pix, vols)
        if changed:
            dummy = Sources()
            dummy.row('-', 0)
            cf = replay(run, changed, parts, make_plan(changed), dummy, dev, head_queries=False, check_head=False).model
        else:
            cf = F.load_model(run.base_ckpt, dev)[0]
        after = query_pass(cf, q, dev)['value']
        if not math.isfinite(after):
            raise ValueError('counterfactual produced a non-finite probability')
        entry.update(state='done', before=before, after=after, actual=after - before,
                     predicted=-source['score'], source_t=source['t'], model_sha256=q.evidence['model_sha256'],
                     map_sha256=q.evidence['map_sha256'], finished_utc=now_utc())
        publish()
    except BaseException as e:
        entry.update(state='failed', message=f'{type(e).__name__}: {e}')
        publish()
        raise


def footprint_of(ex, line_reg):
    """{sheet: [source rects]}: where an exemplar's whole canvas lies on its source sheet, through each fragment of its
    labels_from line that it overlaps (canvas (r, c) = line crop (r + dy, c + dx); a fragment maps crop to source by an
    offset). The zone a leave-one-out run holds out."""
    lf = ex['labels_from']
    x0, y0 = lf['dx'], lf['dy']
    x1, y1 = x0 + ex['width'], y0 + ex['height']
    out = {}
    for f in line_reg['fragments']:
        c0, r0, c1, r1 = f['crop']
        if min(c1, x1) <= max(c0, x0) or min(r1, y1) <= max(r0, y0):
            continue
        ox, oy = f['source'][0] - c0, f['source'][1] - r0
        rect = [ox + x0, oy + y0, ox + x1, oy + y1]
        if rect not in out.get(line_reg['sheet'], []):
            out.setdefault(line_reg['sheet'], []).append(rect)
    return out


def blank_held_out(mask, reg, zones, buffer=None):
    """Zero a line's label mask (crop frame) where the trainer drops labels: within BUFFER_PX of a held-out zone on
    the sheet grid (readerv2_annotate.training_windows' box rule), through the line's fragments. Returns px cleared."""
    buffer = R.BUFFER_PX if buffer is None else buffer
    n = 0
    for z in zones.get(reg.get('sheet'), []):
        zx0, zy0, zx1, zy1 = z[0] - buffer, z[1] - buffer, z[2] + buffer, z[3] + buffer
        for f in reg['fragments']:
            c0, r0, c1, r1 = f['crop']
            ox, oy = f['source'][0] - c0, f['source'][1] - r0
            a0, b0 = max(c0, zx0 - ox), max(r0, zy0 - oy)
            a1, b1 = min(c1, zx1 - ox), min(r1, zy1 - oy)
            if a0 < a1 and b0 < b1:
                sub = mask[b0:b1, a0:a1]
                n += int(np.count_nonzero(sub))
                sub[...] = 0
    return n


def make_loo(run_name, exemplar, name=None, workspace=None, into_run=False):
    """Leave-one-out (user 2026-10-08: "leave-one-out: yes, do that"): run_name's fine-tune replayed exactly -- its
    label snapshot, recipe, seed -- with the exemplar's footprint held out by the trainer's own rule (labels within
    BUFFER_PX dropped, voxels zeroed), saved as the audit run W/audit/runs/<name> (the annotator never lists it; the
    audit tool and this engine do), with its map on the exemplar and a report against the run and G12k there.

    into_run (user 2026-10-08: "we are only interested in holding out the labels for the area corresponding to
    pherc0211_piece2012_edit_20261008. all other labels can and should be used"): the run's OWN 'all' model, for a run
    with labels and no model yet (a retrain stopped before training): the annotator's model of every label but the
    exemplar's. Its maps on the lines come after (readerv2_annotate maps --run <run>), which then marks it done."""
    import shutil
    import tifffile
    import torch
    import zarr
    from PIL import Image
    ws = Path(workspace) if workspace else R.ws_dir()
    exdir = ws / 'audit' / 'exemplars' / exemplar
    ex = read_json(exdir / 'region.json')
    scroll = ex['scroll']
    pieces = sorted({f.get('piece') for f in ex.get('fragments', []) if f.get('piece') is not None})
    if into_run:
        name = run_name
        out = ws / 'finetune' / run_name
        if (out / scroll / 'fold_all' / 'model.pth').exists():
            raise SystemExit(f'{run_name} already has a model: into_run trains only a run that has none')
    else:
        name = name or f'{run_name}x{pieces[0] if len(pieces) == 1 else "ex"}'
        out = ws / 'audit' / 'runs' / name
    fold = out / scroll / 'fold_all'
    t_start = now_utc()
    run = load_run(ws, run_name, scroll, exemplars_dir=ws / 'audit' / 'exemplars', untrained=into_run)
    line_reg = run.regions[ex['labels_from']['region']]
    zones = footprint_of(ex, line_reg)
    log(f'{name}: {run_name} minus {exemplar}; held out on the sheet grid: {zones} (+ {R.BUFFER_PX} px)')
    print('[orch] stage loo: labels and windows', flush=True)
    receipt = dict(run.receipt)
    receipt['hold_out_zones'] = zones
    receipt['leave_one_out'] = dict(of=run_name, exemplar=exemplar, zones=zones, buffer_px=R.BUFFER_PX,
                                    created_utc=now_utc())
    run.receipt = receipt                                   # zones_of reads the zones from here
    sources = Sources()
    pix = labelled_pixels(run, sources)
    vols = {}
    wins, srcs = build_windows(run, pix, vols)
    plan = make_plan(wins)
    rp_src = run.dir / scroll / 'fold_all' / 'receipt.json'
    full = read_json(rp_src)['windows'] if rp_src.exists() and not into_run else \
        [dict(ink=len(w.pos), background=len(w.neg)) for w in wins]      # into_run: no earlier model to compare with
    log(f'{name}: {len(wins)} windows ({len(full)} in {run_name}); ink {sum(len(w.pos) for w in wins):,} / background '
        f'{sum(len(w.neg) for w in wins):,} px ({sum(f["ink"] for f in full):,} / {sum(f["background"] for f in full):,} '
        f'in {run_name})')
    dev = device()
    print('[orch] stage loo: training (the run\'s recipe, replayed)', flush=True)
    rep = replay(run, wins, srcs, plan, sources, dev, check_head=False)
    log(f'{name}: trained {len(plan)} steps in {rep.seconds:.0f}s')
    # the run directory: the source run's labels and recipe, this model, a receipt that says what was held out
    fold.mkdir(parents=True, exist_ok=True)
    if not into_run:                                        # an audit run carries a copy of the source run's labels
        for f in run.dir.iterdir():
            if f.is_file() and (f.name.startswith('labels') or f.name in ('strokes.txt',)):
                shutil.copy2(f, out / f.name)
        if (out / 'labels_snapshot').exists():
            shutil.rmtree(out / 'labels_snapshot')
        shutil.copytree(run.dir / 'labels_snapshot', out / 'labels_snapshot')
    cleared = 0
    for mp in (out / 'labels_snapshot').glob('*.png'):
        reg_name = next((n for n in run.regions if mp.name.startswith(n + '_')), None)
        if reg_name is None or reg_name not in run.regions:
            continue
        m = np.array(Image.open(mp))
        c = blank_held_out(m, run.regions[reg_name], zones)
        if c:
            Image.fromarray(m).save(mp)
            cleared += c
    log(f'{name}: the held-out labels cleared from the snapshot masks ({cleared:,} px): the tool shows what it trained on')
    recipe = read_json(run.dir / 'recipe.json')
    if into_run:
        recipe.update(round=f'every {scroll} label but {exemplar}',
                      note=f'all {scroll} labels from G12k, the exemplar {exemplar} held out (its footprint on '
                           f'{line_reg["sheet"]} + {R.BUFFER_PX} px); no per-site folds (user 2026-10-08)',
                      leave_one_out=receipt['leave_one_out'])
    else:
        recipe.update(round=f'{recipe.get("round", run_name)} minus {exemplar}',
                      note=f'leave-one-out: {run_name} with the exemplar {exemplar} held out (its footprint on '
                           f'{line_reg["sheet"]} + {R.BUFFER_PX} px)',
                      leave_one_out=receipt['leave_one_out'])
    write_json(out / 'recipe.json', recipe)
    cfg = torch.load(str(run.base_ckpt), map_location='cpu', weights_only=False)['config']
    tmp = fold / 'model.pth.partial'
    torch.save(dict(model=rep.model.model.state_dict(), config=cfg, step=len(plan),
                    finetune=dict(base=str(run.base_ckpt), scroll=scroll, fold='all', steps=len(plan),
                                  batch=receipt.get('batch'), lr=receipt.get('lr'), seed=receipt.get('seed'),
                                  recipe=run.recipe, anchor_weight=run.anchor, leave_one_out=receipt['leave_one_out'])),
               str(tmp))
    os.replace(tmp, fold / 'model.pth')
    receipt['windows'] = [E.window_record(w) for w in wins]
    receipt['created_utc'] = now_utc()
    receipt['seconds'] = round(rep.seconds, 1)
    write_json(fold / 'receipt.json', receipt)
    if into_run:                                            # its line maps come next: readerv2_annotate maps marks it done
        st = read_json(out / 'status.json') if (out / 'status.json').exists() else {}
        st.update(run=name, done=False, stage=f'{scroll}: maps', error=None, model_utc=now_utc(), only_scroll=scroll,
                  round=recipe['round'], leave_one_out=receipt['leave_one_out'], updated_utc=now_utc())
        write_json(out / 'status.json', st)
    else:
        write_json(out / 'status.json', dict(run=name, started_utc=t_start, finished_utc=now_utc(), done=True, stage='done',
                                             only_scroll=scroll, round=recipe['round'],
                                             leave_one_out=receipt['leave_one_out']))
    # its map on the exemplar (best quality, as every run's) and the three maps against the user's labels there
    print('[orch] stage loo: the map on the exemplar', flush=True)
    source_stamp = E.volume_stamp(ex['zarr'])
    vol = np.asarray(zarr.open(ex['zarr'], mode='r')[:])
    rendered = np.asarray(Image.open(exdir / 'valid.png')) > 0
    model = rep.model
    model.eval()
    with torch.no_grad():
        prob = R.predict(model, vol, 0, vol.shape[1], 0, vol.shape[2], dev)
    a = np.clip(np.rint(prob * 255), 0, 255).astype(np.uint8)
    a[~rendered] = 0
    mpath = exdir / 'ft_maps' / f'{exemplar}_k+00_ftall-{name}_{R.MAP_TAG}.tif'
    tmp = mpath.with_suffix('.partial')
    tifffile.imwrite(tmp, a, compression='zlib')
    os.replace(tmp, mpath)
    E.write_map_evidence(mpath, ex, [[0, 0, ex['width'], ex['height']]], rendered, np.zeros_like(rendered),
                         fold / 'model.pth', E.sha256(fold / 'model.pth'), source_stamp)
    L = np.load(exdir / 'labels.npz')
    pos, neg = L['pos'] & rendered, L['neg'] & rendered
    lab = pos | neg
    report = dict(run=name, of=run_name, exemplar=exemplar, zones=zones, windows=len(wins), windows_of=len(full),
                  test=dict(ink_px=int(pos.sum()), background_px=int(neg.sum()), note='the exemplar\'s labels as of '
                            'its pack (line09, shifted); this model never trained on them'),
                  maps={})
    # every run's map on the exemplar, against the same labels: this one first, then the others (a run that saw these
    # labels, an earlier held-out run), then G12k
    def tag_of(p):
        rn = p.name.split('_ftall-')[1].rsplit('_' + R.MAP_TAG, 1)[0]
        rd = ws / 'finetune' / rn if (ws / 'finetune' / rn).is_dir() else ws / 'audit' / 'runs' / rn
        rr = read_json(rd / 'recipe.json') if (rd / 'recipe.json').exists() else {}
        return f'{rn} ({rr.get("round", "")})'
    others = [p for p in sorted((exdir / 'ft_maps').glob(f'{exemplar}_k+00_ftall-*_{R.MAP_TAG}.tif')) if p != mpath]
    maps = ([(f'{name} (' + ('every label but these' if into_run else 'leave-one-out') + ')', mpath)]
            + [(tag_of(p), p) for p in others]
            + [('G12k (base)', exdir / 'ft_maps' / f'{exemplar}_k+00_base_{R.MAP_TAG}.tif')])
    for tag, p in maps:
        if not p.exists():
            continue
        m = tifffile.imread(str(p)).astype(np.float64) / 255.0
        y = pos[lab]
        report['maps'][tag] = dict(path=str(p), ap=float(F.average_precision(m[lab], y)), auc=float(F.auc(m[lab], y)),
                                   share_ge_half=float((m[rendered] >= 0.5).mean()))
        log(f'{tag}: AP {report["maps"][tag]["ap"]:.4f} AUC {report["maps"][tag]["auc"]:.4f} on the exemplar\'s labels; '
            f'{100 * report["maps"][tag]["share_ge_half"]:.1f}% of its papyrus >= .5')
    write_json(out / 'loo_report.json', report)
    log(f'LOO done: {out} (map {mpath.name})')
    return out


# ------------------------------------------------------------------------------------------------------- nuke
# User 2026-10-09 21:40: "give me an 'auto-kill strokes' button. ie. if I flag a false positive, and it has a bunch of
# strokes that contribute ... let me click one button to preview them all and then optionally nuke 'em in the next
# annotator run. (and then track strokes already nuked.) nuke, in this case, means that the positive strokes should
# become negative ('ah, there was no ink here!')" -- "build flip default, please. (but you know, maybe we want both?)"
#
# A nuke acts on the explain result of one mark: the strokes that pushed it toward the mistake, chosen by a minimum
# push (probability units, the engine's score) or automatically (the top pushes whose sum would bring the mark back
# under 0.5), minus the strokes a nuke already acted on. Per stroke it appends to the line's LIVE stroke log an exact-run
# erase of the stroke's painted footprint and, for 'flip', a not-ink stroke over the same pixels at the stroke's own
# painted depth; both carry the request, mark, engine, score and the original stroke's timestamp in their 'view', which
# is the ledger: nuked_strokes() reads it back and later selections skip them. The masks are regenerated so the
# annotator shows the change (it reloads a line whose log changed elsewhere); the next fine-tune replays the log.
NUKE_TOOL = 'inkinf.py nuke'
NUKE_ACTIONS = ('flip', 'erase')


def live_log_path(ws, region):
    return Path(ws) / 'labels' / f'{region}_edits.jsonl'


def nuked_strokes(ws, region):
    """{original stroke t: action} of the strokes a nuke already acted on, from the live log's nuke records."""
    out = {}
    for e in load_edits(live_log_path(ws, region)):
        v = e.get('view') or {}
        if v.get('tool') == NUKE_TOOL and v.get('from_t') and e.get('erase'):
            out[v['from_t']] = v.get('action', 'flip')
    return out


def nuke_selection(qr, min_score=None, auto=False, exclude=None, action='flip'):
    """(chosen rows, the push needed) of a query result: its 'toward_error' strokes with a positive push, best first,
    without the already-nuked ones (exclude: region -> {t: action}); 'flip' takes ink strokes only (a not-ink stroke
    that pushed a false positive cannot become more not-ink; erase it instead). auto = the top pushes until their sum
    reaches what brings the mark back across 0.5 (at least one)."""
    exclude = exclude or {}
    rows = [r for r in qr.get('toward_error', []) if float(r.get('score', 0)) > 0
            and r.get('t') not in exclude.get(r['region'], {})
            and (action == 'erase' or r.get('cls') in ('ink', 'letter'))]
    rows.sort(key=lambda r: -float(r['score']))
    tv = float(qr.get('tuned_value', qr.get('map_value', 0.5)))
    need = max(0.0, tv - 0.5) if qr.get('kind') == 'fp' else max(0.0, 0.5 - tv)
    if auto:
        chosen, acc = [], 0.0
        for r in rows:
            if chosen and acc >= need:
                break
            chosen.append(r)
            acc += float(r['score'])
        return chosen, need
    return [r for r in rows if float(r['score']) >= float(min_score or 0.0)], need


def nuke(request_path, engine, qid, min_score=None, auto=False, action='flip', dry=False, ws_override=None):
    """The nuke of one mark's culprit strokes (see above). Returns the summary dict (also written to
    W/audit/nuked/<request>.<engine>.<qid>.<stamp>.json unless dry)."""
    if action not in NUKE_ACTIONS:
        raise SystemExit(f'action {action!r}: one of {NUKE_ACTIONS}')
    q = read_request(request_path, ws_override)
    ws = Path(q['workspace'])
    res_p = results_dir(request_path) / f"{q['id']}.{engine}.json"
    if not res_p.exists():
        raise SystemExit(f'no {engine} result for request {q["id"]} ({res_p})')
    doc = read_json(res_p)
    qr = next((x for x in doc.get('queries', []) if x.get('qid') == qid), None)
    if qr is None:
        raise SystemExit(f'request {q["id"]}: no mark {qid} in the {engine} result')
    if action == 'flip' and qr.get('kind') != 'fp':
        raise SystemExit('flip is for a false positive (ink strokes become not-ink); on a false negative use --action erase')
    regions = {r['region'] for r in qr.get('toward_error', [])}
    exclude = {reg: nuked_strokes(ws, reg) for reg in regions}
    chosen, need = nuke_selection(qr, min_score, auto, exclude, action)
    stamp = now_utc()
    summary = dict(format='inkaudit_nuke_v1', request=q['id'], engine=engine, qid=qid, kind=qr.get('kind'),
                   result_id=doc.get('result_id'), run=q['run'], action=action, min_score=min_score, auto=auto,
                   push_needed=need, tuned_value=qr.get('tuned_value'), created_utc=stamp, dry=dry,
                   already_nuked={reg: len(v) for reg, v in exclude.items() if v},
                   strokes=[dict(region=r['region'], index=r['index'], t=r.get('t'), cls=r.get('cls'), score=r['score'],
                                 px=r.get('px'), bbox=r.get('bbox')) for r in chosen],
                   push_sum=float(sum(float(r['score']) for r in chosen)), px_sum=int(sum(int(r.get('px', 0)) for r in chosen)))
    log(f"nuke {q['id']} {engine} {qid} ({qr.get('kind')}, tuned {qr.get('tuned_value')}): {len(chosen)} strokes, push "
        f"{summary['push_sum']:+.4f} (needed {need:.4f}), {summary['px_sum']:,} px, action {action}"
        + (f"; already nuked: {summary['already_nuked']}" if summary['already_nuked'] else '') + ('; DRY' if dry else ''))
    if dry or not chosen:
        return summary
    regs = {r['name']: r for r in R.ws_regions(ws)}
    snap = ws / 'finetune' / q['run'] / 'labels_snapshot'
    if not snap.is_dir() and (ws / 'audit' / 'runs' / q['run'] / 'labels_snapshot').is_dir():
        snap = ws / 'audit' / 'runs' / q['run'] / 'labels_snapshot'
    by_region = {}
    for r in chosen:
        by_region.setdefault(r['region'], []).append(r)
    import label_port as LP
    written = {}
    for region, rs in by_region.items():
        if region not in regs:
            raise SystemExit(f'{region}: not a served region of the workspace; nothing written')
        edits = load_edits(snap / f'{region}_edits.jsonl')
        lines = []
        for r in rs:
            e = edits[int(r['index'])] if int(r['index']) < len(edits) else {}
            if e.get('t') != r.get('t'):
                raise SystemExit(f"{region} #{r['index']}: the run's snapshot stroke ({e.get('t')}) is not the result's ({r.get('t')}); nothing written")
            pixels_from_runs(r['runs'])                   # validates the footprint
            view = dict(region=region, tool=NUKE_TOOL, request=q['id'], qid=qid, engine=engine, result_id=doc.get('result_id'),
                        from_index=int(r['index']), from_t=r.get('t'), score=float(r['score']), action=action)
            lines.append(dict(t=stamp, cls='ink', erase=True, radius=0, pts=r['runs'], view=view))
            if action == 'flip':
                ov = e.get('view') or {}
                lines.append(dict(t=stamp, cls='notink', erase=False, radius=0, pts=r['runs'],
                                  view=dict(view, f=ov.get('f', 'sheet'), k=int(ov.get('k', 0)))))
        lp = live_log_path(ws, region)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, 'a', encoding='utf-8') as fh:
            for ln in lines:
                fh.write(json.dumps(ln) + '\n')
        shape = (int(regs[region]['height']), int(regs[region]['width']))
        cls_, _, _ = LP.replay(ws / 'labels', region, shape)
        LP.masks_png(ws / 'labels', region, cls_)
        written[region] = len(lines)
        log(f'{region}: {len(rs)} strokes nuked ({action}), {len(lines)} records appended, masks regenerated')
    summary['written'] = written
    out = ws / 'audit' / 'nuked'
    out.mkdir(parents=True, exist_ok=True)
    sp = out / f"{q['id']}.{engine}.{qid}.{stamp.replace(':', '').replace('-', '')[:15]}_{uuid.uuid4().hex[:6]}.json"
    write_json(sp, summary)
    summary['summary_path'] = str(sp)
    return summary


def nuke_selftest():
    """A two-stroke region, a fake tracin result naming both strokes: flip nukes the one above the threshold (erase +
    not-ink records, masks), auto takes what crosses 0.5, a second nuke finds nothing new, erase on the rest."""
    import label_port as LP
    import selftest_scratch as ST
    with ST.scratch('nuke_selftest') as td:
        ws = Path(td)
        reg = 'T_line01'
        H_, W_ = 40, 60
        (ws / 'regions' / reg).mkdir(parents=True)
        write_json(ws / 'regions' / reg / 'region.json', dict(name=reg, width=W_, height=H_, scroll='T', box='T_box'))
        write_json(ws / 'workspace.json', dict(regions=[dict(name=reg, dir=f'regions/{reg}', width=W_, height=H_, scroll='T')]))
        s0 = dict(t='2026-10-09T00:00:01+00:00', cls='ink', erase=False, radius=0, pts=[[5, 10], [20, 10], [5, 11], [20, 11]], view=dict(f='raw', k=2))
        s1 = dict(t='2026-10-09T00:00:02+00:00', cls='ink', erase=False, radius=0, pts=[[30, 20], [40, 20]], view=dict(f='sheet'))
        s2 = dict(t='2026-10-09T00:00:03+00:00', cls='notink', erase=False, radius=0, pts=[[2, 30], [8, 30]], view={})
        (ws / 'labels').mkdir()
        with open(ws / 'labels' / f'{reg}_edits.jsonl', 'w', encoding='utf-8') as fh:
            for e in (s0, s1, s2):
                fh.write(json.dumps(e) + '\n')
        snap = ws / 'finetune' / 'rT' / 'labels_snapshot'
        snap.mkdir(parents=True)
        shutil.copy2(ws / 'labels' / f'{reg}_edits.jsonl', snap / f'{reg}_edits.jsonl')
        (ws / 'audit' / 'requests').mkdir(parents=True)
        (ws / 'audit' / 'results').mkdir()
        rq = ws / 'audit' / 'requests' / 'aT.json'
        write_json(rq, dict(format=REQUEST_FORMAT, id='aT', run='rT', scroll='T', workspace=str(ws),
                            queries=[dict(qid='m1', region=reg, kind='fp', pts=[[50, 5], [55, 5]])]))
        rows = [dict(region=reg, index=0, t=s0['t'], cls='ink', score=0.30, px=32, runs=s0['pts'], bbox=[5, 10, 21, 12]),
                dict(region=reg, index=1, t=s1['t'], cls='ink', score=0.05, px=11, runs=s1['pts'], bbox=[30, 20, 41, 21]),
                dict(region=reg, index=2, t=s2['t'], cls='notink', score=0.02, px=7, runs=s2['pts'], bbox=[2, 30, 9, 31])]
        write_json(ws / 'audit' / 'results' / 'aT.tracin.json', dict(format=RESULT_FORMAT, result_id='rid1', queries=[
            dict(qid='m1', region=reg, kind='fp', tuned_value=0.72, toward_error=rows, against_error=[])]))
        n = 0

        def check(c, m):
            nonlocal n
            n += 0 if c else 1
            print(('  ok   ' if c else '  FAIL ') + m)
        s = nuke(rq, 'tracin', 'm1', min_score=0.1, dry=True)
        check([x['index'] for x in s['strokes']] == [0] and not (ws / 'audit' / 'nuked').exists(), 'dry run: one stroke at >= 0.1, nothing written')
        s = nuke(rq, 'tracin', 'm1', auto=True)
        check([x['index'] for x in s['strokes']] == [0] and abs(s['push_needed'] - 0.22) < 1e-9, 'auto: the top push (0.30) covers the 0.22 needed')
        edits = load_edits(live_log_path(ws, reg))
        check(len(edits) == 5 and edits[3]['erase'] and edits[3]['cls'] == 'ink' and edits[4]['cls'] == 'notink' and not edits[4]['erase'],
              'flip = an erase record and a not-ink record appended')
        check(edits[4]['view']['f'] == 'raw' and edits[4]['view']['k'] == 2 and edits[4]['view']['from_t'] == s0['t'] and
              edits[4]['view']['tool'] == NUKE_TOOL and edits[4]['view']['action'] == 'flip', "the not-ink stroke keeps the original's depth and names it")
        cls_, _, _ = LP.replay(ws / 'labels', reg, (H_, W_))
        check(cls_[10, 5] == LP.CLASSES['notink'] and cls_[10, 20] == LP.CLASSES['notink'] and cls_[20, 30] == LP.CLASSES['ink'],
              'the flipped pixels read not-ink, the other stroke stays ink')
        png = np.asarray(__import__('PIL.Image', fromlist=['Image']).open(ws / 'labels' / f'{reg}_notink.png'))
        check(png[10, 5] == 255 and png[20, 30] == 0, 'the not-ink mask PNG follows')
        check(nuked_strokes(ws, reg) == {s0['t']: 'flip'}, 'the ledger reads back from the log')
        s = nuke(rq, 'tracin', 'm1', min_score=0.0, dry=True)
        check([x['index'] for x in s['strokes']] == [1] and s['already_nuked'] == {reg: 1}, 'a second flip skips the nuked stroke and the not-ink one')
        s = nuke(rq, 'tracin', 'm1', min_score=0.0, action='erase')
        check([x['index'] for x in s['strokes']] == [1, 2] and len(load_edits(live_log_path(ws, reg))) == 7, 'erase takes the rest, one record each')
        cls_, _, _ = LP.replay(ws / 'labels', reg, (H_, W_))
        check(cls_[20, 30] == 0 and cls_[30, 2] == 0, 'erased pixels carry no label')
        check(sorted(p.name for p in (ws / 'audit' / 'nuked').glob('*.json')).__len__() == 2, 'two summaries written')
        try:
            nuke(rq, 'tracin', 'm1', action='flip', min_score=0.0)
            fn_ok = True
        except SystemExit:
            fn_ok = False
        check(fn_ok, 'a flip with nothing left to take is a no-op, not an error')
    print(f'inkinf nuke selftest: {n} failure(s)')
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('explain')
    a.add_argument('request')
    a.add_argument('--refresh', type=int, default=REFRESH)
    a.add_argument('--workspace')
    a = sub.add_parser('runs')
    a.add_argument('--workspace')
    a = sub.add_parser('check-stroke')
    a.add_argument('request')
    a.add_argument('engine', choices=ENGINES)
    a.add_argument('qid')
    a.add_argument('region')
    a.add_argument('index', type=int)
    a.add_argument('--result-id')
    a = sub.add_parser('loo')
    a.add_argument('run')
    a.add_argument('exemplar')
    a.add_argument('--name')
    a.add_argument('--workspace')
    a.add_argument('--into-run', action='store_true', help="train the run's own 'all' model (a run with labels, no model)")
    sub.add_parser('selftest')
    a = sub.add_parser('ftest')
    a.add_argument('name')
    a.add_argument('args', nargs='*')
    a = sub.add_parser('nuke', help="a mark's culprit strokes erased or flipped to not-ink in the live stroke log")
    a.add_argument('request')
    a.add_argument('engine', choices=ENGINES)
    a.add_argument('qid')
    a.add_argument('--min-score', type=float, default=None, help='strokes whose push is at least this (probability units)')
    a.add_argument('--auto', action='store_true', help='the top pushes whose sum brings the mark back across 0.5')
    a.add_argument('--action', choices=NUKE_ACTIONS, default='flip')
    a.add_argument('--dry', action='store_true', help='list the selection, write nothing')
    a.add_argument('--workspace')
    sub.add_parser('nuke-selftest')
    args = ap.parse_args()
    if args.cmd == 'explain':
        explain(args.request, args.refresh, args.workspace)
    elif args.cmd == 'runs':
        list_runs(args.workspace or R.ws_dir())
    elif args.cmd == 'check-stroke':
        check_stroke(args.request, args.engine, args.qid, args.region, args.index, args.result_id)
    elif args.cmd == 'loo':
        make_loo(args.run, args.exemplar, args.name, args.workspace, into_run=args.into_run)
    elif args.cmd == 'selftest':
        import inkinf_test
        inkinf_test.selftest()
    elif args.cmd == 'ftest':
        import inkinf_test
        inkinf_test.ftest(args.name, args.args)
    elif args.cmd == 'nuke':
        s = nuke(args.request, args.engine, args.qid, args.min_score, args.auto, args.action, args.dry, args.workspace)
        print(json.dumps(dict(strokes=len(s['strokes']), push_sum=s['push_sum'], push_needed=s['push_needed'], px=s['px_sum'],
                              written=s.get('written'), summary=s.get('summary_path'), already_nuked=s['already_nuked'])), flush=True)
    elif args.cmd == 'nuke-selftest':
        sys.exit(nuke_selftest())


if __name__ == '__main__':
    main()
