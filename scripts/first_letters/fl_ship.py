"""First Letters, from the annotator's candidates to a sendable package, for ANY scroll -- what PHerc0343 and PHerc0211
taught us, as one tool (2026-10-10; user: "look at what we have now learned from pherc0343 and pherc0211 and attempt
to implement improvements"). The PHerc0211 submission was assembled from one-off scripts with the scroll, the
candidates and the close-ups written into them (output/beauty_pherc0211_20261009/beauty.py,
output/five_sheets_pherc0211_20261009/retrain_all_0211.py, output/pherc0211_loo_20261009/loo_0211.py, the package's
pack_0211.py); this is the same flow with everything scroll-specific in a config:

  candidates  the annotator's submission candidates on the scroll's lines (<workspace>/submission_candidates.json),
              numbered in creation order, each matched to the accepted close-up packed over its rectangle (the line's
              region.json fragment that carries `closeup` and overlaps the rectangle; the newest when several)
  loo         per candidate a hold-out fine-tune: G12k + the lines' labels replayed now, the candidate's rectangle
              grown by plane_px held out on its own line, AND every label of any line within loo.proximity_vox
              (default 20; 0 = the rectangle alone) of the candidate's close-up surface in 3-D (2026-10-10: on a
              crushed sheet the rectangle alone left r55's labels 0.3 vox from PHerc0211's shipped window), CERTIFIED
              on the arrays (scripts/ink/holdout_cert.py) before it trains; <ws>/audit/runs/<prefix>N
  beauty      per candidate on its close-up surface: its own hold-out model as the final map (stale maps of a reused
              tag remade), the letter finder, the narrow CT composite (max -2..2: the sheets' -4..4 erases dark
              strokes), display calibration (each map's overlay centred on the threshold that covers G12k's papyrus
              share at 0.5), the claim window inside the user's rectangle (<= 19.9 mm a side, image <= 3.9601 cm^2
              and 3-D <= 4 cm^2, most letters), the figures (graded warm overlay, black-and-white, whole chunk)
  side        the layer-reversed control of G12k and the final model, scored in the claim window
  distance    the claim window's 3-D distance to every training label of its hold-out model, per line and class
              (the rect hold-out cannot see the same papyrus or an adjacent crushed wrap on another line)
  preview     the hold-out model read out on the SHIPPED close-up without changing it (maps into cand<n>/preview):
              ink share, side test, agreement with the shipped map, the shipped letters kept; preview.html. The
              window comes from this experiment's beauty pass or from preview.window_from (GPU)
  explainer   the candidate's rectangle mapped with its hold-out model into the line's ft_maps (the explainer and
              the audit tool open the run on it)
  page        <exp>/REPORT.html, every image inlined (reports are HTML, user 2026-10-09)
  package     the sendable ZIP for the chosen candidate (scripts/first_letters/fl_package.py): the claim window as
              given, legend annotations (nothing written over the papyrus), the 3-D distance to every training
              label, the image rendered from the packaged tifxyz. GATED: no package while a training label of the
              hold-out run lies within package.min_label_distance_vox (default 12: the model reads +-10 layers) of
              the window in 3-D, unless package.accept_label_distance gives the reason, which claim.json discloses

    python/.venv/Scripts/python.exe -u scripts/first_letters/fl_ship.py <config.json> <stage> [...] [--cand N ...]
    python/.venv/Scripts/python.exe -u scripts/first_letters/fl_ship.py --selftest

GPU stages (loo, beauty's ink, side, explainer) belong in an orchestrator job (gpu any). Config: see
configs/first_letters/ship_pherc0211.json; every key is described in its _doc fields.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'first_letters'))
sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
sys.path.insert(0, str(ROOT / 'scripts'))
PY = ROOT / 'python' / '.venv' / 'Scripts' / 'python.exe'
DEFAULT_PROXIMITY_VOX = 20.0     # loo: labels of any line this close (3-D) to the candidate's surface are held out
MIN_LABEL_DISTANCE_VOX = 12.0    # package: the model reads +-10 layers; PHerc0343 shipped at 50.6 vox
WARM = np.array([255, 196, 40], np.float32)        # the graded warm overlay (user: orange, never red)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf-8')
    os.replace(tmp, p)


def now():
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def rp(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class Ship:
    """The config, resolved: paths, the scroll, the knobs (defaults = the PHerc0211 choices)."""

    def __init__(self, cfg_path):
        self.cfg_path = Path(cfg_path)
        C = read(cfg_path)
        self.C = C
        self.scroll = C['scroll']
        self.um = float(C['voxel_um'])
        self.ws = rp(C['workspace'])
        self.lines = C['lines']                               # region-name prefix of the scroll's served lines
        self.exp = rp(C['exp'])
        self.cu_root = rp(C.get('closeup_root', 'output/annotator_closeups'))
        self.raw_l0 = C['raw_l0']
        b = C.get('beauty', {})
        self.composite = tuple(b.get('composite', ['max', -2, 2]))
        self.square_mm = float(b.get('square_mm', 19.9))
        self.target_cm2 = float(b.get('target_cm2', 3.9601))
        lo = C.get('loo', {})
        self.plane_px = int(lo.get('plane_px', 128))
        self.margin_px = int(lo.get('margin_px', 256))
        self.run_prefix = lo.get('run_prefix', f'loo_{self.scroll.lower()}_cand')
        self.final_n = C.get('final')
        self.px_cm = 10000.0 / self.um

    def log(self, msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        self.exp.mkdir(parents=True, exist_ok=True)
        with open(self.exp / 'fl_ship.log', 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    def cdir(self, n):
        d = self.exp / f'cand{n}'
        d.mkdir(parents=True, exist_ok=True)
        return d


# ------------------------------------------------------------------------------------------------- candidates
def match_closeup(region_info, rect):
    """The close-up packed over a crop rectangle of a line: among the line's fragments that carry `closeup`, the
    ones whose crop overlaps the rectangle; the newest (by id) wins. None when the rectangle has no close-up."""
    x0, y0, x1, y1 = rect
    hits = []
    for f in region_info.get('fragments', []):
        cu = f.get('closeup')
        if not cu:
            continue
        a0, b0, a1, b1 = f['crop']
        if a0 < x1 and x0 < a1 and b0 < y1 and y0 < b1:
            ov = (min(a1, x1) - max(a0, x0)) * (min(b1, y1) - max(b0, y0))
            hits.append((cu, ov))
    if not hits:
        return None
    return sorted(hits, key=lambda h: (h[0], h[1]))[-1][0]


def candidates(sh):
    """[{n, id, region, crop_rects, display_rect, closeup, ...}] of the scroll's candidates (creation order); the
    config may list them explicitly ({n, store_id, closeup}) to pin a numbering or a close-up."""
    store = read(sh.ws / 'submission_candidates.json')
    explicit = sh.C.get('candidates')
    by_id = {q['id']: q for q in store['candidates']}
    out = []
    if isinstance(explicit, list):
        for e in explicit:
            q = dict(by_id[e['store_id']])
            q['n'] = int(e['n'])
            q['closeup'] = e.get('closeup')
            out.append(q)
    else:
        cs = sorted([q for q in store['candidates'] if q.get('region', '').startswith(sh.lines)], key=lambda q: q['created_utc'])
        for i, q in enumerate(cs, 1):
            q = dict(q)
            q['n'] = i
            q['closeup'] = None
            out.append(q)
    for q in out:
        if not q['closeup']:
            info = read(sh.ws / 'regions' / q['region'] / 'region.json')
            q['closeup'] = match_closeup(info, q['crop_rects'][0])
    return out


def stage_candidates(sh, want=None):
    cs = candidates(sh)
    write(sh.exp / 'candidates.json', dict(created_utc=now(), scroll=sh.scroll, lines=sh.lines, candidates=cs))
    for q in cs:
        sh.log(f"cand{q['n']}: {q['id']} on {q['region']} rect {q['crop_rects'][0]} -> close-up {q['closeup']}")
    return cs


def cand(sh, n):
    p = sh.exp / 'candidates.json'
    cs = read(p)['candidates'] if p.exists() else stage_candidates(sh)
    return next(q for q in cs if q['n'] == n)


# ------------------------------------------------------------------------------------------------- the close-up
def closeup(sh, cid):
    """(close-up config, submission dir, tifxyz dir, map name) of a close-up, or None while it has no render."""
    cfg = sh.cu_root / cid / 'closeup_config.json'
    summ = sh.cu_root / cid / f'{cid}_closeup_summary.json'
    subcfg = sh.cu_root / cid / f'{cid}_submission.json'
    if not cfg.exists() or not summ.exists():
        return None
    sub = sh.cu_root / cid / 'submission_out' / 'submission' / Path(read(summ)['final_dir']).name
    name = read(subcfg)['name'] if subcfg.exists() else f"{sh.scroll.lower()}_{cid}"
    seg = sub / 'mesh' / f'{name}_p000'
    if not (seg / 'x.tif').exists() or not (sub / 'render' / f'{name}_ct_composite.tif').exists():
        return None
    return dict(cfg=cfg, sub=sub, seg=seg, name=name, cid=cid, subcfg=subcfg)


def model_maps(c):
    out = []
    for mp in sorted((c['sub'] / 'ink').glob(f"{c['name']}_*.tif")):
        tag = mp.stem[len(c['name']) + 1:]
        if not tag.endswith('_reversed'):
            out.append((tag, mp))
    return out


def gray(a):
    return a[..., 0] if a.ndim == 3 else a


def stretch(ct, mask):
    t = ct.astype(np.float32)
    lo, hi = np.percentile(t[mask], (0.5, 99.5)) if mask.any() else (0, 255)
    return np.clip((t - lo) / max(1e-6, hi - lo) * 255, 0, 255).astype(np.uint8)


def calibrate(maps, mask):
    """{tag: {threshold, share_at_half, share_at_threshold}}: G12k at 0.5; every other map centred on the threshold
    that covers the same share of the papyrus as G12k at 0.5 (the fine-tunes sit ~0.13 higher: display only)."""
    if 'G12k' not in maps:
        return {}
    ref = float((maps['G12k'][mask] >= 0.5).mean())
    out = {}
    for tag, p in maps.items():
        if p.shape != mask.shape:
            continue
        t = 0.5 if tag == 'G12k' else float(np.quantile(p[mask], 1 - ref))
        out[tag] = dict(threshold=round(t, 3), share_at_half=round(float((p[mask] >= 0.5).mean()), 4),
                        share_at_threshold=round(float((p[mask] >= t).mean()), 4))
    return out


def overlay(ct, m, mask, t=None, lv=None):
    """The ink over the CT shown faint, in the display of record (scripts/ink/ink_display.py, the PHerc0306B winners' display
    exactly; the user, 2026-11-02: "Use *exactly* their threshold and also their display standards (black text on white)"):
    darkness from the map's median to its 99.9th percentile over `mask`, no threshold, near-black ink over the CT compressed to
    a pale grey (m in 0..255, ct the grey CT).  lv: levels to use instead (a control is shown at its main map's levels).  `t`,
    the centre of the retired 0.25..0.75 warm-overlay window (10-09), is ignored."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ink'))
    import ink_display as ID
    d, _ = ID.darkness(np.asarray(m, np.float32), mask, lv)
    return ID.ink_over_ct(d, ct, mask)


def rect_on_canvas(sh, cid, rect):
    """A line crop rectangle -> the close-up canvas, through the packed fragment's crop and the close-up's window."""
    sp = sh.ws / 'closeups' / cid / 'state.json'
    if not sp.exists():
        return None
    st = read(sp)
    win = st.get('window')
    rj = sh.ws / 'regions' / str(st.get('line')) / 'region.json'
    if not (win and rj.exists()):
        return None
    fr = next((f for f in read(rj)['fragments'] if f.get('closeup') == cid), None)
    if fr is None:
        return None
    x0, y0, x1, y1 = rect
    cx0, cy0 = fr['crop'][0], fr['crop'][1]
    return [x0 - cx0 + win[0], y0 - cy0 + win[1], x1 - cx0 + win[0], y1 - cy0 + win[1]]


def surface_area_cm2(X, um):
    """3-D area (cm^2) of tifxyz quads (X: (h, w, 3) node positions; -1 / nan = no surface)."""
    ok = np.isfinite(X).all(-1) & (X > -0.5).all(-1)
    a, b, c_, d = X[:-1, :-1], X[:-1, 1:], X[1:, :-1], X[1:, 1:]
    good = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    t1 = 0.5 * np.linalg.norm(np.cross(b - a, c_ - a), axis=-1)
    t2 = 0.5 * np.linalg.norm(np.cross(b - d, c_ - d), axis=-1)
    return float(((t1 + t2) * good).sum()) * (um * 1e-4) ** 2


def best_window(rect, ink, boxes, side_px, target_px2, area3d, step=16, min_h=256):
    """The claim window inside rect [x0, y0, x1, y1]: w = min(side, rect w), h = min(rect h, target / w), slid in
    `step` px for the most letter boxes fully inside (ties: the ink share); shortened by `step` until area3d(window)
    <= 4 cm^2. Returns (letters, ink share, window) or None. Pure: the selftest checks it."""
    rx0, ry0, rx1, ry1 = rect
    w = min(side_px, rx1 - rx0)
    h = min(ry1 - ry0, int(target_px2 / max(1, w)))
    S = np.pad(ink[ry0:ry1, rx0:rx1].astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    boxes = np.asarray(boxes, np.int64).reshape(-1, 4)
    while h >= min_h:
        best = None
        for yy in range(ry0, ry1 - h + 1, step):
            for xx in range(rx0, rx1 - w + 1, step):
                inside = (boxes[:, 0] >= xx) & (boxes[:, 1] >= yy) & (boxes[:, 2] <= xx + w) & (boxes[:, 3] <= yy + h)
                a0, b0, a1, b1 = yy - ry0, xx - rx0, yy - ry0 + h, xx - rx0 + w
                share = float(S[a1, b1] - S[a0, b1] - S[a1, b0] + S[a0, b0]) / (w * h)
                key = (int(inside.sum()), share)
                if best is None or key > best[0]:
                    best = (key, [xx, yy, xx + w, yy + h])
        if best and area3d(best[1]) <= 4.0:
            return best[0][0], best[0][1], best[1]
        h -= step
    return None


def kept_window(win, ink, boxes):
    """(letters, ink share, window) of a GIVEN claim window, counted as best_window counts them: a re-ship keeps the
    window it claimed and only the model changes (beauty.keep_window_from)."""
    x0, y0, x1, y1 = (int(v) for v in win)
    bx = np.asarray(boxes, np.int64).reshape(-1, 4)
    inside = (bx[:, 0] >= x0) & (bx[:, 1] >= y0) & (bx[:, 2] <= x1) & (bx[:, 3] <= y1)
    return int(inside.sum()), float(ink[y0:y1, x0:x1].sum()) / max(1, (x1 - x0) * (y1 - y0)), [x0, y0, x1, y1]


def b64(png, max_w=1800, q=82):
    from PIL import Image
    im = Image.open(png).convert('RGB')
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, 'JPEG', quality=q, optimize=True)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode("ascii")}" width="{im.width}" height="{im.height}">'


def font(sz):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('arial.ttf', sz)
    except OSError:
        return ImageFont.load_default()


# ------------------------------------------------------------------------------------------------- loo
def holdout_plan(labels_line, crop_rects, plane_px):
    """(flat indices of the held labels, ink, background) of one line's arrays: every labelled pixel inside the crop
    rectangle(s) grown by plane_px (the rect rule)."""
    pos, neg = labels_line['pos'], labels_line['neg']
    h, w = pos.shape
    box = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in crop_rects:
        box[max(0, y0 - plane_px):min(h, y1 + plane_px), max(0, x0 - plane_px):min(w, x1 + plane_px)] = True
    sel = (pos | neg) & box
    idx = np.flatnonzero(sel)
    return idx, int((pos & box).sum()), int((neg & box).sum())


def proximity_indices(surface_pts, label_pts, ys, xs, width, vox):
    """Flat crop indices of the labels whose 3-D point lies within `vox` of the candidate's surface points, and the
    nearest remaining distance of the others (inf when none within 4 x vox). Pure: the selftest checks it."""
    from scipy.spatial import cKDTree
    if not len(label_pts) or not len(surface_pts):
        return np.zeros(0, np.int64), float('inf')
    lo, hi = surface_pts.min(0) - 4 * vox, surface_pts.max(0) + 4 * vox
    cand_ = np.nonzero((label_pts >= lo).all(1) & (label_pts <= hi).all(1))[0]
    if not len(cand_):
        return np.zeros(0, np.int64), float('inf')
    d, _ = cKDTree(surface_pts).query(label_pts[cand_], k=1, workers=16, distance_upper_bound=4 * vox)
    near = cand_[d < vox]
    rest = d[(d >= vox) & np.isfinite(d)]
    return (ys[near].astype(np.int64) * width + xs[near]), (float(rest.min()) if len(rest) else float('inf'))


def apply_plan(labels_line, idx):
    pos, neg = labels_line['pos'].copy(), labels_line['neg'].copy()
    py, px = np.divmod(idx, pos.shape[1])
    pos[py, px] = False
    neg[py, px] = False
    return dict(labels_line, pos=pos, neg=neg)


def run_dir_of(sh, n):
    """The hold-out run of candidate n: loo.runs[n] when the config names one (a workspace-relative run dir, e.g.
    PHerc0211's candidate 5 = finetune/r55), else <ws>/audit/runs/<run_prefix>n."""
    named = (sh.C.get('loo', {}).get('runs') or {}).get(str(n))
    return sh.ws / named if named else sh.ws / 'audit' / 'runs' / f'{sh.run_prefix}{n}'


def prepare_loo(sh, n, d, *, snapshot=True, proximity_cache_dir=None):
    """Replay and certify one hold-out; a refresh can supply an already frozen snapshot."""
    import readerv2_annotate as A
    import holdout_cert as HC
    q = cand(sh, n)
    d = Path(d)
    snap = d / 'labels_snapshot'
    if snapshot:
        snap.mkdir(parents=True)
        for p in sorted((sh.ws / 'labels').iterdir()):
            if p.suffix in ('.jsonl', '.png') and '.part' not in p.name:
                shutil.copy2(p, snap / p.name)
    elif not snap.is_dir():
        raise ValueError(f'Missing frozen labels: {snap}')
    write(d / 'recipe.json', dict(recipe=A.recipe(sh.ws), anchor_weight=A.RECIPES[A.recipe(sh.ws)], pinned_utc=now(),
                                  only_scroll=sh.scroll, round=f'fl_ship: G12k + the {sh.lines}* labels, candidate {n} held out (rect rule)'))
    A.set_status(d, 'labels', only_scroll=sh.scroll, round='fl_ship hold-out')
    summary = A.build_labels(sh.ws, d, sh.scroll)
    other = [r for r in summary['regions'] if not r.startswith(sh.lines)]
    labels = A.load_labels(sh.ws, d)
    for r in other:                                   # only the scroll's current lines train (user 10-09: fix2 only)
        labels.pop(r, None)
        (d / f'labels_{r}.npz').unlink(missing_ok=True)
    if other:
        sh.log(f'cand{n}: {len(other)} region(s) outside {sh.lines}* left out: {other}')
    line = q['region']
    idx, ink, bg = holdout_plan(labels[line], q['crop_rects'], sh.plane_px)
    hold = d / 'holdout'
    hold.mkdir(exist_ok=True)
    np.savez_compressed(hold / f'labels_cand{n}.npz', **{f'idx_{line}': idx})
    write(hold / 'plan.json', dict(created_utc=now(), rule=dict(rule='rect', plane_px=sh.plane_px,
                                   text="held out: the labels of the candidate's own line inside its crop rectangle grown by plane_px (crop frame); nothing on any other line"),
                                   candidates=[dict(n=n, id=q['id'], region=line, pieces=q.get('pieces'), crop_rects=q['crop_rects'])]))
    labels[line] = apply_plan(labels[line], idx)
    changed = {line}
    held = {line: dict(ink=ink, background=bg)}
    proximity = None
    vox = sh.C.get('loo', {}).get('proximity_vox', DEFAULT_PROXIMITY_VOX)
    if vox:
        # the 3-D proximity rule (2026-10-10: PHerc0211 cand5's shipped window had r55 training labels 0.4 vox away
        # in 3-D, on line 09 and on line 10 beyond the rectangle -- the rect rule alone cannot see the same papyrus on
        # another line or across a fold): every label of ANY line within `vox` of the candidate rectangle's surface
        # (the close-up tifxyz the claim is rendered from) is held out too
        import fl_submission as FSUB
        import proximity_cache as PC
        import tifffile
        c = closeup(sh, q['closeup'])
        rc = rect_on_canvas(sh, c['cid'], q['display_rect']) if c else None
        if rc is None:
            raise SystemExit(f'cand{n}: proximity_vox needs the candidate\'s close-up surface (none rendered)')
        m = tifffile.imread(c['seg'] / 'mask.tif') > 0
        x0, y0, x1, y1 = max(0, rc[0]), max(0, rc[1]), min(m.shape[1], rc[2]), min(m.shape[0], rc[3])
        surf = np.stack([tifffile.imread(c['seg'] / f'{a}.tif')[y0:y1, x0:x1][m[y0:y1, x0:x1]] for a in ('z', 'y', 'x')], 1).astype(np.float32)
        info = read(sh.ws / 'regions' / line / 'region.json')
        oc = dict(sheet_blocks_report=info['layers_report']) if info.get('layers_report') else dict(sheet_tifxyz=sh.C['loo']['sheet_tifxyz'])
        lookup, how = FSUB.surface_lookup(oc)
        geometry = PC.surface_identity(oc, ROOT)
        # Include the lookup implementation; a mapping fix must not reuse old distances.
        geometry['lookup_sha256'] = PC.sha(FSUB.__file__)
        def validate_geometry():
            current = PC.surface_identity(oc, ROOT)
            current['lookup_sha256'] = PC.sha(FSUB.__file__)
            if current != geometry:
                raise RuntimeError('Surface geometry changed during the hold-out check')
        proximity_query = PC.Proximity(surf, float(vox), workers=int(os.environ.get('OMP_NUM_THREADS', '8')))
        cache_dir = proximity_cache_dir or sh.ws / 'audit' / 'proximity_cache'
        served = {r['name']: r for r in A.ws_regions(sh.ws)}
        nearest_left = float('inf')
        cache_stats = {}
        for name in sorted(labels):
            L = labels[name]
            sh.log(f'cand{n}: checking {name} training labels on the 3-D surface')
            pidx, rest, stats = proximity_query.query(served[name], L['pos'] | L['neg'], lookup,
                 cache_dir=cache_dir, geometry=geometry, validate_geometry=validate_geometry)
            cache_stats[name] = stats
            sh.log(f'cand{n}: {name}: {stats["seconds"]:.1f}s; reused {stats["reused"]:,}, '
                   f'queried {stats["queried"]:,}; {len(pidx):,} inside the proximity hold-out')
            nearest_left = min(nearest_left, rest)
            if len(pidx):
                pi, pb = int(L['pos'].flat[pidx].sum()), int(L['neg'].flat[pidx].sum())
                labels[name] = apply_plan(L, pidx)
                changed.add(name)
                hh = held.setdefault(name, dict(ink=0, background=0))
                hh['ink'] += pi
                hh['background'] += pb
                np.savez_compressed(hold / f'proximity_{name}.npz', idx=pidx)
                sh.log(f'cand{n}: proximity {vox} vox: held {pi:,} ink + {pb:,} not-ink px on {name}')
        proximity = dict(vox=float(vox), surface_points=int(len(surf)), located_through=how,
                         min_remaining_vox=None if not np.isfinite(nearest_left) else round(nearest_left, 2),
                         held_px={k: v['ink'] + v['background'] for k, v in held.items() if k != line},
                         cache=cache_stats)
    # Write the final arrays once, using the replay's fast, lossless NPZ writer.
    # The candidate line used to be recompressed before AND after proximity.
    for name in sorted(changed):
        A.save_npz(d / f'labels_{name}.npz', **labels[name])
    sj = read(d / 'labels.json')
    for r in other:
        sj['regions'].pop(r, None)
    sj['leave_one_out'] = dict(candidate=n, id=q['id'], region=line, pieces=q.get('pieces'), held=held, plan=str(hold / 'plan.json'),
                               **({'proximity': proximity} if proximity else {}))
    write(d / 'labels.json', sj)
    sh.log(f'cand{n}: held out on {line}: ink {ink:,} px, not-ink {bg:,} px')
    cert = HC.certify(d)
    sh.log(f"cand{n}: hold-out certificate {'OK' if cert['ok'] else 'FAILED'}: " +
           '; '.join(f"{'PASS' if c['ok'] else 'FAIL'} {c['check']}" for c in cert['checks']))
    if not cert['ok']:
        A.set_status(d, 'failed: hold-out certificate')
        raise SystemExit(f'cand{n}: the hold-out certificate failed ({d / "holdout_certificate.json"}); not training')
    return labels


def stage_loo(sh, n):
    """One certified hold-out fine-tune for candidate n (GPU)."""
    import readerv2_annotate as A
    d = sh.ws / 'audit' / 'runs' / f'{sh.run_prefix}{n}'
    if d.exists():
        aside = d.with_name(f'{d.name}_before_{time.strftime("%Y%m%dT%H%M%S")}')
        shutil.move(str(d), str(aside))
        sh.log(f'cand{n}: the previous {d.name} moved to {aside.name}')
    labels = prepare_loo(sh, n, d)
    t = time.time()
    A.train(sh.ws, d, labels, 'all', sh.scroll)
    A.set_status(d, 'done', done=True, finished_utc=now(), scrolls=[sh.scroll], folds=0, audit_run=True, leave_one_out=n)
    sh.log(f'cand{n}: model in {time.time() - t:.0f}s -> {d / sh.scroll / "fold_all" / "model.pth"}')
    return d


def loo_model(sh, n):
    p = run_dir_of(sh, n) / sh.scroll / 'fold_all' / 'model.pth'
    return p if p.exists() else None


# ------------------------------------------------------------------------------------------------- beauty
def set_final_model(sh, c, tag, model):
    """The close-up's final model = the candidate's hold-out model (the previous final becomes an agreement model);
    maps of a tag made by another model are moved aside so the ink stage remakes them. True when anything changed."""
    C = read(c['cfg'])
    cur = next((m for m in C['models'] if m.get('role') == 'final'), None)
    rel = Path(model).resolve().relative_to(ROOT).as_posix()
    sha = hashlib.sha256(Path(model).read_bytes()).hexdigest()
    ink = c['sub'] / 'ink'
    made = read(ink / 'ink.json')['maps'] if (ink / 'ink.json').exists() else {}
    moved = False
    for rev in ('', '_reversed'):
        mp = ink / f"{c['name']}_{tag}{rev}.tif"
        if mp.exists() and made.get(mp.name, {}).get('sha256') != sha:
            os.replace(mp, mp.with_name(mp.name + f'_before_{time.strftime("%Y%m%dT%H%M%S")}'))
            moved = True
    if cur and cur['tag'] == tag and cur.get('path') == rel and not moved:
        return False
    models = [dict(m, role='agreement' if m.get('role') == 'final' else m.get('role', 'agreement')) for m in C['models'] if m['tag'] != tag]
    models.append(dict(tag=tag, path=rel, role='final',
                       label=f'{tag}: the candidate\'s hold-out fine-tune (fl_ship) -- the submission map'))
    C['models'] = models
    write(c['cfg'], C)
    return True


def run_fs(c, phase):
    import fl_squares_submit as FS
    rc = FS.main(str(c['cfg']), c['cid'], phase)
    if rc:
        raise SystemExit(f"{c['cid']}: fl_squares_submit {phase} exit {rc}")


def render_beauty(sh, n, c):
    """The beauty composite of the close-up surface (vc_render_tifxyz, the registry's vc_render record)."""
    import engine_audit as EA
    out = sh.cdir(n) / 'render_beauty'
    if (out / '00.tif').exists():
        return out / '00.tif'
    out.mkdir(parents=True, exist_ok=True)
    acc, a, b = sh.composite
    vcr = EA.resolve('vc_render')['path']
    cmd = [vcr, '--volume', sh.raw_l0, '--group-idx', '0', '--segmentation', str(c['seg']), '--slice-step', '1',
           '--flip-normals', '--cache-gb', '24', '--voxel-size', str(sh.um), '--voxel-unit', 'micrometer',
           '--composite-collapse', '--scale', '1', '--accum-type', str(acc), f'--composite-start={a}',
           f'--composite-end={b}', '--tif-output', str(out)]
    with open(out / 'vc_render.log', 'wb') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='32'),
                            creationflags=0x00004000 if os.name == 'nt' else 0).returncode     # below normal
    if rc or not (out / '00.tif').exists():
        raise SystemExit(f'cand{n}: vc_render exit {rc} (see {out}/vc_render.log)')
    return out / '00.tif'


def stage_beauty(sh, n, ink=True):
    import tifffile
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    q = cand(sh, n)
    c = closeup(sh, q['closeup']) if q.get('closeup') else None
    if c is None:
        sh.log(f'cand{n}: no rendered close-up ({q.get("closeup")}); skipped')
        return None
    out = sh.cdir(n)
    model = loo_model(sh, n)
    tag = f'ft-{run_dir_of(sh, n).name}' if model else 'G12k'
    if ink and model and set_final_model(sh, c, tag, model):
        run_fs(c, 'ink')                                  # every missing map (fl_submission remakes stale ones)
        for p in (c['sub'] / 'claim', c['sub'] / 'images', c['sub'] / 'letters'):
            if p.exists():                                # the letters and the claim follow the new final model
                shutil.move(str(p), str(p.with_name(p.name + f'_before_{time.strftime("%Y%m%dT%H%M%S")}')))
        sh.log(f'cand{n}: final model {tag}; maps made, letters and claim to be redone')
    if not (c['sub'] / 'claim' / 'claim.json').exists():
        run_fs(c, 'finish')
    ctp = render_beauty(sh, n, c)
    mask = tifffile.imread(c['seg'] / 'mask.tif') > 0
    maps = {t: gray(tifffile.imread(mp)).astype(np.float32) / 255.0 for t, mp in model_maps(c)}
    cal = calibrate(maps, mask)
    write(out / 'calibration.json', dict(rule="overlay centred on the threshold giving G12k's p>=0.5 papyrus share", models=cal))
    rc = rect_on_canvas(sh, c['cid'], q['display_rect'])
    if rc is None:
        sh.log(f'cand{n}: the rectangle is not on the close-up canvas; no claim window')
        return None
    Hh, W = mask.shape
    rect = [max(0, rc[0]), max(0, rc[1]), min(W, rc[2]), min(Hh, rc[3])]
    final = next((m['tag'] for m in read(c['cfg'])['models'] if m.get('role') == 'final'), 'G12k')
    t = cal.get(final, {}).get('threshold', 0.5)
    inkmask = (maps[final] >= t) & mask if final in maps else mask
    lp = c['sub'] / 'letters' / final / 'letters.json'
    boxes = [L['box'] for L in read(lp)['letters']] if lp.exists() else []
    X = np.stack([tifffile.imread(c['seg'] / f'{a}.tif').astype(np.float64) for a in 'xyz'], -1)
    side = int(round(sh.square_mm * sh.px_cm / 10.0))
    kw = sh.C.get('beauty', {}).get('keep_window_from')
    kp = rp(kw.format(n=n)) if kw else None
    if kp is not None and kp.exists():
        res = kept_window(read(kp)['claim_window_canvas'], inkmask, boxes)
        sh.log(f'cand{n}: the claim window is kept from {kp} (a re-ship: only the model changes)')
    else:
        res = best_window(rect, inkmask, boxes, side, sh.target_cm2 * sh.px_cm ** 2,
                          lambda win: surface_area_cm2(X[win[1]:win[3] + 1, win[0]:win[2] + 1], sh.um))
    if res is None:
        sh.log(f'cand{n}: no claim window fits the rectangle')
        return None
    nl, share, win = res
    w, h = win[2] - win[0], win[3] - win[1]
    rec = dict(store_id=q['id'], region=q['region'], rect_crop=q['display_rect'], rect_canvas=rect,
               rect_mm=[round((rect[2] - rect[0]) / sh.px_cm * 10, 2), round((rect[3] - rect[1]) / sh.px_cm * 10, 2)],
               claim_window_canvas=win, claim_size_px=[w, h],
               claim_size_mm=[round(w / sh.px_cm * 10, 2), round(h / sh.px_cm * 10, 2)],
               claim_area_image_cm2=round(w * h / sh.px_cm ** 2, 4),
               claim_area_surface3d_cm2=round(surface_area_cm2(X[win[1]:win[3] + 1, win[0]:win[2] + 1], sh.um), 4),
               claim_letters=nl, claim_letters_total_on_canvas=len(boxes), claim_ink_share=round(share, 4),
               final_model=final, overlay_threshold=t, closeup=c['cid'], closeup_name=c['name'])
    write(out / 'candidate.json', rec)
    ct = stretch(gray(tifffile.imread(ctp)), mask)
    ct[~mask] = 0
    bar = int(round(sh.px_cm))
    figs = {}
    pad = 80
    X0, Y0, X1, Y1 = max(0, rect[0] - pad), max(0, rect[1] - pad), min(W, rect[2] + pad), min(Hh, rect[3] + pad)
    sl = (slice(Y0, Y1), slice(X0, X1))
    for mt in (final, 'G12k'):
        if mt not in maps:
            continue
        tt = cal.get(mt, {}).get('threshold', 0.5)
        m8 = np.clip(maps[mt] * 255, 0, 255)
        for style in ('orange', 'bw'):
            if style == 'orange':
                im = Image.fromarray(overlay(ct[sl], m8[sl], mask[sl], tt))
            else:
                pr = np.clip((maps[mt][sl] - (tt - 0.25)) / 0.5, 0, 1) * mask[sl]
                im = Image.fromarray(np.clip(pr * 255, 0, 255).astype(np.uint8)).convert('RGB')
            dr = ImageDraw.Draw(im)
            dr.rectangle([rect[0] - X0, rect[1] - Y0, rect[2] - X0, rect[3] - Y0], outline=(80, 140, 255) if style == 'orange' else (110, 110, 110), width=4)
            dr.rectangle([win[0] - X0, win[1] - Y0, win[2] - X0, win[3] - Y0], outline=(80, 255, 120) if style == 'orange' else (170, 170, 170), width=4)
            dr.rectangle([rect[0] - X0 + 20, Y1 - Y0 - 60, rect[0] - X0 + 20 + bar, Y1 - Y0 - 46], fill=(255, 255, 255))
            p = out / f'cand{n}_candidate_{mt}_{style}.png'
            im.save(p)
            figs[f'{mt}_{style}'] = p
    rgb = overlay(ct, np.clip(maps[final] * 255, 0, 255), mask, t) if final in maps else np.stack([ct] * 3, -1)
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    dr.rectangle(rect, outline=(80, 140, 255), width=6)
    dr.rectangle(win, outline=(60, 255, 60), width=6)
    dr.rectangle([40, im.height - 70, 40 + bar, im.height - 50], fill=(255, 255, 255))
    s = min(1.0, 2400 / im.width)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(out / f'cand{n}_whole_{final}.png')
    figs['whole'] = out / f'cand{n}_whole_{final}.png'
    write(out / 'figures.json', {k: str(v) for k, v in figs.items()})
    sh.log(f'cand{n}: claim {win} = {rec["claim_size_mm"]} mm, {rec["claim_area_image_cm2"]} cm^2 image / '
           f'{rec["claim_area_surface3d_cm2"]} cm^2 3-D, {nl} letters ({final}, overlay threshold {t:.2f})')
    return rec


# ------------------------------------------------------------------------------------------------- side / explainer
def side_shares(fwd, rev, mask, t):
    """(forward, reversed) share of the papyrus at or above t (probabilities in 0..1)."""
    m = mask.astype(bool)
    return float((fwd[m] >= t).mean()) if m.any() else 0.0, float((rev[m] >= t).mean()) if m.any() else 0.0


def stage_side(sh, n):
    import tifffile
    q = cand(sh, n)
    c = closeup(sh, q['closeup']) if q.get('closeup') else None
    rec_p = sh.cdir(n) / 'candidate.json'
    if c is None or not rec_p.exists():
        sh.log(f'cand{n}: no beauty pass yet; side test skipped')
        return None
    rec = read(rec_p)
    C = read(c['cfg'])
    final = rec['final_model']
    C['reverse_controls'] = sorted({'G12k', final})
    write(c['cfg'], C)
    run_fs(c, 'ink')
    cal = read(sh.cdir(n) / 'calibration.json')['models']
    x0, y0, x1, y1 = rec['claim_window_canvas']
    mask = (tifffile.imread(c['seg'] / 'mask.tif') > 0)[y0:y1, x0:x1]
    res = {}
    for tag in C['reverse_controls']:
        f = c['sub'] / 'ink' / f"{c['name']}_{tag}.tif"
        r = c['sub'] / 'ink' / f"{c['name']}_{tag}_reversed.tif"
        if not (f.exists() and r.exists()):
            continue
        a = gray(tifffile.imread(f))[y0:y1, x0:x1].astype(np.float32) / 255.0
        b = gray(tifffile.imread(r))[y0:y1, x0:x1].astype(np.float32) / 255.0
        fw, rv = side_shares(a, b, mask, cal.get(tag, {}).get('threshold', 0.5))
        res[tag] = dict(forward=round(fw, 4), reversed=round(rv, 4), ratio=round(rv / fw, 3) if fw else None)
    write(sh.cdir(n) / 'side_test.json', dict(window=rec['claim_window_canvas'], shares=res,
                                               rule='share of the claim window at or above each map\'s display threshold, layers in reading order vs reversed'))
    sh.log(f'cand{n}: side test {res}')
    return res


def claim_record(sh, n):
    """(record, path) of candidate n's claim: this experiment's beauty pass (cand<n>/candidate.json), else the shipped
    one named by preview.window_from ('{n}' = the candidate) -- an experiment that only reads a hold-out model out on
    the shipped window (preview) has no beauty pass of its own. (None, None) when neither exists."""
    own = sh.cdir(n) / 'candidate.json'
    if own.exists():
        return read(own), own
    wf = sh.C.get('preview', {}).get('window_from')
    if wf and rp(wf.format(n=n)).exists():
        return read(rp(wf.format(n=n))), rp(wf.format(n=n))
    return None, None


def stage_distance(sh, n, bound=64.0):
    """How close, in 3-D, the candidate's claim window is to the training labels of ITS hold-out model (2026-10-10:
    PHerc0211's shipped window had r55 labels 0.3 vox away on an adjacent crushed wrap; the rect hold-out cannot see
    other lines). Per line and class: the nearest label, and the share of the window's papyrus within 4 / 12 / 20 vox.
    cand<n>/distance.json; the page shows it. CPU; the labels are located through the line's layers report."""
    import tifffile
    import readerv2_annotate as A
    import fl_submission as FSUB
    q = cand(sh, n)
    rec, _ = claim_record(sh, n)
    c = closeup(sh, q['closeup']) if q.get('closeup') else None
    run = run_dir_of(sh, n)
    if c is None or rec is None or not (run / 'labels.json').exists():
        sh.log(f'cand{n}: distance skipped (no claim window or no hold-out run)')
        return None
    x0, y0, x1, y1 = rec['claim_window_canvas']
    valid = (tifffile.imread(c['seg'] / 'mask.tif') > 0)[y0:y1, x0:x1]
    W3 = np.stack([tifffile.imread(c['seg'] / f'{a}.tif')[y0:y1, x0:x1][valid] for a in ('z', 'y', 'x')], 1).astype(np.float32)
    info = read(sh.ws / 'regions' / q['region'] / 'region.json')
    oc = dict(sheet_blocks_report=info['layers_report']) if info.get('layers_report') else dict(sheet_tifxyz=sh.C['loo']['sheet_tifxyz'])
    lookup, how = FSUB.surface_lookup(oc)
    served = {r['name']: r for r in A.ws_regions(sh.ws)}
    per, d_any, d_ink = [], np.full(len(W3), np.inf), np.full(len(W3), np.inf)
    for f in sorted(run.glob('labels_*.npz')):
        name = f.stem[len('labels_'):]
        if name not in served:
            continue
        L = np.load(f)
        for cls, arr in (('ink', L['pos']), ('not-ink', L['neg'])):
            pts, _, _ = FSUB.label_points(served[name], arr, lookup)
            near = FSUB.nearest_points(W3, pts, bound)
            if not len(near):
                continue
            d = FSUB.window_distances(W3, near, bound)
            d_any = np.minimum(d_any, d)
            if cls == 'ink':
                d_ink = np.minimum(d_ink, d)
            per.append(dict(line=name, cls=cls, min_vox=round(float(d.min()), 2),
                            window_within_12=round(float((d <= 12).mean()), 4), window_within_20=round(float((d <= 20).mean()), 4)))

    def share(d, lim):
        return round(float((d <= lim).mean()), 4) if len(d) else 0.0
    res = dict(window=rec['claim_window_canvas'], run=run.name, located_through=how, searched_within_vox=bound,
               nearest_any_vox=None if not np.isfinite(d_any).any() else round(float(d_any.min()), 2),
               nearest_ink_vox=None if not np.isfinite(d_ink).any() else round(float(d_ink.min()), 2),
               window_within={f'{lim}': dict(any=share(d_any, lim), ink=share(d_ink, lim)) for lim in (4, 12, 20)},
               per=[x for x in per if x['window_within_20'] > 0 or x['min_vox'] < bound],
               rule='the model reads +-10 layers: nothing should be within 12 vox (PHerc0343 shipped at 50.6 vox)')
    write(sh.cdir(n) / 'distance.json', res)
    sh.log(f"cand{n}: nearest training label {res['nearest_any_vox']} vox (ink {res['nearest_ink_vox']}); window within 12 vox "
           f"{100 * res['window_within']['12']['any']:.1f}% (ink {100 * res['window_within']['12']['ink']:.1f}%)")
    return res


def preview_metrics(ref, new, new_rev, mask, t_ref, t_new, boxes=()):
    """The shipped final map (ref) against a candidate model's map (new) in a claim window (probabilities 0..1,
    window-local arrays): the ink share of each at its calibrated threshold, their pixel agreement (IoU of the two
    ink masks, Pearson r of the probabilities), the new model's side test (new_rev = its reversed-layer map), and the
    shipped letters' retention: per letter box (window-local [x0, y0, x1, y1]) the ink share under each map; a letter
    is kept when the new share is at least half the shipped one."""
    m = mask.astype(bool)
    a, b = (ref >= t_ref) & m, (new >= t_new) & m
    union = int((a | b).sum())
    r = float(np.corrcoef(ref[m], new[m])[0, 1]) if m.sum() > 2 and ref[m].std() > 0 and new[m].std() > 0 else None
    letters = []
    for x0, y0, x1, y1 in boxes:
        bm = m[y0:y1, x0:x1]
        if not bm.any():
            continue
        letters.append(dict(box=[int(x0), int(y0), int(x1), int(y1)], shipped=round(float(a[y0:y1, x0:x1][bm].mean()), 3),
                            new=round(float(b[y0:y1, x0:x1][bm].mean()), 3)))
    kept = sum(1 for q in letters if q['shipped'] > 0 and q['new'] >= 0.5 * q['shipped'])
    side = None
    if new_rev is not None:
        fw, rv = side_shares(new, new_rev, m, t_new)
        side = dict(forward=round(fw, 4), reversed=round(rv, 4), ratio=round(rv / fw, 3) if fw else None)
    return dict(ink_share_shipped=round(float(a[m].mean()), 4) if m.any() else 0.0,
                ink_share_new=round(float(b[m].mean()), 4) if m.any() else 0.0,
                iou=round(int((a & b).sum()) / union, 4) if union else None, pearson_r=None if r is None else round(r, 4),
                side_new=side, letters_in_window=len(letters), letters_kept=kept, letters=letters)


def stage_preview(sh, n):
    """Candidate n's hold-out model READ OUT on the shipped close-up without changing it (2026-10-10: PHerc0211
    candidate 5 under the 3-D proximity hold-out; re-shipping is the user's call, and the beauty stage would rewrite
    the close-up's final model, claim and letters). The close-up is only read: the model's maps (forward + reversed)
    go to cand<n>/preview/ink through `fl_submission.py preview`; the window is the shipped claim (claim_record);
    calibration as the beauty pass (area-matched to G12k at 0.5); the side test, the agreement with the shipped
    final map and the shipped letters' retention -> cand<n>/preview/preview.json + preview.html (figures inlined).
    GPU (the inference); everything else CPU."""
    import tifffile
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    q = cand(sh, n)
    c = closeup(sh, q['closeup']) if q.get('closeup') else None
    model = loo_model(sh, n)
    shipped, sp = claim_record(sh, n)
    if c is None or model is None or shipped is None:
        sh.log(f'cand{n}: preview skipped (close-up {c is not None}, model {model}, claim {sp})')
        return None
    run = run_dir_of(sh, n)
    tag = f'ft-{run.name}'
    final = shipped.get('final_model') or 'G12k'
    d = sh.cdir(n) / 'preview'
    (d / 'ink').mkdir(parents=True, exist_ok=True)
    rel = Path(model).resolve().relative_to(ROOT).as_posix()
    env = dict(os.environ, FL_SUBMISSION_CONFIG=Path(c['subcfg']).resolve().relative_to(ROOT).as_posix())
    t0 = time.time()
    with open(d / 'fl_submission_preview.log', 'ab') as lf:
        rc = subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/first_letters/fl_submission.py'), 'preview',
                             str(d / 'ink'), f'{tag}={rel}'], cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f'cand{n}: fl_submission preview exit {rc} (see {d}/fl_submission_preview.log)')
    sh.log(f'cand{n}: preview maps of {tag} in {time.time() - t0:.0f}s')
    mask = tifffile.imread(c['seg'] / 'mask.tif') > 0
    maps = {t: gray(tifffile.imread(mp)).astype(np.float32) / 255.0 for t, mp in model_maps(c) if t in ('G12k', final)}
    nf, nr = d / 'ink' / f"{c['name']}_{tag}.tif", d / 'ink' / f"{c['name']}_{tag}_reversed.tif"
    maps[tag] = gray(tifffile.imread(nf)).astype(np.float32) / 255.0
    rev = gray(tifffile.imread(nr)).astype(np.float32) / 255.0 if nr.exists() else None
    cal = calibrate(maps, mask)
    x0, y0, x1, y1 = shipped['claim_window_canvas']
    sl = (slice(y0, y1), slice(x0, x1))
    lp = c['sub'] / 'letters' / final / 'letters.json'
    boxes = []
    for L in (read(lp)['letters'] if lp.exists() else []):
        bx = L['box']
        if bx[0] >= x0 and bx[1] >= y0 and bx[2] <= x1 and bx[3] <= y1:
            boxes.append([bx[0] - x0, bx[1] - y0, bx[2] - x0, bx[3] - y0])
    t_ref = cal.get(final, {}).get('threshold', 0.5)
    t_new = cal.get(tag, {}).get('threshold', 0.5)
    met = preview_metrics(maps[final][sl], maps[tag][sl], rev[sl] if rev is not None else None, mask[sl], t_ref, t_new, boxes)
    side_p = Path(sp).parent / 'side_test.json'
    cert_p = run / 'holdout_certificate.json'
    dist_p = sh.cdir(n) / 'distance.json'
    res = dict(created=time.strftime('%Y-%m-%d %H:%M'), candidate=n, closeup=c['cid'], window=shipped['claim_window_canvas'],
               window_from=str(sp), shipped_final=final, model=dict(tag=tag, path=rel, run=run.name,
               sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest()),
               certificate_ok=read(cert_p).get('ok') if cert_p.exists() else None,
               distance=read(dist_p) if dist_p.exists() else None, calibration=cal, metrics=met,
               shipped_side=read(side_p)['shares'] if side_p.exists() else None,
               rule='the close-up is only read: these maps are not the submission until the user re-ships')
    write(d / 'preview.json', res)
    # figures: the shipped beauty CT when this window has one, else a fresh render here
    ctp = Path(sp).parent / 'render_beauty' / '00.tif'
    ctp = ctp if ctp.exists() else render_beauty(sh, n, c)
    ct = stretch(gray(tifffile.imread(ctp)), mask)
    ct[~mask] = 0
    pad = 80
    Hh, W = mask.shape
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(Hh, y1 + pad)
    cs = (slice(Y0, Y1), slice(X0, X1))
    panels = {}
    for mt, tt in ((final, t_ref), (tag, t_new)):
        for style in ('orange', 'bw'):
            if style == 'orange':
                im = Image.fromarray(overlay(ct[cs], np.clip(maps[mt][cs] * 255, 0, 255), mask[cs], tt))
            else:
                pr = np.clip((maps[mt][cs] - (tt - 0.25)) / 0.5, 0, 1) * mask[cs]
                im = Image.fromarray(np.clip(pr * 255, 0, 255).astype(np.uint8)).convert('RGB')
            dr = ImageDraw.Draw(im)
            dr.rectangle([x0 - X0, y0 - Y0, x1 - X0, y1 - Y0], outline=(80, 255, 120) if style == 'orange' else (170, 170, 170), width=4)
            for bx in boxes:
                dr.rectangle([bx[0] + x0 - X0, bx[1] + y0 - Y0, bx[2] + x0 - X0, bx[3] + y0 - Y0],
                             outline=(80, 140, 255) if style == 'orange' else (120, 120, 120), width=2)
            pth = d / f'cand{n}_preview_{mt}_{style}.png'
            im.save(pth)
            panels[(mt, style)] = im
    gap = 24
    wpan, hpan = panels[(final, 'orange')].size
    sheet = Image.new('RGB', (2 * wpan + gap, 2 * hpan + gap), (255, 255, 255))
    for i, mt in enumerate((final, tag)):
        for j, style in enumerate(('orange', 'bw')):
            sheet.paste(panels[(mt, style)], (i * (wpan + gap), j * (hpan + gap)))
    sc = min(1.0, 2400 / sheet.width)
    if sc < 1:
        sheet = sheet.resize((round(sheet.width * sc), round(sheet.height * sc)), Image.LANCZOS)
    sheet.save(d / f'cand{n}_preview_side_by_side.png')

    def img64(im, w=1400):
        im = im.copy()
        if im.width > w:
            im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, 'JPEG', quality=86)
        return f'<img src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}" style="max-width:100%;height:auto">'
    ss = res['shipped_side'] or {}
    sn = met['side_new'] or {}
    dist = res['distance'] or {}
    rows = [('model', f'{html.escape(tag)} ({html.escape(rel)})'), ('hold-out certificate', res['certificate_ok']),
            ('nearest training label to the window (vox, any / ink)', f"{dist.get('nearest_any_vox')} / {dist.get('nearest_ink_vox')}" if dist else 'not measured'),
            ('ink share in the window, shipped ' + html.escape(final), met['ink_share_shipped']),
            ('ink share in the window, ' + html.escape(tag), met['ink_share_new']),
            ('agreement: IoU of the ink masks / Pearson r', f"{met['iou']} / {met['pearson_r']}"),
            ('side test, ' + html.escape(tag) + ' (forward / reversed)', f"{sn.get('forward')} / {sn.get('reversed')}"),
            ('side test, shipped ' + html.escape(final) + ' (forward / reversed)', f"{(ss.get(final) or {}).get('forward')} / {(ss.get(final) or {}).get('reversed')}"),
            ('shipped letter boxes kept (new ink share >= half the shipped)', f"{met['letters_kept']} of {met['letters_in_window']}")]
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Candidate {n} preview</title><style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding:0 16px 40px;"
            f"background:#fff;color:#1f2328}}td,th{{border-bottom:1px solid #d1d9e0;padding:4px 8px;text-align:left}}table{{border-collapse:collapse}}"
            f"@media (prefers-color-scheme:dark){{body{{background:#0d1117;color:#e6edf3}}td,th{{border-color:#30363d}}}}</style></head><body>"
            f"<h1>{html.escape(sh.scroll)} candidate {n}: {html.escape(tag)} on the shipped window</h1>"
            f"<p>The close-up {html.escape(c['cid'])} is only read. Left column: the shipped final map ({html.escape(final)}); right: "
            f"{html.escape(tag)}. Top: the graded warm overlay; bottom: black and white. Green: the shipped claim window; blue: the "
            f"shipped letter boxes. Both maps are calibrated to G12k's p &ge; 0.5 papyrus share.</p>"
            f"<table>{''.join(f'<tr><th>{k}</th><td>{v}</td></tr>' for k, v in rows)}</table>"
            f"{img64(sheet)}<p style='color:#59636e;font-size:13px'>{html.escape(str(d))}</p></body></html>")
    (d / 'preview.html').write_text(page, encoding='utf-8')
    sh.log(f"cand{n}: preview {tag}: ink share {met['ink_share_new']} (shipped {met['ink_share_shipped']}), IoU {met['iou']}, "
           f"r {met['pearson_r']}, letters kept {met['letters_kept']} of {met['letters_in_window']}, side {sn}; {d / 'preview.html'}")
    return res


def stage_explainer(sh, n):
    """The candidate rectangle (+ margin) mapped with its hold-out model into the line's ft_maps (ftloo-<run>-candN
    and ftall-<run>, which the explainer opens the run on)."""
    import readerv2_annotate as A
    import ink_evidence as E
    import torch
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    q = cand(sh, n)
    d = run_dir_of(sh, n)
    mp = d / sh.scroll / 'fold_all' / 'model.pth'
    if not mp.exists():
        sh.log(f'cand{n}: no hold-out model; explainer map skipped')
        return None
    served = {r['name']: r for r in A.ws_regions(sh.ws)}
    reg = served[q['region']]
    dev = A.gpu()
    model, _, _ = A.F.load_model(mp, dev)
    model.eval()
    sha = E.sha256(mp)
    x0, y0, x1, y1 = q['crop_rects'][0]
    for r in q['crop_rects'][1:]:
        x0, y0, x1, y1 = min(x0, r[0]), min(y0, r[1]), max(x1, r[2]), max(y1, r[3])
    m = sh.margin_px
    rect = [max(0, x0 - m), max(0, y0 - m), min(reg['width'], x1 + m), min(reg['height'], y1 + m)]
    valid = np.asarray(Image.open(reg['path'] / 'valid.png')) > 0
    vol = A.open_volume(reg)
    bad = A.replay_bad(sh.ws / 'labels', reg['name'], valid.shape)
    input_valid = valid
    if bad.any():
        vol = A.BadZeroed(vol, *A.bad_source_pixels(reg['fragments'], bad))
        valid = valid & ~bad
    prob = np.zeros((reg['height'], reg['width']), np.float32)
    with torch.no_grad():
        prob[rect[1]:rect[3], rect[0]:rect[2]] = A.predict_crop(model, vol, reg['fragments'], rect, dev)
    stamp = E.volume_stamp(str(ROOT / reg['zarr']))
    for tagname in (f'ftloo-{d.name}-cand{n}', f'ftall-{d.name}'):
        path = reg['path'] / 'ft_maps' / f"{reg['name']}_k+00_{tagname}_{A.MAP_TAG}.tif"
        A.write_map(path, prob, valid)
        E.write_map_evidence(path, reg, [rect], input_valid, bad, mp, sha, stamp)
    import inkinf
    inkinf.load_run(sh.ws, d.name, sh.scroll)
    sh.log(f'cand{n}: explainer map on {reg["name"]} rect {rect}; inkinf.load_run OK')
    del model
    torch.cuda.empty_cache()
    return rect


# ------------------------------------------------------------------------------------------------- page / package
def stage_page(sh):
    def pair(x):
        return f"{100 * x['forward']:.1f} / {100 * x['reversed']:.1f}" if x and x.get('forward') is not None else ''
    cs = read(sh.exp / 'candidates.json')['candidates']
    rows, parts, prows = [], [], []
    for q in cs:
        n = q['n']
        d = sh.exp / f'cand{n}'
        own = (d / 'candidate.json').exists()             # this experiment's own beauty pass (else a read-out experiment)
        rec, rec_p = claim_record(sh, n)
        side_p = d / 'side_test.json' if (d / 'side_test.json').exists() else (Path(rec_p).parent / 'side_test.json' if rec_p else None)
        side = read(side_p)['shares'] if side_p is not None and side_p.exists() else {}   # a read-out shows the shipped window's
        cert = run_dir_of(sh, n) / 'holdout_certificate.json'
        cok = read(cert)['ok'] if cert.exists() else None
        dist = read(d / 'distance.json') if (d / 'distance.json').exists() else None
        pv = read(d / 'preview' / 'preview.json') if (d / 'preview' / 'preview.json').exists() else None
        if pv:
            pm, sn = pv['metrics'], pv['metrics'].get('side_new') or {}
            prows.append(f"<tr><td><a href='#c{n}'>{n}</a></td><td>{html.escape(pv['model']['tag'])}</td><td>{html.escape(pv['shipped_final'])}</td>"
                         f"<td>{(pv.get('distance') or {}).get('nearest_any_vox')}</td><td>{pm['ink_share_shipped']} / {pm['ink_share_new']}</td>"
                         f"<td>{pm['iou']} / {pm['pearson_r']}</td><td>{sn.get('forward')} / {sn.get('reversed')}</td>"
                         f"<td>{pm['letters_kept']} of {pm['letters_in_window']}</td></tr>")
        if rec:
            model_txt = rec['final_model'] if own else f'ft-{run_dir_of(sh, n).name} (read-out)'
            fs = side.get(rec['final_model'], {}) if own else ((pv or {}).get('metrics', {}).get('side_new') or {})
            gs = side.get('G12k', {})
            rows.append(f"<tr><td><a href='#c{n}'>{n}</a></td><td>{html.escape(q['region'])}</td><td>{rec['rect_mm'][0]} x {rec['rect_mm'][1]}</td>"
                        f"<td>{rec['claim_size_mm'][0]} x {rec['claim_size_mm'][1]}</td><td>{rec['claim_area_image_cm2']} / {rec['claim_area_surface3d_cm2']}</td>"
                        f"<td>{rec['claim_letters']}</td><td>{html.escape(model_txt)}</td>"
                        f"<td>{'' if cok is None else ('certified' if cok else 'FAILED')}</td>"
                        f"<td>{pair(gs)}</td><td>{pair(fs)}</td>"
                        + (f"<td>{dist['nearest_ink_vox']} / {dist['nearest_any_vox']}</td><td>{100 * dist['window_within']['12']['ink']:.1f} / "
                           f"{100 * dist['window_within']['12']['any']:.1f}</td></tr>" if dist else "<td></td><td></td></tr>"))
            figs = read(d / 'figures.json') if (d / 'figures.json').exists() else {}
            parts.append(f"<h2 id='c{n}'>Candidate {n}{' (the final)' if n == sh.final_n else ''}</h2>"
                         f"<p class='m'>{html.escape(q['id'])} on {html.escape(q['region'])}, crop rect {q['crop_rects'][0]}; close-up "
                         f"{html.escape(str(q.get('closeup')))}; claim window {rec['claim_window_canvas']} on the close-up canvas.</p>")
            for k in (f"{rec['final_model']}_orange", f"{rec['final_model']}_bw", 'G12k_orange', 'whole'):
                if k in figs and Path(figs[k]).exists():
                    parts.append(f"<p class='m'>{html.escape(k)}</p>" + b64(figs[k]))
            sbs = d / 'preview' / f'cand{n}_preview_side_by_side.png'
            if pv and sbs.exists():
                parts.append(f"<p class='m'>read-out of {html.escape(pv['model']['tag'])} on the shipped window (left: the shipped "
                             f"{html.escape(pv['shipped_final'])}; right: {html.escape(pv['model']['tag'])}; top warm overlay, bottom black and "
                             f"white; blue: the shipped letter boxes)</p>" + b64(sbs))
    vox = sh.C.get('loo', {}).get('proximity_vox', DEFAULT_PROXIMITY_VOX)
    hold3d = f', and every label of any line within {vox:g} vox of its close-up surface in 3-D' if vox else ''
    ptable = ("<h2>Read-outs on the shipped windows (preview: the close-ups untouched)</h2><table><tr><th>cand</th><th>model read out</th>"
              "<th>shipped map</th><th>nearest training label, vox</th><th>window ink share shipped / read-out</th><th>IoU / Pearson r</th>"
              "<th>read-out side test fwd / rev</th><th>shipped letters kept</th></tr>" + ''.join(prows) + "</table>") if prows else ''
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(sh.scroll)} First Letters</title><style>
:root{{--bg:#fff;--fg:#1f2328;--mut:#59636e;--line:#d1d9e0}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0d1117;--fg:#e6edf3;--mut:#9198a1;--line:#30363d}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 Georgia,serif;margin:0 16px 48px}} h1{{font-size:22px}} h2{{font-size:18px;margin-top:30px}}
table{{border-collapse:collapse;font:12.5px/1.35 Consolas,monospace}} td,th{{border:1px solid var(--line);padding:3px 7px;text-align:left}}
img{{max-width:100%;height:auto;display:block;margin:6px 0 14px}} .m{{color:var(--mut);font-size:13px}}
</style></head><body><h1>{html.escape(sh.scroll)} First Letters candidates</h1>
<p class='m'>{time.strftime('%Y-%m-%d %H:%M')} local, scripts/first_letters/fl_ship.py with {html.escape(str(sh.cfg_path))}. Each candidate
is read by its own hold-out fine-tune (its rectangle + {sh.plane_px} px held out on its line{hold3d}, certified on the arrays). Overlays are graded,
centred on each map's area-matched threshold; side test = the claim window's share at or above the threshold, layers in reading order / reversed.</p>
<table><tr><th>cand</th><th>line</th><th>rectangle mm</th><th>window mm</th><th>cm^2 image / 3-D</th><th>marks</th><th>model</th><th>hold-out</th>
<th>G12k fwd / rev %</th><th>own fwd / rev %</th><th>nearest label vox (ink / any)</th><th>window within 12 vox % (ink / any)</th></tr>{''.join(rows)}</table>{ptable}{''.join(parts)}</body></html>"""
    (sh.exp / 'REPORT.html').write_text(doc, encoding='utf-8')
    sh.log(f'page: {sh.exp / "REPORT.html"}')


def label_distance_gate(dist, gate, accept=None, has_model=True):
    """(ok, record) of the package's 3-D label-distance gate. dist = the candidate's distance.json (or None when it
    could not be measured), gate = the minimum distance in vox, accept = package.accept_label_distance (a reason
    that claim.json discloses), has_model = the candidate is read by a fine-tune trained on this scroll's labels."""
    rec = dict(gate_vox=float(gate))
    if not has_model:
        return True, dict(rec, status='no scroll-specific fine-tune: no training label of this scroll to keep away')
    if dist is None:
        rec.update(status='not measured', nearest_any_vox=None)
    else:
        near = dist.get('nearest_any_vox')
        rec.update(nearest_any_vox=near, nearest_ink_vox=dist.get('nearest_ink_vox'), run=dist.get('run'),
                   window_within_12_any=(dist.get('window_within') or {}).get('12', {}).get('any'))
        if near is None:
            return True, dict(rec, status=f"clear: no training label within {dist.get('searched_within_vox')} vox")
        if near >= gate:
            return True, dict(rec, status='clear')
        rec['status'] = 'too close'
    if accept:
        return True, dict(rec, accepted=str(accept))
    what = ('could not be measured' if rec['status'] == 'not measured'
            else f"is {rec['nearest_any_vox']} vox (ink {rec.get('nearest_ink_vox')}) from the window in 3-D")
    return False, dict(rec, message=f"the nearest training label of the hold-out run {what}; the gate is {gate:g} vox. Retrain "
                                     f"with loo.proximity_vox, or set package.accept_label_distance to the reason (claim.json "
                                     f"discloses it)")


def stage_package(sh, n=None):
    """The sendable package of candidate n (default: the config's final) through fl_package, legend annotations;
    gated on the 3-D distance between the claim window and the hold-out run's training labels (label_distance_gate)."""
    n = n or sh.final_n
    q = cand(sh, n)
    rec = read(sh.cdir(n) / 'candidate.json')
    c = closeup(sh, q['closeup'])
    P = sh.C.get('package', {})
    dp = sh.cdir(n) / 'distance.json'
    dist = read(dp) if dp.exists() else None
    if loo_model(sh, n) is not None and (dist is None or dist.get('run') != run_dir_of(sh, n).name
                                         or dist.get('window') != rec['claim_window_canvas']):
        dist = stage_distance(sh, n)                      # measured for THIS run and THIS window
    pvox = sh.C.get('loo', {}).get('proximity_vox', DEFAULT_PROXIMITY_VOX)
    ok, gate = label_distance_gate(dist, float(P.get('min_label_distance_vox', MIN_LABEL_DISTANCE_VOX)),
                                   P.get('accept_label_distance'), loo_model(sh, n) is not None)
    if not ok:
        raise SystemExit(f"package: cand{n}: {gate['message']}")
    sh.log(f"package: cand{n}: label distance {gate['status']} (nearest {gate.get('nearest_any_vox')} vox, gate {gate['gate_vox']:g})"
           + (f"; ACCEPTED: {gate['accepted']}" if gate.get('accepted') else ''))
    S = read(c['subcfg'])
    stamp = time.strftime('%Y%m%d')
    reg = read(sh.ws / 'regions' / q['region'] / 'region.json')
    blocks = reg.get('layers_report')
    run = run_dir_of(sh, n)
    S['claim']['variants'] = [dict(name='user', height_mm=rec['claim_size_mm'][1], window_xyxy_canvas=rec['claim_window_canvas'])]
    S['claim']['square'] = False
    S['render'] = dict(S['render'], ct_composite=[sh.composite[1], sh.composite[2]])
    S['overlap'] = dict(labels_dir=run.relative_to(ROOT).as_posix(), workspace=sh.ws.relative_to(ROOT).as_posix(),
                        **({'sheet_blocks_report': Path(blocks).resolve().relative_to(ROOT).as_posix()} if blocks else {}))
    seg = f"{sh.scroll.lower()}_{S['volume']['volume_id']}_cand{n}_claim"
    S['package'] = dict(dir=P.get('dir', f'first_letters_submissions/{sh.scroll.lower()}_{stamp}'), segment=seg,
                        pad_px=int(P.get('pad_px', 384)), primary_window='user', window_names={'user': 'A'},
                        display_threshold=rec['overlay_threshold'], annotation_style=P.get('annotation_style', 'legend'),
                        label_distance=gate,
                        model_description=P.get('model_description', f'G12k fine-tuned on the {sh.scroll} annotations with the '
                                                                     f'candidate rectangle (+{sh.plane_px} px) held out of training'
                                                + (f', and every annotation of any line within {pvox:g} vox (3-D) of the claimed '
                                                   f'surface' if pvox else '')),
                        archive=dict(name=P.get('archive', f'{sh.scroll}_FirstLetters_{stamp}'),
                                     pdf=P.get('pdf_name', f'{sh.scroll}_FirstLetters_submission.pdf'),
                                     **({'pdf_source': P['pdf_source']} if P.get('pdf_source') else {})))
    cfgp = sh.exp / f'package_cand{n}_config.json'
    write(cfgp, S)
    env = dict(os.environ, FL_SUBMISSION_CONFIG=cfgp.relative_to(ROOT).as_posix())
    for script, stages in (('fl_submission.py', ['claim', 'overlap']), ('fl_package.py', ['crop', 'render', 'ink', 'image', 'claim', 'pack'])):
        rc = subprocess.run([str(PY), '-u', str(ROOT / 'scripts' / 'first_letters' / script), *stages], cwd=str(ROOT), env=env).returncode
        if rc:
            raise SystemExit(f'package: {script} {" ".join(stages)} exit {rc}')
    sh.log(f'package: cand{n} -> {S["package"]["dir"]}')


# ------------------------------------------------------------------------------------------------- selftest
def selftest():
    import tempfile
    fails = []

    def check(c, m):
        if not c:
            fails.append(m)

    info = dict(fragments=[dict(crop=[0, 0, 100, 50]), dict(crop=[100, 0, 300, 50], closeup='cu20261009T000001Z'),
                           dict(crop=[200, 0, 400, 50], closeup='cu20261010T000001Z')])
    check(match_closeup(info, [120, 10, 180, 40]) == 'cu20261009T000001Z', 'one close-up under the rectangle')
    check(match_closeup(info, [220, 10, 280, 40]) == 'cu20261010T000001Z', 'the newest of two')
    check(match_closeup(info, [10, 10, 50, 40]) is None, 'no close-up')
    rng = np.random.default_rng(1)
    g = rng.random((60, 80)).astype(np.float32)
    ft = np.clip(g + 0.13, 0, 1)
    mask = np.ones((60, 80), bool)
    cal = calibrate(dict(G12k=g, ft=ft), mask)
    check(cal['G12k']['threshold'] == 0.5 and abs(cal['ft']['share_at_threshold'] - cal['G12k']['share_at_threshold']) < 0.01,
          f'calibration matches the areas {cal}')
    ov = overlay(np.full((2, 2), 100, np.uint8), np.array([[0, 255], [128, 64]], np.uint8), np.ones((2, 2), bool), 0.5)
    check(tuple(ov[0, 0]) == (100, 100, 100) and ov[0, 1, 0] > 200 and ov[0, 1, 2] < 100, f'overlay ramp {ov.tolist()}')
    # the claim window: letters at known places, an always-satisfied 3-D area, then a 3-D limit that forces shortening
    ink = np.zeros((400, 300), bool)
    boxes = [[20 + 30 * i, 220, 40 + 30 * i, 250] for i in range(8)] + [[20, 20, 40, 50], [20, 360, 40, 390]]
    r = best_window([0, 0, 300, 400], ink, boxes, 280, 280 * 300, lambda w: 1.0, step=10, min_h=50)
    # a 300 px window holds the row of 8 and ONE of the two stray letters (they are 370 px apart): 9
    check(r is not None and r[0] == 9 and r[2][3] - r[2][1] == 300 and r[2][1] <= 220 and r[2][3] >= 250, f'window {r}')
    r2 = best_window([0, 0, 300, 400], ink, boxes, 280, 280 * 300, lambda w: 5.0 if (w[3] - w[1]) > 100 else 1.0, step=10, min_h=50)
    check(r2 is not None and r2[2][3] - r2[2][1] <= 100, f'3-D limit shortens the window {r2}')
    # the rect hold-out on synthetic labels, then the certificate on a run laid out like stage_loo's
    import holdout_cert as HC
    pos = rng.random((50, 120)) < 0.1
    neg = (rng.random((50, 120)) < 0.2) & ~pos
    L = dict(pos=pos, neg=neg)
    idx, ink_n, bg_n = holdout_plan(L, [[40, 10, 70, 30]], 5)
    L2 = apply_plan(L, idx)
    check(int(L2['pos'][5:35, 35:75].sum()) == 0 and int(L2['neg'][5:35, 35:75].sum()) == 0, 'the rect is empty after the hold-out')
    check(int(L['pos'].sum()) - int(L2['pos'].sum()) == ink_n and int(L['neg'].sum()) - int(L2['neg'].sum()) == bg_n, 'held counts')
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        np.savez(d / 'labels_LINE.npz', **L2)
        (d / 'holdout').mkdir()
        np.savez(d / 'holdout' / 'labels_cand2.npz', idx_LINE=idx)
        write(d / 'holdout' / 'plan.json', dict(rule=dict(rule='rect', plane_px=5), candidates=[dict(n=2, region='LINE', crop_rects=[[40, 10, 70, 30]])]))
        write(d / 'labels.json', dict(regions=dict(LINE=dict(ink_px=int(pos.sum()), background_px=int(neg.sum()))),
                                      leave_one_out=dict(candidate=2, region='LINE', held=dict(LINE=dict(ink=ink_n, background=bg_n)),
                                                         plan=str(d / 'holdout' / 'plan.json'))))
        cert = HC.certify(d)
        check(cert['ok'], f'the fl_ship hold-out layout certifies {cert["checks"]}')
    # the 3-D proximity hold-out: labels within vox of the surface are held, the nearest remaining is reported
    surf = np.array([[0, 0, 0], [0, 0, 10]], np.float32)
    lp = np.array([[0, 0, 3], [0, 0, 30], [0, 0, 100], [0, 5, 5]], np.float32)
    ys_, xs_ = np.array([0, 1, 2, 3]), np.array([10, 11, 12, 13])
    pidx, rest = proximity_indices(surf, lp, ys_, xs_, 100, 8.0)
    check(sorted(pidx.tolist()) == [10, 313] and abs(rest - 20.0) < 1e-6, f'proximity {pidx} {rest}')
    fw, rv = side_shares(np.array([[0.9, 0.1], [0.8, 0.2]]), np.array([[0.1, 0.1], [0.9, 0.0]]), np.ones((2, 2), bool), 0.5)
    check(fw == 0.5 and rv == 0.25, f'side shares {fw} {rv}')
    X = np.zeros((3, 3, 3))
    X[..., 0], X[..., 1] = np.meshgrid(np.arange(3.0), np.arange(3.0))
    check(abs(surface_area_cm2(X, 10.0) - 4 * (10.0 * 1e-4) ** 2) < 1e-15, 'surface area of a flat 2 x 2 grid')
    # preview_metrics: identical maps keep everything; an empty new map keeps nothing; the side test reads new_rev
    rng = np.random.default_rng(3)
    ref = rng.random((60, 80)).astype(np.float32)
    mk = np.ones((60, 80), bool)
    bxs = [[5, 5, 25, 25], [40, 10, 70, 50]]
    pm = preview_metrics(ref, ref.copy(), ref * 0.5, mk, 0.6, 0.6, bxs)
    check(pm['iou'] == 1.0 and pm['pearson_r'] == 1.0 and pm['letters_kept'] == 2 and pm['letters_in_window'] == 2
          and pm['side_new']['ratio'] is not None and pm['side_new']['reversed'] < pm['side_new']['forward'], f'preview identical {pm}')
    pz = preview_metrics(ref, np.zeros_like(ref), None, mk, 0.6, 0.6, bxs)
    check(pz['letters_kept'] == 0 and pz['ink_share_new'] == 0.0 and pz['side_new'] is None and pz['pearson_r'] is None,
          f'preview empty {pz}')
    # the package's label-distance gate
    dd = dict(nearest_any_vox=0.27, nearest_ink_vox=3.06, run='r55', searched_within_vox=64.0, window_within={'12': dict(any=0.042)})
    ok1, g1 = label_distance_gate(dd, 12.0)
    ok2, g2 = label_distance_gate(dd, 12.0, accept='disclosed: adjacent crushed wrap')
    ok3, g3 = label_distance_gate(dict(dd, nearest_any_vox=50.6), 12.0)
    ok4, g4 = label_distance_gate(dict(dd, nearest_any_vox=None), 12.0)
    ok5, g5 = label_distance_gate(None, 12.0)
    ok6, g6 = label_distance_gate(None, 12.0, has_model=False)
    check(not ok1 and 'Retrain' in g1['message'] and g1['status'] == 'too close', f'gate refuses 0.27 vox {g1}')
    check(ok2 and g2['accepted'].startswith('disclosed'), f'gate accepts with a reason {g2}')
    check(ok3 and g3['status'] == 'clear' and ok4 and g4['status'].startswith('clear'), f'gate clear {g3} {g4}')
    check(not ok5 and g5['status'] == 'not measured' and ok6, f'gate unmeasured {g5} {g6}')
    # kept_window counts like best_window
    km = np.zeros((100, 120), bool)
    km[10:30, 10:50] = True
    kl, ks, kw_ = kept_window([0, 0, 60, 40], km, [[12, 12, 20, 20], [55, 5, 70, 20], [30, 25, 40, 35]])
    check(kl == 2 and abs(ks - 800 / 2400) < 1e-9 and kw_ == [0, 0, 60, 40], f'kept_window {kl} {ks} {kw_}')
    print(f'fl_ship selftest: {len(fails)} failure(s)' + ''.join(f'\n  FAIL {m}' for m in fails))
    return 0 if not fails else 1


STAGES = ('candidates', 'loo', 'beauty', 'side', 'distance', 'preview', 'explainer', 'page', 'package')


def main():
    a = sys.argv[1:]
    if a == ['--selftest']:
        return selftest()
    if len(a) < 2:
        raise SystemExit(__doc__)
    sh = Ship(a[0])
    stages, want = [], []
    i = 1
    while i < len(a):
        if a[i] == '--cand':
            want.append(int(a[i + 1]))
            i += 2
            continue
        stages.append(a[i])
        i += 1
    if stages == ['all']:
        stages = list(STAGES)
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f'unknown stage {s}; stages: {", ".join(STAGES)}')
    cs = stage_candidates(sh) if 'candidates' in stages or not (sh.exp / 'candidates.json').exists() else read(sh.exp / 'candidates.json')['candidates']
    ns = want or [q['n'] for q in cs]
    for s in stages:
        if s in ('candidates', 'page', 'package'):
            continue
        for n in ns:
            dict(loo=stage_loo, beauty=stage_beauty, side=stage_side, distance=stage_distance, preview=stage_preview,
                 explainer=stage_explainer)[s](sh, n)
    if 'page' in stages:
        stage_page(sh)
    if 'package' in stages:
        stage_package(sh, want[0] if want else None)
    return 0


if __name__ == '__main__':
    sys.exit(main())
