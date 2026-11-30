"""Hecate re-investigation (2026-10-12).  Analysis only: no deliverable is made here.

The user: the Hecate developer (who left the scroll team) is barred from competing because a fine-tuned Hecate "can
see ink everywhere"; our Hecate maps never looked like that (reader-v2 / G12k did better, Hecate gave speckle).  With
the annotations we now have on PHerc0211 (fix2 sheet) and PHerc0343 (upright dragon sheet + c lines): why?

Stages (EXP = D:/vesuvius/experiments/2026-10-12_hecate_reinvestigation; CACHE = $HRI_CACHE or EXP/cache):
  plan      label windows on the SOURCE grid of each region's layers zarr (the annotator's predict_crop convention):
            PHerc0211 = run r60's labels (finetune/r60): TRAIN = r60's training labels (every label minus r60's
            certified hold-out), TEST = the labels inside the rectangles of the 5 held-out candidate sheets;
            PHerc0343 = the user's saved ink / not-ink masks plus the annotator's 20-48 px ring, all TEST
  extract   CT crops (21 layers, uint8) + labels per window -> CACHE (TRAIN windows: candidate close-ups blanked)
  refstats  intensity statistics of the team's PHerc0139 renders (Hecate's home domain) and of our windows
  zeroshot  G12k / reader-v2 / r60 (koine, best quality) and Hecate 9.6 um variants on every TEST window
  suite     Hecate variants on reader-v2's held-out suite (team renders, human labels; inkch_eval's yardstick)
  train     Hecate fine-tuned on the PHerc0211 TRAIN windows (recipe by name, RECIPES)
  evalft    fine-tuned Hecate checkpoints on the TEST windows
  report    REPORT.html
  selftest

    python/.venv/Scripts/python.exe scripts/ink/hecate_reinvest.py <stage> [args]
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/ink'))
EXP = Path(os.environ.get('HRI_EXP', 'D:/vesuvius/experiments/2026-10-12_hecate_reinvestigation'))
CACHE = Path(os.environ.get('HRI_CACHE', str(EXP / 'cache')))
WS = ROOT / 'output/ink_vcrender_20260929/annotate_vcrender'
R60 = WS / 'finetune/r60'
HEC_DIR = ROOT / 'output/ink9um_models/hecate'
HEC_CKPT = HEC_DIR / 'hecate_9.6um.pth'
CH = ROOT / 'output/ink_challenger_20261002'
KOINE = {'g12k': CH / 'train/G12k/model.pth',
         'rv2': ROOT / 'output/ink9um_models/reader_v2/reader-v2-step040000.pth',
         'r60': R60 / 'PHerc0211/fold_all/model.pth'}
HEC_FT = {'hecA': CH / 'train/A_pilot20/model.pth',          # the 10-02 challengers: Hecate fine-tuned on reader-v2's
          'hecC': CH / 'train/C_full_human/model.pth'}       # teacher maps of 5 other objects (+ 0139 human for C)
UM = {'PHerc0211': 9.362, 'PHerc0343': 8.64}
RING_PX = (20.0, 48.0)          # readerv2_annotate.RING_PX: background ring around painted ink
M_TRAIN, M_TEST, BLANK_PX = 80, 160, 128
NBIN = 1024                     # score histogram bins on [0, 1] for AP / AUC / bootstrap
BLOCK = 512                     # bootstrap block (px), inkch_signif's
REPS = 2000


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    try:
        (EXP / 'logs').mkdir(parents=True, exist_ok=True)
        with open(EXP / 'logs' / f'{STAGE}.log', 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError:
        pass


STAGE = 'misc'


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.part')

    def dflt(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o).__name__)
    tmp.write_text(json.dumps(obj, indent=1, default=dflt), encoding='utf-8')
    tmp.replace(p)


# ---------------------------------------------------------------------------------------------------------- plan
def regions(scroll):
    if scroll == 'PHerc0211':
        return [f'PHerc0211c21fix2_line{k:02d}' for k in range(1, 12)]
    return [f'PHerc0343upright_line{k:02d}' for k in (1, 2, 3, 4, 5, 7, 10)] + ['PHerc0343c_line02', 'PHerc0343c_line04']


def region(name):
    return read_json(WS / 'regions' / name / 'region.json')


def frag_windows(reg, mask, margin, zshape):
    """Per fragment holding mask px: (index, fragment, [r0, r1, c0, c1] source window, page ys, page xs).  A fragment
    is a translation of a page crop rect onto a source rect of the region's zarr (readerv2_annotate.pixel_maps)."""
    out = []
    for i, f in enumerate(reg['fragments']):
        c0, r0, c1, r1 = f['crop']
        sub = mask[r0:r1, c0:c1]
        if not sub.any():
            continue
        ys, xs = np.nonzero(sub)
        s0, t0 = f['source'][:2]
        w = [max(0, t0 + int(ys.min()) - margin), min(zshape[1], t0 + int(ys.max()) + 1 + margin),
             max(0, s0 + int(xs.min()) - margin), min(zshape[2], s0 + int(xs.max()) + 1 + margin)]
        out.append((i, f, w, ys + r0, xs + c0))
    return out


def place_labels(f, w, py, px, pos):
    """Window label array (-1 none, 0 background, 1 ink) from a fragment's labelled page px."""
    c0, r0 = f['crop'][:2]
    s0, t0 = f['source'][:2]
    lab = np.full((w[1] - w[0], w[3] - w[2]), -1, np.int8)
    sy, sx = t0 + (py - r0) - w[0], s0 + (px - c0) - w[2]
    lab[sy, sx] = pos[py, px].astype(np.int8)
    return lab


def frag_area(f, w):
    """The fragment's source rect inside the window: [y0, y1, x0, x1] (window coords)."""
    s0, t0, s1, t1 = f['source']
    return [max(0, t0 - w[0]), max(0, min(w[1], t1) - w[0]), max(0, s0 - w[2]), max(0, min(w[3], s1) - w[2])]


def ring_labels(ink, notink, valid):
    """readerv2_annotate.label_region's positives / background: ink; ring 20-48 px around ink on unlabelled valid px
    plus painted not-ink."""
    from scipy import ndimage
    pos = ink & valid
    neg = notink & valid & ~ink
    if pos.any():
        ys, xs = np.nonzero(pos)
        m = int(RING_PX[1]) + 4
        y0, y1 = max(0, ys.min() - m), min(ink.shape[0], ys.max() + m + 1)
        x0, x1 = max(0, xs.min() - m), min(ink.shape[1], xs.max() + m + 1)
        d = ndimage.distance_transform_edt(~pos[y0:y1, x0:x1])
        ring = (d >= RING_PX[0]) & (d <= RING_PX[1]) & ~ink[y0:y1, x0:x1] & ~notink[y0:y1, x0:x1] & valid[y0:y1, x0:x1]
        neg[y0:y1, x0:x1] |= ring
    return pos, neg


def stage_plan():
    import zarr
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    wins = []
    # ---- PHerc0211: r60's labels, hold-out and candidate rectangles
    hp = read_json(R60 / 'holdout' / 'plan.json')
    rects = hp['rectangles']
    cand_of = {c['closeup']: c['n'] for c in hp['candidates']}
    blank = []                                            # candidate fragments' source rects (+BLANK_PX), all lines
    for name in regions('PHerc0211'):
        reg = region(name)
        # r60/labels_<R>.npz = the labels r60 TRAINED on (hold-out already removed); r60/labels_replayed = every
        # replayed label before the hold-out (the candidates' labels live only there)
        Lt = np.load(R60 / f'labels_{name}.npz')
        Lf = np.load(R60 / 'labels_replayed' / f'labels_{name}.npz')
        H, W = Lt['pos'].shape
        bad = Lf['bad'] if 'bad' in Lf.files else np.zeros((H, W), bool)
        pos_t, train = Lt['pos'] & ~bad, (Lt['pos'] | Lt['neg']) & ~bad
        pos_f, full = Lf['pos'] & ~bad, (Lf['pos'] | Lf['neg']) & ~bad
        excl = np.zeros(H * W, bool)
        excl[np.load(R60 / 'holdout' / f'excluded_{name}.npz')['idx']] = True
        excl = excl.reshape(H, W)
        inrect = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in rects.get(name, []):
            inrect[y0:y1, x0:x1] = True
        test = full & inrect
        for what, n in (('training label outside the replayed labels', train & ~full),
                        ('training label on a held-out px', train & excl),
                        ('training label inside a candidate rectangle', train & inrect),
                        ('test label not held out', test & ~excl)):
            if n.any():
                raise SystemExit(f'{name}: {int(n.sum())} px: {what}')
        unused = full & ~train & ~excl
        if unused.any():
            log(f'{name}: note: {int(unused.sum()):,} replayed labelled px neither trained on nor held out by r60')
        if (pos_t != (pos_f & train)).any():
            log(f'{name}: note: {int((pos_t != (pos_f & train)).sum()):,} px where training ink differs from replayed ink')
        pos = np.where(test, pos_f, pos_t)
        painted = Lf['stroke'] >= 0                     # replayed stroke ids: the ring (unpainted background) is -1
        z = zarr.open(str(reg['zarr']), mode='r')
        for i, f in enumerate(reg['fragments']):
            c0, r0, c1, r1 = f['crop']
            if inrect[r0:r1, c0:c1].any():
                s0, t0, s1, t1 = f['source']
                blank.append([t0 - BLANK_PX, t1 + BLANK_PX, s0 - BLANK_PX, s1 + BLANK_PX])
        for role, m, margin in (('train', train, M_TRAIN), ('test', test, M_TEST)):
            for i, f, w, py, px in frag_windows(reg, m, margin, z.shape):
                lab_w = place_labels(f, w, py, px, pos)
                cand = cand_of.get(f.get('closeup')) if role == 'test' else None
                if role == 'test' and cand is None:
                    log(f'WARNING {name} fragment {i}: test labels outside a candidate close-up')
                wins.append(dict(id=f'p0211_{role}_{name[-6:]}_f{i:03d}', scroll='PHerc0211', region=name, role=role,
                                 frag=i, piece=f.get('piece'), closeup=f.get('closeup'), cand=cand, src=w,
                                 zarr=str(reg['zarr']), um=UM['PHerc0211'], area=frag_area(f, w),
                                 ink=int((lab_w == 1).sum()), bg=int((lab_w == 0).sum())))
                np.save(CACHE / f"{wins[-1]['id']}_lab.npy", lab_w)
                if role == 'test':                      # the painted-only test: ink vs PAINTED not-ink (no ring)
                    keep = painted[py, px] | pos[py, px]
                    np.save(CACHE / f"{wins[-1]['id']}_labp.npy", place_labels(f, w, py[keep], px[keep], pos))
        log(f'{name}: train ink {int((train & pos).sum()):,} bg {int((train & ~pos).sum()):,} | '
            f'test ink {int((test & pos).sum()):,} bg {int((test & ~pos).sum()):,}')
    # ---- PHerc0343: the user's saved masks (+ ring), every label scores (zero-shot)
    for name in regions('PHerc0343'):
        reg = region(name)
        H, W = reg['height'], reg['width']

        def png(c):
            p = WS / 'labels' / f'{name}_{c}.png'
            return (np.asarray(Image.open(p)) > 0) if p.exists() else np.zeros((H, W), bool)
        valid = np.asarray(Image.open(WS / 'regions' / name / 'valid.png')) > 0
        ink_, notink_ = png('ink'), png('notink')
        pos, neg = ring_labels(ink_, notink_, valid)
        painted = (ink_ | notink_) & valid
        z = zarr.open(str(reg['zarr']), mode='r')
        for i, f, w, py, px in frag_windows(reg, pos | neg, M_TEST, z.shape):
            lab_w = place_labels(f, w, py, px, pos)
            wins.append(dict(id=f"p0343_test_{name.replace('PHerc0343', '')}_f{i:03d}", scroll='PHerc0343',
                             region=name, role='test', frag=i, piece=f.get('piece'), closeup=f.get('closeup'),
                             cand=None, src=w, zarr=str(reg['zarr']), um=UM['PHerc0343'], area=frag_area(f, w),
                             ink=int((lab_w == 1).sum()), bg=int((lab_w == 0).sum())))
            np.save(CACHE / f"{wins[-1]['id']}_lab.npy", lab_w)
            keep = painted[py, px]
            np.save(CACHE / f"{wins[-1]['id']}_labp.npy", place_labels(f, w, py[keep], px[keep], pos))
        log(f'{name}: ink {int(pos.sum()):,} bg {int(neg.sum()):,} (painted bg {int((neg & painted).sum()):,})')
    write_json(EXP / 'plan.json', dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), windows=wins, blank_0211=blank,
                                       r60=str(R60), rule='TRAIN = r60 labels minus r60 holdout/excluded idx; TEST = '
                                       'labels inside r60 holdout plan rectangles (5 candidate close-ups)'))
    for s in ('PHerc0211', 'PHerc0343'):
        for role in ('train', 'test'):
            ws_ = [w for w in wins if w['scroll'] == s and w['role'] == role]
            if ws_:
                vox = sum(21 * (w['src'][1] - w['src'][0]) * (w['src'][3] - w['src'][2]) for w in ws_)
                log(f'{s} {role}: {len(ws_)} windows, ink {sum(w["ink"] for w in ws_):,} bg '
                    f'{sum(w["bg"] for w in ws_):,}, CT {vox / 1e9:.2f} GB')


def stage_extract():
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    P = read_json(EXP / 'plan.json')
    blank = P['blank_0211']

    def one(w):
        out = CACHE / f"{w['id']}_ct.npy"
        if out.exists():
            return 0
        t = time.time()
        r0, r1, c0, c1 = w['src']
        a = np.asarray(zarr.open(w['zarr'], mode='r')[:, r0:r1, c0:c1])
        nb = 0
        if w['role'] == 'train' and w['scroll'] == 'PHerc0211':
            for b0, b1, b2, b3 in blank:                      # candidate close-ups never enter a training window
                y0, y1, x0, x1 = max(b0, r0) - r0, min(b1, r1) - r0, max(b2, c0) - c0, min(b3, c1) - c0
                if y0 < y1 and x0 < x1:
                    a[:, y0:y1, x0:x1] = 0
                    lab = np.load(CACHE / f"{w['id']}_lab.npy")
                    if (lab[y0:y1, x0:x1] >= 0).any():
                        raise SystemExit(f"{w['id']}: a training label inside a candidate close-up")
                    nb += (y1 - y0) * (x1 - x0)
        tmp = out.with_name(out.stem + '.partial.npy')
        np.save(tmp, a)
        tmp.replace(out)
        log(f"{w['id']} {a.shape} {a.nbytes / 1e6:.0f} MB in {time.time() - t:.1f} s" + (f' (blanked {nb:,} px)' if nb else ''))
        return a.nbytes
    with ThreadPoolExecutor(4) as ex:
        tot = sum(ex.map(one, P['windows']))
    log(f'extract: {tot / 1e9:.2f} GB written')


# ------------------------------------------------------------------------------------------------- data helpers
def plan():
    return read_json(EXP / 'plan.json')


def load_win(w):
    ct = np.load(CACHE / f"{w['id']}_ct.npy", mmap_mode='r')
    lab = np.load(CACHE / f"{w['id']}_lab.npy")
    return ct, lab


def area_mask(w, ct):
    y0, y1, x0, x1 = w['area']
    m = np.zeros(ct.shape[1:], bool)
    m[y0:y1, x0:x1] = True
    return m & (np.asarray(ct).max(0) > 0)


def resample_96(stack, um):
    """hecate3d_probe.resample_96 (other_models_region's): XY area average (PIL BOX), Z linear -> 9.6 um."""
    from PIL import Image
    f = um / 9.6
    nz, ny, nx = stack.shape
    oy, ox, oz = int(round(ny * f)), int(round(nx * f)), int(round(nz * f))
    xy = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(stack[k])).resize((ox, oy), Image.BOX))
                   for k in range(nz)])
    zs = (np.arange(oz) + 0.5) / f - 0.5
    z0 = np.clip(np.floor(zs).astype(int), 0, nz - 1)
    z1 = np.clip(z0 + 1, 0, nz - 1)
    wt = np.clip(zs - z0, 0, 1)
    return np.stack([np.round((1 - wt[k]) * xy[z0[k]] + wt[k] * xy[z1[k]]).astype(np.uint8) for k in range(oz)])


def resize_back(a, shape):
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32), mode='F').resize((shape[1], shape[0]),
                                                                                           Image.BILINEAR))


def standardize(v, ref_mean, ref_std, planes=None):
    """Affine map of the nonzero voxels so their mean / std equal the reference (computed over `planes`, default all);
    zero (no data) stays zero, data stays in 1..255."""
    sel = v if planes is None else v[planes]
    nz = sel[sel > 0].astype(np.float32)
    if nz.size < 100:
        return v
    m, s = float(nz.mean()), float(max(nz.std(), 1e-3))
    out = (v.astype(np.float32) - m) / s * ref_std + ref_mean
    out = np.where(v > 0, np.clip(np.round(out), 1, 255), 0).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------------------------------- metrics
def hist_of(p, lab, m=None):
    """(pos, neg) score histograms (NBIN bins on [0, 1]) of labelled px (lab 1 / 0), optionally within mask m."""
    q = np.clip((np.asarray(p, np.float32) * NBIN).astype(np.int64), 0, NBIN - 1)
    sel = lab >= 0 if m is None else (lab >= 0) & m
    y = lab[sel] == 1
    qs = q[sel]
    return (np.bincount(qs[y], minlength=NBIN).astype(np.float64),
            np.bincount(qs[~y], minlength=NBIN).astype(np.float64))


def auc_hist(P, N):
    cn = np.cumsum(N, -1) - N
    return (P * (cn + 0.5 * N)).sum(-1) / np.maximum(P.sum(-1) * N.sum(-1), 1)


def ap_hist(P, N):
    """Average precision from histograms: thresholds at bin edges, high to low (ties within a bin grouped, as
    sklearn's average_precision_score groups tied scores)."""
    tp = np.cumsum(P[..., ::-1], -1)
    fp = np.cumsum(N[..., ::-1], -1)
    prec = tp / np.maximum(tp + fp, 1e-12)
    dtp = np.diff(np.concatenate([np.zeros(tp.shape[:-1] + (1,)), tp], -1), axis=-1)
    return (dtp * prec).sum(-1) / np.maximum(P.sum(-1), 1)


def block_hists(p, lab, wid_index, shape_blocks=BLOCK):
    """(nblocks, 2, NBIN) per-block histograms of one window's labelled px."""
    q = np.clip((np.asarray(p, np.float32) * NBIN).astype(np.int64), 0, NBIN - 1)
    H, W = lab.shape
    nbx = (W + shape_blocks - 1) // shape_blocks
    ys, xs = np.nonzero(lab >= 0)
    b = (ys // shape_blocks) * nbx + xs // shape_blocks
    y = lab[ys, xs].astype(np.int64)
    nb = ((H + shape_blocks - 1) // shape_blocks) * nbx
    h = np.bincount((b * 2 + (1 - y)) * NBIN + q[ys, xs], minlength=nb * 2 * NBIN).reshape(nb, 2, NBIN)
    keep = h.sum((1, 2)) > 0
    return h[keep].astype(np.float64)


# ---------------------------------------------------------------------------------------------------- models
def koine(name, dev):
    import readerv2_annotate as RA
    model, _, _ = RA.F.load_model(KOINE[name], dev)
    model.eval()
    return model


def koine_map(model, ct, dev, reverse=False):
    import readerv2_annotate as RA
    ct = np.asarray(ct)
    return RA.predict_blocked(model, ct, 0, ct.shape[1], 0, ct.shape[2], dev, reverse)


def hecate(dev, ckpt=None):
    import inkch_eval as EV
    return EV.hecate_model(ckpt, dev)


def hecate_map(model, HM, ct, um, dev, reverse=False, dz=0, native=False, std=None, tta=False, batch=48,
               want3d=False, patch=None):
    """Hecate's 2-D map (and optionally its 3-D volume on the 9.6 um grid) of a (21, h, w) native crop.
    The contract (model card): render resampled to 9.6 um in x, y and z (resample_96), central 16 planes (shifted by
    dz planes), /255, tiles of 64 at stride 32, floored Hann blend (hecate3d_probe.predict_both == hecate.predict)."""
    import hecate3d_probe as HP
    ct = np.asarray(ct)
    v = ct if native else resample_96(ct, um)
    D = v.shape[0]
    z0 = D // 2 - 8 + dz
    if z0 < 0 or z0 + 16 > D:
        return None, None
    if reverse:
        v = v[::-1]
    s16 = np.ascontiguousarray(v[z0:z0 + 16])
    if std is not None:
        s16 = standardize(s16, *std)
    ops = [(), (1,), (2,), (1, 2)] if tta else [()]
    p2 = p3 = 0
    trained = tuple(model.patch_size)
    if patch:                                  # wider XY context: the network is fully convolutional, so a bigger
        model.patch_size = (trained[0], int(patch), int(patch))     # tile runs as is (Hann blend at half overlap)
    stride = int(patch) // 2 if patch else 32
    for ax in ops:
        s = np.ascontiguousarray(np.flip(s16, ax)) if ax else s16
        try:
            a2, a3, _ = HP.predict_both(model, s, dev, HM, stride=stride, batch=max(1, batch * 64 * 64 // (int(patch or 64) ** 2)))
        finally:
            model.patch_size = trained
        if ax:
            a2 = np.flip(a2, tuple(a - 1 for a in ax))
            a3 = np.flip(a3, ax)
        p2, p3 = p2 + a2, p3 + a3
    p2, p3 = p2 / len(ops), p3 / len(ops)
    out2 = resize_back(p2, ct.shape[1:])
    return out2, (np.ascontiguousarray(p3[::-1] if reverse else p3) if want3d else None)


def hecate_variants(ref):
    """name -> keyword args of hecate_map.  dz = the 16-plane window shifted by dz planes of 9.6 um (+ = inward)."""
    v = {'hec': {}, 'hec_rev': dict(reverse=True), 'hec_native': dict(native=True), 'hec_tta': dict(tta=True),
         'hec_std': dict(std=ref), 'hec_std_rev': dict(std=ref, reverse=True), 'hec_std_tta': dict(std=ref, tta=True),
         'hec_p128': dict(patch=128), 'hec_p256': dict(patch=256),
         'hec_3dmax': dict(from3d='max'), 'hec_3dmid': dict(from3d='mid')}
    for dz in (-2, -1, 1, 2):
        v[f'hec_dz{dz:+d}'] = dict(dz=dz)
    return v


KOINE_TAGS = {'g12k': ('g12k', False), 'g12k_rev': ('g12k', True), 'rv2': ('rv2', False), 'r60': ('r60', False)}
ZS_ORDER = ['hec', 'hec_std', 'g12k', 'hec_rev', 'hec_std_rev', 'g12k_rev', 'rv2', 'r60', 'hec_tta', 'hec_std_tta',
            'hec_native', 'hec_dz-2', 'hec_dz-1', 'hec_dz+1', 'hec_dz+2', 'hecA', 'hecA_rev', 'hecC', 'hecC_rev']


def tag_spec(tag, ref):
    """('koine', name, reverse) or ('hecate', net, hecate_map kwargs) of a zero-shot tag; net = 'stock' or a key of
    HEC_FT (hecA_rev = the challenger A with the hec_rev contract)."""
    if tag in KOINE_TAGS:
        return ('koine',) + KOINE_TAGS[tag]
    net, base = 'stock', tag
    for k in HEC_FT:
        if tag.startswith(k):
            net, base = k, 'hec' + tag[len(k):]
    return 'hecate', net, hecate_variants(ref)[base]


# --------------------------------------------------------------------------------------------------- refstats
def stage_refstats():
    """Valid-voxel mean / std of the central 16 planes at 9.6 um: the team's PHerc0139 training renders (reader-v2's
    20 labelled segments = Hecate's home scroll; pre-registered reference for hec_std) and per-object eval renders,
    and our TEST windows."""
    import zarr
    out = {}
    data = CH / 'data'
    pl = read_json(data / 'plan.json')
    for it in pl:
        if it['kind'] not in ('train', 'eval') or 'error' in it:
            continue
        if it['kind'] == 'train' and it['object'] != '0139':
            continue
        d = data / it['object'] / it['segment'][:60]
        if not (d / 'sv.zarr' / '0').exists():
            continue
        z = zarr.open(str(d / 'sv.zarr' / '0'), mode='r')
        um = {'0841': 9.366, '0343P': 8.64, '0172': 7.91, '0009B': 8.64}.get(it['object'], 9.362)
        nz, H, W = z.shape
        y0, x0 = max(0, H // 2 - 768), max(0, W // 2 - 768)
        a = resample_96(np.asarray(z[:, y0:y0 + 1536, x0:x0 + 1536]), um)
        c = a.shape[0] // 2 - 8
        a = a[c:c + 16]
        v = a[:, (a > 0).all(0)].astype(np.float32)
        if v.size < 1000:
            continue
        out.setdefault(f"{it['kind']}_{it['object']}", []).append(dict(seg=it['segment'], mean=float(v.mean()),
                                                                       std=float(v.std()), n=int(v.size)))
    P = plan()
    for w in P['windows']:
        if w['role'] != 'test':
            continue
        ct, _ = load_win(w)
        a = resample_96(np.asarray(ct), w['um'])
        c = a.shape[0] // 2 - 8
        a = a[c:c + 16]
        v = a[:, (a > 0).all(0)].astype(np.float32)
        out.setdefault(f"ours_{w['scroll']}", []).append(dict(seg=w['id'], mean=float(v.mean()), std=float(v.std()),
                                                               n=int(v.size)))
    summ = {}
    for k, rows in out.items():
        n = np.array([r['n'] for r in rows], np.float64)
        m = np.array([r['mean'] for r in rows])
        s = np.array([r['std'] for r in rows])
        mu = float((n * m).sum() / n.sum())
        sd = float(np.sqrt((n * (s ** 2 + (m - mu) ** 2)).sum() / n.sum()))
        summ[k] = dict(mean=mu, std=sd, items=len(rows))
        log(f'{k:22s} mean {mu:6.1f} std {sd:5.1f} ({len(rows)} renders/windows)')
    write_json(EXP / 'results' / 'ref_stats.json', dict(summary=summ, rows=out,
                                                       reference='train_0139 (pre-registered for hec_std)'))


def ref_stats():
    s = read_json(EXP / 'results' / 'ref_stats.json')['summary']['train_0139']
    return (s['mean'], s['std'])


# --------------------------------------------------------------------------------------------------- zeroshot
def map_path(model, wid):
    return CACHE / 'maps' / model / f'{wid}.npy'


def save_map(model, wid, p):
    out = map_path(model, wid)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.asarray(p, np.float16))


def stage_zeroshot(only=None):
    """Every zero-shot tag (ZS_ORDER, or the comma list `only`) on every TEST window, most informative first; maps
    that exist are kept (a rerun resumes); scores after each tag."""
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch = int(os.environ.get('HRI_BATCH', '16'))
    P = plan()
    scrolls = [x for x in os.environ.get('HRI_SCROLLS', '').split(',') if x]
    tests = [w for w in P['windows'] if w['role'] == 'test' and (not scrolls or w['scroll'] in scrolls)]
    ref = ref_stats()
    log(f'{len(tests)} test windows on {dev}; hec_std reference mean {ref[0]:.1f} std {ref[1]:.1f}; Hecate batch {batch}')
    tags = only.split(',') if only else ZS_ORDER
    cur_key, net = None, None
    prof = read_json(EXP / 'results' / 'hecate_depth_profile.json') if (EXP / 'results' / 'hecate_depth_profile.json').exists() else {}
    for tag in tags:
        spec = tag_spec(tag, ref)
        todo = [w for w in tests if not map_path(tag, w['id']).exists() and (tag != 'r60' or w['scroll'] == 'PHerc0211')]
        if spec[0] == 'hecate' and spec[1] != 'stock' and not HEC_FT[spec[1]].exists():
            log(f'{tag}: no checkpoint, skipped')
            continue
        if not todo:
            continue
        key = spec[:2]
        if key != cur_key:
            net = None
            torch.cuda.empty_cache()
            net = koine(spec[1], dev) if spec[0] == 'koine' else hecate(dev, None if spec[1] == 'stock' else HEC_FT[spec[1]])
            cur_key = key
        t0 = time.time()
        for w in todo:
            t = time.time()
            ct, lab = load_win(w)
            if spec[0] == 'koine':
                save_map(tag, w['id'], koine_map(net, ct, dev, spec[2]))
            else:
                model, HM = net
                kw = dict(spec[2])
                from3d = kw.pop('from3d', None)
                want3d = tag == 'hec' or from3d is not None
                p, p3 = hecate_map(model, HM, ct, w['um'], dev, batch=batch, want3d=want3d, **kw)
                if p is None:
                    log(f'{tag} {w["id"]}: depth window out of range, skipped')
                    continue
                if from3d is not None:                 # the 3-D head read directly (no learned depth attention)
                    p = resize_back(p3.max(0) if from3d == 'max' else p3[7:9].mean(0), ct.shape[1:])
                    p3 = None
                save_map(tag, w['id'], p)
                if p3 is not None:                     # Hecate's own depth profile on ink / background (9.6 um grid)
                    lab96 = resize_back(lab.astype(np.float32), p3.shape[1:])
                    for k, sel in (('ink', lab96 > 0.75), ('bg', (lab96 > -0.25) & (lab96 < 0.25))):
                        if sel.any():
                            prof.setdefault(w['scroll'], {}).setdefault(k, []).append(
                                dict(win=w['id'], n=int(sel.sum()), prof=[float(p3[z][sel].mean()) for z in range(p3.shape[0])]))
                    write_json(EXP / 'results' / 'hecate_depth_profile.json', prof)
            log(f'{tag} {w["id"]} {tuple(ct.shape)} {time.time() - t:.0f} s')
        log(f'{tag}: {len(todo)} windows in {time.time() - t0:.0f} s')
        score_all(quiet=True)
    score_all()


def model_tags():
    d = CACHE / 'maps'
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def score_all(quiet=False):
    """AP / AUC per candidate (PHerc0211) and pooled per scroll; share >= 0.5 of the fragment area; per-block
    histograms for the paired bootstrap."""
    P = plan()
    tests = [w for w in P['windows'] if w['role'] == 'test']
    res = {}
    for tag in model_tags():
        rows = {}
        for w in tests:
            mp = map_path(tag, w['id'])
            if not mp.exists():
                continue
            ct, lab = load_win(w)
            p = np.load(mp).astype(np.float32)
            Pp, Nn = hist_of(p, lab)
            lp = CACHE / f"{w['id']}_labp.npy"
            Pq, Nq = hist_of(p, np.load(lp)) if lp.exists() else (np.zeros(NBIN), np.zeros(NBIN))
            area = area_mask(w, ct)
            group = f"{w['scroll']}_cand{w['cand']}" if w['scroll'] == 'PHerc0211' else f"{w['scroll']}_{w['region'][9:]}"
            g = rows.setdefault(group, dict(P=np.zeros(NBIN), N=np.zeros(NBIN), Pq=np.zeros(NBIN), Nq=np.zeros(NBIN),
                                            area=0, ge05=0))
            g['P'] += Pp
            g['N'] += Nn
            g['Pq'] += Pq
            g['Nq'] += Nq
            g['area'] += int(area.sum())
            g['ge05'] += int((p[area] >= 0.5).sum())
        out = {}
        for scroll in ('PHerc0211', 'PHerc0343'):
            gs = {k: v for k, v in rows.items() if k.startswith(scroll)}
            if not gs:
                continue
            pooled = {k: sum(v[k] for v in gs.values()) for k in ('P', 'N', 'Pq', 'Nq', 'area', 'ge05')}
            for k, v in list(gs.items()) + [(scroll + '_pooled', pooled)]:
                out[k] = dict(ap=float(ap_hist(v['P'], v['N'])), auc=float(auc_hist(v['P'], v['N'])),
                              ink=int(v['P'].sum()), bg=int(v['N'].sum()),
                              ap_painted=float(ap_hist(v['Pq'], v['Nq'])), auc_painted=float(auc_hist(v['Pq'], v['Nq'])),
                              bg_painted=int(v['Nq'].sum()),
                              share_ge05=float(v['ge05'] / max(v['area'], 1)))
        res[tag] = out
    write_json(EXP / 'results' / 'zeroshot_scores.json', res)
    keys = sorted({k for v in res.values() for k in v})
    lines = ['| model | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 1) + '|']
    for tag, v in res.items():
        lines.append(f'| {tag} | ' + ' | '.join(f"{v[k]['ap']:.3f}/{v[k]['auc']:.3f}" if k in v and v[k]['ink'] and v[k]['bg'] else '-' for k in keys) + ' |')
    pk = [k for k in keys if k.endswith('_pooled')]
    head = ['| model | ' + ' | '.join(f'{k} ring AP/AUC | {k} painted AP/AUC | {k} share>=.5' for k in pk) + ' |',
            '|---' * (3 * len(pk) + 1) + '|']
    for tag, v in res.items():
        head.append(f'| {tag} | ' + ' | '.join(
            (f"{v[k]['ap']:.3f}/{v[k]['auc']:.3f} | {v[k].get('ap_painted', 0):.3f}/{v[k].get('auc_painted', 0):.3f} | "
             f"{v[k]['share_ge05']:.3f}") if k in v else '- | - | -' for k in pk) + ' |')
    (EXP / 'results' / 'zeroshot_scores.md').write_text(
        'Pooled (ring = painted not-ink + the 20-48 px ring; painted = painted not-ink only)\n\n' + '\n'.join(head) +
        '\n\nPer group, ring negatives, AP/AUC\n\n' + '\n'.join(lines) + '\n', encoding='utf-8')
    if not quiet:
        log('\n' + '\n'.join(head))
    return res


def bootstrap(ref, chal, scroll='PHerc0211', reps=REPS, seed=0):
    """Paired 512-px block bootstrap of AP and AUC differences (chal - ref) over a scroll's TEST windows."""
    P = plan()
    tests = [w for w in P['windows'] if w['role'] == 'test' and w['scroll'] == scroll]
    blocks = {ref: [], chal: []}
    for w in tests:
        _, lab = load_win(w)
        for m in (ref, chal):
            blocks[m].append(block_hists(np.load(map_path(m, w['id'])).astype(np.float32), lab, None))
    A, B = np.concatenate(blocks[ref]), np.concatenate(blocks[chal])
    rng = np.random.default_rng(seed)
    n = len(A)
    wts = rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(np.float64)
    def stats(X):
        PP = wts @ X[:, 0, :]
        NN = wts @ X[:, 1, :]
        return ap_hist(PP, NN), auc_hist(PP, NN)
    apA, aucA = stats(A)
    apB, aucB = stats(B)
    full = lambda X: (float(ap_hist(X[:, 0].sum(0), X[:, 1].sum(0))), float(auc_hist(X[:, 0].sum(0), X[:, 1].sum(0))))  # noqa: E731
    fa, fb = full(A), full(B)
    d_ap, d_auc = apB - apA, aucB - aucA
    return dict(ref=ref, chal=chal, scroll=scroll, blocks=n, ap_ref=fa[0], ap_chal=fb[0], d_ap=fb[0] - fa[0],
                d_ap_ci=[float(np.percentile(d_ap, 2.5)), float(np.percentile(d_ap, 97.5))],
                p_ap_le0=float((d_ap <= 0).mean()), auc_ref=fa[1], auc_chal=fb[1], d_auc=fb[1] - fa[1],
                d_auc_ci=[float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
                p_auc_le0=float((d_auc <= 0).mean()))


def stage_bootstrap(pairs):
    out = []
    for pr in pairs:
        ref, chal = pr.split(':')[:2]
        scroll = pr.split(':')[2] if pr.count(':') == 2 else 'PHerc0211'
        r = bootstrap(ref, chal, scroll)
        out.append(r)
        log(f"{scroll} {chal} vs {ref}: AP {r['ap_chal']:.4f} vs {r['ap_ref']:.4f} d {r['d_ap']:+.4f} "
            f"[{r['d_ap_ci'][0]:+.4f}, {r['d_ap_ci'][1]:+.4f}] | AUC {r['auc_chal']:.4f} vs {r['auc_ref']:.4f} "
            f"d {r['d_auc']:+.4f} [{r['d_auc_ci'][0]:+.4f}, {r['d_auc_ci'][1]:+.4f}]")
    prev = read_json(EXP / 'results' / 'bootstrap.json') if (EXP / 'results' / 'bootstrap.json').exists() else []
    keyf = lambda r: (r['ref'], r['chal'], r['scroll'])  # noqa: E731
    merged = {keyf(r): r for r in prev}
    merged.update({keyf(r): r for r in out})
    write_json(EXP / 'results' / 'bootstrap.json', list(merged.values()))


# ------------------------------------------------------------------------------------------------------- suite
def suite_dir(it):
    return EXP / 'suite' / it['object'] / it['segment'][:60]


SUITE_HUMAN = ('0841', '0500P2h', '0814h')                # whole renders (sparse human labels)
SUITE_TILE, SUITE_STRIDE, SUITE_MARGIN = 1024, 2048, 128


def suite_tiles(it, valid, ref_map):
    """[(y0, y1, x0, x1)] interiors the suite's Hecate variants are computed on, fixed before any model: the whole
    render for the human-label items (and 0009B's human-labelled segment); reader-v2's two w047 / w053 crops
    (inkch_eval.crops_113, chosen from the reference / the surface); else 1024^2 tiles on a 2048 px grid (25%)."""
    import inkch_eval as EV
    H, W = valid.shape
    if it['object'] in SUITE_HUMAN or (it['object'] == '0009B' and it.get('human')):
        return [(0, H, 0, W)]
    if it['object'] == '113keV':
        return [(y, min(H, y + 2048), x, min(W, x + 2048)) for y, x in EV.crops_113(it, valid, ref_map)]
    out = []
    for y in range(0, H, SUITE_STRIDE):
        for x in range(0, W, SUITE_STRIDE):
            t = (y, min(H, y + SUITE_TILE), x, min(W, x + SUITE_TILE))
            if valid[t[0]:t[1], t[2]:t[3]].any():
                out.append(t)
    return out


def stage_suite(tags=('hec_std',)):
    """Q2: stock Hecate (the 10-02 harness's pred_hecate.tif, which reproduces the published numbers) vs the same
    model on input standardised to the PHerc0139 statistics ('hec_std'), on reader-v2's held-out suite (team
    renders, team maps, human labels).  Variants run on suite_tiles (+128 px context, interior kept); every model is
    scored on exactly those interiors.  'hec' re-computed on the tiles checks the tiling against pred_hecate."""
    import tifffile
    import torch
    import inkch_eval as EV
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch = int(os.environ.get('HRI_BATCH', '16'))
    only = [o for o in os.environ.get('HRI_SUITE_ONLY', '').split(',') if o]
    ref = ref_stats()
    model, HM = hecate(dev, None)
    for it in EV.items():
        if not (EV.item_dir(it) / 'fetched.json').exists() or (only and it['object'] not in only):
            continue
        todo = [t for t in tags if not (suite_dir(it) / f'pred_{t}.tif').exists()]
        if not todo:
            continue
        t0 = time.time()
        z = EV.open_sv(it)
        valid = EV.valid_mask(z)
        tiles = suite_tiles(it, valid, EV.map_on_canvas(it, valid.shape))
        um = EV.UM[it['object']]
        H, W = valid.shape
        for tag in todo:
            out = np.zeros((H, W), np.uint8)
            for y0, y1, x0, x1 in tiles:
                a0, a1 = max(0, y0 - SUITE_MARGIN), min(H, y1 + SUITE_MARGIN)
                b0, b1 = max(0, x0 - SUITE_MARGIN), min(W, x1 + SUITE_MARGIN)
                v = np.asarray(z[:, a0:a1, b0:b1])
                p, _ = hecate_map(model, HM, v, um, dev, batch=batch, **hecate_variants(ref)[tag])
                out[y0:y1, x0:x1] = np.clip(np.rint(p[y0 - a0:y1 - a0, x0 - b0:x1 - b0] * 255), 0, 255)
            d = suite_dir(it)
            d.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(str(d / f'pred_{tag}.tif'), out, compression='zlib')
        tm = np.zeros((H, W), bool)
        for y0, y1, x0, x1 in tiles:
            tm[y0:y1, x0:x1] = True
        np.save(suite_dir(it) / 'tiles_mask.npy', tm)
        log(f"suite {it['object']} {it['segment'][:40]} {z.shape}: {len(tiles)} tiles ({tm.mean():.0%}), "
            f"{','.join(todo)} in {time.time() - t0:.0f} s")
    suite_score(tags)


def suite_score(tags=('hec_std',)):
    """inkch_eval.score_model's tests restricted to each item's tile interiors, for the stock Hecate / reader-v2
    predictions of the 10-02 harness and our variants on the same pixels."""
    import tifffile
    import inkch_eval as EV
    import inkdn_census as CE
    models = ['hecate', 'readerv2'] + list(tags)
    res = {m: {} for m in models}
    pos47 = {m: None for m in models}
    neg47 = {m: None for m in models}
    blank53 = {m: None for m in models}
    for it in EV.items():
        d = suite_dir(it)
        if not (d / 'tiles_mask.npy').exists():
            continue
        tm = np.load(d / 'tiles_mask.npy')
        z = EV.open_sv(it)
        valid = EV.valid_mask(z) & tm
        ref = np.asarray(EV.map_on_canvas(it, valid.shape))
        preds = {}
        for m in models:
            p = (d / f'pred_{m}.tif') if m in tags else EV.pred_path(it, m)
            if p.exists():
                preds[m] = tifffile.imread(str(p)).astype(np.float32)
        t = it['object']
        for m, p in preds.items():
            if t == '113keV':
                if 'w047' in it['segment']:
                    pos47[m], neg47[m] = p[valid & (ref >= 128)], p[valid & (ref <= 40)]
                else:
                    blank53[m] = p[valid]
                continue
            pos, neg = valid & (ref >= 128), valid & (ref <= 40)
            row = dict(seg=it['segment'], auc_map=CE.auc_float(np.concatenate([p[pos], p[neg]]),
                                                               np.concatenate([np.ones(pos.sum(), bool), np.zeros(neg.sum(), bool)])))
            ink, rv = EV.human_masks(it, valid.shape, cross_scan_ok=True)    # eval items: fine labels, coarse render
            if ink is not None:
                hp, hn = valid & rv & ink, valid & rv & ~ink
                if hp.sum() > 100 and hn.sum() > 100:
                    row['auc_human'] = CE.auc_float(np.concatenate([p[hp], p[hn]]),
                                                    np.concatenate([np.ones(hp.sum(), bool), np.zeros(hn.sum(), bool)]))
            res[m].setdefault(t, []).append(row)
    out = {}
    for m in models:
        r = res[m]
        mean = lambda rows, k: (float(np.mean([x[k] for x in rows if x.get(k) is not None]))  # noqa: E731
                                if any(x.get(k) is not None for x in rows) else None)
        s = {f'{o}_{k}': mean(r.get(o, []), f'auc_{k}') for o in ('0841', '0009B', '0500P2', '0343P', '0172', '0500P2h', '0814h')
             for k in ('map', 'human')}
        s = {k: v for k, v in s.items() if v is not None}
        if pos47[m] is not None and blank53[m] is not None:
            y = np.concatenate([np.ones(len(pos47[m]), bool), np.zeros(len(neg47[m]), bool)])
            s['w047'] = CE.auc_float(np.concatenate([pos47[m], neg47[m]]), y)
            s['blank_w053'] = float((blank53[m] >= np.percentile(pos47[m], 20)).mean())
        out[m] = s
    write_json(EXP / 'results' / 'suite_scores.json', out)
    keys = sorted({k for s in out.values() for k in s})
    lines = ['| model | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 1) + '|']
    for m, s in out.items():
        lines.append(f'| {m} | ' + ' | '.join('-' if s.get(k) is None else f'{s[k]:.4f}' for k in keys) + ' |')
    (EXP / 'results' / 'suite_scores.md').write_text('Tile interiors only (suite_tiles)\n\n' + '\n'.join(lines) + '\n',
                                                    encoding='utf-8')
    log('\n' + '\n'.join(lines))


# ------------------------------------------------------------------------------------------------------- train
# Pre-registered 2026-10-12 04:05 before any fine-tune result. ftA = the primary (Q3): Hecate's own architecture and
# contract, the target scroll's labels, an anchor to the frozen original on unlabelled papyrus (as our koine recipe),
# no reversed negatives, no 3-D term.  ftB = the 10-02 challenger recipe (reversed negatives + self-distilled 3-D) on
# the same labels.  ftS = ftA on intensity-standardised input (secondary; only meaningful if Q1/Q2 support H-INT).
RECIPES = {
    'ftA': dict(steps=3000, batch=24, lr=3e-5, wd=1e-4, warmup=100, w_anchor=0.25, rev_share=0.0, w3d=0.0, std=False,
                seed=7, ink_centred=0.5, ckpt_every=1000),
    'ftB': dict(steps=3000, batch=24, lr=3e-5, wd=1e-4, warmup=100, w_anchor=0.25, rev_share=0.25, w3d=0.3, std=False,
                seed=7, ink_centred=0.5, ckpt_every=1000),
    'ftS': dict(steps=3000, batch=24, lr=3e-5, wd=1e-4, warmup=100, w_anchor=0.25, rev_share=0.0, w3d=0.0, std=True,
                seed=7, ink_centred=0.5, ckpt_every=1000),
    # 05:05, after ftA's result (+.044 AP, plateau from step ~1000): a 3.3x learning rate, else ftA (secondary)
    'ftL': dict(steps=3000, batch=24, lr=1e-4, wd=1e-4, warmup=100, w_anchor=0.25, rev_share=0.0, w3d=0.0, std=False,
                seed=7, ink_centred=0.5, ckpt_every=1000),
    'smoke': dict(steps=2, batch=2, lr=3e-5, wd=1e-4, warmup=1, w_anchor=0.25, rev_share=0.5, w3d=0.3, std=True,
                  seed=7, ink_centred=0.5, ckpt_every=1000),               # plumbing check only (CPU ok)
}


def window_affine(ct, um, ref):
    """(a, b) with x' = a * x + b mapping a window's nonzero voxels (central 16 planes at 9.6 um, as hecate_map's
    standardisation sees them) to the reference mean / std."""
    v = resample_96(np.asarray(ct[:, ::4, ::4]) if ct.shape[1] > 512 else np.asarray(ct), um)
    c = v.shape[0] // 2 - 8
    nz = v[c:c + 16][v[c:c + 16] > 0].astype(np.float32)
    m, s = float(nz.mean()), float(max(nz.std(), 1e-3))
    return ref[1] / s, ref[0] - ref[1] / s * m


class Pool:
    """The TRAIN windows in RAM and a patch sampler: half the patches centred on an ink px, half on any labelled px
    (window chosen in proportion to its ink / labelled px), +-16 px jitter, D4, optional layer reversal."""

    def __init__(self, wins, rc, ref):
        self.ct, self.lab, self.pos, self.any, self.aff = [], [], [], [], []
        for w in wins:
            ct = np.load(CACHE / f"{w['id']}_ct.npy")
            lab = np.load(CACHE / f"{w['id']}_lab.npy")
            self.ct.append(ct)
            self.lab.append(lab)
            self.pos.append(np.argwhere(lab == 1).astype(np.int32))
            self.any.append(np.argwhere(lab >= 0).astype(np.int32))
            self.aff.append(window_affine(ct, w['um'], ref) if rc['std'] else (1.0, 0.0))
        self.um = wins[0]['um']
        self.side = int(round(64 * 9.6 / self.um))
        npos = np.array([len(p) for p in self.pos], np.float64)
        nany = np.array([len(a) for a in self.any], np.float64)
        self.p_pos, self.p_any = npos / npos.sum(), nany / nany.sum()
        self.rc = rc

    def batch(self, B, rng):
        s = self.side
        x = np.zeros((B, 21, s, s), np.uint8)
        lab = np.full((B, s, s), -1, np.int8)
        rev = np.zeros(B, bool)
        for b in range(B):
            ink = rng.random() < self.rc['ink_centred']
            k = rng.choice(len(self.ct), p=self.p_pos if ink else self.p_any)
            pts = self.pos[k] if ink else self.any[k]
            cy, cx = pts[rng.integers(len(pts))] + rng.integers(-16, 17, 2)
            ct, lb = self.ct[k], self.lab[k]
            H, W = lb.shape
            y0, x0 = int(cy) - s // 2, int(cx) - s // 2
            a0, b0, a1, b1 = max(0, y0), max(0, x0), min(H, y0 + s), min(W, x0 + s)
            if a1 > a0 and b1 > b0:
                v = ct[:, a0:a1, b0:b1]
                a, c = self.aff[k]
                if a != 1.0 or c != 0.0:
                    v = np.where(v > 0, np.clip(np.round(v * a + c), 1, 255), 0).astype(np.uint8)
                x[b, :, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = v
                lab[b, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = lb[a0:a1, b0:b1]
            r = int(rng.integers(4))
            x[b] = np.rot90(x[b], r, axes=(1, 2))
            lab[b] = np.rot90(lab[b], r)
            if rng.random() < 0.5:
                x[b], lab[b] = x[b][:, :, ::-1], lab[b][:, ::-1]
            if rng.random() < self.rc['rev_share']:
                x[b], rev[b] = x[b][::-1], True
        return x, lab, rev


def ft_losses(student, teacher, x, lab, rev, rc):
    """2-D BCE + Dice on the supervised 64 px grid (reversed patches: no ink on any px with data), anchor BCE toward
    the frozen original on unsupervised px with data, optional 3-D term toward the original's peak-normalised depth
    profile on ink (inkch_train.losses' terms with the annotator's labels)."""
    import torch
    import torch.nn.functional as F
    import hecate3d_probe as HP
    ink = F.adaptive_avg_pool2d((lab == 1).float()[:, None], (64, 64))[:, 0]
    sup = F.adaptive_avg_pool2d((lab >= 0).float()[:, None], (64, 64))[:, 0]
    m_sup = (sup >= 0.5).float()
    y = ((ink >= 0.5 * sup) & (sup >= 0.5)).float()
    valid = (x > 0).any(2, keepdim=True).expand(-1, 1, 16, -1, -1)
    col = (x[:, 0] > 0).any(1).float()
    r = rev.float().view(-1, 1, 1)
    y2 = y * (1 - r)
    m2 = torch.where(r > 0, col, m_sup * col)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        t2, t3 = HP.both_logits(teacher, x, valid)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        s2, s3 = HP.both_logits(student, x, valid)
    s2, s3, t2, t3 = s2.float()[:, 0], s3.float()[:, 0], t2.float()[:, 0], t3.float()[:, 0]
    bce = (F.binary_cross_entropy_with_logits(s2, y2, reduction='none') * m2).sum() / m2.sum().clamp(min=1)
    p2 = torch.sigmoid(s2)
    dice = 1 - (2 * (p2 * y2 * m2).sum() + 1) / ((p2 * m2).sum() + (y2 * m2).sum() + 1)
    ma = (1 - m_sup) * col * (1 - r)
    la = (F.binary_cross_entropy_with_logits(s2, torch.sigmoid(t2), reduction='none') * ma).sum() / ma.sum().clamp(min=1)
    total = bce + dice + rc['w_anchor'] * la
    l3 = torch.zeros((), device=x.device)
    if rc['w3d'] > 0:
        tp = torch.sigmoid(t3)
        prof = tp / tp.amax(1, keepdim=True).clamp(min=1e-3)
        m3 = m2[:, None].expand_as(s3)
        l3 = (F.binary_cross_entropy_with_logits(s3, prof * y2[:, None], reduction='none') * m3).sum() / m3.sum().clamp(min=1)
        total = total + rc['w3d'] * l3
    return total, dict(bce=float(bce.detach()), dice=float(dice.detach()), anchor=float(la.detach()), l3=float(l3.detach()))


def ft_dir(recipe):
    return CACHE / 'train' / recipe


def stage_train(recipe):
    import torch
    import inkch_train as TR
    rc = RECIPES[recipe]
    dev = torch.device(os.environ.get('HRI_DEVICE', 'cuda'))
    out = ft_dir(recipe)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(rc['seed']))
    torch.manual_seed(int(rc['seed']))
    wins = [w for w in plan()['windows'] if w['role'] == 'train' and w['scroll'] == 'PHerc0211']
    t = time.time()
    pool = Pool(wins, rc, ref_stats())
    log(f'{recipe}: {len(wins)} TRAIN windows in RAM ({sum(c.nbytes for c in pool.ct) / 1e9:.2f} GB, '
        f'{time.time() - t:.0f} s); ink px {sum(len(p) for p in pool.pos):,}, labelled px {sum(len(a) for a in pool.any):,}; '
        f'native patch {pool.side} px; recipe {rc}')
    student, teacher, _ = TR.load_models(dev)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(rc['lr']), weight_decay=float(rc['wd']))
    steps, warm = int(rc['steps']), int(rc['warmup'])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    start = 0
    ck = out / 'checkpoint.pth'
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        student.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        start, rng = st['step'], st['rng']
        log(f'{recipe}: resumed at step {start}')
    flog = open(out / 'log.jsonl', 'a')
    t0 = time.time()
    hist = []
    for step in range(start, steps):
        xb, lb, rv = pool.batch(int(rc['batch']), rng)
        x = TR.to_contract(xb, pool.um, dev)
        lab = torch.from_numpy(np.ascontiguousarray(lb)).to(dev)
        lab64 = lab                                          # pooled inside ft_losses
        rev = torch.from_numpy(rv).to(dev)
        opt.zero_grad(set_to_none=True)
        loss, d = ft_losses(student, teacher, x, lab64, rev, rc)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sched.step()
        hist.append(dict(loss=float(loss), **d))
        if step % 25 == 0 or step == steps - 1:
            rec = dict(step=step, lr=sched.get_last_lr()[0], s=round(time.time() - t0, 1), grad_norm=round(gn, 3),
                       **{k: round(float(np.mean([h[k] for h in hist[-25:]])), 5) for k in hist[-1]})
            flog.write(json.dumps(rec) + '\n')
            flog.flush()
            if step % 100 == 0 or step == steps - 1:
                log(f'{recipe} step {step}/{steps} ' + ' '.join(f'{k} {v}' for k, v in rec.items() if k not in ('step',)))
        if (step + 1) % int(rc['ckpt_every']) == 0 or step == steps - 1:
            torch.save(dict(model=student.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1,
                            rng=rng), ck)
            torch.save(dict(model=student.state_dict(), step=step + 1, recipe=recipe, rc=rc), out / f'model_{step + 1:06d}.pth')
            log(f'{recipe}: checkpoint {step + 1}')
    write_json(EXP / 'results' / f'train_{recipe}.json', dict(recipe=recipe, rc=rc, windows=len(wins),
                                                                seconds=round(time.time() - t0, 1),
                                                                first_loss=float(np.mean([h['loss'] for h in hist[:25]])) if hist else None,
                                                                final_loss=float(np.mean([h['loss'] for h in hist[-25:]])) if hist else None))
    log(f'{recipe}: done in {time.time() - t0:.0f} s')


def stage_evalft(names):
    """Fine-tuned checkpoints (recipe@step, e.g. ftA@3000) on the PHerc0211 TEST windows, forward and reversed, with
    the recipe's contract (standardised input for std recipes); tags '<recipe>_s<step>' and '_rev'."""
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch = int(os.environ.get('HRI_BATCH', '16'))
    ref = ref_stats()
    tests = [w for w in plan()['windows'] if w['role'] == 'test' and w['scroll'] == 'PHerc0211']
    for nm in names:
        recipe, step = nm.split('@')
        ck = ft_dir(recipe) / f'model_{int(step):06d}.pth'
        rc = RECIPES[recipe]
        model, HM = hecate(dev, ck)
        for rev in (False, True):
            tag = f'{recipe}_s{int(step)}' + ('_rev' if rev else '')
            for w in tests:
                if map_path(tag, w['id']).exists():
                    continue
                t = time.time()
                ct, _ = load_win(w)
                p, _ = hecate_map(model, HM, ct, w['um'], dev, reverse=rev, std=ref if rc['std'] else None, batch=batch)
                save_map(tag, w['id'], p)
                log(f'{tag} {w["id"]} {time.time() - t:.0f} s')
        del model
        torch.cuda.empty_cache()
    score_all()


# ---------------------------------------------------------------------- reader-v2 (G12k) + a depth-attention head
# User 2026-10-12: "consider adding 3D attention heads to convxnext and readerv2 model". Hecate's distinctive part is
# its late depth fusion (per-depth ink logits collapsed by a learned attention); reader-v2 collapses depth in its
# stem. inkcx_models.DepthHead = that mechanism as a zero-initialised RESIDUAL head on the stem's 3-D features
# (model.depth_fusion.features, 16 ch) and the decoder's full-resolution features (input of task_heads.ink, 32 ch).
# A/B on the same test bed as the Hecate fine-tunes: G12k fine-tuned on r60's TRAIN labels with the annotator's
# anchored recipe (readerv2_annotate.train: SGD-Nesterov 1e-3, batch 16, 128 px, anchor 1 to the frozen G12k), with
# and without the head; budget 400 steps (= r60) and 2000 steps. Pre-registered 04:25 before any arm trained:
# "the head helps" iff AP(dh) - AP(no head) > 0 with the paired 95% interval above 0 at the same budget.
RV2DH_ARMS = {'rv2ft400': dict(steps=400, head=False), 'rv2ft400dh': dict(steps=400, head=True),
              'rv2ft2000': dict(steps=2000, head=False), 'rv2ft2000dh': dict(steps=2000, head=True)}
HEAD_LR_MULT = 10.0             # the head starts at zero; its params get 10x the base learning rate


def koine_depth_head(base):
    """Bolts inkcx_models.DepthHead onto a loaded koine model (fl10_ink_finetune.load_model's TargetHeadWrapper):
    forward hooks capture the stem's 3-D features and the decoder's full-resolution features; the head's collapsed
    logit is added to the model's logit. Exposes .model (the koine net), .head and .tta like the wrapped model."""
    import torch.nn as nn
    import inkcx_models as IM

    class KoineDepthHead(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            net = base.model
            self.head = IM.DepthHead(int(net.depth_fusion.channels), int(net.network.task_heads['ink'].in_channels))
            self.tta = getattr(base, 'tta', 'flip4')
            self._f3 = self._h = None
            net.depth_fusion.features.register_forward_hook(lambda m, i, o: setattr(self, '_f3', o))
            net.network.task_heads['ink'].register_forward_pre_hook(lambda m, i: setattr(self, '_h', i[0]))

        @property
        def model(self):
            return self.base.model

        def forward(self, x):
            out = self.base(x)
            return out + self.head(self._f3, self._h).to(out.dtype)
    return KoineDepthHead(base)


def rv2dh_selftest():
    """The bolted-on head leaves G12k's output unchanged at step 0, reaches the koine stem / decoder features with
    the expected shapes, and passes gradients to the head and the koine net once its logit conv moves (CPU)."""
    import torch
    import readerv2_annotate as RA
    dev = torch.device('cpu')
    base, _, _ = RA.F.load_model(KOINE['g12k'], dev)
    ref, _, _ = RA.F.load_model(KOINE['g12k'], dev)
    base.eval()
    ref.eval()
    m = koine_depth_head(base)
    m.eval()
    x = torch.randn(2, 1, 17, 128, 128)
    with torch.no_grad():
        y, y0 = m(x), ref(x)
    assert torch.equal(y, y0), float((y - y0).abs().max())
    assert tuple(m._f3.shape) == (2, 16, 17, 128, 128) and tuple(m._h.shape) == (2, 32, 128, 128)
    with torch.no_grad():
        m.head.logit.weight.normal_(0, 0.5)
    m.train()
    out = m(x)
    assert not torch.allclose(out.detach(), y0, atol=1e-6)
    out.mean().backward()
    assert m.head.conv.weight.grad is not None and torch.isfinite(m.head.conv.weight.grad).all()
    assert m.base.model.depth_fusion.features[0].weight.grad is not None
    print('rv2dh selftest: 1 group passed')


class _Win:
    """readerv2_annotate.Window's interface on a cached TRAIN window (vol, lab, pos, neg)."""

    def __init__(self, ct, lab):
        self.vol, self.lab = ct, lab
        self.pos = np.argwhere(lab == 1)
        self.neg = np.argwhere(lab == 0)
        self.r0 = self.c0 = 0


def stage_rv2dh_train(arm):
    """One arm: G12k (+ the depth head) fine-tuned with readerv2_annotate.train's anchored recipe on the PHerc0211
    TRAIN windows (r60's labels, the candidates held out) -> CACHE/rv2dh/<arm>/model.pth (koine state + head)."""
    import torch
    import readerv2_annotate as RA
    F = RA.F
    a = RV2DH_ARMS[arm]
    dev = torch.device('cuda')
    out = CACHE / 'rv2dh' / arm
    out.mkdir(parents=True, exist_ok=True)
    wins = [w for w in plan()['windows'] if w['role'] == 'train' and w['scroll'] == 'PHerc0211']
    W = [_Win(np.load(CACHE / f"{w['id']}_ct.npy"), np.load(CACHE / f"{w['id']}_lab.npy")) for w in wins]
    torch.manual_seed(RA.SEED)
    rng = np.random.default_rng(RA.SEED)
    base, payload, _ = F.load_model(KOINE['g12k'], dev)
    teacher, _, _ = F.load_model(KOINE['g12k'], dev)
    teacher.eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    model = koine_depth_head(base).to(dev) if a['head'] else base
    model.train()
    head_params = list(model.head.parameters()) if a['head'] else []
    hid = {id(p) for p in head_params}
    groups = [dict(params=[p for p in model.parameters() if id(p) not in hid], lr_mult=1.0)]
    if head_params:
        groups.append(dict(params=head_params, lr_mult=HEAD_LR_MULT))
    opt = torch.optim.SGD(groups, lr=RA.LR, momentum=RA.MOMENTUM, nesterov=True, weight_decay=RA.WD)
    scaler = torch.amp.GradScaler('cuda')
    steps = int(a['steps'])
    t0 = time.time()
    hist = []
    with open(out / 'train_log.jsonl', 'w') as flog:
        for step in range(steps):
            lr = RA.LR * min(1.0, (step + 1) / RA.WARMUP) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g['lr'] = lr * g['lr_mult']
            xb, yb = RA.sample_batch(W, rng)
            x = F.robust_norm(torch.from_numpy(xb).to(dev).float())[:, None]
            lab = torch.from_numpy(yb).to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = F.logits_full(model, x)
            loss, bce, dice = F.masked_loss(logits.float(), lab)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                target = torch.sigmoid(F.logits_full(teacher, x).float())[:, 0]
            free = ((lab < 0) & torch.from_numpy(xb.max(axis=1) > 0).to(dev)).float()
            anc = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0].float(), target, reduction='none')
            anc = (anc * free).sum() / free.sum().clamp(min=1)
            loss = loss + 1.0 * anc
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), RA.CLIP))
            scaler.step(opt)
            scaler.update()
            rec = dict(step=step, lr=lr, loss=float(loss.detach()), bce=float(bce), dice=float(dice),
                       anchor=float(anc.detach()), grad_norm=gn, s=round(time.time() - t0, 1))
            if a['head']:
                rec['head_logit_w'] = float(model.head.logit.weight.detach().abs().mean())
            hist.append(rec)
            flog.write(json.dumps(rec) + '\n')
            if step % 50 == 0 or step == steps - 1:
                log(f'{arm} step {step}/{steps} loss {np.mean([h["loss"] for h in hist[-50:]]):.4f} '
                    f'anchor {np.mean([h["anchor"] for h in hist[-50:]]):.4f}'
                    + (f' |head w| {rec["head_logit_w"]:.2e}' if a['head'] else '') + f' {time.time() - t0:.0f}s')
    torch.save(dict(model=base.model.state_dict(), head=(model.head.state_dict() if a['head'] else None),
                    config=payload['config'], arm=arm, recipe=a, base=str(KOINE['g12k'])), out / 'model.pth')
    write_json(EXP / 'results' / f'rv2dh_train_{arm}.json', dict(arm=arm, recipe=a, seconds=round(time.time() - t0, 1),
                                                                   first_loss=float(np.mean([h['loss'] for h in hist[:25]])),
                                                                   final_loss=float(np.mean([h['loss'] for h in hist[-25:]]))))
    log(f'{arm}: done in {time.time() - t0:.0f} s')


RV2C_ARMS = {'rv2c4k': dict(steps=4000, head=False), 'rv2c4kdh': dict(steps=4000, head=True),
             'rv2c4kreg': dict(steps=4000, head=False, reg=True)}   # 12:50: teacher labels moved onto their CT


def shift_seg_labels(s, dy, dx, sup_stride=1):
    """inkcx_data.shift_labels (the canonical one; dense segments): a label at c lands on the CT feature at
    c + (dy, dx)."""
    import inkcx_data as DATA
    return DATA.shift_labels(s, dy, dx, sup_stride)


def label_shift_map(plan_items):
    """{corpus item name: [dy, dx]} for every teacher segment (its measured CT offset when NCC > .3, else its
    scroll's median) and the native PHerc0139 human wraps (PHerc0139's median); PHerc0172's own-scan maps get none."""
    treg = read_json(EXP / 'results' / 'teacher_registration.json')
    by = {}
    for r in treg.values():
        if 'error' not in r and r['ncc'] > 0.3:
            by.setdefault(r['scroll'], []).append((r['dy'], r['dx']))
    med = {k: [int(round(float(np.median([v[0] for v in vs])))), int(round(float(np.median([v[1] for v in vs]))))]
           for k, vs in by.items()}
    out = {}
    for it in plan_items:
        r = treg.get(it['name'])
        if it.get('kind') == 'teacher':
            d = [int(round(r['dy'])), int(round(r['dx']))] if r and 'error' not in r and r['ncc'] > 0.3 else med.get(it['scroll'])
        elif it.get('source') == 'human0139':
            d = med.get('PHerc0139')
        else:
            d = None
        if d and d != [0, 0]:
            out[it['name']] = d
    return out


def stage_label_shifts(plan_path='C:/vesuvius_data/inkcx_20261012/data/plan.json'):
    pl = read_json(Path(plan_path))
    items = pl.get('items', pl.get('segments', [])) if isinstance(pl, dict) else pl
    out = label_shift_map(items)
    p = Path(plan_path).with_name('label_shifts_teacher_reg.json')
    write_json(p, out)
    log(f'label_shifts: {len(out)} segments -> {p}')


def register_corpus_labels(segs, sup_stride=1):
    """rv2c4kreg: every teacher segment's labels moved by its measured CT offset (teacher_registration.json, ncc >
    0.3; else its scroll's median); the native PHerc0139 human wraps (labels area-resized from the fine canvas, the
    same plain scaling) by PHerc0139's median. Returns {name: (dy, dx)}."""
    treg = read_json(EXP / 'results' / 'teacher_registration.json')
    by = {}
    for r in treg.values():
        if 'error' not in r and r['ncc'] > 0.3:
            by.setdefault(r['scroll'], []).append((r['dy'], r['dx']))
    med = {k: (int(round(float(np.median([v[0] for v in vs])))), int(round(float(np.median([v[1] for v in vs])))))
           for k, vs in by.items()}
    done = {}
    for s in segs:
        r = treg.get(s.name)
        if s.kind == 'teacher':
            d = (int(round(r['dy'])), int(round(r['dx']))) if r and 'error' not in r and r['ncc'] > 0.3 else med.get(s.scroll)
        elif s.name.startswith('h_0139'):
            d = med.get('PHerc0139')
        else:
            continue
        if d is None or d == (0, 0):
            continue
        shift_seg_labels(s, d[0], d[1], sup_stride)
        done[s.name] = d
    return done


def stage_rv2dh_corpus(arm):
    """The depth head with a real training signal (06:50, after the fine-tune-budget A/B showed the bolted-on head
    barely trains): G12k (+ the head) continued for 4,000 x 32 patches on the inkcx revival corpus (public human
    annotations + teacher maps, 70/30, every claim scroll and suite test gated out; memory-mapped), with inkcx's
    O(2) rotation augmentation and the E/G12k recipe (SGD-Nesterov 1e-3 cosine, BCE label smoothing .5 + Dice,
    anchor 1 to the frozen G12k on unlabelled papyrus); the head's params at 10x. Same seed for both arms."""
    import torch
    os.environ.setdefault('INKCX_CONFIG', 'configs/ink/inkcx_r2.json')
    import readerv2_annotate as RA
    import inkcx_aug as AUG
    import inkcx_data as DATA
    import inkcx_train as TRN
    F = RA.F
    a = RV2C_ARMS[arm]
    c = DATA.cfg()
    tc = dict(c['train'])
    dev = torch.device('cuda')
    out = CACHE / 'rv2dh' / arm
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    segs = DATA.load_corpus(c, log=False)
    if a.get('reg'):
        moved = register_corpus_labels(segs, int(c['data'].get('sup_stride', 1)))
        log(f'{arm}: labels of {len(moved)} segments moved onto their CT, e.g. ' + json.dumps(dict(list(moved.items())[:4])))
    sampler = TRN.Sampler(segs, tc, rng)
    log(f'{arm}: {len(segs)} corpus segments (memory-mapped); draws {json.dumps(sampler.report)[:300]}')
    base, payload, _ = F.load_model(KOINE['g12k'], dev)
    teacher, _, _ = F.load_model(KOINE['g12k'], dev)
    teacher.eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    model = koine_depth_head(base).to(dev) if a['head'] else base
    model.train()
    head_params = list(model.head.parameters()) if a['head'] else []
    hid = {id(p) for p in head_params}
    groups = [dict(params=[p for p in model.parameters() if id(p) not in hid], lr_mult=1.0)]
    if head_params:
        groups.append(dict(params=head_params, lr_mult=HEAD_LR_MULT))
    lr0, steps, warm = 1e-3, int(a['steps']), 100
    opt = torch.optim.SGD(groups, lr=lr0, momentum=0.9, nesterov=True, weight_decay=3e-5)
    scaler = torch.amp.GradScaler('cuda')
    aug_cfg = dict(AUG.DEFAULT, **tc.get('aug', {}), source_px=int(tc.get('source_px', AUG.SRC)))
    t0 = time.time()
    hist = []
    with open(out / 'train_log.jsonl', 'w') as flog:
        for step in range(steps):
            lr = lr0 * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g['lr'] = lr * g['lr_mult']
            Xs, Ys = TRN.sample_batch(sampler, 32, rng, tc)
            Xa, Ya, _ = AUG.augment_np(Xs, Ys, rng, aug_cfg, dev)
            xb = F.robust_norm(Xa)[:, None]
            Ya, _ = TRN.neutralise_constant(xb, Ya, float(tc.get('const_std_thr', 1e-4)))
            with torch.autocast('cuda', dtype=torch.float16):
                logits = F.logits_full(model, xb)
            loss, bce, dice = F.masked_loss(logits.float(), Ya)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                target = torch.sigmoid(F.logits_full(teacher, xb).float())[:, 0]
            free = ((Ya < 0) & (Xa.amax(1) > 0)).float()
            anc = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0].float(), target, reduction='none')
            anc = (anc * free).sum() / free.sum().clamp(min=1)
            total = loss + anc
            opt.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scaler.step(opt)
            scaler.update()
            rec = dict(step=step, lr=lr, loss=float(loss.detach()), anchor=float(anc.detach()), grad_norm=gn,
                       s=round(time.time() - t0, 1))
            if a['head']:
                rec['head_logit_w'] = float(model.head.logit.weight.detach().abs().mean())
            hist.append(rec)
            if step % 25 == 0 or step == steps - 1:
                flog.write(json.dumps(rec) + '\n')
                flog.flush()
            if step % 250 == 0 or step == steps - 1:
                log(f'{arm} step {step}/{steps} loss {np.mean([h["loss"] for h in hist[-250:]]):.4f} anchor '
                    f'{np.mean([h["anchor"] for h in hist[-250:]]):.4f}' +
                    (f' |head w| {rec["head_logit_w"]:.2e}' if a['head'] else '') + f' {time.time() - t0:.0f}s')
    torch.save(dict(model=base.model.state_dict(), head=(model.head.state_dict() if a['head'] else None),
                    config=payload['config'], arm=arm, recipe=a, base=str(KOINE['g12k'])), out / 'model.pth')
    write_json(EXP / 'results' / f'rv2dh_train_{arm}.json', dict(arm=arm, recipe=a, seconds=round(time.time() - t0, 1),
                                                                   corpus=len(segs),
                                                                   final_loss=float(np.mean([h['loss'] for h in hist[-100:]]))))
    log(f'{arm}: done in {time.time() - t0:.0f} s')


def stage_rv2dh_eval(arms):
    """Each arm's model on the PHerc0211 TEST windows (the koine best-quality path, forward and reversed)."""
    import torch
    import readerv2_annotate as RA
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for arm in arms:
        # the corpus arms never saw either target scroll: they score on both; the 0211 fine-tunes only on 0211
        tests = [w for w in plan()['windows'] if w['role'] == 'test' and (w['scroll'] == 'PHerc0211' or arm in RV2C_ARMS)]
        st = torch.load(CACHE / 'rv2dh' / arm / 'model.pth', map_location='cpu', weights_only=False)
        base, _, _ = RA.F.load_model(KOINE['g12k'], dev)
        base.model.load_state_dict(st['model'], strict=True)
        model = base
        if st.get('head') is not None:
            model = koine_depth_head(base).to(dev)
            model.head.load_state_dict(st['head'], strict=True)
        model.eval()
        for rev in ((False,) if os.environ.get('HRI_NOREV') else (False, True)):
            tag = arm + ('_rev' if rev else '')
            for w in tests:
                if map_path(tag, w['id']).exists():
                    continue
                t = time.time()
                ct, _ = load_win(w)
                save_map(tag, w['id'], koine_map(model, ct, dev, rev))
                log(f'{tag} {w["id"]} {time.time() - t:.0f} s')
        del model, base
        torch.cuda.empty_cache()
    score_all()


def stage_evalckpt(tag, ckpt, reverse=True):
    """Any checkpoint fl10_ink_finetune.load_model reads (koine, or inkcx: it dispatches on config.model_type) on
    every TEST window of both scrolls through the annotator's best-quality path (koine_map: 3 depth windows x the
    model's own TTA) -> maps '<tag>' (+ '<tag>_rev'): the target-scroll check of the inkcx revival."""
    import torch
    import readerv2_annotate as RA
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tests = [w for w in plan()['windows'] if w['role'] == 'test']
    model, _, info = RA.F.load_model(Path(ckpt), dev)
    model.eval()
    reverse = reverse and not os.environ.get('HRI_NOREV')      # intermediate checkpoints: forward only
    log(f'{tag}: {ckpt} ({info}) on {len(tests)} windows, TTA {getattr(model, "tta", "flip4")}, reversed control {reverse}')
    for rev in ((False, True) if reverse else (False,)):
        t_ = tag + ('_rev' if rev else '')
        for w in tests:
            if map_path(t_, w['id']).exists():
                continue
            ct, _ = load_win(w)
            save_map(t_, w['id'], koine_map(model, ct, dev, rev))
    score_all()


# ------------------------------------------------- does the "magic" live at 2.4 um? (PHerc0139 w034, team renders)
# The released card says the 9.6 um model was DISTILLED from the 2.4 um one; our First Letters scrolls (PHerc0211
# 9.362 um, PHerc0343 8.64 um) have no 2.4 um scan, so we can only ever run the student. PHerc0139 w034 (held out
# from reader-v2, text-bearing) has team surface volumes at 2.399 and 9.362 um in one UV frame (+ the team's 2.4 um
# map). Same papyrus, both scales: Hecate 2.4 on the 2.4 um render vs Hecate 9.6 and G12k on the 9.362 um render.
HIRES_SEG = 'PHerc0139/segments/20260303000000-w034_2026030317/'
HIRES_SV = {'2.4': 'surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/0/',
            '9.4': 'surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/0/'}
HIRES_MAP = ('ink-detection/PHerc0139-20260303000000-2.399um-0.22m-78keV-volume-20260102150214-20260417190342-'
             'new_canon_autoresearch_recipe-tile256-stride128.tif')
HIRES_BOX = 2048                # 2.399 um px (~4.9 mm) per side


def hires_dir():
    return EXP / 'hires'


def stage_hires_fetch():
    """The team's 2.4 um map (to place the box: the 2048^2 window with the most map ink, never a model of ours), the
    2.399 um chunks under the box and the 9.362 um chunks under the same box scaled by the canvas ratio."""
    import tifffile
    import inkch_fetch as IF
    d = hires_dir()
    d.mkdir(parents=True, exist_ok=True)
    mp = d / 'team_map_2.4um.tif'
    IF.chunk_download(HIRES_SEG + HIRES_MAP, mp)
    tm = tifffile.imread(str(mp))
    tm = tm[..., 0] if tm.ndim == 3 else tm
    meta = {}
    for k, v in HIRES_SV.items():
        IF.chunk_download(HIRES_SEG + v + '.zarray', d / f'sv_{k}' / '.zarray')
        meta[k] = read_json(d / f'sv_{k}' / '.zarray')
    H24, W24 = meta['2.4']['shape'][1:]
    if tm.shape != (H24, W24):
        log(f'note: team map {tm.shape} vs 2.4 um canvas {(H24, W24)}')
    S = HIRES_BOX
    ink = (tm >= 128).astype(np.int64)
    ii = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, by, bx = -1, 0, 0
    for y in range(0, ink.shape[0] - S, 256):
        for x in range(0, ink.shape[1] - S, 256):
            v = ii[y + S, x + S] - ii[y, x + S] - ii[y + S, x] + ii[y, x]
            if v > best:
                best, by, bx = int(v), y, x
    H94, W94 = meta['9.4']['shape'][1:]
    fy, fx = H94 / H24, W94 / W24
    boxes = {'2.4': (by, by + S, bx, bx + S),
             '9.4': (int(by * fy), int((by + S) * fy) + 1, int(bx * fx), int((bx + S) * fx) + 1)}
    write_json(d / 'box.json', dict(box_2p4=boxes['2.4'], box_9p4=boxes['9.4'], scale=[fy, fx], team_ink_px=best,
                                    rule='the 2048^2 window of the team 2.4 um map with the most px >= 128'))
    for k, (y0, y1, x0, x1) in boxes.items():
        ch = meta[k]['chunks'][1]
        jobs = [(cy, cx) for cy in range(y0 // ch, (y1 - 1) // ch + 1) for cx in range(x0 // ch, (x1 - 1) // ch + 1)]
        t = time.time()
        from concurrent.futures import ThreadPoolExecutor

        def one(j, k=k):
            cy, cx = j
            IF.chunk_download(HIRES_SEG + HIRES_SV[k] + f'0/{cy}/{cx}', d / f'sv_{k}' / '0' / str(cy) / str(cx))
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(one, jobs))
        log(f'hires {k} um: {len(jobs)} chunks for box {(y0, y1, x0, x1)} in {time.time() - t:.0f} s')


def hires_stack(k):
    import zarr
    d = hires_dir()
    b = read_json(d / 'box.json')['box_2p4' if k == '2.4' else 'box_9p4']
    z = zarr.open(str(d / f'sv_{k}'), mode='r')
    return np.asarray(z[:, b[0]:b[1], b[2]:b[3]])


def stage_hires_infer():
    """Hecate 2.4 (its own contract: 2.4 um render, central 64 planes, /200) on the 2.4 um box; Hecate 9.6 (the
    production contract) and G12k (21 central layers, best quality) on the 9.362 um box; maps + a panel."""
    import torch
    import tifffile
    from huggingface_hub import hf_hub_download
    from PIL import Image
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = hires_dir()
    ck24 = hf_hub_download('scrollprize/hecate', 'hecate_2.4um.pth', local_dir=str(EXP / 'models'))
    import hecate3d_probe as HP
    HM = HP.hecate_module()
    out = {}
    v24 = hires_stack('2.4')
    log(f'2.4 um box {v24.shape}, mean {v24[v24 > 0].mean():.1f}')
    m24 = HM.load_model(ck24, dev)
    for rev in (False, True):
        o = np.zeros(v24.shape[1:], np.uint8)
        HM.predict(m24, v24, o, reverse=rev, batch_size=8, precision='bf16' if dev.type == 'cuda' else 'fp32')
        out['hecate24' + ('_rev' if rev else '')] = o
    del m24
    torch.cuda.empty_cache()
    v94 = hires_stack('9.4')
    log(f'9.362 um box {v94.shape}, mean {v94[v94 > 0].mean():.1f}')
    model, HMm = hecate(dev, None)
    for rev in (False, True):
        p, _ = hecate_map(model, HMm, v94, 9.362, dev, reverse=rev, batch=32)
        out['hecate96' + ('_rev' if rev else '')] = np.clip(np.rint(p * 255), 0, 255).astype(np.uint8)
    del model
    c0 = v94.shape[0] // 2 - 10
    v21 = np.ascontiguousarray(v94[c0:c0 + 21])
    g = koine('g12k', dev)
    for rev in (False, True):
        out['g12k' + ('_rev' if rev else '')] = np.clip(np.rint(koine_map(g, v21, dev, rev) * 255), 0, 255).astype(np.uint8)
    for k, a in out.items():
        tifffile.imwrite(str(d / f'{k}.tif'), a, compression='zlib')
    tm = tifffile.imread(str(d / 'team_map_2.4um.tif'))
    tm = tm[..., 0] if tm.ndim == 3 else tm
    b = read_json(d / 'box.json')['box_2p4']
    team = tm[b[0]:b[1], b[2]:b[3]]
    S = 1024
    tiles = [('CT 2.4 um (max of central 9 planes)', v24[50:59].max(0)), ('CT 9.362 um (max of central 5)', v94[12:17].max(0)),
             ('team 2.4 um map (canonical model)', team)] + [(k, a) for k, a in out.items()]
    ims = []
    from PIL import ImageDraw
    for name, a in tiles:
        a = a.astype(np.float32)
        lo, hi = np.percentile(a[a > 0], [1, 99.5]) if (a > 0).any() else (0, 1)
        im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.LANCZOS)
        c = Image.new('L', (S, S + 22), 0)
        c.paste(im, (0, 22))
        ImageDraw.Draw(c).text((6, 5), name, fill=255)
        ims.append(c)
    cols = 3
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    canvas = Image.new('L', (cols * (S + 8), len(rows) * (S + 30)), 80)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            canvas.paste(im, (c * (S + 8), r * (S + 30)))
    canvas.save(d / 'hires_panel.png', optimize=True)
    stats = {}
    team96 = None
    for k, a in out.items():
        stats[k] = dict(share_ge128=float((a >= 128).mean()))
    # agreement with the team map (a canonical 2.4 um model's map: Hecate 2.4's ancestor -- context, not truth)
    tmf = team.astype(np.float32)
    for k, a in out.items():
        if k.startswith('hecate24'):
            aa = a.astype(np.float32)
        else:
            aa = np.asarray(Image.fromarray(a).resize((team.shape[1], team.shape[0]), Image.BILINEAR), np.float32)
        stats[k]['r_team_map'] = float(np.corrcoef(aa.ravel()[::7], tmf.ravel()[::7])[0, 1])
    write_json(EXP / 'results' / 'hires_w034.json', stats)
    log('hires: ' + json.dumps(stats))


# ----------------------- the fair 2.4 um test: PHerc0841 human labels (never-seen scroll of reader-v2's suite)
# PHerc0841's three human-labelled suite segments have team renders at 2.403 um (109 layers) AND 9.366 um (28
# layers); the human labels (2026-09-18) live on the 2.403 um canvas. Hecate 2.4 on the 2.4 um render vs the 9.x um
# models (the suite harness's stored predictions on the 9.366 um render, upsampled) on the SAME labelled pixels.
H841_SV = 'surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr/0/'
H841_TILE, H841_TILES, H841_MARGIN = 2048, 3, 128


def h841_items():
    import inkch_eval as EV
    return [it for it in EV.items() if it['object'] == '0841']


def h841_labels(it):
    """(ink, reviewed) bool on the 2.403 um canvas (level 0 of the OME-Zarr label pyramids)."""
    import zarr
    import inkch_eval as EV
    hd = EV.item_dir(it) / 'human'
    found = {p.name: p for p in hd.rglob('*.zarr')}

    def lv0(name):
        g = zarr.open(str(found[name]), mode='r')
        a = np.asarray(g['0'] if '0' in g else g)
        while a.ndim > 2:
            a = a[0]
        return a > 0
    rev = lv0('supervision.zarr')
    if 'validation.zarr' in found:
        rev |= lv0('validation.zarr')
    return lv0('inklabels.zarr') & rev, rev


def h841_tiles(rev, ink=None):
    """The H841_TILES non-overlapping 2048^2 windows (64 px grid) holding the most labelled INK px (labels only; the
    reviewed mask covers ~70% of each canvas, so ranking by it picked ink-free windows on the first try, 06:56)."""
    S = H841_TILE
    ii = np.pad((ink if ink is not None else rev).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = rev.shape
    cand = []
    for y in range(0, H - S, 64):
        for x in range(0, W - S, 64):
            cand.append((int(ii[y + S, x + S] - ii[y, x + S] - ii[y + S, x] + ii[y, x]), y, x))
    cand.sort(reverse=True)
    pick = []
    for v, y, x in cand:
        if v and all(abs(y - py) >= S or abs(x - px) >= S for _, py, px in pick):
            pick.append((v, y, x))
        if len(pick) == H841_TILES:
            break
    return [(y, x) for _, y, x in pick]


def stage_h841_fetch():
    import inkch_fetch as IF
    from concurrent.futures import ThreadPoolExecutor
    out = EXP / 'h841'
    rec = {}
    for it in h841_items():
        ink, rev = h841_labels(it)
        tiles = h841_tiles(rev, ink)
        seg = it['segment']
        d = out / seg[:40] / 'sv24'
        IF.chunk_download(f'PHerc0841/segments/{seg}/{H841_SV}.zarray', d / '.zarray')
        jobs = set()
        for y, x in tiles:
            y0, x0 = max(0, y - H841_MARGIN), max(0, x - H841_MARGIN)
            for cy in range(y0 // 128, (y + H841_TILE + H841_MARGIN - 1) // 128 + 1):
                for cx in range(x0 // 128, (x + H841_TILE + H841_MARGIN - 1) // 128 + 1):
                    jobs.add((cy, cx))
        t = time.time()

        def one(j, seg=seg, d=d):                      # chunk key 0/<cy>/<cx>: the z chunk (all 109 layers) is 0
            try:
                IF.chunk_download(f'PHerc0841/segments/{seg}/{H841_SV}0/{j[0]}/{j[1]}', d / '0' / str(j[0]) / str(j[1]))
                return 1
            except FileNotFoundError:
                return 0
        with ThreadPoolExecutor(16) as ex:
            got = sum(ex.map(one, sorted(jobs)))
        if got < 0.9 * len(jobs):
            raise SystemExit(f'h841 {seg}: only {got} of {len(jobs)} chunks exist on the server')
        rec[seg] = dict(tiles=tiles, chunks=len(jobs), fetched=got, reviewed=int(rev.sum()), ink=int(ink.sum()))
        log(f'h841 {seg[:40]}: {len(jobs)} chunks for {len(tiles)} tiles ({time.time() - t:.0f} s); '
            f'reviewed {int(rev.sum()):,} ink {int(ink.sum()):,}')
    write_json(out / 'tiles.json', rec)


def stage_h841_infer():
    """Hecate 2.4 on each tile of the 2.403 um render (+128 px context, its own contract); score on the tiles' human
    labels beside the suite's stored 9.366 um predictions (hecate = stock Hecate 9.6, readerv2(_bq), gp_I24k_bq = the
    koine family through the generic path), upsampled bilinearly onto the 2.403 um canvas."""
    import cv2
    import tifffile
    import torch
    import zarr
    from huggingface_hub import hf_hub_download
    import inkch_eval as EV
    import hecate3d_probe as HP
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    HM = HP.hecate_module()
    m24 = HM.load_model(hf_hub_download('scrollprize/hecate', 'hecate_2.4um.pth', local_dir=str(EXP / 'models')), dev)
    out = EXP / 'h841'
    rec = read_json(out / 'tiles.json')
    acc = {}
    for it in h841_items():
        seg = it['segment']
        ink, rev = h841_labels(it)
        H, W = rev.shape
        z = zarr.open(str(out / seg[:40] / 'sv24'), mode='r')
        stored = {}
        for m in ('hecate', 'readerv2', 'readerv2_bq', 'rv2G12k', 'rv2I24k', 'gp_I24k_bq', 'A6000', 'C6000', 'cnx1b_06k_bq',
                  'hecate_std_suite'):
            p = EV.pred_path(it, m) if m != 'hecate_std_suite' else suite_dir(it) / 'pred_hec_std.tif'
            if p.exists():
                stored[m] = tifffile.imread(str(p))
        for y, x in rec[seg]['tiles']:
            a0, b0 = max(0, y - H841_MARGIN), max(0, x - H841_MARGIN)
            a1, b1 = min(H, y + H841_TILE + H841_MARGIN), min(W, x + H841_TILE + H841_MARGIN)
            v = np.asarray(z[:, a0:a1, b0:b1])
            if (v > 0).mean() < 0.2:
                raise SystemExit(f'h841 {seg} tile ({y}, {x}): the fetched 2.4 um CT is {(v > 0).mean():.0%} non-zero')
            o = np.zeros(v.shape[1:], np.uint8)
            HM.predict(m24, v, o, batch_size=8, precision='bf16' if dev.type == 'cuda' else 'fp32')
            sl = (slice(y - a0, y - a0 + H841_TILE), slice(x - b0, x - b0 + H841_TILE))
            maps = {'hecate24': o[sl].astype(np.float32) / 255}
            for m, arr in stored.items():
                up = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)        # 9.366 -> 2.403 um canvas
                maps[m] = up[y:y + H841_TILE, x:x + H841_TILE].astype(np.float32) / 255
            lab = np.full((H841_TILE, H841_TILE), -1, np.int8)
            r_, i_ = rev[y:y + H841_TILE, x:x + H841_TILE], ink[y:y + H841_TILE, x:x + H841_TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            for m, p in maps.items():
                Pp, Nn = hist_of(np.clip(p, 0, 1), lab)
                a = acc.setdefault(m, [np.zeros(NBIN), np.zeros(NBIN)])
                a[0] += Pp
                a[1] += Nn
            np.save(out / seg[:40] / f'hecate24_{y}_{x}.npy', o[sl])
            log(f'h841 {seg[:40]} tile ({y}, {x}): ' + ' '.join(f'{m} {auc_hist(*hist_of(np.clip(p, 0, 1), lab)):.3f}'
                                                                 for m, p in maps.items()))
    res = {m: dict(ap=float(ap_hist(*a)), auc=float(auc_hist(*a)), ink=int(a[0].sum()), bg=int(a[1].sum()))
           for m, a in acc.items()}
    write_json(EXP / 'results' / 'h841_scores.json', res)
    log('h841 pooled: ' + json.dumps({m: (round(v['ap'], 4), round(v['auc'], 4)) for m, v in res.items()}))


# The same fair test on the suite's two other human-label segments that have a fine render (08:50): 0009B (116 keV
# scan; human labels on its 2.401 um render) and the blind 0500P2h (labels on a 2.215 um render: resampled to 2.4 um
# for Hecate 2.4, its map resized back). Objects -> (scroll prefix, render, render um).
H2_OBJS = {'0841': ('PHerc0841', '2.403um-0.22m-77keV-volume-20260319124803', 2.403),
           '0009B': ('PHerc0009B', '2.401um-0.35m-77keV-volume-20250820154339', 2.401),
           '0500P2h': ('PHerc0500P2', '2.215um-0.4m-111keV-volume-20250526151718', 2.215)}
H2_MODELS = ('hecate', 'readerv2', 'readerv2_bq', 'rv2G12k', 'rv2I24k', 'gp_I24k_bq', 'A6000')


def h2_items(objs):
    import inkch_eval as EV
    return [it for it in EV.items() if it['object'] in objs and (EV.item_dir(it) / 'human').exists()]


def stage_h2_fetch(objs=('0009B', '0500P2h')):
    import inkch_fetch as IF
    from concurrent.futures import ThreadPoolExecutor
    out = EXP / 'h2'
    rec = read_json(out / 'tiles.json') if (out / 'tiles.json').exists() else {}
    for it in h2_items(objs):
        prefix, sv, um = H2_OBJS[it['object']]
        ink, rev = h841_labels(it)
        tiles = h841_tiles(rev, ink)
        seg = it['segment']
        d = out / seg[:40] / 'sv'
        key = f'{prefix}/segments/{seg}/surface-volumes/{sv}.zarr/0/'
        IF.chunk_download(key + '.zarray', d / '.zarray')
        jobs = set()
        for y, x in tiles:
            for cy in range(max(0, y - H841_MARGIN) // 128, (y + H841_TILE + H841_MARGIN - 1) // 128 + 1):
                for cx in range(max(0, x - H841_MARGIN) // 128, (x + H841_TILE + H841_MARGIN - 1) // 128 + 1):
                    jobs.add((cy, cx))

        def one(j, d=d, key=key):
            try:
                IF.chunk_download(key + f'0/{j[0]}/{j[1]}', d / '0' / str(j[0]) / str(j[1]))
                return 1
            except FileNotFoundError:
                return 0
        t = time.time()
        with ThreadPoolExecutor(16) as ex:
            got = sum(ex.map(one, sorted(jobs)))
        if got < 0.9 * len(jobs):
            raise SystemExit(f'h2 {seg}: only {got} of {len(jobs)} chunks exist on the server')
        rec[seg] = dict(object=it['object'], um=um, tiles=tiles, chunks=len(jobs), fetched=got, reviewed=int(rev.sum()),
                        ink=int(ink.sum()))
        log(f"h2 {it['object']} {seg[:40]}: {got}/{len(jobs)} chunks for {len(tiles)} tiles ({time.time() - t:.0f} s); "
            f'reviewed {int(rev.sum()):,} ink {int(ink.sum()):,}')
        write_json(out / 'tiles.json', rec)


def resample_xyz(v, um_from, um_to):
    """(D, H, W) uint8 from um_from to um_to in all three axes: XY area (PIL BOX), Z linear (resample_96's rule)."""
    from PIL import Image
    f = um_from / um_to
    nz, ny, nx = v.shape
    oy, ox, oz = int(round(ny * f)), int(round(nx * f)), int(round(nz * f))
    xy = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(v[k])).resize((ox, oy), Image.BOX)) for k in range(nz)])
    zs = (np.arange(oz) + 0.5) / f - 0.5
    z0 = np.clip(np.floor(zs).astype(int), 0, nz - 1)
    z1 = np.clip(z0 + 1, 0, nz - 1)
    wt = np.clip(zs - z0, 0, 1)
    return np.stack([np.round((1 - wt[k]) * xy[z0[k]] + wt[k] * xy[z1[k]]).astype(np.uint8) for k in range(oz)])


def stage_h2_infer():
    """Hecate 2.4 on each tile (renders not at 2.4 um are resampled to it first, the map resized back); every stored
    suite prediction upsampled onto the same label-canvas px; AP / AUC per object and pooled; per-tile maps kept."""
    import cv2
    import tifffile
    import torch
    import zarr
    from huggingface_hub import hf_hub_download
    import inkch_eval as EV
    import hecate3d_probe as HP
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    HM = HP.hecate_module()
    m24 = HM.load_model(hf_hub_download('scrollprize/hecate', 'hecate_2.4um.pth', local_dir=str(EXP / 'models')), dev)
    out = EXP / 'h2'
    rec = read_json(out / 'tiles.json')
    acc = {}
    for it in h2_items(tuple({v['object'] for v in rec.values()})):
        seg = it['segment']
        if seg not in rec:
            continue
        r = rec[seg]
        obj = r['object']
        ink, rev = h841_labels(it)
        H, W = rev.shape
        z = zarr.open(str(out / seg[:40] / 'sv'), mode='r')
        stored = {}
        for m in H2_MODELS + ('hecate_std_suite',):
            p = EV.pred_path(it, m) if m != 'hecate_std_suite' else suite_dir(it) / 'pred_hec_std.tif'
            if p.exists():
                stored[m] = cv2.resize(tifffile.imread(str(p)), (W, H), interpolation=cv2.INTER_LINEAR)
        for y, x in r['tiles']:
            a0, b0 = max(0, y - H841_MARGIN), max(0, x - H841_MARGIN)
            a1, b1 = min(H, y + H841_TILE + H841_MARGIN), min(W, x + H841_TILE + H841_MARGIN)
            v = np.asarray(z[:, a0:a1, b0:b1])
            if (v > 0).mean() < 0.2:
                raise SystemExit(f'h2 {seg} tile ({y}, {x}): the fetched CT is {(v > 0).mean():.0%} non-zero')
            vin = v if abs(r['um'] / 2.4 - 1) < 0.02 else resample_xyz(v, r['um'], 2.4)
            o = np.zeros(vin.shape[1:], np.uint8)
            HM.predict(m24, vin, o, batch_size=8, precision='bf16' if dev.type == 'cuda' else 'fp32')
            if o.shape != v.shape[1:]:
                o = cv2.resize(o, (v.shape[2], v.shape[1]), interpolation=cv2.INTER_LINEAR)
            sl = (slice(y - a0, y - a0 + H841_TILE), slice(x - b0, x - b0 + H841_TILE))
            np.save(out / seg[:40] / f'hecate24_{y}_{x}.npy', o[sl])
            maps = {'hecate24': o[sl].astype(np.float32) / 255}
            for m, up in stored.items():
                maps[m] = up[y:y + H841_TILE, x:x + H841_TILE].astype(np.float32) / 255
            lab = np.full((H841_TILE, H841_TILE), -1, np.int8)
            r_, i_ = rev[y:y + H841_TILE, x:x + H841_TILE], ink[y:y + H841_TILE, x:x + H841_TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            for m, p in maps.items():
                Pp, Nn = hist_of(np.clip(p, 0, 1), lab)
                for key in (obj, 'pooled'):
                    a = acc.setdefault(key, {}).setdefault(m, [np.zeros(NBIN), np.zeros(NBIN)])
                    a[0] += Pp
                    a[1] += Nn
            log(f'h2 {obj} {seg[:24]} tile ({y}, {x}): ' + ' '.join(
                f'{m} {auc_hist(*hist_of(np.clip(p, 0, 1), lab)):.3f}' for m, p in maps.items()))
    res = {k: {m: dict(ap=float(ap_hist(*a)), auc=float(auc_hist(*a)), ink=int(a[0].sum()), bg=int(a[1].sum()))
               for m, a in d.items()} for k, d in acc.items()}
    write_json(EXP / 'results' / 'h2_scores.json', res)
    for k, d in res.items():
        log(f'h2 {k}: ' + json.dumps({m: (round(v['ap'], 3), round(v['auc'], 3)) for m, v in d.items()}))


# Cross-resolution control (09:50). Is Hecate 2.4's edge in the MODEL or in the DATA? Same human-labelled tiles as
# h841 / h2, every arm through one sampling path (64 planes on a 2.4 um grid centred on the render's middle plane):
#   h24_real   Hecate 2.4 on the real fine render;
#   h24_synth  Hecate 2.4 on the fine render area-averaged to 9.6 um and interpolated back (what resolution alone
#              takes away);
#   h24_lo     Hecate 2.4 on the REAL 9.x um render (the suite's sv.zarr: a separate scan) interpolated to 2.4 um
#              (what PHerc0211 / PHerc0343 could get today);
#   h96_* / g12k_*  Hecate 9.6 and G12k on the synthetic and the real coarse render.
# The coarse scan is moved onto the label canvas by a CT-to-CT registration (high-passed central slabs, integer
# shift, no labels and no models involved); the fine render is the labels' own canvas.
H2X_ARMS = ('h24_real', 'h24_synth', 'h24_lo', 'h96_synth', 'h96_lo', 'g12k_synth', 'g12k_lo')
H2X_PLANES = 64                                   # Hecate 2.4's depth: 64 planes of 2.4 um
H2X_RMAX = 64                                     # registration search radius, label-canvas px


def um_of(key):
    """The voxel size in a surface-volume key ('.../9.366um-1.2m-113keV-volume-...zarr' -> 9.366)."""
    return float(re.search(r'(?:^|/)([0-9.]+)um-', key).group(1))


def area_resample(v, f):
    """(D, H, W) area-resampled by f (<= 1) in all three axes (PIL BOX on float32): output px j averages the input
    span [j / f, (j + 1) / f), so its centre sits at input coordinate (j + 0.5) / f - 0.5. Returns float32."""
    from PIL import Image
    v = np.asarray(v, np.float32)
    nz, ny, nx = v.shape
    oz, oy, ox = (max(1, int(round(n * f))) for n in (nz, ny, nx))
    xy = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(v[k])).resize((ox, oy), Image.BOX)) for k in range(nz)])
    out = np.empty((oz, oy, ox), np.float32)
    for j in range(oy):
        out[:, j, :] = np.asarray(Image.fromarray(np.ascontiguousarray(xy[:, j, :])).resize((ox, oz), Image.BOX))
    return out


def sample_z(v, zs):
    """Linear interpolation of (D, H, W) along axis 0 at float plane coordinates zs (clamped to the stack)."""
    n = v.shape[0]
    zc = np.clip(np.asarray(zs, np.float64), 0, n - 1)
    z0 = np.floor(zc).astype(int)
    z1 = np.minimum(z0 + 1, n - 1)
    w = (zc - z0).astype(np.float32)
    v = np.asarray(v, np.float32)
    return np.stack([(1 - w[k]) * v[z0[k]] + w[k] * v[z1[k]] for k in range(len(zc))])


def sample_xy(v, ys, xs):
    """Bilinear sample of every (h, w) plane of v at the separable float px grid ys x xs (cv2.remap, replicated
    border). Returns float32 (D, len(ys), len(xs))."""
    import cv2
    my, mx = np.meshgrid(np.asarray(ys, np.float32), np.asarray(xs, np.float32), indexing='ij')
    v = np.asarray(v, np.float32)
    return np.stack([cv2.remap(np.ascontiguousarray(v[k]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                     for k in range(v.shape[0])])


def highpass(img, sigma=16.0):
    import cv2
    img = np.asarray(img, np.float32)
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def register_shift(fix, mov, r, coarse=4):
    """Integer (dy, dx) with fix[y, x] ~ mov[r + y + dy, r + x + dx], |dy|, |dx| <= r, by normalised cross-correlation:
    a coarse search on images reduced `coarse` times, then +-coarse at full resolution. mov is fix's frame padded by
    r on every side. Returns (dy, dx, ncc_best, ncc_at_zero)."""
    import cv2
    h, w = fix.shape
    assert mov.shape == (h + 2 * r, w + 2 * r)
    fs = cv2.resize(fix, (w // coarse, h // coarse), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mov, ((w + 2 * r) // coarse, (h + 2 * r) // coarse), interpolation=cv2.INTER_AREA)
    rc = r // coarse
    off = r - rc * coarse                       # coarse shift d compares mov rows coarse * (rc + d) = r + coarse * d - off
    hs, ws = fs.shape
    best = (-2.0, 0, 0)
    for dy in range(-rc, rc + 1):
        for dx in range(-rc, rc + 1):
            c = ncc(fs, ms[rc + dy:rc + dy + hs, rc + dx:rc + dx + ws])
            if c > best[0]:
                best = (c, dy * coarse - off, dx * coarse - off)
    c0, by, bx = best
    best = (-2.0, by, bx)
    for dy in range(max(-r, by - coarse), min(r, by + coarse) + 1):
        for dx in range(max(-r, bx - coarse), min(r, bx + coarse) + 1):
            c = ncc(fix, mov[r + dy:r + dy + h, r + dx:r + dx + w])
            if c > best[0]:
                best = (c, dy, dx)
    return best[1], best[2], best[0], ncc(fix, mov[r:r + h, r:r + w])


def h2x_sets():
    out = [('h841', it) for it in h841_items()]
    if (EXP / 'h2' / 'tiles.json').exists():
        out += [('h2', it) for it in h2_items(('0009B', '0500P2h'))]
    return out


def reg_key(seg, y, x):
    return f'{seg[:24]}_{y}_{x}'


def tile_registration(sub, it, y, x):
    """CT-to-CT shift (dy, dx) of the suite's coarse render onto the fine label canvas for one tile: the coarse
    content that belongs at label px c is found where the suite's plain scaling puts label px c + (dy, dx).
    High-passed central slabs (+-10 um of the fine render, +-5 um of the coarse), NCC, |shift| <= H2X_RMAX."""
    import zarr
    import inkch_eval as EV
    seg, obj = it['segment'], it['object']
    um_hi, um_lo = H2_OBJS[obj][2], um_of(it['sv'])
    zhi = zarr.open(str(EXP / sub / seg[:40] / ('sv24' if sub == 'h841' else 'sv')), mode='r')
    zlo = EV.open_sv(it)
    H, W = h841_labels(it)[1].shape
    Dh, Dl = zhi.shape[0], zlo.shape[0]
    sy, sx = H / zlo.shape[1], W / zlo.shape[2]
    M, R = H841_MARGIN, H2X_RMAX
    a0, b0 = max(0, y - M), max(0, x - M)
    a1, b1 = min(H, y + H841_TILE + M), min(W, x + H841_TILE + M)
    pad = R + 4 * max(sy, sx)
    r0 = max(0, int(np.floor((a0 - pad + 0.5) / sy - 0.5)) - 2)
    r1 = min(zlo.shape[1], int(np.ceil((a1 + pad + 0.5) / sy - 0.5)) + 3)
    c0 = max(0, int(np.floor((b0 - pad + 0.5) / sx - 0.5)) - 2)
    c1 = min(zlo.shape[2], int(np.ceil((b1 + pad + 0.5) / sx - 0.5)) + 3)
    k0, k1 = int(round((Dh - 1) / 2 - 10 / um_hi)), int(round((Dh - 1) / 2 + 10 / um_hi)) + 1
    fix = highpass(np.asarray(zhi[k0:k1, a0:a1, b0:b1], np.float32).mean(0))
    vlo = np.asarray(zlo[:, r0:r1, c0:c1])
    ey, ex = np.arange(a0 - R, a1 + R, dtype=np.float64), np.arange(b0 - R, b1 + R, dtype=np.float64)
    lo_mid = sample_z(vlo, (Dl - 1) / 2 + np.array([-5.0, 0.0, 5.0]) / um_lo).mean(0)
    mov = highpass(sample_xy(lo_mid[None], (ey + 0.5) / sy - 0.5 - r0, (ex + 0.5) / sx - 0.5 - c0)[0])
    dy, dx, cb, cz = register_shift(fix, mov, R)
    return dict(dy=int(dy), dx=int(dx), ncc=float(cb), ncc0=float(cz))


def registrations(recompute=False):
    p = EXP / 'results' / 'h2x_registration.json'
    regs = read_json(p) if p.exists() and not recompute else {}
    for sub, it in h2x_sets():
        rec = read_json(EXP / sub / 'tiles.json')
        for y, x in rec.get(it['segment'], {}).get('tiles', []):
            k = reg_key(it['segment'], y, x)
            if k not in regs:
                regs[k] = tile_registration(sub, it, y, x)
                log(f"registration {it['object']} {k}: ({regs[k]['dy']:+d}, {regs[k]['dx']:+d}) "
                    f"ncc {regs[k]['ncc0']:.3f} -> {regs[k]['ncc']:.3f}")
                write_json(p, regs)
    return regs


def shifted_tile(up, y, x, d):
    """The TILE x TILE crop of an upsampled canvas at (y + dy, x + dx), edge-replicated where it leaves the canvas."""
    H, W = up.shape
    ys = np.clip(np.arange(y + d['dy'], y + d['dy'] + H841_TILE), 0, H - 1)
    xs = np.clip(np.arange(x + d['dx'], x + d['dx'] + H841_TILE), 0, W - 1)
    return up[np.ix_(ys, xs)]


def stage_h2reg(models=('hecate', 'readerv2', 'readerv2_bq', 'rv2G12k', 'rv2I24k', 'gp_I24k_bq', 'A6000', 'C6000',
                        'cnx1b_06k_bq')):
    """Every stored 9.x um suite map re-scored on the hi-res tiles with the CT-to-CT registration (and unshifted, as
    before), beside Hecate 2.4's own-canvas map; then the paired bootstraps with registration."""
    import cv2
    import tifffile
    import inkch_eval as EV
    regs = registrations()
    acc = {}
    for sub, it in h2x_sets():
        rec = read_json(EXP / sub / 'tiles.json')
        seg, obj = it['segment'], it['object']
        if seg not in rec:
            continue
        ink, rev = h841_labels(it)
        H, W = rev.shape
        ups = {m: cv2.resize(tifffile.imread(str(EV.pred_path(it, m))), (W, H), interpolation=cv2.INTER_LINEAR)
               for m in models if EV.pred_path(it, m).exists()}
        for y, x in rec[seg]['tiles']:
            d = regs[reg_key(seg, y, x)]
            lab = np.full((H841_TILE, H841_TILE), -1, np.int8)
            r_, i_ = rev[y:y + H841_TILE, x:x + H841_TILE], ink[y:y + H841_TILE, x:x + H841_TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            maps = {'hecate24': np.load(EXP / sub / seg[:40] / f'hecate24_{y}_{x}.npy')}
            for m, up in ups.items():
                maps[m] = up[y:y + H841_TILE, x:x + H841_TILE]
                maps[m + '@reg'] = shifted_tile(up, y, x, d)
            for m, a8 in maps.items():
                Pp, Nn = hist_of(a8.astype(np.float32) / 255, lab)
                for key in (obj, 'pooled'):
                    a = acc.setdefault(key, {}).setdefault(m, [np.zeros(NBIN), np.zeros(NBIN)])
                    a[0] += Pp
                    a[1] += Nn
    res = {k: {m: dict(ap=float(ap_hist(*a)), auc=float(auc_hist(*a))) for m, a in dd.items()} for k, dd in acc.items()}
    write_json(EXP / 'results' / 'h2reg_scores.json', res)
    for k, dd in res.items():
        log(f'h2reg {k}: ' + json.dumps({m: (round(v['ap'], 3), round(v['auc'], 3)) for m, v in dd.items()}))
    stage_h841_boot(reg=regs, scroll='PHerc0841_human_reg')
    for obj in ('0009B', '0500P2h'):
        stage_h841_boot(sub='h2', items=h2_items((obj,)), scroll=f'{obj}_human_reg', reg=regs)


def stage_h2x():
    import cv2
    import torch
    import zarr
    from huggingface_hub import hf_hub_download
    import inkch_eval as EV
    import hecate3d_probe as HP
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prec = 'bf16' if dev.type == 'cuda' else 'fp32'
    HM = HP.hecate_module()
    m24 = HM.load_model(hf_hub_download('scrollprize/hecate', 'hecate_2.4um.pth', local_dir=str(EXP / 'models')), dev)
    m96, _ = hecate(dev)                                  # (model, hecate module)
    g12 = koine('g12k', dev)
    out = EXP / 'h2x'
    out.mkdir(exist_ok=True)
    acc, regs, M, R = {}, {}, H841_MARGIN, H2X_RMAX
    known = registrations()

    def h24(vol):                                         # (64, h, w) uint8 on the 2.4 um grid -> map
        o = np.zeros(vol.shape[1:], np.uint8)
        HM.predict(m24, vol, o, batch_size=8, precision=prec)
        return o.astype(np.float32) / 255

    def u8(a):
        return np.clip(np.round(a), 0, 255).astype(np.uint8)

    def koine21(v):                                       # the 21 planes centred on the render's middle (bq_windows)
        d = v.shape[0]
        s = min(max(0, d // 2 - 10), d - 21)
        return koine_map(g12, np.ascontiguousarray(np.asarray(v)[s:s + 21]), dev)

    for sub, it in h2x_sets():
        rec = read_json(EXP / sub / 'tiles.json')
        seg, obj = it['segment'], it['object']
        if seg not in rec:
            continue
        um_hi, um_lo = H2_OBJS[obj][2], um_of(it['sv'])
        ink, rev = h841_labels(it)
        H, W = rev.shape
        zhi = zarr.open(str(EXP / sub / seg[:40] / ('sv24' if sub == 'h841' else 'sv')), mode='r')
        zlo = EV.open_sv(it)
        Dh, Dl = zhi.shape[0], zlo.shape[0]
        sy, sx = H / zlo.shape[1], W / zlo.shape[2]           # label px per coarse px (the suite's resize rule)
        g = 1.0 if abs(um_hi / 2.4 - 1) < 0.02 else um_hi / 2.4
        offs = (np.arange(H2X_PLANES) - H2X_PLANES // 2) * 2.4     # um from the render's middle plane, which sits
        #                                                     at index 32 as in hecate.predict (D // 2 - 32 ...)
        for y, x in rec[seg]['tiles']:
            t0 = time.time()
            a0, b0 = max(0, y - M), max(0, x - M)
            a1, b1 = min(H, y + H841_TILE + M), min(W, x + H841_TILE + M)
            hh, ww = int(round((a1 - a0) * g)), int(round((b1 - b0) * g))
            cy = a0 + (np.arange(hh) + 0.5) / g - 0.5                      # label coordinates of the 2.4 um grid
            cx = b0 + (np.arange(ww) + 0.5) / g - 0.5
            ly, lx = np.arange(a0, a1, dtype=np.float64), np.arange(b0, b1, dtype=np.float64)
            vhi = np.asarray(zhi[:, a0:a1, b0:b1])
            if (vhi > 0).mean() < 0.2:
                raise SystemExit(f'h2x {seg} tile ({y}, {x}): the fine CT is {(vhi > 0).mean():.0%} non-zero')
            maps = {}
            # real fine render
            zh = (Dh - 1) / 2 + offs / um_hi
            maps['h24_real'] = h24(u8(sample_xy(sample_z(vhi, zh), cy - a0, cx - b0)))
            # synthetic coarse render: area-average to 9.6 um, then back
            f = um_hi / 9.6
            syn = area_resample(vhi, f)
            zs_syn = ((Dh - 1) / 2 + offs / um_hi + 0.5) * f - 0.5
            maps['h24_synth'] = h24(u8(sample_xy(sample_z(syn, zs_syn), (cy - a0 + 0.5) * f - 0.5,
                                                 (cx - b0 + 0.5) * f - 0.5)))
            syn8 = u8(syn)
            p96, _ = hecate_map(m96, HM, syn8, 9.6, dev, native=True)
            maps['h96_synth'] = sample_xy(p96[None], (ly - a0 + 0.5) * f - 0.5, (lx - b0 + 0.5) * f - 0.5)[0]
            maps['g12k_synth'] = sample_xy(koine21(syn8)[None], (ly - a0 + 0.5) * f - 0.5, (lx - b0 + 0.5) * f - 0.5)[0]
            # real coarse render: crop, register onto the fine render, then sample
            pad = R + 4 * max(sy, sx)
            r0 = max(0, int(np.floor((a0 - pad + 0.5) / sy - 0.5)) - 2)
            r1 = min(zlo.shape[1], int(np.ceil((a1 + pad + 0.5) / sy - 0.5)) + 3)
            c0 = max(0, int(np.floor((b0 - pad + 0.5) / sx - 0.5)) - 2)
            c1 = min(zlo.shape[2], int(np.ceil((b1 + pad + 0.5) / sx - 0.5)) + 3)
            vlo = np.asarray(zlo[:, r0:r1, c0:c1])
            rg = known.get(reg_key(seg, y, x)) or tile_registration(sub, it, y, x)
            dy, dx, cb, cz = rg['dy'], rg['dx'], rg['ncc'], rg['ncc0']
            regs[reg_key(seg, y, x)] = rg
            ys_lo = (cy + dy + 0.5) / sy - 0.5 - r0
            xs_lo = (cx + dx + 0.5) / sx - 0.5 - c0
            zl = (Dl - 1) / 2 + offs / um_lo
            maps['h24_lo'] = h24(u8(sample_xy(sample_z(vlo, zl), ys_lo, xs_lo)))
            p96, _ = hecate_map(m96, HM, vlo, um_lo, dev)
            lys, lxs = (ly + dy + 0.5) / sy - 0.5 - r0, (lx + dx + 0.5) / sx - 0.5 - c0
            maps['h96_lo'] = sample_xy(p96[None], lys, lxs)[0]
            maps['g12k_lo'] = sample_xy(koine21(vlo)[None], lys, lxs)[0]
            if g != 1.0:                                   # 2.4 um maps back onto the label canvas
                for k in ('h24_real', 'h24_synth', 'h24_lo'):
                    maps[k] = cv2.resize(maps[k], (b1 - b0, a1 - a0), interpolation=cv2.INTER_LINEAR)
            lab = np.full((H841_TILE, H841_TILE), -1, np.int8)
            r_, i_ = rev[y:y + H841_TILE, x:x + H841_TILE], ink[y:y + H841_TILE, x:x + H841_TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            sl = (slice(y - a0, y - a0 + H841_TILE), slice(x - b0, x - b0 + H841_TILE))
            line = []
            for m in H2X_ARMS:
                p = np.clip(maps[m][sl], 0, 1)
                np.save(out / f'{seg[:24]}_{y}_{x}_{m}.npy', np.round(p * 255).astype(np.uint8))
                Pp, Nn = hist_of(p, lab)
                for key in (obj, 'pooled'):
                    a = acc.setdefault(key, {}).setdefault(m, [np.zeros(NBIN), np.zeros(NBIN)])
                    a[0] += Pp
                    a[1] += Nn
                line.append(f'{m} {auc_hist(Pp, Nn):.3f}')
            log(f'h2x {obj} {seg[:24]} ({y}, {x}) reg ({dy:+d}, {dx:+d}) ncc {cz:.3f}->{cb:.3f}: ' + ' '.join(line)
                + f' ({time.time() - t0:.0f} s)')
    res = {k: {m: dict(ap=float(ap_hist(*a)), auc=float(auc_hist(*a)), ink=int(a[0].sum()), bg=int(a[1].sum()))
               for m, a in d.items()} for k, d in acc.items()}
    write_json(EXP / 'results' / 'h2x_scores.json', dict(scores=res, registration=regs))
    for k, d in res.items():
        log(f'h2x {k}: ' + json.dumps({m: (round(v['ap'], 3), round(v['auc'], 3)) for m, v in d.items()}))


def upsample_window(ct, um, planes=H2X_PLANES, keep=None):
    """A (D, h, w) render at `um` -> (planes, H, W) uint8 on a 2.4 um grid (H = round(h * um / 2.4)): planes centred
    on the render's middle plane ((D - 1) / 2) as in h2x, linear in z, bilinear in xy (pixel-centre rule). keep (h, w)
    bool: coarse px whose CT is kept; the rest is zeroed, so hecate.predict skips patches that see none of it."""
    import cv2
    F = um / 2.4
    D, h, w = ct.shape
    Hf, Wf = int(round(h * F)), int(round(w * F))
    my, mx = np.meshgrid(((np.arange(Hf) + 0.5) / F - 0.5).astype(np.float32),
                         ((np.arange(Wf) + 0.5) / F - 0.5).astype(np.float32), indexing='ij')
    zc = np.clip((D - 1) / 2 + (np.arange(planes) - planes // 2) * 2.4 / um, 0, D - 1)
    z0 = np.floor(zc).astype(int)
    z1 = np.minimum(z0 + 1, D - 1)
    wz = (zc - z0).astype(np.float32)
    ctf = np.asarray(ct, np.float32)
    if keep is not None:
        ctf = ctf * keep[None]
    vol = np.zeros((planes, Hf, Wf), np.uint8)
    for k in range(planes):
        plane = np.ascontiguousarray((1 - wz[k]) * ctf[z0[k]] + wz[k] * ctf[z1[k]])
        vol[k] = np.clip(np.round(cv2.remap(plane, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)),
                         0, 255).astype(np.uint8)
    return vol, F


def stage_hec24up(tags=('hec24up', 'hec24up_rev')):
    """Hecate 2.4 on every TEST window interpolated to 2.4 um (upsample_window; CT kept within 80 coarse px of a
    label), its map area-averaged back onto the window; _rev = hecate.predict's reversed-layer control. Resumes;
    scores at the end. HRI_SCROLLS limits the scrolls."""
    import cv2
    import torch
    from huggingface_hub import hf_hub_download
    import hecate3d_probe as HP
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    HM = HP.hecate_module()
    m24 = HM.load_model(hf_hub_download('scrollprize/hecate', 'hecate_2.4um.pth', local_dir=str(EXP / 'models')), dev)
    scrolls = [x for x in os.environ.get('HRI_SCROLLS', '').split(',') if x]
    tests = [w for w in plan()['windows'] if w['role'] == 'test' and (not scrolls or w['scroll'] in scrolls)]
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (161, 161))
    for tag in tags:
        for w in tests:
            if map_path(tag, w['id']).exists():
                continue
            t = time.time()
            ct, lab = load_win(w)
            keep = cv2.dilate((lab >= 0).astype(np.uint8), kern) > 0
            vol, F = upsample_window(ct, w['um'], keep=keep)
            o = np.zeros(vol.shape[1:], np.uint8)
            HM.predict(m24, vol, o, reverse=tag.endswith('_rev'), batch_size=8,
                       precision='bf16' if dev.type == 'cuda' else 'fp32')
            del vol
            p = cv2.resize(o.astype(np.float32) / 255, (ct.shape[2], ct.shape[1]), interpolation=cv2.INTER_AREA)
            save_map(tag, w['id'], p)
            log(f'{tag} {w["id"]} {tuple(ct.shape)} x{F:.2f} ({keep.mean():.0%} kept) {time.time() - t:.0f} s')
    score_all()


# Teacher-label registration (12:30). reader-v2's teacher labels are the team's 2.4 um canon maps resized onto the
# native render's canvas (inkch_eval.map_on_canvas). The two renders' canvases differ by a CT-measured offset of
# ~70 um per axis, so every teacher label lands that far off the native CT it labels. teacher_reg measures the
# offset of every teacher segment of the inkcx corpus plan (fine render level 2 vs the native render, plain scaling,
# NCC of high-passed central slabs) -> results/teacher_registration.json, in NATIVE px: the native CT feature that
# belongs at label px c sits at c + (dy, dx).
TREG_N, TREG_R = 512, 24                          # region side and search radius, fine level-2 px


def fine_render_key(ch):
    """The fine render a teacher map was computed on, from the map's file name (None if it cannot be derived)."""
    m = re.search(r'-([0-9.]+um-[0-9.]+m-[0-9]+keV-volume-[0-9]+)-', ch['map'].split('/')[-1])
    if not m:
        return None
    return ch['map'].split('/ink-detection/')[0] + f'/surface-volumes/{m.group(1)}.zarr'


def teacher_offset(ch, scratch, level=2, fy=0.5, fx=0.5, zl=None):
    """zl: the native render's level-0 array when it is not the challenger's (corpus v2's paired segments,
    inkcx_paired.py); default inkch_eval.open_sv of the challenger item."""
    import urllib.request
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    import inkch_eval as EV
    url = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
    key = fine_render_key(ch)
    if key is None:
        return dict(error='no fine render in the map name')
    try:
        m0 = json.loads(urllib.request.urlopen(f'{url}{key}/0/.zarray').read())
        ml = json.loads(urllib.request.urlopen(f'{url}{key}/{level}/.zarray').read())
    except Exception as e:                                 # noqa: BLE001
        return dict(error=f'fine render unavailable: {e}')
    zl = zl if zl is not None else EV.open_sv(dict(object=ch['object'], segment=ch['segment']))
    Dn, Hn, Wn = zl.shape
    Df, Hf, Wf = ml['shape']
    sy, sx = m0['shape'][1] / Hn, m0['shape'][2] / Wn
    f = 2 ** level
    n, r = TREG_N, TREG_R
    y0, x0 = int(Hf * fy) - n // 2, int(Wf * fx) - n // 2
    ca, cb = (y0 - r) // 128, (x0 - r) // 128
    need = [(a, b) for a in range(ca, (y0 + n + r) // 128 + 1) for b in range(cb, (x0 + n + r) // 128 + 1)]
    loc = Path(scratch) / ch['segment'][:40] / f'L{level}'
    loc.mkdir(parents=True, exist_ok=True)

    def one(ab):
        p = loc / f'{ab[0]}_{ab[1]}'
        if not p.exists():
            try:
                p.write_bytes(urllib.request.urlopen(f'{url}{key}/{level}/0/{ab[0]}/{ab[1]}').read())
            except Exception:                              # noqa: BLE001
                return None
        return ab
    with ThreadPoolExecutor(16) as ex:
        got = [g for g in ex.map(one, need) if g]
    vol = np.zeros((Df, ((y0 + n + r) // 128 + 1 - ca) * 128, ((x0 + n + r) // 128 + 1 - cb) * 128), np.uint8)
    for a, b in got:
        vol[:, (a - ca) * 128:(a - ca + 1) * 128, (b - cb) * 128:(b - cb + 1) * 128] = \
            np.frombuffer((loc / f'{a}_{b}').read_bytes(), np.uint8).reshape(Df, 128, 128)
    fine = vol[:, y0 - ca * 128:y0 - ca * 128 + n, x0 - cb * 128:x0 - cb * 128 + n].astype(np.float32)
    if (fine[Df // 2] > 0).mean() < 0.5:
        return dict(error='region mostly empty', fy=fy, fx=fx)
    fix = highpass(fine[Df // 2 - 4:Df // 2 + 5].mean(0), 8.0)
    ey, ex = np.arange(y0 - r, y0 + n + r), np.arange(x0 - r, x0 + n + r)
    ny_, nx_ = (f * ey + (f - 1) / 2 + 0.5) / sy - 0.5, (f * ex + (f - 1) / 2 + 0.5) / sx - 0.5
    r0, c0 = max(0, int(ny_.min()) - 2), max(0, int(nx_.min()) - 2)
    nat = np.asarray(zl[:, r0:int(ny_.max()) + 3, c0:int(nx_.max()) + 3]).astype(np.float32)
    mid = sample_z(nat, (Dn - 1) / 2 + np.array([-5.0, 0, 5.0]) / um_of(ch['sv'])).mean(0)
    mov = highpass(sample_xy(mid[None], ny_ - r0, nx_ - c0)[0], 8.0)
    dy, dx, c, c0_ = register_shift(fix, mov, r)
    # fine level-L px -> native px: one fine level-L px = f level-0 px = f / s native px
    return dict(dy=float(dy * f / sy), dx=float(dx * f / sx), dy_L=int(dy), dx_L=int(dx), level=level,
                um_native=um_of(ch['sv']), ncc=float(c), ncc0=float(c0_), fy=fy, fx=fx)


def stage_teacher_reg(plan_path='C:/vesuvius_data/inkcx_20261012/data/plan.json'):
    pl = read_json(Path(plan_path))
    items = pl.get('items', pl.get('segments', [])) if isinstance(pl, dict) else pl
    teach = [i for i in items if i.get('kind') == 'teacher']
    out_p = EXP / 'results' / 'teacher_registration.json'
    res = read_json(out_p) if out_p.exists() else {}
    scratch = CACHE / 'teacher_reg'
    for i in teach:
        ch = i['ch_item']
        if i['name'] in res:
            continue
        t = time.time()
        r = teacher_offset(ch, scratch)
        if 'error' in r and r['error'] == 'region mostly empty':
            for fy, fx in ((0.35, 0.4), (0.65, 0.6), (0.3, 0.7), (0.7, 0.3)):
                r = teacher_offset(ch, scratch, fy=fy, fx=fx)
                if 'error' not in r:
                    break
        r.update(scroll=i['scroll'], segment=ch['segment'])
        res[i['name']] = r
        write_json(out_p, res)
        log(f"teacher_reg {i['name'][:48]}: " + (r['error'] if 'error' in r else
            f"({r['dy']:+.1f}, {r['dx']:+.1f}) native px, ncc {r['ncc0']:.3f} -> {r['ncc']:.3f}") + f' ({time.time() - t:.0f} s)')
    by = {}
    for r in res.values():
        if 'error' not in r and r['ncc'] > 0.3:
            by.setdefault(r['scroll'], []).append((r['dy'], r['dx']))
    for s, v in sorted(by.items()):
        v = np.array(v)
        log(f'teacher_reg {s}: n {len(v)} median ({np.median(v[:, 0]):+.1f}, {np.median(v[:, 1]):+.1f}) native px, '
            f'IQR dy {np.percentile(v[:, 0], 25):+.1f}..{np.percentile(v[:, 0], 75):+.1f} dx '
            f'{np.percentile(v[:, 1], 25):+.1f}..{np.percentile(v[:, 1], 75):+.1f}')


def stage_h2x_arms(arms=('rv2c4k', 'rv2c4kreg')):
    """Corpus arms (rv2dh_corpus checkpoints) on the h2x tiles' REAL coarse scan, read at the CT-registered position
    like g12k_lo (koine bq path on the 21 central planes): AP / AUC per object and pooled, and paired bootstraps of
    every arm against g12k_lo and of the arms against each other (scroll 'h2x_<object>')."""
    import torch
    import zarr
    import readerv2_annotate as RA
    import inkch_eval as EV
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    regs = registrations()
    models = {}
    for arm in arms:
        st = torch.load(CACHE / 'rv2dh' / arm / 'model.pth', map_location='cpu', weights_only=False)
        base, _, _ = RA.F.load_model(KOINE['g12k'], dev)
        base.model.load_state_dict(st['model'], strict=True)
        base.eval()
        models[arm] = base
    M = H841_MARGIN
    for sub, it in h2x_sets():
        rec = read_json(EXP / sub / 'tiles.json')
        seg = it['segment']
        if seg not in rec:
            continue
        H, W = h841_labels(it)[1].shape
        zlo = EV.open_sv(it)
        Dl = zlo.shape[0]
        sy, sx = H / zlo.shape[1], W / zlo.shape[2]
        for y, x in rec[seg]['tiles']:
            if all((EXP / 'h2x' / f'{seg[:24]}_{y}_{x}_{arm}_lo.npy').exists() for arm in arms):
                continue
            d = regs[reg_key(seg, y, x)]
            a0, b0 = max(0, y - M), max(0, x - M)
            a1, b1 = min(H, y + H841_TILE + M), min(W, x + H841_TILE + M)
            pad = H2X_RMAX + 4 * max(sy, sx)
            r0 = max(0, int(np.floor((a0 - pad + 0.5) / sy - 0.5)) - 2)
            r1 = min(zlo.shape[1], int(np.ceil((a1 + pad + 0.5) / sy - 0.5)) + 3)
            c0 = max(0, int(np.floor((b0 - pad + 0.5) / sx - 0.5)) - 2)
            c1 = min(zlo.shape[2], int(np.ceil((b1 + pad + 0.5) / sx - 0.5)) + 3)
            vlo = np.asarray(zlo[:, r0:r1, c0:c1])
            s = min(max(0, Dl // 2 - 10), Dl - 21)
            v21 = np.ascontiguousarray(vlo[s:s + 21])
            ly = np.arange(y, y + H841_TILE, dtype=np.float64)
            lx = np.arange(x, x + H841_TILE, dtype=np.float64)
            lys, lxs = (ly + d['dy'] + 0.5) / sy - 0.5 - r0, (lx + d['dx'] + 0.5) / sx - 0.5 - c0
            for arm, model in models.items():
                p = sample_xy(koine_map(model, v21, dev)[None], lys, lxs)[0]
                np.save(EXP / 'h2x' / f'{seg[:24]}_{y}_{x}_{arm}_lo.npy', np.round(np.clip(p, 0, 1) * 255).astype(np.uint8))
            log(f'h2x_arms {seg[:24]} ({y}, {x}) done')
    global H2X_ARMS
    H2X_ARMS = H2X_ARMS + tuple(f'{a}_lo' for a in arms)
    pairs = tuple(('g12k_lo', f'{a}_lo') for a in arms) + tuple(
        (f'{arms[i]}_lo', f'{arms[j]}_lo') for i in range(len(arms)) for j in range(i + 1, len(arms)))
    stage_h2x_boot(pairs)


H2X_PAIRS = (('h24_real', 'h96_synth'), ('g12k_synth', 'h96_synth'), ('g12k_lo', 'h96_lo'), ('h96_lo', 'h96_synth'),
             ('g12k_lo', 'g12k_synth'), ('h24_synth', 'h96_synth'), ('g12k_lo', 'h24_real'))


def stage_h2x_boot(pairs=H2X_PAIRS, reps=REPS):
    """Paired 512 px block bootstraps between h2x arms (saved tile maps), pooled over the 15 tiles and per object;
    rows go to results/bootstrap.json with scroll 'h2x_<object>' / 'h2x_pooled'."""
    rec_sets = {}
    blocks, objs = {}, []
    for sub, it in h2x_sets():
        rec = rec_sets.setdefault(sub, read_json(EXP / sub / 'tiles.json'))
        seg, obj = it['segment'], it['object']
        if seg not in rec:
            continue
        ink, rev = h841_labels(it)
        for y, x in rec[seg]['tiles']:
            lab = np.full((H841_TILE, H841_TILE), -1, np.int8)
            r_, i_ = rev[y:y + H841_TILE, x:x + H841_TILE], ink[y:y + H841_TILE, x:x + H841_TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            for m in H2X_ARMS:
                p = np.load(EXP / 'h2x' / f'{seg[:24]}_{y}_{x}_{m}.npy').astype(np.float32) / 255
                bh = block_hists(p, lab, None)
                blocks.setdefault(m, []).append(bh)
            objs += [obj] * len(bh)
    B = {m: np.concatenate(v) for m, v in blocks.items()}
    objs = np.array(objs)
    res = []
    for scope in ('pooled', '0841', '0009B', '0500P2h'):
        sel = np.ones(len(objs), bool) if scope == 'pooled' else objs == scope
        n = int(sel.sum())
        if n == 0:
            continue
        rng = np.random.default_rng(0)
        wts = rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(np.float64)
        for ref, chal in pairs:
            A, C2 = B[ref][sel], B[chal][sel]
            a1 = np.array([ap_hist(*h) for h in zip(wts @ A[:, 0], wts @ A[:, 1])])
            a2 = np.array([ap_hist(*h) for h in zip(wts @ C2[:, 0], wts @ C2[:, 1])])
            u1 = np.array([auc_hist(*h) for h in zip(wts @ A[:, 0], wts @ A[:, 1])])
            u2 = np.array([auc_hist(*h) for h in zip(wts @ C2[:, 0], wts @ C2[:, 1])])
            fa = (float(ap_hist(A[:, 0].sum(0), A[:, 1].sum(0))), float(auc_hist(A[:, 0].sum(0), A[:, 1].sum(0))))
            fc = (float(ap_hist(C2[:, 0].sum(0), C2[:, 1].sum(0))), float(auc_hist(C2[:, 0].sum(0), C2[:, 1].sum(0))))
            r = dict(ref=ref, chal=chal, scroll=f'h2x_{scope}', blocks=n, ap_ref=fa[0], ap_chal=fc[0], d_ap=fc[0] - fa[0],
                     d_ap_ci=[float(np.percentile(a2 - a1, 2.5)), float(np.percentile(a2 - a1, 97.5))],
                     auc_ref=fa[1], auc_chal=fc[1], d_auc=fc[1] - fa[1],
                     d_auc_ci=[float(np.percentile(u2 - u1, 2.5)), float(np.percentile(u2 - u1, 97.5))])
            res.append(r)
            log(f"h2x {scope}: {chal} vs {ref}: AP {fc[0]:.3f} vs {fa[0]:.3f} d {r['d_ap']:+.4f} "
                f"[{r['d_ap_ci'][0]:+.4f}, {r['d_ap_ci'][1]:+.4f}] | AUC d {r['d_auc']:+.4f} "
                f"[{r['d_auc_ci'][0]:+.4f}, {r['d_auc_ci'][1]:+.4f}]")
    prev = read_json(EXP / 'results' / 'bootstrap.json') if (EXP / 'results' / 'bootstrap.json').exists() else []
    keyf = lambda r: (r['ref'], r['chal'], r['scroll'])  # noqa: E731
    merged = {keyf(r): r for r in prev}
    merged.update({keyf(r): r for r in res})
    write_json(EXP / 'results' / 'bootstrap.json', list(merged.values()))


def h2x_selftest():
    """The cross-resolution sampling: area-average centres, interpolation back, registration sign."""
    import cv2
    ramp = np.broadcast_to(np.arange(64, dtype=np.float32)[None, None, :], (24, 40, 64)).copy()
    a = area_resample(ramp, 0.25)
    assert a.shape == (6, 10, 16), a.shape
    assert np.allclose(a[0, 0], (np.arange(16) + 0.5) / 0.25 - 0.5, atol=1e-3)      # BOX centre rule
    back = sample_xy(a[:1], np.arange(40) * 0.25 + 0.125 - 0.5, (np.arange(64) + 0.5) * 0.25 - 0.5)[0]
    assert np.abs(back[:, 4:-4] - np.arange(64)[None, 4:-4]).max() < 1e-3           # linear back = exact inside
    zr = np.broadcast_to(np.arange(8, dtype=np.float32)[:, None, None], (8, 3, 3))
    assert np.allclose(sample_z(zr, [0.5, 3.25, -1, 9])[:, 0, 0], [0.5, 3.25, 0, 7])
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur(rng.normal(size=(360, 360)).astype(np.float32), (0, 0), 3)
    fix = img[80:280, 80:280]
    for r in (30, 32):
        for dy, dx in ((7, -12), (-25, 3), (0, 0)):
            mov = img[80 - r - dy:280 + r - dy, 80 - r - dx:280 + r - dx]   # fix[y, x] == mov[r + y + dy, r + x + dx]
            gy, gx, c, _ = register_shift(fix, mov, r)
            assert (gy, gx) == (dy, dx) and c > 0.99, (r, dy, dx, gy, gx, c)
    assert um_of('PHerc0841/segments/x/surface-volumes/9.366um-1.2m-113keV-volume-1.zarr') == 9.366
    # upsample_window: x ramp -> fine px value = its coarse coordinate (exact inside); planes centred on the middle
    D, h, w = 21, 30, 40
    ct = np.broadcast_to((np.arange(w, dtype=np.float32) * 5)[None, None, :], (D, h, w)).copy()
    ct[10] += 0                                       # the middle plane of 21
    vol, F = upsample_window(ct, 9.6, planes=8)
    assert F == 4.0 and vol.shape == (8, 120, 160), vol.shape
    xc = (np.arange(160) + 0.5) / 4 - 0.5
    assert np.abs(vol[0, 5, 8:-8].astype(np.float32) - np.round(xc[8:-8] * 5)).max() <= 1
    zr = np.broadcast_to(np.arange(D, dtype=np.float32)[:, None, None] * 10, (D, 4, 4)).copy()
    vz, _ = upsample_window(zr, 9.6, planes=8)       # plane k sits (k - 4) * 2.4 um from plane 10 = 10 + (k - 4) / 4
    assert np.allclose(vz[:, 2, 2], np.round((10 + (np.arange(8) - 4) / 4) * 10), atol=1), vz[:, 2, 2]
    keep = np.zeros((h, w), bool)
    keep[:, :10] = True
    vk, _ = upsample_window(ct + 1, 9.6, planes=4, keep=keep)
    assert vk[:, :, 60:].max() == 0 and vk[:, :, :30].min() > 0
    # shift_seg_labels: a label at c lands at c + (dy, dx); papyrus-limited supervision; indices rebuilt

    class _S:
        pass
    sg = _S()
    sg.ink = np.zeros((20, 30), bool)
    sg.sup = np.zeros((20, 30), bool)
    sg.ink[10, 15] = sg.sup[10, 15] = sg.sup[12, 3] = True
    sg.vol = np.ones((5, 20, 30), np.uint8)
    sg.vol[2, 5, 1] = 0
    sg.D, sg.tiles = 5, None
    sg.finish = lambda st=1: setattr(sg, 'n_sup', int(sg.sup.sum()))
    shift_seg_labels(sg, -7, -2)
    assert sg.ink[3, 13] and sg.ink.sum() == 1 and not sg.sup[5, 1] and sg.n_sup == 1


def h841_panel(S=1024):
    """One strip per PHerc0841 segment (its ink-densest tile, centre S x S at 2.403 um): CT (max of the 9 central
    planes) | human labels | Hecate 2.4 | Hecate 9.6 | G12k | I24k -- each map on its own 1-99.5% stretch."""
    import cv2
    import tifffile
    import zarr
    from PIL import Image, ImageDraw
    import inkch_eval as EV
    out = EXP / 'h841'
    rec = read_json(out / 'tiles.json')
    rows = []
    for it in h841_items():
        seg = it['segment']
        ink, rev = h841_labels(it)
        H, W = rev.shape
        y, x = rec[seg]['tiles'][0]
        o = (H841_TILE - S) // 2
        z = zarr.open(str(out / seg[:40] / 'sv24'), mode='r')
        ct = np.asarray(z[50:59, y + o:y + o + S, x + o:x + o + S]).max(0).astype(np.float32)
        lab = np.where(ink[y + o:y + o + S, x + o:x + o + S], 1.0, np.where(rev[y + o:y + o + S, x + o:x + o + S], 0.3, 0.0))
        maps = [('CT 2.4 um', ct), ('human labels', lab),
                ('Hecate 2.4', np.load(out / seg[:40] / f'hecate24_{y}_{x}.npy')[o:o + S, o:o + S].astype(np.float32))]
        for m, nm in (('hecate', 'Hecate 9.6'), ('rv2G12k', 'G12k'), ('gp_I24k_bq', 'I24k')):
            arr = tifffile.imread(str(EV.pred_path(it, m)))
            up = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)[y + o:y + o + S, x + o:x + o + S]
            maps.append((nm, up.astype(np.float32)))
        tiles = []
        for nm, a in maps:
            v = a[a > 0] if (a > 0).any() else a.ravel()
            lo, hi = np.percentile(v, [1, 99.5])
            im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)).resize((S // 2, S // 2), Image.LANCZOS)
            c = Image.new('L', (S // 2, S // 2 + 18), 0)
            c.paste(im, (0, 18))
            ImageDraw.Draw(c).text((4, 3), f'{nm} ({seg[:14]})', fill=255)
            tiles.append(c)
        row = Image.new('L', (len(tiles) * (S // 2 + 4), S // 2 + 18), 90)
        for i, t in enumerate(tiles):
            row.paste(t, (i * (S // 2 + 4), 0))
        rows.append(row)
    canvas = Image.new('L', (rows[0].width, sum(r.height + 4 for r in rows)), 90)
    yy = 0
    for r in rows:
        canvas.paste(r, (0, yy))
        yy += r.height + 4
    canvas.save(out / 'h841_panel.png', optimize=True)
    return canvas


def stage_h841_boot(refs=('gp_I24k_bq', 'rv2G12k', 'hecate', 'readerv2_bq'), reps=REPS, sub='h841', items=None,
                    scroll='PHerc0841_human', reg=None):
    """Paired 512 px block bootstrap of Hecate 2.4 against each reference on the hi-res tiles (CPU); sub / items /
    scroll select the PHerc0841 set (h841) or one object of the 0009B / 0500P2h set (h2). reg = the CT-to-CT
    registrations (registrations()): each 9.x um map is then read at label px + (dy, dx) of its tile."""
    import cv2
    import tifffile
    import inkch_eval as EV
    out = EXP / sub
    rec = read_json(out / 'tiles.json')
    refs = tuple(refs)
    its = items if items is not None else h841_items()
    refs = tuple(m for m in refs if all(EV.pred_path(it, m).exists() for it in its))
    blocks = {m: [] for m in ('hecate24',) + refs}
    for it in its:
        seg = it['segment']
        ink, rev = h841_labels(it)
        H, W = rev.shape
        stored = {m: tifffile.imread(str(EV.pred_path(it, m))) for m in refs}
        for y, x in rec[seg]['tiles']:
            lab = np.full((H841_TILE, H841_TILE), -1, np.int8)
            r_, i_ = rev[y:y + H841_TILE, x:x + H841_TILE], ink[y:y + H841_TILE, x:x + H841_TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            blocks['hecate24'].append(block_hists(np.load(out / seg[:40] / f'hecate24_{y}_{x}.npy').astype(np.float32) / 255,
                                                  lab, None))
            for m, arr in stored.items():
                up = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
                up = shifted_tile(up, y, x, reg[reg_key(seg, y, x)]) if reg else up[y:y + H841_TILE, x:x + H841_TILE]
                blocks[m].append(block_hists(up.astype(np.float32) / 255, lab, None))
    B = {m: np.concatenate(v) for m, v in blocks.items()}
    rng = np.random.default_rng(0)
    n = len(B['hecate24'])
    wts = rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(np.float64)
    res = []
    for ref in refs:
        A, C2 = B[ref], B['hecate24']
        stat = lambda X: (ap_hist(wts @ X[:, 0], wts @ X[:, 1]), auc_hist(wts @ X[:, 0], wts @ X[:, 1]))  # noqa: E731
        (a1, u1), (a2, u2) = stat(A), stat(C2)
        full = lambda X: (float(ap_hist(X[:, 0].sum(0), X[:, 1].sum(0))), float(auc_hist(X[:, 0].sum(0), X[:, 1].sum(0))))  # noqa: E731
        fa, fc = full(A), full(C2)
        r = dict(ref=ref, chal='hecate24', scroll=scroll, blocks=n, ap_ref=fa[0], ap_chal=fc[0],
                 d_ap=fc[0] - fa[0], d_ap_ci=[float(np.percentile(a2 - a1, 2.5)), float(np.percentile(a2 - a1, 97.5))],
                 auc_ref=fa[1], auc_chal=fc[1], d_auc=fc[1] - fa[1],
                 d_auc_ci=[float(np.percentile(u2 - u1, 2.5)), float(np.percentile(u2 - u1, 97.5))])
        res.append(r)
        log(f"{scroll}: hecate24 vs {ref}: dAP {r['d_ap']:+.4f} [{r['d_ap_ci'][0]:+.4f}, {r['d_ap_ci'][1]:+.4f}] "
            f"dAUC {r['d_auc']:+.4f} [{r['d_auc_ci'][0]:+.4f}, {r['d_auc_ci'][1]:+.4f}]")
    prev = read_json(EXP / 'results' / 'bootstrap.json') if (EXP / 'results' / 'bootstrap.json').exists() else []
    keyf = lambda r: (r['ref'], r['chal'], r['scroll'])  # noqa: E731
    merged = {keyf(r): r for r in prev}
    merged.update({keyf(r): r for r in res})
    write_json(EXP / 'results' / 'bootstrap.json', list(merged.values()))


# ------------------------------------------------------------------------------------------------------- report
PANEL_MODELS = [('CT', None), ('labels', None), ('G12k', 'g12k'), ('r60 (G12k FT)', 'r60'), ('Hecate stock', 'hec'),
                ('Hecate std-in', 'hec_std'), ('Hecate FT ftA', 'ftA_s3000'), ('Hecate FT ftS', 'ftS_s3000'),
                ('rv2+depth head', 'rv2ft2000dh'), ('G12k reversed', 'g12k_rev'), ('Hecate reversed', 'hec_rev')]


def stretch01(a, m):
    v = a[m]
    if v.size == 0:
        return np.zeros_like(a, np.float32)
    lo, hi = np.percentile(v, [1, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * m


def panel(w, models=PANEL_MODELS, width=1400):
    """One candidate: CT (max over the central 9 layers, 1-99% window) | the labels (ink white, background grey) |
    every model that has a map, each stretched to its own 1-99.5% range on the fragment (models differ in
    calibration: koine maps live in .25-.75, Hecate in 0-1). -> uint8 image (rows = panels)."""
    from PIL import Image, ImageDraw
    ct, lab = load_win(w)
    ct = np.asarray(ct)
    m = area_mask(w, ct)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rows = []
    for name, tag in models:
        if tag is None and name == 'CT':
            a = stretch01(ct[6:15].max(0).astype(np.float32), m)
        elif tag is None:
            a = np.where(lab == 1, 1.0, np.where(lab == 0, 0.35, 0.0)).astype(np.float32)
        else:
            p = map_path(tag, w['id'])
            if not p.exists():
                continue
            a = stretch01(np.load(p).astype(np.float32), m)
        a = a[y0:y1, x0:x1]
        f = width / a.shape[1]
        im = Image.fromarray((a * 255).astype(np.uint8)).resize((width, max(1, int(a.shape[0] * f))), Image.BILINEAR)
        canvas = Image.new('L', (width, im.height + 26), 0)
        canvas.paste(im, (0, 26))
        ImageDraw.Draw(canvas).text((6, 6), name, fill=255)
        rows.append(np.asarray(canvas))
    return np.concatenate(rows, 0)


def stage_panels():
    from PIL import Image
    out = EXP / 'results' / 'panels'
    out.mkdir(parents=True, exist_ok=True)
    for w in plan()['windows']:
        if w['role'] != 'test' or w['scroll'] != 'PHerc0211':
            continue
        img = panel(w)
        p = out / f"cand{w['cand']}_{w['id']}.png"
        Image.fromarray(img).save(p, optimize=True)
        log(f'panel {p.name} {img.shape}')


FRIENDLY = {'g12k': 'G12k (koine, best quality)', 'g12k_rev': 'G12k, layers reversed', 'rv2': 'reader-v2 (stock)',
            'r60': 'r60 = G12k fine-tuned on the same TRAIN labels', 'hec': 'Hecate stock (production contract)',
            'hec_rev': 'Hecate stock, layers reversed', 'hec_std': 'Hecate, input standardised to PHerc0139',
            'hec_std_rev': 'Hecate std-in, reversed', 'hec_tta': 'Hecate + 4-flip TTA', 'hec_std_tta': 'Hecate std-in + TTA',
            'hec_native': 'Hecate, no 9.6 um resampling', 'hec_p128': 'Hecate on 128 px tiles (1.2 mm context)',
            'hec_p256': 'Hecate on 256 px tiles (2.5 mm context)', 'hec_dz-2': 'Hecate, depth window -2 planes',
            'hec_dz-1': 'Hecate, depth window -1 plane', 'hec_dz+1': 'Hecate, depth window +1 plane',
            'hec_dz+2': 'Hecate, depth window +2 planes', 'hecA': 'Hecate FT on 5 other scrolls (10-02 run A)',
            'hecA_rev': 'run A reversed', 'hecC': 'Hecate FT on 5 other scrolls + 0139 human (10-02 run C)',
            'hecC_rev': 'run C reversed', 'ftA_s3000': 'Hecate FT on PHerc0211 labels (ftA, 3k steps)',
            'ftA_s3000_rev': 'ftA reversed', 'ftA_s1000': 'ftA at 1k steps', 'ftA_s2000': 'ftA at 2k steps',
            'ftB_s3000': 'Hecate FT ftB (+ reversed negatives + 3-D self-distillation)', 'ftB_s3000_rev': 'ftB reversed',
            'ftL_s3000': 'Hecate FT ftL (3.3x learning rate)', 'ftL_s3000_rev': 'ftL reversed',
            'rv2ft400': 'G12k FT 400 steps (my loop)', 'rv2ft400dh': 'G12k FT 400 steps + depth-attention head',
            'rv2ft2000': 'G12k FT 2000 steps', 'rv2ft2000dh': 'G12k FT 2000 steps + depth-attention head'}


def png_uri(img):
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    (img if isinstance(img, Image.Image) else Image.fromarray(img)).save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def densest_box(lab, area, S):
    """Top-left of the S x S box (inside the fragment area) holding the most labelled ink (a fixed rule, no model)."""
    ink = ((lab == 1) & area).astype(np.int64)
    ii = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = ink.shape
    best, by, bx = -1, 0, 0
    for y in range(0, max(1, H - S), 32):
        for x in range(0, max(1, W - S), 32):
            v = ii[y + S, x + S] - ii[y, x + S] - ii[y + S, x] + ii[y, x]
            if v > best:
                best, by, bx = v, y, x
    return by, bx


def crop_strip(w, tags, S=640):
    """CT | labels | each model's map on the window's densest-ink S x S box, own 1-99.5% stretch per map."""
    from PIL import Image, ImageDraw
    ct, lab = load_win(w)
    ct = np.asarray(ct)
    m = area_mask(w, ct)
    by, bx = densest_box(lab, m, S)
    sl = (slice(by, by + S), slice(bx, bx + S))
    tiles = [('CT (max of layers 6-14)', stretch01(ct[6:15].max(0).astype(np.float32), m)[sl]),
             ('labels (white ink, grey not-ink)', np.where(lab == 1, 1.0, np.where(lab == 0, 0.35, 0.0))[sl])]
    for t in tags:
        p = map_path(t, w['id'])
        if p.exists():
            tiles.append((t, stretch01(np.load(p).astype(np.float32), m)[sl]))
    ims = []
    for name, a in tiles:
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        c = Image.new('L', (im.width, im.height + 20), 0)
        c.paste(im, (0, 20))
        ImageDraw.Draw(c).text((4, 4), name[:40], fill=255)
        ims.append(c)
    cols = 4
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    Wd = cols * (S + 6)
    Hd = sum(max(i.height for i in r) + 6 for r in rows)
    canvas = Image.new('L', (Wd, Hd), 90)
    y = 0
    for r in rows:
        x = 0
        for i in r:
            canvas.paste(i, (x, y))
            x += i.width + 6
        y += max(i.height for i in r) + 6
    return canvas.resize((Wd // 2, Hd // 2), Image.LANCZOS), (by, bx)


def stage_report():
    """REPORT.html: one standalone page, images inlined (user rule 10-09), narrative from report_narrative.html."""
    import html
    res = read_json(EXP / 'results' / 'zeroshot_scores.json') if (EXP / 'results' / 'zeroshot_scores.json').exists() else {}
    parts = ['<!doctype html><html><head><meta charset="utf-8"><title>Hecate re-investigation</title><style>',
             'body{font-family:Segoe UI,Arial,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#222;'
             'background:#fff}table{border-collapse:collapse;margin:10px 0;font-size:13px}td,th{border:1px solid #bbb;'
             'padding:3px 7px;text-align:right}th{background:#eee}td.l,th.l{text-align:left}h2{margin-top:34px;'
             'border-bottom:2px solid #444}img{max-width:100%;border:1px solid #999}.small{font-size:12px;color:#555}',
             '</style></head><body>']
    nar = EXP / 'report_narrative.html'
    if nar.exists():
        parts.append(nar.read_text(encoding='utf-8'))
    for scroll in ('PHerc0211', 'PHerc0343'):
        key = scroll + '_pooled'
        rows = [(t, v[key]) for t, v in res.items() if key in v]
        if not rows:
            continue
        order = list(FRIENDLY)
        rows.sort(key=lambda r: order.index(r[0]) if r[0] in order else 999)
        parts.append(f'<h2>{scroll}: every model on the held-out labels (pooled)</h2>')
        parts.append('<table><tr><th class="l">model</th><th class="l">what</th><th>AP (ring)</th><th>AUC (ring)</th>'
                     '<th>AP (painted)</th><th>AUC (painted)</th><th>share of surface p&ge;0.5</th></tr>')
        for t, v in rows:
            parts.append(f'<tr><td class="l">{html.escape(t)}</td><td class="l">{html.escape(FRIENDLY.get(t, ""))}</td>'
                         f'<td>{v["ap"]:.3f}</td><td>{v["auc"]:.3f}</td><td>{v.get("ap_painted", float("nan")):.3f}</td>'
                         f'<td>{v.get("auc_painted", float("nan")):.3f}</td><td>{v["share_ge05"]:.3f}</td></tr>')
        n = rows[0][1]
        parts.append(f'</table><p class="small">ink {n["ink"]:,} px; background {n["bg"]:,} px (ring = painted not-ink '
                     f'plus the annotator\'s 20-48 px ring around ink; painted = painted not-ink only, '
                     f'{n.get("bg_painted", 0):,} px). AP/AUC from 1024-bin score histograms.</p>')
        if scroll == 'PHerc0211':
            cands = sorted({k for v in res.values() for k in v if k.startswith('PHerc0211_cand')})
            parts.append('<table><tr><th class="l">model</th>' + ''.join(f'<th>{c[10:]} AP</th>' for c in cands) + '</tr>')
            for t, v in rows:
                parts.append(f'<tr><td class="l">{html.escape(t)}</td>' +
                             ''.join(f'<td>{v[c]["ap"]:.3f}</td>' if c in v else '<td>-</td>' for c in cands) + '</tr>')
            parts.append('</table>')
    bs = EXP / 'results' / 'bootstrap.json'
    if bs.exists():
        parts.append('<h2>Paired 512 px block bootstrap (2,000 resamples)</h2><table><tr><th class="l">scroll</th>'
                     '<th class="l">challenger vs reference</th><th>&Delta;AP</th><th>95% interval</th><th>&Delta;AUC</th>'
                     '<th>95% interval</th></tr>')
        for r in read_json(bs):
            parts.append(f'<tr><td class="l">{r["scroll"]}</td><td class="l">{r["chal"]} vs {r["ref"]}</td>'
                         f'<td>{r["d_ap"]:+.4f}</td><td>[{r["d_ap_ci"][0]:+.4f}, {r["d_ap_ci"][1]:+.4f}]</td>'
                         f'<td>{r["d_auc"]:+.4f}</td><td>[{r["d_auc_ci"][0]:+.4f}, {r["d_auc_ci"][1]:+.4f}]</td></tr>')
        parts.append('</table>')
    rs = EXP / 'results' / 'ref_stats.json'
    if rs.exists():
        parts.append('<h2>Input intensity (central 16 planes at 9.6 &micro;m, valid columns)</h2><table><tr>'
                     '<th class="l">render set</th><th>mean</th><th>std</th><th>n</th></tr>')
        for k, v in read_json(rs)['summary'].items():
            parts.append(f'<tr><td class="l">{k}</td><td>{v["mean"]:.1f}</td><td>{v["std"]:.1f}</td><td>{v["items"]}</td></tr>')
        parts.append('</table><p class="small">Hecate 9.6 &micro;m divides by 255 with a frozen input BatchNorm '
                     '(running mean 0.3365, var 0.0264 = 85.8 &plusmn; 41.4 grey levels); the koine family normalises '
                     'every patch robustly (median / MAD).</p>')
    ss = EXP / 'results' / 'suite_scores.json'
    if ss.exists():
        s = read_json(ss)
        keys = sorted({k for v in s.values() for k in v})
        parts.append('<h2>reader-v2 held-out suite (team renders, tile interiors)</h2><table><tr><th class="l">model</th>' +
                     ''.join(f'<th>{k}</th>' for k in keys) + '</tr>')
        for m, v in s.items():
            parts.append(f'<tr><td class="l">{m}</td>' + ''.join(f'<td>{v[k]:.4f}</td>' if k in v else '<td>-</td>' for k in keys) + '</tr>')
        parts.append('</table><p class="small">blank_w053 = share of blank PHerc0139 papyrus at or above the 20th '
                     'percentile of w047 ink scores (lower is better); all others AUC.</p>')
    prof = EXP / 'results' / 'hecate_depth_profile.json'
    if prof.exists():
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        d = read_json(prof)
        fig, ax = plt.subplots(1, 1, figsize=(6, 3.2), dpi=110)
        for sc, v in d.items():
            for k, ls in (('ink', '-'), ('bg', '--')):
                rows = v.get(k, [])
                if rows:
                    n = np.array([r['n'] for r in rows], float)
                    P = np.array([r['prof'] for r in rows])
                    ax.plot((n[:, None] * P).sum(0) / n.sum(), ls, label=f'{sc} {k}')
        ax.set_xlabel('plane of the 16-plane window (0 = outward; 7.5 = our surface)')
        ax.set_ylabel("mean Hecate 3-D p")
        ax.legend(fontsize=8)
        fig.tight_layout()
        import io
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        from PIL import Image
        parts.append('<h2>Where Hecate puts ink in depth (stock, 3-D head)</h2>'
                     f'<img src="{png_uri(Image.open(buf))}">')
    h8 = EXP / 'results' / 'h841_scores.json'
    if h8.exists():
        s8 = read_json(h8)
        names = {'hecate24': 'Hecate 2.4 on the 2.403 um render', 'hecate': 'Hecate 9.6 stock (9.366 um render)',
                 'hecate_std_suite': 'Hecate 9.6, std-in', 'readerv2': 'reader-v2', 'readerv2_bq': 'reader-v2 best quality',
                 'rv2G12k': 'G12k', 'rv2I24k': 'I24k', 'gp_I24k_bq': 'I24k (generic path, bq)',
                 'A6000': 'Hecate 9.6 FT run A (10-02)', 'C6000': 'Hecate 9.6 FT run C (10-02)',
                 'cnx1b_06k_bq': 'inkcx cnx1b at 6k (round 1)'}
        parts.append('<h2>The fair 2.4 &micro;m test: PHerc0841 human labels (a scroll reader-v2 never saw)</h2>'
                     '<p class="small">Three ink-densest 2048&sup2; tiles per human-labelled segment (2.403 &micro;m canvas, '
                     'chosen from the labels only). Hecate 2.4 runs on the team\'s 2.403 &micro;m render; every other '
                     'model\'s stored 9.366 &micro;m prediction (the 10-02 suite harness) is upsampled onto the same '
                     'pixels. Labels: ink vs reviewed not-ink (the suite\'s human rule). Caveat: PHerc0841 may be in '
                     'Hecate\'s training data (unknown); reader-v2 / G12k never saw it.</p><table><tr>'
                     '<th class="l">model</th><th>AP</th><th>AUC</th></tr>')
        for m, v in sorted(s8.items(), key=lambda kv: -kv[1]['auc']):
            parts.append(f'<tr><td class="l">{names.get(m, m)}</td><td>{v["ap"]:.3f}</td><td>{v["auc"]:.3f}</td></tr>')
        parts.append('</table>')
        h2s = EXP / 'results' / 'h2_scores.json'
        if h2s.exists():
            s2 = read_json(h2s)
            for obj, lab_ in (('0009B', '0009B (116 keV scan; labels on its 2.401 um render)'),
                              ('0500P2h', '0500P2h, the blind human test (labels on a 2.215 um render, resampled to 2.4 um for Hecate 2.4)')):
                if obj not in s2:
                    continue
                parts.append(f'<p class="small"><b>Replication: {lab_}</b>, its three ink-densest tiles.</p><table><tr>'
                             '<th class="l">model</th><th>AP</th><th>AUC</th></tr>')
                for m, v in sorted(s2[obj].items(), key=lambda kv: -kv[1]['auc']):
                    parts.append(f'<tr><td class="l">{names.get(m, m)}</td><td>{v["ap"]:.3f}</td><td>{v["auc"]:.3f}</td></tr>')
                parts.append('</table>')
        hxs = EXP / 'results' / 'h2x_scores.json'
        if hxs.exists():
            sx_ = read_json(hxs)['scores']
            objs = [o for o in ('0841', '0009B', '0500P2h', 'pooled') if o in sx_]
            arm_txt = {'h24_real': 'Hecate 2.4 on the real fine render',
                       'h24_synth': 'Hecate 2.4 on the fine render averaged to 9.6 &micro;m and interpolated back',
                       'h24_lo': 'Hecate 2.4 on the REAL coarse scan interpolated to 2.4 &micro;m',
                       'h96_synth': 'Hecate 9.6 on the synthetic 9.6 &micro;m render',
                       'h96_lo': 'Hecate 9.6 on the real coarse scan',
                       'g12k_synth': 'G12k on the synthetic 9.6 &micro;m render',
                       'g12k_lo': 'G12k on the real coarse scan'}
            parts.append('<p class="small"><b>Cross-resolution control</b> (stage h2x; same tiles, one sampling path, the '
                         'coarse scan registered onto the label canvas CT-to-CT). AP / AUC:</p><table><tr><th class="l">arm</th>'
                         + ''.join(f'<th>{o}</th>' for o in objs) + '</tr>')
            for m in H2X_ARMS:
                parts.append(f'<tr><td class="l">{arm_txt[m]}</td>' + ''.join(
                    f'<td>{sx_[o][m]["ap"]:.3f} / {sx_[o][m]["auc"]:.3f}</td>' if m in sx_[o] else '<td></td>' for o in objs)
                    + '</tr>')
            parts.append('</table>')
        pp = EXP / 'h841' / 'h841_panel.png'
        if pp.exists():
            from PIL import Image
            parts.append('<p class="small">Each segment\'s ink-densest tile, centre 1024 px (~2.5 mm) at 2.403 &micro;m: '
                         'CT | human labels | Hecate 2.4 | Hecate 9.6 | G12k | I24k (own 1-99.5% stretch each).</p>'
                         f'<img src="{png_uri(Image.open(pp))}">')
    hj = EXP / 'results' / 'hires_w034.json'
    if hj.exists():
        from PIL import Image
        h = read_json(hj)
        b = read_json(hires_dir() / 'box.json')
        parts.append('<h2>Does the "magic" live at 2.4 &micro;m? PHerc0139 w034, both scans of the same papyrus</h2>'
                     f'<p class="small">Box = the 2048&sup2; window (2.399 &micro;m px, ~4.9 mm) with the most team-map ink '
                     f'(2.4 &micro;m box {b["box_2p4"]}, 9.362 &micro;m box {b["box_9p4"]}). The team map is made by the '
                     'canonical 2.4 &micro;m model, Hecate\'s ancestor: agreement with it is context, not truth.</p>'
                     '<table><tr><th class="l">model (input)</th><th>r with team map</th><th>share p&ge;0.5</th></tr>')
        names = {'hecate24': 'Hecate 2.4 (2.399 um render)', 'hecate24_rev': 'Hecate 2.4 reversed',
                 'hecate96': 'Hecate 9.6 (9.362 um render)', 'hecate96_rev': 'Hecate 9.6 reversed',
                 'g12k': 'G12k (9.362 um render)', 'g12k_rev': 'G12k reversed'}
        for k, v in h.items():
            parts.append(f'<tr><td class="l">{names.get(k, k)}</td><td>{v["r_team_map"]:.3f}</td><td>{v["share_ge128"]:.3f}</td></tr>')
        parts.append('</table>')
        pp = hires_dir() / 'hires_panel.png'
        if pp.exists():
            im = Image.open(pp)
            parts.append(f'<img src="{png_uri(im.resize((im.width // 2, im.height // 2), Image.LANCZOS))}">')
    tr = Path('C:/vesuvius_data/inkcx_20261012/train')
    if tr.exists():
        import io
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        fig, ax = plt.subplots(1, 1, figsize=(7, 3.2), dpi=110)
        info = []
        for tag in ('cnx2', 'cnx2dh'):
            lj = tr / tag / 'log.jsonl'
            if not lj.exists():
                continue
            rows = [json.loads(ln) for ln in lj.read_text().splitlines() if ln.strip() and '"loss"' in ln]
            rows = [r for r in rows if not r.get('skipped')]
            if not rows:
                continue
            st = np.array([r['step'] for r in rows])
            lo = np.array([r['loss'] for r in rows])
            k = max(1, len(lo) // 60)
            sm = np.convolve(lo, np.ones(k) / k, mode='valid')
            ax.plot(st[k - 1:], sm, label=tag + (' (+ depth-attention head)' if tag.endswith('dh') else ''))
            info.append(f'{tag}: step {int(st[-1]):,} of 48,000, {rows[-1].get("s_per_step", 0):.2f} s/step, loss '
                        f'(last 25 logs) {float(np.mean(lo[-25:])):.4f}')
        ax.set_xlabel('step')
        ax.set_ylabel('training loss (BCE ls .5 + Dice)')
        ax.legend(fontsize=8)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        parts.append('<h2>ConvNeXt (inkcx) revival: training in progress</h2><p class="small">Record '
                     '<code>D:\\vesuvius\\experiments\\2026-10-12_inkcx_revival\\NOTES.md</code>. Both arms train side by side '
                     'on the RTX PRO 6000 (orchestrator job 5531, preemptible, resumes from resume.pth). ' + '; '.join(info) +
                     '.</p>' + f'<img src="{png_uri(Image.open(buf))}">')
        cnx_tags = sorted(t for t in res if t.startswith('cnx2'))
        if cnx_tags:
            parts.append('<table><tr><th class="l">checkpoint (EMA)</th><th>0211 AP</th><th>0211 AUC</th><th>0343 AP</th>'
                         '<th>0343 AUC</th></tr>')
            for t in cnx_tags:
                a, b = res[t].get('PHerc0211_pooled', {}), res[t].get('PHerc0343_pooled', {})
                parts.append(f'<tr><td class="l">{t}</td><td>{a.get("ap", float("nan")):.3f}</td><td>{a.get("auc", float("nan")):.3f}</td>'
                             f'<td>{b.get("ap", float("nan")):.3f}</td><td>{b.get("auc", float("nan")):.3f}</td></tr>')
            parts.append('</table>')
    tags = [t for t in ('g12k', 'r60', 'hec', 'hec_std', 'hec_p128', 'ftA_s3000', 'ftB_s3000', 'ftL_s3000',
                        'rv2ft2000', 'rv2ft2000dh', 'hec_rev', 'ftA_s3000_rev') if (CACHE / 'maps' / t).exists()]
    tests = sorted([w for w in plan()['windows'] if w['role'] == 'test' and w['scroll'] == 'PHerc0211'], key=lambda w: w['cand'])
    if tests:
        parts.append('<h2>Eyes: the densest-label 640 px box of each held-out candidate</h2><p class="small">Each map is '
                     'stretched to its own 1-99.5% range on the candidate (koine maps live in .25-.75, Hecate in 0-1). '
                     'Box chosen by label density only.</p>')
        for w in tests:
            img, (by, bx) = crop_strip(w, tags)
            parts.append(f'<h3>candidate {w["cand"]} ({w["region"]}, window {w["id"]}, box at window ({by}, {bx}))</h3>'
                         f'<img src="{png_uri(img)}">')
    parts.append('</body></html>')
    out = EXP / 'REPORT.html'
    out.write_text('\n'.join(parts), encoding='utf-8')
    log(f'report -> {out} ({out.stat().st_size / 1e6:.1f} MB)')


# ------------------------------------------------------------------------------------------------------ selftest
def selftest():
    global CACHE, EXP
    import tempfile
    ok = 0
    # page -> source -> window mapping round trip
    reg = dict(fragments=[dict(crop=[10, 5, 40, 25], source=[1000, 200, 1030, 220]),
                          dict(crop=[50, 0, 70, 30], source=[3000, 0, 3020, 30])])
    m = np.zeros((40, 80), bool)
    m[8, 12] = m[20, 35] = m[3, 60] = True
    pos = np.zeros_like(m)
    pos[8, 12] = True
    ws_ = frag_windows(reg, m, 4, (21, 500, 5000))
    assert [x[0] for x in ws_] == [0, 1], ws_
    i, f, w, py, px = ws_[0]
    assert w == [200 + 3 - 4, 200 + 15 + 1 + 4, 1000 + 2 - 4, 1000 + 25 + 1 + 4], w
    lab = place_labels(f, w, py, px, pos)
    assert lab[(200 + 3) - w[0], (1000 + 2) - w[2]] == 1 and lab[(200 + 15) - w[0], (1000 + 25) - w[2]] == 0
    assert (lab >= 0).sum() == 2
    i, f, w, py, px = ws_[1]
    assert w == [0, 3 + 1 + 4, 3000 + 10 - 4, 3000 + 10 + 1 + 4], w     # clipped at the zarr's row 0
    assert frag_area(f, w) == [0, 8, 0, 9], frag_area(f, w)               # the fragment's source rect inside it
    ok += 1
    # ring labels: ink, a 20-48 px ring on unlabelled valid px, painted not-ink
    ink = np.zeros((200, 200), bool)
    ink[100, 100] = True
    notink = np.zeros_like(ink)
    notink[10, 10] = True
    pos_, neg_ = ring_labels(ink, notink, np.ones_like(ink))
    assert pos_.sum() == 1 and neg_[10, 10] and neg_[100, 130] and not neg_[100, 110] and not neg_[100, 160]
    ok += 1
    # standardize: zeros stay zero, data hits the reference moments (within rounding / clipping)
    rng = np.random.default_rng(0)
    v = np.clip(rng.normal(120, 30, (16, 64, 64)), 1, 255).astype(np.uint8)
    v[:, :8] = 0
    s = standardize(v, 90.0, 40.0)
    assert (s[:, :8] == 0).all() and (s[:, 8:] > 0).all()
    d = s[:, 8:].astype(np.float32)
    assert abs(d.mean() - 90) < 1.0 and abs(d.std() - 40) < 1.5, (d.mean(), d.std())
    ok += 1
    # AP / AUC from histograms == sklearn on the binned scores
    from sklearn.metrics import average_precision_score, roc_auc_score
    p = rng.random(20000).astype(np.float32)
    y = rng.random(20000) < (0.2 + 0.6 * p)
    lab = np.where(y, 1, 0).astype(np.int8)
    lab[:500] = -1
    Pp, Nn = hist_of(p, lab)
    qb = np.clip((p * NBIN).astype(np.int64), 0, NBIN - 1)[500:]
    yy = y[500:]
    assert abs(ap_hist(Pp, Nn) - average_precision_score(yy, qb)) < 1e-9, (ap_hist(Pp, Nn), average_precision_score(yy, qb))
    assert abs(auc_hist(Pp, Nn) - roc_auc_score(yy, qb)) < 1e-9
    bh = block_hists(p.reshape(100, 200), lab.reshape(100, 200), None, 64)
    assert np.allclose(bh[:, 0].sum(0), Pp) and np.allclose(bh[:, 1].sum(0), Nn)
    ok += 1
    # resample_96: shapes and the depth window bounds of hecate_map (no model needed for the out-of-range branch)
    st = rng.integers(1, 255, (21, 66, 70), dtype=np.uint8)
    r = resample_96(st, 9.362)
    assert r.shape == (20, 64, 68), r.shape
    r = resample_96(st, 8.64)
    assert r.shape == (19, 59, 63), r.shape
    assert hecate_map(None, None, st, 8.64, None, dz=-2) == (None, None)     # 19 planes: z0 = 1 - 2 < 0
    ok += 1
    # extract's candidate blanking + plan round trip on a tiny fake zarr
    import zarr
    old = (CACHE, EXP)
    (ROOT / 'selftest').mkdir(exist_ok=True)              # selftest scratch lives under <repo>/selftest (10-12 rule)
    with tempfile.TemporaryDirectory(dir=str(ROOT / 'selftest')) as td:
        EXP, CACHE = Path(td), Path(td) / 'cache'
        CACHE.mkdir()
        zp = Path(td) / 'z.zarr'
        za = zarr.open(str(zp), mode='w', shape=(21, 50, 60), chunks=(21, 16, 16), dtype='u1')
        za[:] = 9
        lab = np.full((20, 30), -1, np.int8)
        lab[2, 2] = 1
        np.save(CACHE / 'w_lab.npy', lab)
        write_json(EXP / 'plan.json', dict(windows=[dict(id='w', role='train', scroll='PHerc0211', src=[10, 30, 20, 50],
                                                         zarr=str(zp), area=[0, 20, 0, 30])],
                                           blank_0211=[[25, 40, 40, 70]]))
        stage_extract()
        a = np.load(CACHE / 'w_ct.npy')
        assert a.shape == (21, 20, 30) and (a[:, 15:, 20:] == 0).all() and (a[:, :15, :] == 9).all() and (a[:, :, :20] == 9).all()
        ok += 1
        # the training sampler: patch geometry, labels only where there is CT, reversal share, the window affine
        ct = rng.integers(60, 200, (21, 300, 400), dtype=np.uint8)
        ct[:, :, 350:] = 0
        lab = np.full((300, 400), -1, np.int8)
        lab[100:140, 100:300] = 0
        lab[115:125, 150:250] = 1
        np.save(CACHE / 'pw_ct.npy', ct)
        np.save(CACHE / 'pw_lab.npy', lab)
        rc = dict(RECIPES['ftB'], std=True)
        pool = Pool([dict(id='pw', um=9.362)], rc, (83.1, 41.3))
        assert pool.side == 66
        a_, c_ = pool.aff[0]
        assert abs(a_ * 130 + c_ - 83.1) < 12, (a_, c_)          # the window's mean maps near the reference mean
        xb, lb, rv = pool.batch(400, np.random.default_rng(1))
        assert xb.shape == (400, 21, 66, 66) and lb.shape == (400, 66, 66)
        assert ((lb >= 0) <= (xb.max(1) > 0)).all()              # every label sits on CT
        assert 0.15 < rv.mean() < 0.35, rv.mean()
        assert (lb == 1).any((1, 2)).mean() > 0.45               # about half the patches are ink-centred
        ok += 1
    CACHE, EXP = old
    h2x_selftest()                                               # cross-resolution sampling + registration
    ok += 1
    print(f'hecate_reinvest selftest: {ok} groups passed')


def main():
    global STAGE
    a = sys.argv[1:]
    STAGE = a[0] if a else 'selftest'
    CACHE.mkdir(parents=True, exist_ok=True)
    if STAGE == 'plan':
        stage_plan()
    elif STAGE == 'extract':
        stage_extract()
    elif STAGE == 'refstats':
        stage_refstats()
    elif STAGE == 'zeroshot':
        stage_zeroshot(a[1] if len(a) > 1 else None)
    elif STAGE == 'score':
        score_all()
    elif STAGE == 'bootstrap':
        stage_bootstrap(a[1:])
    elif STAGE == 'suite':
        stage_suite(tuple(a[1].split(',')) if len(a) > 1 else ('hec_std',))
    elif STAGE == 'suitescore':
        suite_score(tuple(a[1].split(',')) if len(a) > 1 else ('hec_std',))
    elif STAGE == 'train':
        stage_train(a[1])
    elif STAGE == 'evalft':
        stage_evalft(a[1].split(','))
    elif STAGE == 'rv2dh_train':
        stage_rv2dh_train(a[1])
    elif STAGE == 'rv2dh_eval':
        stage_rv2dh_eval(a[1].split(','))
    elif STAGE == 'rv2dh_corpus':
        stage_rv2dh_corpus(a[1])
    elif STAGE == 'rv2dh_selftest':
        rv2dh_selftest()
    elif STAGE == 'panels':
        stage_panels()
    elif STAGE == 'evalckpt':
        stage_evalckpt(a[1], a[2])
    elif STAGE == 'report':
        stage_report()
    elif STAGE == 'hires_fetch':
        stage_hires_fetch()
    elif STAGE == 'h841_fetch':
        stage_h841_fetch()
    elif STAGE == 'h841_infer':
        stage_h841_infer()
    elif STAGE == 'h841_boot':
        stage_h841_boot()
    elif STAGE == 'h2_fetch':
        stage_h2_fetch(tuple(a[1].split(',')) if len(a) > 1 else ('0009B', '0500P2h'))
    elif STAGE == 'h2_infer':
        stage_h2_infer()
    elif STAGE == 'h2_boot':
        for obj in ('0009B', '0500P2h'):
            stage_h841_boot(sub='h2', items=h2_items((obj,)), scroll=f'{obj}_human')
    elif STAGE == 'h2x':
        stage_h2x()
    elif STAGE == 'h2reg':
        stage_h2reg()
    elif STAGE == 'h2x_boot':
        stage_h2x_boot()
    elif STAGE == 'teacher_reg':
        stage_teacher_reg()
    elif STAGE == 'label_shifts':
        stage_label_shifts()
    elif STAGE == 'h2x_arms':
        stage_h2x_arms(tuple(a[1].split(',')) if len(a) > 1 else ('rv2c4k', 'rv2c4kreg'))
    elif STAGE == 'hec24up':
        stage_hec24up(tuple(a[1].split(',')) if len(a) > 1 else ('hec24up', 'hec24up_rev'))
    elif STAGE == 'h2x_selftest':
        h2x_selftest()
        print('h2x selftest passed')
    elif STAGE == 'hires_infer':
        stage_hires_infer()
    elif STAGE == 'selftest':
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
