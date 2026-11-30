"""Ink challenger, goal 2: EXTRA teacher-map training segments, made exactly as reader-v2's dense labels.

Candidates come from inkch_survey.py (native 9.362 um render + a team map of the 2.399 um scan, outside reader-v2's
70, our tests and PHerc0841), minus those that touch a test in 3-D (inkch_overlap.py):
  PHerc0139  w023 w024 w029 w046 w049 w051 title + the human-labelled wraps w035 w039 w040 w041 w044 (their TEAM
             maps; renders already fetched under data/0139h)
  PHerc0814  20250929040153 20250930083742 20251001060526 (zero overlap with the 0814h test; 20250928235953 and the
             Feb-2026 pieces are left out)
Labels (reader-v2-labels' recipe): the team map resized onto the native canvas (INTER_AREA, inkch_eval.map_on_canvas),
ink = map >= 128, supervised = papyrus (middle layer > 0) where map >= 128 or <= 64. Then every pixel whose tifxyz
node lies within EXCL_VOX (3-D, volume voxels) of ANY test segment of the same object is removed from supervision
(0139: w047 w053 + sf21C's w034 w036 w037 w038; 0814: 0814h). Gate (reader-v2-labels' rule): reader-v2's plain
prediction must line up with the map within 30 px (FFT cross-correlation at 1/4 scale) and score AUC >= 0.75 on
the labels; a failing segment is marked and never trained on.

    python/.venv/Scripts/python.exe scripts/ink/inkch_extra.py plan | fetch | labels | gate | selftest

Items go to data/plan.json as kind 'extra' (data_dir set for the 0139h renders); labels to
<item dir>/teacher_labels.npz; the gate to data/extra_gate.json. Analysis/ML side (user 2026-09-29).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402

EXP = C.ROOT / 'output/ink_challenger_20261002'
DATA = EXP / 'data'
READERV2 = C.ROOT / 'output/ink9um_models/reader_v2/reader-v2-step040000.pth'
EXCL_VOX = 10.0
GRID = 20                                   # tifxyz scale 0.05: one grid node per 20 canvas px
EXTRA = {
    '0139': ('PHerc0139', ['20260311000000-w023', '20260215000000-w024', '20250108000004-w029', '20260325000000-w046',
                           '20260318000000-w049', '20260306000001-w051', '20260422000000-title']),
    '0814': ('PHerc0814', ['20250929040153', '20250930083742', '20251001060526']),
}
HUMAN0139 = ['20260317000000-w035', '20260302000000-w039', '20250831000000-w040', '20260108000000-w041',
             '20260115000000-w044']
TESTS = {'0139': ('PHerc0139', ['20260206000001', '20260220000000', '20260303000000', '20260316000000',
                                '20260310000000', '20260306000000']),
         '0814': ('PHerc0814', ['20260226000000'])}


def item_dir(it):
    return DATA / it['data_dir'] if it.get('data_dir') else DATA / it['object'] / it['segment'][:60]


def extra_items():
    return [i for i in C.read_json(DATA / 'plan.json') if i['kind'] == 'extra']


# ------------------------------------------------------------------------------------------------- plan / fetch
def stage_plan():
    import inkch_fetch as F
    plan = C.read_json(DATA / 'plan.json')
    have = {(i['kind'], i['segment']) for i in plan}
    for obj, (scroll, ids) in EXTRA.items():
        for p in ids:
            it = F.eval_item('extra', scroll, '9.362um', '2.399um', p, False)
            it.update(kind='extra', object=obj)
            C.log(f"extra {obj} {it['segment'][:60]} {('ERROR ' + it['error']) if 'error' in it else 'ok'}")
            if ('extra', it['segment']) not in have and 'error' not in it:
                plan.append(it)
    for h in [i for i in plan if i['kind'] == 'human' and any(i['segment'].startswith(p) for p in HUMAN0139)]:
        if ('extra', h['segment']) not in have:
            it = {k: v for k, v in h.items() if k != 'human'}
            it.update(kind='extra', object='0139', data_dir=f"0139h/{h['segment'][:60]}")
            plan.append(it)
            C.log(f"extra 0139 {it['segment'][:60]} (render + team map already under data/0139h)")
    C.write_json(DATA / 'plan.json', plan)


def stage_fetch():
    import inkch_fetch as F
    for it in extra_items():
        if it.get('data_dir'):
            continue
        F.fetch_item(it)


# ------------------------------------------------------------------------------------------------------ labels
def teacher_labels(m, valid):
    """reader-v2-labels: ink = map >= 128; supervised = papyrus where map >= 128 or <= 64."""
    m = np.asarray(m)
    ink = m >= 128
    return ink & valid, valid & (ink | (m <= 64))


def node_mask_to_canvas(node, shape, dilate=1):
    """Grid-node mask (one node per GRID canvas px) -> canvas mask, dilated by `dilate` nodes."""
    from scipy.ndimage import binary_dilation
    if dilate:
        node = binary_dilation(node, iterations=dilate)
    big = np.repeat(np.repeat(node, GRID, 0), GRID, 1)
    out = np.zeros(shape, bool)
    h, w = min(shape[0], big.shape[0]), min(shape[1], big.shape[1])
    out[:h, :w] = big[:h, :w]
    return out


def test_points(obj):
    import inkch_overlap as O
    scroll, ids = TESTS[obj]
    pts = []
    for t in ids:
        name = O.find_segment_name(scroll, t)
        g = O.fetch_tifxyz(scroll, name, '9.362um')
        if g is not None:
            pts.append(O.densify(*g))
    return np.concatenate(pts, 0)


def exclusion_nodes(xyz, tpts, vox=EXCL_VOX):
    """Grid nodes of a segment (x, y, z grids) lying within vox of any test point."""
    from scipy.spatial import cKDTree
    x, y, z = xyz
    v = (x > 0) & (y > 0) & (z > 0)
    node = np.zeros(x.shape, bool)
    if not v.any() or len(tpts) == 0:
        return node
    q = np.stack([x[v], y[v], z[v]], 1).astype(np.float64)
    d, _ = cKDTree(tpts).query(q, k=1, distance_upper_bound=vox + 1)
    node[v] = d <= vox
    return node


def stage_labels():
    import zarr
    import inkch_eval as E
    import inkch_overlap as O
    tp = {o: test_points(o) for o in TESTS}
    rep = []
    for it in extra_items():
        d = item_dir(it)
        out = d / 'teacher_labels.npz'
        if out.exists():
            continue
        v = zarr.open(str(d / 'sv.zarr' / '0'), mode='r')
        valid = E.valid_mask(v)
        m = E.map_on_canvas(dict(it, object=it['object']), v.shape[1:]) if not it.get('data_dir') else \
            _map_on_canvas_dir(d, v.shape[1:])
        ink, sup = teacher_labels(m, valid)
        scroll = TESTS[it['object']][0]
        g = O.fetch_tifxyz(scroll, it['segment'], '9.362um')
        excl = node_mask_to_canvas(exclusion_nodes(g, tp[it['object']]), sup.shape) if g is not None else \
            np.zeros_like(sup)
        removed = int((sup & excl).sum())
        sup &= ~excl
        ink &= sup
        np.savez_compressed(out, ink=np.packbits(ink), sup=np.packbits(sup), shape=np.array(sup.shape))
        r = dict(segment=it['segment'], object=it['object'], canvas=list(sup.shape), supervised=int(sup.sum()),
                 ink_frac=float(ink.sum() / max(sup.sum(), 1)), removed_near_tests=removed,
                 tifxyz=g is not None)
        rep.append(r)
        C.log(f"labels {it['object']} {it['segment'][:40]}: sup {r['supervised']:,} ink {r['ink_frac']:.3f} "
              f"removed near tests {removed:,}")
    if rep:
        old = C.read_json(DATA / 'extra_labels.json') if (DATA / 'extra_labels.json').exists() else []
        C.write_json(DATA / 'extra_labels.json', old + rep)


def _map_on_canvas_dir(d, shape):
    import tifffile
    import inkch_eval as E
    m = tifffile.imread(str(d / 'map.tif'))
    if m.ndim == 3:
        m = m[..., 0]
    return E.resize_area(m, shape) if m.shape != tuple(shape) else m


def load_labels(d, name='teacher_labels.npz'):
    z = np.load(d / name)
    shape = tuple(int(s) for s in z['shape'])
    n = shape[0] * shape[1]
    return (np.unpackbits(z['ink'])[:n].reshape(shape).astype(bool),
            np.unpackbits(z['sup'])[:n].reshape(shape).astype(bool))


# -------------------------------------------------------------------------------------------------------- gate
def best_shift(a, b, f=4, r=16):
    """Shift (dy, dx) in full-res px maximising the correlation of a and b (same shape) at 1/f scale, |s| <= r cells."""
    import cv2
    sa = cv2.resize(a.astype(np.float32), (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b.astype(np.float32), (b.shape[1] // f, b.shape[0] // f), interpolation=cv2.INTER_AREA)
    sa = (sa - sa.mean()) / (sa.std() + 1e-6)
    sb = (sb - sb.mean()) / (sb.std() + 1e-6)
    H, W = sa.shape
    fa = np.fft.rfft2(sa, s=(2 * H, 2 * W))
    fb = np.fft.rfft2(sb, s=(2 * H, 2 * W))
    cc = np.fft.irfft2(fa * np.conj(fb), s=(2 * H, 2 * W))
    best, arg = -np.inf, (0, 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            val = cc[dy % (2 * H), dx % (2 * W)]
            if val > best:
                best, arg = val, (dy, dx)
    return arg[0] * f, arg[1] * f


def stage_gate():
    import tifffile
    import zarr
    import inkch_eval as E
    from inkdn_census import auc_float
    c = C.cfg()
    C.pin_gpu(c)
    pci = '1' if os.environ.get('INKDN_GPU', '').startswith('GPU-3043') else '0'
    gate = C.read_json(DATA / 'extra_gate.json') if (DATA / 'extra_gate.json').exists() else {}
    for it in extra_items():
        if it['segment'] in gate:
            continue
        d = item_dir(it)
        v = zarr.open(str(d / 'sv.zarr' / '0'), mode='r')
        mask = d / 'valid_mask.tif'
        if not mask.exists():
            C.write_u8(mask, E.valid_mask(v).astype(np.uint8) * 255)
        pred = d / 'pred_readerv2.tif'
        t = time.time()
        if not pred.exists():
            E.koine(d / 'sv.zarr' / '0', mask, READERV2, pred, pci)
        p = tifffile.imread(str(pred)).astype(np.float32)
        ink, sup = load_labels(d)
        auc = auc_float(p[sup], ink[sup]) if sup.any() and ink[sup].any() and (~ink[sup]).any() else None
        m = (_map_on_canvas_dir(d, v.shape[1:]) if it.get('data_dir') else
             np.asarray(E.map_on_canvas(dict(it, object=it['object']), v.shape[1:]))).astype(np.float32)
        dy, dx = best_shift(p, m)
        ok = auc is not None and auc >= 0.75 and max(abs(dy), abs(dx)) <= 30
        gate[it['segment']] = dict(object=it['object'], auc_readerv2=auc, shift=[dy, dx], passed=bool(ok),
                                   seconds=round(time.time() - t, 1))
        C.write_json(DATA / 'extra_gate.json', gate)
        C.log(f"gate {it['object']} {it['segment'][:40]}: AUC {auc} shift ({dy}, {dx}) -> {'PASS' if ok else 'FAIL'}")


def selftest():
    ok = 0
    m = np.array([[0, 64, 65, 127], [128, 200, 30, 255]], np.uint8)
    valid = np.array([[1, 1, 1, 1], [1, 1, 1, 0]], bool)
    ink, sup = teacher_labels(m, valid)
    assert ink.tolist() == [[0, 0, 0, 0], [1, 1, 0, 0]]
    assert sup.tolist() == [[1, 1, 0, 0], [1, 1, 1, 0]]
    ok += 1
    node = np.zeros((4, 5), bool)
    node[1, 2] = True
    cm = node_mask_to_canvas(node, (75, 95), dilate=0)
    assert cm.sum() == GRID * GRID and cm[20:40, 40:60].all() and cm.shape == (75, 95)
    assert node_mask_to_canvas(node, (75, 95), dilate=1).sum() > cm.sum()
    ok += 1
    gy, gx = np.mgrid[0:10, 0:10].astype(np.float32)
    xyz = (gx * 20 + 100, gy * 20 + 100, np.full_like(gx, 500.0))
    tp = np.stack([np.full(5, 160.0), np.full(5, 160.0), np.full(5, 505.0)], 1)   # 5 vox off node (3, 3)
    en = exclusion_nodes(xyz, tp)
    assert en[3, 3] and en.sum() == 1
    ok += 1
    rng = np.random.default_rng(0)
    a = rng.random((256, 320)).astype(np.float32)
    from scipy.ndimage import gaussian_filter
    a = gaussian_filter(a, 6)
    b = np.roll(np.roll(a, -12, 0), 20, 1)               # b(y, x) = a(y + 12, x - 20)
    dy, dx = best_shift(a, b)                            # s with a(t + s) ~ b(t); the gate uses |s| only
    assert abs(dy - 12) <= 4 and abs(dx - (-20)) <= 4, (dy, dx)
    ok += 1
    tmp = EXP / 'selftest_extra'
    tmp.mkdir(parents=True, exist_ok=True)
    i2 = rng.random((37, 53)) < 0.3
    s2 = rng.random((37, 53)) < 0.8
    np.savez_compressed(tmp / 'teacher_labels.npz', ink=np.packbits(i2 & s2), sup=np.packbits(s2), shape=np.array(s2.shape))
    li, ls_ = load_labels(tmp)
    assert np.array_equal(li, i2 & s2) and np.array_equal(ls_, s2)
    ok += 1
    print(f'inkch_extra selftest: {ok} groups passed')


def main():
    a = sys.argv[1]
    {'plan': stage_plan, 'fetch': stage_fetch, 'labels': stage_labels, 'gate': stage_gate,
     'selftest': selftest}[a]()


if __name__ == '__main__':
    main()
