"""Ink challenger: 3-D overlap of candidate training segments with a test segment (analysis only).

Each segment's tifxyz on the native volume (mesh/<id>-on-<volume>-<um>.tifxyz/{x,y,z}.tif, volume voxels, -1 =
invalid) is densified 4x by bilinear interpolation of the valid grid cells, and the share of the TEST segment's
points lying within 3 / 10 voxels of each candidate's points is reported (the same surface sits within ~1-2 vox
after densification; a neighbouring wrap sits further than the wrap gap).

    python/.venv/Scripts/python.exe scripts/ink/inkch_overlap.py <object> <test segment> <um tag> <segment> [...]
    python/.venv/Scripts/python.exe scripts/ink/inkch_overlap.py selftest

-> output/ink_challenger_20261002/data/overlap_<object>_<test id>.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402

DATA = C.ROOT / 'output/ink_challenger_20261002/data'


def densify(x, y, z, f=4):
    """(N, 3) points: every valid 2x2 grid cell sampled f x f times bilinearly (all four corners valid)."""
    v = (x > 0) & (y > 0) & (z > 0)
    cell = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    iy, ix = np.nonzero(cell)
    out = []
    t = (np.arange(f) + 0.5) / f
    for a in t:
        for b in t:
            pts = []
            for g in (x, y, z):
                g = g.astype(np.float64)
                pts.append((1 - a) * (1 - b) * g[iy, ix] + a * (1 - b) * g[iy + 1, ix] +
                           (1 - a) * b * g[iy, ix + 1] + a * b * g[iy + 1, ix + 1])
            out.append(np.stack(pts, 1))
    return np.concatenate(out, 0) if out else np.zeros((0, 3))


def fetch_tifxyz(obj, seg, um):
    """Download x/y/z.tif of the segment's tifxyz on the volume whose name holds `um`; -> (x, y, z) arrays."""
    import tifffile
    from team_ink_inventory import download, ls
    pref = f'{obj}/segments/{seg}/mesh/'
    d = [p for p in ls(pref)[0] if um in p and p.rstrip('/').endswith('.tifxyz')]
    if not d:
        return None
    loc = DATA / 'tifxyz' / obj / seg
    arrs = []
    for k in ('x', 'y', 'z'):
        f = loc / f'{k}.tif'
        if not f.exists():
            download(d[0] + f'{k}.tif', f)
        arrs.append(tifffile.imread(str(f)).astype(np.float32))
    return arrs


def find_segment_name(obj, prefix):
    from team_ink_inventory import ls
    hits = [s.rstrip('/').split('/')[-1] for s in ls(f'{obj}/segments/')[0]
            if s.rstrip('/').split('/')[-1].startswith(prefix)]
    return hits[0] if hits else None


def overlap(test_pts, cand_pts):
    from scipy.spatial import cKDTree
    if len(test_pts) == 0 or len(cand_pts) == 0:
        return dict(within3=0.0, within10=0.0)
    d, _ = cKDTree(cand_pts).query(test_pts, k=1, distance_upper_bound=10.0)
    return dict(within3=float(np.mean(d <= 3.0)), within10=float(np.mean(d <= 10.0)))


def main():
    a = sys.argv[1:]
    if a[0] == 'selftest':
        return selftest()
    obj, test, um, cands = a[0], a[1], a[2], a[3:]
    tname = find_segment_name(obj, test)
    tx = fetch_tifxyz(obj, tname, um)
    tp = densify(*tx)
    tp = tp[np.random.default_rng(0).choice(len(tp), min(len(tp), 200000), replace=False)]
    rep = dict(object=obj, test=tname, um=um, test_points=len(tp), candidates={})
    for c in cands:
        cname = find_segment_name(obj, c)
        g = fetch_tifxyz(obj, cname, um) if cname else None
        if g is None:
            rep['candidates'][c] = 'no tifxyz'
            continue
        rep['candidates'][cname] = overlap(tp, densify(*g))
        C.log(f"{cname[:50]}: {rep['candidates'][cname]}")
    C.write_json(DATA / f'overlap_{obj}_{test[:14]}.json', rep)


def selftest():
    ok = 0
    gy, gx = np.mgrid[0:20, 0:30].astype(np.float32)
    x, y, z = gx * 20 + 100, gy * 20 + 100, np.full_like(gx, 500)
    p = densify(x, y, z, 4)
    assert len(p) == 19 * 29 * 16 and np.allclose(p[:, 2], 500)
    q = densify(x, y, z + 2, 4)                       # the same surface 2 vox away: inside 3 vox
    r = densify(x, y, z + 15, 4)                      # a neighbouring wrap 15 vox away: outside 10 vox
    assert overlap(q, p)['within3'] > 0.99 and overlap(r, p)['within10'] == 0.0
    x2 = x.copy()
    x2[5:8, 5:8] = -1                                  # invalid nodes drop their cells
    assert len(densify(x2, y, z, 4)) < len(p)
    ok += 1
    print(f'inkch_overlap selftest: {ok} groups passed')


if __name__ == '__main__':
    main()
