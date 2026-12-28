"""Recompute the three-scroll measurements from the accompanying intermediate data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from trace import route, straight, trace_array, widest


def test_routing():
    # Staggered openings force the path to change rows.
    y, x = np.mgrid[0:41, 0:65].astype(float)
    nodes = np.stack([np.ones_like(x), y + 1, x + 1], axis=-1)
    mask = np.ones((40, 64), bool)
    mask[:32, 16:24] = False
    mask[8:, 40:48] = False
    result = trace_array(mask, nodes)
    assert result["span_px"] == 56 and result["straight_px"] == 32
    # Move a whole band, keeping the interior of each side unchanged.
    nodes[:, 33:, 2] += 10
    assert trace_array(mask, nodes)["span_px"] < 56
    diagonal = np.eye(4, dtype=bool)
    assert len(route(diagonal)) == 1
    try:
        route(np.zeros_like(diagonal))
    except ValueError:
        return
    raise AssertionError("An empty grid cannot carry a path")

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_pieces(full):
    pieces = read_csv("pieces.csv")
    assert len(pieces) == 50
    total = np.zeros(3)
    profiles = brighter = points = wins = 0
    with np.load(HERE / "routes.npz", allow_pickle=False) as data:
        for key, size in (("139", 10), ("175", 20), ("257", 20)):
            pieces_here = [r for r in pieces if r["key"] == key]
            assert [int(r["rank"]) for r in pieces_here] == list(range(1, size + 1))
            assert np.all(np.diff([int(r["plan_cells"]) for r in pieces_here]) <= 0)
            results = []
            for r in pieces_here:
                tag = f"{key}-{int(r['rank']):02}_"
                width = int(data[tag + "width"])
                ok = np.unpackbits(data[tag + "ok"], axis=1, count=width).astype(bool)
                path, xyz = data[tag + "path"], data[tag + "ps"]
                assert (path >= 0).all() and ok[tuple(path.T)].all()
                assert (np.abs(np.diff(path, axis=0)).sum(axis=1) == 1).all()
                assert np.isfinite(xyz).all() and (xyz > 0).all()
                assert len(path) == len(xyz) == int(r["points"])
                assert ok.sum() == int(r["eligible_tiles"])
                ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                assert (ds >= 6.4).all() and (ds <= 9.6).all()
                assert abs(ds.sum(dtype=float) - float(r["chords_vox"])) < 0.001
                if full:
                    np.testing.assert_array_equal(route(ok), path)
                row = 8 * (straight(ok) - 1)
                spans = []
                for mask in (ok, ndimage.binary_erosion(ok, iterations=3)):
                    cols = np.flatnonzero(widest(mask).any(axis=0))
                    spans.append(8 * (cols[-1] - cols[0]))
                assert spans[0] == (path[-1, 1] - path[0, 1]) * 8
                measured = [row, *spans]
                assert measured == [int(r[k]) for k in ("straight_px", "span_px", "inset_px")]
                results.append(np.array(measured) * float(r["um"]) / 1000)

                keep = data[tag + "valid"]
                img = data[tag + "img"][keep].astype(float)
                assert img.shape == (int(r["profiles"]), 33)
                centre, flank = img[:, 16], img[:, [8, 24]].mean(axis=1)
                assert abs(centre.mean() - float(r["centre"])) < .001
                assert abs(flank.mean() - float(r["flank"])) < .001
                assert (centre > flank).sum() == int(r["brighter"])
                points += len(path)
                profiles += len(img)
                brighter += int((centre > flank).sum())
                wins += int(centre.mean() > flank.mean())
            mm = np.array(results)
            counts = (mm >= 20).sum(axis=0)
            total += counts
            print(key, "median mm", np.median(mm, axis=0).round(2), "at least 20 mm", counts)
    assert (points, profiles, brighter, wins) == (89907, 89901, 67972, 50)
    assert total.tolist() == [27, 50, 43]
    print(f"{brighter}/{profiles} usable profiles brighter at centre, {wins}/50 piece means")


def check_reference():
    rows = np.loadtxt(HERE / "139-route.csv", delimiter=",", skiprows=1)
    data = np.loadtxt(HERE / "projections.csv", delimiter=",", skiprows=1)
    hit = data[data[:, 5] <= 3]
    idx = hit[:, 0].astype(int)
    assert len(np.unique(hit[:, :2], axis=0)) == len(hit)
    counts = np.bincount(idx, minlength=len(rows))
    single = counts == 1
    wind = np.zeros(len(rows), int)
    uv = np.zeros((len(rows), 2))
    wind[idx] = hit[:, 1].astype(int)
    k, a, b = hit[:, 4], hit[:, 6], hit[:, 7]
    assert np.all((a >= 0) & (b >= 0) & (a + b <= 1.000001))
    uv[idx] = hit[:, 2:4] + np.c_[(1-k)*a+b, k*a+b]
    pairs = single[1:] & single[:-1]
    kept = pairs & (np.diff(wind) == 0) & (np.linalg.norm(np.diff(uv, axis=0), axis=1) <= 4)
    transitions = np.flatnonzero(pairs & ~kept)
    assert transitions.tolist() == [int(r["from_point"]) for r in read_csv("review.csv")]
    bounds = np.flatnonzero(np.diff(np.r_[0, kept, 0])).reshape(-1, 2)
    runs = bounds[np.diff(bounds).ravel() >= 32]
    expected = read_csv("runs.csv")
    assert len(expected) == len(runs) == 92
    doc = json.loads((HERE / "same_winding.json").read_text())
    assert doc["vc_pointcollections_json_version"] == "1"
    assert len(doc["collections"]) == len(runs)
    length = 0
    for (i, j), r in zip(runs, expected):
        assert (i, j, wind[i]) == tuple(int(r[k]) for k in ("first", "last", "winding"))
        mm = rows[i:j, 9].sum() * 0.009596
        assert abs(mm - float(r["native_mm"])) < .00001
        length += mm
        col = doc["collections"][r["collection"]]
        assert not col["metadata"]["winding_is_absolute"]
        pts = col["points"]
        assert list(map(int, pts)) == list(range(i+1, j+2))
        assert all("wind_a" not in v for v in pts.values())
        np.testing.assert_allclose([v["p"] for v in pts.values()], rows[i:j+1, 3:6][:, ::-1]*4,
                                   rtol=0, atol=.000051)
    assert (single.sum(), (counts > 1).sum(), (counts == 0).sum()) == (10597, 1708, 3984)
    print(f"{kept.sum()}/{pairs.sum()} consistent transitions, {len(runs)} runs, {length:.2f} mm")


def check_ink():
    bins = {}
    for r in read_csv("ink.csv"):
        hist = bins.setdefault((r["subset"], r["arm"]), np.zeros((2, 2, 1001), np.int64))
        hist[int(r["label"]), int(r["called_ink"]), int(r["score_milli"])] += int(r["count"])
    for key, hist in bins.items():
        tn, fp, fn, tp = hist.sum(axis=2).ravel()
        neg, pos = hist.sum(axis=1)
        auc = pos @ (neg.cumsum() - .5*neg) / (pos.sum()*neg.sum())
        f1 = 2*tp / (2*tp+fp+fn)
        print(*key, int(hist.sum()), "F1 %.4f  AUC %.4f" % (f1, auc))
    assert bins["line69", "mesh"].sum(axis=2).tolist() == [[60325, 10309], [5199, 25414]]
    assert bins["line69", "public_grid"].sum(axis=2).tolist() == [[60394, 10240], [5258, 25355]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Also recompute all 50 shortest walks")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable Python assertions to run these checks")
    test_routing()
    check_pieces(args.full)
    check_reference()
    check_ink()
    print("Checks passed")
