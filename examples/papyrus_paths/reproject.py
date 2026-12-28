"""Optional replay against the registered PHerc0139 surfaces from the Challenge."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import tifffile

HERE = Path(__file__).resolve().parent


def read_grid(directory, row):
    axes = []
    for axis in "zyx":
        path = directory / row["folder"] / (axis + ".tif")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row[axis + "_sha256"]:
                raise ValueError(f"Different reference data in {path}")
        axes.append(tifffile.imread(path, maxworkers=1))
    return np.stack(axes, axis=-1).astype("f4") / 4


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def project(points, tree, grid, winding, expected):
    valid = np.isfinite(grid).all(2) & (grid > 0).all(2)
    if valid.sum() != expected:
        raise ValueError(f"Unexpected valid count at {winding}")
    # With max edge 10 and normal distance <= 6, an interior projection
    # requires all triangle vertices within sqrt(10**2 + 6**2) < 12.
    lo, hi = points.min(0) - 12, points.max(0) + 12
    r, c = np.where(valid & ((grid >= lo) & (grid <= hi)).all(2))
    distance, _ = tree.query(grid[r, c], distance_upper_bound=12)
    r, c = r[distance < 12], c[distance < 12]
    near = tree.sparse_distance_matrix(cKDTree(grid[r, c]), 12, output_type="coo_matrix")
    i, r, c = near.row, r[near.col], c[near.col]
    inside = (r+1 < valid.shape[0]) & (c+1 < valid.shape[1])
    i, r, c = i[inside], r[inside], c[inside]
    triangles = []
    for k in (0, 1):
        p = grid[r, c].astype(float)
        e = grid[r+1-k, c+k] - p
        f = grid[r+1, c+1] - p
        d = points[i] - p
        u, v, t = dot(e, e), dot(f, f), dot(e, f)
        det = u*v - t*t
        denom = np.maximum(det, 1.e-12)
        a = (dot(e, d)*v - dot(f, d)*t) / denom
        b = (u*dot(f, d) - dot(e, d)*t) / denom
        err = d - e*a[:, None] - f*b[:, None]
        dist = np.sqrt(dot(err, err))
        keep = valid[r+1-k, c+k] & valid[r+1, c+1]
        keep &= (det > 1) & (u <= 100) & (v <= 100) & (dot(e-f, e-f) <= 100)
        keep &= (a >= 0) & (b >= 0) & (a+b <= 1) & (dist <= 6)
        n = keep.sum()
        triangles.append(np.c_[i[keep], np.full(n, winding), r[keep], c[keep],
                               np.full(n, k), dist[keep], a[keep], b[keep]])
    hits = np.vstack(triangles)
    hits = hits[np.argsort(hits[:, 5])]
    return hits[np.unique(hits[:, 0], return_index=True)[1]]


def replay(directory):
    points = np.loadtxt(HERE / "139-route.csv", delimiter=",", skiprows=1)[:, 3:6]
    tree = cKDTree(points)
    with (HERE / "reference.csv").open() as f:
        winding = {r["segment"]: int(r["winding"]) for r in csv.DictReader(f)}
    with (HERE / "surfaces.csv").open() as f:
        rows = list(csv.DictReader(f))
    records = []
    for row in rows:
        w = winding[row["folder"].split("/")[0]]
        records.append(project(points, tree, read_grid(directory, row), w, int(row["valid"])))
    hit = np.vstack(records)
    expected = np.loadtxt(HERE / "projections.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(hit[np.lexsort((hit[:, 1], hit[:, 5], hit[:, 0]))],
                               expected, rtol=0, atol=1.e-7)
    print(f"Matched {len(hit):,} projections across {len(records)} registered surfaces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("segments", type=Path, help="Local PHerc0139/segments directory")
    replay(parser.parse_args().segments)
