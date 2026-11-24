#!/usr/bin/env python3
"""Extend the umbilicus table above the mesh estimator's last lock, from the CT.

`scroll_axis_track` derives the axis from the mesh's wrap normals and abstains
in the scroll's crumpled top (measured: it locks to z 6624 and the rows above
are EXTRAPOLATED, ~70 vox off by z 6880).  The CT still shows the umbilicus
plainly there: a dark VOID surrounded by bright wraps.

This finds that void per z slab and appends the rows.  For each slab it takes a
z slice, searches a window around the incoming curve, and scores each candidate
centre by how dark a disc of radius `--void-r` is around it relative to the
annulus just outside -- the same void test the tracker's seed search uses, but
read from the CT rather than from mesh density.  The best candidate is refined
by a local centroid of darkness, and a row is written only when the contrast
clears `--min-contrast`; otherwise the slab is skipped and left to
interpolation, so a bad slab cannot invent a centre.

    py -m uv run --project python python/scripts/axis_extend_ct_void.py \
        --axis-table configs/axis.csv \
        --raw-zarr <zarr> --z0 6688 --z1 7040 --out output/axis_extended.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr


def read_table(path: Path):
    rows, header = [], []
    for line in path.read_text().splitlines():
        if line.strip().startswith("#") or not line.strip():
            header.append(line)
            continue
        p = line.split(",")
        try:
            rows.append((float(p[0]), float(p[1]), float(p[2]),
                         p[3] if len(p) > 3 else "smooth"))
        except (ValueError, IndexError):
            header.append(line)
    rows.sort(key=lambda r: r[0])
    return header, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis-table", type=Path, required=True)
    ap.add_argument("--raw-zarr", type=Path, required=True)
    ap.add_argument("--z0", type=float, required=True)
    ap.add_argument("--z1", type=float, required=True)
    ap.add_argument("--slab", type=float, default=64.0)
    ap.add_argument("--search", type=float, default=180.0, help="half-width of the centre search, vox")
    ap.add_argument("--step", type=float, default=8.0, help="search grid step, vox")
    ap.add_argument("--void-r", type=float, default=45.0, help="radius of the dark disc, vox")
    ap.add_argument("--ring", type=float, default=45.0, help="thickness of the bright annulus outside it")
    ap.add_argument("--min-contrast", type=float, default=12.0, help="annulus mean minus disc mean, CT units")
    ap.add_argument("--max-jump", type=float, default=120.0,
                    help="max move from the FIRST reference (the extrapolated curve): this one "
                         "step is the correction to the extrapolation")
    ap.add_argument("--max-slope", type=float, default=0.5,
                    help="after that first correction, the centre may move at most this times the "
                         "slab height between consecutive rows -- the tracker's own slope limit, "
                         "which is what stops the search chasing a different void")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    header, rows = read_table(a.axis_table)
    tz = np.array([r[0] for r in rows]); ty = np.array([r[1] for r in rows]); tx = np.array([r[2] for r in rows])
    vol = zarr.open_group(str(a.raw_zarr), mode="r")["0"]
    shape = np.asarray(vol.shape)
    print(f"table covers z {tz.min():.0f}..{tz.max():.0f} ({len(rows)} rows); extending to {a.z1:.0f}")

    prev = (float(np.interp(a.z0, tz, ty)), float(np.interp(a.z0, tz, tx)))
    added = []
    zvals = np.arange(a.z0, a.z1 + 1, a.slab)
    for z in zvals:
        zi = int(round(z))
        if zi < 0 or zi >= shape[0]:
            continue
        rad = a.void_r + a.ring + 4
        lo_y = max(0, int(prev[0] - a.search - rad)); hi_y = min(shape[1], int(prev[0] + a.search + rad))
        lo_x = max(0, int(prev[1] - a.search - rad)); hi_x = min(shape[2], int(prev[1] + a.search + rad))
        try:
            plane = np.asarray(vol[zi:zi + 1, lo_y:hi_y, lo_x:hi_x], dtype=np.float32)[0]
        except Exception as exc:
            print(f"  z {z:.0f}: {exc}")
            continue
        gy, gx = np.mgrid[0:plane.shape[0], 0:plane.shape[1]]
        best = None
        cy = np.arange(prev[0] - a.search, prev[0] + a.search + 1, a.step)
        cx = np.arange(prev[1] - a.search, prev[1] + a.search + 1, a.step)
        for yy in cy:
            for xx in cx:
                py, px = yy - lo_y, xx - lo_x
                if py < rad or px < rad or py >= plane.shape[0] - rad or px >= plane.shape[1] - rad:
                    continue
                d2 = (gy - py) ** 2 + (gx - px) ** 2
                disc = d2 <= a.void_r ** 2
                ring = (d2 > a.void_r ** 2) & (d2 <= (a.void_r + a.ring) ** 2)
                if disc.sum() < 100 or ring.sum() < 100:
                    continue
                score = float(plane[ring].mean() - plane[disc].mean())
                if best is None or score > best[0]:
                    best = (score, yy, xx)
        if best is None or best[0] < a.min_contrast:
            print(f"  z {z:.0f}: no void (best contrast {0.0 if best is None else best[0]:.1f} "
                  f"< {a.min_contrast}); skipped")
            continue
        # refine: centroid of darkness inside the winning disc
        score, yy, xx = best
        py, px = yy - lo_y, xx - lo_x
        d2 = (gy - py) ** 2 + (gx - px) ** 2
        disc = d2 <= a.void_r ** 2
        w = np.clip(120.0 - plane, 0, None) * disc
        if w.sum() > 0:
            yy = lo_y + float((w * gy).sum() / w.sum())
            xx = lo_x + float((w * gx).sum() / w.sum())
        move = float(np.hypot(yy - prev[0], xx - prev[1]))
        limit = a.max_jump if not added else a.max_slope * a.slab
        if move > limit:
            print(f"  z {z:.0f}: centre moved {move:.0f} vox (> {limit:.0f}); skipped")
            continue
        print(f"  z {z:.0f}: void centre ({yy:.1f}, {xx:.1f}) contrast {score:.1f}, moved {move:.0f} vox")
        added.append((float(z), yy, xx))
        prev = (yy, xx)

    if not added:
        print("no rows added")
        return 1
    if a.out:
        keep = [r for r in rows if r[0] < a.z0]
        lines = list(header)
        lines.append(f"# extended above z {a.z0:.0f} by axis_extend_ct_void.py "
                     f"(CT void centroid; contrast >= {a.min_contrast}, void r {a.void_r}, "
                     f"ring {a.ring}, max jump {a.max_jump}): {len(added)} row(s)")
        for r in keep:
            lines.append("%.1f,%.2f,%.2f,%s" % (r[0], r[1], r[2], r[3]))
        for z, y, x in added:
            lines.append("%.1f,%.2f,%.2f,ct-void" % (z, y, x))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {a.out} ({len(keep)} kept + {len(added)} new rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
