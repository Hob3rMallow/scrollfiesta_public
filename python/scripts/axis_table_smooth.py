"""Smooth a derived axis table into a physically plausible curve.

The per-slab estimates of scroll_axis_track carry ~20-30 vox of estimator
noise (the umbilicus void is a 150-200 vox irregular cavity); the
straightening lane turns slab-to-slab jitter into alternating shear, which
bakes as marbling.  The umbilicus is a smooth curve, so the table is
smoothed with a robust local polynomial (LOESS-style, quadratic, window of
+-`--window` slabs, 3 rounds of biweight reweighting on the residuals),
using ONLY rows whose status is lock or interp; extrapolated rows are
recomputed from the smooth trend.  Residuals are reported so the smoothing
never hides a real disagreement (a residual over `--max-residual` is
listed in the header and left visible in the sections).

    py -m uv run --project python python/scripts/axis_table_smooth.py \
        --in output/<tag>.axis.csv \
        --out output/<tag>_smooth.axis.csv --window 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np


def load_rows(path: Path):
    header, rows = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            header.append(line)
            continue
        parts = line.split(",")
        if len(parts) < 4:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2]), parts[3].strip()))
        except ValueError:
            continue
    return header, rows


def loess(z: np.ndarray, v: np.ndarray, zq: np.ndarray, window: float, rounds: int = 3) -> np.ndarray:
    out = np.zeros_like(zq)
    robust = np.ones_like(v)
    for _ in range(rounds):
        fitted = np.zeros_like(v)
        for i, zi in enumerate(z):
            w = np.clip(1 - (np.abs(z - zi) / window) ** 3, 0, 1) ** 3 * robust
            A = np.stack([np.ones_like(z), z - zi, (z - zi) ** 2], axis=1)
            sw = np.sqrt(w)
            coef, *_ = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)
            fitted[i] = coef[0]
        res = v - fitted
        s = np.median(np.abs(res)) * 1.4826 + 1e-6
        robust = np.clip(1 - (res / (6 * s)) ** 2, 0, 1) ** 2
    for j, zq_j in enumerate(zq):
        w = np.clip(1 - (np.abs(z - zq_j) / window) ** 3, 0, 1) ** 3 * robust
        if w.sum() < 1.0 or (w > 0.05).sum() < 4:
            # thin or no support (past the ends): linear trend of the nearest 4 rows
            k = np.argsort(np.abs(z - zq_j))[:4]
            A = np.stack([np.ones(4), z[k] - zq_j], axis=1)
            coef, *_ = np.linalg.lstsq(A, v[k], rcond=None)
            out[j] = coef[0]
            continue
        A = np.stack([np.ones_like(z), z - zq_j, (z - zq_j) ** 2], axis=1)
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)
        out[j] = coef[0]
    return out


def output_z_range(header, rows, slab, z0=None, z1=None):
    """Return inclusive slab-centre bounds, retaining abstained end slabs."""
    if z0 is not None or z1 is not None:
        if z0 is None or z1 is None:
            raise ValueError("--z0 and --z1 must be supplied together")
        return float(z0), float(z1)
    for line in header:
        match = re.search(r"\bz\s*\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)", line)
        if match:
            lo, hi = map(float, match.groups())
            return lo + 0.5 * slab, hi - 0.5 * slab
    return min(row[0] for row in rows), max(row[0] for row in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=float, default=3.0, help="half-window in slabs")
    ap.add_argument("--slab", type=float, default=64.0)
    ap.add_argument("--z0", type=float, help="first output slab centre")
    ap.add_argument("--z1", type=float, help="last output slab centre")
    ap.add_argument("--max-residual", type=float, default=40.0)
    args = ap.parse_args()
    header, rows = load_rows(args.inp)
    # evaluate on EVERY slab between the table's ends, so abstained rows are
    # bridged by the smooth curve rather than left to the loader's interpolation
    z_first, z_last = output_z_range(
        header, rows, args.slab, args.z0, args.z1)
    z_all = np.arange(z_first, z_last + 0.5 * args.slab, args.slab)
    good = [r for r in rows if r[3] in ("lock", "interp")]
    if len(good) < 4:
        raise ValueError("axis smoothing needs at least four locked/interpolated rows")
    z = np.array([r[0] for r in good]); y = np.array([r[1] for r in good]); x = np.array([r[2] for r in good])
    win = args.window * args.slab
    ys = loess(z, y, z_all, win); xs = loess(z, x, z_all, win)
    yg = loess(z, y, z, win); xg = loess(z, x, z, win)
    res = np.hypot(y - yg, x - xg)
    slopes = np.hypot(np.diff(ys), np.diff(xs)) / np.diff(z_all)
    lines = [f"# smoothed by python/scripts/axis_table_smooth.py: robust local quadratic, window +-{args.window:.0f} slabs, from {args.inp}",
             f"# residual of the {len(good)} locked/interp rows to the smooth curve: p50 {np.median(res):.1f} p90 {np.percentile(res, 90):.1f} max {res.max():.1f} vox; max slope {slopes.max():.3f}"]
    big = [f"{zz:.0f}:{rr:.0f}" for zz, rr in zip(z, res) if rr > args.max_residual]
    lines.append("# rows disagreeing with the smooth curve by more than %.0f vox: %s" % (args.max_residual, " ".join(big) if big else "none"))
    z_lock_lo, z_lock_hi = z.min(), z.max()
    out = [h for h in header if not h.startswith("# columns")] + lines + ["# columns: z,y,x,status,residual_vox"]
    for zz, yy, xx in zip(z_all, ys, xs):
        st = "smooth" if z_lock_lo <= zz <= z_lock_hi else "smooth-extrap"
        r_here = res[np.argmin(np.abs(z - zz))] if np.min(np.abs(z - zz)) < 1 else -1.0
        out.append(f"{zz:.1f},{yy:.2f},{xx:.2f},{st},{r_here:.1f}")
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(lines[1:]))
    print(f"wrote {args.out} ({len(z_all)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
