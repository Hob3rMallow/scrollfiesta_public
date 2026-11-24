#!/usr/bin/env python3
"""Does the flatten lane need a frame perpendicular to the umbilicus, or is a
per-slice translation enough?

The lane slices the scroll at z = const and measures radius in that plane.
Where the umbilicus is tilted by an angle t from +Z, a z-plane cuts a wrap in
an ellipse: the apparent radius is r/cos(t) in the drift direction and r
across it, so ONE wrap appears to span r*(1/cos t - 1) voxels of radius.  With
a 9.5 vox pitch that is a fraction of a wrap at small r and several wraps at
large r -- the certificate cannot tell those apart.

This measures the effect on real geometry.  For every vertex of a mesh it
computes
    r_plane   radius in the z = const plane about the local umbilicus centre
    r_perp    radius perpendicular to the local axis tangent (the exact local
              frame): |d - (d.T)T|
and compares the sharpness of the wrap comb in each: a histogram of radius
over a z-band shows the wraps as peaks 9.5 vox apart, and the better frame is
the one whose comb is sharper (higher peak-to-valley contrast at the pitch
frequency).

    py -m uv run --project python python/scripts/axis_frame_compare.py \
        --mesh <world-frame mesh.vmesh> \
        --axis-table configs/axis.csv \
        --out <dir> --tag 10x3x3 [--pitch 9.5]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

VMESH_HEADER = struct.Struct("<8sIIIIQQQQQ")


def load_vmesh_verts(path: Path, with_faces: bool = False):
    with path.open("rb") as fh:
        raw = fh.read(VMESH_HEADER.size)
    magic, ver, endian, flags, hb, nv, nf, vo, uo, fo = VMESH_HEADER.unpack(raw)
    if magic != b"VESMESH1":
        raise ValueError(f"{path}: not a VESMESH1 file")
    v = np.array(np.memmap(path, dtype="<f4", mode="r", offset=vo, shape=(nv, 3)), dtype=np.float64)
    if not with_faces:
        return v
    f = np.array(np.memmap(path, dtype="<i4", mode="r", offset=fo, shape=(nf, 3)), dtype=np.int64)
    return v, f


def load_axis(path: Path):
    z, y, x = [], [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        try:
            z.append(float(p[0])); y.append(float(p[1])); x.append(float(p[2]))
        except (ValueError, IndexError):
            continue
    o = np.argsort(z)
    return np.asarray(z)[o], np.asarray(y)[o], np.asarray(x)[o]


def comb_contrast(r: np.ndarray, pitch: float, rmin: float, rmax: float):
    """Peak-to-valley contrast of the wrap comb: how much of the radial
    histogram's energy sits at the pitch frequency."""
    sel = (r >= rmin) & (r < rmax)
    if sel.sum() < 5000:
        return None
    rr = r[sel]
    bins = np.arange(rmin, rmax + 0.25, 0.25)
    h, _ = np.histogram(rr, bins=bins)
    h = h.astype(np.float64)
    # remove the smooth trend (r-dependent density) with a wide moving average
    k = int(round(3 * pitch / 0.25)) | 1
    trend = np.convolve(h, np.ones(k) / k, mode="same")
    d = h - trend
    good = trend > 0
    if good.sum() < 100:
        return None
    d = d[good]
    tr = trend[good]
    # amplitude at the pitch frequency vs total variance
    n = d.size
    freqs = np.fft.rfftfreq(n, d=0.25)
    sp = np.abs(np.fft.rfft(d * np.hanning(n)))
    f0 = 1.0 / pitch
    band = (freqs > f0 * 0.75) & (freqs < f0 * 1.25)
    if band.sum() == 0:
        return None
    peak = sp[band].max()
    total = np.sqrt(np.sum(sp[1:] ** 2))
    # also a direct contrast: fold the radius modulo pitch and measure the
    # peak-to-mean of the folded profile
    ph = np.mod(rr, pitch)
    hp, _ = np.histogram(ph, bins=np.linspace(0, pitch, 25))
    hp = hp.astype(np.float64)
    contrast = (hp.max() - hp.min()) / max(1.0, hp.mean())
    return {"n": int(sel.sum()), "pitch_energy": float(peak / max(total, 1e-9)),
            "fold_contrast": float(contrast),
            "best_period": float(1.0 / freqs[band][np.argmax(sp[band])]) if band.sum() else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--axis-table", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tag", default="frame")
    ap.add_argument("--pitch", type=float, default=9.5)
    ap.add_argument("--zband", type=float, default=128.0, help="z band per comparison")
    ap.add_argument("--rband", type=float, default=100.0, help="radius band per comparison")
    ap.add_argument("--max-verts", type=int, default=12_000_000)
    args = ap.parse_args()

    v_all, faces = load_vmesh_verts(args.mesh, with_faces=True)
    v = v_all
    if len(v) > args.max_verts:
        idx = np.random.default_rng(7).choice(len(v), args.max_verts, replace=False)
        v = v[idx]
    tz, ty, tx = load_axis(args.axis_table)
    z = v[:, 0]
    ay = np.interp(z, tz, ty)
    ax = np.interp(z, tz, tx)
    # local tangent of the axis curve, unit, from the table's own slope
    dy = np.gradient(ty, tz)
    dx = np.gradient(tx, tz)
    sy = np.interp(z, tz, dy)
    sx = np.interp(z, tz, dx)
    tnorm = np.sqrt(1.0 + sy * sy + sx * sx)
    T = np.stack([np.ones_like(sy), sy, sx], axis=1) / tnorm[:, None]
    d = np.stack([np.zeros_like(z), v[:, 1] - ay, v[:, 2] - ax], axis=1)
    r_plane = np.hypot(d[:, 1], d[:, 2])
    dt = np.sum(d * T, axis=1)
    perp = d - dt[:, None] * T
    r_perp = np.linalg.norm(perp, axis=1)
    slope = np.hypot(sy, sx)
    tilt = np.degrees(np.arctan(slope))
    print(f"{args.tag}: {len(v)} verts, z {z.min():.0f}..{z.max():.0f}; "
          f"axis tilt p50 {np.percentile(tilt,50):.1f} deg p90 {np.percentile(tilt,90):.1f} deg "
          f"(slope p50 {np.percentile(slope,50):.3f} p90 {np.percentile(slope,90):.3f})")
    print(f"  radius: plane p50 {np.percentile(r_plane,50):.0f}, perpendicular p50 {np.percentile(r_perp,50):.0f}, "
          f"|r_plane - r_perp| p50 {np.percentile(np.abs(r_plane-r_perp),50):.2f} p90 "
          f"{np.percentile(np.abs(r_plane-r_perp),90):.2f} max {np.abs(r_plane-r_perp).max():.1f} vox "
          f"({np.percentile(np.abs(r_plane-r_perp),90)/args.pitch:.2f} pitches at p90)")

    # --- which frame is the SHEET perpendicular to?  A wrap's normal is radial,
    # so it is perpendicular to the scroll's axis: |n . T| ~ 0 for the true axis.
    # Compare the local axis tangent T with +Z over the mesh's own face normals.
    a = v_all[faces[:, 0]]; b = v_all[faces[:, 1]]; c = v_all[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    fl = np.linalg.norm(fn, axis=1)
    keep = fl > 1e-9
    fn = fn[keep] / fl[keep, None]
    area = 0.5 * fl[keep]
    fz = (a[keep, 0] + b[keep, 0] + c[keep, 0]) / 3.0
    fsy = np.interp(fz, tz, dy); fsx = np.interp(fz, tz, dx)
    fT = np.stack([np.ones_like(fsy), fsy, fsx], axis=1) / np.sqrt(1.0 + fsy * fsy + fsx * fsx)[:, None]
    cos_T = np.abs(np.sum(fn * fT, axis=1))
    cos_Z = np.abs(fn[:, 0])
    w = area / area.sum()
    print(f"  sheet normals ({keep.sum()} faces, area-weighted): |cos(n, local axis tangent)| "
          f"mean {np.sum(w*cos_T):.4f} p50 {np.percentile(cos_T,50):.4f} p90 {np.percentile(cos_T,90):.4f}")
    print(f"                                                   |cos(n, +Z)|              "
          f"mean {np.sum(w*cos_Z):.4f} p50 {np.percentile(cos_Z,50):.4f} p90 {np.percentile(cos_Z,90):.4f}")
    better = np.sum(w * (cos_T < cos_Z))
    print(f"    -> the local-axis frame is the better wrap frame for {100*better:.1f}% of the mesh area "
          f"(a wrap normal is perpendicular to the axis, so SMALLER is better)")

    rows = []
    z0 = np.floor(z.min() / args.zband) * args.zband
    while z0 < z.max():
        zs = (z >= z0) & (z < z0 + args.zband)
        if zs.sum() > 20000:
            r0 = max(30.0, np.percentile(r_plane[zs], 5))
            while r0 < np.percentile(r_plane[zs], 95):
                a = comb_contrast(r_plane[zs], args.pitch, r0, r0 + args.rband)
                b = comb_contrast(r_perp[zs], args.pitch, r0, r0 + args.rband)
                if a and b:
                    rows.append({"z0": float(z0), "r0": float(r0), "n": a["n"],
                                 "plane_fold": a["fold_contrast"], "perp_fold": b["fold_contrast"],
                                 "plane_pitch_energy": a["pitch_energy"], "perp_pitch_energy": b["pitch_energy"],
                                 "tilt_deg": float(np.percentile(tilt[zs], 50))})
                r0 += args.rband
        z0 += args.zband
    if rows:
        pf = np.array([r["plane_fold"] for r in rows])
        qf = np.array([r["perp_fold"] for r in rows])
        pe = np.array([r["plane_pitch_energy"] for r in rows])
        qe = np.array([r["perp_pitch_energy"] for r in rows])
        print(f"  {len(rows)} (z band x radius band) cells:")
        print(f"    wrap-comb fold contrast : z-plane p50 {np.median(pf):.3f}  perpendicular p50 {np.median(qf):.3f}  "
              f"perp better in {100*np.mean(qf>pf):.0f}% of cells")
        print(f"    pitch-band energy share : z-plane p50 {np.median(pe):.3f}  perpendicular p50 {np.median(qe):.3f}  "
              f"perp better in {100*np.mean(qe>pe):.0f}% of cells")
        for r in rows:
            print(f"      z {r['z0']:.0f} r {r['r0']:.0f}-{r['r0']+args.rband:.0f} tilt {r['tilt_deg']:.1f} deg n {r['n']:8d}: "
                  f"fold {r['plane_fold']:.3f} -> {r['perp_fold']:.3f}   pitch-energy {r['plane_pitch_energy']:.3f} -> {r['perp_pitch_energy']:.3f}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.tag}_frame_compare.json").write_text(json.dumps(
            {"mesh": str(args.mesh), "axis": str(args.axis_table), "pitch": args.pitch,
             "tilt_p50": float(np.percentile(tilt, 50)), "tilt_p90": float(np.percentile(tilt, 90)),
             "dr_p50": float(np.percentile(np.abs(r_plane - r_perp), 50)),
             "dr_p90": float(np.percentile(np.abs(r_plane - r_perp), 90)),
             "cells": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
