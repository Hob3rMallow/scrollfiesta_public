"""Cross-sections of the scroll along its umbilicus CURVE, for the eyes.

For every sample z along an axis table (the umbilicus curve c(z) as
z,y,x rows), render three panels side by side:

  A  the plain z = const CT slice about c(z)            (what the lane sees)
  B  the CT section PERPENDICULAR to the curve at c(z),
     in a parallel-transport (Bishop) frame (N1, N2)     (the scroll seen
                                                          along its own axis)
  C  the polar unwrap (theta across, r down) of panel B about c(z):
     wraps must come out HORIZONTAL when the centre and frame are right

Markers: the curve point (yellow cross), other tables' points (cyan /
magenta crosses, for A/B comparisons), the fixed manifest point (grey
square), and optional mesh crossings (red) from one or more world-frame
VESMESH1 files.  A contact sheet of panel B over all samples and a
frame.json (c, T, N1, N2 per sample) land next to the sections.

    py -m uv run --project python python/scripts/umbilicus_frame_sections.py \
        --axis-table configs/axis.csv --raw-zarr <zarr> \
        --out output/umbilicus_sections --z0 4384 --z1 7008 --step 64 \
        [--axis-table2 <other.axis.csv>] [--fixed Y X] \
        [--mesh <world-frame mesh.vmesh>] [--half 400]
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import zarr
from PIL import Image, ImageDraw

VMESH_HEADER = struct.Struct("<8sIIIIQQQQQ")


def load_axis_table(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(",")
        try:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
        except (ValueError, IndexError):
            continue
    if len(rows) < 2:
        raise ValueError(f"{path}: fewer than two axis rows")
    table = np.asarray(rows, dtype=np.float64)
    return table[np.argsort(table[:, 0])]


def eval_axis(table: np.ndarray, z: float) -> np.ndarray:
    """Linear interpolation inside the table, linear extrapolation outside."""
    zs = table[:, 0]
    if z <= zs[0]:
        lo, hi = 0, 1
    elif z >= zs[-1]:
        lo, hi = len(zs) - 2, len(zs) - 1
    else:
        hi = int(np.searchsorted(zs, z, side="right"))
        lo = hi - 1
    t = (z - zs[lo]) / (zs[hi] - zs[lo])
    return table[lo, 1:3] + t * (table[hi, 1:3] - table[lo, 1:3])


def load_vmesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        raw = handle.read(VMESH_HEADER.size)
    (magic, version, endian, flags, header_bytes, nv, nf, vertex_offset, uv_offset,
     face_offset) = VMESH_HEADER.unpack(raw)
    if magic != b"VESMESH1" or version != 1 or endian != 0x01020304:
        raise ValueError(f"{path}: not a VESMESH1 file")
    vertices = np.memmap(path, dtype="<f4", mode="r", offset=vertex_offset, shape=(nv, 3))
    faces = np.memmap(path, dtype="<i4", mode="r", offset=face_offset, shape=(nf, 3))
    return vertices, faces


class PlaneSlicer:
    """Segments of a triangle mesh cut by an arbitrary plane, projected to the
    plane's 2-D frame (u along N1, v along N2)."""

    def __init__(self, path: Path) -> None:
        self.vertices, self.faces = load_vmesh(path)
        self.v64 = np.asarray(self.vertices, dtype=np.float64)
        self.f64 = np.asarray(self.faces, dtype=np.int64)

    def cut(self, c: np.ndarray, T: np.ndarray, N1: np.ndarray, N2: np.ndarray,
            half: float) -> np.ndarray:
        d = (self.v64 - c) @ T
        near = np.abs(d) < half * 1.5
        fd = d[self.f64]
        # a face is cut when its vertices straddle the plane and at least one
        # vertex is near the window
        straddle = (fd.min(axis=1) < 0.0) & (fd.max(axis=1) > 0.0)
        straddle &= near[self.f64].any(axis=1)
        sel = np.flatnonzero(straddle)
        if sel.size == 0:
            return np.zeros((0, 2, 2))
        tri = self.v64[self.f64[sel]]           # (n, 3, 3)
        td = fd[sel]                             # (n, 3)
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = td[:, a], td[:, b]
            hit = (da < 0) != (db < 0)
            frac = np.zeros_like(da)
            frac[hit] = da[hit] / (da[hit] - db[hit])
            p = tri[:, a] + frac[:, None] * (tri[:, b] - tri[:, a])
            pts.append((hit, p))
        n = sel.size
        seg = np.zeros((n, 2, 2))
        count = np.zeros(n, dtype=np.int64)
        for hit, p in pts:
            rel = p - c
            uv = np.stack([rel @ N1, rel @ N2], axis=1)
            for k in range(2):
                take = hit & (count == k)
                seg[take, k] = uv[take]
            count += hit
        return seg[count == 2]


def bishop_frames(table: np.ndarray, zs: np.ndarray) -> list[dict]:
    """Curve point, unit tangent and a parallel-transported normal pair per z."""
    frames = []
    N1 = None
    prevT = None
    for z in zs:
        h = 32.0
        p0 = eval_axis(table, z - h)
        p1 = eval_axis(table, z + h)
        T = np.array([2 * h, p1[0] - p0[0], p1[1] - p0[1]])   # (z, y, x)
        T /= np.linalg.norm(T)
        if N1 is None:
            N1 = np.array([0.0, 1.0, 0.0])                  # +y projected
            N1 -= (N1 @ T) * T
            N1 /= np.linalg.norm(N1)
        else:
            # rotate the previous normal by the rotation taking prevT to T
            axis = np.cross(prevT, T)
            s = np.linalg.norm(axis)
            cth = float(np.clip(prevT @ T, -1.0, 1.0))
            if s > 1e-12:
                k = axis / s
                th = np.arctan2(s, cth)
                N1 = (N1 * np.cos(th) + np.cross(k, N1) * np.sin(th)
                      + k * (k @ N1) * (1 - np.cos(th)))
            N1 -= (N1 @ T) * T
            N1 /= np.linalg.norm(N1)
        N2 = np.cross(T, N1)
        c = eval_axis(table, z)
        frames.append({"z": float(z), "c": np.array([z, c[0], c[1]]), "T": T.copy(),
                       "N1": N1.copy(), "N2": N2.copy()})
        prevT = T
    return frames


def sample_plane(volume, c: np.ndarray, N1: np.ndarray, N2: np.ndarray,
                 half: int) -> np.ndarray:
    """Nearest-voxel CT samples of the plane c + u N1 + v N2, u,v in [-half, half]."""
    u = np.arange(-half, half + 1, dtype=np.float64)
    U, V = np.meshgrid(u, u, indexing="xy")               # V rows (down), U cols
    P = c[None, None, :] + U[..., None] * N1[None, None, :] + V[..., None] * N2[None, None, :]
    idx = np.rint(P).astype(np.int64)
    shape = np.asarray(volume.shape)
    lo = np.maximum(idx.reshape(-1, 3).min(axis=0), 0)
    hi = np.minimum(idx.reshape(-1, 3).max(axis=0) + 1, shape)
    out = np.zeros(U.shape, dtype=np.uint8)
    if np.any(hi <= lo):
        return out
    block = np.asarray(volume[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    rel = idx - lo
    inside = np.all((rel >= 0) & (rel < (hi - lo)), axis=-1)
    r = rel[inside]
    out[inside] = block[r[:, 0], r[:, 1], r[:, 2]]
    return out


def to_rgb(gray: np.ndarray, low: int, high: int) -> Image.Image:
    g = np.clip((gray.astype(np.float32) - low) * (255.0 / max(1, high - low)), 0, 255)
    return Image.fromarray(g.astype(np.uint8)).convert("RGB")


def polar_unwrap(panel: np.ndarray, half: int) -> np.ndarray:
    """(theta, r) resampling of a square panel about its centre: theta across
    (1 degree per column, from -pi), r down (1 vox per row)."""
    th = np.deg2rad(np.arange(360) - 180.0)
    r = np.arange(0, half, dtype=np.float64)
    R, TH = np.meshgrid(r, th, indexing="ij")
    # panel axes: rows = v (N2), cols = u (N1); theta measured from +N1 toward +N2
    uu = np.rint(half + R * np.cos(TH)).astype(np.int64)
    vv = np.rint(half + R * np.sin(TH)).astype(np.int64)
    ok = (uu >= 0) & (uu < panel.shape[1]) & (vv >= 0) & (vv < panel.shape[0])
    out = np.zeros(R.shape, dtype=np.uint8)
    out[ok] = panel[vv[ok], uu[ok]]
    return out


def draw_cross(d: ImageDraw.ImageDraw, x: float, y: float, arm: int, color) -> None:
    d.line([(x - arm, y), (x + arm, y)], fill=color, width=2)
    d.line([(x, y - arm), (x, y + arm)], fill=color, width=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis-table", type=Path, required=True, help="the curve to section along (z,y,x rows)")
    ap.add_argument("--axis-table2", type=Path, action="append", default=[], help="other tables drawn for comparison (cyan, magenta)")
    ap.add_argument("--raw-zarr", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--z0", type=float, required=True)
    ap.add_argument("--z1", type=float, required=True)
    ap.add_argument("--step", type=float, default=64.0)
    ap.add_argument("--half", type=int, default=400, help="half-width of every panel, vox")
    ap.add_argument("--window", type=int, nargs=2, default=(47, 193))
    ap.add_argument("--fixed", type=float, nargs=2, default=None, help="fixed manifest point y x (grey square)")
    ap.add_argument("--mesh", type=Path, action="append", default=[], help="world-frame VESMESH1 files to overlay (red)")
    ap.add_argument("--no-polar", action="store_true")
    args = ap.parse_args()

    table = load_axis_table(args.axis_table)
    others = [load_axis_table(p) for p in args.axis_table2]
    volume = zarr.open_group(str(args.raw_zarr), mode="r")["0"]
    slicers = [PlaneSlicer(p) for p in args.mesh]
    zs = np.arange(args.z0, args.z1 + 0.5 * args.step, args.step)
    frames = bishop_frames(table, zs)
    args.out.mkdir(parents=True, exist_ok=True)
    half = args.half
    low, high = args.window
    other_colors = [(60, 220, 255), (255, 80, 255), (255, 160, 40)]
    thumbs = []
    frame_dump = []
    z_axes = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    for fr in frames:
        z = fr["z"]
        c, T, N1, N2 = fr["c"], fr["T"], fr["N1"], fr["N2"]
        # A: plain z slice about c
        a = sample_plane(volume, c, z_axes[1], z_axes[2], half)
        # B: perpendicular section
        b = sample_plane(volume, c, N1, N2, half)
        imA, imB = to_rgb(a, low, high), to_rgb(b, low, high)
        dA, dB = ImageDraw.Draw(imA), ImageDraw.Draw(imB)
        for s in slicers:
            segA = s.cut(c, z_axes[0], z_axes[1], z_axes[2], half)
            for p, q in segA:
                dA.line([(half + p[0], half + p[1]), (half + q[0], half + q[1])], fill=(255, 60, 60), width=1)
            segB = s.cut(c, T, N1, N2, half)
            for p, q in segB:
                dB.line([(half + p[0], half + p[1]), (half + q[0], half + q[1])], fill=(255, 60, 60), width=1)
        # comparison tables in panel A (world y,x) and B (projected onto the frame)
        for k, tab in enumerate(others):
            oc = eval_axis(tab, z)
            col = other_colors[k % len(other_colors)]
            draw_cross(dA, half + (oc[1] - c[2]), half + (oc[0] - c[1]), 10, col)
            rel = np.array([0.0, oc[0] - c[1], oc[1] - c[2]])
            draw_cross(dB, half + rel @ N1, half + rel @ N2, 10, col)
        if args.fixed is not None:
            fy, fx = args.fixed
            ax, ay = half + (fx - c[2]), half + (fy - c[1])
            dA.rectangle([ax - 7, ay - 7, ax + 7, ay + 7], outline=(170, 170, 170), width=2)
            rel = np.array([0.0, fy - c[1], fx - c[2]])
            bx, by = half + rel @ N1, half + rel @ N2
            dB.rectangle([bx - 7, by - 7, bx + 7, by + 7], outline=(170, 170, 170), width=2)
        draw_cross(dA, half, half, 14, (255, 230, 40))
        draw_cross(dB, half, half, 14, (255, 230, 40))
        # frame axes in B: N1 (green, +u right) and N2 (blue, +v down) with the
        # tangent tilt written as the projection of +z
        zp = np.array([1.0, 0.0, 0.0])
        dB.line([(half, half), (half + 60 * (zp @ N1), half + 60 * (zp @ N2))], fill=(80, 255, 80), width=2)
        dA.text((6, 6), f"A  z-slice  z={z:.0f}  c=({c[1]:.1f},{c[2]:.1f})", fill=(255, 255, 0))
        dB.text((6, 6), f"B  perpendicular section  T=({T[0]:.3f},{T[1]:.3f},{T[2]:.3f})  slope {np.hypot(T[1], T[2]) / max(T[0], 1e-9):.3f}", fill=(255, 255, 0))
        panels = [imA, imB]
        if not args.no_polar:
            pol = polar_unwrap(b, half)
            imC = to_rgb(pol, low, high).resize((360 * 2, half), Image.NEAREST)
            dC = ImageDraw.Draw(imC)
            dC.text((6, 6), "C  polar of B: theta across (1 deg/col), r down; wraps must be horizontal", fill=(255, 255, 0))
            # pad to panel height
            padded = Image.new("RGB", (imC.width, imA.height), (30, 30, 30))
            padded.paste(imC, (0, 0))
            panels.append(padded)
        width = sum(p.width for p in panels) + 8 * (len(panels) - 1)
        sheet = Image.new("RGB", (width, imA.height), (30, 30, 30))
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width + 8
        sheet.save(args.out / f"section_z{int(round(z)):05d}.png", compress_level=6)
        thumbs.append(imB.resize((300, 300), Image.LANCZOS))
        frame_dump.append({"z": z, "c": c.tolist(), "T": T.tolist(), "N1": N1.tolist(), "N2": N2.tolist()})
        print(f"z {z:6.0f}: c=({c[1]:.1f}, {c[2]:.1f}) slope {np.hypot(T[1], T[2]) / max(T[0], 1e-9):.3f}")
    cols = 8
    rows = (len(thumbs) + cols - 1) // cols
    contact = Image.new("RGB", (cols * 304, rows * 304), (30, 30, 30))
    for i, t in enumerate(thumbs):
        contact.paste(t, ((i % cols) * 304, (i // cols) * 304))
    contact.save(args.out / "frame_sections_contact.png", compress_level=6)
    (args.out / "frame.json").write_text(json.dumps({
        "axis_table": str(args.axis_table), "raw_zarr": str(args.raw_zarr),
        "half": half, "frames": frame_dump}, indent=1), encoding="utf-8")
    print(f"wrote {len(thumbs)} sections + frame_sections_contact.png + frame.json -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
