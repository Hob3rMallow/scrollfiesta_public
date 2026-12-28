"""Reject ambiguous CT samples in a TIFXYZ reader, using all candidate triangle owners."""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile


def conflicting_nodes(nodes, xyz, uv, faces, limit):
    """Check barycentric owners at integer nodes, including overlapping triangles.

    Use the same local UV grid as the exported nodes. Rasterization clips the
    search rectangle, not the source triangles. A crop can include vertices
    outside its borders. Input xyz and the three node channels use XYZ order.
    """
    h, w, _ = nodes.shape
    xyz = np.asarray(xyz, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    faces = np.asarray(faces)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2)
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or not len(faces) or faces.min() < 0 or faces.max() >= len(xyz)
            or not np.isfinite(uv).all() or not np.isfinite(xyz).all()):
        raise ValueError('Expected finite xyz[N,3], uv[N,2] and integer faces[M,3]')
    bad = np.zeros((h, w), bool)
    for start in range(0, len(faces), 32768):
        tri = faces[start:start+32768]
        coords = uv[tri]
        low = np.ceil(coords.min(1)).clip((0, 0), (w, h)).astype(np.int64)
        high = np.floor(coords.max(1)).clip((-1, -1), (w-1, h-1)).astype(np.int64)
        extent = (high-low+1).clip(min=0)
        a, b, c = coords.transpose(1, 2, 0)
        e, l = b-a
        m, n = c-a
        det = e*n-l*m
        counts = extent[:, 0]*extent[:, 1]
        counts[np.abs(det) < 1e-12] = 0
        end = counts.cumsum()
        # Bound temporary memory even if a triangle spans the whole crop.
        for k in range(0, int(end[-1]), 262144):
            ix = np.arange(k, min(k+262144, end[-1]), dtype=np.int64)
            f = np.searchsorted(end, ix, side='right')
            offset = ix-(end[f]-counts[f])
            x = low[f, 0]+offset % extent[f, 0]
            y = low[f, 1]+offset // extent[f, 0]
            u = x-a[0, f]
            v = y-a[1, f]
            s = (u*n[f]-v*m[f])/det[f]
            t = (v*e[f]-u*l[f])/det[f]
            keep = (s >= -1e-9) & (t >= -1e-9) & (s+t <= 1+1e-9)
            s, t = s[keep, None], t[keep, None]
            x, y, f = x[keep], y[keep], f[keep]
            # Form differences before interpolation. In particular, identical
            # depth values must remain identical right at the distance limit.
            base = xyz[tri[f, 0]]
            pt = base + s*(xyz[tri[f, 1]]-base) + t*(xyz[tri[f, 2]]-base)
            far = ((nodes[y, x]-pt)**2).sum(1) > limit**2
            bad[y[far], x[far]] = True
    return bad


def screen(nodes, xyz, uv, faces, valid, limit=4.5):
    """Return uint8 cause bits on the complete-stencil cell grid.

    Bit 0 means incompatible triangle support. Bit 1 means an excessive
    adjacent node distance. Bit 2 means the stencil is incomplete.
    Unused cells remain zero and stay invalid in the output mask.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    valid = np.asarray(valid)
    if nodes.ndim != 3 or nodes.shape[-1] != 3 or min(nodes.shape[:2]) < 3:
        raise ValueError('Expected a H x W x 3 array with XYZ channels')
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('Expected a finite positive distance bound')
    h, w = nodes.shape[0]-2, nodes.shape[1]-2
    if valid.shape != (h, w) or valid.dtype.kind not in 'bui':
        raise ValueError('Validity must be an integer mask of shape (H-2, W-2)')
    active = valid != 0
    owner = conflicting_nodes(nodes, xyz, uv, faces, limit)
    complete = np.isfinite(nodes).all(2) & (nodes[:, :, 2] > 0)
    offsets = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]
    flags = np.zeros((h, w), dtype=np.uint8)
    loc = []
    for y, x in offsets:
        flags[owner[y:y+h, x:x+w]] |= 1
        flags[~complete[y:y+h, x:x+w]] |= 4
        loc.append(nodes[y:y+h, x:x+w])
    for i, j in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5)]:
        flags[((loc[i]-loc[j])**2).sum(2) > limit**2] |= 2
    flags[~active] = 0
    flags[flags & 4 != 0] = 4
    return flags


def apply_mask(valid, flags, ct=None):
    """Copy, then zero every withheld profile. Never change the input arrays."""
    mask = np.asarray(valid).copy()
    if mask.shape != flags.shape:
        raise ValueError('Mask and decision dimensions differ')
    mask[flags != 0] = 0
    if ct is None:
        return mask, None
    data = np.asarray(ct).copy()
    if data.ndim not in (2, 3) or data.shape[-2:] != mask.shape:
        raise ValueError('Expected one CT plane or a depth-first CT stack matching the mask')
    data[..., flags != 0] = 0
    return mask, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nodes', type=Path, help='Folder with x.tif, y.tif, z.tif')
    parser.add_argument('mesh', type=Path, help='NPZ with xyz, uv and faces arrays')
    parser.add_argument('valid', type=Path, help='Cell validity TIFF')
    parser.add_argument('out', type=Path, help='New destination folder')
    parser.add_argument('--ct', type=Path, help='Optional grayscale TIFF or depth-first stack')
    parser.add_argument('--limit', type=float, default=4.5)
    args = parser.parse_args()
    nodes = np.stack([tifffile.imread(args.nodes/(ax+'.tif')) for ax in 'xyz'], -1)
    valid = tifffile.imread(args.valid)
    with np.load(args.mesh, allow_pickle=False) as z:
        flags = screen(nodes, z['xyz'], z['uv'], z['faces'], valid, args.limit)
    ct = tifffile.imread(args.ct) if args.ct else None
    mask, out = apply_mask(valid, flags, ct)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, arr in [('reason', flags), ('valid', mask), ('ct', out)]:
        if arr is not None:
            path = args.out/(name+'.tif')
            tifffile.imwrite(path, arr, photometric='minisblack')
            np.testing.assert_array_equal(tifffile.imread(path), arr)
    stats = dict(original=int(np.count_nonzero(valid)), kept=int(np.count_nonzero(mask)),
                 withheld=int(np.count_nonzero(flags)), limit=args.limit,
                 counts={str(i): int(np.count_nonzero(flags == i)) for i in [1, 2, 3, 4]})
    (args.out/'counts.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
