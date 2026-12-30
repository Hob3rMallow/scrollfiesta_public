"""Write the fitted sheet as tifxyz segments, the surface format of VC3D and the renderers around it.

The strip is cut into windows. A grid point is only kept where the prediction shows papyrus at the surface, so the
places the fit had to invent (gaps, missing papyrus, space outside the scroll) are left empty."""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

import frame as fr
from query import Surface


def support(surface, f0, t, z, r, reach=3, level=128):
    """True where the prediction reaches the level within a few voxels of the surface along the ray."""
    m = surface.layout
    row = np.clip(np.rint(z / m['z_stride']).astype(int), 0, f0.shape[0] - 1)
    ray = np.rint(t * m['angles']).astype(int) % m['angles']
    out = np.zeros(t.shape, bool)
    for d in range(-reach, reach + 1):
        k = np.rint(r).astype(int) + d
        ok = (k >= 0) & (k < f0.shape[2])
        out |= ok & (f0[row, ray, np.clip(k, 0, f0.shape[2] - 1)] >= level)
    return out


def run(root, dest, step=20, window=20000, x0=0, x1=None, prefix=None, keep=.5):
    """step: strip pixels between grid points. window: pixels of strip per segment. keep: share of the 5 x 5 grid points
    around a point that must have support."""
    s = Surface(root)
    f0 = np.load(s.frame.root / 'f0.npy', mmap_mode='r')
    m = s.layout
    dest = Path(dest)
    prefix = prefix or ('neural_' + s.frame.name if s.frame.name else 'neural')
    x1 = min(x1 or m['strip_width'], m['strip_width'])
    y = np.arange(0, m['strip_height'], step)
    done = []
    for k, start in enumerate(range(x0, x1, window)):
        x = np.arange(start, min(start + window + step, x1), step)      # one column shared with the next window
        if len(x) < 2:
            continue
        gx, gy = np.meshgrid(x, y)
        t, z, r = s.place(gx, gy)
        good = ndimage.uniform_filter(support(s, f0, t, z, r).astype('f4'), 5, mode='constant') >= keep
        if not good.any():
            continue
        xyz = s.xyz(gx, gy).astype('f4')
        name = f'{prefix}_x{start:07d}'
        folder = dest / name
        folder.mkdir(parents=True)
        for c, axis in enumerate('xyz'):
            tifffile.imwrite(folder / (axis + '.tif'), np.where(good, xyz[..., c], np.float32(-1)))
        p = xyz[good]
        fr.write(folder / 'meta.json', dict(
            type='seg', format='tifxyz', uuid=name, name=name, bbox=[p.min(0).tolist(), p.max(0).tolist()],
            # Grid points per voxel, as VC3D defines it: one every 20 voxels is 0.05.
            scale=[1 / step, 1 / step], source='neural scroll fit', strip_origin=[start, 0],
            turns=[float(t.min()) + m['first_turn'], float(t.max()) + m['first_turn']],
            supported=round(float(good.mean()), 4)))
        done.append(name)
        print(f'{name}: {len(x)} x {len(y)} points, {100 * good.mean():.0f}% on the prediction', flush=True)
    if not done:
        raise ValueError('No part of the strip lies on the prediction')
    return done


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path, help='folder for the segments, for example the paths folder of a volume package')
    p.add_argument('--step', type=int, default=20)
    p.add_argument('--window', type=int, default=20000)
    p.add_argument('--from', dest='x0', type=int, default=0, help='first strip pixel')
    p.add_argument('--to', dest='x1', type=int, help='last strip pixel')
    p.add_argument('--prefix')
    run(**vars(p.parse_args()))
