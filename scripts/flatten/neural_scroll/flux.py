"""Estimate the winding depth of every place in the box from the meshes alone, without an earlier layout.

Each surface point pushes one turn's worth of area inwards along its normal. For parallel sheets a pitch p apart, the
sum is a vector field of length 1/p that points at the axis. Its potential grows by one per turn. Gaps, overlaps and
folds make the field inconsistent, so it is projected onto the nearest gradient: a Poisson solve with free boundaries,
which pools the evidence of the whole box."""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

import frame as fr
from mesh_evidence import SAMPLE


def poisson(rhs, workers):
    h, w, d = rhs.shape

    def lap(n):
        return (4 * np.sin(np.arange(n, dtype='f4') * (np.pi / (2 * n))) ** 2)
    den = lap(h)[:, None, None] + lap(w)[None, :, None] + lap(d)[None, None, :]
    den[0, 0, 0] = 1
    freq = fft.dctn(rhs, type=2, norm='ortho', workers=workers, overwrite_x=True)
    freq /= den
    freq[0, 0, 0] = 0
    return fft.idctn(freq, type=2, norm='ortho', workers=workers, overwrite_x=True)


def contribution(rhs, field, dim):
    """D^T of a field stored at the nodes, interpolated onto the edges."""
    a, b = rhs.swapaxes(0, dim), field.swapaxes(0, dim)
    edge = .5 * (b[1:] + b[:-1])
    a[1:] += edge
    a[:-1] -= edge


def coords(sample, frame):
    z, y, x = sample['zyx'].T
    cy, cx = frame.centre(z)
    dy, dx = y - cy.astype('f4'), x - cx.astype('f4')
    return z, dy, dx, np.hypot(dx, dy).clip(.1)


def integrate(frame, mode, step=24, workers=6, subsample=1):
    """mode: names of point sets joined by +. Returns the potential, the surface density and a record."""
    lo = np.array(frame.start)
    size = np.array(frame.bounds[1::2]) - lo
    shape = (size + step - 1) // step
    n = int(shape.prod())
    field, density = np.zeros((3, n), dtype='f4'), np.zeros(n, dtype='f4')
    # Crossings of the surface per ray, by height (128 voxels) and angle (1/32 turn), for the number of turns.
    crossings = np.zeros((max(1, frame.height // 128), 32))
    area, count = 0., 0
    for stem in mode.split('+'):
        arr = np.memmap(frame.root / (stem + '.samples'), SAMPLE, 'r')[::subsample]
        for start in range(0, len(arr), 2500000):
            s = arr[start:start + 2500000]
            s = s[((s['zyx'] >= lo) & (s['zyx'] < lo + size)).all(1)]
            z, dy, dx, r = coords(s, frame)
            nz, ny, nx = s['normal'].T
            cosine = (dy * ny + dx * nx) / r
            weight = s['weight'] * subsample
            if not np.isfinite(cosine).all():
                raise ValueError('Invalid normals')
            # A surface seen edge on tells no side. Fade it out instead of guessing a sign.
            sign = -np.clip(cosine / .18, -1, 1)
            amount = weight / (step * step)
            bins = np.floor((s['zyx'] - lo) / step).astype('i4')
            index = np.ravel_multi_index(bins.T, shape, mode='clip')
            for k, c in enumerate((nz, ny, nx)):
                field[k] += np.bincount(index, weights=c * sign * amount, minlength=n).astype('f4')
            density += np.bincount(index, weights=amount, minlength=n).astype('f4')
            i = np.minimum((z - lo[0]).astype(int) * len(crossings) // frame.height, len(crossings) - 1)
            j = np.floor(np.arctan2(dy, dx) / (2 * np.pi) * 32).astype(int) % 32
            np.add.at(crossings, (i, j), np.abs(cosine) * weight / (2 * np.pi / 32 * np.maximum(r, 12)
                                                                    * frame.height / len(crossings)))
            area += float(weight.sum(dtype='f8'))
            count += len(s)
    if not count:
        raise ValueError('No surface point lies in the box')
    rhs = np.zeros(tuple(shape), dtype='f4')
    for k, a in enumerate(field):
        contribution(rhs, a.reshape(shape), k)
    del field
    depth = poisson(rhs, workers)
    stats = dict(geometric_area=area, mean_crossings=float(crossings.mean()),
                 crossings_90=float(np.percentile(crossings, 90)), samples=count, spacing=step, mode=mode,
                 subsample=subsample)
    print(f'{count:,} points, {stats["mean_crossings"]:.1f} surface crossings a ray on average, '
          f'{stats["crossings_90"]:.1f} on the fullest tenth of the rays', flush=True)
    return depth, density.reshape(shape), stats


def interpolate(depth, points, bounds, step):
    grid = ((points - np.asarray(bounds[::2], dtype='f4')) / step - .5).T
    return ndimage.map_coordinates(depth, grid, order=1, mode='nearest', prefilter=False)


def run(root, mode='mesh', step=24, subsample=1, name='flux'):
    t = time.monotonic()
    frame = fr.load(root)
    depth, density, stats = integrate(frame, mode, step, subsample=subsample)
    np.savez(frame.root / (name + '.npz'), depth=depth, density=density)
    stats['seconds'] = round(time.monotonic() - t, 2)
    fr.write(frame.root / (name + '.json'), stats)
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--mode', default='mesh', help='point sets, joined by +')
    p.add_argument('--spacing', type=int, default=24, help='voxels per grid cell')
    p.add_argument('--subsample', type=int, default=1)
    p.add_argument('--name', default='flux')
    a = p.parse_args()
    run(a.root, a.mode, a.spacing, a.subsample, a.name)
