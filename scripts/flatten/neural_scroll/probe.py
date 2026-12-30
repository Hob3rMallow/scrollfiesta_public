"""Does the fit stay on one sheet? Take two points of one connected piece of mesh and see which turn is nearest to each.

If the meshes are right, both must give the same turn, apart from the step at the seam. A fit that drifts from one
sheet to the next fails this test, however close it stays to the prediction. This is consistency with the meshes, not
proof: a mesh that joins two sheets by mistake counts against a good fit."""
import argparse
import math
from pathlib import Path

import numpy as np

import frame as fr
from flux import coords
from mesh_evidence import SAMPLE


def pairs(frame, source, count, near=40., far=240., seed=3501):
    """Pairs of points of one piece, near to far voxels apart, away from the axis and not seen edge on."""
    data = np.memmap(source, SAMPLE, 'r')
    n = np.bincount(data['chart'].clip(min=0))
    order = np.argsort(data['chart'], kind='stable')
    starts = n.cumsum() - n
    use = np.flatnonzero(n >= 8)
    rng = np.random.default_rng(seed)
    ids = rng.choice(use, size=count * 4, p=n[use] / n[use].sum())
    a, b = (rng.random((2, len(ids))) * n[ids]).astype(int) + starts[ids]
    q = data[order[np.stack((a, b), axis=1)]]
    z, y, x, r = coords(q.reshape(-1), frame)
    phi = (frame.direction * np.arctan2(y, x) / math.tau) % 1.
    facing = np.abs((q['normal'].reshape(-1, 3)[:, 1:] * np.column_stack((y, x))).sum(1)) / r
    p = np.stack((z - frame.bounds[0], phi, r, facing), axis=-1).reshape(-1, 2, 4)
    length = np.linalg.norm(q['zyx'][:, 1] - q['zyx'][:, 0], axis=1)
    inner = min(300., .3 * frame.radii)
    ok = ((length >= near) & (length <= far) & (p[:, :, 2].min(1) > inner) & (p[:, :, 3].min(1) > .65)
          & (p[:, :, 0].min(1) >= 0) & (p[:, :, 0].max(1) <= frame.height - 1))
    return p[np.flatnonzero(ok)[:count]]


def closest(grid, p, stride):
    """Nearest turn at each point, and how far away it is."""
    z, phi, r = p[:, :3].T
    rows, turns, n = grid.shape
    h = np.clip(z / stride, 0, rows - 1)
    y = np.minimum(h.astype(int), rows - 2)
    az = phi * n
    a = np.minimum(az.astype(int), n - 1)

    def row(y):
        v, u = grid[y, :, a], grid[y, :, (a + 1) % n]
        seam = a == n - 1                                       # past the seam a turn goes on under the next number
        u[seam, :-1] = u[seam, 1:]
        return v + (u - v) * (az - a)[:, None]
    w = (h - y)[:, None]
    radii = (1 - w) * row(y) + w * row(y + 1)
    k = np.argmin(abs(radii - r[:, None]), 1)
    return k, np.abs(radii[np.arange(len(p)), k] - r)


def run(root, mode='mesh', count=200000):
    frame = fr.load(root)
    if not fr.read(frame.root / (mode + '.json')).get('connected'):
        raise ValueError('This test needs a mesh with connected pieces, not the meshes of single cubes')
    p = pairs(frame, frame.root / (mode + '.samples'), count)
    if len(p) < 500:
        raise ValueError('Too few pairs')
    grid = np.load(frame.root / 'fit' / 'radii.npy', mmap_mode='r')
    flat = p.reshape(-1, 4)
    order = np.argsort(flat[:, 0], kind='stable')               # read the grid row by row
    k, e = np.empty(len(flat), int), np.empty(len(flat))
    for i in range(0, len(order), 40000):
        s = order[i:i + 40000]
        k[s], e[s] = closest(grid, flat[s], fr.DZ)
    k, e = k.reshape(-1, 2), e.reshape(-1, 2)
    same = k[:, 1] - k[:, 0] + np.rint(p[:, 1, 1] - p[:, 0, 1]) == 0
    close = e.max(1) <= 3.
    out = dict(pairs=len(p), both_within_3=float(close.mean()), same_turn=float(same.mean()),
               same_turn_when_close=float(same[close].mean()) if close.any() else 0.,
               distance_p50_90=np.percentile(e, [50, 90]).tolist())
    fr.write(frame.root / 'fit' / 'probe.json', out)
    print(f'{len(p):,} pairs on one piece of mesh: both within 3 voxels {100 * out["both_within_3"]:.0f}%, '
          f'and of those on the same turn {100 * out["same_turn_when_close"]:.0f}%', flush=True)
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('root', type=Path)
    a.add_argument('--mode', default='mesh')
    a.add_argument('--count', type=int, default=200000)
    run(**vars(a.parse_args()))
