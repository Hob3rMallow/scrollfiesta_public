"""Turn the winding depth and the surface points into training points: angle, height, turn, radius, weight.

The turn of a point is its depth minus its angle, rounded. The depth is only known up to a stretch, so it is first
spread over the given number of turns. Where the meshes agree with each other, this stage then does better: on the true
depth, depth minus angle is a whole number at every point of the sheet, and follow() finds the map from outermost to
innermost turn that comes closest to that. The same search in the wrong winding direction gives the level that chance
reaches, and the map is only used when it is clearly above it. Even then a whole turn can slip where much is missing.

Blocks of 256 voxels of height by 1/16 turn, 6% of them, are withheld for the test in train.py."""
import argparse
from pathlib import Path

import numpy as np

import frame as fr
from flux import coords, interpolate
from mesh_evidence import SAMPLE

CHUNK = 1200000


def follow(t, phi, turns, stiff=.08, per=8, fine=16):
    """Knots and values of the rising map from the estimated depth t to the depth that agrees best with the angles.

    The best of all maps, by dynamic programming: 1/8 turn of t at a time, over all depths in steps of 1/16 turn. It
    starts in the first turn, ends in the last, and stretches t by up to 2.5 on the way, at a cost."""
    n = turns * per
    knots, u = (np.arange(n) + .5) / per, (np.arange(turns * fine) + .5) / fine
    b = np.clip((t * per).astype(int), 0, n - 1)
    v = np.exp(2j * np.pi * (t - knots[b] - phi))
    v = np.bincount(b, v.real, n) + 1j * np.bincount(b, v.imag, n)
    gain = (v[:, None] * np.exp(2j * np.pi * u)).real / len(t)
    jumps = np.arange(int(2.5 * fine / per) + 1)
    cost = stiff / n * (jumps * per / fine - 1.) ** 2
    best, back = np.where(u < 1., gain[0], -np.inf), np.zeros((n, len(u)), 'i2')
    for k in range(1, n):
        reach = np.full((len(jumps), len(u)), -np.inf)
        for i, j in enumerate(jumps):
            reach[i, j:] = best[:len(u) - j] - cost[i]
        back[k] = reach.argmax(0)
        best = reach.max(0) + gain[k]
    i, path = int(np.where(u > turns - 1, best, -np.inf).argmax()), np.empty(n, int)
    for k in range(n - 1, -1, -1):
        path[k] = i
        i -= jumps[back[k, i]]
    return knots, u[path]


def agreement(t, phi):
    """1 if depth minus angle is a whole number everywhere, 0 if it is anything."""
    return float(np.abs(np.exp(2j * np.pi * (t - phi)).mean()))


def chart_phase(arr, frame, winding, sizes):
    """One phase per connected piece of mesh, so that a piece is not split between two turns.

    The angle is unwrapped around each piece's own mean direction. Pieces that reach around the axis, or whose phase
    varies too much, get little or no weight."""
    n = len(sizes)
    v = np.zeros((4, n))
    for start in range(0, len(arr), CHUNK):
        s = arr[start:start + CHUNK]
        _, y, x, r = coords(s, frame)
        for d, comp in enumerate((y / r, x / r)):
            v[d] += np.bincount(s['chart'].clip(min=0), weights=comp, minlength=n)
    centre = frame.direction * np.arctan2(v[0], v[1]) / (2 * np.pi)
    for start in range(0, len(arr), CHUNK):
        s = arr[start:start + CHUNK]
        _, y, x, r = coords(s, frame)
        angle = frame.direction * np.arctan2(y, x) / (2 * np.pi)
        idx = s['chart'].clip(min=0)
        delta = winding(s) - angle - np.rint(centre[idx] - angle)
        for d, comp in enumerate((delta, delta ** 2)):
            v[d + 2] += np.bincount(idx, weights=comp, minlength=n)
    inv = 1. / sizes.clip(min=1)
    mean = v[2] * inv
    var = np.maximum(0., v[3] * inv - mean ** 2)
    return mean, centre, (np.hypot(v[0], v[1]) * inv > .85) * np.minimum(1., .16 / (var + .001))


def store(frame, data, turns, charts=None, **record):
    """Withhold blocks and write what train.py reads. Call this yourself to train on turn numbers from elsewhere.

    data: float32, one row per point: angle in turns, 0 to 1; height in the box; turn from 0, outermost; radius in
    voxels; weight, 0 to 1. Points above 0.6 count as strong in the reports."""
    root = frame.root
    if not len(data) or not np.isfinite(data).all():
        raise ValueError('No usable training point')
    layers = max(1, -(-frame.height // 256))
    i = np.minimum((data[:, 1] // 256).astype(int), layers - 1)
    j = data[:, 2].astype(int) * 16 + np.clip((data[:, 0] * 16).astype(int), 0, 15)
    hold = np.random.default_rng(139).random((layers, turns * 16))[i, j] < .06
    names = dict(observations=data, hold=hold)
    if charts is not None:
        names['charts'] = charts
    for name, value in names.items():
        np.save(root / (name + '.npy'), value)
    record.update(turns=turns, points=len(data), withheld=int(hold.sum()), strong=int((data[:, 4] > .6).sum()),
                  radius_range=[float(data[:, 3].min()), float(data[:, 3].max())],
                  inputs={k + '.npy': fr.sha(root / (k + '.npy')) for k in names} | {'axis.csv': fr.sha(root / 'axis.csv')})
    fr.write(root / 'inputs.json', record)
    fr.write(root / 'frame.json', {**fr.read(root / 'frame.json'), 'turns': turns})
    return record


def run(root, turns, field='oriented', chart_lock=0., stride=1, margin=.15):
    """margin: how far the phases must agree above chance before the map of follow() is used. 1: never."""
    frame = fr.load(root)
    root = frame.root
    stats = fr.read(root / (field + '.json'))
    depth = np.load(root / (field + '.npz'))['depth']
    step = stats['spacing']
    first = np.memmap(root / (stats['mode'].split('+')[0] + '.samples'), SAMPLE, 'r')
    lo, hi = np.percentile(interpolate(depth, first[::29]['zyx'], frame.bounds, step), [.08, 99.92])
    scale = (turns - 1) / (hi - lo)
    offset = .5 - lo * scale
    some = np.array(first[::max(1, len(first) // 500000)])
    _, y, x, r = coords(some, frame)
    some = some[np.abs((some['normal'][:, 1] * y + some['normal'][:, 2] * x) / r) > .6]
    _, y, x, r = coords(some, frame)
    phi = np.remainder(frame.direction * np.arctan2(y, x) / (2 * np.pi), 1)
    t = interpolate(depth, some['zyx'], frame.bounds, step) * scale + offset
    maps = follow(t, phi, turns), follow(t, np.remainder(-phi, 1), turns)
    agree = agreement(np.interp(t, *maps[0]), phi)
    chance = agreement(np.interp(t, *maps[1]), np.remainder(-phi, 1))
    aligned = agree - chance > margin

    def winding(s):
        t = interpolate(depth, s['zyx'], frame.bounds, step) * scale + offset
        return np.interp(t, *maps[0]) if aligned else t
    observations, charts = [], []
    sources, base = {}, 0
    for stage in stats['mode'].split('+'):
        path = root / (stage + '.samples')
        info = fr.read(path.with_suffix('.json'))
        sources[stage] = dict(info, sha256=fr.sha(path))
        arr = np.memmap(path, SAMPLE, 'r')[::stride]
        sizes = np.bincount(arr['chart'].clip(min=0))
        best = float(np.percentile(sizes[sizes > 0], 95))
        piece = None
        if chart_lock:
            if not info.get('connected'):
                raise ValueError('--chart-lock needs a mesh with connected pieces, not the meshes of single cubes')
            piece = chart_phase(arr, frame, winding, sizes)
        for start in range(0, len(arr), CHUNK):
            s = arr[start:start + CHUNK]
            z, y, x, r = coords(s, frame)
            phi = np.remainder(frame.direction * np.arctan2(y, x) / (2 * np.pi), 1)
            phase = winding(s) - phi
            idx = s['chart'].clip(min=0)
            if piece is not None:
                local = piece[0][idx] - np.rint(piece[1][idx] - phi)
                phase = phase + np.clip(local - phase, -1., 1.) * chart_lock * piece[2][idx]
            rank = np.rint(phase)
            signed = phase - rank
            nz, ny, nx = s['normal'].T
            facing = np.abs((ny * y + nx * x) / r)
            w = .2 + .8 * np.sqrt((sizes[idx] / max(best, 1)).clip(0, 1))   # large pieces count more
            w *= np.clip(facing / .60, .1, 1)                               # a sheet seen edge on has no good radius
            w *= 1 - .38 * (2 * signed) ** 2                                # and one between two turns no good number
            z = z - frame.bounds[0]
            good = (z >= 0) & (z < frame.height) & (rank >= 0) & (rank < turns) & (r > 18) & (r < frame.radii - 1)
            observations.append(np.stack((phi, z, rank, r, w), 1)[good].astype('f4'))
            charts.append(s['chart'][good] + base)
        base += len(sizes)
    data = np.concatenate(observations)
    record = store(frame, data, turns, np.concatenate(charts), field=field, calibration=[scale, offset],
                   aligned=bool(aligned), agreement=agree, chance=chance, chart_lock=chart_lock, stride=stride,
                   sources=sources)
    print(f'{len(data):,} training points on {turns} turns, {record["withheld"]:,} withheld\n'
          f'Depth and angle agree to {agree:.2f}, chance reaches {chance:.2f}', flush=True)
    if not aligned:
        print('That is no better than chance: the meshes do not settle the turn numbers of this box. The fit will be '
              'ordered and smooth, but its turn numbers are not verified, and it can change sheets on the way.',
              flush=True)
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path)
    p.add_argument('turns', type=int, help='number of turns in the box, outermost to innermost')
    p.add_argument('--field', default='oriented')
    p.add_argument('--chart-lock', type=float, default=0., help='0 to 1: how firmly a connected piece keeps one turn')
    p.add_argument('--stride', type=int, default=1, help='use every n-th point')
    p.add_argument('--margin', type=float, default=.15, help='agreement above chance that is needed to move the turns')
    a = p.parse_args()
    run(a.root, a.turns, a.field, a.chart_lock, a.stride, a.margin)
