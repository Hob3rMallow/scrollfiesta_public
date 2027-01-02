"""Turn the winding depth and the surface points into training points: angle, height, turn, radius, weight.

The turn of a point is its depth minus its angle, rounded. Surface crossings give a rough scale for the depth.
On the true sheet, depth minus angle is a whole number. follow() finds a rising map that comes closest to that,
free to wind as many times as the samples support. The same search in the wrong winding direction gives the level
that chance reaches, and the map is only used when it is clearly above it. Even then a whole turn can slip where
much is missing. The range of supported labels gives the number of turns for the MLP.

Blocks of 256 voxels of height by 1/16 turn, 6% of them, are withheld for the test in train.py."""
import argparse
from pathlib import Path

import numpy as np

import frame as fr
from flux import coords, interpolate
from mesh_evidence import SAMPLE

CHUNK = 1200000


def follow(t, phi, turns=None, stiff=.08, per=8, fine=16, weights=None):
    """Knots and values of the rising map from the estimated depth t to the depth that agrees best with the angles.

    The score repeats every turn, so the free search needs just one turn of states. A step across the seam
    still advances the unwrapped depth. Only a legacy fixed count constrains the start and end turns."""
    free = turns is None
    start = int(np.floor(t.min() * per)) if free else 0
    n = max(1, int(np.ceil(t.max() * per)) - start) if free else turns * per
    knots = (np.arange(n) + start + .5) / per
    u = (np.arange(fine if free else turns * fine) + .5) / fine
    b = np.clip(np.floor(t * per).astype(int) - start, 0, n - 1)

    def circular_sum(angle):
        v = np.exp(2j * np.pi * angle)
        if weights is not None:
            v = v * (weights / weights.mean())
        return np.bincount(b, v.real, n) + 1j * np.bincount(b, v.imag, n)

    slope = 1.
    if free:
        # Missing patches compress the initial depth scale. Adjacent bins give the typical angular advance
        # per step. Use its magnitude so the reverse-direction control has the same smoothness penalty.
        h = circular_sum(phi)
        slope = np.clip(abs(np.angle(np.vdot(h[:-1], h[1:]))) * per / (2 * np.pi), .4, 2.5)
    v = circular_sum(t - knots[b] - phi)
    gain = (v[:, None] * np.exp(2j * np.pi * u)).real / len(t)
    jumps = np.arange(int(2.5 * fine / per) + 1)
    cost = stiff / n * (jumps * per / fine - slope) ** 2
    best, back = np.where(u < 1., gain[0], -np.inf), np.zeros((n, len(u)), 'i2')
    prev = np.arange(len(u)) - jumps[:, None]
    if free:
        prev %= fine
    for k in range(1, n):
        reach = best[prev] - cost[:, None]
        if not free:
            reach[prev < 0] = -np.inf
        back[k] = reach.argmax(0)
        best = reach.max(0) + gain[k]
    if not free:
        best[u <= turns - 1] = -np.inf
    i, path = int(best.argmax()), np.empty(n, int)
    for k in range(n - 1, -1, -1):
        path[k] = i
        i -= jumps[back[k, i % len(u)]]
    return knots, (path + .5) / fine


def agreement(t, phi, weights=None):
    """1 if depth minus angle is a whole number everywhere, 0 if it is anything."""
    return float(np.abs(np.average(np.exp(2j * np.pi * (t - phi)), weights=weights)))


def supported_range(values, weights, crossings):
    """Trim 5% of one typical turn of projected area at each end, so isolated samples cannot add a turn."""
    order = np.argsort(values)
    mass = np.cumsum(weights[order], dtype='f8')
    if not len(mass) or not np.isfinite(mass[-1]) or mass[-1] <= 0:
        raise ValueError('No projected surface area for turn labels')
    trim = .05 / max(1., crossings)
    ends = np.searchsorted(mass, mass[-1] * np.array([trim, 1 - trim]))
    return values[order[ends]]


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


def calibrate(frame, depth, stats, turns, margin):
    """Learn a winding function and its supported turn range from a sample of radial mesh points."""
    if turns == 0:                             # the old runner used 0 for an omitted count
        turns = None
    if turns is not None and turns < 3:
        raise ValueError('The MLP needs at least three turns for its bending loss')
    step = stats['spacing']
    first = np.memmap(frame.root / (stats['mode'].split('+')[0] + '.samples'), SAMPLE, 'r')
    some = np.array(first[::max(1, len(first) // 500000)])
    _, y, x, r = coords(some, frame)
    facing = np.abs((some['normal'][:, 1] * y + some['normal'][:, 2] * x) / r)
    use = facing > .6
    weights = None
    if turns is None:
        use &= ((some['zyx'] >= frame.start) & (some['zyx'] < frame.bounds[1::2])).all(1)
        use &= (r > 18) & (r < frame.radii - 1)
        # As in flux.integrate, weight by projected area per ray. Outer turns have more mesh per unit angle.
        weights = (some['weight'] * facing / r)[use]
    if not use.any():
        raise ValueError('No radial surface samples for turn labels. Check the box, mesh and axis.')
    phi = np.remainder(frame.direction * np.arctan2(y[use], x[use]) / (2 * np.pi), 1)
    raw = interpolate(depth, some['zyx'][use], frame.bounds, step)
    if turns is None:
        # The crossing statistics set a rough scale for the search, leaving both ends free.
        crossings = max(stats['crossings_90'], stats['mean_crossings'])
        if not np.isfinite(crossings) or crossings <= 0:
            raise ValueError('Invalid surface crossing statistics')
        lo, hi = supported_range(raw.astype('f8'), weights, crossings)
        span = max(crossings, hi - lo + 1)
    else:
        reference = interpolate(depth, first[::29]['zyx'], frame.bounds, step)
        lo, hi = np.percentile(reference, [.08, 99.92])
        span = turns
    if not np.isfinite(hi - lo) or hi <= lo:
        raise ValueError('No usable winding depth range. Check the box, mesh and axis.')
    scale = (span - 1) / (hi - lo)
    offset = .5 - lo * scale
    t = raw * scale + offset
    if turns is None:
        t = t.clip(.5, span - .5)

    reverse = np.remainder(-phi, 1)
    mapping = follow(t, phi, turns, weights=weights)
    fitted = np.interp(t, *mapping)
    agree = agreement(fitted, phi, weights)
    chance = agreement(np.interp(t, *follow(t, reverse, turns, weights=weights)), reverse, weights)
    aligned = agree - chance > margin
    origin = 0
    source = 'fixed'
    if turns is None:
        source = 'phase' if aligned else 'linear_depth'
        phase = (fitted if aligned else t) - phi
        rank = np.rint(phase)
        close = np.abs(phase - rank) < .25
        origin, last = map(int, supported_range(rank[close], weights[close], crossings))
        turns = last - origin + 1
        if turns < 3:
            raise ValueError('The mesh supports fewer than three turns. Check the box, mesh and axis.')
        print(f'Inferred {turns} turns from {"depth and angle" if aligned else "linear depth (low confidence)"}',
              flush=True)

    def winding(s):
        t = interpolate(depth, s['zyx'], frame.bounds, step) * scale + offset
        return (np.interp(t, *mapping) if aligned else t) - origin
    report = dict(calibration=[scale, offset], aligned=bool(aligned), agreement=agree, chance=chance,
                  turn_source=source, rank_origin=origin)
    return winding, turns, report


def run(root, turns=None, field='oriented', chart_lock=0., stride=1, margin=.15):
    """Infer the label range unless reproducing a fixed-count fit. margin is the required gain over chance."""
    frame = fr.load(root)
    root = frame.root
    stats = fr.read(root / (field + '.json'))
    depth = np.load(root / (field + '.npz'))['depth']
    winding, turns, report = calibrate(frame, depth, stats, turns, margin)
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
    record = store(frame, data, turns, np.concatenate(charts), field=field, chart_lock=chart_lock, stride=stride,
                   sources=sources, **report)
    print(f'{len(data):,} training points on {turns} turns, {record["withheld"]:,} withheld\n'
          f'Depth and angle agree to {report["agreement"]:.2f}, chance reaches {report["chance"]:.2f}', flush=True)
    if not report['aligned']:
        print('The winding direction did not beat the control by the required margin. Turn numbers are uncertain '
              'and the fit can change sheets along the way.',
              flush=True)
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path)
    p.add_argument('turns', nargs='?', type=int, help='optional fixed count for reproducing older fits')
    p.add_argument('--field', default='oriented')
    p.add_argument('--chart-lock', type=float, default=0., help='0 to 1: how firmly a connected piece keeps one turn')
    p.add_argument('--stride', type=int, default=1, help='use every n-th point')
    p.add_argument('--margin', type=float, default=.15, help='agreement above chance that is needed to move the turns')
    a = p.parse_args()
    run(a.root, a.turns, a.field, a.chart_lock, a.stride, a.margin)
