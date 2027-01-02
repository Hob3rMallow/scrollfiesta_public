"""Roll up a made-up sheet, damage it, fit it, and compare the result with the truth.

The sheet has 12 turns around a drifting axis, squeezed out of round and rippled. A third of its meshes are missing, one
in thirty sits between two turns, and the prediction has holes. Everything the fit gets is written to files in the same
formats as real data. The truth is only used at the end. Exit code 1 if the fit misses the limits below."""
import argparse
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

import export
import frame as fr
import run
from query import Surface

TURNS, HEIGHT, SIDE, PITCH, INNER = 12, 256, 512, 15.5, 26.
START = (1000, 2000, 3000)              # the box does not start at the origin of the scan
ANGLES = 768
LIMITS = dict(median_error=1., right_sheet=.95, length_error=.03, pixel_median=1.)


def axis(z):
    """y and x of the scroll axis at box height z."""
    return SIDE / 2 + 6 * np.sin(z / 90), SIDE / 2 - 5 + 10 * z / HEIGHT


def radius(t, z, xp=np):
    """The true sheet: t turns from the outside, at box height z."""
    a = 2 * math.pi * t
    out_of_round = 1 + .10 * xp.cos(2 * a + 1.5 * z / HEIGHT) + .05 * xp.cos(3 * a - 2 + z / HEIGHT)
    return (INNER + PITCH * (TURNS - t)) * out_of_round + 1.2 * xp.sin(2.3 * a + 4 * z / HEIGHT)


def position(t, z):
    r, a = radius(t, z), 2 * math.pi * t
    cy, cx = axis(z)
    return np.stack((z, cy + r * np.sin(a), cx + r * np.cos(a)), -1)


def write_mesh(path, vertices, faces, charts):
    nv, nf = len(vertices), len(faces)
    head = struct.pack('<8s4I5Q', b'VESMESH1', 1, 0x01020304, 0, 64, nv, nf, 64, 0, 64 + 12 * nv)
    path.write_bytes(head + vertices.astype('<f4').tobytes() + faces.astype('<i4').tobytes())
    charts.astype('<i4').tofile(path.with_name(path.stem + '_chart.i32'))


def make(folder, seed=5):
    """Prediction (Zarr), meshes, axis. Returns the holes as rows of turn from, to, height from, to."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    z = np.arange(START[0] - 8, START[0] + HEIGHT + 8, 8.)
    cy, cx = axis(z - START[0])
    np.savetxt(folder / 'axis.csv', np.column_stack((z, cy + START[1], cx + START[2])), fmt='%.4f', delimiter=',',
               header='z,y,x', comments='')
    vertices, faces, charts, count, wrong, kept = [], [], [], 0, 0, 0
    t0 = 0.
    while t0 < TURNS:                                           # about as many pieces a turn as a real assembled mesh
        t1, z0 = min(TURNS, t0 + rng.uniform(.08, .2)), 0.
        while z0 < HEIGHT - 12:
            z1 = min(HEIGHT - 1., z0 + rng.uniform(35, 110))
            if HEIGHT - z1 < 20:
                z1 = HEIGHT - 1.
            if rng.random() >= .33:
                nt = max(3, int((t1 - t0) * 2 * math.pi * (INNER + PITCH * (TURNS - t0)) / 4))
                nz = max(3, int((z1 - z0) / 4))
                t, h = np.meshgrid(np.linspace(t0, t1, nt), np.linspace(z0, z1, nz), indexing='ij')
                p = position(t, h)
                if rng.random() < .033:                         # this piece lies between two turns
                    p = (p + position(np.minimum(t + 1, TURNS), h)) / 2
                    wrong += 1
                p += rng.normal(0, .3, p.shape)
                i = (np.arange(nt - 1)[:, None] * nz + np.arange(nz - 1)).ravel()
                faces.append(np.stack((np.r_[i, i + 1], np.r_[i + nz, i + nz], np.r_[i + 1, i + nz + 1]), 1) + count)
                vertices.append(p.reshape(-1, 3) + START)
                charts.append(np.full(nt * nz, kept))
                count += nt * nz
                kept += 1
            z0 = z1
        t0 = t1
    write_mesh(folder / 'sheet.vmesh', np.concatenate(vertices), np.concatenate(faces), np.concatenate(charts))
    holes = np.array([[t, t + rng.uniform(.05, .25), h, h + rng.uniform(20, 90)]
                      for t, h in zip(rng.uniform(0, TURNS, 25), rng.uniform(0, HEIGHT, 25))])
    chunk = 128
    store = folder / 'prediction.zarr'
    lo = [s // chunk * chunk for s in START]
    size = [-(-(s + n) // chunk) * chunk - a for s, n, a in zip(START, (HEIGHT, SIDE, SIDE), lo)]
    volume = np.zeros(size, 'u1')
    y, x = torch.meshgrid(torch.arange(SIDE, dtype=torch.float32), torch.arange(SIDE, dtype=torch.float32), indexing='ij')
    k = torch.arange(TURNS, dtype=torch.float32)
    for h in range(HEIGHT):
        cy, cx = axis(float(h))
        dy, dx = y - cy, x - cx
        phi = (torch.atan2(dy, dx) / math.tau) % 1.
        turn = phi[..., None] + k
        off = (torch.hypot(dy, dx)[..., None] - radius(turn, float(h), torch)).abs()
        for a, b, c, d in holes:
            if c <= h < d:
                off = torch.where((turn >= a) & (turn < b), 99., off)
        value = (255 * torch.exp(-(off.amin(-1) / 1.7) ** 2)).round().byte().numpy()
        a, b, c = START[0] + h - lo[0], START[1] - lo[1], START[2] - lo[2]
        volume[a, b:b + SIDE, c:c + SIDE] = value
    store.mkdir(exist_ok=True)
    (store / '.zarray').write_text(json.dumps(dict(
        shape=[a + n for a, n in zip(lo, size)], chunks=[chunk] * 3, dtype='|u1', fill_value=0, order='C', filters=None,
        compressor=None, dimension_separator='/', zarr_format=2)))
    for i, j, k in np.ndindex(*(n // chunk for n in size)):
        block = volume[i * chunk:(i + 1) * chunk, j * chunk:(j + 1) * chunk, k * chunk:(k + 1) * chunk]
        if block.any():                                         # empty chunks are left out, as Zarr allows
            file = store / str(lo[0] // chunk + i) / str(lo[1] // chunk + j) / str(lo[2] // chunk + k)
            file.parent.mkdir(parents=True, exist_ok=True)
            block.tofile(file)
    print(f'{kept} pieces of mesh, {wrong} of them between two turns, {len(holes)} holes in the prediction')
    return holes


def score(root, holes, seed=11):
    """Compare the finished surface with the true sheet."""
    rng = np.random.default_rng(seed)
    s = Surface(root)
    grid, m = np.asarray(s.r), s.layout
    if m['turns'] != TURNS:
        raise ValueError(f'The fit found {m["turns"]} turns in the {TURNS}-turn test roll')
    t, z = rng.uniform(.02, TURNS - .02, 60000), rng.uniform(0, HEIGHT - m['z_stride'], 60000)
    truth = radius(t, z)
    j, i = (t * m['angles']).astype(int), (z / m['z_stride']).astype(int)
    ft, fz = t * m['angles'] - j, z / m['z_stride'] - i
    j1, i1 = np.minimum(j + 1, grid.shape[1] - 1), np.minimum(i + 1, len(grid) - 1)
    fitted = ((1 - ft) * (1 - fz) * grid[i, j] + ft * (1 - fz) * grid[i, j1]
              + (1 - ft) * fz * grid[i1, j] + ft * fz * grid[i1, j1])
    error = np.abs(fitted - truth)
    hole = np.zeros(len(t), bool)
    for a, b, c, d in holes:
        hole |= (t >= a) & (t < b) & (z >= c) & (z < d)
    # The other test goes the way a user would: a pixel of the flat strip, its scanner position, the true sheet there.
    x, y = rng.uniform(0, m['strip_width'], 20000), rng.uniform(0, m['strip_height'] - 1, 20000)
    p = s.xyz(x, y) - np.array(START[::-1])
    cy, cx = axis(p[:, 2])
    phi = (np.arctan2(p[:, 1] - cy, p[:, 0] - cx) / math.tau) % 1.
    r = np.hypot(p[:, 1] - cy, p[:, 0] - cx)
    off = np.abs(radius(phi[:, None] + np.arange(TURNS), p[:, 2:3]) - r[:, None]).min(1)
    fine = np.linspace(0, TURNS, 200001)
    length = float(np.mean([np.linalg.norm(np.diff(position(fine, np.full_like(fine, h)), axis=0), axis=1).sum()
                            for h in np.linspace(0, HEIGHT - 1, 9)]))
    gap = grid.reshape(len(grid), TURNS, -1)
    return dict(median_error=float(np.median(error)), p95_error=float(np.percentile(error, 95)),
                right_sheet=float((error < PITCH / 2).mean()), right_sheet_in_holes=float((error[hole] < PITCH / 2).mean()),
                median_error_in_holes=float(np.median(error[hole])), length_error=abs(m['native_length'] / length - 1),
                pixel_median=float(np.median(off)), smallest_gap=float((gap[:, :-1] - gap[:, 1:]).min()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path, help='new folder for the made-up data and the fit')
    p.add_argument('--device', help='cuda or cpu')
    p.add_argument('--steps', type=int, default=900)
    p.add_argument('--seed', type=int, default=5)
    a = p.parse_args()
    # The small CPU batches spend more time synchronizing than fitting on large hosts.
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if a.destination.exists() and any(a.destination.iterdir()):
        raise SystemExit(f'{a.destination} is not empty')
    t0 = time.monotonic()
    data, root = a.destination / 'data', a.destination / 'fit'
    holes = make(data, a.seed)
    bounds = [v for s, n in zip(START, (HEIGHT, SIDE, SIDE)) for v in (s, s + n)]
    run.fit(root, bounds, data / 'axis.csv', data / 'sheet.vmesh', data / 'prediction.zarr', device=a.device,
            spacing=16., cell=16, settings=dict(steps=a.steps, refit=a.steps // 4, width=192, depth=2, batch=4096, rays=512,
                                               span='data', report_every=300),
            frame_settings=dict(angles=ANGLES, name='made-up'))
    result = score(root, holes)
    segments = export.run(root, a.destination / 'segments', step=8, window=4000)
    result.update(segments=len(segments), seconds=round(time.monotonic() - t0, 1))
    ok = (result['median_error'] <= LIMITS['median_error'] and result['right_sheet'] >= LIMITS['right_sheet']
          and result['length_error'] <= LIMITS['length_error'] and result['pixel_median'] <= LIMITS['pixel_median']
          and result['smallest_gap'] >= 3.49)
    fr.write(a.destination / 'result.json', dict(result, limits=LIMITS, passed=ok))
    print(f'\nAgainst the truth: median error {result["median_error"]:.2f} voxels, {100 * result["right_sheet"]:.1f}% of the '
          f'sheet on the right turn ({100 * result["right_sheet_in_holes"]:.0f}% inside the holes), length off by '
          f'{100 * result["length_error"]:.1f}%, smallest gap {result["smallest_gap"]:.2f} voxels, {result["seconds"]:.0f} s')
    if not ok:
        shutil.copy(root / 'inputs.json', a.destination / 'failed_inputs.json')
        print(f'FAILED. The limits are {LIMITS}')
        return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
