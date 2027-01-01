"""Give the fitted sheet flat coordinates: scan height down, length along the sheet across.

The true length of each step along the sheet and the sideways drift between heights are measured on the surface. One
least-squares solve then finds the horizontal coordinate that fits both best. Where a fold would make it run backwards
it is pushed forward again, so every pixel of the strip belongs to one place on the surface."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct, dst, idct, idst

import frame as fr
from frame import DZ
from volume import pick_device

AX, AZ = 4, 2                   # a cell of the flat grid: rays by rows


def poisson(du, dz, vertical=1.25, workers=8):
    """Least squares for the lengths du and drifts dz. The ends of the roll are fixed, top and bottom are free."""
    h, w = du.shape
    dx = du.mean(0, dtype=np.float64)
    base = np.r_[0., np.cumsum(dx)]
    d = du - dx                                                 # solve for the deviation from the mean length only
    rhs = d[:, :-1] - d[:, 1:]
    rhs[1:] += vertical * dz[:, 1:-1]
    rhs[:-1] -= vertical * dz[:, 1:-1]
    q = dst(dct(rhs, axis=0, norm='ortho', workers=workers), type=1, axis=1, norm='ortho', workers=workers)
    q /= (4 * np.sin(np.pi * np.arange(1, w) / (2 * w)) ** 2
          + vertical * 4 * np.sin(np.pi * np.arange(h)[:, None] / (2 * h)) ** 2)
    sol = idct(idst(q, type=1, axis=1, norm='ortho', workers=workers), axis=0, norm='ortho', workers=workers)
    u = base + np.pad(sol, ((0, 0), (1, 1)))
    # The largest rising function below u and the smallest above it, halfway between: monotone and without a bias.
    lower = np.minimum(.42 * du, .45 * dx)
    offset = np.pad(np.cumsum(lower, axis=1), ((0, 0), (1, 0)))
    v = np.clip(u - offset, 0., base[-1] - offset[:, -1:])
    near = np.maximum.accumulate(v, axis=1)
    far = np.minimum.accumulate(v[:, ::-1], axis=1)[:, ::-1]
    return (near + far) * .5 + offset


def polar_metric(r, axis, frame):
    """Lengths along the sheet and drifts between rows, projected onto the tangent. axis: y, x per row."""
    h, w = r.shape
    sign = frame.direction
    angle = torch.arange(w, device=r.device, dtype=torch.float64) * (math.tau / frame.angles)
    cos, sin = torch.cos(angle).float(), sign * torch.sin(angle).float()
    dr = torch.diff(r, dim=1, append=r[:, -1:])
    tang = r * (sign * math.tau / frame.angles)
    du = torch.hypot(dr, tang).view(h // AZ, AZ, w // AX, AX).sum(3).mean(1)
    dd = dr + dr.roll(1, 1)
    dd[:, 0] = 2 * dr[:, 0]
    t = torch.hypot(dd, 2 * tang).clamp_min(1e-6)
    by, bx = axis.T

    def step(q):
        return q.view(h // AZ, AZ, -1).mean(1).diff(dim=0)

    def average(q):
        x = q.view(h // AZ, AZ, w // AX, AX).mean((1, 3))
        return (x[1:] + x[:-1]) * .5
    tx, ty = (dd * cos - 2 * tang * sin) / t, (dd * sin + 2 * tang * cos) / t
    sx = step((r * cos + bx[:, None]).view(h, -1, AX).mean(2))
    sy = step((r * sin + by[:, None]).view(h, -1, AX).mean(2))
    shear = sx * average(tx) + sy * average(ty)
    height = ((AZ * DZ) ** 2 + sx.square() + sy.square() - shear.square()).clamp_min(0).sqrt()
    dz = torch.cat((shear[:, :1], (shear[:, 1:] + shear[:, :-1]) * .5, shear[:, -1:]), dim=1)
    return du.cpu().numpy(), dz.cpu().numpy(), height.cpu().numpy()


def run(root, device=None):
    """Writes fit/u.npy, the horizontal coordinate, and fit/layout.json. One pixel is one voxel."""
    frame = fr.load(root)
    out = frame.root / 'fit'
    r = torch.as_tensor(np.load(out / 'radii.npy'), device=pick_device(device)).flatten(1)
    axis = torch.as_tensor(frame.axis[::DZ, 1:][:frame.rows], dtype=torch.float32, device=r.device)
    du, dz, height = polar_metric(r, axis, frame)
    u = poisson(du, dz)
    length = float(u[0, -1])
    tall = frame.height * float(np.average(np.clip(height / (AZ * DZ), 1, 1.5), weights=du[:-1]))
    size = dict(strip_width=round(length / 16) * 16, strip_height=round(tall / 16) * 16)
    u *= size['strip_width'] / length
    diff = np.diff(u, axis=1)
    if not (np.isfinite(u).all() and diff.min() > 0):
        raise ValueError('The horizontal coordinate runs backwards')
    np.save(out / 'u.npy', u)
    ratio = du / diff
    layout = dict(size, native_length=length, native_height=tall, turns=frame.turns, first_turn=frame.first_turn,
                  angles=frame.angles, z_stride=DZ, axis_stride=AX, height_stride=AZ, z_start=frame.bounds[0],
                  z_count=frame.height, direction=frame.direction, voxel_um=frame.voxel_um,
                  horizontal_scale_p10_50_90=np.percentile(ratio, [10, 50, 90]).tolist(),
                  length_within_10_percent=float(du[abs(ratio - 1) < .1].sum(dtype='f8') / du.sum(dtype='f8')))
    fr.write(out / 'layout.json', layout)
    print(f'strip of {size["strip_width"]:,} x {size["strip_height"]:,} pixels, '
          f'{100 * layout["length_within_10_percent"]:.0f}% of its length within 10% of the fitted arc length', flush=True)
    return layout


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--device')
    a = p.parse_args()
    run(a.root, a.device)
