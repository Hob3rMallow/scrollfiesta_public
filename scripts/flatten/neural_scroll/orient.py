"""Sharpen the winding depth along the sheets.

The Poisson solve of flux.py sets the scale but smooths across the sheets as well. Along a sheet, the depth minus the
angle must not change. This stage adds that condition, weighted by how well the surface normals of a cell agree, and
solves again with preconditioned conjugate gradients."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import frame as fr
from mesh_evidence import SAMPLE
from volume import pick_device


def tensor_cloud(frame, shape, spacing, mode, subsample, device):
    """The projector onto the local sheet, times a confidence, as six fields: zz yy xx zy zx yx."""
    offset = np.array(frame.start)
    acc = torch.zeros((7, math.prod(shape)), device=device)
    for stem in mode.split('+'):
        data = np.memmap(frame.root / (stem + '.samples'), SAMPLE, 'r')[::subsample]
        for start in range(0, len(data), 2000000):
            q = data[start:start + 2000000]
            p = torch.tensor(np.ascontiguousarray((q['zyx'] - offset) / spacing - .5, dtype='f4'), device=device)
            a, b, c = torch.tensor(q['normal'].copy(), device=device).T
            mat = torch.stack((a * a, b * b, c * c, a * b, a * c, b * c, torch.ones_like(a)))
            mat *= torch.tensor(q['weight'].copy(), device=device) * subsample / (spacing * spacing)
            i = p.floor().long()
            f = p - i
            for k in range(8):
                index, w = 0, 1.
                for dim in range(3):
                    bit = (k >> dim) & 1
                    index = index * shape[dim] + (i[:, dim] + bit).clamp(0, shape[dim] - 1)
                    w = w * (f[:, dim] if bit else 1. - f[:, dim])
                acc.scatter_add_(1, index[None].expand_as(mat), mat * w)
    m = acc.view(7, *shape)
    den = m[-1].clamp_min(.0001)
    aa, bb, cc, ab, ac, bc = m[:6] / den
    # 0 where the normals of a cell point anywhere, 1 where they are all the same.
    conf = (aa * aa + bb * bb + cc * cc + 2 * (ab * ab + ac * ac + bc * bc) - 1. / 3) * 1.5
    w = conf.clamp(0., 1.).square() * (den / .9).clamp(0., 1.)
    return w * (1 - aa), w * (1 - bb), w * (1 - cc), -w * ab, -w * ac, -w * bc


def angle_gradient(frame, shape, spacing, device):
    z, y, x = [torch.arange(n, device=device, dtype=torch.float32) * spacing + spacing * .5 + start
               for n, start in zip(shape, frame.start)]
    cy, cx = [torch.tensor(c, device=device, dtype=torch.float32) for c in frame.centre(z.cpu().numpy())]
    dy, dx = y[None, :, None] - cy[:, None, None], x[None, None, :] - cx[:, None, None]
    scale = spacing * frame.direction / (2 * math.pi * (dx ** 2 + dy ** 2 + spacing ** 2))
    a, b = scale * dx, -scale * dy
    dz = -(a * torch.gradient(cy)[0][:, None, None] + b * torch.gradient(cx)[0][:, None, None]) / spacing
    return dz, a, b


def gradient(p):
    return [(p.roll(-1, i) - p.roll(1, i)) * .5 for i in range(3)]


def project(v, m):
    a, b, c = v
    aa, bb, cc, ab, ac, bc = m
    return a * aa + b * ab + c * ac, a * ab + b * bb + c * bc, a * ac + b * bc + c * cc


def divergence(g):
    return sum((f.roll(1, i) - f.roll(-1, i)) * .5 for i, f in enumerate(g))


def laplacian(x):
    out = torch.zeros_like(x)
    for i in range(3):
        a, b = x.transpose(0, i), out.transpose(0, i)
        edge = a[1:] - a[:-1]
        b[1:] += edge
        b[:-1] -= edge
    return out


def neumann(shape, device):
    """The inverse Laplacian with free boundaries, by a real FFT of the mirrored box."""
    den = None
    for i, n in enumerate(shape):
        f = torch.arange(2 * n if i != 2 else n + 1, device=device)
        k = 4 * torch.sin(f * math.pi / (2 * n)).square()
        v = k.view(*[-1 if j == i else 1 for j in range(3)])
        den = v if den is None else den + v
    den[0, 0, 0] = 1.
    spec = den.reciprocal()
    spec[0, 0, 0] = 0.

    def inverse(rhs):
        v = rhs
        for i in range(3):
            v = torch.cat((v, v.flip(i)), i)
        q = torch.fft.rfftn(v)
        q *= spec
        a, b, c = shape
        return torch.fft.irfftn(q, s=v.shape)[:a, :b, :c].contiguous()
    return inverse


@torch.no_grad()
def run(root, source='flux', output='oriented', beta=64., steps=36, device=None):
    t = time.monotonic()
    device = pick_device(device)
    frame = fr.load(root)
    stats = fr.read(frame.root / (source + '.json'))
    spacing = stats['spacing']
    before = np.load(frame.root / (source + '.npz'))['depth']
    shape = before.shape
    m = tensor_cloud(frame, shape, spacing, stats['mode'], stats['subsample'], device)
    for a in m:                                                 # the gradient stencil needs both neighbours
        a[[0, -1]] = 0
        a[:, [0, -1]] = 0
        a[:, :, [0, -1]] = 0
    g = angle_gradient(frame, shape, spacing, device)
    inverse = neumann(shape, device)

    def dot(a, b):
        return (a * b).sum(dtype=torch.float64)

    def apply(p):
        return laplacian(p) + beta * divergence(project(gradient(p), m))
    x = torch.tensor(before, device=device)
    r = beta * divergence(project([a - b for a, b in zip(g, gradient(x))], m))
    q = inverse(r)
    scale = first = dot(q, r)
    d = q
    for k in range(steps):
        a = apply(d)
        rate = scale / dot(d, a)
        x += rate * d
        r -= rate * a
        q = inverse(r)
        after = dot(q, r)
        if not torch.isfinite(after):
            raise FloatingPointError(f'Conjugate gradients failed in step {k}')
        d = q + d * (after / scale)
        scale = after
        if scale < 1.e-6:
            break
    np.savez(frame.root / (output + '.npz'), depth=x.cpu().numpy())
    stats.update(beta=beta, steps=k + 1, residual=float((scale / first).sqrt()) if first > 0 else 0.,
                 seconds=round(time.monotonic() - t, 2))
    fr.write(frame.root / (output + '.json'), stats)
    print(f'winding depth on {" x ".join(map(str, shape))} cells, {k + 1} steps, residual {stats["residual"]:.2g}',
          flush=True)
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--input', default='flux')
    p.add_argument('--output', default='oriented')
    p.add_argument('--beta', type=float, default=64.)
    p.add_argument('--steps', type=int, default=36)
    p.add_argument('--device')
    a = p.parse_args()
    run(a.root, a.input, a.output, a.beta, a.steps, a.device)
