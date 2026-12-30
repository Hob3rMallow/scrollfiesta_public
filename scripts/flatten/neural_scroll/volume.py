"""Read boxes of a 3-D uint8 volume and cache a surface prediction along rays from the scroll axis."""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import grid_sample

import frame as fr
from frame import DZ


def pick_device(name=None):
    return torch.device(name or ('cuda' if torch.cuda.is_available() else 'cpu'))


class Volume:
    """A Zarr array, z y x, uint8. Uncompressed version 2 chunks are read straight from their files. Anything else goes
    through the zarr package. A chunk that is not there counts as zeros, as Zarr defines it, and is counted."""
    def __init__(self, path, workers=12):
        path = Path(path)
        if not (path / '.zarray').is_file() and (path / '0' / '.zarray').is_file():
            path = path / '0'
        self.path, self.workers, self.missing, self.found, self.array = path, workers, 0, 0, None
        meta = json.loads((path / '.zarray').read_bytes()) if (path / '.zarray').is_file() else None
        if meta and meta['dtype'] == '|u1' and meta['compressor'] is None and meta['order'] == 'C' and not meta['filters']:
            self.shape, self.chunks = tuple(meta['shape']), tuple(meta['chunks'])
            self.separator = meta.get('dimension_separator', '.')
        else:
            import zarr
            self.array = zarr.open(str(path), mode='r')
            if self.array.dtype != np.uint8 or self.array.ndim != 3:
                raise ValueError(f'{path} is not a 3-D uint8 volume')
            self.shape, self.chunks = self.array.shape, self.array.chunks

    def box(self, lo, hi, stride=1):
        """The voxels lo <= p < hi with every stride-th height. Outside the volume is zero."""
        out = np.zeros(((hi[0] - lo[0] + stride - 1) // stride, hi[1] - lo[1], hi[2] - lo[2]), 'u1')
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (a >= b).any():
            return out
        if self.array is not None:
            first = -(-(a[0] - lo[0]) // stride)
            z = lo[0] + first * stride
            data = np.asarray(self.array[z:b[0], a[1]:b[1], a[2]:b[2]])[::stride]
            out[first:first + len(data), a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]] = data
            return out

        def one(index):
            try:
                block = np.fromfile(self.path / self.separator.join(map(str, index)), 'u1').reshape(self.chunks)
            except FileNotFoundError:
                return 0
            origin = np.multiply(index, self.chunks)
            p, q = np.maximum(a, origin), np.minimum(b, origin + self.chunks)
            z = lo[0] + -(-(p[0] - lo[0]) // stride) * stride       # the first wanted height in this chunk
            if z < q[0]:
                k = (z - lo[0]) // stride
                part = block[z - origin[0]:q[0] - origin[0]:stride, p[1] - origin[1]:q[1] - origin[1],
                             p[2] - origin[2]:q[2] - origin[2]]
                out[k:k + len(part), p[1] - lo[1]:q[1] - lo[1], p[2] - lo[2]:q[2] - lo[2]] = part
            return 1

        jobs = list(product(*(range(u // c, (v - 1) // c + 1) for u, v, c in zip(a, b, self.chunks))))
        with ThreadPoolExecutor(self.workers) as pool:
            have = sum(pool.map(one, jobs))
        self.found += have
        self.missing += len(jobs) - have
        return out


@torch.no_grad()
def polar(source, out, frame, device=None, slab=128):
    """Cache the prediction as (row, ray, radius). Empty space outside the box stays zero."""
    device = pick_device(device)
    t0 = time.monotonic()
    vol = Volume(source)
    z0, z1, y0, y1, x0, x1 = frame.bounds
    centres = torch.tensor(frame.axis[:, [2, 1]] - np.array([x0, y0]), device=device, dtype=torch.float32)
    phase = torch.arange(frame.angles, device=device) * (frame.direction * math.tau / frame.angles)
    rays = torch.stack((phase.cos(), phase.sin()), 1)
    grid = rays[:, None, :] * torch.arange(frame.radii, device=device)[None, :, None]
    size = torch.tensor([2 / (x1 - x0 - 1), 2 / (y1 - y0 - 1)], device=device, dtype=torch.float32)
    tmp = out.with_suffix('.partial.npy')
    dst = np.lib.format.open_memmap(tmp, 'w+', dtype='u1', shape=(frame.rows, frame.angles, frame.radii))
    for z in range(0, frame.height, slab):
        data = vol.box((z0 + z, y0, x0), (min(z0 + z + slab, z1), y1, x1), DZ)
        for j in range(0, len(data), 4):
            f = torch.as_tensor(data[j:j + 4], device=device).float()
            coords = grid[None] + centres[z + j * DZ:z + (j + len(f)) * DZ:DZ, None, None]
            value = grid_sample(f[:, None], coords.mul_(size).sub_(1), align_corners=True)
            dst[z // DZ + j:z // DZ + j + len(f)] = value[:, 0].round().byte().cpu().numpy()
        print(f'prediction row {z // DZ + len(data)}/{frame.rows}, mean {data.mean():.1f}, '
              f'{time.monotonic() - t0:.0f} s', flush=True)
    if vol.array is None and not vol.found:
        raise ValueError(f'No chunk of {source} lies in the box')
    dst.flush()
    del dst
    tmp.replace(out)
    fr.write(out.with_suffix('.json'), dict(source=str(source), missing_chunks=vol.missing, found_chunks=vol.found,
                                            seconds=round(time.monotonic() - t0, 1)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('prediction', type=Path, help='surface prediction, Zarr, uint8')
    p.add_argument('--device')
    a = p.parse_args()
    polar(a.prediction, a.root / 'f0.npy', fr.load(a.root), a.device)
