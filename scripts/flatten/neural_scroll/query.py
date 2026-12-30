"""Look up the fitted surface: strip pixel to scanner position, for the refined surface or the network itself."""
import argparse
import math
from pathlib import Path

import numpy as np

import frame as fr


class Surface:
    """x runs along the sheet from the outside in, y down the scroll, both in pixels of the strip, one per voxel."""
    def __init__(self, root, neural=False):
        self.frame = fr.load(root)
        fit = self.frame.root / 'fit'
        self.layout = fr.read(fit / 'layout.json')
        self.u = np.load(fit / 'u.npy', mmap_mode='r')
        self.r = np.load(fit / 'radii.npy', mmap_mode='r').reshape(self.frame.rows, -1)
        self.net = None
        if neural:
            from field import load_model
            self.net = load_model(fit / 'refit.pt')

    def place(self, x, y):
        """Turn (whole turns plus the angle), height in the box and radius of strip pixels."""
        m = self.layout
        x, y = np.broadcast_arrays(np.asarray(x, 'f8'), np.asarray(y, 'f8'))
        if np.any((x < 0) | (x >= m['strip_width']) | (y < 0) | (y > m['strip_height'] - 1)):
            raise ValueError('Outside the strip')
        shape, u = x.shape, x.reshape(-1) + .5
        z = y.reshape(-1) * (m['z_count'] - 1) / (m['strip_height'] - 1)
        v = np.clip(z / (m['z_stride'] * m['height_stride']), 0, len(self.u) - 1)
        a = np.minimum(v.astype(int), len(self.u) - 2)

        def edge(i):
            return (1 - (v - a)) * self.u[a, i] + (v - a) * self.u[a + 1, i]
        last = self.u.shape[1] - 1
        lo, hi = np.zeros(len(u), int), np.full(len(u), last)
        for _ in range(last.bit_length()):                      # the cell of u that holds each pixel
            mid = (lo + hi) // 2
            right = edge(mid) <= u
            lo, hi = np.where(right, mid, lo), np.where(right, hi, mid)
        d = (u - edge(lo)) / (edge(hi) - edge(lo))
        # The last cell has one ray less: nothing is stored at the closing angle.
        t = np.minimum((lo + d) * m['axis_stride'] - d * (hi == last), last * m['axis_stride'] - 1)
        if self.net is not None:
            import torch
            with torch.no_grad():
                r = self.net.radius(torch.tensor(t / m['angles'], dtype=torch.float32),
                                    torch.tensor(z, dtype=torch.float32)).numpy()
        else:
            j = np.minimum(t.astype(int), self.r.shape[1] - 2)
            s = np.minimum(z / m['z_stride'], len(self.r) - 1)
            i = np.minimum(s.astype(int), len(self.r) - 2)

            def along(k):
                return (1 - (t - j)) * self.r[k, j] + (t - j) * self.r[k, j + 1]
            r = (1 - (s - i)) * along(i) + (s - i) * along(i + 1)
        return (t / m['angles']).reshape(shape), z.reshape(shape), r.reshape(shape)

    def xyz(self, x, y):
        """Scanner x, y, z in voxels of the volume."""
        t, z, r = self.place(x, y)
        angle = t * math.tau * self.layout['direction']
        z = z + self.layout['z_start']
        cy, cx = self.frame.centre(z)
        return np.stack((cx + r * np.cos(angle), cy + r * np.sin(angle), z), axis=-1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('x', type=float)
    p.add_argument('y', type=float)
    p.add_argument('--neural', action='store_true', help='the network before refinement')
    a = p.parse_args()
    s = Surface(a.root, a.neural)
    turn = float(s.place(a.x, a.y)[0]) + s.layout['first_turn']
    print('turn %.3f, scanner x y z %.2f %.2f %.2f' % (turn, *s.xyz(a.x, a.y)))
