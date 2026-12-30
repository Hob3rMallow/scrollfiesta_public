"""The scanner frame of one fit: box, scroll axis and sampling grid, shared by every stage.

A fit lives in a folder with frame.json and axis.csv. Coordinates are voxels of the volume that was meshed, in the
order z, y, x. Heights inside a fit count from the top of the box. Turns count from the outside in, from 0."""
import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DZ = 4                          # one stored row every four voxels of height


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


@dataclass(frozen=True)
class Frame:
    root: Path
    bounds: tuple               # z0, z1, y0, y1, x0, x1 (half open)
    axis: np.ndarray            # one row per voxel of height: z, y, x of the scroll axis
    direction: int = 1          # 1 if the sheet runs inwards with growing atan2(y, x), -1 if outwards
    angles: int = 3072          # rays per turn
    radii: int = 4096           # voxels cached along a ray
    turns: int = 0              # 0 until anchors.py has fixed it
    first_turn: float = 0.      # label of the outermost turn, for people
    voxel_um: float = 0.
    name: str = ''

    @property
    def height(self):
        return self.bounds[1] - self.bounds[0]

    @property
    def rows(self):
        return self.height // DZ

    @property
    def start(self):
        return self.bounds[::2]

    def centre(self, z):
        """y and x of the axis at scanner heights z."""
        return np.interp(z, self.axis[:, 0], self.axis[:, 1]), np.interp(z, self.axis[:, 0], self.axis[:, 2])


def load(root, **change):
    root = Path(root)
    data = read(root / 'frame.json')
    axis = np.loadtxt(root / 'axis.csv', delimiter=',', skiprows=1)
    known = {k: data[k] for k in ('direction', 'angles', 'radii', 'turns', 'first_turn', 'voxel_um', 'name') if k in data}
    frame = Frame(root=root, bounds=tuple(data['bounds']), axis=axis, **{**known, **change})
    z0, z1, y0, y1, x0, x1 = frame.bounds
    if not (z1 > z0 and y1 > y0 and x1 > x0) or frame.height % 8 or frame.angles % 8 or frame.direction not in (-1, 1):
        raise ValueError('The box must not be empty, its height and the rays per turn must be multiples of 8, and the '
                         'direction must be 1 or -1')
    if not np.array_equal(axis[:, 0], np.arange(z0, z1)):
        raise ValueError('axis.csv must hold one row for every voxel of height in the box')
    return frame


def create(root, bounds, axis_csv, **settings):
    """Write frame.json and axis.csv. axis_csv: columns z, y, x, any spacing, covering the box; # lines are skipped."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lines = [s for s in Path(axis_csv).read_text(encoding='utf-8').splitlines() if s.strip() and not s.startswith('#')]
    try:
        float(lines[0].split(',')[0])
    except ValueError:
        lines = lines[1:]
    table = np.array([[float(v) for v in s.split(',')[:3]] for s in lines])
    z = np.arange(bounds[0], bounds[1])
    if len(table) < 2 or (np.diff(table[:, 0]) <= 0).any() or table[0, 0] > z[0] or table[-1, 0] < z[-1]:
        raise ValueError('The axis needs increasing heights that cover the box')
    axis = np.column_stack([z] + [np.interp(z, table[:, 0], table[:, j]) for j in (1, 2)])
    np.savetxt(root / 'axis.csv', axis, fmt='%d,%.9f,%.9f', header='z,y,x', comments='')
    if not settings.get('radii'):
        # The farthest corner of the box, but no more than the box can hold.
        corner = [math.hypot(y - cy, x - cx) for y in bounds[2:4] for x in bounds[4:6]
                  for cy, cx in (axis[0, 1:], axis[-1, 1:])]
        settings['radii'] = min(4096, int(math.ceil(max(corner) / 16)) * 16)
    write(root / 'frame.json', dict(bounds=[int(v) for v in bounds], axis_sha256=sha(axis_csv), **settings))
    return load(root)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('axis', type=Path)
    p.add_argument('--bounds', type=int, nargs=6, required=True, metavar=('Z0', 'Z1', 'Y0', 'Y1', 'X0', 'X1'))
    p.add_argument('--direction', type=int, choices=[-1, 1], default=1)
    p.add_argument('--angles', type=int, default=3072)
    p.add_argument('--radii', type=int, default=0)
    p.add_argument('--first-turn', type=float, default=0.)
    p.add_argument('--voxel-um', type=float, default=0.)
    p.add_argument('--name', default='')
    a = p.parse_args()
    f = create(a.root, a.bounds, a.axis, direction=a.direction, angles=a.angles, radii=a.radii,
               first_turn=a.first_turn, voxel_um=a.voxel_um, name=a.name)
    print(f'{f.root}: {f.height} voxels high, {f.angles} rays of {f.radii} voxels')
