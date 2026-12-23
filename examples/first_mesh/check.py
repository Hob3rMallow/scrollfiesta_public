"""Measure output connectivity. See README.md for commands and definitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import label
from scipy.spatial import cKDTree


def load_grid(folder, villa=False):
    if villa:
        from vesuvius.tifxyz.reader import read_tifxyz
        surface = read_tifxyz(folder, validate=True)
        x, y, z, valid = surface[:, :]
        quads = surface.valid_quad_mask
    else:
        x, y, z, mask = (tifffile.imread(folder / f'{a}.tif') for a in ('x', 'y', 'z', 'mask'))
        valid = mask > 0
        quads = valid[1:, 1:] & valid[:-1, 1:] & valid[1:, :-1] & valid[:-1, :-1]
    xyz = np.stack([x, y, z], axis=-1)
    if not np.array_equal(valid, np.all(np.isfinite(xyz) & (xyz >= 0), axis=-1)):
        raise ValueError(f'Invalid mask or coordinates in {folder}')
    return xyz, valid, quads


def measure(path, villa):
    rows = []
    for folder in sorted(path.glob('PHerc0343_p*')):
        xyz, valid, quads = load_grid(folder, villa)
        groups, count = label(quads)  # 4-neighbours, i.e. shared edges between quads
        seam = 0
        x = xyz[:, :, 0]
        for axis in (0, 1):
            a = np.swapaxes(valid, 0, axis)
            b = np.swapaxes(x, 0, axis) < 4992
            seam += int((a[1:] & a[:-1] & (b[1:] != b[:-1])).sum())
        rows.append(dict(segment=folder.name, valid_points=int(valid.sum()),
                         quads=int(quads.sum()), components=int(count),
                         quads_per_component=sorted(np.bincount(groups.ravel())[1:].tolist(), reverse=True),
                         grid_edges_crossing_x4992=seam))
    if not rows:
        raise ValueError(f'No PHerc0343 segments in {path}')
    return dict(segments=len(rows), rows=rows, **{k: sum(r[k] for r in rows)
                for k in ('valid_points', 'quads', 'components')})


def compare(before, after, villa=False):
    data = {}
    for name, path in [('off', before), ('on', after)]:
        data[name] = measure(path, villa)
    # Same 3-D location is checked independently of UV layout and rank.
    def pointset(path):
        xyz, valid, _ = load_grid(path / 'PHerc0343_p003', villa)
        return xyz[valid]
    a, b = pointset(before), pointset(after)
    for key, src, dst in [('off_to_on', a, b), ('on_to_off', b, a)]:
        distances = cKDTree(dst).query(src)[0]
        data['p003_' + key] = dict(median_vox=float(np.median(distances)),
                                   max_vox=float(distances.max()),
                                   within_one_voxel=float(np.mean(distances <= 1)))
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent / 'sample'
    parser.add_argument('--off', type=Path, default=base / 'off')
    parser.add_argument('--on', type=Path, default=base / 'on')
    parser.add_argument('--villa', action='store_true', help='read through an installed Villa vesuvius package')
    args = parser.parse_args()
    data = compare(args.off, args.on, args.villa)
    print(json.dumps(data, indent=2))
