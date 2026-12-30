"""Draw surface points and normals evenly by area from the meshes of a grid run or one assembled mesh.

Triangles are used as they are. A face with twice the area gives twice the points, however finely it is meshed."""
import argparse
import concurrent.futures as cf
import struct
import time
from pathlib import Path

import numpy as np

import frame as fr

HEADER = struct.Struct('<8s4I5Q')
SAMPLE = np.dtype([('zyx', '<f4', 3), ('normal', '<f4', 3), ('chart', '<i4'), ('uv', '<f4', 2), ('weight', '<f4')])


def mesh(path):
    """Vertices (z, y, x), faces, UV or None and chart numbers or None of a VESMESH1 file (src/common/mesh_bin.h)."""
    path = Path(path)
    with path.open('rb') as f:
        magic, version, end, flag, size, nv, nf, vo, uo, fo = HEADER.unpack(f.read(64))
    if (magic, version, end, size, vo) != (b'VESMESH1', 1, 0x01020304, 64, 64) or flag not in (0, 1, 3):
        raise ValueError(f'{path} is not a VESMESH1 mesh (magic {magic!r}, version {version}, flags {flag})')
    if path.stat().st_size != fo + 12 * nf:
        raise ValueError(f'{path} is truncated')
    points = np.memmap(path, '<f4', 'r', offset=vo, shape=(nv, 3)) if nv else np.empty((0, 3), '<f4')
    faces = np.memmap(path, '<i4', 'r', offset=fo, shape=(nf, 3)) if nf else np.empty((0, 3), '<i4')
    uv = np.memmap(path, '<f8' if flag == 3 else '<f4', 'r', offset=uo, shape=(nv, 2)) if uo and nv else None
    side = path.with_name(path.stem + '_chart.i32')
    chart = np.memmap(side, '<i4', 'r', shape=(nv,)) if side.is_file() and nv else None
    return points, faces, uv, chart


def samples(points, faces, uv, charts, cube, spacing, seed):
    rng = np.random.default_rng(seed)
    v = points[faces]
    ab, ac = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    norm = np.cross(ab, ac)
    area = np.sqrt(np.einsum('ij,ij->i', norm, norm)) * .5
    run = area.cumsum(dtype='f8')
    if not len(run) or run[-1] <= 0:
        return np.empty(0, dtype=SAMPLE), 0
    if not np.isfinite(run[-1]):
        raise ValueError('A mesh triangle is not finite')
    idx = run.searchsorted(np.arange(rng.uniform() * spacing, run[-1], spacing), side='right')
    a, b = rng.random((2, len(idx)), dtype='f4')
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    out = np.empty(len(idx), SAMPLE)
    out['zyx'] = v[idx, 0] + ab[idx] * a[:, None] + ac[idx] * b[:, None]
    out['normal'] = norm[idx] / (2 * area[idx, None])
    out['uv'] = 0
    if uv is not None:
        tri = uv[faces[idx]]
        out['uv'] = tri[:, 0] + (tri[:, 1] - tri[:, 0]) * a[:, None] + (tri[:, 2] - tri[:, 0]) * b[:, None]
    out['chart'] = cube if charts is None else charts[faces[idx, 0]]
    out['weight'] = spacing
    return out, float(run[-1])


def sample_part(job):
    file, start, n, cube, spacing, seed = job
    points, faces, uv, charts = mesh(file)
    return samples(points, faces[start:start + n], uv, charts, cube, spacing, seed)


def cube_files(path, spacing, seed):
    """The final meshes of a grid_pipeline run: <run>/dump/<cube>/<cube>_step12_final/<cube>_step12_final_all.vmesh."""
    path = path / 'dump' if (path / 'dump').is_dir() else path
    for i, d in enumerate(sorted(path.glob('z*_y*_x*'))):
        name = d.name + '_step12_final'
        if (d / name / (name + '_all.vmesh')).exists():
            yield d / name / (name + '_all.vmesh'), 0, 2 ** 32, i, spacing, seed + i


def sample_set(source, dest, workers=6, spacing=512., seed=735):
    """spacing: square voxels of mesh per point."""
    source, dest = Path(source), Path(dest)
    if source.is_dir():
        jobs = list(cube_files(source, spacing, seed))
    else:
        step = 500000
        faces = len(mesh(source)[1])
        jobs = [(source, start, step, -1, spacing, seed + i) for i, start in enumerate(range(0, faces, step))]
    if not jobs:
        raise ValueError(f'No final cube meshes under {source}')
    t = time.monotonic()
    tmp = dest.with_suffix('.partial')
    count, total = 0, 0.
    with cf.ThreadPoolExecutor(workers) as pool, tmp.open('wb') as f:
        for k in range(0, len(jobs), 160):
            for data, area in pool.map(sample_part, jobs[k:k + 160]):
                total += area
                count += len(data)
                f.write(memoryview(data))
    if not count or tmp.stat().st_size != SAMPLE.itemsize * count:
        raise ValueError(f'{source} gave no surface points')
    tmp.replace(dest)
    stats = dict(source=str(source), parts=len(jobs), samples=count, area=total, spacing=spacing, seed=seed,
                 connected=not source.is_dir(), seconds=round(time.monotonic() - t, 2))
    fr.write(dest.with_suffix('.json'), stats)
    print(f'{count:,} surface points from {len(jobs)} parts, {total:,.0f} square voxels', flush=True)
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('source', type=Path, help='a grid_pipeline output folder or one .vmesh file')
    p.add_argument('--name', default='mesh', help='name of the point set')
    p.add_argument('--spacing', type=float, default=512.)
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    sample_set(a.source, a.root / (a.name + '.samples'), a.workers, a.spacing)
