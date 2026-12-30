"""Fit a whole scroll box with one command: meshes and surface prediction in, ordered surface and flat strip out.

The stages run in this order. Each can also be run by itself, and --start goes on from any of them:
frame, points, depth, labels, prediction, train, refine, flatten, check."""
import argparse
import time
from pathlib import Path

import anchors
import flatten
import flux
import frame as fr
import mesh_evidence
import orient
import probe
import refine
import train
import volume

STAGES = ['frame', 'points', 'depth', 'labels', 'prediction', 'train', 'refine', 'flatten', 'check']


def fit(root, bounds, axis, meshes, prediction, turns, start='frame', device=None, spacing=512., cell=24, chart_lock=0.,
        settings=None, frame_settings=None):
    """settings: keywords of train.run. frame_settings: direction, angles, radii, first_turn, voxel_um, name."""
    root = Path(root)
    begin, t0, summary = STAGES.index(start), time.monotonic(), {}

    def due(stage):
        if STAGES.index(stage) < begin:
            return False
        print(f'\n[{stage}] {time.monotonic() - t0:.0f} s', flush=True)
        return True
    if due('frame'):
        fr.create(root, bounds, axis, **(frame_settings or {}))
    frame = fr.load(root)
    if due('points'):
        mesh_evidence.sample_set(meshes, root / 'mesh.samples', spacing=spacing)
    if due('depth'):
        flux.run(root, step=cell)
        orient.run(root, device=device)
    if due('labels'):
        if not turns:
            stats = fr.read(root / 'flux.json')
            raise SystemExit(f'Give the number of turns with --turns and go on with --start labels. The meshes show '
                             f'{stats["mean_crossings"]:.0f} on average and {stats["crossings_90"]:.0f} on the fullest '
                             'tenth of the rays.')
        summary['labels'] = anchors.run(root, turns, chart_lock=chart_lock)
    if due('prediction'):
        volume.polar(prediction, root / 'f0.npy', frame, device)
    if due('train'):
        summary['train'] = train.run(root, device=device, **(settings or {}))
    if due('refine'):
        summary['withheld'] = refine.run(root, 'blocked', device=device)
        summary['refit'] = refine.run(root, 'refit', device=device)
    if due('flatten'):
        summary['layout'] = flatten.run(root, device)
    if due('check') and fr.read(root / 'mesh.json').get('connected'):
        summary['probe'] = probe.run(root)
    print(f'\nDone in {time.monotonic() - t0:.0f} s. Export the surface with export.py {root} SEGMENTS', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path, help='folder of the fit')
    p.add_argument('--bounds', type=int, nargs=6, required=True, metavar=('Z0', 'Z1', 'Y0', 'Y1', 'X0', 'X1'))
    p.add_argument('--axis', type=Path, required=True, help='scroll axis, CSV with columns z, y, x')
    p.add_argument('--meshes', type=Path, required=True, help='grid_pipeline output folder or one .vmesh file')
    p.add_argument('--prediction', type=Path, required=True, help='surface prediction, Zarr, uint8')
    p.add_argument('--turns', type=int, default=0, help='number of turns in the box')
    p.add_argument('--direction', type=int, choices=[-1, 1], default=1,
                   help='1 if the sheet runs inwards with growing atan2(y, x), else -1')
    p.add_argument('--start', choices=STAGES, default='frame')
    p.add_argument('--device', help='cuda or cpu')
    p.add_argument('--steps', type=int, default=34000)
    p.add_argument('--refit', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--depth', type=int, default=5)
    p.add_argument('--chart-lock', type=float, default=0., help='0 to 1: how firmly a connected piece keeps one turn')
    p.add_argument('--cell', type=int, default=24, help='voxels per cell of the depth grid, about the gap between two turns')
    p.add_argument('--voxel-um', type=float, default=0.)
    p.add_argument('--first-turn', type=float, default=0.)
    p.add_argument('--name', default='')
    a = p.parse_args()
    fit(a.root, a.bounds, a.axis, a.meshes, a.prediction, a.turns, a.start, a.device, cell=a.cell, chart_lock=a.chart_lock,
        settings=dict(steps=a.steps, refit=a.refit, width=a.width, depth=a.depth),
        frame_settings=dict(direction=a.direction, voxel_um=a.voxel_um, first_turn=a.first_turn, name=a.name))
