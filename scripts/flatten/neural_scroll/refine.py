"""Pull the sampled spiral onto the surface prediction, at one radius per row, ray and turn.

Every round moves each radius towards the nearest ridge of the prediction along its ray (a mean shift over 17 voxels),
towards the average of its neighbours along the sheet and down the scroll, and towards the measured points. A move is
at most 2.5 voxels and never crosses the middle of the old gap, so two turns stay at least 3.5 voxels apart even though
all radii move at once.

Our runs used a Triton kernel with the same arithmetic. This one is plain PyTorch and also runs on a CPU."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import frame as fr
from field import PITCH_MIN, load_model
from frame import DZ
from train import stats
from volume import pick_device


def relax(x, prior, weight, target, volume, sigma, pull, block=16):
    """One round. x, prior, weight, target: (row, ray, turn). volume: the prediction, (row, ray, radius), uint8."""
    rows, angles, turns = x.shape
    radii = volume.shape[2]
    out = torch.empty_like(x)
    for a in range(0, rows, block):
        b = min(a + block, rows)
        v = x[a:b]
        # Past the seam the neighbour is on the turn before or after.
        left, right = v.roll(1, 1), v.roll(-1, 1)
        left[:, 0, 1:], left[:, 0, 0] = v[:, -1, :-1], v[:, 0, 0]
        right[:, -1, :-1], right[:, -1, -1] = v[:, 0, 1:], v[:, -1, -1]
        up = x[a - 1:b - 1] if a else torch.cat((v[:1], v[:-1]))
        down = x[a + 1:b + 1] if b < rows else torch.cat((v[1:], v[-1:]))
        inside, outside = torch.full_like(v, 2.), torch.full_like(v, radii + 244.)
        inside[:, :, :-1], outside[:, :, 1:] = v[:, :, 1:], v[:, :, :-1]
        base = (v + .5).floor().long()
        mass, moment = torch.zeros_like(v), torch.zeros_like(v)
        for du in range(-8, 9):
            at = base + du
            u = volume[a:b].gather(2, at.clamp(0, radii - 1)).float() / 255.
            u = torch.where((at >= 0) & (at < radii), u, 0.)
            dist = at - v
            h = u * u * torch.exp(-.5 * dist * dist / (sigma * sigma))
            mass += h
            moment += h * dist
        smooth = (1200. / v.clamp_min(200.)).clamp_max(1.7)     # stiffer on tight inner turns
        wt = weight[a:b]
        move = (pull * moment / (.095 + mass) + .29 * smooth * ((left + right) * .5 - v) + .26 * ((up + down) * .5 - v)
                + .018 * (prior[a:b] - v) + wt * (target[a:b] - v))
        move = (move / (1. + wt + .29 * smooth)).clamp(-2.5, 2.5)
        out[a:b] = torch.maximum((v + inside + PITCH_MIN) * .5, torch.minimum(v + move, (v + outside - PITCH_MIN) * .5))
    return out


def stencil(obs, frame):
    """The four grid radii around each point, with bilinear weights."""
    a = obs[:, 0] * frame.angles
    z = (obs[:, 1] / DZ).clamp(0, frame.rows - 1)
    k = obs[:, 2].long()
    for y in (0, 1):
        for x in (0, 1):
            u = (k * frame.angles + a.long() + x).clamp_max(frame.turns * frame.angles - 1)
            row = (z.long() + y).clamp_max(frame.rows - 1)
            ix = (row * frame.angles + u % frame.angles) * frame.turns + u // frame.angles
            yield ix, (1 - (x - a.frac()).abs()) * (1 - (y - z.frac()).abs())


def interp(r, obs, frame):
    return sum(r.view(-1)[idx] * b for idx, b in stencil(obs, frame))


def anchors(r, obs, frame):
    """Spread the measured points on the grid. A point far off the fit counts little: 12 voxels away, half."""
    weight, target = torch.zeros_like(r), torch.zeros_like(r)
    delta = obs[:, 3] - interp(r, obs, frame)
    q = obs[:, 4] / (1 + (delta / 12.) ** 2)
    for idx, b in stencil(obs, frame):
        weight.view(-1).scatter_add_(0, idx, b * q)
        target.view(-1).scatter_add_(0, idx, b * q * delta.clamp(-12., 12.))
    target.div_(weight.clamp_min(1e-5)).add_(r)
    return weight.mul_(3.).clamp_max_(2.5), target


def predict(model, frame, device, block=16):
    layers = torch.empty((frame.rows, frame.angles, frame.turns), device=device)
    for a in range(0, frame.rows, block):
        b = min(a + block, frame.rows)
        j = torch.arange(a * frame.angles, b * frame.angles, device=device)
        for part in j.split(49152):
            r = model((part % frame.angles).float() / frame.angles, (part // frame.angles).float() * DZ)
            layers.view(-1, frame.turns)[part] = r
    return layers


def summarize(r, data, volume, frame):
    """Radial error at the points, and whether the labelled turn is the nearest one of the fit."""
    e = interp(r, data, frame) - data[:, 3]
    strong = data[:, 4] > .6
    out = dict(all=stats(e), strong=stats(e[strong]), weak=stats(e[~strong]))
    sub = data[strong & (data[:, 2] > 0) & (data[:, 2] < frame.turns - 1)]
    if len(sub):
        one = torch.tensor([0, 0, 1, 0, 0], device=r.device)
        here = interp(r, sub, frame)
        outer = (here + interp(r, sub - one, frame)) / 2
        inner = (here + interp(r, sub + one, frame)) / 2
        out['strong_nearest_is_labelled_turn'] = float(((sub[:, 3] < outer) & (sub[:, 3] > inner)).float().mean())
    out['minimum_pitch'] = float((r[:, :, :-1] - r[:, :, 1:]).min())
    if not out['minimum_pitch'] > PITCH_MIN - .01:
        raise ValueError(f'Two turns came as close as {out["minimum_pitch"]:.3f} voxels')
    sel = r[::4, ::4]
    f = volume[::4, ::4].gather(-1, sel.round().long().clamp(0, frame.radii - 1)).float() / 255
    out['mean_prediction'] = float(f.mean())
    out['on_prediction'] = float((f > .4).float().mean())
    return out


@torch.no_grad()
def run(root, phase='refit', rounds=48, pull=.31, device=None, block=16):
    """phase 'blocked' scores the first fit on the withheld blocks. 'refit' makes the surface, fit/radii.npy."""
    device = pick_device(device)
    torch.set_float32_matmul_precision('highest')
    t0 = time.monotonic()
    frame = fr.load(root)
    out = frame.root / 'fit'
    volume = torch.as_tensor(np.load(frame.root / 'f0.npy'), device=device)
    obs = torch.as_tensor(np.load(frame.root / 'observations.npy'), device=device)
    hold = torch.as_tensor(np.load(frame.root / 'hold.npy'), device=device)
    grid = predict(load_model(out / (phase + '.pt'), device), frame, device)
    use, check = (obs[~hold], obs[hold]) if phase == 'blocked' else (obs, obs)
    report = dict(before=summarize(grid, check, volume, frame), rounds=rounds, pull=pull, withheld=phase == 'blocked')
    weight, target = anchors(grid, use, frame)
    x = grid
    for k in range(rounds):
        x = relax(x, grid, weight, target, volume, 4. if k < 12 else 2.5, pull, block)
    report['after'] = summarize(x, check, volume, frame)
    report['seconds'] = round(time.monotonic() - t0, 1)
    fr.write(out / (phase + '_grid.json'), report)
    if phase == 'refit':
        np.save(out / 'radii.npy', x.permute(0, 2, 1).contiguous().cpu().numpy())      # row, turn, ray
    b, a = report['before']['strong'], report['after']['strong']
    if b.get('median') is not None:
        print(f'{phase}: median error {b["median"]:.2f} -> {a["median"]:.2f} voxels, within 3 voxels '
              f'{100 * b["within3"]:.0f}% -> {100 * a["within3"]:.0f}% '
              f'({"withheld points" if phase == "blocked" else "points it has seen"})', flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('phase', choices=['blocked', 'refit'])
    p.add_argument('--rounds', type=int, default=48)
    p.add_argument('--pull', type=float, default=.31, help='weight of the prediction, 0 to follow the points alone')
    p.add_argument('--device')
    run(**vars(p.parse_args()))
