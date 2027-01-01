"""Fit the network to the training points and the surface prediction.

Two fits in a row. The first never sees the withheld blocks and is scored on them. The second goes on from there with
all points and is the one that is used."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import frame as fr
from field import MLP, evidence, select, winding_rank
from frame import DZ
from volume import pick_device


def robust(x, scale):
    return torch.hypot(x, torch.full_like(x, scale)) - scale


def objective(net, obs, rays, f0, gain, frame, pitch=16.):
    """Points: stay close to the measured radius and on the right rank. Rays: random places of the box, also where no
    mesh was found. There all turns together should bend little and lie on the prediction."""
    n = len(obs)
    phi, z, idx, r, w = obs.T
    a = (rays % frame.angles).float() / frame.angles
    b = (rays // frame.angles).float() * DZ
    across = torch.rand_like(b) < .5                            # bend along the sheet or down the scroll
    da = torch.where(across, 3. / frame.angles, 0.)
    db = torch.where(across, 0., 12.)
    result = net(torch.cat((phi, a, (a - da) % 1, (a + da) % 1)), torch.cat((z, b, b - db, b + db)))
    fit = result[:n]
    centre, left, right = result[n:].chunk(3)
    before = torch.where((a < da)[:, None], left.roll(1, 1), left)      # past the seam a turn has another rank
    after = torch.where((a + da >= 1.)[:, None], right.roll(-1, 1), right)
    point = (robust(select(fit, idx) - r, 3.) * w).mean()
    turn = (robust(winding_rank(fit, r) - idx, .3) * w).mean()
    bend = robust((before + after - 2 * centre)[:, 1:-1], 1.).mean()
    stretch = robust((after - before)[:, 1:-1], 25.).mean()
    gap = robust(centre[:, :-1] - centre[:, 1:] - pitch, 6.).mean()
    if f0 is None:
        if torch.is_tensor(gain) or gain != 0:
            raise ValueError('A placement-only fit requires zero detector weight')
        prob = centre.new_zeros(())
    else:
        prob = (.5 * evidence(rays, centre, f0) + .25 * evidence(rays, centre, f0, -2.)
                + .25 * evidence(rays, centre, f0, 2.)).mean()
    reg = .65 * bend + .035 * stretch + .05 * gap
    total = point + 1.5 * turn + reg - gain * prob
    return total, torch.stack((total, point, turn, bend, gap, prob)).detach()


def stats(x):
    a = x.abs().float().cpu().numpy()
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                within3=float((a < 3).mean()), within8=float((a < 8).mean()))


@torch.no_grad()
def evaluate(net, obs):
    """Radial error in voxels and how often the soft crossing count gives the labelled turn. Strong: weight > 0.6."""
    errors, ranks, nearest = [], [], []
    for p in obs.split(16384):
        phi, z, idx, r, w = p.T
        stack = net(phi, z)
        errors.append(select(stack, idx) - r)
        ranks.append(winding_rank(stack, r) - idx)
        nearest.append((stack - r[:, None]).abs().argmin(1) == idx)
    dr, rank = torch.cat(errors), torch.cat(ranks)
    strong = obs[:, 4] > .6
    return dict(all=stats(dr), strong=stats(dr[strong]), weak=stats(dr[~strong]),
                nearest_placed=float(torch.cat(nearest).float().mean()),
                strong_rank_within_half=float((rank[strong].abs() < .5).float().mean()) if strong.any() else 0.)


def run(root, steps=34000, refit=6000, width=1024, depth=5, batch=12288, rays=2048, evidence_weight=22., pitch=16.,
        span=None, device=None, report_every=2000):
    """span: radial distance from the first to the last turn at the start, in voxels. None: 1.3 * 1,500 voxels for 125
    turns, which suits turns about 16 voxels apart. 'data': measured on the training points."""
    device = pick_device(device)
    cuda = device.type == 'cuda'
    torch.manual_seed(139)
    torch.set_float32_matmul_precision('high')
    frame = fr.load(root)
    out = frame.root / 'fit'
    out.mkdir(exist_ok=True)
    record = fr.read(frame.root / 'inputs.json')
    inputs = record['inputs']
    for name in ('observations.npy', 'hold.npy', 'axis.csv'):
        if fr.sha(frame.root / name) != inputs[name]:
            raise ValueError(f'{name} changed since anchors.py wrote it')
    x = torch.as_tensor(np.load(frame.root / 'observations.npy'), device=device)
    mask = torch.as_tensor(np.load(frame.root / 'hold.npy'), device=device)
    if record.get('placement'):
        from scan_policy import require_native
        pin = require_native(**record['acquisition'])
        if pin['scroll'] != frame.name or pin['microns'] != frame.voxel_um or fr.sha(frame.root / 'frame.json') != inputs['frame.json']:
            raise ValueError('The placement and scanner frame do not match')
        if evidence_weight != 0:
            raise ValueError('Use zero detector weight for placement-only training')
        # The angular perturbations used in the loss are defined at 3072 rays.
        # The saved surface grid has 1536 samples per turn.
        frame = fr.load(root, angles=record['training_angles'])
        # The fixed training mask predates display parking. Keep excluded
        # originals out of both fits and all denominators.
        use = x[:, 4] > 0
        x, mask = x[use], mask[use]
    train, valid = x[~mask], x[mask]
    if not len(train) or not len(valid):
        raise ValueError('The box is too small to withhold a block')
    f0 = torch.as_tensor(np.load(frame.root / 'f0.npy'), device=device) if evidence_weight else None
    if f0 is not None and f0.shape != (frame.rows, frame.angles, frame.radii):
        raise ValueError(f'f0.npy has shape {tuple(f0.shape)}. Run volume.py again for this frame')
    architecture = dict(width=width, depth=depth, turns=frame.turns, height=frame.height)
    if span == 'data':
        lo, hi = np.percentile(x[:, 3].cpu().numpy(), [1, 99])
        leaves = 1 << (frame.turns + 2).bit_length()
        architecture['scale'] = float(max(20., (hi - lo) / frame.turns * leaves / 1.3133))
    elif span is not None:
        architecture['scale'] = float(span) / 1.3133
    net = MLP(**architecture).to(device)
    params = sum(p.numel() for p in net.parameters())
    lr = torch.tensor(.0001, device=device) if cuda else .0001
    gain = torch.tensor(0., device=device) if f0 is not None else 0.
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.001, betas=(.9, .99), fused=cuda,
                                  capturable=cuda)
    print(f'{params:,} parameters on {torch.cuda.get_device_name(device) if cuda else "the CPU"}, {len(x):,} points, '
          f'{len(valid):,} withheld', flush=True)
    report = dict(architecture=architecture, params=params, seed=139, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(device) if cuda else 'cpu',
                  settings=dict(steps=steps, refit=refit, batch=batch, rays=rays, evidence_weight=evidence_weight,
                                pitch=pitch))
    t0 = time.monotonic()
    report['initial'] = evaluate(net, valid)
    for phase, data, count in (('blocked', train, steps), ('refit', x, refit)):
        def step():
            optimizer.zero_grad(set_to_none=True)
            samples = data[torch.randint(len(data), (batch,), device=device)]
            where = torch.randint(frame.angles * frame.rows, (rays,), device=device)
            loss, values = objective(net, samples, where, f0, gain, frame, pitch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 600.)
            optimizer.step()
            return values

        net.progress.fill_(1. if phase == 'blocked' else 4.)
        graph = None
        if cuda:                                                # record one step and replay it: no Python in the loop
            stream = torch.cuda.Stream(device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    step()
            torch.cuda.current_stream(device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                values = step()
        for k in range(1, count + 1):
            u = k / count
            if phase == 'blocked':
                net.progress.fill_(min(4., 1. + u * 5.))
                rate = .00038 * min(1., .2 + k / 200) * (.016 + .984 * math.cos(u * math.pi / 2) ** 2)
                if f0 is not None:
                    gain.fill_(evidence_weight * min(1., max(0., (u - .45) / .30)))
            else:
                rate = .000035 * (.06 + .94 * math.cos(u * math.pi / 2) ** 2)
            if cuda:
                lr.fill_(rate)
                graph.replay()
            else:
                optimizer.param_groups[0]['lr'] = rate
                values = step()
            if k % report_every == 0 or k == count:
                metrics = values.tolist()
                if not np.isfinite(metrics).all():
                    raise FloatingPointError(f'{phase} step {k}: {metrics}')
                now = evaluate(net, valid[::10] if phase == 'blocked' and len(valid) > 50000 else valid)['all']
                sample = 'withheld' if phase == 'blocked' else 'seen in refit'
                print(f'{phase} {k}/{count}, {time.monotonic() - t0:.0f} s, point {metrics[1]:.2f}, turn {metrics[2]:.3f}, '
                      f'prediction {metrics[5]:.3f}, {sample} median {now["median"]:.2f} voxels', flush=True)
        del graph
        torch.save(dict(architecture=architecture, model=net.state_dict(), step=count, phase=phase),
                   out / 'checkpoint.partial')
        (out / 'checkpoint.partial').replace(out / (phase + '.pt'))
        # After the refit nothing is withheld any more. Its scores are on points it has seen.
        torch.set_float32_matmul_precision('highest')
        report[phase] = evaluate(net, valid if phase == 'blocked' else x)
        torch.set_float32_matmul_precision('high')
        report['seconds'] = round(time.monotonic() - t0, 1)
        if cuda:
            report['max_gpu_gib'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
        fr.write(out / 'fit.json', report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--steps', type=int, default=34000)
    p.add_argument('--refit', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--depth', type=int, default=5)
    p.add_argument('--batch', type=int, default=12288)
    p.add_argument('--rays', type=int, default=2048)
    p.add_argument('--evidence-weight', type=float, default=22.)
    p.add_argument('--pitch', type=float, default=16., help='usual distance between two turns, in voxels')
    p.add_argument('--span', help='radial extent at the start, in voxels, or "data"')
    p.add_argument('--device')
    a = p.parse_args()
    run(**vars(a))
