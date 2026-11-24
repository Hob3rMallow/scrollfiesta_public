"""Ink label denoiser, stage 2b: train the denoiser (configs/ink/ink_denoise.json 'train').

A 2-D U-Net maps reader-v2 maps on the working grid to the clean ink label. Arms (pre-registered 2026-10-01):
  A  inputs fwd + mask                       trained on bank tiles through the fitted simulator
  B  inputs fwd + rev + mask                 idem (the side test as an input)
  C  inputs fwd + rev + mask + edge distance idem
  R  inputs fwd + rev + mask                 CONTROL: trained on the REAL fit-window maps only (no simulator)
Simulated batches: a bank item (weighted by known px) -> random tile, rot90/flip, scale jitter (letter sizes
differ between scrolls) -> a real sheet-mask crop (fit windows; masks carry no labels) -> the simulator with
every fitted parameter jittered (domain randomisation) -> inputs. Target: ink where the clean ink fraction >= .5,
not ink where < .5, ignored where the bank is unknown or off the mask. Loss BCE + soft Dice; AdamW, cosine,
bf16; checkpoint every 'ckpt_every' steps, resumable. -> <exp>/train/<arm>_s<seed>/{model.pth, log.jsonl, run.json}

    python/.venv/Scripts/python.exe scripts/ink/inkdn_train.py train <arm> <seed> | selftest

Analysis/ML side: Python (user 2026-09-29). Nothing here feeds a deliverable.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402
import inkdn_sim as SIM  # noqa: E402

ARMS = {'A': ('fwd', 'mask'), 'B': ('fwd', 'rev', 'mask'), 'C': ('fwd', 'rev', 'mask', 'edge'),
        'R': ('fwd', 'rev', 'mask')}


# ----------------------------------------------------------------------------------------------------- model
def make_unet(cin, base=32, depth=5, cap=256):
    import torch
    import torch.nn as nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                             nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [min(base * 2 ** i, cap) for i in range(depth + 1)]
            self.ch = ch
            self.enc = nn.ModuleList([block(cin if i == 0 else ch[i - 1], ch[i]) for i in range(depth + 1)])
            self.up = nn.ModuleList([nn.Conv2d(ch[i + 1], ch[i], 1) for i in range(depth)])
            self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(depth)])
            self.head = nn.Conv2d(ch[0], 1, 1)

        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x)
                if i < len(self.enc) - 1:
                    skips.append(x)
                    x = nn.functional.max_pool2d(x, 2)
            for i in reversed(range(len(self.dec))):
                x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
                x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
            return self.head(x)[:, 0]
    return UNet()


def edge_channel(mask_np):
    """Distance to the mask edge (working px), squashed to [0, 1): 1 - exp(-d / 16)."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt(mask_np)
    return (1 - np.exp(-d / 16.0)).astype(np.float32)


def stack_inputs(arm, fwd, rev, mask, edge=None):
    """(B, cin, H, W) torch inputs of an arm from (B, H, W) tensors."""
    import torch
    parts = {'fwd': fwd, 'rev': rev, 'mask': mask.float(), 'edge': edge}
    return torch.stack([parts[k] for k in ARMS[arm]], 1)


# ------------------------------------------------------------------------------------------------------ data
def load_bank(c):
    """Bank items on the working grid: list of (g ink fraction, k known fraction) float16 arrays + weights.
    HUMAN-LABELLED pixels only (2026-10-01, before any denoiser result: the team's 2.4 um maps thresholded at 128
    carry round blob noise between the text lines, e.g. PHerc0139 w039, so they are not 'labels we know are good')."""
    k = int(c['work']['downsample'])
    bd = C.exp_dir(c) / 'bank'
    idx = C.read_json(bd / 'index.json')
    items, w = [], []
    for r in idx['items']:
        if 'error' in r or r.get('human_px', 0) < 10000:
            continue
        z = np.load(bd / 'items' / f"{r['item']}.npz")
        lab = np.where(z['source'] == 2, z['labels'], 0)
        if (lab == 2).sum() < 1000:
            continue
        g = SIM.downsample(lab == 2, k).astype(np.float16)
        kn = SIM.downsample(lab > 0, k).astype(np.float16)
        items.append((r['item'], g, kn))
        w.append(float((kn >= 0.5).sum()))
    w = np.asarray(w)
    return items, w / w.sum()


def load_masks(c):
    """Sheet-mask crops pool: the fit windows' masks on the working grid (labels never read)."""
    k = int(c['work']['downsample'])
    out = []
    for s in c['calibration']['fit']:
        m = C.read_tif(C.sheet_spec(s, c)['mask']) > 0
        out.append(SIM.downsample(m, k) > 0.999)
    return out


def bank_batch(items, wts, masks, B, size, rng, blank_frac=0.0):
    """B clean tiles (g, known) + B mask crops, numpy float32 / bool, (B, size, size). A blank_frac share of the
    tiles is BLANK PAPYRUS (no ink, all known): the human labels sit on text-dense regions (21-44% ink vs 5-10% on
    real sheets), so without these the denoiser would never see a large inkless area."""
    from PIL import Image
    G = np.zeros((B, size, size), np.float32)
    K = np.zeros((B, size, size), np.float32)
    M = np.ones((B, size, size), bool)
    for b in range(B):
        if rng.random() < blank_frac:
            K[b] = 1.0
            items_try = 0
        else:
            items_try = 20
        for _ in range(items_try):
            name, g, kn = items[rng.choice(len(items), p=wts)]
            s = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))
            src = int(round(size / s))
            H, W = g.shape
            if H < src or W < src:
                continue
            y, x = rng.integers(0, H - src + 1), rng.integers(0, W - src + 1)
            kt = kn[y:y + src, x:x + src].astype(np.float32)
            if (kt >= 0.5).mean() < 0.4:
                continue
            gt = g[y:y + src, x:x + src].astype(np.float32)
            if src != size:
                gt = np.asarray(Image.fromarray(gt, mode='F').resize((size, size), Image.BILINEAR))
                kt = np.asarray(Image.fromarray(kt, mode='F').resize((size, size), Image.BILINEAR))
            # flips only: the text lines and the fibre-aligned false positives both run along the rows (census)
            if rng.random() < 0.5:
                gt, kt = gt[:, ::-1], kt[:, ::-1]
            if rng.random() < 0.5:
                gt, kt = gt[::-1], kt[::-1]
            G[b], K[b] = gt, kt
            break
        if masks and rng.random() < 0.85:
            m = masks[rng.integers(len(masks))]
            H, W = m.shape
            for _ in range(20):
                y, x = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
                mt = m[y:y + size, x:x + size]
                if mt.mean() > 0.3:
                    M[b] = mt[::-1] if rng.random() < 0.5 else mt
                    break
    return G, K, M


def jitter(P, sig, rng):
    """Domain randomisation around the fitted parameters (log / logit space, std sig)."""
    out = dict(P)
    for n, v in P.items():
        if n in SIM.POSITIVE:
            out[n] = float(v * np.exp(rng.normal(0, sig)))
        elif n in SIM.UNIT:
            v = min(max(v, 1e-3), 1 - 1e-3)
            out[n] = float(1 / (1 + np.exp(-(np.log(v / (1 - v)) + rng.normal(0, sig)))))
        elif n in ('bias_f', 'bias_r'):
            out[n] = float(v + rng.normal(0, sig))
    if out['out_hi'] < out['out_lo'] + 0.1:
        out['out_hi'] = min(1.0, out['out_lo'] + 0.1)
    return out


def sim_batch(c, P, items, wts, masks, B, size, rng, gen, dev, arm):
    import torch
    G, K, M = bank_batch(items, wts, masks, B, size, rng, float(c['train'].get('blank_frac', 0.0)))
    Gt = torch.from_numpy(G).to(dev)
    Mt = torch.from_numpy(M).to(dev)
    gh = torch.stack([torch.roll(Gt, 1, 0).flip(-1), torch.roll(Gt, 2, 0).flip(-2)], 1)
    dist = SIM.edge_distance(Mt)
    fs, rs = [], []
    # one jittered parameter draw per quarter batch (cheap diversity)
    q = max(1, B // 4)
    for i in range(0, B, q):
        Pj = jitter(P, float(c['train']['jitter_sigma']), rng)
        sl = slice(i, i + q)
        if rng.random() > float(c['train']['ghost_prob']):
            Pj['ghost_amp'] = 0.0
        f, r = SIM.simulate(Gt[sl], Mt[sl], Pj, gen, dev, ghost=gh[sl], dist=dist[sl])
        fs.append(f)
        rs.append(r)
    f, r = torch.cat(fs), torch.cat(rs)
    edge = torch.from_numpy(np.stack([edge_channel(m) for m in M])).to(dev) if 'edge' in ARMS[arm] else None
    x = stack_inputs(arm, f, r, Mt, edge)
    known = torch.from_numpy(K).to(dev) >= 0.5
    y = (Gt >= 0.5).float()
    w = (known & Mt).float()
    return x, y, w


def real_tiles(c):
    """The control arm's data: real fit-window maps on the working grid."""
    wins = [SIM.work_window(c, s) for s in c['calibration']['fit']]
    return wins


def real_batch(wins, B, size, rng, dev, arm):
    import torch
    X, Y, Wt = [], [], []
    while len(X) < B:
        w = wins[rng.integers(len(wins))]
        H, W = w['g'].shape
        y, x = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
        sl = (slice(y, y + size), slice(x, x + size))
        sup, m = w['sup'][sl], w['mask'][sl]
        if (sup >= 0.5).mean() < 0.4:
            continue
        fx, fy = rng.random() < 0.5, rng.random() < 0.5             # flips only (rows stay rows)
        t = lambda a: np.ascontiguousarray(a[::-1 if fy else 1, ::-1 if fx else 1])  # noqa: E731
        f, r, g, s_, mm = t(w['fwd'][sl]), t(w['rev'][sl]), t(w['g'][sl]), t(sup), t(m)
        X.append((f, r, mm))
        Y.append((g >= 0.5).astype(np.float32))
        Wt.append(((s_ >= 0.5) & mm).astype(np.float32))
    f = torch.from_numpy(np.stack([a[0] for a in X]).astype(np.float32)).to(dev)
    r = torch.from_numpy(np.stack([a[1] for a in X]).astype(np.float32)).to(dev)
    mm = torch.from_numpy(np.stack([a[2] for a in X])).to(dev)
    return stack_inputs(arm, f, r, mm), torch.from_numpy(np.stack(Y)).to(dev), torch.from_numpy(np.stack(Wt)).to(dev)


# ----------------------------------------------------------------------------------------------------- train
def loss_fn(logits, y, w):
    import torch
    import torch.nn.functional as Fn
    bce = (Fn.binary_cross_entropy_with_logits(logits.float(), y, reduction='none') * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(logits.float())
    dice = 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)
    return bce + dice, bce, dice


def train(arm, seed):
    import torch
    c = C.cfg()
    C.pin_gpu(c)
    dev = C.device(c)
    tc = c['train']
    out = C.exp_dir(c) / 'train' / f'{arm}_s{seed}'
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    P = None if arm == 'R' else C.read_json(C.exp_dir(c) / 'sim' / 'sim_params.json')['params']
    if arm == 'R':
        wins = real_tiles(c)
    else:
        items, wts = load_bank(c)
        masks = load_masks(c)
        C.log(f'bank: {len(items)} items; masks: {len(masks)} windows')
    model = make_unet(len(ARMS[arm]), int(tc['base']), int(tc['depth'])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc['lr']), weight_decay=float(tc['wd']))
    steps, warm = int(tc['steps']), int(tc['warmup'])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    start = 0
    ck = out / 'checkpoint.pth'
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        start = st['step']
        rng = st['rng']
        gen.set_state(st['gen'].to(gen.device) if hasattr(st['gen'], 'to') else st['gen'])
        C.log(f'resumed at step {start}')
    B, size = int(tc['batch']), int(tc['tile'])
    t0 = time.time()
    logf = open(out / 'log.jsonl', 'a')
    model.train()
    for step in range(start, steps):
        if arm == 'R':
            x, y, w = real_batch(wins, B, size, rng, dev, arm)
        else:
            x, y, w = sim_batch(c, P, items, wts, masks, B, size, rng, gen, dev, arm)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            logits = model(x)
        loss, bce, dice = loss_fn(logits, y, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            rec = dict(step=step, loss=float(loss), bce=float(bce), dice=float(dice), lr=sched.get_last_lr()[0],
                       sec=round(time.time() - t0, 1))
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            if step % 250 == 0:
                C.log(f'{arm} s{seed} step {step}/{steps}: loss {float(loss):.4f} (bce {float(bce):.4f} dice '
                      f'{float(dice):.4f}) {time.time() - t0:.0f} s')
        if (step + 1) % int(tc['ckpt_every']) == 0 or step == steps - 1:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1,
                            rng=rng, gen=gen.get_state()), ck)
    torch.save(dict(model=model.state_dict(), arm=arm, inputs=ARMS[arm], base=int(tc['base']),
                    depth=int(tc['depth']), seed=seed, sim_params=P, downsample=int(c['work']['downsample'])),
               out / 'model.pth')
    C.receipt(out / 'run.json', __file__, stage='train', arm=arm, seed=seed, steps=steps,
              seconds=round(time.time() - t0, 1), device=str(dev))
    C.log(f'{arm} s{seed}: done ({time.time() - t0:.0f} s)')


def load_denoiser(path, dev):
    import torch
    st = torch.load(path, map_location=dev, weights_only=False)
    m = make_unet(len(st['inputs']), st['base'], st['depth']).to(dev)
    m.load_state_dict(st['model'])
    m.eval()
    return m, st


# -------------------------------------------------------------------------------------------------- selftest
def selftest():
    import torch
    dev = torch.device('cpu')
    ok = 0
    # shapes for every arm; the U-Net keeps the tile size
    for arm, ins in ARMS.items():
        m = make_unet(len(ins), base=8, depth=3)
        x = torch.randn(2, len(ins), 64, 64)
        assert m(x).shape == (2, 64, 64)
    ok += 1
    # the loss ignores weight-0 pixels and decreases when overfitting one synthetic tile
    torch.manual_seed(0)
    g = torch.zeros(1, 64, 64)
    g[:, 20:30, 10:50] = 1
    mask = torch.ones(1, 64, 64, dtype=torch.bool)
    gen = torch.Generator().manual_seed(1)
    f, r = SIM.simulate(g, mask, dict(SIM.PARAMS, ghost_amp=0.0, rim_amp=0.0), gen, dev)
    x = stack_inputs('B', f, r, mask)
    w = torch.ones(1, 64, 64)
    w[:, :, :5] = 0
    m = make_unet(3, base=8, depth=3)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    l0 = None
    for i in range(150):
        loss, _, _ = loss_fn(m(x), g, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        l0 = float(loss) if l0 is None else l0
    assert float(loss) < 0.35 * l0, (l0, float(loss))
    y2 = g.clone()
    y2[:, :, :5] = 1 - y2[:, :, :5]                         # flipping ignored pixels changes nothing
    assert abs(float(loss_fn(m(x), g, w)[0]) - float(loss_fn(m(x), y2, w)[0])) < 1e-6
    ok += 1
    # jitter keeps the value range sane
    rng = np.random.default_rng(0)
    for _ in range(100):
        Pj = jitter(SIM.PARAMS, 0.5, rng)
        assert Pj['out_hi'] >= Pj['out_lo'] + 0.1 - 1e-9 and Pj['tex_amp'] > 0
    ok += 1
    print(f'inkdn_train selftest: {ok} groups passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['train', 'selftest'])
    ap.add_argument('arm', nargs='?', choices=list(ARMS))
    ap.add_argument('seed', nargs='?', type=int, default=0)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        train(a.arm, a.seed)


if __name__ == '__main__':
    main()
