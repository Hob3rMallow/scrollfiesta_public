"""Ink challenger trainer (2026-10-02): Giorgio's program on the Hecate architecture.

  start     the released Hecate 9.6 um (output/ink9um_models/hecate, MIT); BatchNorm statistics frozen (eval mode)
  2-D       reader-v2's dense native labels (huggingface.co/datasets/domenicor046/reader-v2-labels: team maps of a
            finer scan, ink >= 128, supervised >= 128 | <= 64, on the middle layer) on the native renders of 70
            segments / 6 objects (none of the evaluation segments)
  3-D       "label ink in 3-D by running the current Hecate and refining it": the FROZEN original Hecate's per-plane
            ink profile on the patch, normalised to its peak, is the 3-D target on supervised ink px; supervised
            not-ink px are 0 at every depth
  reversed  a share of the patches are seen with the depth order reversed and an all-zero target (ink is one-sided:
            the verso view carries no ink) -- against texture false alarms (Hecate flags 58% of blank papyrus)
  anchor    unsupervised px (the uncertain band) pulled toward the frozen original's 2-D output
Patches: a native crop around a supervised px (half ink-centred), resampled on the GPU to Hecate's contract exactly
as at inference (whole depth -> round(D * um / 9.6) planes: area in x/y, linear in z; the central 16 planes), labels
area-resampled (>= .5); flips / rot90 and mild contrast / blur jitter. Renders are loaded into RAM once.

    python/.venv/Scripts/python.exe scripts/ink/inkch_train.py train <tag> | selftest

Config: configs/ink/ink_challenger.json. Analysis/ML side (user 2026-09-29).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402

EXP = C.ROOT / 'output/ink_challenger_20261002'
DATA = EXP / 'data'
LAB = DATA / 'reader_v2_labels' / 'reader-v2-labels'
CFG = C.ROOT / __import__('os').environ.get('INKCH_CONFIG', 'configs/ink/ink_challenger.json')   # smoke: a variant
UM = {'0139': 9.362, '0814': 9.362, '0500P2': 9.362, '0009B': 8.64, '0343P': 8.64, '0172': 7.91}


def cfg():
    return C.read_json(CFG)


# ------------------------------------------------------------------------------------------------------ data
class Segment:
    """One training segment in RAM: render (D, H, W) uint8, ink / supervised (H, W) bool on the label layer."""

    def __init__(self, it, label_t=None):
        import zarr
        d = item_dir(it)
        self.name, self.obj = it['segment'], it['object']
        self.um = UM['0139' if it['object'] == '0139h' else it['object']]
        self.vol = np.asarray(zarr.open(str(d / 'sv.zarr' / '0'), mode='r')[:])
        if label_t and it['kind'] in ('train', 'extra'):
            # round 6: stricter teacher labels (ink = map >= label_t: the stroke cores; inkch_relabel.py)
            import inkch_extra as X
            self.ink, self.sup = X.load_labels(d, f'teacher_labels_t{int(label_t)}.npz')
        elif it['kind'] == 'extra':
            # goal-2 extra teacher-map segments (inkch_extra.py): reader-v2-labels' recipe, minus every pixel within
            # 10 vox (3-D) of a test segment
            import inkch_extra as X
            self.ink, self.sup = X.load_labels(d)
        elif it['kind'] == 'human':
            # human labels (the 'best 2-D labels'): ink / reviewed (supervision | validation) from the hi-res canvas,
            # area-resized onto the native canvas exactly as the evaluation does (inkch_eval.human_masks)
            import inkch_eval as EV
            self.ink, self.sup = EV.human_masks(dict(it, object=it['object']), self.vol.shape[1:])
            assert self.ink is not None, it['segment']
        else:
            lz = int(it['label_z'])
            ld = LAB / it['object'] / it['segment']
            ink = zarr.open(str(ld / f"{it['segment']}_inklabels.zarr"), mode='r')['0']
            sup = zarr.open(str(ld / f"{it['segment']}_supervision_mask.zarr"), mode='r')['0']
            self.ink = np.asarray(ink[lz]) > 0
            self.sup = np.asarray(sup[lz]) > 0
        assert self.ink.shape == self.vol.shape[1:] == self.sup.shape, (it['segment'], self.ink.shape, self.vol.shape)
        ys, xs = np.nonzero(self.sup)
        self.sup_idx = np.stack([ys, xs], 1).astype(np.int32)
        ys, xs = np.nonzero(self.ink & self.sup)
        self.ink_idx = np.stack([ys, xs], 1).astype(np.int32)
        self.n_sup = len(self.sup_idx)


def item_dir(it):
    """A plan item's data folder ('data_dir' for items whose render lives under another object's folder)."""
    return DATA / it['data_dir'] if it.get('data_dir') else DATA / it['object'] / it['segment'][:60]


def extra_ready(it):
    """An 'extra' segment trains only with its labels built and the reader-v2 alignment gate passed."""
    gate = DATA / 'extra_gate.json'
    g = C.read_json(gate).get(it['segment'], {}) if gate.exists() else {}
    return (item_dir(it) / 'teacher_labels.npz').exists() and bool(g.get('passed'))


def load_segments(c, log=True):
    excl = set(c['train'].get('exclude_objects', []))
    kinds = ({'train'} | ({'human'} if c['train'].get('human_share', 0) > 0 else set()) |
             ({'extra'} if c['train'].get('extra') else set()))
    items = [i for i in C.read_json(DATA / 'plan.json') if i['kind'] in kinds and i['object'] not in excl]
    segs = []
    for it in items:
        d = item_dir(it)
        ld = LAB / it['object'] / it['segment']
        if not ((d / 'fetched.json').exists() or it.get('data_dir')):
            continue
        if it['kind'] == 'train' and not ld.exists():
            continue
        if it['kind'] == 'extra' and not extra_ready(it):
            if log:
                C.log(f"extra {it['segment'][:40]}: labels or gate missing -> skipped")
            continue
        lt = c['train'].get('label_threshold')
        if lt and it['kind'] in ('train', 'extra') and not (d / f'teacher_labels_t{int(lt)}.npz').exists():
            if log:
                C.log(f"{it['segment'][:40]}: no t{int(lt)} labels -> skipped")
            continue
        t = time.time()
        segs.append(Segment(it, lt))
        if log:
            C.log(f"loaded {it['object']}/{it['segment'][:40]} {segs[-1].vol.shape} sup {segs[-1].n_sup:,} "
                  f"ink {len(segs[-1].ink_idx):,} ({time.time() - t:.0f} s)")
    return segs


def native_crop(seg, cy, cx, side):
    """(D, side, side) render crop and (side, side) ink / sup crops centred on (cy, cx), zero-padded at borders."""
    D, H, W = seg.vol.shape
    y0, x0 = cy - side // 2, cx - side // 2
    v = np.zeros((D, side, side), np.uint8)
    ink = np.zeros((side, side), bool)
    sup = np.zeros((side, side), bool)
    a0, b0 = max(0, y0), max(0, x0)
    a1, b1 = min(H, y0 + side), min(W, x0 + side)
    if a1 > a0 and b1 > b0:
        v[:, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = seg.vol[:, a0:a1, b0:b1]
        ink[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = seg.ink[a0:a1, b0:b1]
        sup[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = seg.sup[a0:a1, b0:b1]
    return v, ink, sup


def to_contract(vol, um, dev):
    """(B, D, h, w) uint8 native crops (same um) -> (B, 1, 16, 64, 64) float /255 at 9.6 um: area in x/y, linear
    in z (plane centres (k + .5) / f - .5 as hecate_eval.resample_96), the central 16 planes."""
    import torch
    import torch.nn.functional as F
    f = um / 9.6
    x = torch.as_tensor(vol, device=dev).float()
    B, D, h, w = x.shape
    x = F.adaptive_avg_pool2d(x, (64, 64))                         # area (h, w = round(64 / f))
    oz = int(round(D * f))
    zs = (torch.arange(oz, device=dev, dtype=torch.float32) + 0.5) / f - 0.5
    z0 = zs.floor().clamp(0, D - 1).long()
    z1 = (z0 + 1).clamp(0, D - 1)
    wt = (zs - z0.float()).clamp(0, 1).view(1, -1, 1, 1)
    x = torch.round((1 - wt) * x[:, z0] + wt * x[:, z1])          # uint8 rounding as the inference path
    c0 = oz // 2 - 8
    return (x[:, c0:c0 + 16] / 255.0)[:, None]


def labels_to_contract(ink, sup, dev):
    import torch
    import torch.nn.functional as F
    i = F.adaptive_avg_pool2d(torch.as_tensor(ink, device=dev).float()[:, None], (64, 64))[:, 0]
    s = F.adaptive_avg_pool2d(torch.as_tensor(sup, device=dev).float()[:, None], (64, 64))[:, 0]
    return (i >= 0.5).float(), (s >= 0.5).float()


class Sampler:
    def __init__(self, segs, c, rng):
        self.segs, self.c, self.rng = segs, c, rng
        objs = sorted({s.obj for s in segs})
        q = c['train']['object_quota']
        w = np.array([q.get(s.obj, 1.0) * s.n_sup / sum(t.n_sup for t in segs if t.obj == s.obj) for s in segs])
        hs = float(c['train'].get('human_share', 0.0))
        hum = np.array([s.obj == '0139h' for s in segs])
        if hs > 0 and hum.any():                          # human-labelled segments get human_share of the draws
            w = np.where(hum, w / w[hum].sum() * hs, w / w[~hum].sum() * (1 - hs))
        self.p = w / w.sum()
        self.objs = objs

    def batch(self, B, dev):
        """A batch per native pixel size (crops of one um share a resampling): list of (x, ink, sup, rev)."""
        import torch
        tc = self.c['train']
        groups = {}
        for _ in range(B):
            s = self.segs[self.rng.choice(len(self.segs), p=self.p)]
            pool = s.ink_idx if (self.rng.random() < tc['ink_centred'] and len(s.ink_idx)) else s.sup_idx
            cy, cx = pool[self.rng.integers(len(pool))]
            side = int(round(64 * 9.6 / s.um))
            jy, jx = self.rng.integers(-16, 17, 2)
            v, ink, sup = native_crop(s, int(cy + jy), int(cx + jx), side)
            k, fy, fx = int(self.rng.integers(0, 4)), self.rng.random() < .5, self.rng.random() < .5
            tr = lambda a: np.ascontiguousarray(np.flip(np.rot90(a, k, axes=(-2, -1)), axis=-1) if fx else  # noqa: E731
                                                np.rot90(a, k, axes=(-2, -1)))
            v, ink, sup = tr(v), tr(ink), tr(sup)
            if fy:
                v, ink, sup = np.ascontiguousarray(v[..., ::-1, :]), ink[::-1].copy(), sup[::-1].copy()
            rev = self.rng.random() < tc['reversed_share']
            if rev:
                v = np.ascontiguousarray(v[::-1])
            groups.setdefault((s.um, v.shape), []).append((v, ink, sup, rev))
        out = []
        for (um, _), g in groups.items():
            x = to_contract(np.stack([a[0] for a in g]), um, dev)
            i, s_ = labels_to_contract(np.stack([a[1] for a in g]), np.stack([a[2] for a in g]), dev)
            rev = torch.tensor([a[3] for a in g], device=dev)
            # intensity jitter (contrast / brightness) and occasional blur, as Hecate's 9.6 um recipe used
            if tc['jitter']:
                gain = torch.empty(len(g), 1, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
                bias = torch.empty(len(g), 1, 1, 1, 1, device=dev).uniform_(-0.04, 0.04)
                x = (x * gain + bias).clamp(0, 1)
            out.append((x, i, s_, rev))
        return out


# ---------------------------------------------------------------------------------------------------- model
def load_models(dev):
    import hecate3d_probe as HP
    HM = HP.hecate_module()
    teacher = HM.load_model(str(HP.CKPT), dev)
    student = HM.load_model(str(HP.CKPT), dev)
    student.requires_grad_(True)
    student.train()
    freeze_bn(student)
    return student, teacher, HM


def freeze_bn(m):
    import torch
    for mod in m.modules():
        if isinstance(mod, (torch.nn.BatchNorm3d, torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)


def losses(student, teacher, x, ink, sup, rev, tc):
    """2-D BCE + Dice on supervised px, 3-D BCE toward the teacher's peak-normalised profile (ink) / 0 (not ink),
    anchor BCE toward the teacher's 2-D probability on unsupervised px; reversed patches: all-zero targets."""
    import torch
    import torch.nn.functional as F
    import hecate3d_probe as HP
    valid = (x > 0).any(2, keepdim=True).expand(-1, 1, 16, -1, -1)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        t2, t3 = HP.both_logits(teacher, x, valid)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        s2, s3 = HP.both_logits(student, x, valid)
    s2, s3, t2, t3 = s2.float()[:, 0], s3.float()[:, 0], t2.float()[:, 0], t3.float()[:, 0]
    col = (x[:, 0] > 0).any(1).float()                                   # px with any render data
    r = rev.float().view(-1, 1, 1)
    y2 = ink * (1 - r)                                                   # reversed: no ink anywhere
    m2 = torch.where(r > 0, col, sup * col)                               # reversed: every px with data is supervised
    bce = (F.binary_cross_entropy_with_logits(s2, y2, reduction='none') * m2).sum() / m2.sum().clamp(min=1)
    p2 = torch.sigmoid(s2)
    dice = 1 - (2 * (p2 * y2 * m2).sum() + 1) / ((p2 * m2).sum() + (y2 * m2).sum() + 1)
    tp = torch.sigmoid(t3)
    prof = tp / tp.amax(1, keepdim=True).clamp(min=1e-3)                 # peak-normalised teacher depth profile
    y3 = prof * y2[:, None]                                              # ink px: the teacher's depth profile
    m3 = m2[:, None].expand_as(s3)
    l3 = (F.binary_cross_entropy_with_logits(s3, y3, reduction='none') * m3).sum() / m3.sum().clamp(min=1)
    ma = (1 - sup) * col * (1 - r)                                       # unsupervised, not reversed
    la = (F.binary_cross_entropy_with_logits(s2, torch.sigmoid(t2), reduction='none') * ma).sum() / ma.sum().clamp(min=1)
    total = bce + dice + tc['w3d'] * l3 + tc['w_anchor'] * la
    return total, dict(bce=float(bce), dice=float(dice), l3=float(l3), anchor=float(la))


def train(tag):
    import torch
    c = cfg()
    tc = c['train']
    C.pin_gpu(c)
    dev = C.device(c)
    out = EXP / 'train' / tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(tc['seed']))
    torch.manual_seed(int(tc['seed']))
    segs = load_segments(c)
    C.log(f'{len(segs)} segments in RAM: ' + ', '.join(f'{o} {sum(1 for s in segs if s.obj == o)}'
                                                        for o in sorted({s.obj for s in segs})))
    student, teacher, HM = load_models(dev)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tc['lr']), weight_decay=float(tc['wd']))
    steps, warm = int(tc['steps']), int(tc['warmup'])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    start = 0
    ck = out / 'checkpoint.pth'
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        student.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        start, rng = st['step'], st['rng']
        C.log(f'resumed at {start}')
    sampler = Sampler(segs, c, rng)
    logf = open(out / 'log.jsonl', 'a')
    t0 = time.time()
    for step in range(start, steps):
        opt.zero_grad(set_to_none=True)
        parts = sampler.batch(int(tc['batch']), dev)
        n = sum(len(p[0]) for p in parts)
        agg = {}
        for x, ink, sup, rev in parts:
            loss, d = losses(student, teacher, x, ink, sup, rev, tc)
            (loss * len(x) / n).backward()
            for k, v in d.items():
                agg[k] = agg.get(k, 0.0) + v * len(x) / n
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps - 1:
            rec = dict(step=step, lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1), **{k: round(v, 5) for k, v in agg.items()})
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            if step % 250 == 0:
                C.log(f'{tag} step {step}/{steps}: ' + ' '.join(f'{k} {v:.4f}' for k, v in agg.items()) +
                      f' ({time.time() - t0:.0f} s)')
        if (step + 1) % int(tc['ckpt_every']) == 0 or step == steps - 1:
            torch.save(dict(model=student.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step + 1, rng=sampler.rng), ck)
            torch.save(dict(model=student.state_dict(), step=step + 1, tag=tag, config=c), out / f'model_{step + 1:06d}.pth')
    torch.save(dict(model=student.state_dict(), step=steps, tag=tag, config=c), out / 'model.pth')
    C.receipt(out / 'run.json', __file__, stage='train', tag=tag, steps=steps, seconds=round(time.time() - t0, 1),
              segments=[s.name for s in segs])
    C.log(f'{tag}: done ({time.time() - t0:.0f} s)')


# -------------------------------------------------------------------------------------------------- selftest
def selftest():
    import torch
    ok = 0
    dev = torch.device('cpu')
    # to_contract == the inference resampler (hecate_eval / inkch_eval.resample_96_cv2) on a crop, up to the
    # area-pooling discretisation (adaptive pooling vs cv2 INTER_AREA): mean |diff| < 2 grey levels
    import inkch_eval as EV
    from scipy import ndimage
    rng = np.random.default_rng(0)
    for um in (9.362, 8.64, 7.91):
        side = int(round(64 * 9.6 / um))
        # smooth content (sigma 3 px, like papyrus at this scale): x/y area kernels may differ by a sub-pixel offset
        v = ndimage.gaussian_filter(rng.random((28, side, side)), (0, 3, 3))
        v = np.clip((v - v.min()) / (v.max() - v.min()) * 255, 0, 255).astype(np.uint8)
        a = (to_contract(v[None], um, dev)[0, 0].numpy() * 255)
        ref = EV.resample_96_cv2(v, um)
        oz = ref.shape[0]
        b = ref[oz // 2 - 8:oz // 2 + 8, :64, :64].astype(np.float32)
        assert a.shape == (16, 64, 64) and np.abs(a - b)[:, 2:-2, 2:-2].mean() < 3.0, (um, np.abs(a - b).mean())
        # depth: a volume varying only in z resamples EXACTLY like the inference path (same planes, same weights)
        vz = np.broadcast_to((np.arange(28) * 9)[:, None, None], (28, side, side)).astype(np.uint8)
        az = to_contract(vz[None].copy(), um, dev)[0, 0, :, 32, 32].numpy() * 255
        bz = EV.resample_96_cv2(vz, um)[:, 32, 32][oz // 2 - 8:oz // 2 + 8]
        assert np.abs(az - bz).max() <= 1.0, (um, az, bz)    # float32 vs float64 rounding at exact .5 only
    ok += 1
    # crops pad at borders; labels follow the render
    class S:
        pass
    s = S()
    s.vol = np.ones((4, 10, 12), np.uint8)
    s.ink = np.zeros((10, 12), bool)
    s.ink[2, 3] = True
    s.sup = np.ones((10, 12), bool)
    v, ink, sup = native_crop(s, 2, 3, 6)
    assert v.shape == (4, 6, 6) and ink[3, 3] and v[:, 0, 0].sum() == 0 and sup[3:, 3:].all()
    ok += 1
    # the loss runs on the real Hecate (CPU, tiny batch) and the reversed patch has an all-zero 2-D target
    student, teacher, HM = load_models(dev)
    x = torch.rand(2, 1, 16, 64, 64)
    ink = torch.zeros(2, 64, 64)
    ink[0, 20:30, 20:40] = 1
    sup = torch.ones(2, 64, 64)
    rev = torch.tensor([False, True])
    loss, d = losses(student, teacher, x, ink, sup, rev, dict(w3d=0.3, w_anchor=0.25))
    loss.backward()
    assert np.isfinite(float(loss)) and any(p.grad is not None for p in student.parameters())
    bn_grads = [p.grad for m in student.modules() if isinstance(m, torch.nn.BatchNorm3d) for p in m.parameters()]
    assert all(g is None for g in bn_grads)
    ok += 1
    # goal-2 'extra' segments: data_dir redirects the folder; labels come from teacher_labels.npz (inkch_extra)
    import shutil
    import zarr
    assert item_dir(dict(object='0139', segment='abc' * 30)) == DATA / '0139' / ('abc' * 30)[:60]
    assert item_dir(dict(object='0139', segment='s', data_dir='0139h/s')) == DATA / '0139h' / 's'
    tmp = DATA / 'selftest_extra_seg'
    shutil.rmtree(tmp, ignore_errors=True)
    zarr.open(str(tmp / 'sv.zarr' / '0'), mode='w', shape=(28, 40, 50), chunks=(28, 40, 50), dtype='u1')[:] = 7
    rng = np.random.default_rng(3)
    sup = rng.random((40, 50)) < 0.7
    ink = sup & (rng.random((40, 50)) < 0.2)
    np.savez_compressed(tmp / 'teacher_labels.npz', ink=np.packbits(ink), sup=np.packbits(sup), shape=np.array(sup.shape))
    sg = Segment(dict(kind='extra', object='0139', segment='selftest', data_dir='selftest_extra_seg'))
    assert sg.vol.shape == (28, 40, 50) and np.array_equal(sg.ink, ink) and np.array_equal(sg.sup, sup)
    # round 6: label_threshold loads teacher_labels_t<T>.npz for train / extra items
    np.savez_compressed(tmp / 'teacher_labels_t192.npz', ink=np.packbits(ink & False), sup=np.packbits(sup),
                        shape=np.array(sup.shape))
    s2 = Segment(dict(kind='extra', object='0139', segment='selftest', data_dir='selftest_extra_seg'), 192)
    assert not s2.ink.any() and np.array_equal(s2.sup, sup)
    assert sg.n_sup == int(sup.sum()) and len(sg.ink_idx) == int((ink & sup).sum())
    shutil.rmtree(tmp, ignore_errors=True)
    ok += 1
    print(f'inkch_train selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    if a[0] == 'train':
        train(a[1])
    else:
        selftest()


if __name__ == '__main__':
    main()
