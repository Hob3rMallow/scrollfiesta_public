"""inkcx (2026-10-07): in-plane rotation + mirror augmentation (the full O(2) group) on the GPU, and the D4
test-time-augmentation ops. User 2026-10-07: "we want to make sure that we are relatively rotation-invariant. we
need to augment under rotation a LOT."

How it works: the sampler cuts a 192-px SOURCE window (>= 128 * sqrt(2) = 181.02, so a 128 square turned by any
angle fits inside) of the raw uint8 layers and the int8 labels; `augment` builds one affine grid per sample
(F.affine_grid scaled by 128/192 = the centre crop, times a rotation by theta and an optional left-right mirror)
and resamples the layers bilinearly (then rounds them back to integers like real renders) and the labels by
nearest neighbour (values stay in {-1, 0, 1}). With probability exact_share the angle is a multiple of 90 deg, where
the grid lands on pixel centres and the result is EXACT (no interpolation smoothing in half the draws, keeping
train and test statistics close). The model still only ever sees 128 x 128 px (the First Letters context rule);
depth (the layer order) is never touched. The augmentation runs BEFORE fl10_ink_finetune.robust_norm, so 0 keeps
meaning "no data" (the papyrus mask is X.amax(1) > 0 on the rotated patch).

D4 TTA: the eight (rot90 k, mirror) ops with exact inverses, for readerv2_annotate.patch_prob (model.tta == 'd4')
and the generic predictor.

Config keys (train.aug): rotation 'o2' (continuous + mirrors) | 'd4' (exact only) | 'none'; exact_share .5;
mirror_p .5; source_px 192; out_px 128.

    python/.venv/Scripts/python.exe scripts/ink/inkcx_aug.py selftest
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as Fn

P = 128
SRC = 192
D4 = [(k, m) for m in (0, 1) for k in range(4)]
DEFAULT = dict(rotation='o2', exact_share=0.5, mirror_p=0.5, source_px=SRC, out_px=P)


# ------------------------------------------------------------------------------------------------------ D4
def d4_apply(x, k, m):
    """rot90 k times (torch convention, the first of the last two dims toward the second), then a left-right
    mirror when m. Works on (..., H, W) tensors of any leading shape."""
    x = torch.rot90(x, k, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if m else x


def d4_invert(x, k, m):
    if m:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, -k, dims=(-2, -1))


def d4_apply_np(a, k, m):
    a = np.rot90(a, k, axes=(-2, -1))
    return a[..., ::-1] if m else a


def d4_invert_np(a, k, m):
    if m:
        a = a[..., ::-1]
    return np.rot90(a, -k, axes=(-2, -1))


FLIP4 = ((), (-1,), (-2,), (-2, -1))     # the reader-v2 family's test-time flips (readerv2_annotate.TTA)


def tta_ops(model, flips=FLIP4):
    """(forward, inverse) op pairs on the last two dims: the eight D4 ops when model.tta == 'd4' (inkcx) and the
    caller passes the default flip set; an explicitly different flip set (an orientation A/B such as {id, rot180},
    or no TTA at all) is honoured for every model."""
    explicit = tuple(tuple(f) for f in flips) != tuple(tuple(f) for f in FLIP4)
    if getattr(model, 'tta', 'flip4') == 'd4' and not explicit:
        return [((lambda x, k=k, m=m: d4_apply(x, k, m)), (lambda x, k=k, m=m: d4_invert(x, k, m))) for k, m in D4]
    return [((lambda x, f=f: torch.flip(x, f) if f else x), (lambda x, f=f: torch.flip(x, f) if f else x))
            for f in flips]


# ------------------------------------------------------------------------------------------------- sampling
def sample_params(rng, B, cfg=None):
    """(angle_deg (B,) float64, mirror (B,) bool, exact (B,) bool) from the numpy stream. rotation 'none' = every
    sample as cut (angle 0, no mirror); 'd4' = exact multiples of 90 deg plus mirrors; 'o2' = continuous angles
    with exact_share of the draws on the 90-degree lattice, mirrors with mirror_p."""
    c = dict(DEFAULT, **(cfg or {}))
    mode = c['rotation']
    if mode == 'none':
        return np.zeros(B), np.zeros(B, bool), np.ones(B, bool)
    if mode not in ('o2', 'd4'):
        raise ValueError(f'unknown rotation mode {mode!r}')
    share = 1.0 if mode == 'd4' else float(c['exact_share'])
    exact = rng.random(B) < share
    angle = rng.random(B) * 360.0
    angle[exact] = rng.integers(0, 4, int(exact.sum())) * 90.0
    mirror = rng.random(B) < float(c['mirror_p'])
    return angle, mirror, exact


def thetas(angle_deg, mirror, src, out, device):
    """(B, 2, 3) affine matrices for F.affine_grid: output coords (normalised over `out`) -> source coords
    (normalised over `src`): [xi, yi] = (out / src) * R(theta) * M * [xo, yo], R = [[c, -s], [s, c]], M = diag(-1, 1)
    when mirrored. A multiple of 90 deg maps pixel centres onto pixel centres (the centre crop offset is the
    integer (src - out) / 2), so bilinear sampling is exact there."""
    t = torch.as_tensor(np.deg2rad(np.asarray(angle_deg, np.float64)), dtype=torch.float32, device=device)
    c, s = torch.cos(t), torch.sin(t)
    mx = torch.where(torch.as_tensor(np.asarray(mirror, bool), device=device), -1.0, 1.0).to(torch.float32)
    sc = float(out) / float(src)
    th = torch.zeros(len(t), 2, 3, device=device, dtype=torch.float32)
    th[:, 0, 0] = sc * c * mx
    th[:, 0, 1] = -sc * s
    th[:, 1, 0] = sc * s * mx
    th[:, 1, 1] = sc * c
    return th


def augment(X, Y, angle_deg, mirror, out=P):
    """X (B, D, S, S) float with raw grey values, Y (B, S, S) integer labels (-1 / 0 / 1) -> X' (B, D, out, out)
    float rounded to integers in [0, 255], Y' (B, out, out) int64 (nearest). Zero outside the source for X (never
    reached: the turned square fits), border labels for Y."""
    if X.ndim != 4 or X.shape[-1] != X.shape[-2] or Y.shape != (X.shape[0],) + tuple(X.shape[-2:]):
        raise ValueError(f'augment expects X (B, D, S, S) and Y (B, S, S), got {tuple(X.shape)} / {tuple(Y.shape)}')
    B, D, S, _ = X.shape
    th = thetas(angle_deg, mirror, S, out, X.device)
    grid = Fn.affine_grid(th, (B, D, out, out), align_corners=False)
    Xo = Fn.grid_sample(X, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    Xo = Xo.round_().clamp_(0, 255)
    Yo = Fn.grid_sample(Y.to(X.dtype)[:, None], grid, mode='nearest', padding_mode='border',
                        align_corners=False)[:, 0]
    return Xo, Yo.round().long()


def augment_np(X, Y, rng, cfg, device):
    """numpy uint8 (B, D, S, S) + int8 (B, S, S) -> augmented tensors on `device` + the drawn params."""
    c = dict(DEFAULT, **(cfg or {}))
    angle, mirror, exact = sample_params(rng, X.shape[0], c)
    Xt = torch.from_numpy(np.ascontiguousarray(X)).to(device).float()
    Yt = torch.from_numpy(np.ascontiguousarray(Y)).to(device).long()
    Xo, Yo = augment(Xt, Yt, angle, mirror, int(c['out_px']))
    return Xo, Yo, dict(angle=angle, mirror=mirror, exact=exact)


def centre_crop(a, out=P):
    S = a.shape[-1]
    o = (S - out) // 2
    return a[..., o:o + out, o:o + out]


# ------------------------------------------------------------------------------------------------ selftest
def _chiral(rng, B, D, S):
    """Random integer layers plus an asymmetric mark (a bar with a foot) and labels: ink on the mark, 0 around,
    -1 in the outer 20 px of the source (outside the segment)."""
    X = (rng.random((B, D, S, S)) * 255).astype(np.uint8)
    X[:, :, 70:80, 60:120] = 250
    X[:, :, 70:110, 60:66] = 250
    Y = np.zeros((B, S, S), np.int8)
    Y[:, 70:80, 60:120] = 1
    Y[:, 70:110, 60:66] = 1
    Y[:, :20, :] = -1
    Y[:, -20:, :] = -1
    Y[:, :, :20] = -1
    Y[:, :, -20:] = -1
    return X, Y


def selftest():
    ok = 0
    rng = np.random.default_rng(0)
    dev = torch.device('cpu')
    # 1: the D4 ops: apply then invert is the identity; the eight results are distinct on an asymmetric tensor;
    # the numpy and torch versions agree
    t = torch.from_numpy((rng.random((2, 3, 16, 16)) * 255).astype(np.uint8).astype(np.float32))
    seen = []
    for k, m in D4:
        a = d4_apply(t, k, m)
        assert torch.equal(d4_invert(a, k, m), t), (k, m)
        assert np.array_equal(a.numpy(), np.ascontiguousarray(d4_apply_np(t.numpy(), k, m))), (k, m)
        assert np.array_equal(d4_invert_np(d4_apply_np(t.numpy(), k, m), k, m), t.numpy()), (k, m)
        assert all(not torch.equal(a, s) for s in seen), (k, m)
        seen.append(a)
    ok += 1
    # 2: the exact path (multiples of 90 deg, mirror) equals d4_apply of the centre crop, bit for bit, layers and
    # labels alike (nearest labels keep -1 / 0 / 1)
    X, Y = _chiral(rng, 2, 3, SRC)
    Xt, Yt = torch.from_numpy(X).float(), torch.from_numpy(Y).long()
    for k, m in D4:
        Xo, Yo = augment(Xt, Yt, np.full(2, 90.0 * k), np.full(2, bool(m)))
        assert torch.equal(Xo, d4_apply(centre_crop(Xt), k, m)), (k, m, float((Xo - d4_apply(centre_crop(Xt), k, m)).abs().max()))
        assert torch.equal(Yo, d4_apply(centre_crop(Yt), k, m)), (k, m)
        assert set(np.unique(Yo.numpy()).tolist()) <= {-1, 0, 1}
    ok += 1
    # 3: a continuous rotation followed by its inverse returns the centre within interpolation error on a smooth
    # field (two bilinear passes); mirrors too
    from scipy.ndimage import gaussian_filter
    smooth = gaussian_filter(rng.random((1, 2, SRC, SRC)) * 255, (0, 0, 3, 3))
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 255
    St = torch.from_numpy(smooth).float()
    Y0 = torch.zeros(1, SRC, SRC, dtype=torch.long)
    for ang, mir in ((37.0, False), (123.4, True)):
        X1, _ = augment(St, Y0, np.array([ang]), np.array([mir]))
        pad = torch.zeros(1, 2, SRC, SRC)
        pad[..., 32:160, 32:160] = X1
        # the inverse of (mirror then rotate by ang) is (rotate by -ang then mirror): mirror first in sampling order
        X2, _ = augment(pad, Y0, np.array([-ang if not mir else ang]), np.array([mir]))
        ref, got = centre_crop(St, 64), centre_crop(X2, 64)
        err = float((ref - got).abs().mean())
        assert err < 2.0, (ang, mir, err)
        c = np.corrcoef(ref.numpy().ravel(), got.numpy().ravel())[0, 1]
        assert c > 0.99, (ang, mir, c)
    ok += 1
    # 4: labels: a centred ink disc keeps its area under any angle (nearest, +-2 %); the -1 band outside the
    # segment reaches the output corners at 45 deg and never at 0 deg
    Yd = np.zeros((1, SRC, SRC), np.int8)
    yy, xx = np.mgrid[:SRC, :SRC]
    Yd[0][(yy - 96) ** 2 + (xx - 96) ** 2 <= 50 ** 2] = 1
    Xd = torch.from_numpy((rng.random((1, 1, SRC, SRC)) * 255).astype(np.uint8)).float()
    frac0 = float((centre_crop(torch.from_numpy(Yd).long()) == 1).float().mean())
    for ang in rng.random(6) * 360:
        _, Yo = augment(Xd, torch.from_numpy(Yd).long(), np.array([ang]), np.array([False]))
        f = float((Yo == 1).float().mean())
        assert abs(f - frac0) / frac0 < 0.02, (ang, f, frac0)
    _, Yo0 = augment(Xt, Yt, np.array([0.0, 0.0]), np.array([False, False]))
    _, Yo45 = augment(Xt, Yt, np.array([45.0, 45.0]), np.array([False, False]))
    assert not (Yo0 == -1).any() and (Yo45 == -1).any()
    assert bool((Yo45[:, 0, 0] == -1).all()) and bool((Yo45[:, 64, 64] != -1).all())
    ok += 1
    # 5: the parameter draws: uniform angles, the exact share and the mirror share, seeded determinism, the
    # 'none' and 'd4' modes
    a1, m1, e1 = sample_params(np.random.default_rng(3), 4000, dict(rotation='o2', exact_share=0.5, mirror_p=0.5))
    a2, m2, e2 = sample_params(np.random.default_rng(3), 4000, dict(rotation='o2', exact_share=0.5, mirror_p=0.5))
    assert np.array_equal(a1, a2) and np.array_equal(m1, m2) and np.array_equal(e1, e2)
    assert abs(e1.mean() - 0.5) < 0.05 and abs(m1.mean() - 0.5) < 0.05
    assert np.all(np.isin(a1[e1], [0.0, 90.0, 180.0, 270.0]))
    h, _ = np.histogram(a1[~e1], bins=8, range=(0, 360))
    assert h.max() / h.min() < 1.5, h
    a3, m3, e3 = sample_params(np.random.default_rng(1), 500, dict(rotation='d4'))
    assert e3.all() and np.all(np.isin(a3, [0.0, 90.0, 180.0, 270.0])) and 0.3 < m3.mean() < 0.7
    a4, m4, e4 = sample_params(np.random.default_rng(1), 50, dict(rotation='none'))
    assert not a4.any() and not m4.any() and e4.all()
    ok += 1
    # 6: a mixed batch is handled per sample: each row equals the single-sample call with its own params
    Xb, Yb = _chiral(rng, 4, 2, SRC)
    ang = np.array([0.0, 90.0, 33.3, 270.0])
    mir = np.array([False, True, True, False])
    Xo, Yo = augment(torch.from_numpy(Xb).float(), torch.from_numpy(Yb).long(), ang, mir)
    for i in range(4):
        xi, yi = augment(torch.from_numpy(Xb[i:i + 1]).float(), torch.from_numpy(Yb[i:i + 1]).long(), ang[i:i + 1],
                         mir[i:i + 1])
        assert torch.equal(xi[0], Xo[i]) and torch.equal(yi[0], Yo[i]), i
    Xn, Yn, prm = augment_np(Xb, Yb, np.random.default_rng(5), dict(rotation='o2'), dev)
    assert Xn.shape == (4, 2, P, P) and Yn.shape == (4, P, P) and Xn.dtype == torch.float32 and Yn.dtype == torch.int64
    assert float(Xn.min()) >= 0 and float(Xn.max()) <= 255 and torch.equal(Xn, Xn.round())
    assert set(prm) == {'angle', 'mirror', 'exact'}
    ok += 1
    # 7: tta_ops: eight D4 pairs for a model declaring tta 'd4', the four flips otherwise; every pair inverts
    class M:
        tta = 'd4'

    class K:
        pass
    t5 = torch.randn(2, 1, 5, 16, 16)
    for model, n in ((M(), 8), (K(), 4)):
        ops = tta_ops(model)
        assert len(ops) == n
        outs = []
        for fwd, inv in ops:
            assert torch.equal(inv(fwd(t5)), t5)
            outs.append(fwd(t5))
        assert all(not torch.equal(outs[i], outs[j]) for i in range(n) for j in range(i + 1, n))
    assert len(tta_ops(M(), ((), (-2, -1)))) == 2 and len(tta_ops(M(), ((),))) == 1   # an explicit set wins
    assert len(tta_ops(M(), list(FLIP4))) == 8                                        # the default (as a list) = D4
    ok += 1
    print(f'inkcx_aug selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    if not a or a[0] == 'selftest':
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
