"""inkcx (2026-10-07): a from-scratch ConvNeXt-block ink detector on the reader-v2 input contract.

Why: the reader-v2 family (3-D stem + 2-D nnU-Net ResEnc-M, ResNet blocks, 34.5 M params) is at its ceiling (maps
smooth below ~60 px wavelength against 15-40 px strokes; more training on its recipe hurts PHerc0211; SSL on top of
it neutral, 10-07). The user asked for a modern ConvNeXt block architecture trained FROM SCRATCH (no ImageNet
weights), rotation-invariant by augmentation, with MedNeXt in view, retrained on the public scrollprize annotations.

Design (one module, two variants):
  stem      'local3d' = reader-v2's LocalDepthFusionStem re-implemented (koine hybrid_3d2d.py: 2 x [Conv3d k3 no
            bias, InstanceNorm3d affine, LeakyReLU .01], 16 channels; a zero-initialised 1x1x1 attention logit;
            softmax over depth in fp32; attention-pooled CONCAT max over depth -> 32 channels at full resolution).
            The per-patch robust norm plus this stem are what gave reader-v2 its false-alarm floor, so they stay.
            'channels' = the 17 layers as 2-D channels through a 1x1 conv (ablation only).
  body      the MedNeXt U-Net topology in 2-D (1x1 stem conv -> 4 encoder stages with downsamplings -> bottleneck
            -> 4 upsamplings with decoder stages, add-skips) built from ConvNeXt blocks: depthwise k x k -> norm ->
            1x1 expand (exp_r) -> GELU -> GRN (ConvNeXt V2 / MedNeXt-v2; fp32; zero-initialised = a plain
            ConvNeXt block at the start) -> 1x1 compress, residual. Stage 0 runs at FULL resolution (no patchify
            stem: the output must be native). Widths C, 2C, 4C, 8C, 16C (C = 32). The 8x8 bottleneck of a 128
            patch sees the whole patch, as reader-v2's does; the 128-px patch stays the context bound (First
            Letters rule: nothing letter-scale).
    inkcx_cnx   norm 'layer' (LayerNorm over channels), resample 'conv' (LayerNorm + 2x2 stride-2 conv down, 2x2
                stride-2 transposed conv + LayerNorm up), no deep supervision.                       [round 1]
    inkcx_mdx   norm 'group' (GroupNorm, one group per channel), resample 'mednext' (strided depthwise block with a
                strided 1x1 residual = the MedNeXt Down / Up blocks), deep supervision at strides 2/4/8/16
                (= MedNeXt-v2 in 2-D). UpKern (growing kernels from a small-kernel run) is not implemented: a
                prototype trains one kernel size.                                                    [round 2]
  head      1x1 conv -> one logit per pixel at native resolution; bias = logit(head_prior) so the untrained map
            sits inside the label-smoothed band (targets .25 / .75 = the ink9um display scale).
  sizes     'n' = MedNeXt-B counts (2 blocks per stage, exp_r [2,3,4,4,4,4,4,3,2]) ~10 M params; 'm' = MedNeXt-M
            counts ([3,4,4,4,4,4,4,4,3]) ~18 M; 't' = a toy for selftests. The 1x1 convs dominate the count, so
            the 2-D networks match the published 3-D preset sizes.
  norms     per sample only (LayerNorm / GroupNorm / InstanceNorm): samples in a batch never influence each other
            (inference tiles are batched arbitrarily; inkssl_train's selftest relies on it). No BatchNorm.

Contract (the one every ink tool uses): model(x) with x (B, 1, 17, H, W) float, robust-normalised per sample
(fl10_ink_finetune.robust_norm), H and W multiples of 16 -> (B, 1, H, W) logits [+ the deep-supervision logits at
strides 2/4/8/16 in training mode when enabled]. The wrapper exposes .model (five scripts save
model.model.state_dict()), .cfg and .tta = 'd4' (readerv2_annotate.patch_prob reads it). Checkpoint payload
{model, config, step, ...} with config['model_type'] starting with 'inkcx' -> fl10_ink_finetune.load_model
dispatches here (build + strict load). Nothing here imports the vendored koine tree.

    python/.venv/Scripts/python.exe scripts/ink/inkcx_models.py selftest | params [n|m] [cnx|mdx]
"""
from __future__ import annotations

import copy
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

Z = 17
P = 128
DEFAULTS = dict(model_type='inkcx_cnx', size='m', in_depth=Z, patch=P, stem='local3d', stem_ch=16, width=32,
                kernel=7, grn=True, head_prior=0.3, depth_head=False)
SIZES = {'n': dict(blocks=[2, 2, 2, 2, 2, 2, 2, 2, 2], exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2]),
         'm': dict(blocks=[3, 4, 4, 4, 4, 4, 4, 4, 3], exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2]),
         't': dict(blocks=[1, 1, 1, 1, 1, 1, 1, 1, 1], exp_r=[2, 2, 2, 2, 2, 2, 2, 2, 2])}
VARIANTS = {'inkcx_cnx': dict(norm='layer', resample='conv', deep_supervision=False),
            'inkcx_mdx': dict(norm='group', resample='mednext', deep_supervision=True)}
DS_WEIGHTS = (1.0, 0.5, 0.25, 0.125, 0.0625)       # full, stride 2, 4, 8, 16 (nnU-Net / MedNeXt deep supervision)


def model_config(model_type='inkcx_cnx', size='m', **over):
    """The full config dict stored in a checkpoint: DEFAULTS, the variant's switches, the size's tables, then the
    overrides (a stored config passes its own blocks / exp_r through unchanged)."""
    if model_type not in VARIANTS:
        raise ValueError(f'unknown model_type {model_type!r}; expected one of {sorted(VARIANTS)}')
    if size not in SIZES:
        raise ValueError(f'unknown size {size!r}; expected one of {sorted(SIZES)}')
    c = dict(DEFAULTS)
    c.update(VARIANTS[model_type])
    c.update(copy.deepcopy(SIZES[size]))
    c.update(model_type=model_type, size=size)
    c.update({k: copy.deepcopy(v) for k, v in over.items()})
    return c


# ------------------------------------------------------------------------------------------------- layers
class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dim of a (B, C, H, W) tensor (ConvNeXt's channels-first norm), fp32 inside."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        y = Fn.layer_norm(x.permute(0, 2, 3, 1).float(), (x.shape[1],), self.weight.float(), self.bias.float(),
                          self.eps)
        return y.permute(0, 3, 1, 2).to(x.dtype)


def make_norm(kind, c):
    if kind == 'layer':
        return LayerNorm2d(c)
    if kind == 'group':
        return nn.GroupNorm(c, c, eps=1e-5, affine=True)
    if kind == 'instance':
        return nn.InstanceNorm2d(c, affine=True)
    raise ValueError(f'unknown norm {kind!r}')


class GRN2d(nn.Module):
    """Global Response Normalization (ConvNeXt V2 eq. 1-3; MedNeXt-v2's 3-D GRN in 2-D): X + gamma * X * N(G(X))
    + beta, with G = the spatial L2 norm per channel and N = division by the mean norm over channels. Computed in
    fp32 (the squared sums over a 128^2 map overflow fp16). gamma and beta start at 0 = a no-op.

    The norm is sqrt(sum x^2 + eps), NOT sqrt(sum x^2): the gradient of a bare sqrt at 0 is infinite, and a channel
    whose GELU output is exactly 0 over the whole map (fp32 GELU saturates to 0 below about -6) is reachable, so
    the bare form turns one such batch into NaN gradients and NaN weights -- the cnx1 divergence at step 8625 on
    2026-10-07 (reproduced in the selftest). With eps inside the root the gradient at 0 is 0."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        g = (xf.pow(2).sum(dim=(2, 3), keepdim=True) + self.eps).sqrt()
        n = g / (g.mean(dim=1, keepdim=True) + self.eps)
        return (xf + self.gamma * (xf * n) + self.beta).to(x.dtype)


class Block(nn.Module):
    """ConvNeXt / MedNeXt block: depthwise k x k -> norm -> 1x1 expand -> GELU -> [GRN] -> 1x1 compress, plus the
    residual. mode 'same' (residual = identity when the width is unchanged) | 'down' (strided depthwise conv and a
    strided 1x1 residual: the MedNeXt down block) | 'up' (transposed depthwise conv and a transposed 1x1 residual:
    the MedNeXt up block; output_padding doubles the size exactly)."""

    def __init__(self, cin, cout, exp_r, k, norm, grn, mode='same'):
        super().__init__()
        self.mode = mode
        if mode == 'same':
            self.dw = nn.Conv2d(cin, cin, k, padding=k // 2, groups=cin)
            self.res = nn.Identity() if cin == cout else None
        elif mode == 'down':
            self.dw = nn.Conv2d(cin, cin, k, stride=2, padding=k // 2, groups=cin)
            self.res = nn.Conv2d(cin, cout, 1, stride=2)
        elif mode == 'up':
            self.dw = nn.ConvTranspose2d(cin, cin, k, stride=2, padding=k // 2, output_padding=1, groups=cin)
            self.res = nn.ConvTranspose2d(cin, cout, 1, stride=2, output_padding=1)
        else:
            raise ValueError(mode)
        self.norm = make_norm(norm, cin)
        self.expand = nn.Conv2d(cin, exp_r * cin, 1)
        self.act = nn.GELU()
        self.grn = GRN2d(exp_r * cin) if grn else nn.Identity()
        self.compress = nn.Conv2d(exp_r * cin, cout, 1)

    def forward(self, x):
        y = self.compress(self.grn(self.act(self.expand(self.norm(self.dw(x))))))
        if self.res is None:
            return y
        return y + self.res(x)


class Down(nn.Module):
    """ConvNeXt downsampling layer: norm + 2x2 stride-2 conv."""

    def __init__(self, cin, cout, norm):
        super().__init__()
        self.norm = make_norm(norm, cin)
        self.conv = nn.Conv2d(cin, cout, 2, stride=2)

    def forward(self, x):
        return self.conv(self.norm(x))


class Up(nn.Module):
    """2x2 stride-2 transposed conv + norm (the mirror of Down)."""

    def __init__(self, cin, cout, norm):
        super().__init__()
        self.conv = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.norm = make_norm(norm, cout)

    def forward(self, x):
        return self.norm(self.conv(x))


class LocalDepthStem(nn.Module):
    """reader-v2's depth stem re-implemented: (B, 1, D, H, W) -> (B, 2 ch, H, W). Two Conv3d k3 (no bias) +
    InstanceNorm3d + LeakyReLU .01; a zero-initialised 1x1x1 attention logit; softmax over depth in fp32 (starts as
    the depth mean); the attention-pooled features concatenated with the max over depth."""

    def __init__(self, ch=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, ch, 3, padding=1, bias=False), nn.InstanceNorm3d(ch, affine=True),
            nn.LeakyReLU(1e-2, inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False), nn.InstanceNorm3d(ch, affine=True),
            nn.LeakyReLU(1e-2, inplace=True))
        self.attention = nn.Conv3d(ch, 1, 1)
        self.out_ch = 2 * ch

    def forward(self, x):
        return self.collapse(self.features(x))

    def collapse(self, f):
        """(B, ch, D, H, W) 3-D features -> (B, 2 ch, H, W): attention-pooled || max over depth."""
        w = torch.softmax(self.attention(f).float(), dim=2)
        att = (f * w.to(f.dtype)).sum(dim=2)
        return torch.cat([att, f.amax(dim=2)], dim=1)


class DepthHead(nn.Module):
    """A Hecate-style late depth-attention head as a RESIDUAL on the 2-D logit (2026-10-12; user: "consider adding 3D
    attention heads to convxnext and readerv2 model"). Hecate keeps depth through its decoder and collapses per-depth
    ink logits with a learned attention (hecate.py: Hecate.forward); the reader-v2 / inkcx families collapse depth
    in the stem. This head brings depth back at the END: the stem's 3-D features (B, cs, D, H, W) are joined with the
    full-resolution decoder features (B, c, H, W) projected to cp channels and broadcast over depth, one Conv3d k3
    + InstanceNorm3d + LeakyReLU, then two 1x1x1 convs: a per-depth ink logit l(d) and an attention score a(d)
    (plus a learned linear depth prior, Hecate's depth_coordinate_scale). Output sum_d softmax_d(a) * l(d), ADDED
    to the 2-D head's logit. Both 1x1x1 convs start at zero (uniform attention, zero logits), so a fresh head -- or
    one bolted onto a trained model -- leaves the network's output unchanged at step 0. Norms are per sample."""

    def __init__(self, cs, c, cp=16, ch=16):
        super().__init__()
        self.proj = nn.Conv2d(c, cp, 1)
        self.conv = nn.Conv3d(cs + cp, ch, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm3d(ch, affine=True)
        self.act = nn.LeakyReLU(1e-2)
        self.logit = nn.Conv3d(ch, 1, 1)
        self.attn = nn.Conv3d(ch, 1, 1)
        self.depth_scale = nn.Parameter(torch.zeros(()))
        self.zero_init()

    def zero_init(self):
        for m in (self.logit, self.attn):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, f3, h2, return_3d=False):
        D = int(f3.shape[2])
        p = self.proj(h2).to(f3.dtype).unsqueeze(2).expand(-1, -1, D, -1, -1)
        g = self.act(self.norm(self.conv(torch.cat([f3, p], dim=1))))
        l3 = self.logit(g).float()
        a = self.attn(g).float()
        z = (torch.arange(D, device=a.device, dtype=torch.float32) - (D - 1) / 2.0) / max((D - 1) / 2.0, 1.0)
        w = torch.softmax(a + self.depth_scale.float() * z.view(1, 1, -1, 1, 1), dim=2)
        out = (w * l3).sum(dim=2)
        return (out, l3, w) if return_3d else out


class ChannelsStem(nn.Module):
    """The D layers as 2-D channels through a 1x1 conv (ablation): (B, 1, D, H, W) -> (B, out_ch, H, W)."""

    def __init__(self, depth, out_ch=32):
        super().__init__()
        self.conv = nn.Conv2d(depth, out_ch, 1)
        self.out_ch = out_ch

    def forward(self, x):
        return self.conv(x[:, 0])


# -------------------------------------------------------------------------------------------------- network
class InkCXNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg
        C, k, norm, grn = int(c['width']), int(c['kernel']), str(c['norm']), bool(c['grn'])
        bl, ex = [int(v) for v in c['blocks']], [int(v) for v in c['exp_r']]
        if len(bl) != 9 or len(ex) != 9:
            raise ValueError('blocks and exp_r need 9 entries (4 encoder, bottleneck, 4 decoder)')
        if c['stem'] == 'local3d':
            self.stem = LocalDepthStem(int(c['stem_ch']))
        elif c['stem'] == 'channels':
            self.stem = ChannelsStem(int(c['in_depth']), 2 * int(c['stem_ch']))
        else:
            raise ValueError(f"unknown stem {c['stem']!r}")
        self.stem_conv = nn.Conv2d(self.stem.out_ch, C, 1)
        w = [C, 2 * C, 4 * C, 8 * C, 16 * C]

        def mk(cin, cout, r, mode='same'):
            return Block(cin, cout, r, k, norm, grn, mode)
        # MedNeXt's index convention: encoder stage i -> blocks[i] / exp_r[i]; bottleneck -> [4]; decoder stage i
        # (the resolution of encoder stage i) -> blocks[8 - i] / exp_r[8 - i]; the resampling into a stage shares
        # that stage's expansion ratio.
        self.enc = nn.ModuleList([nn.Sequential(*[mk(w[i], w[i], ex[i]) for _ in range(bl[i])]) for i in range(4)])
        if c['resample'] == 'mednext':
            self.down = nn.ModuleList([mk(w[i], w[i + 1], ex[i + 1], 'down') for i in range(4)])
            self.up = nn.ModuleList([mk(w[i + 1], w[i], ex[8 - i], 'up') for i in range(4)])
        elif c['resample'] == 'conv':
            self.down = nn.ModuleList([Down(w[i], w[i + 1], norm) for i in range(4)])
            self.up = nn.ModuleList([Up(w[i + 1], w[i], norm) for i in range(4)])
        else:
            raise ValueError(f"unknown resample {c['resample']!r}")
        self.bottleneck = nn.Sequential(*[mk(w[4], w[4], ex[4]) for _ in range(bl[4])])
        self.dec = nn.ModuleList([nn.Sequential(*[mk(w[i], w[i], ex[8 - i]) for _ in range(bl[8 - i])])
                                  for i in range(4)])
        self.head = nn.Conv2d(C, 1, 1)
        self.ds = bool(c['deep_supervision'])
        if self.ds:
            self.ds_heads = nn.ModuleList([nn.Conv2d(w[i], 1, 1) for i in range(1, 5)])   # strides 2, 4, 8, 16
        self.depth_head = None
        if c.get('depth_head'):
            if not isinstance(self.stem, LocalDepthStem):
                raise ValueError("depth_head needs the 'local3d' stem (its 3-D features)")
            self.depth_head = DepthHead(int(c['stem_ch']), C)

    def forward(self, x):
        f3 = None
        if self.depth_head is not None:
            f3 = self.stem.features(x)
            h = self.stem_conv(self.stem.collapse(f3))
        else:
            h = self.stem_conv(self.stem(x))
        skips = []
        for i in range(4):
            h = self.enc[i](h)
            skips.append(h)
            h = self.down[i](h)
        h = self.bottleneck(h)
        ds = [self.ds_heads[3](h)] if self.ds else []
        for i in (3, 2, 1, 0):
            h = self.dec[i](skips[i] + self.up[i](h))
            if self.ds and i >= 1:
                ds.append(self.ds_heads[i - 1](h))
        out = self.head(h)
        if self.depth_head is not None:
            out = out + self.depth_head(f3, h).to(out.dtype)
        if self.ds and self.training:
            return [out] + ds[::-1]                       # full, stride 2, 4, 8, 16
        return out


class InkCX(nn.Module):
    """The wrapper every ink tool talks to: .model, .cfg, .tta; forward checks the (B, 1, in_depth, H, W) contract."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.model = InkCXNet(self.cfg)
        self.in_depth = int(cfg['in_depth'])
        self.tta = 'd4'
        self.return_ds = False      # the trainer sets True to receive [logits, ds...]; every other caller gets logits

    def forward(self, x):
        if x.ndim != 5 or int(x.shape[1]) != 1:
            raise ValueError(f'inkcx input must be (B, 1, {self.in_depth}, H, W), got {tuple(x.shape)}')
        if int(x.shape[2]) != self.in_depth:
            raise ValueError(f'inkcx input depth {int(x.shape[2])} != {self.in_depth}')
        if int(x.shape[-1]) % 16 or int(x.shape[-2]) % 16:
            raise ValueError(f'inkcx H, W must be multiples of 16, got {tuple(x.shape[-2:])}')
        out = self.model(x)
        if isinstance(out, list) and not getattr(self, 'return_ds', False):
            return out[0]           # fine-tune loops call model.train() then logits_full(): a tensor, always
        return out


def init_weights(net, cfg):
    """ConvNeXt init: trunc-normal(.02) conv weights, zero biases; norms 1 / 0 (module defaults); GRN gamma, beta 0
    and the stem's attention logits 0 (module defaults); head bias = logit(head_prior)."""
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    nn.init.zeros_(net.stem.attention.weight) if isinstance(net.stem, LocalDepthStem) else None
    prior = float(cfg.get('head_prior', 0.3))
    with torch.no_grad():
        net.head.bias.fill_(math.log(prior / (1 - prior)))
        if net.ds:
            for hd in net.ds_heads:
                hd.bias.fill_(math.log(prior / (1 - prior)))
    if net.depth_head is not None:
        net.depth_head.zero_init()                         # the trunc-normal pass above touched its 1x1x1 convs


def build(cfg):
    """A freshly initialised InkCX from a config dict (a checkpoint's 'config' or model_config(...))."""
    over = {k: v for k, v in cfg.items() if k not in ('model_type', 'size')}
    full = model_config(cfg.get('model_type', 'inkcx_cnx'), cfg.get('size', 'm'), **over)
    m = InkCX(full)
    init_weights(m.model, full)
    return m


def n_params(m):
    """Distinct parameters (aliased tensors counted once: the reader-v2 checkpoint lists 68 M for 34.5 M)."""
    seen, n = set(), 0
    for p in m.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            n += p.numel()
    return n


# ------------------------------------------------------------------------------------ deep supervision targets
def ds_targets(Y, levels=(2, 4, 8, 16)):
    """(B, H, W) int64 labels (1 ink / 0 not / -1 ignore) area-pooled to each stride: ink where the labelled share
    of the cell says so, -1 where less than half of the cell is labelled."""
    valid = (Y >= 0).float()[:, None]
    ink = (Y == 1).float()[:, None]
    out = []
    for f in levels:
        v = Fn.avg_pool2d(valid, f)
        i = Fn.avg_pool2d(ink, f) / v.clamp(min=1e-6)
        out.append(torch.where(v >= 0.5, (i >= 0.5).long(), torch.full_like(v, -1).long())[:, 0])
    return out


def ds_loss(outs, Y, loss_fn, weights=DS_WEIGHTS):
    """outs = [full-res logits, stride-2, -4, -8, -16] (a bare tensor = full-res only) -> (total, bce, dice) with
    bce / dice those of the full-res head; the deep heads weigh 1/2, 1/4 ... of it (weights normalised)."""
    if torch.is_tensor(outs):
        outs = [outs]
    total, bce0, dice0 = 0.0, None, None
    targets = [Y] + ds_targets(Y, levels=tuple(2 ** (j + 1) for j in range(len(outs) - 1)))
    ws = [float(w) for w in weights[:len(outs)]]
    for j, (o, t) in enumerate(zip(outs, targets)):
        loss, bce, dice = loss_fn(o.float(), t)
        total = total + ws[j] * loss
        if j == 0:
            bce0, dice0 = bce, dice
    return total / sum(ws), bce0, dice0


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    ok = 0
    torch.manual_seed(0)
    toy = model_config('inkcx_cnx', 't', width=8, stem_ch=4)
    m = build(toy)
    m.eval()
    x = torch.randn(2, 1, Z, P, P)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 1, P, P), y.shape
    for hw in (96, 160):
        with torch.no_grad():
            assert m(torch.randn(1, 1, Z, hw, hw)).shape == (1, 1, hw, hw)
    for bad in (torch.randn(2, Z, P, P), torch.randn(2, 1, Z + 1, P, P), torch.randn(1, 1, Z, 100, 100)):
        try:
            with torch.no_grad():
                m(bad)
            raise AssertionError('a bad input was accepted')
        except ValueError:
            pass
    ok += 1
    # 2: finite forward / backward; gradients reach the stem and the head; GRN and the attention start as no-ops
    assert float(m.model.stem.attention.weight.abs().sum()) == 0 and float(m.model.stem.attention.bias.abs().sum()) == 0
    assert all(float(mod.gamma.abs().sum()) == 0 for mod in m.model.modules() if isinstance(mod, GRN2d))
    m.train()
    out = m(x)
    assert torch.is_tensor(out) and torch.isfinite(out).all()
    out.float().mean().backward()
    assert m.model.stem.features[0].weight.grad is not None and m.model.head.weight.grad is not None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    m.zero_grad(set_to_none=True)
    assert abs(float(m.model.head.bias) - math.log(0.3 / 0.7)) < 1e-6
    ok += 1
    # 3: per-sample independence: a sample's output is the same alone and inside a mixed batch (eval mode)
    m.eval()
    a, b = torch.randn(1, 1, Z, P, P), torch.randn(1, 1, Z, P, P) * 3 + 1
    with torch.no_grad():
        ya, yab = m(a), m(torch.cat([a, b]))[:1]
    assert torch.allclose(ya, yab, atol=1e-4), float((ya - yab).abs().max())
    ok += 1
    # 4: the real sizes: parameter budgets, no aliased tensors, both variants build; mdx deep supervision shapes
    counts = {}
    for size, lo, hi in (('n', 8e6, 14e6), ('m', 14e6, 24e6)):
        mm = build(model_config('inkcx_cnx', size))
        n = n_params(mm)
        counts[f'cnx_{size}'] = n
        assert lo <= n <= hi, (size, n)
        sd = mm.model.state_dict()
        assert len({v.data_ptr() for v in sd.values()}) == len(sd)
    mdx = build(model_config('inkcx_mdx', 'n'))
    counts['mdx_n'] = n_params(mdx)
    mdx.train()
    assert torch.is_tensor(mdx(torch.randn(1, 1, Z, 64, 64)))      # train mode, no flag: a tensor (fine-tune loops)
    mdx.return_ds = True
    outs = mdx(torch.randn(1, 1, Z, 64, 64))
    assert isinstance(outs, list) and [tuple(o.shape[-2:]) for o in outs] == [(64, 64), (32, 32), (16, 16), (8, 8),
                                                                               (4, 4)]
    mdx.return_ds = False
    mdx.eval()
    with torch.no_grad():
        assert torch.is_tensor(mdx(torch.randn(1, 1, Z, 64, 64)))
    ok += 1
    # 5: checkpoint round trip through build(config) + strict load reproduces the outputs
    sd = {k: v.clone() for k, v in m.model.state_dict().items()}
    m2 = build(dict(m.cfg))
    m2.model.load_state_dict(sd, strict=True)
    m2.eval()
    with torch.no_grad():
        assert torch.equal(m(a), m2(a))
    assert m2.cfg == m.cfg and m2.tta == 'd4'
    ok += 1
    # 6: deep-supervision targets pool by area and keep -1; ds_loss with one head equals the plain loss
    Y = torch.full((1, 8, 8), -1, dtype=torch.long)
    Y[0, :4, :4] = 1
    Y[0, 4:, :4] = 0
    t2, t4 = ds_targets(Y, levels=(2, 4))
    assert t2.shape == (1, 4, 4) and int(t2[0, 0, 0]) == 1 and int(t2[0, 3, 0]) == 0 and int(t2[0, 0, 3]) == -1
    assert t4.shape == (1, 2, 2) and int(t4[0, 0, 0]) == 1 and int(t4[0, 1, 0]) == 0 and int(t4[0, 0, 1]) == -1
    Ym = torch.full((1, 4, 4), -1, dtype=torch.long)
    Ym[0, 0, 0] = 1                                        # a quarter of the cell labelled -> -1
    assert int(ds_targets(Ym, levels=(2,))[0][0, 0, 0]) == -1

    def plain(logits, lab):
        mk = (lab >= 0).float()
        yy = (lab == 1).float()
        z = logits[:, 0]
        bce = (Fn.binary_cross_entropy_with_logits(z, yy, reduction='none') * mk).sum() / mk.sum().clamp(min=1)
        return bce, bce, torch.zeros(())
    lg = torch.randn(1, 1, 8, 8)
    assert abs(float(ds_loss(lg, Y, plain)[0]) - float(plain(lg, Y)[0])) < 1e-6
    tot, _, _ = ds_loss([lg, torch.randn(1, 1, 4, 4)], Y, plain)
    assert torch.isfinite(tot)
    ok += 1
    # 7: the GRN gradient is finite when a channel is exactly zero over the whole map (the cnx1 NaN of 2026-10-07:
    # a bare sqrt(sum x^2) has an infinite gradient at 0; GELU saturates to exactly 0 below about -6), both on the
    # layer alone and through a Block whose expanded channel is driven into that saturation; gamma / beta learn
    g7 = GRN2d(4)
    with torch.no_grad():
        g7.gamma.fill_(0.5)
        g7.beta.fill_(0.1)
    xz = torch.randn(2, 4, 16, 16)
    xz[:, 1] = 0.0
    xz.requires_grad_(True)
    yz = g7(xz)
    yz.sum().backward()
    assert torch.isfinite(yz).all() and torch.isfinite(xz.grad).all() and torch.isfinite(g7.gamma.grad).all()
    assert torch.isfinite(g7.beta.grad).all() and float(g7.gamma.grad.abs().sum()) > 0
    blk = Block(4, 4, 2, 7, 'layer', True)
    with torch.no_grad():
        blk.expand.weight[0].zero_()
        blk.expand.bias[0] = -8.0                             # expanded channel 0 = GELU(-8) = exactly 0 everywhere
    xb7 = torch.randn(1, 4, 32, 32, requires_grad=True)
    h7 = blk.act(blk.expand(blk.norm(blk.dw(xb7))))
    assert bool((h7[:, 0] == 0).all()), 'the saturation case did not materialise'
    blk(xb7).sum().backward()
    assert torch.isfinite(xb7.grad).all() and all(torch.isfinite(p.grad).all() for p in blk.parameters() if p.grad is not None)
    ok += 1
    # 9: the residual depth-attention head (2026-10-12): a fresh head leaves the output EXACTLY unchanged; once its
    # logit conv moves, the output moves and gradients reach the head, the stem and the 2-D trunk; the attention is a
    # distribution over depth; strict checkpoint round trip; a config without the key builds the old network
    md = build(model_config('inkcx_cnx', 't', width=8, stem_ch=4, depth_head=True))
    assert md.model.depth_head is not None and 'depth_head' in md.cfg and md.cfg['depth_head'] is True
    md.eval()
    xd = torch.randn(2, 1, Z, 64, 64)
    with torch.no_grad():
        y_head = md(xd)
        keep = md.model.depth_head
        md.model.depth_head = None
        y_plain = md(xd)
        md.model.depth_head = keep
        o, l3, wd = md.model.depth_head(md.model.stem.features(xd), torch.randn(2, 8, 64, 64), return_3d=True)
    assert torch.equal(y_head, y_plain), float((y_head - y_plain).abs().max())
    assert l3.shape == (2, 1, Z, 64, 64) and wd.shape == (2, 1, Z, 64, 64)
    assert torch.allclose(wd.sum(dim=2), torch.ones(2, 1, 64, 64), atol=1e-5)
    with torch.no_grad():
        md.model.depth_head.logit.weight.normal_(0, 0.5)
        md.model.depth_head.attn.weight.normal_(0, 0.5)
    md.train()
    yd = md(xd)
    assert not torch.allclose(yd.detach(), y_plain, atol=1e-6)
    yd.float().mean().backward()
    for p_ in (md.model.depth_head.conv.weight, md.model.depth_head.proj.weight, md.model.stem.features[0].weight,
               md.model.head.weight, md.model.depth_head.depth_scale):
        assert p_.grad is not None and torch.isfinite(p_.grad).all()
    sdd = {k: v.clone() for k, v in md.model.state_dict().items()}
    md2 = build(dict(md.cfg))
    md2.model.load_state_dict(sdd, strict=True)
    md.eval()
    md2.eval()
    with torch.no_grad():
        assert torch.equal(md(xd), md2(xd))
    old = {k: v for k, v in model_config('inkcx_cnx', 't', width=8, stem_ch=4).items() if k != 'depth_head'}
    assert build(old).model.depth_head is None
    try:
        build(model_config('inkcx_cnx', 't', width=8, stem_ch=4, stem='channels', depth_head=True))
        raise AssertionError('depth_head accepted the channels stem')
    except ValueError:
        pass
    ok += 1
    # 8: GRN in fp32 under autocast on a CUDA card (skipped on CPU)
    if torch.cuda.is_available():
        g = GRN2d(4).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            o = g((torch.randn(1, 4, 128, 128, device='cuda') * 300).half())
        assert torch.isfinite(o).all()
        ok += 1
    else:
        print('  (no CUDA: the GRN autocast group is skipped)')
    print('  params: ' + ', '.join(f'{k} {v / 1e6:.2f} M' for k, v in counts.items()))
    print(f'inkcx_models selftest: {ok} groups passed')


def params(size='m', variant='cnx'):
    cfg = model_config(f'inkcx_{variant}', size)
    m = build(cfg)
    m.eval()
    n = n_params(m)
    x = torch.randn(1, 1, Z, P, P)
    with torch.no_grad():
        t = time.time()
        m(x)
        dt = time.time() - t
    print(f'inkcx_{variant} {size}: {n / 1e6:.2f} M params; one 128^2 patch on CPU {dt * 1e3:.0f} ms')


def bench(size='m', variant='cnx', batch=32, steps=20, amp='bf16'):
    """Training-step timing on the GPU with synthetic data (forward + backward + AdamW), peak memory: the budget
    check before a real run. Keeps the orchestrator's card under ORCH_JOB_ID."""
    if not torch.cuda.is_available():
        raise SystemExit('bench needs a CUDA device')
    dev = torch.device('cuda')
    m = build(model_config(f'inkcx_{variant}', size)).to(dev)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randn(int(batch), 1, Z, P, P, device=dev)
    y = torch.randint(0, 2, (int(batch), P, P), device=dev).float()
    dtype = torch.bfloat16 if amp == 'bf16' else torch.float16
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(int(steps)):
        torch.cuda.synchronize()
        t = time.time()
        with torch.autocast('cuda', dtype=dtype, enabled=amp != 'none'):
            out = m(x)
            out = out[0] if isinstance(out, list) else out
        loss = Fn.binary_cross_entropy_with_logits(out[:, 0].float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t)
    t_ = float(np.median(times[5:])) if len(times) > 5 else float(np.median(times))
    print(f'inkcx_{variant} {size} batch {batch} {amp}: {t_:.3f} s/step (median), peak '
          f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GB, {n_params(m) / 1e6:.2f} M params, '
          f'{torch.cuda.get_device_name(0)}')


def main():
    a = sys.argv[1:]
    if not a or a[0] == 'selftest':
        selftest()
    elif a[0] == 'params':
        params(*(a[1:3]))
    elif a[0] == 'bench':
        bench(*(a[1:6]))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
