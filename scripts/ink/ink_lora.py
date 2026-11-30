"""LoRA for the ink networks (2026-10-13, user: "add to the list: try LoRA", on the goal "get fine-tuning to run on
AdamW and for negative ink to actually affect change"): low-rank adapters on every 2-D convolution of a fine-tune, the
base weights frozen, folded back into the convolutions before the model is saved -- a LoRA tune is an ordinary
checkpoint for every reader (the annotator, ink_fast_infer, the worker re-ink, fl10_ink_finetune.load_model).

    attach(net, rank, alpha) -> the adapters' parameters (every other weight frozen)
    merge(net)               -> the adapters folded into their convolutions, the wrappers gone (returns how many)

The koine networks (Local3DStem2DUNet: 58 3x3 + 5 1x1 Conv2d hold 97% of the 34.5 M weights) keep each block's
convolution twice (ConvDropoutNormReLU.conv and .all_modules[0]); every reference gets the same wrapper, and merge
puts the same convolution back in each.

    python/.venv/Scripts/python.exe scripts/ink/ink_lora.py --selftest
"""
import sys

import torch
import torch.nn as nn


class LoRAConv2d(nn.Module):
    """base(x) + (alpha / rank) * B(A(x)): A has the base's geometry (kernel, stride, padding, dilation) into `rank`
    channels, B is 1x1 back out and starts at zero, so the wrapper reads exactly as the base until B moves."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        if base.groups != 1 or base.padding_mode != 'zeros':
            raise ValueError('LoRA wraps ungrouped zero-padded convolutions only')
        self.base = base
        self.rank, self.scale = int(rank), float(alpha) / float(rank)
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Conv2d(base.in_channels, self.rank, base.kernel_size, base.stride, base.padding, base.dilation,
                           bias=False).to(dev, dt)
        self.B = nn.Conv2d(self.rank, base.out_channels, 1, bias=False).to(dev, dt)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))

    def merged_weight(self):
        """The one convolution equal to the wrapper: B (1x1) after A is linear, so W + s * sum_r B[o, r] A[r]."""
        b = self.B.weight[:, :, 0, 0].double()
        a = self.A.weight.double()
        w = self.base.weight.double() + self.scale * torch.einsum('or,rikl->oikl', b, a)
        return w.to(self.base.weight.dtype)


def _refs(net, kind):
    """(parent, name, child) for every reference to a `kind` module, a wrapper's own children excluded."""
    out = []
    for parent in net.modules():
        if isinstance(parent, LoRAConv2d):
            continue
        for name, child in parent._modules.items():
            if isinstance(child, kind):
                out.append((parent, name, child))
    return out


def attach(net, rank, alpha):
    """Freeze every weight of `net`, wrap each Conv2d (every reference to it) in one LoRAConv2d; returns the adapters'
    parameters (what the optimizer trains)."""
    for q in net.parameters():
        q.requires_grad_(False)
    wrapped = {}
    for parent, name, child in _refs(net, nn.Conv2d):
        w = wrapped.get(id(child))
        if w is None:
            w = wrapped[id(child)] = LoRAConv2d(child, rank, alpha)
        parent._modules[name] = w
    return [q for w in wrapped.values() for q in (w.A.weight, w.B.weight)]


def merge(net):
    """Fold every adapter into its convolution and put the convolution back wherever the wrapper was."""
    done = {}
    with torch.no_grad():
        for parent, name, child in _refs(net, LoRAConv2d):
            if id(child) not in done:
                child.base.weight.copy_(child.merged_weight())
                done[id(child)] = child
            parent._modules[name] = child.base
    return len(done)


# ------------------------------------------------------------------------------------------------------- selftest
class _Block(nn.Module):
    """koine's ConvDropoutNormReLU shape: the convolution held twice, the forward through all_modules."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride, 1)
        self.norm = nn.InstanceNorm2d(cout, affine=True)
        self.all_modules = nn.Sequential(self.conv, self.norm, nn.LeakyReLU(0.01))

    def forward(self, x):
        return self.all_modules(x)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(_Block(4, 8, 1), _Block(8, 16, 2))            # a strided convolution, as pool_type conv
        self.up = nn.ConvTranspose2d(16, 8, 2, 2)                              # left alone
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        return self.head(self.up(self.enc(x)))


def selftest():
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)
            print('FAIL', what)

    torch.manual_seed(0)
    net = _Net().double()
    x = torch.randn(2, 4, 16, 16, dtype=torch.float64)
    keys = sorted(net.state_dict())
    y0 = net(x).detach()
    params = attach(net, rank=2, alpha=4)
    blk = net.enc[0]
    check(isinstance(blk.conv, LoRAConv2d) and blk.conv is blk.all_modules[0], 'both references share one wrapper')
    check(len(params) == 2 * 3, f'three convolutions adapted, {len(params)} params')
    check(all(q.requires_grad for q in params) and
          sum(q.requires_grad for q in net.parameters()) == len(params), 'only the adapters train')
    check(isinstance(net.up, nn.ConvTranspose2d), 'the transposed convolution is left alone')
    check(torch.allclose(net(x), y0, atol=1e-12), 'B = 0: the wrapped net reads as the base')
    opt = torch.optim.AdamW(params, lr=1e-2)
    target = torch.zeros_like(y0)
    l0 = None
    for _ in range(30):
        loss = ((net(x) - target) ** 2).mean()
        l0 = float(loss.detach()) if l0 is None else l0
        opt.zero_grad()
        loss.backward()
        opt.step()
    l1 = float(((net(x) - target) ** 2).mean().detach())
    check(l1 < 0.5 * l0, f'the adapters learn ({l0:.4f} -> {l1:.4f})')
    y1 = net(x).detach()
    check(not torch.allclose(y1, y0, atol=1e-6), 'training moved the output')
    n = merge(net)
    check(n == 3, f'merged {n} adapters')
    check(not any(isinstance(m, LoRAConv2d) for m in net.modules()), 'no wrapper left')
    check(net.enc[0].conv is net.enc[0].all_modules[0], 'the same convolution back in both places')
    check(sorted(net.state_dict()) == keys, 'the state dict has the base keys again')
    check(torch.allclose(net(x), y1, atol=1e-9), f'merged = wrapped (max {float((net(x) - y1).abs().max()):.2e})')
    fresh = _Net().double()
    fresh.load_state_dict(net.state_dict(), strict=True)
    check(torch.allclose(fresh(x), y1, atol=1e-9), 'a plain net loads the merged weights and reads the same')
    try:
        LoRAConv2d(nn.Conv2d(4, 4, 3, groups=2), 2, 2)
        check(False, 'grouped convolution refused')
    except ValueError:
        pass
    print(f'ink_lora selftest: {len(fails)} failure(s)')
    return 1 if fails else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv[1:] or 'selftest' in sys.argv[1:]:
        sys.exit(selftest())
    sys.exit(__doc__)
