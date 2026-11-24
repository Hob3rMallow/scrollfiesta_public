"""The reader's activation as a declared part of a checkpoint (2026-11-10; the user: "pilot using SIREN for our ink
detection, as opposed to leakyrelu").

koine's 3D-stem / 2-D U-Net is built with LeakyReLU(0.01) after every normalisation. A checkpoint may declare another
activation in payload['activation']; the trainer (scripts/ink/inkcx_koine.py, config key `activation`) and every reader
(scripts/first_letters/fl10_ink_finetune.py load_payload) install it on the built network before the weights load, so a
declared checkpoint computes the same function wherever it is read. No declaration (every checkpoint before this one)
= the network as built: nothing here runs.

    {"kind": "sine", "w0": 1.0, "first_w0": 1.0}

`sine` is SIREN's activation (Sitzmann et al. 2020), sin(w0 x), in place of every LeakyReLU. In a SIREN the hidden
weights are scaled so that w0 times the pre-activation stays about unit normal; here every activation follows an
instance normalisation, which gives a unit-variance pre-activation already, so the faithful hidden setting is w0 = 1.
`first_w0` is the frequency of the stem's first activation, the one on the scan's own intensities (SIREN gives its
first layer a higher frequency); it defaults to w0. Weight initialisation stays the trainer's (the normalisation
removes the weight scale); a sine is odd, so the He gain for a leaky slope does not apply and the trainer uses gain 1.

    python scripts/ink/ink_activation.py --selftest
"""
import sys


def declaration(params):
    """The checkpoint's declaration of a config's `activation`, validated; None for none."""
    if not params:
        return None
    if not isinstance(params, dict) or params.get('kind') != 'sine':
        raise ValueError(f'activation: only {{"kind": "sine", ...}} is known, got {params!r}')
    unknown = set(params) - {'kind', 'w0', 'first_w0'}
    if unknown:
        raise ValueError(f'activation: unknown keys {sorted(unknown)}')
    w0 = float(params.get('w0', 1.0))
    first = float(params.get('first_w0', w0))
    if not (w0 > 0 and first > 0):
        raise ValueError('activation: w0 and first_w0 must be positive')
    return dict(kind='sine', w0=w0, first_w0=first)


def _sine_class():
    import torch
    from torch import nn

    class Sine(nn.Module):
        """sin(w0 x)."""

        def __init__(self, w0=1.0):
            super().__init__()
            self.w0 = float(w0)

        def forward(self, x):
            return torch.sin(self.w0 * x)

        def extra_repr(self):
            return f'w0={self.w0:g}'

    return Sine


def install(net, params):
    """Replace every LeakyReLU of `net` by the declared activation, in place. Returns how many module slots changed
    (a module registered under two names counts twice); 0 and nothing touched when there is no declaration."""
    d = declaration(params)
    if d is None:
        return 0
    from torch import nn
    Sine = _sine_class()
    first = None                                   # the stem's first activation: on the scan's own intensities
    for m in net.modules():
        if type(m).__name__ == 'LocalDepthFusionStem':
            for child in m.modules():
                if isinstance(child, nn.LeakyReLU):
                    first = child
                    break
            break
    swapped = {}                                   # one new module per old one, so a shared registration stays shared
    n = 0
    for parent in net.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.LeakyReLU):
                if id(child) not in swapped:
                    swapped[id(child)] = Sine(d['first_w0'] if child is first else d['w0'])
                setattr(parent, name, swapped[id(child)])
                n += 1
    if not n:
        raise ValueError('activation: the network has no LeakyReLU to replace')
    net.declared_activation = d
    return n


def init_gain(params):
    """The slope the trainer's He initialisation assumes: 0.2 for the network as built (villa's InitWeights_He(0.2)),
    1 (a linear gain) under a sine."""
    return 0.2 if declaration(params) is None else 1.0


def selftest():
    import copy
    import math
    import torch
    from torch import nn
    fails = 0

    class LocalDepthFusionStem(nn.Module):         # the stem's shape, by the name install looks for
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.InstanceNorm3d(4, affine=True), nn.LeakyReLU(0.01, inplace=True),
                                          nn.Conv3d(4, 4, 3, padding=1), nn.InstanceNorm3d(4, affine=True), nn.LeakyReLU(0.01, inplace=True))

    class Block(nn.Module):                        # a module registered twice, as the 2-D U-Net's blocks do
        def __init__(self):
            super().__init__()
            self.nonlin = nn.LeakyReLU(0.01, inplace=True)
            self.all = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1), nn.InstanceNorm2d(4, affine=True), self.nonlin)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = Block()
            self.depth_fusion = LocalDepthFusionStem()

    net = Net()
    before = copy.deepcopy(net.state_dict())
    fails += install(net, None) != 0 or any(type(m).__name__ == 'Sine' for m in net.modules())      # no declaration: untouched
    n = install(net, dict(kind='sine', w0=1.0, first_w0=6.0))
    left = [m for m in net.modules() if isinstance(m, nn.LeakyReLU)]
    sines = [m for m in net.modules() if type(m).__name__ == 'Sine']
    fails += n != 4 or bool(left) or len(sines) != 3                                               # 4 slots, 3 distinct modules
    fails += net.network.nonlin is not net.network.all[2]                                          # the shared one stays shared
    fails += net.depth_fusion.features[2].w0 != 6.0 or net.depth_fusion.features[5].w0 != 1.0 or net.network.nonlin.w0 != 1.0
    after = net.state_dict()
    fails += list(before) != list(after) or any(not torch.equal(before[k], after[k]) for k in before)   # no weight, no key changed
    x = torch.linspace(-3, 3, 13)
    fails += not torch.allclose(net.network.nonlin(x), torch.sin(x)) or not torch.allclose(net.depth_fusion.features[2](x), torch.sin(6 * x))
    fails += net.declared_activation != dict(kind='sine', w0=1.0, first_w0=6.0)
    fails += declaration(dict(kind='sine')) != dict(kind='sine', w0=1.0, first_w0=1.0) or declaration(None) is not None or declaration({}) is not None
    for bad in (dict(kind='relu'), dict(kind='sine', w0=0), dict(kind='sine', gain=2), 'sine'):
        try:
            declaration(bad)
            fails += 1
        except ValueError:
            pass
    try:
        install(nn.Sequential(nn.Conv2d(1, 1, 1)), dict(kind='sine'))
        fails += 1
    except ValueError:
        pass
    fails += init_gain(None) != 0.2 or init_gain(dict(kind='sine')) != 1.0
    # gradients flow: one step lowers a toy loss
    torch.manual_seed(0)
    toy = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.InstanceNorm2d(8, affine=True), nn.LeakyReLU(0.01), nn.Conv2d(8, 1, 1))
    install(toy, dict(kind='sine'))
    xb, yb = torch.randn(4, 1, 16, 16), torch.randn(4, 1, 16, 16)
    opt = torch.optim.SGD(toy.parameters(), lr=0.05)
    l0 = ((toy(xb) - yb) ** 2).mean().item()
    for _ in range(20):
        opt.zero_grad()
        loss = ((toy(xb) - yb) ** 2).mean()
        loss.backward()
        opt.step()
    fails += not (loss.item() < l0 and math.isfinite(loss.item()))
    print(f'ink_activation selftest: {"PASS" if not fails else "FAIL"} ({fails} failure(s))')
    return fails


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else 0)
