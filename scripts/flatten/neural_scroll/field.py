"""The network: one evaluation returns the radius of every turn along a ray, in order.

The input is where a ray points (the fraction of a turn, phi) and its height z. The output is not one radius but a
whole ordered stack. The last layer gives an inner radius, a total span and a binary subdivision of that span, and a
smallest gap is added to every step afterwards. Two turns can therefore come close, but never touch, cross or swap,
whatever the weights are.

The sheet goes on across the seam: turn t at phi = 1 is turn t + 1 at phi = 0. Both ends of the interpolation below
come from the same periodic features, shifted by one rank, so radius and slope agree there."""
import math

import torch
from torch import nn
from torch.nn import functional as F

PITCH_MIN = 3.5                 # voxels, the smallest gap between two neighbouring turns


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.layer(x) * .5


class MLP(nn.Module):
    """phi in [0, 1), z in [0, height). Turn 0 is the outermost. Radii are in voxels from the scroll axis."""
    def __init__(self, width=768, depth=4, turns=125, height=5376, scale=None):
        super().__init__()
        if height <= 0 or turns <= 0:
            raise ValueError('The MLP needs a positive height and turn count')
        self.turns, self.height = turns, height
        self.levels = (turns + 2).bit_length()
        self.leaves = 1 << self.levels
        # The free span of an untrained network is about 1.3 times this. It fits turns about 16 voxels apart.
        self.scale = 1500 * self.leaves / (turns + 3) if scale is None else scale
        g = torch.Generator().manual_seed(139)
        freqs = []
        for band in (1, 4, 16, 64):
            v = torch.randn(32, 2, generator=g) * torch.tensor([band, band * .5])
            v[:, 0].round_()                                    # whole periods a turn, so features close at the seam
            freqs.append(v)
        f = torch.cat(freqs)
        f[:8] = torch.tensor([[1., 0.], [2., 0.], [3., 0.], [4., 0.], [0., .25], [0., .5], [0., 1.], [0., 2.]])
        self.register_buffer('freq', f.T.contiguous())
        self.register_buffer('band', torch.arange(4).repeat_interleave(32).float())
        self.register_buffer('progress', torch.tensor(4.))      # training opens the four bands one after the other
        self.net = nn.Sequential(nn.Linear(256, width), nn.SiLU(), *(Block(width) for _ in range(depth)),
                                 nn.Linear(width, self.leaves + 1))
        nn.init.normal_(self.net[-1].weight, std=.002)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, phi, z):
        """Radii of all turns on the rays (phi, z): a (rays, turns) tensor that falls along every row."""
        f = torch.stack((phi, z / self.height - .5), -1)
        theta = (f[:, :1] * self.freq[0] + f[:, 1:] * self.freq[1]) * math.tau
        gate = (self.progress - self.band).clamp(0., 1.)
        x = self.net(torch.cat((theta.sin() * gate, theta.cos() * gate), -1)).float()
        inner = 6 + 42 * F.softplus(x[:, :1] + .1)
        span = self.scale * F.softplus(x[:, 1:2] * .42 + 1.)
        for level in range(self.levels):                        # split every span in two, level by level
            n = 1 << level
            split = torch.sigmoid(x[:, n + 1:2 * n + 1] * (.5 + .2 * level))
            left = span * split
            span = torch.stack((left, span - left), -1).flatten(1)
        steps = span + PITCH_MIN
        knots = torch.cat((inner, inner + steps.cumsum(1)), 1).flip(1)
        a = phi[:, None].square() * (3 - 2 * phi[:, None])
        lo = self.leaves - 2 - self.turns
        return torch.lerp(knots[:, lo:lo + self.turns], knots[:, lo + 1:lo + self.turns + 1], a)

    def radius(self, t, z):
        """Radius at turn t (a real number: whole turns plus phi)."""
        idx = t.floor().long().clamp(0, self.turns - 1)
        return select(self(t - idx, z), idx)


def select(layers, index):
    return layers.gather(1, index.long()[:, None]).squeeze(1)


def winding_rank(layers, query, soft=4.):
    """How many turns lie outside a point, counted softly along its ray, with half a turn for the sheet it is on.

    A ray to the outside crosses every outer turn once."""
    return ((layers - query[:, None]) / soft).sigmoid().sum(1) - .5


def load_model(path, device='cpu'):
    data = torch.load(path, weights_only=True, map_location=device)
    model = MLP(**data['architecture']).to(device)
    model.load_state_dict(data['model'])
    return model.eval()


def evidence(rays, r, table, delta=0.):
    """The cached prediction at radii r of the rays, linear along the ray, 0 to 1."""
    u = (r + delta).clamp(0, table.shape[-1] - 1.001)
    j = u.long()
    a = rays[:, None] * table.shape[-1] + j
    f = table.view(-1)
    return torch.lerp(f[a].float(), f[a + 1].float(), u - j) / 255.
