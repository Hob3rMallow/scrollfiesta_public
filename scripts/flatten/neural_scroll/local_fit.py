"""Fit the MLP to flat coordinates of one piece or a registered pair.

Training uses native mesh nodes only. The coarse affine prior and the MLP
share a block holdout. The result interpolates the supplied layout locally.
"""

import argparse
import math
from pathlib import Path

import frame as fr
import numpy as np
import torch
from scan_policy import require_native
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F
from volume import pick_device


def align(a, b):
    """Map the first set of row vectors onto the second by a proper rotation."""
    x, y = a.mean(0), b.mean(0)
    u, s, v = np.linalg.svd((a - x).T @ (b - y))
    r = u @ np.diag([1.0, np.sign(np.linalg.det(u @ v))]) @ v
    if len(a) < 3 or s[0] <= 0 or not np.isclose(np.linalg.det(r), 1.0):
        raise ValueError("Need distinct matched points for rigid alignment")
    return r, y - x @ r


def report(e):
    return {"count": len(e), "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}


def match_rims(a, b):
    """Each rim supplies flat pixel indices, scanner ZYX centres and unit normals."""
    dst, ix = cKDTree(b[1]).query(a[1], distance_upper_bound=40)
    mutual = cKDTree(a[1]).query(b[1], distance_upper_bound=40)[1]
    ia = np.flatnonzero(np.isfinite(dst))
    ia = ia[mutual[ix[ia]] == ia]
    ib = ix[ia]
    d = a[1][ia] - b[1][ib]
    deviation = np.maximum(abs((a[2][ia] * d).sum(1)), abs((b[2][ib] * d).sum(1)))
    align = abs((a[2][ia] * b[2][ib]).sum(1))
    close = (deviation < 2.0) & (align > 0.90) & (dst[ia] < 12)
    gap = a[0][ia] - b[0][ib]
    selected = gap[close]
    uv = (a[0][ia] + b[0][ib]) * 0.5
    return {"uv": uv[close], "distance": dst[ia][close], "gap": selected}


def register(rim, crop, axis):
    """Reserve every third 96-pixel band to score the move, then fit all matches."""
    uv, diff = rim["uv"] + 0.5, rim["gap"]
    keep = ((uv >= crop[:2]) & (uv < np.add(crop[:2], crop[2:]))).all(1)
    first = (uv + diff * 0.5)[keep]
    second = (uv - diff * 0.5)[keep]
    # This is an internal consistency check. A group of nearby rim pixels
    # is correlated and should never be counted as independent evidence.
    check = (uv[keep, axis] // 96) % 3 == 1
    if not check.any() or (~check).sum() < 3:
        raise ValueError("Insufficient contacts")
    r, t = align(first[~check], second[~check])
    before = report(np.linalg.norm(first[check] - second[check], axis=1))
    after = report(np.linalg.norm(first[check] @ r + t - second[check], axis=1))
    r, t = align(first, second)
    return r, t, before, after


def coarse(xy, zyx, width, height):
    # A smooth 48-voxel positional prior obtained solely from training nodes.
    # Solve a small local linear regression at each lattice point, retaining
    # slopes at borders where centroids shift inwards.
    xs = np.linspace(0, width, int(np.ceil(width / 48)) + 1)
    ys = np.linspace(0, height, int(np.ceil(height / 48)) + 1)
    xx, yy = np.meshgrid(xs, ys)
    centres = np.stack([xx.ravel(), yy.ravel()], axis=1)
    subset = np.random.default_rng(157).choice(len(xy), min(100000, len(xy)), replace=False)
    src = xy[subset].astype(float)
    pos = zyx[subset].astype(float)
    _, i = cKDTree(src).query(centres, k=min(len(src), 60), workers=2)
    X = np.concatenate([np.ones((*i.shape, 1)), (src[i] - centres[:, None, :]) / 24], axis=2)
    dt = X.transpose(0, 2, 1)
    lhs = dt @ X + np.diag([0.0, 0.001, 0.001])
    coef = np.linalg.solve(lhs, dt @ pos[i])
    grid = coef[:, 0].reshape(len(ys), len(xs), 3).astype("f4")
    return grid


class LocalField(nn.Module):
    """Three scanner coordinates from a chart point, with learned bilinear features."""

    def __init__(self, w, h, prior):
        super().__init__()
        self.register_buffer("prior", torch.as_tensor(prior).permute(2, 0, 1).unsqueeze(0).contiguous())
        self.register_buffer("scale", torch.tensor([[2.0 / w, 2.0 / h]]))
        self.levels = nn.ParameterList(
            [
                nn.Parameter(torch.randn(1, 8, math.ceil(h / k) + 1, math.ceil(w / k) + 1) * 0.025)
                for k in (80, 32, 14, 6)
            ]
        )
        self.residual = nn.Sequential(
            nn.Linear(34, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3)
        )

    def forward(self, xy):
        coord = xy * self.scale - 1

        def read_layer(v):
            return F.grid_sample(v, coord[None, None], mode="bilinear", align_corners=True)[0, :, 0].T

        z0 = read_layer(self.prior)
        delta = self.residual(torch.cat([coord] + [read_layer(v) for v in self.levels], dim=1))
        return z0 + delta, z0


def metrics(err):
    return {
        "n": len(err),
        "median": float(np.median(err)),
        "p90": float(np.percentile(err, 90)),
        "p99": float(np.percentile(err, 99)),
        "within1": float((err <= 1).mean()),
        "within2": float((err <= 2).mean()),
    }


def split_blocks(uv, width, height):
    """Keep whole 16x16 blocks out of both the affine prior and the network."""
    split = np.random.default_rng(221).random((height // 16 + 1, width // 16 + 1)) < 0.10
    ij = (uv // 16).astype(int)
    return split[ij[:, 1], ij[:, 0]]


def train_on(uv, zyx, width, height, steps=5200, device=None):
    """One model for the entire window. Inputs are local xy, outputs are scanner zyx."""
    if len(uv) < 3 or steps < 1:
        raise ValueError("Need training nodes and at least one step")
    device = pick_device(device)
    cuda = device.type == "cuda"
    prior = coarse(uv, zyx, width, height)
    torch.manual_seed(151)
    torch.set_float32_matmul_precision("high")
    model = LocalField(width, height, prior).to(device)
    x = torch.as_tensor(uv, device=device, dtype=torch.float32)
    target = torch.as_tensor(zyx, device=device, dtype=torch.float32)
    lr = torch.tensor(0.013, device=device) if cuda else 0.013
    optim = torch.optim.AdamW(
        model.parameters(), lr=lr, capturable=cuda, fused=cuda, weight_decay=0.0001, betas=(0.9, 0.99)
    )

    def step():
        optim.zero_grad(set_to_none=True)
        batch = torch.randint(len(x), (6144,), device=device)
        pred, _ = model(x[batch])
        loss = ((pred - target[batch]).square().sum(1) + 0.09).sqrt().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        optim.step()
        return loss

    if cuda:
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                step()
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss = step()
    for i in range(steps):
        if i % 100 == 0:
            rate = 0.00035 + 0.01265 * 0.5 * (1 + math.cos(math.pi * i / steps))
            if cuda:
                lr.fill_(rate)
            else:
                optim.param_groups[0]["lr"] = rate
        if cuda:
            graph.replay()
        else:
            loss = step()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite local loss")
    return model.eval()


@torch.no_grad()
def predict(model, uv):
    xy = torch.as_tensor(uv, device=model.prior.device, dtype=torch.float32)
    batches = [model(part) for part in xy.split(65536)]
    return tuple(torch.cat(cols).cpu().numpy() for cols in zip(*batches))


def load_model(path, width, height):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = LocalField(
        width, height, np.zeros((math.ceil(height / 48) + 1, math.ceil(width / 48) + 1, 3), "f4")
    )
    model.load_state_dict(state)
    if not torch.allclose(model.scale, torch.tensor([[2.0 / width, 2.0 / height]])):
        raise ValueError("Wrong window size")
    return model.eval()


def run(nodes, output, steps=5200, device=None):
    record = fr.read(nodes.with_suffix(".json"))
    pin = require_native(**record["acquisition"])
    if fr.sha(nodes) != record["sha256"]:
        raise ValueError("Native node file changed")
    w, h = record["width"], record["height"]
    with np.load(nodes) as arrays:
        xy, zyx = arrays["uv"], arrays["zyx"]
    if (
        xy.shape != (len(zyx), 2)
        or zyx.shape != (len(xy), 3)
        or not np.isfinite(zyx).all()
        or not ((xy >= 0) & (xy <= [w, h])).all()
        or min(w, h) <= 0
    ):
        raise ValueError("Invalid mesh window")
    test = split_blocks(xy, w, h)
    if not test.any():
        raise ValueError("No held blocks")
    model = train_on(xy[~test], zyx[~test], w, h, steps, device)
    fit, base = predict(model, xy[test])

    def score(points):
        return metrics(np.linalg.norm(points - zyx[test], axis=1))

    report = {
        "acquisition": pin,
        "width": w,
        "height": h,
        "steps": steps,
        "training": int((~test).sum()),
        "baseline": score(base),
        "held": score(fit),
        "nodes_sha256": record["sha256"],
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), output / "local.pt")
    fr.write(output / "local.json", report)
    print(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=5200)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
