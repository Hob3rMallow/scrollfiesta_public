"""Infer co-registered Socratic F0 and Atlas bands from a haloed uint8 CT volume."""

import argparse
import json
import os
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import torch
from crossres_pred.voxel.inference import _predict_probability, load_voxel_checkpoint
from crossres_pred.voxel.resources import assert_cuda_power_limit
from safetensors.torch import load_file

from .data import checked, sha
from .models import ATLAS_SHA, F0_SHA, PINS, backbone_module, make_dino, scale


def load_atlas(upstream, device):
    teacher = make_dino(backbone_module(upstream))
    state = load_file(str(checked(upstream / "atlas-mini-h.safetensors", ATLAS_SHA)))
    if state.keys() != teacher.released_state().keys():
        raise ValueError("wrong Atlas weights")
    teacher.load_state_dict(state, strict=False)
    return teacher.eval().requires_grad_(False).to(device)


def windows(n):
    """Use each central voxel once, splitting the last overlap at its midpoint."""
    if n < 96:
        raise ValueError("at least 96 output voxels per dimension are required")
    starts = list(range(0, n - 95, 96))
    if starts[-1] != n - 96:
        starts.append(n - 96)
    bounds = [0] + [(a + b + 96) // 2 for a, b in pairwise(starts)] + [n]
    return [
        (slice(start, start + 192), slice(lo, hi), slice(lo - start, hi - start))
        for start, lo, hi in zip(starts, bounds[:-1], bounds[1:], strict=True)
    ]


@torch.inference_mode()
def predict(ct, f0, atlas, device):
    """Use both original inference contexts, cropping identical central 96-cubes.

    The input has a 48-voxel halo on each side. Do not threshold, blend or
    decide topology tile by tile. The consumer checks the assembled volume.
    """
    if ct.dtype != np.uint8 or ct.ndim != 3 or min(ct.shape) < 192:
        raise ValueError("expected uint8 ZYX of at least 192 voxels on each axis")
    shape = tuple(n - 96 for n in ct.shape)
    result = {k: np.empty(shape, dtype="f") for k in ("socratic", "atlas")}
    for axes in product(*(windows(n) for n in shape)):
        window, target, core = zip(*axes, strict=True)
        raw = torch.from_numpy(ct[window].copy())[None].to(device)
        p = _predict_probability(
            f0,
            scale(raw),
            amp_dtype=torch.bfloat16,
            autocast_enabled=True,
            mirror_tta=True,
        )[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = atlas(raw[:, 32:-32, 32:-32, 32:-32])
        q = logits[0, 0].float().sigmoid()
        result["socratic"][target] = (
            p[48:-48, 48:-48, 48:-48][core].float().cpu().numpy()
        )
        result["atlas"][target] = q[16:-16, 16:-16, 16:-16][core].cpu().numpy()
        print("predicted core", tuple(i.start for i in target), flush=True)
    if any(not np.isfinite(field).all() for field in result.values()):
        raise ValueError("non-finite model output")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ct", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--f0", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument(
        "--manifest", type=Path, help="Optional CT manifest with sha256 and origin_zyx"
    )
    args = ap.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        ap.error("use a new .npz output path")
    manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
    image_sha = sha(args.ct)
    if args.manifest and image_sha != manifest["sha256"]:
        raise ValueError("CT digest mismatch")
    if args.manifest and (
        len(manifest.get("origin_zyx", [])) != 3
        or not all(isinstance(i, int) for i in manifest["origin_zyx"])
    ):
        raise ValueError("expected an integer ZYX origin in the CT manifest")
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    assert_cuda_power_limit(
        device, maximum_watts=float(os.getenv("F0_MAX_GPU_WATTS", "600.5"))
    )
    model, _ = load_voxel_checkpoint(checked(args.f0, F0_SHA), device=device)
    fields = predict(
        np.load(args.ct, mmap_mode="r"),
        model.eval(),
        load_atlas(args.upstream, device),
        device,
    )
    meta = {
        "ct_sha256": image_sha,
        "pins": PINS,
        "socratic_mirrors": 8,
        "atlas_mirrors": 1,
        "ct_border": 48,
        "origin_zyx": [i + 48 for i in manifest.get("origin_zyx", (0, 0, 0))],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(f, **fields, metadata=json.dumps(meta))


if __name__ == "__main__":
    main()
