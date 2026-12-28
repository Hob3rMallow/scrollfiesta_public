"""Load the frozen teachers and students from pinned, separate sources."""

import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from crossres_pred.voxel.inference import load_voxel_checkpoint
from crossres_pred.voxel.model import (
    RELEASED_M7_CHECKPOINT_SHA256,
    VoxelNNUNet,
    initialize_from_m7,
)
from crossres_pred.voxel.patches import M7_CT_LOWER, M7_CT_MEAN, M7_CT_STD, M7_CT_UPPER

from .data import checked

F0_SHA = "54db9a59cb602ff08e3dda0acc1195ad980ab05fb660332d32fb436a0d49a175"
BASE_SHA = "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b"
ATLAS_SHA = "8bd96894f62fd6af829ef3940b0de93f05376683cd6f5b3b00a873624745790b"
MODEL_SHA = "946034db917999abc24e2fb767dd9959cbcd53c6e3c61c92fdf238725516172f"
VILLA_SHA = "975d421a71290124c1aaaba86a71d6a0246fcb3eac4e347cd77018633199610c"
PINS = {
    "f0": F0_SHA,
    "m7": RELEASED_M7_CHECKPOINT_SHA256,
    "atlas": ATLAS_SHA,
    "dinovol": BASE_SHA,
    "definition": MODEL_SHA,
    "dinovol_sources": VILLA_SHA,
}


def scale(ct):
    return (
        ct[:, None].float().clamp(M7_CT_LOWER, M7_CT_UPPER) - M7_CT_MEAN
    ) / M7_CT_STD


def verify_villa(upstream: Path):
    digest = hashlib.sha256()
    for path in sorted((upstream / "dinovol_2").rglob("*.py"), key=Path.as_posix):
        digest.update(path.relative_to(upstream).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != VILLA_SHA:
        raise ValueError("expected the pinned DINOvol source subset")


def backbone_module(upstream: Path):
    verify_villa(upstream)
    spec = importlib.util.spec_from_file_location(
        "atlas_mini_h", checked(upstream / "model.py", MODEL_SHA)
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(upstream.resolve()))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    base = checked(upstream / "g256.pt", BASE_SHA)
    with torch.serialization.safe_globals(
        [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
    ):
        payload = torch.load(base, map_location="cpu", weights_only=True, mmap=True)
    weights, branch = module.backbone_state(payload)
    if branch != "teacher":
        raise ValueError(f"unexpected DINOvol branch {branch}")
    module.base_backbone_weights = lambda: weights
    return module


def make_dino(module):
    # A fresh decoder for the comparator. No Atlas checkpoint is applied here.
    net = module.AtlasMiniH()
    for block in net.backbone.blocks:
        kernels = block.attn.attention_priority
        backend = torch.nn.attention.SDPBackend.CUDNN_ATTENTION
        if backend in kernels:
            kernels.remove(backend)  # unsupported GB300 plan
    return net


def setup(f0, m7, upstream, device):
    from safetensors.torch import load_file

    student, payload = load_voxel_checkpoint(checked(f0, F0_SHA), device=device)
    anchor = VoxelNNUNet()
    initialize_from_m7(anchor, m7)
    module = backbone_module(upstream)
    comparison = make_dino(module)
    teacher = make_dino(module)
    tuned = load_file(str(checked(upstream / "atlas-mini-h.safetensors", ATLAS_SHA)))
    if tuned.keys() != teacher.released_state().keys():
        raise ValueError("Atlas key mismatch")
    teacher.load_state_dict(tuned, strict=False)
    # Neither frozen module is optimized. The students never share parameters.
    return (
        {
            "socratic": student.requires_grad_(True),
            "m7_start": copy.deepcopy(anchor).to(device),
            "dinovol": comparison.to(device),
        },
        payload["model_config"],
        anchor.eval().requires_grad_(False).to(device),
        teacher.eval().requires_grad_(False).to(device),
    )


def predict_logits(name, model, ct):
    if name not in ("atlas", "dinovol"):
        out = model.full_resolution_logits(scale(ct))
    else:
        band = model(ct)[0]
        out = torch.cat((torch.zeros_like(band), band), dim=1)
    return out[:, :, 16:-16, 16:-16, 16:-16].float()
