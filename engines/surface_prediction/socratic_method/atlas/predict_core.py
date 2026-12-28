"""One CT upload and exact single-example predictions for both frozen models."""

import os
import warnings
from itertools import product

import numpy as np
import torch
from crossres_pred.voxel.inference import gaussian_importance_map, load_voxel_checkpoint
from crossres_pred.voxel.patches import normalize_m7_ct
from crossres_pred.voxel.resources import assert_cuda_power_limit

from .data import checked
from .models import F0_SHA
from .predict_pair import load_atlas
from .recover import check_fields

CORE = 128
HALO = 32
INNER = (slice(HALO, -HALO),) * 3
MIRRORS = [
    tuple(i + 2 for i, b in enumerate(key) if b)
    for key in product((False, True), repeat=3)
]


class PairPredictor:
    """Mirror the full F0 field. Keep each forward at batch one for BF16 parity."""

    def __init__(self, f0_path, upstream, *, graphs=True):
        torch.set_num_threads(2)
        self.device = torch.device("cuda:0")
        assert_cuda_power_limit(
            self.device, maximum_watts=float(os.getenv("F0_MAX_GPU_WATTS", "600.5"))
        )
        model, payload = load_voxel_checkpoint(
            checked(f0_path, F0_SHA), device=self.device
        )
        del payload
        self.socratic = model.eval().requires_grad_(False)
        # The checkpoint contains deep supervision heads for training. At
        # inference only the finest segmentation head contributes to F0.
        model.network.decoder.deep_supervision = False
        self.atlas = load_atlas(upstream, self.device)
        table = normalize_m7_ct(np.arange(256, dtype=np.uint8))
        self.lut = torch.from_numpy(table).to(self.device)
        self.gain = torch.from_numpy(
            gaussian_importance_map((192,) * 3)[INNER].copy()
        ).to(self.device)
        self.ct = torch.empty((1, 192, 192, 192), device=self.device, dtype=torch.uint8)
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.capture = graphs
        self.graph = None
        self.calls = 0

    def _forward(self):
        image = self.lut[self.ct.long()][:, None]
        total = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for axes in MIRRORS:
                view = torch.flip(image, axes) if axes else image
                logits = self.socratic.full_resolution_logits(view)
                # Softmax only along the channel axis. Discard the halo first.
                core = torch.softmax(logits[(0, slice(None), *INNER)], dim=0)[1]
                if axes:
                    core = torch.flip(core, tuple(i - 2 for i in axes))
                total = core.float() if total is None else total + core.float()
            q, _ = self.atlas(self.ct[:, 16:-16, 16:-16, 16:-16])
        # Match predict_roi's one-window float32 rounding at both decision thresholds.
        s = ((total / 8) * self.gain) / self.gain
        a = q[0, 0, 16:-16, 16:-16, 16:-16].float().sigmoid()
        return torch.stack((s, a))

    @torch.inference_mode()
    def __call__(self, raw):
        if raw.dtype != np.uint8 or raw.shape != (192,) * 3:
            raise ValueError("expected a 192-cube uint8 ZYX with a 32-voxel CT halo")
        with torch.cuda.stream(self.stream):
            self.ct[0].copy_(torch.from_numpy(np.ascontiguousarray(raw)))
            # First two real cores also warm up kernels. No extra model passes.
            if self.capture and self.calls >= 2 and self.graph is None:
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=self.stream):
                        self.result = self._forward()
                    self.graph = g
                except RuntimeError as error:
                    self.capture = False
                    warnings.warn(
                        f"Graph capture unavailable, using eager inference: {error}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            if self.graph is None:
                out = self._forward()
            else:
                self.graph.replay()
                out = self.result
            self.calls += 1
            s, a = out.cpu().numpy()
        return check_fields(s, a, 3)
