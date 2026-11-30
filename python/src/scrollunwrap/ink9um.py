"""Bridge ScrollFiesta tifxyz candidates to the vendored 9 um ink model.

The released model was trained from native 28-plane, approximately isotropic
surface volumes. Its inference loader takes the centered 17-plane window.
ScrollFiesta candidates instead carry a 2-D tifxyz position field. This module
reproduces the VC3D surface renderer's UV sampling and native offsets before
invoking that loader. When a scroll axis is available, the normal is oriented
radially inward: direct registration against the published PHerc0139 W043
control shows that increasing source-layer index follows the inward
(recto-facing) direction.

Both local OME-Zarr volumes and ``cubes_RAW`` directories are supported. The
implementation reads one UV tile at a time, so a long candidate does not force
the enclosing 3-D scroll bounding box into RAM.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
import math
import re
import shutil
import sys
import types
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from scipy import ndimage

INK9UM_SURFACE_DEPTH = 28
INK9UM_SURFACE_CENTER = (INK9UM_SURFACE_DEPTH - 1) / 2.0
INK9UM_MODEL_DEPTH = 17
INK9UM_PATCH_SIZE = 128
# The released inference recipe uses 25% overlap: 128 - 32 = stride 96. Keep
# that as the reference default. Stride 32 is a useful denser phase ensemble,
# but it is a different inference recipe and must be selected explicitly.
INK9UM_PUBLISHED_INFERENCE_STRIDE = 96

# This is the exact checkpoint used by the author's released seed-42 command.
# Accepting arbitrary checkpoints here previously allowed the experimental A4
# weight soup to masquerade as the published detector. Keep the identity check
# next to the model contract so renaming a legacy file cannot bypass it.
INK9UM_PUBLISHED_CHECKPOINT_SHA256 = (
    "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
)
INK9UM_REJECTED_CHECKPOINT_SHA256 = {
    "8f0061067dac36b0c6f41d9068ac72901f5956dd8f8b54b679a1e27ad4e62580": (
        "legacy four-checkpoint A4 weight soup"
    )
}
INK9UM_CONTINUOUS_INFERENCE_STRIDE = 32
INK9UM_INFERENCE_STRIDE = INK9UM_PUBLISHED_INFERENCE_STRIDE
INK9UM_CONTEXT_RADIUS = INK9UM_PATCH_SIZE // 2
INK9UM_CONTEXT_HALO = INK9UM_PATCH_SIZE
INK9UM_POOLED_VOXEL_UM = 2.399 * 4.0
INK9UM_NATIVE_VOXEL_UM = 9.362
INK9UM_CANONICAL_NORMAL_ORIENTATION = "inward"
DEFAULT_TILE_SIZE = 256
_CUBE_RE = re.compile(r"z(-?\d+)_y(-?\d+)_x(-?\d+)\.tiff?$", re.IGNORECASE)
_VOXEL_UM_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d+(?:[.]\d+)?)\s*(?:u|µ)m", re.IGNORECASE
)


@dataclass(frozen=True)
class SurfaceMap:
    """A tifxyz position field and its derived unit normals, in z/y/x order."""

    positions_zyx: np.ndarray
    normals_zyx: np.ndarray
    valid: np.ndarray
    output_valid: np.ndarray
    normal_seed_count: int
    filled_hole_count: int
    tifxyz_scale_xy: tuple[float, float]
    output_origin_yx: tuple[int, int]
    output_shape_yx: tuple[int, int]


@dataclass(frozen=True)
class VolumeRead:
    """One global-coordinate bounding-box read."""

    data: np.ndarray
    available: np.ndarray
    origin_zyx: np.ndarray


@dataclass(frozen=True)
class InferenceCropPlan:
    """A requested result ROI embedded in a phase-stable inference canvas."""

    canvas_shape_yx: tuple[int, int]
    requested_crop_yxhw: tuple[int, int, int, int]
    render_crop_yxhw: tuple[int, int, int, int]
    requested_crop_in_render_yxhw: tuple[int, int, int, int]
    actual_halo_tblr: tuple[int, int, int, int]
    requested_halo: int
    inference_stride: int
    patch_size: int
    explicit_crop: bool
    full_halo_available: bool
    model_radius_available: bool
    forced_tail_patch_phase_yx: tuple[int, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "canvas_shape_yx": list(self.canvas_shape_yx),
            "requested_crop_yxhw": list(self.requested_crop_yxhw),
            "render_crop_yxhw": list(self.render_crop_yxhw),
            "requested_crop_in_render_yxhw": list(
                self.requested_crop_in_render_yxhw
            ),
            "actual_halo_tblr": list(self.actual_halo_tblr),
            "requested_halo": self.requested_halo,
            "inference_stride": self.inference_stride,
            "patch_size": self.patch_size,
            "explicit_crop": self.explicit_crop,
            "render_origin_lattice_phase_yx": [
                self.render_crop_yxhw[0] % self.inference_stride,
                self.render_crop_yxhw[1] % self.inference_stride,
            ],
            "full_halo_available": self.full_halo_available,
            "model_radius_available": self.model_radius_available,
            "forced_tail_patch_phase_yx": list(self.forced_tail_patch_phase_yx),
        }


class VolumeSource(Protocol):
    description: str
    dtype: np.dtype
    voxel_size_um: float | None

    def read_bbox(self, lower_zyx: np.ndarray, upper_zyx: np.ndarray) -> VolumeRead:
        """Read the half-open global box ``[lower, upper)``."""


def _voxel_size_um_from_text(value: str | Path) -> float | None:
    match = _VOXEL_UM_RE.search(str(value))
    return float(match.group(1)) if match else None


def _manifest_voxel_size_um(directory: Path) -> float | None:
    """Recover physical L0 pitch from a nearby extraction manifest when possible."""

    for parent in (directory, *directory.parents):
        manifest_path = parent / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        candidates = [manifest.get("raw_src")]
        sources = manifest.get("sources")
        if isinstance(sources, dict):
            candidates.append(sources.get("raw"))
        for candidate in candidates:
            if isinstance(candidate, str):
                parsed = _voxel_size_um_from_text(candidate)
                if parsed is not None:
                    return parsed
    return None


def resolve_surface_sampling(
    source_voxel_um: float | None,
    *,
    target_voxel_um: float | None = None,
    render_scale: float | None = None,
    normal_step: float | None = None,
) -> dict[str, float | str | None]:
    """Resolve isotropic flat-pixel and normal-layer spacing for this checkpoint.

    Native 9.362 um and pooled 9.596 um representations both occur in the
    checkpoint's training provenance. Other source pitches are resampled to the
    pooled 9.596 um convention in both XY and along the surface normal.
    """

    source = float(source_voxel_um) if source_voxel_um is not None else None
    target = float(target_voxel_um) if target_voxel_um is not None else None
    if source is not None and (not math.isfinite(source) or source <= 0.0):
        raise ValueError("source voxel size must be finite and positive")
    if target is not None and (not math.isfinite(target) or target <= 0.0):
        raise ValueError("target voxel size must be finite and positive")

    if target is None and source is not None:
        relative = min(
            abs(source - INK9UM_NATIVE_VOXEL_UM) / INK9UM_NATIVE_VOXEL_UM,
            abs(source - INK9UM_POOLED_VOXEL_UM) / INK9UM_POOLED_VOXEL_UM,
        )
        if relative <= 0.035:
            target = source
            mode = "native-compatible-passthrough"
        else:
            target = INK9UM_POOLED_VOXEL_UM
            mode = "resampled-to-9.596um-training-pitch"
    elif target is not None and source is not None:
        mode = "explicit-target-pitch"
    else:
        if render_scale is None or normal_step is None:
            raise ValueError(
                "cannot determine the source voxel pitch; encode it in the volume "
                "path/manifest or pass --source-voxel-um (recommended). Diagnostic "
                "use without a physical pitch requires both --render-scale and "
                "--normal-step."
            )
        mode = "unknown-source-explicit-sampling"

    automatic_render = source / target if source is not None and target is not None else 1.0
    automatic_step = target / source if source is not None and target is not None else 1.0
    resolved_render = automatic_render if render_scale is None else float(render_scale)
    resolved_step = automatic_step if normal_step is None else float(normal_step)
    if not math.isfinite(resolved_render) or resolved_render <= 0.0:
        raise ValueError("render scale must be finite and positive")
    if not math.isfinite(resolved_step) or resolved_step <= 0.0:
        raise ValueError("normal step must be finite and positive")
    if render_scale is not None or normal_step is not None:
        mode += "+explicit-override"
    return {
        "mode": mode,
        "source_voxel_um": source,
        "target_surface_voxel_um": target,
        "render_scale": resolved_render,
        "normal_step_voxels": resolved_step,
        "normal_step_um": resolved_step * source if source is not None else None,
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def published_checkpoint_path() -> Path:
    """Return the local path used for the author's released seed-42 checkpoint."""

    return (
        _repo_root()
        / "output"
        / "ink9um_models"
        / "seed42"
        / "step-075000.pth"
    )


def checkpoint_sha256(path: Path) -> str:
    """Hash a checkpoint without loading its tensors into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_published_checkpoint(path: Path) -> str:
    """Require the exact released seed-42 step-075000 checkpoint."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    digest = checkpoint_sha256(path)
    if digest == INK9UM_PUBLISHED_CHECKPOINT_SHA256:
        return digest
    rejected = INK9UM_REJECTED_CHECKPOINT_SHA256.get(digest)
    if rejected is not None:
        raise ValueError(
            f"refusing {rejected} at {path}; ink9um inference requires the "
            "author's released seed-42 step-075000.pth checkpoint"
        )
    raise ValueError(
        f"checkpoint {path} has unsupported SHA-256 {digest}; ink9um inference "
        "requires the author's released seed-42 step-075000.pth checkpoint "
        f"({INK9UM_PUBLISHED_CHECKPOINT_SHA256})"
    )


def vendor_paths() -> dict[str, Path]:
    """Return the pinned vendored source locations."""

    root = _repo_root()
    return {
        "ink9um": root / "vendor" / "ink9um",
        "runtime": root / "vendor" / "villa-ink-runtime",
    }


def activate_vendored_runtime() -> Path:
    """Expose the curated villa runtime without executing vesuvius' heavy init.

    The upstream ``vesuvius.__init__`` eagerly imports the Volume API and thus
    requires dependencies unrelated to this model. The checkpoint only needs
    ``vesuvius.models.build`` and robust intensity normalization, both vendored
    verbatim. A namespace package keeps that dependency boundary explicit.
    """

    runtime = vendor_paths()["runtime"]
    koine = runtime / "koine_machines"
    vesuvius = runtime / "vesuvius"
    required = (
        koine / "inference" / "infer.py",
        koine / "models" / "make_model.py",
        vesuvius / "models" / "build" / "build_network_from_config.py",
        vesuvius / "image_proc" / "intensity" / "normalization.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("vendored ink runtime is incomplete: " + ", ".join(missing))

    runtime_text = str(runtime)
    if runtime_text not in sys.path:
        sys.path.insert(0, runtime_text)

    existing = sys.modules.get("vesuvius")
    if existing is None:
        module = types.ModuleType("vesuvius")
        module.__package__ = "vesuvius"
        module.__path__ = [str(vesuvius)]  # type: ignore[attr-defined]
        spec = importlib.machinery.ModuleSpec("vesuvius", loader=None, is_package=True)
        spec.submodule_search_locations = [str(vesuvius)]
        module.__spec__ = spec
        sys.modules["vesuvius"] = module
    else:
        search = [str(Path(path).resolve()) for path in getattr(existing, "__path__", ())]
        if str(vesuvius.resolve()) not in search:
            raise RuntimeError(
                "a non-vendored 'vesuvius' package was imported before the pinned "
                "ink runtime; start a fresh Python process"
            )
    return runtime


def _axis_tangent(
    positions: np.ndarray, valid: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Central differences with one-sided fallbacks along one image axis."""

    tangent = np.zeros_like(positions, dtype=np.float32)
    good = np.zeros(valid.shape, dtype=bool)

    if axis == 1 and valid.shape[1] >= 3:
        mask = valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:]
        view = tangent[:, 1:-1]
        view[mask] = positions[:, 2:][mask] - positions[:, :-2][mask]
        good[:, 1:-1][mask] = True
    elif axis == 0 and valid.shape[0] >= 3:
        mask = valid[1:-1] & valid[:-2] & valid[2:]
        view = tangent[1:-1]
        view[mask] = positions[2:][mask] - positions[:-2][mask]
        good[1:-1][mask] = True

    if axis == 1 and valid.shape[1] >= 2:
        mask = valid[:, :-1] & valid[:, 1:] & ~good[:, :-1]
        view = tangent[:, :-1]
        view[mask] = positions[:, 1:][mask] - positions[:, :-1][mask]
        good[:, :-1][mask] = True
        mask = valid[:, 1:] & valid[:, :-1] & ~good[:, 1:]
        view = tangent[:, 1:]
        view[mask] = positions[:, 1:][mask] - positions[:, :-1][mask]
        good[:, 1:][mask] = True
    elif axis == 0 and valid.shape[0] >= 2:
        mask = valid[:-1] & valid[1:] & ~good[:-1]
        view = tangent[:-1]
        view[mask] = positions[1:][mask] - positions[:-1][mask]
        good[:-1][mask] = True
        mask = valid[1:] & valid[:-1] & ~good[1:]
        view = tangent[1:]
        view[mask] = positions[1:][mask] - positions[:-1][mask]
        good[1:][mask] = True
    return tangent, good


def _fill_small_enclosed_holes(
    positions: np.ndarray, valid: np.ndarray, max_area: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Harmonically fill small raster holes while leaving exterior gaps alone."""

    if max_area <= 0:
        return positions, valid, 0
    # Enclosure must use the same eight-neighbour connectivity as the
    # interpolation stencil. With four-neighbour enclosure, a diagonal
    # opening looks closed, yet Jacobi reads the exterior invalid coordinates.
    # At native scroll coordinates that can displace a filled point by
    # thousands of voxels and corrupt its neighbouring sampling normals.
    enclosed = ndimage.binary_fill_holes(
        valid, structure=np.ones((3, 3), dtype=np.uint8)
    ) & ~valid
    labels, count = ndimage.label(
        enclosed, structure=np.ones((3, 3), dtype=np.uint8)
    )
    if count == 0:
        return positions, valid, 0
    sizes = np.bincount(labels.ravel())
    fill = (labels > 0) & (sizes[labels] <= int(max_area))
    fill_count = int(fill.sum())
    if fill_count == 0:
        return positions, valid, 0

    # Nearest values are a stable initialization. Jacobi relaxation then
    # solves the discrete Laplace interpolation problem inside each small
    # enclosed component, which avoids a zero seam or nearest-neighbour ridge.
    nearest = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    filled = positions.copy()
    filled[fill] = positions[nearest[0][fill], nearest[1][fill]]
    kernel = np.ones((3, 3), dtype=np.float32)
    kernel[1, 1] = 0.0
    for _ in range(64):
        previous = filled[fill].copy()
        for axis in range(3):
            averaged = ndimage.convolve(
                filled[..., axis], kernel, mode="nearest"
            ) / np.float32(8.0)
            filled[..., axis][fill] = averaged[fill]
        if float(np.max(np.abs(filled[fill] - previous))) < 1.0e-4:
            break
    return filled, valid | fill, fill_count


def surface_output_shape(
    tifxyz_dir: str | Path, *, render_scale: float = 1.0
) -> tuple[int, int]:
    """Return the uncropped VC3D output-canvas shape without loading tifxyz."""

    if not math.isfinite(render_scale) or render_scale <= 0:
        raise ValueError("render_scale must be finite and positive")
    root = Path(tifxyz_dir)
    shapes: list[tuple[int, int]] = []
    for axis in "xyz":
        path = root / f"{axis}.tif"
        if not path.is_file():
            raise FileNotFoundError(f"missing tifxyz coordinate: {path}")
        with tifffile.TiffFile(path) as tif:
            shape = tuple(int(value) for value in tif.series[0].shape)
        if len(shape) != 2:
            raise ValueError(f"expected a 2-D coordinate TIFF, got {path}: {shape}")
        shapes.append(shape)
    if len(set(shapes)) != 1:
        raise ValueError(f"tifxyz coordinate shapes differ: {shapes}")

    scale_xy = (1.0, 1.0)
    metadata_path = root / "meta.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw_scale = metadata.get("scale", scale_xy)
        if not isinstance(raw_scale, (list, tuple)) or len(raw_scale) != 2:
            raise ValueError(f"invalid tifxyz scale in {metadata_path}: {raw_scale!r}")
        scale_xy = (float(raw_scale[0]), float(raw_scale[1]))
    if not all(math.isfinite(value) and value > 0 for value in scale_xy):
        raise ValueError(f"tifxyz scale must be finite and positive, got {scale_xy}")

    input_height, input_width = shapes[0]
    return (
        max(1, math.floor(input_height * render_scale / scale_xy[1] + 0.5)),
        max(1, math.floor(input_width * render_scale / scale_xy[0] + 0.5)),
    )


def _phase_aligned_end(
    start: int, desired_end: int, limit: int, *, patch_size: int, stride: int
) -> int:
    """Choose an end whose final regular patch remains on the global lattice."""

    minimum = max(int(desired_end), int(start) + int(patch_size))
    steps = max(0, math.ceil((minimum - start - patch_size) / stride))
    return min(int(limit), int(start) + int(patch_size) + steps * int(stride))


def plan_inference_crop(
    canvas_shape_yx: tuple[int, int],
    requested_crop_yxhw: tuple[int, int, int, int] | None,
    *,
    stride: int = INK9UM_INFERENCE_STRIDE,
    halo: int = INK9UM_CONTEXT_HALO,
    patch_size: int = INK9UM_PATCH_SIZE,
) -> InferenceCropPlan:
    """Expand an output ROI before inference and anchor it to the global lattice."""

    canvas_h, canvas_w = (int(canvas_shape_yx[0]), int(canvas_shape_yx[1]))
    stride = int(stride)
    halo = int(halo)
    patch_size = int(patch_size)
    if canvas_h <= 0 or canvas_w <= 0:
        raise ValueError(f"invalid output canvas {canvas_shape_yx}")
    if stride <= 0 or stride > patch_size:
        raise ValueError(f"inference stride must be in [1,{patch_size}], got {stride}")
    if halo < 0:
        raise ValueError("context halo must be non-negative")

    explicit = requested_crop_yxhw is not None
    if requested_crop_yxhw is None:
        request_y, request_x, request_h, request_w = 0, 0, canvas_h, canvas_w
        render_y, render_x, render_h, render_w = 0, 0, canvas_h, canvas_w
    else:
        request_y, request_x, request_h, request_w = (
            int(value) for value in requested_crop_yxhw
        )
        if request_y < 0 or request_x < 0 or request_h <= 0 or request_w <= 0:
            raise ValueError(f"invalid output crop {requested_crop_yxhw}")
        request_y1 = request_y + request_h
        request_x1 = request_x + request_w
        if request_y1 > canvas_h or request_x1 > canvas_w:
            raise ValueError(
                f"output crop {requested_crop_yxhw} exceeds canvas "
                f"{(canvas_h, canvas_w)}"
            )

        render_y = (max(0, request_y - halo) // stride) * stride
        render_x = (max(0, request_x - halo) // stride) * stride
        render_y1 = _phase_aligned_end(
            render_y,
            min(canvas_h, request_y1 + halo),
            canvas_h,
            patch_size=patch_size,
            stride=stride,
        )
        render_x1 = _phase_aligned_end(
            render_x,
            min(canvas_w, request_x1 + halo),
            canvas_w,
            patch_size=patch_size,
            stride=stride,
        )
        render_h = render_y1 - render_y
        render_w = render_x1 - render_x

    request_y1 = request_y + request_h
    request_x1 = request_x + request_w
    render_y1 = render_y + render_h
    render_x1 = render_x + render_w
    halo_tblr = (
        request_y - render_y,
        render_y1 - request_y1,
        request_x - render_x,
        render_x1 - request_x1,
    )

    def forced_phase(length: int) -> int:
        if length <= patch_size:
            return 0
        return (length - patch_size) % stride

    full_halo = not explicit or min(halo_tblr) >= halo
    model_radius = not explicit or min(halo_tblr) >= INK9UM_CONTEXT_RADIUS
    return InferenceCropPlan(
        canvas_shape_yx=(canvas_h, canvas_w),
        requested_crop_yxhw=(request_y, request_x, request_h, request_w),
        render_crop_yxhw=(render_y, render_x, render_h, render_w),
        requested_crop_in_render_yxhw=(
            request_y - render_y,
            request_x - render_x,
            request_h,
            request_w,
        ),
        actual_halo_tblr=halo_tblr,
        requested_halo=halo,
        inference_stride=stride,
        patch_size=patch_size,
        explicit_crop=explicit,
        full_halo_available=full_halo,
        model_radius_available=model_radius,
        forced_tail_patch_phase_yx=(forced_phase(render_h), forced_phase(render_w)),
    )


def load_surface_map(
    tifxyz_dir: str | Path,
    *,
    flip_normal: bool = False,
    fill_holes: int = 256,
    render_scale: float = 1.0,
    crop_yxhw: tuple[int, int, int, int] | None = None,
) -> SurfaceMap:
    """Render tifxyz positions and normals on the VC3D output-pixel lattice.

    ``meta.json["scale"]`` is the saved tifxyz stride. VC3D places an output
    pixel at the centre of its corresponding source-grid cell, so a scale-1
    surface is sampled at ``(u + .5, v + .5)``, not directly at tifxyz nodes.
    ``crop_yxhw`` is in the uncropped output canvas and is primarily useful for
    parity checks against a published surface-volume crop.
    """

    if not math.isfinite(render_scale) or render_scale <= 0:
        raise ValueError("render_scale must be finite and positive")

    root = Path(tifxyz_dir)
    arrays: list[np.ndarray] = []
    for axis in "xyz":
        path = root / f"{axis}.tif"
        if not path.is_file():
            raise FileNotFoundError(f"missing tifxyz coordinate: {path}")
        array = np.asarray(tifffile.imread(path), dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"expected a 2-D coordinate TIFF, got {path}: {array.shape}")
        arrays.append(array)
    x, y, z = arrays
    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError(f"tifxyz coordinate shapes differ: x={x.shape} y={y.shape} z={z.shape}")

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    valid &= (x >= 0.0) & (y >= 0.0) & (z >= 0.0)
    mask_path = root / "mask.tif"
    if mask_path.is_file():
        mask = np.asarray(tifffile.imread(mask_path))
        if mask.shape != valid.shape:
            raise ValueError(f"mask shape {mask.shape} does not match tifxyz {valid.shape}")
        valid &= mask > 0
    if not valid.any():
        raise ValueError(f"no valid tifxyz coordinates in {root}")

    output_valid_grid = valid.copy()
    positions = np.stack((z, y, x), axis=-1).astype(np.float32, copy=False)
    positions, valid, filled_hole_count = _fill_small_enclosed_holes(
        positions, valid, int(fill_holes)
    )

    scale_path = root / "meta.json"
    scale_xy = (1.0, 1.0)
    if scale_path.is_file():
        metadata = json.loads(scale_path.read_text(encoding="utf-8"))
        raw_scale = metadata.get("scale", scale_xy)
        if not isinstance(raw_scale, (list, tuple)) or len(raw_scale) != 2:
            raise ValueError(f"invalid tifxyz scale in {scale_path}: {raw_scale!r}")
        scale_xy = (float(raw_scale[0]), float(raw_scale[1]))
    if not all(math.isfinite(value) and value > 0 for value in scale_xy):
        raise ValueError(f"tifxyz scale must be finite and positive, got {scale_xy}")

    input_height, input_width = valid.shape
    if input_height < 4 or input_width < 4:
        raise ValueError("cannot derive VC3D normals from a tifxyz grid smaller than 4x4")
    output_width = max(
        1, math.floor(input_width * render_scale / scale_xy[0] + 0.5)
    )
    output_height = max(
        1, math.floor(input_height * render_scale / scale_xy[1] + 0.5)
    )
    if crop_yxhw is None:
        crop_y, crop_x, crop_height, crop_width = (
            0,
            0,
            output_height,
            output_width,
        )
    else:
        crop_y, crop_x, crop_height, crop_width = map(int, crop_yxhw)
        if crop_y < 0 or crop_x < 0 or crop_height <= 0 or crop_width <= 0:
            raise ValueError(f"invalid output crop {crop_yxhw}")
        if crop_y + crop_height > output_height or crop_x + crop_width > output_width:
            raise ValueError(
                f"output crop {crop_yxhw} exceeds canvas {(output_height, output_width)}"
            )

    # This is the exact continuous source-coordinate mapping implied by
    # QuadSurface::gen plus vc_render_tifxyz's canvas-centred origin.
    global_y = np.arange(crop_y, crop_y + crop_height, dtype=np.float32)
    global_x = np.arange(crop_x, crop_x + crop_width, dtype=np.float32)
    source_y = (
        input_height / 2.0
        + (scale_xy[1] / render_scale)
        * (global_y - 0.5 * (output_height - 1))
    )
    source_x = (
        input_width / 2.0
        + (scale_xy[0] / render_scale)
        * (global_x - 0.5 * (output_width - 1))
    )
    source_xx, source_yy = np.meshgrid(source_x, source_y)

    def bilinear(
        values: np.ndarray, sample_valid: np.ndarray, xx: np.ndarray, yy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # VC3D uses BORDER_REPLICATE for positions. Validity remains explicit,
        # so replicated coordinates cannot turn an invalid interior into data.
        cx = np.clip(xx, 0.0, float(input_width - 1))
        cy = np.clip(yy, 0.0, float(input_height - 1))
        x0 = np.floor(cx).astype(np.int64)
        y0 = np.floor(cy).astype(np.int64)
        x1 = np.minimum(x0 + 1, input_width - 1)
        y1 = np.minimum(y0 + 1, input_height - 1)
        fx = (cx - x0).astype(np.float32)
        fy = (cy - y0).astype(np.float32)
        w00 = ((1.0 - fx) * (1.0 - fy))[..., None]
        w01 = (fx * (1.0 - fy))[..., None]
        w10 = ((1.0 - fx) * fy)[..., None]
        w11 = (fx * fy)[..., None]
        sampled = (
            values[y0, x0] * w00
            + values[y0, x1] * w01
            + values[y1, x0] * w10
            + values[y1, x1] * w11
        ).astype(np.float32, copy=False)
        good = (
            sample_valid[y0, x0]
            & sample_valid[y0, x1]
            & sample_valid[y1, x0]
            & sample_valid[y1, x1]
        )
        return sampled, good

    rendered_positions, position_good = bilinear(
        positions, valid, source_xx, source_yy
    )
    _, original_good = bilinear(
        positions, output_valid_grid, source_xx, source_yy
    )

    # Historical VC3D grid_normal clamps its query one cell inside the source
    # border, samples tangents at p +/- 1, and forms yv.cross(xv) in XYZ. The
    # XYZ->ZYX axis permutation reverses handedness, making that exactly
    # cross(du_zyx, dv_zyx). This reproduces the authored geometric normal;
    # corpus-facing inward/outward orientation is applied separately below.
    normal_x = np.clip(source_xx, 1.0, float(input_width - 3))
    normal_y = np.clip(source_yy, 1.0, float(input_height - 3))
    plus_u, good_plus_u = bilinear(positions, valid, normal_x + 1.0, normal_y)
    minus_u, good_minus_u = bilinear(positions, valid, normal_x - 1.0, normal_y)
    plus_v, good_plus_v = bilinear(positions, valid, normal_x, normal_y + 1.0)
    minus_v, good_minus_v = bilinear(positions, valid, normal_x, normal_y - 1.0)
    tangent_u = plus_u - minus_u
    tangent_v = plus_v - minus_v
    tangent_u_length = np.linalg.norm(tangent_u, axis=-1)
    tangent_v_length = np.linalg.norm(tangent_v, axis=-1)
    tangent_good = (
        good_plus_u
        & good_minus_u
        & good_plus_v
        & good_minus_v
        & np.isfinite(tangent_u_length)
        & np.isfinite(tangent_v_length)
        & (tangent_u_length > 1.0e-6)
        & (tangent_v_length > 1.0e-6)
    )
    tangent_u[tangent_good] /= tangent_u_length[tangent_good, None]
    tangent_v[tangent_good] /= tangent_v_length[tangent_good, None]
    normals = np.cross(tangent_u, tangent_v)
    lengths = np.linalg.norm(normals, axis=-1)
    seeds = tangent_good & np.isfinite(lengths) & (lengths > 1.0e-6)
    normals[seeds] /= lengths[seeds, None]
    rendered_valid = position_good & seeds
    seed_count = int(rendered_valid.sum())
    if seed_count == 0:
        raise ValueError("cannot derive a normal: tifxyz needs a valid 2-D neighbourhood")
    normals[~rendered_valid] = 0.0
    rendered_positions[~rendered_valid] = 0.0
    if flip_normal:
        normals[rendered_valid] *= -1.0
    return SurfaceMap(
        rendered_positions,
        normals,
        rendered_valid,
        rendered_valid & original_good,
        seed_count,
        filled_hole_count,
        scale_xy,
        (crop_y, crop_x),
        (output_height, output_width),
    )


class ZarrVolumeSource:
    """Bounding-box reader for a local or fsspec-compatible Zarr volume."""

    def __init__(self, path: str | Path, level: str = "0"):
        self.path = str(path)
        self.level = str(level)
        root = zarr.open(self.path, mode="r")
        self.voxel_size_um = _voxel_size_um_from_text(self.path)
        self.lattice_scale_zyx = (1.0, 1.0, 1.0)
        if isinstance(root, zarr.Array):
            self.array = root
        else:
            if self.level not in root:
                available = sorted(str(key) for key in root.array_keys())
                raise KeyError(
                    f"Zarr level {self.level!r} not found in {self.path}; available={available}"
                )
            self.array = root[self.level]
            multiscales = root.attrs.get("multiscales", [])
            if isinstance(multiscales, list) and multiscales:
                datasets = multiscales[0].get("datasets", [])
                for dataset in datasets:
                    if str(dataset.get("path")) != self.level:
                        continue
                    for transform in dataset.get("coordinateTransformations", []):
                        if transform.get("type") == "scale":
                            values = tuple(float(v) for v in transform.get("scale", ()))
                            if len(values) == 3:
                                self.lattice_scale_zyx = values
                    break
            if not np.allclose(self.lattice_scale_zyx, (1.0, 1.0, 1.0)):
                raise ValueError(
                    "tifxyz positions are expressed in the raw L0 voxel lattice, but "
                    f"Zarr level {self.level!r} has coordinate scale "
                    f"{self.lattice_scale_zyx}; select level 0"
                )
        if len(self.array.shape) != 3:
            raise ValueError(f"expected 3-D raw Zarr, got {self.array.shape}")
        self.shape = np.asarray(self.array.shape, dtype=np.int64)
        self.dtype = np.dtype(self.array.dtype)
        self.description = f"zarr:{self.path}#{self.level}"

    def read_bbox(self, lower_zyx: np.ndarray, upper_zyx: np.ndarray) -> VolumeRead:
        lower = np.asarray(lower_zyx, dtype=np.int64)
        upper = np.asarray(upper_zyx, dtype=np.int64)
        if np.any(upper <= lower):
            raise ValueError(f"empty source read: lower={lower.tolist()} upper={upper.tolist()}")
        shape = tuple(int(v) for v in upper - lower)
        data = np.zeros(shape, dtype=self.dtype)
        available = np.zeros(shape, dtype=bool)
        clipped_lower = np.maximum(lower, 0)
        clipped_upper = np.minimum(upper, self.shape)
        if np.all(clipped_upper > clipped_lower):
            src = tuple(slice(int(a), int(b)) for a, b in zip(clipped_lower, clipped_upper))
            dst_lower = clipped_lower - lower
            dst_upper = clipped_upper - lower
            dst = tuple(slice(int(a), int(b)) for a, b in zip(dst_lower, dst_upper))
            data[dst] = np.asarray(self.array[src])
            available[dst] = True
        return VolumeRead(data, available, lower.astype(np.float32))


class CubeDirectorySource:
    """Bounding-box reader over global-origin ``cubes_RAW/*.tif`` files."""

    def __init__(self, directory: str | Path, *, cache_cubes: int = 24):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise NotADirectoryError(str(self.directory))
        self.paths: dict[tuple[int, int, int], Path] = {}
        for path in sorted(self.directory.glob("*.tif*")):
            match = _CUBE_RE.fullmatch(path.name)
            if match:
                self.paths[tuple(int(value) for value in match.groups())] = path
        if not self.paths:
            raise ValueError(f"no zNNN_yNNN_xNNN TIFF cubes in {self.directory}")
        first_key = next(iter(self.paths))
        first = np.asarray(tifffile.imread(self.paths[first_key]))
        if first.ndim != 3 or len(set(first.shape)) != 1:
            raise ValueError(f"raw cube must be cubic 3-D, got {first.shape}")
        self.cube = int(first.shape[0])
        self.dtype = np.dtype(first.dtype)
        self.description = f"tiff-cubes:{self.directory.resolve()}"
        self.voxel_size_um = _manifest_voxel_size_um(self.directory)
        self._cache_limit = max(1, int(cache_cubes))
        self._cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._cache[first_key] = first

    def _load(self, key: tuple[int, int, int]) -> np.ndarray:
        cached = self._cache.pop(key, None)
        if cached is not None:
            self._cache[key] = cached
            return cached
        cube = np.asarray(tifffile.imread(self.paths[key]))
        expected = (self.cube,) * 3
        if cube.shape != expected or cube.dtype != self.dtype:
            raise ValueError(
                f"inconsistent raw cube {self.paths[key]}: {cube.shape} {cube.dtype}, "
                f"expected {expected} {self.dtype}"
            )
        self._cache[key] = cube
        while len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)
        return cube

    def read_bbox(self, lower_zyx: np.ndarray, upper_zyx: np.ndarray) -> VolumeRead:
        lower = np.asarray(lower_zyx, dtype=np.int64)
        upper = np.asarray(upper_zyx, dtype=np.int64)
        if np.any(upper <= lower):
            raise ValueError(f"empty source read: lower={lower.tolist()} upper={upper.tolist()}")
        shape = tuple(int(v) for v in upper - lower)
        data = np.zeros(shape, dtype=self.dtype)
        available = np.zeros(shape, dtype=bool)
        for key in self.paths:
            origin = np.asarray(key, dtype=np.int64)
            cube_upper = origin + self.cube
            lo = np.maximum(lower, origin)
            hi = np.minimum(upper, cube_upper)
            if np.any(hi <= lo):
                continue
            cube = self._load(key)
            src = tuple(slice(int(a), int(b)) for a, b in zip(lo - origin, hi - origin))
            dst = tuple(slice(int(a), int(b)) for a, b in zip(lo - lower, hi - lower))
            data[dst] = cube[src]
            available[dst] = True
        return VolumeRead(data, available, lower.astype(np.float32))


def _sample_trilinear(
    volume: np.ndarray, available: np.ndarray, local_positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trilinear sampling with missing-corner renormalization and coverage."""

    if len(local_positions) == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, np.empty(0, dtype=bool), np.empty(0, dtype=bool)
    base = np.floor(local_positions).astype(np.int64)
    frac = local_positions - base
    values = np.zeros(len(local_positions), dtype=np.float32)
    weights = np.zeros(len(local_positions), dtype=np.float32)
    expected = np.zeros(len(local_positions), dtype=np.float32)
    shape = np.asarray(volume.shape, dtype=np.int64)
    for oz in (0, 1):
        wz = frac[:, 0] if oz else 1.0 - frac[:, 0]
        for oy in (0, 1):
            wy = frac[:, 1] if oy else 1.0 - frac[:, 1]
            for ox in (0, 1):
                wx = frac[:, 2] if ox else 1.0 - frac[:, 2]
                weight = (wz * wy * wx).astype(np.float32, copy=False)
                index = base + np.asarray((oz, oy, ox), dtype=np.int64)
                inside = np.logical_and.reduce(
                    (
                        index[:, 0] >= 0,
                        index[:, 1] >= 0,
                        index[:, 2] >= 0,
                        index[:, 0] < shape[0],
                        index[:, 1] < shape[1],
                        index[:, 2] < shape[2],
                    )
                )
                expected[inside] += weight[inside]
                if not inside.any():
                    continue
                ii = index[inside]
                present_inside = available[ii[:, 0], ii[:, 1], ii[:, 2]]
                if not present_inside.any():
                    continue
                selected = np.flatnonzero(inside)[present_inside]
                jj = index[selected]
                selected_weight = weight[selected]
                values[selected] += (
                    volume[jj[:, 0], jj[:, 1], jj[:, 2]].astype(np.float32)
                    * selected_weight
                )
                weights[selected] += selected_weight
    sampled = weights > 1.0e-7
    values[sampled] /= weights[sampled]
    values[~sampled] = 0.0
    complete = sampled & (expected > 0.9999) & (weights >= expected - 1.0e-5)
    return values, sampled, complete


def _default_sidecars(output_zarr: Path) -> tuple[Path, Path]:
    base = output_zarr.name[:-5] if output_zarr.name.lower().endswith(".zarr") else output_zarr.name
    return (
        output_zarr.with_name(base + "_mask.tif"),
        output_zarr.with_name(base + "_prepare.json"),
    )


def _context_mask_path(output_zarr: Path) -> Path:
    base = output_zarr.name[:-5] if output_zarr.name.lower().endswith(".zarr") else output_zarr.name
    return output_zarr.with_name(base + "_context_mask.tif")


def _inference_mask_path(output_zarr: Path) -> Path:
    base = output_zarr.name[:-5] if output_zarr.name.lower().endswith(".zarr") else output_zarr.name
    return output_zarr.with_name(base + "_inference_mask.tif")


def _surface_pitch_quantiles(surface: SurfaceMap) -> dict[str, dict[str, float | None]]:
    """Measure adjacent tifxyz spacing in raw-volume voxels."""

    result: dict[str, dict[str, float | None]] = {}
    for name, axis in (("u", 1), ("v", 0)):
        if axis == 1:
            pairs = surface.valid[:, 1:] & surface.valid[:, :-1]
            delta = surface.positions_zyx[:, 1:] - surface.positions_zyx[:, :-1]
        else:
            pairs = surface.valid[1:] & surface.valid[:-1]
            delta = surface.positions_zyx[1:] - surface.positions_zyx[:-1]
        distances = np.linalg.norm(delta[pairs], axis=-1)
        distances = distances[np.isfinite(distances) & (distances > 0.0)]
        if distances.size:
            q10, q50, q90 = np.quantile(distances, (0.1, 0.5, 0.9))
            result[name] = {
                "q10": float(q10),
                "q50": float(q50),
                "q90": float(q90),
            }
        else:
            result[name] = {"q10": None, "q50": None, "q90": None}
    return result


def _atlas_axis_yx(tifxyz_path: Path) -> tuple[float, float] | None:
    """Find ScrollFiesta's scroll axis in the nearest parent atlas metadata."""

    for parent in (tifxyz_path.parent, *tifxyz_path.parents):
        atlas_path = parent / "atlas.json"
        if not atlas_path.is_file():
            continue
        metadata = json.loads(atlas_path.read_text(encoding="utf-8"))
        point = metadata.get("calibration", {}).get("axis_point_zyx")
        if isinstance(point, (list, tuple)) and len(point) == 3:
            return float(point[1]), float(point[2])
        return None
    return None


def _orient_surface_normal(
    surface: SurfaceMap,
    *,
    orientation: str,
    axis_yx: tuple[float, float] | None,
    diagnostic_flip: bool,
) -> dict[str, float | bool | str | list[float] | None]:
    """Orient atlas normals to the physical direction used by ink9um inputs."""

    if orientation not in {"auto", "as-authored", "inward", "outward"}:
        raise ValueError(f"unsupported normal orientation {orientation!r}")
    target = orientation
    if target == "auto":
        if axis_yx is None:
            raise ValueError(
                "cannot resolve the ink9um layer direction automatically: no "
                "atlas axis was found. Pass --axis-y/--axis-x, or explicitly "
                "select --normal-orientation as-authored after validating it."
            )
        target = INK9UM_CANONICAL_NORMAL_ORIENTATION
    radial_median = None
    outward_fraction = None
    orientation_flip = False
    if axis_yx is not None:
        positions = surface.positions_zyx[surface.valid]
        normals = surface.normals_zyx[surface.valid]
        radial = np.zeros_like(positions)
        radial[:, 1] = positions[:, 1] - np.float32(axis_yx[0])
        radial[:, 2] = positions[:, 2] - np.float32(axis_yx[1])
        radial_length = np.linalg.norm(radial, axis=-1)
        measurable = np.isfinite(radial_length) & (radial_length > 1.0e-6)
        radial[measurable] /= radial_length[measurable, None]
        dots = np.sum(normals[measurable] * radial[measurable], axis=-1)
        if dots.size:
            radial_median = float(np.median(dots))
            outward_fraction = float(np.mean(dots > 0.0))
            if target == "inward" and radial_median > 0.0 or target == "outward" and radial_median < 0.0:
                orientation_flip = True
    elif target in {"inward", "outward"}:
        raise ValueError(
            f"normal orientation {target!r} requires an atlas axis or explicit axis_yx"
        )

    final_flip = bool(orientation_flip) ^ bool(diagnostic_flip)
    if final_flip:
        surface.normals_zyx[surface.valid] *= -1.0
    return {
        "requested": orientation,
        "resolved": target,
        "axis_yx": list(axis_yx) if axis_yx is not None else None,
        "authored_radial_dot_median": radial_median,
        "authored_outward_fraction": outward_fraction,
        "orientation_flip_applied": orientation_flip,
        "diagnostic_flip_applied": bool(diagnostic_flip),
        "final_flip_applied": final_flip,
    }


def prepare_surface_volume(
    *,
    tifxyz_dir: str | Path,
    source: VolumeSource,
    output_zarr: str | Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    normal_step: float | None = None,
    render_scale: float | None = None,
    source_voxel_um: float | None = None,
    target_voxel_um: float | None = None,
    flip_normal: bool = False,
    fill_holes: int = 256,
    candidate_id: str | None = None,
    crop_yxhw: tuple[int, int, int, int] | None = None,
    normal_orientation: str = "auto",
    axis_yx: tuple[float, float] | None = None,
    inference_stride: int = INK9UM_INFERENCE_STRIDE,
    context_halo: int = INK9UM_CONTEXT_HALO,
    normal_offset_voxels: float = 0.0,
) -> dict:
    """Create a native 28-slice uint8 Zarr for the released 9 um model.

    ``normal_offset_voxels`` shifts every layer along the oriented normal: the
    same surface grid rendered with its 28-layer stack centred that many
    source voxels away (e.g. +16 with inward normals = 16 voxels deeper).

    A requested crop is an output ROI, not the inference input. It is expanded
    by a real-data halo and its render origin is aligned to the model's global
    patch lattice. The detector must run on this expanded Zarr; only its blended
    prediction is cropped back to the requested ROI.
    """

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if fill_holes < 0:
        raise ValueError("fill_holes must be non-negative")
    if np.dtype(source.dtype) != np.dtype(np.uint8):
        raise ValueError(f"9 um checkpoint expects uint8 CT, got {source.dtype}")

    tifxyz_path = Path(tifxyz_dir)
    output = Path(output_zarr)
    partial = output.with_name(output.name + ".partial")
    mask_path, report_path = _default_sidecars(output)
    context_mask_path = _context_mask_path(output)
    inference_mask_path = _inference_mask_path(output)
    collisions = [
        path
        for path in (
            output,
            partial,
            mask_path,
            context_mask_path,
            inference_mask_path,
            report_path,
        )
        if path.exists()
    ]
    if collisions:
        raise FileExistsError("refusing to replace existing artifact(s): " + ", ".join(map(str, collisions)))
    output.parent.mkdir(parents=True, exist_ok=True)

    sampling_contract = resolve_surface_sampling(
        source_voxel_um
        if source_voxel_um is not None
        else getattr(source, "voxel_size_um", None),
        target_voxel_um=target_voxel_um,
        render_scale=render_scale,
        normal_step=normal_step,
    )
    resolved_render_scale = float(sampling_contract["render_scale"])
    resolved_normal_step = float(sampling_contract["normal_step_voxels"])
    output_canvas_yx = surface_output_shape(
        tifxyz_path, render_scale=resolved_render_scale
    )
    crop_plan = plan_inference_crop(
        output_canvas_yx,
        crop_yxhw,
        stride=inference_stride,
        halo=context_halo,
    )
    surface = load_surface_map(
        tifxyz_path,
        flip_normal=False,
        fill_holes=fill_holes,
        render_scale=resolved_render_scale,
        crop_yxhw=crop_plan.render_crop_yxhw,
    )
    resolved_axis_yx = axis_yx if axis_yx is not None else _atlas_axis_yx(tifxyz_path)
    normal_orientation_report = _orient_surface_normal(
        surface,
        orientation=normal_orientation,
        axis_yx=resolved_axis_yx,
        diagnostic_flip=flip_normal,
    )
    surface_pitch = _surface_pitch_quantiles(surface)
    height, width = surface.valid.shape
    group = zarr.open_group(store=str(partial), mode="w", zarr_format=2)
    target = group.create_array(
        name="0",
        shape=(INK9UM_SURFACE_DEPTH, height, width),
        chunks=(INK9UM_SURFACE_DEPTH, min(128, height), min(128, width)),
        dtype="uint8",
        fill_value=0,
    )
    offsets = (
        np.arange(INK9UM_SURFACE_DEPTH, dtype=np.float32)
        - np.float32(INK9UM_SURFACE_CENTER)
    ) * np.float32(resolved_normal_step) + np.float32(normal_offset_voxels)
    support_complete = surface.valid.copy()
    sampled_count = 0
    complete_count = 0
    valid_layer_samples = int(surface.valid.sum()) * INK9UM_SURFACE_DEPTH
    tiles_done = 0
    tiles_total = math.ceil(height / tile_size) * math.ceil(width / tile_size)

    for y0 in range(0, height, tile_size):
        y1 = min(height, y0 + tile_size)
        for x0 in range(0, width, tile_size):
            x1 = min(width, x0 + tile_size)
            valid = surface.valid[y0:y1, x0:x1]
            block = np.zeros(
                (INK9UM_SURFACE_DEPTH, y1 - y0, x1 - x0), dtype=np.uint8
            )
            if valid.any():
                positions = surface.positions_zyx[y0:y1, x0:x1][valid]
                normals = surface.normals_zyx[y0:y1, x0:x1][valid]
                extreme_a = positions + offsets[0] * normals
                extreme_b = positions + offsets[-1] * normals
                lower = np.floor(
                    np.minimum(extreme_a, extreme_b).min(axis=0)
                ).astype(np.int64)
                upper = (
                    np.floor(np.maximum(extreme_a, extreme_b).max(axis=0)).astype(np.int64)
                    + 2
                )
                source_block = source.read_bbox(lower, upper)
                tile_complete = np.ones(len(positions), dtype=bool)
                for layer, offset in enumerate(offsets):
                    local = positions + offset * normals - source_block.origin_zyx
                    values, sampled, complete = _sample_trilinear(
                        source_block.data, source_block.available, local
                    )
                    plane = block[layer]
                    plane[valid] = np.clip(np.rint(values), 0.0, 255.0).astype(np.uint8)
                    sampled_count += int(sampled.sum())
                    complete_count += int(complete.sum())
                    tile_complete &= complete
                cm = support_complete[y0:y1, x0:x1]
                cm[valid] = tile_complete
            target[:, y0:y1, x0:x1] = block
            tiles_done += 1
            print(f"prepare tiles={tiles_done}/{tiles_total}", flush=True)

    group.attrs.update(
        {
            "format": "scrollfiesta-vc3d-native28-v2",
            "candidate_id": candidate_id or tifxyz_path.name,
            "source": source.description,
            "source_dtype": str(source.dtype),
            "tifxyz": str(tifxyz_path.resolve()),
            "tifxyz_scale_xy": list(surface.tifxyz_scale_xy),
            "tifxyz_output_origin_yx": list(surface.output_origin_yx),
            "tifxyz_output_canvas_yx": list(surface.output_shape_yx),
            "inference_crop": crop_plan.as_dict(),
            "uv_sampling": "VC3D canvas-centred bilinear (scale-1 samples u+0.5,v+0.5)",
            "layer_offsets_voxels": [float(value) for value in offsets],
            "normal_step_voxels": resolved_normal_step,
            "sampling_contract": sampling_contract,
            "normal_direction": (
                "historical VC3D yv.cross(xv) in XYZ; equivalent to "
                "cross(d_position/du, d_position/dv) in stored ZYX"
            ),
            "normal_centroid_flip": False,
            "normal_orientation": normal_orientation_report,
            "filled_hole_max_area": int(fill_holes),
            "filled_hole_pixels": surface.filled_hole_count,
            "surface_pitch_voxels": surface_pitch,
            "axis_order": "depth,y,x",
        }
    )
    partial.replace(output)
    # The inference-support mask includes harmonically filled tifxyz holes when
    # all 28 CT samples are available. The conservative output-validity mask
    # retains the original unfilled geometry for scientific annotation. Do not
    # use that conservative mask as a pixelwise blend mask: doing so writes
    # artificial zero-probability rectangles over nonempty model input.
    inference_mask = support_complete
    complete_mask = support_complete & surface.output_valid
    tifffile.imwrite(inference_mask_path, (inference_mask * 255).astype(np.uint8))
    tifffile.imwrite(mask_path, (complete_mask * 255).astype(np.uint8))

    # A 128x128 model crop needs 64 pixels of valid surface around its center
    # to avoid learning from internal zero seams. Preserve the complete mask
    # for coverage accounting, and emit a conservative model-context mask for
    # trustworthy visual review/ranking.
    # scipy's EDT has asymmetric behaviour when an array contains no zero at
    # all. Padding makes the raster exterior an explicit invalid region and
    # ensures border pixels are never reported as having a full model patch.
    context_distance = ndimage.distance_transform_edt(
        np.pad(support_complete, 1, mode="constant", constant_values=False)
    )[1:-1, 1:-1]
    context_mask = (
        (context_distance >= INK9UM_CONTEXT_RADIUS) & complete_mask
    )
    tifffile.imwrite(context_mask_path, (context_mask * 255).astype(np.uint8))
    _, component_count = ndimage.label(
        support_complete, structure=np.ones((3, 3), dtype=np.uint8)
    )

    valid_pixels = int(surface.output_valid.sum())
    support_pixels = int(surface.valid.sum())
    inference_pixels = int(inference_mask.sum())
    complete_pixels = int(complete_mask.sum())
    context_pixels = int(context_mask.sum())
    roi_y, roi_x, roi_h, roi_w = crop_plan.requested_crop_in_render_yxhw
    roi_slice = (slice(roi_y, roi_y + roi_h), slice(roi_x, roi_x + roi_w))
    roi_complete = complete_mask[roi_slice]
    roi_context = context_mask[roi_slice]
    roi_complete_pixels = int(roi_complete.sum())
    roi_context_pixels = int(roi_context.sum())
    report = {
        "schema": "scrollfiesta-ink9um-prepare-v3",
        "candidate_id": candidate_id or tifxyz_path.name,
        "tifxyz": str(tifxyz_path.resolve()),
        "raw_source": source.description,
        "output_zarr": str(output.resolve()),
        "output_inference_mask": str(inference_mask_path.resolve()),
        "output_mask": str(mask_path.resolve()),
        "output_context_mask": str(context_mask_path.resolve()),
        "shape_dyx": [INK9UM_SURFACE_DEPTH, height, width],
        "native_surface_depth": INK9UM_SURFACE_DEPTH,
        "native_surface_center": INK9UM_SURFACE_CENTER,
        "model_depth": INK9UM_MODEL_DEPTH,
        "default_model_layer_range_exclusive": [
            INK9UM_SURFACE_DEPTH // 2 - INK9UM_MODEL_DEPTH // 2,
            INK9UM_SURFACE_DEPTH // 2 - INK9UM_MODEL_DEPTH // 2
            + INK9UM_MODEL_DEPTH,
        ],
        "layer_offsets_voxels": [float(value) for value in offsets],
        "normal_offset_voxels": float(normal_offset_voxels),
        "tifxyz_scale_xy": list(surface.tifxyz_scale_xy),
        "tifxyz_output_origin_yx": list(surface.output_origin_yx),
        "tifxyz_output_canvas_yx": list(surface.output_shape_yx),
        "inference_crop": crop_plan.as_dict(),
        "requested_output_crop_yxhw": list(crop_plan.requested_crop_yxhw),
        "render_crop_yxhw": list(crop_plan.render_crop_yxhw),
        "requested_crop_in_render_yxhw": list(
            crop_plan.requested_crop_in_render_yxhw
        ),
        "uv_sampling": "VC3D canvas-centred bilinear",
        "valid_tifxyz_pixels": valid_pixels,
        "sampled_support_pixels": support_pixels,
        "inference_support_pixels": inference_pixels,
        "filled_inference_pixels": int((inference_mask & ~complete_mask).sum()),
        "filled_hole_pixels": surface.filled_hole_count,
        "filled_hole_max_area": int(fill_holes),
        "normal_seed_pixels": surface.normal_seed_count,
        "surface_pitch_voxels": surface_pitch,
        "complete_pixels": complete_pixels,
        "complete_pixel_fraction": complete_pixels / valid_pixels,
        "connected_components": int(component_count),
        "model_patch_size": INK9UM_PATCH_SIZE,
        "default_inference_stride": INK9UM_INFERENCE_STRIDE,
        "continuous_inference_stride": INK9UM_CONTINUOUS_INFERENCE_STRIDE,
        "published_inference_stride": INK9UM_PUBLISHED_INFERENCE_STRIDE,
        "model_context_radius": INK9UM_CONTEXT_RADIUS,
        "model_context_pixels": context_pixels,
        "model_context_fraction": context_pixels / complete_pixels if complete_pixels else 0.0,
        "model_context_max_radius": float(context_distance.max()),
        "render_model_context_ok": bool(context_pixels),
        "requested_roi_pixels": int(roi_h * roi_w),
        "requested_roi_complete_pixels": roi_complete_pixels,
        "requested_roi_complete_fraction": (
            roi_complete_pixels / (roi_h * roi_w) if roi_h and roi_w else 0.0
        ),
        "requested_roi_context_pixels": roi_context_pixels,
        "requested_roi_context_fraction": (
            roi_context_pixels / roi_complete_pixels if roi_complete_pixels else 0.0
        ),
        "model_context_ok": bool(roi_context_pixels),
        "sampled_layer_values": sampled_count,
        "complete_layer_values": complete_count,
        "expected_layer_values": valid_layer_samples,
        "normal_step_voxels": resolved_normal_step,
        "sampling_contract": sampling_contract,
        "normal_orientation": normal_orientation_report,
        "tile_size": int(tile_size),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def crop_inference_outputs(
    context_prediction_tif: str | Path,
    output_prediction_tif: str | Path,
    *,
    context_inference_mask_tif: str | Path,
    output_inference_mask_tif: str | Path,
    context_mask_tif: str | Path,
    output_mask_tif: str | Path,
    context_safe_mask_tif: str | Path,
    output_context_safe_mask_tif: str | Path,
    crop_yxhw: tuple[int, int, int, int],
) -> dict[str, object]:
    """Crop a fully blended inference canvas and its masks to the requested ROI."""

    source_prediction = Path(context_prediction_tif)
    output_prediction = Path(output_prediction_tif)
    source_inference_mask = Path(context_inference_mask_tif)
    output_inference_mask = Path(output_inference_mask_tif)
    source_mask = Path(context_mask_tif)
    output_mask = Path(output_mask_tif)
    source_context_mask = Path(context_safe_mask_tif)
    output_context_mask = Path(output_context_safe_mask_tif)
    collisions = [
        path
        for path in (
            output_prediction,
            output_inference_mask,
            output_mask,
            output_context_mask,
        )
        if path.exists()
    ]
    if collisions:
        raise FileExistsError(
            "refusing to replace cropped artifact(s): " + ", ".join(map(str, collisions))
        )

    prediction = np.asarray(tifffile.imread(source_prediction))
    inference_mask = np.asarray(tifffile.imread(source_inference_mask))
    complete_mask = np.asarray(tifffile.imread(source_mask))
    context_mask = np.asarray(tifffile.imread(source_context_mask))
    if prediction.ndim != 2:
        raise ValueError(f"expected a 2-D prediction TIFF, got {prediction.shape}")
    if (
        inference_mask.shape != prediction.shape
        or complete_mask.shape != prediction.shape
        or context_mask.shape != prediction.shape
    ):
        raise ValueError(
            "inference-canvas shape mismatch: "
            f"prediction={prediction.shape} inference_mask={inference_mask.shape} "
            f"mask={complete_mask.shape} "
            f"context_mask={context_mask.shape}"
        )
    y, x, height, width = (int(value) for value in crop_yxhw)
    if (
        y < 0
        or x < 0
        or height <= 0
        or width <= 0
        or y + height > prediction.shape[0]
        or x + width > prediction.shape[1]
    ):
        raise ValueError(
            f"invalid inference-canvas crop {crop_yxhw} for {prediction.shape}"
        )
    crop = (slice(y, y + height), slice(x, x + width))
    output_prediction.parent.mkdir(parents=True, exist_ok=True)
    if (y, x, height, width) == (0, 0, *prediction.shape):
        shutil.copyfile(source_prediction, output_prediction)
        shutil.copyfile(source_inference_mask, output_inference_mask)
        shutil.copyfile(source_mask, output_mask)
        shutil.copyfile(source_context_mask, output_context_mask)
    else:
        tifffile.imwrite(
            output_prediction,
            np.ascontiguousarray(prediction[crop]),
            compression="lzw",
            metadata=None,
        )
        tifffile.imwrite(
            output_inference_mask, np.ascontiguousarray(inference_mask[crop])
        )
        tifffile.imwrite(output_mask, np.ascontiguousarray(complete_mask[crop]))
        tifffile.imwrite(
            output_context_mask, np.ascontiguousarray(context_mask[crop])
        )
    return {
        "context_prediction": str(source_prediction.resolve()),
        "prediction": str(output_prediction.resolve()),
        "crop_yxhw": [y, x, height, width],
        "context_shape_yx": list(prediction.shape),
        "output_shape_yx": [height, width],
        "output_inference_mask": str(output_inference_mask.resolve()),
        "output_mask": str(output_mask.resolve()),
        "output_context_mask": str(output_context_mask.resolve()),
    }


def prediction_preview(
    prediction_tif: str | Path,
    output_png: str | Path,
    *,
    mask_tif: str | Path | None = None,
) -> dict:
    """Write a continuous calibrated PNG; use a mask only for summary statistics."""

    prediction_path = Path(prediction_tif)
    output_path = Path(output_png)
    if output_path.exists():
        raise FileExistsError(f"refusing to replace {output_path}")
    pred = np.asarray(tifffile.imread(prediction_path), dtype=np.float32)
    if pred.ndim != 2:
        raise ValueError(f"expected a 2-D prediction TIFF, got {pred.shape}")
    probability = pred / 255.0
    display = np.clip((probability - 0.25) / 0.5, 0.0, 1.0)
    masked_pixels = 0
    measured = probability.reshape(-1)
    if mask_tif is not None:
        mask = np.asarray(tifffile.imread(mask_tif)) > 0
        if mask.shape != pred.shape:
            raise ValueError(f"prediction/mask shape mismatch: {pred.shape} vs {mask.shape}")
        masked_pixels = int(mask.sum())
        measured = probability[mask]
    image = np.rint(display * 255.0).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output_path)
    quantiles = (
        np.quantile(measured, (0.5, 0.9, 0.99))
        if measured.size
        else (None, None, None)
    )
    return {
        "prediction": str(prediction_path.resolve()),
        "preview": str(output_path.resolve()),
        "shape": list(pred.shape),
        "raw_min": float(measured.min()) if measured.size else None,
        "raw_max": float(measured.max()) if measured.size else None,
        "raw_mean": float(measured.mean()) if measured.size else None,
        "raw_q50": float(quantiles[0]) if measured.size else None,
        "raw_q90": float(quantiles[1]) if measured.size else None,
        "raw_q99": float(quantiles[2]) if measured.size else None,
        "fraction_ge_0_5": float(np.mean(measured >= 0.5)) if measured.size else None,
        "fraction_ge_0_6": float(np.mean(measured >= 0.6)) if measured.size else None,
        "mask_pixels": masked_pixels,
        "display_mask_applied": False,
        "display_transform": "clip((p - 0.25) / 0.5, 0, 1)",
    }


def model_layer_indices(
    depth: int,
    *,
    layer_start: int | None = None,
    layer_end: int | None = None,
    direction: str = "forward",
) -> np.ndarray:
    """Return the exact source layers selected by the vendored inference loader."""

    depth = int(depth)
    if depth <= 0:
        raise ValueError("surface depth must be positive")
    if direction not in {"forward", "reverse"}:
        raise ValueError(f"unsupported layer direction {direction!r}")
    start = 0 if layer_start is None else int(layer_start)
    end = depth if layer_end is None else int(layer_end)
    if start < 0:
        start += depth
    if end < 0:
        end += depth
    start = max(0, start)
    end = min(depth, end)
    if end <= start:
        start, end = 0, depth
    indices = np.arange(start, end, dtype=np.int64)
    if indices.size > INK9UM_MODEL_DEPTH:
        # Match koine_machines.inference.infer.center_crop_layer_indices.
        # Even source + odd crop deliberately selects the upper central plane.
        crop_start = (indices.size // 2) - (INK9UM_MODEL_DEPTH // 2)
        indices = indices[crop_start : crop_start + INK9UM_MODEL_DEPTH]
    if direction == "reverse":
        indices = indices[::-1]
    return indices


def surface_input_preview(
    surface_zarr: str | Path,
    center_png: str | Path,
    layers_png: str | Path,
    *,
    mask_tif: str | Path | None = None,
    layer_start: int | None = None,
    layer_end: int | None = None,
    direction: str = "forward",
    crop_yxhw: tuple[int, int, int, int] | None = None,
) -> dict:
    """Render the raw channels that the detector receives before patch normalization.

    The model normalizes each 128x128x17 patch independently with its published
    percentile-clipped median/MAD transform. A single image therefore cannot show
    the exact normalized value at every overlapping-patch occurrence. This audit
    uses one shared raw-uint8 1st/99th-percentile window across all selected layers,
    preserving their relative intensities and layer order.
    """

    surface_path = Path(surface_zarr)
    center_path = Path(center_png)
    layers_path = Path(layers_png)
    collisions = [path for path in (center_path, layers_path) if path.exists()]
    if collisions:
        raise FileExistsError(
            "refusing to replace existing input preview(s): "
            + ", ".join(map(str, collisions))
        )

    root = zarr.open(str(surface_path), mode="r")
    array = root if isinstance(root, zarr.Array) else root["0"]
    shape = tuple(int(value) for value in array.shape)
    if len(shape) != 3:
        raise ValueError(f"expected a 3-D surface volume, got {shape}")
    depth_axis_first = int(np.argmin(shape)) == 0
    depth = shape[0] if depth_axis_first else shape[2]
    height = shape[1] if depth_axis_first else shape[0]
    width = shape[2] if depth_axis_first else shape[1]
    if crop_yxhw is None:
        crop_y, crop_x, crop_height, crop_width = 0, 0, height, width
    else:
        crop_y, crop_x, crop_height, crop_width = (
            int(value) for value in crop_yxhw
        )
        if (
            crop_y < 0
            or crop_x < 0
            or crop_height <= 0
            or crop_width <= 0
            or crop_y + crop_height > height
            or crop_x + crop_width > width
        ):
            raise ValueError(
                f"invalid surface preview crop {crop_yxhw} for {(height, width)}"
            )
    indices = model_layer_indices(
        depth,
        layer_start=layer_start,
        layer_end=layer_end,
        direction=direction,
    )
    if depth_axis_first:
        selected = np.asarray(
            array[
                indices.tolist(),
                crop_y : crop_y + crop_height,
                crop_x : crop_x + crop_width,
            ],
            dtype=np.float32,
        )
    else:
        selected = np.moveaxis(
            np.asarray(
                array[
                    crop_y : crop_y + crop_height,
                    crop_x : crop_x + crop_width,
                    indices.tolist(),
                ],
                dtype=np.float32,
            ),
            -1,
            0,
        )

    if mask_tif is None:
        mask = np.ones((crop_height, crop_width), dtype=bool)
    else:
        mask = np.asarray(tifffile.imread(mask_tif)) > 0
        if mask.shape != (height, width):
            raise ValueError(
                f"surface/mask shape mismatch: {(height, width)} vs {mask.shape}"
            )
        mask = mask[
            crop_y : crop_y + crop_height,
            crop_x : crop_x + crop_width,
        ]
    measured = selected[:, mask]
    if measured.size:
        low, high = np.quantile(measured, (0.01, 0.99))
        raw_min = float(measured.min())
        raw_max = float(measured.max())
        raw_mean = float(measured.mean())
    else:
        low, high = 0.0, 1.0
        raw_min = raw_max = raw_mean = None
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        low, high = 0.0, 255.0
    display = np.clip(
        (selected - np.float32(low)) * np.float32(255.0 / (high - low)),
        0.0,
        255.0,
    ).astype(np.uint8)
    center_path.parent.mkdir(parents=True, exist_ok=True)
    layers_path.parent.mkdir(parents=True, exist_ok=True)
    center_slot = len(indices) // 2
    Image.fromarray(display[center_slot]).save(center_path)

    panel_scale = min(1.0, 512.0 / crop_width, 256.0 / crop_height)
    panel_width = max(1, round(crop_width * panel_scale))
    panel_height = max(1, round(crop_height * panel_scale))
    label_height = 20
    columns = min(4, len(indices))
    rows = math.ceil(len(indices) / columns)
    montage = Image.new(
        "L",
        (columns * panel_width, rows * (panel_height + label_height)),
        color=0,
    )
    draw = ImageDraw.Draw(montage)
    offsets = None
    attrs = getattr(root, "attrs", {})
    raw_offsets = attrs.get("layer_offsets_voxels") if attrs is not None else None
    if isinstance(raw_offsets, (list, tuple)) and len(raw_offsets) == depth:
        offsets = [float(value) for value in raw_offsets]
    for slot, layer in enumerate(indices.tolist()):
        row, column = divmod(slot, columns)
        x0 = column * panel_width
        y0 = row * (panel_height + label_height)
        label = f"layer {layer:02d}"
        if offsets is not None:
            label += f"  {offsets[layer]:+.1f} vx"
        draw.text((x0 + 3, y0 + 3), label, fill=255)
        panel = Image.fromarray(display[slot])
        if panel.size != (panel_width, panel_height):
            panel = panel.resize(
                (panel_width, panel_height), Image.Resampling.BILINEAR
            )
        montage.paste(panel, (x0, y0 + label_height))
    montage.save(layers_path)

    return {
        "surface": str(surface_path.resolve()),
        "center_preview": str(center_path.resolve()),
        "layers_preview": str(layers_path.resolve()),
        "surface_shape": list(shape),
        "preview_crop_yxhw": [crop_y, crop_x, crop_height, crop_width],
        "depth_axis_first": depth_axis_first,
        "selected_layer_indices": indices.tolist(),
        "selected_center_layer": int(indices[center_slot]),
        "direction": direction,
        "mask_pixels": int(mask.sum()),
        "raw_min": raw_min,
        "raw_max": raw_max,
        "raw_mean": raw_mean,
        "display_p01": float(low),
        "display_p99": float(high),
        "display_transform": "shared raw uint8 p01-p99 across selected layers",
        "mask_use": "contrast statistics only; previews show literal Zarr input values",
        "model_preprocessing": (
            "per-128x128x17 patch: clip raw values to patch p01/p99, then "
            "subtract patch median and divide by 1.4826*MAD"
        ),
    }


def artifact_paths(out_root: str | Path, candidate_id: str) -> dict[str, Path]:
    """Canonical, candidate-prefixed paths for one run."""

    root = Path(out_root) / candidate_id
    stem = f"{candidate_id}_ink9um"
    return {
        "root": root,
        "surface": root / f"{stem}_surface.zarr",
        "mask": root / f"{stem}_surface_mask.tif",
        "inference_mask": root / f"{stem}_surface_inference_mask.tif",
        "context_mask": root / f"{stem}_surface_context_mask.tif",
        "prepare_report": root / f"{stem}_surface_prepare.json",
        "prediction_context": root / f"{stem}_prediction_inference_canvas.tif",
        "prediction": root / f"{stem}_prediction.tif",
        "output_mask": root / f"{stem}_output_mask.tif",
        "output_inference_mask": root / f"{stem}_output_inference_mask.tif",
        "output_context_mask": root / f"{stem}_output_context_mask.tif",
        "input_center": root / f"{stem}_input_center.png",
        "input_layers": root / f"{stem}_input_layers.png",
        "preview": root / f"{stem}_preview.png",
        "preview_all": root / f"{stem}_preview_all.png",
        "run_report": root / f"{stem}_run.json",
        "log": root / f"{stem}.log",
    }


def build_volume_source(
    *,
    raw_zarr: str | Path | None,
    raw_cubes: str | Path | None,
    raw_level: str = "0",
) -> VolumeSource:
    """Validate the mutually exclusive raw-source CLI options."""

    if (raw_zarr is None) == (raw_cubes is None):
        raise ValueError("provide exactly one of raw_zarr or raw_cubes")
    if raw_zarr is not None:
        return ZarrVolumeSource(raw_zarr, level=raw_level)
    return CubeDirectorySource(raw_cubes)  # type: ignore[arg-type]


def run_vendored_inference(argv: Sequence[str]) -> int:
    """Invoke villa's pinned inference entry point in the current process."""

    activate_vendored_runtime()
    from koine_machines.inference import infer

    return int(infer.main(list(argv)))
