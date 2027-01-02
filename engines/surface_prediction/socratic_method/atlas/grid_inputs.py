"""Prepare and validate the RAW cubes used by both frozen predictors."""

import json
import os
from itertools import product

import numpy as np
import tifffile
from crossres_pred.voxel.grid_inference import format_cube_id, parse_cube_id

from .predict_core import CORE, HALO


LEVEL_META = "source_level0.zarray"


def _shape(values):
    if (not isinstance(values, (tuple, list)) or len(values) != 3
            or any(type(n) is not int or n <= 0 for n in values)):
        raise ValueError("expected the full positive source_volume_shape_zyx in Z,Y,X order")
    return tuple(values)


def _level_zero(root):
    """Accept the original Zarr group or its level 0 array. Never pick another pyramid level."""
    if root.name.isdecimal() and root.name != "0" and (root / ".zarray").is_file():
        raise ValueError(f"expected native level 0, got {root}")
    level = root if root.name == "0" else root / "0"
    attrs = level.parent / ".zattrs"
    if attrs.is_file():
        for scale in json.loads(attrs.read_bytes()).get("multiscales", []):
            axes = scale.get("axes")
            if axes and [a if isinstance(a, str) else a.get("name") for a in axes] != ["z", "y", "x"]:
                raise ValueError(f"expected Z,Y,X axes at {attrs}")
            for dataset in scale.get("datasets", []):
                if str(dataset.get("path")) != "0":
                    continue
                for transform in dataset.get("coordinateTransformations", []):
                    if transform.get("type") == "translation" and any(transform.get("translation", [])):
                        raise ValueError(f"shifted array at {attrs}. Use the original origin-aligned level 0 scan.")
    return level


def _source_shape(path, meta):
    if (not isinstance(meta, dict) or meta.get("zarr_format") != 2
            or meta.get("dtype") not in ("|u1", "<u1", ">u1", "uint8")
            or meta.get("dimension_separator", ".") not in ("/", ".")):
        raise ValueError(f"expected a uint8 Zarr v2 level 0 array at {path}")
    return _shape(meta.get("shape"))


def _scan_shape(grid, info):
    """An independent source of dimensions is required before trusting any zero padding."""
    claimed = info.get("source_volume_shape_zyx")
    shape = _shape(claimed) if claimed is not None else None
    paths = [grid / LEVEL_META]
    sources = info.get("sources") or {}
    if not isinstance(sources, dict):
        raise ValueError("expected a sources object in manifest.json")
    raw = sources.get("raw")
    if isinstance(raw, str) and raw and "://" not in raw:
        paths.append(_level_zero(grid / raw) / ".zarray")
    verified = False
    for path in paths:
        if not path.is_file():
            continue
        actual = _source_shape(path, json.loads(path.read_bytes()))
        if shape is not None and shape != actual:
            raise ValueError(
                f"source_volume_shape_zyx {shape} disagrees with {path} {actual}. "
                "Use the full scan dimensions and absolute target coordinates. Rebuild with prepare-grid."
            )
        shape = actual
        verified = True
    return shape, verified


def _cube_range(start, stop):
    return product(*(range(a, b, CORE) for a, b in zip(start, stop, strict=True)))


def _bounds(lo, hi, shape):
    """Origins of every needed cube, including edge and corner neighbors."""
    start = [n - CORE for n in lo]
    stop = [n + CORE for n in hi]
    if shape is not None:
        if any(h - CORE >= n for h, n in zip(hi, shape)):
            raise ValueError(f"target outside source_volume_shape_zyx {shape}. Use absolute level 0 coordinates.")
        start = [max(0, n) for n in start]
        stop = [min(b, (n + CORE - 1) // CORE * CORE) for b, n in zip(stop, shape)]
    return start, stop


def _positions(targets, lo, hi):
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
        raise ValueError("expected a nonempty list of cube IDs")
    if len(set(targets)) != len(targets):
        raise ValueError("expected unique target IDs")
    positions = []
    for name in targets:
        p = parse_cube_id(name)
        if format_cube_id(p) != name or any(v % CORE or not a <= v < b for v, a, b in zip(p, lo, hi)):
            raise ValueError(f"unexpected cube {name}")
        positions.append(p)
    return positions


def validate_inputs(grid, info, lo, hi, *, targets=None, save_f0=False):
    """Check the entire requested footprint before creating output or loading a checkpoint."""
    shape, verified = _scan_shape(grid, info)
    if save_f0 and shape is None:
        raise ValueError("--save-f0 needs source_volume_shape_zyx or the original level 0 metadata")
    bounds = _bounds(lo, hi, shape)
    if targets is None:
        request_lo, request_hi = lo, hi
    else:
        positions = _positions(targets, lo, hi)
        request_lo = np.min(positions, axis=0)
        request_hi = np.max(positions, axis=0) + CORE
    if not verified and (np.any(request_lo < HALO) or
                         (shape is not None and np.any(request_hi + HALO > shape))):
        raise ValueError(
            "Refusing to zero-pad an unverified scan edge. A crop boundary can create a false turn. "
            "Use prepare-grid with the original scan, or keep absolute coordinates and all in-scan "
            f"neighbors. At a real edge, copy the original scan's 0/.zarray to {grid / LEVEL_META}."
        )
    if shape is not None:
        info["source_volume_shape_zyx"] = list(shape)
    folder = grid / "cubes_RAW"
    if not folder.is_dir():
        raise ValueError(f"missing RAW cube directory {folder}")

    # One directory read avoids a network round trip per TIFF on shared storage.
    with os.scandir(folder) as entries:
        present = {e.name for e in entries if e.name.endswith(".tif") and e.is_file()}
    if verified:
        for name in present:
            try:
                p = parse_cube_id(name[:-4])
            except ValueError:
                continue
            if any(v < 0 or v >= n for v, n in zip(p, shape)):
                raise ValueError(f"RAW cube {name} contradicts level 0 shape {shape}. Check the original scan.")
    if targets is None:
        required = _cube_range(*bounds)
    else:
        required = sorted({q for p in positions for q in _cube_range(
            *_bounds(p, [v + CORE for v in p], shape)
        )})
    count = 0
    for p in required:
        name = format_cube_id(p) + ".tif"
        if name not in present:
            raise ValueError(
                f"Missing RAW cube {folder / name}. Supply one layer of in-scan neighbors on every side, "
                "including corners, or use prepare-grid. Do not shrink the scan shape to the crop."
            )
        count += 1
    return count


def prepare_grid(grid, raw, scroll, box):
    """Carve a local level 0 Zarr and carry its dimensions along with the grid."""
    try:
        import zarr
    except ImportError as exc:
        raise ValueError("prepare-grid requires the zarr package (python -m pip install zarr)") from exc

    level = _level_zero(raw.resolve())
    metadata = level / ".zarray"
    snapshot = metadata.read_bytes()
    meta = json.loads(snapshot)
    shape = _source_shape(metadata, meta)
    lo, hi = box[::2], box[1::2]
    if (not scroll or len(box) != 6 or any(v < 0 or v % CORE for v in box)
            or any(a >= b for a, b in zip(lo, hi))):
        raise ValueError("expected a named scan and a nonempty absolute 128-aligned box in Z,Y,X order")
    start, stop = _bounds(lo, hi, shape)
    array = zarr.open_array(str(level), mode="r")
    if tuple(array.shape) != shape or array.dtype != np.uint8:
        raise ValueError(f"expected a 3D uint8 level 0 array at {level}")

    # Zarr can silently supply the fill value for missing chunks in an incomplete mirror.
    separator = meta.get("dimension_separator", ".")
    chunks = [range(a // c, (min(b, n) - 1) // c + 1)
              for a, b, n, c in zip(start, stop, shape, array.chunks)]
    for key in product(*chunks):
        path = level / separator.join(map(str, key))
        if not path.is_file():
            raise ValueError(f"missing level 0 source chunk {path}. Complete the RAW mirror first.")

    grid.mkdir(parents=True, exist_ok=False)
    folder = grid / "cubes_RAW"
    folder.mkdir()
    count = 0
    for p in _cube_range(start, stop):
        block = array[tuple(slice(v, min(v + CORE, n)) for v, n in zip(p, shape))]
        if block.shape != (CORE,) * 3:
            block = np.pad(block, [(0, CORE - n) for n in block.shape])
        tifffile.imwrite(folder / (format_cube_id(p) + ".tif"), block, photometric="minisblack")
        count += 1
    info = {
        "scroll": scroll, "chunk_size": CORE, "target_bbox_l0_zyx": box,
        "bbox_l0_zyx": [int(v) for pair in zip(start, stop) for v in pair],
        "source_volume_shape_zyx": shape, "sources": {"raw": str(level)},
    }
    if metadata.read_bytes() != snapshot:
        raise ValueError("Level 0 metadata changed during grid preparation. Rebuild from a stable source.")
    (grid / LEVEL_META).write_bytes(snapshot)
    (grid / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {count} RAW cubes including context in {grid}. Full level 0 shape {shape}.")
