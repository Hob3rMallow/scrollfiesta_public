"""Materialize the two inputs used by the recorded 32-cube reconstructions."""

import itertools
import json
import os
from pathlib import Path
import shutil
import tempfile


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def link(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def cube_ids(bounds, layers):
    z0, _, y0, y1, x0, x1 = bounds
    return [
        f"z{z0 + 128 * k:05d}_y{y:05d}_x{x:05d}"
        for k in layers
        for y in range(y0, y1, 128)
        for x in range(x0, x1, 128)
    ]


def merge_repair(job, f0, target, work, priors, binary, binary_hash, recipe, threads):
    import repair_whole_volume_v1 as repair

    bounds = job["box_l0_zyx"]
    work.mkdir(exist_ok=True, parents=True)
    metadata = read(f0 / "provenance.json")
    if (
        metadata.get("checkpoint_sha256", metadata.get("checkpoint", {}).get("sha256"))
        != recipe["checkpoint_sha256"]
    ):
        raise ValueError("F0 prediction checkpoint differs from the generated job")
    owners = {}
    receipt_hashes = {}
    all_cubes = set(cube_ids(bounds, range(32)))
    for window in recipe["repair_windows"]:
        name = window["name"]
        a, b = window["layers"]
        start, end = window["core"]
        core = cube_ids(bounds, range(start, end + 1))
        if not a <= start <= end <= b or any(c in owners for c in core):
            raise ValueError(f"Invalid core ownership in repair window {name}")
        dest = work / (name + "_fixed")
        ids = cube_ids(bounds, range(a, b + 1))
        if not dest.exists():
            with tempfile.TemporaryDirectory(prefix=name + "-input-", dir=work) as temp:
                source = Path(temp)
                cubes = source / "cubes_PRED"
                cubes.mkdir()
                for c in ids:
                    link(f0 / "cubes_PRED" / (c + ".tif"), cubes / (c + ".tif"))
                write(cubes / "present.json", ids)
                write(source / "provenance.json", dict(metadata, target_cube_ids=ids))
                write(
                    source / "source_manifest.json",
                    {"chunk_size": 128, "umbilicus_yx": priors["umbilicus_yx_mid"]},
                )
                plan = repair.plan_repair(
                    source,
                    dest,
                    binary,
                    voxel_size_um=job["voxel_um"],
                    threads=threads,
                    max_work_gib=recipe["max_work_gib"],
                    binary_sha256=binary_hash,
                )
                plan["native_execution"] = {
                    "tile_side_cubes": max(plan["shape_zyx"][1:]) // 128,
                    "whole_volume": True,
                    "window": name,
                    "layers": [a, b],
                    "core_layers": [start, end],
                }
                repair.run_repair(plan)
        receipt = dest / "repair_receipt.json"
        report = read(receipt)
        if report["erased_voxels"] or report["native"]["params"] != repair.PARAMETERS:
            raise ValueError(f"Window {name} failed additive repair verification")
        receipt_hashes[name] = repair.sha256(receipt)
        owners.update((c, dest / "cubes_PRED" / (c + ".tif")) for c in core)
    if owners.keys() != all_cubes:
        raise ValueError("Core windows do not cover every cube")
    receipt = {"job": job["id"], "erased_voxels": 0, "window_receipt_sha256": receipt_hashes}
    if target.exists():
        if read(target / "repair_receipt.json") == receipt and read(
            target / "cubes_PRED/present.json"
        ) == sorted(owners):
            return
        raise ValueError(f"Existing repaired grid does not match this run: {target}")
    # Publish only after every window passes and its complete core inventory is linked.
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=target.name + "-", dir=target.parent) as temp:
        merged = Path(temp) / "merged"
        cubes = merged / "cubes_PRED"
        cubes.mkdir(parents=True)
        for c, source in sorted(owners.items()):
            link(source, cubes / (c + ".tif"))
        write(cubes / "present.json", sorted(owners))
        write(merged / "repair_receipt.json", receipt)
        merged.rename(target)


def native_scan(path):
    meta = path / "0" / ".zarray"
    if not meta.is_file():
        return False
    j = read(meta)
    return (
        j.get("dtype") == "|u1"
        and j.get("compressor") is None
        and not j.get("filters")
        and j.get("dimension_separator") == "/"
        and j.get("chunks") == [128, 128, 128]
        and j.get("order") == "C"
        and j.get("fill_value") in (0, None)
    )


def materialize_scan(raw, target, job):
    """Decode the profile plus a 128-voxel apron. Preserve global coordinates in the output Zarr."""
    import numpy as np
    import zarr

    source = raw if (raw / ".zarray").is_file() else raw / "0"
    a = zarr.open_array(str(source), mode="r")
    if list(a.shape) != job["volume_shape_l0"] or a.dtype != np.dtype("uint8"):
        raise ValueError("Raw scan shape or dtype differs from this job")
    bounds = job["box_l0_zyx"]
    receipt = {"job": job["id"], "source": str(raw), "box_l0_zyx": bounds, "apron_cubes": 1}
    if target.exists():
        if native_scan(target) and read(target / "region.json") == receipt:
            return
        raise ValueError(f"Existing render scan does not match this run: {target}")
    ranges = [
        range(max(0, lo // 128 - 1), min((size + 127) // 128, hi // 128 + 1))
        for lo, hi, size in zip(bounds[::2], bounds[1::2], a.shape)
    ]
    with tempfile.TemporaryDirectory(prefix="scan-", dir=target.parent) as temp:
        scan = Path(temp) / "raw.zarr"
        level = scan / "0"
        level.mkdir(parents=True)
        write(scan / ".zgroup", {"zarr_format": 2})
        write(
            level / ".zarray",
            {
                "zarr_format": 2,
                "shape": list(a.shape),
                "chunks": [128] * 3,
                "dtype": "|u1",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": "/",
            },
        )
        for z, y, x in itertools.product(*ranges):
            src = tuple(slice(128 * i, min(n, 128 * (i + 1))) for i, n in zip((z, y, x), a.shape))
            chunk = a[src]
            if not chunk.any():
                continue
            if chunk.shape != (128, 128, 128):
                padded = np.zeros((128, 128, 128), dtype=np.uint8)
                padded[tuple(slice(n) for n in chunk.shape)] = chunk
                chunk = padded
            out = level / str(z) / str(y) / str(x)
            out.parent.mkdir(exist_ok=True, parents=True)
            out.write_bytes(chunk.tobytes(order="C"))
        write(scan / "region.json", receipt)
        scan.rename(target)
