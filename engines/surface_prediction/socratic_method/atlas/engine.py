"""Run frozen F0 and Atlas on a RAW cube grid, then select and repair in bounded tiles.

Prediction and selection can run on different machines. The cache retains all
four binary decisions consumed by the selector. With --save-f0 it also
retains the F0 field for the MLP, separate from the selection decisions.
"""

import argparse
import hashlib
import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import tifffile
from crossres_pred.voxel.grid_inference import format_cube_id, parse_cube_id

from .data import sha
from .grid_inputs import prepare_grid, validate_inputs
from .models import PINS
from .predict_core import CORE, HALO, INNER, PairPredictor
from .recover import DEFAULT_POLICY as POLICY
from .recover import check_fields, recover
from .repair import repair

VERSION = "socratic-atlas-grid-v1"
PAIR = {
    "schema": VERSION,
    "models": PINS,
    "policy": asdict(POLICY),
    "contexts": [192, 160],
    "mirror_tta": [True, False],
    "dtype": "bfloat16",
    "chunk_size": CORE,
}
TILE = 2 * CORE
MARGIN = 32


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, writer):
    part = path.with_suffix(path.suffix + ".part")
    with part.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def _save(path, value):
    _write(path, lambda f: f.write((json.dumps(value, indent=1) + "\n").encode()))


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _origins(lo, hi, step=CORE):
    return product(*(range(int(i), int(j), step) for i, j in zip(lo, hi, strict=True)))


def _region(start, stop):
    return tuple(slice(i, j) for i, j in zip(start, stop, strict=True))


def _grid(grid, *, targets=None, save_f0=False, report=False):
    manifest = grid / "manifest.json"
    info = _json(manifest)
    if not isinstance(info, dict) or info.get("chunk_size") != CORE or not info.get("scroll"):
        raise ValueError("expected scroll and chunk_size 128 in manifest.json. Use prepare-grid.")
    box = np.array(info.get("target_bbox_l0_zyx"))
    if (
        box.shape != (6,)
        or box.dtype.kind not in "iu"
        or np.any(box % CORE)
        or np.any(box < 0)
        or np.any(box[::2] >= box[1::2])
    ):
        raise ValueError("expected a nonempty, 128-aligned target_bbox_l0_zyx in manifest.json")
    lo, hi = box[::2], box[1::2]
    identity = dict(PAIR, grid_sha256=sha(manifest))
    declared = info.get("source_volume_shape_zyx")
    count = validate_inputs(grid, info, lo, hi, targets=targets, save_f0=save_f0)
    if declared is None and "source_volume_shape_zyx" in info:
        identity["source_volume_shape_zyx"] = info["source_volume_shape_zyx"]
    if report:
        print(f"Checked {count} RAW cube paths including all in-scan neighbors.")
    return info, lo, hi, identity


def _read(grid, origin):
    path = grid / "cubes_RAW" / (format_cube_id(origin) + ".tif")
    v = tifffile.imread(path)
    if v.dtype != np.uint8 or v.shape != (CORE,) * 3:
        raise ValueError(f"expected a 128-cube uint8 RAW at {path}")
    return v


def context(grid, origin, shape, *, read=None):
    """Read all in-scan neighbors and clip partial cubes at the verified scan boundary."""
    pos = np.asarray(origin)
    lo = pos - HALO
    hi = pos + CORE + HALO
    raw = np.zeros((CORE + 2 * HALO,) * 3, "u1")
    if shape is not None:
        shape = np.asarray(shape)
        if shape.shape != (3,) or shape.dtype.kind not in "iu" or (pos >= shape).any():
            raise ValueError("target outside declared scan")
    for p in _origins(pos - CORE, pos + 2 * CORE):
        q = np.array(p)
        if shape is not None and (np.any(q < 0) or np.any(q >= shape)):
            continue
        cube = (read or _read)(grid, p)
        lower = np.maximum(lo, q)
        upper = np.minimum(hi, q + CORE)
        if shape is not None:
            upper = np.minimum(upper, shape)
        raw[_region(lower - lo, upper - lo)] = cube[_region(lower - q, upper - q)]
    return raw


def encode(s, a):
    """Preserve threshold decisions before rounding. Two bits per model."""
    s, a = check_fields(s, a, 3)
    return (
        (s >= POLICY.socratic).astype("u1")
        | ((s >= POLICY.strong).astype("u1") << 1)
        | ((a >= POLICY.atlas).astype("u1") << 2)
        | ((a >= POLICY.strong).astype("u1") << 3)
    )


def decode(flags):
    """Lower bounds representing exactly the same threshold classes."""
    if (
        flags.dtype != np.uint8
        or flags.max() > 15
        or ((flags & 3) == 2).any()
        or ((flags & 12) == 8).any()
    ):
        raise ValueError("invalid pair flags")

    def values(t):
        return np.array([0, t, 0, POLICY.strong], "f")

    return values(POLICY.socratic)[flags & 3], values(POLICY.atlas)[flags >> 2]


def _load(path, identity, name):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if meta["recipe"] != identity or meta["cube"] != name:
            raise ValueError(f"stale or misregistered pair {path}")
        flags = data["flags"]
        if (
            flags.shape != (CORE,) * 3
            or flags.dtype != np.uint8
            or _digest(flags) != meta["flags_sha256"]
        ):
            raise ValueError(f"corrupt decision cache {path}")
    return flags, meta


def _store_pair(path, flags, meta, field=None):
    arrays = {"flags": flags}
    if field is not None:
        arrays["f0_u8"] = field
    _write(
        path, lambda f: np.savez_compressed(f, metadata=json.dumps(meta), **arrays)
    )
    print("paired", meta["cube"], flush=True)


def _pairs(
    grid, cache, *, f0=None, upstream=None, targets=None, predictor=None, graphs=True,
    save_f0=False, prepared=None,
):
    """Prefetch one CT context and overlap one durable write with inference."""
    info, lo, hi, identity = prepared or _grid(grid, targets=targets, save_f0=save_f0)
    if targets is None:
        targets = _order(lo, hi)
    cache.mkdir(parents=True, exist_ok=True)
    # One run reads a fixed input snapshot. Never share this cache across
    # invocations. A fresh invocation re-hashes every target and its halo.
    read = lru_cache(maxsize=256)(_read)

    def prepare(name):
        pos = parse_cube_id(name)
        path = cache / (name + ".npz")
        raw = context(grid, pos, info.get("source_volume_shape_zyx"), read=read)
        key = _digest(raw)
        existing = None
        if path.exists():
            existing = _load(path, identity, name)
            if existing[1]["context_sha256"] != key:
                raise ValueError(f"changed RAW context for {name}")
            if existing[1]["ct_sha256"] != _digest(raw[INNER]):
                raise ValueError(f"changed RAW core for {name}")
            if save_f0 and "f0_sha256" not in existing[1]:
                raise ValueError(f"{name} has only decisions. Predict with --save-f0 in a fresh cache.")
        return path, raw, key, existing

    last_key = last_flags = last_field = None
    pending = None
    with ThreadPoolExecutor(1) as loader, ThreadPoolExecutor(1) as writer:
        next_read = loader.submit(prepare, targets[0])
        for i, name in enumerate(targets):
            path, raw, key, existing = next_read.result()
            if i + 1 < len(targets):
                next_read = loader.submit(prepare, targets[i + 1])
            field = None
            if existing is None:
                # Identical 192-cubes, including the full halo, can share a
                # prediction. A blank central core alone is never sufficient.
                if last_key == key and (not save_f0 or last_field is not None):
                    flags, field = last_flags, last_field
                else:
                    if predictor is None:
                        predictor = PairPredictor(f0, upstream, graphs=graphs)
                    s, a = predictor(raw)
                    flags = encode(s, a)
                    if save_f0:
                        # Match the float16 TIFF round trip and f0_prob_zarr's uint8 rounding.
                        field = np.rint(s.astype("f2").astype("f4") * 255).astype("u1")
                    del s, a
                    if flags.shape != (CORE,) * 3:
                        raise ValueError("model output has wrong extent")
                meta = {
                    "recipe": identity,
                    "cube": name,
                    "context_sha256": key,
                    "ct_sha256": _digest(raw[INNER]),
                    "flags_sha256": _digest(flags),
                }
                if field is not None:
                    meta["f0_sha256"] = _digest(field)
                saved = writer.submit(_store_pair, path, flags, meta, field)
            else:
                flags, meta = existing
                saved = None
            last_key, last_flags, last_field = key, flags, field
            if pending is not None:
                future, record = pending
                if future is not None:
                    future.result()
                yield record
            pending = saved, (flags, raw[INNER].copy(), meta)
        future, record = pending
        if future is not None:
            future.result()
        yield record


def predict_grid(
    grid, cache, *, f0=None, upstream=None, targets=None, predictor=None, graphs=True,
    save_f0=False,
):
    """Predict any subset of targets. Bind each resumable cube to its complete CT input."""
    for _ in _pairs(
        grid,
        cache,
        f0=f0,
        upstream=upstream,
        targets=targets,
        predictor=predictor,
        graphs=graphs,
        save_f0=save_f0,
    ):
        pass


def tiles(lo, hi):
    """A central 2x2x2 block owns its output, with 32 more voxels of votes per internal face."""
    for origin in _origins(lo, hi, TILE):
        start = np.array(origin)
        stop = np.minimum(hi, start + TILE)
        yield start, stop, np.maximum(start - MARGIN, lo), np.minimum(stop + MARGIN, hi)


def _points(left, right):
    return _origins(left // CORE * CORE, right)


def _order(lo, hi):
    """Request a tile's missing dependencies before advancing to the next tile."""
    return list(
        dict.fromkeys(
            format_cube_id(p)
            for _, _, left, right in tiles(lo, hi)
            for p in _points(left, right)
        )
    )


def _read_pair(grid, cache, identity, point, *, read=None, shape=None):
    name = format_cube_id(point)
    data, meta = _load(cache / (name + ".npz"), identity, name)
    if read is None:
        cube = _read(grid, point)
    else:
        raw = context(grid, point, shape, read=read)
        if _digest(raw) != meta["context_sha256"]:
            raise ValueError(f"RAW context changed since prediction at {name}. Use a fresh prediction cache.")
        cube = raw[INNER].copy()
    if _digest(cube) != meta["ct_sha256"]:
        raise ValueError(f"RAW changed since prediction at {name}")
    return data, cube, meta


def _window(grid, cache, identity, left, right, prior, *, read=None):
    flags = np.empty(right - left, "u1")
    ct = np.empty_like(flags)
    for point in _points(left, right):
        name = format_cube_id(point)
        data, cube, meta = (
            _read_pair(grid, cache, identity, point) if read is None else read(point)
        )
        if prior.setdefault(name, meta["flags_sha256"]) != meta["flags_sha256"]:
            raise ValueError(f"pair changed during selection at {name}")
        origin = np.array(point)
        lo = np.maximum(origin, left)
        hi = np.minimum(origin + CORE, right)
        target = _region(lo - left, hi - left)
        take = _region(lo - origin, hi - origin)
        flags[target] = data[take]
        ct[target] = cube[take]
    return flags, ct


def _export(out, name, mask, src, cuts, add, removed):
    pred = out / "cubes_PRED" / (name + ".tif")
    audit = out / "audit" / (name + ".npz")
    _write(
        pred,
        lambda f: tifffile.imwrite(
            f, mask.astype("u1") * 255, metadata=None, photometric="minisblack"
        ),
    )
    _write(
        audit,
        lambda f: np.savez_compressed(
            f, source=src, cuts=cuts, added=add, removed=removed
        ),
    )
    return {
        "sha256": sha(pred),
        "audit_sha256": sha(audit),
        "foreground": int(mask.sum()),
        "selected": int((src > 0).sum()),
        "added": int(add.sum()),
        "removed": int(removed.sum()),
    }


def _process(flags, ct, pool):
    if not flags.any():
        # Neither model voted for a single voxel in the entire padded tile.
        zero = np.zeros_like(flags, bool)
        return zero, flags, zero, zero, zero
    s, a = decode(flags)
    source, cuts, _ = recover(s, a, review="persistent", executor=pool)
    fixed, add, removed, _ = repair(
        source, cuts, (flags & 1) != 0, (flags & 4) != 0, ct
    )
    return fixed, source, cuts, add, removed


def _export_f0(cache, volume, name, expected):
    """Write a verified F0 chunk in absolute scan coordinates, including zero chunks."""
    with np.load(cache / (name + ".npz"), allow_pickle=False) as data:
        if "f0_u8" not in data.files:
            raise ValueError(f"missing F0 field at {name}")
        field = data["f0_u8"]
        if (
            field.shape != (CORE,) * 3
            or field.dtype != np.uint8
            or _digest(field) != expected
        ):
            raise ValueError(f"corrupt F0 field at {name}")
    chunk = volume.joinpath(*(str(i // CORE) for i in parse_cube_id(name)))
    chunk.parent.mkdir(parents=True, exist_ok=True)
    _write(chunk, lambda f: f.write(np.ascontiguousarray(field)))
    return expected


def _select_grid(grid, cache, output, workers, pairs=None, *, save_f0=False, prepared=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    info, lo, hi, identity = prepared or _grid(grid, save_f0=save_f0)
    if save_f0:
        shape = info["source_volume_shape_zyx"]
        volume = output / "f0.zarr" / "0"
    names = [format_cube_id(p) for p in _origins(lo, hi)]
    if pairs is None:
        for name in names:
            if not (cache / (name + ".npz")).is_file():
                raise FileNotFoundError(f"incomplete pair grid at {name}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "cubes_PRED").mkdir()
    (output / "audit").mkdir()
    records = {}
    hashes = {}
    f0_hashes = {}
    writes = deque()
    # A separate select invocation must also re-check the 32-voxel halo used during prediction.
    raw_reader = lru_cache(maxsize=256)(_read) if pairs is None else None

    @lru_cache(maxsize=96)
    def read(point, stamp):
        name = format_cube_id(point)
        if pairs is not None and name not in hashes:
            flags, cube, meta = next(pairs)
            if meta["cube"] != name or meta["recipe"] != identity:
                raise ValueError("prediction stream does not match the grid")
        else:
            flags, cube, meta = _read_pair(
                grid, cache, identity, point, read=raw_reader, shape=info.get("source_volume_shape_zyx")
            )
        if save_f0:
            # Bind each deferred write to the same CT and decisions seen by selection.
            if "f0_sha256" not in meta:
                raise ValueError(f"{name} has only decisions. Predict with --save-f0 in a fresh cache.")
            if f0_hashes.setdefault(name, meta["f0_sha256"]) != meta["f0_sha256"]:
                raise ValueError(f"F0 field changed during selection at {name}")
        return flags, cube, meta

    def acquire(point):
        # In a split job, invalidate a neighbor if its input files change.
        # A fused job owns its cache and passes the validated arrays directly.
        name = format_cube_id(point)
        if pairs is not None:
            return read(point, None)
        return read(
            point,
            (
                (cache / (name + ".npz")).stat().st_mtime_ns,
                (grid / "cubes_RAW" / (name + ".tif")).stat().st_mtime_ns,
            ),
        )

    def collect():
        name, job = writes.popleft()
        records[name] = job.result()

    def write_cube(name, *arrays):
        record = _export(output, name, *arrays)
        if save_f0:
            record["f0_sha256"] = _export_f0(cache, volume, name, f0_hashes[name])
        return record

    def export(pending):
        start, stop, left, job = pending
        arrays = job.result()
        for point in _origins(start, stop):
            name = format_cube_id(point)
            index = _region(point - left, point - left + CORE)
            if len(writes) >= 8:
                collect()
            # Give writers only the owned cores so completed tiles can be released.
            writes.append(
                (
                    name,
                    writer.submit(
                        write_cube, name, *(v[index].copy() for v in arrays)
                    ),
                )
            )
        print(
            "selected",
            format_cube_id(tuple(start)),
            len(records) + len(writes),
            "of",
            len(names),
            flush=True,
        )

    # Windows and CUDA both require a fresh interpreter for workers. Only
    # the main thread owns the models. One tile can compute while the next
    # tile's missing contexts are predicted or read from disk.
    executor = (
        ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        if workers > 1
        else nullcontext(None)
    )
    with (
        executor as pool,
        ThreadPoolExecutor(1) as compute,
        ThreadPoolExecutor(4) as writer,
    ):
        pending = None
        for start, stop, left, right in tiles(lo, hi):
            flags, ct = _window(
                grid, cache, identity, left, right, hashes, read=acquire
            )
            if pending is not None:
                export(pending)
            pending = start, stop, left, compute.submit(_process, flags, ct, pool)
        export(pending)
        while writes:
            collect()
    if sorted(records) != sorted(names):
        raise RuntimeError("partial target coverage")
    if save_f0:
        # Publish the array metadata only when all chunks have been written successfully.
        _save(volume.parent / ".zgroup", {"zarr_format": 2})
        _save(volume / ".zattrs", {"recipe": identity, "source": info, "field": "F0 probability x 255"})
        _save(volume / ".zarray", {
            "zarr_format": 2, "shape": shape, "chunks": [CORE] * 3,
            "dtype": "|u1", "compressor": None, "fill_value": 0, "order": "C",
            "filters": None, "dimension_separator": "/",
        })
    _save(output / "source_manifest.json", info)
    _save(
        output / "provenance.json",
        {
            "recipe": identity,
            "review": "persistent",
            "fixer": "trace-repair-v1",
            "tile": TILE,
            "margin": MARGIN,
            "scroll": info["scroll"],
            "box": info["target_bbox_l0_zyx"],
            "flags_sha256": hashes,
            "cubes": records,
        },
    )
    _save(output / "cubes_PRED" / "present.json", names)


def select_grid(grid, cache, output, *, workers=1, save_f0=False):
    """Select from a complete cache. Publish the index only after all writes succeed."""
    _select_grid(grid, cache, output, workers, save_f0=save_f0)


def run_grid(
    grid,
    cache,
    output,
    *,
    f0=None,
    upstream=None,
    predictor=None,
    workers=1,
    graphs=True,
    save_f0=False,
):
    """Pipeline inference and selection, reusing validated cores in memory."""
    prepared = _grid(grid, save_f0=save_f0)
    with closing(
        _pairs(
            grid, cache, f0=f0, upstream=upstream, predictor=predictor, graphs=graphs,
            save_f0=save_f0, prepared=prepared,
        )
    ) as pairs:
        _select_grid(grid, cache, output, workers, pairs, save_f0=save_f0, prepared=prepared)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    carve = sub.add_parser("prepare-grid", help="Carve target cubes and neighbors from a full local level 0 Zarr.")
    carve.add_argument("grid", type=Path, help="new grid directory")
    carve.add_argument("--raw", type=Path, required=True, help="original Zarr v2 group or its level 0 directory")
    carve.add_argument("--scroll", required=True)
    carve.add_argument("--box", nargs=6, type=int, required=True, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    check = sub.add_parser("check-grid", help="Check boundaries and RAW cube coverage without running models.")
    check.add_argument("grid", type=Path)
    check.add_argument("--save-f0", action="store_true", help="also check the MLP volume dimensions")
    check.add_argument("--targets", type=Path, help="check just the targets in this JSON array")
    pred = sub.add_parser("predict")
    select = sub.add_parser("select")
    run = sub.add_parser("run")
    for op in (pred, select, run):
        op.add_argument("grid", type=Path)
        op.add_argument("cache", type=Path)
        op.add_argument(
            "--save-f0", action="store_true",
            help="Keep F0 probabilities for the MLP. Use on run or on both predict and select.",
        )
    for op in (pred, run):
        op.add_argument("--f0", type=Path, required=True)
        op.add_argument("--upstream", type=Path, required=True)
        op.add_argument(
            "--no-graphs",
            dest="graphs",
            action="store_false",
            help="Disable CUDA graph replay.",
        )
    pred.add_argument(
        "--targets",
        type=Path,
        help="JSON array of cube IDs. Defaults to the grid target box.",
    )
    for op in (select, run):
        op.add_argument("output", type=Path)
        op.add_argument(
            "--workers",
            type=int,
            default=8,
            help="CPU processes for slice review. Set 1 for serial.",
        )
    args = vars(ap.parse_args())
    command = args.pop("command")
    try:
        if args.get("targets") is not None:
            args["targets"] = _json(args["targets"])
        if command == "check-grid":
            _grid(**args, report=True)
        else:
            {"prepare-grid": prepare_grid, "predict": predict_grid,
             "select": select_grid, "run": run_grid}[command](**args)
    except (OSError, ValueError) as exc:
        ap.exit(1, f"{command}: {exc}\n")


if __name__ == "__main__":
    main()
