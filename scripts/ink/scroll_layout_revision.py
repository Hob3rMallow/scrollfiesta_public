"""Publish a reversible local pose correction to a measured comparison.

The address map must be bijective on complete occupied RGB samples, stay
within one fold per sample, and leave everything outside the map untouched.
Replay reconstructs the entire parent tile digest from the revised image.
"""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import scroll_comparison as sc
import tifffile
from scan_surface_extension import crop


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(source, target, shape, fold=32768):
    if (
        source.ndim != 2
        or source.shape[1] != 2
        or source.shape != target.shape
        or not len(source)
        or any(t.dtype != np.dtype("<i4") for t in (source, target))
    ):
        raise ValueError("Expected two nonempty arrays of integer cell addresses")
    for t in (source, target):
        if np.any(t < 0) or np.any(t >= shape[::-1]):
            raise ValueError("Address outside image")
        keys = t[:, 0].astype("i8") * shape[0] + t[:, 1]
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Repeated address")
    if np.any(source[:, 0] // fold != target[:, 0] // fold):
        raise ValueError("A relocation cannot transfer coverage across a fold")


def relocate(rgb, source, target):
    """Remove the complete original footprint before testing for collisions."""
    x, y = source.T
    u, v = target.T
    moved = rgb[y, x].copy()
    if not moved[:, 0].all():
        raise ValueError("Relocation includes a blank source")
    out = rgb.copy()
    out[y, x] = 0
    if out[v, u].any():
        raise ValueError("Relocation covers another piece")
    out[v, u] = moved
    return out


def load(parent, plan):
    base = sc.read(parent)
    spec = sc.read(plan)
    address = plan.parent / "address_change.npz"
    if (
        base["schema"] != "contact-comparison-v2"
        or spec["parent"] != digest(parent)
        or spec["sheet"] != base["sheet"]
        or spec["map_sha256"] != digest(address)
    ):
        raise ValueError("Changed parent or address plan")
    with np.load(address) as z:
        source, target = z["source"], z["target"]
    validate(source, target, (base["height"], base["width"]))
    offset = 0
    seen = set()
    for i, a, b in spec["spans"]:
        if i in seen or a != offset or b <= a:
            raise ValueError("Invalid source spans")
        offset = b
        seen.add(i)
    if offset != len(source):
        raise ValueError("Missing addresses")
    return base, spec, source, target


def by_tile(addresses, width):
    """Group indices by tile origin without allocating the bounding rectangle."""
    columns = (width + sc.TILE - 1) // sc.TILE
    keys = (addresses[:, 1] // sc.TILE) * columns + addresses[:, 0] // sc.TILE
    order = keys.argsort(kind="stable")
    result = {}
    for idx in np.split(order, 1 + np.flatnonzero(np.diff(keys[order]))):
        row, col = divmod(int(keys[idx[0]]), columns)
        result[row * sc.TILE, col * sc.TILE] = idx
    return result


def stream(file, shape, source, target, expected):
    """Gather the moving samples first, so even cycles across distant tiles work."""
    checksum = hashlib.sha256()
    height, width = shape
    with tifffile.TiffFile(file) as tif:
        page = tif.pages[0]
        if (
            page.shape != (height, width, 3)
            or page.tilewidth != sc.TILE
            or page.tilelength != sc.TILE
        ):
            raise ValueError("Unexpected native format")
        erase, paint = by_tile(source, width), by_tile(target, width)
        moving = np.empty((len(source), 3), "u1")
        for (j, i), idx in erase.items():
            tile = crop(page, i, j, min(sc.TILE, width - i), min(sc.TILE, height - j))
            moving[idx] = tile[source[idx, 1] - j, source[idx, 0] - i]
        if not moving[:, 0].all():
            raise ValueError("Relocation includes a blank source")
        for tile, (_, _, j, i, _), _ in page.segments(maxworkers=5):
            rgb = tile[0, : height - j, : width - i]
            checksum.update(np.ascontiguousarray(rgb))
            if (j, i) in erase or (j, i) in paint:
                rgb = rgb.copy()
                if (j, i) in erase:
                    idx = erase.pop((j, i))
                    rgb[source[idx, 1] - j, source[idx, 0] - i] = 0
                if (j, i) in paint:
                    idx = paint.pop((j, i))
                    y, x = target[idx, 1] - j, target[idx, 0] - i
                    if rgb[y, x].any():
                        raise ValueError("Relocation covers another piece")
                    rgb[y, x] = moving[idx]
            yield j, i, rgb
        if erase or paint:
            raise ValueError("Missing native tiles")
    if checksum.hexdigest() != expected:
        raise ValueError("Changed native source")


def publish(parent, plan, native, folded):
    if (
        native.suffix != ".tif"
        or folded.suffix != ".tif"
        or native.resolve() == folded.resolve()
        or any(
            f.with_suffix(ext).exists()
            for f in (native, folded)
            for ext in (".tif", ".png", ".json")
        )
    ):
        raise ValueError("Choose unused TIFF names")
    base, spec, source, target = load(parent, plan)
    shape = base["height"], base["width"]
    previous = base["verification"]
    tmp = native.with_name("." + native.stem + "-" + uuid.uuid4().hex + ".tif")
    tiles = stream(
        parent.parent / base["tiff"],
        shape,
        source,
        target,
        previous["native_rgb_tile_sha256"],
    )
    info = {
        k: base[k]
        for k in ("height", "width", "sheet", "target", "source_pixels", "extension")
    }
    info.update(
        schema="reader-pose-revision-v1",
        parent=str(parent.resolve()),
        parent_sha256=digest(parent),
        plan=str(plan.resolve()),
        plan_sha256=digest(plan),
        moves=spec["spans"],
        moved_display=len(source),
        tiff=native.name,
        preview=native.with_suffix(".png").name,
        folded=folded.name,
    )
    meta = {
        "sheet": base["sheet"],
        "placements": native.with_suffix(".json").name,
        "layout": "Reversible reader placement revision",
    }
    with sc.selftest_scratch.scratch("pose_revision", root=native.parent) as scratch:
        sha = sc.write_pyramid(
            tmp, tmp.with_suffix(".png"), shape, tiles, scratch, meta
        )
    verification = sc.verify(tmp, shape, previous["verified_pixels"], sha)
    info["verification"] = {**previous, **verification}
    tmp.with_suffix(".json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    for ext in (".tif", ".png", ".json"):
        tmp.with_suffix(ext).replace(native.with_suffix(ext))
    sc.scaled_copy(native, downsample=4, row_width=8192, target=folded)


def replay(record):
    import check_scroll_comparison as qa

    info = sc.read(record)
    parent, plan = Path(info["parent"]), Path(info["plan"])
    base, spec, source, target = load(parent, plan)
    old = base["verification"]
    new = info["verification"]
    if (
        info["schema"] != "reader-pose-revision-v1"
        or info["parent_sha256"] != digest(parent)
        or info["plan_sha256"] != digest(plan)
        or spec["spans"] != info["moves"]
        or info["moved_display"] != len(source)
        or any(
            info[k] != base[k]
            for k in (
                "sheet",
                "width",
                "height",
                "target",
                "source_pixels",
                "extension",
            )
        )
        or {**new, "native_rgb_tile_sha256": old["native_rgb_tile_sha256"]} != old
    ):
        raise ValueError("Changed revision record")
    file = record.parent / info["tiff"]
    restored = hashlib.sha256()
    shape = info["height"], info["width"]
    for _, _, rgb in stream(file, shape, target, source, new["native_rgb_tile_sha256"]):
        restored.update(np.ascontiguousarray(rgb))
    if restored.hexdigest() != old["native_rgb_tile_sha256"]:
        raise ValueError("Cannot restore the parent pixel digest")
    wrapped = qa.verify_wrap(file, record.parent / info["folded"], 2, 8192)
    return {
        "original_sha256": restored.hexdigest(),
        "native_sha256": new["native_rgb_tile_sha256"],
        "native_pixels": shape[0] * shape[1],
        "moved_display": len(source),
        "target": base["target"],
        "folded": wrapped,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "plan", "native", "folded"):
        parser.add_argument(key, type=Path)
    publish(**vars(parser.parse_args()))
