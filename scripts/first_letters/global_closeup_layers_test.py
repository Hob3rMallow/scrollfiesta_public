"""Small native renderer checks. Pass the built global_closeup_layers library."""

import hashlib
import os
import struct
import tempfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import tifffile
from global_closeup import read, save, sha
from global_closeup_layers import (
    Atlas,
    coherent_view,
    level0,
    stream,
    strip_turns,
    verify_catalog,
)


def expect_failure(call):
    try:
        call()
    except (OSError, ValueError):
        return
    raise AssertionError("accepted invalid input")


def fixture(base, library):
    raw = base / "source.zarr"
    live = base / "registered.zarr"
    fill = base / "empty-chunks/zero-0.bin"
    fill.parent.mkdir()
    fill.write_bytes(bytes(128**3))
    for root in (raw, live):
        (root / "0/0/0").mkdir(parents=True)
        save(
            root / "0/.zarray",
            {
                "shape": [128, 128, 256],
                "chunks": [128] * 3,
                "order": "C",
                "dtype": "|u1",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "dimension_separator": "/",
                "zarr_format": 2,
            },
        )
    data = np.broadcast_to(
        (2 * np.arange(128, dtype=np.uint8))[:, None, None], (128,) * 3
    ).tobytes()
    first = "0/0/0/0"
    (raw / first).write_bytes(data)
    os.link(raw / first, live / first)
    public = base / "public.json"
    save(public, {first: hashlib.md5(data).hexdigest()})
    receipt = {
        "box": [0, 1, 0, 1, 0, 2],
        "path": str(raw),
        "public": sha(public),
        "verified": 1,
    }

    def load():
        return level0(raw, live, public, receipt)

    expect_failure(load)
    second = live / "0/0/0/1"
    second.write_bytes(bytes(128**3))
    expect_failure(load)
    second.unlink()
    os.link(fill, second)
    ct = load()
    assert np.count_nonzero(ct[1]) == 2
    (raw / first).write_bytes(bytes(128**3))
    expect_failure(load)
    (raw / first).write_bytes(data)
    # Corners in level-0 Z,Y,X and an exact shared diagonal. Pixel 126
    # straddles the full and explicit-fill chunks. Column 128 is a block cut.
    result = base / "result"
    cat = base / "review"
    output = base / "out"
    for folder in (cat, result, output):
        folder.mkdir()
    uv = np.array([[0, 0], [131, 0], [131, 8], [0, 8]], dtype="<f8")
    xyz = np.column_stack([np.full(4, 35.25), uv[:, 1] + 1.5, uv[:, 0] + 1]).astype(
        "<f4"
    )
    faces = np.array([[0, 1, 2], [2, 3, 0]], dtype="<i4")
    head = struct.pack("<8s4I5Q", b"VESMESH1", 1, 0x01020304, 3, 64, 4, 2, 64, 112, 176)
    order = np.array([2, 3, 0, 1], dtype="<i4")
    perm = np.array([1, 0], dtype="<i4")
    original = result / "global_surface.vmesh"
    original.write_bytes(head + xyz.tobytes() + uv.tobytes() + faces.tobytes())
    mesh = cat / "stage6_repaired.vmesh"
    mesh.write_bytes(
        head + xyz[order].tobytes() + uv[order].tobytes() + order[faces[perm]].tobytes()
    )
    np.tile(np.array([[1, 0, 0]], dtype="<f4"), (4, 1)).tofile(
        result / "global_surface_nrm.f32"
    )
    order.tofile(cat / "global_vertex.i32")
    perm.tofile(cat / "global_face.i32")
    save(
        cat / "ribbon_layout.json",
        {"vertices": 4, "faces": 2, "mesh_readback": True, "minimum_chart_fraction": 1},
    )
    save(result / "summary.json", {"vertices": 4, "faces": 2, "remaining_conflicts": 0})
    verify_catalog(base, cat)
    np.array([0, 1, 0, 3], dtype="<i4").tofile(cat / "global_vertex.i32")
    expect_failure(lambda: verify_catalog(base, cat))
    order.tofile(cat / "global_vertex.i32")
    plan = {
        "source_w": 132,
        "source_h": 9,
        "pieces": 1,
        "covered_px": 1048,
        "piece_list": [[0, 131, 0, 8, 1048, 1048, 1]],
    }
    save(output / "strip.json", plan)
    model = Atlas(base, cat, plan, ct, library, threads=2)
    left = model.render(0, 128, 9)
    right = model.render(128, 132, 9)
    assert np.array_equal(left[1][:, :, -1], right[1][:, :, 0])
    assert np.all(left[0][:8] == 255) and not left[0][8].any()
    assert np.all(left[2][0, 0, :, 0, 0] == np.arange(50, 91, 2))
    assert np.all(left[2][0, 0, :, 0, 126] == np.arange(25, 46))
    assert not right[2].any() and right[3].sum() == 24
    ct[1][0, 0, 1] = 0
    expect_failure(lambda: model.render(0, 128, 9))
    ct[1][0, 0, 1] = ct[2][1].ctypes.data
    axis = base / "axis.csv"
    axis.write_text("z,y,x\n", encoding="utf-8")
    done = stream(model, output, mesh, live, axis, plan, "test", 0)
    assert done["px"] == 1048 and done["tiles"] == 2
    assert tifffile.imread(output / "blk0000/mask.tif").shape == (10, 133)
    assert tifffile.imread(output / "blk0000/cells.tif").shape == (9, 132)
    assert read(output / "layers_mask.tif.blocks.json")["blocks"][0]["path"].endswith(
        "cells.tif"
    )
    assert read(output / "native_layers.zarr/0/.zarray")["shape"] == [21, 9, 132]
    assert strip_turns(plan, read(output / "native_layers_report.json")) == [False]
    info = {
        "view": {"rotate": 180},
        "fragments": [{"crop": [0, 0, 131, 8], "piece": 0}],
        "width": 131,
        "height": 8,
    }
    assert coherent_view(info, [False])["pieces"] == [
        {"piece": 0, "rect": [0, 0, 131, 8], "t": "rot180"}
    ]
    assert not coherent_view(info, [True])["pieces"]
    prior = model
    # Check the half-pixel support of an oblique triangle away from the origin.
    uv = np.array([[8, 1], [12, 5], [6, 6], [3, 3]], dtype="<f8")
    rotated = base / "rotated"
    rotated.mkdir()
    save(rotated / "ribbon_layout.json", {"vertices": 4, "faces": 2})
    (rotated / "stage6_repaired.vmesh").write_bytes(
        head + xyz.tobytes() + uv.tobytes() + faces.tobytes()
    )
    np.arange(4, dtype="<i4").tofile(rotated / "global_vertex.i32")
    model = Atlas(base, rotated, plan, ct, library, threads=1)
    expect_failure(lambda: prior.render(0, 132, 9))
    mask = model.render(0, 132, 9)[0]
    y, x = np.mgrid[0:9, 0:132] + 0.5
    inside = np.ones_like(mask, dtype=bool)
    for a, b in zip(uv, np.roll(uv, -1, axis=0), strict=True):
        inside &= (b[0] - a[0]) * (y - a[1]) >= (b[1] - a[1]) * (x - a[0])
    assert np.array_equal(mask != 0, inside)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "selftest"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="global_layers_") as folder:
        fixture(Path(folder), args.library)
    print("Native global layer checks passed.")
