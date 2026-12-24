"""Make native 21-layer CT and TIFXYZ blocks for a certified global close-up atlas.

Offline only. One process owns the DLL's single atlas instance. Input vertices
and signed normals are in Z,Y,X order. Sheet pixels are sampled at half-integer
centres. The XYZ node grid includes the far row and column of every window.
"""

import ctypes as C
import hashlib
import itertools
import os
import shutil
import struct
import threading
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile as tif
from global_closeup import read, require, save, sha, storage, verify


def level0(raw, registered, public, receipt):
    """Load a checked level-0 box. Missing entries have no value by default.

    A key absent from the public manifest is a legal zero only if the installed
    volume explicitly links it to a verified, all-zero fill file. Keep each
    NumPy allocation alive as long as the native pointer table is in use.
    """
    z = read(raw / "0/.zarray")
    require(
        sha(public) == receipt["public"]
        and Path(receipt["path"]).samefile(raw)
        and z["chunks"] == [128] * 3
        and z["dtype"] == "|u1"
        and z["order"] == "C"
        and not z["compressor"]
        and not z["filters"]
        and z["fill_value"] == 0
        and z["dimension_separator"] == "/",
        "Wrong CT volume",
    )
    idx = read(public)
    sizes = z["shape"]
    require(
        len(sizes) == 3 and all(1 < n < 2**24 for n in sizes),
        "Invalid scanner dimensions",
    )
    pointers = np.zeros([(n + 127) // 128 for n in sizes], dtype=np.uintp)
    box = receipt["box"]
    require(
        len(box) == 6
        and all(
            0 <= a < b <= n for a, b, n in zip(box[::2], box[1::2], pointers.shape)
        ),
        "Invalid tile box",
    )
    keys = list(itertools.product(*(range(a, b) for a, b in zip(box[::2], box[1::2]))))
    require(read(registered / "0/.zarray") == z, "Different scanner grid")
    mounted = registered.resolve().drive
    zeros = set()
    for f in (registered.parent / "empty-chunks").glob("zero-*.bin"):
        s = f.stat()
        require(
            f.resolve().drive == mounted
            and s.st_size == 128**3
            and not any(f.read_bytes()),
            "Invalid sparse tile",
        )
        zeros.add((s.st_dev, s.st_ino))
    k0 = [k for k in keys if f"0/{k[0]}/{k[1]}/{k[2]}" not in idx]
    full = [k for k in keys if f"0/{k[0]}/{k[1]}/{k[2]}" in idx]
    require(len(full) == receipt["verified"], "Changed CT manifest")
    blank = np.zeros(128**3, dtype=np.uint8)
    for k in k0:
        path = registered / (f"0/{k[0]}/{k[1]}/{k[2]}")
        s = path.stat()
        require(path.resolve().drive == mounted, "Relocated fill chunk")
        require(
            (s.st_dev, s.st_ino) in zeros and s.st_size == 128**3,
            "Unverified sparse chunk " + str(path),
        )
        pointers[k] = blank.ctypes.data
    print("Verified explicit zero chunks in the installed scanner", len(k0))
    refs = np.empty((len(full), 128**3), np.uint8)

    def load(item):
        i, k = item
        key = f"0/{k[0]}/{k[1]}/{k[2]}"
        f = raw / key
        require(
            f.resolve().drive == raw.resolve().drive and f.stat().st_size == 128**3, key
        )
        v = refs[i]
        with f.open("rb", buffering=0) as stream:
            require(stream.readinto(v) == 128**3, "Truncated CT " + key)
        require(hashlib.md5(v).hexdigest() == idx[key], key)
        live = registered / key
        require(live.resolve().drive == mounted, "Relocated scanner file")
        require(
            live.samefile(f) or hashlib.md5(live.read_bytes()).hexdigest() == idx[key],
            "Changed live CT " + key,
        )
        pointers[k] = v.ctypes.data

    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(load, enumerate(full))):
            if i % 5000 == 0:
                print("Verified scanner files", i, len(full))
    require(np.count_nonzero(pointers) == len(keys), "Missing CT footprint")
    return sizes, pointers, (refs, blank)


class Atlas:
    # The native index borrows this instance's arrays. A later index build
    # must invalidate all earlier renderers, even if the new build fails.
    _lock = threading.Lock()
    _generation = None

    def __init__(self, atlas, folder, plan, ct, library, threads=16):
        cat = read(folder / "ribbon_layout.json")
        file = folder / "stage6_repaired.vmesh"
        with file.open("rb") as f:
            header = struct.unpack("<8s4I5Q", f.read(64))
        nv, nf, px, pu, pf = header[5:]
        require(
            header[:5] == (b"VESMESH1", 1, 0x01020304, 3, 64)
            and (nv, nf) == (cat["vertices"], cat["faces"])
            and (px, pu, pf) == (64, 64 + 12 * nv, 64 + 28 * nv)
            and file.stat().st_size == pf + 12 * nf,
            "Mesh header",
        )
        self.xyz = np.memmap(file, dtype="<f4", mode="r", shape=(nv, 3), offset=px)
        self.faces = np.memmap(file, dtype="<i4", mode="r", shape=(nf, 3), offset=pf)
        self.uv = np.memmap(file, dtype="<f8", mode="r", shape=(nv, 2), offset=pu)
        n = np.memmap(
            atlas / "result/global_surface_nrm.f32",
            mode="r",
            dtype="<f4",
            shape=(nv, 3),
        )
        v = np.memmap(folder / "global_vertex.i32", mode="r", dtype="<i4")
        require(len(v) == nv and v.min() == 0 and v.max() == nv - 1, "Normal remap")
        self.normals = n[v]
        self.lib = C.CDLL(str(library.resolve(strict=True)))
        self.threads = threads
        require(
            1 <= threads <= 64
            and 0 < nv < 2**31
            and 0 < nf < 2**31
            and not np.any(v < 0),
            "Invalid renderer bounds",
        )
        ii, ptr = C.c_int, C.c_void_p
        fn = self.lib.index_atlas
        fn.argtypes = [ii] * 2 + [ptr] * 4 + [ii] * 5 + [ptr] * 3
        self.fn = self.lib.render_block
        self.fn.argtypes = [ii] * 4 + [ptr] * 4
        w = self.w = plan["source_w"]
        h = self.h = plan["source_h"]
        require(0 < w < 2**31 - 128 and 0 < h < 2**31 - 128, "Invalid sheet dimensions")
        self.heights = np.zeros((w + 127) // 128, np.int32)
        self.used = np.zeros_like(self.heights)
        self.ct = ct
        shape, table, _refs = ct
        print("Indexing native triangles", nv, nf, w, h)
        require(
            len(shape) == 3
            and table.shape == tuple((s + 127) // 128 for s in shape)
            and table.flags.c_contiguous
            and table.dtype == np.uintp,
            "Invalid scanner table",
        )
        with Atlas._lock:
            self.generation = Atlas._generation = object()
            status = fn(
                nv,
                nf,
                *[v.ctypes.data for v in (self.uv, self.faces, self.xyz, self.normals)],
                w,
                h,
                *shape,
                table.ctypes.data,
                self.heights.ctypes.data,
                self.used.ctypes.data,
            )
        require(status == 0, ("Index", status))
        print("Maximum occupied storage, GiB", self.used.sum() * 21 / 65536)

    def windows(self):
        i = 0
        while i < len(self.used):
            j = i
            h = 1
            tiles = 0
            while j < len(self.used):
                height = max(h, int(self.heights[j]))
                if j > i and (
                    (j + 1 - i) * 128 * height > 48000000
                    or tiles + int(self.used[j]) > 1300
                    or j - i >= 160
                ):
                    break
                h = height
                tiles += int(self.used[j])
                j += 1
            yield i * 128, min(j * 128, self.w), h
            i = j

    def render(self, start, end, h):
        require(
            0 <= start < end <= self.w
            and start % 128 == 0
            and (end == self.w or end % 128 == 0)
            and 1 <= h <= self.h,
            "Invalid render window",
        )
        w = end - start
        mask = np.zeros((h, w), dtype="u1")
        xyz = np.full((3, h + 1, w + 1), -1.0, dtype="<f4")
        nt = ((w + 127) // 128, (h + 127) // 128)
        stack = np.zeros((*nt, 21, 128, 128), dtype="u1")
        counts = np.zeros(nt, dtype="<i4")
        with Atlas._lock:
            require(self.generation is Atlas._generation, "Atlas replaced")
            bad = self.fn(
                start,
                w,
                h,
                self.threads,
                *[v.ctypes.data for v in (mask, xyz, stack, counts)],
            )
        require(bad == 0, ("Invalid CT or normal", start, end, h, bad))
        require(counts.sum() == np.count_nonzero(mask), "Tile accounting")
        return mask, xyz, stack, counts


def plan_index(plan):
    lut = np.full(plan["source_w"], -1, np.int32)
    for i, (x, r, y, b, n, area, tray) in enumerate(plan["piece_list"]):
        require(
            (lut[x:r] == -1).all() and n == area and x >= 0 and r <= len(lut),
            "Strip overlap",
        )
        lut[x:r] = i
    return lut


def pieces_in(mask, x0, plan, lut):
    keys = lut[x0 : x0 + mask.shape[1]]
    rows = []
    for i in np.unique(keys):
        if i < 0:
            continue
        x, r, y, b, _n, _area, _tray = plan["piece_list"][i]
        l = max(0, x - x0)
        t = min(r - x0, mask.shape[1])
        sub = mask[y:b, l:t]
        if not sub.size:
            continue
        row = np.count_nonzero(sub, axis=1)
        nz = np.flatnonzero(row)
        if not nz.size:
            continue
        col = np.flatnonzero(sub.any(axis=0))
        rows.append(
            [
                int(l + col[0]),
                int(l + col[-1] + 1),
                int(y + nz[0]),
                int(y + nz[-1] + 1),
                int(row.sum()),
                0,
                0,
            ]
        )
    require(
        sum(r[4] for r in rows) == np.count_nonzero(mask),
        ("Outside approved strips", x0),
    )
    return rows


def write_window(
    work, mesh, registered, axis, k, x0, x1, h, arrays, plan, lut, pin, writer, io
):
    vol = work / "native_layers.zarr/0"
    mask, xyz, stack, counts = arrays
    folder = work / f"blk{k:04d}"
    folder.mkdir(exist_ok=True)
    w = x1 - x0

    def image(name, im):
        p = folder / (name + ".tif")
        tif.imwrite(
            p,
            im,
            photometric="minisblack",
            metadata=None,
            compression="deflate",
            compressionargs={"level": 1},
            rowsperstrip=max(8, 262144 // (w * im.itemsize)),
            maxworkers=3,
        )
        return p.stat().st_size

    fields_to_write = {
        "cells": mask,
        "x": xyz[0],
        "y": xyz[1],
        "z": xyz[2],
        "mask": np.multiply(xyz[2] >= 0, 255, dtype=np.uint8),
    }
    images = {
        name: writer.submit(image, name, im) for name, im in fields_to_write.items()
    }
    targets = np.argwhere(counts > 0)

    def write_tiles(group):
        for x, y in group:
            p = vol / f"0.{y}.{x + x0 // 128}"
            with p.open("wb") as st:
                require(st.write(memoryview(stack[x, y])) == 21 * 128**2, "Short write")

    tasks = [io.submit(write_tiles, b) for b in np.array_split(targets, 5)]
    rows = pieces_in(mask, x0, plan, lut)
    fields = ["col0", "col1", "row0", "row1", "px_team", "px_mirror", "reflected"]
    ledger = {
        "schema": "sheet-tifxyz-ledger-v1",
        "mesh": str(mesh),
        "raw": str(registered),
        "axis": str(axis),
        "segment": str(folder),
        "uuid": folder.name,
        "window": {
            "col0": x0,
            "col1": x1,
            "full_sheet_shape_hw": [plan["source_h"], plan["source_w"]],
            "full_origin_uv": [0, 0],
        },
        "sheet_grid": {"origin_uv": [x0, 0], "shape_hw": [h, w]},
        "node_grid": {"origin_uv": [x0, 0], "shape_hw": [h + 1, w + 1]},
        "piece_fields": fields,
        "pieces": rows,
        "sheet_mask": str(folder / "cells.tif"),
        "render": {
            "num_slices": 21,
            "slice_step": 1.0,
            "flip_normals": True,
            "scale": 1,
            "group_idx": 0,
        },
    }
    lengths = {p + ".tif": job.result() for p, job in images.items()}
    for t in tasks:
        t.result()
    save(folder / "ledger.json", ledger)
    rec = {
        "pin": pin,
        "window": [x0, x1, h],
        "px": int(counts.sum()),
        "tiles": len(targets),
        "ledger": sha(folder / "ledger.json"),
        "lengths": lengths,
        "targets": (targets + [x0 // 128, 0]).tolist(),
    }
    save(folder / "verified.json", rec)
    return rec


def previous(work, k, x0, x1, h, pin):
    folder = work / f"blk{k:04d}"
    if not (folder / "verified.json").is_file():
        return
    rec = read(folder / "verified.json")
    require(
        rec["pin"] == pin
        and rec["window"] == [x0, x1, h]
        and rec["ledger"] == sha(folder / "ledger.json")
        and all((folder / p).stat().st_size == n for p, n in rec["lengths"].items()),
        "Changed block",
    )
    return rec


def finish(work, plan, lut, pin, windows):
    vol = work / "native_layers.zarr/0"
    mask_file = work / "layers_mask.tif"
    report = work / "native_layers_report.json"
    shape = [plan["source_h"], plan["source_w"]]
    measured = np.zeros(plan["pieces"], dtype=np.int64)
    blocks = []
    masks = []
    chunks = set()
    for k, (x0, x1, h) in enumerate(windows):
        rec = previous(work, k, x0, x1, h, pin)
        folder = work / f"blk{k:04d}"
        p = folder / "ledger.json"
        for l, r, y, b, n, m, f in read(p)["pieces"]:
            i = lut[l + x0]
            require(i >= 0 and i == lut[r - 1 + x0], "Bad piece")
            measured[i] += n
        for x, y in rec["targets"]:
            name = f"0.{y}.{x}"
            require(name not in chunks, "Repeated chunk")
            chunks.add(name)
        blocks.append(
            {
                "k": k,
                "col0": x0,
                "col1": x1,
                "ledger": str(p),
                "mask": str(folder / "cells.tif"),
                "mask_shape": [h, x1 - x0],
                "complete_px": rec["px"],
                "restored_px": 0,
                "depth_normalization": False,
                "restored_order": "render",
            }
        )
        masks.append(
            {
                "col0": x0,
                "shape": [h, x1 - x0],
                "path": str((folder / "cells.tif").relative_to(work)),
            }
        )
    require(
        measured.tolist() == [r[4] for r in plan["piece_list"]]
        and measured.sum() == plan["covered_px"],
        "Piece counts",
    )
    files = set()
    for f in os.scandir(vol):
        if f.name.startswith("."):
            continue
        require(f.is_file() and f.stat().st_size == 344064, "Wrong tile size " + f.name)
        files.add(f.name)
    require(files == chunks, ("CT chunk count", len(files), len(chunks)))
    save(vol.parent / ".zgroup", {"zarr_format": 2})
    save(
        vol / ".zarray",
        {
            "zarr_format": 2,
            "shape": [21, *shape],
            "chunks": [21, 128, 128],
            "dtype": "|u1",
            "order": "C",
            "compressor": None,
            "filters": None,
            "fill_value": 0,
            "dimension_separator": ".",
        },
    )
    save(
        Path(str(mask_file) + ".blocks.json"),
        {"schema": "sheet-block-mask-v1", "shape": shape, "blocks": masks},
    )
    grid = {
        "schema": "vesuvius-rawtex-grid-v1",
        "coordinate_frame": "absolute_uv",
        "origin_uv": [0.0, 0.0],
        "step_uv": [1.0, 1.0],
        "shape_hw": shape,
    }
    save(
        report,
        {
            "schema": "sheet-layers-report-v1",
            "grid": grid,
            "depth": 21,
            "offset_vox": 0,
            "step_vox": 1,
            "renderer": "global_closeup_layers",
            "manifest": pin,
            "complete_px": int(measured.sum()),
            "covered_px": int(measured.sum()),
            "restored_px": 0,
            "ledger": None,
            "zarr": str(vol),
            "mask": str(mask_file),
            "mask_storage": "blocks",
            "blocks_from": str(work),
            "blocks": blocks,
        },
    )
    completed = {
        "report": sha(report),
        "strip": sha(work / "strip.json"),
        "blocks": len(blocks),
        "tiles": len(chunks),
        "pieces": len(measured),
        "px": int(measured.sum()),
        "pin": pin,
    }
    save(work / "rendered.json", completed)
    return completed


def strip_turns(plan, report, *, z_top_to_bottom=True):
    """Choose a single reading direction even for a strip spanning multiple blocks.

    Each block's median scan direction votes with its measured surface pixels.
    Missing evidence and ties retain the original pose. No CT samples move.
    """
    from ink.block_orientation import block_evidence

    lut = plan_index(plan)
    areas = np.zeros((len(plan["piece_list"]), 3), dtype=np.int64)
    for block in report["blocks"]:
        path = Path(block["ledger"])
        ledger = read(path)
        evidence = block_evidence(path, ledger, write=False)
        for row in ledger["pieces"]:
            x = block["col0"]
            i = int(lut[x + row[0]])
            require(
                i >= 0 and i == lut[x + row[1] - 1] and row[5:] == [0, 0],
                "Invalid strip pose",
            )
            median, count = evidence[tuple(row)]
            vote = 0
            if count and median is not None and median != 0:
                vote = 1 if (median > 0) == z_top_to_bottom else 2
            areas[i, vote] += row[4]
    require(
        areas.sum(1).tolist() == [r[4] for r in plan["piece_list"]],
        "Missing orientation evidence",
    )
    return (areas[:, 2] > areas[:, 1]).tolist()


def coherent_view(info, turns):
    """Apply each residual turn to a complete fragment in annotator crop coordinates."""
    rotate = (info.get("view") or {}).get("rotate", 0)
    flips = []
    right = 0
    for f in sorted(info["fragments"], key=lambda f: f["crop"][0]):
        x, y, r, b = f["crop"]
        require(
            right <= x < r <= info["width"]
            and 0 <= y < b <= info["height"]
            and 0 <= f["piece"] < len(turns),
            "Invalid or overlapping crops",
        )
        right = r
        if turns[f["piece"]] != (rotate == 180):
            flips.append({"piece": f["piece"], "rect": f["crop"], "t": "rot180"})
    return {
        "rotate": rotate,
        "pieces": flips,
        "note": "Upright using one area-weighted scan direction per strip.",
    }


def stream(model, work, mesh, registered, axis, plan, pin, reserve):
    t = time.monotonic()
    lut = plan_index(plan)
    windows = list(model.windows())
    print("Windows", len(windows), "cells", sum((r - l) * h for l, r, h in windows))
    contract = work / "windows.json"
    if contract.exists():
        require(
            read(contract) == {"pin": pin, "blocks": list(map(list, windows))},
            "Changed renderer or block grid",
        )
    else:
        estimated = int(model.used.sum()) * 344064 + plan["covered_px"] * 16
        require(
            estimated < shutil.disk_usage(work).free - reserve * 2**30,
            "Insufficient SSD reserve",
        )
        save(contract, {"pin": pin, "blocks": windows})
    (work / "native_layers.zarr/0").mkdir(parents=True, exist_ok=True)
    done = 0
    jobs = []
    with (
        ThreadPoolExecutor(2) as bg,
        ThreadPoolExecutor(4) as writer,
        ThreadPoolExecutor(6) as io,
    ):
        for k, (x0, x1, h) in enumerate(windows):
            if len(jobs) >= 2:
                done += jobs.pop(0).result()["px"]
            prev = previous(work, k, x0, x1, h, pin)
            if prev:
                done += prev["px"]
                continue
            if k % 10 == 0 or k < 3:
                free = shutil.disk_usage(work).free / 2**30
                percent = 100.0 * done / plan["covered_px"]
                print(
                    f"{k}/{len(windows)}   {percent:.2f}%    {time.monotonic() - t:.1f}s    {free:.1f} GiB free"
                )
                require(free > reserve + 5, "Space reserve")
            arrays = model.render(x0, x1, h)
            jobs.append(
                bg.submit(
                    write_window,
                    work,
                    mesh,
                    registered,
                    axis,
                    k,
                    x0,
                    x1,
                    h,
                    arrays,
                    plan,
                    lut,
                    pin,
                    writer,
                    io,
                )
            )
            del arrays
        for j in jobs:
            done += j.result()["px"]
    require(done == plan["covered_px"], ("Wrong pixel total", done))
    return finish(work, plan, lut, pin, windows)


def verify_catalog(atlas, review, display=None):
    """Check the chart-contiguous copy against the exact fitted coordinates and faces."""
    layout = read(review / "ribbon_layout.json")
    summary = read(atlas / "result/summary.json")
    nv, nf = summary["vertices"], summary["faces"]
    require(
        layout.get("mesh_readback")
        and layout["minimum_chart_fraction"] >= 0.90
        and layout["vertices"] == nv
        and layout["faces"] == nf
        and not summary["remaining_conflicts"],
        "Unverified export",
    )
    original = atlas / "result/global_surface.vmesh"
    if display is not None:
        cert = read(display / "connected.json")
        require(
            Path(cert["contract"]["source"]).samefile(atlas)
            and cert["contract"]["inputs"][original.name] == sha(original)
            and cert["stats"]["frames"] == layout["charts"],
            "Wrong connected atlas",
        )
        original = display / "result/global_surface.vmesh"
        require(sha(original) == cert["files"][original.name], "Changed translated mesh")
    mesh = review / "stage6_repaired.vmesh"
    perm = np.memmap(review / "global_vertex.i32", dtype="<i4", mode="r")
    order = np.memmap(review / "global_face.i32", dtype="<i4", mode="r")
    for ids, n in ((perm, nv), (order, nf)):
        require(
            len(ids) == n and ids.min() == 0 and ids.max() == n - 1,
            "Invalid index range",
        )
        present = np.zeros(n, dtype=bool)
        present[ids] = True
        require(present.all(), "Not a permutation")
    require(
        original.stat().st_size == mesh.stat().st_size == 64 + 28 * nv + 12 * nf,
        "Catalog size",
    )
    with mesh.open("rb") as f, original.open("rb") as g:
        require(f.read(64) == g.read(64), "Different mesh header")
    for offset, n, m, typ, idx in [
        (64, nv, 3, "<f4", perm),
        (64 + 12 * nv, nv, 2, "<f8", perm),
        (64 + 28 * nv, nf, 3, "<i4", order),
    ]:
        a, b = [
            np.memmap(path, dtype=typ, mode="r", offset=offset, shape=(n, m))
            for path in (original, mesh)
        ]
        for i in range(0, n, 1000000):
            block = b[i : i + 1000000]
            if typ == "<i4":
                require(block.min() >= 0 and block.max() < nv, "Invalid vertex")
                block = perm[block]
            require(
                np.array_equal(block, a[idx[i : i + 1000000]]),
                "Different atlas geometry",
            )


def render(args):
    from global_closeup_compact import verify_plan
    from global_closeup_readback import check_campaign

    work = args.out.resolve()
    root = args.campaign.resolve(strict=True)
    final = read(root / "recovery.json")
    branch = Path(final["selected_campaign"]).resolve(strict=True)
    atlas = Path(final["atlas"]).resolve(strict=True)
    decision = read(branch / "result.json")
    require(
        branch.is_relative_to(root)
        and atlas.is_relative_to(branch)
        and Path(decision["atlas"]).samefile(atlas)
        and sha(branch / "result.json") == final["result_sha256"]
        and sha(atlas / "census/census.json") == final["census_sha256"],
        "Wrong campaign",
    )
    physical = read(Path(decision["source"]) / "inputs.json")["physical"]
    raw = Path(physical["raw"])
    axis = Path(physical["axis"])
    review = args.review.resolve(strict=True)
    registered = args.registered.resolve(strict=True)
    mesh = review / "stage6_repaired.vmesh"
    ledger = Path(final["review"]["ledger"])
    paths = {
        "campaign": root,
        "atlas": atlas,
        "review": review,
        "raw": raw,
        "registered": registered,
        "library": args.library,
        "public": args.public,
        "receipt": args.ct_receipt,
        "mesh": mesh,
        "ledger": ledger,
        "normals": atlas / "result/global_surface_nrm.f32",
        "axis": axis,
        "vertices": review / "global_vertex.i32",
        "faces": review / "global_face.i32",
    }
    verify(paths, work, report_only=True)
    require(
        storage.layout_reads(review).samefile(review)
        and storage.surface_reads(atlas / "result/global").parent.samefile(
            atlas / "result"
        ),
        "Unexpected storage relocation",
    )
    require(
        sha(ledger) == final["review"]["plan"]
        and not (work / "rendered.json").exists(),
        "Changed plan or completed render",
    )
    check_campaign(branch)
    from global_closeup_components import check_ledger
    require("display" in final["review"], "Replan review using connected charts before rendering")
    display = Path(final["review"]["display"]).resolve(strict=True)
    require(
        display == atlas.with_name(atlas.name + "_connected")
        and sha(display / "connected.json") == final["review"]["connected"]
        and sha(display / "result/frames.csv") == read(display / "connected.json")["files"]["frames.csv"],
        "Changed review chart placement",
    )
    verify_catalog(atlas, review, display)
    plan = read(ledger)
    require(check_ledger(display, plan) == final["review"]["occupancy"], "Changed crop coverage")
    verify_plan(read(root / "review/native.json"), plan)
    require(
        plan["covered_px"] == final["review"]["covered"]
        and plan["lines"] == final["review"]["regions_with_tray"],
        "Need all strips including tray",
    )
    bindings = {k: sha(p) for k, p in paths.items() if p.is_file()}
    bindings.update(
        driver=sha(__file__),
        recovery=sha(root / "recovery.json"),
        registered=str(registered),
        review=str(review),
    )
    allowed = read(storage.POLICY)
    reserve = max(
        t["reserve_gib"]
        for t in allowed["targets"]
        if Path(t["root"]).drive.upper() == work.drive.upper()
    )
    if not work.exists():
        work.mkdir(parents=True)
        save(work / "inputs.json", bindings)
        shutil.copyfile(ledger, work / "strip.json")
    require(
        read(work / "inputs.json") == bindings
        and sha(work / "strip.json") == sha(ledger),
        "Changed render inputs",
    )
    pin = sha(work / "inputs.json")
    ct = level0(raw, registered, args.public, read(args.ct_receipt))
    model = Atlas(atlas, review, plan, ct, args.library, args.threads)
    return stream(model, work, mesh, registered, axis, plan, pin, reserve)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in (
        "campaign",
        "review",
        "public",
        "registered",
        "ct-receipt",
        "library",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    print(render(parser.parse_args()))
