"""Stream a verified Global catalog directly onto the annotator's 21-plane grid.

Use installed raw, uncompressed scanner chunks. A missing measured chunk is
fatal. Only a pinned source inventory can authorize virtual Zarr fill within
its verified bounds. Keep the source and publication receipts separate.
"""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import numpy as np

from global_closeup import ROOT, require, read, save, sha
from global_closeup_components import check_ledger, check_rendered_masks
from global_closeup_layers import Atlas, stream, verify_catalog


def scanner(raw, box=None):
    """Map an installed scanner without a second in-memory copy of all its tiles."""
    raw = raw.resolve(strict=True)
    spec = read(raw/"0/.zarray")
    shape = spec["shape"]
    require(len(shape) == 3 and all(1 < n < 2**24 for n in shape)
            and spec["chunks"] == [128]*3 and spec["dtype"] == "|u1"
            and spec["fill_value"] == 0 and spec["order"] == "C"
            and spec["dimension_separator"] == "/" and not spec["compressor"]
            and not spec["filters"], "Unsupported CT grid")
    table = np.zeros(tuple((n+127)//128 for n in shape), dtype=np.uintp)
    refs = []
    stamp = hashlib.sha256((sha(raw/"0/.zarray")+str(raw)).encode())
    if box is None:
        box = [item for n in table.shape for item in (0, n)]
    require(len(box) == 6 and all(0 <= a < b <= n for a, b, n in zip(box[::2], box[1::2], table.shape)),
            "Invalid scanner bounds")

    def numeric(folder, axis):
        start, end = box[2*axis:2*axis+2]
        with os.scandir(folder) as items:
            return sorted((q for q in items if q.name.isdecimal() and start <= int(q.name) < end),
                          key=lambda q: int(q.name))

    def map_row(row):
        folder = Path(row.path)
        require(folder.resolve(strict=True).is_relative_to(raw), "Redirected scanner row")
        result = []
        for piece in numeric(folder, 2):
            key = int(folder.parent.name), int(folder.name), int(piece.name)
            stat = piece.stat(follow_symlinks=False)
            require(stat.st_size == 128**3 and not piece.is_symlink()
                    and not getattr(stat, "st_file_attributes", 0) & 1024, "Invalid CT chunk "+piece.path)
            tile = np.memmap(piece.path, mode="r", dtype=np.uint8, shape=(128,)*3)
            result.append((key, tile, (stat.st_size, stat.st_mtime_ns)))
        return result

    rows = [row for plane in numeric(raw/"0", 0) for row in numeric(plane.path, 1)]
    with ThreadPoolExecutor(8) as pool:
        for group in pool.map(map_row, rows):
            for key, tile, identity in group:
                require(not table[key], "Repeated scanner address")
                stamp.update(repr((key, identity)).encode())
                table[key] = tile.ctypes.data
                refs.append(tile)
                if len(refs) % 16384 == 0:
                    print("Mapped scanner tiles", len(refs), flush=True)
    require(refs and len(refs) == np.count_nonzero(table), "No scanner tiles")
    print("Checked installed scanner", raw, len(refs), "tiles", flush=True)
    return (shape, table, refs), dict(root=str(raw), tiles=len(refs), identity=stamp.hexdigest())


def verified_fill(raw, ct, scan, job, policies):
    """Bind an installed scanner to a census derived from the original Zarr inventory."""
    campaign = job.get("socratic_atlas")
    if not campaign:
        return scan
    require(isinstance(campaign, str) and len(campaign) == 64 and
            all(ch in "0123456789abcdef" for ch in campaign), "Invalid scanner campaign")
    record = policies/(campaign+".json")
    if not os.path.lexists(record):
        return scan
    require(record.resolve(strict=True) == record and record.is_file(), "Redirected scanner policy")
    pin = sha(record)
    policy = read(record)
    shape, table, refs = ct
    metadata = raw/"0/.zarray"
    require(policy["schema"] == "global-scanner-inventory-v1" and
            policy["campaign"] == campaign and policy["id"] == job["id"] and
            raw.resolve(strict=True) == Path(policy["root"]) == Path(scan["root"]) and
            policy["metadata"] == sha(metadata) and read(metadata)["fill_value"] == 0 and
            policy["shape"] == list(shape) and policy["identity"] == scan["identity"] and
            policy["tiles"] == scan["tiles"] == len(refs), "Changed scanner or inventory binding")
    require(len(policy["inventory"]) == 64 and all(ch in "0123456789abcdef" for ch in policy["inventory"]),
            "Invalid inventory digest")
    box = policy["box"]
    require(len(box) == 6 and all(type(i) is int for i in box) and
            all(0 <= a < b <= n for a, b, n in zip(box[::2], box[1::2], table.shape, strict=True)),
            "Invalid fill bounds")
    # Count alone cannot catch a misplaced or missing CT tile. The packed mask
    # must match all addresses in the verified source inventory, in ZYX order.
    present = table != 0
    occupancy = hashlib.sha256(np.packbits(present, bitorder="little").tobytes()).hexdigest()
    require(occupancy == policy["occupancy"] and int(present.sum()) == scan["tiles"],
            "Scanner tiles differ from source inventory")
    region = table[tuple(slice(a, b) for a, b in zip(box[::2], box[1::2]))]
    absent = region == 0
    count = int(absent.sum())
    require(count == policy["implicit"] and sha(record) == pin, "Changed implicit scan coverage")
    if count:
        # Keep the immutable shared chunk alive as long as the native pointer
        # table. Do not write to the raw store or alter any supplied chunk.
        fill = np.zeros(128**3, dtype=np.uint8)
        fill.flags.writeable = False
        refs.append(fill)
        region[absent] = fill.ctypes.data
    print("Verified sparse CT", scan["tiles"], "installed chunks,", count, "implicit zero chunks", flush=True)
    return dict(scan, sparse=dict(policy=pin, inventory=policy["inventory"], occupancy=occupancy,
                                  implicit=count, box=box, value=0))


def private_prep(target, scanner_root, library, threads=16, reserve=40):
    """Render the same native geometry as the certified strip plan, including small pieces."""
    target = target.resolve(strict=True)
    receipt = read(target/"global_closeup.json")
    job = read(target/"plan.json")
    display = Path(receipt["display"])
    atlas = Path(receipt["score"]["atlas"])
    directory = Path(job["review_dir"]).resolve(strict=True)
    require(directory.is_relative_to(target) and receipt["job_id"] == target.name == job["id"]
            and Path(job["exp"]).samefile(target), "Wrong take-in")
    mesh = directory/"stage6_repaired.vmesh"
    axis = Path(job["axis"])
    require(sha(mesh) == receipt["mesh_sha256"] and sha(axis) == job["axis_sha256"]
            and sha(display/"connected.json") == receipt["connected"]
            and sha(display/"result/frames.csv") == receipt["frames_sha256"], "Changed catalog")
    verify_catalog(atlas, directory, display)
    branch = Path(receipt["score"]["campaign"]).resolve(strict=True)
    matches = []
    for root in (branch, *branch.parents):
        if (root/"recovery.json").is_file():
            final = read(root/"recovery.json")
            if Path(final["selected_campaign"]).samefile(branch):
                matches.append((root, final))
                break
    require(len(matches) == 1, "No winning recovery receipt")
    root, final = matches[0]
    require(Path(final["atlas"]).samefile(atlas) and sha(branch/"result.json") == final["result_sha256"]
            and Path(final["review"]["display"]).samefile(display)
            and final["review"]["connected"] == receipt["connected"], "Different winning atlas")
    # The fitted and compacted plans refer to the same UV grid. Keep the
    # original complete strip ledger as input to the final reader replay.
    native = root/"review/native.json"
    strips = read(native)
    packed = Path(final["review"]["ledger"])
    reader = read(packed)
    require(sha(native) == final["review"]["source"] and sha(packed) == final["review"]["plan"]
            and check_ledger(display, strips) == final["review"]["occupancy"]
            and reader["piece_list"] == strips["piece_list"], "Different review plan")
    work = target/"ink_all"
    work.mkdir(exist_ok=True)
    require(work.resolve(strict=True) == work, "Redirected layers")
    ct, scan = scanner(scanner_root)
    scan = verified_fill(scanner_root, ct, scan, job, ROOT/"configs/global_closeup_scanners")
    proof = dict(scanner=scan, catalog=sha(target/"global_closeup.json"), ledger=sha(native),
                 normal=sha(atlas/"result/global_surface_nrm.f32"), library=sha(library),
                 axis=sha(axis), driver=sha(Path(__file__)), mesh=receipt["mesh_sha256"], connected=receipt["connected"])
    manifest = work/"native_inputs.json"
    if not manifest.exists():
        save(manifest, proof)
    require(read(manifest) == proof, "Changed native rendering inputs")
    pin = sha(manifest)
    if not (work/"strip.json").exists():
        shutil.copyfile(native, work/"strip.json")
    require(sha(work/"strip.json") == proof["ledger"], "Changed native strips")
    if not (work/"rendered.json").exists():
        model = Atlas(atlas, directory, strips, ct, library, threads)
        stream(model, work, mesh, scanner_root, axis, strips, pin, reserve)
    rendered = read(work/"rendered.json")
    report = work/"native_layers_report.json"
    require(rendered["pin"] == pin and rendered["report"] == sha(report)
            and rendered["strip"] == proof["ledger"] and rendered["px"] == strips["covered_px"]
            and rendered["pieces"] == strips["pieces"], "Incomplete layers")
    shape = [strips["source_h"], strips["source_w"]]
    windows = read(work/"windows.json")["blocks"]
    blocks = dict(bake_step=1, bake_shape_hw=shape, full_hw=shape, est_full_w=shape[1],
                  coverage_source="global_closeup_layers",
                  blocks=[dict(k=i, col0=x, col1=r) for i, (x, r, h) in enumerate(windows)])
    if not (work/"blocks.json").exists():
        save(work/"blocks.json", blocks)
    require(read(work/"blocks.json") == blocks and len(windows) == rendered["blocks"], "Changed layer windows")
    measured = check_rendered_masks(work, read(report), reader)
    print("Measured main chart coverage", measured, flush=True)
    record = dict(status="complete", blocks=len(windows), full_hw=shape, plan=str(work/"strip.json"),
                  mask_audit=measured, reader_sha256=final["review"]["plan"],
                  pieces=strips["pieces"], lines=strips["lines"], renderer="global_closeup_layers",
                  layers_report=str(report), layers_sha256=sha(report), ownership=receipt["connected"])
    path = work/"annotator_prep.json"
    if not path.exists():
        save(path, record)
    require(read(path) == record, "Private render already changed")
    print("Verified CT layers for every connected crop", rendered, flush=True)


def main(plan_path):
    sys.path.insert(0, str(ROOT/"scripts"))
    import annotator_storage as storage
    import toolchain_env as te
    _, volumes = storage.installation(ROOT)
    plan = read(plan_path)
    target = Path(plan["exp"]).resolve(strict=True)
    require(plan_path.samefile(target/"plan.json") and plan["owner"] == "global-closeup" and
            Path(plan["global_closeup"]).samefile(target/"global_closeup.json"), "Wrong native CT job")
    settings = plan["global_layers"]
    library = Path(settings["library"]).resolve(strict=True)
    raw = te.local_path(plan["raw_zarr"]).resolve(strict=True)
    require(sha(library) == settings["sha256"] and raw.samefile(settings["raw"]),
            "Changed native renderer or scanner")
    for role, path in dict(renderer=library, scanner=raw, target=target, axis=Path(plan["axis"]),
                           review=Path(plan["review_dir"]), driver=Path(__file__)).items():
        storage.require_ssd(path, volumes, role)
    policy = read(ROOT/"configs/shared_closeup_mesh_storage.json")
    reserve = max(v["reserve_gib"] for v in policy["targets"] if Path(v["root"]).drive == target.drive)
    private_prep(target, raw, library, reserve=reserve)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
