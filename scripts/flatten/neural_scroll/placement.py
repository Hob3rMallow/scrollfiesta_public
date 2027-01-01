"""Fit the MLP from a native piece plan without a detector volume.

The plan supplies one integer per original. Add the local branch measured
along the piece to follow the same sheet across the angular seam. The
display may park a different set of pieces from the original fit mask.
"""

import argparse
import csv
import hashlib
import io
import shutil
from pathlib import Path

import contact_order
import frame as fr
import numpy as np
from scan_policy import require_native


def checked(folder):
    record = fr.read(folder / "record.json")
    pin = require_native(**record["acquisition"])
    if not record["source"].startswith(pin["scroll"] + "_") or record["direction"] not in (-1, 1):
        raise ValueError("Incorrect placement frame")
    for name in ("anchors.npz", "axis.csv", "turns.csv", "material.csv", "contacts.npz"):
        if fr.sha(folder / name) != record["sha256"][name]:
            raise ValueError(f"Changed placement input: {name}")
    return record


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def column(table, key):
    return np.array([int(row[key]) for row in table], dtype=np.int64)


def checkpoints(folder, record):
    paths = [folder / name for name in ("blocked.pt", "refit.pt")]
    for path in paths:
        if fr.sha(path) != record["checkpoints"][path.name]:
            raise ValueError(f"Missing or changed {path.name}. Fetch the checkpoints with Git LFS.")
    return paths


def array_sha(array):
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(array))
    digest = hashlib.sha256(header.getvalue())
    digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def observations(folder, record, solve=False):
    turns, material = rows(folder / "turns.csv"), rows(folder / "material.csv")
    ids = column(material, "id")
    n = len(ids)
    if (
        n != record["layout"]["total"]
        or len(np.unique(ids)) != n
        or not np.array_equal(ids, column(turns, "piece_id"))
        or not np.array_equal(column(material, "code"), np.arange(1, n + 1))
    ):
        raise ValueError("Lost or reordered originals")
    excluded = column(material, "excluded_from_fit") != 0
    if not np.array_equal(excluded, column(turns, "parked") != 0):
        raise ValueError("Changed fit mask")
    bases = column(material, "turn")
    if not np.array_equal(bases, column(turns, "new_base") - record["first_turn"]):
        raise ValueError("Wrong turn origin")
    with np.load(folder / "anchors.npz") as data:
        piece = data["piece"].astype(np.int32)
        branch = data["branch"].astype(np.int32)
        if (
            piece.min() < 0
            or piece.max() >= n
            or not np.array_equal(np.bincount(piece), column(turns, "anchors"))
        ):
            raise ValueError("Anchor membership changed")
        rank = branch + bases[piece]
        x = np.column_stack((data["phi"], data["z"], rank, data["radius"], data["weight"])).astype("<f4")
    valid = x[:, 4] > 0
    height = record["bounds"][1] - record["bounds"][0]
    if (
        not np.isfinite(x).all()
        or rank.min() != 0
        or rank.max() != record["turns"] - 1
        or not ((x[:, 0] >= 0) & (x[:, 0] < 1)).all()
        or (x[:, 4] < 0).any()
        or (valid & (excluded[piece] | (x[:, 1] < 0) | (x[:, 1] >= height) | (x[:, 3] <= 0))).any()
    ):
        raise ValueError("Invalid scanner anchors")
    hold = (column(turns, "withheld")[piece] != 0) & valid
    for name, array in [("observations", x), ("hold", hold)]:
        if array_sha(array) != record["source_sha256"][name]:
            raise ValueError(f"{name} differs from the native fit")
    if solve:
        with np.load(folder / "contacts.npz") as data:
            edges = tuple(data[k] for k in ("a", "b", "delta", "weight"))
        if contact_order.reserved(*edges[:2], n).any():
            raise ValueError("Reserved pair in contact constraints")
        settings = record["parameters"]
        result, _ = contact_order.estimate(
            edges, piece, x, branch, n, settings["radial_spacing"], settings["radial_weight"]
        )
        mismatch = int(np.count_nonzero(result - record["first_turn"] != bases))
        if mismatch:
            raise ValueError(f"{mismatch} solved turn offsets differ from the published plan")
        print(f"{n:,} original turn offsets reproduced")
    return x, hold


def prepare(folder, root, solve=False, saved=False):
    record = checked(folder)
    models = checkpoints(folder, record) if saved else []
    x, hold = observations(folder, record, solve)
    pin = record["acquisition"]
    root.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(folder / "axis.csv", root / "axis.csv")
    fr.write(
        root / "frame.json",
        {
            "bounds": record["bounds"],
            "direction": record["direction"],
            "angles": 1536,
            "turns": record["turns"],
            "first_turn": record["first_turn"],
            "name": pin["scroll"],
            "voxel_um": pin["microns"],
            "axis_sha256": fr.sha(root / "axis.csv"),
            "acquisition": pin,
        },
    )
    fr.load(root)
    np.save(root / "observations.npy", x)
    np.save(root / "hold.npy", hold)
    inputs = {f: fr.sha(root / f) for f in ("axis.csv", "frame.json", "observations.npy", "hold.npy")}
    fr.write(
        root / "inputs.json",
        {
            "inputs": inputs,
            "acquisition": pin,
            "training_angles": 3072,
            "placement": fr.sha(folder / "record.json"),
            "holdout": "whole originals",
            "points": len(x),
            "withheld": int(hold.sum()),
            "turns": record["turns"],
        },
    )
    if models:
        (root / "fit").mkdir()
        for path in models:
            shutil.copyfile(path, root / "fit" / path.name)
        fr.write(root / "fit/fit.json", {k: record[k] for k in ("blocked", "refit", "checkpoints")})


def sample(root, device):
    """Write the same surface format that query.py reads, in native voxels."""
    import field
    import refine
    import torch
    from volume import pick_device

    import flatten

    device = pick_device(device)
    frame = fr.load(root)
    torch.set_float32_matmul_precision("highest")
    model = field.load_model(root / "fit/refit.pt", device)
    with torch.no_grad():
        z = torch.arange(0, frame.height, fr.DZ, dtype=torch.float32, device=device)
        error = (model(z * 0, z)[:, 1:] - model(z * 0 + 1, z)[:, :-1]).abs().max()
        grid = refine.predict(model, frame, device)
        if not (
            error < 0.1 and grid.amin() > 0 and grid.amax() < 65535 / 8 and grid.diff(dim=2).amax() < -3.49
        ):
            raise ValueError("Invalid fitted radii or angular seam")
        # Match the placement renderer, which stores eighth-voxel units.
        np.save(root / "fit/radii.npy", ((grid * 8).round() / 8).transpose(1, 2).contiguous().cpu().numpy())
    del grid, model
    flatten.run(root, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="directory with record.json and placement inputs")
    p.add_argument("root", type=Path, help="new output directory")
    p.add_argument("--solve", action="store_true", help="recompute and check the turn offsets first")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="write verified training inputs and stop")
    mode.add_argument("--saved", action="store_true", help="reuse the published checkpoints without training")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--steps", type=int, default=34000)
    p.add_argument("--refit", type=int, default=6000)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--no-grid", action="store_true", help="stop after saving both checkpoints")
    args = p.parse_args()
    if min(args.steps, args.refit, args.width, args.depth) < 1:
        p.error("Step counts and network dimensions must be positive")
    prepare(args.folder, args.root, args.solve, args.saved)
    if not (args.prepare_only or args.saved):
        import train

        train.run(
            args.root,
            device=args.device,
            steps=args.steps,
            refit=args.refit,
            width=args.width,
            depth=args.depth,
            batch=4096,
            rays=512,
            evidence_weight=0.0,
        )
    if not (args.prepare_only or args.no_grid):
        sample(args.root, args.device)
