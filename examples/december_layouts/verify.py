"""Verify the December plans and replay the local geometry checks on CPU."""

import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "placement"))
sys.path.insert(0, str(HERE.parents[1] / "scripts/flatten/neural_scroll"))
import frame as fr
import local_fit
import placement
import roll_tables
from scan_policy import require_native


def check(condition, message):
    if not condition:
        raise ValueError(message)


def files(folder, record):
    pin = require_native(**record["acquisition"])
    check(pin["scroll"] == folder.name, "Different scroll")
    for name, digest in record["sha256"].items():
        check(fr.sha(folder / name) == digest, f"{folder.name}/{name} changed")
    return pin


def check_segment():
    folder = HERE / "PHerc0139"
    record = fr.read(folder / "record.json")
    pin = files(folder, record)
    segment = folder / "PHerc0139_MLP_Row08_quarter"
    meta = fr.read(segment / "meta.json")
    check(
        (meta["acquisition"], meta["volume"], meta["source_level"], meta["voxel_um"])
        == (pin["scan"], pin["volume"], 0, pin["microns"]),
        "Wrong PHerc0139 source",
    )
    check(np.array_equal(np.array(record["quarter_xywh"]) * 4, meta["parent_native_xywh"]), "Crop moved")
    check(meta["parent_native_xywh"] == record["full_xywh"], "Incorrect native extent")
    check(meta["reference_sha256"] == record["sha256"][meta["reference_image"]], "Mismatched CT")
    mask = tifffile.imread(segment / "mask.tif") > 0
    image = tifffile.imread(folder / meta["reference_image"])
    check(mask.shape == image.shape == (540, 960) and mask.sum() == meta["valid_cells"], "Support changed")
    for axis, bounds in zip("zyx", np.reshape(record["bounds"], (3, 2))):
        coord = tifffile.imread(segment / (axis + ".tif"))[mask]
        check(((coord >= bounds[0]) & (coord < bounds[1])).all(), f"Invalid {axis} coordinate")
    print(f"PHerc0139   {mask.sum():,} scanner positions on row 8 of {len(record['page']['rows'])}")


def check_models(folder, record, x, hold):
    import field
    import train
    from volume import pick_device

    device = pick_device()
    torch.set_float32_matmul_precision("highest")
    for path in placement.checkpoints(folder, record):
        expected = record[path.stem]
        model = field.load_model(path, device)
        points = x[hold if path.stem == "blocked" else x[:, 4] > 0]
        metrics = train.evaluate(model, torch.as_tensor(points, device=device))
        check(metrics["all"]["n"] == expected["count"], "Incorrect checkpoint partition")
        for key in ("median", "p90"):
            np.testing.assert_allclose(metrics["all"][key], expected[key], atol=0.01)
        np.testing.assert_allclose(metrics["nearest_placed"], expected["nearest_placed"], atol=0.0001)
        print(f"  {path.stem} median {metrics['all']['median']:.2f} voxels on {len(points):,} anchors")


def check_plan(name, solve, models):
    folder = HERE / name
    record = placement.checked(folder)
    pin = files(folder, record)
    published = fr.read(folder / "plan.json")
    plan = roll_tables.load(folder / "plan.tab", roll_tables.PLAN)
    q = plan["place"]
    material = placement.rows(folder / "material.csv")
    for key, field in [("id", "id"), ("turn", "turn"), ("parked", "parked_display"), ("rank", "rank")]:
        check(np.array_equal(q[key], placement.column(material, field)), f"Changed {field}")
    rotation = np.array([[row[k] for k in ("m00", "m01", "m10", "m11")] for row in material], float)
    rotation = rotation.reshape(-1, 2, 2)
    check(np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(2)), "Piece shape changed")
    area = placement.column(material, "area")
    use = q["parked"] == 0
    layout = record["layout"]
    share = area[use].sum() / area.sum()
    check(
        published["settled"] and published["no_turn_known"] == 0 and (q["cells"] > 0).all(), "Incomplete plan"
    )
    check(use.sum() == layout["placed"] and (~use).sum() == layout["set_aside"], "Wrong piece count")
    check(area.sum() == record["pixels"] and np.isclose(share, layout["area_placed"]), "Lost mask area")
    # The slide folds the strip to fit the screen independently of the planner's page cuts.
    check(
        published["strip_px"] == layout["width"] == plan["cut"][-1]
        and plan["cut"][0] == 0
        and (np.diff(plan["cut"]) > 0).all()
        and np.isclose(layout["width"] * pin["microns"] * 1e-6, layout["length_m"]),
        "Incorrect strip",
    )
    x, hold = placement.observations(folder, record, solve)
    fit = record["fit"]
    check(
        len(x) == fit["samples"]
        and hold.sum() == fit["holdout"]
        and (x[:, 4] > 0).sum() == fit["refit"] == fit["training"] + fit["holdout"],
        "Changed partition",
    )
    print(f"{name:11} {use.sum():,}/{len(q):,} placed, {share:.1%} of mask area, {hold.sum():,} held anchors")
    if models:
        check_models(folder, record, x, hold)

    edge = record["edge"]
    with np.load(folder / "rim.npz") as rim:
        r, t, before, after = local_fit.register(rim, edge["crop"], record["edge_axis"])
    np.testing.assert_allclose(r, edge["matrix"], atol=1e-7)
    np.testing.assert_allclose(t, edge["translation"], atol=1e-6)
    for actual, saved in ((before, edge["before"]), (after, edge["after"])):
        for key in ("count", "median", "p90"):
            np.testing.assert_allclose(actual[key], saved[key], atol=1e-5)
    w, h = edge["crop"][2:]
    model = local_fit.load_model(folder / "local.pt", w, h)
    with np.load(folder / "held.npz") as held:
        xy, truth, near = held["uv"], held["zyx"], held["edge"]
        check(set(held["piece"]) == set(edge["owners"]), "Different edge owners")
    check(local_fit.split_blocks(xy, w, h).all(), "Point outside the reserved blocks")
    predicted, prior = local_fit.predict(model, xy)
    error = np.linalg.norm(predicted - truth, axis=1)
    for key, values in [
        ("held", error),
        ("near", error[near]),
        ("baseline", np.linalg.norm(prior - truth, axis=1)),
    ]:
        expected = record["local"][key]
        check(len(values) == expected["n"], "Wrong held set")
        # The archived scores used CUDA. Allow small CPU matrix-product differences.
        np.testing.assert_allclose(
            np.percentile(values, [50, 90]), [expected["median"], expected["p90"]], atol=0.01
        )
    print(
        f"  Rim gap {before['median']:.1f} -> {after['median']:.1f} px, "
        f"local MLP median {np.median(error):.3f} voxels on {len(error):,} held nodes"
    )
    if "example" in record:
        ex = record["example"]
        check((ex["reader"], ex["patch"], ex["step"], ex["overlap"]) == ("main_p", 128, 48, 80), "Wrong reader")
        model = local_fit.load_model(folder / "piece151507.pt", ex["model_width"], ex["model_height"])
        origin = np.array(ex["display_box"][:2]) + ex["context"]
        centre = origin + np.array(ex["display_box"][2:]) / 2
        point, _ = local_fit.predict(model, centre[None])
        limits = np.array(record["bounds"]).reshape(3, 2)
        check(((point >= limits[:, 0]) & (point < limits[:, 1])).all(), "Example outside scanner box")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--solve", action="store_true", help="also solve both turn graphs from the contact equations"
    )
    p.add_argument("--viewer", action="store_true", help="also verify the offline viewer (requires Git LFS)")
    p.add_argument("--models", action="store_true", help="rescore the regional checkpoints (requires Git LFS)")
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    check_segment()
    for scroll in ("PHerc0175A", "PHerc0257"):
        check_plan(scroll, args.solve, args.models)
    if args.viewer:
        check(
            fr.sha(HERE / "Full_layouts.html")
            == "855a4862f80117bbd7cc1e4aed37f840dc25b982f061b9ded8fb3f0cd0e69ca4",
            "Missing or changed viewer. Fetch the HTML file with Git LFS.",
        )
    print("PASS")
