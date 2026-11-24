"""Create a native annotator workspace from a 21-layer surface render and an optional ink map."""
import argparse
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image
import tifffile


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path, help="uint8 NPY or multipage TIFF in (21, height, width) order")
    parser.add_argument("workspace", type=Path, help="new workspace directory")
    parser.add_argument("--scroll", required=True, help="scroll identifier, e.g. PHerc0211")
    parser.add_argument("--map", type=Path, help="float probability TIFF from scripts/ink/predict.py")
    args = parser.parse_args()
    destination = args.workspace.resolve()
    if destination.exists():
        parser.error(f"choose a new workspace directory: {destination} already exists")
    v = (np.load(args.volume, mmap_mode="r", allow_pickle=False)
         if args.volume.suffix.lower() == ".npy" else tifffile.imread(args.volume))
    if v.ndim != 3 or v.shape[0] != 21 or not all(v.shape[1:]) or v.dtype != np.uint8:
        parser.error(f"expected a 21-layer uint8 render, got {v.shape} {v.dtype}")
    prob = tifffile.imread(args.map) if args.map else None
    if prob is not None and (prob.shape != v.shape[1:] or not np.isfinite(prob).all()
                             or prob.min() < 0 or prob.max() > 1):
        parser.error("the probability map must match the render dimensions and contain values in [0, 1]")
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/ink/readerv2_annotate.json").read_text())
    config["workspace"] = str(destination)
    config["experiment"] = str(destination.parent)
    config["ink_outs"] = str(destination / "ink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    workspace = destination.with_name(destination.name + ".partial-" + uuid.uuid4().hex)
    workspace.mkdir()
    try:
        region = workspace / "regions/render"
        region.mkdir(parents=True)
        np.save(region / "stack.npy", np.ascontiguousarray(v))
        tifffile.imwrite(region / "sheet_ct.tif", v[6:15].max(axis=0))
        Image.fromarray((v.max(axis=0) > 0).astype(np.uint8) * 255).save(region / "valid.png")
        metadata = dict(name="render", dir="regions/render", scroll=args.scroll, sheet="render",
                        width=v.shape[2], height=v.shape[1], depth=21, centre=10)
        write_json(region / "region.json", metadata)
        if prob is not None:
            maps = region / "maps"
            maps.mkdir()
            tifffile.imwrite(maps / "ink.tif", np.rint(prob * 255).astype(np.uint8))
            write_json(maps / "catalog.json", [dict(file="ink.tif", label=args.map.stem, scale="ink9um")])
        write_json(workspace / "workspace.json", dict(title=args.volume.stem, regions=[metadata]))
        write_json(workspace / "reader.json", config)
        workspace.rename(destination)
    finally:
        if workspace.exists():
            shutil.rmtree(workspace)
    print(destination / "reader.json")


if __name__ == "__main__":
    main()
