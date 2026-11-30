"""Predict an ink probability map from a uint8 surface volume in (depth, row, column) order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path, help="21-layer uint8 NPY or multipage TIFF")
    parser.add_argument("output", type=Path, help="output float32 TIFF, probabilities in [0, 1]")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--reverse", action="store_true", help="run the reversed-depth control")
    args = parser.parse_args()
    from inkcx_accept import set_gpu
    if args.device == "cpu":
        set_gpu("cpu")
    import torch
    import readerv2_annotate as reader
    model = json.loads((ROOT / "configs/ink/readerv2_annotate.json").read_text())["model"]
    checkpoint = ROOT / model["checkpoint"]
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != model["sha256"]:
            parser.error(f"checkpoint checksum mismatch at {checkpoint}. Run git lfs pull.")
    volume = (np.load(args.volume, mmap_mode="r", allow_pickle=False) if args.volume.suffix.lower() == ".npy"
              else tifffile.imread(args.volume))
    if volume.ndim != 3 or volume.shape[0] != 21 or volume.dtype != np.uint8:
        parser.error(f"expected a uint8 (21, height, width) volume, got {volume.dtype} {volume.shape}")
    device = torch.device(args.device)
    net, _, _ = reader.F.load_model(checkpoint, device)
    net.eval()
    height, width = volume.shape[1:]
    probability = reader.predict_blocked(net, volume, 0, height, 0, width, device, args.reverse)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(args.output, probability.astype(np.float32), photometric="minisblack")


if __name__ == "__main__":
    main()
