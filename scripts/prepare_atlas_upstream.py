"""Prepare or check the exact --upstream directory for the paired F0 and Atlas predictor.

Needs Python 3.11+ only. A fresh download includes about 2.7 GB of model weights.
Pass --f0 PATH to also fetch or verify the separate F0 checkpoint (410 MB).
Use --reuse OLD_DIR to copy matching files into a clean directory. The original stays intact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen


VILLA = "https://raw.githubusercontent.com/ScrollPrize/villa/f05d1c52784fff342df1ce7dd9d35b397fac2e0e/dinovol/"
ATLAS = "https://raw.githubusercontent.com/Qualzz/atlas-mini-h/ec22f3bf586d5ba2ee50904493a827fdf25771bf/"
TEACHER = ("https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000/resolve/"
           "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae/g256_compass_qknorm_checkpoint_step_781000.pt")
DECODER = ("https://huggingface.co/Qualzz20/atlas-mini-h/resolve/"
           "1a240d78b750c8adf9bb8129d4b42b2008f1ea8c/atlas-mini-h.safetensors")
F0 = ("https://media.githubusercontent.com/media/Hob3rMallow/socratic_method/"
      "7f86cbf8d38155b37fdd39449c6775ec50344b6c/releases/c3-f0-200k-20260907/checkpoint_f0_00200000.pt")
F0_SHA = "54db9a59cb602ff08e3dda0acc1195ad980ab05fb660332d32fb436a0d49a175"

# The frozen engine hashes the relative name and raw SHA-256 of every Python file under dinovol_2.
DINOVOL = {
    "dinovol_2/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "dinovol_2/model/__init__.py": "e273368be8f1b131afb0fb11bad31435f082d7203361478d29f08b28d58df8d7",
    "dinovol_2/model/backbone.py": "fd9b5c06c632f34b946623f219ce1c58a448fc197cdd8a5a562ff34394e4fc58",
    "dinovol_2/model/dinov2_eva.py": "1bff2553b304bb80ac8c07ad691f13c98649a2b0d5f253bc0a5778cd79e69bd6",
    "dinovol_2/model/model.py": "335efd90cd237bdbbd81d5b9ec5d818c29d5a00de11feade6d79f0586b8378c0",
    "dinovol_2/model/patch_encode_decode.py": "06c68049845ddbf8ef0afa40dc428ea4bb8f1f75a153c979e1f5e80ba9a8e367",
    "dinovol_2/model/rope.py": "3be018d30721eda4e878be477f69d97a43240f8a90e8ed8fb3fd68f6f6d66662",
    "dinovol_2/ops/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "dinovol_2/ops/channel_norm.py": "c051a9fb096d31ff5ff904697eb5812e55299198d5b9cb35c5666d2163f37022",
    "dinovol_2/ops/fp8_inference.py": "028658e7178b0d551eea8989e7509ee8ec03ee9aab2f12d355016389e954bd8e",
    "dinovol_2/ops/point_embeddings.py": "87dbf39d36e4d8c03a2e307a4228739d6841aacc6c7a488d26454669ce6f2cd6",
    "dinovol_2/ops/precision.py": "e72891e97943c9e118bb43576fb92e1d796429bdcb260328ca00eb373080998a",
    "dinovol_2/ops/selected_interpolation.py": "1e8f7f3a28a38921bcc5b9259ce852e6a7bb947e08ed89f4e22007ea52f3deca",
    "dinovol_2/training/__init__.py": "66922beb51f238a14ca26e69750705235930de69d35719daab6319cf8d098aa3",
    "dinovol_2/training/checkpoint.py": "9d24d9068cdce03cd8829d1a3fe46895da74388c0c59f9d63788b4a3ab80f1a8",
}
FILES = {
    **{name: (VILLA + name, digest) for name, digest in DINOVOL.items()},
    "model.py": (ATLAS + "model.py", "946034db917999abc24e2fb767dd9959cbcd53c6e3c61c92fdf238725516172f"),
    "atlas-mini-h.safetensors": (DECODER, "8bd96894f62fd6af829ef3940b0de93f05376683cd6f5b3b00a873624745790b"),
    "g256.pt": (TEACHER, "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def problems(root, *, f0=None, allow_missing=False):
    """Report every difference in one pass, without importing the supplied Python files."""
    seen = {p.relative_to(root).as_posix() for p in (root / "dinovol_2").rglob("*.py")}
    for name in sorted(seen - DINOVOL.keys()):
        yield f"Unexpected Python file {name}"
    required = [(root / name, name, digest) for name, (_, digest) in FILES.items()]
    if f0 is not None:
        required.append((f0, str(f0), F0_SHA))
    for path, name, expected in required:
        if not path.exists() and not path.is_symlink():
            if not allow_missing:
                yield f"Missing {name}"
        elif name in DINOVOL and name not in seen:
            yield f"Not visible under this exact name to the predictor: {name}"
        elif not path.is_file():
            yield f"Expected a regular file at {name}"
        elif sha(path) != expected:
            if name in FILES and path.suffix == ".py" and hashlib.sha256(
                path.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest() == expected:
                yield f"CRLF line endings in {name}, expected LF"
            else:
                yield f"Wrong SHA-256 for {name}, expected {expected}"


def stage(path, url, expected, local=None):
    """Publish only complete verified files. A failed download leaves no partial checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if local is not None:
        print("Copying", local, flush=True)
        source = local.open("rb")
    else:
        print("Downloading", url, flush=True)
        source = urlopen(url, timeout=120)
    with source:
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            digest = hashlib.sha256()
            with tmp:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    tmp.write(block)
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Wrong SHA-256 for {path.name} from {local or url}, expected {expected}")
            os.link(tmp.name, path)  # Fail if another process has already supplied the file.
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def prepare(root, *, reuse=None, check=False, f0=None):
    if reuse is not None and not reuse.is_dir():
        raise ValueError(f"--reuse must point to an existing directory: {reuse}")
    if f0 is not None and f0.resolve() in {(root / name).resolve() for name in FILES}:
        raise ValueError("--f0 needs its own checkpoint path")
    errors = list(problems(root, f0=f0, allow_missing=not check))
    if errors:
        raise ValueError("\n".join(errors) + "\nUse a clean destination and --reuse to keep your original files.")
    if not check:
        for name, (url, expected) in FILES.items():
            path = root / name
            if path.exists():
                continue
            local = reuse / name if reuse is not None else None
            if local is not None and name == "g256.pt" and not local.exists():
                local = reuse / TEACHER.rsplit("/", 1)[1]
            # Re-fetch mismatched sources, but report bad local weights before downloading gigabytes.
            if local is not None and (not local.is_file() or (local.suffix == ".py" and sha(local) != expected)):
                local = None
            stage(path, url, expected, local)
        if f0 is not None and not f0.exists():
            stage(f0, F0, F0_SHA)
    print(f"Verified {len(DINOVOL)} DINOvol sources, model.py and both Atlas checkpoints.")
    print(f'Use --upstream "{root}"' + (f' --f0 "{f0}"' if f0 is not None else ""))


def smoke_test(engine, root, f0, *, save_f0=False):
    """Exercise both frozen models and the selector with a fresh cache, without any scan data."""
    from itertools import product

    import numpy as np
    import tifffile

    with tempfile.TemporaryDirectory(prefix="atlas-smoke-") as work:
        temp = Path(work)
        grid, cache, output = temp / "grid", temp / "cache", temp / "output"
        raw = grid / "cubes_RAW"
        raw.mkdir(parents=True)
        info = {"scroll": "synthetic", "chunk_size": 128, "target_bbox_l0_zyx": [128, 256] * 3,
                "source_volume_shape_zyx": [384] * 3}
        (grid / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
        name = "z00128_y00128_x00128"
        z, y, x = np.ogrid[:128, :128, :128]
        phase = (y + 4 * np.sin(x / 20) + 3 * np.sin(z / 27 + x / 80)) % 19
        cube = 36 + 140 * np.exp(-((phase - 9.5) / 2.5) ** 2)
        cube += np.random.default_rng(240).normal(0, 8, cube.shape)
        cube = cube.clip(0, 255).astype("u1")
        for i, j, k in product(range(3), repeat=3):
            path = raw / f"z{i*128:05d}_y{j*128:05d}_x{k*128:05d}.tif"
            mirror = tuple(axis for axis, pos in enumerate((i, j, k)) if pos != 1)
            tifffile.imwrite(path, np.flip(cube, mirror), photometric="minisblack")
        command = [sys.executable, "-IB", engine, "run", grid, cache, output,
                   "--upstream", root, "--f0", f0, "--workers", "1"]
        if save_f0:
            command.append("--save-f0")
        subprocess.run(command, check=True)
        pred = output / "cubes_PRED"
        if json.loads((pred / "present.json").read_bytes()) != [name]:
            raise ValueError("Predictor did not publish the test cube")
        mask = tifffile.imread(pred / f"{name}.tif")
        if mask.dtype != np.uint8 or mask.shape != cube.shape or set(np.unique(mask)) != {0, 255}:
            raise ValueError("Expected a nonempty binary 128-cube from the synthetic layers")
        print("F0 and Atlas GPU inference, selection and mask export passed on a synthetic cube.")
        if save_f0:
            array = output / "f0.zarr" / "0"
            meta = json.loads((array / ".zarray").read_bytes())
            values = np.fromfile(array / "1/1/1", dtype="u1")
            if (meta["shape"] != info["source_volume_shape_zyx"] or meta["dtype"] != "|u1"
                    or values.size != cube.size or not np.any((values > 0) & (values < 255))):
                raise ValueError("Expected a full uint8 F0 probability chunk")
            print("F0 Zarr export passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory to pass as --upstream")
    parser.add_argument("--f0", type=Path, help="also fetch or verify this separate F0 checkpoint")
    parser.add_argument("--smoke-test", type=Path, metavar="ENGINE.pyz",
                        help="run the supplied predictor on a synthetic cube (requires --f0 and CUDA)")
    parser.add_argument("--save-f0", action="store_true", help="include the MLP Zarr export in --smoke-test")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", type=Path, metavar="OLD_DIR", help="reuse local weights and matching sources")
    mode.add_argument("--check", action="store_true", help="verify an existing folder offline without changing it")
    args = parser.parse_args()
    if args.smoke_test and (not args.f0 or not args.smoke_test.is_file()):
        parser.error("--smoke-test requires a built predictor archive and --f0 PATH")
    if args.save_f0 and not args.smoke_test:
        parser.error("--save-f0 requires --smoke-test when using this setup helper")
    try:
        prepare(args.directory, reuse=args.reuse, check=args.check, f0=args.f0)
        if args.smoke_test:
            smoke_test(args.smoke_test, args.directory, args.f0, save_f0=args.save_f0)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
