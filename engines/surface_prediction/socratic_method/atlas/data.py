"""Manifest reader and deterministic, balanced mixed batches for all learners."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

WIDE15_SHA = "f18c4efbb0de1e2576f6d3900d1e0994b0159dbddb0f3ba7305ea22724031128"
ATLAS_REV = "fabd0c5496d5584a5f4c5783ee60d471198e182f"
GRID_VAL = {"PHerc0175A", "PHerc0358", "PHerc1545", "PHerc0846A"}
GRID_TRAIN = {
    "PHerc0009B",
    "PHerc0125",
    "PHerc0175B",
    "PHerc0191",
    "PHerc0211",
    "PHerc0257",
    "PHerc0268",
    "PHerc0306B",
    "PHerc0343",
    "PHerc0483A",
    "PHerc0483B",
    "PHerc0490A",
    "PHerc0490B",
    "PHerc0800",
    "PHerc0813",
    "PHerc0826",
    "PHerc0841",
    "PHerc0846B",
    "PHerc1218",
}
HELD = GRID_VAL | {"PHerc0814", "PHerc1451", "PHerc1203", "PHerc1447", "PHerc0500P2"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"bad SHA-256 for {path}")
    return path


@dataclass(frozen=True)
class Sample:
    path: Path
    digest: str
    scroll: str
    source: str
    split: str
    origin: tuple
    wide: bool = False


def read_manifest(path):
    rows = []
    for item in json.loads(path.read_text()):
        source = item["source"]
        if source not in ("human", "native", "atlas") or item["split"] not in (
            "train",
            "val",
        ):
            raise ValueError(f"unknown row in {path}")
        if source == "atlas":
            if item["revision"] != ATLAS_REV:
                raise ValueError("ATLAS revision changed")
            if (item["scroll"] in GRID_VAL) != (item["split"] == "val"):
                raise ValueError("wrong ATLAS split")
        file = path.parent / item["file"]
        if file.parent != path.parent or file.suffix != ".npz":
            raise ValueError("invalid crop path")
        rows.append(
            Sample(
                file,
                item["sha256"],
                item["scroll"],
                source,
                item["split"],
                tuple(item["origin_zyx"]),
            )
        )
    return rows


def wide_rows(manifest, relocated_root=None):
    """Import original training rows only. The 768 telemetry rows stay out of fitting."""
    from crossres_pred.voxel.patches import load_patch_manifest

    rows = []
    for r in load_patch_manifest(checked(manifest, WIDE15_SHA)):
        if r.split != "train":
            continue
        if not r.archive_sha256 or r.array_source is not None:
            raise ValueError("expected hash-pinned F0 training archives")
        path = r.path
        if relocated_root:
            parts = path.as_posix().replace("\\", "/").split("/crossres_data/", 1)
            if len(parts) != 2:
                raise ValueError(f"cannot relocate {path}")
            path = relocated_root / parts[1]
        source = "human" if "-human-" in r.record_id else "native"
        rows.append(
            Sample(
                path, r.archive_sha256, r.scroll_id, source, r.split, r.origin_zyx, True
            )
        )
    if len(rows) != 15432 or sum(r.source == "human" for r in rows) != 6128:
        raise ValueError("wide15 training scope differs from the F0 release")
    return rows


def check_split(samples):
    originals = [r for r in samples if r.source != "atlas"]
    atlas = [r for r in samples if r.source == "atlas"]
    if {r.source for r in samples if r.split == "train"} != {
        "atlas",
        "native",
        "human",
    }:
        raise ValueError("training must include ATLAS, human and native-teacher rows")
    if any(r.scroll == "PHerc0139" for r in atlas):
        raise ValueError("PHerc0139 is reserved for replay")
    if not any(r.split == "val" for r in atlas):
        raise ValueError("no ATLAS holdout")
    train = {r.scroll for r in samples if r.split == "train"}
    if train.intersection(HELD) or train.intersection(
        r.scroll for r in atlas if r.split == "val"
    ):
        raise ValueError("held scroll used for fitting")
    if {r.digest for r in samples if r.split == "train"} & {
        r.digest for r in samples if r.split == "val"
    }:
        raise ValueError("a validation archive was reused for training")
    # Recovered replay includes a sparse, spatially separated retention check.
    for r in originals:
        if r.split != "val":
            continue
        for other in samples:
            if (
                other.split == "train"
                and r.scroll == other.scroll
                and (
                    other.source != r.source
                    or other.wide
                    or max(abs(a - b) for a, b in zip(r.origin, other.origin)) < 384
                )
            ):
                raise ValueError("replay validation overlap or missing buffer")


def corpus(root, wide=None, relocated_root=None):
    index = json.loads((root / "atlas" / "index.json").read_text())
    if (
        index["revision"] != ATLAS_REV
        or index["verified_grids"] != 14678
        or set(index["rows"]) != GRID_TRAIN | GRID_VAL
    ):
        raise ValueError("incomplete ATLAS inventory")
    rows = []
    for scroll, n in sorted(index["rows"].items()):
        group = read_manifest(root / "atlas" / scroll / "rows.json")
        if (
            not group
            or len(group) != n
            or any(r.scroll != scroll or r.source != "atlas" for r in group)
        ):
            raise ValueError(scroll)
        rows.extend(group)
    if wide:
        rows.extend(wide_rows(wide, relocated_root))
    else:
        for name in ("native", "human"):
            replay = read_manifest(root / "replay" / name / "rows.json")
            if any(r.source != name for r in replay):
                raise ValueError("unexpected replay source")
            rows.extend(replay)
    check_split(rows)
    return rows


def arrays(row):
    """128-cube CT and the central 96-cube targets. Unknown is represented by code 0."""
    with np.load(checked(row.path, row.digest), allow_pickle=False) as f:
        if row.wide:
            image = f["image"]
            if image.shape != (192,) * 3:
                raise ValueError("bad wide15 shape")
            ct = image[(slice(32, 160),) * 3]
            core = (slice(48, 144),) * 3
            target = f["target_u8"][core]
            if target.max() > 2:
                raise ValueError("bad wide15 labels")
            code = (target != 2).astype("u1")
            if row.source == "native":
                band = f["teacher_q_u8"][core]
                if not np.array_equal(code, f["target_valid_u8"][core]):
                    raise ValueError("invalid native validity")
            else:
                band = (target == 1).astype("u1") * 255
            plain = band
        else:
            ct, code, band = f["ct"], f["code"], f["band"]
            plain = f["plain"] if row.source == "atlas" else band
    if (
        ct.dtype != np.uint8
        or ct.shape != (128,) * 3
        or any(x.dtype != np.uint8 or x.shape != (96,) * 3 for x in (code, band, plain))
    ):
        raise ValueError(row.path)
    if code.max() > (3 if row.source == "atlas" else 1) or not (code > 0).any():
        raise ValueError("invalid supervision codes")
    if row.source == "human" and ((band != 0) & (band != 255)).any():
        raise ValueError("human target must be hard")
    if ((plain != band) & (code != 2)).any() or (band > plain).any():
        raise ValueError("only a between-sheet voxel can have a reduced band")
    return ct, code, plain, band


def deck(rows, rng):
    if not rows:
        raise ValueError("empty training source")
    while True:
        for i in rng.permutation(len(rows)):
            yield rows[i]


def plan(samples, stages, seed):
    """Two grid examples and one replay example per update. Cycle the original human/native ratio."""
    rng = np.random.default_rng(seed)
    train = [r for r in samples if r.split == "train"]
    atlas = deck([r for r in train if r.source == "atlas"], rng)
    old = deck([r for r in train if r.source != "atlas"], rng)
    for stage, steps in stages:
        for _ in range(steps):
            yield (
                stage,
                [
                    (next(source), int(rng.integers(16)))
                    for source in (old, atlas, atlas)
                ],
            )


def transform(x, flags):
    if flags & 8:
        x = x.swapaxes(-1, -2)
    return np.flip(x, tuple(axis for axis in range(3) if flags & (1 << axis)))


def batch(items, device):
    values = []
    for row, aug in items:
        ct, code, plain, band = arrays(row)
        values.append(tuple(transform(a, aug) for a in (ct, code, plain, band)))
    ct, code, plain, band = [
        torch.from_numpy(np.stack(v)).to(device) for v in zip(*values, strict=True)
    ]
    atlas = torch.tensor([r.source == "atlas" for r, _ in items], device=device)
    return ct, code, plain.float() / 255, band.float() / 255, atlas
