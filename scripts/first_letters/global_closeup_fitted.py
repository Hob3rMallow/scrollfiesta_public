"""Reopen a generated, measured global section export for physical joining.

A fitted reference counts pixels in the *input to this pass*. The upstream
pre-fit strip census remains available separately. Never splice the two.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from pathlib import Path
import shutil
import subprocess

import numpy as np

from global_closeup import ROOT, engine_record, read, require, save, sha, storage, twin_digest, twin_matches, verify
from global_closeup_preservation import Mesh

SCHEMA = "global-closeup-fitted-reference-v1"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def history(src, placements):
    """Recover the actual last round of each group, including growth chains."""
    members = {int(p["region"]): int(p["section"]) for p in placements}
    require(len(members) == len(placements), "Duplicate starting region")
    count = Counter(members.values())
    levels = {k: 0 for k in count}
    parent = {k: k for k in members}

    def root(a):
        while a != parent[a]:
            a = parent[a]
        return a

    used = set()
    for file, first in (("joins.csv", True), ("growth.csv", False)):
        for link in rows(src / file):
            if link["verdict"] != "merged":
                continue
            a, b = (int(link[k]) for k in ("a", "b"))
            step = 1 if first else int(link["round"])
            x, y = root(a), root(b)
            require(1 <= step <= 6 and x != y and members[a] == members[b]
                    and (step, x) not in used and (step, y) not in used, "Invalid source merge history")
            used.update(((step, x), (step, y)))
            parent[y] = x
            s = members[a]
            require(levels[s] <= step, "Out-of-order growth")
            levels[s] = step
    require(len({root(a) for a in members}) == len(count) and
            all(count[int(p["section"])] == int(p["members"]) for p in placements), "Missing growth history")
    return levels


def reference(src, dest, exe, raw, probability, threads):
    """Freeze a measured fit as a distinct campaign input. Leave its files intact."""
    src = src.resolve(strict=True)
    dest = dest.resolve()
    info = read(src / "inputs.json")
    require(info["schema"] in {"global-closeup-input-v1", "archived-global-closeup-sections-v1"}
            and not (src / "active").exists(), "Expected a completed first section fit")
    summary = read(src / "result/summary.json")
    require(summary["mesh_readback"] and not summary["remaining_conflicts"] and
            summary["regions"] == summary["regions_represented"] == info["regions"]
            and not summary["no_standalone_fit"], "Need a checked, complete fit")
    require(summary["vertices_by_support"][0] == summary["vertices"],
            "A fitted reference can only credit directly measured material")
    source = info["physical"]
    layout = storage.layout_reads(Path(source["layout"]), seed=True)
    for key, filename in (("mesh", "stage6_repaired.vmesh"), ("chart", "stage6_repaired_chart.i32"),
                          ("index", "sheet_index.json")):
        require((layout / filename).samefile(source[key]), "Different fitted source " + key)
    for k, sig in info["bindings"].items():
        require(storage.identity(Path(source[k]).stat()) == sig, "Changed input " + k)
    for k in ("regions.i32", "strips.i32"):
        require(sha(src / k) == info["derived"][k], "Changed chart or strip assignment")
    fields = dict(raw=raw, colours=probability)
    require(read(raw / "0/.zarray") == read(probability / "0/.zarray") and
            not raw.samefile(probability), "The two scans must be on the same grid")
    engine = engine_record("asm_ribbon")
    require("afgw8b" in engine["engine"] and engine["chart_min_area_within10_fraction"] >= .90 and
            sha(ROOT/engine["path"]) == engine["sha256"] and twin_matches(engine),
            "Incorrect assembly pins")
    verify(dict(source, executable=exe, reference=src, **fields), dest)
    files = ["result/global_surface" + suffix for suffix in
             (".vmesh", "_nrm.f32", "_chart.i32", "_support.u8")]
    files += ["result/sections.csv", "result/owners.csv", "result/summary.json",
              "regions.i32", "strips.i32", "qualifying_faces.u8", "coverage.csv"]
    prior = read(src/"trial_identity.json") if (src/"trial_identity.json").exists() else {}
    physical = {k: source[k] for k in ("layout", "mesh", "chart", "index", "axis", "plan", "strip")}
    physical.update(fields)
    physical["reference_info"] = src / "inputs.json"
    for k, path in fields.items():
        physical[k + "_grid"] = path / "0/.zarray"
    placements = rows(src / "placements.csv")
    levels = history(src, placements)
    require(len(placements) == info["regions"], "Missing placements")
    dest.mkdir(parents=True, exist_ok=False)
    for folder in ("active", "result", "score"):
        (dest / folder).mkdir()
    for name in files:
        a, b = src/name, dest/name
        shutil.copyfile(a, b)
        digest = sha(b)
        require(digest == sha(a) and digest == prior.get(a.name, digest), "Changed export " + name)
        physical["reference_" + a.name] = b
    with (dest/"active/placements.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, [*placements[0], "depth"])
        writer.writeheader()
        for p in placements:
            writer.writerow(dict(p, depth=levels[int(p["section"])]))
    physical["poses"] = dest / "active/placements.csv"
    shutil.copyfile(dest/"regions.i32", dest/"active/parts.i32")
    physical["ownership"] = dest / "active/parts.i32"
    report, ledger = dest/"fitted.json", dest/"ledger.json"
    subprocess.run([str(exe), "fitted-lines", str(dest), str(report), str(threads), "268435456", str(ledger)],
                   check=True)
    physical["fitted_ledger"] = ledger
    diag = read(report)
    sums = Counter()
    for item in rows(dest / "coverage.csv"):
        sums.update({k: int(v) for k, v in item.items()})
    require(diag["total"] == sums["pixels"] > 0 and
            all(diag[k] == sums[k] for k in ("tray", "pieces", "tray_pieces")), "Fitted raster mismatch")
    original = {k: diag[k] for k in ("total", "tray", "pieces", "tray_pieces")}
    original.update(tray_percent=100*diag["tray"]/diag["total"], basis=SCHEMA)
    score = dict(sheet=info["sheet"], original=original, export=dict(pixels=diag["total"],
                 connected_tray=sums["connected_tray"]), retention=dict(credited_pixels=0),
                 mesh=summary, source_scope="Occupied pixels of the complete measured input fit")
    save(dest/"score/score.json", score)
    physical["fit_score"] = dest/"score/score.json"
    paths = verify(physical, dest)
    hashes = {k: sha(paths[k]) for k in ("fitted_ledger", "strip", "index", "axis", "plan",
                                         "raw_grid", "colours_grid", "reference_info", "poses", "ownership")}
    save(dest/"inputs.json", dict(schema=SCHEMA, sheet=info["sheet"], physical=paths,
         bindings={k: storage.identity(Path(v).stat()) for k, v in paths.items() if Path(v).is_file()},
         hashes=hashes, derived=info["derived"], regions=info["regions"], charts=info["charts"],
         depth_counts=Counter(levels.values()), pins=[engine["sha256"], twin_digest(engine)],
         upstream=str(src), historical_strip_stats={k: read(source["strip"])[k] for k in
         ("covered_px", "tray_area_vox2")}, executable=sha(exe)))
    print("Checked fitted reference", diag, flush=True)


def cache(folder, info):
    path = Path(info["physical"]["fitted_ledger"])
    require(sha(path) == info["hashes"]["fitted_ledger"], "Modified fitted strips")
    with (folder/"tray.bin").open("xb") as f:
        f.write(path.read_bytes())
    save(folder/"tray.json", dict(basis=SCHEMA, sha256=sha(path), covered=read(path)["tray_area_vox2"]))


def classify(table, left, right, pixels):
    """An edge-connected island cannot jump a 16-voxel blank column gap."""
    require(len(table) and table.shape[1] == 7 and np.all(table[:, 1] > table[:, 0]) and
            np.all(table[:-1, 1] <= table[1:, 0]) and np.all(table[:, 4] > 0) and
            np.all(table[:, 4] == table[:, 5]) and np.all(table[:, 6] == (table[:, 4] < 250000)),
            "Invalid fitted strip table")
    ids = np.searchsorted(table[:, 1], left, side="right")
    require(np.all(ids < len(table)) and np.all(left >= table[ids, 0]) and np.all(right <= table[ids, 1])
            and np.all(right > left) and np.all(pixels > 0), "Island spans a blank gap")
    area = np.zeros(len(table), np.int64)
    np.add.at(area, ids, pixels)
    require(np.array_equal(area, table[:, 4]), "Strip has lost or duplicated pixels")
    return ids


def claims(folder, source, info):
    """Charge each component on the original grid, before any UV changes.

    Use the original face order even when a contact split duplicates UV
    corners. Every component is edge-connected, and therefore fits one
    source strip. Verify all triangles and reconcile every raster count.
    """
    from global_closeup_metrics import ISLAND
    require(not (folder/"excluded.i32").exists() or (folder/"excluded.i32").stat().st_size == 0,
            "A fitted reference requires face-preserving cuts")
    require(sha(folder/"tray.bin") == info["hashes"]["fitted_ledger"] == read(folder/"tray.json")["sha256"],
            "Changed fitted input")
    plan = read(folder/"tray.bin")
    table = np.asarray(plan["piece_list"], np.int64)
    islands = np.fromfile(folder/"components.bin", ISLAND)
    n = len(islands)
    require(n and (folder/"components.bin").stat().st_size == n*ISLAND.itemsize, "Incomplete components")
    with ExitStack() as stack:
        original = Mesh(stack, source/"result")
        labels = np.memmap(folder/"face_component.i32", dtype="<i4", mode="r")
        require(len(labels) == original.nf and labels.min() >= 0 and labels.max() < n, "Invalid labels")
        uv = np.memmap(source/"result/global_surface.vmesh", dtype="<f8", mode="r",
                       offset=64+12*original.nv, shape=(original.nv, 2))
        # A single face suffices to name the strip. The complete bound
        # check below rejects even one wrongly labelled remnant.
        sections = rows(source/"result/sections.csv")
        first, end = np.array([(int(s["f_begin"]), int(s["f_end"])) for s in sections], np.int64).T
        section = islands["section"]
        require(section.min() >= 0 and section.max() < len(first) and
                np.all(islands["local"] >= 0), "Invalid section or island")
        key = first[section] + islands["local"]
        require(np.all(key < end[section]) and np.array_equal(labels[key], np.arange(n)), "Different island keys")
        faces = np.memmap(source/"result/global_surface.vmesh", dtype="<i4", mode="r",
                          offset=64+28*original.nv, shape=(original.nf, 3))
        sample = uv[faces[key], 0]
        ids = classify(table, sample.min(axis=1), sample.max(axis=1), islands["pixels"].astype(np.int64))
        for start in range(0, original.nf, 2**20):
            block = slice(start, start+2**20)
            index = ids[labels[block]]
            bounds = uv[faces[block], 0]
            require(np.all(bounds >= table[index, 0, None]) and np.all(bounds <= table[index, 1, None]),
                    "Face assigned to the wrong source strip")
    with (folder/"claims.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strip", "pixels", "component", "alternatives"])
        for j in np.flatnonzero(table[ids, 6]):
            writer.writerow([ids[j], islands["pixels"][j], j, ""])
    with (folder/"availability.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strip", "covered", "mapped", "measured", "previously_credited"])
        for j in np.flatnonzero(table[:, 6]):
            writer.writerow([j, *([table[j, 4]]*3), 0])
    return dict(components=n, reference_pixels=int(table[:, 4].sum()), claims=sha(folder/"claims.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "out", "exe", "raw", "probability"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6, choices=range(1, 65))
    args = parser.parse_args()
    reference(args.source, args.out, args.exe, args.raw, args.probability, args.threads)
