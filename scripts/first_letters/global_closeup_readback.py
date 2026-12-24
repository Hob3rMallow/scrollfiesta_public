"""Reconcile earned credit against original strips, connected groups and the rendered atlas."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from global_closeup import read, require, sha
from global_closeup_compare_extensions import validate
from global_closeup_fitted import SCHEMA
from global_closeup_metrics import MAP


def seam_keys(path, labels):
    """Ignore which side was named first, but retain winding and the exact diagonal."""
    def winding(t):
        return min(t, t[1:]+t[:1], t[2:]+t[:2])
    require(path.stat().st_size % 48 == 0, "Truncated seam")
    result = Counter()
    for r in np.fromfile(path, "<i4").reshape(-1, 12).tolist():
        a, b, match = r[:3]
        require(0 <= a < len(labels) and 0 <= b < len(labels) and a != b, "Invalid seam endpoints")
        ends = tuple(sorted((int(labels[a]), int(labels[b]))))
        faces = tuple(sorted((winding(tuple(r[3:6])), winding(tuple(r[6:9])))))
        result[ends, match, faces, tuple(r[9:])] += 1
    return result


def verify_intact(prior, trial):
    """Reindexing oriented faces can change representative IDs even with zero cuts."""
    before, after = (np.fromfile(p / "map.bin", MAP) for p in (prior, trial))
    n = len(before)
    require(n == len(after) > 0 and all((p / "map.bin").stat().st_size == n*MAP.itemsize
                                       for p in (prior, trial)), "Different component count")
    source, replay = (np.memmap(p.parent / "face_component.i32", dtype="<i4", mode="r")
                      for p in (prior, trial))
    require(len(source) == len(replay) == read(trial / "score.json")["mesh"]["original_faces"],
            "Different face count")
    labels = np.full(n, -1, dtype="<i4")
    for first in range(0, len(replay), 1 << 22):
        batch = slice(first, first+(1 << 22))
        a, b = source[batch], replay[batch]
        require(min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) < n, "Unknown face owner")
        labels[b] = a
    require(labels.min() >= 0 and len(np.unique(labels)) == n, "Components merged or split")
    for first in range(0, len(replay), 1 << 22):
        batch = slice(first, first+(1 << 22))
        require(np.array_equal(labels[replay[batch]], source[batch]), "Face changed ownership")
    aligned = before[labels]
    for field in ("pose", "mixed", "depth"):
        require(np.array_equal(aligned[field], after[field]), "Different intact placement " + field)
    for field in ("root", "frame"):
        a, b = aligned[field], after[field]
        # Every old class corresponds to exactly one new class and vice versa.
        require(min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) < n, "Invalid component class")
        lookup = np.empty(n, dtype="<i4")
        lookup[a] = b
        require(np.array_equal(lookup[a], b), "Split intact " + field)
        lookup[b] = a
        require(np.array_equal(lookup[b], a), "Merged intact " + field)
    require(seam_keys(prior / "joints.bin", range(n)) == seam_keys(trial / "joints.bin", labels),
            "Intact replay changed physical seams")


def replay_claims(atlas, mapping, eligible, totals, fitted):
    """Each original claim can match just the first eligible connected destination."""
    roots = mapping["root"].tolist()
    seen, spent = set(), Counter()
    with (atlas.parent / "claims.csv").open() as claims, (atlas / "result/recoveries.csv").open() as rows:
        next(claims)
        next(rows)
        for line in claims:
            strip, pixels, *options = map(int, line.replace(",", " ").split())
            require(strip in totals and pixels > 0 and options and min(options) >= 0
                    and max(options) < len(roots), "Invalid original claim")
            if fitted:
                require(len(options) == 1 and options[0] not in seen, "Repeated fitted island")
                seen.add(options[0])
            spent[strip] += pixels
            for part in options:
                if roots[part] in eligible:
                    entry = next(rows, "")
                    require(entry and list(map(int, entry.split(","))) == [strip, roots[part], pixels],
                            "Wrong or missing connected assignment")
                    break
        require(next(rows, None) is None, "Excess recovery records")
    require(all(spent[i] <= n and (not fitted or spent[i] == n) for i, n in totals.items()),
            "Source strip claim count mismatch")


def reconcile(source, atlas, score):
    info = read(source / "inputs.json")
    key = "fitted_ledger" if info["schema"] == SCHEMA else "strip"
    original = Path(info["physical"][key])
    require(sha(original) == info["hashes"][key], "Changed original strips")
    ledger = read(original)
    area, small = (ledger["piece_fields"].index(k) for k in ("covered_px", "tray"))
    table = ledger["piece_list"]
    totals = {i: row[area] for i, row in enumerate(table) if row[small]}
    total = sum(row[area] for row in table)
    tray = sum(totals.values())
    require(0 < total == ledger["covered_px"] == score["original"]["total"]
            and tray == ledger["tray_area_vox2"] == score["original"]["tray"], "Different original population")
    by_strip, by_group = Counter(), Counter()
    with (atlas / "result/recoveries.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            strip, group, pixels = map(int, (r["strip_index"], r["component"], r["credited_pixels"]))
            require(pixels > 0 and strip in totals, "Unexpected credit")
            by_strip[strip] += pixels
            by_group[group] += pixels
    require(all(by_strip[i] <= p for i, p in totals.items()), "Overcredited strip")
    n = main = small_pixels = 0
    eligible_groups = set()
    mapping = np.fromfile(atlas / "map.bin", MAP)
    require(len(mapping) and len(mapping)*MAP.itemsize == (atlas / "map.bin").stat().st_size
            and 0 <= mapping["depth"].min() <= mapping["depth"].max() <= 6, "Bad placement history")
    roots = set(map(int, np.unique(mapping["root"])))
    with (atlas / "result/components.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            group = int(r["component"])
            size = min(int(r["preserved_pixels"]), int(r["rerasterized_pixels"]))
            eligible = size >= 250000 and int(r["mixed"]) >= 2
            amount = by_group.pop(group, 0)
            require(group in roots and int(r["qualified"]) == int(eligible)
                    and amount == int(r["credited_pixels"])
                    and (key != "fitted_ledger" or amount <= int(r["preserved_pixels"]))
                    and (not amount or eligible), "Wrong group or disconnected credit")
            roots.remove(group)
            n += 1
            main += size >= 250000
            if size < 250000:
                small_pixels += int(r["rerasterized_pixels"])
            if eligible:
                eligible_groups.add(group)
    replay_claims(atlas, mapping, eligible_groups, totals, key == "fitted_ledger")
    qualified = len(eligible_groups)
    gain = sum(by_strip.values())
    remaining = tray - gain
    export, retention = score["export"], score["retention"]
    require(not roots and not by_group and qualified == export["qualifying_components"]
            and main == export["main_components"] and small_pixels == export["connected_tray"]
            and gain == retention["credited_pixels"] == export["credited_pixels"]
            and remaining == retention["remaining_original_tray_pixels"]
            and abs(100*remaining/total - retention["tray_percent"]) < 1e-7, "Unreconciled score")
    packed = export["render_strips"]
    require(packed["total"] == export["retained_pixels"] + export["bridge_pixels"],
            "Rendered total differs from the measured surface")
    return dict(basis=key, total=total, tray=tray, original_percent=100*tray/total, recovered=gain,
                remaining=remaining, remaining_percent=100*remaining/total,
                remaining_to_five_percent=max(0, remaining-total//20), credited_strips=len(by_strip),
                wholly_recovered_strips=sum(by_strip[i] == p for i, p in totals.items()),
                components=n, mains=main, joined_mains=qualified, maximum_depth=int(mapping["depth"].max()),
                packed_percent=100*packed["tray"]/packed["total"],
                connected_percent=100*export["connected_tray"]/export["retained_pixels"])


def check_campaign(folder):
    result = read(folder / "result.json")
    atlas = validate(folder)
    source = Path(result["source"])
    score = read(atlas / "score.json")
    require(result["score"] == score and sha(source / "inputs.json") == result["input_hash"],
            "Changed campaign inputs or score")
    return reconcile(source, atlas, score)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--campaign", required=True, type=Path)
    print(json.dumps(check_campaign(cli.parse_args().campaign), indent=2))
