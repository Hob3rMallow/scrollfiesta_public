"""Reader-only selection of smaller Global surfaces. The full mesh stays unchanged.

The native piece ledger can put thousands of disconnected triangles in one
tray rectangle. Measure and select the individual translated mesh groups,
never the containing rectangle. Rows are sampled on the original CT grid.
"""
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from global_closeup_components import LIMIT, digest, require


def rows(path):
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            yield {k: int(v) for k, v in record.items()}


def face_counts(directory, cert):
    """Count original mesh triangles per connected display group in bounded memory."""
    path = Path(cert["contract"]["source"])/"result/global_surface_component.i32"
    labels = np.fromfile(directory/"component_group.i32", dtype="<i4")
    counts = np.zeros(len(labels), np.int64)
    check = hashlib.sha256()
    require(labels.min() >= 0 and labels.max() < len(labels), "Bad group map")
    with path.open("rb") as stream:
        while data := stream.read(8 << 20):
            check.update(data)
            ids = np.frombuffer(data, dtype="<i4")
            require(ids.min() >= 0 and ids.max() < len(labels), "Bad triangle group")
            counts += np.bincount(labels[ids], minlength=len(counts))
    require(check.hexdigest() == cert["contract"]["inputs"][path.name]
            and int(counts.sum()) == cert["stats"]["faces"], "Changed source mesh labels")
    return counts


def classify(frame, piece, groups, counts, mask, minimum, *, unsampled=()):
    """Tight rectangle per group, with every sampled pixel accounted for exactly once."""
    left, right, top, bottom, total, _, tray = piece
    require(tray and mask.shape == (bottom-top, right-left)
            and np.count_nonzero(mask) == total, f"Wrong original tray mask {frame}")
    residual = mask.astype(bool, copy=True)
    for g in groups:
        x, y = g["x0"]+g["du"], g["y0"]+g["dv"]
        l, r = max(left, x), min(right, x+g["width"])
        t, b = max(top, y), min(bottom, y+g["height"])
        pixels = g["retained"]+g["bridge"]
        require(g["frame"] == frame and min(g["width"], g["height"]) > 0 and
                min(g["retained"], g["bridge"]) >= 0 and 0 <= g["group"] < len(counts),
                "Invalid group placement")
        faces = int(counts[g["group"]])
        require(faces > 0, "Empty mesh group")
        if pixels == 0:
            # A certified group between sample centres can lie outside the
            # pixel-tight crop. Preserve its full placement in the exclusion
            # ledger. Even a previously consumed sample must fail this test.
            require(g["group"] in unsampled, "Unverified unsampled group")
            if l < r and t < b:
                require(not np.any(mask[t-top:b-top, l-left:r-left]), "Sample in unsampled group")
            yield dict(frame=frame, group=g["group"], source=[x, x+g["width"], y, y+g["height"]],
                       pixels=0, faces=faces, reason="unsampled")
            continue
        require(l < r and t < b and pixels < LIMIT, "Group outside packet")
        tile = residual[t-top:b-top, l-left:r-left]
        require(np.count_nonzero(tile) == pixels, f"Wrong mask for group {g['group']}")
        xx, yy = np.flatnonzero(tile.any(axis=0)), np.flatnonzero(tile.any(axis=1))
        box = [l+int(xx[0]), l+int(xx[-1])+1, t+int(yy[0]), t+int(yy[-1])+1]
        tile[:] = False
        reason = "one_or_two_faces" if faces <= 2 else ("below_minimum" if pixels < minimum else "selected")
        yield dict(frame=frame, group=g["group"], source=box, pixels=pixels, faces=faces, reason=reason)
    require(not residual.any(), f"Orphaned pixels in frame {frame}")


def inventory(display, ledger, read_mask, minimum=1024):
    """read_mask(index) returns one original tray piece in unturned source coordinates."""
    cert = json.loads((display/"connected.json").read_bytes())
    directory = display/"result"
    for name in ["component_group.i32", "translations.csv", "frames.csv"]:
        require(digest(directory/name) == cert["files"][name], f"Changed group metadata {name}")
    require(0 < minimum < LIMIT and ledger["covered_px"] == cert["stats"]["total"], "Wrong surface")
    counts = face_counts(directory, cert)
    by_frame = defaultdict(list)
    seen = set()
    unsampled = set()
    for g in rows(directory/"translations.csv"):
        require(g["group"] not in seen, "Duplicate group placement")
        seen.add(g["group"])
        if g["retained"] == g["bridge"] == 0:
            require(0 <= g["group"] < len(counts) and counts[g["group"]] > 0, "Empty mesh group")
            unsampled.add(g["group"])
        by_frame[g["frame"]].append(g)
    require(sum(int(counts[j]) for j in unsampled) == cert["stats"].get("unsampled_faces", 0),
            "Unsampled face count differs from certified mesh")
    require(len(seen) == cert["stats"]["groups"] and len(by_frame) == len(ledger["piece_list"]),
            "Missing review frames")
    result = []
    main = ledger["main_pieces"]
    for i, (frame, piece) in enumerate(zip(rows(directory/"frames.csv"), ledger["piece_list"], strict=True)):
        require(frame["frame"] == i and frame["x0"] <= piece[0] < piece[1] <= frame["x0"]+frame["width"]
                and piece[4] == frame["retained_pixels"]+frame["bridge_pixels"] and piece[-1] == (i >= main),
                f"Invalid frame {i}")
        groups = by_frame[i]
        if i < main:
            require(len(groups) == 1 and counts[groups[0]["group"]] > 2 and piece[4] >= LIMIT,
                    f"Unexpected main group {i}")
        else:
            for g in groups:
                if g["group"] in unsampled:
                    x, y = g["x0"]+g["du"]-frame["x0"], g["y0"]+g["dv"]
                    require(0 <= x <= frame["width"]-g["width"] and
                            0 <= y <= frame["height"]-g["height"], "Unsampled group outside frame")
            result.extend(classify(i, piece, groups, counts, read_mask(i), minimum,
                                   unsampled=unsampled))
    require(len(result)+main == len(seen) and sum(r["pixels"] for r in result) == ledger["tray_area_vox2"],
            "Tray census differs from solved surface")
    return result


def pack(original, census, minimum=1024):
    """Leave every main crop unchanged. Lay out smaller groups individually in height order."""
    m = original["main_pieces"]
    pieces = list(original["piece_list"][:m])
    lines = [r for r in original["line_list"] if not r[2]]
    fragments = [r for r in original["fragment_list"] if r[0] < m]
    require(lines and original["line_list"][:len(lines)] == lines and len(fragments) == m
            and sorted(q[0] for q in fragments) == list(range(m)), "Main chart was split or moved")
    require(len({x["group"] for x in census}) == len(census), "Duplicate source group")
    selected = [x for x in census if x["reason"] == "selected"]
    selected.sort(key=lambda x: (x["source"][2]-x["source"][3], x["frame"], x["group"]))
    cap, limit = original["compact_width"], original["max_line_pixels"]
    gap, step = (int(original["params"][k]) for k in ("piece_gap_vox", "line_gap_vox"))
    widest = max(x+r-l for _, _, l, r, _, _, x in fragments)
    width = height = 0
    mapping = []
    for row in selected:
        l, r, t, b = row["source"]
        w, h, n = r-l, b-t, row["pixels"]
        require(0 < w <= cap and 0 < h and minimum <= n <= w*h <= limit
                and row["faces"] > 2 and n < LIMIT, "Unsuitable preview chart")
        x = width+gap
        if not width or x+w > cap or (x+w)*height > limit:
            y = lines[-1][0]+lines[-1][1]+step
            height, x = h, 0
            lines.append([y, h, 1])
        piece = len(pieces)
        mapping.append(dict(row, piece=piece, line=len(lines)-1))
        pieces.append([l, r, t, b, n, float(n), 1])
        fragments.append([piece, len(lines)-1, l, r, t, b, x])
        width = x+w
        widest = max(widest, width)
    discarded = sum(row["pixels"] for row in census if row["reason"] != "selected")
    area = sum(row["pixels"] for row in selected)
    require(area+discarded == original["tray_area_vox2"] and
            sum(p[4] for p in pieces)+discarded == original["covered_px"], "Surface accounting failure")
    stats = dict(minimum_pixels=minimum, minimum_faces=3, original_pixels=original["covered_px"],
                 archived_pixels=discarded, groups=dict(Counter(x["reason"] for x in census)))
    ledger = dict(original, lines=len(lines), line_list=lines, pieces=len(pieces), piece_list=pieces,
                  fragments=len(fragments), fragment_list=fragments, tray_pieces=len(selected),
                  tray_area_vox2=area, covered_px=original["covered_px"]-discarded,
                  page_h=lines[-1][0]+lines[-1][1]+original["margin"], flow_width=widest,
                  page_w=widest+2*original["margin"], review_selection=stats)
    return ledger, mapping


def select_rendered(work, display, original, report):
    """Apply Global 4 to real mask windows, including groups crossing block boundaries."""
    from global_closeup_components import rendered_masks
    require(original["connected_charts"] == digest(display/"connected.json"),
            "Different connected atlas")
    census = inventory(display, original, rendered_masks(work, report, original))
    ledger, mapping = pack(original, census)
    return ledger, mapping, [row for row in census if row["reason"] != "selected"]


def publish_selection(work, display, plan, prep):
    """Separate the full native plan and the reader derivative. Never edit the source masks."""
    from global_closeup import save
    report = Path(prep["layers_report"])
    require(report.resolve(strict=True).is_relative_to(work.resolve(strict=True))
            and digest(report) == prep["layers_sha256"], "Changed mask report")
    ledger, mapping, excluded = select_rendered(work, display, json.loads(plan.read_bytes()),
                                                json.loads(report.read_bytes()))
    dest = work/"global4"
    dest.mkdir(exist_ok=True)
    require(dest.resolve() == work.resolve()/"global4", "Unexpected review destination")
    proof = dict(full=digest(plan), ownership=ledger["connected_charts"], report=digest(report))
    for name, value in (("ledger", ledger), ("mapping", mapping), ("excluded", excluded)):
        file = dest/(name+".json")
        if not file.exists():
            save(file, value)
        require(json.loads(file.read_bytes()) == value, f"Changed Global 4 {name}")
        proof[name] = digest(file)
    return dict(prep, full_plan=str(plan), plan=str(dest/"ledger.json"), selection=proof,
                pieces=ledger["pieces"], lines=ledger["lines"])


def check_selection(prep, display, ledger):
    """Reconcile a resumed publication against both the native census and its selected groups."""
    from global_closeup_components import check_ledger
    if "selection" not in prep:
        require("review_selection" not in ledger, "Unbound Global reader selection")
        return check_ledger(display, ledger)
    proof = prep["selection"]
    folder = Path(prep["plan"]).parent
    full = Path(prep["full_plan"])
    require(digest(full) == proof["full"] and proof["report"] == prep["layers_sha256"]
            and digest(Path(prep["layers_report"])) == proof["report"]
            and ledger["connected_charts"] == proof["ownership"] == prep["ownership"]
            and digest(display/"connected.json") == proof["ownership"]
            and all(digest(folder/(k+".json")) == proof[k] for k in ("ledger", "mapping", "excluded")),
            "Global 4 review inputs changed")
    original = json.loads(full.read_bytes())
    rows = json.loads((folder/"mapping.json").read_bytes())
    excluded = json.loads((folder/"excluded.json").read_bytes())
    require(all(r["reason"] == "selected" for r in rows)
            and all(r["reason"] != "selected" for r in excluded)
            and pack(original, rows+excluded) == (ledger, rows), "Changed Global 4 coverage")
    return check_ledger(display, original)
