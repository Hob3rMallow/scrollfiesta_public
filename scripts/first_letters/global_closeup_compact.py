"""Pack full-resolution generated fragments into bounded annotator lines."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path
import subprocess

from global_closeup import read, require, save, sha, verify
from global_closeup_upright import check, reader


def pack_rows(p, cap, slack):
    """Reunite adjacent fragments, then group similar heights.

    Split a piece only on an existing crop boundary. Place a piece at
    most once in any line. Its fragments must remain in source order.
    """
    limit = p["max_line_pixels"]
    gap = int(p["params"]["piece_gap_vox"])
    pieces = p["piece_list"]
    groups = defaultdict(list)
    for i, _, a, b, c, d, _ in p["fragment_list"]:
        if pieces[i][-1]:
            continue
        group = groups[i]
        if group:
            x, y, u, v = group[-1]
            h = max(d, v)-min(c, u)
            area = (b-x)*h
            cost = (b-a)*(d-c) + (y-x)*(v-u)
            if y == a and b-x <= cap and area <= min(limit, cost*slack):
                a, c, d = x, min(c, u), max(d, v)
                group.pop()
        require(b-a <= cap and (b-a)*(d-c) <= limit, "Width cap excludes an input crop")
        group.append((a, b, c, d))

    lines = []
    for i in sorted(groups, key=lambda i: -max(d-c for a, b, c, d in groups[i])):
        last = -1
        for a, b, c, d in groups[i]:
            w, h = b-a, d-c
            candidates = []
            for j in range(last+1, len(lines)):
                width, height, _ = lines[j]
                after = width+gap+w
                if after <= cap and after*max(h, height) <= limit:
                    candidates.append((abs(height-h)/max(h, height), -width, j))
            if candidates:
                last = min(candidates)[2]
                width, height, cells = lines[last]
                cells.append((i, a, b, c, d))
                lines[last] = width+gap+w, max(h, height), cells
            else:
                last = next((j for j in range(last+1, len(lines)) if lines[j][1] < h), len(lines))
                lines.insert(last, (w, h, [(i, a, b, c, d)]))
    return lines


def build(p, cap):
    checked, _, _ = check(p, allow_split=True)
    n = checked["review_lines"]
    require(not p.get("layout_only"), "Need an original generated review plan")
    if not n:
        return dict(p)
    options = [pack_rows(p, cap, s) for s in (1.0, 1.15, 1.25, 1.4, 1.6, 2.0, 4.0, float("inf"))]
    def rank(rows):
        return len(rows), sum(len(r[2]) for r in rows), max(r[0] for r in rows), sum(w*h for w,h,_ in rows)
    rows = min(options, key=rank)
    if len(rows) >= n:
        return dict(p)
    lines, fragments = [], []
    gap = int(p["params"]["piece_gap_vox"])
    step = int(p["params"]["line_gap_vox"])
    widest = 0
    y = p["margin"]
    for k, (w, h, cells) in enumerate(rows):
        lines.append([y, h, 0])
        x = 0
        for i, a, b, c, d in sorted(cells):
            fragments.append([i, k, a, b, c, d, x])
            x += b-a+gap
        require(x-gap == w, "Wrong row extent")
        widest = max(widest, w)
        y += h+step
    end, height, _ = p["line_list"][n-1]
    dy = y-step-end-height
    lines.extend([y+dy, h, t] for y, h, t in p["line_list"][n:])
    for i, k, a, b, c, d, x in p["fragment_list"]:
        if k >= n:
            fragments.append([i, k+len(rows)-n, a, b, c, d, x])
            widest = max(widest, x+b-a)
    counts = defaultdict(int)
    for i, *_ in fragments:
        counts[i] += 1
    return dict(p, lines=len(lines), line_list=lines, fragments=len(fragments), fragment_list=fragments,
                split_main_pieces=sum(c > 1 for c in counts.values()), flow_width=widest,
                page_w=widest+2*p["margin"], page_h=p["page_h"]+dy, region_widths="tight",
                layout_only=True, compact_width=cap)


def build_complete(p, cap):
    """Pack the tray independently. No piece can change its tray status."""
    q = build(p, cap)
    main = sum(not row[2] for row in q["line_list"])
    lines = list(q["line_list"][:main])
    fragments = [r for r in q["fragment_list"] if r[1] < main]
    tray = [r for r in q["fragment_list"] if r[1] >= main]
    require(len(tray) == q["tray_pieces"], "Need whole tray pieces")
    gap, step = (int(q["params"][k]) for k in ("piece_gap_vox", "line_gap_vox"))
    width = height = 0
    widest = max((x + b-a for _, _, a, b, _, _, x in fragments), default=0)
    for i, _, a, b, c, d, _ in sorted(tray, key=lambda r: r[4]-r[5]):
        w, h = b-a, d-c
        x = width + gap
        if not width or x+w > cap or (x+w)*height > p["max_line_pixels"]:
            require(w <= cap and w*h <= p["max_line_pixels"], "Tray piece exceeds line budget")
            y = q["line_list"][main][0] if not width else lines[-1][0] + height + step
            height, x = h, 0
            lines.append([y, h, 1])
        fragments.append([i, len(lines)-1, a, b, c, d, x])
        width = x+w
        widest = max(widest, width)
    require(widest <= cap, "Main line exceeds width cap")
    return dict(q, line_list=lines, lines=len(lines), fragment_list=fragments,
                page_h=lines[-1][0]+lines[-1][1]+p["margin"], page_w=widest+2*p["margin"],
                flow_width=widest, layout_only=True, compact_width=cap, compact_tray=True)


def verify_plan(p, q):
    """Map each native interval exactly once, even after removing a wrap."""
    prior, _, _ = check(p, allow_split=True)
    require(all(p[key] == q[key] for key in ("piece_list", "piece_fields", "line_fields", "fragment_fields",
            "params", "source_w", "source_h", "max_line_pixels", "pieces", "main_pieces", "tray_pieces",
            "main_area_vox2", "tray_area_vox2", "covered_px", "margin"))
            and not q.get("piece_turns") and not q.get("fragment_turns") and
            len(q["line_list"]) == q["lines"] and len(q["fragment_list"]) == q["fragments"],
            "Changed source or coverage")
    sources = defaultdict(list)
    for i, k, a, b, c, d, x in p["fragment_list"]:
        sources[i].append((a, b, c, d, k, x))
    since = defaultdict(int)
    counts = defaultdict(int)
    boxes, members, crosswalk = [], [], []
    end = 0
    main = sum(not row[2] for row in q["line_list"])
    offset = main-prior["review_lines"]
    complete = q.get("compact_tray", False)
    require(offset <= 0 and (complete or q["lines"] == p["lines"]+offset), "Changed tray or more review lines")
    for k, (y, h, t) in enumerate(q["line_list"]):
        require(y >= end and h > 0 and y+h <= q["page_h"] and t == int(k >= main), "Bad vertical placement")
        end = y+h+int(p["params"]["line_gap_vox"])
        boxes.append([p["margin"], y, 0, h])
        members.append([])
    last = -1
    for i, k, a, b, c, d, x in q["fragment_list"]:
        require(0 <= i < p["pieces"] and 0 <= k < q["lines"] and last <= k and
                i not in members[k] and p["piece_list"][i][6] == int(k >= main), "Repeated piece or wrong row")
        last = k
        _, _, width, h = boxes[k]
        require(x == (width+int(p["params"]["piece_gap_vox"]) if width else 0) and d-c <= h and d > c,
                "Fragment overlap or wrong height")
        boxes[k][2] = x+b-a
        members[k].append(i)
        start, y0, y1 = a, d, c
        while start < b:
            require(since[i] < len(sources[i]), "Source strip repeated")
            u, v, top, bottom, old, dx = sources[i][since[i]]
            require(u == start and v <= b and v > u, "Discontinuous fragment")
            if k >= main:
                require((complete or (old+offset == k and dx == x)) and
                        (u,v,top,bottom) == (a,b,c,d), "Altered tray crop")
            y0, y1 = min(y0,top), max(y1,bottom)
            crosswalk.append([i, u, v, top, bottom, old+1, dx, k+1, x+u-a, top-c])
            since[i] += 1
            start = v
        require(start == b and (y0, y1) == (c, d), "Changed source rows")
        counts[i] += 1
    require(len(crosswalk) == p["fragments"] and sum(v > 1 for v in counts.values()) == q["split_main_pieces"]
            and all(members) and all(0 < w <= q["flow_width"] and w*h <= p["max_line_pixels"]
                                     and w+2*p["margin"] <= q["page_w"] for _, _, w, h in boxes),
            "Missing crops or line outside pixel limit")
    review = boxes[:main]
    summary = dict(review_lines=main, tray_lines=q["lines"]-main, native_review_lines=prior["review_lines"],
                   covered=p["covered_px"], tray_pixels=p["tray_area_vox2"], main_pieces=p["main_pieces"],
                   split_main_pieces=q["split_main_pieces"], widest=max((b[2] for b in review), default=0),
                   largest=max((b[2]*b[3] for b in review), default=0), pixels=sum(b[2]*b[3] for b in review),
                   source_intervals=len(crosswalk))
    if complete:
        require(q["flow_width"] == max(w for _, _, w, _ in boxes) <= q["compact_width"] and
                len(counts) == p["pieces"] and sum(len(row) for row in members[main:]) == p["tray_pieces"],
                "Missing tray material or line exceeds width limit")
        summary.update(total_lines=len(boxes), widest_all=q["flow_width"],
                       largest_all=max(w*h for _, _, w, h in boxes), pixels_all=sum(w*h for _, _, w, h in boxes))
        return summary, boxes, members, crosswalk
    return summary, review, members[:main], crosswalk


def check_regions(plan, boxes, members, dest):
    n = sum(not r[2] for r in plan["line_list"])
    result = reader(plan, boxes[:n], members[:n], dest)
    if plan.get("compact_tray"):
        complete = reader(plan, boxes, members, dest, include_tray=True)
        require(complete["reader"] == result["reader"], "Reader changed during tray check")
        result["regions_with_tray"] = complete["regions"]
    return result


def compact(ledger, dest, width=131072, check_reader=False, include_tray=False, *, display=None):
    verify(dict(ledger=ledger), dest, report_only=True)
    original = read(ledger)
    plan = (build_complete if include_tray else build)(original, width)
    if display is not None:
        from global_closeup_components import check_ledger
        check_ledger(display, plan)
        require(not plan["split_main_pieces"], "Connected chart split between review lines")
        plan["connected_charts"] = sha(display/"connected.json")
    dest.mkdir(parents=True, exist_ok=False)
    path = dest/"ledger.json"
    save(path, plan)
    after = read(path)
    summary, boxes, members, rows = verify_plan(original, after)
    if check_reader:
        summary.update(check_regions(after, boxes, members, dest))
    with (dest/"lines.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["piece","source_x0","source_x1","source_y0","source_y1","old_line","old_dx",
                         "new_line","new_dx","offset_from_crop_top"])
        writer.writerows(rows)
    save(dest/"summary.json", dict(summary, source=sha(ledger), plan=sha(path), map=sha(dest/"lines.csv")))
    print(summary)
    return summary


def plan_atlas(atlas, dest, exe, threads):
    """Measure the certified geometry, then read back the exact saved plan."""
    from global_closeup_components import connected, check_ledger, review_paths
    score = read(atlas/"score.json")
    audit = read(atlas/"validation/audit.json")
    require(not any(audit[k] for k in ("incident","remaining_conflicts","out_of_band_faces")) and
            audit["faces"] == score["mesh"]["faces"], "Expected audited geometry")
    display, library = review_paths(atlas, exe)
    verify(dict(atlas=atlas, pixels=library), dest, report_only=True)
    stats_connected = connected(atlas, display, library, threads)
    ledger = dest/"native.json"
    stats = dest/"raster.json"
    packed = dest/"packed"
    paths = dict(binary=exe, score=atlas/"score.json", audit=atlas/"validation/audit.json",
                 frames=atlas/"result/frames.csv", frame_ids=atlas/"result/global_surface_frame.i32",
                 mesh=atlas/"result/global_surface.vmesh", connected=display/"connected.json")
    contract = dict(atlas=str(atlas), hashes={k: sha(v) for k, v in paths.items()})
    receipt = dest/"raster_receipt.json"
    if not dest.exists():
        dest.mkdir(parents=True)
        subprocess.run([str(exe), "review-lines", str(display), str(stats), str(threads),
                        "268435456", str(ledger)], check=True)
        save(receipt, dict(contract, ledger=sha(ledger), stats=sha(stats)))
    require(read(receipt) == dict(contract, ledger=sha(ledger), stats=sha(stats)), "Stale line plan")
    counts = read(stats)
    expected = score["export"]["render_strips"]
    occupancy = check_ledger(display, read(ledger))
    require(counts["total"] == expected["total"] == stats_connected["total"] and
            counts["tray"] == stats_connected["tray"] and
            counts["pieces"]-counts["tray_pieces"] == occupancy["main"],
            "Strip coverage differs from connected atlas")
    if not packed.exists():
        compact(ledger, packed, width=65536, check_reader=True, include_tray=True, display=display)
    summary = read(packed/"summary.json")
    plan = read(packed/"ledger.json")
    require(plan.get("connected_charts") == contract["hashes"]["connected"], "Changed chart identity")
    measured, boxes, members, _ = verify_plan(read(ledger), plan)
    measured.update(check_regions(plan, boxes, members, packed))
    require(summary == dict(measured, source=sha(ledger), plan=sha(packed/"ledger.json"),
                            map=sha(packed/"lines.csv")), "Line plan changed on disk")
    return dict(summary, ledger=str(packed/"ledger.json"), receipt=sha(receipt),
                display=str(display), connected=sha(display/"connected.json"), occupancy=occupancy,
                packed_tray_percent=100*counts["tray"]/counts["total"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-width", type=int, default=131072)
    parser.add_argument("--check-reader", action="store_true")
    parser.add_argument("--include-tray", action="store_true",
                        help="Reflow tray rows separately and verify both region counts with --check-reader")
    args = parser.parse_args()
    compact(args.ledger, args.out, args.max_width, args.check_reader, args.include_tray)
