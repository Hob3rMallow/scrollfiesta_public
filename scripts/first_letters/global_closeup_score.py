"""Measure tray recovery in the original mask and recount the exported sheet independently."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import struct

import numpy as np
import tifffile

from global_closeup import read, require, save, sha, storage


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


class Mask:
    """Read only the historical blocks covering potentially recovered tray pieces."""
    def __init__(self, path, shape):
        self.path = path.resolve(strict=True)
        table = read(self.path)
        require(table["shape"] == shape, "Different source mask")
        self.blocks = table["blocks"]
        self.ends = np.array([b["col0"] + b["shape"][1] for b in self.blocks])
        require([b["col0"] for b in self.blocks] == [0] + self.ends[:-1].tolist()
                and self.ends[-1] == shape[1], "Noncontinuous mask blocks")
        self.used = {}
        self.drives = read(storage.POLICY)["ssd_volumes"]

    @lru_cache(maxsize=3)
    def load(self, i):
        b = self.blocks[i]
        path = (self.path.parent / b["path"]).resolve(strict=True)
        require(not path.drive or path.drive.upper() in self.drives, "Historical mask off SSD")
        data = tifffile.imread(path)
        require(list(data.shape) == b["shape"], "Mask block differs from index")
        self.used[str(i)] = sha(path)
        return data

    def points(self, piece):
        x0, x1, y0, y1, count, _ = map(int, piece)
        points = []
        i = int(np.searchsorted(self.ends, x0, side="right"))
        while i < len(self.blocks) and self.blocks[i]["col0"] < x1:
            off = self.blocks[i]["col0"]
            start = max(off, x0)
            y, x = np.nonzero(self.load(i)[y0:y1, start-off:x1-off])
            points.append(np.column_stack((x + start, y + y0)))
            i += 1
        points = np.concatenate(points)
        require(len(points) == count, f"Source mask count changed near x={x0}")
        return points + 0.5


def inside(tri, h, xy):
    """Union the triangles of the given source only. Central diagonal counts once."""
    corners = (tri / h).astype(np.int32)
    lo = corners.min(axis=1)
    delta = corners - lo[:, None, :]
    missing = 6 - (delta[:, :, 0] + 2*delta[:, :, 1]).sum(axis=1)
    require(np.all((missing >= 0) & (missing <= 3)), "Not a half cell")
    xmin, ymin = lo.min(axis=0)
    xmax, ymax = lo.max(axis=0)
    bits = np.zeros((ymax-ymin+1, xmax-xmin+1), dtype=np.uint8)
    np.bitwise_or.at(bits, (lo[:, 1]-ymin, lo[:, 0]-xmin), (1 << missing).astype("u1"))
    cell = np.floor(xy / h).astype(np.int32)
    x, y = cell.T
    valid = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    mask = np.zeros(len(x), dtype=np.uint8)
    mask[valid] = bits[y[valid]-ymin, x[valid]-xmin]
    u, v = (xy - h*cell).T
    return (((mask & 1 != 0) & (u+v >= h)) | ((mask & 2 != 0) & (u <= v))
            | ((mask & 4 != 0) & (u >= v)) | ((mask & 8 != 0) & (u+v <= h)))


def placement_path(folder):
    return (folder/"active" if (folder/"active").exists() else folder)/"placements.csv"


def part_ids(folder):
    path=folder/"active/parts.i32" if (folder/"active").exists() else folder/"regions.i32"
    return np.fromfile(path,dtype="<i4")


def placements(folder, ids):
    out = {}
    for row in rows(placement_path(folder)):
        section = int(row["section"])
        if section not in ids:
            continue
        x, y, c, s, tx, ty = [float(row[i]) for i in ("origin_u","origin_v","cos","sin","tx","ty")]
        require(abs(c*c+s*s-1) < 1e-8, "Bad placement")
        out[int(row["region"])] = (section, np.array([x,y]), np.array([[c,-s],[s,c]]), np.array([tx,ty]))
    return out


def views(folder):
    result = folder / "result"
    mesh = result / "global_surface.vmesh"
    with mesh.open("rb") as data:
        magic, ver, endian, flags, header, nv, nf, _, uoff, foff = struct.unpack("<8s4I5Q", data.read(64))
    require(magic == b"VESMESH1" and flags == 3 and header == 64 and mesh.stat().st_size == foff+12*nf,
            "Need precise, complete export")
    uv = np.memmap(mesh, dtype="<f8", mode="r", offset=uoff, shape=(nv, 2))
    faces = np.memmap(mesh, dtype="<i4", mode="r", offset=foff, shape=(nf, 3))
    ids = np.memmap(result / "global_surface_chart.i32", dtype="<i4", mode="r")
    large = np.memmap(folder / "qualifying_faces.u8", dtype="u1", mode="r")
    require(len(ids) == nv and len(large) == nf, "Incomplete attributes")
    return uv, faces, ids, large


def by_owner(origins):
    """Partition triangle indices once on a section with thousands of source charts."""
    sources = np.unique(origins)
    if len(sources) <= 16:
        for source in sources:
            yield source, origins == source
        return
    order = np.argsort(origins, kind="stable")
    stops = np.searchsorted(origins, sources, side="right", sorter=order)
    start = 0
    for source, stop in zip(sources, stops):
        yield source, order[start:stop]
        start = stop


def claims(folder, pieces, mask, large_ids, direct=None):
    """A piece can straddle regions. Deduplicate by original strip index and pixel ordinal."""
    maps = {}
    if (folder/"inputs.json").is_file() and "chart_joint" in read(folder/"inputs.json"):
        from global_closeup_deform import material_maps, map_pixels
        maps = material_maps(folder)
    region = part_ids(folder)
    frames = placements(folder, large_ids)
    uv, faces, ids, large = views(folder)
    support_file = folder/"result/global_surface_support.u8"
    support = np.memmap(support_file, dtype="u1", mode="r") if support_file.exists() else None
    require(support is None or len(support)==len(ids), "Truncated support labels")
    accepted = {}
    only_measured = {}
    if direct is not None:
        gate = np.memmap(folder/"qualifying_measured.u8", dtype="u1", mode="r")
        require(len(gate)==len(large),"Truncated measured recount")
    records = []
    x0, x1 = np.ascontiguousarray(pieces[:, 0]), np.ascontiguousarray(pieces[:, 1])
    seen = set()
    for row in rows(folder / "result/sections.csv"):
        section = int(row["region"])
        if section not in large_ids:
            continue
        seen.add(section)
        sl = slice(int(row["f_begin"]), int(row["f_end"]))
        tri = faces[sl][large[sl] != 0]
        require(len(tri) > 0, "Missing qualified surface")
        owners = region[ids[tri]]
        single = (owners[:, 0] == owners[:, 1]) & (owners[:, 0] == owners[:, 2])
        if support is not None:
            single &= np.max(support[tri],axis=1)<3
        # A mixed face proves there is a seam. It cannot be charged to both sides.
        pure, origins = tri[single], owners[single, 0]
        if direct is not None:
            clean = gate[sl][large[sl] != 0][single].astype(bool)
        h = int(row["grid_step"])
        for source, group in by_owner(origins):
            owner, old, rot, shift = frames[source]
            require(owner == section, "Cross-section ownership")
            triangles = uv[pure[group]] - [float(row["offset_u"]), 0]
            if direct is not None:
                measured = triangles[clean[group]]
            mapping = maps.get(source)
            old_x = (triangles.reshape(-1, 2) - shift) @ rot[:, 0] + old[0] if mapping is None \
                    else mapping[0][:,:,0]
            start = int(np.searchsorted(x1, old_x.min(), side="right"))
            stop = int(np.searchsorted(x0, old_x.max(), side="left"))
            for i in range(start, stop):
                if pieces[i, 5] != 1:
                    continue
                points = mask.points(pieces[i])
                # Keep the original pixel ordinals even for a deformed
                # chart which covers only part of this source strip.
                if mapping is None:
                    xy = (points - old) @ rot.T + shift
                    hit = inside(triangles, h, xy)
                else:
                    ordinal,mapped = map_pixels(mapping,points)
                    xy = (mapped - old) @ rot.T + shift
                    hit = np.zeros(len(points),dtype=bool)
                    hit[ordinal] = inside(triangles,h,xy)
                if not hit.any():
                    continue
                already = accepted.setdefault(i, np.zeros(len(hit), dtype=bool))
                gain = int(np.count_nonzero(hit & ~already))
                already |= hit
                if direct is not None and len(measured):
                    if mapping is None:
                        direct_hit = inside(measured,h,xy)
                    else:
                        direct_hit = np.zeros(len(points),dtype=bool)
                        direct_hit[ordinal] = inside(measured,h,xy)
                    require(not np.any(direct_hit & ~hit),"Spurious measured claim")
                    claimed = only_measured.setdefault(i, np.zeros(len(hit),dtype=bool))
                    n = int(np.count_nonzero(direct_hit & ~claimed))
                    claimed |= direct_hit
                    if n:
                        direct.append((i, int(source), section, int(pieces[i,4]), n))
                if gain:
                    records.append((i, int(source), section, int(pieces[i,4]), gain))
        if len(seen) % 100 == 0:
            print(f"Mapped {len(seen)} of {len(large_ids)} joined sections", flush=True)
    require(seen == large_ids, "Coverage and section tables differ")
    require(sum(int(bits.sum()) for bits in accepted.values()) == sum(r[-1] for r in records),
            "Double credit for an original pixel")
    return records


def chart_assignment(folder, meta):
    regions = part_ids(folder)
    original = np.fromfile(folder/"regions.i32", dtype="<i4")
    require(np.array_equal(original>=0,regions>=0),"Changed source chart set")
    sources = np.flatnonzero(regions >= 0)
    extra = meta.get("selective_cut",{}).get("slots",0)
    require(len(sources) == meta["charts"]+extra, "Incomplete chart assignment")
    owners = np.full(int(regions.max())+1, -1, dtype="<i4")
    source = np.full_like(owners,-1)
    for row in rows(placement_path(folder)):
        part = int(row["region"])
        require(source[part]==-1, "Part placed twice")
        source[part] = int(row.get("source_region",part))
    require(np.array_equal(source[regions[sources]], original[sources]),"Partition crosses original regions")
    for row in rows(folder/"result/owners.csv"):
        idx = int(row["region"])
        require(owners[idx] == -1, "Region assigned twice")
        owners[idx] = int(row["section"])
    sections = owners[regions[sources]]
    require((sections >= 0).all(), "Missing chart owner")
    ids = np.memmap(folder/"result/global_surface_chart.i32", dtype="<i4", mode="r")
    counts = np.zeros(len(regions), dtype=np.int64)
    for start in range(0, len(ids), 4_000_000):
        counts += np.bincount(ids[start:start+4_000_000], minlength=len(regions))
    require(counts[sources].sum() == len(ids), "Unowned output labels")
    # An observation may contribute to a fit without being its nearest chart label.
    mapping = np.column_stack([sources,original[sources],sections,counts[sources],regions[sources]])
    if extra:
        edits = read(folder/"cuts.json")["edits"]
        require(len(edits)==extra and np.array_equal(sources[-extra:],[e["slot"] for e in edits]),
                "Incorrect split slots")
        mapping = np.column_stack([mapping,sources])
        mapping[-extra:,0] = [e["chart"] for e in edits]
    return mapping


def original_assignments(folder, meta, old, new):
    """Verify both children, then count each transferred source chart only once."""
    active = part_ids(folder)
    joint = meta["chart_joint"]
    require(new.shape==old.shape and sha(folder/"active/parts.i32")==joint["assignments"],
            "Changed joint assignment")
    expected = np.where(new>=0,new,old)
    if "selective_cut" in meta:
        from global_closeup_selective import Mesh, readback
        cut = meta["selective_cut"]
        root = Path(meta["physical"]["chart_joint_parent_parts.i32"]).parents[1]
        regions = np.fromfile(root/"regions.i32","<i4")
        require(sha(root/"regions.i32")==cut["source_regions"], "Changed source chart map")
        mesh = Mesh(storage.layout_reads(meta["physical"]["pool"]),regions)
        receipt = readback(folder,cut["hashes"],mesh,old,expected,regions)
        require(len(receipt["edits"])==cut["slots"] and receipt["section"]==joint["section"]
                and receipt["original_charts"]==meta["charts"] and
                receipt["original_faces"]==joint["original_faces"], "Wrong selective cut totals")
        active = active[:len(old)]
    require(np.array_equal(active,expected), "Changed joint assignment")
    return active


def joint_accounting(folder, meta, groups, growth_edges):
    """Verify the original growth forest, then reconstruct every surviving member set.

    A chart refit replaces parts of many sections in one solve. It has no
    pairwise growth records. A donor can lose its root or disappear entirely.
    """
    joint = meta["chart_joint"]
    def frozen(name):
        key = "chart_joint_" + name
        path = Path(meta["physical"][key])
        require(storage.identity(path.stat()) == meta["bindings"][key], "Changed joint input " + name)
        return path
    old = np.fromfile(frozen("parent_parts.i32"), "<i4")
    new = np.fromfile(frozen("joint_parts.i32"), "<i4")
    original_assignments(folder,meta,old,new)
    moved = new >= 0
    added = set(map(int, new[moved]))
    require(len(added) == joint["transferred"] == int(moved.sum()) and
            min(added) > old.max() and (old[moved] >= 0).all(), "Invalid joint parts")
    parent = defaultdict(set)
    for row in rows(frozen("parent_placements.csv")):
        parent[int(row["section"])].add(int(row["region"]))
    require(sum(len(s)-1 for s in parent.values()) == growth_edges, "Missing growth edge")
    surviving = set(map(int, np.unique(old[(old>=0) & ~moved])))
    expected = [s & surviving for s in parent.values() if not s.isdisjoint(surviving)]
    remaining = sum(len(s)-1 for s in expected)
    expected.append(added)
    require(len(expected) == joint["sections"] and sum(map(len,expected)) == joint["distinct_parts"]
            and set(groups.get(joint["section"], [])) == added and
            Counter(frozenset(s) for s in expected if len(s)>1) == Counter(map(frozenset,groups.values())),
            "Joint changed section membership")
    return dict(parent_edges=growth_edges,retired_edges=growth_edges-remaining,
                joint_members=len(added),remaining_parent_edges=remaining)


def joint_impact(parent, folder):
    """Measure the cost of cutting out a seed sheet, including rerooted donors."""
    meta = read(folder/"inputs.json")
    joint = meta["chart_joint"]
    sources = {}
    for name in ("placements.csv","parts.i32"):
        key = "chart_joint_parent_" + name
        path = parent/"active"/name
        require(path.samefile(meta["physical"][key]) and storage.identity(path.stat()) == meta["bindings"][key],
                "Changed parent " + name)
    for row in rows(placement_path(parent)):
        sources[int(row["region"])] = int(row["section"])
    # An old section can disappear entirely or acquire a new root when
    # the chart that supplied its section ID is transferred.
    surviving = {}
    for row in rows(placement_path(folder)):
        root = int(row["section"])
        if root != joint["section"]:
            prior = sources[int(row["region"])]
            require(surviving.setdefault(prior, root) == root, "Split parent section")
    old, active = part_ids(parent), part_ids(folder)
    if "selective_cut" in meta:
        new = np.fromfile(meta["physical"]["chart_joint_joint_parts.i32"],"<i4")
        active = original_assignments(folder,meta,old,new)
    require(sha(folder/"active/parts.i32")==joint["assignments"], "Changed joint assignment")
    moved = Counter(sources[int(i)] for i in old[old!=active])
    require(len(moved)==joint["old_sections"] and sum(moved.values())==joint["transferred"],
            "Inconsistent donor tally")

    def coverage(base):
        score = read(base/"score/score.json")
        table = {int(r["section"]):int(r["connected_tray"]) for r in rows(base/"coverage.csv")}
        require(score["inputs_sha256"]==sha(base/"inputs.json") and
                sum(table.values())==score["export"]["connected_tray"], "Changed section coverage")
        return table,score["export"]

    before, first = coverage(parent)
    after, last = coverage(folder)
    donors = []
    for section, count in moved.items():
        remainder = surviving.get(section)
        initial = before.get(section,0)
        final = after.get(remainder,0)
        donors.append(dict(parent=section,remainder=remainder,transferred=count,
                           before=initial,after=final,change=final-initial))
    delta = last["connected_tray"] - first["connected_tray"]
    debit = sum(r["change"] for r in donors)
    added = after[joint["section"]]
    return dict(units="Export pixels in edge-connected components below the strip threshold",
                before=first["connected_tray"],after=last["connected_tray"],change=delta,
                donor_change=debit,new_section=added,other_change=delta-debit-added,
                total_coverage_change=last["pixels"]-first["pixels"],
                donors=sorted(donors,key=lambda r:(-r["change"],r["parent"])))


def evaluate(folder, dest):
    meta = read(folder / "inputs.json")
    strip = Path(meta["physical"]["strip"])
    require(sha(strip) == meta["hashes"]["strip"], "Original strip plan changed")
    data = read(strip)
    params = data["params"]
    require(params["du"] == params["dv"] == 1, "Only unit strip pixels supported")
    fields = [data["piece_fields"].index(k) for k in ("x0","x1","y0","y1","covered_px","tray")]
    pieces = np.asarray(data["piece_list"], dtype=np.int64)[:, fields]
    require((pieces[1:,0] >= pieces[:-1,1]).all() and
            np.array_equal(pieces[:,[0,1,5]], np.fromfile(folder/"strips.i32","<i4").reshape(-1,3)),
            "Inconsistent frozen strip intervals")
    tray = pieces[:,5] == 1
    before = int(pieces[tray,4].sum())
    total = int(pieces[:,4].sum())
    require(before == data["tray_area_vox2"] and total == data["covered_px"] and
            np.array_equal(tray, pieces[:,4] < params["kibble_area_vox2"]), "Inconsistent baseline")
    if "mask_blocks" in meta["physical"]:
        path = Path(meta["physical"]["mask_blocks"])
        require(sha(path) == meta["hashes"]["mask_blocks"], "Changed mask index")
    else:
        path, = (Path(meta["original"]["job_dir"]) / "ink_all/annotator_inputs").glob("*mask.tif.blocks.json")
    mask = Mask(path, [data["source_h"],data["source_w"]])
    counts = Counter()
    large_ids = set()
    for row in rows(folder / "coverage.csv"):
        if int(row["joined_large"]):
            large_ids.add(int(row["section"]))
        counts.update({k:int(v) for k,v in row.items() if k != "section"})
    require(counts["pixels"] > 0, "Empty output")
    print(f"{len(large_ids):,} sections contain qualifying connected joins", flush=True)
    direct=[] if (folder/"qualifying_measured.u8").is_file() else None
    records = claims(folder, pieces, mask, large_ids, direct)
    gain = sum(row[-1] for row in records)
    require(0 <= gain <= before, "Invalid area recovery")
    join_counts = Counter()
    for r in rows(folder/"joins.csv"):
        join_counts[r["verdict"]] += 1
    rounds = Counter({1:join_counts["merged"]})
    growth_counts = Counter()
    for r in rows(folder/"growth.csv"):
        growth_counts[r["verdict"]] += 1
        if r["verdict"] == "merged":
            rounds[int(r["round"])] += 1
    groups = defaultdict(list)
    for r in rows(placement_path(folder)):
        if int(r["members"]) > 1:
            groups[int(r["section"])].append(int(r["region"]))
    owners = {}
    statuses = Counter()
    for r in rows(folder/"result/owners.csv"):
        owners[int(r["region"])] = int(r["strip_tray"])
        statuses[r["status"]] += 1
    if "chart_joint" in meta:
        joint = joint_accounting(folder, meta, groups, sum(rounds.values()))
    else:
        require(sum(len(g)-1 for g in groups.values()) == sum(rounds.values()), "Missing growth edge")
    tray_groups = {i for i, g in groups.items() if all(owners[v]==1 for v in g)}
    breakdown = dict(rounds=dict(rounds),first_verdicts=dict(join_counts),growth_verdicts=dict(growth_counts),
                     group_sizes=dict(Counter(map(len,groups.values()))),owner_status=dict(statuses),
                     all_tray_groups_by_region_midpoint=len(tray_groups),
                     qualifying_all_tray_by_region_midpoint=len(tray_groups & large_ids))
    if "chart_joint" in meta:
        breakdown["chart_joint"] = joint
    result = dict(counts)
    result["tray_percent"] = 100 * counts["tray"] / counts["pixels"]
    result["edge_connected_tray_percent"] = 100 * counts["connected_tray"] / counts["pixels"]
    result["percent_of_original_covered_px"] = 100 * counts["pixels"] / total
    mapping = chart_assignment(folder,meta)
    labelled = int(np.count_nonzero(mapping[:,3]))
    columns = "source_chart,source_region,section,vertices_labelled,part"
    if "selective_cut" in meta:
        columns += ",slot"
        labelled = len(np.unique(mapping[mapping[:,3]>0,0]))
        breakdown["selective_cut"] = meta["selective_cut"]
    score = dict(schema="global-closeup-score-v1", sheet=meta["sheet"], target_percent=0,
                 charts_assigned=meta["charts"], charts_labeling_output_vertices=labelled,
                 original=dict(total=total, tray=before, tray_percent=100*before/total,
                               pieces=len(pieces), tray_pieces=int(tray.sum())),
                 retention=dict(credited_pixels=gain, remaining_original_tray_pixels=before-gain,
                                tray_percent=100*(before-gain)/total,
                                percentage_points_recovered=100*gain/total,
                                percent_of_tray_recovered=100*gain/before if before else 0,
                                strips_with_credit=len({r[0] for r in records}),
                                sections_with_credit=len({r[2] for r in records})),
                 criteria=dict(kibble_area_vox2=params["kibble_area_vox2"],merge_gap_vox=params["merge_gap_vox"],
                               credit="Unique original covered tray pixel centres in same-source triangles of "
                                      "an edge-connected qualifying component carrying at least two mixed faces."),
                 export=result, joins=breakdown, mesh=read(folder/"result/summary.json"),
                 inputs_sha256=sha(folder/"inputs.json"), strip_sha256=sha(strip),
                 mask=str(mask.path), mask_index_sha256=sha(mask.path), mask_blocks_checked=len(mask.used))
    dest.mkdir(exist_ok=True, parents=True)
    np.savetxt(dest/"chart_assignments.csv",mapping,fmt="%d",delimiter=",",
               header=columns,comments="")
    if direct is not None:
        measured=sum(r[-1] for r in direct)
        require(0<=measured<=gain,"Measured-only credit exceeds full credit")
        score["retention"].update(credited_with_measured_faces_alone=measured,
                                  credited_requiring_registered_faces=gain-measured)
        with (dest/"measured_recoveries.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(["strip_index","region","section","strip_area","credited_pixels"])
            writer.writerows(sorted(direct,key=lambda row:(-row[-1],row[0],row[1])))
    with (dest/"recoveries.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["strip_index","region","section","strip_area","credited_pixels"])
        writer.writerows(sorted(records,key=lambda row:(-row[-1],row[0],row[1])))
    save(dest/"score.json",score)
    save(dest/"mask_blocks_checked.json",mask.used)
    print(f"Original {100*before/total:.6f}% | remaining {100*(before-gain)/total:.6f}% | "
          f"output {result['tray_percent']:.6f}% | credited {gain:,} px")
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Measured campaign")
    parser.add_argument("--report", type=Path, required=True, help="Output directory for score and recoveries")
    args = parser.parse_args()
    evaluate(args.out.resolve(), args.report.resolve())
