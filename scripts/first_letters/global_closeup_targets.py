"""Find uncredited donor rims and distinguish fit limits from missing contacts."""
from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from global_closeup import read, require, save, sha, storage
from global_closeup_compare_extensions import credits, validate
from global_closeup_graph import aligned, arrays, installed_contacts, support_bound
from global_closeup_metrics import MAP
from global_closeup_score import rows


# These sets are nested from most restrictive to most permissive. A claim
# with several possible owners gets the strongest level of any owner once.
LEVELS = ("recovered", "direct", "open_chain", "locked", "single",
          "orientation", "failed_profile", "disconnected")


def counts_by_claim(claims, levels, sizes, expected, relaxed):
    totals = Counter()
    barriers = Counter()
    donors = Counter()
    remaining = {s: m for s, (_, m) in sizes.items()}
    credited = Counter()
    for line in claims:
        s, amount = int(line["strip"]), int(line["pixels"])
        ids = [int(line["component"]), *map(int, line["alternatives"].split())]
        require(amount > 0 and s in sizes and min(ids) >= 0 and max(ids) < len(levels), "Invalid claim")
        owner = min(ids, key=levels.__getitem__)
        label = LEVELS[levels[owner]]
        totals[label] += amount
        if label == "recovered":
            credited[s] += amount
        if label == "direct":
            donors[owner] += amount
        if label == "locked":
            # Different owners may respond to different changes. Evaluate
            # both hypotheses on the entire claim before assigning a bin.
            depth, edges = (any(tier[k] for k in ids) for tier in relaxed)
            reason = ("both_needed", "depth_only", "edges_only", "either")[int(depth)+2*int(edges)]
            barriers[reason] += amount
        remaining[s] -= amount
    require(not any(remaining.values()) and credited == expected, "Mismatch in strip ownership")
    totals["unmapped"] = sum(c-m for c, m in sizes.values())
    require(sum(barriers.values()) == totals["locked"], "Contact causes do not reconcile")
    return {k: totals[k] for k in (*LEVELS, "unmapped")}, donors, dict(barriers)


def network(size, fixed, links):
    edges = np.concatenate((fixed, links))
    n = len(size)
    graph = coo_matrix((np.ones(len(edges), dtype="<i4"), tuple(edges.T)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels, weights=size)[labels] >= 250000


def open_contacts(mapping, pairs, edges, profiles_ok, used, keep_depth=True):
    a, b = pairs.T
    ok = profiles_ok & (mapping["root"][a] != mapping["root"][b])
    if used is not None:
        ok &= ~used[edges[:, 0]] & ~used[edges[:, 1]]
    if keep_depth:
        ok &= (mapping["depth"][a] < 6) & (mapping["depth"][b] < 6)
    ids, support = support_bound(len(mapping), pairs[ok], edges[ok])
    return ok, ids[support >= 2]


def rank_pairs(atlas, pairs, candidates, donors, matches, exposed, good, size, free, out):
    # Rank an island once even if it can reach several qualifying neighbours.
    # Show the best previous whole fit and the box containing its free contacts.
    folder = atlas.parent
    receivers = {}
    for a, b in candidates:
        if good[a] == good[b]:
            continue
        d, r = (int(b), int(a)) if good[a] else (int(a), int(b))
        if d in donors:
            receivers[(d, r)] = ("unlisted", 0)
    for row in rows(folder/"proposals.csv"):
        a, b = int(row["a"]), int(row["b"])
        key = (b, a) if good[a] else (a, b)
        if key in receivers:
            receivers[key] = (row["verdict"], int(row["links"]))
    best = {}
    for (d, r), (verdict, links) in receivers.items():
        score = (links, verdict == "uv_overlap", -r)
        if d not in best or score > best[d][0]:
            best[d] = (score, r, verdict)
    require(donors.keys() == best.keys(), "Direct donor has no receiver")
    # Find the exact edges again, without pooling across different receivers.
    n = len(size)
    ranked = sorted(donors, key=lambda k: (-donors[k], k))
    codes = np.asarray([min(d, best[d][1])*n+max(d, best[d][1]) for d in ranked], dtype="<i8")
    indexes = np.flatnonzero(free)
    a, b = pairs[indexes].T
    keys = np.minimum(a, b).astype("<i8")*n+np.maximum(a, b)
    order = np.argsort(keys)
    lo, hi = [np.searchsorted(keys, codes, side=side, sorter=order) for side in ("left", "right")]
    mesh = atlas/"result/global_surface.vmesh"
    nv = int(np.fromfile(mesh, "<u8", 1, offset=24)[0])
    positions = np.memmap(mesh, "<f4", "r", 64, (nv, 3))
    categories = Counter()
    with out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["donor", "receiver", "uncredited", "island_pixels", "previous_fit", "previous_links",
                    "free_matches", "z0", "y0", "x0", "z1", "y1", "x1", "matches"])
        for i, d in enumerate(ranked):
            score, r, verdict = best[d]
            ids = np.sort(indexes[order[lo[i]:hi[i]]])
            edges = matches["edges"][ids]
            require(all(len(np.unique(edges[pairs[ids] == k])) >= 2 for k in (d, r)),
                    "Contact reused an edge")
            points = exposed[edges.ravel(), :2].ravel()
            require(points.min() >= 0 and points.max() < nv, "Missing rim vertex")
            pos = positions[points]
            require(np.isfinite(pos).all(), "Nonfinite position")
            w.writerow([d, r, donors[d], int(size[d]), verdict, score[0], len(ids),
                        *pos.min(axis=0), *pos.max(axis=0), " ".join(map(str, ids))])
            categories[verdict] += donors[d]
    return dict(categories)


def measure(control, bounds_path, out):
    atlas = validate(control)
    folder = atlas.parent
    bounds = read(bounds_path)
    digest = sha(atlas/"score.json")
    require(bounds["installed_sha256"] == digest and folder.samefile(bounds["boundary"]),
            "Different graph or assembly")
    source = read(folder/"source.json")
    for name in ("matches.bin", "halfedges.bin", "profiles.bin", "components.bin"):
        require(storage.identity((folder/name).stat()) == source["cut"]["bindings"][name], "Changed "+name)
    components, edge, match = arrays(folder)
    size = components["pixels"]
    mapping = np.fromfile(atlas/"map.bin", MAP)
    require(len(mapping) == len(size) and mapping["depth"].min() >= 0 and mapping["depth"].max() <= 6,
            "Invalid depths")
    good = np.zeros(len(size), bool)
    for row in rows(atlas/"result/components.csv"):
        good[int(row["component"])] = bool(int(row["qualified"]))
    good = good[mapping["root"]]
    profiles = np.fromfile(folder/"profiles.bin", "u1").reshape(-1, 16)
    require(len(profiles) == len(match) == bounds["profiles"], "Different probe counts")
    clear = (profiles[:, 0] > 0) & (profiles[:, 0] == profiles[:, 1])
    pairs = edge[match["edges"], 2]
    fixed = installed_contacts(atlas, pairs, clear)
    joints = np.fromfile(atlas/"joints.bin", "<i4").reshape(-1, 12)
    used = np.zeros(len(edge), bool)
    used[match["edges"][joints[:, 2]]] = True
    require(used.sum() == 2*len(joints), "Reused seam edge")
    consistent = clear & aligned(folder, components, pairs, match)
    levels = np.full(len(size), LEVELS.index("disconnected"), "u1")

    def mark(label, hits):
        require(hits.dtype == bool and hits.shape == levels.shape, "Invalid contact layer")
        if label != "failed_profile":
            bound = LEVELS.index("open_chain") if label == "recovered" else LEVELS.index(label)+1
            require((levels[hits] <= bound).all(), "Inconsistent contact layer "+label)
        levels[hits] = LEVELS.index(label)
    mark("failed_profile", network(size, fixed, pairs))
    mark("orientation", network(size, fixed, pairs[clear]))
    mark("single", network(size, fixed, pairs[consistent]))
    ids, support = support_bound(len(size), pairs[consistent], match["edges"][consistent])
    mark("locked", network(size, fixed, ids[support >= 2]))
    free, candidates = open_contacts(mapping, pairs, match["edges"], consistent, used)
    available = network(size, fixed, candidates)
    mark("open_chain", available)
    # Counterfactual connectivity only. The fitter still reserves both
    # edges of every installed joint and never grows beyond six rounds.
    relaxed = []
    for mask, keep_depth in ((used, False), (None, True)):
        _, links = open_contacts(mapping, pairs, match["edges"], consistent, mask, keep_depth)
        possible = network(size, fixed, links)
        require(possible[available].all() and (levels[possible] <= LEVELS.index("locked")).all(),
                "Reservation sensitivity outside graph bounds")
        relaxed.append(possible)
    direct = np.zeros(len(size), bool)
    for a, b in (candidates.T, candidates.T[::-1]):
        direct[a[good[b]]] = True
    mark("direct", direct & ~good & (size < 250000))
    mark("recovered", good)
    sizes = {int(r["strip"]): (int(r["covered"]), int(r["mapped"])) for r in rows(folder/"availability.csv")}
    totals, donors, barriers = counts_by_claim(rows(folder/"claims.csv"), levels, sizes, credits(atlas), relaxed)
    require(sum(totals.values()) == bounds["tray"] and totals["unmapped"] == bounds["missing"],
            "Original mask size changed")
    policies = {p["policy"]: p["gain"] for p in bounds["policies"]}
    for key, policy in (("recovered", "installed_only"), ("locked", "clear_oriented_2"),
                        ("single", "clear_oriented_1"), ("orientation", "clear_1"), ("failed_profile", "all_1")):
        require(sum(totals[k] for k in LEVELS[:LEVELS.index(key)+1]) == policies[policy],
                "Failed to reproduce "+policy)
    out.mkdir(parents=True, exist_ok=False)
    table = out/"donors.csv"
    categories = rank_pairs(atlas, pairs, candidates, donors, match, edge, good, size, free, table)
    require(sum(categories.values()) == totals["direct"], "Donor table does not reconcile")
    result = dict(score=digest, bounds=sha(bounds_path), table=sha(table), pixels=totals,
                  placement=sha(atlas/"map.bin"), claims=sha(folder/"claims.csv"),
                  donors=len(donors), whole_fit=categories, locked=barriers,
                  note="Each original claim gets the strongest optimistic tier across all potential owners once. "
                       "Only recovered is earned. Two distinct edges on each side need not fit together. "
                       "Direct rows identify one receiver per donor. World bounds cover the selected contact edges.")
    save(out/"targets.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("control", "bounds", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    print(measure(args.control, args.bounds, args.out))
