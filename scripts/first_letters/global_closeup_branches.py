"""Audit the placement sequences that promoted undersized groups and compare sibling runs."""
import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import credits, validate
from global_closeup_metrics import MAP
from global_closeup_score import rows


def branch_history(folder, mapping, counted):
    """Follow every chosen option through the cut ledger into the exported group."""
    selected = {g["receiver"]:g for g in counted if g["order"]=="branch"}
    stats = dict(receivers=0, trials=0, improved=0, qualified=0, committed=0, multi_step=0,
                 credited=0, attachments=0, groups=[])
    winners, prior = {}, defaultdict(set)
    for route in rows(folder/"routes.csv"):
        root = int(route["root"])
        if int(route["policy"])==4:
            if int(route["accepted"]):
                require(root not in winners and int(route["branch"]) and int(route["follow"]) and
                        int(route["refit"]) and int(route["skip"])==-1, "Invalid growth replay")
                winners[root] = route
        elif int(route["follow"]) and not int(route["accepted"]):
            prior[root].add((int(route["preserved"]),float(route["estimated"])))
    require(selected.keys()==winners.keys(),"Missing or duplicated replay")
    by_component = defaultdict(list)
    first = read(folder/"partition.json").get("inherited_cuts",0)
    for clip in islice(rows(folder/"clips.csv"),first,None):
        a,b = int(clip["new_anchor"]),int(clip["new_donor"])
        require(0<=a<len(mapping) and 0<=b<len(mapping) and mapping["root"][a]==mapping["root"][b],
                "Route did not reach its receiver")
        by_component[int(mapping["root"][a])].append(clip)
    used = set()
    indices = set()
    requests = []
    for entry in rows(folder/"branch_search.csv"):
        root = int(entry["root"])
        ids = list(map(int,entry["options"].split()))
        count, steps, change, win, take = (int(entry[k]) for k in
            ("trials","improvements","changed_step","qualified","committed"))
        start = int(entry["seed_preserved"]),float(entry["seed_estimate"])
        require(root not in used and start in prior[root] and 0<=steps<=count<=140 and
                0<=take<=win<=1 and change>=0 and bool(take)==bool(ids) and
                (not win or (count>steps and change>0 and min(int(entry["preserved"]),
                 int(entry["rendered"]))>=250000)), "Invalid placement search history")
        used.add(root)
        stats["receivers"] += 1
        stats["trials"] += count
        stats["improved"] += int(steps>0)
        stats["qualified"] += win
        if not take:
            continue
        require(root in winners and root in selected and min(ids)>=0 and len(set(ids))==len(ids) and
                not indices.intersection(ids), "Missing or reused placement option")
        indices.update(ids)
        sheet = selected.pop(root)
        clips = by_component[sheet["component"]]
        require(len(clips)==len(ids)==sheet["attachments"]==int(winners[root]["attachments"]) and
                change<=len(ids) and min(sheet["preserved"],sheet["rendered"])>=250000,
                "Incomplete growth sequence")
        requests.extend(zip(ids,clips))
        stats["committed"] += 1
        stats["multi_step"] += int(steps>0)
        stats["credited"] += sheet["recovered"]
        stats["attachments"] += len(clips)
        stats["groups"].append(dict(receiver=root,component=sheet["component"],seed=start[0],
                                  trials=count,improvements=steps,changed_step=change,options=ids,
                                  retained=sheet["preserved"],packed=sheet["rendered"],
                                  credited=sheet["recovered"]))
    require(not selected, "Unaccounted growth replay")
    if requests:
        options = {i:v for i,v in enumerate(rows(folder/"openings.csv")) if i in indices}
        for i,clip in requests:
            require(i in options and all(int(options[i][key])==int(clip[key])
                    for key in ("proposal","anchor","donor")), "Growth order changed")
    return stats


def branch_credit(trial, groups, old, new):
    """Recount each strip with and without the new winners on the *same* partition.

    The first qualifying carrier gets a claim. A new winner can precede a
    qualifying alternative, changing the recipient without adding coverage.
    """
    root = np.fromfile(trial/"map.bin", MAP)["root"]
    qualified = {int(r["component"]) for r in rows(trial/"result/components.csv") if int(r["qualified"])}
    expected = {g["component"]:g["credited"] for g in groups}
    require(len(expected)==len(groups) and expected.keys()<=qualified, "Missing branch component")
    plain, full, assigned, shared = Counter(), Counter(), Counter(), Counter()
    for claim in rows(trial.parent/"claims.csv"):
        ids = [int(claim["component"]), *map(int,claim["alternatives"].split())]
        active = [int(root[i]) for i in ids if root[i] in qualified]
        if not active:
            continue
        strip, amount = int(claim["strip"]), int(claim["pixels"])
        full[strip] += amount
        existing = any(i not in expected for i in active)
        if existing:
            plain[strip] += amount
        if active[0] in expected:
            assigned[active[0]] += amount
            if existing:
                shared[active[0]] += amount
    require(plain==old and full==new and assigned==Counter(expected),
            "Branch removal did not recover control credits")
    return dict(reassigned=sum(shared.values()), additional=sum(assigned.values())-sum(shared.values()),
                by_component=[dict(component=i,assigned=assigned[i],reassigned=shared[i],
                                   additional=assigned[i]-shared[i]) for i in sorted(expected)])


def compare(control, trial):
    from global_closeup_main_chains import check, same_matches
    left,right = [read(x/"campaign.json") for x in (control,trial)]
    require(not left.get("reroute") and right["reroute"] and left["islands"] and left["explore"],
            "Need the existing island order search and its branching extension")
    for key in ("control","contract","old_result","old_score","placement","seams","openings",
                "whole","gather","pivots","relay","separate_points","refit_chain","supplement",
                "detach","follow","angles","main_chains","explore","count_groups","spread",
                "fronts","islands","trim_seams","fit_joints","isolate_main"):
        require(left.get(key)==right.get(key),"Changed search inputs "+key)
    a,b = validate(control),validate(trial)
    for run in (left,right):
        require(sha(Path(run["executable"]))==run["binary"],"Changed executable")
    hashes = {}
    for name in ("pivots.csv","pivots.bin","openings.csv","profiles.bin"):
        hashes[name]=sha(a.parent/name)
        require(hashes[name]==sha(b.parent/name),"Different placements or evidence "+name)
    count = same_matches(a.parent,b.parent)
    earlier, later = check(control), check(trial)
    extra = later["branch_search"]
    # The previous solver's decisions and actual source-edge IDs must be
    # unchanged before any new trials can be credited to this search.
    for name in ("landings.bin","connections.bin","routes.csv"):
        data=(a.parent/name).read_bytes()
        with (b.parent/name).open("rb") as f:
            require(f.read(len(data))==data,"Original route history changed "+name)
    old, new = credits(a), credits(b)
    gained,lost = new-old,old-new
    net=sum(gained.values())-sum(lost.values())
    attribution = branch_credit(b,extra["groups"],old,new)
    require(not lost and net==later["gained"]-earlier["gained"]==attribution["additional"] and
            net+attribution["reassigned"]==extra["credited"] and
            later["audit"]["attachments"]-earlier["audit"]["attachments"]==extra["attachments"],
            "Changed credit outside the newly selected groups")
    return dict(parent=earlier["control"],control=earlier["score"],winner=later["score"],
                original_exe=left["binary"],branch_exe=right["binary"],same_measurements=count,hashes=hashes,
                ordinary_gain=earlier["gained"],total_gain=later["gained"],net=net,improved=len(gained),
                lost=sum(lost.values()),attribution=attribution,branch_search=extra)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control",type=Path,required=True)
    parser.add_argument("--trial",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),"Choose a fresh comparison report")
    report=compare(args.control.resolve(strict=True),args.trial.resolve(strict=True))
    save(args.out,report)
    print({k:v for k,v in report.items() if k not in ("hashes","branch_search")})
