"""Compare matched searches with simultaneous joint fitting or whole-piece refits."""
import argparse
from itertools import islice
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import records, credits, validate
from global_closeup_metrics import MAP
from global_closeup_score import rows


def placements(prior, folder, refit_whole=False):
    """Match every extra pose to an unresolved pair and its own measured edges."""
    start = sum(1 for key in ("diagnostic.bin","proposals.bin") for _ in records(prior.parent/key))
    roots = np.fromfile(prior/"map.bin", MAP)["root"]
    qualified = {int(row["component"]) for row in rows(prior/"result/components.csv") if int(row["qualified"])}
    endpoints = np.memmap(prior.parent/"halfedges.bin",mode="r",dtype="<i4").reshape(-1,3)
    matches = np.memmap(prior.parent/"matches.bin",mode="r",dtype="<i4").reshape(-1,6)
    occupied = set(matches[np.fromfile(prior/"joints.bin","<i4").reshape(-1,12)[:,2],:2].ravel())
    extra = {}
    missed = set()
    target = 5 if refit_whole else 4
    whole = {}
    single = set()
    if refit_whole:
        for a,b,n,_ in records(prior.parent/"proposals.bin"):
            whole[a,b]=max(n,whole.get((a,b),0))
        profiles=np.memmap(prior.parent/"profiles.bin",mode="r",dtype="u1").reshape(-1,16)
        require(len(profiles)==len(matches),"Missing profile evidence")
    stream = iter(records(folder/"pivots.bin"))
    count = 0
    # A native search can include a separate rescan with additional IDs.
    # This paired comparison is for repeated searches on fixed measurements.
    for row in rows(folder/"pivots.csv"):
        pair = int(row["a"]), int(row["b"])
        tag = int(row["alternate"])
        if tag==0 and int(row["prior"])<2:
            missed.add(pair)
        if tag!=target:
            require(0<=tag<target and not extra, "Changed order of fitted joints")
        if not int(row["links"]):
            require(tag==0, "Empty alternative placement")
            continue
        record = next(stream,None)
        require(record and record[:3]==(*pair,int(row["links"])), "Pose manifest differs from binary")
        a,b,n,data = record
        number = start+count
        count += 1
        if tag!=target:
            missed.discard(pair)
            continue
        require(int(row["poses"])>0 and n>=2,"Missing measured poses")
        if refit_whole:
            require(whole.get(pair)==int(row["prior"]),"Whole fit changed")
            if whole[pair]==1:
                single.add(pair)
        else:
            require((a,b) in missed and int(row["prior"])<2,"Joint fitting repeated an existing pair")
            missed.remove((a,b))
        angle = np.frombuffer(data,"<f8",count=4,offset=8)
        require(np.isfinite(angle).all() and abs(float(angle[:2]@angle[:2])-1)<1.e-7 and
                struct.unpack_from("<i",data,44)[0]>=2, "Invalid measured placement")
        ids = np.frombuffer(data,"<i4",offset=80).reshape(n,10)[:,0]
        require(int(ids.min())>=0 and int(ids.max())<len(matches),"Missing source measurement")
        ends = matches[ids,:2]
        require(len(np.unique(ends))==2*n and np.all(np.sort(endpoints[ends,2],axis=1)==[a,b]),
                "Reused or misplaced edge within offer")
        available = sum(not occupied.intersection(edge) for edge in ends)
        if refit_whole:
            checks=profiles[ids]
            require(available==n and np.all((checks[:,0]>0)&(checks[:,0]==checks[:,1])),
                    "Whole refit reused an edge or failed its scan")
        extra[number] = dict(pair=(a,b),ids=list(map(int,ids)),free=available,
                             main=any(int(roots[i]) in qualified for i in (a,b)))
    require(next(stream,None) is None,"Unlogged pose record")
    measured=(dict(refitted_pairs=len({r["pair"] for r in extra.values()}),single_to_multiple=len(single),
                   single_to_main=len({r["pair"] for r in extra.values() if r["main"] and r["pair"] in single}))
              if refit_whole else dict(revisited=len(missed)+len(extra)))
    return extra, dict(original=count-len(extra),**measured,new=len(extra),
                       links=sum(len(r["ids"]) for r in extra.values()),
                       main=sum(r["main"] for r in extra.values()),
                       free=sum(r["free"]>=2 for r in extra.values()))


def installed(prior, trial, extra):
    folder = trial.parent
    clips = islice(rows(folder/"clips.csv"),read(folder/"partition.json")["inherited_cuts"],None)
    offset = (prior/"joints.bin").stat().st_size//48
    installed = np.fromfile(trial/"joints.bin","<i4").reshape(-1,12)[:,2]
    new = np.fromfile(trial/"map.bin",MAP)["root"]
    details = []
    for row in clips:
        key = int(row["proposal"])
        count = int(row["links"])
        ids = list(map(int,installed[offset:offset+count]))
        offset += count
        if key not in extra:
            continue
        a,b = int(row["anchor"]),int(row["donor"])
        group = int(new[int(row["new_donor"])])
        fit = extra[key]
        require(set(fit["pair"])=={a,b} and len(set(ids))==count>=2 and
                set(ids).issubset(fit["ids"]) and new[int(row["new_anchor"])]==group,
                "Attachment lost its measured support")
        details.append(dict(proposal=key,component=group,anchor=a,donor=b,main=fit["main"],
                            moved=int(row["new_donor_pixels"]),matches=ids))
    require(offset==len(installed),"Placement history is incomplete")
    return details


def compare(control, experiment):
    from global_closeup_mode import select_recovery
    from global_closeup_main_chains import check
    a,b = [read(x/"campaign.json") for x in (control,experiment)]
    parent = Path(a["control"])
    whole=bool(b.get("refit_whole"))
    require(not a.get("small_pieces") and not b.get("small_pieces") and
            not a.get("refit_whole") and bool(a.get("fit_joints"))==whole and b["fit_joints"] and
            a["trim_seams"] and not a["supplement"],
            "Need fixed input without a rescan")
    for key in ("control","contract","old_result","old_score","placement","seams","openings",
                "whole","gather","pivots","relay","separate_points","refit_chain","supplement",
                "detach","follow","angles","main_chains","explore","count_groups","spread",
                "fronts","islands","trim_seams","reroute","isolate_main"):
        require(a.get(key)==b.get(key),"Changed input "+key)
    for job in (a,b):
        require(sha(Path(job["executable"]))==job["binary"],"Changed executable")
    origin = validate(parent)
    baseline,reason = select_recovery(parent,control,a["binary"],trim_seams=True,reroute=a["reroute"],
                                    isolate_main=bool(a.get("isolate_main")),fit_joints=whole)
    winner,_ = select_recovery(parent,experiment,b["binary"],trim_seams=True,reroute=b["reroute"],fit_joints=True,
                             isolate_main=bool(b.get("isolate_main")),refit_whole=whole)
    left,right = validate(baseline), validate(winner)
    hashes = {}
    for name in ("pivots.csv","pivots.bin"):
        p = control/"partition"/name
        data = p.read_bytes()
        with (experiment/"partition"/name).open("rb") as f:
            require(f.read(len(data))==data,"Initial placement history changed")
        hashes[name] = sha(p)
    extra,summary = placements(origin,experiment/"partition",whole)
    details = installed(origin,right,extra) if winner==experiment else []
    evidence = check(winner) if winner==experiment else {"gained":0}
    before,after = credits(left),credits(right)
    gained,lost = after-before,before-after
    net = sum(gained.values())-sum(lost.values())
    ordinary = sum(before.values())-sum(credits(origin).values())
    require(net==evidence["gained"]-ordinary,"Mismatched sibling gain")
    return dict(parent=a["old_score"],control=sha(left/"score.json"),winner=sha(right/"score.json"),
                ordinary_gain=ordinary,baseline=reason,initial_files=hashes,positions=summary,
                attachments=len(details),links=sum(len(i["matches"]) for i in details),
                improved=len(gained),added=sum(gained.values()),lost=sum(lost.values()),net=net,
                total_gain=evidence["gained"],details=details)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("control","trial","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),"Choose a fresh comparison report")
    report=compare(args.control.resolve(strict=True),args.trial.resolve(strict=True))
    save(args.out,report)
    print({k:v for k,v in report.items() if k!="details"})
