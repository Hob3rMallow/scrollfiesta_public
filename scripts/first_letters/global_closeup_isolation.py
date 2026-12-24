"""Audit whole receivers given separate pages and attribute each new claim once."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from global_closeup import read, require, save, sha, storage, verify
from global_closeup_benchmark import execute
from global_closeup_compare_extensions import credits, validate
from global_closeup_metrics import MAP
from global_closeup_score import rows


def qualification(atlas):
    return {int(r["component"]) for r in rows(atlas/"result/components.csv") if int(r["qualified"])}


def recount(prior, current, table):
    """Attribute new credit to the first qualifying carrier in the new partition."""
    folder=current.parent
    old,new=[np.fromfile(atlas/"map.bin",MAP) for atlas in (prior,current)]
    ancestor=np.fromfile(folder/"ancestor.i32","<i4")
    before,after=qualification(prior),qualification(current)
    old_main=np.isin(old["root"],list(before))
    isolated=np.fromfile(folder/"isolated.i32","<i4")
    released=np.fromfile(folder/"detached.i32","<i4")
    require(np.array_equal(released[old_main[released]],isolated),"Inconsistent main list")
    from global_closeup_extend import verify_private_frames
    verify_private_frames(folder,old,new,ancestor,old_main,list(after))
    eligible=np.isin(new["root"],list(after))
    by_receiver=Counter()
    by_carrier=Counter()
    by_strip=Counter()
    for item in rows(folder/"claims.csv"):
        ids=[int(item["component"]),*map(int,item["alternatives"].split())]
        if any(old_main[ancestor[i]] for i in ids):
            continue
        owner=next((i for i in ids if eligible[i]),None)
        if owner is not None:
            n=int(item["pixels"])
            by_receiver[int(new["root"][owner])]+=n
            by_carrier[owner]+=n
            by_strip[int(item["strip"])]+=n
    a,b=credits(prior),credits(current)
    require(not a-b and b-a==by_strip,"Page gain differs from the original strip counts")
    inherited=read(folder/"partition.json").get("inherited_cuts",0)
    cuts=list(rows(folder/"clips.csv"))[inherited:]
    donors={int(r["new_donor"]):int(r["new_donor_pixels"]) for r in cuts}
    require(len(donors)==len(cuts),"Duplicate moved portion")
    arrivals=Counter(int(new["root"][int(r["new_donor"])]) for r in cuts)
    same=Counter(int(new["root"][int(r["new_donor"])]) for r in cuts
                 if old["frame"][int(r["anchor"])]==old["frame"][int(r["donor"])])
    require(by_receiver.keys()<=arrivals.keys(),"New credit without a measured attachment")
    entries=[]
    unique=set()
    for row in rows(table):
        anchor,group,page=map(int,(row["old_root"],row["component"],row["page"]))
        require(anchor not in unique and 0<=anchor<len(old) and 0<=group<len(new) and
                old["frame"][anchor]==int(row["old_page"]) and new["frame"][group]==page and
                arrivals[group]==int(row["arrivals"])>0,"Unexpected private frame")
        unique.add(anchor)
        if anchor not in before:
            continue
        descendants=np.flatnonzero(ancestor==anchor)
        require(len(descendants)==1 and new["root"][descendants[0]]==group,"Receiver moved to another group")
        hits=int(row["colliding_pairs"])
        if hits:
            x,y=int(row["example_arrival"]),int(row["example_stationary"])
            require(0<=x<len(new) and 0<=y<len(new) and new["root"][x]==group and
                    new["frame"][y]!=page and old["frame"][ancestor[y]]==old["frame"][anchor],
                    "Conflicting face pair is on the wrong page")
        entries.append(dict(receiver=anchor,component=group,arrivals=arrivals[group],same_page=same[group],
                            intersections=hits,additional=by_receiver[group]))
    require(unique==set(released) and len(entries)==len(isolated),"Missing private frame checks")
    obstructed=[e for e in entries if e["intersections"]]
    return dict(parent=sha(prior/"score.json"),score=sha(current/"score.json"),
                gain=sum(by_strip.values()),improved_strips=len(by_strip),moved=sum(donors.values()),
                credited_donors=sum(i in by_carrier for i in donors),
                donor_credit=sum(by_carrier[i] for i in donors),
                receivers=len(entries),attachments=sum(e["arrivals"] for e in entries),
                same_page=sum(e["same_page"] for e in entries),obstructed=len(obstructed),
                pairs=sum(e["intersections"] for e in entries),
                earned=sum(e["additional"] for e in entries),
                on_obstructed=sum(e["additional"] for e in obstructed),details=entries,
                note="A collision means a moved fragment at the installed pose intersects an original "
                     "stationary fragment on the old page. Other poses may also be possible.")


def run(campaign, output, threads):
    from global_closeup_mode import select_recovery
    job=read(campaign/"campaign.json")
    require(job.get("isolate_main") and not job["supplement"],"Need an isolated search with fixed evidence")
    parent=Path(job["control"])
    prior,current=validate(parent),validate(campaign)
    exe=Path(job["executable"])
    require(sha(exe)==job["binary"],"Changed search executable")
    selected,_=select_recovery(parent,campaign,job["binary"],trim_seams=bool(job.get("trim_seams")),
                               reroute=bool(job.get("reroute")),fit_joints=bool(job.get("fit_joints")),
                               isolate_main=True)
    require(selected==campaign,"Missing selected recovery")
    info=read(current.parent/"source.json")
    source=Path(info["parent"])
    verify(dict(prior=prior,current=current,**info["physical"]),output)
    def signature():
        for folder in (prior.parent,current.parent):
            for name,sig in read(folder/"source.json")["cut"]["bindings"].items():
                require(storage.identity((folder/name).stat())==sig,"Changed partition "+name)
        return [sha(p) for p in (prior/"map.bin",current/"map.bin",current.parent/"landings.bin",
                campaign/"result.json",parent/"result.json",exe)]
    initial=signature()
    output.mkdir(parents=True,exist_ok=False)
    table=output/"frames.csv"
    receipt=execute([exe,"check-frames",source,prior,current,table,threads],output,"check_frames",threads)
    require(not receipt["rc"] and signature()==initial,"Page check failed or inputs changed")
    result=recount(prior,current,table)
    save(output/"report.json",dict(receipt=receipt,table=sha(table),**result))
    print({k:v for k,v in result.items() if k!="details"})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=12,choices=range(1,65))
    args=p.parse_args()
    run(args.campaign.resolve(strict=True),args.out.resolve(),args.threads)
