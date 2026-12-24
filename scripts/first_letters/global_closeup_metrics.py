"""Audit recoveries, original strip ownership and connectivity without rasterizing a second time."""
import argparse
import csv
from pathlib import Path
from collections import Counter,defaultdict
import json

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_score import rows

MAP=np.dtype([("pose","<f8",4),("frame","<i4"),("root","<i4"),("depth","<i4"),("mixed","<i4")])
ISLAND=np.dtype([("section","<i4"),("local","<i4"),("pixels","<u8")])


def summarize(trial,out):
    folder=trial.parent
    cfg=read(folder/"source.json")
    upstream=Path(cfg["parent"])
    stats=read(trial/"score.json")
    reference=read(upstream/"score/score.json")
    require(stats["original"]==reference["original"] and stats["sheet"]==cfg["sheet"] and
            sha(upstream/"inputs.json")==cfg["input_hash"],"Different assemblies")
    require(stats["mesh"]["mesh_readback"] and not stats["mesh"]["remaining_conflicts"],
            "Need a checked export")
    mapping=np.fromfile(trial/"map.bin",dtype=MAP)
    components=np.fromfile(folder/"components.bin",dtype=ISLAND)
    require(len(mapping)==len(components),"Incomplete placement map")
    nr=len(mapping)
    root=mapping["root"]
    area=components["pixels"]
    require(root.min()>=0 and root.max()<nr and np.array_equal(root[root],root),"Bad component partition")
    count=np.bincount(root,minlength=nr)
    maxima=np.zeros(nr,"<u8")
    np.maximum.at(maxima,root,area)
    total=np.bincount(root,weights=area,minlength=nr).astype("i8")
    qualified=np.zeros(nr,dtype=bool)
    credited=np.zeros(nr,"i8")
    seen=np.zeros(nr,dtype=bool)
    for row in rows(trial/"result/components.csv"):
        c=int(row["component"])
        require(not seen[c] and int(row["preserved_pixels"])==total[c],"Nonunique component or changed area")
        seen[c]=True
        qualified[c]=int(row["qualified"])!=0
        require(qualified[c]==(total[c]>=250000 and int(row["rerasterized_pixels"])>=250000 and
                int(row["mixed"])>=2),"Bad qualification rule")
        if qualified[c]:
            credited[c]=int(row["credited_pixels"])
    require(np.array_equal(seen,count>0),"Missing components")
    require(np.all((mapping["depth"]>=0)&(mapping["depth"]<=6)),"Outside growth ceiling")
    sections=np.zeros(nr,"<i4")
    last=np.full(nr,-1,"<i4")
    for c,s in zip(root,components["section"]):
        if s!=last[c]:
            sections[c]+=1
            last[c]=s
    by_group=defaultdict(Counter)
    by_strip=Counter()
    for row in rows(trial/"result/recoveries.csv"):
        s,c,x=[int(row[k]) for k in ("strip_index","component","credited_pixels")]
        require(qualified[c] and x>0,"Credit on a small piece")
        by_strip[s]+=x
        by_group[c][s]+=x
    require(sum(by_strip.values())==sum(int(v) for v in credited)==stats["retention"]["credited_pixels"],
            "Inconsistent strip credit")
    size=Counter()
    all_tray=available=unavailable=0
    for row in rows(folder/"availability.csv"):
        key=int(row["strip"])
        value=int(row["covered"])
        mapped=int(row["mapped"])
        require(key not in size and 0<=by_strip[key]<=mapped<=value,"Repeated or excessive credit")
        all_tray+=value
        available+=mapped
        unavailable+=value-mapped
        size[key]=value
    require(all_tray==stats["original"]["tray"] and not (by_strip.keys()-size.keys()),"Outside frozen tray")
    out.mkdir(parents=True,exist_ok=True)
    classes=Counter()
    largest=Counter()
    groups=Counter()
    with (out/"qualifiers.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["component","frame","source_islands","source_sections","largest_incoming_px",
                         "retained_px","source_strips","credited_px","kind","dominant_strip","dominant_px"])
        for c,owners in sorted(by_group.items(),key=lambda e:(-sum(e[1].values()),e[0])):
            require(sum(owners.values())==credited[c],"Component credit differs")
            if maxima[c]<250000:
                name="multiple_tray_no_large" if len(owners)>1 else "one_tray_no_large"
            elif count[c]==1:
                name="already_qualified"
            else:
                name="includes_large"
            classes[name]+=int(credited[c])
            groups[name]+=1
            largest[name]=max(largest[name],len(owners))
            top,x=owners.most_common(1)[0]
            writer.writerow([c,mapping[c]["frame"],count[c],sections[c],maxima[c],total[c],
                             len(owners),credited[c],name,top,x])
    bins=[]
    for lo,hi in zip((0,1000,5000,20000,50000,100000,200000),(1000,5000,20000,50000,100000,200000,250000)):
        keys=[i for i,x in size.items() if lo<=x<hi]
        bins.append(dict(low=lo,high=hi,strips=len(keys),original=sum(size[i] for i in keys),
                         recovered=sum(by_strip[i] for i in keys),fully_recovered=sum(size[i]==by_strip[i] for i in keys),
                         partly_or_fully=sum(by_strip[i]>0 for i in keys)))
    require(sum(r["original"] for r in bins)==all_tray,"Unexpected historical threshold")
    checked=dict(score_sha256=sha(trial/"score.json"),trial=str(trial),surface=stats["sheet"],original=all_tray,
                 available=available,unmapped=unavailable,available_below=available-sum(by_strip.values()),
                 recovered=sum(by_strip.values()),complete_strips=sum(size[i]==v for i,v in by_strip.items()),
                 credited_strips=len(by_strip),max_depth=int(mapping["depth"].max()),
                 categories=dict(classes),components=dict(groups),most_sources=dict(largest),by_size=bins,
                 note="No large input means every incoming edge-connected island was below 250000 pixels. "
                      "Multiple tray means original retained mask pixels from at least two different tray strips.")
    save(out/"audit.json",checked)
    return checked

def compare(inputs):
    report={}
    reference=None
    probes=None
    for location in inputs:
        subject=read(location/"cases.json")
        digest=sha(location/"source.bin")
        if probes is not None:
            require(probes==digest,"Different physical input probes")
        probes=digest
        signature=[(s["strip"],s["samples"],s["box"]) for s in subject]
        if reference is not None:
            require(signature==reference,"Cases or input probes differ")
        reference=signature
        for method in ("seed","baseline","global"):
            d=location/method
            if not (d/"summary.json").exists():
                continue
            receipt=read(d/"run.json")
            require(receipt["rc"]==0 and receipt.get("source_sha256",digest)==digest and
                    sha(d/"source.bin")==digest,"Changed or incomplete method inputs")
            if "surfaces_sha256" in receipt:
                require(sha(d/"surfaces.tsv")==receipt["surfaces_sha256"],"Changed surface list")
            require(method not in report,"More than one export of the same method")
            report[method]=dict(summary=read(d/"summary.json"),measurements={})
            values={int(r["ordinal"]):r for r in rows(d/"matches.csv")}
            for name,which in (("all",[True,False]),("tray",[True]),("main",[False])):
                selected=[values[k] for k,c in enumerate(subject) if bool(c["tray"]) in which and k in values]
                if not selected:
                    continue
                total=sum(float(r["source"]) for r in selected)
                result=dict(requests=len(selected),source=total)
                for key in ("requested","requested_data","multiple","requested_large","requested_strict",
                            "requested_strict_large","any_strict","any_strict_large"):
                    result[key]=100*sum(float(r[key]) for r in selected)/total
                result["median_pct_requested"]=float(np.median([100*float(r["requested"])/float(r["source"])
                                                                 for r in selected]))
                report[method]["measurements"][name]=result
    elapsed=[sum(stage["seconds"] for stage in case["stages"].values()) for case in subject]
    return dict(methods=report,subjects=[item[0] for item in reference],source_sha256=probes,
                existing_seconds=dict(sum=sum(elapsed),median=float(np.median(elapsed)),p95=float(np.percentile(elapsed,95))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--atlas",type=Path)
    g.add_argument("--compare",type=Path,nargs="+")
    args=p.parse_args()
    if args.atlas:
        result=summarize(args.atlas.resolve(strict=True),args.out)
    else:
        result=compare(args.compare)
        args.out.mkdir(exist_ok=True,parents=True)
        save(args.out/"comparison.json",result)
    print(json.dumps(result,indent=2))
