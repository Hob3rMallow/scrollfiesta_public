"""Compare use of small donors and new scan evidence on one frozen contact map."""
from argparse import ArgumentParser
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import credits, validate
from global_closeup_metrics import ISLAND, MAP
from global_closeup_mode import select_recovery
from global_closeup_score import rows


def qualified(atlas):
    return {int(r["component"]) for r in rows(atlas/"result/components.csv") if int(r["qualified"])}


def probe_summary(prior, survey):
    source = prior.parent
    components = np.fromfile(source/"components.bin",ISLAND)
    edges = np.memmap(source/"halfedges.bin",mode="r",dtype="<i4").reshape(-1,3)
    pairs = np.fromfile(survey/"new_matches.bin","<i4").reshape(-1,6)[:,:2]
    samples = np.fromfile(survey/"new_profiles.bin","u1").reshape(-1,16)
    require(len(samples)==len(pairs) and (not len(pairs) or pairs.min()>=0 and pairs.max()<len(edges)),
            "Incomplete small-piece scan")
    tiny = (components["pixels"][edges[pairs,2]]<256).sum(axis=1)
    passed = (samples[:,0]>0)&(samples[:,0]==samples[:,1])
    return dict(pairs=len(samples),clear=int(passed.sum()),
                by_small_endpoints=np.bincount(tiny,minlength=3).tolist(),
                clear_by_small_endpoints=np.bincount(tiny[passed],minlength=3).tolist())


def attachments(prior, atlas, before, after, history):
    """Credit a new claim once, including claims with an alternative owner."""
    folder = atlas.parent
    old = np.fromfile(prior/"map.bin",MAP)
    new = np.fromfile(atlas/"map.bin",MAP)
    original = np.fromfile(prior.parent/"components.bin",ISLAND)["pixels"]
    size = np.fromfile(folder/"components.bin",ISLAND)["pixels"]
    ancestor = np.fromfile(folder/"ancestor.i32","<i4")
    keep = np.isin(old["root"],list(qualified(prior)))
    active = np.isin(new["root"],list(qualified(atlas)))
    added = {int(k["component"]) for k in history["counted_groups"]}
    require(qualified(atlas)-set(map(int,new["root"][keep[ancestor]]))==added,"New groups differ")
    new_pixels, by_strip = Counter(),Counter()
    for row in rows(folder/"claims.csv"):
        candidates = [int(row["component"]), *map(int,row["alternatives"].split())]
        if any(keep[ancestor[x]] for x in candidates):
            continue
        owner = next((x for x in candidates if active[x]),None)
        if owner is not None:
            count = int(row["pixels"])
            by_strip[int(row["strip"])] += count
            new_pixels[owner] += count
    require(not before-after and after-before==by_strip,"New claims do not reconcile")
    group_credit = Counter()
    for piece,count in new_pixels.items():
        group_credit[int(new["root"][piece])] += count
    offset = history["kept_joints"]
    first_new = (prior.parent/"profiles.bin").stat().st_size//16
    joints = np.fromfile(atlas/"joints.bin","<i4").reshape(-1,12)
    clips = islice(rows(folder/"clips.csv"),read(folder/"partition.json")["inherited_cuts"],None)
    through = set()
    received = {}
    details = []
    for row in clips:
        a,b,x,y,n = (int(row[k]) for k in ("anchor","donor","new_anchor","new_donor","links"))
        links = joints[offset:offset+n]
        offset += n
        require(n>=2 and len(links)==n and np.all(np.sort(links[:,:2],axis=1)==sorted((x,y))) and
                ancestor[x]==a and ancestor[y]==b and b not in received and
                int(size[y])==int(row["new_donor_pixels"]) and int(original[b])==int(row["donor_pixels"]) and
                active[x] and new["root"][x]==new["root"][y], "Transfer changed its material")
        if a in received:
            require(received[a]==x, "An attachment used the stationary remainder")
            through.add(x)
        received[b] = y
        group=int(new["root"][y])
        details.append(dict(parent=x,child=y,component=group,new_group=group in added,
                            small_anchor=bool(original[a]<256),small_island=bool(original[b]<256),
                            small_cut=bool(float(row["moved"])<256),moved=int(size[y]),credit=new_pixels[y],
                            links=n,fresh=int((links[:,2]>=first_new).sum())))
    require(offset==len(joints) and len(details)==history["landings"]["attachments"] and
            sum(r["fresh"] for r in details)==history["additional_joints_from_rescan"],
            "Unrecorded joints or attachments")
    small = [r for r in details if r["small_anchor"] or r["small_island"] or r["small_cut"]]
    carriers = {r["child"] for r in details if r["moved"]<256}
    groups = {r["component"] for r in small if r["new_group"]}
    using_new = [r for r in details if r["fresh"]]
    return dict(attachments=len(details),small=len(small),tiny_donors=sum(t["small_island"] for t in details),
                small_cut_only=sum(t["small_cut"] and not t["small_island"] for t in details),
                small_relays=len(carriers & through),small_part_credit=sum(t["credit"] for t in details if t["moved"]<256),
                new_groups=len(added),groups_with_small=len(groups),new_group_credit=sum(group_credit[x] for x in added),
                group_credit_with_small=sum(group_credit[x] for x in groups),
                fresh_attachments=len(using_new),fresh_links=sum(t["fresh"] for t in details),
                groups_on_fresh=len({r["component"] for r in using_new if r["new_group"]}),
                groups=[dict(component=x,credit=group_credit[x],uses_small=x in groups) for x in sorted(added)],
                details=details)


def compare(control, trial):
    baseline = read(control/"campaign.json")
    job = read(trial/"campaign.json")
    parent = Path(job["control"])
    for key in ("control","contract","old_result","old_score","placement","seams","openings",
                "whole","gather","pivots","relay","separate_points","refit_chain","detach",
                "follow","angles","main_chains","explore","count_groups","spread","fronts",
                "islands","trim_seams","reroute","isolate_main","fit_joints","refit_whole"):
        require(baseline.get(key)==job.get(key),"Inconsistent comparison input "+key)
    require(job["small_pieces"] and job["refit_whole"] and not baseline["supplement"] and
            bool(job["supplement"])==bool(baseline.get("small_pieces")),
            "Compare whole refits to small pieces, or small pieces without and with a scan")
    prior = validate(parent)
    source = credits(prior)

    def check(run,campaign):
        extra = campaign["supplement"]
        scan = Path(extra["path"]) if extra else None
        radius = read(scan/"rescan.json")["radius"] if scan else None
        require(sha(Path(campaign["executable"]))==campaign["binary"],"Changed executable")
        selected,_ = select_recovery(parent,run,campaign["binary"],scan,radius,
                          reroute=campaign["reroute"],refit_whole=True,pair_edges=bool(campaign.get("pair_edges")),
                          groups_first=bool(campaign.get("groups_first")),portion_support=bool(campaign.get("portion_support")),
                          receiver_fits=bool(campaign.get("receiver_fits")),
                          small_pieces=bool(campaign.get("small_pieces")),isolate_main=bool(campaign.get("isolate_main")))
        atlas = validate(selected)
        credited = credits(atlas)
        require(not source-credited,"Regression against parent")
        return atlas,credited,scan

    left,before,_ = check(control,baseline)
    right,after,scan = check(trial,job)
    detail = {}
    if not right.samefile(prior):
        detail=attachments(prior,right,source,after,read(trial/"history_check.json"))
    won,lost=after-before,before-after
    return dict(parent=sha(prior/"score.json"),control=sha(left/"score.json"),trial=sha(right/"score.json"),
                gain=sum((after-source).values()),control_gain=sum((before-source).values()),
                added=sum(won.values()),lost=sum(lost.values()),net=sum(won.values())-sum(lost.values()),
                improved=len(won),declined=len(lost),scan=probe_summary(prior,scan) if scan else None,
                control_binary=baseline["binary"],trial_binary=job["binary"],**detail,
                note="A small attachment uses a piece below 256 pixels or a cut estimated below that area. "
                     "Group credit includes all new material on the group. Only the net comparison measures "
                     "the change against the sibling run.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for option in ("control","trial","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),"Choose a fresh output path")
    result=compare(args.control.resolve(strict=True),args.trial.resolve(strict=True))
    save(args.out,result)
    print({k:v for k,v in result.items() if k not in ("details","groups","note")})
