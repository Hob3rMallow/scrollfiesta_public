"""Diagnostic bounds on already meshed area under optimistic seam connectivity."""
from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from global_closeup import read, require, save, sha


def aligned(folder,components,pairs,match):
    same=match["cosine"]>0
    if read(folder/"source.json").get("orient"):
        path=folder/"orientation.i8"
        require(read(folder/"orientation.json")["sha256"]==sha(path),"Changed sign overlay")
        sign=np.fromfile(path,"i1")
        require(np.all(np.abs(sign)==1) and len(sign)>components["section"].max(),"Incomplete orientations")
        # Clipping saves the parent probes after orient_matches. Mirror
        # Coast::read_files and do not undo that sign on a second read.
        if not (folder/"excluded.i32").is_file():
            reverse=sign[components["section"][pairs[:,0]]]!=sign[components["section"][pairs[:,1]]]
            same ^= reverse
    return same


def support_bound(n,components,edges):
    """Upper bound on the number of independent joins per component pair."""
    # The same half-edge can have multiple mates in the staggered search.
    # Count its distinct observations once, including reversed records.
    take=components[:,0]<components[:,1]
    low=np.where(take,components[:,0],components[:,1])
    high=np.where(take,components[:,1],components[:,0])
    codes=low.astype(np.int64)*n+high
    def distinct(a,b):
        v=np.where(take,a,b)
        order=np.lexsort((v,codes))
        ids=codes[order]
        unique=np.r_[True,(np.diff(ids)!=0)|(np.diff(v[order])!=0)]
        starts=np.flatnonzero(np.r_[True,np.diff(ids)!=0])
        return ids[starts],np.add.reduceat(unique,starts,dtype=np.int64)
    if not len(edges):
        return np.empty((0,2),np.int32),np.empty(0,np.int64)
    ids,left=distinct(edges[:,0],edges[:,1])
    other,right=distinct(edges[:,1],edges[:,0])
    require(np.array_equal(ids,other),"Inconsistent edge keys")
    return np.column_stack(divmod(ids,n)).astype(np.int32),np.minimum(left,right)


def arrays(folder):
    if (folder/"source.json").is_file() and "cut" in read(folder/"source.json"):
        info=read(folder/"source.json")["cut"]
        prior=Path(info["extended"]).parent if "extended" in info else Path(info["prior"])
        source=sha(folder/"source.json")
        receipt=read(folder/"clip.json")
        require(info.get("keep_faces") and not receipt["rc"] and
                receipt["inputs"]==sha(prior/"source.json"),"Need a verified full-face partition")
        for stage in ("bridge","ledger"):
            step=read(folder/(stage+".json"))
            require(not step["rc"] and step["inputs"]==source,"Incomplete partition "+stage)
        stats=read(folder/"partition.json")
        require(stats["before"]==stats["retained"] and stats["faces_removed"]==0 and
                stats["inherited_probes"]*24==(folder/"matches.bin").stat().st_size,
                "Incomplete surface or probe transfer")
    else:
        require(read(folder/"seams.json")["rc"]==0,"Need completed physical boundary search")
    components=np.fromfile(folder/"components.bin",dtype=[("section","<i4"),("root","<i4"),("pixels","<u8")])
    exposed=np.memmap(folder/"halfedges.bin",mode="r",dtype="<i4").reshape(-1,3)
    matches=np.fromfile(folder/"matches.bin",dtype=[("edges","<i4",2),("gap","<f4"),("deviation","<f4"),
                                                   ("cosine","<f4"),("facing","<f4")])
    return components,exposed,matches


def installed_contacts(trial,pairs,clear):
    """Include installed seams even if refitting that exact pose would fail today."""
    dtype=np.dtype([("ends","<i4",2),("match","<i4"),("faces","<i4",(2,3)),("pad","<i4"),("quality","<f8")])
    path=trial/"joints.bin"
    joints=np.fromfile(path,dtype)
    require(path.stat().st_size==len(joints)*dtype.itemsize and len(joints)==read(trial/"plan.json")["joints"],
            "Incomplete installed seams")
    ids=joints["match"]
    require(np.all((ids>=0)&(ids<len(pairs))) and len(np.unique(ids))==len(ids) and clear[ids].all(),
            "Invalid installed contact")
    ends=np.sort(pairs[ids],axis=1)
    require(np.array_equal(ends,np.sort(joints["ends"],axis=1)),"Different installed endpoints")
    return np.unique(ends,axis=0)


def potential(folder,out,installed=None):
    """Upper limits on mask recovery for a fixed contact graph, not estimates of valid joins."""
    components,edge,match=arrays(folder)
    size=components["pixels"].astype(np.int64)
    n=len(size)
    masses=np.zeros(n,np.int64)
    alternatives=[]
    with (folder/"claims.csv").open() as f:
        next(f)
        for s in f:
            _,amount,first,*other=s.strip().rstrip(",").split(",")
            if other:
                alternatives.append((int(amount),np.asarray([first,*other[0].split()],dtype=int)))
            else:
                masses[int(first)]+=int(amount)
    available=int(masses.sum())+sum(m for m,_ in alternatives)
    original=read(folder/"tray.json")["covered"]
    require(0<=available<=original,"Wrong mask count")
    profile=np.fromfile(folder/"profiles.bin",dtype=[("counts","u1",8),("worst","<f4"),("minimum","<f4")])
    require(len(profile)==len(match),"Profile count differs")
    clear=(profile["counts"][:,0]>0)&(profile["counts"][:,0]==profile["counts"][:,1])
    pairs=edge[match["edges"],2]
    oriented=aligned(folder,components,pairs,match)
    total=read(Path(read(folder/"source.json")["parent"])/"score/score.json")["original"]["total"]
    previous=0
    fixed=np.empty((0,2),dtype=np.int32)
    if installed is not None:
        require(installed.parent.samefile(folder),"Choose an assembly on this partition")
        score=read(installed/"score.json")
        audit=read(installed/"validation/audit.json")
        require(score["mesh"]["mesh_readback"] and score["mesh"]["faces"]==audit["faces"] and
                not audit["remaining_conflicts"] and not audit["incident"] and
                not score.get("cuts",{}).get("rollback_required"),"Need a checked assembly")
        previous=score["retention"]["credited_pixels"]
        fixed=installed_contacts(installed,pairs,clear)
    rows=[]
    def describe(label,links):
        included=np.concatenate([links,fixed]) if len(fixed) else links
        graph=coo_matrix((np.ones(len(included),dtype='i4'),(included[:,0],included[:,1])),shape=(n,n))
        count,root=connected_components(graph,directed=False)
        area=np.bincount(root,weights=size)
        ok=area[root]>=250000
        gain=int(masses[ok].sum())+sum(m for m,ids in alternatives if np.any(ok[ids]))
        require(previous<=gain<=available,"Contact bound omitted installed recoveries")
        record=dict(policy=label,links=len(links),groups=int(count),largest=int(area.max()),gain=gain,
                    blocked=available-gain,floor_percent=(original-gain)*100/total)
        print(label,len(links),f"{gain:,} possible, at least {record['floor_percent']:.3f}% remaining, largest {area.max():,.0f}")
        rows.append(record)
    def accepted(file,minimum=1):
        with (folder/file).open() as f:
            return np.array([(int(r["a"]),int(r["b"])) for r in csv.DictReader(f)
                             if r["verdict"]=="possible" and int(r["links"])>=minimum],
                            dtype="<i4").reshape(-1,2)
    if installed is not None:
        describe("installed_only",np.empty((0,2),np.int32))
    whole=accepted("proposals.csv")
    describe("whole",whole)
    if (folder/"collision.csv").exists():
        if "cut" in read(folder/"source.json"):
            receipt=read(folder/"diagnose.json")
            require(not receipt["rc"] and receipt["inputs"]==sha(folder/"source.json"),
                    "Incomplete collision diagnostics")
        # Separate a pair with one possible joint from one that can
        # meet the two-joint nomination rule on the same measured pose.
        partial=accepted("collision.csv")
        describe("whole_and_local",np.concatenate([whole,partial]))
        describe("whole_and_two_joint",np.concatenate([whole,accepted("collision.csv",2)]))
        if (folder/"wide.csv").exists():
            if "cut" in read(folder/"source.json"):
                receipt=read(folder/"survey.json")
                require(not receipt["rc"] and receipt["inputs"]==sha(folder/"source.json"),
                        "Incomplete contour measurements")
            with (folder/"wide.csv").open() as f:
                cuts={(min(a,b),max(a,b)) for row in csv.DictReader(f)
                      if row["verdict"]=="measured" and int(row["links"])>=2 and
                      float(row["span"])>=6 and float(row["moved"])>=256
                      for a,b in [(int(row["anchor"]),int(row["donor"]))]}
            require(cuts.issubset(set(map(tuple,partial))),"Contour pair absent from collision graph")
            measured=np.array(sorted(cuts),dtype="<i4").reshape(-1,2)
            describe("whole_and_measured_contour",np.concatenate([whole,measured]))
    for name,include in (("clear_oriented",clear&oriented),("clear",clear),
                         ("all",np.ones(len(pairs),dtype=bool))):
        ids,counts=support_bound(n,pairs[include],match["edges"][include])
        for minimum in (3,2,1):
            describe(f"{name}_{minimum}",ids[counts>=minimum])
    out.parent.mkdir(exist_ok=True,parents=True)
    save(out,dict(sheet=read(folder/"source.json")["sheet"],boundary=str(folder),total=total,
                  tray=original,available=available,missing=original-available,profiles=len(match),
                  clear=int(clear.sum()),policies=rows,fixed_pairs=len(fixed),verified_recovery=previous,
                  installed_sha256=sha(installed/"score.json") if installed else None,
                  assumption="No orientation, cycle, overlap, stretch, cut or depth costs beyond the stated policy. "
                             "Only existing islands and listed contacts. Each mask pixel counted once. "
                             "Contact counts use distinct edges on both sides and can overestimate simultaneous matches."))


def summarize(folder):
    components,edge,match=arrays(folder)
    size=components["pixels"].astype(np.int64)
    total=int(size.sum())
    pairs=edge[match["edges"],2]
    inside=components["section"][pairs[:,0]]==components["section"][pairs[:,1]]
    same=aligned(folder,components,pairs,match)
    print(f"{len(edge):,} free edges, {len(match):,} mutual candidates, "
          f"{int(inside.sum()):,} internal, {int((~same & ~inside).sum()):,} reversed external",flush=True)
    rows=[]
    def describe(label,links):
        if len(links):
            graph=coo_matrix((np.ones(len(links),dtype='u1'),(links[:,0],links[:,1])),shape=(len(size),len(size)))
            count,clusters=connected_components(graph,directed=False)
            weights=np.bincount(clusters,weights=size)
        else:
            count,weights=len(size),size
        small=int(weights[weights<250000].sum())
        result=dict(policy=label,proposed_links=len(links),groups=int(count),
                    effective_tray=small,percent=small*100/total,largest=int(weights.max()),
                    qualifying=int(np.count_nonzero(weights>=250000)))
        rows.append(result)
        print(f"{label}   {result['percent']:.3f}%   largest {result['largest']:,}   {len(links):,} links",flush=True)
    describe("no_seams",[])
    for name,include in (("any_orientation",np.ones(len(match),dtype=bool)),
                         ("same_orientation",same),("within_only",inside),
                         ("external_only",~inside & same),("near",same & (match["gap"]<=9)),
                         ("facing",same & (match["cosine"]>.95) & (match["deviation"]<=1.25)
                                    & (match["gap"]<=14) & (match["facing"]>=.60))):
        contacts,counts=support_bound(len(size),pairs[include],match["edges"][include])
        for n in (1,2,3,6,12):
            describe(f"{name}_{n}",contacts[counts>=n])
    save(folder/"bounds.json",dict(schema="seam-graph-bound-v1",total=total,edges=len(edge),matches=len(match),
         same_section=int(inside.sum()),reversed_cross_section=int((~same & ~inside).sum()),
         note="Diagnostic only. Assumes every proposed link is valid, ignoring cycles, geometry, new area and duplicates.",
         policies=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--potential",type=Path,help="Report mask-area bounds before or after a face-preserving partition")
    p.add_argument("--installed",type=Path,help="Include the checked assembly's actual joins in every bound")
    args=p.parse_args()
    if args.potential:
        potential(args.folder,args.potential,args.installed)
    elif args.installed:
        p.error("--installed needs --potential")
    else:
        summarize(args.folder)
