"""Reconcile the normal conventions of frozen sections before proposing physical joins."""
from pathlib import Path
import csv

import numpy as np

from global_closeup import read, require, save, sha


def signs(area, left, right, weights):
    """Signed maximum-spanning forest, followed by deterministic single-section improvements."""
    n=len(area)
    parent=np.arange(n,dtype=int)
    parity=np.ones(n,np.int8)
    count=np.ones(n,dtype=int)

    def root(k):
        sign=1
        while parent[k]!=k:
            sign*=int(parity[k])
            k=int(parent[k])
        return k,sign

    order=np.argsort(-np.abs(weights),kind="stable")
    neighbours=[[] for _ in range(n)]
    for j in order:
        a,b,w=int(left[j]),int(right[j]),float(weights[j])
        neighbours[a].append((b,w))
        neighbours[b].append((a,w))
        x,u=root(a)
        y,v=root(b)
        if x==y:
            continue
        if count[y]>count[x]:
            x,y=y,x
        parent[y]=x
        parity[y]=u*v*(1 if w>0 else -1)
        count[x]+=count[y]
    states=np.asarray([root(i) for i in range(n)],dtype=int)
    groups=states[:,0]
    side=states[:,1].astype(np.int8)
    indices=np.unique(np.r_[left,right]).astype(int)
    for _ in range(8):
        changed=0
        for i in indices:
            balance=sum(w*int(side[k]) for k,w in neighbours[i])
            if balance*side[i]<-1.e-6:
                side[i]*=-1
                changed+=1
        if not changed:
            break
    # There are two equally valid signs per connected set. Preserve the
    # largest possible area in its input orientation without moving a point.
    total=np.bincount(groups,weights=side*area,minlength=n)
    side[total[groups]<0]*=-1
    return side


def orient(folder):
    """Every orientation decision is independent of strip membership or credit."""
    folder=Path(folder)
    meta=read(folder/"source.json")
    require(meta.get("orient") and not (folder/"orientation.i8").exists(),"Need new two-sided scan profiles")
    require(read(folder/"evidence.json")["inputs"]==sha(folder/"source.json"),"Profiles from a different sheet")
    with (Path(meta["parent"])/"result/sections.csv").open() as f:
        ids=[int(r["region"]) for r in csv.DictReader(f)]
    n=len(ids)
    components=np.fromfile(folder/"components.bin",dtype=[("section","<i4"),("root","<i4"),("pixels","<u8")])
    area=np.bincount(components["section"],weights=components["pixels"],minlength=n)
    edge=np.fromfile(folder/"halfedges.bin","<i4").reshape(-1,3)
    matches=np.fromfile(folder/"matches.bin",dtype=[("edge","<i4",2),("gap","<f4"),("dn","<f4"),
                                                    ("cos","<f4"),("facing","<f4")])
    profiles=np.fromfile(folder/"profiles.bin",dtype=[("counts","u1",8),("worst","<f4"),("prominence","<f4")])
    require(len(matches)==len(profiles),"Different orientation inputs")
    clear=(profiles["counts"][:,0]>0)&(profiles["counts"][:,0]==profiles["counts"][:,1])
    reliable=(clear & (profiles["worst"]<=1.5) & (np.abs(matches["cos"])>=.94) &
              (matches["facing"]>=.45) & (matches["dn"]<=1.3) & (matches["gap"]<=24))
    if meta.get("stagger"):
        # Extra choices of mate for one edge do not constitute additional
        # independent evidence for flipping the entire source section.
        primary=np.fromfile(folder/"primary.i32","<i4")
        require(len(primary)==1 and 0<=primary[0]<=len(matches),"Bad primary match count")
        reliable[primary[0]:]=False
    selected=matches[reliable]
    a,b=selected["edge"].T
    sa,sb=components["section"][edge[selected["edge"],2]].T
    low=np.minimum(sa,sb).astype(np.int64)
    high=np.maximum(sa,sb)
    i=np.where(sa<sb,a,b)
    j=np.where(sa<sb,b,a)
    key=low*n+high
    order=np.argsort(key,kind="stable")
    start=np.flatnonzero(np.r_[True,np.diff(key[order])!=0]) if len(key) else np.empty(0,int)
    left,right=np.divmod(key[order[start]],n)
    weight=selected["cos"].astype(float)*selected["facing"]/(1+selected["dn"]+.03*selected["gap"])
    signed=np.add.reduceat(weight[order],start)
    total=np.add.reduceat(np.abs(weight[order]),start)
    # Require three observations and independent edges on both sides.
    independent=((np.minimum.reduceat(i[order],start)!=np.maximum.reduceat(i[order],start))&
                 (np.minimum.reduceat(j[order],start)!=np.maximum.reduceat(j[order],start)))
    good=((left!=right)&(np.diff(np.r_[start,len(key)])>=3)&independent&(np.abs(signed)>=.85*total))
    left,right,signed=left[good],right[good],signed[good]
    side=signs(area,left,right,signed)
    agrees=side[left]*side[right]*signed>0
    used=side[sa]*side[sb]*selected["cos"]>0
    before=int((selected["cos"]>0).sum())
    metrics=dict(sections=n,flipped=int((side<0).sum()),area_flipped=int(area[side<0].sum()),
                 matches=len(matches),opposite=int((matches["cos"]<0).sum()),
                 opposite_clear=int((clear&(matches["cos"]<0)).sum()),reliable=len(selected),
                 aligned_before=before,aligned_after=int(used.sum()),constraints=len(signed),
                 retained=int(agrees.sum()),disagreements=int((~agrees).sum()),
                 retained_weight=float(np.abs(signed[agrees]).sum()),total_weight=float(np.abs(signed).sum()))
    # Never impose a convention that reduces the independent scan-backed
    # agreement in the registered generation as a whole.
    if metrics["aligned_after"]<before:
        side.fill(1)
        metrics.update(flipped=0,area_flipped=0,aligned_after=before,reverted=True)
    with (folder/"directions.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["section","area","normal_sign"])
        writer.writerows(zip(ids,area.astype(int),side))
    side.tofile(folder/"orientation.i8")
    metrics.update(input_hash=sha(folder/"source.json"),sha256=sha(folder/"orientation.i8"))
    save(folder/"orientation.json",metrics)
    print(metrics)
