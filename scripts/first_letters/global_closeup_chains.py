"""Nominate supported paths, including small-to-small steps. These are not accepted joins."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import heapq
import math

import numpy as np

from global_closeup import read, require
from global_closeup_metrics import ISLAND


@dataclass(slots=True)
class Route:
    proposal: int
    anchor: int
    donor: int
    area: float
    outside: float
    cost: float
    span: float
    links: int
    quality: float
    value: float

    def ranking(self):
        return (self.value * min(1,self.links/5) * min(1,self.span/20), self.quality, -self.proposal)


def nominate(prior,minimum,keep=None,trim_main=False,pack=False):
    # The smallest graph unit is an edge-connected piece. Coincident corners
    # constrain placement but cannot make a path reach the area requirement.
    data=np.fromfile(prior/"components.bin",dtype=ISLAND)
    region=data["section"]
    area=data["pixels"].astype(np.int64)
    levels={}
    source=Path(read(prior/"source.json")["parent"])
    with (source/"active/placements.csv").open() as h:
        for r in csv.DictReader(h):
            levels[int(r["section"])]=int(r["depth"])
    with (source/"result/sections.csv").open() as h:
        records=[(levels[int(r["region"])],int(r["f_begin"])) for r in csv.DictReader(h)]
    depths=np.asarray([r[0] for r in records],"i4")[region]
    protected=set()
    if trim_main:
        # Every face of a previously qualifying component has the same
        # flag. Use its representative, then recheck every cut face in C++.
        flags=np.memmap(source/"qualifying_faces.u8",mode="r",dtype="u1")
        for i in np.flatnonzero(area>=250000):
            if flags[records[region[i]][1]+int(data["local"][i])]:
                protected.add(int(i))
    options=defaultdict(list)
    ranking={}
    with (prior/"wide.csv").open() as h:
        for r in csv.DictReader(h):
            if r["verdict"]!="measured" or int(r["links"])<minimum:
                continue
            a,b=int(r["anchor"]),int(r["donor"])
            p,cut=float(r["moved"]),float(r["cut"])
            if p<256 or cut<=0 or float(r["span"])<6:
                continue
            if depths[a]>=6 or depths[b]>=6 or region[a]==region[b]:
                continue
            take=float(r["donor_tray"])*min(1,p/int(area[b]))
            if cut>min(3000,.045*p) and not (pack and area[b]<250000 and
                                            cut<=min(4000,.10*p) and take>=6*cut):
                continue
            damage=cut+float(r["cut_measured"])
            # A contour that costs more than the tray material it could
            # recover needs a direct, independently qualifying recipient.
            benefit=float(r["benefit"])
            if area[b]>=250000:
                if not trim_main or b in protected or area[a]>=250000 or float(r["donor_tray"])>0:
                    continue
                # Preserve the original main on its own merit. Count every
                # stranded pixel, even if the fragment could later rejoin.
                loss=int(area[b])-p
                credit=float(r["receiver_tray"])
                if (p<max(251000,.97*int(area[b])) or cut>.005*int(area[b]) or loss>.2*credit):
                    continue
                benefit=credit-loss-3*damage
                if benefit<=0:
                    continue
            if not benefit and take<=3*damage:
                continue
            if pack and area[b]<250000 and not benefit and int(area[a])+p>=251000:
                benefit=take-3*damage
            proposal=int(r["proposal"])
            links=int(r["links"])
            quality=float(r["quality"])/links
            confidence=quality*math.sqrt(min(links,24))*math.sqrt(min(80.,float(r["span"])))
            weight=confidence*(p/int(area[b]))*math.sqrt(p)/(1+damage*32/p)
            move=Route(proposal,a,b,p,float(r["remainder"]),damage,float(r["span"]),links,weight,benefit)
            if area[b]<250000:
                options[a].append(move)
            ranking[proposal,b]=move
    # Pre-existing whole bridges are opportunities for routing. The native
    # stitcher rechecks witness ownership and all physical constraints later.
    whole=defaultdict(list)
    with (prior/"proposals.csv").open() as h:
        for r in csv.DictReader(h):
            if r["verdict"]!="possible" or r["internal"]=="1":
                continue
            a,b=int(r["a"]),int(r["b"])
            if max(depths[a],depths[b])>=6:
                continue
            whole[a].append(b)
            whole[b].append(a)

    occupied=set()
    anchors=set()
    cuts=[]
    stats=Counter()
    ready={int(i):int(depths[i]) for i in np.flatnonzero((area>=250000)&(depths<6))}

    def add(move,why):
        a,b=move.anchor,move.donor
        require(region[b] not in occupied,"Repeated donor")
        occupied.add(region[b])
        anchors.add(region[a])
        stats[why]+=1
        cuts.append((move.proposal,b))

    # A high-value direct promotion should not disappear because a small
    # neighbouring island has a path through it. Keep this initial matching.
    if keep is not None:
        initial=[ranking[int(i),int(k)] for i,k in np.fromfile(keep,dtype="<i4").reshape(-1,2)]
    else:
        initial=sorted((x for x in ranking.values() if x.value>0),key=Route.ranking,reverse=True)
    for move in initial:
        a,b=move.anchor,move.donor
        if keep is None and (region[b] in occupied or region[b] in anchors or region[a] in occupied or
                (region[a] in anchors and area[a]<250000)):
            continue
        add(move,"retained" if keep is not None else "main" if area[b]>=250000 else "direct")
        d=1+int(max(depths[a],depths[b]))
        ready[a]=min(ready.get(a,6),d)
        ready[b]=d

    if keep is not None and trim_main:
        for move in sorted((m for m in ranking.values() if area[m.donor]>=250000),
                           key=Route.ranking, reverse=True):
            a,b=move.anchor,move.donor
            if (region[b] in occupied or region[b] in anchors or region[a] in occupied or
                    region[a] in anchors or a in ready):
                continue
            add(move,"main")
            ready[a]=1+int(max(depths[a],depths[b]))

    if pack and keep is not None:
        # Permit an unused alternative for a failed direct promotion. Record
        # several donors for the same anchor. C++ packs against its current
        # footprint and rechecks the exact gain and geometry at publication.
        for move in sorted((m for m in ranking.values() if m.value>0 and area[m.donor]<250000),
                           key=Route.ranking, reverse=True):
            a,b=move.anchor,move.donor
            if region[b] in occupied or region[b] in anchors or region[a] in occupied:
                continue
            add(move,"alternate")
            d=1+int(max(depths[a],depths[b]))
            ready.setdefault(a,d)
            ready[b]=d

    # Attach smaller material to either side of a likely promotion. A
    # previously clipped donor may receive on the *surviving* portion only.
    # The remap stage detects endpoints that fell off the moving portion.
    for wave in range(1,7):
        fronts=[k for k,d in ready.items() if d==wave-1]
        for a in fronts:
            for b in whole.get(a,()):
                if b not in ready and region[b] not in occupied and depths[b]<wave:
                    ready[b]=wave
        offers={}
        for a,d in ready.items():
            if d>=wave:
                continue
            for move in options.get(a,()):
                b=move.donor
                if b in ready or depths[b]>=wave or region[b] in occupied or region[b] in anchors:
                    continue
                key=region[b]
                if key not in offers or offers[key].quality<move.quality:
                    offers[key]=move
        for move in offers.values():
            add(move,"extension")
            ready[move.donor]=wave

    if pack:
        # Stars miss long strings of fragments where no member has enough
        # immediate neighbours. Search outward, without reserving anything
        # until a complete route over the original area threshold exists.
        # A search is a nomination only. Failed placements are reversible.
        blocked=occupied|anchors
        candidates={a:[m for m in moves if region[m.donor] not in blocked and m.donor not in ready]
                    for a,moves in options.items() if region[a] not in blocked and a not in ready}
        for root in sorted(candidates,key=lambda k:(-int(area[k]),k)):
            if region[root] in occupied or region[root] in anchors or root in ready:
                continue
            pending=[]
            used={region[root]}
            def expand(a,level):
                if level>=6:
                    return
                for move in candidates.get(a,()):
                    b=move.donor
                    if b in ready or region[b] in occupied or region[b] in anchors or region[b] in used:
                        continue
                    depth=1+max(level,int(depths[b]))
                    heapq.heappush(pending,(-move.quality*math.sqrt(move.area),move.proposal,b,depth))
            expand(root,int(depths[root]))
            total=int(area[root])
            steps=[]
            while pending and len(steps)<40 and total<258000:
                _,i,b,level=heapq.heappop(pending)
                if region[b] in used:
                    continue
                move=ranking[i,b]
                used.add(region[b])
                total+=move.area
                steps.append((move,level))
                expand(b,level)
            if total>=251000:
                for move,level in steps:
                    add(move,"tree")
                    ready[move.donor]=level
                ready[root]=6
        # Try the next best unrelated receiver if contour packing rejects
        # the first one. The solver allows only one award per donor.
        extras=Counter()
        keys=set(cuts)
        for move in sorted(ranking.values(),key=lambda m:m.quality,reverse=True):
            a,b=move.anchor,move.donor
            if (a in ready and area[b]<250000 and (move.proposal,b) not in keys
                    and extras[region[b]]<3 and region[b] not in anchors):
                extras[region[b]]+=1
                cuts.append((move.proposal,b))
        stats["fallback"]=sum(extras.values())
        return cuts,dict(stats)

    # Build disjoint, still-subthreshold stars. A centre can receive several
    # compatible independent donors in the same round. Only start clusters
    # that have a route to 250k in the area ledger, excluding new bridge area.
    stars=[]
    for a,edges in options.items():
        if a in ready or region[a] in occupied:
            continue
        edges=sorted((x for x in edges if x.donor not in ready and region[x.donor] not in occupied),
                     key=lambda m:-m.quality)
        if not edges:
            continue
        reach=int(area[a])+sum(m.area for m in edges)
        if reach>=251000:
            stars.append((reach,a,edges))
    for _,a,edges in sorted(stars,key=lambda t:(-area[t[1]],-t[0],t[1])):
        if a in ready or region[a] in occupied:
            continue
        chosen={}
        for move in edges:
            b=move.donor
            if b not in ready and region[b] not in occupied and region[b] not in anchors:
                chosen.setdefault(region[b],move)
        if int(area[a])+sum(m.area for m in chosen.values())<251000:
            continue
        for move in chosen.values():
            add(move,"cluster")
            ready[move.donor]=6
        ready[a]=6
    return cuts,dict(stats)
