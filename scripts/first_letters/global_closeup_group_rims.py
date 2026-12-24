"""Shortlist and measure both directions of joins between unqualified groups."""
from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import validate, records
from global_closeup_direct_rims import live
from global_closeup_graph import arrays, support_bound
from global_closeup_metrics import ISLAND, MAP
from global_closeup_score import rows


def sizes(prior):
    size=np.fromfile(prior.parent/'components.bin',ISLAND)['pixels'].astype('i8')
    root=np.fromfile(prior/'map.bin',MAP)['root']
    area=np.bincount(root,weights=size,minlength=len(size)).astype('i8')
    return size,root,area


def prepare(parent,physical,out,minimum):
    atlas=validate(parent)
    proof=dict(score=sha(atlas/'score.json'),map=sha(atlas/'map.bin'),joints=sha(atlas/'joints.bin'),
               clearance=sha(physical/'clearance.u8'))
    if (physical/'bounds.json').exists():
        saved=read(physical/'bounds.json')
        require(all(saved[k]==v for k,v in proof.items()),'Different placement or clearance data')
    else:
        record=read(physical/'physical.json')
        require(not record['rc'] and record['inputs']==sha(atlas.parent/'source.json') and
                Path(record['cmd'][3]).samefile(atlas),'Different internal clearance scan')
    parts,edges,m=arrays(atlas.parent)
    size,root,area=sizes(atlas)
    good=live(atlas)
    status=np.fromfile(physical/'clearance.u8','u1')
    require(len(status)==len(m) and 0<minimum<=250000,'Invalid clearance or size limit')
    e=m['edges'][status>=5]
    c=edges[e,2]
    small=~good[c[:,0]] & ~good[c[:,1]]
    pairs,bound=support_bound(len(parts),c[small],e[small])
    pairs,bound=pairs[bound>=2],bound[bound>=2]
    # Each direction carries only the actual donor. An anchor retains
    # all installed members. A measured cut can still be much smaller.
    options=[]
    for (x,y),n in zip(pairs,bound):
        for a,d in ((x,y),(y,x)):
            if area[root[a]]>=250000 or size[d]>=250000:continue
            available=int(area[root[a]]+size[d])
            if available>=minimum:options.append((available,int(d),int(a),int(n),int(size[d])))
    options.sort(key=lambda t:(-t[0],t[1],t[2]))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'pairs.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['rank','donor','anchor','independent_bound','donor_pixels'])
        for i,r in enumerate(options,1):w.writerow([i,*r[1:]])
    summary=dict(small_pairs=len(pairs),directed=len(options),one_step=sum(r[0]>=250000 for r in options))
    save(out/'priority.json',dict(parent=str(parent.resolve()),physical=proof['clearance'],minimum=minimum,
                                 pairs=sha(out/'pairs.csv'),score=proof['score'],**summary))
    return summary


def measure(shortlist,probe,control,out):
    priority=read(shortlist/'priority.json')
    parent=Path(priority['parent'])
    prior=validate(parent)
    job=read(control/'campaign.json')
    require(job['old_score']==priority['score']==sha(prior/'score.json') and
            job['old_result']==sha(parent/'result.json') and job['placement']==sha(prior/'map.bin') and
            priority['pairs']==sha(shortlist/'pairs.csv'),'Different original geometry or candidates')
    size,root,area=sizes(prior)
    pairs={(int(r['anchor']),int(r['donor'])) for r in rows(shortlist/'pairs.csv')}
    require(len(pairs)==priority['directed'],'Repeated direction')
    first=sum(1 for f in ('diagnostic.bin','proposals.bin') for _ in records(prior.parent/f))
    proposals={}
    for i,(row,(a,b,n,_)) in enumerate(zip(rows(probe/'pivots.csv'),records(probe/'pivots.bin'),strict=True),first):
        require((a,b,n)==tuple(int(row[k]) for k in ('a','b','links')) and
                row['alternate']=='10' and n>=2 and ((a,b) in pairs or (b,a) in pairs),'Unexpected paired fit')
        proposals[i]=(a,b)
    base,new=Counter(),Counter()
    def tally(table,source,guided):
        for r in rows(source):
            a,d,k=int(r['anchor']),int(r['donor']),int(r['proposal'])
            if guided:
                if k<first:continue
                require((min(a,d),max(a,d))==proposals[k],'Unknown placement')
            if (a,d) not in pairs or r['verdict']!='measured':continue
            require(int(r['support'])>=2 and float(r['span'])>=6,'Unconfirmed small pair')
            table[a,d]=max(table[a,d],float(r['moved']))
    tally(base,control/'partition/openings.csv',False)
    tally(new,probe/'openings.csv',True)
    def describe(table):
        best=Counter()
        for (a,d),w in table.items():best[int(root[a]),d]=max(best[int(root[a]),d],min(w,int(size[d])))
        available=Counter()
        for (k,d),w in best.items():available[k]+=w
        return dict(measured=len(table),single=sum(int(area[k])+w>=250000 for (k,d),w in best.items()),
                    combined=sum(int(area[k])+w>=250000 for k,w in available.items()))
    merged=base|new
    stats=dict(poses=len(proposals),control=describe(base),extra=describe(new),union=describe(merged),
               first_measured=len(new.keys()-base.keys()),improved=len(new-base))
    save(out,dict(shortlist=sha(shortlist/'priority.json'),probe=sha(probe/'openings.csv'),
                  control_openings=sha(control/'partition/openings.csv'),**stats,
                  note='Independent measurements on pairs passing the size filter. Single and combined count potential thresholds before competition, exact pixel recount and new placements. No new groups or credit are claimed.'))
    return stats


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='mode',required=True)
    for mode,options in [('prepare',('parent','physical','out')),('measure',('shortlist','probe','control','out'))]:
        parser=commands.add_parser(mode)
        for opt in options:parser.add_argument('--'+opt,type=Path,required=True)
        if mode=='prepare':parser.add_argument('--minimum',type=int,default=150000)
    args=vars(p.parse_args())
    require(not args['out'].exists(),'Use a new output path')
    print((prepare if args.pop('mode')=='prepare' else measure)(**args))
