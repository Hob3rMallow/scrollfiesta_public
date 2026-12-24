"""Measure the connected free side of a projected join without moving any geometry."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np

from global_closeup import read,save,sha,require
from global_closeup_main_join import identity
from global_closeup_benchmark import execute
from global_closeup_score import rows
from global_closeup_metrics import MAP,ISLAND


def summarize(base,out):
    m=np.fromfile(base/'map.bin',MAP)
    mass=np.fromfile(base.parent/'components.bin',ISLAND)['pixels']
    active={int(t['component']) for t in rows(base/'result/components.csv') if t['qualified']=='1'}
    top={};first={};available=set()
    counters=Counter()
    for t in rows(out/'projected.csv'):
        a,d=map(int,(t['anchor'],t['donor']))
        size,pin,owner,other,seam,free,connected,both,value=[int(t[k]) for k in
            ('faces','pinned','anchor_overlap','other_overlap','seam_overlap','free','connected','second_reached','estimated_area')]
        require(m['root'][a] in active and m['root'][d] not in active and m['depth'][a]<6 and m['depth'][d]<6
                and t['first']!=t['support'] and 6<=float(t['span'])<=96 and 0<=float(t['error'])<=1
                and size==pin+owner+other+seam+free and 0<=connected<=free and (not both or connected)
                and both in (0,1),'Bad projection')
        available.add(d)
        counters['tested']+=1
        counters['starting_edge_free']+=int(connected>0)
        counters['both_reached']+=both
        if d not in first or value>first[d]:first[d]=value
        if d not in top or (both*value,value)>(int(top[d]['second_reached'])*int(top[d]['estimated_area']),
                                             int(top[d]['estimated_area'])):top[d]=t
    groups=Counter()
    for d,t in top.items():
        for k in ('faces','pinned','anchor_overlap','other_overlap','seam_overlap','free','connected'):
            groups[k]+=int(t[k])
        if int(t['second_reached']):groups['reaches_both']+=int(t['connected'])
    reached={i:int(r['estimated_area']) for i,r in top.items() if int(r['second_reached'])}
    amount=sum(min(v,int(mass[i])) for i,v in reached.items())
    return dict(tests=counters,donors=len(available),owner_pixels=sum(int(mass[k]) for k in available),
                free_donors=sum(v>0 for v in first.values()),both_donors=len(reached),estimated_both=amount,
                best_by_donor=groups,largest=[top[k] for k in sorted(reached,key=reached.get,reverse=True)[:20]],
                scope='Survey of overlapping placements with a second scan witness on the donor island. All area estimates precede selection, retained mask claims and mesh validation. No recovery credit.')


def run(control,out,exe,threads,links=False):
    old=identity(control,out,exe,False,'groups')
    source=read(control/'result.json')
    base=Path(source['atlas'])
    out.mkdir(parents=True,exist_ok=False)
    op='fit-group-cuts' if links else 'project-groups'
    result=execute([exe,op,source['source'],base,out,threads],out,'projections',threads)
    print((out/'projections.log').read_text(errors='replace')[-425:],flush=True)
    require(result['rc']==0 and old==identity(control,out,exe,False,'groups'),'Failed projection or changed input')
    if links:
        counts=Counter()
        for r in rows(out/'pivots.csv'):
            n=int(r['links'])
            require(n>=2 and int(r['a'])<int(r['b']) and r['first']!=r['support'] and
                    6<=float(r['span'])<=96 and 0<=float(r['worst_error'])<=.95,'Invalid contour witness')
            counts[n]+=1
        save(out/'offers.json',dict(control=old,run=result,table=sha(out/'pivots.csv'),
                                    proposals=sha(out/'pivots.bin'),counts=counts))
        print('Offered',sum(counts.values()),'by number of real links',counts)
        return
    report=summarize(base,out)
    save(out/'projection.json',dict(control=old,run=result,table=sha(out/'projected.csv'),**report))
    print({k:v for k,v in report.items() if k!='largest'})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for key in ('control','out','exe'):cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--threads',type=int,default=10,choices=range(1,65))
    cli.add_argument('--links',action='store_true',help='Fit both actual bridges for a face-preserving cut')
    args=cli.parse_args()
    run(args.control.resolve(strict=True),args.out.resolve(),args.exe.resolve(strict=True),args.threads,args.links)
