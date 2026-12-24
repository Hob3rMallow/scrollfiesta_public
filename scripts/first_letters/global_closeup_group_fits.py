"""Measure whether an unqualified joined group could move intact at a measured contact."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from global_closeup import read, require, save, sha, storage, verify
from global_closeup_benchmark import execute
from global_closeup_compare_extensions import validate
from global_closeup_metrics import MAP
from global_closeup_score import rows


def reachable(edges, area, primary):
    """Unchecked transitive fit bound for just the whole-group proposals."""
    links=defaultdict(set)
    for a,b in edges:
        links[a].add(b)
        links[b].add(a)
    eligible=set()
    components=large=0
    while links:
        pending=[next(iter(links))]
        ids=set()
        while pending:
            i=pending.pop()
            if i not in ids:
                pending.extend(links.pop(i))
                ids.add(i)
        components+=1
        if sum(area[i] for i in ids)>=250000:
            eligible.update(ids)
            large+=1
    return dict(components=components,reaching_threshold=large,
                uncredited_primary=sum(primary[i] for i in eligible))


def summarize(prior, table):
    root=np.fromfile(prior/'map.bin',MAP)['root']
    qualified=np.zeros(len(root),bool)
    for row in rows(prior/'result/components.csv'):
        qualified[int(row['component'])]=int(row['qualified'])!=0
    mass=Counter()
    for claim in rows(prior.parent/'claims.csv'):
        owners=[int(claim['component']),*map(int,claim['alternatives'].split())]
        if not qualified[root[owners]].any():
            mass[int(root[owners[0]])]+=int(claim['pixels'])
    cases=defaultdict(Counter)
    sets=defaultdict(set)
    edges=[]
    area={}
    for entry in rows(table):
        a,b=int(entry['target']),int(entry['source'])
        kind='main' if int(entry['qualified']) else 'pair' if (
            int(entry['target_area'])+int(entry['source_area'])>=250000) else 'chain'
        reason=entry['status']
        require(a!=b and not qualified[b] and int(entry['depth'])<=6 and int(entry['members'])>=2,
                'Invalid joined donor')
        cases[kind][reason]+=1
        if int(entry['open'])>=2:
            sets[kind+'_open'].add(b)
        if reason=='clear':
            require(int(entry['clear'])>=2,'Unsupported intact contact')
            sets[kind+'_clear'].add(b)
            edges.append((a,b))
            for i,key in ((a,'target_area'),(b,'source_area')):
                require(area.setdefault(i,int(entry[key]))==int(entry[key]),'Inconsistent source area')
            if kind=='pair':
                sets['both_sides'].update((a,b))
    return dict(offers=cases,optimistic_graph=reachable(edges,area,mass),source_groups={k:len(v) for k,v in sets.items()},
                uncredited_primary_claims={k:sum(mass[i] for i in v) for k,v in sets.items()},
                note='Each column counts a physical group once. The categories can overlap. '
                     'These are independent fit tests, before raster and joint competition checks. '
                     'The graph ignores direction, competing poses, edge reservations and cumulative depth.')


def page_summary(prior, original, table):
    """Compare direct transfers with all disconnected material left on the old page."""
    mapping=np.fromfile(prior/'map.bin',MAP)
    root,frame=mapping['root'],mapping['frame']
    main={int(r['component']) for r in rows(prior/'result/components.csv') if int(r['qualified'])}
    def measured(path):
        seen=set()
        best={}
        counts=Counter()
        for item in rows(path):
            a,b=int(item['anchor']),int(item['donor'])
            if root[a] not in main:
                continue
            key=(int(item['proposal']),a,b)
            require(root[b] not in main and key not in seen and int(item['depth'])<=6,
                    'Repeated or ineligible main contact')
            seen.add(key)
            counts[item['verdict']]+=1
            if item['verdict']=='measured':
                require(int(item['free'])>=2,'Insufficient free edges')
                moved=float(item['moved'])
                if b not in best or best[b]['pixels']<moved:
                    best[b]=dict(donor=b,receiver=a,pixels=moved,shared=bool(frame[a]==frame[b]))
        return seen,counts,best
    before,counts,old=measured(original)
    after,attempts,new=measured(table)
    require(before<=after,'Missing ordinary contacts in isolated test')
    better=[]
    for b,case in new.items():
        past=old[b]['pixels'] if b in old else 0.
        if case['pixels']>past:
            better.append(dict(**case,previous=past,improvement=case['pixels']-past))
    return dict(before=counts,isolated=attempts,old_donors=len(old),new_donors=len(new.keys()-old.keys()),
                improved=len(better),best_area_increase=sum(x['improvement'] for x in better),
                offers=sorted(better,key=lambda x:-x['improvement']),
                note='Independent measurements of movable area. Unrelated scraps stay on their original page. '
                     'Area estimates ignore competing claims and earn no original pixel credit.')


def run(parent, run, output, exe, threads, pages=False):
    prior=validate(parent)
    directory=run/'partition'
    job=read(run/'campaign.json')
    info=read(directory/'source.json')
    source=Path(info['parent'])
    require(not job['supplement'] and job['islands'] and job['pivots'] and
            Path(job['control']).samefile(parent) and
            job['old_score']==sha(prior/'score.json') and job['old_result']==sha(parent/'result.json') and
            job['placement']==sha(prior/'map.bin') and job['seams']==sha(prior/'joints.bin') and
            job['whole']==sha(prior.parent/'proposals.bin') and job['openings']==sha(prior.parent/'diagnostic.bin') and
            sha(source/'inputs.json')==info['input_hash']==read(parent/'result.json')['input_hash'],
            'Need a matched set of placements on the same frozen partition')
    verify(dict(prior=prior,source=source,placements=directory,**info['physical']),output)
    def signature():
        for folder in (prior.parent,directory):
            for key,sig in read(folder/'source.json')['cut']['bindings'].items():
                require(storage.identity((folder/key).stat())==sig,'Changed evidence '+key)
        return dict(control=sha(parent/'result.json'),source=sha(prior.parent/'source.json'),
                    search=sha(run/'campaign.json'),pivots=sha(directory/'pivots.bin'),binary=sha(exe))
    before=signature()
    if pages:
        require(job['main_chains'] and job['count_groups'],'Need measured placements against qualifying groups')
    output.mkdir(parents=True,exist_ok=False)
    table=output/'groups.csv'
    mode='page-fits' if pages else 'group-fits'
    receipt=execute([exe,mode,source,prior,directory,table,threads],output,'group_fits',threads)
    require(not receipt['rc'] and signature()==before,'Failed check or modified input')
    result=page_summary(prior,directory/'openings.csv',table) if pages else summarize(prior,table)
    save(output/'report.json',dict(inputs=before,receipt=receipt,table=sha(table),**result))
    print(result)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--exe',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pages',action='store_true',help='Try a qualifying receiver alone on its page')
    p.add_argument('--threads',type=int,choices=range(1,65),default=12)
    args=p.parse_args()
    run(args.control.resolve(strict=True),args.campaign.resolve(strict=True),
        args.out.resolve(),args.exe.resolve(strict=True),args.threads,args.pages)
