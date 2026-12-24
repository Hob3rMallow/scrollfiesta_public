"""Rank physically viable receiver pairs and trace the same donors after a cut."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from itertools import islice
from pathlib import Path
import numpy as np

from global_closeup import read, require, save, sha, storage
from global_closeup_compare_extensions import validate, credits
from global_closeup_graph import arrays, support_bound
from global_closeup_metrics import MAP
from global_closeup_rim_outcomes import outcomes
from global_closeup_score import rows
from global_closeup_small_pieces import qualified
from global_closeup_target_yield import direct, classify, owners


def live(atlas):
    return np.isin(np.fromfile(atlas/'map.bin',MAP)['root'],list(qualified(atlas)))


def candidates(parts,edges,matches,status,active,level):
    ok=np.flatnonzero(status>=level)
    pair=edges[matches['edges'][ok],2]
    select=active[pair[:,0]]!=active[pair[:,1]]
    ok,pair=ok[select],pair[select]
    pairs,bound=support_bound(len(parts),pair,matches['edges'][ok])
    return pairs[bound>=2],bound[bound>=2]


def select_targets(atlas,parts,edges,matches,status,active):
    # Freeze the ranking before considering the location of any new fit.
    # Shared mask samples go to the first eligible owner, once.
    pairs,_=candidates(parts,edges,matches,status,active,3)
    direct_ids=np.zeros(len(parts),bool)
    direct_ids[pairs.ravel()]=True
    direct_ids &= ~active & (parts['pixels']<250000)
    counts=Counter()
    claimed=Counter()
    for r in rows(atlas.parent/'claims.csv'):
        ids=owners(r,len(parts))
        if any(active[k] for k in ids):
            claimed[int(r['strip'])]+=int(r['pixels'])
        else:
            k=next((j for j in ids if direct_ids[j]),None)
            if k is not None:counts[k]+=int(r['pixels'])
    require(claimed==credits(atlas),'Changed parent mask')
    return {k:(v,'eligible') for k,v in counts.items()}


def rank(parent, contacts, physical, out, limit):
    atlas=validate(parent)
    d=sha(atlas/'score.json')
    require(limit>0,'Expected a positive donor count')
    if contacts is not None:
        proof=read(physical/'bounds.json')
        require(proof['score']==d and proof['map']==sha(atlas/'map.bin') and
                proof['joints']==sha(atlas/'joints.bin') and proof['contacts']==sha(contacts/'targets.json') and
                proof['clearance']==sha(physical/'clearance.u8'), 'Changed 3-D evidence')
    parts,edges,matches=arrays(atlas.parent)
    status=np.fromfile(physical/'clearance.u8','u1')
    active=live(atlas)
    require(len(parts)==len(active) and len(matches)==len(status),'Changed input geometry')
    targets=select_targets(atlas,parts,edges,matches,status,active)
    if contacts is not None:
        known=direct(contacts,atlas,d)
        require({k:v[0] for k,v in targets.items()}=={k:v[0] for k,v in known.items()},'Changed direct donors')
    pairs,bound=candidates(parts,edges,matches,status,active,5)
    pair_table=defaultdict(list)
    ids=sorted(targets,key=lambda k:(-targets[k][0],k))[:limit]
    for (a,b),n in zip(pairs,bound):
        r,k=(a,b) if active[a] else (b,a)
        if k in targets:pair_table[int(k)].append((int(n),int(r)))
    if contacts is not None:
        certified=next(x for x in proof['policies'] if x['policy']=='aligned_3d' and x['required']==2)
        require(len(pair_table)==certified['direct_targets'] and
                sum(targets[k][0] for k in pair_table)==certified['target_pixels'],'Target count mismatch')
    out.mkdir(parents=True,exist_ok=False)
    listed={}
    bands=Counter()
    with (out/'pairs.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['rank','donor','anchor','independent_bound','donor_pixels'])
        for i,k in enumerate(ids,1):
            alternatives=sorted(pair_table.get(k,[]),key=lambda x:(-x[0],x[1]))
            top=alternatives[0][0] if alternatives else 0
            band='four_plus' if top>=4 else 'three' if top==3 else 'two' if top==2 else 'under_two'
            bands[band]+=targets[k][0]
            listed[k]=[targets[k][0],band,len(alternatives)]
            for n,r in alternatives:
                w.writerow([i,k,r,n,targets[k][0]])
    evidence=(dict(physical=sha(physical/'bounds.json'),contacts=str(contacts.resolve()),
                   targets=sha(contacts/'targets.json')) if contacts is not None else
              dict(clearance=sha(physical/'clearance.u8'),limit=limit))
    report=dict(parent=str(parent.resolve()),score=d,**evidence,
                pairs=sha(out/'pairs.csv'),count=len(ids),pixels=sum(bands.values()),bands=dict(bands),
                receivers=sum(listed[k][2] for k in ids),selected=listed,
                note='Each donor is counted once. Rows in pairs.csv are competing receivers. The edge count is an upper bound.')
    save(out/'priority.json',report)
    return {k:v for k,v in report.items() if k in ('count','pixels','bands','receivers')}


def check_direct(folder,binary,atlas,limit,group_minimum=0):
    work=folder/'direct'
    proof=read(work/'append.json')
    plan=read(work/'targets/priority.json')
    require(proof['limit']==plan['limit']==limit and proof['binary']==binary and
            plan['score']==sha(atlas/'score.json') and proof['placement']==sha(atlas/'map.bin') and
            proof['seams']==sha(atlas/'joints.bin') and plan['pairs']==sha(work/'targets/pairs.csv') and
            plan['clearance']==sha(work/'clearance.u8') and
            proof['targets']==sha(work/'targets/priority.json') and
            all(sha(folder/f)==digest for f,digest in proof['combined'].items()) and
            set(proof['combined'])=={'pivots.csv','pivots.bin'},'Changed directed search')
    require(proof.get('group_minimum',0)==group_minimum,'Different group threshold')
    if group_minimum:
        other=work/'groups'
        groups=read(other/'priority.json')
        require(groups['minimum']==group_minimum and groups['score']==plan['score'] and
                groups['physical']==plan['clearance'] and groups['pairs']==sha(other/'pairs.csv') and
                proof['groups']==sha(other/'priority.json'),'Changed small-piece targets')
        if groups['directed']:
            run=read(other/'groups.json')
            require(run['sha256']==binary and not run['rc'] and run['inputs']==sha(atlas.parent/'source.json'),
                    'Invalid small-piece search receipt')
    for stage in (['physical','guided'] if plan['receivers'] else ['physical']):
        run=read(work/(stage+'.json'))
        require(run['sha256']==binary and not run['rc'] and run['inputs']==sha(atlas.parent/'source.json'),
                'Invalid directed search receipt')


def append_direct(folder,chosen,binary,atlas,limit,group_minimum=0):
    import shutil
    from global_closeup_compare_extensions import records
    work=folder/'direct'
    targets=work/'targets'
    files=['pivots.csv','pivots.bin']
    old={f:sha(folder/f) for f in files}
    count=0
    if chosen['receivers']:
        pairs={(int(r['donor']),int(r['anchor'])) for r in rows(targets/'pairs.csv')}
        good=live(atlas)
        require(len(pairs)==chosen['receivers'],'Repeated directed target')
        declared=Counter()
        for r in rows(work/'direct.csv'):
            k=int(r['donor']),int(r['anchor'])
            require(k in pairs and k not in declared,'Wrong directed receiver')
            declared[k]=int(r['fits'])
        require(set(declared)==pairs,'Missing directed receiver')
        for row,(a,b,n,_) in zip(rows(work/'pivots.csv'),records(work/'pivots.bin'),strict=True):
            key=(a,b) if good[b] else (b,a)
            require(good[a]!=good[b] and declared[key]>0 and row['alternate']=='9' and n>=2 and
                    (a,b,n)==tuple(int(row[k]) for k in ('a','b','links')),'Changed direct placement')
            declared[key]-=1
            count+=1
        require(not any(declared.values()),'Incomplete directed search')
        with (folder/'pivots.csv').open('rb') as f:header=f.readline()
        for name in files:
            with (work/name).open('rb') as src,(folder/name).open('ab') as dst:
                if name.endswith('.csv'):require(src.readline()==header,'Incompatible pivot table')
                shutil.copyfileobj(src,dst)
    extra={}
    if group_minimum:
        other=work/'groups'
        info=read(other/'priority.json')
        extra=dict(group_minimum=group_minimum,groups=sha(other/'priority.json'),group_poses=0)
        if info['directed']:
            # A pair may be tried in either direction. The native proposal
            # is always ordered by component and the final installer decides
            # which side can actually carry a connected transfer.
            table=list(rows(other/'pairs.csv'))
            log=list(rows(other/'direct.csv'))
            require(len(table)==len(log)==info['directed'],'Missing group trials')
            good=live(atlas)
            stream=iter(zip(rows(other/'pivots.csv'),records(other/'pivots.bin'),strict=True))
            for r,t in zip(table,log):
                a,b=int(r['anchor']),int(r['donor'])
                require((a,b)==(int(t['anchor']),int(t['donor'])) and not (good[a] or good[b]) and
                        int(t['fits'])>=0,'Invalid group target')
                for _ in range(int(t['fits'])):
                    row,(x,y,n,_)=next(stream)
                    require({a,b}=={x,y} and row['alternate']=='10' and n>=2 and
                            (x,y,n)==tuple(int(row[k]) for k in ('a','b','links')),'Unexpected group proposal')
                    extra['group_poses']+=1
            require(next(stream,None) is None,'Unexpected extra group fits')
            with (folder/'pivots.csv').open('rb') as f:header=f.readline()
            for name in files:
                with (other/name).open('rb') as src,(folder/name).open('ab') as dst:
                    if name.endswith('.csv'):require(src.readline()==header,'Different group pivot header')
                    shutil.copyfileobj(src,dst)
            print('Added',extra['group_poses'],'alternative small-piece placements',flush=True)
    save(work/'append.json',dict(limit=limit,binary=binary,placement=sha(atlas/'map.bin'),seams=sha(atlas/'joints.bin'),**extra,
                                 targets=sha(targets/'priority.json'),poses=count,original=old,
                                 combined={f:sha(folder/f) for f in files}))
    check_direct(folder,binary,atlas,limit,group_minimum)
    print('Added',count,'direct placements from',chosen['receivers'],'receivers',flush=True)


def trace(shortlist,trial,out):
    plan=read(shortlist/'priority.json')
    parent=Path(plan['parent'])
    before,after=validate(parent),validate(trial)
    job=read(trial/'campaign.json')
    folder=after.parent
    ancestor=folder/'ancestor.i32'
    contacts=Path(plan['contacts'])
    require(plan['score']==sha(before/'score.json')==job['old_score'] and
            plan['targets']==sha(contacts/'targets.json') and plan['pairs']==sha(shortlist/'pairs.csv') and
            job['old_result']==sha(parent/'result.json') and job['placement']==sha(before/'map.bin') and
            storage.identity(ancestor.stat())==read(folder/'source.json')['cut']['bindings']['ancestor.i32'],
            'Changed shortlist, parent or ancestry')
    good=live(before)
    targets=direct(contacts,before,plan['score'])
    picked={int(k):v for k,v in plan['selected'].items()}
    require(len(picked)==plan['count'] and all(targets[k][0]==v[0] for k,v in picked.items()),'Changed weights')
    skip=read(folder/'partition.json')['inherited_cuts']
    offers=rows(folder/'openings.csv')
    cuts=islice(rows(folder/'clips.csv'),skip,None)
    result=outcomes(targets,good,offers,cuts)
    # Include the unselected donors so ownership of a multiple-owner
    # pixel does not change when a shortlist excludes its first owner.
    labels={k:(v[0],str(k) if k in picked else 'other') for k,v in result.items()}
    old,new,groups,bins=classify(rows(before.parent/'claims.csv'),rows(folder/'claims.csv'),
                               good,live(after),np.fromfile(ancestor,'<i4'),{},labels)
    require(old==credits(before) and new==credits(after) and not old-new,'Changed strip credits')
    tally=defaultdict(Counter)
    out.mkdir(parents=True,exist_ok=False)
    with (out/'outcomes.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['donor','eligible_receivers','bound','outcome','original','recovered','remaining'])
        for k,(_,band,n) in picked.items():
            verdict=result[k][1]
            b=bins[str(k)]
            w.writerow([k,n,band,verdict,b['original'],b['recovered'],b['remaining']])
            for key in ('all',verdict,band,band+'/'+verdict,'can_join' if n else 'under_two_only'):
                tally[key].update(b)
                tally[key]['donors']+=1
    require(tally['all']['original']==plan['pixels'] and
            tally['all']['recovered']+bins.get('other',{}).get('recovered',0)==groups['new_direct']['recovered'],
            'Unreconciled direct recovery')
    save(out/'trace.json',dict(shortlist=sha(shortlist/'priority.json'),score=sha(after/'score.json'),
        table=sha(out/'outcomes.csv'),summary=dict(tally),gain=sum((new-old).values()),
        note='Outcomes identify the most advanced offer at any direct receiver. A different owner or path may earn the credit.'))
    return dict(tally['all'])


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(required=True,dest='mode')
    prepare=cmd.add_parser('rank')
    follow=cmd.add_parser('trace')
    for p,items in ((prepare,('parent','contacts','physical','out')),(follow,('shortlist','trial','out'))):
        for name in items:p.add_argument('--'+name,type=Path,required=True)
    prepare.add_argument('--limit',type=int,default=5000)
    opts=vars(parser.parse_args())
    mode=opts.pop('mode')
    if mode=='rank':require(opts['limit']>0,'Expected a positive donor count')
    print((rank if mode=='rank' else trace)(**opts))
