"""Audit recovered mask credit and which joins needed earlier assembly."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from global_closeup import read, save, sha, require
from global_closeup_compare_extensions import validate, credits
from global_closeup_metrics import MAP
from global_closeup_mode import select_recovery
from global_closeup_small_pieces import attachments


def replay_dependencies(prior, proposal, atlas, detail):
    incoming=np.fromfile(prior/'map.bin',MAP)
    reference=np.fromfile(proposal/'map.bin',MAP)
    require(len(reference)==len(incoming) and all(np.array_equal(reference[k],incoming[k])
            for k in ('pose','frame','root','mixed')), "A nominated placement changed")
    ancestor=np.fromfile(atlas.parent/'ancestor.i32','<i4')
    require(len(ancestor)>0 and ancestor.min()>=0 and ancestor.max()<len(incoming) and
            all(ids['depth'].min()>=0 and ids['depth'].max()<=6 for ids in (incoming,reference)),
            "Invalid ancestry or inherited depth")
    moved={}
    blocked=set()
    groups=set()
    depth_count=Counter()
    for r in detail['details']:
        x,y=r['parent'],r['child']
        require(0<=x<len(ancestor) and 0<=y<len(ancestor), "Unknown island")
        a,b=int(ancestor[x]),int(ancestor[y])
        require(a!=b and b not in moved, "Reused donor")
        # Propagate the former release time through the same proposed chain.
        # Neither the times nor a depth greater than six are installed here.
        t,u=(int(incoming['depth'][a]),int(reference['depth'][a])) if a not in moved else moved[a]
        t=1+max(t,int(incoming['depth'][b]))
        u=1+max(u,int(reference['depth'][b]))
        require(t<=6, "Extra round used")
        moved[b]=t,u
        depth_count[t]+=1
        if u>6:
            blocked.add(y)
            if r['new_group']:
                groups.add(r['component'])
    dependent=[r for r in detail['details'] if r['child'] in blocked]
    return dict(by_round=dict(sorted(depth_count.items())),sensitive_attachments=len(dependent),
                sensitive_donor_pixels=sum(r['credit'] for r in dependent),
                new_groups_with_sensitive_attachments=len(groups),
                sensitive_scan_links=sum(r['fresh'] for r in dependent),
                sensitive_small_attachments=sum(r['moved']<256 for r in dependent))


def compare(trial,reference):
    job=read(trial/'campaign.json')
    parent=Path(job['control'])
    prior=validate(parent)
    scan=Path(job['supplement']['path']) if job['supplement'] else None
    radius=read(scan/'rescan.json')['radius'] if scan else None
    require(job['refit_whole'] and job['reroute'] and job['isolate_main'] and
            sha(Path(job['executable']))==job['binary'], "Different island solver")
    selected,_=select_recovery(parent,trial,job['binary'],scan,radius,reroute=True,refit_whole=True,
                               small_pieces=bool(job.get('small_pieces')),isolate_main=True,
                               pair_edges=bool(job.get('pair_edges')),groups_first=bool(job.get('groups_first')),
                               portion_support=bool(job.get('portion_support')),receiver_fits=bool(job.get('receiver_fits')),direct_limit=job.get('direct_limit',0),
                               group_minimum=job.get('group_minimum',0))
    require(selected==trial, "No additional material was certified")
    atlas=validate(trial)
    other=validate(reference)
    origin=read(prior/'score.json')
    for path in (atlas,other):
        result=read(path/'score.json')
        require(result['sheet']==origin['sheet'] and result['original']==origin['original'] and
                read(path.parent/'source.json')['input_hash']==read(prior.parent/'source.json')['input_hash'],
                "Different original material")
    left,right,before=credits(other),credits(atlas),credits(prior)
    require(not before-right, "Loss relative to parent")
    history=read(trial/'history_check.json')
    detail=attachments(prior,atlas,before,right,history)
    check=read(parent/'campaign.json').get('schedule')
    sensitivity=None
    if check:
        plan=read(parent/'rounds.json')
        receipt=read(parent/'result.json')
        require(receipt['schedule']==sha(parent/'rounds.json') and
                receipt['identical']==sha(parent/'identical.json') and
                sha(parent/'rounds.csv')==plan['ledger'] and
                all(sha(prior/k)==v for k,v in plan['files'].items()), "Changed replay")
        proposed=validate(Path(check['proposals']))
        require(proposed.samefile(other) and plan['nomination']==sha(proposed/'score.json') and
                credits(proposed)==before, "Expected the nominated layout as baseline")
        sensitivity=replay_dependencies(prior,proposed,atlas,detail)
    return dict(parent=str(parent),control=str(reference),trial=str(trial),
                control_score=sha(other/'score.json'),trial_score=sha(atlas/'score.json'),
                incoming=sha(prior/'score.json'),gain_from_parent=sum((right-before).values()),
                additional_strips=len(right-left),fewer_strips=len(left-right),
                added=sum((right-left).values()),lost=sum((left-right).values()),
                net=sum(right.values())-sum(left.values()),sensitivity=sensitivity,
                **{k:v for k,v in detail.items() if k!='details'},
                note="Sensitivity keeps the same donor and anchor choices. Other orders could move different "
                     "material. Only the comparison of original strip credits measures net recovery.")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('trial','reference','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),"Choose a fresh comparison file")
    counts=compare(args.trial.resolve(strict=True),args.reference.resolve(strict=True))
    save(args.out,counts)
    print({k:v for k,v in counts.items() if k not in ('groups','note')})
