"""Validate every motion and link of a final two-sided transfer against its two saved searches."""
from collections import Counter
from pathlib import Path
from itertools import islice
import struct

import numpy as np
from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import records
from global_closeup_metrics import MAP
from global_closeup_score import rows


def prepare(control, root, exe, threads, limit):
    """Freeze both directed searches before letting either consume a rim."""
    from global_closeup import verify
    from global_closeup_benchmark import execute
    from global_closeup_compare_extensions import validate
    from global_closeup_direct_rims import rank
    original=read(control/'result.json')
    require(limit>0 and not original.get('terminal_rims'),'Expected a rigid parent and a positive donor limit')
    prior=validate(control)
    source=Path(original['source'])
    parent=prior.parent
    info=read(parent/'source.json')
    verify(dict(source=source,prior=prior,**info['physical']),root,report_only=True)
    require(Path(info['parent']).samefile(source) and info['cut']['keep_faces'],'Unexpected rim source')
    for stage in ('bridge','diagnose'):
        receipt=read(parent/(stage+'.json'))
        require(receipt['inputs']==sha(parent/'source.json') and not receipt['rc'],'Incomplete '+stage)
    contract=dict(parent=sha(control/'result.json'),binary=sha(exe),limit=limit,
                  boundary=sha(parent/'source.json'),ordinary=sha(parent/'proposals.bin'),
                  diagnostic=sha(parent/'diagnostic.bin'),placement=sha(prior/'map.bin'),seams=sha(prior/'joints.bin'))
    resume=root.exists()
    if not resume:
        root.mkdir(parents=True)
    else:
        require(read(root/'search.json')['contract']==contract,'Changed terminal search')
    logs={}
    def stage(op,folder,*args):
        cmd=[exe,op,source,prior,*args]
        require(sha(exe)==contract['binary'],'Changed terminal binary')
        receipt=root/(op+'.json')
        if not resume:
            print('Measuring',op,flush=True)
            result=execute(cmd,folder,op,threads)
            save(receipt,dict(**result,binary=contract['binary'],inputs=contract['boundary']))
        record=read(receipt)
        require(not record['rc'] and record['binary']==contract['binary'] and
                record['inputs']==contract['boundary'] and record['cmd']==list(map(str,cmd)),
                'Failed or changed terminal stage '+op)
        logs[op]=sha(receipt)
    stage('physical-links',root,root,threads)
    targets=root/'targets'
    if not resume:
        rank(control,None,root,targets,limit)
    plan=read(targets/'priority.json')
    require(plan['score']==sha(prior/'score.json') and plan['limit']==limit and
            plan['pairs']==sha(targets/'pairs.csv') and plan['clearance']==sha(root/'clearance.u8'),
            'Changed terminal targets')
    proof=None
    if plan['receivers']:
        for name,fit,inspect in [('rigid','direct-portions','inspect-cuts'),('two_sided','rim-fit','inspect-rims')]:
            folder=root/name
            if not resume:folder.mkdir()
            stage(fit,folder,folder,threads,targets/'pairs.csv')
            stage(inspect,folder,folder,folder/'inspection.csv',threads)
        proof=evidence(prior,root)
    receipt=dict(contract=contract,stages=logs,targets=sha(targets/'priority.json'),proof=proof)
    if not resume:
        save(root/'search.json',receipt)
    require(read(root/'search.json')==receipt,'Changed terminal measurements')
    return proof


def check_install(prior, branch, proof):
    """Check the exact movements on selection and on resume."""
    folder=branch/'partition'
    trial=folder/'assembly'
    audit=trial/'result/rim_validation.json'
    checks=branch/'rim_checks.json'
    marker=read(branch/'result.json')['terminal_rims']
    require(marker==dict(checks=sha(checks),audit=sha(audit)), 'Changed motion proof')
    movement=recheck(prior,folder,proof)
    check=read(audit)
    require(read(checks)==movement and check['shifted_vertices']==movement['shifted_vertices'] and
            bool(check['touched_faces'])==bool(movement['shifted_vertices']) and
            check['max_distortion']<=.10000001 and not check['flat_overlaps'],'Changed local correction')


def finish(current, work, branch, exe, threads, limit):
    from global_closeup_extend import extend
    from global_closeup_mode import select_recovery
    digest=sha(exe)
    proof=prepare(current,work,exe,threads,limit)
    if proof is None:
        require(not branch.exists(),'Unexpected transfers without eligible contacts')
        return current,'no eligible directed pair'
    if not branch.exists():
        extend(current,branch,exe,threads,finish_rims=work,allow_empty=True)
    return select_recovery(current,branch,digest,isolate_main=True,small_pieces=True,rim_proof=proof)


def evidence(prior, root):
    plan=read(root/'targets/priority.json')
    require(plan['score']==sha(prior/'score.json') and Path(read(Path(plan['parent'])/'result.json')['atlas']).samefile(prior)
            and plan['pairs']==sha(root/'targets/pairs.csv') and plan['clearance']==sha(root/'clearance.u8'),
            'Changed measured rim inputs')
    tags=('rigid/pivots.bin','rigid/pivots.csv','rigid/direct.csv','two_sided/rim_candidates.bin',
          'two_sided/rim_moves.csv','two_sided/rim_fits.csv','two_sided/rim_counts.csv','targets/priority.json',
          'two_sided/inspection.csv','rigid/inspection.csv')
    pairs=[(int(r['donor']),int(r['anchor'])) for r in rows(root/'targets/pairs.csv')]
    require(len(pairs)==len(set(pairs))==plan['receivers'],'Invalid directed pair table')
    for name in ('rigid/direct.csv','two_sided/rim_counts.csv'):
        require(pairs==[(int(r['donor']),int(r['anchor'])) for r in rows(root/name)],'Changed pair order')
    poses=iter(zip(records(root/'rigid/pivots.bin'),rows(root/'rigid/pivots.csv'),strict=True))
    for r in rows(root/'rigid/direct.csv'):
        require(int(r['fits'])>=0,'Invalid rigid fit count')
        for _ in range(int(r['fits'])):
            (a,b,n,data),label=next(poses)
            witnesses,confirmed,span,_,rms=struct.unpack_from('<ii3d',data,40)
            require({a,b}=={int(r['donor']),int(r['anchor'])} and
                    (a,b,n)==tuple(int(label[k]) for k in ('a','b','links')) and
                    abs(witnesses)>=confirmed>=2 and n>=2 and span>=6 and
                    ((witnesses<0 and rms<=.95 and label['alternate']=='11' and label['verdict']=='direct_portion')
                     or (witnesses>0 and label['alternate']=='9' and label['verdict']=='direct')),
                    'Invalid directed fit or missing size restriction')
    require(next(poses,None) is None,'Uncounted direct proposal')
    return dict(path=str(root),inputs={k:sha(root/k) for k in tags},parent_map=sha(prior/'map.bin'),
                parent_joints=sha(prior/'joints.bin'),boundary=sha(prior.parent/'source.json'))


def recheck(prior,folder,proof):
    root=Path(proof['path'])
    require(proof==evidence(prior,root),'Changed rim candidates')
    first=sum(1 for k in ('diagnostic.bin','proposals.bin') for _ in records(prior.parent/k))
    detail=list(rows(root/'two_sided/rim_fits.csv'))
    n=len(detail)
    inputs={}
    for mode,path in [('two_sided','rim_candidates.bin'),('rigid','pivots.bin')]:
        for i,(a,b,count,data) in enumerate(records(root/mode/path)):
            k=first+i+(n if mode=='rigid' else 0)
            links=np.frombuffer(data,dtype=[('id','<i4'),('endpoints','<i4',6),('reserve','<i4'),('quality','<f8')],offset=80)
            require(count==len(links)>=2 and len(set(links['id']))==count and k not in inputs,'Repeated joint')
            if mode=='two_sided':
                r=detail[i]
                require(int(r['index'])==i and {a,b}=={int(r['anchor']),int(r['donor'])}
                        and count==int(r['links']) and float(r['worst'])<=.1,'Changed rim metric')
            witnesses,confirmed,span,_,rms=struct.unpack_from('<ii3d',data,40)
            require(abs(witnesses)>=confirmed>=2 and span>=6 and (witnesses>=0 or rms<=.95),
                    'Changed contact strength')
            inputs[k]=(mode,a,b,witnesses<0,links,confirmed,span)
    require(sum(v[0]=='two_sided' for v in inputs.values())==n,'Incomplete seam table')
    # Both preflight and committed runs measured the same directed offers.
    # Each independent file numbers proposals after the parent prefix.
    seen={}
    for mode,offset in (('two_sided',0),('rigid',n)):
        for r in rows(root/mode/'inspection.csv'):
            k=int(r.pop('proposal'))+offset
            require(k in inputs and inputs[k][0]==mode and k not in seen,'Unexpected prior measurement')
            seen[k]=r
    for r in rows(folder/'openings.csv'):
        k=int(r.pop('proposal'))
        require(seen.pop(k,None)==r,'Changed contact or connected cut')
    require(not seen,'Missing measurement')
    start=read(folder/'partition.json')['inherited_cuts']
    selected={}
    counts=Counter()
    joints=np.fromfile(folder/'connections.bin',dtype=[('id','<i4'),('flip','<i4'),('score','<f8')])
    offset=(prior/'joints.bin').stat().st_size//48
    for r in islice(rows(folder/'clips.csv'),start,None):
        k=int(r['proposal'])
        mode,a,b,conditional,links,confirmed,span=inputs[k]
        count=int(r['links'])
        kept=joints['id'][offset:offset+count]
        require(k not in selected and {a,b}=={int(r['anchor']),int(r['donor'])} and
                count>=2 and len(set(kept))==count and set(kept)<=set(links['id']) and float(r['span'])>=6,
                'Invalid installed contact')
        if conditional:
            area=max(float(r['moved']),int(r['new_donor_pixels']))
            require(area<=5000 or (area<=50000 and min(count,confirmed)>=3 and min(span,float(r['span']))>=7),
                    'Oversized conditional cut')
        selected[k]=mode
        counts[mode]+=1
        offset+=count
    require(offset==len(joints),'Unexpected extra joint')
    expected={}
    for r in rows(root/'two_sided/rim_moves.csv'):
        k=first+int(r['index'])
        if k not in selected:continue
        v=int(r['vertex'])
        require(v not in expected and selected[k]=='two_sided','Reused vertex movement')
        expected[v]=(k,int(r['island']),float(r['dx']),float(r['dy']))
    actual={}
    for r in rows(folder/'rim_delta.csv'):
        v=int(r['vertex'])
        require(v not in actual,'Repeated UV displacement')
        actual[v]=(int(r['proposal']),int(r['island']),float(r['dx']),float(r['dy']))
    require(expected==actual and {a[0] for a in actual.values()}==
            {k for k in selected if selected[k]=='two_sided'},'Unaccounted motion')
    return dict(first_proposal=first,relaxed_positions=n,selected=dict(counts),shifted_vertices=len(actual),
                motions=sha(folder/'rim_delta.csv'),cuts=sha(folder/'clips.csv'),openings=sha(folder/'openings.csv'))


def contribution(control, branch):
    """Reconcile the original mask credit of each installed transfer."""
    from global_closeup_compare_extensions import credits, validate
    from global_closeup_small_pieces import attachments
    prior=validate(control)
    atlas=validate(branch)
    job=read(branch/'campaign.json')
    proof=job['terminal_rims']
    check_install(prior,branch,proof)
    root=Path(proof['path'])
    before,after=credits(prior),credits(atlas)
    history=read(branch/'history_check.json')
    require(sha(control/'result.json')==job['old_result'] and history['before']==sha(prior/'score.json') and
            history['after']==sha(atlas/'score.json'),'Changed terminal parent or winner')
    parts=attachments(prior,atlas,before,after,history)
    require(not parts['new_groups'] and not history['additional_profiles'],'Expected direct transfers only')
    scores=read(branch/'rim_checks.json')
    plan=read(root/'targets/priority.json')
    modes=('rigid','two_sided')
    offered={}
    measured={}
    for mode in modes:
        contacts=list(rows(root/mode/'inspection.csv'))
        offered[mode]={int(r['donor']) for r in contacts}
        measured[mode]={int(r['donor']) for r in contacts if r['verdict']=='measured'}
    stage=Counter()
    material=Counter()
    folder=atlas.parent
    start=read(folder/'partition.json')['inherited_cuts']
    new=islice(rows(folder/'clips.csv'),start,None)
    late=scores['first_proposal']+scores['relaxed_positions']
    applied={mode:Counter() for mode in modes}
    winners=set()
    for row,detail in zip(new,parts['details'],strict=True):
        k=int(row['donor'])
        kind='two_sided' if int(row['proposal'])<late else 'rigid'
        require(k not in winners and k in measured[kind] and int(row['new_donor'])==detail['child'],
                'Unexpected installation')
        winners.add(k)
        other='two_sided' if kind=='rigid' else 'rigid'
        applied[kind].update(transfers=1,joints=detail['links'],credit=detail['credit'],
                             no_competing_fit=int(k not in measured[other]),
                             credit_without_competing_fit=detail['credit'] if k not in measured[other] else 0,
                             zero_credit=int(not detail['credit']),whole=int(row['new_donor_pixels']==row['donor_pixels']))
    for donor,(pixels,band,n) in plan['selected'].items():
        k=int(donor)
        reason=('under_two' if not n else
                'no_pose' if not any(k in ids for ids in offered.values()) else
                'no_cut' if not any(k in ids for ids in measured.values()) else
                'not_selected' if k not in winners else 'installed')
        stage[reason]+=1
        material[reason]+=pixels
    net=sum((after-before).values())
    require(sum(material.values())==plan['pixels'] and stage['installed']==len(winners) and
            all(applied[m]['transfers']==scores['selected'].get(m,0) for m in modes) and
            sum(x['credit'] for x in applied.values())==net and not before-after,'Failed mask accounting')
    return dict(before=history['before'],after=history['after'],gain=net,improved_strips=len(after-before),
                installed=applied,donors=stage,prior_priority_pixels=material,
                considered=plan['count'],pairs=plan['receivers'],measurable={m:len(measured[m]) for m in modes},
                available=plan['pixels'],new_joints=history['new_joints'],audit=read(atlas/'result/rim_validation.json'),
                scope='Attribution to accepted fits. Donor priorities are potential areas. Credit counts original mask pixels once.')


if __name__=='__main__':
    from argparse import ArgumentParser
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--control',type=Path,required=True)
    cli.add_argument('--branch',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    data=contribution(args.control,args.branch)
    save(args.out,data)
    print('Newly credited original pixels',data['gain'])
