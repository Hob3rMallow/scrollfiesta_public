"""Test whole-page joins on a verified generated sheet after recovering kibble."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from global_closeup import ROOT,engine_record,read,save,sha,require,storage,twin_digest,twin_matches,verify
from global_closeup_benchmark import execute
from global_closeup_compare_extensions import credits,validate
from global_closeup_metrics import MAP
from global_closeup_score import rows
from global_closeup_preservation import verify_trial
from global_closeup_stitch import audit_cuts


def stationary_receivers(prior):
    """Prove the original main and its pose existed before this round of direct cuts."""
    control=prior.parents[1]
    job=read(control/'campaign.json')
    history=read(control/'history_check.json')
    path=Path(job['control'])
    require('group_cuts' in job and sha(path/'result.json')==job['old_result']==job['group_cuts']['source']
            and history['after']==sha(prior/'score.json') and history['same_main_poses']
            and history['same_joint_positions'] and not history['landings']['through_donors'] and
            history['landings']['attachments']==history['landings']['direct_to_main'],
            'Need a verified direct portion pass')
    before=validate(path)
    require(history['before']==sha(before/'score.json')==job['old_score'] and
            job['placement']==sha(before/'map.bin') and job['seams']==sha(before/'joints.bin') and
            Path(read(prior.parent/'source.json')['cut']['extended']).samefile(before),'Changed incoming geometry')
    ancestor=np.fromfile(prior.parent/'ancestor.i32','<i4')
    old=np.fromfile(before/'map.bin',MAP)
    new=np.fromfile(prior/'map.bin',MAP)
    require(len(new)==len(ancestor) and ancestor.min()>=0 and ancestor.max()<len(old),'Missing ancestors')
    original={int(t['component']) for t in rows(before/'result/components.csv') if t['qualified']=='1'}
    kept=np.isin(old['root'],list(original))
    require((np.bincount(ancestor,minlength=len(old))[kept]==1).all() and
            np.array_equal(new['pose'][kept[ancestor]],old['pose'][ancestor[kept[ancestor]]]),
            'Changed incoming main')
    # Only an original receiving island may supply another contact.
    # Every arriving face is explicitly excluded, even in the same frame.
    active=np.zeros(len(new),bool)
    cuts=list(rows(prior.parent/'clips.csv'))[read(prior.parent/'partition.json')['inherited_cuts']:]
    require(len(cuts)==history['landings']['direct_to_main'],'Changed number of direct arrivals')
    for row in cuts:
        u,v=int(row['new_anchor']),int(row['new_donor'])
        a,b=int(ancestor[u]),int(ancestor[v])
        require(a==int(row['anchor']) and b==int(row['donor']) and kept[a] and not kept[b] and
                new['root'][u]==new['root'][v] and max(old['depth'][a],old['depth'][b])<6,
                'Unproved stationary contact')
        if new['depth'][u]==6:active[u]=True
    return active.astype('u1')


def identity(parent,output,exe,planning,isolate=False):
    prior=validate(parent)
    result=read(parent/'result.json')
    base=Path(result['source'])
    old=prior.parent
    meta=read(old/'source.json')
    require((isolate in ('groups','relay','hinges','mains','preserved') or not result.get('main_joins')) and meta['cut']['keep_faces'] and
            base.samefile(meta['parent']) and sha(base/'inputs.json')==result['input_hash']==meta['input_hash'],
            'Expected the original face-preserving recovery')
    verify(dict(source=base,prior=prior,**meta['physical']),output,report_only=not planning)
    for k,s in meta['bindings'].items():
        require(storage.identity(Path(meta['physical'][k]).stat())==s,'Changed upstream input '+k)
    for k,s in meta['cut']['bindings'].items():
        require(storage.identity((old/k).stat())==s,'Changed recovery input '+k)
    digest=sha(old/'source.json')
    for path in (prior/'atlas.json',prior/'validation/run.json'):
        r=read(path)
        require(r['rc']==0 and r['inputs']==digest,'Failed recovery stage')
    pin=engine_record('asm_ribbon')
    contract=read(parent/'campaign.json')['contract']
    require('afgw8b' in pin['engine'] and pin['chart_min_area_within10_fraction']>=.90 and
            sha(ROOT/pin['path'])==pin['sha256']==contract['workstation'] and
            twin_matches(pin) and twin_digest(pin)==contract['worker'] and contract['max_rounds']==6,
            'Assembly contract changed')
    return dict(control=str(parent),contract=contract,old_result=sha(parent/'result.json'),inputs=digest,
                executable=str(exe),binary=sha(exe),map=sha(prior/'map.bin'),joints=sha(prior/'joints.bin'),
                old_score=sha(prior/'score.json'),main_joins=True,**({'isolate':True} if isolate else {}),
                **({'groups':True} if isolate in ('groups','relay') else {}),
                **({'relay_groups':True} if isolate=='relay' else {}),
                **({'expanded':True} if isolate in ('expanded','hinges','wave','mains','preserved') else {}),
                **({'preserved':True,'replay_from_source':True} if isolate=='preserved' else {}),
                **({'all_mains':True} if isolate=='mains' else {}),
                **({'stationary':sha(parent/'history_check.json')} if isolate=='wave' else {}),
                **({'hinges':True} if isolate=='hinges' else {}))


def replay_clock(prior,trial,*,write=False):
    """Regenerate a schedule from immutable source depths. Never reset an island's age."""
    from global_closeup_arrivals import incoming_depths,schedule_pages
    from global_closeup_metrics import ISLAND
    from global_closeup_reschedule import SEAM
    base=Path(read(prior.parent/'source.json')['parent'])
    parts=np.fromfile(prior.parent/'components.bin',ISLAND)
    origin=np.fromfile(prior/'map.bin',MAP)
    links=np.fromfile(prior/'joints.bin',SEAM)
    require(len(links)==read(prior/'plan.json')['joints'] and
            len(links)*SEAM.itemsize==(prior/'joints.bin').stat().st_size and
            len(parts)==len(origin)>0,'Incomplete seam history')
    incoming=incoming_depths(base,parts)
    if len(links):
        rebuilt,unit,times,blocks,stats=schedule_pages(parts,origin,links['pair'],incoming)
        levels=rebuilt['depth']
        events=np.column_stack((np.asarray(blocks)[:,:4],times)).astype('<i4')
        require(events[:,3].sum()==len(links) and events[:,4].max()<=6,'Incomplete round replay')
    else:
        levels=origin['depth']
        events=np.empty((0,5),'<i4')
        stats=dict(joints=0,released=0)
    require(np.all((incoming<=levels)&(levels<=origin['depth'])) and
            np.array_equal(levels,levels[origin['frame']]),'Replay changed the source depth or split a page')
    proof=dict(stats=stats,map=sha(prior/'map.bin'),links=sha(prior/'joints.bin'),
               placements=sha(base/'active/placements.csv'),sections=sha(base/'result/sections.csv'),
               parts=sha(prior.parent/'components.bin'),
               fields=['receiver','donor','first_joint','count','round'])
    if write:
        levels.astype('<i4').tofile(trial/'replay_depth.i32')
        events.tofile(trial/'replay_events.i32')
        save(trial/'replay.json',proof)
    else:
        require(read(trial/'replay.json')==proof and
                (trial/'replay_depth.i32').read_bytes()==levels.astype('<i4').tobytes() and
                (trial/'replay_events.i32').read_bytes()==events.tobytes(),'Changed source seam replay')
    return levels


def plan(parent,output,exe,threads,isolate=False):
    job=identity(parent,output,exe,True,isolate)
    result=read(parent/'result.json')
    prior=Path(result['atlas'])
    trial=output/'partition/assembly'
    require(not output.exists(),'Use a fresh SSD destination')
    trial.mkdir(parents=True)
    save(output/'campaign.json',job)
    if isolate in ('groups','relay'):op='relay-groups' if isolate=='relay' else 'join-groups'
    elif isolate=='wave':
        stationary_receivers(prior).tofile(trial/'stationary.u8')
        op='join-main-wave'
    elif isolate=='hinges':op='join-main-hinges'
    elif isolate=='mains':op='join-all-mains'
    elif isolate=='preserved':
        replay_clock(prior,trial,write=True)
        op='join-replayed'
    else:op='join-main-search' if isolate=='expanded' else 'join-main-islands' if isolate else 'join-mains'
    cmd=[exe,op,result['source'],prior,trial,threads,result['score']['plan']['before']]
    print('Testing full-frame joins',flush=True)
    measured=execute(cmd,trial,'stitch',threads)
    print((trial/'stitch.log').read_text(errors='replace')[-480:],flush=True)
    require(measured['rc']==0 and sha(exe)==job['binary'],'Main search failed')
    outputs=['group_fits.csv' if isolate in ('groups','relay') else 'main_joins.csv','map.bin','joints.bin','plan.json']
    if isolate=='relay':outputs.append('group_contacts.csv')
    if isolate:outputs.append('pre_frames.i32')
    if isolate=='wave':outputs.append('stationary.u8')
    if isolate=='preserved':outputs.extend(['replay_depth.i32','replay_events.i32','replay.json'])
    save(trial/'stitch.json',dict(**measured,sha256=job['binary'],inputs=job['inputs'],
                                outputs={k:sha(trial/k) for k in outputs}))


def group_transfers(prior,trial,first,second,pre,leader,depth):
    result=[]
    pair_dtype=[('edges','<i4',2),('gap','<f4'),('deviation','<f4'),('cosine','<f4'),('facing','<f4')]
    pairs=np.memmap(prior.parent/'matches.bin',pair_dtype,'r')
    edges=np.memmap(prior.parent/'halfedges.bin','<i4','r').reshape(-1,3)
    profiles=np.memmap(prior.parent/'profiles.bin','u1','r').reshape(-1,16)
    previous=np.fromfile(prior/'joints.bin','<i4').reshape(-1,12)
    current=np.fromfile(trial/'joints.bin','<i4').reshape(-1,12)
    used=set(map(int,pairs['edges'][previous[:,2]].ravel()))
    touched=set()
    receivers=set()
    giants={int(r['component']) for r in rows(prior/'result/components.csv') if r['qualified']=='1'}
    supporters=set()
    relay=(trial/'group_contacts.csv').is_file()
    formed=0
    accepted={k:0 for k in giants}
    through=0
    last_round=0
    arrivals={}
    for row in rows(trial/'group_fits.csv'):
        if row['verdict']!='joined':continue
        a,b,u,v,level,i,j=map(int,(row[k] for k in ('a','b','receiver','donor','round','first','second')))
        require(0<=min(i,j)<=max(i,j)<len(pairs) and i!=j and
                current[len(previous)+len(result),2]==i and 6<=float(row['span'])<=96 and
                0<=float(row['error'])<=1 and int(row['extra'])>=1,'Invalid supporting evidence')
        e=pairs['edges'][[i,j]]
        require(len(set(e.ravel()))==4 and not (set(e.ravel())&used),'Contact was already reserved')
        p=edges[e,2]
        x,y=first['root'][[a,b]]
        require(list(p[0])==[a,b] and set(first['root'][p[1]])=={x,y} and x!=y and
                second['root'][a]==second['root'][b] and {int(leader[pre[a]]),int(leader[pre[b]])}=={u,v}
                and u!=v and v not in touched and leader[u]==u and 1<=level<=6,
                'Invalid donor or round')
        for k in (i,j):
            m=pairs[k]
            require(profiles[k,0] and profiles[k,0]==profiles[k,1] and m['gap']<=16 and
                    m['cosine']>=np.float32(.93) and m['facing']>=np.float32(.38) and m['deviation']<=1.5,
                    'Unverified scan support')
        anchor,donor=(x,y) if pre[b]==v else (y,x)
        require(donor not in accepted,'Moved a qualifying group')
        if relay:
            require(level>=last_round and first['depth'][v]<level and
                    (depth[u]<level or arrivals.get(u)==level) and
                    (anchor not in accepted or accepted[anchor]<level),'Incorrect growth wave')
            if anchor in accepted and anchor not in giants:through+=1
            last_round=level
            arrivals[u]=level
        else:
            require(level==max(depth[u],1+max(first['depth'][u],first['depth'][v]))
                    and (anchor in giants or anchor not in accepted),'Changed direct wave')
        if anchor not in accepted:
            require(u not in receivers,'Reused new group')
            formed+=1
            accepted[anchor]=level
        accepted[donor]=level
        used.update(e[0])
        supporters.add(j)
        touched.update((u,v))
        receivers.add(u)
        leader[v]=u
        depth[u]=level
        result.append((a,b,u,v,1))
    require(not supporters.intersection(set(map(int,current[len(previous):,2]))),'A witness was installed twice')
    return result,formed,through


def inspect_plan(prior, trial, expanded=False, groups=False, wave=False, preserved=False):
    first=np.fromfile(prior/'map.bin',MAP)
    if preserved:
        require(expanded and not groups and not wave,'Wrong replay mode')
        first['depth']=replay_clock(prior,trial)
    second=np.fromfile(trial/'map.bin',MAP)
    require(len(first)==len(second) and (first['depth']<=second['depth']).all() and
            second['depth'].max()<=6,'Depth or input count changed')
    frames=np.arange(len(first))
    separated=trial/'pre_frames.i32'
    pre=np.fromfile(separated,'<i4') if separated.exists() else first['frame']
    require(len(pre)==len(first) and pre.min()>=0 and pre.max()<len(first) and
            np.array_equal(pre[pre],pre) and np.array_equal(first['frame'][pre],first['frame']) and
            np.array_equal(pre[first['root']],pre),'Split an existing connected group')
    released=len(np.unique(pre))-len(np.unique(first['frame']))
    leader=frames.copy()
    depth=first['depth'].copy()
    touched=set()
    transfers=[]
    joint_count=0
    batch=0
    ready=None
    if wave:
        ready=stationary_receivers(prior)
        require(expanded and not groups and np.array_equal(ready,np.fromfile(trial/'stationary.u8','u1')),
                'Wrong same-round receiver set')
    if groups:
        transfers,formed,through=group_transfers(prior,trial,first,second,pre,leader,depth)
        joint_count=len(transfers)
    for r in (() if groups else rows(trial/'main_joins.csv')):
        if r['verdict']!='joined':continue
        a,b,u,v,level,n=map(int,(r[k] for k in ('a','b','receiver','donor','round','installed')))
        simultaneous=wave and first['depth'][u]==6
        if simultaneous:
            require(first['depth'][v]<6 and level==6 and ready[a if pre[a]==u else b],
                    'New donor used by a later arrival in the same round')
            batch+=1
        require(u!=v and u not in touched and v not in touched and n>=(2 if expanded else 4) and int(r['confirmed'])>=4 and
                float(r['span'])>=12 and float(r['rms'])<=1.1 and
                {int(pre[a]),int(pre[b])}=={u,v} and
                (simultaneous or level==max(first['depth'][u],first['depth'][v])+1) and
                first['root'][a]!=first['root'][b] and second['root'][a]==second['root'][b],
                'Invalid main attachment')
        touched.update((u,v))
        leader[v]=u
        depth[u]=depth[v]=level
        joint_count+=n
        transfers.append((a,b,u,v,n))
    require(np.array_equal(leader[pre],second['frame']) and
            np.array_equal(depth[leader[pre]],second['depth']),'Wrong joined frame or round')
    # The prior map may itself contain rotated pieces. Recover the frame
    # transform at every island and require a single transform per page.
    def uv(q):return q.astype('f8').copy().view('complex128').reshape(-1)
    r0,r1=uv(first['pose'][:,:2]),uv(second['pose'][:,:2])
    t0,t1=uv(first['pose'][:,2:]),uv(second['pose'][:,2:])
    turn=r1/r0
    shift=t1-turn*t0
    page=pre
    still=leader[page]==page
    require(np.array_equal(first['pose'][still],second['pose'][still]) and
            np.max(abs(abs(turn)-1.))<1e-7 and np.max(abs(turn-turn[page]))<1e-7 and
            np.max(abs(shift-shift[page]))<1e-6,'A whole page changed shape')
    old=np.fromfile(prior/'joints.bin','<i4').reshape(-1,12)
    new=np.fromfile(trial/'joints.bin','<i4').reshape(-1,12)
    require(len(old)+joint_count==len(new) and np.array_equal(old,new[:len(old)]) and
            len(np.unique(new[:,2]))==len(new),'Prior joint changed or contact reused')
    start=len(old)
    for a,b,u,v,n in transfers:
        require(np.all(new[start:start+n,:2]==[a,b]),'New seam has wrong endpoints')
        start+=n
    plan=read(trial/'plan.json')
    previous=read(prior/'plan.json')
    require(previous['frames']+released-plan['frames']==previous['components']-plan['components']==len(transfers),
            'Unexpected component change')
    return dict(joined=len(transfers),released=released,kept_joints=len(old),new_joints=joint_count,max_depth=int(depth.max()),
                **({'replay':sha(trial/'replay.json'),'events':sha(trial/'replay_events.i32')} if preserved else {}),
                old_frames=previous['frames'],new_frames=plan['frames'],rigid_per_page=True,
                **({'same_round':batch} if wave else {}),
                **({'from_small_pairs':formed,'planned_credit':plan['connected_credit']} if groups else {}),
                **({'through_arrivals':through} if groups and (trial/'group_contacts.csv').exists() else {}),
                prior=sha(prior/'score.json'),map=sha(trial/'map.bin'),seams=sha(trial/'joints.bin'))


def stage_partition(prior,folder):
    meta=read(prior.parent/'source.json')
    required=set(meta['cut']['bindings'])
    required.update(('claims.csv','availability.csv','tray.bin','tray.json'))
    if meta.get('orient'):required.update(('orientation.json','orientation.i8'))
    bound={}
    for name in sorted(required):
        src=prior.parent/name
        dst=folder/name
        if not dst.exists():shutil.copyfile(src,dst)
        require(sha(src)==sha(dst),'Changed recovery file '+name)
        bound[name]=storage.identity(dst.stat())
    meta['cut']['bindings']=bound
    meta['main_parent']=str(prior)
    if (folder/'source.json').exists():
        require(meta==read(folder/'source.json'),'Changed layout input')
    else:save(folder/'source.json',meta)
    return meta


def finish(parent,output,exe,threads,isolate=False):
    job=identity(parent,output,exe,False,isolate)
    require(read(output/'campaign.json')==job,'Changed main campaign')
    result=read(parent/'result.json')
    prior=Path(result['atlas'])
    folder=output/'partition'
    trial=folder/'assembly'
    stitch=read(trial/'stitch.json')
    require(stitch['sha256']==job['binary'] and stitch['inputs']==job['inputs'] and not stitch['rc'] and
            all(sha(trial/k)==v for k,v in stitch['outputs'].items()),'Changed main proposals')
    groups=isolate in ('groups','relay')
    require((trial/'group_contacts.csv').exists()==(isolate=='relay'),'Unexpected relay manifest')
    flags=(isolate in ('expanded','hinges','wave','mains','preserved'),groups,isolate=='wave',isolate=='preserved')
    summary=inspect_plan(prior,trial,*flags)
    save(output/'joins.json',summary)
    print('Whole-page readback',summary,flush=True)
    if not summary['joined']:
        save(output/'unchanged.json',dict(reason='no whole joins',parent=job['old_result']))
        return
    if not (folder/'source.json').exists():
        verify(dict(prior=prior),output,terminal_parent=prior.parent)
    stage_partition(prior,folder)
    source=sha(folder/'source.json')
    def stage(name,receipt):
        require(job['binary']==sha(exe),'Main binary changed')
        if not receipt.is_file():
            print('Checking',name,flush=True)
            subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('global_closeup_stitch.py')),
                            name,'--out',str(folder),'--exe',str(exe),'--threads',str(threads)],check=True,cwd=ROOT)
        r=read(receipt)
        require(r['rc']==0 and r['sha256']==job['binary'] and r['inputs']==source and
                r['cmd'][1]==name,'Changed or incomplete '+name)
    proposed=audit_cuts(trial,True)
    require(not proposed['rollback_required'],'Main merge loses prior cuts')
    save(trial/'provisional.json',proposed)
    stage('atlas',trial/'atlas.json')
    score=read(trial/'score.json')
    require(not score['cuts']['rollback_required'] and
            score['mesh']['original_faces']==result['score']['mesh']['original_faces'] and
            score['mesh']['bridge_faces']==result['score']['mesh']['bridge_faces']+2*summary['new_joints'],
            'Earlier cuts or original faces changed')
    if groups:
        before,after=credits(prior),credits(trial)
        require(not (before-after) and sum(after.values())==score['retention']['credited_pixels']>sum(before.values()),
                'Lost prior credit or no net recovery')
        old_good={int(r['component']) for r in rows(prior/'result/components.csv') if r['qualified']=='1'}
        new_good={int(r['component']) for r in rows(trial/'result/components.csv') if r['qualified']=='1'}
        final=np.fromfile(trial/'map.bin',MAP)['root']
        require({int(final[k]) for k in old_good}<=new_good and
                all(int(final[int(r['a'])]) in new_good for r in rows(trial/'group_fits.csv') if r['verdict']=='joined')
                and len(new_good)==len(old_good)+summary['from_small_pairs'],'Unqualified group after export')
        save(output/'group_changes.json',dict(before=sum(before.values()),after=sum(after.values()),
             improved_strips=len(after-before),lost_strips=len(before-after),after_score=sha(trial/'score.json')))
    elif isolate=='preserved':
        save(output/'preservation.json',verify_preserved(prior,trial,summary))
    elif isolate=='mains':
        verify_all_mains(prior,trial,summary)
    else:
        require(score['retention']==result['score']['retention'] and credits(prior)==credits(trial) and
                score['export']['qualifying_components']+summary['joined']==result['score']['export']['qualifying_components'],
                'Earlier credit or physical groups changed')
    rims={}
    if 'terminal_rims' in result:
        checks=parent/'rim_checks.json'
        require(result['terminal_rims']==dict(checks=sha(checks),audit=sha(prior/'result/rim_validation.json')),
                'Changed parent rim proof')
        if not (output/'rim_checks.json').exists():
            shutil.copyfile(checks,output/'rim_checks.json')
        require(sha(output/'rim_checks.json')==result['terminal_rims']['checks'],'Changed rim motion')
        rims=dict(terminal_rims=dict(checks=sha(output/'rim_checks.json'),audit=sha(trial/'result/rim_validation.json')),
                  rim_parent=job['old_result'])
    if (prior/'result/rim_validation.json').exists():
        old=read(prior/'result/rim_validation.json')
        new=read(trial/'result/rim_validation.json')
        require(old['shifted_vertices']==new['shifted_vertices'] and old['touched_faces']==new['touched_faces'] and
                not new['flat_overlaps'] and new['max_distortion']<=.10000001,'Local corrections inconsistent')
    stage('audit',trial/'validation/run.json')
    audit=trial/'validation/audit.json'
    stats=read(audit)
    require(not any(stats[k] for k in ('incident','remaining_conflicts','cross_frame','within_frame','out_of_band_faces')),
            'Post-merge mesh failed geometric validation')
    proof=verify_trial(trial)
    save(output/'source_readback.json',proof)
    require(job==identity(parent,output,exe,False,isolate) and summary==inspect_plan(prior,trial,*flags),'Changed comparison')
    save(output/'result.json',dict(sheet=result['sheet'],input_hash=result['input_hash'],source=result['source'],
             control=result['score']['retention'],atlas=str(trial),retains_source=True,geometry_only=True,
             source_readback=proof,score=score,validation=dict(path=str(audit),sha256=sha(audit),
             counts=stats,auditor=job['binary']),main_joins=summary,
             **rims))
    print('Certified',score['retention'],flush=True)


def verify_all_mains(prior,trial,summary):
    """Each union removes exactly one main without demoting an unrelated group."""
    def mains(folder):
        return {int(r['component']) for r in rows(folder/'result/components.csv')
                if min(int(r['preserved_pixels']),int(r['rerasterized_pixels']))>=250000}
    old,new=mains(prior),mains(trial)
    before,after=credits(prior),credits(trial)
    initial=np.fromfile(prior/'map.bin',MAP)['root']
    final=np.fromfile(trial/'map.bin',MAP)['root']
    for r in rows(trial/'main_joins.csv'):
        if r['verdict']=='joined':
            require(all(int(initial[int(r[k])]) in old for k in ('a','b')), 'Undersized parent in main join')
    require(not (before-after) and sum(after.values())==read(trial/'score.json')['retention']['credited_pixels']
            and {int(final[k]) for k in old}==new and len(old)-len(new)==summary['joined'],
            'Main join lost material or changed another group')


def verify_preserved(prior,trial,summary):
    """Compare physical groups on both grids. Never let a larger neighbour hide a loss."""
    before=np.fromfile(prior/'map.bin',MAP)['root']
    after=np.fromfile(trial/'map.bin',MAP)['root']
    require(len(before)==len(after)>0 and min(before.min(),after.min())>=0 and
            max(before.max(),after.max())<len(before) and np.array_equal(before[before],before) and
            np.array_equal(after[after],after) and np.array_equal(after[before],after),
            'Split or missing incoming group')
    def table(folder,roots):
        values=np.zeros((len(roots),3),dtype=np.int64)
        seen=np.zeros(len(roots),bool)
        for r in rows(folder/'result/components.csv'):
            i=int(r['component'])
            raw,retained,qualified=map(int,(r['preserved_pixels'],r['rerasterized_pixels'],r['qualified']))
            require(0<=i<len(roots) and not seen[i] and roots[i]==i and min(raw,retained)>=0
                    and qualified==int(min(raw,retained)>=250000 and int(r['mixed'])>=2),
                    'Bad physical group accounting')
            seen[i]=True
            values[i]=raw,retained,qualified
        require(np.array_equal(seen,roots==np.arange(len(roots))),'Missing group coverage')
        return values
    old=table(prior,before)
    new=table(trial,after)
    expected=np.zeros_like(new)
    np.add.at(expected,after,old)
    require(np.array_equal(expected[:,0],new[:,0]),'Original pixels changed within a union')
    lost=np.flatnonzero(new[:,1]<expected[:,1])
    require(not len(lost),f'Retained area decreased in {len(lost)} groups, first {lost[:5]}')
    require(np.all((expected[:,2]==0)|(new[:,2]==1)),'A qualified sheet lost eligibility')
    previous=credits(prior)
    current=credits(trial)
    require(not (previous-current),'A previously credited strip lost material')
    roots=np.flatnonzero(before==np.arange(len(before)))
    unions=np.flatnonzero(np.bincount(after[roots],minlength=len(before))>1)
    destinations=set()
    gains=[]
    pre=np.fromfile(trial/'pre_frames.i32','<i4')
    require(len(pre)==len(before),'Missing pre-join frame identities')
    for r in rows(trial/'main_joins.csv'):
        if r['verdict']!='joined':continue
        a,b,u,v=map(int,(r['a'],r['b'],r['receiver'],r['donor']))
        require(0<=min(a,b)<=max(a,b)<len(pre) and {pre[a],pre[b]}=={u,v},'Invalid join endpoints')
        if pre[b]==u:a,b=b,a
        dest,anchor,donor=map(int,(after[a],before[a],before[b]))
        require(anchor!=donor and dest==after[b] and dest not in destinations and
                min(old[anchor,:2])>=250000 and old[donor,1]>=128 and min(new[dest,:2])>=250000,
                'Not a complete attachment to an existing main')
        destinations.add(dest)
        gains.append(int(min(old[anchor,1],old[donor,1])))
    require(len(roots)-np.count_nonzero(after==np.arange(len(after)))==summary['joined']
            ==len(gains)>0 and destinations==set(unions),'Unexpected group reduction')
    return dict(groups_before=len(roots),groups_after=len(roots)-len(gains),
                original_pixels=int(old[:,0].sum()),retained_before=int(old[:,1].sum()),
                retained_after=int(new[:,1].sum()),additional_credit=sum((current-previous).values()),
                added_to_larger_groups=sum(gains),largest_attachment=max(gains),
                retained_losses=len(lost),split_groups=0,demoted_groups=0,strip_losses=0,
                prior=sha(prior/'result/components.csv'),components=sha(trial/'result/components.csv'),
                receipt=sha(trial.parents[1]/'joins.json'))


def finish_larger(parent,output,exe,threads,all_mains=False,*,preserved=False):
    """Optional last stage for the global driver. Reuse only the exact verified pass."""
    incoming=read(parent/'result.json')
    if not incoming.get('source_readback') or not read(Path(incoming['atlas']).parent/'source.json').get('cut',{}).get('keep_faces'):
        require(not preserved,'Preserved joins require a source-verified face-preserving partition')
        return parent,dict(joined=0,reason='requires a face-preserving partition')
    mode='preserved' if preserved else 'mains' if all_mains else 'wave' if read(parent/'campaign.json').get('group_cuts') else 'hinges'
    if not output.exists():plan(parent,output,exe,threads,mode)
    if not (output/'result.json').exists() and not (output/'unchanged.json').exists():
        finish(parent,output,exe,threads,mode)
    job=identity(parent,output,exe,False,mode)
    require(job==read(output/'campaign.json'),'Changed final join inputs')
    prior=Path(incoming['atlas'])
    trial=output/'partition/assembly'
    run=read(trial/'stitch.json')
    require(not run['rc'] and run['sha256']==job['binary'] and run['inputs']==job['inputs'] and
            all(sha(trial/k)==v for k,v in run['outputs'].items()),'Changed final joins')
    summary=inspect_plan(prior,trial,True,False,mode=='wave',preserved)
    require(summary==read(output/'joins.json'),'Changed large-sheet ledger')
    note=dict(campaign=str(output),prior=job['old_result'],joined=summary['joined'],
              links=summary['new_joints'],receipt=sha(output/'joins.json'))
    if not summary['joined']:
        require(not (output/'result.json').exists() and read(output/'unchanged.json')['parent']==job['old_result'],
                'Inconsistent empty join pass')
        return parent,note
    checked=validate(output)
    result=read(output/'result.json')
    if preserved:
        from global_closeup_join_sides import verify_final_replay
        require(read(output/'preservation.json')==verify_preserved(prior,trial,summary),
                'Changed per-group material evidence')
        note['preservation']=sha(output/'preservation.json')
        note['final_replay']=verify_final_replay(prior,trial,exe,summary)
    elif all_mains:
        verify_all_mains(prior,trial,summary)
    else:
        require(result['score']['retention']==incoming['score']['retention'] and
                incoming['score']['export']['qualifying_components']-summary['joined']==result['score']['export']['qualifying_components']
                and credits(prior)==credits(trial),'Changed final joined result')
    require(not (output/'unchanged.json').exists() and checked.samefile(trial) and
            result['main_joins']==summary and result['score']==read(trial/'score.json') and
            result['input_hash']==incoming['input_hash'] and result['validation']['auditor']==job['binary'],
            'Changed final joined result')
    return output,note


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['plan','finish'])
    cli.add_argument('--control',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--exe',type=Path,required=True)
    cli.add_argument('--threads',type=int,default=12,choices=range(1,65))
    cli.add_argument('--relay-groups',action='store_true',help='Let attached groups receive neighbours in later rounds')
    cli.add_argument('--groups',action='store_true',help='Recover complete unqualified groups on verified contacts')
    cli.add_argument('--same-round',action='store_true',help='Test independent whole joins on stationary receivers from a verified direct cut pass')
    cli.add_argument('--hinges',action='store_true',help='Test both physical bridge diagonals and local consensus on qualifying sheets')
    cli.add_argument('--expanded',action='store_true',help='Include isolated main groups, alternative poses and wider layouts')
    cli.add_argument('--isolate',action='store_true',help='Move loose material to a separate frame only for successful main joins')
    args=cli.parse_args()
    require(not (args.groups or args.relay_groups) or not (args.isolate or args.expanded or args.hinges or args.same_round),'Choose a group or a main search')
    mode='relay' if args.relay_groups else 'groups' if args.groups else 'wave' if args.same_round else 'hinges' if args.hinges else 'expanded' if args.expanded else args.isolate
    (plan if args.stage=='plan' else finish)(args.control.resolve(strict=True),args.out.resolve(),
                                             args.exe.resolve(strict=True),args.threads,mode)
