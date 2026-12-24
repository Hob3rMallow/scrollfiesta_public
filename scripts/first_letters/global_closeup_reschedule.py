"""Build a new six-round assembly from a certified parent and a nominated set of cuts.

The nomination supplies the face partition, edges and relative poses. Its
depth ledger is never used as the incoming state. No input file is updated.
"""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from global_closeup import ROOT, engine_record, read, require, save, sha, storage, twin_digest, twin_matches, verify
from global_closeup_compare_extensions import validate
from global_closeup_extend import verify_edge_usage, verify_history
from global_closeup_metrics import ISLAND, MAP
from global_closeup_preservation import verify_trial
from global_closeup_rounds import plan, replay

SEAM=np.dtype([('pair','<i4',2),('match','<i4'),('faces','<i4',(2,3)),('pad','<i4'),('quality','<f8')])


EXPORTS=('global_surface.vmesh','global_surface_chart.i32','global_surface_component.i32',
         'global_surface_frame.i32','global_surface_nrm.f32','global_surface_attr.u8',
         'global_surface_support.u8','components.csv','recoveries.csv')


def replay_source(current, atlas, job):
    """A prior replay only changes the clock. Follow its proposal, never its clock.

    Check both sides before carrying the existing island IDs through. The
    outer walk still checks every cut all the way to the requested seed.
    """
    schedule = job['schedule']
    proposal = Path(schedule['proposals']).resolve(strict=True)
    prior = validate(proposal)
    receipt = read(current/'result.json')
    report = read(current/'rounds.json')
    require(prior.parent.samefile(atlas.parent) and not prior.samefile(atlas)
            and job['contract'] == read(proposal/'campaign.json')['contract']
            and receipt['schedule'] == sha(current/'rounds.json')
            and report['ledger'] == sha(current/'rounds.csv')
            and schedule['ancestry'] == sha(current/'seed.i32')
            and report['nomination'] == sha(atlas/'score.json') == sha(prior/'score.json')
            and all(sha(Path(key)) == value for key,value in schedule['frozen'].items())
            and set(report['files']) == {'map.bin','plan.json','joints.bin','placements.csv'}
            and all(sha(atlas/key) == value for key,value in report['files'].items())
            and sha(prior/'joints.bin') == report['files']['joints.bin']
            and read(prior/'plan.json') == read(atlas/'plan.json'), "Inconsistent replay source")
    before = np.fromfile(prior/'map.bin', MAP)
    after = np.fromfile(atlas/'map.bin', MAP)
    require(len(before) == len(after) == report['pieces']
            and all(before[k].tobytes() == after[k].tobytes() for k in MAP.names if k != 'depth'),
            "A replay changed the partition or a pose")
    return proposal, dict(campaign=str(current),proposal=str(proposal),replay=receipt['schedule'],
                          input=report['nomination'],output=sha(atlas/'score.json'))


def ancestry(nomination, control):
    """Follow verified generation receipts back to the incoming placement."""
    current=nomination
    index=None
    chain=[]
    seen=set()
    while current!=control:
        require(current not in seen, "Cyclic proposal lineage")
        seen.add(current)
        atlas=validate(current)
        job=read(current/'campaign.json')
        if 'schedule' in job:
            current,receipt=replay_source(current,atlas,job)
            chain.append(receipt)
            continue
        parent=Path(job['control']).resolve(strict=True)
        incoming=validate(parent)
        proof=current/'history_check.json'
        history=read(proof) if proof.exists() else verify_history(incoming,atlas)
        header=sha(incoming/'score.json')
        require(job['old_score']==history['before']==header and job['old_result']==sha(parent/'result.json') and
                job['placement']==sha(incoming/'map.bin') and job['seams']==sha(incoming/'joints.bin') and
                history['after']==sha(atlas/'score.json') and history['same_joint_positions'] and
                history['same_profiles'] and history['same_main_poses'], "Changed nominated generation")
        info=read(atlas.parent/'source.json')
        path=atlas.parent/'ancestor.i32'
        require(storage.identity(path.stat())==info['cut']['bindings'][path.name] and
                path.stat().st_size*MAP.itemsize==(atlas/'map.bin').stat().st_size*4, "Bad partition ancestry")
        ids=np.fromfile(path,'<i4')
        require(ids.min()>=0 and ids.max()<(incoming/'map.bin').stat().st_size//MAP.itemsize, "Missing parent island")
        index=ids if index is None else ids[index]
        chain.append(dict(campaign=str(current),input=header,output=history['after'],ancestor=sha(path)))
        current=parent
    require(index is not None, "Supply an ancestor before the nominated extensions")
    return index,chain


def compose(p,q):
    a,b,x,y=p
    c,d,u,v=q
    return (a*c-b*d,b*c+a*d,a*u-b*v+x,b*u+a*v+y)


def check_corners(atlas,parts,target,moved):
    # The native UV check already requires a shared corner to have the same
    # page and rigid pose on both sides. Test every such ambiguous case in
    # its own disjoint source section against the actual retained vertex IDs.
    base=Path(read(atlas.parent/'source.json')['parent'])
    bucket=np.unique(np.column_stack([parts['section'],target['frame'],target['pose']]),
                     axis=0,return_inverse=True)[1].ravel()
    inspect=np.flatnonzero(moved & (np.bincount(bucket)[bucket]>1))
    if not len(inspect):
        return 0
    mesh=atlas/'result/global_surface.vmesh'
    nv,nf=map(int,np.fromfile(mesh,'<u8',2,offset=24))
    faces=np.memmap(mesh,'<i4','r',64+28*nv,(nf,3))
    owner=np.memmap(atlas.parent/'face_component.i32','<i4','r')
    with (base/'result/sections.csv').open() as f:
        spans=[(int(r['f_begin']),int(r['f_end'])) for r in csv.DictReader(f)]
    for i in inspect:
        start,stop=spans[parts['section'][i]]
        selected=owner[start:stop]==i
        triangles=faces[start:stop]
        require(selected.any() and not np.intersect1d(triangles[selected],triangles[~selected]).size,
                "Donor shares an unsplit vertex with another piece")
    return len(inspect)


def assemble(control, nomination):
    seed,atlas=validate(control),validate(nomination)
    index,lineage=ancestry(nomination,control)
    original=np.fromfile(seed/'map.bin',MAP)
    target=np.fromfile(atlas/'map.bin',MAP)
    initial=original[index]
    n=len(index)
    before=np.fromfile(seed.parent/'components.bin',ISLAND)
    after=np.fromfile(atlas.parent/'components.bin',ISLAND)
    require(n==len(target)==len(after) and len(before)==len(original) and
            (np.bincount(index,minlength=len(before))>0).all() and
            np.array_equal(np.bincount(index,weights=after['pixels']),before['pixels']) and
            np.array_equal(before['section'][index],after['section']), "Changed seed area or section")
    with (atlas.parent/'clips.csv').open() as f:
        cuts=list(csv.DictReader(f))
    first=read(seed.parent/'partition.json')['cuts']
    prior=np.fromfile(seed/'joints.bin',SEAM)
    joints=np.fromfile(atlas/'joints.bin',SEAM)
    keep=len(prior)
    require(len(joints)==read(atlas/'plan.json')['joints'] and keep==read(seed/'plan.json')['joints'] and
            np.array_equal(prior['match'],joints['match'][:keep]) and
            np.array_equal(np.sort(prior['pair'],axis=1),np.sort(index[joints['pair'][:keep]],axis=1)),
            "Lost installed joints")
    checks=verify_edge_usage(atlas,joints,keep,(seed.parent/'profiles.bin').stat().st_size//16)
    moved=np.zeros(n,bool)
    anchored=np.zeros(n,bool)
    pairs=[]
    pos=keep
    poses=initial['pose'].copy()
    for i,row in enumerate(cuts[first:],first):
        a,b,length=(int(row[k]) for k in ('new_anchor','new_donor','links'))
        group=joints[pos:pos+length]
        require(0<=a<n and 0<=b<n and a!=b and not moved[b] and not anchored[b] and
                length>=2 and len(group)==length and np.all(group['pair']==sorted((a,b))) and
                target['frame'][a]==target['frame'][b] and target['root'][a]==target['root'][b] and
                int(row['new_donor_pixels'])==after['pixels'][b], "Invalid transferred patch")
        relative=tuple(float(row['hint_'+k]) for k in ('cos','sin','tx','ty'))
        poses[b]=compose(poses[a],relative)
        pairs.append((a,b,pos,length,i))
        moved[b]=anchored[a]=True
        pos+=length
    require(pos==len(joints) and len(pairs)==checks['new_attachments'] and
            not moved[joints['pair'][:keep]].any(), "Changed anchor, missing joint or lost seed attachment")
    require(np.array_equal(poses.view('<u8'),target['pose'].view('<u8')), "Pose replay differs from nomination")
    # Treat a whole stationary page as one receiver, including unrelated
    # islands that share it. A detached page inherits the full seed depth.
    frame=target['frame']
    stationary=~moved
    require(np.array_equal(frame[frame],frame) and
            np.array_equal(np.unique(frame[stationary]),np.unique(frame)), "Missing stationary anchor")
    page=np.full(n,-1,'i4')
    page[frame[stationary]]=initial['frame'][stationary]
    require(np.array_equal(page[frame[stationary]],initial['frame'][stationary]) and
            np.array_equal(frame[joints['pair'][:keep,0]],frame[joints['pair'][:keep,1]]),
            "A page merged without a joint or lost an old joint")
    levels=np.zeros(n,'i4')
    np.maximum.at(levels,frame[stationary],initial['depth'][stationary])
    # Private IDs are distinct from all island indices, even if the
    # nominated page's numeric representative was itself transferred.
    units=frame+n
    units[moved]=np.flatnonzero(moved)
    edges=[(int(units[a]),b) for a,b,*_ in pairs]
    incoming={b:int(initial['depth'][b]) for _,b in edges}
    incoming.update({a:int(levels[a-n]) for a,_ in edges if a>=n})
    steps=plan(incoming,edges)
    final,rounds=replay(incoming,edges,steps)
    for node,(root,depth) in final.items():
        require(root>=n and (node==root if node>=n else frame[node]==root-n),
                "Replay assembled a different frame")
        levels[root-n]=depth
    result=target.copy()
    result['pose']=poses
    result['depth']=levels[frame]
    require((result['depth']>=initial['depth']).all() and (result['depth']<=6).all(),
            "Input depth lost or six rounds exceeded")
    notes=dict(earlier=int((result['depth']<target['depth']).sum()),
               later=int((result['depth']>target['depth']).sum()),
               released=int(((target['depth']==6)&(result['depth']<6)).sum()),
               depth_before=np.bincount(target['depth'],minlength=7).tolist(),
               depth_after=np.bincount(result['depth'],minlength=7).tolist(),
               attachments=len(pairs),preserved_joints=keep,checks=checks,rounds=rounds,
               original_pieces=len(before),pieces=n,lineage=lineage)
    notes['ambiguous_corners_checked']=check_corners(atlas,after,target,moved)
    return result,index,steps,pairs,notes


def build_ledger(control,nomination,all_joins):
    if all_joins:
        from global_closeup_arrivals import assemble_all
        require(control.samefile(nomination), "Use the complete nomination as the all-joins control")
        return assemble_all(validate(nomination),SEAM)
    return assemble(control,nomination)


def source_files(atlas):
    base=Path(read(atlas.parent/'source.json')['parent'])
    return [base/'active/placements.csv',base/'result/sections.csv',base/'result/summary.json',
            *(atlas.parent/f for f in ('components.bin','profiles.bin','matches.bin','halfedges.bin'))]


def validate_schedule(control,nomination,out,exe,*,all_joins=False):
    """Check a completed replay before resuming the continuation that uses it."""
    atlas,trial=map(validate,(nomination,out))
    result=read(out/'result.json')
    check_files(control,nomination,out,exe,trial,all_joins)
    require(result['validation']['auditor']==sha(exe) and
            result['score']==read(trial/'score.json') and result['schedule']==sha(out/'rounds.json') and
            result['identical']==sha(out/'identical.json'), "Changed replay certification")
    exports=read(out/'identical.json')
    require(set(exports)==set(EXPORTS) and
            all(sha(trial/'result'/k)==v==sha(atlas/'result'/k) for k,v in exports.items()),
            "Changed export since replay")


def check_files(control,nomination,out,exe,trial,all_joins):
    seed,atlas=map(validate,(control,nomination))
    campaign=read(out/'campaign.json')
    report=read(out/'rounds.json')
    schedule=campaign['schedule']
    require(schedule.get('all_joins',False)==all_joins and
            (not all_joins or all(str(p) in schedule['frozen'] for p in source_files(atlas))) and
            campaign['binary']==sha(exe) and
            campaign['contract']==read(nomination/'campaign.json')['contract'] and
            Path(campaign['control']).samefile(control) and Path(schedule['proposals']).samefile(nomination) and
            trial.samefile(atlas.parent/out.name) and campaign['old_result']==sha(control/'result.json') and
            campaign['old_score']==report['input']==sha(seed/'score.json') and
            report['nomination']==sha(atlas/'score.json')==sha(trial/'score.json') and
            report['ledger']==sha(out/'rounds.csv') and
            schedule['ancestry']==sha(out/'seed.i32'), "Changed replay or ancestry")
    verify(dict(seed=seed,proposal=atlas,**read(atlas.parent/'source.json')['physical']),out)
    require(all(sha(Path(k))==v for k,v in schedule['frozen'].items()) and
            set(report['files'])=={'map.bin','plan.json','joints.bin','placements.csv'} and
            all(sha(trial/k)==v for k,v in report['files'].items()), "Changed input or replay files")
    mapping,index,steps,pairs,notes=build_ledger(control,nomination,all_joins)
    require(all(report[k]==v for k,v in notes.items()) and (trial/'map.bin').read_bytes()==mapping.tobytes()
            and (out/'seed.i32').read_bytes()==index.tobytes(), "Different schedule or placements")
    with (out/'rounds.csv').open() as f:
        records=[tuple(map(int,r.values())) for r in csv.DictReader(f)]
    require(records==[(steps[i],*pairs[i]) for i in sorted(range(len(steps)),key=lambda i:(steps[i],i))],
            "Different replay ledger")
    require(sha(trial/'joints.bin')==sha(atlas/'joints.bin') and
            read(trial/'plan.json')==read(atlas/'plan.json'), "Changed seam set or plan")


def run(control,nomination,out,exe,threads,*,all_joins=False,finish=False):
    atlas=validate(nomination)
    seed=validate(control)
    trial=atlas.parent/out.name
    require(out.name.isidentifier() and out!=trial and not (out/'result.json').exists() and
            (finish or (not trial.exists() and not out.exists())), "Use a fresh replay directory")
    original=read(control/'result.json')
    reference=read(nomination/'result.json')
    source=Path(reference['source'])
    info=read(atlas.parent/'source.json')
    require(source.samefile(original['source']) and original['input_hash']==reference['input_hash']==
            sha(source/'inputs.json')==info['input_hash'], "Source changed")
    verify(dict(source=source,seed=seed,proposal=atlas,**info['physical']),out)
    if not finish:
        verify(dict(seed=seed,proposal=atlas),trial)
    else:
        verify(dict(replay=trial),out)
    for name,identity in info['cut']['bindings'].items():
        require(storage.identity((atlas.parent/name).stat())==identity, "Modified proposal "+name)
    inputs=read(nomination/'campaign.json')['contract']
    pin=engine_record('asm_ribbon')
    require('afgw8b' in pin['engine'] and pin['chart_min_area_within10_fraction']>=.9 and
            inputs['max_rounds']==6 and inputs['workstation']==pin['sha256']==sha(ROOT/pin['path']) and
            inputs['worker']==twin_digest(pin) and twin_matches(pin), "Changed assembly contract")
    binary=sha(exe)
    frozen=[control/'result.json',nomination/'result.json',seed/'map.bin',seed/'joints.bin',
            atlas.parent/'source.json',atlas/'map.bin',atlas/'joints.bin',atlas.parent/'clips.csv']
    if all_joins:
        frozen.extend(source_files(atlas))
        verify({str(i):p for i,p in enumerate(source_files(atlas))},out)
    hashes={str(p):sha(p) for p in frozen}
    if finish:
        require(hashes==read(out/'campaign.json')['schedule']['frozen'], "Changed original inputs")
        check_files(control,nomination,out,exe,trial,all_joins)
        for stage,receipt in [('atlas',trial/'atlas.json'),('audit',trial/'validation/run.json')]:
            record=read(receipt)
            cmd=record['cmd']
            require(record['rc']==0 and record['sha256']==binary and cmd[1]==stage and
                    Path(cmd[0]).samefile(exe) and Path(cmd[4 if stage=='atlas' else 2]).samefile(trial)
                    and record['inputs']==hashes[str(atlas.parent/'source.json')], "Unverified replay stage")
        return certify(out,trial,atlas,original,reference,binary,hashes,read(out/'rounds.json')['files'])
    print("Checking proposed cuts and constructing independent rounds",flush=True)
    mapping,index,steps,pairs,report=build_ledger(control,nomination,all_joins)
    print(report['attachments'],"attachments",report['released'],"islands with room left",report['rounds'],flush=True)
    out.mkdir(parents=True)
    trial.mkdir()
    index.tofile(out/'seed.i32')
    save(out/'campaign.json',dict(contract=inputs,binary=binary,executable=str(exe),
        control=str(control),old_score=sha(seed/'score.json'),old_result=sha(control/'result.json'),
        schedule=dict(proposals=str(nomination),frozen=hashes,ancestry=sha(out/'seed.i32'),
                      all_joins=all_joins)))
    mapping.tofile(trial/'map.bin')
    with (out/'rounds.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(('round','anchor','donor','first_joint','joint_count','cut'))
        for i in sorted(range(len(steps)),key=lambda k:(steps[k],k)):
            w.writerow((steps[i],*pairs[i]))
    shutil.copyfile(atlas/'joints.bin',trial/'joints.bin')
    require(sha(trial/'joints.bin')==hashes[str(atlas/'joints.bin')],"Joint copy failed")
    with (atlas/'placements.csv').open() as f,(trial/'placements.csv').open('x',newline='') as g:
        g.write(next(f))
        for i,(line,v) in enumerate(zip(f,mapping,strict=True)):
            row=line.split(',')
            require(int(row[0])==i and int(row[2])==v['frame'] and int(row[3])==v['root'],
                    "Placement index changed")
            row[4]=str(v['depth'])
            g.write(','.join(row))
    # Same cut inventory and joint IDs, so every area and face count must
    # be reproduced by the independent native atlas and its rasterizer.
    save(trial/'plan.json',read(atlas/'plan.json'))
    evidence={k:sha(trial/k) for k in ('map.bin','plan.json','joints.bin','placements.csv')}
    report.update(files=evidence,ledger=sha(out/'rounds.csv'),input=sha(seed/'score.json'),
                  nomination=sha(atlas/'score.json'))
    save(out/'rounds.json',report)
    for stage in ('atlas','audit'):
        require(sha(exe)==binary and sha(atlas.parent/'source.json')==hashes[str(atlas.parent/'source.json')],
                "Driver changed")
        cmd=[sys.executable,'-B',str(Path(__file__).with_name('global_closeup_stitch.py')),stage,
             '--out',str(atlas.parent),'--trial',trial.name,'--exe',str(exe),'--threads',str(threads)]
        subprocess.run(cmd,check=True,cwd=ROOT)
        receipt=read(trial/('atlas.json' if stage=='atlas' else 'validation/run.json'))
        require(receipt['rc']==0 and receipt['sha256']==binary and receipt['inputs']==hashes[str(atlas.parent/'source.json')],
                "Invalid verification receipt")
        if stage=='atlas':
            score=read(trial/'score.json')
            require(not score['cuts']['rollback_required'] and
                    score['retention']==reference['score']['retention'] and score['export']==reference['score']['export'],
                    "The replay changed coverage")
    return certify(out,trial,atlas,original,reference,binary,hashes,evidence)


def certify(out,trial,atlas,original,reference,binary,hashes,evidence):
    source=Path(reference['source'])
    score=read(trial/'score.json')
    require(score==reference['score'] and sha(trial/'score.json')==sha(atlas/'score.json'),
            "Different score after replay")
    audit=trial/'validation/audit.json'
    counts=read(audit)
    require(not any(counts[k] for k in ('remaining_conflicts','incident','out_of_band_faces')) and
            counts['faces']==score['mesh']['faces'], "Geometry audit failed")
    print("Checking source provenance and identical exports",flush=True)
    proof=verify_trial(trial,report_folder=out)
    save(out/'source_readback.json',proof)
    require(proof['source_faces_once'] and proof['vertex_provenance_exact'] and proof['source_world_positions_exact'],
            "Source readback failed")
    identical={}
    for name in EXPORTS:
        identical[name]=sha(trial/'result'/name)
        require(identical[name]==sha(atlas/'result'/name), "Different export "+name)
    require(all(sha(Path(k))==v for k,v in hashes.items()) and
            all(sha(trial/k)==v for k,v in evidence.items()),"Changed input or plan")
    save(out/'identical.json',identical)
    save(out/'result.json',dict(sheet=reference['sheet'],source=str(source),atlas=str(trial),
         input_hash=reference['input_hash'],control=original['score']['retention'],retains_source=True,
         source_readback=proof,validation=dict(path=str(audit),sha256=sha(audit),counts=counts,auditor=binary),
         geometry_only=True,score=score,schedule=sha(out/'rounds.json'),identical=sha(out/'identical.json')))
    print("Certified",trial,score['retention'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('control','nomination','out','exe'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--threads',type=int,default=12,choices=range(1,65))
    parser.add_argument('--all-joins',action='store_true',
                        help='Plan every installed seam from original section depths. Supply the same campaign as control and nomination.')
    parser.add_argument('--finish',action='store_true',
                        help='Recheck a completed native audit and finish interrupted verification')
    args=parser.parse_args()
    run(args.control.resolve(strict=True),args.nomination.resolve(strict=True),args.out.resolve(),
        args.exe.resolve(strict=True),args.threads,all_joins=args.all_joins,finish=args.finish)
