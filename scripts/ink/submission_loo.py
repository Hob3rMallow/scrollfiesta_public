"""Versioned candidate leave-one-out campaign, using the served expanded geometry.

One immutable annotation snapshot, one full-surface/3-D exclusion per candidate,
and independent base-initialized fine-tunes. Substantial stages use orchestrator jobs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ink'), str(ROOT/'scripts/first_letters')]
import toolchain_env as TE
import tif_view as TV  # noqa: E402  -- packed (deflate) block exports since 2026-10-21
import annotation_series as S
import ink_refresh as I
from workspace_lock import geometry_identity, locked, write_json_atomic as write


def submit_job(config, stage, number='', *, after=(), mem=2, threads=1):
    cfg = I.read(config)
    return I.api('jobs', dict(name=f'PHerc0211 submission LOO: {stage} {number}'.rstrip(),
        owner='ink-refresh', argv=[str(TE.venv_python()), '-u', str(Path(__file__)),
                                  'worker', str(config), stage]+([str(number)] if number!='' else []), cwd=str(ROOT),
        env=dict(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                 NUMEXPR_NUM_THREADS='1', RV2A_LABEL_WORKERS='2', RV2A_GPU_FRACTION='0'),
        resources=dict(mem_gb=mem, threads=threads, gpu='none'), mem_cap=False,
        priority=cfg.get('priority',15), after=list(after), on_reboot='requeue',
        tags=['ink-refresh','PHerc0211','submission-loo'],
        submit_key=f'submission-loo:{cfg["output"]}:{stage}:{number}'))['id']


def candidate_record(selection, store, ws):
    q = copy.deepcopy(next(c for c in store['candidates'] if c['id'] == selection['id']))
    export_path = ROOT/selection['export']
    export = I.read(export_path)
    reg = I.read(ws/'regions'/selection['region']/'region.json')
    if list(export['shape_hw']) != [reg['height'],reg['width']]:
        raise ValueError('Expanded export and served region dimensions differ')
    q.update(n=selection['number'], closeup=selection['closeup'], inference_region=selection['region'],
             source=dict(seg=export['tifxyz'], sub=str(export_path.parent), name=Path(export['layers']).stem),
             rect_canvas=[0,0,reg['width'],reg['height']], beauty_ct=export['ct'],
             display_valid=str(ws/'regions'/selection['region']/'valid.png'), export=export,
             selection=selection)
    paths=[export_path,Path(export['ct']),
           export_path.parent/'render/orient.json']
    paths += [Path(export['tifxyz'])/f'{a}.tif' for a in ('mask','x','y','z')]
    q['inputs']={str(p):I.sha(p) for p in paths}
    q['geometry_agreement']=verify_candidate_geometry(reg,Path(export['tifxyz']),Path(q['display_valid']))
    q['region_sha256']=I.sha(ws/'regions'/selection['region']/'region.json')
    q['valid_sha256']=I.sha(q['display_valid'])
    return q


def verify_candidate_geometry(reg,segment,valid_path):
    """Every displayed point must be the same point in the held-out export."""
    import numpy as np
    import tifffile
    from PIL import Image
    import surface_snapshot as SS
    Image.MAX_IMAGE_PIXELS=None
    valid=np.asarray(Image.open(valid_path))>0
    if len(reg['fragments'])!=1:raise ValueError('Expanded candidate must have one canvas fragment')
    f=reg['fragments'][0]; x,y,X,Y=map(int,f['source'])
    if f['crop']!=[0,0,reg['width'],reg['height']]:raise ValueError('Unexpected expanded canvas crop')
    blocks=SS.relevant_blocks(SS.resolved_blocks(I.read(reg['layers_report'])),[f])
    if len(blocks)!=1 or not (blocks[0]['col0']<=x<X<=blocks[0]['col1']):
        raise ValueError('Expanded canvas does not have one unambiguous geometry block')
    lp=Path(blocks[0]['ledger']); block=lp.parent/lp.name.replace('_ledger.json','')
    sx=x-blocks[0]['col0']; expected_shape=(reg['height'],reg['width'])
    if valid.shape!=expected_shape:raise ValueError('Candidate validity shape differs')
    for axis in ('mask','x','y','z'):
        a=TV.open_view(segment/f'{axis}.tif'); b=TV.open_view(block/f'{axis}.tif')
        if a.shape!=expected_shape:raise ValueError('Candidate geometry shape differs from inference')
        for lo in range(0,reg['height'],512):
            hi=min(lo+512,reg['height']); v=valid[lo:hi]
            aa=a[lo:hi]; bb=b[y+lo:y+hi,sx:sx+reg['width']]
            if bb.shape!=aa.shape:raise ValueError('Block geometry does not cover the candidate')
            if axis=='mask':ok=np.all(aa[v]>0) and np.all(bb[v]>0)
            else:ok=np.array_equal(aa[v],bb[v]) and np.isfinite(aa[v]).all()
            if not ok:raise ValueError(f'Candidate {axis} differs between holdout and inference')
        del a,b
    return dict(all_displayed_points_match=True,pixels=int(valid.sum()),ledger=str(lp),ledger_sha256=I.sha(lp))


def freeze(config):
    import readerv2_annotate as A
    cfg=I.read(config); out=ROOT/cfg['output']; out.mkdir(parents=True,exist_ok=True)
    with locked(out/'freeze.lock'):
        if (out/'runs.json').exists():
            if I.read(out/'runs.json')['config_sha256']!=I.sha(config):
                raise ValueError('Campaign already frozen with another config')
            return
        ws=ROOT/cfg['workspace']; frozen=out/'ws'; frozen.mkdir(parents=True,exist_ok=True)
        store_sha=I.sha(ws/'submission_candidates.json'); store=I.read(ws/'submission_candidates.json')
        candidates=[]
        for c in cfg['candidates']:
            print(f'[orch] stage certify expanded candidate {c["number"]}/5 geometry',flush=True)
            q=candidate_record(c,store,ws);candidates.append(q)
            write(out/f'candidate{c["number"]}_inputs.json',q)
        # Hashing several GB of geometry must precede the short workspace snapshot,
        # otherwise unrelated close-up publications invalidate a sound read-only copy.
        workspace_sha=I.sha(ws/'workspace.json'); workspace=I.read(ws/'workspace.json')
        entries=S.selected_entries(workspace,cfg)
        labels=I.copy_labels(ws,out/'labels_snapshot',[e['name'] for e in entries])
        shutil.copytree(out/'labels_snapshot',frozen/'labels',dirs_exist_ok=True)
        regions={}
        for e in entries:
            src=ws/e['dir']; dest=frozen/'regions'/e['name']; dest.mkdir(parents=True,exist_ok=True)
            checksum=I.sha(src/'region.json'); info=I.read(src/'region.json'); original=dict(e,**info,path=src)
            regions[e['name']]=dict(path=str(src),region_sha256=checksum,valid_sha256=I.sha(src/'valid.png'))
            shutil.copy2(src/'valid.png',dest/'valid.png')
            masks=[(p['excludes'],e['name']) for p in workspace.get('exploration_publications',[])
                   if e['name'] in p.get('excludes',{})]
            if info.get('physical_no_train'): masks.append((info,'physical_no_train'))
            for i,(container,key) in enumerate(masks):
                mask=container[key]
                if not isinstance(mask,dict) or mask.get('geometry')!=geometry_identity(original):
                    raise ValueError(f'{e["name"]}: stale exclusion geometry')
                dst=dest/f'exclusion_{i}.png'; shutil.copy2(mask['path'],dst); container[key]=str(dst)
            write(dest/'region.json',info); e['dir']=f'regions/{e["name"]}'
        workspace['regions']=entries; write(frozen/'workspace.json',workspace)
        write(frozen/'submission_candidates.json',store)
        base_cfg=A.config(); base=A.base_spec(cfg['scroll'],base_cfg)
        if I.sha(ROOT/base['checkpoint'])!=base['sha256']:raise ValueError('Base checkpoint changed')
        S.verify_snapshot_copy(ws,frozen,workspace_sha,regions,labels)
        if any(q['region_sha256']!=regions[q['inference_region']]['region_sha256'] or
               q['valid_sha256']!=regions[q['inference_region']]['valid_sha256'] for q in candidates):
            raise ValueError('Candidate changed between geometry certification and snapshot')
        if I.sha(ws/'submission_candidates.json')!=store_sha:raise ValueError('Candidate store changed')
        timestamp=I.now(); runs=dict(snapshot_utc=timestamp,config_sha256=I.sha(config),candidates={})
        sources=[Path(__file__),S.__file__,I.__file__,A.__file__]+[ROOT/'scripts/ink'/p for p in
            ['sheet_holdout.py','holdout_cert.py','bounded_holdout.py','proximity_cache.py',
             'surface_snapshot.py','annotation_series_worker.py','ink_evidence.py','ink_fast_infer.py']]
        sources += [ROOT/'scripts/first_letters'/p for p in ['fl_ship.py','fl_submission.py','fl10_ink_finetune.py']]
        for q in candidates:
            run=I.allocate_run(ws); refresh=run/'refresh'; refresh.mkdir()
            shutil.copytree(out/'labels_snapshot',run/'labels_snapshot')
            rcfg=dict(cfg,holdout_candidate=q['n'],holdout_scope='all_candidate_sheets',split_prepare=True)
            manifest=dict(schema='submission-loo-v1',run=str(run),workspace=str(ws),frozen_workspace=str(frozen),
                config=rcfg,snapshot_utc=timestamp,labels=labels,regions=regions,candidates=[q],base=base,
                source_files={Path(p).resolve().relative_to(ROOT).as_posix():I.sha(p) for p in sources})
            write(refresh/'manifest.json',manifest);write(refresh/'reader_config.json',base_cfg)
            recipe=S.pinned_recipe(A,ws,dict(cfg,series='s1'))
            recipe.update(protocol=f'Candidate {q["n"]}: complete expanded surface + 20-voxel holdout',series=None)
            write(run/'recipe.json',recipe);write(refresh/'pinned_recipe.json',recipe)
            ship=I.read(ROOT/'configs/first_letters/ship_pherc0211_prox20.json')
            ship.update(workspace=str(frozen),exp=str(refresh/'beauty'))
            write(refresh/'ship.json',ship)
            A.set_status(run,'submission holdout queued',only_scroll=cfg['scroll'],folds=0,done=False)
            runs['candidates'][str(q['n'])]=str(run)
        write(out/'runs.json',runs);write(out/'snapshot.json',dict(snapshot_utc=timestamp,labels=labels,
            base=base,candidates=candidates,workspace_sha256=workspace_sha,candidate_store_sha256=store_sha))
    print(json.dumps(runs),flush=True)


def get_run(config,number):
    cfg=I.read(config)
    return I.context(I.read(ROOT/cfg['output']/'runs.json')['candidates'][str(number)])


def replay(config):
    import sheet_holdout as H
    run,m,ws=get_run(config,1)
    for name in m['regions']:I.assert_geometry(m,name)
    H.replay_labels(run,m,ws)


def prepare(config,number):
    import sheet_holdout as H
    import readerv2_annotate as A
    run,m,ws=get_run(config,number); first,_,_=get_run(config,1)
    done=run/'refresh/prepared.json'
    if done.exists():return I.verify_artifacts(I.read(done)['files'])
    if run!=first and not (run/'labels_replayed/complete.json').exists():
        rec=I.read(first/'labels_replayed/complete.json');I.verify_artifacts(rec['files'])
        target=run/'labels_replayed';target.mkdir(exist_ok=True); files={}
        for source,h in rec['files'].items():
            dest=target/Path(source).name
            if not dest.exists():os.link(source,dest)
            files[str(dest)]=h
        write(target/'complete.json',dict(completed_utc=I.now(),shared_from=str(first),files=files))
    A.CONFIG=run/'refresh/reader_config.json'
    I.prepare(run,m,ws)
    # sheet_holdout pins the anchor; retain this campaign's explicit GMM recipe too.
    recipe=I.read(run/'refresh/pinned_recipe.json')
    recipe['leave_one_out']=I.read(run/'labels.json')['leave_one_out']
    write(run/'recipe.json',recipe)
    rec=I.read(done);rec['files'][str(run/'recipe.json')]=I.sha(run/'recipe.json');write(done,rec)
    print(json.dumps(dict(run=run.name,candidate=number,certified=H.certify(run)['ok'])),flush=True)


def schedule(config):
    cfg=I.read(config); out=ROOT/cfg['output'];out.mkdir(parents=True,exist_ok=True)
    path=out/'jobs.json';jobs=I.read(path) if path.exists() else {}
    def add(key,stage,number='',**kw):
        if key not in jobs:jobs[key]=submit_job(config,stage,number,**kw);write(path,jobs)
        return jobs[key]
    f=add('freeze','freeze',mem=4,threads=2)
    l=add('labels','labels',after=[f],mem=64,threads=8)
    prev=l
    for n in range(1,6):
        prev=add(f'prepare:{n}','prepare',n,after=[prev],mem=48,threads=8)
    print(json.dumps(jobs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['submit','worker'])
    p.add_argument('config',type=Path);p.add_argument('stage',nargs='?');p.add_argument('number',nargs='?',default='')
    a=p.parse_args()
    if a.command=='submit':schedule(a.config)
    elif not os.environ.get('ORCH_JOB_ID'):raise RuntimeError('Run substantial stages through the orchestrator')
    elif a.stage=='freeze':freeze(a.config)
    elif a.stage=='labels':replay(a.config)
    elif a.stage=='prepare':prepare(a.config,int(a.number))
    else:raise ValueError(a.stage)
