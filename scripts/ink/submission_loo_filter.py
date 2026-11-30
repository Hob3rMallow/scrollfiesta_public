"""Nested Label contradictions comparison for each independently held-out candidate."""
from __future__ import annotations
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/ink'),str(ROOT/'scripts/first_letters')]
import toolchain_env as TE
import annotation_series_worker as D
import ink_refresh as I
import label_contradictions as C
import submission_loo as L
import submission_loo_worker as B
from workspace_lock import write_json_atomic as write


def prepare(config,number):
    import readerv2_annotate as A
    parent,m,ws=L.get_run(config,number)
    bundle=I.read(parent/'refresh/worker_inputs.json');D.verify_files(bundle['files'])
    out=parent/'label_contradictions';out.mkdir(exist_ok=True)
    pinned=out/'inputs.json'
    if pinned.exists():
        existing=I.read(pinned);D.verify_files(existing['files'])
        (out/'push.txt').write_text('\n'.join(D.transfer_files(parent, existing['files'], pinned))+'\n',encoding='utf-8')
        return
    protocol=dict(method='Label contradictions / out-of-fold scores',scorer_source=D.relative(C.__file__),
        scorer_sha256=I.sha(C.__file__),folds=C.K,margin=C.MARGIN,buffer_px=A.BUFFER_PX,
        ink_remove_below=C.THRESHOLD,negative_labels='preserve all',scorer_robust={},
        outer_holdout='complete expanded candidate surface plus 20 voxels; every inner fold inherits it',
        steps=A.STEPS,optimizer=A.OPTIMIZER,learning_rate=A.LR_ADAMW,seed=A.SEED,
        comparison='same snapshot, base, optimizer, seed and GMM recipe; only contradicted ink labels removed',
        score_inference='historical exploration_fast; current source-volume/canvas transform; declared turn mask')
    write(out/'protocol.json',protocol)
    files=[Path(__file__),Path(C.__file__),out/'protocol.json']
    bundle=copy.deepcopy(bundle);bundle['files'].update({D.relative(p):I.sha(p) for p in files})
    bundle.update(filter_directory=D.relative(out),filter_protocol=protocol)
    write(pinned,bundle)
    (out/'push.txt').write_text('\n'.join(D.transfer_files(parent, bundle['files'], pinned))+'\n',encoding='utf-8')


def score_line(models,ws,reg,lab,fold):
    import numpy as np
    import torch
    import readerv2_annotate as A
    idx=np.flatnonzero(lab['pos']|lab['neg'])
    p=np.full(len(idx),np.nan,np.float32);base=p.copy()
    vol=A.open_volume(reg);bad=lab.get('bad')
    if bad is not None and bad.any():vol=A.BadZeroed(vol,*A.bad_source_pixels(reg['fragments'],bad))
    sites=np.unique(lab['site'].ravel()[idx]).tolist()
    for site,(y0,y1,x0,x1) in C.boxes(lab,sites).items():
        sl=np.s_[y0:y1,x0:x1]
        mask=(lab['site'][sl]==site)&(lab['pos'][sl]|lab['neg'][sl])
        yy,xx=np.nonzero(mask);flat=(yy+y0).astype(np.int64)*lab['pos'].shape[1]+xx+x0
        where=np.searchsorted(idx,flat)
        for model,dest in [(models[0],base),(models[fold[site]+1],p)]:
            with torch.no_grad():
                probability=A.predict_crop(model,vol,reg['fragments'],[x0,y0,x1,y1],A.gpu())
            dest[where]=probability[yy,xx]
        print(f'[orch] status OOF {reg["name"]} site {site}: {len(flat):,} labelled pixels',flush=True)
    C.validate_scores(lab,idx,p);C.validate_scores(lab,idx,base)
    return idx,p,base


def compute(parent):
    import numpy as np
    import torch
    import readerv2_annotate as A
    out=parent/'label_contradictions';bundle=I.read(out/'inputs.json');protocol=bundle['filter_protocol']
    D.verify_files(bundle['files']);stamps=D.check_sources(bundle)
    A.CONFIG=parent/'refresh/reader_config.json';ws=ROOT/bundle['frozen_workspace'];scroll=bundle['scroll']
    if A.gpu().type!='cuda':raise ValueError('CUDA required')
    if (protocol['folds'],protocol['margin'],protocol['buffer_px'],protocol['ink_remove_below'])!=(C.K,C.MARGIN,A.BUFFER_PX,C.THRESHOLD):
        raise ValueError('Scoring constants differ from the frozen protocol')
    if (A.STEPS,A.OPTIMIZER,A.LR_ADAMW,A.SEED)!=(protocol['steps'],protocol['optimizer'],protocol['learning_rate'],protocol['seed']):
        raise ValueError('Training constants changed')
    if I.sha(A.base_checkpoint(scroll))!=bundle['base']['sha256']:raise ValueError('Wrong base')
    print(f'[orch] stage candidate {bundle["candidate"]}: load certified outer-holdout labels',flush=True)
    labels=A.load_labels(ws,parent);fold,size,load=C.site_folds(labels)
    folds=dict(fold={str(s):k for s,k in fold.items()},size={str(s):v for s,v in size.items()},load=load)
    if (out/'folds.json').exists() and I.read(out/'folds.json')!=folds:raise ValueError('OOF site assignments changed')
    write(out/'folds.json',folds)
    model_paths=[];inner=[]
    for k in range(C.K):
        held={s for s,f in fold.items() if f==k};run=out/f'fold{k}';run.mkdir(exist_ok=True)
        recipe=dict(recipe='anchored',anchor_weight=1.0,robust={},only_scroll=scroll,
                    outer_candidate=bundle['candidate'],held_out_sites=sorted(held),protocol='Historical six-site-fold scorer')
        if (run/'recipe.json').exists() and I.read(run/'recipe.json')!=recipe:raise ValueError('Inner-fold recipe changed')
        write(run/'recipe.json',recipe)
        print(f'[orch] stage candidate {bundle["candidate"]}: OOF fold {k+1}/{C.K}, {len(held)} sites held out',flush=True)
        if not (run/scroll/'fold_all/receipt.json').exists():
            lab_k={n:C.held_out(lab,held,A.BUFFER_PX) for n,lab in labels.items()}
            counts={n:dict(ink=int(lab['pos'].sum()),notink=int(lab['neg'].sum())) for n,lab in lab_k.items()}
            write(run/'inner_holdout.json',dict(outer_certificate_sha256=bundle['holdout_certificate_sha256'],
                held_out_sites=sorted(held),buffer_px=A.BUFFER_PX,remaining=counts,
                only_deletions=True,held_out_site_labels_remaining=0))
            if not A.train(ws,run,lab_k,'all',scroll):raise ValueError('An OOF fold has no trainable label pair')
            del lab_k;gc.collect();torch.cuda.empty_cache()
        ib=dict(bundle,run=D.relative(run))
        D.validate_receipt(I.read(run/scroll/'fold_all/receipt.json'),ib);D.validate_checkpoint(run,ib)
        path=run/scroll/'fold_all/model.pth';model_paths.append(path)
        inner.append(dict(fold=k,sites=sorted(held),model=D.relative(path),sha256=I.sha(path),
                          certificate_sha256=I.sha(run/'inner_holdout.json')))
    models=[]
    for path in [A.base_checkpoint(scroll)]+model_paths:
        model=A.F.load_model(path,A.gpu())[0];model.eval();model.exploration_fast=True;models.append(model)
    filtered=out/'filtered';filtered.mkdir(exist_ok=True)
    recipe=I.read(parent/'recipe.json');recipe.update(filter='ink p_oof < 0.5; all not-ink preserved',
        parent_run=D.relative(parent),outer_candidate=bundle['candidate'])
    write(filtered/'recipe.json',recipe)
    summary={};certs={};regs={r['name']:r for r in A.ws_regions(ws)}
    for name,lab in labels.items():
        print(f'[orch] stage candidate {bundle["candidate"]}: score and filter {name}',flush=True)
        path=out/f'oof_{name}.npz'
        if path.exists():
            with np.load(path) as z:idx,p,base=z['idx'],z['p_oof'],z['p_base']
        else:
            idx,p,base=score_line(models,ws,regs[name],lab,fold)
            A.save_npz(path,idx=idx,p_oof=p,p_base=base)
        C.validate_scores(lab,idx,p);C.validate_scores(lab,idx,base)
        changed,removed=C.filtered_labels(lab,idx,p)
        dest=filtered/f'labels_{name}.npz';A.save_npz(dest,**changed)
        A.save_npz(out/f'removed_{name}.npz',idx=removed)
        summary[name]=C.score_summary(lab,idx,p,base)
        certs[name]=dict(parent_sha256=I.sha(parent/f'labels_{name}.npz'),filtered_sha256=I.sha(dest),
            scores_sha256=I.sha(path),removed_sha256=I.sha(out/f'removed_{name}.npz'),
            before_ink=int(lab['pos'].sum()),after_ink=int(changed['pos'].sum()),removed_ink=len(removed),
            notink_before=int(lab['neg'].sum()),notink_after=int(changed['neg'].sum()),
            all_nonink_arrays_identical=True,outer_exclusion_preserved=True)
        del changed,removed,idx,p,base;gc.collect()
    del models,model,labels;gc.collect();torch.cuda.empty_cache()
    total={key:sum(row[key] for row in certs.values()) for key in
           ['before_ink','after_ink','removed_ink','notink_before','notink_after']}
    write(out/'scores.json',dict(candidate=bundle['candidate'],total=total,regions=summary,inner_models=inner))
    write(out/'filter_certificate.json',dict(ok=True,candidate=bundle['candidate'],threshold=C.THRESHOLD,
        outer_certificate_sha256=bundle['holdout_certificate_sha256'],
        rule='Remove precisely ink-labelled pixels with finite p_oof < 0.5. No other label-array change.',
        total=total,regions=certs,inner_models=inner))
    final_bundle=dict(bundle,run=D.relative(filtered))
    print(f'[orch] stage candidate {bundle["candidate"]}: final GMM tune after removing {total["removed_ink"]:,} contradicted ink pixels',flush=True)
    if not A.train(ws,filtered,A.load_labels(ws,filtered),'all',scroll):raise ValueError('No labels after filtering')
    D.validate_receipt(I.read(filtered/scroll/'fold_all/receipt.json'),final_bundle)
    D.validate_checkpoint(filtered,final_bundle)
    if not (filtered/'refresh/worker/stats.json').exists():B.infer(filtered,ws,final_bundle,stamps)
    D.check_sources(bundle);D.verify_files(bundle['files'])
    paths=[p for p in out.rglob('*') if p.is_file() and p.name not in {'result.json','push.txt','inputs.json'}]
    write(out/'result.json',dict(machine=platform.node(),candidate=bundle['candidate'],completed_utc=I.now(),
        inputs_sha256=I.sha(out/'inputs.json'),model_sha256=I.sha(filtered/scroll/'fold_all/model.pth'),
        total=total,files={D.relative(p):I.sha(p) for p in paths}))
    print(f'[orch] status candidate {bundle["candidate"]}: nested OOF filter and comparison map complete',flush=True)


def validate(config,number):
    import numpy as np
    import readerv2_annotate as A
    parent,m,ws=L.get_run(config,number);out=parent/'label_contradictions'
    bundle=I.read(out/'inputs.json');result=I.read(out/'result.json');cert=I.read(out/'filter_certificate.json')
    if result['inputs_sha256']!=I.sha(out/'inputs.json'):raise ValueError('Filter output belongs to different inputs')
    D.verify_files(bundle['files']);D.verify_files(result['files']);D.check_sources(bundle)
    if not cert['ok'] or cert['outer_certificate_sha256']!=I.sha(parent/'holdout_certificate.json'):
        raise ValueError('Filter lost its candidate holdout certificate')
    for name,row in cert['regions'].items():
        with np.load(parent/f'labels_{name}.npz') as a,np.load(out/'filtered'/f'labels_{name}.npz') as b,np.load(out/f'oof_{name}.npz') as p:
            C.validate_filter(dict(a),dict(b),p['idx'],p['p_oof'])
    final=out/'filtered';fb=dict(bundle,run=D.relative(final))
    D.validate_receipt(I.read(final/bundle['scroll']/'fold_all/receipt.json'),fb)
    D.validate_checkpoint(final,fb)
    for k in range(C.K):
        run=out/f'fold{k}';ib=dict(bundle,run=D.relative(run))
        D.validate_receipt(I.read(run/bundle['scroll']/'fold_all/receipt.json'),ib)
        D.validate_checkpoint(run,ib)
    for name in m['regions']:I.assert_geometry(m,name)
    write(out/'validated.json',dict(candidate=number,completed_utc=I.now(),model_sha256=result['model_sha256'],
        independently_checked_all_filtered_arrays=True,all_notink_preserved=True,total=cert['total']))


def schedule(config):
    cfg=I.read(config);out=ROOT/cfg['output'];path=out/'filter_jobs.json'
    worker = TE.ssh_worker(cfg.get('machine'))
    jobs=I.read(path) if path.exists() else {};baseline=I.read(out/'worker_jobs.json')
    runs=I.read(out/'runs.json')['candidates']
    def add(key,argv,after,resources,**extra):
        if key not in jobs:
            jobs[key]=I.api('jobs',dict(name=f'PHerc0211 label contradictions: {key}',owner='ink-refresh',
                argv=[str(TE.venv_python()),'-u']+list(map(str,argv)),cwd=str(ROOT),
                env=dict(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),
                resources=resources,mem_cap=bool(resources.get('machine')),priority=cfg.get('priority',15),after=list(after),
                on_reboot='requeue',tags=['ink-refresh','PHerc0211','label-contradictions'],
                submit_key=f'loo-oof:{cfg["output"]}:{key}',**extra))['id'];write(path,jobs)
        return jobs[key]
    for n in range(1,6):
        run=Path(runs[str(n)]);folder=run/'label_contradictions';rel=D.relative(run);stop=str(folder/'STOP_WORKER')
        prep=add(f'inputs:{n}',[__file__,'prepare',config,n],[baseline[f'inputs:{n}']],dict(mem_gb=4,threads=2,gpu='none'))
        compute=add(f'compute:{n}',['scripts/orchestrator/remote_job.py','--machine',worker,'--name',f'PHerc0211_OOF_cand{n}_{run.name}',
            '--stop-file',stop,'--push-list',folder/'push.txt','--pull',f'{rel}/label_contradictions',
            '--env','RV2A_GPU_FRACTION=0','--','{python}','-u','scripts/ink/submission_loo_filter.py','compute',rel],
            [prep,baseline[f'validate:{n}']],dict(machine=worker,mem_gb=.25,slots=[worker+'_reink']),stop_file=stop)
        add(f'validate:{n}',[__file__,'validate',config,n],[compute],dict(mem_gb=48,threads=4,gpu='none'))
    print(json.dumps(jobs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','compute','validate','submit']);p.add_argument('path',type=Path)
    p.add_argument('number',nargs='?',type=int);a=p.parse_args()
    if a.stage=='submit':schedule(a.path)
    elif a.stage=='compute':compute(ROOT/a.path)
    elif not os.environ.get('ORCH_JOB_ID'):raise RuntimeError('Use the orchestrator')
    else:globals()[a.stage](a.path,a.number)
