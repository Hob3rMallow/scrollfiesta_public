"""worker fine-tunes and full-canvas probability maps for certified candidate holdouts."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/ink'),str(ROOT/'scripts/first_letters')]
import annotation_series_worker as D
import ink_refresh as I
import ink_evidence as E
import submission_loo as L
import toolchain_env as TE
from workspace_lock import write_json_atomic as write


def prepare(config,number):
    import sheet_holdout as H
    run,m,ws=L.get_run(config,number)
    I.verify_artifacts({str(ROOT/p):h for p,h in m['source_files'].items()})
    existing=run/'refresh/worker_inputs.json'
    if existing.exists() and I.read(existing).get('candidate')==number:
        bundle=I.read(existing);D.verify_files(bundle['files'])
        I.verify_artifacts(I.read(run/'refresh/prepared.json')['files'])
        (run/'refresh/worker_push.txt').write_text('\n'.join(D.transfer_files(run, bundle['files'], existing))+'\n',encoding='utf-8')
        return
    # The campaign's final certify() refreshes the timestamp after prepared.json
    # was written. Verify every actual input, then independently re-certify with
    # the candidate identities and pin that final certificate before worker export.
    prepared=I.read(run/'refresh/prepared.json');certificate=run/'holdout_certificate.json'
    I.verify_artifacts({p:h for p,h in prepared['files'].items() if Path(p)!=certificate})
    previous=dict(prepared_sha256=prepared['files'][str(certificate)],current_sha256=I.sha(certificate))
    verified=H.certify(run,expected=m['candidates'],save=False)
    if not verified['ok']:raise ValueError('Uncertified candidate holdout')
    write(certificate,verified)
    previous['final_sha256']=I.sha(certificate)
    write(run/'refresh/certificate_finalization.json',dict(**previous,
        rule='All prepared label/geometry files verified unchanged; independent full certificate with frozen candidate identities'))
    prepared['files'][str(certificate)]=previous['final_sha256'];write(run/'refresh/prepared.json',prepared)
    D.prepare(run)
    p=run/'refresh/worker_inputs.json';b=I.read(p)
    q,=m['candidates']; b.update(candidate=q['n'],map_region=q['inference_region'],
        holdout_certificate_sha256=I.sha(run/'holdout_certificate.json'))
    for f in [Path(__file__),run/'holdout_certificate.json',run/'refresh/certificate_finalization.json']:
        b['files'][D.relative(f)]=I.sha(f)
    write(p,b)
    (run/'refresh/worker_push.txt').write_text('\n'.join(D.transfer_files(run, b['files'], p))+'\n',encoding='utf-8')


def infer(run,ws,bundle,stamps):
    import numpy as np
    import torch
    import tifffile
    from PIL import Image
    import readerv2_annotate as A
    Image.MAX_IMAGE_PIXELS=None
    name=bundle['map_region']; reg=next(r for r in A.ws_regions(ws) if r['name']==name)
    folder=run/'refresh/worker';folder.mkdir(parents=True,exist_ok=True)
    model_path=run/bundle['scroll']/'fold_all/model.pth'
    model=A.F.load_model(model_path,A.gpu())[0];model.eval()
    valid=np.asarray(Image.open(reg['path']/'valid.png'))>0
    bad=A.replay_bad(ws/'labels',name,valid.shape);vol=A.open_volume(reg)
    if bad.any():vol=A.BadZeroed(vol,*A.bad_source_pixels(reg['fragments'],bad))
    rect=[0,0,reg['width'],reg['height']]
    print(f'[orch] stage candidate {bundle["candidate"]}: full-canvas inference',flush=True)
    with torch.no_grad():prob=A.predict_crop(model,vol,reg['fragments'],rect,A.gpu())
    if not np.isfinite(prob).all():raise ValueError('Nonfinite candidate probabilities')
    prob[~valid|bad]=0
    tifffile.imwrite(folder/'probability.tif',prob.astype(np.float32),compression='zlib')
    map_path=folder/f'{name}_k+00_ftall-{run.name}_{A.MAP_TAG}.tif'
    A.write_map(map_path,prob,valid&~bad)
    source=str(TE.local_path(reg['zarr']))
    E.write_map_evidence(map_path,reg,[rect],valid,bad,model_path,I.sha(model_path),stamps[source])
    stats=dict(candidate=bundle['candidate'],shape=list(prob.shape),valid_pixels=int((valid&~bad).sum()),
               share_ge_05=float((prob[valid&~bad]>=.5).mean()),mean_probability=float(prob[valid&~bad].mean()))
    write(folder/'stats.json',stats)
    del model;torch.cuda.empty_cache()


def compute(run):
    import readerv2_annotate as A
    bundle=I.read(run/'refresh/worker_inputs.json');D.verify_files(bundle['files'])
    stamps=D.check_sources(bundle);ws=ROOT/bundle['frozen_workspace'];scroll=bundle['scroll']
    A.CONFIG=run/'refresh/reader_config.json'
    if A.gpu().type!='cuda':raise RuntimeError('CUDA required')
    if I.sha(A.base_checkpoint(scroll))!=bundle['base']['sha256']:raise ValueError('Wrong frozen base')
    print(f'[orch] stage candidate {bundle["candidate"]}: train from main_p30m, candidate held out',flush=True)
    if not A.train(ws,run,A.load_labels(ws,run),'all',scroll):raise ValueError('No trainable labels')
    D.validate_receipt(I.read(run/scroll/'fold_all/receipt.json'),bundle)
    D.validate_checkpoint(run,bundle)
    if not (run/'refresh/worker/stats.json').exists():infer(run,ws,bundle,stamps)
    D.check_sources(bundle);D.verify_files(bundle['files'])
    paths=list((run/scroll/'fold_all').glob('*'))+list((run/'refresh/worker').glob('*'))+[run/'checkpoint_validation.json']
    write(run/'refresh/remote_result.json',dict(machine=platform.node(),finished_utc=I.now(),
        inputs_sha256=I.sha(run/'refresh/worker_inputs.json'),candidate=bundle['candidate'],map_region=bundle['map_region'],
        model_sha256=I.sha(run/scroll/'fold_all/model.pth'),sources=stamps,
        files={D.relative(p):I.sha(p) for p in paths if p.is_file()}))
    print('[orch] status candidate model and probability map complete',flush=True)


def validate(config,number):
    run,m,ws=L.get_run(config,number)
    b=I.read(run/'refresh/worker_inputs.json');r=I.read(run/'refresh/remote_result.json')
    if r['inputs_sha256']!=I.sha(run/'refresh/worker_inputs.json'):raise ValueError('Result from another frozen bundle')
    D.verify_files(b['files']);D.verify_files(r['files']);D.check_sources(b)
    for name in m['regions']:I.assert_geometry(m,name)
    I.verify_artifacts(m['candidates'][0]['inputs'])
    if I.sha(run/'holdout_certificate.json')!=b['holdout_certificate_sha256']:raise ValueError('Holdout changed')
    D.validate_checkpoint(run,b)
    model=I.model_path(run,m);receipt=I.read(model.parent/'receipt.json');D.validate_receipt(receipt,b)
    if I.sha(model)!=r['model_sha256']:raise ValueError('Checkpoint result mismatch')
    write(run/'refresh/trained.json',dict(model=str(model),sha256=r['model_sha256'],receipt=receipt,
        snapshot_utc=m['snapshot_utc'],validation='Certified full candidate holdout; finite training; input/output hashes match'))
    write(run/'refresh/validated.json',dict(completed_utc=I.now(),candidate=number,model_sha256=r['model_sha256'],
        map=str(run/'refresh/worker/probability.tif'),sha256=I.sha(run/'refresh/worker/probability.tif')))


def schedule(config):
    cfg=I.read(config);out=ROOT/cfg['output'];path=out/'worker_jobs.json'
    worker = TE.ssh_worker(cfg.get('machine'))
    jobs=I.read(path) if path.exists() else {};previous=I.read(out/'jobs.json')
    runs=I.read(out/'runs.json')['candidates']
    def add(key,argv,after,resources,**extra):
        if key not in jobs:
            jobs[key]=I.api('jobs',dict(name=f'PHerc0211 submission LOO: {key}',owner='ink-refresh',
                argv=[str(TE.venv_python()),'-u']+list(map(str,argv)),cwd=str(ROOT),
                env=dict(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                         RV2A_GPU_FRACTION='0'),resources=resources,mem_cap=bool(resources.get('machine')),
                priority=cfg.get('priority',15),after=list(after),on_reboot='requeue',
                tags=['ink-refresh','PHerc0211','submission-loo'],submit_key=f'loo-worker:{cfg["output"]}:{key}',**extra))['id']
            write(path,jobs)
        return jobs[key]
    for n in range(1,6):
        run=Path(runs[str(n)]);rel=D.relative(run);stop=str(run/'refresh/STOP_WORKER')
        prep=add(f'inputs:{n}',[__file__,'prepare',config,n],[previous[f'prepare:{n}']],dict(mem_gb=4,threads=2,gpu='none'))
        job=add(f'compute:{n}',['scripts/orchestrator/remote_job.py','--machine',worker,'--name',f'PHerc0211_LOO_cand{n}_{run.name}',
            '--stop-file',stop,'--push-list',run/'refresh/worker_push.txt',
            '--pull',f'{rel}/PHerc0211/fold_all','--pull',f'{rel}/refresh/worker',
            '--pull',f'{rel}/refresh/remote_result.json','--pull',f'{rel}/checkpoint_validation.json',
            '--','{python}','-u','scripts/ink/submission_loo_worker.py','compute',rel],
            [prep],dict(machine=worker,mem_gb=.25,slots=[worker+'_reink']),stop_file=stop)
        add(f'validate:{n}',[__file__,'validate',config,n],[job],dict(mem_gb=4,threads=2,gpu='none'))
    print(json.dumps(jobs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','compute','validate','submit']);p.add_argument('path',type=Path)
    p.add_argument('number',nargs='?',type=int);a=p.parse_args()
    if a.stage=='compute':compute(ROOT/a.path)
    elif a.stage=='submit':schedule(a.path)
    elif not os.environ.get('ORCH_JOB_ID'):raise RuntimeError('Use the orchestrator')
    else:globals()[a.stage](a.path,a.number)
