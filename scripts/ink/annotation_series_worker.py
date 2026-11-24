"""Train a frozen annotation series on an SSH worker and verify the results on the controller.

The input bundle is immutable and every file is hashed. The source volume must
have the same file/size/mtime/metadata stamp on both hosts before and after compute.
Remote evidence is retained unchanged; rebased evidence is installed separately.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ink'), str(ROOT/'scripts/first_letters')]
import annotation_series as S
import ink_evidence as E
import ink_refresh as I
import toolchain_env as TE
from workspace_lock import write_json_atomic as write


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def same_volume(actual, expected):
    return all(actual[k] == expected[k] for k in ('files', 'stamp'))


def verify_files(files):
    I.verify_artifacts({str(ROOT/p): h for p,h in files.items()})


def transfer_files(run, files, manifest):
    prefix = relative(run) + '/'
    return sorted({key for key in files if key.startswith(prefix)} | {relative(manifest)})


def schedule(config, run, manifest, labels_job, jobs):
    cfg = manifest['config']; relrun = relative(run); refresh = run/'refresh'
    worker = TE.ssh_worker(cfg.get('machine'))
    def add(stage, argv, after, resources, **extra):
        if stage in jobs:
            return jobs[stage]
        jobs[stage] = I.api('jobs', dict(name=f'{cfg["scroll"]} {cfg["series"]}: {stage}', owner='ink-refresh',
            argv=[str(TE.venv_python()), '-u']+argv, cwd=str(ROOT),
            env=dict(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1'),
            resources=resources, mem_cap=bool(resources.get('machine')), priority=cfg.get('priority',15), after=after, on_reboot='requeue',
            tags=['ink-refresh',cfg['scroll'],cfg['series']],
            submit_key=f'annotation-series:{cfg["output"]}:{stage}:', **extra))['id']
        write(refresh/'jobs.json',jobs)
        return jobs[stage]
    prep = add('worker-prepare', ['scripts/ink/annotation_series_worker.py','prepare',relrun], [labels_job],
               dict(mem_gb=4,threads=2,gpu='none'))
    stop = str(refresh/'STOP_WORKER')
    compute = add('worker-compute', ['scripts/orchestrator/remote_job.py','--machine',worker,
        '--name',f'{cfg["scroll"]}_{cfg["series"]}_{run.name}', '--stop-file',stop,
        '--push-list',str(refresh/'worker_push.txt'),
        '--pull',f'{relrun}/{cfg["scroll"]}/fold_all', '--pull',f'{relrun}/refresh/worker',
        '--pull',f'{relrun}/refresh/remote_result.json',
        '--','{python}','-u','scripts/ink/annotation_series_worker.py','compute',relrun], [prep],
        dict(machine=worker,mem_gb=0.25,slots=[worker+'_reink']),stop_file=stop)
    publish = add('worker-publish', ['scripts/ink/annotation_series_worker.py','publish',relrun], [compute],
                  dict(mem_gb=32,threads=4,gpu='none'))
    if 'finish' not in jobs:
        jobs['finish'] = S.job(config,'finish',after=[publish])
        write(refresh/'jobs.json',jobs)


def prepare(run):
    import readerv2_annotate as A
    run,m,frozen = I.context(run)
    for name in m['regions']:
        I.assert_geometry(m,name)
    I.verify_artifacts(I.read(run/'refresh/prepared.json')['files'])
    paths = [p for p in frozen.rglob('*') if p.is_file()]
    paths += list(run.glob('labels_*.npz'))
    paths += [run/'labels.json',run/'recipe.json',run/'refresh/reader_config.json',run/'refresh/manifest.json']
    paths += [ROOT/p for p in m['source_files']]
    paths += [Path(__file__),ROOT/'scripts/ink/ink_evidence.py',ROOT/'scripts/ink/ink_fast_infer.py',
              ROOT/m['base']['checkpoint']]
    sources = {}
    for reg in A.ws_regions(frozen):
        p = TE.local_path(reg['zarr'])
        key = relative(p)
        if key not in sources:
            print(f'[orch] status stamping source volume: {key}',flush=True)
            sources[key] = E.volume_stamp(p)
    bundle = dict(run=relative(run),frozen_workspace=relative(frozen),scroll=m['config']['scroll'],
                  base=m['base'],snapshot_utc=m['snapshot_utc'],regions=list(m['regions']),
                  files={relative(p):I.sha(p) for p in paths},sources=sources,prepared_utc=I.now())
    write(run/'refresh/worker_inputs.json',bundle)
    push = transfer_files(run, bundle['files'], run/'refresh/worker_inputs.json')
    (run/'refresh/worker_push.txt').write_text('\n'.join(push)+'\n',encoding='utf-8')
    print(json.dumps(dict(input_files=len(push),sources=sources)),flush=True)


def check_sources(bundle):
    stamps = {}
    for rel,expected in bundle['sources'].items():
        got = E.volume_stamp(ROOT/rel)
        if not same_volume(got,expected):
            raise ValueError(f'{rel}: volume differs from the frozen source stamp; synchronize the mirror first')
        stamps[str((ROOT/rel).resolve())] = got
    return stamps


def compute(run):
    import readerv2_annotate as A
    bundle = I.read(run/'refresh/worker_inputs.json')
    verify_files(bundle['files'])
    source_stamps = check_sources(bundle)
    frozen = ROOT/bundle['frozen_workspace']; scroll=bundle['scroll']
    A.CONFIG = run/'refresh/reader_config.json'
    if A.gpu().type != 'cuda':
        raise RuntimeError('worker training and maps require CUDA')
    if I.sha(A.base_checkpoint(scroll)) != bundle['base']['sha256']:
        raise ValueError('worker base checkpoint differs from the frozen base')
    print('[orch] stage fine-tune: anchored GMM',flush=True)
    if not A.train(frozen,run,A.load_labels(frozen,run),'all',scroll):
        raise ValueError('No trainable ink/background pair')
    validate_receipt(I.read(run/scroll/'fold_all/receipt.json'),bundle)
    # Keep the pulled outputs separate from the original frozen workspace.
    maps_ws = run/'refresh/worker'
    if not maps_ws.exists():
        shutil.copytree(frozen,maps_ws)
    print(f'[orch] stage maps: {len(bundle["regions"])} regions',flush=True)
    A.run_maps(maps_ws,run,scroll,only=bundle['regions'],source_stamps=source_stamps)
    check_sources(bundle)
    paths = list((run/scroll/'fold_all').glob('*'))
    for name in bundle['regions']:
        path=maps_ws/'regions'/name/'ft_maps'/f'{name}_k+00_ftall-{run.name}_{A.MAP_TAG}.tif'
        doc = I.read(str(path)+'.evidence.json')
        paths += [path,path.parent/doc['masks'],Path(str(path)+'.evidence.json')]
    import platform
    write(run/'refresh/remote_result.json',dict(machine=platform.node(),finished_utc=I.now(),
        inputs_sha256=I.sha(run/'refresh/worker_inputs.json'),files={relative(p):I.sha(p) for p in paths if p.is_file()},
        model_sha256=I.sha(run/scroll/'fold_all/model.pth'),sources=source_stamps))
    print('[orch] status all remote maps complete; pulling results for publication',flush=True)


def validate_receipt(receipt,bundle):
    import readerv2_annotate as A
    if receipt['base_sha256'] != bundle['base']['sha256'] or receipt['steps'] != A.STEPS:
        raise ValueError('Incomplete training or wrong base checkpoint')
    recipe = I.read(ROOT/bundle['run']/'recipe.json')
    if receipt['recipe'] != recipe['recipe'] or receipt['anchor_weight'] != recipe['anchor_weight']:
        raise ValueError('Training used a different anchor recipe')
    if any(receipt['robust'].get(k) != v for k,v in recipe['robust'].items()):
        raise ValueError('Training used different robust options')
    if not all(math.isfinite(receipt[k]) for k in ('first_loss_mean25','final_loss_mean25')):
        raise ValueError('Nonfinite training loss')


def validate_checkpoint(run,bundle):
    """Confirm the saved weights, robust recipe, turn mask, and every training step."""
    import torch
    import readerv2_annotate as A
    fold=run/bundle['scroll']/'fold_all'
    model=torch.load(fold/'model.pth',map_location='cpu',weights_only=False)
    base=torch.load(ROOT/bundle['base']['checkpoint'],map_location='cpu',weights_only=False)
    tune=model['finetune']; recipe=I.read(run/'recipe.json')
    if model['step']!=A.STEPS or tune['steps']!=A.STEPS or tune['fold']!='all' or tune['scroll']!=bundle['scroll']:
        raise ValueError('Checkpoint does not contain the completed requested fine-tune')
    if any(tune.get('robust',{}).get(k)!=v for k,v in recipe['robust'].items()):
        raise ValueError('Saved checkpoint robust recipe differs')
    if model.get('turn_mask')!=A.turn_declaration(base):
        raise ValueError('Fine-tune lost the base model turn mask')
    if not all(torch.isfinite(t).all().item() for t in model['model'].values() if t.is_floating_point()):
        raise ValueError('Nonfinite model parameters')
    history=[json.loads(line) for line in (fold/'train_log.jsonl').read_text().splitlines() if line.strip()]
    if len(history)!=A.STEPS or not all(math.isfinite(float(row[k])) for row in history for k in ('loss','grad_norm')):
        raise ValueError('Incomplete or nonfinite training history')
    write(run/'checkpoint_validation.json',dict(run=run.name,scroll=bundle['scroll'],steps=A.STEPS,
        checkpoint_sha256=I.sha(fold/'model.pth'),base_sha256=bundle['base']['sha256'],
        all_floating_tensors_finite=True,all_losses_and_gradients_finite=True,turn_mask_matches_upgraded_base=True,
        optimizer=tune['optimizer'],lr=tune['lr'],robust=tune['robust']))


def rebase_evidence(doc,reg,model,volume):
    """Translate only host paths after checking that geometry and source stamps agree."""
    region=E.json_region(reg)
    if {k:v for k,v in doc['region'].items() if k != 'path'} != {k:v for k,v in region.items() if k != 'path'}:
        raise ValueError('Remote map geometry differs from the frozen geometry')
    if not same_volume(doc['volume'],volume):
        raise ValueError('Remote map used a different source volume')
    return dict(doc,region=region,model=str(model),volume=volume)


def publish(run):
    import readerv2_annotate as A
    run,m,frozen=I.context(run)
    bundle=I.read(run/'refresh/worker_inputs.json'); result=I.read(run/'refresh/remote_result.json')
    if result['inputs_sha256'] != I.sha(run/'refresh/worker_inputs.json'):
        raise ValueError('Remote result belongs to another input bundle')
    verify_files(bundle['files']); verify_files(result['files']); check_sources(bundle)
    receipt=I.read(run/m['config']['scroll']/'fold_all/receipt.json')
    validate_receipt(receipt,bundle)
    validate_checkpoint(run,bundle)
    model=I.model_path(run,m)
    if I.sha(model) != result['model_sha256']:
        raise ValueError('Pulled model changed')
    write(run/'refresh/trained.json',dict(model=str(model),sha256=result['model_sha256'],receipt=receipt,
        snapshot_utc=m['snapshot_utc'],series=m['config']['series'],machine=result['machine'],
        validation='Finite 400-step fit; no held-out score.'))
    A.CONFIG=run/'refresh/reader_config.json'
    for reg in A.ws_regions(frozen):
        name=reg['name']; I.assert_geometry(m,name)
        file=f'{name}_k+00_ftall-{run.name}_{A.MAP_TAG}.tif'
        src=run/'refresh/worker/regions'/name/'ft_maps'/file
        evidence=Path(str(src)+'.evidence.json'); doc=I.read(evidence)
        if doc['model_sha256'] != result['model_sha256']:
            raise ValueError('Map came from another model')
        translated=rebase_evidence(doc,reg,model,bundle['sources'][relative(TE.local_path(reg['zarr']))])
        translated['remote_evidence']=dict(path=str(evidence),sha256=I.sha(evidence),machine=result['machine'])
        dest=reg['path']/'ft_maps'/file; dest.parent.mkdir(parents=True,exist_ok=True)
        for p in (src,src.parent/doc['masks']):
            shutil.copy2(p,dest.parent/p.name)
        E.atomic_json(str(dest)+'.evidence.json',translated)
        # The regular publisher validates all hashes, masks, source volume, and live geometry.
        S.named_map(run,m,frozen,name)
    print('[orch] status all requested maps are in the annotator',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','compute','publish'])
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    if args.stage != 'compute' and not os.environ.get('ORCH_JOB_ID'):
        raise RuntimeError('Submit through the orchestrator')
    if args.stage == 'compute' and os.name == 'nt':
        raise RuntimeError('The compute stage runs on the admitted SSH worker')
    globals()[args.stage](args.run.resolve())


if __name__ == '__main__':
    main()
