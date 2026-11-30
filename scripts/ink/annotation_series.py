"""Snapshot one scroll's annotations, fit a named series, and publish every strip.

The internal rNN keeps compatibility with the investigator and run history. The
annotator also receives the requested series label (for example PHerc1203 s1).
No leave-one-site training or held-out accuracy claim is made by this workflow.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ink'), str(ROOT/'scripts/first_letters')]
import toolchain_env as TE
import ink_refresh as I
from workspace_lock import locked, write_json_atomic as write, geometry_identity


def selected_entries(workspace, cfg):
    """Select served regions, optionally by exact sheet and explicit revision names."""
    entries = [e for e in workspace['regions']
               if I.served(e, cfg['scroll']) and (not cfg.get('sheet') or e.get('sheet') == cfg['sheet'])]
    if 'regions' in cfg:
        names = cfg['regions']
        if not names or len(names) != len(set(names)):
            raise ValueError('regions must be a nonempty list of unique names')
        by_name = {e['name']: e for e in entries}
        missing = set(names) - set(by_name)
        if missing:
            raise ValueError(f'Requested regions are not served in this scroll/sheet: {sorted(missing)}')
        entries = [by_name[n] for n in names]
    return copy.deepcopy(entries)


def pinned_recipe(reader, ws, cfg):
    recipe = reader.recipe(ws)
    return dict(recipe=recipe, anchor_weight=reader.RECIPES[recipe],
                robust=reader.workspace_robust(ws), only_scroll=cfg['scroll'],
                series=cfg['series'], sheet=cfg.get('sheet'), regions=cfg.get('regions'), pinned_utc=I.now(),
                protocol='All eligible saved labels of the selected served regions; no per-site folds.')


def verify_snapshot_copy(ws, frozen, workspace_sha, regions, labels):
    """Certify a read-only snapshot even while an unrelated scroll writer holds the workspace lock."""
    if I.sha(ws/'workspace.json') != workspace_sha:
        raise RuntimeError('Workspace changed while copying the snapshot; retry the freeze')
    for name,rec in regions.items():
        src=Path(rec['path'])
        if I.sha(src/'region.json')!=rec['region_sha256'] or I.sha(src/'valid.png')!=rec['valid_sha256']:
            raise RuntimeError(f'{name}: geometry changed while copying the snapshot')
        if I.sha(frozen/'regions'/name/'valid.png')!=rec['valid_sha256']:
            raise RuntimeError(f'{name}: copied validity mask differs from the source')
    live={p.name:I.sha(p) for p in I.label_files(ws,list(regions))}
    if live!={n:r['sha256'] for n,r in labels.items()}:
        raise RuntimeError('Annotations changed while copying the snapshot; retry the freeze')


def job(config, stage, *, item='', after=(), mem=2, threads=1, gpu='none'):
    cfg = I.read(config)
    return I.api('jobs', dict(
        name=f'{cfg["scroll"]} {cfg["series"]}: {stage} {item}'.rstrip(), owner='ink-refresh',
        argv=[str(TE.venv_python()), '-u', str(Path(__file__).resolve()),
              'worker', str(config), stage] + ([item] if item else []), cwd=str(ROOT),
        env=dict(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                 NUMEXPR_NUM_THREADS='1', RV2A_LABEL_WORKERS='2', RV2A_GPU_FRACTION='0'),
        resources=dict(mem_gb=mem, threads=threads, gpu=gpu, gpu_lock=gpu != 'none'),
        mem_cap=False, priority=cfg.get('priority', 15), after=list(after), on_reboot='requeue',
        tags=['ink-refresh', cfg['scroll'], cfg['series']],
        submit_key=f'annotation-series:{cfg["output"]}:{stage}:{item}'))['id']


def freeze(config):
    import readerv2_annotate as A
    cfg = I.read(config)
    if not re.fullmatch(r's[1-9][0-9]*', cfg['series']):
        raise ValueError('Series must be s1, s2, ...')
    ws = ROOT/cfg['workspace']; out = ROOT/cfg['output']; out.mkdir(parents=True, exist_ok=True)
    with locked(out/'freeze.lock'):
        if (out/'run.json').exists():
            saved = I.read(out/'run.json')
            if saved['config_sha256'] != I.sha(config):
                raise ValueError('This series was already frozen with a different config')
            run = Path(saved['run'])
        else:
            # A verified copy only reads the served workspace. This avoids holding up
            # annotation training behind long CT copies for unrelated scrolls. Source
            # metadata, geometry, copied masks and labels must agree at the end; later
            # preparation and publication still check the pinned live geometry.
            transaction = nullcontext() if cfg.get('snapshot_mode') == 'verified_copy' else I.workspace_transaction(ws/'closeups/workspace.lock')
            with transaction:
                workspace_sha=I.sha(ws/'workspace.json')
                workspace = I.read(ws/'workspace.json')
                entries = selected_entries(workspace, cfg)
                if not entries: raise ValueError('No served strips for this scroll')
                run = I.allocate_run(ws); refresh = run/'refresh'; frozen = refresh/'ws'
                frozen.mkdir(parents=True)
                labels = I.copy_labels(ws, run/'labels_snapshot', [e['name'] for e in entries])
                shutil.copytree(run/'labels_snapshot', frozen/'labels')
                regions = {}
                for e in entries:
                    src = ws/e['dir']; dest = frozen/'regions'/e['name']; dest.mkdir(parents=True)
                    region_sha=I.sha(src/'region.json')
                    info = I.read(src/'region.json'); original = dict(e, **info, path=src)
                    regions[e['name']] = dict(path=str(src), region_sha256=region_sha,
                                             valid_sha256=I.sha(src/'valid.png'))
                    shutil.copy2(src/'valid.png', dest/'valid.png')
                    masks = [(p['excludes'], e['name']) for p in workspace.get('exploration_publications', [])
                             if e['name'] in p.get('excludes', {})]
                    if info.get('physical_no_train'): masks.append((info, 'physical_no_train'))
                    for i, (container, key) in enumerate(masks):
                        mask = container[key]
                        if not isinstance(mask, dict) or mask.get('geometry') != geometry_identity(original):
                            raise ValueError(f'{e["name"]}: stale publication exclusion geometry')
                        dst = dest/f'exclusion_{i}.png'; shutil.copy2(mask['path'], dst); container[key] = str(dst)
                    write(dest/'region.json', info); e['dir'] = f'regions/{e["name"]}'
                workspace['regions'] = entries; write(frozen/'workspace.json', workspace)
                base = A.config()
                base_model = A.base_spec(cfg['scroll'], base)
                if I.sha(ROOT/base_model['checkpoint']) != base_model['sha256']:
                    raise ValueError('Base checkpoint identity changed')
                write(refresh/'reader_config.json', base)
                write(run/'recipe.json', pinned_recipe(A, ws, cfg))
                verify_snapshot_copy(ws,frozen,workspace_sha,regions,labels)
                write(refresh/'manifest.json', dict(schema='annotation-series-v1', run=str(run),
                    workspace=str(ws), frozen_workspace=str(frozen), config=cfg, snapshot_utc=I.now(),
                    labels=labels, regions=regions, base=base_model, candidates=[],
                    source_files={str(p.relative_to(ROOT)): I.sha(p) for p in
                        [Path(__file__), ROOT/'scripts/ink/ink_refresh.py', ROOT/'scripts/ink/readerv2_annotate.py',
                         ROOT/'scripts/first_letters/fl10_ink_finetune.py']}))
                A.set_status(run, 'series queued', series=cfg['series'], only_scroll=cfg['scroll'],
                             scrolls=[cfg['scroll']], folds=0, done=False)
                write(out/'run.json', dict(run=str(run), series=cfg['series'], config_sha256=I.sha(config)))
        run, m, frozen = I.context(run)
        jobs_path = run/'refresh/jobs.json'; jobs = I.read(jobs_path) if jobs_path.exists() else {}
        def add(stage, **kwargs):
            key = stage + (':'+kwargs['item'] if kwargs.get('item') else '')
            if key not in jobs:
                jobs[key] = job(config, stage, **kwargs); write(jobs_path, jobs)
            return jobs[key]
        labels = add('labels', mem=64, threads=8)
        if cfg.get('machine') not in (None, '', 'local'):
            import annotation_series_worker as D
            D.schedule(config, run, m, labels, jobs)
        else:
            train = add('train', mem=64, threads=8, gpu='any', after=[labels])
            maps = [add('map', item=name, mem=16, threads=4, gpu='any', after=[train]) for name in m['regions']]
            add('finish', after=maps)
        print(json.dumps(dict(run=str(run), snapshot_utc=m['snapshot_utc'], jobs=jobs)), flush=True)


def prepare(run, m, frozen):
    import readerv2_annotate as A
    done = run/'refresh/prepared.json'
    if done.exists(): return I.verify_artifacts(I.read(done)['files'])
    for name in m['regions']: I.assert_geometry(m, name)
    I.verify_artifacts({str(run/'labels_snapshot'/n): v['sha256'] for n,v in m['labels'].items()})
    A.set_status(run, 'replaying annotations', done=False)
    summary = A.build_labels(frozen, run, only=m['config']['scroll'])
    if summary['ink_px'] <= 0 or summary['background_px'] <= 0:
        raise ValueError('Both ink and background annotations are required')
    files = list(run.glob('labels_*.npz')) + [run/'labels.json', run/'recipe.json']
    write(done, dict(prepared_utc=I.now(), files={str(p): I.sha(p) for p in files},
                     ink_px=summary['ink_px'], background_px=summary['background_px'], strokes=summary['strokes']))


def train(run, m, frozen):
    import readerv2_annotate as A
    if A.gpu().type != 'cuda': raise RuntimeError('Training requires the admitted GPU')
    for name in m['regions']: I.assert_geometry(m, name)
    I.verify_artifacts(I.read(run/'refresh/prepared.json')['files'])
    if I.sha(A.base_checkpoint(m['config']['scroll'])) != m['base']['sha256']: raise ValueError('Base model changed')
    A.set_status(run, 'training annotation series', done=False)
    if not A.train(frozen, run, A.load_labels(frozen, run), 'all', m['config']['scroll']):
        raise ValueError('No trainable ink/background pair')
    model = I.model_path(run, m); receipt = I.read(model.parent/'receipt.json')
    if receipt['steps'] != A.STEPS or not all(math.isfinite(receipt[k]) for k in ('first_loss_mean25','final_loss_mean25')):
        raise ValueError('Incomplete or non-finite training')
    write(run/'refresh/trained.json', dict(model=str(model), sha256=I.sha(model), receipt=receipt,
        snapshot_utc=m['snapshot_utc'], series=m['config']['series'], validation='Finite 400-step fit; no held-out score.'))


def mapping_context(run, m, frozen, name):
    """Use an explicitly frozen inference revision without changing training provenance."""
    receipt = run/'refresh/map_geometry'/name/'manifest.json'
    if not receipt.exists():
        return m, frozen
    revision = I.read(receipt)
    if (revision['region'] != name or revision['training_manifest_sha256'] != I.sha(run/'refresh/manifest.json')
            or revision['model_sha256'] != I.require_trained(run, m)['sha256']):
        raise ValueError('Map geometry revision belongs to another training snapshot or model')
    I.verify_artifacts(revision['files'])
    mapped = copy.deepcopy(m)
    mapped['regions'][name] = revision['region_record']
    mapped['frozen_workspace'] = revision['frozen_workspace']
    return mapped, Path(revision['frozen_workspace'])


def mapping_workspace(run, m, name):
    # Keep the evidence .inputs.<uuid>.npz and atomic JSON names below Windows MAX_PATH.
    return run/'refresh'/f'map_{list(m["regions"]).index(name):03d}'


def snapshot_map_geometry(run, m, frozen, name):
    """Explicit recovery for an unlabelled strip changed by close-up acceptance after training."""
    if name not in m['regions']:
        raise ValueError('Region is outside this annotation series')
    summary = I.read(run/'labels.json')['regions'][name]
    if any(summary.get(k, 0) for k in ('strokes', 'ink_px', 'background_px')) or any(
            filename.startswith(name+'_') for filename in m['labels']):
        raise ValueError('Changed strip has frozen annotations; a new training round is required')
    if (run/'refresh/published'/f'{name}.json').exists():
        raise ValueError('Strip is already published; preserve that map and use a new round')
    trained = I.require_trained(run, m)
    out = run/'refresh/map_geometry'/name
    if (out/'manifest.json').exists():
        mapped, _ = mapping_context(run, m, frozen, name)
        I.assert_geometry(mapped, name)
        return
    ws = Path(m['workspace'])
    with I.workspace_transaction(ws/'closeups/workspace.lock'):
        entry, = [e for e in selected_entries(I.read(ws/'workspace.json'), m['config']) if e['name'] == name]
        live = ws/entry['dir']
        target_ws = mapping_workspace(run, m, name); target = target_ws/'regions'/name
        target.mkdir(parents=True, exist_ok=True)
        (target_ws/'labels').mkdir(exist_ok=True)  # this strip had no frozen annotation files
        for filename in ('region.json', 'valid.png'):
            shutil.copy2(live/filename, target/filename)
        workspace = I.read(frozen/'workspace.json')
        for e in workspace['regions']:
            if e['name'] == name:
                e.clear(); e.update(entry); e['dir'] = str(target)
            else:
                e['dir'] = str(frozen/e['dir'])
        write(target_ws/'workspace.json', workspace)
        files = [target/'region.json', target/'valid.png', target_ws/'workspace.json']
        write(out/'manifest.json', dict(schema='annotation-series-map-geometry-v1', region=name,
            snapshot_utc=I.now(), training_manifest_sha256=I.sha(run/'refresh/manifest.json'),
            model_sha256=trained['sha256'], frozen_workspace=str(target_ws),
            original_region=m['regions'][name],
            region_record=dict(path=str(live), region_sha256=I.sha(target/'region.json'),
                               valid_sha256=I.sha(target/'valid.png')),
            files={str(p): I.sha(p) for p in files},
            reason='Accepted geometry changed after training; inference only on a strip with no frozen annotations.'))
        mapped, _ = mapping_context(run, m, frozen, name)
        I.assert_geometry(mapped, name)
    print(json.dumps(dict(region=name, map_geometry=str(out/'manifest.json'))), flush=True)


def named_map(run, m, frozen, name):
    import readerv2_annotate as A
    m, frozen = mapping_context(run, m, frozen, name)
    I.publish_strip(run, m, frozen, name)
    record_path = run/'refresh/published'/f'{name}.json'; record = I.read(record_path)
    source = Path(m['regions'][name]['path'])/'ft_maps'/f'{name}_k+00_ftall-{run.name}_{A.MAP_TAG}.tif'
    mid = 'FT'+m['config']['scroll'].removeprefix('PHerc')+m['config']['series']
    dest = source.parent.parent/'maps'/f'{name}_{mid}.tif'; dest.parent.mkdir(exist_ok=True)
    with I.workspace_transaction(Path(m['workspace'])/'closeups/workspace.lock'):
        I.assert_geometry(m, name)
        if dest.exists():
            if I.sha(dest) != I.sha(source): raise ValueError('Series name already refers to a different map')
        else: os.link(source, dest)
        catalogue = dest.parent/'catalog.json'
        items = I.read(catalogue) if catalogue.exists() else []
        items = [c for c in items if c['id'] != mid]
        items.append(dict(id=mid, file=dest.name, group=f'{m["config"]["scroll"]} annotation models',
            label=f'{m["config"]["scroll"]} {m["config"]["series"]} - latest annotations', scale='ink9um',
            source=str(I.model_path(run,m)), checkpoint_sha256=record['model_sha256'], run=run.name,
            snapshot_utc=m['snapshot_utc']))
        write(catalogue, items)
        record['files'][str(dest)] = I.sha(dest)
        record.update(series=m['config']['series'], catalogue=str(catalogue), catalogue_id=mid)
        geometry = run/'refresh/map_geometry'/name/'manifest.json'
        if geometry.exists():
            record['map_geometry'] = str(geometry)
            record['files'][str(geometry)] = I.sha(geometry)
        write(record_path, record)


def finish(run, m, frozen):
    import readerv2_annotate as A
    for name in m['regions']:
        mapped, _ = mapping_context(run, m, frozen, name)
        I.assert_geometry(mapped, name)
        record = I.read(run/'refresh/published'/f'{name}.json'); I.verify_artifacts(record['files'])
        entry, = [c for c in I.read(record['catalogue']) if c['id'] == record['catalogue_id']]
        if entry['checkpoint_sha256'] != I.require_trained(run,m)['sha256']:
            raise ValueError('Published catalogue points to another model')
    complete = dict(finished_utc=I.now(), series=m['config']['series'], run=str(run),
        strips=list(m['regions']), snapshot_utc=m['snapshot_utc'], model_sha256=I.require_trained(run,m)['sha256'],
        map_geometry={name: str(run/'refresh/map_geometry'/name/'manifest.json') for name in m['regions']
                      if (run/'refresh/map_geometry'/name/'manifest.json').exists()})
    write(run/'refresh/complete.json', complete); write(ROOT/m['config']['output']/'complete.json', complete)
    A.set_status(run, 'done', done=True, current_region=None, finished_utc=I.now(),
                 strips_complete=len(m['regions']), strips_total=len(m['regions']))
    print(json.dumps(complete), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['submit','worker']); parser.add_argument('config',type=Path)
    parser.add_argument('stage', nargs='?', default='freeze'); parser.add_argument('item',nargs='?',default='')
    args=parser.parse_args(); config=args.config.resolve(); cfg=I.read(config)
    if args.command == 'submit':
        print(job(config, 'freeze', after=cfg.get('after',[]), mem=4)); return
    if not os.environ.get('ORCH_JOB_ID'): raise RuntimeError('Run substantial stages through the orchestrator')
    if args.stage == 'freeze': freeze(config); return
    run, m, frozen = I.context(I.read(ROOT/cfg['output']/'run.json')['run'])
    import readerv2_annotate as A
    A.CONFIG=run/'refresh/reader_config.json'
    with locked(run/'refresh'/f'{args.stage}_{args.item}.worker.lock'):
        if args.stage == 'labels': prepare(run,m,frozen)
        elif args.stage == 'train': train(run,m,frozen)
        elif args.stage == 'snapshot-map': snapshot_map_geometry(run,m,frozen,args.item)
        elif args.stage == 'map': named_map(run,m,frozen,args.item)
        elif args.stage == 'finish': finish(run,m,frozen)
        else: raise ValueError(args.stage)


if __name__ == '__main__': main()
