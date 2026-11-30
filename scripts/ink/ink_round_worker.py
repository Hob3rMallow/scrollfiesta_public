"""Frozen remote training for the annotator round, followed by offloadable strip maps.

Only chunks within labelled strips' source fragments (plus model context) travel.
Sparse volumes retain the original source grid, so labels, turns and OOF sampling
are identical. The private snapshot prevents another close-up from changing a fit.
The controller never reserves a local GPU; a CPU coordinator distributes maps across local and remote GPUs.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ink'), str(ROOT/'scripts/first_letters'),
               str(ROOT/'scripts/orchestrator')]

import ink_evidence as E
import ink_refresh as I
import toolchain_env as TE
from workspace_lock import locked, write_json_atomic as write


class SnapshotChanged(RuntimeError):
    """Live source bytes changed while a private snapshot was being copied."""


def offload():
    import offload as O
    return O


@contextmanager
def region_read_lock(ws, names, timeout=None):
    """Share the established writer protocol while copying geometry and validity."""
    import closeup_writers as W
    from workspace_lock import LockBusy,holder_alive
    began=time.monotonic()
    def remaining():
        return None if timeout is None else max(0,timeout-(time.monotonic()-began))
    with ExitStack() as stack:
        if W.enabled(ws):
            keys=W.keys(names)
            stack.enter_context(locked(ws/'closeups/writers.gate', timeout=remaining(), shared=True))
            for name in keys:
                key = hashlib.sha256(name.encode()).hexdigest()
                stack.enter_context(locked(ws/'closeups/region_writers'/f'{key}.lock', timeout=remaining()))
            receipt=I.read(ws/'closeups'/W.RECEIPT)
            for legacy in receipt.get('legacy_writers',[]):
                if not set(keys).intersection(legacy['keys']):
                    continue
                while holder_alive(legacy['holder']):
                    if remaining() is not None and remaining()<=0:
                        raise LockBusy(f'Legacy writer still owns {", ".join(keys)}')
                    time.sleep(.1)
        else:
            from lead_intake import WsLock
            try:
                stack.enter_context(WsLock(ws/'closeups/workspace.lock',wait_s=timeout if timeout is not None else float('inf'),poll_s=.1))
            except SystemExit as exc:
                if 'still locked' not in str(exc):
                    raise
                raise LockBusy(str(exc)) from exc
        yield


def chunk_keys(meta, rects, margin):
    """All depth chunks and exact source context; absent chunks keep Zarr's fill value."""
    shape, chunk = meta['shape'], meta['chunks']
    if len(shape) != 3 or meta.get('zarr_format') != 2:
        raise ValueError('remote round requires a three-dimensional Zarr v2 layer array')
    sep = meta.get('dimension_separator', '.')
    keys = set()
    for x0, y0, x1, y1 in rects:
        lo = (0, max(0, int(y0)-margin), max(0, int(x0)-margin))
        hi = (shape[0], min(shape[1], int(y1)+margin), min(shape[2], int(x1)+margin))
        for index in itertools.product(*(range(a//c, (b+c-1)//c) for a,b,c in zip(lo,hi,chunk))):
            keys.add(sep.join(map(str, index)))
    return sorted(keys)


def context_metadata(meta, rects, margin):
    """Array encoding and bounds that can affect these source rectangles.

    Appending a close-up beyond this context cannot change its sampled pixels.
    Growth inside the context, depth changes and every encoding change still differ.
    """
    height=max((int(r[3])+margin for r in rects),default=0)
    width=max((int(r[2])+margin for r in rects),default=0)
    shape=meta['shape']
    return dict(meta,shape=[shape[0],min(shape[1],height),min(shape[2],width)])


def snapshot_volume(source, dest, rects, margin, *, workers=8):
    """Copy only needed chunks, checking source changes and retaining the original coordinates."""
    source, dest = Path(source), Path(dest)
    meta_bytes = (source/'.zarray').read_bytes()
    meta = json.loads(meta_bytes)
    keys = chunk_keys(meta, rects, margin)
    dest.mkdir(parents=True, exist_ok=True)
    copied, size, hashes = 0, 0, {}
    def copy_chunk(key):
        src = source/key
        if not src.is_file():
            return None
        before = src.stat()
        dst = dest/key
        dst.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with src.open('rb') as inp, dst.open('wb') as out:
            for block in iter(lambda: inp.read(8 << 20), b''):
                out.write(block)
                digest.update(block)
        shutil.copystat(src, dst)
        after = src.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise SnapshotChanged(f'Source changed during remote snapshot: {src}')
        return key, digest.hexdigest(), after.st_size
    # Bound pending copies; Executor.map over the whole array would queue hundreds
    # of thousands of futures. Independent files retain the serial byte/stamp checks.
    def record_copy(result):
        nonlocal copied,size
        if result is None:
            return
        key,digest,nbytes=result
        hashes[key]=digest
        copied+=1
        size+=nbytes
        if copied % 2000 == 0:
            print(f'[orch] status remote snapshot: {copied}/{len(keys)} chunks, {size/1e9:.1f} GB', flush=True)
    # Finish metadata reads before parallel chunk I/O. A close-up can atomically
    # extend .zarray while the independent chunks are copied on Windows.
    for key in ('.zarray','.zattrs'):
        record_copy(copy_chunk(key))
    pending = iter(keys)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(itertools.islice(pending, workers*4)):
            for result in pool.map(copy_chunk, batch):
                record_copy(result)
    current=json.loads((source/'.zarray').read_bytes())
    if context_metadata(current,rects,margin) != context_metadata(meta,rects,margin):
        raise SnapshotChanged('Layer array shape changed during remote snapshot')
    return dict(source=str(source), files=copied, bytes=size, stamp=E.volume_stamp(dest),
                content_sha256=content_digest(hashes))


def content_digest(hashes):
    """Transport identity uses bytes, independent of Windows/Linux timestamp precision."""
    return hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def volume_content(path):
    path=Path(path)
    return content_digest({p.relative_to(path).as_posix():E.sha256(p) for p in path.rglob('*') if p.is_file()})


def prepare(ws, run, scroll, sheet, machine, *, label_source=None):
    import ink_round as R
    import readerv2_annotate as A
    import remote_job as RJ
    import sheet_colour_mask as SCM
    from workspace_lock import geometry_identity
    O = offload()
    m = RJ.machine(machine)
    base = R.check_base(A.base_spec(scroll))
    checkpoint = A.base_checkpoint(scroll)
    if E.sha256(checkpoint) != base['sha256']:
        raise ValueError('The base checkpoint differs from the configured main_p30m')
    folder = run/'offload/input'
    frozen = folder/'workspace'
    frozen.mkdir(parents=True, exist_ok=True)
    regs = R.served_regions(ws, scroll, A, sheet)
    if not regs:
        raise ValueError('No served strips match the requested scroll and import')
    names = [r['name'] for r in regs]
    sources, geometries = {}, {}
    with region_read_lock(ws, names):
        # Re-read under the writer gate: never pair new labels with an old fragment layout.
        regs = R.served_regions(ws, scroll, A, sheet)
        if [r['name'] for r in regs] != names:
            raise RuntimeError('The served import changed while preparing the round; retry')
        workspace = I.read(ws/'workspace.json')
        workspace['exploration_publications'] = []
        if label_source is None:
            labels = I.copy_labels(ws, frozen/'labels', names)
        else:
            shutil.copytree(label_source,frozen/'labels',dirs_exist_ok=True)
            labels = I.read(run/'round_snapshot.json')
        entries = []
        for r in regs:
            dest = frozen/'regions'/r['name']
            dest.mkdir(parents=True, exist_ok=True)
            info = {k:v for k,v in r.items() if k not in ('path','training_exclusions')}
            geometries[r['name']] = dict(region=E.sha256(r['path']/'region.json'),
                                          validity=E.sha256(r['path']/'valid.png'))
            for name in ('valid.png', 'valid.tif'):
                if (r['path']/name).is_file():
                    shutil.copy2(r['path']/name, dest/name)
            if info.get('validity'):
                original = TE.local_path(info['validity']['path'], base=r['path'])
                if original.name != 'valid.tif' or not (dest/'valid.tif').exists():
                    shutil.copy2(original, dest/'valid.tif')
                info['validity'] = dict(info['validity'], path='valid.tif')
            source = str(TE.local_path(r['zarr']))
            if source not in sources:
                sources[source] = dict(dest=folder/'volumes'/f'v{len(sources)}', rects=[])
            info['zarr'] = O.portable(m, sources[source]['dest'])
            # Unpainted strips cannot contribute a training or scoring window.
            painted=any(labels.get(r['name']+suffix, {}).get('bytes', 0) for suffix in ('_edits.jsonl','_ink.png','_notink.png','_letter.png'))
            if painted:
                sources[source]['rects'].extend(f['source'] for f in r['fragments'])
                ownership=SCM.freeze(r,dest/'sheet_ownership',[f['source'] for f in r['fragments']],
                                     2*A.PATCH,lambda p:O.portable(m,p))
                if ownership is not None:info['sheet_colour_snapshot']=ownership
            masks = list(r.get('training_exclusions', []))
            if info.get('physical_no_train'):
                masks.append(info.pop('physical_no_train'))
            exclusions = []
            for i, mask in enumerate(masks):
                if isinstance(mask, dict) and mask.get('geometry') != geometry_identity(r):
                    raise ValueError('A training exclusion has stale geometry')
                path = TE.local_path(mask['path'] if isinstance(mask, dict) else mask)
                target = dest/f'exclusion{i}.png'
                shutil.copy2(path, target)
                exclusions.append(O.portable(m, target))
            if exclusions:
                # Unioned by the ordinary replay path, with no external geometry dependencies.
                for p in exclusions:
                    workspace['exploration_publications'].append(dict(excludes={r['name']:p}))
            info['dir'] = 'regions/'+r['name']
            write(dest/'region.json', info)
            entries.append(info)
        workspace['regions'] = entries
        write(frozen/'workspace.json', workspace)
    volume_records = {}
    for source, row in sources.items():
        print(f'[orch] stage snapshot training layers: {source}', flush=True)
        record = snapshot_volume(source, row['dest'], row['rects'], 2*A.PATCH)
        volume_records[O.portable(m,row['dest'])] = record
    cfg = A.config()
    cfg['workspace'] = O.portable(m, frozen)
    cfg['model'] = dict(base, checkpoint=O.portable(m,checkpoint))
    cfg['model_by_scroll'] = {}
    cfg['gpu'] = dict(fraction=0)
    config = folder/'reader_config.json'
    write(config, cfg)
    result = run/'offload/result'/run.name
    files = {O.portable(m,p):E.sha256(p) for p in folder.rglob('*') if p.is_file() and 'volumes' not in p.relative_to(folder).parts}
    bundle = dict(schema='ink-round-worker-v1', run=run.name, scroll=scroll, sheet=sheet,
                  workspace=O.portable(m,frozen), result=O.portable(m,result), config=O.portable(m,config),
                  checkpoint=O.portable(m,checkpoint), base=base, files=files, volumes=volume_records,
                  labels=labels, regions=geometries, snapshot_utc=I.now(), machine=machine)
    write(run/'offload/bundle.json', bundle)
    return bundle


def verify_inputs(bundle):
    for path, expected in bundle['files'].items():
        if E.sha256(ROOT/path) != expected:
            raise ValueError(f'Frozen training input differs: {path}')
    if E.sha256(ROOT/bundle['checkpoint']) != bundle['base']['sha256']:
        raise ValueError('remote received a different base checkpoint')
    for path, row in bundle['volumes'].items():
        if volume_content(ROOT/path) != row['content_sha256']:
            raise ValueError(f'Training volume snapshot differs: {path}')


def compute(bundle_path):
    import ink_round as R
    import readerv2_annotate as A
    bundle = I.read(bundle_path)
    verify_inputs(bundle)
    A.CONFIG = ROOT/bundle['config']
    result = ROOT/bundle['result']
    R.round_(ROOT/bundle['workspace'], bundle['scroll'], bundle.get('sheet'), run_dir=result, train_only=True)
    verify_inputs(bundle)
    import platform
    write(result/'remote_result.json', dict(machine=platform.node(), bundle_sha256=E.sha256(bundle_path),
        files={p.relative_to(result).as_posix():E.sha256(p) for p in result.rglob('*')
               if p.is_file() and p.name != 'remote_result.json'}))


def install(run, bundle):
    """Validate a complete fit before exposing its checkpoint to the local map job."""
    import readerv2_annotate as A
    result = run/'offload/result'/run.name
    returned = I.read(result/'remote_result.json')
    if returned['bundle_sha256'] != E.sha256(run/'offload/bundle.json'):
        raise ValueError('The remote result belongs to another frozen input bundle')
    for path, expected in returned['files'].items():
        if E.sha256(result/path) != expected:
            raise ValueError(f'remote output checksum differs: {path}')
    trained = I.read(result/'trained_round.json')
    receipt = trained['receipt']
    if trained['scroll'] != bundle['scroll'] or trained.get('sheet') != bundle.get('sheet'):
        raise ValueError('Returned fine-tune has the wrong scope')
    if receipt['steps'] != A.STEPS or receipt['base_sha256'] != bundle['base']['sha256']:
        raise ValueError('Incomplete fit or wrong base checkpoint')
    if not all(math.isfinite(receipt[k]) for k in ('first_loss_mean25','final_loss_mean25')):
        raise ValueError('Nonfinite training loss')
    expected_recipe = trained['recipe']
    if (receipt['recipe'] != expected_recipe['recipe'] or receipt['anchor_weight'] != expected_recipe['anchor_weight']
            or any(receipt['robust'].get(k) != v for k,v in expected_recipe['robust'].items())):
        raise ValueError('Returned fit used a different training recipe')
    history = [json.loads(s) for s in (result/bundle['scroll']/'fold_all/train_log.jsonl').read_text().splitlines() if s.strip()]
    if (len(history) != A.STEPS or [row['step'] for row in history] != list(range(A.STEPS))
            or not all(math.isfinite(float(row[k])) for row in history for k in ('loss','grad_norm'))):
        raise ValueError('Incomplete or nonfinite training history')
    for path in result.iterdir():
        if path.name not in ('status.json','trained_round.json','remote_result.json'):
            offload().place(path, run/path.name)
    trained['compute_machine'] = bundle['machine']
    trained['compute_host'] = returned['machine']
    trained['training_snapshot'] = str(run/'offload/bundle.json')
    write(run/'trained_round.json', trained)
    return trained


def resume_local(ws, run_dir):
    """An unreachable worker retries from the same frozen labels and source chunks on a local card."""
    import ink_round as R
    path = run_dir/'offload/bundle.json'
    bundle = I.read(path)
    result = run_dir/'offload/result'/run_dir.name
    if not (result/'remote_result.json').exists():
        compute(path)
    trained = install(run_dir,bundle)
    trained['compute_machine'] = 'local fallback'
    write(run_dir/'trained_round.json',trained)
    return R.queue_maps(ws,run_dir,trained['scroll'],trained.get('sheet'))


def run(ws, scroll, sheet, machine, *, run_dir=None):
    import ink_round as R
    import readerv2_annotate as A
    import remote_job as RJ
    O = offload()
    job = os.environ.get('ORCH_JOB_ID')
    if not job:
        raise RuntimeError('Submit remote fine-tuning through the orchestrator')
    run_dir = Path(run_dir) if run_dir else R.resumable_run(ws, job, scroll) or I.allocate_run(ws)
    A.set_status(run_dir, 'remote input snapshot', only_scroll=scroll, scrolls=[scroll], done=False, round=R.ROUND, job=job)
    try:
        path = run_dir/'offload/bundle.json'
        continuing = (run_dir/'round_snapshot.json').exists()
        if continuing:
            recipe=I.read(run_dir/'recipe.json')
            if recipe.get('only_scroll') != scroll or recipe.get('only_sheet') != sheet:
                raise ValueError('Cannot move a round with different frozen annotation scope')
            if not path.exists():
                geometry = I.read(run_dir/'round_geometry.json')
                current = {r['name']:E.sha256(r['path']/'region.json') for r in R.served_regions(ws,scroll,A,sheet)}
                if current != geometry:
                    raise ValueError('Cannot move a round after its annotation geometry changed')
        bundle = I.read(path) if path.exists() else prepare(ws,run_dir,scroll,sheet,machine,
            label_source=run_dir/'labels_snapshot' if continuing else None)
        if bundle['scroll'] != scroll or bundle.get('sheet') != sheet:
            raise ValueError('Cannot resume a remote round with a different import')
        m = RJ.machine(machine)
        result = run_dir/'offload/result'/run_dir.name
        if continuing and not (result/'round_snapshot.json').exists():
            result.mkdir(parents=True,exist_ok=True)
            for src in run_dir.iterdir():
                if src.name in ('labels_snapshot','oof',scroll) or src.name.startswith('labels_') or src.name in (
                        'labels.json','recipe.json','round_snapshot.json','round_attempts.json'):
                    if src.is_dir():
                        shutil.copytree(src,result/src.name,dirs_exist_ok=True)
                    else:
                        shutil.copy2(src,result/src.name)
        if not (result/'remote_result.json').exists():
            A.set_status(run_dir, 'remote OOF and GMM training', done=False)
            rc = O.run(machine, ['{python}','-u','scripts/ink/ink_round_worker.py','compute',O.portable(m,path)],
                push=[path, A.base_checkpoint(scroll), result], exact=[run_dir/'offload/input'], collect=[result],
                env=dict(PYTHONUNBUFFERED='1',RV2A_CONFIG=bundle['config'],RV2A_GPU_FRACTION='0'),
                name=f'{scroll} {run_dir.name} fine-tune', min_gpu_free_gib=m.get('train_min_free_gb', 0),
                log=run_dir/'offload/remote.log')
            if rc:
                raise RuntimeError(f'remote training exited with {rc}')
        trained = install(run_dir,bundle)
        maps = R.queue_maps(ws,run_dir,scroll,sheet)
        A.set_status(run_dir, 'remote model returned; annotator maps queued', done=False, maps_job=maps['id'])
        R.say('status', f'{scroll} {run_dir.name}: trained on {machine}; annotator map job {maps["id"]}')
        return trained
    except O.Unreachable:
        A.set_status(run_dir, 'remote unavailable; orchestrator retry pending', done=False)
        raise
    except BaseException as exc:
        A.set_status(run_dir, 'failed', done=True, error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['compute'])
    p.add_argument('bundle',type=Path)
    args = p.parse_args()
    compute(args.bundle)
