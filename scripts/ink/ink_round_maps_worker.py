"""Generate whole-strip fine-tune maps on the worker and publish each verified strip locally.

Each strip has its own immutable source/geometry/bad-mask snapshot. Inference uses
the ordinary streaming mapper, including its original fragment patch grids. A
changed input is retried from a fresh snapshot; completed strips survive retries.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid
import shutil

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'scripts/ink'),str(ROOT/'scripts/first_letters'),
               str(ROOT/'scripts/orchestrator')]
import ink_round as R
import ink_round_worker as D
import readerv2_annotate as A
from workspace_lock import locked, write_json_atomic as write


class StaleInputs(D.SnapshotChanged):
    pass


def region(ws, scroll, sheet, name):
    matches = [r for r in R.served_regions(ws,scroll,A,sheet) if r['name'] == name]
    if len(matches) != 1:
        raise StaleInputs(f'{name}: no longer a served strip of this import')
    return matches[0]


def bad_digest(labels, reg):
    import ink_sparse_replay as SR
    bad = SR.replay_bad(A,labels,reg['name'],(reg['height'],reg['width']))
    return hashlib.sha256(bad.indices([1]).astype('<i8').tobytes()).hexdigest()


def validity_path(reg):
    ref = reg.get('validity')
    if not ref:
        return reg['path']/'valid.png'
    ref = dict(path=ref) if isinstance(ref,str) else ref
    candidate = reg['path']/ref['path']
    if candidate.is_file() and (not ref.get('source_png_sha256') or
                               D.E.sha256(reg['path']/'valid.png') == ref['source_png_sha256']):
        return candidate
    return reg['path']/'valid.png'


def geometry(reg):
    return dict(region=D.E.sha256(reg['path']/'region.json'),
                validity=D.E.sha256(validity_path(reg)))


def source_identity(source, rects, margin, *, version=1):
    """Local change detector for every required chunk, including chunks absent at snapshot time."""
    source = Path(source)
    meta = (source/'.zarray').read_bytes()
    metadata=json.loads(meta)
    rows = {}
    for key in (['.zarray','.zattrs'] if version==1 else ['.zattrs'])+D.chunk_keys(metadata,rects,margin):
        p = source/key
        st = p.stat() if p.is_file() else None
        # Zarr resize can rewrite identical attributes. v3 keeps attribute
        # content significant without treating that rewrite as new CT data.
        rows[key] = D.E.sha256(p) if version>=3 and key=='.zattrs' and st else ([st.st_size,st.st_mtime_ns] if st else None)
    identity=meta.decode() if version==1 else D.context_metadata(metadata,rects,margin)
    return D.content_digest(dict(metadata=identity,files=rows))


def prepare(ws, run, scroll, sheet, name, machine, *, lock_timeout=None):
    import remote_job as RJ
    import sheet_colour_mask as SCM
    m = RJ.machine(machine) if machine else None
    def portable(path):
        # Local paths may resolve through a drive alias outside ROOT's spelling.
        # Only remote bundles need repository-relative paths.
        return D.offload().portable(m,path) if m else str(Path(path).absolute())
    # TIFF evidence adds a long basename. Keep staging paths short on Windows;
    # scratch fixtures must still be owned and cleaned by their selftest folder.
    scratch = ROOT/'selftest'
    root = (scratch/run.resolve().relative_to(scratch).parts[0] if run.resolve().is_relative_to(scratch)
            else ROOT/'output/ink_map_jobs')
    folder = root/('map_'+uuid.uuid4().hex[:12])
    frozen = folder/'input/workspace'
    with D.region_read_lock(ws,[name],timeout=lock_timeout):
        reg = region(ws,scroll,sheet,name)
        identity = geometry(reg)
        labels = D.I.copy_labels(ws,frozen/'labels',[name])
        bad = bad_digest(frozen/'labels',reg)
        dest = frozen/'regions'/name
        dest.mkdir(parents=True)
        shutil.copy2(reg['path']/'valid.png',dest/'valid.png')
        mask = validity_path(reg)
        info = {k:v for k,v in reg.items() if k not in ('path','training_exclusions','validity','physical_no_train')}
        if mask.suffix.lower() != '.png':
            shutil.copy2(mask,dest/'valid.tif')
            info['validity'] = dict(path='valid.tif',source_png_sha256=D.E.sha256(dest/'valid.png'))
        source = D.TE.local_path(reg['zarr'])
        info['zarr'] = portable(folder/'input/volume') if machine else str(source)
        ownership=SCM.freeze(reg,dest/'sheet_ownership',[f['source'] for f in reg['fragments']],2*A.PATCH,portable)
        if ownership is not None:info['sheet_colour_snapshot']=ownership
        info['dir'] = 'regions/'+name
        write(dest/'region.json',info)
        write(frozen/'workspace.json',dict(regions=[info],exploration_publications=[]))
    rects = [f['source'] for f in reg['fragments']]
    margin = 2*A.PATCH
    before = source_identity(source,rects,margin,version=3)
    volume = D.snapshot_volume(source,folder/'input/volume',rects,margin) if machine else None
    if source_identity(source,rects,margin,version=3) != before:
        raise StaleInputs(f'{name}: source changed during map snapshot')
    cfg = A.config()
    cfg['workspace'] = portable(frozen)
    cfg['gpu'] = dict(fraction=0)
    write(folder/'input/config.json',cfg)
    checkpoint = run/scroll/'fold_all/model.pth'
    bundle = dict(schema='ink-round-map-worker-v1',run=run.name,scroll=scroll,sheet=sheet,name=name,
                  machine=machine or 'local',workspace=portable(frozen),
                  config=portable(folder/'input/config.json'),
                  checkpoint=portable(checkpoint),model_sha256=D.E.sha256(checkpoint),
                  result=portable(folder/'result'/run.name),geometry=identity,
                  bad_sha256=bad,labels=labels,source=str(source),source_identity=before,source_identity_version=3,
                  source_rects=rects,margin=margin,snapshot_utc=D.I.now(),
                  volume=portable(folder/'input/volume') if machine else str(source),
                  volume_sha256=volume['content_sha256'] if volume else None)
    if ownership is not None:
        bundle['sheet_ownership']=ownership['fingerprint']
        bundle['ownership_application']='configured-input-v2'
    bundle['files'] = {portable(p):D.E.sha256(p) for p in (folder/'input').rglob('*')
                       if p.is_file() and 'volume' not in p.relative_to(folder/'input').parts}
    path = folder/'bundle.json'
    write(path,bundle)
    write(run/'offload/maps'/name/'active.json',dict(bundle=str(path)))
    return path,bundle


def verify_inputs(bundle):
    for path,digest in bundle['files'].items():
        if D.E.sha256(ROOT/path) != digest:
            raise ValueError(f'Map input checksum differs: {path}')
    if D.E.sha256(ROOT/bundle['checkpoint']) != bundle['model_sha256']:
        raise ValueError('Map checkpoint checksum differs')
    if bundle.get('volume_sha256'):
        if D.volume_content(ROOT/bundle['volume']) != bundle['volume_sha256']:
            raise ValueError('Map source snapshot checksum differs')
    elif source_identity(bundle['source'],bundle['source_rects'],bundle['margin'],
                         version=bundle.get('source_identity_version',1)) != bundle['source_identity']:
        raise StaleInputs('Local map source changed during inference')


def compute(path):
    bundle = D.I.read(path)
    verify_inputs(bundle)
    result = ROOT/bundle['result']
    result.mkdir(parents=True,exist_ok=True)
    old_config,old_cache = A.CONFIG,os.environ.get('RV2A_MASK_CACHE')
    try:
        A.CONFIG = ROOT/bundle['config']
        os.environ['RV2A_MASK_CACHE'] = str(result/'mask_cache')
        rows = R.round_maps(ROOT/bundle['workspace'],result,bundle['scroll'],A,bundle['sheet'],
                            model_path=ROOT/bundle['checkpoint'],map_root=result/'maps')
    finally:
        A.CONFIG = old_config
        if old_cache is None:
            os.environ.pop('RV2A_MASK_CACHE',None)
        else:
            os.environ['RV2A_MASK_CACHE'] = old_cache
    if [row['region'] for row in rows] != [bundle['name']]:
        raise ValueError('Remote mapper returned the wrong strip')
    verify_inputs(bundle)
    import torch
    device = dict(name=torch.cuda.get_device_name(),allocated_peak_gb=torch.cuda.max_memory_allocated()/2**30,
                  reserved_peak_gb=torch.cuda.max_memory_reserved()/2**30) if torch.cuda.is_available() else {}
    write(result/'remote_result.json',dict(host=platform.node(),device=device,bundle_sha256=D.E.sha256(path),
        files={p.relative_to(result).as_posix():D.E.sha256(p) for p in result.rglob('*')
               if p.is_file() and p.name != 'remote_result.json'}))


def check_current(ws, run, bundle, folder):
    reg = region(ws,bundle['scroll'],bundle.get('sheet'),bundle['name'])
    import sheet_colour_mask as SCM
    ownership=SCM.fingerprint(reg)
    if ownership!=bundle.get('sheet_ownership'):
        raise StaleInputs('Surface ownership changed after the map snapshot')
    if ownership is not None and bundle.get('ownership_application')!='configured-input-v2':
        raise StaleInputs('Refreshing the snapshot for mandatory sheet ownership')
    if geometry(reg) != bundle['geometry']:
        raise StaleInputs(f'{reg["name"]}: close-up geometry or validity changed')
    D.I.copy_labels(ws,folder/'current_labels',[reg['name']])
    if bad_digest(folder/'current_labels',reg) != bundle['bad_sha256']:
        raise StaleInputs(f'{reg["name"]}: bad-pixel annotations changed')
    source = D.TE.local_path(reg['zarr'])
    if str(source) != bundle['source'] or source_identity(source,bundle['source_rects'],bundle['margin'],
            version=bundle.get('source_identity_version',1)) != bundle['source_identity']:
        raise StaleInputs(f'{reg["name"]}: source layers changed')
    if D.E.sha256(run/bundle['scroll']/'fold_all/model.pth') != bundle['model_sha256']:
        raise ValueError('The round checkpoint changed during inference')
    return reg


def verify_return(path, bundle):
    result = ROOT/bundle['result']
    returned = D.I.read(result/'remote_result.json')
    if returned['bundle_sha256'] != D.E.sha256(path):
        raise ValueError('Returned map belongs to another input bundle')
    for relative,digest in returned['files'].items():
        candidate = (result/relative).resolve()
        if not candidate.is_relative_to(result.resolve()) or D.E.sha256(candidate) != digest:
            raise ValueError(f'Returned map checksum differs: {relative}')
    return returned


def install(ws, run, path, bundle, *, lock_timeout=None):
    import tifffile
    result = ROOT/bundle['result']
    returned = verify_return(path,bundle)
    rows = D.I.read(result/'round_maps.json')
    if len(rows) != 1 or rows[0]['region'] != bundle['name']:
        raise ValueError('Returned map scope differs')
    filename = R.map_name(bundle['name'],run.name,A.MAP_TAG)
    src = result/'maps'/bundle['name']/filename
    evidence = D.I.read(str(src)+'.evidence.json')
    masks = src.parent/evidence['masks']
    if masks.parent != src.parent or evidence['model_sha256'] != bundle['model_sha256']:
        raise ValueError('Map evidence has the wrong checkpoint or masks')
    if D.E.sha256(src) != evidence['map_sha256'] or D.E.sha256(masks) != evidence['masks_sha256']:
        raise ValueError('Returned map evidence checksum differs')
    with D.region_read_lock(ws,[bundle['name']],timeout=lock_timeout):
        reg = check_current(ws,run,bundle,path.parent)
        import sheet_colour_mask as SCM
        if evidence.get('sheet_colour_mask')!=SCM.inference_identity(reg):
            raise ValueError('Returned map has different sheet ownership preprocessing')
        with tifffile.TiffFile(src) as tif:
            if tif.series[0].shape != (reg['height'],reg['width']) or tif.series[0].dtype.name != 'uint8':
                raise ValueError('Returned map dimensions or pixel type differ')
        dest = reg['path']/'ft_maps'/filename
        # Keep the original remote evidence in the private result. Rebase the published
        # evidence to the identical live inputs, so the annotator's investigator can read it.
        evidence.update(region=D.E.json_region(reg),model=str(run/bundle['scroll']/'fold_all/model.pth'),
                        volume=D.E.volume_stamp(D.TE.local_path(reg['zarr'])),
                        offload=dict(machine=bundle['machine'],host=returned['host'],bundle=str(path)))
        D.offload().place(masks,dest.parent/masks.name)
        D.offload().place(src,dest)
        D.E.atomic_json(str(dest)+'.evidence.json',evidence)
    row = dict(rows[0],map=str(dest),machine=bundle['machine'],host=returned['host'],
               device=returned.get('device',{}),geometry=bundle['geometry'],map_sha256=evidence['map_sha256'],bundle=str(path))
    write(path.parent/'published.json',row)
    return row


def record_map(run, row):
    """Parallel workers merge only their completed strip under a short record lock."""
    with locked(run/'map_records.lock',timeout=None):
        record=run/'round_maps.json'
        rows=D.I.read(record) if record.exists() else []
        rows=[r for r in rows if r['region']!=row['region']]+[row]
        write(record,rows)
    return rows


def compute_command(bundle, cpu_numa_node=None):
    """Keep CPU buffers and file reads off a unified-memory GPU's HBM node."""
    command = ['{python}', '-u', 'scripts/ink/ink_round_maps_worker.py', 'compute', bundle]
    if cpu_numa_node is not None:
        if type(cpu_numa_node) is not int or cpu_numa_node < 0:
            raise ValueError('cpu_numa_node must be a nonnegative integer')
        command = ['numactl', f'--cpunodebind={cpu_numa_node}', f'--membind={cpu_numa_node}', *command]
    return command


def run_maps(ws, run, scroll, sheet, machine, *, only=None, report_round=True, lock_timeout=None):
    if not os.environ.get('ORCH_JOB_ID'):
        raise RuntimeError('Submit remote map generation through the orchestrator')
    import remote_job as RJ
    import sheet_colour_mask as SCM
    m = RJ.machine(machine) if machine else None
    regs = sorted(R.served_regions(ws,scroll,A,sheet),key=lambda r:r['width']*r['height'])
    if only is not None:
        regs = [r for r in regs if r['name'] in only]
    record = run/'round_maps.json'
    rows = D.I.read(record) if record.exists() else []
    for i,reg in enumerate(regs,1):
        done = next((r for r in rows if r['region'] == reg['name']),None)
        if done and Path(done['map']).is_file() and done.get('sheet_colour_mask')==SCM.inference_identity(reg):
            R.say('progress',f'{i}/{len(regs)}')
            continue
        started = time.time()
        if report_round:
            A.set_status(run,f'{scroll}: {machine or "local"} maps {i} of {len(regs)}',done=False)
        R.say('stage',f'{scroll}: {machine or "local"} map {i}/{len(regs)}: {reg["name"]}')
        while True:
            try:
                active = run/'offload/maps'/reg['name']/'active.json'
                if active.exists():
                    path = Path(D.I.read(active)['bundle']);bundle = D.I.read(path)
                    try:
                        if bundle['machine'] != (machine or 'local'):
                            raise StaleInputs('Map worker placement changed')
                        if bundle.get('source_identity_version',1) < 2:
                            raise StaleInputs('Refreshing legacy snapshot for per-strip source change checks')
                        check_current(ws,run,bundle,path.parent)
                    except StaleInputs:
                        path,bundle = prepare(ws,run,scroll,sheet,reg['name'],machine,lock_timeout=lock_timeout)
                else:
                    path,bundle = prepare(ws,run,scroll,sheet,reg['name'],machine,lock_timeout=lock_timeout)
                result = ROOT/bundle['result']
                try:
                    verify_return(path,bundle)
                    complete = True
                except (FileNotFoundError,ValueError):
                    complete = False  # interrupted collection must be fetched again
                if not complete:
                    if machine:
                        rc = D.offload().run(machine,compute_command(D.offload().portable(m,path),m.get('cpu_numa_node')),
                            push=[path,run/scroll/'fold_all/model.pth'],
                            exact=[path.parent/'input'],collect=[result],min_gpu_free_gib=m.get('map_min_free_gb', 0),
                            env=dict(RV2A_CONFIG=bundle['config'],RV2A_GPU_FRACTION=os.environ.get('RV2A_MAP_GPU_FRACTION','0'),PYTHONUNBUFFERED='1'),
                            name=f'{scroll} {run.name} map {reg["name"]}',log=path.parent/'remote.log')
                        if rc:
                            raise RuntimeError(f'remote map generation exited {rc}')
                    else:
                        compute(path)
                row = install(ws,run,path,bundle,lock_timeout=lock_timeout)
                break
            except D.SnapshotChanged as exc:
                # A close-up or bad-pixel edit can land during compute. Keep its result
                # privately and retry from current inputs; never publish stale geometry.
                R.say('status',f'{exc}; preparing current inputs')
                if not any(r['name'] == reg['name'] for r in R.served_regions(ws,scroll,A,sheet)):
                    raise
        row['inference_seconds'] = row['seconds']
        row['seconds'] = round(time.time()-started,1)
        row['worker_job'] = os.environ.get('ORCH_JOB_ID')
        rows = record_map(run,row)
        R.say('progress',f'{i}/{len(regs)}')
    return rows


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['compute'])
    p.add_argument('bundle',type=Path)
    args = p.parse_args()
    compute(args.bundle)
