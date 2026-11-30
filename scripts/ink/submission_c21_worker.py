"""Transport a frozen submission fit to worker; certify and publish on its origin.

The pinned fitter is shared with local execution. Only storage paths change.
Sparse CT snapshots keep original coordinates and guard every read against their
declared coverage. Native ownership cuts are frozen before transport. Results
remain separate until hashes, holdouts, recipes and map provenance pass locally.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ink'),
               str(ROOT/'scripts/first_letters'), str(ROOT/'scripts/orchestrator')]
import toolchain_env as TE


def relative(path):
    # Do not resolve Windows junctions onto H:; the remote mirror uses repo paths.
    return Path(os.path.abspath(path)).relative_to(ROOT).as_posix()


def modules():
    import submission_c21_loo as C
    import ink_refresh as I
    import readerv2_annotate as A
    import ink_round_worker as D
    import sheet_colour_mask as SCM
    from workspace_lock import write_json_atomic as write
    return C, I, A, D, SCM, write


def source_rectangles(reg, lab, A):
    """Cover every possible training window and every site's scoring rectangle."""
    import numpy as np
    import ink_label_data as LD
    import label_contradictions as LC
    idx = LD.indices(lab)
    yy, xx = np.divmod(idx, LD.shape(lab)[1])
    fid, sx, sy = A.pixel_sources(reg['fragments'], yy, xx)
    rects = []
    for f in np.unique(fid[fid >= 0]):
        take = fid == f
        rects.append([int(sx[take].min()), int(sy[take].min()),
                      int(sx[take].max())+1, int(sy[take].max())+1])
    sites = np.unique(LD.values(lab, 'site', idx)).tolist()
    for y0, y1, x0, x1 in LC.boxes(lab, sites).values():
        for f in reg['fragments']:
            cx, cy, cX, cY = f['crop']; sx, sy = f['source'][:2]
            x, y, X, Y = max(x0,cx), max(y0,cy), min(x1,cX), min(y1,cY)
            if x < X and y < Y:
                rects.append([sx+x-cx, sy+y-cy, sx+X-cx, sy+Y-cy])
    return rects


def copy_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def linked_volume(source, dest, keys):
    """Reuse immutable native chunks on their existing volume; hash every byte.

    Metadata is copied, never linked. Source stat changes abort preparation;
    transport verifies the content digest independently on worker before fitting.
    The original source stamp is checked again before publication.
    """
    from concurrent.futures import ThreadPoolExecutor
    import itertools
    C,I,A,D,SCM,write=modules()
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if source.stat().st_dev!=dest.stat().st_dev:
        raise ValueError('Linked snapshot must stay on the native CT drive')
    hashes={};size=0
    for name in ('.zarray','.zattrs'):
        if (source/name).is_file():
            copy_file(source/name,dest/name);hashes[name]=I.sha(dest/name);size+=(dest/name).stat().st_size
    def one(key):
        src=source/key
        if not src.is_file():return None
        before=src.stat();dst=dest/key;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():os.link(src,dst)
        if not os.path.samefile(src,dst):raise ValueError('Unexpected existing CT snapshot chunk')
        digest=I.sha(dst);after=src.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('Native CT changed during linked snapshot')
        return key,digest,after.st_size
    pending=iter(keys)
    with ThreadPoolExecutor(max_workers=8) as pool:
        while batch:=list(itertools.islice(pending,256)):
            for result in pool.map(one,batch):
                if result is not None:
                    key,digest,nbytes=result;hashes[key]=digest;size+=nbytes
            if len(hashes)//5000!=(len(hashes)-len(batch))//5000:
                print(f'[orch] status worker native snapshot: {len(hashes):,} files, {size/1e9:.1f} GB verified',flush=True)
    if I.sha(source/'.zarray')!=hashes['.zarray']:raise ValueError('Source metadata changed')
    return dict(source=str(source),files=len(hashes),bytes=size,stamp=D.E.volume_stamp(dest),
                content_sha256=D.content_digest(hashes),storage='same-volume hardlinks; copied metadata; content verified on worker')


def prepare(config):
    """One shared bounded CT/ownership snapshot for all thirteen remaining fits."""
    import numpy as np
    C, I, A, D, SCM, write = modules()
    cfg, campaign = C.context(config)
    root = campaign/'worker'; folder = root/'input'; ws = folder/'workspace'
    complete = root/'shared.json'
    if complete.exists():
        return I.read(complete)
    first, manifest, original_ws = C.context(config, 1)
    A.CONFIG = first/'refresh/reader_config.json'
    C.check_sources(manifest)
    source, = manifest['sources']
    regions = A.ws_regions(original_ws)
    snapshot = I.read(campaign/'snapshot.json')
    plan = {}; rects = []
    for reg in regions:
        label = first/'labels_replayed'/f'labels_{reg["name"]}.npz'
        if not label.is_file():
            continue
        with np.load(label) as archive:
            lab = dict(archive)
        row = source_rectangles(reg, lab, A)
        plan[reg['name']] = row; rects.extend(row)
        print(f'[orch] status worker coverage: {reg["name"]}, {len(row)} rectangles', flush=True)
    for q in snapshot['candidates']:
        if q['n'] == 1:
            continue
        reg = I.read(q['surface_region'])
        row = [f['source'] for f in reg['fragments']]
        plan[f'candidate{q["n"]}'] = row; rects.extend(row)
    # Covers the original 128px model/window context and the bounded cache's
    # aligned source reads. Extra coverage never introduces training labels.
    margin = 1024
    meta = I.read(Path(source)/'.zarray')
    keys = D.chunk_keys(meta, rects, margin)
    write(root/'coverage.json', dict(rectangles=plan, margin=margin, keys=keys,
          source=source, metadata=meta, maximum_bytes=len(keys)*int(np.prod(meta['chunks']))))
    print(f'[orch] stage freeze worker CT: {len(keys):,} chunks; upper bound {len(keys)*int(np.prod(meta["chunks"]))/1e9:.1f} GB', flush=True)
    volume = ROOT/'output/offload_jobs'/f'{campaign.name}_shared_ct'/'volume'
    volume_record = linked_volume(source, volume, keys)
    coverage = folder/'coverage.json'
    write(coverage, dict(keys=keys, margin=margin, metadata=meta))
    workspace = I.read(original_ws/'workspace.json')
    entries = []
    for reg in regions:
        name = reg['name']; dest = ws/'regions'/name
        info = I.read(reg['path']/'region.json')
        for path in reg['path'].glob('*.png'):
            copy_file(path, dest/path.name)
        info['zarr'] = relative(volume)
        # The frozen workspace already has replayed labels and exclusions.
        # Training consumes the certified arrays, not mutable annotation files.
        if name in plan:
            print(f'[orch] stage freeze worker ownership: {name}', flush=True)
            info['sheet_colour_snapshot'] = SCM.freeze(reg, dest/'sheet_ownership', plan[name], margin, relative)
        write(dest/'region.json', info)
        entries.append(dict(name=name, dir='regions/'+name, scroll=reg['scroll']))
    workspace['regions'] = entries
    # Preserve these records for provenance; training_windows only consumes
    # no_train_areas. No annotation replay occurs on worker.
    write(ws/'workspace.json', workspace)
    for q in snapshot['candidates']:
        n = q['n']
        if n == 1:
            continue
        reg = I.read(q['surface_region']); original = Path(q['surface_region']).parent
        dest = folder/f'candidate{n}'
        reg['path'] = original
        declaration = SCM.freeze(reg, dest/'sheet_ownership', plan[f'candidate{n}'], margin, relative)
        reg.pop('path', None)
        reg['zarr'] = relative(volume); reg['sheet_colour_snapshot'] = declaration
        write(dest/'region.json', reg)
        for field in ('display_bad', 'display_valid', 'selection_mask'):
            if q.get(field):
                p = Path(q[field]); copy_file(p, dest/p.name)
    reader = I.read(first/'refresh/reader_config.json')
    reader.update(workspace=relative(ws), gpu=dict(fraction=0))
    write(folder/'reader_config.json', reader)
    C.check_sources(manifest)
    files = {relative(p):I.sha(p) for p in folder.rglob('*')
             if p.is_file() and not p.is_relative_to(volume)}
    shared = dict(schema='c21-worker-transport-v1', created_utc=I.now(),
        snapshot_utc=snapshot['snapshot_utc'], workspace=relative(ws),
        volume=relative(volume), volume_record=volume_record, files=files,
        coverage=relative(coverage), original_sources=manifest['sources'],
        original_runtime=manifest['runtime'], base=manifest['base'],
        source_audit_sha256=I.sha(campaign/'masking_source_audit.json'))
    write(complete, shared)
    print('[orch] status worker shared snapshot complete', flush=True)
    return shared


def verify_shared(campaign, *, volume=True):
    C, I, A, D, SCM, write = modules()
    shared = I.read(campaign/'worker/shared.json')
    I.verify_artifacts({str(ROOT/p):h for p,h in shared['files'].items()})
    if I.sha(ROOT/shared['base']['checkpoint']) != shared['base']['sha256']:
        raise ValueError('Wrong original p30m checkpoint')
    if volume and D.volume_content(ROOT/shared['volume']) != shared['volume_record']['content_sha256']:
        raise ValueError('worker CT snapshot content differs')
    return shared


def prepare_candidate(config, number, shared):
    C, I, A, D, SCM, write = modules()
    import sheet_holdout as H
    run, m, ws = C.context(config, number); cfg, campaign = C.context(config)
    A.CONFIG = run/'refresh/reader_config.json'
    I.verify_artifacts(I.read(run/'refresh/prepared.json')['files'])
    C.check_sources(m)
    if not H.certify(run, expected=m['candidates'], save=False)['ok']:
        raise ValueError('Original candidate holdout failed')
    root = campaign/'worker'; result = root/'result'/run.name
    bundle_path = root/f'candidate{number}.json'
    if bundle_path.exists():
        return I.read(bundle_path)
    result.mkdir(parents=True, exist_ok=True)
    original_hashes = {}
    paths = list(run.glob('labels_*.npz')) + [run/'labels.json', run/'recipe.json', run/'holdout_certificate.json']
    paths += list((run/'holdout').glob('excluded_*.npz')) + [run/'holdout/plan.json']
    # Keep completed fold weights, scores and certificates byte-for-byte.
    paths += [p for p in (run/'oof').rglob('*') if p.is_file()] if (run/'oof').exists() else []
    for p in paths:
        rel = p.relative_to(run); dest = result/rel
        copy_file(p, dest); original_hashes[rel.as_posix()] = I.sha(p)
        if I.sha(dest) != original_hashes[rel.as_posix()]:
            raise ValueError('Copied candidate input changed')
    labels = I.read(result/'labels.json')
    labels['leave_one_out']['plan'] = relative(result/'holdout/plan.json')
    write(result/'labels.json', labels)
    q, = copy.deepcopy(m['candidates'])
    display = result/'display'; source = campaign/'worker/input'/f'candidate{number}'
    for p in source.iterdir():
        if p.is_file(): copy_file(p, display/p.name)
    q['surface_region'] = relative(display/'region.json')
    for field in ('display_bad', 'display_valid', 'selection_mask'):
        if q.get(field): q[field] = relative(display/Path(q[field]).name)
    remote_m = copy.deepcopy(m)
    remote_m.update(run=relative(result), frozen_workspace=shared['workspace'], candidates=[q],
                    sources={shared['volume']:shared['volume_record']['stamp']})
    write(result/'refresh/manifest.json', remote_m)
    copy_file(campaign/'worker/input/reader_config.json', result/'refresh/reader_config.json')
    bundle = dict(number=number, run=relative(result), campaign=relative(campaign),
        original_run=relative(run), original_files=original_hashes,
        files={relative(p):I.sha(p) for p in result.rglob('*') if p.is_file()},
        shared_sha256=I.sha(root/'shared.json'), outer_certificate_sha256=I.sha(run/'holdout_certificate.json'),
        binding_sha256=I.sha(campaign/'code_binding.json'),
        runner_sha256=I.sha(Path(__file__)), fitter_sha256=I.sha(ROOT/'scripts/ink/submission_c21_loo.py'))
    write(bundle_path, bundle)
    return bundle


class CoveredVolume:
    """A read-only storage guard: an omitted chunk is never silently treated as CT."""
    def __init__(self, source, keys, metadata):
        self.source=source; self.keys=keys; self.metadata=metadata
        self.shape=source.shape; self.dtype=source.dtype

    def __getattr__(self, name):
        return getattr(self.source,name)

    def __getitem__(self, key):
        import ink_training_window as TW
        if not isinstance(key,tuple) or len(key)!=3:
            raise IndexError('Guarded CT requires three axes')
        ranges=[TW.axis_slice(k,n)[:2] for k,n in zip(key,self.shape)]
        import itertools
        sep=self.metadata.get('dimension_separator','.')
        for point in itertools.product(*(range(a//c,(b+c-1)//c) for (a,b),c in zip(ranges,self.metadata['chunks']))):
            if sep.join(map(str,point)) not in self.keys:
                raise ValueError('CT read outside certified worker snapshot: '+str(point))
        return self.source[key]


def install_coverage(shared):
    C, I, A, D, SCM, write = modules()
    import ink_training_window as TW
    import zarr
    coverage=I.read(ROOT/shared['coverage']); keys=set(coverage['keys'])
    path=(ROOT/shared['volume']).resolve()
    original_plain=TW.plain_source
    def guarded_open(reg, *, sheet_colours=False):
        actual=TE.local_path(reg['zarr']).resolve()
        if actual!=path:raise ValueError('Unexpected CT volume in worker fit')
        vol=SCM.Context(CoveredVolume(zarr.open(str(actual),mode='r'),keys,coverage['metadata']),reg)
        return SCM.wrap(vol,reg) if sheet_colours else vol
    def guarded_plain(p, fallback):
        if Path(p).resolve()!=path:raise ValueError('Unexpected plain CT volume')
        return CoveredVolume(original_plain(p,fallback),keys,coverage['metadata'])
    A.open_volume=guarded_open; TW.plain_source=guarded_plain


def parity(config):
    """Compare actual conditioned training samples before enabling remote fits."""
    import numpy as np
    import torch
    C,I,A,D,SCM,write=modules()
    cfg,campaign=C.context(config);run,m,ws=C.context(config,2)
    # Preparation already hashed every linked chunk; the original source stamp
    # guards this local comparison, and worker hashes the entire received volume.
    shared=verify_shared(campaign,volume=False)
    C.check_sources(m)
    A.CONFIG=run/'refresh/reader_config.json'
    labels=A.load_labels(ws,run)
    original=A.training_windows(ws,labels,'all',m['config']['scroll'],bounded=True)
    # Build and read the ordinary native path first, before installing the storage
    # guard for the snapshot. No local GPU is used for this byte comparison.
    base=torch.load(ROOT/m['base']['checkpoint'],map_location='cpu',weights_only=False)
    A.turn_mask_windows(original,A.turn_declaration(base))
    rng=np.random.default_rng(A.SEED)
    plans=[A.plan_training_batch(original,rng) for _ in range(3)]
    expected=[A.read_training_batch(original,plan) for plan in plans]
    window_identity=[(w.vol.bounds,w.pos.copy(),w.neg.copy()) for w in original]
    del original
    install_coverage(shared)
    portable=A.training_windows(ROOT/shared['workspace'],labels,'all',m['config']['scroll'],bounded=True)
    if len(portable)!=len(window_identity):raise ValueError('Transport changed the training window count')
    for w,(bounds,pos,neg) in zip(portable,window_identity):
        if w.vol.bounds!=bounds:raise ValueError('Transport changed window geometry')
        np.testing.assert_array_equal(w.pos,pos);np.testing.assert_array_equal(w.neg,neg)
    A.turn_mask_windows(portable,A.turn_declaration(base))
    for plan,(x,y) in zip(plans,expected):
        gotx,goty=A.read_training_batch(portable,plan)
        np.testing.assert_array_equal(gotx,x);np.testing.assert_array_equal(goty,y)
    C.check_sources(m)
    write(campaign/'worker/parity.json',dict(passed=True,created_utc=I.now(),windows=len(portable),
        batches=len(plans),samples=sum(map(len,plans)),conditioned_ct_exact=True,labels_exact=True,
        window_geometry_exact=True,positive_and_negative_sampling_indices_exact=True,
        shared_sha256=I.sha(campaign/'worker/shared.json'),
        original_outer_certificate_sha256=I.sha(run/'holdout_certificate.json')))
    print('[orch] status worker parity passed: identical conditioned CT, labels and sampling windows',flush=True)


def compute(bundle_path):
    C, I, A, D, SCM, write = modules()
    import sheet_holdout as H
    import platform
    bundle=I.read(bundle_path); campaign=ROOT/bundle['campaign']; run=ROOT/bundle['run']
    if I.sha(campaign/'code_binding.json')!=bundle['binding_sha256']:
        raise ValueError('Frozen runtime binding changed')
    if I.sha(Path(__file__))!=bundle['runner_sha256'] or I.sha(Path(C.__file__))!=bundle['fitter_sha256']:
        raise ValueError('Transport or fitter source changed')
    if I.sha(campaign/'worker/shared.json')!=bundle['shared_sha256']:
        raise ValueError('Shared input declaration changed')
    # Input metadata that the fit updates is checked against the initial bundle
    # only on the first attempt. Immutable labels/holdouts are checked every time.
    receipt=run/'transport_started.json'
    mutable=('oof/', 'display/', 'status.json', 'recipe.json')
    for p,h in bundle['files'].items():
        rel=(ROOT/p).relative_to(run).as_posix()
        if receipt.exists() and rel.startswith(mutable):continue
        if I.sha(ROOT/p)!=h:raise ValueError('Candidate transfer differs: '+p)
    shared=verify_shared(campaign)
    m=I.read(run/'refresh/manifest.json'); A.CONFIG=run/'refresh/reader_config.json'
    if I.sha(run/'holdout_certificate.json')!=bundle['outer_certificate_sha256']:
        raise ValueError('Outer holdout proof changed in transit')
    if not H.certify(run,expected=m['candidates'],save=False)['ok']:
        raise ValueError('worker candidate holdout failed')
    if A.gpu().type!='cuda':raise ValueError('worker fit must use CUDA')
    install_coverage(shared)
    write(receipt,dict(machine=platform.node(),started_utc=I.now(),bundle_sha256=I.sha(bundle_path)))
    C.fit(run,m,ROOT/shared['workspace'],bundle['number'])
    C.infer_region(run,m,bundle['number'])
    verify_shared(campaign,volume=False)
    write(run/'remote_result.json',dict(machine=platform.node(),completed_utc=I.now(),
        bundle_sha256=I.sha(bundle_path),files={p.relative_to(run).as_posix():I.sha(p)
        for p in run.rglob('*') if p.is_file() and p.name!='remote_result.json'}))
    print('[orch] status worker fit and front/back maps complete; returning for local certification',flush=True)


def validate_transported_region(remote, original):
    """Allow only the declared storage mapping, never a geometry/frame change."""
    got=dict(remote);got.pop('sheet_colour_snapshot',None)
    got['zarr']=original['zarr'];got['path']=str(original['path'])
    expected=json.loads(json.dumps(original,default=str))
    if got!=expected:raise ValueError('Returned display geometry differs')


def validate_preserved_scorers(run, result, original, scroll):
    """Freeze finished folds; let an interrupted fold finish with the same holdout."""
    def sha(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()

    completed=set()
    for rel in original:
        if rel.startswith('oof/') and rel.endswith(f'/{scroll}/fold_all/receipt.json'):
            model=rel.removesuffix('receipt.json')+'model.pth'
            if model not in original:
                raise ValueError('Original completed scorer has no checkpoint: '+rel)
            completed.add(rel.split('/')[1])
    partial=set()
    for rel,digest in original.items():
        if not rel.startswith('oof/'):
            continue
        fold=rel.split('/')[1]
        protected=rel.endswith(('model.pth','receipt.json','train_log.jsonl','inner_holdout.json'))
        if fold in completed and protected:
            if sha(result/rel)!=digest or sha(run/rel)!=digest:
                raise ValueError('A previously completed scorer was replaced: '+rel)
        elif rel.endswith('inner_holdout.json') or rel=='oof/folds.json':
            # A resumed fold rewrites JSON on Linux (LF instead of Windows CRLF).
            # Its exclusion evidence and site assignment must still be identical.
            if sha(run/rel) not in (digest,sha(result/rel)):
                raise ValueError('Original scoring evidence changed: '+rel)
            if json.loads((run/rel).read_text())!=json.loads((result/rel).read_text()):
                raise ValueError('Resumed scorer holdout differs: '+rel)
            if fold!='folds.json':partial.add(fold)
    return dict(completed_folds=sorted(completed),resumed_folds=sorted(partial))


def publish(config, number, bundle):
    C,I,A,D,SCM,write=modules()
    import sheet_holdout as H
    import annotation_series_worker as V
    import ink_evidence as E
    run,m,ws=C.context(config,number); cfg,campaign=C.context(config)
    result=ROOT/bundle['run']; remote=I.read(result/'remote_result.json')
    if remote['bundle_sha256']!=I.sha(campaign/'worker'/f'candidate{number}.json'):
        raise ValueError('Returned result belongs to another candidate bundle')
    I.verify_artifacts({str(result/p):h for p,h in remote['files'].items()})
    I.verify_artifacts(I.read(run/'refresh/prepared.json')['files'])
    C.check_sources(m)
    if not H.certify(run,expected=m['candidates'],save=False)['ok']:
        raise ValueError('Local holdout no longer verifies')
    if I.sha(result/'holdout_certificate.json')!=I.sha(run/'holdout_certificate.json'):
        raise ValueError('Returned outer holdout changed')
    preservation=validate_preserved_scorers(run,result,bundle['original_files'],m['config']['scroll'])
    for folder in ('oof','label_contradictions'):
        for p in (result/folder).rglob('*'):
            if p.is_file():copy_file(p,run/p.relative_to(result))
    copy_file(result/'filter_certificate.json',run/'filter_certificate.json')
    final=run/'label_contradictions/filtered'
    labels=I.read(final/'labels.json'); labels['leave_one_out']=I.read(run/'labels.json')['leave_one_out']
    write(final/'labels.json',labels)
    recipe=I.read(final/'recipe.json'); recipe['parent_run']=str(run);write(final/'recipe.json',recipe)
    A.CONFIG=run/'refresh/reader_config.json'
    for fit in list((run/'oof').glob('fold[0-9]*'))+[final]:
        V.validate_checkpoint(fit,dict(run=relative(fit),scroll=m['config']['scroll'],base=m['base']))
    ready=I.read(result/'model_ready.json');ready['model']=str(final/m['config']['scroll']/'fold_all/model.pth')
    if I.sha(ready['model'])!=ready['sha256']:raise ValueError('Returned final model differs')
    if ready['filter_certificate_sha256']!=I.sha(run/'filter_certificate.json'):
        raise ValueError('Returned model filter proof differs')
    write(run/'model_ready.json',ready)
    q,=m['candidates']; dest=Path(q['surface_region']).parent
    reg=I.read(q['surface_region']);reg['path']=dest
    expected_identity=SCM.inference_identity(reg)
    inference=I.read(result/'display/inference.json')
    files={}
    for tag,stats in inference['stats'].items():
        model=Path(ready['model']) if tag.startswith('loo') else ROOT/m['base']['checkpoint']
        if I.sha(model)!=stats['sha256']:raise ValueError('Map model differs')
        stats['model']=str(model)
        path=result/'display'/f'{tag}_map.tif'
        evidence=I.read(str(path)+'.evidence.json')
        if (evidence['model_sha256']!=stats['sha256'] or evidence['map_sha256']!=I.sha(path)
                or evidence['masks_sha256']!=I.sha(path.parent/evidence['masks'])):
            raise ValueError('Returned map evidence does not bind its model, map and masks')
        if evidence['sheet_colour_mask']!=expected_identity:
            raise ValueError('Returned native sheet ownership differs')
        validate_transported_region(evidence['region'],reg)
        for filename in (f'{tag}_probability.tif',path.name,evidence['masks']):
            copy_file(path.parent/filename,dest/filename); files[str(dest/filename)]=I.sha(dest/filename)
        evidence.update(region=E.json_region(reg),model=str(model),volume=m['sources'][reg['zarr']],
            remote_transport=dict(bundle_sha256=remote['bundle_sha256'],result=str(result/'remote_result.json'),
                                  evidence_sha256=I.sha(str(path)+'.evidence.json'),machine=remote['machine']))
        write(dest/(path.name+'.evidence.json'),evidence)
        files[str(dest/(path.name+'.evidence.json'))]=I.sha(dest/(path.name+'.evidence.json'))
    copy_file(result/'display/ct_max_m2p2.tif',dest/'ct_max_m2p2.tif')
    for p in [dest/'ct_max_m2p2.tif',Path(q['surface_region']),Path(q['display_bad']),Path(q['display_valid'])]:
        files[str(p)]=I.sha(p)
    inference.update(files=files,compute_machine=remote['machine'],transport_bundle_sha256=remote['bundle_sha256'])
    write(dest/'inference.json',inference)
    write(run/'worker_publication.json',dict(machine=remote['machine'],completed_utc=I.now(),
        bundle_sha256=remote['bundle_sha256'],remote_result_sha256=I.sha(result/'remote_result.json'),
        preserved_scorers=True,scorer_preservation=preservation,
        original_holdout_sha256=I.sha(run/'holdout_certificate.json'),
        model_sha256=ready['sha256']))
    A.set_status(run,'candidate leave-one-out model and maps complete (worker)',done=True,only_scroll=m['config']['scroll'])
    print(f'[orch] status candidate {number}: worker result certified; Reading Room rendering can start',flush=True)


def dispatch(config, number):
    C,I,A,D,SCM,write=modules()
    import offload as O
    cfg,campaign=C.context(config); run,m,ws=C.context(config,number)
    parity_check=I.read(campaign/'worker/parity.json')
    if not parity_check['passed'] or parity_check['shared_sha256']!=I.sha(campaign/'worker/shared.json'):
        raise ValueError('worker transport has not passed exact input parity')
    shared=I.read(campaign/'worker/shared.json')
    bundle=prepare_candidate(config,number,shared); result=ROOT/bundle['run']
    bundle_path=campaign/'worker'/f'candidate{number}.json'
    if not (result/'remote_result.json').is_file():
        A.set_status(run,'worker transfer and independent fine-tuning',done=False)
        # A task-owned path avoids the large global offload-jobs junction.
        O.JOBS_ROOT=relative(campaign/'worker/jobs')
        push=[bundle_path,campaign/'worker/shared.json',campaign/'worker/input',ROOT/shared['volume'],
              campaign/'runtime',campaign/'code_binding.json',result]
        worker=TE.ssh_worker(cfg.get('machine'))
        rc=O.run(worker,['{python}','-u','scripts/ink/submission_c21_worker.py','compute',relative(bundle_path)],
            push=push,collect=[result],name=f'PHerc0211 submission {number}',min_gpu_free_gib=40,
            env=dict(RV2A_GPU_FRACTION='0',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
                     OPENBLAS_NUM_THREADS='1',RV2A_LABEL_WORKERS='1',PYTHONUNBUFFERED='1'),
            log=run/'worker.log')
        if rc:raise RuntimeError(f'worker submission fit exited {rc}')
    publish(config,number,bundle)


def activate(config):
    """Retain scheduler IDs and dependencies while claiming the worker ink slot."""
    C,I,A,D,SCM,write=modules()
    cfg,campaign=C.context(config)
    prestage_job=campaign/'worker/prestage_job.json'
    if prestage_job.exists():
        import time
        while not (campaign/'worker/prestaged.json').is_file():
            state=I.api(f'jobs/{I.read(prestage_job)["id"]}')['state']
            if state not in ('queued','running','starting','held'):
                raise ValueError('Shared CT transfer needs recovery: '+state)
            time.sleep(5)
    parity_check=I.read(campaign/'worker/parity.json')
    if not parity_check['passed'] or parity_check['shared_sha256']!=I.sha(campaign/'worker/shared.json'):
        raise ValueError('Input parity must pass before routing any job')
    jobs=I.read(campaign/'jobs.json')
    numbers=list(range(2,len(cfg['candidates'])+1))
    worker=TE.ssh_worker(cfg.get('machine'))
    slot=TE.remote_machines()[worker]['slot']
    routing=dict(machine=worker,candidates=numbers,priority=100,created_utc=I.now(),
        parity_sha256=I.sha(campaign/'worker/parity.json'),
        policy='Run one supervised ink fit per worker and preserve the job dependencies')
    write(campaign/'worker/routing.json',routing)
    for n in numbers:
        job=jobs[f'compute:{n}'];record=I.api(f'jobs/{job}')
        if record['state'] in ('starting','running','succeeded'):
            if record['resources']['gpu']!='none' or worker+'_reink' not in record['resources']['slots']:
                raise ValueError('Job started with unexpected placement')
            continue
        if record['state'] not in ('queued','held'):
            raise ValueError(f'Candidate {n} needs explicit recovery: {record["state"]}')
        I.api(f'jobs/{job}/resources',dict(gpu='none',gpu_lock=False,mem_gb=32,threads=4,
                                       slots=[slot,worker+'_reink']))
        I.api(f'jobs/{job}/priority?value=100',{})
        if record['state']=='held':I.api(f'jobs/{job}/release',{})
        print(f'[orch] status candidate {n}: job {job} routed to priority-100 worker lane',flush=True)
    write(campaign/'worker/activated.json',dict(**routing,jobs=[jobs[f'compute:{n}'] for n in numbers]))


def prestage(config):
    """Send the verified CT while the CPU finishes freezing native cut tiles."""
    import time
    import offload as O
    import remote_job as RJ
    C,I,A,D,SCM,write=modules()
    cfg,campaign=C.context(config)
    while not (campaign/'worker/input/coverage.json').is_file():
        job=I.read(campaign/'worker/prepare_job.json')['id']
        state=I.api(f'jobs/{job}')['state']
        if state not in ('queued','running','starting','held'):
            raise ValueError('CT preparation did not finish: '+state)
        time.sleep(5)
    run,m,ws=C.context(config,1)
    volume=ROOT/'output/offload_jobs'/f'{campaign.name}_shared_ct'/'volume'
    machine=RJ.machine(TE.ssh_worker(cfg.get('machine')))
    print('[orch] stage transferring verified shared CT to worker',flush=True)
    paths=[volume,campaign/'runtime',campaign/'code_binding.json']
    count=O.push_inputs(RJ,machine,paths)
    if count is None:
        if RJ.sync_paths(machine,'push',paths):raise ValueError('Shared worker transfer failed')
    write(campaign/'worker/prestaged.json',dict(completed_utc=I.now(),files_transferred=count,
          coverage_sha256=I.sha(campaign/'worker/input/coverage.json')))
    print('[orch] status shared CT is staged on worker',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','parity','prestage','activate','compute','publish'])
    parser.add_argument('path',type=Path);parser.add_argument('number',type=int,nargs='?')
    args=parser.parse_args()
    if not (os.environ.get('ORCH_JOB_ID') or os.environ.get('REMOTE_JOB_DIR')):
        raise RuntimeError('Run through the orchestrator')
    if args.stage=='compute':
        bundle=json.loads(args.path.read_text());campaign=ROOT/bundle['campaign']
    else:
        cfg=json.loads(args.path.read_text());campaign=ROOT/cfg['output']
    from submission_loo_runtime import install
    install(campaign/'code_binding.json')
    if args.stage=='prepare':prepare(args.path)
    elif args.stage=='parity':parity(args.path)
    elif args.stage=='prestage':prestage(args.path)
    elif args.stage=='activate':activate(args.path)
    elif args.stage=='compute':compute(args.path)
    else:publish(args.path,args.number,json.loads((campaign/'worker'/f'candidate{args.number}.json').read_text()))


if __name__=='__main__':main()
