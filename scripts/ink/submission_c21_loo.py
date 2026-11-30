"""Frozen c21 candidate leave-one-outs and a standalone beauty report.

Reuse the annotator's full-surface/20-voxel holdout and nested six-fold filter.
The selected sheet alone supplies training annotations. Each drawn candidate is
shown in the context of every complete packed fragment it intersects.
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
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/ink'), str(ROOT / 'scripts/first_letters')]
if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] not in ('submit', 'freeze'):
    _cfg = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8-sig'))
    from submission_loo_runtime import install
    install(ROOT / _cfg['output'] / 'code_binding.json')
import tif_view as TV
import ink_refresh as I
from workspace_lock import write_json_atomic as write


def context(config, number=None):
    cfg = I.read(config)
    out = ROOT / cfg['output']
    if number is None:
        return cfg, out
    runs = I.read(out / 'runs.json')
    run = Path(runs['candidates'][str(number)])
    m = I.read(run / 'refresh/manifest.json')
    return run, m, Path(m['frozen_workspace'])


def pin_runtime(out, root=ROOT):
    """Keep the recipe implementation fixed throughout this four-model campaign."""
    patterns = ('scripts/ink/*.py', 'scripts/first_letters/fl*.py',
                'scripts/pipeline_progress.py', 'scripts/toolchain_env.py',
                'python/src/scrollunwrap/*.py')
    files = {}
    for source in sorted({p for pattern in patterns for p in root.glob(pattern)}):
        if source.name in ('submission_loo_runtime.py', 'submission_c21_loo.py'):
            continue
        rel = source.relative_to(root).as_posix()
        target = out / 'runtime' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        target.write_bytes(data)
        files[rel] = dict(frozen=target.relative_to(root).as_posix(),
                          sha256=hashlib.sha256(data).hexdigest())
    binding = out / 'code_binding.json'
    write(binding, dict(created_utc=I.now(), files=files))
    return dict(path=str(binding), sha256=I.sha(binding), files=len(files))


def selection_geometry(reg, candidate):
    from submission_area import crop_bounds
    x, y, X, Y = crop_bounds(candidate)
    boxes = candidate.get('crop_rects') or [[x,y,X,Y]]
    fragments = [copy.deepcopy(f) for f in reg['fragments']
                 if any(min(b[2], f['crop'][2]) > max(b[0], f['crop'][0])
                        and min(b[3], f['crop'][3]) > max(b[1], f['crop'][1]) for b in boxes)]
    if not fragments:
        raise ValueError('Candidate does not intersect any served fragment')
    bounds = [min([x] + [f['crop'][0] for f in fragments]),
              min([y] + [f['crop'][1] for f in fragments]),
              max([X] + [f['crop'][2] for f in fragments]),
              max([Y] + [f['crop'][3] for f in fragments])]
    return fragments, bounds


def verify_selection_sources(reg, candidate):
    """A canvas rectangle may be stale after a close-up moves; source coordinates are its identity."""
    actual = []
    fragments, _ = selection_geometry(reg, candidate)
    for x,y,X,Y in candidate.get('crop_rects') or [candidate['display_rect']]:
        for f in fragments:
            cx, cy, cX, cY = f['crop']; sx, sy = f['source'][:2]
            if min(X,cX)<=max(x,cx) or min(Y,cY)<=max(y,cy): continue
            actual.append((f['piece'],[max(x,cx)-cx+sx, max(y,cy)-cy+sy,
                           min(X,cX)-cx+sx, min(Y,cY)-cy+sy]))
    expected = [(item['piece'],item['sheet_rect']) for item in candidate['sheet_rects']]
    if sorted(actual) != sorted(expected):
        raise ValueError('Saved submission rectangle no longer matches its selected source geometry')
    return fragments


def current_holdout_fragments(original, current, patches):
    """Hold full accepted replacements out too, even when their canvas position changed."""
    result = []
    for old in original:
        if old.get('closeup'):
            ids = {old['closeup']}
            while True:
                grown = ids | {p['id'] for p in patches if ids.intersection(p.get('replaces_closeups', []))}
                if grown == ids: break
                ids = grown
            found = [f for f in current['fragments'] if f.get('closeup') in ids]
        else:
            found = [f for f in current['fragments'] if f['source'] == old['source']]
            ids = {p['id'] for p in patches if old['piece'] in p.get('drop_pieces', [])}
            while True:
                grown = ids | {p['id'] for p in patches if ids.intersection(p.get('replaces_closeups', []))}
                if grown == ids: break
                ids = grown
            found += [f for f in current['fragments'] if f.get('closeup') in ids]
        if not found:
            raise ValueError('Selected source fragment has no resolved current canvas or accepted replacement')
        for f in found:
            if f not in result: result.append(copy.deepcopy(f))
    return result


def training_geometry_sha(reg):
    # base_maps only rewrites `checks`; those display diagnostics do not change
    # any training transform, source, exclusion, or validity mask.
    data = {k: v for k, v in reg.items() if k != 'checks'}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_frozen_inputs(ws, frozen, workspace_sha, regions, labels):
    if I.sha(ws / 'workspace.json') != workspace_sha:
        raise ValueError('Workspace changed during snapshot')
    for name, record in regions.items():
        source = Path(record['path'])
        if training_geometry_sha(I.read(source / 'region.json')) != record['training_geometry_sha256']:
            raise ValueError(f'{name}: training geometry changed during snapshot')
        if I.sha(source / 'valid.png') != record['valid_sha256'] or I.sha(frozen / 'regions' / name / 'valid.png') != record['valid_sha256']:
            raise ValueError(f'{name}: validity changed during snapshot')
    live = {p.name: I.sha(p) for p in I.label_files(ws, list(regions))}
    if live != {name: value['sha256'] for name, value in labels.items()}:
        raise ValueError('Annotations changed during snapshot')


def snapshot_surface(reg, candidate, dest):
    """Copy the exact packed geometry, including complete intersecting fragments."""
    import numpy as np
    import tifffile
    from PIL import Image
    import surface_snapshot as SS
    import submission_area as SA
    Image.MAX_IMAGE_PIXELS = None
    fragments, bounds = selection_geometry(reg, candidate)
    bx, by, bX, bY = bounds
    shape = (bY - by, bX - bx)
    dest.mkdir(parents=True, exist_ok=True)
    segment = dest / 'surface'
    segment.mkdir(exist_ok=True)
    source_valid = np.asarray(Image.open(Path(reg['path']) / 'valid.png')) > 0
    valid = np.zeros(shape, np.uint8)
    blocks = SS.relevant_blocks(SS.resolved_blocks(I.read(reg['layers_report'])), fragments)
    copies = []
    for f in fragments:
        x, y, X, Y = map(int, f['crop'])
        sx, sy, sX, sY = map(int, f['source'])
        if (X-x, Y-y) != (sX-sx, sY-sy):
            raise ValueError('Packed fragment transform is not a translation')
        choices = [b for b in blocks if b['col0'] <= sx < b['col1']]
        if not choices:
            raise ValueError('No source geometry block for candidate fragment')
        block = max(choices, key=lambda b: b['col0'])
        if sX > block['col1']:
            raise ValueError('Candidate fragment crosses a source block boundary')
        ledger = Path(block['ledger'])
        mesh = ledger.parent / ledger.name.replace('_ledger.json', '')
        mx = sx - block['col0']
        mask = TV.open_view(mesh / 'mask.tif')
        v = source_valid[y:Y, x:X]
        support = mask[sy:sY, mx:mx+X-x]
        if support.shape != v.shape or not np.all(support[v] > 0):
            raise ValueError('Displayed pixels disagree with source geometry')
        valid[y-by:Y-by, x-bx:X-bx] = v.astype(np.uint8) * 255
        copies.append((f, mesh, mx, sy))
        del mask, support, v
    del source_valid
    tifffile.imwrite(segment / 'mask.tif', valid)
    Image.fromarray(valid).save(dest / 'valid.png')
    for axis in 'xyz':
        target = tifffile.memmap(segment / f'{axis}.tif', shape=shape, dtype=np.float32, bigtiff=True)
        target[:] = 0
        for f, mesh, mx, sy in copies:
            x, y, X, Y = map(int, f['crop'])
            source = TV.open_view(mesh / f'{axis}.tif')
            for row in range(0, Y-y, 256):
                count = min(256, Y-y-row)
                data = source[sy+row:sy+row+count, mx:mx+X-x]
                v = valid[y-by+row:y-by+row+count, x-bx:X-bx] > 0
                if data.shape != v.shape or not np.isfinite(data[v]).all():
                    raise ValueError('Candidate has missing/nonfinite geometry')
                target[y-by+row:y-by+row+count, x-bx:X-bx] = data
            del source
        target.flush()
        del target
    translated = copy.deepcopy(fragments)
    for f in translated:
        x, y, X, Y = f['crop']
        f['crop'] = [x-bx, y-by, X-bx, Y-by]
    display = {k: copy.deepcopy(v) for k, v in reg.items() if k != 'path'}
    display.update(width=shape[1], height=shape[0], fragments=translated, path=str(dest))
    write(dest / 'region.json', display)
    q = copy.deepcopy(candidate)
    closeups = sorted({f['closeup'] for f in fragments if f.get('closeup')})
    q.update(closeup=closeups[0] if len(closeups) == 1 else 'packed:' + candidate['id'],
             crop_rects=[f['crop'] for f in fragments], source=dict(seg=str(segment)),
             canvas_bounds=bounds, rect_canvas=[SA.crop_bounds(candidate)[i] - bounds[i % 2] for i in range(4)],
             surface_region=str(dest / 'region.json'), display_valid=str(dest / 'valid.png'),
             inputs={str(segment / f'{a}.tif'): I.sha(segment / f'{a}.tif') for a in ('mask', 'x', 'y', 'z')},
             geometry_agreement=dict(all_displayed_points_match=True, pixels=int((valid > 0).sum()),
                                     rule='Exact packed block coordinates; entire intersecting fragments'))
    if candidate.get('display_polygon'):
        q['area_cm2'] = SA.validate(candidate)
        q['polygon_canvas'] = [[[x-bx,y-by] for x,y in p] for p in candidate['crop_polygons']]
        q['letter_markers_canvas'] = [[x-bx,y-by] for x,y in candidate['crop_letter_markers']]
        SA.reading_mask(q, valid>0)
    return q


def freeze(config):
    import numpy as np
    from PIL import Image
    import annotation_series as S
    import readerv2_annotate as A
    import ink_evidence as E
    from workspace_lock import geometry_identity
    cfg, out = context(config)
    if cfg.get('reader_config'):
        A.CONFIG = ROOT / cfg['reader_config']
        if cfg.get('reader_config_sha256') and I.sha(A.CONFIG) != cfg['reader_config_sha256']:
            raise ValueError('Planned reader configuration changed')
    if (out / 'runs.json').exists():
        if I.read(out / 'runs.json')['config_sha256'] != I.sha(config):
            raise ValueError('Campaign config differs from its frozen copy')
        return
    out.mkdir(parents=True, exist_ok=True)
    ws = ROOT / cfg['workspace']
    frozen = out / 'workspace'
    frozen.mkdir(exist_ok=True)
    workspace_sha = I.sha(ws / 'workspace.json')
    workspace = I.read(ws / 'workspace.json')
    history_entries = {e['name']: copy.deepcopy(e) for e in workspace['regions']}
    entries = S.selected_entries(workspace, cfg)
    if not entries or any(not e['name'].startswith(cfg['lines']) for e in entries):
        raise ValueError('Training selection is not exclusively the requested c21 sheet')
    labels = I.copy_labels(ws, out / 'labels_snapshot', [e['name'] for e in entries])
    shutil.copytree(out / 'labels_snapshot', frozen / 'labels', dirs_exist_ok=True)
    regions = {}
    for e in entries:
        src = ws / e['dir']; dest = frozen / 'regions' / e['name']
        dest.mkdir(parents=True, exist_ok=True)
        info = I.read(src / 'region.json'); original = dict(e, **info, path=src)
        regions[e['name']] = dict(path=str(src), region_sha256=I.sha(src / 'region.json'),
                                  valid_sha256=I.sha(src / 'valid.png'), training_geometry_sha256=training_geometry_sha(info))
        shutil.copy2(src / 'valid.png', dest / 'valid.png')
        masks = [(p['excludes'], e['name']) for p in workspace.get('exploration_publications', [])
                 if e['name'] in p.get('excludes', {})]
        if info.get('physical_no_train'): masks.append((info, 'physical_no_train'))
        for i, (container, key) in enumerate(masks):
            mask = container[key]
            if not isinstance(mask, dict) or mask.get('geometry') != geometry_identity(original):
                raise ValueError('Stale training exclusion geometry')
            target = dest / f'exclusion_{i}.png'; shutil.copy2(mask['path'], target); container[key] = str(target)
        write(dest / 'region.json', info); e['dir'] = f'regions/{e["name"]}'
    workspace['regions'] = entries
    write(frozen / 'workspace.json', workspace)
    store_path = ROOT / cfg['candidate_store'] if cfg.get('candidate_store') else ws / 'submission_candidates.json'
    store_sha = I.sha(store_path); store = I.read(store_path)
    if cfg.get('candidate_store_sha256') and store_sha != cfg['candidate_store_sha256']:
        raise ValueError('Planned leave-out selections changed')
    write(frozen / 'submission_candidates.json', store)
    by_id = {c['id']: c for c in store['candidates']}
    candidates = []
    base_cfg = A.config()
    patches = [p for sheet in base_cfg['sheets'] if sheet['sheet'] == cfg['sheet']
               for p in sheet.get('patches', [])]
    for number, cid in enumerate(cfg['candidates'], 1):
        c = by_id[cid]
        if c['region'] not in regions: raise ValueError('Candidate is outside the selected c21 sheet')
        current = I.read(frozen / 'regions' / c['region'] / 'region.json')
        history_name = cfg.get('candidate_history', {}).get(c['region'], c['region'])
        history = history_entries[history_name]
        source_dir = ws / history['dir']
        reg = dict(I.read(source_dir / 'region.json'), name=c['region'], path=source_dir)
        original = verify_selection_sources(reg, c)
        print(f'[orch] stage freeze candidate {number}/{len(cfg["candidates"])} geometry', flush=True)
        dest = out / f'candidate{number}'
        transfer = bool(cfg.get('project_saved_selections') and history_name != c['region'])
        q = snapshot_surface(reg, c, dest / 'selection_source' if transfer else dest)
        q['display_crop_rects'] = q['crop_rects']
        q['current_holdout_fragments'] = current_holdout_fragments(original, current, patches)
        if transfer:
            from submission_selection_transfer import project
            proxy = copy.deepcopy(c)
            proxy['crop_rects'] = [f['crop'] for f in q['current_holdout_fragments']]
            proxy['display_rect'] = [min(f['crop'][0] for f in q['current_holdout_fragments']),
                                     min(f['crop'][1] for f in q['current_holdout_fragments']),
                                     max(f['crop'][2] for f in q['current_holdout_fragments']),
                                     max(f['crop'][3] for f in q['current_holdout_fragments'])]
            display_reg = dict(current, path=Path(regions[c['region']]['path']))
            revised = snapshot_surface(display_reg, proxy, dest)
            revised['current_holdout_fragments'] = q['current_holdout_fragments']
            revised['display_crop_rects'] = revised['crop_rects']
            q = project(q, revised, c, dest)
        else:
            display_reg = reg
        q['crop_rects'] = [f['crop'] for f in q['current_holdout_fragments']]
        q['selected_source_history'] = dict(name=history['name'], path=str(source_dir),
                                            region_sha256=I.sha(source_dir / 'region.json'))
        # The history carries the labels saved on exactly this display geometry.
        # Current training labels are frozen separately above, after the updates.
        label_dir = source_dir.parent / 'labels' if history_name != c['region'] and not transfer else ws / 'labels'
        bad = A.replay_bad(label_dir, c['region'], (display_reg['height'],display_reg['width']))
        bx, by, bX, bY = q['canvas_bounds']
        display_valid = np.asarray(Image.open(q['display_valid'])) > 0
        bad_path = out / f'candidate{number}/bad.png'
        local_bad=np.zeros(display_valid.shape,bool)
        x,y,X,Y=max(0,bx),max(0,by),min(bad.shape[1],bX),min(bad.shape[0],bY)
        local_bad[y-by:Y-by,x-bx:X-bx]=bad[y:Y,x:X]
        Image.fromarray((local_bad & display_valid).astype(np.uint8)*255).save(bad_path)
        q['display_bad'] = str(bad_path); q['display_bad_sha256'] = I.sha(bad_path)
        del bad, display_valid
        if cfg.get('surface_revision'):
            from submission_surface_revision import apply_revision
            q = apply_revision(cfg, q, out / f'candidate{number}')
        q['n'] = number; candidates.append(q)
    verify_frozen_inputs(ws, frozen, workspace_sha, regions, labels)
    if store_sha != I.sha(store_path): raise ValueError('Candidate store changed during freeze')
    base = A.base_spec(cfg['scroll'], base_cfg)
    if I.sha(ROOT / base['checkpoint']) != base['sha256'] or base['sha256'] != cfg['base_sha256']:
        raise ValueError('Base checkpoint differs from the planned identity')
    source_paths = {I.read(frozen / 'regions' / e['name'] / 'region.json')['zarr'] for e in entries}
    source_paths.update(I.read(q['surface_region'])['zarr'] for q in candidates)
    sources = {p: E.volume_stamp(p) for p in source_paths}
    runtime = pin_runtime(out)
    runs = dict(config_sha256=I.sha(config), snapshot_utc=I.now(), candidates={}, runtime=runtime)
    for q in candidates:
        run = I.allocate_run(out if cfg.get('private_runs') else ws); (run / 'refresh').mkdir()
        shutil.copytree(out / 'labels_snapshot', run / 'labels_snapshot')
        m = dict(schema='c21-submission-loo-v1', run=str(run), workspace=str(ws), frozen_workspace=str(frozen),
                 config=dict(cfg, holdout_scope='all_candidate_sheets', split_prepare=True),
                 snapshot_utc=runs['snapshot_utc'], labels=labels, regions=regions, candidates=[q], base=base, sources=sources,
                 runtime=runtime)
        write(run / 'refresh/manifest.json', m); write(run / 'refresh/reader_config.json', base_cfg)
        recipe = dict(recipe='anchored', anchor_weight=1.0, robust=dict(gmm=True, trim_class='ink'),
                      only_scroll=cfg['scroll'], outer_candidate=q['id'],
                      protocol='Full displayed source fragments + 128 px / 20 voxel holdout; nested OOF then GMM')
        write(run / 'recipe.json', recipe); write(run / 'refresh/pinned_recipe.json', recipe)
        write(run / 'refresh/ship.json', dict(scroll=cfg['scroll'], voxel_um=cfg['voxel_um'], workspace=str(frozen),
              lines=cfg['lines'], exp=str(run / 'refresh'), raw_l0='', loo=dict(plane_px=128, proximity_vox=20)))
        A.set_status(run, 'candidate leave-one-out queued', only_scroll=cfg['scroll'], done=False)
        runs['candidates'][str(q['n'])] = str(run)
    write(out / 'snapshot.json', dict(snapshot_utc=runs['snapshot_utc'], candidates=candidates, labels=labels,
                                    base=base, regions=regions, sources=sources, runtime=runtime))
    write(out / 'runs.json', runs)
    print(json.dumps(runs), flush=True)


def replay(config):
    import readerv2_annotate as A
    import sheet_holdout as H
    run, m, ws = context(config, 1); A.CONFIG = run / 'refresh/reader_config.json'
    H.replay_labels(run, m, ws)


def prepare(config, number):
    import readerv2_annotate as A
    import sheet_holdout as H
    run, m, ws = context(config, number); first, _, _ = context(config, 1)
    A.CONFIG = run / 'refresh/reader_config.json'
    complete = run / 'refresh/prepared.json'
    if complete.exists():
        I.verify_artifacts(I.read(complete)['files']); return
    if run != first and not (run / 'labels_replayed/complete.json').exists():
        record = I.read(first / 'labels_replayed/complete.json'); I.verify_artifacts(record['files'])
        folder = run / 'labels_replayed'; folder.mkdir(exist_ok=True); files = {}
        for source, checksum in record['files'].items():
            target = folder / Path(source).name
            if not target.exists(): os.link(source, target)
            files[str(target)] = checksum
        write(folder / 'complete.json', dict(completed_utc=I.now(), shared_from=str(first), files=files))
    H.prepare(run, m, ws)
    recipe = I.read(run / 'refresh/pinned_recipe.json')
    recipe['leave_one_out'] = I.read(run / 'labels.json')['leave_one_out']; write(run / 'recipe.json', recipe)
    files = list(run.glob('labels_*.npz')) + [run / 'labels.json', run / 'holdout_certificate.json', run / 'recipe.json']
    write(complete, dict(completed_utc=I.now(), files={str(p): I.sha(p) for p in files}))
    print(f'[orch] status candidate {number}: full surface holdout certified', flush=True)


def check_sources(manifest):
    import ink_evidence as E
    for source, expected in manifest['sources'].items():
        actual = E.volume_stamp(source)
        if (actual['files'], actual['stamp']) != (expected['files'], expected['stamp']):
            raise ValueError('Source volume changed after the campaign snapshot: ' + source)
    audit=Path(manifest['runtime']['path']).parent/'masking_source_audit.json' if manifest.get('runtime') else None
    if audit is not None and audit.exists():
        import sheet_colour_mask as SCM
        pinned=I.read(audit)
        I.verify_artifacts(pinned['files'])
        SCM.colour_generation.cache_clear()
        for box,item in pinned['sources'].items():
            spec=SCM.setting(dict(box=box))
            if spec!=item['setting'] or SCM.source_signature(spec)!=item['generation']:
                raise ValueError('Audited sheet-ownership source changed: '+box)
        if SCM.engine()['sha256']!=pinned['engine_sha256']:
            raise ValueError('Audited sheet-ownership engine changed')


def compute(config, number):
    cfg, campaign = context(config)
    routing = campaign / 'worker/routing.json'
    if routing.is_file() and number in I.read(routing)['candidates']:
        import submission_c21_worker
        return submission_c21_worker.dispatch(config, number)
    import readerv2_annotate as A
    import sheet_holdout as H
    run, m, ws = context(config, number)
    A.CONFIG = run / 'refresh/reader_config.json'
    I.verify_artifacts(I.read(run / 'refresh/prepared.json')['files'])
    check_sources(m)
    if not H.certify(run, expected=m['candidates'], save=False)['ok']:
        raise ValueError('Outer holdout is not certified')
    fit(run, m, ws, number)
    infer(config, number)
    check_sources(m)
    A.set_status(run, 'candidate leave-one-out model and maps complete', done=True, only_scroll=m['config']['scroll'])


def fit(run, m, ws, number):
    """The unchanged nested fit, after the caller validates its frozen inputs."""
    import gc
    import numpy as np
    import torch
    import readerv2_annotate as A
    import annotation_series_worker as D
    import ink_round as R
    import label_contradictions as C
    import ink_label_data as LD
    A.CONFIG = run / 'refresh/reader_config.json'
    certificate_sha = I.sha(run / 'holdout_certificate.json')
    labels = A.load_labels(ws, run)

    def nested_train(workspace, foldrun, foldlabels, fold, scroll):
        checks = {}
        for name, lab in foldlabels.items():
            with np.load(run / 'holdout' / f'excluded_{name}.npz') as z:
                excluded = z['idx']
            if LD.values(lab,'pos',excluded).any() or LD.values(lab,'neg',excluded).any():
                raise ValueError('Outer held-out labels reached an inner scoring fold')
            checks[name] = dict(ink=int(lab['pos'].sum()), notink=int(lab['neg'].sum()),
                                held_out_labels_remaining=0)
        write(foldrun / 'inner_holdout.json', dict(outer_certificate_sha256=certificate_sha, regions=checks))
        return A.train(workspace, foldrun, foldlabels, fold, scroll)

    filtered, scores = R.oof_filter(ws, run, labels, m['config']['scroll'], A, C, train=nested_train)
    if 'skipped' in scores:
        raise ValueError('Not enough independent labelled sites for the requested nested filter')
    if scores['k'] != 6:
        raise ValueError('This campaign requires six independent site-grouped scoring folds')
    target = run / 'label_contradictions/filtered'; target.mkdir(parents=True, exist_ok=True)
    recipe = I.read(run / 'recipe.json'); recipe.update(parent_run=str(run), filter='ink p_oof < 0.5; all not-ink kept')
    write(target / 'recipe.json', recipe)
    checks = {}
    for name, lab in filtered.items():
        original = labels[name]
        with np.load(run / 'holdout' / f'excluded_{name}.npz') as z:
            excluded = z['idx']
        with np.load(run / 'oof' / f'removed_{name}.npz') as z:
            removed = z['idx']
        expected = LD.clear_ink(original,removed)
        if not np.array_equal(lab['pos'], expected): raise ValueError('Filter changed more than contradicted ink')
        if any(not np.array_equal(lab[k], original[k]) for k in original if k != 'pos'):
            raise ValueError('Filter changed background or another label array')
        if LD.values(lab,'pos',excluded).any() or LD.values(lab,'neg',excluded).any():
            raise ValueError('Held-out candidate reached the final training arrays')
        A.save_npz(target / f'labels_{name}.npz', **lab)
        checks[name] = dict(before_ink=int(original['pos'].sum()), after_ink=int(lab['pos'].sum()),
                            removed_ink=len(removed), notink=int(lab['neg'].sum()), held_out_labels_remaining=0)
        del expected
    inner = []
    for folder in sorted((run / 'oof').glob('fold[0-9]*')):
        proof = I.read(folder / 'inner_holdout.json')
        receipt = I.read(folder / m['config']['scroll'] / 'fold_all/receipt.json')
        if proof['outer_certificate_sha256'] != certificate_sha or receipt['base_sha256'] != m['base']['sha256']:
            raise ValueError('Inner model does not belong to this held-out base-model run')
        inner_bundle = dict(run=folder.relative_to(ROOT).as_posix(), scroll=m['config']['scroll'], base=m['base'])
        D.validate_receipt(receipt, inner_bundle)
        D.validate_checkpoint(folder, inner_bundle)
        inner.append(dict(fold=folder.name, proof_sha256=I.sha(folder / 'inner_holdout.json'),
                          model_sha256=I.sha(folder / m['config']['scroll'] / 'fold_all/model.pth')))
    if len(inner) != scores['k']:
        raise ValueError('Missing scoring-fold holdout evidence')
    write(target / 'labels.json', dict(I.read(run / 'labels.json'), nested_filter=scores))
    write(run / 'filter_certificate.json', dict(ok=True, outer_certificate_sha256=certificate_sha,
          rule='Every inner fold excludes the outer surface; final labels remove exactly ink p_oof < 0.5; all background retained',
          regions=checks, inner_models=inner, scores=scores))
    del labels; gc.collect()
    R.final_model(ws, target, filtered, m['config']['scroll'], A)
    del filtered; gc.collect(); torch.cuda.empty_cache()
    bundle = dict(run=target.relative_to(ROOT).as_posix(), scroll=m['config']['scroll'], base=m['base'])
    D.validate_checkpoint(target, bundle)
    D.validate_receipt(I.read(target / m['config']['scroll'] / 'fold_all/receipt.json'), bundle)
    model = target / m['config']['scroll'] / 'fold_all/model.pth'
    write(run / 'model_ready.json', dict(candidate=number, model=str(model), sha256=I.sha(model),
                                       base=m['base'], filter_certificate_sha256=I.sha(run / 'filter_certificate.json')))


def infer(config, number):
    run, m, ws = context(config, number)
    return infer_region(run, m, number)


def infer_region(run, m, number):
    import gc
    import numpy as np
    import torch
    import tifffile
    from PIL import Image
    import readerv2_annotate as A
    import ink_evidence as E
    import submission_area as SA
    Image.MAX_IMAGE_PIXELS = None
    q, = m['candidates']
    A.CONFIG = run / 'refresh/reader_config.json'
    out = Path(q['surface_region']).parent
    if (out / 'inference.json').exists():
        I.verify_artifacts(I.read(out / 'inference.json')['files']); return
    reg = I.read(q['surface_region']); reg['path'] = out
    valid = np.asarray(Image.open(out / 'valid.png')) > 0
    if I.sha(q['display_bad']) != q['display_bad_sha256']:
        raise ValueError('Selected-source bad-pixel snapshot changed')
    bad = (np.asarray(Image.open(q['display_bad'])) > 0) & valid
    volume = A.open_volume(reg)
    mask = valid & ~bad; ct = np.zeros(valid.shape, np.uint8)
    reading = SA.reading_mask(q, mask) & mask
    if not reading.any():raise ValueError('No valid prediction pixels in the saved reading region')
    centre = int(reg.get('centre', volume.shape[0] // 2))
    for f in reg['fragments']:
        x, y, X, Y = map(int, f['crop']); sx, sy = map(int, f['source'][:2])
        for row in range(0, Y-y, 128):
            n = min(128, Y-y-row)
            ct[y+row:y+row+n, x:X] = np.asarray(volume[max(0,centre-2):centre+3, sy+row:sy+row+n, sx:sx+X-x]).max(0)
    ct[~valid] = 0; tifffile.imwrite(out / 'ct_max_m2p2.tif', ct, compression='zlib')
    if bad.any(): volume = A.BadZeroed(volume, *A.bad_source_pixels(reg['fragments'], bad))
    model_paths = dict(base=ROOT / m['base']['checkpoint'], loo=Path(I.read(run / 'model_ready.json')['model']))
    stats = {}
    if m['config'].get('reverse_control'):
        model_paths['loo_reverse'] = model_paths['loo']
    if m['config'].get('base_reverse_control'):
        model_paths['base_reverse'] = model_paths['base']
    for tag, path in model_paths.items():
        model = A.F.load_model(path, A.gpu())[0]; model.eval()
        print(f'[orch] stage candidate {number}: {tag} full-surface inference', flush=True)
        with torch.inference_mode():
            probability = A.predict_crop(model, volume, reg['fragments'], [0,0,reg['width'],reg['height']], A.gpu(),
                                         reverse=tag.endswith('_reverse'))
        if not np.isfinite(probability).all(): raise ValueError('Nonfinite candidate prediction')
        probability[~mask] = 0
        tifffile.imwrite(out / f'{tag}_probability.tif', probability.astype(np.float32), compression='zlib')
        A.write_map(out / f'{tag}_map.tif', probability, mask)
        E.write_map_evidence(out / f'{tag}_map.tif', reg, [[0,0,reg['width'],reg['height']]], valid, bad,
                             path, I.sha(path), m['sources'][reg['zarr']])
        stats[tag] = dict(model=str(path), sha256=I.sha(path), reversed_depth=tag.endswith('_reverse'),
                         whole_share_ge_05=float((probability[mask]>=.5).mean()),
                         reading_share_ge_05=float((probability[reading]>=.5).mean()), valid_pixels=int(mask.sum()))
        del model, probability; gc.collect(); torch.cuda.empty_cache()
    files = {str(p):I.sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.tif','.npz','.json','.png')}
    write(out / 'inference.json', dict(candidate=number, completed_utc=I.now(), stats=stats, files=files))


def beauty(config, number):
    import numpy as np
    import tifffile
    from PIL import Image, ImageDraw, ImageFont
    import fl_ship as S
    import submission_area as SA
    import submission_views as V
    Image.MAX_IMAGE_PIXELS = None
    cfg, out = context(config); run, m, ws = context(config, number); q, = m['candidates']
    if abs(float(cfg['voxel_um'])-float(q['voxel_um']))>1e-9:
        raise ValueError('Beauty scale differs from the saved candidate voxel size')
    folder = Path(q['surface_region']).parent; figures = folder / 'figures'; figures.mkdir(exist_ok=True)
    inference = I.read(folder / 'inference.json'); I.verify_artifacts(inference['files'])
    valid = np.asarray(Image.open(folder / 'valid.png')) > 0
    mask = valid & ~(np.asarray(Image.open(folder / 'bad.png')) > 0)
    rotate = I.read(q['surface_region'])['view']['rotate']
    if rotate not in (0,180): raise ValueError('Unsupported reading orientation')
    selection = SA.reading_mask(q,valid)
    ct = S.stretch(tifffile.imread(folder / 'ct_max_m2p2.tif'), valid); ct[~valid] = 0
    assets = {}; levels = {}
    def save(name, image, *, reading=False, box=False):
        im = image.convert('RGB')
        if reading:
            if q.get('display_polygon') or q.get('selection_transfer'):
                im = Image.composite(im, Image.new('RGB', im.size), Image.fromarray(selection.astype(np.uint8)*255))
            im = im.crop(q['rect_canvas'])
        draw = ImageDraw.Draw(im); width = max(3, im.width // 900)
        if box:
            if q.get('display_polygon') or q.get('selection_transfer'):
                # Boundary of the union: drawing each triangulated part would expose internal diagonals.
                edge = selection.copy()
                edge[1:-1,1:-1] &= ~(selection[:-2,1:-1]&selection[2:,1:-1]&selection[1:-1,:-2]&selection[1:-1,2:])
                from PIL import ImageFilter
                edge_image = Image.fromarray(edge.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(width*2+1))
                im.paste((30,215,225),mask=edge_image);draw = ImageDraw.Draw(im)
            else: draw.rectangle(q['rect_canvas'], outline=(30,215,225), width=width)
        if rotate == 180:
            im = im.transpose(Image.Transpose.ROTATE_180); draw = ImageDraw.Draw(im)
        bar_um = min(10000., max(100., im.width * .30 * cfg['voxel_um']))
        bar_um = 10000 if bar_um>=10000 else 5000 if bar_um>=5000 else 1000 if bar_um>=1000 else 100
        bar = round(bar_um / cfg['voxel_um']); margin = max(24, im.width // 60)
        fontsize = max(24, im.width // 110)
        try: font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', fontsize)
        except OSError: font = ImageFont.load_default()
        y = im.height-margin
        draw.line((margin,y,margin+bar,y), fill='white', width=max(5,width*2))
        draw.text((margin,y-fontsize*1.5), f'{bar_um/1000:g} mm', fill='white', font=font,
                  stroke_width=max(1,width//2), stroke_fill='black')
        full = figures / f'{name}.png'; im.save(full, compress_level=4)
        im.thumbnail((2400,2400), Image.Resampling.LANCZOS)
        preview = figures / f'{name}.jpg'; im.save(preview, quality=92, subsampling=0)
        assets[name] = dict(full=str(full), preview=str(preview), sha256=I.sha(full))
    save('reading_ct', Image.fromarray(ct), reading=True)
    save('whole_ct', Image.fromarray(ct), box=True)
    tags = ['base','loo'] + (['loo_reverse'] if cfg.get('reverse_control') else [])
    if cfg.get('base_reverse_control'): tags.append('base_reverse')
    for tag in tags:
        prob = tifffile.imread(folder / f'{tag}_probability.tif')
        rendered, lv = V.views(prob, mask, ct, levels.get(tag.removesuffix('_reverse')))
        levels[tag] = lv
        rgb = rendered['overlay']
        save(f'reading_{tag}', Image.fromarray(rgb), reading=True)
        save(f'whole_{tag}', Image.fromarray(rgb), box=True)
        for style in ('ink','heat','heat_overlay'):
            save(f'reading_{tag}_{style}', Image.fromarray(rendered[style]), reading=True)
            save(f'whole_{tag}_{style}', Image.fromarray(rendered[style]), box=True)
        if tag == 'loo' and q.get('display_polygon'):
            marked = Image.fromarray(rgb); pen = ImageDraw.Draw(marked)
            size = max(22,(q['rect_canvas'][2]-q['rect_canvas'][0])//80)
            try: marker_font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
            except OSError: marker_font = ImageFont.load_default()
            for i,(x,y) in enumerate(q['letter_markers_canvas'],1):
                radius=max(5,size//3)
                pen.ellipse((x-radius,y-radius,x+radius,y+radius),outline=(255,240,80),width=max(2,size//12))
                pen.text((x+radius+4,y-size),str(i),font=marker_font,fill=(255,240,80),stroke_width=2,stroke_fill='black')
            save('reading_marked',marked,reading=True)
        if tag in ('loo', 'loo_reverse'):
            suffix = 'reverse_ink' if tag == 'loo_reverse' else 'ink'
            save('reading_'+suffix, Image.fromarray(rendered['ink']), reading=True)
            save('whole_'+suffix, Image.fromarray(rendered['ink']))
        del rgb, prob
    write(folder / 'beauty.json', dict(candidate=number, assets=assets, created_utc=I.now(), display=V.display_record(levels),
          selection_area_cm2=SA.validate(q) if q.get('display_polygon') else None,
          manual_letter_markers=q.get('letters_inside'), selection_shape='polygon' if q.get('display_polygon') else 'rectangle'))
    print(f'[orch] status candidate {number}: beauty shots saved', flush=True)


def report(config):
    import base64
    import html
    cfg, out = context(config); snapshot = I.read(out / 'snapshot.json')
    sections = []; rows = []; receipts = []
    for q in snapshot['candidates']:
        n=q['n']; run,m,ws=context(config,n); folder=Path(q['surface_region']).parent
        images=I.read(folder/'beauty.json')['assets']; inference=I.read(folder/'inference.json')
        model=I.read(run/'model_ready.json'); cert=I.read(run/'holdout_certificate.json')
        filtered=I.read(run/'filter_certificate.json'); labels=I.read(run/'labels.json')
        if not cert['ok'] or not filtered['ok']: raise ValueError('Uncertified report candidate')
        held={k:sum(v[k] for v in labels['leave_one_out']['held'].values()) for k in ('ink','background')}
        def figure(key,caption):
            asset=images[key]
            if I.sha(asset['full'])!=asset['sha256']:raise ValueError('Beauty image changed')
            image=base64.b64encode(Path(asset['preview']).read_bytes()).decode()
            link=Path(asset['full']).relative_to(out).as_posix()
            return f'<figure><a href="{html.escape(link)}"><img src="data:image/jpeg;base64,{image}" alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)} · click for full resolution</figcaption></figure>'
        stats=inference['stats']; total=filtered['scores']['total']
        rows.append(f'<tr><td>Region {n}</td><td>{html.escape(q["region"])}</td><td>{run.name}</td><td>{held["ink"]:,} / {held["background"]:,}</td><td>{total["ink_after"]:,}</td><td>{total["ink_removed"]:,}</td><td>{stats["base"]["reading_share_ge_05"]:.1%} / {stats["loo"]["reading_share_ge_05"]:.1%}</td><td>PASS</td></tr>')
        body=f'<h2 id="region{n}">Region {n} · {html.escape(q["region"])}</h2><p class="where">Candidate {html.escape(q["id"])} · run {run.name} · <a href="{Path(model["model"]).as_uri()}">leave-one-out checkpoint</a></p>'
        if q.get('selection_transfer'):
            transfer=q['selection_transfer']
            body+=f'<p>The original saved material window is mapped onto the chosen aligned surface: {transfer["previous_image_area_cm2"]:.4f} cm² in the previous image frame, {transfer["area_cm2"]:.4f} cm² inside the mapped perimeter. Native aligned pixels outside that boundary are masked in selected-region views. Selection-transfer records accompany the package.</p>'
        if q.get('display_polygon'):
            from submission_area import validate
            body+=f'<p>Selected perimeter: <b>{validate(q):.6f} cm²</b> (maximum 4 cm², gaps included). {q["letters_inside"]} manually marked letters. Legibility is assessed by the reader. Selected-region images mask everything outside the saved perimeter.</p>'
        for a,b,ca,cb in [('reading_base','reading_loo',snapshot['base'].get('label','Base')+' · selected region','Leave-one-out fine-tune · selected region'),('reading_ct','reading_ink','CT max −2…+2','Leave-one-out ink probability'),('whole_loo','whole_ct','Complete source fragments · cyan marks the selected region','CT context · same source fragments')]:
            body+='<div class="pair">'+figure(a,ca)+figure(b,cb)+'</div>'
        body+='<div class="pair">'+figure('reading_loo_heat','Front · annotator heat map')+figure('reading_loo_ink','Front · black ink on pale page')+'</div>'
        if cfg.get('reverse_control'):
            body+='<h3>Back / reversed-depth control</h3><p>Same freshly trained checkpoint, native pixels, mask, three depth windows and four flip augmentations. Only CT layer order is reversed. Both display styles use the forward context’s median and 99.9th-percentile levels; the back is never stretched independently. This tests depth-order sensitivity, not ground-truth accuracy or a confirmed physical recto/verso assignment.</p>'
            body+='<div class="pair">'+figure('reading_ink','Normal depth order')+figure('reading_reverse_ink','Reversed depth order')+'</div>'
            body+='<div class="pair">'+figure('reading_loo_reverse_heat','Back · annotator heat map')+figure('reading_loo_reverse_ink','Back · black ink on pale page')+'</div>'
            body+=f'<p>Selected valid pixels at p≥0.5: normal {stats["loo"]["reading_share_ge_05"]:.2%}; reversed {stats["loo_reverse"]["reading_share_ge_05"]:.2%}.</p>'
        if cfg.get('base_reverse_control'):
            body+='<details><summary>Original base model: front and back in both styles</summary>'
            for tag,label in [('base','Front'),('base_reverse','Back')]:
                body+='<div class="pair">'+figure(f'reading_{tag}_heat',f'Base {label} · heat')+figure(f'reading_{tag}_ink',f'Base {label} · black on white')+'</div>'
            body+=f'<p>Base p≥0.5: front {stats["base"]["reading_share_ge_05"]:.2%}; back {stats["base_reverse"]["reading_share_ge_05"]:.2%}.</p></details>'
        if 'reading_marked' in images:
            body+='<details><summary>Show manually marked letters</summary>'+figure('reading_marked','Reader-selected letter markers')+'</details>'
        sections.append(body)
        receipts.append(dict(candidate=n,run=run.name,model=model,held=held,filter=total,stats=stats,
                             certificate_checks=len(cert['checks']),inner_folds=len(filtered['inner_models'])))
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SCROLL c21 beauty shots</title><style>
:root{color-scheme:light dark}body{margin:0;background:#ededeb;color:#202020;font:16px/1.5 Georgia,serif}main{max-width:1500px;margin:auto;padding:28px 32px 64px;background:white}h1{font-size:28px}h2{margin-top:40px;border-bottom:1px solid #bbb}a{color:#21648c}table{border-collapse:collapse;display:block;overflow:auto;font:13px/1.4 Consolas,monospace}td,th{border:1px solid #bbb;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:20px 0}figure{margin:0;min-width:0}img{width:100%;height:auto;border:1px solid #bbb;box-sizing:border-box}figcaption,.where{font-size:14px;color:#555}.where{padding:10px;background:#f4f4f0}@media(prefers-color-scheme:dark){body{background:#141414;color:#eee}main{background:#1d1d1d}a{color:#83c1df}.where{background:#282828}figcaption,.where{color:#bbb}}@media(max-width:800px){main{padding:16px}.pair{grid-template-columns:1fr}}
</style></head><body><main><h1>SCROLL: c21 submission regions</h1>'''
    page=page.replace('SCROLL',html.escape(cfg['scroll'])).replace('c21 beauty shots','submission readings').replace('c21 submission regions','submission regions')
    page+=f'<p>Independent leave-one-out fine-tuning of <b>{html.escape(snapshot["base"].get("label","configured base"))}</b> for each of {len(snapshot["candidates"])} saved selections, using only the saved annotations on the current c21 sheet. Snapshot: {html.escape(snapshot["snapshot_utc"])}. Each selection is anchored to its original source geometry. Its complete source fragments are held out in 3-D with a 20-voxel buffer; corresponding fragments and accepted replacements on the current training canvas are also excluded, with a 128-pixel buffer. These exclusions precede all six scoring folds and the final GMM fit. The filter removes ink scored below 0.5 and keeps all background labels.</p>'
    page+='<p>Both annotator display styles use linear darkness from the median to the 99.9th percentile of each model’s complete forward context: hot colours and black ink on a pale page or faint CT. Back views share the same model’s forward levels. CT is the −2…+2 layer maximum. Cyan marks the saved perimeter; scale bars show physical size. These saved rectangles are reading regions, with no automatic 4 cm² crop or asserted letter count. Raw float32 maps accompany the report; ink coverage is descriptive, not accuracy.</p>'
    page=page.replace('current c21 sheet','current PHerc0211 sheet' if cfg['scroll']=='PHerc0211' else 'selected sheet')
    page+='<table><tr><th>Region</th><th>Source line</th><th>Run</th><th>Held-out ink / background</th><th>Final training ink</th><th>Filtered ink</th><th>Reading p≥.5 base / LOO</th><th>Holdout</th></tr>'+''.join(rows)+'</table>'+''.join(sections)+'</main></body></html>'
    path=out/'REPORT.html'; temp=out/'REPORT.html.partial';temp.write_text(page,encoding='utf-8');os.replace(temp,path)
    write(out/'report_receipt.json',dict(created_utc=I.now(),report=str(path),sha256=I.sha(path),candidates=receipts))
    print(f'[orch] status report ready: {path}',flush=True)


def submit(config):
    import toolchain_env as TE
    cfg,out=context(config);out.mkdir(parents=True,exist_ok=True)
    record=out/'jobs.json';jobs=I.read(record) if record.exists() else {}
    def add(key,stage,number=None,after=(),mem=2,threads=2,gpu='none'):
        if key in jobs:return jobs[key]
        argv=[str(cfg.get('python_executable') or TE.venv_python()),'-u',str(Path(__file__)),stage,str(config.resolve())]
        if number is not None:argv.append(str(number))
        jobs[key]=I.api('jobs',dict(name=f'{cfg["scroll"]} c21 leave-one-out: {key}',owner='ink-refresh',argv=argv,cwd=str(ROOT),
            env=dict(OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',
                     RV2A_LABEL_WORKERS='1',RV2A_GPU_FRACTION='0',PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT/'python/src'),
                     **({'RV2A_CONFIG':str(ROOT/cfg['reader_config'])} if cfg.get('reader_config') else {})),
            resources=dict(mem_gb=mem,threads=threads,gpu=gpu,gpu_lock=gpu!='none'),mem_cap=False,
            priority=cfg.get('priority',9),after=list(after),on_reboot='requeue',
            tags=['ink-refresh',cfg['scroll'],'c21','submission-loo'],submit_key=f'c21-loo:{cfg["output"]}:{key}'))['id']
        write(record,jobs);return jobs[key]
    freeze_job=add('freeze','freeze',after=cfg.get('after',[]),mem=16,threads=2)
    previous=add('replay','replay',after=[freeze_job],mem=cfg.get('replay_mem_gb',96),threads=cfg.get('threads',8))
    figures=[]
    for n in range(1,len(cfg['candidates'])+1):
        previous=add(f'prepare:{n}','prepare',n,after=[previous],mem=cfg.get('prepare_mem_gb',64),threads=cfg.get('threads',8))
        train=add(f'compute:{n}','compute',n,after=[previous],mem=cfg.get('train_mem_gb',112),threads=cfg.get('threads',8),gpu=cfg.get('gpu','any'))
        figures.append(add(f'beauty:{n}','beauty',n,after=[train],mem=16,threads=2))
    add('report','report',after=figures,mem=2,threads=1)
    print(json.dumps(jobs),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage'); p.add_argument('config', type=Path); p.add_argument('number', type=int, nargs='?')
    a = p.parse_args()
    if a.stage not in ('submit', 'report') and not os.environ.get('ORCH_JOB_ID'):
        raise RuntimeError('Run substantial stages through the orchestrator')
    if a.stage in ('freeze', 'replay'): globals()[a.stage](a.config)
    elif a.stage in ('prepare', 'compute', 'beauty'): globals()[a.stage](a.config, a.number)
    elif a.stage in ('submit', 'report'): globals()[a.stage](a.config)
    else: raise ValueError(a.stage)


if __name__ == '__main__':
    main()
