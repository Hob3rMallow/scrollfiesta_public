"""Hold every displayed candidate surface out of a refresh, across all strips.

The full close-up mask defines the 3-D target, never the submission rectangle.
Packed fragments are also removed directly, including their plane buffer. Distances
are exact and cached by geometry; labels/classes always come from this round.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import ink_label_data as LD

from workspace_lock import write_json_atomic as write

SCOPE = 'all_candidate_sheets'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def packed_rectangles(regions, candidates):
    """Whole packed fragments, even when the drawn candidate is a smaller crop."""
    result = {}
    ids = {c['closeup'] for c in candidates}
    for reg in regions:
        rects = [f['crop'] for f in reg['fragments'] if f.get('closeup') in ids]
        rects += [r for c in candidates if c['region'] == reg['name'] for r in c['crop_rects']]
        if rects:
            result[reg['name']] = sorted({tuple(map(int, r)) for r in rects})
    return result


def full_surface(candidate):
    """All valid pixels of the very same surface beauty() displays, without subsampling."""
    import tifffile
    import proximity_cache as PC
    seg = Path(candidate['source']['seg'])
    inputs = {str(seg / f'{a}.tif'): candidate['inputs'][str(seg / f'{a}.tif')]
              for a in ('mask', 'x', 'y', 'z')}
    for path, checksum in inputs.items():
        if PC.sha(path) != checksum:
            raise ValueError(f'Candidate surface changed: {path}')
    valid = tifffile.imread(seg / 'mask.tif') > 0
    surface = np.empty((int(valid.sum()), 3), np.float32)
    for i, axis in enumerate(('z', 'y', 'x')):
        values = tifffile.imread(seg / f'{axis}.tif')
        if values.shape != valid.shape:
            raise ValueError('Candidate coordinate and mask dimensions differ')
        surface[:, i] = values[valid]
    if not len(surface) or not np.isfinite(surface).all():
        raise ValueError('Candidate has no complete finite surface')
    extra = []
    for previous in candidate.get('additional_holdout_surfaces', []):
        points, identity = full_surface(dict(candidate, **previous, additional_holdout_surfaces=[]))
        extra.append(identity); inputs.update(identity['inputs'])
        surface = np.concatenate((surface,points))
    return surface, dict(n=candidate['n'], id=candidate['id'], closeup=candidate['closeup'],
                         region=candidate['region'], canvas=[0, 0, valid.shape[1], valid.shape[0]],
                         surface_points=len(surface), inputs=inputs, additional_surfaces=extra)


def remove_indices(labels, indices):
    counts = dict(ink=int(LD.values(labels,'pos',indices).sum()),
                  background=int(LD.values(labels,'neg',indices).sum()))
    slots=np.searchsorted(labels['indices'],indices) if 'indices' in labels else indices
    labels['pos'].flat[slots] = False
    labels['neg'].flat[slots] = False
    return counts


def in_rectangles(indices, shape, rectangles, margin):
    """Exact grown-box membership on labelled pixels, including half-open edges."""
    y,x=np.divmod(indices,shape[1]);result=np.zeros(len(indices),bool)
    for x0,y0,x1,y1 in rectangles:
        result |= (x>=max(0,x0-margin))&(x<min(shape[1],x1+margin)) & \
                  (y>=max(0,y0-margin))&(y<min(shape[0],y1+margin))
    return result


def replay_labels(run, manifest, frozen):
    """The larger label-replay allocation ends before the smaller holdout job starts."""
    import proximity_cache as PC
    import readerv2_annotate as A
    from pipeline_progress import now
    folder = run / 'labels_replayed'
    receipt = folder / 'complete.json'
    if receipt.exists():
        for path, checksum in read(receipt)['files'].items():
            if PC.sha(path) != checksum:
                raise ValueError(f'Replayed label input changed: {path}')
        return read(folder / 'labels.json')
    A.set_status(run, 'labels', only_scroll=manifest['config']['scroll'], round='full candidate sheets hold-out')
    # The c21 runner accepts sparse labels throughout. Older submission scorers
    # still index dense rasters, so preserve their format unless they opt in.
    compact = manifest['config'].get('compact_labels', manifest.get('schema') == 'c21-submission-loo-v1')
    summary = A.build_labels(frozen, run, manifest['config']['scroll'], compact=compact)
    folder.mkdir(exist_ok=True)
    paths = list(run.glob('labels_*.npz')) + [run / 'labels.json']
    for path in paths:
        shutil.copy2(path, folder / path.name)
    write(receipt, dict(completed_utc=now(), files={str(folder / p.name): PC.sha(folder / p.name) for p in paths}))
    return summary


def prepare(run, manifest, frozen):
    import fl_ship as S
    import fl_submission as FS
    import proximity_cache as PC
    import bounded_holdout as BH
    import surface_snapshot as SS
    import readerv2_annotate as A
    from holdout_cert import grown_box
    from pipeline_progress import now

    started = time.monotonic()
    config = manifest['config']
    sh = S.Ship(run / 'refresh/ship.json')
    candidates = sorted(manifest['candidates'], key=lambda c: c['n'])
    if not candidates or len({c['n'] for c in candidates}) != len(candidates):
        raise ValueError('The full-sheet holdout needs distinct frozen candidates')
    vox = float(config['proximity_vox'])
    if vox <= 0:
        raise ValueError('The full-sheet holdout requires a positive 3-D buffer')
    regs = {r['name']: r for r in A.ws_regions(frozen)}
    rects = packed_rectangles(regs.values(), candidates)
    hold = run / 'holdout'
    hold.mkdir(exist_ok=True)
    write(run / 'recipe.json', dict(recipe=A.recipe(frozen), anchor_weight=A.RECIPES[A.recipe(frozen)],
          pinned_utc=now(), only_scroll=sh.scroll, round='all displayed candidate sheets held out'))
    if config.get('split_prepare') and not (run / 'labels_replayed/complete.json').exists():
        raise RuntimeError('The separately scheduled label replay has not completed')
    summary = replay_labels(run, manifest, frozen)

    surfaces, identities, unique = [], [], {}
    for candidate in candidates:
        seg = Path(candidate['source']['seg'])
        surface_key = tuple(candidate['inputs'][str(seg / f'{a}.tif')] for a in ('mask', 'x', 'y', 'z'))
        surface_key += tuple(sorted(h for p in candidate.get('additional_holdout_surfaces', []) for h in p['inputs'].values()))
        if surface_key in unique:
            identity = dict(unique[surface_key], n=candidate['n'], id=candidate['id'],
                            closeup=candidate['closeup'], region=candidate['region'])
        else:
            points, identity = full_surface(candidate)
            identity['surface_ref'] = candidate['n']
            unique[surface_key] = identity
            surfaces.append(points)
        identities.append(identity)
        sh.log(f'cand{candidate["n"]}: hold out the entire {identity["canvas"]} canvas, '
               f'{identity["surface_points"]:,} surface pixels (surface {identity["surface_ref"]})')
    query = BH.Proximity(np.concatenate(surfaces), vox,
                         workers=int(os.environ.get('OMP_NUM_THREADS', '8')))
    del points, surfaces
    plan = dict(scope=SCOPE, candidates=identities, rectangles=rects, plane_px=sh.plane_px,
                proximity_vox=vox, surface=query.identity, created_utc=now(),
                rule='All valid pixels of every full displayed close-up; whole packed fragments + plane buffer; '
                     'all labels on any strip within the 3-D buffer. Unlocated labels are excluded conservatively.')
    write(hold / 'plan.json', plan)
    cache_dir = Path(manifest['workspace']) / 'audit/proximity_cache'
    lookups, held, timings = {}, {}, {}
    for name, replay in summary['regions'].items():
        if not name.startswith(sh.lines):
            raise ValueError(f'Unexpected training region outside {sh.lines}: {name}')
        if replay.get('empty'):
            continue
        # One strip in RAM at a time, instead of holding every strip's arrays throughout.
        t = time.monotonic()
        with np.load(run / 'labels_replayed' / f'labels_{name}.npz') as archive:
            labels = dict(archive)
        eligible=LD.indices(labels);shape=LD.shape(labels)
        direct = eligible[in_rectangles(eligible,shape,rects.get(name,[]),sh.plane_px)]
        direct_counts = remove_indices(labels, direct)
        reg = regs[name]
        if reg.get('layers_report'):
            oc, geometry = SS.snapshot(reg, cache_dir, S.ROOT, FS.__file__)
        else:
            oc = dict(sheet_tifxyz=sh.C['loo']['sheet_tifxyz'])
            geometry = PC.surface_identity(oc, S.ROOT)
            geometry['lookup_sha256'] = PC.sha(FS.__file__)
        key = json.dumps(oc, sort_keys=True)
        if key not in lookups:
            lookup, how = FS.surface_lookup(oc)
            lookups[key] = lookup, how, geometry
        lookup, how, geometry = lookups[key]

        def validate_geometry():
            if reg.get('layers_report'):
                _, current = SS.snapshot(reg, cache_dir, S.ROOT, FS.__file__)
            else:
                current = PC.surface_identity(oc, S.ROOT)
                current['lookup_sha256'] = PC.sha(FS.__file__)
            if current != geometry:
                raise RuntimeError('Training surface changed during the holdout')

        sh.log(f'{name}: checking remaining labels against all full candidate sheets')
        labelled = LD.indices(labels)
        if reg.get('layers_report'):
            SS.reuse_equivalent_cache(query, reg, shape, geometry, cache_dir)
        near, distance, stats = query.query_indices(reg, labelled, shape, lookup, cache_dir=cache_dir,
                                            geometry=geometry, validate_geometry=validate_geometry)
        unknown = np.empty(0, np.int64)
        if stats['located'] != stats['pixels']:
            # The cache records NaN for an unlocated pixel. Such a label cannot be certified safe.
            cached = np.load(cache_dir / (stats['key'] + '.npy'), mmap_mode='r', allow_pickle=False)
            indices = labelled
            positions = np.searchsorted(cached['idx'], indices)
            unknown = indices[np.isnan(cached['distance'][positions])]
            del cached, indices, positions
        del labelled
        physical = np.union1d(near, unknown)
        physical_counts = remove_indices(labels, physical)
        indices = np.union1d(direct, physical)
        totals = {k: direct_counts[k] + physical_counts[k] for k in direct_counts}
        held[name] = dict(**totals, direct=direct_counts, proximity=physical_counts,
                          unlocated_excluded=len(unknown), pixels=len(indices),
                          min_remaining_vox=float(distance) if np.isfinite(distance) else None,
                          remaining_distance_lower_bound_vox=vox,
                          cache=stats, located_through=how)
        A.save_npz(hold / f'excluded_{name}.npz', idx=indices)
        A.save_npz(run / f'labels_{name}.npz', **labels)
        timings[name] = round(time.monotonic() - t, 3)
        sh.log(f'{name}: held {totals["ink"]:,} ink + {totals["background"]:,} background; '
               f'{stats["reused"]:,} reused, {stats["queried"]:,} queried; {timings[name]:.1f}s')
        del labels, direct, near, physical, indices
    summary['leave_one_out'] = dict(scope=SCOPE, candidates=[c['n'] for c in candidates],
                                    plan=str(hold / 'plan.json'), held=held)
    write(run / 'labels.json', summary)
    certificate = certify(run, expected=candidates)
    if not certificate['ok']:
        raise RuntimeError('Full-sheet holdout certificate failed; training refused')
    write(hold / 'timing.json', dict(seconds=round(time.monotonic() - started, 3), per_region=timings,
                                    queried=sum(v['cache']['queried'] for v in held.values()),
                                    reused=sum(v['cache']['reused'] for v in held.values())))
    sh.log(f'All {len(candidates)} full candidate sheets certified in {time.monotonic() - started:.1f}s')


def certify(run, *, expected=None, save=True):
    """Check final training arrays, counts and saved exclusions without repeating the 3-D lookup."""
    from holdout_cert import grown_box
    from pipeline_progress import now
    run = Path(run)
    summary = read(run / 'labels.json')
    exclusion = summary['leave_one_out']
    plan = read(exclusion['plan'])
    checks = []

    def check(name, ok, **details):
        checks.append(dict(check=name, ok=bool(ok), **details))

    numbers = [c['n'] for c in plan['candidates']]
    check('all displayed candidates use full-sheet holdout',
          exclusion.get('scope') == plan.get('scope') == SCOPE and
          numbers == exclusion['candidates'] and bool(numbers) and len(set(numbers)) == len(numbers))
    if expected is not None:
        check('candidate identities match the frozen beauty inputs',
              [(c['n'], c['id'], c['closeup']) for c in plan['candidates']] ==
              [(c['n'], c['id'], c['closeup']) for c in sorted(expected, key=lambda c: c['n'])] and
              all(all(c['inputs'].get(p) == checksum for p, checksum in item['inputs'].items())
                  for item, c in zip(plan['candidates'], sorted(expected, key=lambda c: c['n']))))
    check('the complete valid surface was included without subsampling',
          sum(c['surface_points'] for c in plan['candidates'] if c.get('surface_ref', c['n']) == c['n'])
          == plan['surface']['shape'][0] and
          all(c['canvas'][:2] == [0, 0] and c['surface_points'] > 0 for c in plan['candidates']))
    for name, replay in summary['regions'].items():
        if replay.get('empty'):
            continue
        path = run / f'labels_{name}.npz'
        index_path = run / 'holdout' / f'excluded_{name}.npz'
        if not path.exists() or not index_path.exists() or name not in exclusion['held']:
            check('every replayed strip has certified arrays and exclusions', False, region=name)
            continue
        with np.load(path) as archive, np.load(index_path) as held_archive:
            lab=dict(archive);pos,neg,indices=lab['pos'],lab['neg'],held_archive['idx']
        h = exclusion['held'][name]
        shape=LD.shape(lab);active=LD.indices(lab)
        check('no label inside any full packed candidate fragment and buffer',
              not in_rectangles(active,shape,plan['rectangles'].get(name,[]),plan['plane_px']).any(),region=name)
        valid_indices = (indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer) and
                         bool(((indices >= 0) & (indices < shape[0]*shape[1])).all()) and
                         (len(indices) < 2 or bool((indices[1:] > indices[:-1]).all())))
        if 'indices' in lab:valid_indices &= bool(np.isin(indices,lab['indices']).all())
        check('all recorded excluded pixels are absent from training', valid_indices and
              not LD.values(lab,'pos',indices).any() and not LD.values(lab,'neg',indices).any(),region=name)
        check('only the recorded labels were removed',
              int(pos.sum()) + h['ink'] == replay['ink_px'] and
              int(neg.sum()) + h['background'] == replay['background_px'] and
              len(indices) == h['pixels'] == h['ink'] + h['background'], region=name,
              held_ink=h['ink'], held_background=h['background'])
        check('no remaining located label within the full-sheet 3-D buffer',
              h['min_remaining_vox'] is None or h['min_remaining_vox'] >= plan['proximity_vox'], region=name)
        check('unlocated labels were conservatively excluded',
              h['cache']['pixels'] - h['cache']['located'] == h['unlocated_excluded'], region=name)
    result = dict(ok=all(c['ok'] for c in checks), scope=SCOPE, candidates=numbers,
                  created_utc=now(), plan=exclusion['plan'], checks=checks)
    if save:
        write(run / 'holdout_certificate.json', result)
    return result
