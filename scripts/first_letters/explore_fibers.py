"""Fiber alignment stages for annotator revisions; native tools own all geometry."""
from pathlib import Path
import os
import shutil

import engine_audit as EA
import toolchain_env as TE

OPERATIONS = ('align', 'align-closeup')
# What an unguarded fibre alignment may do to its seed (check_reframe; 2026-10-21, the user: "fix the unblock of the
# other scrolls"), as fractions of the faces: folds it introduced (orientation changes and collapsed faces), and faces it
# stretched beyond the seed's own band or +-25% (fiber_preservation.compare). Measured on 51 close-ups
# (D:/vesuvius/experiments/2026-10-21_closeup_fibre_alignment/introduced_folds.csv): every alignment that completed
# before 10-18 (PHerc0306B, 1203, 0211, 0483A) introduced 0.002-0.098% folds and stretched 1-11%; the PHerc0800 and
# low-angle PHerc0358 refusals 0.02-0.07% / 3-12%; the PHerc0358 alignments that tore their pages (fibres 29-39 deg off
# the rows) 0.17-0.59% / 25-62%.
REFRAME_MAX_INTRODUCED_FOLDS = 0.002
REFRAME_MAX_STRETCHED = 0.15


class ReframeRefused(ValueError):
    """check_reframe's geometric refusal: the alignment would fold, stretch or reorient its source. Unreadable reports and
    meshes stay plain errors, so a caller that degrades on a refusal (closeup_fibers' post-completion realignment) never
    mistakes a broken run for one."""


def freeze(context):
    """Resolve and check dependencies before accepting a revision, then retain their identities."""
    import json
    config = TE.config_file('configs/annotator/fibers.json', 'ANNOTATOR_FIBERS_CONFIG')
    cfg = json.loads(config.read_text(encoding='utf-8'))
    for key in ('runtime', 'dependencies', 'checkpoint'):
        if not cfg.get(key):
            if key == 'dependencies':
                continue
            raise ValueError(f'Fiber alignment needs {key} in {config}.')
        cfg[key] = str(TE.local_path(cfg[key]).resolve())
        if not Path(cfg[key]).exists():
            raise ValueError(f'Fiber alignment {key} is missing: {cfg[key]} (configure {config}).')
    cfg.pop('_doc', None)
    cfg['checkpoint_sha256'] = EA.Hasher().sha(Path(cfg['checkpoint']))
    raw = TE.local_path(context['raw']).resolve()
    if not (raw/'.zarray').exists():
        raw = raw/'0'
    if not (raw/'.zarray').exists():
        raise ValueError(f'Fiber alignment needs the local raw volume: {raw}')
    cfg['zarr'] = str(raw)
    cfg['tools'] = {role: EA.resolve(role) for role in ('fiber_flatten', 'fiber_closeup', 'tifxyz', 'closeup_strip_turn')}
    if context.get('native_completed_alignment') is not None:
        import closeup_native_alignment as native
        cfg[native.KEY] = native.capture(context, cfg)
    return cfg


def tool(config, role):
    entry = config['tools'][role]
    if EA.Hasher().sha(Path(entry['path'])) != entry['sha256']:
        raise ValueError(f'{role} changed after this alignment was requested. Start a new revision.')
    return entry['path']


def check_reframe(stem):
    """Refuse folded native output before it becomes the next published surface."""
    import json
    path = Path(str(stem)+'_surface_report.json')
    report = json.loads(path.read_text(encoding='utf-8'))
    orientation=report.get('orientation_guard') or {}
    metric=report.get('metric_guard') or {}
    if orientation.get('whole_path_certified') and metric.get('endpoint_certified'):
        if metric.get('reference')!='original_world_triangles' or metric.get('failed_faces_after')!=0:
            raise ReframeRefused(f'Fiber alignment failed its original-face physical checks. See {path}')
        # Guarded engines preserve EACH source face's orientation. The total
        # minority-sign count is not the count of inversions introduced by
        # alignment. Verify the actual saved meshes before accepting this case.
        from fiber_preservation import compare
        audit=compare(str(report['surface_source'])+'_surface.vmesh',str(stem)+'_surface.vmesh')
        if not audit['passed']:
            raise ReframeRefused(f'Fiber alignment changed source orientation or physical metric; preserved source retained. See {path}: {audit}')
        # A release that retained only a translation of the rigid baseline
        # could formerly claim success without measuring any retained fit.
        fit=report.get('metric_fit') or {}
        if orientation.get('relaxed_nodes',0) and not (report.get('direction_fit') or {}).get('enabled'):
            before=fit.get('target_error_before',0);after=fit.get('target_error_after',before)
            if not before>0 or not after<=.99*before:
                raise ReframeRefused(f'Fiber alignment discarded its nonrigid fit; preserved source retained. See {path}')
        proof=Path(str(stem)+'_source_preservation.json')
        proof.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
        return dict(report,source_preservation=audit)
    if report.get('faces_flipped') != 0:
        # An unguarded engine's total includes the seed's own folds (2026-10-21: all 99 reframes on record had 213 or
        # more, so "zero" refused every fibre close-up since 10-18, 0 of 24). Judge what the alignment did to its seed.
        if not report.get('surface_source'):
            raise ReframeRefused(f'Fiber alignment contains folded triangles; preserved source retained. See {path}')
        from fiber_preservation import compare
        audit=compare(str(report['surface_source'])+'_surface.vmesh',str(stem)+'_surface.vmesh')
        faces=max(1,audit['faces'])
        folds=(audit['orientation_changes']+audit['collapsed_faces'])/faces
        stretched=audit['metric_preservation_failures']/faces
        if folds>REFRAME_MAX_INTRODUCED_FOLDS or stretched>REFRAME_MAX_STRETCHED:
            raise ReframeRefused(f'Fiber alignment folded {100*folds:.3f}% of the faces (at most {100*REFRAME_MAX_INTRODUCED_FOLDS:g}%) '
                             f'and stretched {100*stretched:.2f}% beyond the seed (at most {100*REFRAME_MAX_STRETCHED:g}%); '
                             f'preserved source retained. See {path}: {audit}')
        proof=Path(str(stem)+'_source_preservation.json')
        proof.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
        return dict(report,source_preservation=audit)
    return report


def field(e, sid, rev):
    from explore import ROOT, PY, read, write, digest, signature
    rd = e.revision(sid, rev); req = read(rd/'request.json'); cfg = req['fiber']
    parent = read(e.revision(sid, req['parent'])/'pack.json')
    segment = Path(parent['segment'])
    # Older close-ups need an exact native grid check. Correct metadata belongs to
    # this revision; the annotated source and its coordinate files stay immutable.
    meta = e.grid_metadata(sid, rev, segment, parent['surface'])
    if 'uv_origin' not in read(segment/'meta.json'):
        dest = rd/'fiber/input'; dest.mkdir(parents=True, exist_ok=True)
        for name in ('x.tif', 'y.tif', 'z.tif'):
            if not (dest/name).exists():
                try:
                    os.link(segment/name, dest/name)
                except OSError:
                    shutil.copy2(segment/name, dest/name)
        meta['uv_origin'] = meta.get('uv_origin', meta.get('uv_min'))
        write(dest/'meta.json', meta)
        segment = dest
    if EA.Hasher().sha(Path(cfg['checkpoint'])) != cfg['checkpoint_sha256']:
        raise ValueError('Fiber checkpoint changed after this alignment was requested.')
    driver = ROOT/'scripts/first_letters/fiber_field_infer.py'
    identity = dict(raw=signature(Path(cfg['zarr'])/'.zarray'), checkpoint=cfg['checkpoint_sha256'],
                    runtime=cfg['runtime'], dependencies=cfg.get('dependencies'), driver=signature(driver))
    # A session has one geometry operation at a time. Reuse its already inferred
    # chunks across alignments; new surface chunks are added by the resumable driver.
    cache = e.directory(sid)/'fiber_fields'/digest(identity)[:24]
    job = dict(cfg, out=str(cache), near_tifxyz=str(segment), near_vox=16)
    job.pop('tools')
    write(rd/'fiber/field.json', job)
    e.command([PY, driver, rd/'fiber/field.json'], rd, 'fiber_field')


def align(e, sid, rev):
    from explore import read, write
    rd = e.revision(sid, rev); cfg = read(rd/'request.json')['fiber']
    field_job = read(rd/'fiber/field.json')
    job = dict(seg=field_job['near_tifxyz'], fibers=field_job['out'], out=str(rd/'fiber'), uuid='aligned')
    write(rd/'fiber/flatten.json', job)
    e.command([tool(cfg, 'fiber_flatten'), rd/'fiber/flatten.json'], rd, 'fiber_align')


def reframe(e, sid, rev):
    from explore import read, write
    rd = e.revision(sid, rev); s = e.state(sid); ctx = s['context']; plan = read(rd/'plan.json')
    folder = rd/'grow0'; folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(id='surface0', out_dir=str(folder), layout=ctx['layout'], raw=ctx['raw'],
               axis=plan.get('axis', ctx['axis']), voxel_um=ctx['voxel_um'],
               z_top_to_bottom=ctx['z_top_to_bottom'], seed_box=s['seed_box'], grow_px=0,
               complete_gaps=False, surface_source=plan['source'])
    path = folder/'surface0.json'; write(path, cfg)
    e.command([tool(read(rd/'request.json')['fiber'], 'fiber_closeup'), path, '--reuv', rd/'fiber'],
              rd, 'fiber_reframe')
    check_reframe(folder/'surface0')
    write(rd/'surface.json', dict(stem=str(folder/'surface0'), pass_=0, config=str(path), axis=cfg['axis']))


def final_stage(e, sid, rev, step):
    """Realign the completed close-up; the final native re-UV keeps its 3-D surface intact."""
    from explore import ROOT, PY, read, write
    rd = e.revision(sid, rev)
    req = read(rd/'request.json')
    if req['operation'] != 'align-closeup':
        raise ValueError('Only align-closeup has post-completion alignment.')
    cfg = req['fiber']
    final = rd/'fiber_final'
    record = final/'source.json'
    if not record.exists():
        if step != 'seed':
            raise ValueError('Preserve the completed surface before realigning it.')
        write(record, read(rd/'surface.json'))
    source = read(record)
    name = 'fiber_final_' + step
    if step == 'seed':
        e.command([tool(cfg, 'tifxyz'), source['stem']+'_surface.vmesh', final/'input',
                   '--prefix', 'seed', '--top', '1', '--min-area', '100', '--native-grid', '--canvas'], rd, name)
    elif step == 'field':
        if EA.Hasher().sha(Path(cfg['checkpoint'])) != cfg['checkpoint_sha256']:
            raise ValueError('Fiber checkpoint changed after this alignment was requested.')
        job = dict(read(rd/'fiber/field.json'), near_tifxyz=str(final/'input/seed_p000'))
        write(final/'field.json', job)
        e.command([PY, ROOT/'scripts/first_letters/fiber_field_infer.py', final/'field.json'], rd, name)
    elif step == 'align':
        job = dict(seg=str(final/'input/seed_p000'), fibers=read(rd/'fiber/field.json')['out'],
                   out=str(final/'aligned'), uuid='aligned')
        write(final/'flatten.json', job)
        e.command([tool(cfg, 'fiber_flatten'), final/'flatten.json'], rd, name)
    elif step == 'reframe':
        number = int(source['pass_']) + 1
        folder = rd/f'grow{number}'
        job = dict(read(source['config']), id=f'surface{number}', out_dir=str(folder),
                   surface_source=source['stem'], complete_gaps=False)
        path = folder/f'surface{number}.json'
        write(path, job)
        e.command([tool(cfg, 'fiber_closeup'), path, '--reuv', final/'aligned'], rd, name)
        check_reframe(folder/f'surface{number}')
        write(rd/'surface.json', dict(stem=str(folder/f'surface{number}'), pass_=number, config=str(path),
                                     axis=source['axis'], post_completion_alignment=dict(source=source)))
    else:
        raise ValueError(f'Unknown final alignment stage: {step}')
