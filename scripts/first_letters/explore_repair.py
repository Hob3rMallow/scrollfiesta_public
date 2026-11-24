"""Native local flattening repair behind immutable annotator revisions."""
from pathlib import Path
import math
import shutil
import subprocess
import uuid

import engine_audit as EA


def freeze(parent, rect):
    if not rect or len(rect)!=4 or not all(math.isfinite(v) for v in rect):
        raise ValueError('Select a finite rectangle on the active canvas before repairing it.')
    region=parent['region']
    if not (0<=rect[0]<rect[2]<=region['width'] and 0<=rect[1]<rect[3]<=region['height']):
        raise ValueError('The repair selection is outside this revision. Select it again on the active canvas.')
    origin=parent['uv_origin']; scale=parent.get('uv_scale',[1,1])
    if len(origin)!=2 or len(scale)!=2 or not all(math.isfinite(v) for v in [*origin,*scale]) or min(scale)<=0:
        raise ValueError('The active canvas has invalid source-coordinate metadata.')
    stem=parent['surface']; files={}
    for suffix in ('_surface.vmesh','_surface_attr.u8','_surface_chart.i32','_surface_nrm.f32','_surface_f0.u8'):
        path=Path(stem+suffix)
        if not path.is_file():
            if suffix=='_surface_f0.u8': continue
            raise ValueError(f'Repair needs the preserved source companion: {path}')
        files[str(path)]=EA.Hasher().sha(path)
    return dict(source=stem,rect_uv=[rect[0]*scale[0]+origin[0],rect[1]*scale[1]+origin[1],
        rect[2]*scale[0]+origin[0],rect[3]*scale[1]+origin[1]],seconds=90,source_sha256=files,
        tools={role:EA.resolve(role) for role in ('quadribbon_repair','ink_closeup','tifxyz')})


def verify(frozen):
    for path,expected in frozen['source_sha256'].items():
        if EA.Hasher().sha(Path(path))!=expected:
            raise ValueError('The preserved repair source changed; start a new revision from the current canvas.')
    for role,record in frozen['tools'].items():
        if EA.Hasher().sha(Path(record['path']))!=record['sha256']:
            raise ValueError(f'The frozen {role} engine changed; start a new repair revision.')


def geometry_snapshot(stem, segment):
    """Identify an existing native mesh and raster without certifying their distortion."""
    source=Path(stem);segment=Path(segment)
    paths=[Path(str(source)+suffix) for suffix in
           ('_surface.vmesh','_surface_attr.u8','_surface_chart.i32','_surface_nrm.f32')]
    paths += [segment/name for name in ('x.tif','y.tif','z.tif','meta.json')]
    if (segment/'mask.tif').is_file(): paths.append(segment/'mask.tif')
    if any(not p.is_file() for p in paths):
        raise ValueError('A preserved source or raster file is missing; source snapshot refused.')
    return dict(source=str(source.resolve()),segment=str(segment.resolve()),
                files={str(p.resolve()):EA.Hasher().sha(p) for p in paths})


def verify_geometry(snapshot, stem, segment):
    if snapshot!=geometry_snapshot(stem,segment):
        raise ValueError('The preserved geometry or raster changed; original canvas retained.')


def checked_receipt(rd, frozen):
    from explore import read
    verify(frozen)
    receipt=read(rd/'repair_receipt.json')
    if receipt['request']!=frozen or any(EA.Hasher().sha(Path(p))!=h for p,h in receipt['output_sha256'].items()):
        raise ValueError('The saved repair output changed; original canvas retained.')
    surface=receipt['surface']; report_path=Path(surface['source_relative_report'])
    if str(report_path) not in receipt['output_sha256']:
        raise ValueError('The native repair report is missing from its output receipt.')
    report=read(report_path)
    check_report(report)
    return receipt,report


def check_report(report):
    if (report.get('schema')!='native-source-region-repair-v1' or report.get('status')!=0 or
        report.get('committed') is not True or report.get('contact_walk_complete') is not True or
        any(report.get(k)!=0 for k in ('metric_failures','nonpositive_faces','boundary_intersections',
                                     'outside_changed_faces','path_failures','overlap_pairs'))):
        raise ValueError('The selected area did not pass the native repair checks; original canvas retained.')


def freeze_render(explorer, sid, rev):
    from explore import read,write
    rd=explorer.revision(sid,rev); frozen=read(rd/'request.json')['repair']
    receipt,_=checked_receipt(rd,frozen); surface=receipt['surface']
    sub,_,segment=explorer.render_location(sid,rev)
    exported=read(sub/'mesh/export_engine.json')
    if exported['sha256']!=frozen['tools']['tifxyz']['sha256']:
        raise ValueError('The repair raster used a different exporter than the frozen request.')
    write(rd/'repair_render.json',geometry_snapshot(surface['stem'],segment))


def audit_scope(explorer, sid, rev):
    """Full native affected-face certificate plus the unchanged exported raster."""
    from explore import read
    rd=explorer.revision(sid,rev); frozen=read(rd/'request.json')['repair']
    receipt,report=checked_receipt(rd,frozen); surface=read(rd/'surface.json')
    if surface!=receipt['surface']:
        raise ValueError('Repair surface differs from its checked output receipt.')
    _,_,segment=explorer.render_location(sid,rev)
    verify_geometry(read(rd/'repair_render.json'),surface['stem'],segment)
    return dict(qualification='source_relative_local_repair',native_report=surface['source_relative_report'],
                core_faces=report['core_faces'],changed_faces=report['changed_faces'],
                scope=report['scope'])


def run(explorer,sid,rev):
    from explore import read,write
    rd=explorer.revision(sid,rev); req=read(rd/'request.json'); frozen=req['repair']
    state=explorer.state(sid); ctx=state['context']; axis=read(rd/'plan.json').get('axis',ctx['axis'])
    run_native(rd,frozen,ctx,state['seed_box'],axis,explorer.command)


def run_native(rd,frozen,ctx,seed_box,axis,command):
    """The shared native repair contract; callers own their request/review lifecycle."""
    from explore import read,write
    verify(frozen)
    receipt_path=rd/'repair_receipt.json'
    if receipt_path.is_file():
        receipt,_=checked_receipt(rd,frozen)
        write(rd/'surface.json',receipt['surface'])
        return
    # Unique attempt paths preserve a native interruption without overwriting
    # any previous mesh. Only the checked attempt enters surface.json.
    base=rd/'repairs'/uuid.uuid4().hex[:12]; folder=base/'grow0'; folder.mkdir(parents=True)
    stem=folder/'surface0'; mesh=Path(str(stem)+'_surface.vmesh')
    report_path=Path(str(mesh)+'.report.json')
    try:
        command([frozen['tools']['quadribbon_repair']['path'],'--repair-uv-region',
            frozen['source']+'_surface.vmesh',str(mesh),*map(str,frozen['rect_uv']),str(frozen['seconds'])],rd,'repair')
    except subprocess.CalledProcessError as exc:
        detail=read(report_path) if report_path.is_file() else {}
        reason=('Repair reached its time budget before passing the geometry checks.' if detail.get('time_limit') else
                'Repair could not satisfy the geometry checks for this area.')
        raise RuntimeError(reason+' Original canvas retained; details are in repair.log.') from exc
    report=read(report_path)
    check_report(report)
    verify(frozen)
    nv=report['source_vertices']; outputs=[mesh,report_path]
    # Coordinates change; original-world provenance and normals do not.
    for suffix,stride in (('_surface_attr.u8',1),('_surface_chart.i32',4),('_surface_nrm.f32',12),('_surface_f0.u8',1)):
        source=Path(frozen['source']+suffix)
        if str(source) not in frozen['source_sha256']: continue
        if source.stat().st_size!=nv*stride:
            raise ValueError(f'Source companion length does not match the checked mesh: {source}')
        target=Path(str(stem)+suffix);shutil.copyfile(source,target)
        if EA.Hasher().sha(target)!=frozen['source_sha256'][str(source)]:
            raise ValueError(f'Source companion changed during copy: {source}')
        outputs.append(target)
    # This is the native source-relative receipt, with no manufactured whole-
    # surface qualification. Its default UV translation is exactly zero.
    surface_report=Path(str(stem)+'_surface_report.json');shutil.copyfile(report_path,surface_report);outputs.append(surface_report)
    cfg=dict(id='surface0',out_dir=str(folder),layout=ctx['layout'],raw=ctx['raw'],axis=axis,
        voxel_um=ctx['voxel_um'],z_top_to_bottom=ctx['z_top_to_bottom'],seed_box=seed_box,
        grow_px=0,complete_gaps=False,seed_all_pieces=True)
    config=folder/'surface0.json';write(config,cfg);outputs.append(config)
    surface=dict(stem=str(stem),pass_=0,config=str(config),axis=axis,passes_dir=str(base),
                 local_repair=True,source_relative_report=str(report_path))
    receipt=dict(request=frozen,surface=surface,output_sha256={str(p):EA.Hasher().sha(p) for p in outputs})
    write(receipt_path,receipt);write(rd/'surface.json',surface)
