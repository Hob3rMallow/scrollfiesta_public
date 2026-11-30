"""Quadribbon repairs use the ordinary close-up draft, render and review lifecycle."""
import datetime
import math
from pathlib import Path
import shutil
import uuid

import tifffile
import explore_repair as native


def selection(reg, cid, patch, rect, width, height, *, on_line=False):
    """Saved preview crop coordinates -> the original native render rectangle."""
    if (not rect or len(rect)!=4 or not all(math.isfinite(v) for v in rect) or
            not (0<=rect[0]<rect[2]<=reg['width'] and 0<=rect[1]<rect[3]<=reg['height'])):
        raise ValueError('Select an area inside this close-up.')
    if not on_line and reg.get('preview',{}).get('id')!=cid:
        raise ValueError('The selected view belongs to a different close-up. Reopen the result.')
    if not on_line and reg.get('pipeline_preview',{}).get('kind')=='ct':
        if (reg['width'],reg['height'])!=(width,height):
            raise ValueError('The close-up render dimensions changed. Reopen the result.')
        return list(rect)
    boxes=[]
    for f in reg.get('fragments',[]):
        a,b,c,d=f['crop'];x0,y0,x1,y1=max(a,rect[0]),max(b,rect[1]),min(c,rect[2]),min(d,rect[3])
        if x1<=x0 or y1<=y0: continue
        if f.get('closeup')!=cid:
            if on_line:
                raise ValueError('Select an area within one completed close-up to repair it.')
            continue
        sx=f['source'][0]-patch['source'][0]+patch['window_canvas'][0]-a
        sy=f['source'][1]-patch['source'][1]+patch['window_canvas'][1]-b
        box=[x0+sx,y0+sy,x1+sx,y1+sy]
        turn=patch.get('flip') or ('rot180' if patch.get('rot180') else None)   # closeup_splice.patch_turn
        if turn in ('rot180','flip_lr'): box=[width-box[2],box[1],width-box[0],box[3]]
        if turn in ('rot180','flip_ud'): box=[box[0],height-box[3],box[2],height-box[1]]
        # Accepted strips may pad a render beyond its actual raster bounds.
        # Padding contains no source mesh; keep only the selected source pixels.
        box=[max(0,box[0]),max(0,box[1]),min(width,box[2]),min(height,box[3])]
        if box[0]<box[2] and box[1]<box[3]: boxes.append(box)
    if not boxes:
        raise ValueError('The selected area contains no papyrus from this close-up.')
    result=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    if not (0<=result[0]<result[2]<=width and 0<=result[1]<result[3]<=height):
        raise ValueError('The preview no longer matches its source render. Reopen the result.')
    return result


def region(cu, name):
    entries=cu.H.read(cu.ws()/'workspace.json')['regions']
    entry=next((r for r in entries if r['name']==name),None)
    if entry is None: raise ValueError('The selected view is no longer in the workspace. Reopen the result.')
    path=cu.ws()/entry['dir']/'region.json'
    return dict(cu.H.read(path),dir=str(path.parent))


def request_region(cu, region_name, rect, submit=True, hold_stage=False):
    """Route the New close-up repair action to the mesh actually shown in its box."""
    reg=region(cu,region_name)
    cid=reg.get('preview',{}).get('id')
    if not cid:
        owners={f.get('closeup') for f in reg.get('fragments',[]) if
                max(rect[0],f['crop'][0])<min(rect[2],f['crop'][2]) and
                max(rect[1],f['crop'][1])<min(rect[3],f['crop'][3])}
        if len(owners)!=1 or None in owners:
            raise ValueError('Select an area within one completed close-up to repair it. '
                             'For original assembly pieces, create a close-up first.')
        cid=owners.pop()
    return request(cu,cid,region_name,rect,submit=submit,hold_stage=hold_stage)


def request(cu, cid, region_name, rect, submit=True, hold_stage=False):
    parent=cu.H.read(cu.cdir(cid)/'request.json');state=cu.state(cid)
    if state.get('state') not in ('staged','accepted') or (state.get('improve') or {}).get('running'):
        raise ValueError('Wait for a completed close-up before repairing it.')
    on_line=region_name==parent['line'] and state.get('state')=='accepted'
    if not on_line and region_name not in (state.get('preview'),state.get('draft_preview')):
        raise ValueError('This is not the current close-up view. Reopen the result.')
    # Provisional CT packs are stored beside their request, not necessarily in regions/.
    reg=region(cu,region_name)
    _,sub,name,_=cu.closeup_outputs(cid);segment=sub/'mesh'/(name+'_p000')
    meta=cu.H.read(segment/'meta.json')
    with tifffile.TiffFile(segment/'z.tif') as image: height,width=image.series[0].shape
    box=selection(reg,cid,state.get('patch') or {},rect,width,height,on_line=on_line)
    summary=cu.H.read(cu.OUT/cu.best_area(cid)/(cu.best_area(cid)+'_closeup_summary.json'))
    stem=str(Path(summary['final_dir'])/summary['final_stem'])
    frozen=native.freeze(dict(surface=stem,uv_origin=meta['uv_origin'],uv_scale=meta['scale'],
                             region=dict(width=width,height=height)),box)
    frozen.update(parent_closeup=cid,before_region=reg,selection_region=region_name,selection_rect=list(rect),
                  source_raster=native.geometry_snapshot(stem,segment))
    identity=dict(operation='repair',parent=cid,source=frozen)
    with cu.locked(cu.ws()/'closeups/request.lock',timeout=cu.REQUEST_LOCK_WAIT_S):
        for path in (cu.ws()/'closeups').glob('cu*/request.json'):
            old=cu.H.read(path)
            if (old.get('request_identity')==identity and (path.parent/'state.json').is_file() and
                    cu.state(old['id']).get('state') not in ('failed','cancelled','discarded','accepted')):
                return old['id']
        child='cu'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
        req=dict(parent,id=child,created_utc=cu.H.now(),operation='repair',regenerated_from=cid,
                 repair=frozen,request_identity=identity,grow_mm=0)
        for key in ('fiber','post_closeup_alignment','post_alignment_source','completion_source','reevaluation'):
            req.pop(key,None)
        cu.write_json(cu.cdir(child)/'request.json',req)
        for name in ('source_region.json','source_valid.png','source_valid.tif'):
            path=cu.cdir(cid)/name
            if path.is_file(): shutil.copyfile(path,cu.cdir(child)/name)
        cfg=cu.H.read(cu.squares_config(cid))
        cfg.pop('fiber',None)
        cfg.update(out=str(cu.OUT),repair=frozen,annotation_canvas=True,areas=[dict(id=child,seed_box=req['seed_box'],candidates=[],
            why=f'Quadribbon repair of {cid}')])
        cu.write_json(cu.OUT/child/'closeup_config.json',cfg)
        cu.set_state(child,id=child,state='requested',line=req['line'],rect=req['rect'],drop_pieces=req['drop_pieces'],
                     piece_shares=req.get('piece_shares'),created_utc=req['created_utc'],operation='repair')
    cu.Progress(cu.cdir(child)/'progress.json',pixels=width*height).expect(
        [s for s,_,_ in cu.fibers.request_steps(req,cu.STEPS)],(cu.ws()/'closeups').glob('cu*/progress.json'))
    if submit:
        try: cu.submit_chain(child,req,hold_stage=hold_stage)
        except BaseException as exc:
            cu.set_state(child,state='failed',failed_step='quadribbon',error=str(exc));raise
    return child


def run(cu,cid):
    if cu.discarded(cid): return 0
    req=cu.H.read(cu.cdir(cid)/'request.json');frozen=req['repair']
    if req['operation']!='repair': raise ValueError('This request does not contain a Quadribbon repair.')
    cu.set_state(cid,state='quadribbon',step_started_utc=cu.H.now(),error=None,failed_step=None)
    snap=frozen['source_raster'];native.verify_geometry(snap,frozen['source'],snap['segment'])
    cfg=cu.H.read(cu.squares_config(cid));rd=cu.OUT/cid
    def command(args,folder,label): cu.run_logged(args,folder/(label+'.log'),cwd=cu.ROOT)
    native.run_native(rd,frozen,cfg,req['seed_box'],cfg['axis'],command)
    surface=cu.H.read(rd/'surface.json');stem=Path(surface['stem'])
    cu.write_json(rd/(cid+'_closeup_summary.json'),dict(area=cid,operation='repair',final_dir=str(stem.parent),
        final_stem=stem.name,seed_box=req['seed_box'],passes=[],source_relative_report=surface['source_relative_report']))
    return 0


def freeze_render(cu,cid):
    frozen=cu.H.read(cu.cdir(cid)/'request.json')['repair']
    receipt,_=native.checked_receipt(cu.OUT/cid,frozen)
    _,sub,name,_=cu.closeup_outputs(cid)
    if cu.H.read(sub/'mesh/export_engine.json')['sha256']!=frozen['tools']['tifxyz']['sha256']:
        raise ValueError('The repair raster used a different exporter than its frozen request.')
    cu.write_json(cu.OUT/cid/'repair_render.json',native.geometry_snapshot(receipt['surface']['stem'],sub/'mesh'/(name+'_p000')))


def audit(cu,cid):
    frozen=cu.H.read(cu.cdir(cid)/'request.json')['repair'];rd=cu.OUT/cid
    receipt,report=native.checked_receipt(rd,frozen)
    surface=receipt['surface'];summary=cu.H.read(rd/(cid+'_closeup_summary.json'))
    if str(Path(summary['final_dir'])/summary['final_stem'])!=surface['stem']:
        raise ValueError('The repair summary points to a different surface.')
    _,sub,name,_=cu.closeup_outputs(cid)
    native.verify_geometry(cu.H.read(rd/'repair_render.json'),surface['stem'],sub/'mesh'/(name+'_p000'))
    return dict(qualification='source_relative_local_repair',native_report=surface['source_relative_report'],
                core_faces=report['core_faces'],changed_faces=report['changed_faces'],scope=report['scope'])
