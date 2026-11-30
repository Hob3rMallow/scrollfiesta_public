"""Explicit reading turns of a checked close-up, before acceptance.

Only the presentation changes: the appended source block, world geometry, layer
order and request are immutable. Each turn publishes a separate preview. Labels
and maps follow exact source pixels; the preceding preview remains reopenable.
"""
from copy import deepcopy
import datetime
import json
import uuid

import numpy as np
from PIL import Image
import tifffile

import fragment_turn as FT
import label_port as LP
import line_stack as LS
from workspace_lock import locked


def plan(patch, current, degrees):
    if isinstance(degrees, bool) or int(degrees) not in (90, 180, 270):
        raise ValueError('Choose a clockwise turn of 90, 180 or 270 degrees')
    p = deepcopy(patch)
    turn = FT.compose(FT.turn_of(p), (int(degrees), False))
    if FT.is_identity(turn):
        p.pop('turn', None)
    else:
        p['turn'] = FT.turn_json(turn)
    h, w = FT.turned_shape(p['source'][3]-p['source'][1], p['source'][2]-p['source'][0], turn)
    x, y = p['page_rect'][:2]
    px, py = current['page_box'][:2]
    drop, replaced = set(p['drop_pieces']), set(p.get('replaces_closeups', []))
    obstacles = [[px+f['crop'][0], py+f['crop'][1], px+f['crop'][2], py+f['crop'][3]]
                 for f in current['fragments'] if f.get('closeup') not in replaced
                 and (f.get('closeup') or f.get('piece') not in drop)]
    if p.get('whole_region'):
        obstacles = []
    # Keep the existing origin when it fits. Otherwise put the patch below the
    # staying fragments, so a taller or wider turn never clips another chart.
    if any(x < c and a < x+w and y < d and b < y+h for a,b,c,d in obstacles):
        y = max([y]+[r[3]+16 for r in obstacles])
    p['page_rect'] = [x, y, x+w, y+h]
    p.setdefault('replace_page_rect', list(patch['page_rect']))
    p['reading_rotation'] = (int(p.get('reading_rotation', 0))+int(degrees)) % 360
    for part in p.get('display_components', []):
        a,b,c,d = part['rect']
        oh,ow = patch['page_rect'][3]-patch['page_rect'][1],patch['page_rect'][2]-patch['page_rect'][0]
        xs,ys = FT.source_to_crop_local([a,c-1,a,c-1],[b,b,d-1,d-1],oh,ow,(degrees,False))
        part['rect'] = [int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]
    return p


def project(cu, arr, old, new, before, after, degrees):
    """Keep the surrounding page fixed; rotate every pixel of the patch rectangle."""
    a = np.asarray(arr)
    if a.shape[-2:] != (old['height'],old['width']):
        raise ValueError('The preview raster has a different coordinate frame')
    ox,oy = old['page_box'][:2]; nx,ny = new['page_box'][:2]
    x0,y0,x1,y1 = [v-o for v,o in zip(before['page_rect'],[ox,oy,ox,oy])]
    u0,v0,u1,v1 = [v-o for v,o in zip(after['page_rect'],[nx,ny,nx,ny])]
    if not (0 <= x0 < x1 <= old['width'] and 0 <= y0 < y1 <= old['height']
            and 0 <= u0 < u1 <= new['width'] and 0 <= v0 < v1 <= new['height']):
        raise ValueError('The orientation preview would clip the close-up')
    out = cu.window_of(a,[nx-ox,ny-oy,nx-ox+new['width'],ny-oy+new['height']])
    # Empty the old footprint before placing its exact permutation in the new one.
    aa,bb,cc,dd = [v-o for v,o in zip(before['page_rect'],[nx,ny,nx,ny])]
    out[...,max(0,bb):min(new['height'],dd),max(0,aa):min(new['width'],cc)] = 0
    out[...,v0:v1,u0:u1] = FT.apply(a[...,y0:y1,x0:x1],(degrees,False))
    return out


def labels(cu, old, new, before, after, degrees):
    W=cu.ws(); lab=W/'labels'; name=old['name']; dst=new['name']
    if list(lab.glob(f'{name}_edits_unsaved_*.jsonl')) or list(lab.glob(f'{name}_bad_edits_unsaved_*.jsonl')):
        raise ValueError('Recover the preview\'s unsaved strokes before rotating it')
    cls,dep,_ = LP.replay(lab,name,(old['height'],old['width']))
    bad=cu.A.replay_bad(lab,name,cls.shape)
    move=lambda a:project(cu,a,old,new,before,after,degrees)
    nc,nd,nb=move(cls),move(dep),move(bad)
    # Includes annotations outside material: never silently discard them if the
    # new footprint would cover labelled background or the preview were clipped.
    if any(int((cls==v).sum()) != int((nc==v).sum()) for v in (1,2,3)) or int(bad.sum()) != int(nb.sum()):
        raise ValueError('This placement would overwrite annotations outside the close-up; the old preview is retained')
    prov=dict(tool='closeup_orientation.py',from_preview=name,degrees=degrees)
    recs=LP.records(nc,nd,dst,prov,datetime.datetime.now(datetime.timezone.utc))
    lab.mkdir(parents=True,exist_ok=True)
    (lab/f'{dst}_edits.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in recs),encoding='utf-8')
    LP.masks_png(lab,dst,nc)
    if nb.any():
        rec=dict(t=cu.H.now(),cls='bad',erase=False,radius=0,pts=LP.runs_of(nb),view={},port=prov)
        (lab/f'{dst}_bad_edits.jsonl').write_text(json.dumps(rec)+'\n',encoding='utf-8')
        Image.fromarray(nb.astype('uint8')*255).save(lab/f'{dst}_bad.png')
    check,depth,_=LP.replay(lab,dst,nc.shape)
    if not np.array_equal(check,nc) or not np.array_equal(depth[nc>0],nd[nc>0]):
        raise RuntimeError('Turned annotation replay changed its source pixels or painted depths')
    return dict(strokes=len(recs),labelled=int((nc>0).sum()),bad=int(nb.sum()))


def maps(cu, old, new, before, after, degrees):
    src=cu.ws()/'regions'/old['name']; dst=cu.ws()/'regions'/new['name']
    move=lambda a:project(cu,a,old,new,before,after,degrees)
    count=0
    for folder in ('maps','ft_maps'):
        (dst/folder).mkdir(exist_ok=True)
        for p in (src/folder).glob('*.tif'):
            name=p.name.replace(old['name'],new['name'],1)
            cu.write_tif(dst/folder/name,move(tifffile.imread(p)));count+=1
        cat=src/folder/'catalog.json'
        if cat.exists():
            entries=cu.H.read(cat)
            for e in entries:
                if 'file' in e:e['file']=e['file'].replace(old['name'],new['name'],1)
            cu.write_json(dst/folder/'catalog.json',entries)
    if (src/'base_prob.npy').exists():
        np.save(dst/'base_prob.npy',move(np.load(src/'base_prob.npy',mmap_mode='r')))
    return count


def pack(cu, old, spec, before, after, degrees):
    """Permute the already reviewed pixels; never re-sample CT or reload its volume."""
    src=cu.ws()/'regions'/old['name'];dst=cu.ws()/'regions'/spec['name']
    dst.mkdir(parents=True,exist_ok=False)
    info=deepcopy(old)
    info.update(name=spec['name'],page_box=spec['page_box'],width=spec['page_box'][2],height=spec['page_box'][3],
                preview=spec['preview'],note=spec['note'],built_utc=cu.H.now())
    info.pop('dir',None)
    ox,oy=old['page_box'][:2];nx,ny=info['page_box'][:2]
    shift=lambda r:[r[0]+ox-nx,r[1]+oy-ny,r[2]+ox-nx,r[3]+oy-ny]
    own=[f for f in old['fragments'] if f.get('closeup')==before['id']]
    if len(own)!=1 or own[0]['source']!=before['source']:
        raise ValueError('The preview does not contain the complete checked source window')
    fragments=[]
    for f in old['fragments']:
        q=deepcopy(f)
        if q.get('closeup')==before['id']:
            q.update(crop=[v-o for v,o in zip(after['page_rect'],[nx,ny,nx,ny])],page=after['page_rect'])
            q.pop('turn',None)
            if after.get('turn'):q['turn']=after['turn']
            if 'display_components' in after:
                x,y=q['crop'][:2]
                q['display_components']=[dict(id=p['id'],crop=[p['rect'][0]+x,p['rect'][1]+y,p['rect'][2]+x,p['rect'][3]+y])
                                         for p in after['display_components']]
        else:
            q['crop']=shift(q['crop'])
            for part in q.get('display_components',[]):part['crop']=shift(part['crop'])
        FT.check_fragment(q);fragments.append(q)
    info['fragments']=fragments
    view=deepcopy(old.get('view') or dict(rotate=0,pieces=[]))
    x0,y0,x1,y1=own[0]['crop']
    for q in view.get('pieces',[]):
        a,b,c,d=q['rect']
        if a>=x0 and b>=y0 and c<=x1 and d<=y1:
            xs,ys=FT.source_to_crop_local([a-x0,c-1-x0,a-x0,c-1-x0],[b-y0,b-y0,d-1-y0,d-1-y0],
                                          y1-y0,x1-x0,(degrees,False))
            xx,yy=after['page_rect'][0]-nx,after['page_rect'][1]-ny
            q['rect']=[int(xs.min())+xx,int(ys.min())+yy,int(xs.max())+xx+1,int(ys.max())+yy+1]
            q['t']=cu.A.turn_in_crop(q['t'],(degrees,False))
        elif a<x1 and x0<c and b<y1 and y0<d:
            raise ValueError('A display correction crosses the close-up boundary; split it before rotating')
        else:q['rect']=shift(q['rect'])
    info['view']=view;spec['view']=view
    move=lambda a:project(cu,a,old,info,before,after,degrees)
    cu.write_tif(dst/'sheet_ct.tif',move(tifffile.imread(src/'sheet_ct.tif')))
    Image.fromarray(move(np.asarray(Image.open(src/'valid.png')))).save(dst/'valid.png')
    if not LS.is_window(old):
        stack=np.load(src/'stack.npy',mmap_mode='r')
        out=np.lib.format.open_memmap(dst/'stack.npy',mode='w+',dtype=stack.dtype,
                                    shape=(stack.shape[0],info['height'],info['width']))
        for k in range(stack.shape[0]):out[k]=move(stack[k])
        out.flush();del out,stack
    return info


def restore(cu, cid, transaction, error=None):
    """Roll back only this unpublished orientation, preserving unrelated writers."""
    W=cu.ws();s=transaction['state'];old=transaction['info'];name=old['name'];new=transaction['new_name']
    def put(cfg):
        cfg['closeup_previews']=[p for p in cfg.get('closeup_previews',[]) if p['name'] not in (name,new)]+transaction['specs']
    cu.edit_config(cid,put)
    cu.write_json(W/'regions'/name/'region.json',old)
    with locked(W/'explorations/workspace.lock'):
        catalog=cu.H.read(W/'workspace.json')
        catalog['regions']=[r for r in catalog['regions'] if r['name'] not in (name,new)]+[dict(old,dir=str(W/'regions'/name))]
        cu.write_json(W/'workspace.json',catalog)
    cu.set_state(cid,state='staged',preview=s['preview'],patch=s['patch'],orientation_pending=False,
                 previous_regions=s.get('previous_regions',{}),reading_rotations=s.get('reading_rotations',[]),
                 comparison=s.get('comparison'),comparison_token=s.get('comparison_token'),error=error)


def rotate(cu, cid, degrees, expected_preview):
    degrees=int(degrees)
    if degrees not in (90,180,270):
        raise ValueError('Choose 90, 180 or 270 degrees')
    W=cu.ws(); home=cu.cdir(cid)
    with cu.Lock(home/'preview-build.lock',wait_s=7200):
        with locked(home/'decision.lock'):
            s=cu.state(cid)
            journal=home/'orientation_transaction.json'
            if s.get('state')=='orienting' and journal.exists():
                restore(cu,cid,cu.H.read(journal))       # interrupted worker; retry starts from the exact old preview
                s=cu.state(cid)
            if any(r['from_preview']==expected_preview and r['degrees']==degrees
                   for r in s.get('reading_rotations',[])):
                return 0                               # retry of this exact user action
            if s.get('state')!='staged' or s.get('preview')!=expected_preview or (home/'accept.json').exists():
                raise ValueError('The checked preview changed or was already decided; reopen it before rotating')
            if (s.get('improve') or {}).get('running'):
                raise ValueError('Stop improvement before choosing a reading orientation')
            old=cu.H.read(W/'regions'/expected_preview/'region.json')
            transaction=dict(state=s,info=old,new_name=f"{s.get('line',cid)}_{cid}_reading_{uuid.uuid4().hex[:10]}",
                             specs=[p for p in cu.A.config().get('closeup_previews',[]) if p['name']==expected_preview])
            cu.write_json(journal,transaction)
            cu.set_state(cid,state='orienting',orientation_pending=True,error=None)
        try:
            req=cu.H.read(home/'request.json')
            current=cu.H.read(W/'regions'/req['line']/'region.json')
            obstacles=deepcopy(current)
            px,py=current['page_box'][:2];ox,oy=old['page_box'][:2]
            for f in old['fragments']:
                if f.get('closeup')==cid:continue
                q=deepcopy(f);a,b,c,d=q['crop'];q['crop']=[a+ox-px,b+oy-py,c+ox-px,d+oy-py]
                obstacles['fragments'].append(q)
            patch=plan(s['patch'],obstacles,degrees)
            cu.check_expanded_destination(W,req,patch)
            se=next(q for q in cu.A.config()['sheets'] if q['sheet']==req['sheet'])
            spec=cu.preview_spec(cid,req,se,patch,current['fragments'])
            spec['name']=transaction['new_name']
            # Preserve the prior preview extent, including labelled background.
            x,y,w,h=spec['page_box'];ox,oy,ow,oh=old['page_box']
            a,b=min(x,ox),min(y,oy)
            spec['page_box']=[a,b,max(x+w,ox+ow)-a,max(y+h,oy+oh)-b]
            spec['preview']['page_origin']=[a,b]
            spec['view_rotate']=(old.get('view') or {}).get('rotate',0)
            # The worker and every native editor share this lease boundary. The
            # orienting state makes editors save and close before it is acquired.
            with cu.writers.scope(cu,[expected_preview],[cid]), locked(home/'preview.labels.lock',timeout=7200):
                info=pack(cu,old,spec,s['patch'],patch,degrees)
                info['pipeline_preview']=dict(kind='checked',source=req['line'],readonly=False)
                receipt=dict(from_preview=expected_preview,preview=spec['name'],degrees=degrees,
                             cumulative=patch['reading_rotation'],utc=cu.H.now(),source=patch['source'])
                receipt['labels']=labels(cu,old,info,s['patch'],patch,degrees)
                receipt['maps']=maps(cu,old,info,s['patch'],patch,degrees)
                cu.write_json(W/'regions'/spec['name']/'region.json',info)
                cu.write_json(home/'reading_rotations'/f"{spec['name']}.json",receipt)
                with locked(home/'decision.lock'):
                    if cu.discarded(cid) or (home/'accept.json').exists():
                        raise ValueError('The close-up was decided while its orientation preview was prepared')
                    cu.check_expanded_destination(W,req,patch)
                    def put(cfg):
                        cfg['closeup_previews']=[p for p in cfg.get('closeup_previews',[])
                                                if p['name'] not in (expected_preview,spec['name'])]+[spec]
                    cu.edit_config(cid,put)
                    history=dict(old,dir=str(W/'regions'/expected_preview),
                                 pipeline_preview=dict(kind='history',source=req['line'],readonly=True))
                    cu.write_json(W/'regions'/expected_preview/'region.json',history)
                    cu.artifacts.publish_region(W,history)
                    cu.artifacts.publish_region(W,dict(info,dir=str(W/'regions'/spec['name'])))
                    previous=dict(s.get('previous_regions') or {});previous[expected_preview]=expected_preview
                    cu.set_state(cid,state='staged',preview=spec['name'],patch=patch,orientation_pending=False,
                                 previous_regions=previous,reading_rotations=s.get('reading_rotations',[])+[receipt],
                                 comparison=None,comparison_token=None,error=None)
            cu.log(f'{cid}: reading orientation +{degrees} degrees; preview {spec["name"]}; not accepted')
            return 0
        except BaseException as exc:
            if cu.state(cid).get('state')=='orienting':
                with locked(home/'decision.lock'):
                    restore(cu,cid,transaction,error=f'Orientation unchanged: {exc}'[:500])
            raise
