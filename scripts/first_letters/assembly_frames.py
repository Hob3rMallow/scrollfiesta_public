"""Read-only reconciliation of independently oriented source-piece depth frames.

An exact native assembly may join source groups that used opposite UV handedness.
Its physical geometry can be unchanged while one group's depth coordinate reverses.
This audit requires pinned exact source preservation and agreement of the full CT
profiles under the measured physical frame transform. It never changes geometry,
layers, labels, correspondence tolerances, or source-removal obligations.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import numpy.lib.format as npf
import zarr


def profile_evidence(source, target, shift, cosine, *, min_pairs, contrast_tol, scale_tol, carry_min):
    """Compare profiles using geometry-derived depth, with no fitted offset or gain."""
    depth=10+np.asarray(shift)[None,:]+np.asarray(cosine)[None,:]*(np.arange(21)[:,None]-10)
    inside=(depth>=0)&(depth<=20)
    low=np.clip(np.floor(depth).astype(int),0,20);high=np.minimum(low+1,20);weight=depth-low
    cols=np.arange(source.shape[1])[None,:]
    mapped=(1-weight)*target[low,cols]+weight*target[high,cols]
    valid=inside&np.isfinite(source)&np.isfinite(mapped)
    count=valid.sum(0);den=np.maximum(count,1)
    sm=np.where(valid,source,0).sum(0)/den;tm=np.where(valid,mapped,0).sum(0)/den
    a=np.where(valid,source-sm,0);b=np.where(valid,mapped-tm,0)
    aa=(a*a).sum(0);bb=(b*b).sum(0)
    informative=(count>=15)&(aa>4*den)&(bb>4*den)
    corr=np.divide((a*b).sum(0),np.sqrt(aa*bb),out=np.full(len(den),np.nan),where=informative)
    ratio=np.sqrt(np.divide(bb,aa,out=np.full(len(den),np.nan),where=informative))
    n=int(informative.sum());threshold=1-contrast_tol
    median=float(np.median(corr[informative])) if n else None
    share=float(np.mean(corr[informative]>=threshold)) if n else 0
    contrast=float(np.median(ratio[informative])) if n else None
    depth_scale=float(np.median(np.abs(cosine))) if len(cosine) else None
    passed=bool(n>=min_pairs and median>=threshold and share>=carry_min and
                abs(contrast-1)<=contrast_tol and abs(depth_scale-1)<=scale_tol)
    return dict(passed=passed,samples=source.shape[1],informative_profiles=n,
        correlation_pcts=np.percentile(corr[informative],[5,50,95]).tolist() if n else [],
        correlation_min=threshold,share_above_correlation_min=share,contrast_median=contrast,
        depth_scale_median=depth_scale,min_pairs=min_pairs,
        scope='All 21 raw CT layers, with measured frame direction and displacement; no fitted lag, gain, or geometry change.')


def exact_import(cu,req):
    """Only a pinned, fully source-preserving native import can reconcile frames."""
    source=req.get('assembly_import')
    if not source:return False
    from assembly_publication import qualify
    plan=source['sources']
    for key,digest in source['sha256'].items():
        with (cu.ROOT/plan[key]).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                raise ValueError(f'Assembly frame audit: pinned {key} changed')
    preservation=cu.H.read(cu.ROOT/plan['preservation'])
    qualify(cu.H.read(cu.ROOT/plan['qualification']),preservation)
    if not preservation.get('world_vertices_exact') or not preservation.get('faces_exact'):
        return False
    imported=cu.H.read(cu.OUT/req['id']/'grow0'/'preservation.json')
    if imported.get('source')!=source or not imported.get('world_vertices_exact') or not imported.get('faces_exact'):
        raise ValueError('Assembly frame audit: imported geometry lacks exact preservation')
    return True


def stack_identity(cu,pack):
    """What a line pack serves as CT: its stack.npy's size and mtime; for a windowed pack (region.json "stack":
    "window", 2026-10-21: no stack.npy) its fragments over the sheet volume, the volume's chunk layout and the size and
    mtime of every chunk file under those fragments. Chunk files are append-only (a close-up adds columns and never
    rewrites a chunk), so an accept elsewhere on the sheet leaves this unchanged; a rebuild under the line does not."""
    pack=Path(pack);region=cu.H.read(pack/'region.json') if (pack/'region.json').exists() else None
    if not cu.LS.is_window(region):
        st=(pack/'stack.npy').stat()
        return dict(path=str(pack/'stack.npy'),bytes=st.st_size,mtime_ns=st.st_mtime_ns)
    view=cu.LS.LineStack(region)                       # refuses a volume that does not hold every fragment's source
    layout=json.loads((view.zpath/'.zarray').read_text(encoding='utf-8'));layout.pop('shape',None)
    fragments=[dict(crop=f['crop'],source=f['source']) for f in view.frs];keys=set()
    for f in fragments:
        c0,r0,c1,r1=f['crop'];u0,v0=f['source'][:2]
        if c1>c0 and r1>r0:
            keys.update((cy,cx) for cy in range(v0//view.ch,(v0+r1-r0-1)//view.ch+1)
                        for cx in range(u0//view.cw,(u0+c1-c0-1)//view.cw+1))
    files=hashlib.sha256()
    for cy,cx in sorted(keys):
        try:
            st=os.stat(view._chunk_path(cy,cx));files.update(f'{cy}.{cx}:{st.st_size}:{st.st_mtime_ns}\n'.encode())
        except FileNotFoundError:
            files.update(f'{cy}.{cx}:absent\n'.encode())          # the fill value
    digest=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return dict(path=str(pack/'region.json'),stack=cu.LS.WINDOW,zarr=str(region['zarr']),
                fragments_sha256=digest(fragments),layout_sha256=digest(layout),chunk_files=len(keys),
                chunk_files_sha256=files.hexdigest())


def read_profiles(cu,req,xs,ys,lines,rr,cc,rotated):
    source=np.empty((21,len(rr)),np.float32);identities=[]
    for line in sorted(set(lines)):
        use=np.flatnonzero(lines==line);pack=cu.ws()/'regions'/line
        before=stack_identity(cu,pack);identities.append(before)
        if before.get('stack')==cu.LS.WINDOW:
            # a windowed pack: the samples' 21 layers from the sheet volume's chunks, through the line's fragments
            stack=cu.LS.open_line(pack)
            if stack.shape[0]!=21:raise ValueError('Assembly source stack must be 21 uint8 layers')
            source[:,use]=cu.LS.points(stack,slice(0,21),ys[use],xs[use])
            cu.report(text=f'Assembly frame audit: {line}, all 21 CT layers')
        else:
            with (pack/'stack.npy').open('rb') as stream:
                version=npf.read_magic(stream)[0]
                shape,fortran,dtype=(npf.read_array_header_1_0 if version==1 else npf.read_array_header_2_0)(stream)
                if shape[0]!=21 or fortran or dtype!=np.uint8:raise ValueError('Assembly source stack must be 21 uint8 layers')
                offset=stream.tell();height,width=shape[1:]
                for layer in range(21):
                    for row in np.unique(ys[use]):
                        selected=use[ys[use]==row]
                        stream.seek(offset+(layer*height+int(row))*width)
                        values=np.fromfile(stream,dtype,count=width)
                        if len(values)!=width:raise ValueError('Short CT stack read')
                        source[layer,selected]=values[xs[selected]]
                    cu.report(text=f'Assembly frame audit: {line}, CT layer {layer+1}/21')
        if stack_identity(cu,pack)!=before:
            raise ValueError('Source CT changed during the frame audit')
    _,sub,name,_=cu.closeup_outputs(req['id']);path=sub/'render'/(name+'_layers.zarr')/'0'
    store=zarr.open(str(path),mode='r')
    if store.shape[0]!=21 or store.dtype!=np.uint8:raise ValueError('Assembly target stack must be 21 uint8 layers')
    if rotated:rr,cc=store.shape[1]-2-rr,store.shape[2]-2-cc
    target=store.vindex[(np.repeat(np.arange(21),len(rr)),np.tile(rr,21),np.tile(cc,21))].reshape(21,-1).astype(np.float32)
    return source,target,identities


def annotation_counts(cu,req,pieces):
    """Existing painted depths need an explicit physical migration, never erasure."""
    selected=[s for s in req['assembly_replacement_sources'] if s['fragment']['piece'] in pieces]
    counts={str(p):0 for p in pieces}
    for line in sorted({s['line'] for s in selected}):
        if not (cu.ws()/'labels'/(line+'_edits.jsonl')).exists():continue
        region=cu.H.read(cu.ws()/'regions'/line/'region.json')
        cls,_,_=cu.LP.replay(cu.ws()/'labels',line,(region['height'],region['width']))
        for source in selected:
            if source['line']!=line:continue
            f=source['fragment'];a,b,c,d=f['crop']
            counts[str(f['piece'])]+=int(np.count_nonzero(cls[b:d,a:c]))
    return counts


def validate_for_accept(cu,req,patch):
    """Recheck under the normal writer leases, before source pixels/labels change."""
    recorded=patch.get('fit',{}).get('assembly_frame_reconciliation')
    if recorded is None:return
    audit=cu.H.read(cu.cdir(req['id'])/'assembly_frame_audit.json')
    if audit!={k:v for k,v in recorded.items() if k!='path'} or not audit['passed'] or not exact_import(cu,req):
        raise ValueError('Assembly frame audit changed or is incomplete; restage the replacement')
    for identity in audit['source_stacks']:
        if identity.get('stack')==cu.LS.WINDOW:
            try:changed=stack_identity(cu,Path(identity['path']).parent)!=identity
            except (OSError,ValueError):changed=True    # a pack no longer read through that volume
        else:
            try:
                current=Path(identity['path']).stat()
                changed=(current.st_size,current.st_mtime_ns)!=(identity['bytes'],identity['mtime_ns'])
            except FileNotFoundError:changed=True        # e.g. the line was rebuilt as a windowed pack
        if changed:
            raise ValueError('Source CT changed since the frame audit; restage the replacement')
    counts=annotation_counts(cu,req,[r['piece'] for r in audit['pieces']])
    if any(counts.values()):
        raise ValueError('Reversed-frame sources have annotations requiring physical depth migration; originals retained')


def reconcile(cu,req,labels,xs,ys,lines,rr,cc,shift,cosine,primary_side,rotated=False):
    """Return the additional physically matched samples certified by CT evidence."""
    hit=rr>=0;same=hit&(cosine*primary_side>0);opposite=hit&~same
    needed=[]
    for piece in req['drop_pieces']:
        use=labels==piece
        if use.any() and np.mean(same[use])<cu.CARRY_MIN and np.mean(hit[use])>=cu.CARRY_MIN:
            needed.append(piece)
    result=np.zeros(len(labels),bool)
    # This path certifies the rendered target frame itself. A global depth
    # reversal needs its own reconciliation and remains conservatively refused.
    if not needed or primary_side<=0 or not exact_import(cu,req):return result,None
    selected=np.flatnonzero(opposite&np.isin(labels,needed))
    source,target,identities=read_profiles(cu,req,xs[selected],ys[selected],lines[selected],rr[selected],cc[selected],rotated)
    annotations=annotation_counts(cu,req,needed)
    records=[]
    for piece in needed:
        use=labels[selected]==piece
        proof=profile_evidence(source[:,use],target[:,use],shift[selected][use],cosine[selected][use],
            min_pairs=cu.AUDIT_MIN_PAIRS,contrast_tol=cu.CONTRAST_TOL,scale_tol=cu.SCALE_TOL,carry_min=cu.CARRY_MIN)
        proof['piece']=int(piece);records.append(proof)
        proof['source_annotation_pixels']=annotations[str(piece)]
        if proof['source_annotation_pixels']:
            proof['passed']=False;proof['refusal']='Existing annotation depths require physical migration'
        if proof['passed']:result[selected[use]]=True
    path=cu.cdir(req['id'])/'assembly_frame_audit.json'
    audit=dict(id=req['id'],passed=all(r['passed'] for r in records),pieces=records,source_stacks=identities,
        native_input_sha256=req['assembly_import']['sha256'],primary_side=primary_side,rot180=rotated,
        geometry_changed=False,depth_layers_changed=False,
        source_annotation_pixels=annotations,
        annotation_depth_rule='Only unannotated reversed-frame source fragments are admitted here; rechecked under the acceptance writer lease. Annotated sources require physical depth migration. Original history remains available.')
    cu.write_json(path,audit)
    return result,dict(path=str(path),**audit)
