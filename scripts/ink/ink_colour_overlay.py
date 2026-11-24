"""Bounded, resumable publication of a separate sheet-colour ink overlay.

Invoked by readerv2_annotate sharpmap --sheet-colours. It keeps the existing
checkpoint and base maps, and publishes only complete maps under a distinct ID.
"""
from pathlib import Path
from contextlib import contextmanager, ExitStack
import json
import os
import re
import shutil
import sys
import time
import uuid
import numpy as np
import sheet_colour_mask as C
import ink_stream_map as M
import ink_sparse_replay as SR
import tif_view as TV

def atomic_json(path,value,*,durable=True):
    from workspace_lock import write_json_atomic, write_json_rebuildable
    (write_json_atomic if durable else write_json_rebuildable)(path,value)


def stable_picker_file(A,reg,item,out):
    """Use one basename across regions: the native picker keys maps by file stem.

    Caller owns this region's writer lease. Keep the old file as evidence and
    publish an identical copy before switching only this catalogue entry.
    """
    mid=item['id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+',mid):raise ValueError('invalid overlay ID')
    d=Path(reg['path']);catalog=d/'maps/catalog.json';source=d/'maps'/item['file']
    target=d/'maps'/f'{mid}.tif'
    if source==target:return item
    if source.parent.resolve()!=(d/'maps').resolve():raise ValueError('overlay source must belong to its maps directory')
    cat=C.read(catalog)
    if any(c.get('file')==target.name and c.get('id')!=mid for c in cat):
        raise ValueError('stable overlay filename belongs to another catalogue model')
    before=C.stamp(source);sha=A.H.sha256(source)
    tmp=target.with_name(target.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        shutil.copyfile(source,tmp)
        if C.stamp(source)!=before or A.H.sha256(tmp)!=sha:raise ValueError('overlay changed while copying its picker file')
        with tmp.open('r+b') as f:f.flush();os.fsync(f.fileno())
        os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)
    row=dict(item,file=target.name)
    # Other model catalogue entries survive the short region transaction.
    cat=C.read(catalog)
    if next((c for c in cat if c.get('id')==mid),None)!=item:
        raise ValueError('overlay catalogue changed while publishing its picker file')
    atomic_json(catalog,[row if c.get('id')==mid else c for c in cat])
    path=Path(out)/(reg['name']+'.json')
    receipt=C.read(path) if path.exists() else dict(region=reg['name'])
    receipt.update(model=row,picker_publication=dict(created_utc=A.H.now(),old_file=source.name,
        file=target.name,sha256=sha,native_id='map:'+mid,old_file_preserved=True))
    atomic_json(path,receipt)
    return row


def publish_picker(A,ws,scroll,mid,box=None):
    """CPU-only finish for completed maps, including earlier worker versions."""
    sys.path.insert(0,str(A.ROOT/'scripts/first_letters'))
    import closeup_splice as CU
    import closeup_writers as writers
    if Path(ws).resolve()!=Path(CU.ws()).resolve():raise ValueError('picker publication requires configured writer locks')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',mid):raise ValueError('invalid overlay ID')
    out=A.ROOT/'output/ink_sheet_colour_reink'/mid;rows=[]
    regs=[r for r in A.ws_regions(ws) if r.get('scroll')==scroll and (box is None or r.get('box')==box)]
    if not regs:raise ValueError('no mutable regions for picker publication')
    for reg in regs:
        try:
            # This finish step reserves no GPU. Wait through workspace maintenance
            # or an active region writer, instead of dropping every publication
            # when the shared workspace gate is briefly held exclusively.
            A.log(f'{reg["name"]}: waiting for CPU picker publication')
            with writers.scope(CU,regions=[reg['name']],wait_s=None):
                path=reg['path']/'maps/catalog.json';cat=C.read(path) if path.exists() else []
                old=next((c for c in cat if c.get('id')==mid),None)
                if old is None:
                    rows.append(dict(region=reg['name'],status='missing'))
                    A.log(f'{reg["name"]}: picker publication missing completed map');continue
                row=stable_picker_file(A,reg,old,out)
                if not (reg['path']/'maps'/row['file']).is_file():raise FileNotFoundError(row['file'])
                rows.append(dict(region=reg['name'],status='published',file=row['file'],native_id='map:'+Path(row['file']).stem))
                A.log(f'{reg["name"]}: persistent model picker {len(rows)}/{len(regs)}')
        except SystemExit as exc:
            rows.append(dict(region=reg['name'],status='writer_busy',reason=str(exc)))
            A.log(f'{reg["name"]}: picker publication interrupted: {exc}')
    complete=all(r['status']=='published' and r['native_id']=='map:'+mid for r in rows)
    atomic_json(out/'picker_publication.json',dict(created_utc=A.H.now(),complete=complete,box=box,regions=rows))
    return 0 if complete else 2

def source_key(reg,geometry,checkpoint,bad_indices,valid_path):
    import hashlib
    from ink_round_maps_worker import source_identity
    # A close-up appended elsewhere in the shared Zarr must not invalidate
    # already completed strips. Bind their actual chunks and model context.
    volume=source_identity(C.TE.local_path(reg['zarr']),[f['source'] for f in reg['fragments']],256,version=3)
    return C.digest(dict(geometry=geometry,checkpoint=checkpoint,shape=[reg['height'],reg['width']],
                         fragments=reg['fragments'],volume=volume,
                         valid=C.stamp(valid_path),bad=hashlib.sha256(bad_indices.tobytes()).hexdigest(),
                         reader='mainp-colour-overlay-v1-exact-smooth3'))

@contextmanager
def publication_scope(A,CU,writers,region,out,ckpt,scroll,mid,label):
    """A GPU reservation never waits for a region writer."""
    with ExitStack() as stack:
        try:
            stack.enter_context(writers.scope(CU,regions=[region],wait_s=0))
        except SystemExit:
            parent=os.environ.get('ORCH_JOB_ID')
            if not parent:raise
            token=f'{mid}:{region}:after:{parent}'
            retry=dict(name=f'{region}: sheet colour ink',owner='bleedthrough',
                argv=[sys.executable,'-u',str(A.ROOT/'scripts/ink/readerv2_annotate.py'),'sharpmap',
                      '--sheet-colours','--scroll',scroll,'--ckpt',str(ckpt),'--id',mid,'--label',label,'--only',region],
                cwd=str(A.ROOT),mem_cap=False,priority=7,after=[],tags=['pherc0358','sheet_colour_ink'],
                env={k:v for k,v in os.environ.items() if k.startswith('RV2A_FAST_') or k=='RV2A_GPU_FRACTION'},
                resources=dict(mem_gb=12,threads=4,gpu='any',slots=[]),submit_key=token+':retry')
            request=out/f'{region}.wait-after-{parent}.json'
            atomic_json(request,dict(region=region,retry=retry))
            waiter=dict(name=f'{region}: wait for ink writer',owner='bleedthrough',
                argv=[sys.executable,'-u',str(Path(__file__).resolve()),'wait',str(request)],cwd=str(A.ROOT),
                mem_cap=False,priority=7,after=[int(parent)],tags=['pherc0358','sheet_colour_wait'],env={},
                resources=dict(mem_gb=1,threads=1,gpu='none',slots=[]),submit_key=token+':wait')
            job=CU.post(waiter)
            A.log(f'{region}: writer busy; CPU waiter {job["id"]} queued')
            yield False
            return
        yield True

def wait_for_writer(request):
    sys.path.insert(0,str(C.ROOT/'scripts/first_letters'))
    import closeup_splice as CU
    import closeup_writers as writers
    state=C.read(request)
    with writers.scope(CU,regions=[state['region']]):pass
    state['retry']['after']=[int(os.environ['ORCH_JOB_ID'])] if os.environ.get('ORCH_JOB_ID') else []
    state['retry_job']=CU.post(state['retry'])['id']
    atomic_json(request,state)
    print(f'{state["region"]}: writer available; ink job {state["retry_job"]} queued',flush=True)

def run(A,ws,ckpt,scroll,mid,label,only=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',mid):raise ValueError('overlay ID must be a plain file-safe identifier')
    if mid.startswith(('base','ftall-')):raise ValueError('colour overlay must have a separate model ID')
    sys.path.insert(0,str(A.ROOT/'scripts/first_letters'))
    import closeup_splice as CU
    import closeup_writers as writers
    if Path(ws).resolve()!=Path(CU.ws()).resolve():raise ValueError('publication must use the configured workspace writer locks')
    ckpt=A.TE.local_path(ckpt);sha=A.H.sha256(ckpt)
    regs=[r for r in A.ws_regions(ws) if r.get('scroll')==scroll and (only is None or r['name'] in only)]
    if only:
        missing=set(only)-{r['name'] for r in regs}
        if missing:raise ValueError(f'requested regions are missing or read-only: {sorted(missing)}')
        order={name:i for i,name in enumerate(only)};regs.sort(key=lambda r:order[r['name']])
    if not regs:raise ValueError(f'no mutable regions for {scroll}')
    out=A.ROOT/'output/ink_sheet_colour_reink'/mid;out.mkdir(parents=True,exist_ok=True)
    model=dev=None
    for nr,r in enumerate(regs,1):
        with publication_scope(A,CU,writers,r['name'],out,ckpt,scroll,mid,label) as acquired:
            if not acquired:continue
            d=Path(r['path']);reg=A.H.read(d/'region.json');shape=(reg['height'],reg['width'])
            geometry=C.fingerprint(reg)
            if geometry is None:raise ValueError(f"{reg['name']}: sheet colour source is not enabled")
            vp=d/'valid.tif'
            if not vp.exists():vp=d/'valid.png'
            bad=M.SparseBadMask(shape,SR.replay_bad(A,ws/'labels',reg['name'],shape).indices([1]))
            key=source_key(reg,geometry,sha,bad.indices,vp)
            target=d/'maps'/f'{mid}.tif';catalog=d/'maps/catalog.json'
            cat=A.H.read(catalog) if catalog.exists() else []
            old=next((c for c in cat if c.get('id')==mid),None)
            if old and old.get('input_fingerprint')==key and (d/'maps'/old['file']).is_file():
                stable_picker_file(A,r,old,out)
                A.log(f'{reg["name"]}: {label} already complete');continue
            if model is None:
                import torch
                torch.set_num_threads(max(1,int(os.environ.get('VESUVIUS_THREADS','4'))))
                dev=A.gpu();model,_,_=A.F.load_model(ckpt,dev);model.eval()
            if vp.suffix.lower()=='.png':
                from PIL import Image
                valid=np.asarray(Image.open(vp))
            else:valid=TV.open_view(vp)
            start=time.monotonic();last=[0.0]
            # Apply bad pixels before attaching the ownership protocol.
            vol=A.open_volume(reg)
            if bad.indices.size:
                by,bx=np.divmod(bad.indices,shape[1]);fid,sx,sy=A.pixel_sources(reg['fragments'],by,bx)
                vol=A.BadZeroed(vol,sy[fid>=0],sx[fid>=0])
            vol=C.wrap(vol,reg)
            predictor=M.CropPredictor(A,model,vol,reg['fragments'],[0,0,shape[1],shape[0]],dev)
            def progress(done,total):
                now=time.monotonic()
                if now-last[0]>15 or done==total:
                    status=dict(region=reg['name'],model=mid,stage='complete' if done==total else 'inking',
                                tiles_done=done,tiles_total=total,seconds=round(now-start,1),pid=os.getpid())
                    atomic_json(out/(reg['name']+'.progress.json'),status,durable=False)
                    A.log(f'{reg["name"]}: colour ink {done}/{total} tiles ({now-start:.0f}s)');last[0]=now
            try:stats=M.write_map(target,predictor,valid,bad,progress=progress)
            finally:TV.close_view(valid)
            row=dict(id=mid,file=target.name,group='main_p30m geometry masks',label=label,scale='ink9um',
                     source=str(ckpt),checkpoint_sha256=sha,input_fingerprint=key,colour_mask=geometry,
                     preprocessing=C.POLICY,source_identity_version=3,created_utc=A.H.now())
            receipt=dict(region=reg['name'],model=row,seconds=round(time.monotonic()-start,2),stats=stats)
            atomic_json(out/(reg['name']+'.json'),receipt)
            # Re-read under the region lock so unrelated catalogue entries survive.
            cat=A.H.read(catalog) if catalog.exists() else []
            atomic_json(catalog,[c for c in cat if c.get('id')!=mid]+[row])
            A.log(f'{reg["name"]}: published {label} ({nr}/{len(regs)}, {receipt["seconds"]:.0f}s)')
    return 0

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    wait=sub.add_parser('wait');wait.add_argument('request',type=Path)
    picker=sub.add_parser('picker');picker.add_argument('--workspace',type=Path,required=True)
    picker.add_argument('--scroll',required=True);picker.add_argument('--id',required=True)
    picker.add_argument('--box',help='Restrict publication to one annotated mesh generation')
    args=parser.parse_args()
    if args.command=='wait':wait_for_writer(args.request)
    else:
        import readerv2_annotate as A
        raise SystemExit(publish_picker(A,args.workspace,args.scroll,args.id,args.box))
