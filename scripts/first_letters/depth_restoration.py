"""Publish a verified native depth permutation through the ordinary splice path.

No geometry or pixels are generated here. Native C copies the corner grid and
restores supported depth stacks; Python verifies, schedules ink and publishes.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import closeup_splice as C

ROOT = C.ROOT


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def stamp(path):
    st=Path(path).stat()
    return [st.st_size,st.st_mtime_ns]


def prepare(manifest):
    path=Path(manifest).resolve(); plan=read(path)
    receipt=path.with_name(path.stem+'_publication.json')
    if receipt.exists():
        print(json.dumps(read(receipt)));return
    tests=read(ROOT/plan['tests'])
    if not tests.get('passed') or tests['engine_sha256'] != digest(ROOT/plan['engine']):
        raise ValueError('Depth restoration requires the tested, exact native candidate')
    cid=C.cmd_request(plan['line'],*plan['rect'],operation='depth-restore',submit=False,return_id=True)
    req=read(C.cdir(cid)/'request.json'); cfg=read(C.squares_config(cid))
    ledger=read(ROOT/plan['ledger'])
    matches=[f for f in req['source_region']['fragments'] if f['crop']==plan['rect'] and not f.get('closeup')]
    if len(matches)!=1 or req['drop_pieces']!=[matches[0]['piece']]:
        raise ValueError('Depth restoration must exactly replace one original fragment')
    x0,y0,x1,y1=matches[0]['source'];col0=ledger['window']['col0']
    native=dict(ledger=str(ROOT/plan['ledger']),canvas=str(ROOT/plan['canvas']),id=f"{req['scroll'].lower()}_{cid}",
                rect=[x0-col0,y0,x1-col0,y1],out_dir=str(C.OUT/cid/'submission_out/submission/grow0'))
    req['depth_restore']=dict(manifest=str(path),plan=plan,native=native,engine_sha256=tests['engine_sha256'],
                              ledger_sha256=digest(ROOT/plan['ledger']))
    C.write_json(C.cdir(cid)/'request.json',req)
    C.write_json(C.OUT/cid/'depth_restore.json',native)
    summary=dict(operation='depth-restore',final_dir=str(C.OUT/cid/'grow0'),final_stem=cid+'_grow0',
                 source=plan,geometry_changed=False)
    C.write_json(C.OUT/cid/(cid+'_closeup_summary.json'),summary)
    sub=dict(out=str((C.OUT/cid/'submission_out').relative_to(ROOT)),name=native['id'],volume=cfg['volume'],
        closeup=dict(passes_dir=str((C.OUT/cid).relative_to(ROOT)),dir_prefix='grow',stem=cid+'_grow',pass_=0),
        tools=cfg['submission_tools'],render=cfg['render'],models=cfg['models'],reverse_controls=[],annotation_canvas=True,
        cell_support=str(Path(native['out_dir'])/'support.tif'))
    sub['closeup']['pass']=sub['closeup'].pop('pass_')
    C.write_json(C.OUT/cid/(cid+'_submission.json'),sub)
    jobs={};after=[]
    chain=[('restore',dict(mem_gb=3,threads=1,gpu='none')),('verify',dict(mem_gb=5,threads=1,gpu='none'))]
    chain += [(step,dict(res,threads=min(4,res['threads']))) for step,res,env in C.fibers.request_steps(req,C.STEPS)]
    for step,resources in chain:
        script=Path(__file__).resolve() if step in ('restore','verify') else C.ME
        jobs[step]=C.post(dict(name=f'Restore masked coverage {cid}: {step}',owner='annotator',cwd=str(ROOT),
            argv=[str(C.PY),'-u',str(script),step,cid],resources=resources,priority=42,after=after,
            tags=['closeup',cid,step,'depth-restoration'],submit_key=f'depth-restoration:{cid}:{step}:v1'))['id']
        after=[jobs[step]]
        C.set_state(cid,jobs=jobs)
        C.write_json(receipt,dict(id=cid,jobs=jobs,manifest=str(path)))
    print(json.dumps(read(receipt)),flush=True)


def restore(cid):
    request=read(C.cdir(cid)/'request.json')['depth_restore'];plan=request['plan']
    if digest(ROOT/plan['engine'])!=request['engine_sha256'] or digest(ROOT/plan['ledger'])!=request['ledger_sha256']:
        raise ValueError('Frozen restoration input changed')
    subprocess.run([str(ROOT/plan['engine']),'--restore-depth',str(C.OUT/cid/'depth_restore.json')],cwd=ROOT,check=True)


def crop_tiff(path,rect):
    """Bounded sequential row reads avoid Windows narrow-stride mmap faults."""
    import numpy as np
    import tifffile
    a,b,c,d=rect
    try: src=tifffile.memmap(path)
    except ValueError: return tifffile.imread(path,maxworkers=1)[b:d,a:c]
    out=np.empty((d-b,c-a),src.dtype)
    with Path(path).open('rb') as stream:
        stream.seek(src.offset+b*src.shape[1]*src.dtype.itemsize)
        for row in range(b,d,32):
            n=min(32,d-row)
            full=np.fromfile(stream,dtype=src.dtype,count=n*src.shape[1]).reshape(n,src.shape[1])
            out[row-b:row-b+n]=full[:,a:c]
    return out


def verify(cid):
    import numpy as np
    import tifffile
    import zarr
    from scipy import ndimage
    req=read(C.cdir(cid)/'request.json');source=req['depth_restore'];cfg=source['native'];out=Path(cfg['out_dir'])
    ledger=read(cfg['ledger']);a,b,c,d=cfg['rect'];nr=[a,b,c+1,d+1]
    support=crop_tiff(ledger['canvas_ct_mask'],nr)>0
    inward=crop_tiff(ledger['canvas_mask'],nr)>0
    support[-1]=False;support[:,-1]=False;inward[-1]=False;inward[:,-1]=False
    assert not (inward&~support).any()
    raw=zarr.open(cfg['canvas'],mode='r')[:,b:d+1,a:c+1]
    original=raw.copy();rev=support&~inward
    raw[:,rev]=raw[::-1,rev];raw[:,~support]=0
    actual=zarr.open(str(out/'render'/(cfg['id']+'_layers.zarr')/'0'),mode='r')[:]
    assert np.array_equal(actual,raw),'Depth stacks differ from exact source permutation'
    assert np.array_equal(actual[:,inward],original[:,inward]),'Existing depth stacks changed'
    assert np.array_equal(tifffile.imread(out/'support.tif')>0,support)
    assert np.array_equal(tifffile.imread(out/'reversed.tif')>0,rev)
    nodes=[]
    for axis in 'xyz':
        old=crop_tiff(Path(ledger['segment'])/(axis+'.tif'),nr)
        new=tifffile.imread(out/'mesh'/(cfg['id']+'_p000')/(axis+'.tif'))
        assert np.array_equal(old,new),'World corner grid changed'
        nodes.append(np.isfinite(new)&(new>=0))
    valid=np.logical_and.reduce(nodes)
    cells=valid[:-1,:-1]&valid[:-1,1:]&valid[1:,:-1]&valid[1:,1:]
    assert not (support[:-1,:-1]&~cells).any()
    assert np.array_equal(tifffile.imread(out/'render'/(cfg['id']+'_ct_composite.tif')),raw[6:15].max(0))
    # Compare every previously served sample using the original source volume.
    original_report=C.A.sheet_input(C.A.config(),req,'volume')
    x0,y0,x1,y1=next(f['source'] for f in req['source_region']['fragments'] if f['crop']==req['rect'])
    served=zarr.open(str(original_report),mode='r')[:,y0:y1,x0:x1]
    assert np.array_equal(served[:,inward[:-1,:-1]],actual[:,:-1,:-1][:,inward[:-1,:-1]])
    structure=np.ones((3,3));counts=[]
    for mask in (inward,support):
        labels,n=ndimage.label(mask,structure=structure)
        counts.append(sorted(np.bincount(labels.ravel())[1:].tolist(),reverse=True)[:5])
    guards={str(p):stamp(p) for p in out.rglob('*') if p.is_file()}
    report=dict(passed=True,id=cid,old_pixels=int(inward.sum()),restored_pixels=int(rev.sum()),new_pixels=int(support.sum()),
        exact_original_depth_stacks=True,exact_reversed_new_depth_stacks=True,exact_world_grid=True,
        all_supported_cells_clean=True,ct_composite_exact=True,components_before=counts[0],components_after=counts[1],
        output_stamps=guards,engine_sha256=source['engine_sha256'],ledger_sha256=source['ledger_sha256'])
    C.write_json(C.OUT/cid/'restoration_verification.json',report)
    # Scientific inspection figure; the native CT composite remains unmodified.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ct=raw[6:15].max(0)
    fig,axes=plt.subplots(1,3,figsize=(12,7))
    for ax,img,title in zip(axes,[np.where(inward,ct,0),ct,rev],['Previously served CT','Restored supported CT','Recovered cells']):
        ax.imshow(img,cmap='gray',vmin=0,vmax=1 if img.dtype==bool else 255);ax.set_title(title);ax.axis('off')
    fig.tight_layout();fig.savefig(C.OUT/cid/'restoration_comparison.png',dpi=130);plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k!='output_stamps'}),flush=True)


def qualify(cid):
    req=read(C.cdir(cid)/'request.json');proof=read(C.OUT/cid/'restoration_verification.json')
    if req.get('operation')!='depth-restore' or not proof.get('passed') or proof['id']!=cid:
        raise ValueError('An exact depth restoration must pass independent source verification')
    for name,expected in proof['output_stamps'].items():
        if stamp(name)!=expected:
            raise ValueError(f'Verified restoration file changed: {name}')
    return proof


def check_placement(req, live, patch):
    """An exact crop preserves existing label coordinates, including at acceptance."""
    x0,y0,x1,y1=req['rect'];px,py=req['page_box'][:2]
    source=[f for f in req['source_region']['fragments'] if f['crop']==req['rect'] and not f.get('closeup')]
    if (len(source)!=1 or source[0] not in live['fragments'] or
        live['page_box'][:2]!=req['page_box'][:2] or patch['drop_pieces']!=[source[0]['piece']] or
        patch['window_canvas']!=[0,0,x1-x0,y1-y0] or patch['page_rect']!=[px+x0,py+y0,px+x1,py+y1] or
        patch.get('rot180') or patch.get('flip') or patch.get('layers_reversed')):
        raise ValueError('Exact depth restoration no longer matches the served fragment and label coordinates')


if __name__=='__main__':
    {'prepare':prepare,'restore':restore,'verify':verify}[sys.argv[1]](sys.argv[2])
