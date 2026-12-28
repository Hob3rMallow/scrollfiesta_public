"""A whole joined review is indexed by physical sheet. The old strips are only a display lookup."""
from sheet_trail_grid import *
import cv2
cv2.setNumThreads(1)
POLICY=Path(os.environ.get('JOINED_ENGINE_POLICY',REPO/'configs/joined_sheet_trailfill.json'))
RUNTIME=REPO

def capture(plan):
    from trailfill_qualify import MIN_CLEARANCE
    recipe=read(POLICY)
    need(recipe['status']=='record' and recipe['clearance_vox']==MIN_CLEARANCE and recipe['lattice_vox']==2,'policy')
    live=read(RUNTIME/'configs/engines.json')['roles']
    tools={}
    for role,pin in recipe['roles'].items():
        tool=plan['engines'].get(role,live[role]['record'])
        p=ssd(RUNTIME/tool['path'])
        need(pin==tool['sha256']==sha(p),role)
        tools[role]=dict(path=str(p),sha256=pin)
    path=ssd(POLICY.parent/'trail_guard.dll')
    tools['contact']=dict(path=str(path),sha256=sha(path))
    pins=plan['assembly_pins']
    need(pins['local']==plan['engines']['asm_ribbon']['sha256'] and len(pins['dgx'])==64,'assembly pins')
    # During a normal take-in the reader entry hasn't been published yet.
    sheet=plan.get('joined_inputs')
    if not sheet:
        config=read(RUNTIME/'configs/ink/readerv2_annotate.json')
        sheet,=[s for s in config['sheets'] if s['sheet']==plan['sheet']]
    ctx=sheet['closeup']
    model=ctx['model']
    scan=ssd(ctx['raw'])
    dump=ctx.get('trailfill_meshes') or plan.get('trailfill_meshes')
    if not dump:
        # Socratic runs can carry a separate shared scanner mirror. The
        # prediction's live directory identifies this campaign's mesh pool.
        home=Path(plan.get('prob_zarr') or scan).parent
        if home.name=='live':home=home.parent
        dump=home/'mesh/dump'
        if not dump.is_dir():dump=scan.parent/'mesh/dump'
    paths=[ssd(RUNTIME/ctx['model']['path']),ssd(ctx['axis']),ssd(ctx['layout']),ssd(scan/'0'),
           ssd(RUNTIME/dump),ssd(plan['review_dir']),ssd(plan['exp'])]
    paths.extend(ssd(plan[name]) for name in ('fibre_zarr','prob_zarr') if plan.get(name))
    need(sha(paths[0])==model['sha256'] and sha(paths[1])==plan['axis_sha256'],'model or axis changed')
    for p in ctx['pool']+[f['root'] for f in ctx.get('fiber_fields',[])]:ssd(p)
    for k,p in sheet['inputs'].items():
        if k in ('strip_ledger','volume','report','mask'):
            target=RUNTIME/p
            if k=='mask' and not target.is_file():target=Path(str(target)+'.blocks.json')
            ssd(target)
    for cache in plan.get('storage_paths', []):
        ssd(cache)
    need(storage.layout_reads(paths[2],seed=True)==paths[2],'completion mesh location')
    return dict(policy=recipe,policy_sha256=sha(POLICY),assembly_pins=pins,tools=tools,paths=list(map(str,paths)),reader_model=model,
                config=dict(layout=str(paths[2]),raw=str(scan),axis=str(paths[1]),voxel_um=ctx['voxel_um'],z_top_to_bottom=ctx['z_top_to_bottom'],grow_px=ctx['grow_px']),
                ledger=str(ssd(RUNTIME/sheet['inputs']['strip_ledger'])),sheet=plan['sheet'],source_hash=sha(plan['job_config']))
def holes(grid):
    a=(grid!=0).astype('u1')
    need(not any(np.any(v) for v in (a[0],a[-1],a[:,0],a[:,-1])),'no outside margin')
    # Some OpenCV builds pack flood-fill spans in 16-bit integers.
    if max(a.shape)>=65535:
        from scipy.ndimage import binary_fill_holes
        return binary_fill_holes(a)&(a==0)
    cv2.floodFill(a,None,(0,0),2,flags=4)
    return a==0
def tasks(i,g,hole,core,halo):
    height,width=g.shape
    for y in range(0,height,core):
        for x in range(0,width,core):
            u=min(width,x+core);v=min(height,y+core)
            sub=hole[y:v,x:u]
            if not sub.any():continue
            row=np.flatnonzero(sub.any(1));col=np.flatnonzero(sub.any(0))
            rect=[max(0,x+int(col[0])-halo),max(0,y+int(row[0])-halo),min(width,x+int(col[-1])+halo+1),min(height,y+int(row[-1])+halo+1)]
            yield [i,x,y,u,v,*rect,int(sub.sum())]
def loadgrid(root):
    doc=read(root/'grid.json')
    arr=root/'regions.npy';index=root/'index.i32'
    need(sha(arr)==doc['region_hash'] and storage.identity(index.stat())==doc['index_identity'],'index changed')
    return doc,np.load(arr),np.memmap(index,'<u4','r')
def slab(row,index):
    rid,x,y,w,h,n=map(int,row)
    return index[n:n+w*h].reshape(h,w)
def census(root):
    root=ssd(root)
    space(root,3)
    doc,regions,index=loadgrid(root)
    src=read(doc['source_plan'])
    need(sha(doc['source_plan'])==doc['plan_hash'],'source changed')
    run=capture(src)
    p=run['policy']
    need(sha(root/'index.i32')==doc['index_hash'],'readback')
    record=[];totals=[];byte=0
    with (root/'interior.bits').open('wb') as f:
        for i,r in enumerate(regions):
            g=slab(r,index)
            hole=holes(g)
            n=int(hole.sum())
            a=len(record)
            if n:
                record.extend(tasks(i,g,hole,p['core_nodes'],p['halo_nodes']))
            cache=np.packbits(hole,axis=None)
            f.write(cache)
            totals.append([int(r[0]),int(np.count_nonzero(g)),n,byte,len(record)-a])
            byte+=len(cache)
            if i%15000==0:log('Census',i,'of',len(regions),'windows',len(record))
            del hole,g,cache
        f.flush();os.fsync(f.fileno())
    totals=np.asarray(totals,dtype='i8')
    record=np.asarray(record,dtype='i8').reshape(-1,10)
    need(totals[:,2].sum()==record[:,9].sum() and np.array_equal(np.bincount(record[:,0],minlength=len(regions)),totals[:,4]),'window ownership')
    # Each reference to a piece is by its original strip ID, even if it wrapped onto two lines.
    ledger=read(run['ledger'])
    pcs=np.asarray(ledger['piece_list'],dtype='i8')
    order=np.argsort(regions[:,1]);starts=regions[order,1]
    bind=order[np.searchsorted(starts,pcs[:,0],side='right')-1]
    z=regions[bind]
    need(np.all(pcs[:,0]>=z[:,1]) and np.all(pcs[:,1]<=z[:,1]+2*z[:,3]),'strip spanning two physical sheets')
    np.save(root/'strips.npy',np.column_stack([np.arange(len(bind)),bind,z[:,0],pcs[:,6],pcs[:,4]]))
    np.save(root/'tasks.npy',record);np.save(root/'census.npy',totals)
    report=dict(physical=len(regions),with_holes=int(np.sum(totals[:,2]>0)),without_lattice_sites=int(np.sum(totals[:,1]==0)),windows=len(record),
        strips=len(bind),main=int((pcs[:,6]==0).sum()),trays=int(pcs[:,6].sum()),hole_nodes=int(totals[:,2].sum()),
        by_size=np.histogram(record[:,9],bins=[1,10,100,1000,10000,100000,10000000])[0].tolist())
    hashes={s:sha(root/s) for s in ['grid.json','tasks.npy','interior.bits','census.npy','strips.npy']}
    save(root/'campaign.json',dict(**run,hashes=hashes,summary=report))
    log('Ready',report)
if __name__=='__main__':census(Path(sys.argv[1]))
