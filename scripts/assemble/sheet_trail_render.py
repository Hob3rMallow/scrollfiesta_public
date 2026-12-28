"""Render sparse repairs on the original integer UV lattice with the pinned reader tools."""
from sheet_trail_run import *
from sheet_trail_guard import LIMIT_VOX
import tifffile
from collections import Counter

TILE=256
PITCH=TILE+6
WIDE=16
LIMIT=WIDE*WIDE

def receipts(c):
    stats=Counter()
    digest=hashlib.sha256()
    for k,row in enumerate(c.jobs):
        stem=c.folder/f'{k//1000:04d}'/f'{k:07d}'
        receipt=stem.with_suffix('.json')
        note=read(receipt)
        need(note['campaign']==c.key and note['k']==k and note['region']==c.regions[row[0],0]
             and note['holes']==row[9],('inconsistent receipt',k))
        need(note['status'] in ('patch','no_proposal','withheld','flattening_rejected','no_measured_face')
             and ('patch' in note)==(note['status']=='patch'),'unresolved window')
        digest.update(receipt.read_bytes())
        if 'patch' in note:
            path=stem.with_suffix('.npz')
            need(sha(path)==note['patch'],('patch digest',k))
        stats[note['status']]+=1
        stats['retained']+=note['retained']
        stats['hole_nodes']+=note['holes']
    need(stats['hole_nodes']==c.run['summary']['hole_nodes'],'incomplete census')
    return dict(windows=len(c.jobs),counts=dict(stats),sha256=digest.hexdigest())

def hands(blocks):
    rows=[]
    for b in blocks:
        ledger=read(ssd(b['ledger']))
        need(ledger['render']['flip_normals'] and ledger['node_grid']['origin_uv']==[b['col0'],0],
             'unsupported depth convention or block transform')
        rows.extend((lo+b['col0'],hi+b['col0'],m) for lo,hi,*_,m in ledger['pieces'])
    result=np.array(sorted(rows),dtype='i8')
    need((result[:-1,1]<=result[1:,0]).all(),'ambiguous piece handedness')
    return result

def split_tiles(note,path,hand):
    with np.load(path) as data:
        f=data['faces']
        uv=data['uv'].astype('i8')+note['origin']
        xyz=data['xyz']
        support=data['support']
        need(not data['banks'].any() and data['interior'][f].any(axis=1).all(),'open bank or unowned patch')
    q=uv[f]
    lo=q.min(1)
    need((q.max(1)-lo==2).all() and (uv%2==0).all(),'expected two-voxel cells')
    x,y=lo.T
    idx=np.searchsorted(hand[:,0],x+1,side='right')-1
    rev=(idx>=0)&(x+1<hand[idx,1])&(hand[idx,2]==1)
    key=((x//TILE)*1000000+y//TILE)*2+rev
    need((lo>=0).all() and (y<1000000*TILE).all(),'invalid absolute UV')
    # vc_render also reads (x+2,y+1) and (x+1,y+2). Carry one more
    # two-pixel face into the preceding tile, after applying reflection.
    # Only the tile core can publish. Otherwise each 256th row/column
    # of an otherwise continuous repair is silently lost.
    ids=np.unique(key)
    edge_x=np.where(rev,x%TILE==TILE-2,x%TILE==0)
    edge_y=y%TILE==0
    neighbors=key+np.where(rev,2000000,-2000000)
    rows=np.arange(len(f))
    index=np.concatenate([rows,rows[edge_x],rows[edge_y]])
    keys=np.concatenate([key,neighbors[edge_x],key[edge_y]-2])
    order=np.argsort(keys,kind='stable')
    keys=keys[order]
    for t,k in enumerate(ids):
        j=index[order[np.searchsorted(keys,k):np.searchsorted(keys,k+1)]]
        origin=np.array([k//2000000,(k//2)%1000000])*TILE
        nodes,tri=np.unique(f[j].ravel(),return_inverse=True)
        local=uv[nodes]-origin
        if k%2:local[:,0]=TILE-local[:,0]
        yield (int(k),local,xyz[nodes],tri.reshape(-1,3),support[nodes])

def batches(c,hand,selection=None):
    tiles=[]
    triangles=0
    for k in (range(len(c.jobs)) if selection is None else selection):
        stem=c.folder/f'{k//1000:04d}'/f'{k:07d}'
        note=read(stem.with_suffix('.json'))
        if note['status']!='patch':continue
        for tile in split_tiles(note,stem.with_suffix('.npz'),hand):
            tiles.append(tile)
            triangles+=len(tile[3])
            if len(tiles)==LIMIT or triangles>=1000000:
                yield tiles
                tiles=[]
                triangles=0
    if tiles:yield tiles

def atlas(tiles):
    # Each tile has a gutter. A normal's stencil cannot borrow another tile's nodes.
    pos=[];uv=[];faces=[];start=0;keys=[];classes=[]
    for j,(key,coords,p,f,grade) in enumerate(tiles):
        uv.append(coords+[j%WIDE*PITCH,j//WIDE*PITCH])
        faces.append(f+start)
        start+=len(p)
        pos.append(p)
        keys.append(key)
        classes.append(grade)
    return tuple(map(np.concatenate,(pos,uv,faces,classes)))+(np.array(keys,dtype='i8'),)

def eligibility(uv,faces,grade,shape,origin):
    # Only pixel centres covered by a retained triangle qualify. Adjacent valid
    # nodes alone could otherwise close an excised cut in the canvas.
    mark=np.zeros(shape,'u1')
    for start in range(0,len(faces),65536):
        f=faces[start:start+65536]
        q=uv[f]-origin
        lo=q.min(1)
        score=grade[f].max(1)
        for dx,dy in [(0,0),(0,1),(1,0),(1,1)]:
            p=lo+[dx,dy]
            d=2*(q-p[:,None,:])-1
            w=np.roll(d,1,axis=1)
            z=d[:,:,0]*w[:,:,1]-d[:,:,1]*w[:,:,0]
            valid=(z.min(1)>=0)|(z.max(1)<=0)
            x,y=p[valid].T
            need(((x>=0)&(y>=0)&(x<shape[1])&(y<shape[0])).all(),'raster bounds')
            np.maximum.at(mark,(y,x),score[valid])
    return mark

def canvas_points(seg,uv,f,grade,keys):
    meta=read(seg/'meta.json')
    origin=np.array(meta['uv_origin'])
    need(meta['scale']==[1,1] and (origin==np.round(origin)).all(),'non-unit export')
    origin=origin.astype('i8')
    nodes=np.stack([tifffile.imread(seg/(ax+'.tif'),maxworkers=1) for ax in 'zyx'],axis=-1)
    ok=((nodes>0)&np.isfinite(nodes)).all(2)
    mark=eligibility(uv,f,grade,ok.shape,origin)
    # RawtexTifxyz_canvas_mask checks the four interpolation nodes plus
    # the two additional neighbours for vc_render's central normal.
    valid=ok[:-2,:-2]&ok[1:-1,1:-1]&ok[1:-1,:-2]&ok[1:-1,2:]&ok[:-2,1:-1]&ok[2:,1:-1]
    y,x=np.nonzero(valid&(mark[:-2,:-2]>0))
    ax=x+origin[0];ay=y+origin[1]
    core=(ax%PITCH<TILE)&(ay%PITCH<TILE)
    y,x,ax,ay=(t[core] for t in (y,x,ax,ay))
    tile=keys[(ay//PITCH)*WIDE+ax//PITCH]
    u=tile//2000000*TILE+np.where(tile%2,TILE-1-ax%PITCH,ax%PITCH)
    v=tile//2%1000000*TILE+ay%PITCH
    # Record the actual rendering geometry for every candidate. Reject a
    # discontinuity even if all six individual nodes have finite values.
    a,up,left,center,right,down=(nodes[y+dy,x+dx] for dy,dx in
        [(0,0),(0,1),(1,0),(1,1),(1,2),(2,1)])
    point=(a+up+left+center)*.25
    normal=np.cross(right-left,down-up)
    length=np.linalg.norm(normal,axis=1)
    take=length>1.e-6
    for first,last in [(a,up),(a,left),(up,center),(left,center),(center,right),(center,down)]:
        take &= np.sum((first-last)**2,axis=1)<=LIMIT_VOX**2
    return (ok.shape,y[take],x[take],u[take],v[take],mark[y[take],x[take]],
            point[take],normal[take]/length[take,None])

def extract(array,shape,y,x):
    meta=read(array/'.zarray')
    need(meta['shape']==[21,*shape] and meta['chunks']==[21,128,128] and meta['dtype']=='|u1'
         and meta['compressor'] is None and meta['order']=='C','unsupported render')
    z=np.zeros((len(y),21),'u1')
    which=y//128*65536+x//128
    order=np.argsort(which)
    keys,starts=np.unique(which[order],return_index=True)
    for i,k in enumerate(keys):
        j=order[starts[i]:starts[i+1] if i+1<len(keys) else len(order)]
        chunk=array/meta.get('dimension_separator','.').join(map(str,[0,k//65536,k%65536]))
        if chunk.exists():
            z[j]=np.fromfile(chunk,'u1').reshape(21,128,128)[:,y[j]%128,x[j]%128].T
    return z

def render(tiles,run,renderer,dest,trace,threads):
    pos,uv,faces,grade,keys=atlas(tiles)
    write_mesh(dest/'patch.vmesh',pos,uv,faces)
    np.zeros(len(pos),'u1').tofile(dest/'banks.u8')
    def tool(argv):
        with trace.open('ab') as log:
            subprocess.run(list(map(str,argv)),cwd=dest,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_THREAD_LIMIT=str(threads)))
    tool([run['tools']['closeup_trailfill_export']['path'],dest/'patch.vmesh',dest,'--prefix','patch',
          '--native-grid','--canvas','--min-area',0,'--seam-fill',0,'--no-bridge','--open-banks',dest/'banks.u8'])
    seg=dest/'patch_p000'
    shape,y,x,u,v,quality,point,normal=canvas_points(seg,uv,faces,grade,keys)
    if len(x):
        tool([renderer, '--volume',run['paths'][3],'--scale',1,'--group-idx',0,'--segmentation',seg,
              '--num-slices',21,'--slice-step',1,'--flip-normals','--zarr-output',dest/'ct.zarr',
              '--pyramid',0,'--cache-gb',3,'--voxel-size',run['config']['voxel_um'],'--voxel-unit',
              'micrometer','--zarr-compressor','none'])
        z=extract(dest/'ct.zarr/0',shape,y,x)
    else:z=np.zeros((0,21),'u1')
    # Masked scans have legitimate zero intensities, including inside the stack.
    live=z.any(1)
    return dict(u=u[live].astype('i4'),v=v[live].astype('i4'),grade=quality[live],z=z[live],
                point=point[live],normal=normal[live])

def render_all(c,report,renderer,dest,key,threads):
    hand=hands(report['blocks'])
    dest.mkdir(parents=True,exist_ok=True)
    files=[]
    for k,tiles in enumerate(batches(c,hand)):
        name=dest/f'ct{k:06d}'
        ready=name.with_suffix('.json')
        p=name.with_suffix('.npz')
        if ready.is_file():
            marker=read(ready)
            need(marker['key']==key and marker['hash']==sha(p) and marker['batch']==k,'render identity')
        else:
            space(dest,5)
            with tempfile.TemporaryDirectory(dir=dest,ignore_cleanup_errors=True) as tmp:
                pixels=render(tiles,c.run,renderer,Path(tmp),name.with_suffix('.log'),threads)
            part=name.with_suffix('.pending.npz')
            np.savez(part,**pixels)
            part.replace(p)
            marker=dict(key=key,batch=k,hash=sha(p),count=len(pixels['u']))
            save(ready,marker)
        files.append(p)
        if k%10==0:log('Batch',k,len(tiles),'tiles',marker['count'],'candidate cells')
    return files
