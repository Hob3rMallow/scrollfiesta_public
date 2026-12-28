"""Index the actual composed review once, with disjoint regions and an immutable face reference per site."""
from pathlib import Path
import json,os,sys,shutil,ctypes as C,hashlib
import numpy as np
REPO=Path(os.environ.get('JOINED_ENGINE_ROOT',Path(__file__).resolve().parents[2]))
sys.path.insert(1,str(REPO/'scripts/first_letters'))
import closeup_mesh_storage as storage
import trailfill_guard as guard
from trailfill_guard import sha,need

def log(*a):print('[orch] status',*a,flush=True)
def read(p):return json.loads(Path(p).read_bytes())
def save(p,o):
    tmp=p.with_suffix('.pending')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(o,f,indent=1,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def ssd(p):
    p=Path(p).resolve(strict=True)
    cfg=storage.policy(p)
    need(not cfg or p.drive.upper() in cfg['ssd_volumes'],('SSD required',p))
    return p
def space(p,gib):
    p=ssd(p)
    cfg=storage.policy(p)
    floor=max([t['reserve_gib'] for t in (cfg or {}).get('targets',[]) if Path(t['root']).drive.upper()==p.drive.upper()] or [40])
    need(shutil.disk_usage(p).free>(gib+floor)*2**30,('SSD reserve',p,gib,floor))

class Mesh:
    def __init__(self,p):
        chart=p.with_name(p.stem+'_chart.i32')
        files=storage.placed_files([p,chart],together=True)
        self.path=ssd(files[p.resolve()])
        self.chart=ssd(files[chart.resolve()])
        nv,nf,vo,uo,fo=guard.mesh_info(self.path)
        need(self.chart.stat().st_size==4*nv and max(nv,nf)<2**31,'chart count')
        self.v=np.memmap(self.path,'<f4','r',vo,(nv,3))
        self.uv=np.memmap(self.path,'<f8','r',uo,(nv,2))
        self.f=np.memmap(self.path,'<i4','r',fo,(nf,3))
        self.id=np.memmap(self.chart,'<i4','r',0,(nv,))
    def stamp(self):
        return [(str(p),storage.identity(p.stat())) for p in (self.path,self.chart)]
def meshes(review):
    base=storage.layout_reads(Path(review))
    sources=[Mesh(base/'stage6_repaired.vmesh')]
    for name in ('fill','grow'):
        path=review/f'stage6_{name}.vmesh'
        if path.exists() and path.stat().st_size>64:sources.append(Mesh(path))
    return sources

def regions(pages):
    a=np.loadtxt(pages,skiprows=1,delimiter=',',usecols=[3,19,20,21,22],ndmin=2)
    ids,b=np.unique(a[:,0].astype('i8'),return_inverse=True)
    lo=np.full((len(ids),2),np.inf);hi=-lo
    np.minimum.at(lo,b,a[:,1::2]);np.maximum.at(hi,b,a[:,2::2])
    return boxes(ids,lo,hi)

def ribbon_regions(review,sources):
    """Direct grow/join exports have a chart-to-region map instead of composed pages."""
    links=np.loadtxt(review/'region_pack.csv',delimiter=',',skiprows=1,usecols=[0,1],dtype='i8',ndmin=2)
    ids,b=np.unique(links[:,1],return_inverse=True)
    need(links.min()>=0 and len(np.unique(links[:,0]))==len(b),'chart ownership')
    owner=np.full(1+links[:,0].max(),-1,'i4')
    owner[links[:,0]]=b
    lo=np.full((len(ids),2),np.inf);hi=-lo
    for source in sources:
        for j in range(0,len(source.id),4000000):
            chart=source.id[j:j+4000000]
            starts=np.r_[0,1+np.flatnonzero(np.diff(chart))]
            labels=chart[starts]
            need(labels.min()>=0 and labels.max()<len(owner) and owner[labels].min()>=0,'unknown chart')
            points=source.uv[j:j+4000000]
            np.minimum.at(lo,owner[labels],np.minimum.reduceat(points,starts,axis=0))
            np.maximum.at(hi,owner[labels],np.maximum.reduceat(points,starts,axis=0))
    return boxes(ids,lo,hi)

def boxes(ids,lo,hi):
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and (hi>=lo).all(),'invalid sheet bounds')
    order=np.argsort(lo[:,0])
    lo=(np.floor(lo/2)*2-2).astype('i8')
    hi=(np.ceil(hi/2)*2+2).astype('i8')
    need(np.all(lo[order[1:],0]>hi[order[:-1],0]),'overlapping packed region intervals')
    wh=(hi-lo)//2+1
    n=wh[:,0]*wh[:,1]
    return np.ascontiguousarray(np.column_stack([ids,lo,wh,np.cumsum(n)-n]),'i8')

def grid(root,planfile,dll):
    plan=read(ssd(planfile)); review=ssd(plan['review_dir'])
    sources=meshes(review)
    layout=review/'ribbon_layout.json'
    doc=read(layout)
    need(doc['kept'] and not doc.get('source_only') and not doc.get('generation_deferred'),'completed layout required')
    if doc.get('composed') or (review/'segment_compose.json').is_file():
        layout=review/'segment_compose.json'
        doc=read(layout)
        need(doc['audit']['qualified'] and doc['audit']['lost_faces']==0 and doc['generated'],'unqualified composition')
        grids=regions(review/'compose_pages.csv')
        need(len(grids)==doc['sheets'],'region count')
        faces=doc['audit']['source_faces']
    else:
        grids=ribbon_regions(review,sources)
        need(len(grids)==doc['regions'],'ribbon region count')
        # ribbon_layout counts pre-trim faces. The rendered mesh is the
        # authoritative post-trim concatenation of measured + fill + growth.
        faces=len(sources[0].f)
        need(0<faces<=doc['faces'],'inconsistent original face count')
    n=int(np.sum(grids[:,3]*grids[:,4]))
    root.mkdir(parents=True,exist_ok=True)
    need(root.resolve()==root and not (root/'grid.json').exists(),'new SSD index only')
    space(root,4*n/2**30+3)
    inp=[s.stamp() for s in sources]
    stop=np.cumsum([len(s.f) for s in sources])
    need(stop[-1]<2**32 and stop[0]==faces,'face index overflow or mismatched review')
    if len(sources)>1:
        need(stop[-1]==guard.mesh_info(ssd(review/'stage6_filled.vmesh'))[1],'combined render face count')
    by_u=np.full(int(np.ceil(doc['width']))+16,-1,'i4')
    for i,(_,x,y,w,h,offset) in enumerate(grids):
        by_u[max(0,x):min(len(by_u),x+2*w)]=i
    lib=C.CDLL(str(dll))
    v,i=C.c_void_p,C.c_int
    lib.sheet_grid.argtypes=[v,v,i,v,i,v,i,v,i,i,C.c_uint32];lib.sheet_grid.restype=i
    index=np.zeros(n,'<u4')
    np.save(root/'regions.npy',grids)
    log('After composition',len(grids),'sheets,',n,'two-pixel lattice sites')
    bias=0
    for s in sources:
        for j in range(0,len(s.f),50000000):
            end=min(j+50000000,len(s.f))
            rc=lib.sheet_grid(index.ctypes.data,grids.ctypes.data,len(grids),by_u.ctypes.data,len(by_u),s.uv.ctypes.data,len(s.uv),s.f.ctypes.data,j,end,bias)
            need(rc==0,(s.path,j,rc))
            log(s.path.name,end,'of',len(s.f))
        bias+=len(s.f)
        log('occupied',np.count_nonzero(index))
    need(inp==[s.stamp() for s in sources],'input changed')
    f=root/'index.i32'
    with f.with_suffix('.partial').open('wb') as stream:
        index.tofile(stream);stream.flush();os.fsync(stream.fileno())
    f.with_suffix('.partial').replace(f)
    digest=hashlib.sha256(index).hexdigest()
    need(digest==sha(f),'index readback')
    save(root/'grid.json',dict(schema='joined-sheet-grid-v1',source_plan=str(planfile),plan_hash=sha(planfile),region_hash=sha(root/'regions.npy'),inputs=inp,
        review=str(review),compose=sha(layout),step=2,sites=n,regions=len(grids),face_ends=stop.tolist(),index_hash=digest,index_identity=storage.identity(f.stat()),tool=sha(dll)))
    log('Verified all',len(grids),'joined sheets')
if __name__=='__main__':grid(*map(Path,sys.argv[1:]))
