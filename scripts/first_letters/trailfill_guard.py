"""Validate a proposed fill without changing any source or reading the human labels.

The accelerated native pass only indexes new triangles. It compares them against
the entire candidate (including distant folds of the same sheet) and streams
potentially intersecting charts out of the original shared layout. Boxes are
culled by a conservative summed-volume table. All decisions retain mesh vertex IDs.
"""
from pathlib import Path
import ctypes as C
import json, os, struct, hashlib
import numpy as np

MESH=struct.Struct('<8s4I5Q')
INDEX=struct.Struct('<8s2I6Q')
CHART=np.dtype([('id','<i4'),('pad','<i4'),('v0','<u8'),('v1','<u8'),('f0','<u8'),('f1','<u8'),
                ('lo','<f8',3),('hi','<f8',3),('uvlo','<f8',2),('uvhi','<f8',2)])
EVIDENCE=np.dtype([('slot','<u4')]+[(s,'<f4') for s in 'up dn target offset along face clear own material'.split()])

def need(condition,why):
    if not condition:raise ValueError(str(why))
def sha(path):
    with Path(path).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def companion(stem,suffix):return Path(str(stem)+'_surface'+suffix)
def mesh_info(p):
    with p.open('rb') as f:header=MESH.unpack(f.read(64))
    need(header[:5]==(b'VESMESH1',1,0x01020304,3,64),('mesh format',p))
    nv,nf,vo,uo,fo=header[5:]
    need(nv>0 and nf>0 and (vo,uo,fo)==(64,64+12*nv,64+28*nv) and p.stat().st_size==fo+nf*12,('mesh length',p))
    return nv,nf,vo,uo,fo

class Surface:
    def __init__(self,stem):
        self.stem=Path(stem); path=self.file('.vmesh')
        self.nv,self.nf,vo,uo,fo=mesh_info(path)
        self.xyz=np.memmap(path,'<f4','r',offset=vo,shape=(self.nv,3))
        self.uv=np.memmap(path,'<f8','r',offset=uo,shape=(self.nv,2))
        self.tri=np.memmap(path,'<u4','r',offset=fo,shape=(self.nf,3))
        self.chart=self.side('_chart.i32','<i4')
        self.attr=self.side('_attr.u8','u1')
    def file(self,s):return companion(self.stem,s)
    def side(self,s,kind):
        p=self.file(s)
        need(p.stat().st_size==self.nv*np.dtype(kind).itemsize,('length',p))
        return np.memmap(p,kind,'r',shape=(self.nv,))
    def proof(self):
        p=self.file('_evidence.bin')
        with p.open('rb') as f:magic,w,h,n,u0,v0,step,scale=struct.unpack('<8s3Q4d',f.read(64))
        need(magic==b'TFPROOF1' and step>0 and scale==1 and 0<w*h<=2147483647 and n==self.nv and
             p.stat().st_size==64+40*n,'evidence length')
        d=np.memmap(p,EVIDENCE,'r',offset=64,shape=n)
        need(d['slot'][-1]<w*h and np.all(d['slot'][1:]>d['slot'][:-1]),'grid order')
        return d,(h,w),(u0,v0,step)

class Collision:
    """Keep buffers alive across the native calls and reject malformed arrays before crossing the ABI."""
    def __init__(self,path,expected,vertices,triangles,edit,gap=4.0):
        p=Path(path).resolve(strict=True)
        need(sha(p)==expected,'collision library changed')
        lib=self.lib=C.CDLL(str(p))
        ptr=C.c_void_p;geom=[ptr,C.c_uint32,ptr,C.c_uint32]
        lib.tf_begin.argtypes=geom+[ptr,ptr,ptr,C.c_double];lib.tf_begin.restype=ptr
        lib.tf_compare.argtypes=[ptr]+geom+[C.c_int];lib.tf_compare.restype=C.c_int
        lib.tf_end.argtypes=[ptr];lib.tf_end.restype=None
        self.v,self.f=self.arrays(vertices,triangles)
        self.edit=np.ascontiguousarray(edit,'u1')
        need(self.edit.shape==(len(vertices),) and self.edit.max()<=1,'edit flags')
        self.flags=np.zeros(len(vertices),np.uint8);self.d2=np.full(len(vertices),np.inf,'<f4')
        self.handle=lib.tf_begin(*self.args(self.v,self.f),self.edit.ctypes.data,self.flags.ctypes.data,self.d2.ctypes.data,gap)
        need(self.handle,'invalid mesh or insufficient space for triangle hierarchy')
    @staticmethod
    def arrays(v,f):
        need(v.ndim==f.ndim==2 and v.shape[1]==f.shape[1]==3 and 0<len(v)<2**32-1 and 0<len(f)<2**32-1,'face arrays')
        need(v.dtype==np.dtype('<f4') and f.dtype in (np.dtype('<u4'),np.dtype('<i4')),'mesh element type')
        return np.require(v,requirements=['C','A']),np.require(f,requirements=['C','A'])
    @staticmethod
    def args(v,f):return (v.ctypes.data,len(v),f.ctypes.data,len(f))
    def compare(self,v,f,near=True):
        need(self.handle,'triangle hierarchy released')
        v,f=self.arrays(v,f)
        need(not self.lib.tf_compare(self.handle,*self.args(v,f),int(near)),'invalid foreign geometry')
    def __enter__(self):return self
    def __exit__(self,*exc):
        if self.handle:self.lib.tf_end(self.handle);self.handle=None

def chart_index(layout):
    import closeup_mesh_storage as storage
    root=storage.layout_reads(Path(layout))
    mesh=root/'stage6_repaired.vmesh';idx=root/'stage6_repaired.vmesh.chartidx'
    nv,nf,vo,_,fo=mesh_info(mesh)
    with idx.open('rb') as f:
        magic,ver,flags,nv0,nf0,mbytes,cbytes,tm,n=INDEX.unpack(f.read(64))
    need((magic,ver,flags,nv0,nf0,mbytes,cbytes)==(b'VMCHIDX1',1,3,nv,nf,mesh.stat().st_size,nv*4)
         and idx.stat().st_size==64+n*CHART.itemsize and (root/'stage6_repaired_chart.i32').stat().st_size==cbytes,
         ('chart index geometry',root))
    tab=np.memmap(idx,CHART,'r',offset=64,shape=n)
    need(not np.any((tab['v1']>nv)|(tab['f1']>nf)|(tab['v0']>=tab['v1'])|(tab['f0']>tab['f1'])), 'chart bounds')
    need(np.isfinite(tab['lo']).all() and np.isfinite(tab['hi']).all() and np.all(tab['lo']<=tab['hi']),'chart extents')
    return mesh,tab,vo,fo

def candidate_charts(v,f,edit,chart,tab,gap):
    """Occupancy includes the bounding box of *every* new face, including long steps."""
    grid=np.zeros(len(v),bool)
    max_span=0.
    origin=np.full(3,np.inf);high=-origin
    for i in range(0,len(f),262144):
        fv=f[i:i+262144]
        active=fv[edit[fv].any(1)]
        if not len(active):continue
        grid[active]=True
        corners=v[active].astype('d')
        span=np.ptp(corners,axis=1)
        max_span=max(max_span,float(span.max()))
        origin=np.minimum(origin,corners.min((0,1)))
        high=np.maximum(high,corners.max((0,1)))
    if not grid.any():return np.array([],np.int64)
    # Expanding each foreign box by one proposal face's maximum span and
    # the distance band guarantees that any contact contains a marked corner.
    step=max(12.,float(np.max(high-origin))/400.)
    origin=np.floor(origin)
    dim=np.floor((high-origin)/step).astype('i8')+1
    need(np.prod(dim)<70000000,'geometry bounds')
    volume=np.zeros(dim+1,np.int32)
    ijk=np.floor((v[grid]-origin)/step).astype('i8')+1
    volume[tuple(ijk.T)]=1
    for a in range(3):np.cumsum(volume,axis=a,dtype='i4',out=volume)
    take=[];expand=gap+max_span+1e-4
    for k in range(0,len(tab),131072):
        b=tab[k:k+131072]
        keep=np.flatnonzero((b['lo']<=high+expand).all(1)&(b['hi']>=origin-expand).all(1))
        if not len(keep):continue
        q=b[keep]
        a=np.clip(np.floor((q['lo']-expand-origin)/step).astype('i8'),0,dim)
        e=np.clip(np.floor((q['hi']+expand-origin)/step).astype('i8')+1,0,dim)
        hit=np.zeros(len(q),np.int32)
        for mask in range(8):
            index=tuple((a if (mask>>j)&1 else e)[:,j] for j in range(3))
            hit+=(-1 if mask.bit_count()%2 else 1)*volume[index]
        take.append(keep[hit>0]+k)
    if not take:return np.array([],np.int64)
    use=np.concatenate(take)
    own=np.unique(chart[chart>=0])
    use=use[~np.isin(tab['id'][use],own)]
    return use[np.argsort(tab['v0'][use])]

def read_blocks(mesh,tab,vo,fo,use):
    """Gather near-contiguous charts with a bounded read size. Refuse inconsistent chart offsets."""
    with mesh.open('rb') as stream:
        i=0
        while i<len(use):
            j=i+1;r=tab[use[i]];v0,v1,f0,f1=(int(r[k]) for k in ('v0','v1','f0','f1'))
            while j<len(use):
                s=tab[use[j]]
                if int(s['v0'])-v1>4096 or int(s['f0'])-f1>8192 or int(s['v1'])-v0>524288 or int(s['f1'])-f0>1048576:break
                need(int(s['v0'])>=v1 and int(s['f0'])>=f1,'chart order')
                v1,f1=int(s['v1']),int(s['f1']);j+=1
            need(v1-v0<20000000 and f1-f0<40000000,'oversize single chart')
            if f1>f0:
                stream.seek(vo+12*v0);x=np.fromfile(stream,'<f4',count=(v1-v0)*3).reshape(-1,3)
                stream.seek(fo+12*f0);t=np.fromfile(stream,'<u4',count=(f1-f0)*3).reshape(-1,3)
                need(len(x)==v1-v0 and len(t)==f1-f0,'short mesh read')
                which=np.full(f1-f0,-1,np.int32)
                for k in use[i:j]:
                    s=tab[k]
                    which[int(s['f0'])-f0:int(s['f1'])-f0]=int(s['id'])
                valid=which!=-1
                if valid.any():
                    t=t[valid]
                    need(t.min()>=v0 and t.max()<v1,'mixed-chart faces')
                    t-=np.uint32(v0)
                    yield x,t,which[valid],12*(v1-v0+f1-f0)
            i=j

def clearance(s,layout,library,expected,logger=print,gap=4.0):
    kind=s.side('_trail.u8','u1')
    edit=kind!=1
    need(np.all((kind>=1)&(kind<=4)),'unknown trail kind')
    mesh,tab,vo,fo=chart_index(layout)
    stamp=lambda p:(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino)
    files=[mesh,Path(str(mesh)+'.chartidx'),s.file('.vmesh'),s.file('_chart.i32'),s.file('_trail.u8')]
    before=list(map(stamp,files))
    with Collision(library,expected,s.xyz,s.tri,edit,gap) as c:
        logger('Checked own mesh',s.nf,'faces,',int(np.sum(c.flags!=0)),'new vertices affected')
        use=candidate_charts(s.xyz,s.tri,edit,s.chart,tab,gap)
        logger(len(use),'other charts near',int(np.sum(edit)),'candidate vertices')
        total=bytes_read=0
        for k,(xyz,tri,ids,n) in enumerate(read_blocks(mesh,tab,vo,fo,use)):
            c.compare(xyz,tri)
            total+=len(tri);bytes_read+=n
            if k%500==499:logger('Checked',total,'other faces,',bytes_read//1048576,'MiB')
        need(list(map(stamp,files))==before,'mesh changed during check')
        return c.flags,np.sqrt(c.d2),dict(other_charts=len(use),other_faces=total,bytes_read=bytes_read)
