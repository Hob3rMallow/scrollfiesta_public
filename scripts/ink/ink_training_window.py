"""Sparse training labels and bounded source-volume reads, with the old sampler's grid.

Window bounds, label overwrite order and the row-major positive/negative lists
are unchanged. Only a requested patch becomes a dense array. All windows in a
training pass share one byte-limited CT tile cache.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
import math
from pathlib import Path

import numpy as np


def axis_slice(key, size):
    if isinstance(key,(int,np.integer)):
        n=int(key)
        if n<0:n+=size
        if not 0<=n<size:raise IndexError('training window index out of bounds')
        return n,n+1,True
    if not isinstance(key,slice):raise IndexError('training windows take integers and slices')
    a,b,step=key.indices(size)
    if step!=1:raise IndexError('training windows take unit-stride slices')
    return a,max(a,b),False


def plain_source(path, fallback):
    """Read native, uncompressed Zarr chunks directly; other arrays keep their reader.

    The file reference is independent of storage location. Do not reinterpret
    compressed/filter-coded chunks, partial-depth chunks, or Fortran arrays.
    """
    path=Path(path)
    meta_path=path/'.zarray'
    if not meta_path.is_file():return fallback
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    if (meta.get('zarr_format')!=2 or meta.get('compressor') is not None or meta.get('filters') or
            len(meta.get('shape',()))!=3 or len(meta.get('chunks',()))!=3 or
            np.dtype(meta['dtype'])!=np.uint8 or meta.get('order','C')!='C' or
            meta['chunks'][0]!=meta['shape'][0]):
        return fallback
    return PlainVolume(path,meta)


class PlainVolume:
    """A bounded view of native whole-depth uint8 chunk files, including absent chunks."""
    def __init__(self,path,meta):
        self.path=Path(path)
        self.shape=tuple(map(int,meta['shape']))
        self.chunks=tuple(map(int,meta['chunks']))
        self.dtype=np.dtype('uint8')
        self.fill=meta.get('fill_value') or 0
        self.separator=meta.get('dimension_separator','.')

    def __getitem__(self,key):
        if not isinstance(key,tuple) or len(key)!=3:raise IndexError('CT reads take three indices')
        z0,z1,zd=axis_slice(key[0],self.shape[0])
        y0,y1,yd=axis_slice(key[1],self.shape[1])
        x0,x1,xd=axis_slice(key[2],self.shape[2])
        out=np.full((z1-z0,y1-y0,x1-x0),self.fill,self.dtype)
        if not out.size:return out[0 if zd else slice(None),0 if yd else slice(None),0 if xd else slice(None)]
        depth,ch,cw=self.chunks
        for cy in range(y0//ch,(y1-1)//ch+1):
            for cx in range(x0//cw,(x1-1)//cw+1):
                p=self.path/self.separator.join(map(str,(0,cy,cx)))
                try:
                    # Read one chunk, never the logical array or a whole strip.
                    data=np.fromfile(p,np.uint8,count=depth*ch*cw+1)
                except FileNotFoundError:
                    continue
                if data.size!=depth*ch*cw:raise ValueError(f'{p}: incomplete CT chunk ({data.size} bytes)')
                data=data.reshape(depth,ch,cw)
                a,b,c,d=max(y0,cy*ch),min(y1,(cy+1)*ch),max(x0,cx*cw),min(x1,(cx+1)*cw)
                out[:,a-y0:b-y0,c-x0:d-x0]=data[z0:z1,a-cy*ch:b-cy*ch,c-cx*cw:d-cx*cw]
        return out[0 if zd else slice(None),0 if yd else slice(None),0 if xd else slice(None)]


class HashMaskedVolume:
    """The inference depth mask in float32, with bounded tile reads.

    Masked-away voxels use their source coordinates for noise. This deliberately
    requires a hash-noise declaration: sequential RNG noise cannot be reproduced
    by reading independent patches. A caller must qualify and pin that change.
    """
    turn_masked=True

    def __init__(self,source,declaration,origin=(0,0),surface_band=None):
        import turnmask as TMK
        self.mask=TMK.check_declaration(declaration)
        if self.mask is None or self.mask['params']['NOISE_KIND']!='hash':
            raise ValueError('bounded turn masking requires a coordinate-noise declaration')
        if source.shape[0]!=self.mask['depth']:
            raise ValueError('turn-mask depth differs from the CT source')
        self.source,self.origin=source,tuple(map(int,origin))
        self.shape=tuple(map(int,source.shape))
        self.dtype=np.dtype('float32')
        from ink import ink_surface_band as SB
        self.surface_band=SB.validate(surface_band) if surface_band is not None else None

    def __getitem__(self,key):
        import turnmask as TMK
        if not isinstance(key,tuple) or len(key)!=3:raise IndexError('CT reads take three indices')
        z0,z1,zd=axis_slice(key[0],self.shape[0])
        y0,y1,yd=axis_slice(key[1],self.shape[1])
        x0,x1,xd=axis_slice(key[2],self.shape[2])
        if z1==z0 or y1==y0 or x1==x0:
            out=np.empty((z1-z0,y1-y0,x1-x0),self.dtype)
        else:
            raw=np.asarray(self.source[:,y0:y1,x0:x1])
            cuts={}
            if hasattr(self.source,'colour_cuts'):
                ci,co=self.source.colour_cuts((y0,x0),raw.shape[1:])
                cuts=dict(cut_in=ci,cut_out=co)
            if self.surface_band is not None:
                from ink import ink_surface_band as SB
                cuts=SB.cuts(self.surface_band,raw.shape[1:],**cuts)
            masked=TMK.turn_mask_rows(raw,self.mask['kc'],params=self.mask['params'],
                                     origin=(self.origin[0]+y0,self.origin[1]+x0),**cuts)
            out=np.asarray(masked[z0:z1],dtype=np.float32)
        return out[0 if zd else slice(None),0 if yd else slice(None),0 if xd else slice(None)]


class SparsePlane:
    def __init__(self, shape, indices, values, fill):
        self.shape=tuple(map(int,shape))
        self.indices=np.asarray(indices,np.int64)
        self.values=np.asarray(values)
        self.fill=fill
        self.dtype=self.values.dtype
        self.ndim=2

    def __getitem__(self,key):
        if key is Ellipsis:key=(slice(None),slice(None))
        if not isinstance(key,tuple) or len(key)!=2:raise IndexError('training labels take two indices')
        y0,y1,yd=axis_slice(key[0],self.shape[0])
        x0,x1,xd=axis_slice(key[1],self.shape[1])
        out=np.full((y1-y0,x1-x0),self.fill,self.dtype)
        if y1>y0 and x1>x0:
            a,b=np.searchsorted(self.indices,[y0*self.shape[1],y1*self.shape[1]])
            y,x=np.divmod(self.indices[a:b],self.shape[1])
            on=(x>=x0)&(x<x1)
            out[y[on]-y0,x[on]-x0]=self.values[a:b][on]
        return out[0 if yd else slice(None),0 if xd else slice(None)]

    def __array__(self,dtype=None,copy=None):
        if self.shape[0]*self.shape[1]*self.dtype.itemsize>64<<20:
            raise MemoryError('materializing a large training label window; read a patch instead')
        value=self[:,:]
        return value.astype(dtype,copy=False) if dtype is not None else value


class VolumeCache:
    def __init__(self, max_bytes=512<<20, tile=128, workers=8):
        self.max_bytes=max(0,int(max_bytes))
        self.tile=max(1,int(tile))
        self.workers=max(1,int(workers))
        self.cache=OrderedDict()
        self.bytes=self.peak_bytes=self.loads=self.hits=self.read_bytes=0

    def _load(self, volume, ty, tx):
        y,x=ty*self.tile,tx*self.tile
        return np.asarray(volume[:,y:min(y+self.tile,volume.shape[1]),x:min(x+self.tile,volume.shape[2])])

    def _put(self, key, block):
        self.loads+=1
        self.read_bytes+=block.nbytes
        if block.nbytes<=self.max_bytes:
            while self.bytes+block.nbytes>self.max_bytes and self.cache:
                _,old=self.cache.popitem(last=False)
                self.bytes-=old.nbytes
            self.cache[key]=block
            self.bytes+=block.nbytes
            self.peak_bytes=max(self.peak_bytes,self.bytes)
        return block

    def block(self, volume, ty, tx):
        key=id(volume),ty,tx
        hit=self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            self.hits+=1
            return hit
        return self._put(key,self._load(volume,ty,tx))

    def prefetch(self, requests):
        """Load one sampled batch together, with a bounded number of reads in flight.

        Cache ownership stays on the calling thread. Workers only read private
        blocks. Skip prefetch if the entire request cannot fit: ordinary reads
        still work with a tiny/disabled cache, without rereading evicted blocks.
        """
        keys={}
        total=0
        for volume,y0,y1,x0,x1 in requests:
            if y1<=y0 or x1<=x0:continue
            for ty in range(y0//self.tile,(y1-1)//self.tile+1):
                for tx in range(x0//self.tile,(x1-1)//self.tile+1):
                    key=id(volume),ty,tx
                    if key in keys:continue
                    keys[key]=(volume,ty,tx)
                    total+=volume.shape[0]*min(self.tile,volume.shape[1]-ty*self.tile)*min(self.tile,volume.shape[2]-tx*self.tile)*volume.dtype.itemsize
        if total>self.max_bytes:return
        missing=[(key,args) for key,args in keys.items() if key not in self.cache]
        # Protect this batch's hits while the missing blocks replace old data.
        for key in keys:
            if key in self.cache:self.cache.move_to_end(key)
        if not missing:return
        if self.workers==1 or len(missing)==1:
            for key,args in missing:self._put(key,self._load(*args))
            return
        with ThreadPoolExecutor(min(self.workers,len(missing))) as pool:
            pending=deque()
            remaining=iter(missing)
            for key,args in remaining:
                pending.append((key,pool.submit(self._load,*args)))
                if len(pending)==self.workers:break
            while pending:
                key,future=pending.popleft()
                self._put(key,future.result())
                item=next(remaining,None)
                if item is not None:
                    key,args=item
                    pending.append((key,pool.submit(self._load,*args)))

    def read(self, volume, z0, z1, y0, y1, x0, x1):
        out=np.empty((z1-z0,y1-y0,x1-x0),volume.dtype)
        if not out.size:return out
        for ty in range(y0//self.tile,(y1-1)//self.tile+1):
            for tx in range(x0//self.tile,(x1-1)//self.tile+1):
                block=self.block(volume,ty,tx)
                y,x=ty*self.tile,tx*self.tile
                a,b,c,d=max(y0,y),min(y1,y+block.shape[1]),max(x0,x),min(x1,x+block.shape[2])
                out[:,a-y0:b-y0,c-x0:d-x0]=block[z0:z1,a-y:b-y,c-x:d-x]
        return out


class WindowVolume:
    bounded = True

    def __init__(self, source, bounds, cache):
        self.source,self.bounds,self.cache=source,bounds,cache
        y0,y1,x0,x1=bounds
        self.shape=(int(source.shape[0]),y1-y0,x1-x0)
        self.dtype=np.dtype(source.dtype)
        self.ndim=3
        self.rects=[]
        self.bad=np.empty(0,np.int64)

    def __getitem__(self,key):
        if key is Ellipsis:key=(slice(None),)*3
        if not isinstance(key,tuple) or len(key)!=3:raise IndexError('training CT reads take three slices')
        z0,z1,zd=axis_slice(key[0],self.shape[0])
        y0,y1,yd=axis_slice(key[1],self.shape[1])
        x0,x1,xd=axis_slice(key[2],self.shape[2])
        r0,_,c0,_=self.bounds
        out=self.cache.read(self.source,z0,z1,r0+y0,r0+y1,c0+x0,c0+x1)
        for a,b,c,d in self.rects:
            a,b,c,d=max(a,x0),max(b,y0),min(c,x1),min(d,y1)
            if a<c and b<d:out[:,b-y0:d-y0,a-x0:c-x0]=0
        a,b=np.searchsorted(self.bad,[y0*self.shape[2],y1*self.shape[2]])
        y,x=np.divmod(self.bad[a:b],self.shape[2])
        on=(x>=x0)&(x<x1)
        out[:,y[on]-y0,x[on]-x0]=0
        return out[0 if zd else slice(None),0 if yd else slice(None),0 if xd else slice(None)]

    def __array__(self,dtype=None,copy=None):
        if math.prod(self.shape)*self.dtype.itemsize>64<<20:
            raise MemoryError('materializing a large training CT window; read a patch instead')
        value=self[:,:,:]
        return value.astype(dtype,copy=False) if dtype is not None else value


class Window:
    def __init__(self, vol, r0, r1, c0, c1, sy, sx, val, cache):
        self.r0,self.c0=r0,c0
        self.vol=WindowVolume(vol,(r0,r1,c0,c1),cache)
        h,w=r1-r0,c1-c0
        inside=(sy>=r0)&(sy<r1)&(sx>=c0)&(sx<c1)
        indices=(sy[inside].astype(np.int64)-r0)*w+sx[inside]-c0
        values=val[inside]
        # Several crop pixels can map onto one source pixel. Numpy's historical
        # indexed assignment retains the last one in input order.
        indices,reverse=np.unique(indices[::-1],return_index=True)
        values=values[len(values)-1-reverse].copy()
        self.lab=SparsePlane((h,w),indices,values,-1)
        self.refresh_points()

    def refresh_points(self):
        self.pos=np.column_stack(np.divmod(self.lab.indices[self.lab.values==1],self.lab.shape[1]))
        self.neg=np.column_stack(np.divmod(self.lab.indices[self.lab.values==0],self.lab.shape[1]))

    def set_explicit(self, sy, sx, ex):
        h,w=self.lab.shape
        inside=ex&(sy>=self.r0)&(sy<self.r0+h)&(sx>=self.c0)&(sx<self.c0+w)
        indices=np.unique((sy[inside].astype(np.int64)-self.r0)*w+sx[inside]-self.c0)
        self.expl=SparsePlane((h,w),indices,np.ones(len(indices),bool),False)

    def explicit_negatives(self):
        if not hasattr(self,'expl'):return np.empty((0,2),np.int64)
        chosen=np.intersect1d(self.expl.indices,self.lab.indices[self.lab.values==0],assume_unique=True)
        return np.column_stack(np.divmod(chosen,self.lab.shape[1]))

    def blank_pixels(self, ys, xs):
        h,w=self.lab.shape
        inside=(ys>=self.r0)&(ys<self.r0+h)&(xs>=self.c0)&(xs<self.c0+w)
        indices=np.unique((ys[inside].astype(np.int64)-self.r0)*w+xs[inside]-self.c0)
        if len(indices):
            self.vol.bad=np.union1d(self.vol.bad,indices)
            _,slots,_=np.intersect1d(self.lab.indices,indices,assume_unique=True,return_indices=True)
            self.lab.values[slots]=-1
            self.refresh_points()
        return int(inside.sum())

    def blank(self, rects):
        h,w=self.lab.shape
        y,x=np.divmod(self.lab.indices,w)
        count=0
        for a,b,c,d in rects:
            a,b=max(0,a-self.c0),max(0,b-self.r0)
            c,d=min(w,c-self.c0),min(h,d-self.r0)
            if a<c and b<d:
                self.vol.rects.append((a,b,c,d))
                self.lab.values[(x>=a)&(x<c)&(y>=b)&(y<d)]=-1
                count+=(c-a)*(d-b)
        if count:self.refresh_points()
        return count
