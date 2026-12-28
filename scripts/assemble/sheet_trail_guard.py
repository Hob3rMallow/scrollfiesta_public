"""Exclude conflicting sheet owners and discontinuous CT stencils before registration."""
import ctypes as C
from pathlib import Path
import numpy as np
import tifffile
from sheet_trail_grid import need,ssd,sha,read,save,log

# Same physical tolerance used for sheet_layers seam interpolation, at unit pitch.
LIMIT_VOX=4.5

def library(path):
    lib=C.CDLL(str(path))
    v,i,d=C.c_void_p,C.c_int,C.c_double
    lib.trail_blocks.argtypes=[v,i,v,i,v,i,v]
    lib.trail_cover.argtypes=[v,v,v,i,v,i,v,i,i,i,v,v,d]
    lib.trail_cells.argtypes=[v,v,v,i,i,d,v]
    lib.trail_cells.restype=None
    return lib

def ranges(lib,source,blocks):
    by_u=np.full(blocks[-1]['col1'],-1,'i4')
    for k,b in enumerate(blocks):by_u[b['col0']:b['col1']]=k
    runs=[]
    for j in range(0,len(source.f),4000000):
        f=source.f[j:j+4000000]
        dest=np.empty(len(f),'i4')
        need(lib.trail_blocks(source.uv.ctypes.data,len(source.v),f.ctypes.data,len(f),
                              by_u.ctypes.data,len(by_u),dest.ctypes.data)==0,'unexpected face across block boundary')
        starts=np.r_[0,1+np.flatnonzero(np.diff(dest))]
        runs.append(np.column_stack([dest[starts],starts+j,np.r_[starts[1:],len(f)]+j]).astype('i4'))
    table=np.concatenate(runs)
    need(table[:,0].min()>=0 and table[:,0].max()<len(blocks),'unmapped face block')
    order=np.argsort(table[:,0],kind='stable')
    edges=np.r_[0,np.cumsum(np.bincount(table[:,0],minlength=len(blocks)))]
    return [np.ascontiguousarray(table[order[a:b],1:]) for a,b in zip(edges,edges[1:])]

def columns(w,pieces):
    nodes=np.arange(w,dtype='i4')
    cells=nodes.copy()
    for lo,hi,*_,flip in pieces:
        if not flip:continue
        need(0<=lo<hi<=w,'reflection bounds')
        # Node centres and cell centres are half a sample apart.
        nodes[lo:hi]=lo+hi-1-nodes[lo:hi]
        sl=slice(max(0,lo-1),hi)
        cells[sl]=lo+hi-2-cells[sl]
    return nodes,cells

def screen(lib,sources,runs,origin,pos,pieces):
    need(pos.dtype==np.float32 and pos.flags.c_contiguous and pos.shape[0]==3,'TIFXYZ format')
    _,h,w=pos.shape
    nodes,cells=columns(w,pieces)
    bad=np.zeros((h,w),'u1')
    for s,spans in zip(sources,runs,strict=True):
        need(spans.dtype==np.int32 and spans.flags.c_contiguous and spans.shape==(len(spans),2),'runs')
        rc=lib.trail_cover(s.uv.ctypes.data,s.v.ctypes.data,s.f.ctypes.data,len(s.f),
            spans.ctypes.data,len(spans),nodes.ctypes.data,origin,w,h,pos.ctypes.data,bad.ctypes.data,LIMIT_VOX)
        need(rc==0,('face outside exported grid',origin,rc))
    marks=np.zeros((h-1,w-1),'u1')
    lib.trail_cells(pos.ctypes.data,bad.ctypes.data,cells.ctypes.data,w,h,LIMIT_VOX,marks.ctypes.data)
    return marks

def load_positions(ledger):
    h,w=ledger['node_grid']['shape_hw']
    pos=np.empty((3,h,w),'f4')
    root=ssd(ledger['segment'])
    for k,axis in enumerate('zyx'):
        tifffile.imread(ssd(root/(axis+'.tif')),out=pos[k],maxworkers=2)
    return pos

def masks(c,report,dll,root):
    """Return sparse exclusions in block coordinates. Reuse only verified results."""
    lib=library(dll)
    root.mkdir(parents=True,exist_ok=True)
    blocks=report['blocks']
    result=[None]*len(blocks)
    runs=None
    for k in sorted(range(len(blocks)),key=lambda k:-blocks[k]['complete_px']):
        b=blocks[k]
        path=ssd(b['ledger'])
        ledger=read(path)
        need(ledger['node_grid']['origin_uv']==[b['col0'],0] and
             ledger['node_grid']['shape_hw']==[v+1 for v in b['mask_shape']],'unexpected canvas transform')
        seg=ssd(ledger['segment'])
        stamp=dict(campaign=c.key,guard=sha(dll),limit=LIMIT_VOX,ledger=sha(path),
                   nodes=[[p.stat().st_size,p.stat().st_mtime_ns] for p in
                          [ssd(seg/(ax+'.tif')) for ax in 'zyx']])
        key=root/f'b{k:05d}'
        data=key.with_suffix('.npz')
        receipt=key.with_suffix('.json')
        if not receipt.is_file():
            if runs is None:runs=[ranges(lib,s,blocks) for s in c.sources]
            pos=load_positions(ledger)
            flags=screen(lib,c.sources,[r[k] for r in runs],b['col0'],pos,ledger['pieces'])
            del pos
            y,x=np.nonzero(flags)
            reason=flags[y,x]
            del flags
            tmp=key.with_suffix('.pending.npz')
            np.savez_compressed(tmp,x=x.astype('i4'),y=y.astype('i4'),reason=reason)
            tmp.replace(data)
            save(receipt,dict(inputs=stamp,hash=sha(data),both=int((reason==3).sum()),
                collisions=int((reason&1).sum()),jumps=int((reason>1).sum()),count=len(y)))
            log('Checked CT geometry',k,len(y),'flagged cells')
        info=read(receipt)
        need(stamp==info['inputs'] and sha(data)==info['hash'],'stale geometry check')
        result[k]=data
    return result
