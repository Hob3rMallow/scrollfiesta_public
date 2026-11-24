"""Native sheet-colour cuts for ink inference, before normalization/3-D mixing.

Raw CT reads are unchanged. Unknown ownership abstains; configured but missing
sources fail visibly. Cache keys bind geometry, colour generation and engine.
"""
from __future__ import annotations
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import toolchain_env as TE
POLICY='sheet-colour-nearest-v1-anchor2-protect2-seam3'
CONFIG=ROOT/'configs/ink/sheet_colour_masks.json'
CACHE=ROOT/'output/ink_sheet_colour_cache'
TILE=1024
CACHE_SCHEMA='durable-cuts-sha256-v2'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def stamp(path):
    p=TE.local_path(path).resolve();s=p.stat()
    return [str(p),s.st_size,s.st_mtime_ns]
def setting(reg):
    if reg.get('sheet_colour_snapshot'):
        declaration=reg['sheet_colour_snapshot']
        if declaration.get('policy')!=POLICY:raise ValueError('unsupported frozen sheet ownership policy')
        return dict(frozen=declaration)
    if not CONFIG.exists():return None
    matches=[s for s in read(CONFIG)['sources'] if s.get('enabled',True) and reg.get('box')==s['box']]
    if len(matches)>1:raise ValueError('multiple colour sources for one box')
    return matches[0] if matches else None

@lru_cache(maxsize=8)
def colour_generation(root,marker_stamp,directory_stamp):
    # Snapshot all cube stats once per reader process, including in-place changes.
    # A completed generation must remain immutable during an inference job.
    p=Path(root);marker=read(p/'sheet_colours.json')
    if marker.get('policy')!='decouple_v1':raise ValueError('expected stitched decoupler colours')
    files=sorted((q.name,q.stat().st_size,q.stat().st_mtime_ns) for q in p.glob('*.tif'))
    if not files:raise FileNotFoundError(f'no sheet colour cubes in {p}')
    return digest([marker,files])

@lru_cache(maxsize=1)
def engine():
    import engine_audit
    return engine_audit.resolve('sheet_layers')
def source_signature(spec):
    p=TE.local_path(spec['colours']).resolve()
    return colour_generation(str(p),tuple(stamp(p/'sheet_colours.json')),p.stat().st_mtime_ns)
def canvas_shape(led):
    if 'sheet_grid' in led:return led['sheet_grid']['shape_hw']
    if 'node_grid' in led:return [v-1 for v in led['node_grid']['shape_hw']]
    # Older exploration packs contain the segment but no grid dimensions.
    import tifffile
    with tifffile.TiffFile(TE.local_path(led['segment'])/'x.tif') as tif:shape=tif.series[0].shape
    if len(shape)!=2 or min(shape)<2:raise ValueError('ownership requires a two-dimensional node raster')
    return [int(v)-1 for v in shape]
def blocks(reg):
    report=read(TE.local_path(reg['layers_report']))
    if (report.get('depth',21)!=21 or report.get('step_vox',1)!=1 or report.get('offset_vox',0)!=0):
        raise ValueError('sheet colour masking requires offsets -10..10 at unit native voxel spacing')
    if report.get('blocks'):return report['blocks']
    if report.get('ledger'):
        led=read(TE.local_path(report['ledger']))
        return [dict(col0=0,col1=canvas_shape(led)[1],ledger=report['ledger'],depth_normalization=report.get('depth_normalization'))]
    raise ValueError('colour masking requires a tifxyz ledger in the layers report')
def ledger_source(b):
    path=TE.local_path(b['ledger']);led=read(path);win=led.get('window')
    if win and (int(win['col0']),int(win['col1']))!=(b['col0'],b['col1']):
        if str(b.get('k','')).startswith('cu:'):return None
        raise ValueError(f'ledger window disagrees with report: {path}')
    seg=TE.local_path(led['segment']);st=[stamp(seg/f'{a}.tif') for a in 'xyz']
    if b.get('depth_normalization'):st.append(stamp(led['sheet_mask']))
    return led,seg,digest([POLICY,stamp(path),led,st,bool(b.get('depth_normalization'))])
def fingerprint(reg):
    spec=setting(reg)
    if spec is None:return None
    if 'frozen' in spec:return spec['frozen']['fingerprint']
    relevant=[]
    for b in blocks(reg):
        if reg.get('fragments') and not any(f['source'][0]-256<b['col1'] and f['source'][2]+256>b['col0'] for f in reg['fragments']):continue
        src=ledger_source(b)
        if src is not None:relevant.append([b['col0'],b['col1'],src[2]])
    return digest([POLICY,source_signature(spec),relevant,engine()['sha256']])


def inference_identity(reg):
    value=fingerprint(reg)
    return None if value is None else dict(policy=POLICY,fingerprint=value,fill='coordinate-hash')

class Source:
    def __init__(self,reg,spec=None,native=None,cache=CACHE):
        self.spec=spec if spec is not None else setting(reg)
        self.colours=TE.local_path(self.spec['colours']);self.generation=source_signature(self.spec)
        self.native=native or engine();self.cache=Path(cache)
        self.blocks=blocks(reg);self.ledgers={};self.tiles=OrderedDict()
        self.tile_memory_lock=threading.RLock()
    def tile(self,seg,key,H,W,y,x):
        h,w=min(TILE,H-y),min(TILE,W-x)
        binding=digest([CACHE_SCHEMA,key,self.generation,self.native['sha256']]);cache_key=(binding,y,x)
        with self.tile_memory_lock:
            if cache_key in self.tiles:
                self.tiles.move_to_end(cache_key);return self.tiles[cache_key]
        dest=self.cache/binding/f'{y}_{x}_{h}_{w}.cuts'
        cache_error='not read'
        def cached():
            nonlocal cache_error
            try:
                receipt=read(dest.with_suffix('.json'));data=dest.read_bytes()
                if (receipt.get('binding')!=binding or len(data)!=2*h*w or
                        receipt.get('sha256')!=hashlib.sha256(data).hexdigest()):
                    cache_error=f'binding={receipt.get("binding")}, bytes={len(data)}/{2*h*w}, sha256={hashlib.sha256(data).hexdigest()}, expected={receipt.get("sha256")}'
                    return None
                return np.frombuffer(data,np.int8).reshape(2,h,w)
            except (OSError,ValueError,UnicodeError) as exc:
                cache_error=f'{type(exc).__name__}: {exc}'
                return None
        # A sampled batch may request one native tile from several threads or
        # Source instances. Protect the data/receipt pair across processes too;
        # unrelated tiles still build in parallel.
        from workspace_lock import locked,write_json_rebuildable
        with locked(dest.with_suffix('.lock'),timeout=None):
            a=cached()
            if a is None:
                tmp=dest.with_suffix('.part.'+uuid.uuid4().hex)
                try:
                    r=subprocess.run([str(TE.local_path(self.native['path'])),'--sheet-colour-cuts',str(seg),str(self.colours),
                                      str(y),str(x),str(h),str(w),str(tmp)],check=True,capture_output=True,text=True,creationflags=TE.NO_WINDOW)
                    if tmp.stat().st_size!=2*h*w:raise ValueError('incomplete native colour cut output')
                    stats=json.loads(r.stdout.strip().splitlines()[-1]);data=tmp.read_bytes()
                    # This cache is rebuildable: no disk flush, but every read
                    # still verifies the binding, byte count and SHA-256.
                    deadline=time.monotonic()+5
                    while True:
                        try:
                            os.replace(tmp,dest)
                            break
                        except PermissionError:
                            if time.monotonic()>=deadline:raise
                            time.sleep(.05)
                    write_json_rebuildable(dest.with_suffix('.json'),dict(schema=CACHE_SCHEMA,binding=binding,
                        sha256=hashlib.sha256(data).hexdigest(),policy=POLICY,geometry=key,colours=self.generation,
                        engine=self.native,window=[x,y,w,h],stats=stats))
                finally:tmp.unlink(missing_ok=True)
                # Older workers and Windows readers may briefly deny access.
                # Retry the verified read, never accept the unchecked buffer.
                deadline=time.monotonic()+5
                while True:
                    a=cached()
                    if a is not None:break
                    if time.monotonic()>=deadline:
                        raise OSError(f'Native ownership cache failed checksum readback: {dest}: {cache_error}')
                    time.sleep(.05)
        with self.tile_memory_lock:
            self.tiles[cache_key]=a
            while len(self.tiles)>32:self.tiles.popitem(last=False)
        return a
    def canvas(self,src,y0,x0,y1,x1):
        led,seg,key=src;H,W=canvas_shape(led);out=np.zeros((2,y1-y0,x1-x0),np.int8)
        for y in range(y0//TILE*TILE,min(y1,H),TILE):
            for x in range(x0//TILE*TILE,min(x1,W),TILE):
                a=self.tile(seg,key,H,W,y,x);top,left=max(y,y0),max(x,x0)
                bottom,right=min(y+a.shape[1],y1),min(x+a.shape[2],x1)
                out[:,top-y0:bottom-y0,left-x0:right-x0]=a[:,top-y:bottom-y,left-x:right-x]
        return out
    def cuts(self,origin,shape,*,mesh_order=False):
        y0,x0=map(int,origin);h,w=shape;y1,x1=y0+h,x0+w
        if min(y0,x0,h,w)<0:raise ValueError('negative source window')
        out=np.zeros((2,h,w),np.int8)
        for b in self.blocks:
            a,z=max(x0,b['col0']),min(x1,b['col1'])
            if a>=z:continue
            lk=b['ledger']
            if lk not in self.ledgers:self.ledgers[lk]=ledger_source(b)
            src=self.ledgers[lk]
            if src is None:continue
            led=src[0];H,W=canvas_shape(led);bottom=min(y1,H)
            if y0>=bottom:continue
            a-=b['col0'];z-=b['col0']
            pieces=[dict(zip(led['piece_fields'],p)) for p in led['pieces']]
            ranges=sorted((int(p['col0'])-1,int(p['col1'])) for p in pieces if p['reflected'])
            boundaries=sorted({a,z,*[v for pair in ranges for v in pair if a<v<z]})
            for left,right in zip(boundaries[:-1],boundaries[1:]):
                r=next((r for r in ranges if r[0]<=left and right<=r[1]),None)
                cx0,cx1=(r[0]+r[1]-right,r[0]+r[1]-left) if r else (left,right)
                block=self.canvas(src,y0,cx0,bottom,cx1)
                if r:block=block[:,:,::-1]
                if not mesh_order and led.get('layers_reversed'):block=-block[::-1]
                if not mesh_order and b.get('depth_normalization'):
                    import tif_view as TV
                    mask=TV.open_view(TE.local_path(led['sheet_mask']))
                    try:rev=np.asarray(mask[y0:bottom,left:right])==0
                    finally:TV.close_view(mask)
                    block[:,rev]=-block[::-1,rev]
                dest=left+b['col0']-x0;out[:,:bottom-y0,dest:dest+right-left]=block
        ans=out.astype(np.float32);ans[out==0]=np.nan
        return ans[0],ans[1]

    def point_cuts(self,rows,cols,*,mesh_order=False):
        rows,cols=np.asarray(rows,np.int64),np.asarray(cols,np.int64)
        if rows.shape!=cols.shape:raise ValueError('point rows and columns differ')
        out=np.full((2,rows.size),np.nan,np.float32)
        tiles=np.stack([rows//TILE,cols//TILE],axis=1)
        unique,inverse=np.unique(tiles,axis=0,return_inverse=True)
        for i,(ty,tx) in enumerate(unique):
            if min(ty,tx)<0:continue
            k=np.flatnonzero(inverse==i);y,x=int(ty*TILE),int(tx*TILE)
            a,b=self.cuts((y,x),(TILE,TILE),mesh_order=mesh_order)
            out[0,k]=a[rows[k]-y,cols[k]-x];out[1,k]=b[rows[k]-y,cols[k]-x]
        return out[0],out[1]

class Context:
    """Raw reads plus their surface provenance; no masking until model input."""
    def __init__(self,volume,reg):
        self.volume=volume;self.colour_region=reg;self.ownership_source=None
        self.shape=volume.shape;self.dtype=volume.dtype
    def __getitem__(self,key):return self.volume[key]
    def __getattr__(self,key):return getattr(self.volume,key)

class FrozenSource:
    """Portable copies of native cut tiles for the ordinary worker reader."""
    def __init__(self,declaration):
        import zarr
        self.root=TE.local_path(declaration['path'])
        self.meta=read(self.root/'ownership.json')
        if self.meta['policy']!=POLICY or self.meta['fingerprint']!=declaration['fingerprint']:
            raise ValueError('frozen ownership provenance differs from the region')
        self.tiles={tuple(v) for v in self.meta['tiles']}
        self.array=zarr.open(str(self.root/'cuts.zarr'),mode='r')
    def cuts(self,origin,shape,*,mesh_order=False):
        if mesh_order:raise ValueError('frozen render-order cuts are not a label-transfer geometry source')
        y,x=map(int,origin);h,w=map(int,shape)
        if min(y,x,h,w)<0 or y+h>self.array.shape[1] or x+w>self.array.shape[2]:
            raise ValueError('ownership read outside frozen volume')
        for ty in range(y//TILE,(y+h+TILE-1)//TILE):
            for tx in range(x//TILE,(x+w+TILE-1)//TILE):
                if (ty,tx) not in self.tiles:raise ValueError('ownership tile was not included in the frozen snapshot')
        out=np.asarray(self.array[:,y:y+h,x:x+w],np.float32);out[out==0]=np.nan
        return out[0],out[1]

def from_region(reg):
    spec=setting(reg)
    if spec is None:raise ValueError(f"no enabled sheet colour source for {reg.get('box')}")
    return FrozenSource(spec['frozen']) if 'frozen' in spec else Source(reg,spec)

def freeze(reg,dest,rects,margin,portable=str):
    """Copy native results, with complete tile coverage, into a frozen input bundle."""
    if setting(reg) is None:return None
    import zarr
    before=fingerprint(reg);source=from_region(reg);dest=Path(dest)
    shape=read(TE.local_path(reg['zarr'])/'.zarray')['shape']
    tiles=set()
    for x0,y0,x1,y1 in rects:
        y0,x0=max(0,int(y0)-margin),max(0,int(x0)-margin)
        y1,x1=min(shape[1],int(y1)+margin),min(shape[2],int(x1)+margin)
        tiles.update((y,x) for y in range(y0//TILE,(y1+TILE-1)//TILE)
                     for x in range(x0//TILE,(x1+TILE-1)//TILE))
    dest.mkdir(parents=True,exist_ok=True)
    out=zarr.open(str(dest/'cuts.zarr'),mode='w',shape=(2,*shape[1:]),chunks=(2,TILE,TILE),dtype='i1',fill_value=0,zarr_format=2)
    for i,(ty,tx) in enumerate(sorted(tiles),1):
        y,x=ty*TILE,tx*TILE;h,w=min(TILE,shape[1]-y),min(TILE,shape[2]-x)
        cuts=np.asarray(source.cuts((y,x),(h,w)))
        out[:,y:y+h,x:x+w]=np.nan_to_num(cuts,nan=0).astype(np.int8)
        if i%32==0:print(f'[orch] status sheet ownership snapshot: {i}/{len(tiles)} tiles',flush=True)
    if fingerprint(reg)!=before:raise ValueError('surface changed during ownership snapshot')
    meta=dict(policy=POLICY,fingerprint=before,tiles=sorted(tiles),shape=list(out.shape),normal_frame='render')
    (dest/'ownership.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return dict(policy=POLICY,fingerprint=before,path=portable(dest))

def for_model(volume,model):
    """Configured geometry is authoritative, including for older checkpoints.

    Checkpoint boxes record training provenance; they must not disable an enabled
    source on a new revision. A declared required source may never silently vanish.
    """
    declaration=getattr(model,'sheet_colour_mask',None)
    if declaration and declaration.get('policy')!=POLICY:raise ValueError('unsupported checkpoint sheet ownership policy')
    v=volume
    while not isinstance(v,Context):
        v=getattr(v,'vol',getattr(v,'volume',None))
        if v is None:
            if declaration:raise ValueError('sheet-aware checkpoint requires source surface provenance')
            return None
    if setting(v.colour_region) is None:
        if declaration and v.colour_region.get('box') in declaration['boxes']:
            raise ValueError('checkpoint requires unavailable sheet colour source')
        return None
    if v.ownership_source is None:
        v.ownership_source=from_region(v.colour_region)
    return v.ownership_source


def training_mask(declaration,sheet_aware):
    """Pin the same coordinate fill used by inference before saving a model."""
    if not sheet_aware:return declaration
    if not declaration:raise ValueError('sheet-aware training requires turn-mask preprocessing')
    import turnmask as TM
    checked=TM.check_declaration(declaration)
    return TM.declaration(dict(checked['params'],NOISE_KIND='hash'),checked['kc'],checked['depth'])

class Volume:
    def __init__(self,volume,source):
        self.volume=volume;self.source=source;self.shape=volume.shape;self.dtype=volume.dtype
        if self.shape[0]!=21:raise ValueError('sheet colour policy requires the 21-layer unit-step render')
    def __getitem__(self,key):return self.volume[key]
    def colour_cuts(self,origin,shape):return self.source.cuts(origin,shape)
def wrap(volume,reg):
    return Volume(volume,from_region(reg))
