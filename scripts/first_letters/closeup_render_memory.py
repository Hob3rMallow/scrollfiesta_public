"""Size-aware scheduling evidence for native close-up render jobs (no geometry changes)."""
import hashlib
import math
from pathlib import Path
import struct

import numpy as np

SCHEMA='closeup-render-memory-v1'
CHUNK=128
RAW_PAD=116.4                 # 21 layers, 1-voxel step, 64-pixel apron: native ic_stage_render.
RASTER_MARGIN=72
GIB=1 << 30


def bucket(value):
    value=max(1,int(value))
    return 1 << (value-1).bit_length()


def surface_size(path):
    """Scan only XYZ/UV in bounded bands, following the native render and CubeTable dimensions."""
    path=Path(path);before=path.stat()
    with path.open('rb') as file:
        magic,version,endian,flags,header,nv,nf,xyz_offset,uv_offset,face_offset=struct.unpack('<8sIIIIQQQQQ',file.read(64))
    uv_bytes=16 if flags&2 else 8
    if (magic!=b'VESMESH1' or version!=1 or endian!=0x01020304 or header!=64 or flags not in (1,3) or
            not nv or xyz_offset!=64 or uv_offset!=64+12*nv or face_offset!=uv_offset+uv_bytes*nv or
            before.st_size!=face_offset+12*nf):
        raise ValueError('Render memory sizing requires a complete UV-carrying VESMESH1')
    xyz=np.memmap(path,mode='r',dtype='<f4',offset=xyz_offset,shape=(nv,3))
    uv=np.memmap(path,mode='r',dtype='<f8' if flags&2 else '<f4',offset=uv_offset,shape=(nv,2))
    lo=np.full(3,np.inf);hi=np.full(3,-np.inf);umax=np.zeros(2)
    try:
        for start in range(0,nv,65536):
            points=xyz[start:start+65536];coords=uv[start:start+65536]
            if not np.isfinite(points).all() or not np.isfinite(coords).all():
                raise ValueError('Render memory sizing found nonfinite mesh coordinates')
            lo=np.minimum(lo,points.min(0));hi=np.maximum(hi,points.max(0));umax=np.maximum(umax,coords.max(0))
        del points,coords
    finally:
        xyz._mmap.close();uv._mmap.close()
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('The final surface changed during render memory sizing')
    first=np.floor_divide(np.floor(lo-RAW_PAD).astype(np.int64)-1,CHUNK)
    last=np.floor_divide(np.ceil(hi+RAW_PAD).astype(np.int64)+1,CHUNK)
    dims=last-first+1
    chunks=math.prod(map(int,dims))
    width,height=map(int,np.ceil(umax).astype(np.int64)+RASTER_MARGIN)
    return dict(path=str(path.resolve()),bytes=before.st_size,mtime_ns=before.st_mtime_ns,
                vertices=int(nv),faces=int(nf),xyz_min_zyx=lo.tolist(),xyz_max_zyx=hi.tolist(),
                raster_shape_hw=[height,width],raster_pixels=width*height,
                raw_chunk_first_zyx=first.tolist(),raw_chunk_last_zyx=last.tolist(),raw_table_chunks=chunks,
                raw_table_bytes=chunks*CHUNK**3,
                raw_extent_policy='complete padded bounding box, including missing and outside-volume chunks')


def plan(size, *, sheet, engine, threads, fallback_gb, cache_gb=24):
    """Use actual native RAW-box/raster requirements with 10% margin once the mesh exists.

    CubeTable prewarms the full padded world box. Dense raster/tile storage and
    face/vertex working arrays are additional. Comparable histories require all
    these dimensions, the frozen engine, render parallelism and cache setting.
    """
    engine=str(engine or 'unknown')
    engine_key=engine[:16] if len(engine)==64 else hashlib.sha256(engine.encode()).hexdigest()[:16]
    prefix=f'closeup:render:size-v1:{sheet}:engine-{engine_key}:threads-{int(threads)}:cache-{float(cache_gb):g}'
    if size is None:
        return dict(schema=SCHEMA,complete=False,mem_gb=float(fallback_gb),
                    mem_key=prefix+':pending',reason='Final surface is pending; resize before render dependency completes')
    raw=int(size['raw_table_bytes']);pixels=int(size['raster_pixels'])
    nv,nf=int(size['vertices']),int(size['faces'])
    model_gb=3+(raw+192*pixels+128*nv+128*nf)/GIB
    claim=float(math.ceil(1.1*model_gb))
    key=prefix+f':raw-{bucket(raw)}:pixels-{bucket(pixels)}:verts-{bucket(nv)}:faces-{bucket(nf)}'
    return dict(schema=SCHEMA,complete=True,mem_gb=claim,mem_key=key,surface=size,
                fallback_gb=float(fallback_gb),native_working_estimate_gb=model_gb,estimate_margin=1.1,
                coefficients=dict(base_gb=3,raw_bytes_per_voxel=1,raster_bytes_per_pixel=192,
                                  bytes_per_vertex=128,bytes_per_face=128))
