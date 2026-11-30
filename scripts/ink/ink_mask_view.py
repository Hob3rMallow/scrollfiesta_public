"""Bounded mask reads, with an exact tiled cache for historical PNG masks.

The region may point at a TIFF anywhere. A generated reference also records
the PNG hash, so an older annotator that replaces valid.png cannot leave a
stale mask in training. Legacy PNG conversion is streamed once per content
hash; subsequent rounds read only the tiles they need.
"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import uuid

import numpy as np
import tifffile

import tif_view as TV

SCHEMA = 'ink-validity-tiles-v1'
ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def tiled_write(path, data, shape, tile, source_hash, *, before_publish=None, reuse_existing=False):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        tifffile.imwrite(tmp,data,shape=shape,dtype=np.uint8,tile=tile,
                         compression='deflate',bigtiff=True,photometric='minisblack',maxworkers=1,
                         metadata=dict(schema=SCHEMA,source_png_sha256=source_hash,axes='YX'))
        if before_publish:
            before_publish()
        if not (reuse_existing and path.is_file()):
            try:
                os.replace(tmp,path)
            except PermissionError:
                # Another worker may have published and opened this identical
                # content-addressed cache while this one was converting it.
                if not (reuse_existing and path.is_file()):
                    raise
    finally:
        tmp.unlink(missing_ok=True)


def write_validity(path, png, valid):
    """Build-time mask reference; the caller already has this bounded region in RAM."""
    h,w = valid.shape
    def data():
        for y in range(0,h,256):
            for x in range(0,w,256):
                tile = np.zeros((256,256),np.uint8)
                part = valid[y:y+256,x:x+256]
                tile[:part.shape[0],:part.shape[1]] = part
                yield tile
    digest = sha256(png)
    tiled_write(path,data(),(h,w),(256,256),digest)
    return dict(path=str(Path(path).resolve()),source_png_sha256=digest)


def cached_png(path, cache_dir=None):
    from closeup_mask import PngMask
    digest = sha256(path)
    cache = Path(cache_dir or os.environ.get('RV2A_MASK_CACHE',ROOT/'output/ink_mask_cache'))
    target = cache/digest[:2]/(digest+'.tif')
    if target.is_file():
        return target
    source = PngMask(path)
    h,w = source.shape
    # PNG predictors require previous rows. Limit the row band's storage to
    # 128 MiB where possible, even for a very wide historical strip.
    rows = max(16,min(256,((128<<20)//w//16)*16))
    def data():
        band = np.empty((rows,w),np.uint8)
        used = 0
        blocks = source.iter_rows()
        try:
            for _, decoded in blocks:
                start = 0
                while start < len(decoded):
                    count = min(rows-used,len(decoded)-start)
                    band[used:used+count] = decoded[start:start+count] > 0
                    used += count
                    start += count
                    if used == rows:
                        for x in range(0,w,256):
                            tile = np.zeros((rows,256),np.uint8)
                            tile[:,:min(256,w-x)] = band[:,x:x+256]
                            yield tile
                        used = 0
            if used:
                for x in range(0,w,256):
                    tile = np.zeros((rows,256),np.uint8)
                    tile[:used,:min(256,w-x)] = band[:used,x:x+256]
                    yield tile
        finally:
            blocks.close()
    def unchanged():
        if sha256(path) != digest:
            raise ValueError(f'{path}: mask changed while preparing tiled reads; retry')
    tiled_write(target,data(),source.shape,(rows,256),digest,before_publish=unchanged,reuse_existing=True)
    return target


@contextmanager
def open_mask(path, shape, cache_dir=None):
    path = Path(path)
    actual = cached_png(path,cache_dir) if path.suffix.lower() == '.png' else path
    view = TV.open_view(actual)
    try:
        if tuple(view.shape) != tuple(shape) or len(view.shape) != 2:
            raise ValueError(f'{path}: mask shape {view.shape} differs from region {shape}')
        yield view
    finally:
        TV.close_view(view)


@contextmanager
def open_validity(reg, cache_dir=None):
    shape = reg['height'],reg['width']
    png = Path(reg['path'])/'valid.png'
    ref = reg.get('validity')
    path = png
    if ref:
        ref = dict(path=ref) if isinstance(ref,str) else ref
        candidate = Path(reg['path'])/ref['path']
        if not ref.get('source_png_sha256') or (candidate.is_file() and sha256(png) == ref['source_png_sha256']):
            path = candidate
    with open_mask(path,shape,cache_dir) as view:
        yield view


def exclusion_path(value, reg):
    if isinstance(value,dict):
        from workspace_lock import geometry_identity
        if value['geometry'] != geometry_identity(reg):
            raise ValueError(f"{reg['name']}: stale exploration mapping; republish the exploration")
        return value['path']
    return value


def points(view, indices):
    """Scattered reads with bounded indexing scratch."""
    out = np.empty(len(indices),bool)
    for start in range(0,len(indices),262144):
        idx = indices[start:start+262144]
        y,x = np.divmod(idx,view.shape[1])
        out[start:start+len(idx)] = view[y,x] > 0
    return out
