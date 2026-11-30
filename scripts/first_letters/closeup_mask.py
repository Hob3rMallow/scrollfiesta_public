"""Bounded reads and immutable window snapshots of the original strip mask."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import struct
import uuid
import zlib

import imagecodecs
import numpy as np
import tifffile
import zarr
from PIL import Image

import fragment_turn as FT
import line_stack as LS
import tif_view as TV

TILE = 512
SCHEMA = 'closeup-source-valid-window-v1'
PNG_BLOCK_BYTES = 8 << 20


@contextmanager
def raster(path):
    mask = TV.open_view(path)
    try:
        yield mask
    finally:
        TV.close_view(mask)


def tiles(rect, edge=TILE):
    x0, y0, x1, y1 = map(int, rect)
    for y in range(y0, y1, edge):
        for x in range(x0, x1, edge):
            yield x, y, min(x + edge, x1), min(y + edge, y1)


class OriginalMask:
    """A mask on the strip grid; later fragments overwrite earlier fragments exactly."""
    def __init__(self, path, fragments, shape):
        self.path = Path(path)
        self.fragments = fragments
        self.shape = tuple(map(int, shape))

    def window(self, rect, source=None):
        if source is None:
            with raster(self.path) as source:
                return self.window(rect, source)
        x0, y0, x1, y1 = map(int, rect)
        valid = np.zeros((y1-y0, x1-x0), bool)
        for f in self.fragments:
            c0, r0, c1, r1 = f['crop']
            a, b, c, d = max(x0,c0), max(y0,r0), min(x1,c1), min(y1,r1)
            if a >= c or b >= d:
                continue
            u0, v0, u1, v1 = LS.source_rect(f, a, b, c, d)
            valid[b-y0:d-y0, a-x0:c-x0] = FT.apply(
                np.asarray(source[v0:v1, u0:u1]) > 0, FT.turn_of(f))
        return valid

    def count(self, rect):
        with raster(self.path) as source:
            return sum(int(self.window(tile, source).sum()) for tile in tiles(rect))

    def __getitem__(self, key):
        rows, cols = key
        if not isinstance(rows, slice) or not isinstance(cols, slice):
            raise TypeError('OriginalMask reads rectangular slice windows')
        y0, y1, sy = rows.indices(self.shape[0])
        x0, x1, sx = cols.indices(self.shape[1])
        if sy != 1 or sx != 1:
            raise ValueError('OriginalMask windows have unit stride')
        return self.window((x0,y0,x1,y1))


def count(valid, rect):
    if isinstance(valid, OriginalMask):
        return valid.count(rect)
    x0,y0,x1,y1 = map(int,rect)
    return int(valid[y0:y1,x0:x1].sum())


def freeze(path, valid, rect):
    """Stream a selected window into a TIFF; only a complete file is published."""
    path = Path(path)
    rect = list(map(int,rect))
    x0,y0,x1,y1 = rect
    metadata = dict(schema=SCHEMA, rect=rect, line_shape=list(valid.shape), axes='YX')
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        context = raster(valid.path) if isinstance(valid, OriginalMask) else nullcontext(None)
        with context as source:
            def data():
                for a,b,c,d in tiles(rect):
                    block = (valid.window((a,b,c,d), source) if isinstance(valid, OriginalMask)
                             else valid[b:d,a:c])
                    tile = np.zeros((TILE,TILE),np.uint8)
                    np.multiply(block,255,out=tile[:d-b,:c-a],casting='unsafe')
                    yield tile
            tifffile.imwrite(tmp, data(), shape=(y1-y0,x1-x0), dtype=np.uint8,
                             tile=(TILE,TILE), compression='deflate', bigtiff=True,
                             photometric='minisblack', metadata=metadata, maxworkers=1)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


class FrozenMask:
    """Frozen validity sampled in original strip coordinates without loading the line."""
    def __init__(self, path, rect=None, shape=None):
        self.path = Path(path)
        with tifffile.TiffFile(path) as tif:
            meta = json.loads(tif.pages[0].description)
            if meta.get('schema') != SCHEMA:
                raise ValueError('Unknown frozen source mask schema')
            self.rect = list(map(int,meta['rect']))
            self.shape = tuple(map(int,meta['line_shape']))
            x0,y0,x1,y1 = self.rect
            if tif.series[0].shape != (y1-y0,x1-x0):
                raise ValueError('Frozen source mask dimensions changed')
        if rect is not None and list(rect) != self.rect:
            raise ValueError('Frozen source mask selection changed')
        if shape is not None and tuple(shape) != self.shape:
            raise ValueError('Frozen source mask line dimensions changed')

    def __getitem__(self, key):
        ys,xs = (np.asarray(v,np.int64) for v in key)
        ys,xs = np.broadcast_arrays(ys,xs)
        x0,y0,x1,y1 = self.rect
        if np.any((ys<y0)|(ys>=y1)|(xs<x0)|(xs>=x1)):
            raise ValueError('Frozen source mask sampled outside its retained window')
        answer = np.empty(ys.size,bool)
        yy,xx = ys.ravel()-y0,xs.ravel()-x0
        with raster(self.path) as source:
            for i in range(0,ys.size,65536):
                index = (yy[i:i+65536],xx[i:i+65536])
                answer[i:i+65536] = (source.vindex[index] if hasattr(source,'vindex') else source[index]) > 0
        return answer.reshape(ys.shape)


def _png_chunk(kind, data):
    return (struct.pack('>I',len(data))+kind+data+
            struct.pack('>I',zlib.crc32(data,zlib.crc32(kind)) & 0xffffffff))


def _png_filtered_blocks(path, row_bytes, block_rows):
    """Bounded zlib inflation; PNG filtering stays in the existing native codec."""
    target = row_bytes*block_rows
    pending = bytearray()
    inflater = zlib.decompressobj()
    with Path(path).open('rb') as file:
        if file.read(8) != b'\x89PNG\r\n\x1a\n':
            raise ValueError('Invalid source-mask PNG signature')
        while True:
            header = file.read(8)
            if len(header) != 8:
                raise ValueError('Truncated source-mask PNG')
            length,kind = struct.unpack('>I4s',header)
            if kind == b'IDAT':
                remaining = length
                while remaining:
                    data = file.read(min(65536,remaining))
                    if not data:
                        raise ValueError('Truncated source-mask PNG data')
                    remaining -= len(data)
                    while data:
                        pending.extend(inflater.decompress(data,target-len(pending)))
                        data = inflater.unconsumed_tail
                        if len(pending) == target:
                            yield bytes(pending)
                            pending.clear()
            else:
                file.seek(length,1)
            if len(file.read(4)) != 4:
                raise ValueError('Truncated source-mask PNG checksum')
            if kind == b'IEND':
                break
        pending.extend(inflater.flush())
        if pending:
            if len(pending)%row_bytes:
                raise ValueError('Incomplete source-mask PNG row')
            yield bytes(pending)


class PngMask:
    """Sample an existing grayscale mask with bounded RAM and byte-exact native PNG filtering.

    Each block is decoded with its preceding decoded row prepended, preserving
    Up/Average/Paeth predictors across block boundaries. No full-line image is made.
    """
    def __init__(self,path):
        self.path = Path(path)
        with self.path.open('rb') as file:
            header = file.read(33)
        if len(header) != 33 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
            raise ValueError('Invalid source-mask PNG header')
        w,h,depth,color,compression,filtering,interlace = struct.unpack('>IIBBBBB',header[16:29])
        if depth not in (1,8) or (color,compression,filtering,interlace) != (0,0,0,0):
            raise ValueError('Source mask must be a noninterlaced 1-bit or 8-bit grayscale PNG')
        self.shape = (h,w)
        self.bit_depth = depth
        with Image.open(path) as image:
            image.verify()                   # Check every chunk's CRC without a full image allocation.

    def __getitem__(self,key):
        ys,xs = np.broadcast_arrays(*(np.asarray(v,np.int64) for v in key))
        h,w = self.shape
        if np.any((ys<0)|(ys>=h)|(xs<0)|(xs>=w)):
            raise ValueError('PNG mask sampled outside its image')
        answer = np.empty(ys.size,bool)
        if not ys.size:
            return answer.reshape(ys.shape)
        yy,xx = ys.ravel(),xs.ravel()
        order = np.argsort(yy,kind='stable')
        ordered_y = yy[order]
        blocks = self.iter_rows()
        end = 0
        try:
            for start, decoded in blocks:
                rows = len(decoded)
                ids = order[np.searchsorted(ordered_y,start):np.searchsorted(ordered_y,start+rows)]
                answer[ids] = decoded[yy[ids]-start,xx[ids]] > 0
                end = start + rows
                if end > ordered_y[-1]:
                    break
        finally:
            blocks.close()
        if end <= ordered_y[-1]:
            raise ValueError('Source-mask PNG has too few decoded rows')
        return answer.reshape(ys.shape)

    def iter_rows(self):
        """Yield (first row, decoded rows) without allocating the entire mask."""
        h,w = self.shape
        row_bytes = (w*self.bit_depth+7)//8
        block_rows = max(1,min(64,PNG_BLOCK_BYTES//(w+1)))
        previous = bytes(row_bytes)
        start = 0
        blocks = _png_filtered_blocks(self.path,row_bytes+1,block_rows)
        try:
            for filtered in blocks:
                rows = len(filtered)//(row_bytes+1)
                if start + rows > h:
                    raise ValueError('Source-mask PNG has too many decoded rows')
                header = struct.pack('>IIBBBBB',w,rows+1,self.bit_depth,0,0,0,0)
                data = zlib.compress(b'\0'+previous+filtered,level=0)
                png = b'\x89PNG\r\n\x1a\n'+_png_chunk(b'IHDR',header)+_png_chunk(b'IDAT',data)+_png_chunk(b'IEND',b'')
                decoded = imagecodecs.png_decode(png)
                previous = (np.packbits(decoded[-1]>0).tobytes() if self.bit_depth == 1 else decoded[-1].tobytes())
                yield start, decoded[1:]
                start += rows
        finally:
            blocks.close()
        if start != h:
            raise ValueError('Source-mask PNG has too few decoded rows')
