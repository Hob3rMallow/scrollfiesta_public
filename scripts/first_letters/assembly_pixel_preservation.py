"""Read-only evidence that a publication changed pixels only in its declared rectangles."""
import hashlib
import math

import numpy as np
import tifffile
from PIL import Image


FILES = ('stack.npy', 'base_prob.npy', 'valid.png', 'sheet_ct.tif')
# 'stack.npy' names the line's stack: its stack.npy, or for a windowed pack (region.json "stack": "window",
# 2026-10-21) its fragments over the sheet volume. Both are read through line_stack, so one proof covers either.


def load(path):
    if path.suffix == '.npy':
        return np.load(path, mmap_mode='r')
    if path.suffix == '.png':
        with Image.open(path) as im:
            return np.array(im)
    return tifffile.imread(path)


def load_pack(cu, folder, name):
    return cu.LS.open_line(folder) if name == 'stack.npy' else load(folder/name)


def digest_outside(array, shape, rectangles):
    """Hash every original pixel outside the change set, using bounded row blocks."""
    if tuple(array.shape[:-2]) != tuple(shape[:-2]) or any(a < b for a,b in zip(array.shape[-2:],shape[-2:])):
        raise ValueError('Publication lost original rows, columns or layers')
    h, w = shape[-2:]
    # Wide Windows strip mappings can fault once per page even while copying a
    # logically contiguous span. Read the original extent through the buffered
    # file interface when it fits the publication job's memory allowance. This
    # also avoids reading added rows/columns when verifying a grown strip.
    if (isinstance(array, np.memmap) and array.flags.c_contiguous and
            math.prod(shape)*array.dtype.itemsize <= 8*1024**3):
        original = np.empty(shape, array.dtype)
        target = original.reshape((-1,h,w))
        actual_h,actual_w = array.shape[-2:]
        with open(array.filename,'rb') as stream:
            for plane in range(len(target)):
                stream.seek(array.offset+plane*actual_h*actual_w*array.dtype.itemsize)
                for start in range(0,h,64):
                    rows = min(64,h-start)
                    block = np.fromfile(stream,dtype=array.dtype,count=rows*actual_w)
                    if block.size != rows*actual_w:
                        raise ValueError('Short strip read during pixel preservation')
                    target[plane,start:start+rows] = block.reshape(rows,actual_w)[:,:w]
        array = original
    elif not isinstance(array, np.ndarray) and math.prod(shape)*array.dtype.itemsize <= 8*1024**3:
        # A windowed pack's stack (line_stack.LineStack): the original extent in one read of its chunks, not one
        # read per row block. Same bytes, so the same proof.
        array = array[..., :h, :w]
    digest = hashlib.sha256()
    count = 0
    for y0 in range(0, h, 64):
        y1 = min(h, y0+64)
        keep = np.ones((y1-y0, w), bool)
        for a,b,c,d in rectangles:
            if b < y1 and d > y0:
                keep[max(0,b-y0):min(y1-y0,d-y0), max(0,a):min(w,c)] = False
        # Copy each contiguous row span before boolean indexing. Indexing a
        # memory-mapped stack directly visits different depth planes for each
        # selected pixel and turns a sequential disk read into random faults.
        # The byte order in the proof stays identical to the original method.
        block = np.ascontiguousarray(array[..., y0:y1, :w])
        values = np.ascontiguousarray(block if keep.all() else block[..., keep])
        digest.update(values.view(np.uint8))
        count += values.size
    return dict(shape=list(shape), dtype=str(array.dtype), sha256=digest.hexdigest(), values=count)


def capture(cu, cid, lines, patch, drop):
    """Called under the normal writer leases, before the first label/pixel mutation."""
    path = cu.cdir(cid)/'assembly_before_pixels.json'
    if path.exists():
        return  # A retry must retain evidence from before the transaction began.
    records = {}
    W = cu.ws()
    for line in lines:
        folder = W/'regions'/line
        region = cu.H.read(folder/'region.json')
        changed = cu.removed_rects(region, patch, drop)
        if line == patch['line']:
            px,py = region['page_box'][:2]
            a,b,c,d = patch['page_rect']
            changed.append([a-px,b-py,c-px,d-py])
        files = {}
        for name in FILES:
            cu.report(text=f'Preserving unchanged pixels: {line}, {name}')
            array = load_pack(cu, folder, name)
            files[name] = digest_outside(array, array.shape, changed)
            del array
        records[line] = dict(region=region, changed_rectangles=changed, files=files,
                             stack=cu.LS.WINDOW if cu.LS.is_window(region) else 'npy')
    cu.write_json(path, dict(id=cid, captured_utc=cu.H.now(), lines=records))


def verify(cu, cid):
    proof = cu.H.read(cu.cdir(cid)/'assembly_before_pixels.json')
    patch = cu.state(cid)['patch']
    drop = set(patch['drop_pieces'])
    replaced = set(patch.get('replaces_closeups', []))
    records = {}
    for line, saved in proof['lines'].items():
        folder = cu.ws()/'regions'/line
        current = cu.H.read(folder/'region.json')
        before = saved['region']
        unchanged = [f for f in before['fragments'] if f.get('closeup') not in replaced
                     and (f.get('closeup') or f['piece'] not in drop)]
        if [f for f in current['fragments'] if f.get('closeup') != cid] != unchanged:
            raise ValueError(f'{line}: an unrelated fragment changed')
        files = {}
        for name, expected in saved['files'].items():
            cu.report(text=f'Verifying all unchanged pixels: {line}, {name}')
            array = load_pack(cu, folder, name)
            actual = digest_outside(array, expected['shape'], saved['changed_rectangles'])
            if actual != expected:
                raise ValueError(f'{line}: unrelated pixels changed in {name}')
            # Secondary lines only lose the selected originals; no ghost image
            # or duplicate training material may remain in their old rectangles.
            if line != patch['line']:
                for a,b,c,d in saved['changed_rectangles']:
                    if np.any(array[..., b:d, a:c]):
                        raise ValueError(f'{line}: removed source pixels remain in {name}')
            files[name] = actual
            del array
        records[line] = dict(unchanged_fragments=len(unchanged), files=files,
                             removed_source_pixels_zero=line != patch['line'])
    return dict(passed=True, lines=records)
