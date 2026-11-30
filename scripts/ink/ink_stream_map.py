"""Bounded whole-strip maps on the original fragment patch grids."""
import os
from collections import OrderedDict
from pathlib import Path
import uuid

import numpy as np
import tifffile


class AxisGrid:
    """readerv2_annotate.origins without allocating a whole-scroll list."""
    def __init__(self, lo, hi, n, patch, stride):
        self.patch, self.stride = patch, stride
        a = max(0, min(lo-patch//4, n-patch))
        b = max(0, min(hi-patch+patch//4, n-patch))
        if b < a:
            a = b = max(0, min((lo+hi)//2-patch//2, n-patch))
        self.a, self.b = a, b
        self.last = (b-a)//stride

    def overlap(self, lo, hi):
        first = max(0, (lo-self.patch+1-self.a+self.stride-1)//self.stride)
        last = min(self.last, (hi-1-self.a)//self.stride)
        out = [self.a+i*self.stride for i in range(first, last+1)]
        if self.b != self.a+self.last*self.stride and self.b < hi and self.b+self.patch > lo:
            out.append(self.b)
        return out


class SparseBadMask:
    """Only painted bad pixels are stored; reads return a bounded rectangle."""
    def __init__(self, shape, indices):
        self.shape = tuple(map(int, shape))
        self.indices = np.asarray(indices, np.int64)

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2 or not all(isinstance(k, slice) for k in key):
            raise IndexError('bad mask reads take two slices')
        y0, y1, sy = key[0].indices(self.shape[0])
        x0, x1, sx = key[1].indices(self.shape[1])
        if sy != 1 or sx != 1:
            raise IndexError('bad mask reads take unit-stride slices')
        out = np.zeros((max(0, y1-y0), max(0, x1-x0)), bool)
        if not out.size:
            return out
        w = self.shape[1]
        a, b = np.searchsorted(self.indices, [y0*w, y1*w])
        yy, xx = np.divmod(self.indices[a:b], w)
        keep = (xx >= x0) & (xx < x1)
        out[yy[keep]-y0, xx[keep]-x0] = True
        return out


class CropPredictor:
    """Each tile keeps every overlapping patch from each WHOLE fragment's grid.

    Inferring a tile as a fresh crop would shift the patch grid and create seams.
    Source-space context, turns, and last-fragment-wins semantics stay unchanged.
    """
    def __init__(self, A, model, vol, fragments, rect, dev, reverse=False, cache_bytes=256 << 20):
        from ink import ink_context as IC
        self.A, self.model, self.vol = A, model, vol
        self.dev, self.reverse, self.rect = dev, reverse, tuple(rect)
        patch, stride = IC.geometry(model)
        self.patch = patch
        if cache_bytes < A.PREDICT_BLOCK_PX*4:
            raise ValueError('map cache must hold at least one inference block')
        self.cache, self.cache_limit, self.cache_bytes = OrderedDict(), int(cache_bytes), 0
        self.cache_hits, self.cache_peak_bytes = 0, 0
        self.disk_cache = None
        self.disk_cache_hits = 0
        self.plans = []
        x0, y0, x1, y1 = rect
        for order, f in enumerate(fragments):
            c0, r0, c1, r1 = f['crop']
            a, b, c, d = max(c0, x0), max(r0, y0), min(c1, x1), min(r1, y1)
            if a >= c or b >= d:
                continue
            s0, t0, s1, t1 = A.LS.source_rect(f, a, b, c, d)
            rows, cols = A.prediction_block_shape(s1-s0, patch, A.block_cols(t1-t0))
            self.plans.append(dict(order=order, f=f, rect=(a, b, c, d), source=(s0, t0, s1, t1), block=(rows, cols),
                                   ys=AxisGrid(t0, t1, vol.shape[1], patch, stride),
                                   xs=AxisGrid(s0, s1, vol.shape[2], patch, stride)))
        self.patch_calls = 0
        self.max_source_pixels = 0

    def _source_part(self, plan, rect):
        """Read cached original inference blocks, independent of TIFF tile size.

        Changing inference blocks changes fp16 batch grouping slightly even on a
        fixed patch grid. Keeping these blocks preserves the established pixels.
        """
        s0, t0, s1, t1 = rect
        left, top, right, bottom = plan['source']
        rows, cols = plan['block']
        result = np.zeros((t1-t0, s1-s0), np.float32)
        for ix in range((s0-left)//cols, (s1-left-1)//cols+1):
            a, b = left+ix*cols, min(right, left+(ix+1)*cols)
            for iy in range((t0-top)//rows, (t1-top-1)//rows+1):
                y, z = top+iy*rows, min(bottom, top+(iy+1)*rows)
                key = (plan['order'], iy, ix)
                block = self.cache.pop(key, None)
                if block is None:
                    saved = self.disk_cache / ('_'.join(map(str, key))+'.npy') if self.disk_cache else None
                    if saved is not None and saved.exists():
                        block = np.load(saved, allow_pickle=False)
                        self.disk_cache_hits += 1
                    else:
                        ys, xs = plan['ys'].overlap(y, z), plan['xs'].overlap(a, b)
                        prob, ya, xa = self.A.patch_prob(self.model, self.vol, ys, xs, self.dev, self.reverse)
                        block = np.array(prob[y-ya:z-ya, a-xa:b-xa], copy=True, order='C')
                        del prob
                        self.patch_calls += 1
                        self.max_source_pixels = max(self.max_source_pixels,
                                                     (ys[-1]-ys[0]+self.patch)*(xs[-1]-xs[0]+self.patch))
                        if saved is not None:
                            np.save(saved, block, allow_pickle=False)
                    while self.cache_bytes+block.nbytes > self.cache_limit and self.cache:
                        self.cache_bytes -= self.cache.popitem(last=False)[1].nbytes
                    self.cache_bytes += block.nbytes
                    self.cache_peak_bytes = max(self.cache_peak_bytes, self.cache_bytes)
                else:
                    self.cache_hits += 1
                self.cache[key] = block
                p, q, r, s = max(s0, a), min(s1, b), max(t0, y), min(t1, z)
                result[r-t0:s-t0, p-s0:q-s0] = block[r-y:s-y, p-a:q-a]
        return result

    def predict(self, rect, valid=None, plans=None):
        x0, y0, x1, y1 = rect
        out = np.zeros((y1-y0, x1-x0), np.float32)
        for p in self.plans if plans is None else plans:
            c0, r0, c1, r1 = p['rect']
            a, b, c, d = max(c0, x0), max(r0, y0), min(c1, x1), min(r1, y1)
            if a >= c or b >= d:
                continue
            if valid is not None and not valid[b-y0:d-y0, a-x0:c-x0].any():
                continue
            s0, t0, s1, t1 = self.A.LS.source_rect(p['f'], a, b, c, d)
            prob = self._source_part(p, (s0, t0, s1, t1))
            out[b-y0:d-y0, a-x0:c-x0] = self.A.FT.apply(prob,
                                                       self.A.FT.turn_of(p['f']))
        return out

    def rows(self, tile):
        """Sweep the fragment intervals so unrelated strip rows need no per-tile scan."""
        x0, y0, x1, y1 = self.rect
        starts = sorted(self.plans, key=lambda p: p['rect'][1])
        active, next_start = [], 0
        for y in range(y0, y1, tile):
            bottom = min(y1, y+tile)
            active = [p for p in active if p['rect'][3] > y]
            while next_start < len(starts) and starts[next_start]['rect'][1] < bottom:
                p = starts[next_start]
                if p['rect'][3] > y:
                    active.append(p)
                next_start += 1
            active.sort(key=lambda p: p['order'])
            yield y, bottom, active


def write_map(path, predictor, valid, bad, *, tile=1024, progress=None):
    """Write compressed TIFF tiles atomically, keeping no whole-strip pixel array."""
    if type(tile) is not int or tile <= 0 or tile % 16:
        raise ValueError('map tile size must be a positive multiple of 16')
    x0, y0, x1, y1 = predictor.rect
    shape = (y1-y0, x1-x0)
    if (x0, y0) != (0, 0) or tuple(valid.shape) != shape or tuple(bad.shape) != shape:
        raise ValueError('whole-strip map and masks must share the origin and shape')
    counts = dict(tiles=0, skipped_tiles=0, valid_px=0, ink_px=0)
    total = ((shape[0]+tile-1)//tile)*((shape[1]+tile-1)//tile)
    if progress:
        progress(0, total)

    def data():
        for y, bottom, plans in predictor.rows(tile):
            for x in range(0, shape[1], tile):
                right = min(shape[1], x+tile)
                keep = (np.asarray(valid[y:bottom, x:right]) > 0) & ~bad[y:bottom, x:right]
                result = np.zeros((tile, tile), np.uint8)
                if keep.any():
                    prob = predictor.predict((x, y, right, bottom), keep, plans)
                    a = np.clip(np.rint(prob*255), 0, 255).astype(np.uint8)
                    a[~keep] = 0
                    result[:bottom-y, :right-x] = a
                    counts['valid_px'] += int(keep.sum())
                    counts['ink_px'] += int(np.count_nonzero((prob >= .5) & keep))
                else:
                    counts['skipped_tiles'] += 1
                counts['tiles'] += 1
                yield result
                if progress and counts['tiles'] < total:
                    progress(counts['tiles'], total)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        # A row-major TIFF traversal revisits large inference blocks across many
        # tile rows. Keep evicted probabilities on disk for this write only,
        # avoiding repeated GPU inference while retaining the bounded RAM cache.
        cache = path.with_name(path.name+'.blocks-'+uuid.uuid4().hex)
        cache.mkdir()  # Inherit workspace ACLs, including Windows restricted-token access.
        predictor.disk_cache = cache
        try:
            tifffile.imwrite(tmp, data(), shape=shape, dtype=np.uint8, tile=(tile, tile),
                             compression='deflate', bigtiff=True, photometric='minisblack',
                             maxworkers=1, metadata=dict(axes='YX'))
        finally:
            predictor.disk_cache = None
            for block_file in cache.iterdir():
                block_file.unlink()
            cache.rmdir()
        # Flush the complete delivered map once before publishing it. Progress
        # and checksummed inference caches do not need this durability barrier.
        with tmp.open('r+b') as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    if progress:
        progress(total, total)
    return dict(**counts, share_ge_05=counts['ink_px']/max(1, counts['valid_px']),
                patch_calls=predictor.patch_calls, max_source_pixels=predictor.max_source_pixels,
                cache_hits=predictor.cache_hits, cache_peak_bytes=predictor.cache_peak_bytes,
                disk_cache_hits=predictor.disk_cache_hits)
