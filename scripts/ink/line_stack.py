"""An annotator line's 21-layer stack read through its sheet volume (2026-10-21, the user: "go" on serving lines as
windows into the sheet volume instead of materialised stack.npy copies).

A line pack's stack is, by construction (readerv2_annotate.build_region), the sheet volume's layers under each of the
line's fragments: stack[:, crop] = vol[:, source] for every fragment in order (a later fragment over an earlier one),
zero elsewhere -- and an accepted close-up keeps that true by appending its layers to the sheet volume and patching the
fragments (closeup_splice). So region.json ('zarr', 'fragments', 'width', 'height') defines the stack, and LineStack reads
any window of it from the sheet volume's chunk files (344 KB each, all 21 layers of a 128 x 128 tile in one contiguous
file) through an LRU of decoded chunks -- the reads a plane-major stack.npy turns into a seek per row and layer.

    v = LineStack(region_json_dict)       # .shape (D, H, W), .dtype uint8
    v[:, y0:y1, x0:x1]                     # numpy result of the window (ints and step-1 slices)
    v.materialize()                        # the whole stack in one disk-ordered pass (readerv2_annotate.stacks_one_pass)

A pack is windowed when its region.json says "stack": "window" (no stack.npy is written); open_line(pack) gives the
stack either way: the memory-mapped stack.npy when there is one, else the window. has_stack(pack) is the built test.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import threading

import numpy as np

import fragment_turn as FT     # a fragment's turn (2026-10-24): its crop is its source block turned

CACHE_BYTES = 1 << 30          # decoded chunks a view keeps (about 3,000 chunks of 344 KB)
READ_THREADS = 8               # chunk files read at once for one window


WINDOW = 'window'              # region.json 'stack' of a pack that is a window into its sheet volume (no stack.npy)


def is_window(reg):
    return isinstance(reg, dict) and reg.get('stack') == WINDOW


def source_rect(f, a0, b0, a1, b1):
    """The sheet rect [s0, t0, s1, t1) under the crop rect [a0, b0, a1, b1) of a fragment: the bounds of the rect's
    corner pixels mapped through the fragment's turn (a turn maps a rectangle to a rectangle)."""
    us, vs = FT.crop_to_source(f, [a0, a1 - 1, a0, a1 - 1], [b0, b0, b1 - 1, b1 - 1])
    return int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1


def _region(pack):
    try:
        return json.loads((Path(pack) / 'region.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def has_stack(pack):
    """The pack's stack exists: a windowed region.json (its sheet volume is the stack), or a stack.npy."""
    return is_window(_region(pack)) or (Path(pack) / 'stack.npy').exists()


def open_line(pack, reg=None):
    """A pack's (D, H, W) stack. region.json decides: a windowed pack ("stack": "window") is its LineStack whatever
    else lies beside it (a stale stack.npy a reader held open during a rebuild is never served); any other pack is
    np.load(stack.npy, mmap_mode='r'). Index both as v[:, y0:y1, x0:x1] (a LineStack takes ints and step-1 slices)."""
    pack = Path(pack)
    reg = reg if reg is not None else _region(pack)
    if is_window(reg):
        return LineStack(reg)
    if (pack / 'stack.npy').exists():
        return np.load(pack / 'stack.npy', mmap_mode='r')
    raise FileNotFoundError(f'{pack}: no stack.npy and not a windowed pack')


def points(stack, layers, ys, xs):
    """stack[layers, ys, xs] (a layer slice, 1-D pixel index arrays) -> (layers, n), for a memmap (numpy's own fancy
    indexing) or a LineStack (only the chunks the pixels fall in are read)."""
    if isinstance(stack, LineStack):
        return stack.points(layers, ys, xs)
    return np.asarray(stack[layers, np.asarray(ys), np.asarray(xs)])


def gather(stack, ls, ys, xs):
    """stack[ls, ys, xs] for three 1-D index arrays of one length (a layer per pixel) -> (n,), for a memmap or a
    LineStack (its pixels' chunks read once for the layers [min(ls), max(ls)])."""
    ls, ys, xs = (np.asarray(v, np.int64) for v in (ls, ys, xs))
    if not isinstance(stack, LineStack):
        return np.asarray(stack[ls, ys, xs])
    if not ls.size:
        return np.zeros(0, np.uint8)
    lo, hi = int(ls.min()), int(ls.max()) + 1
    if lo < 0 or hi > stack.shape[0]:
        raise IndexError('a layer index is outside the line')
    return stack.points(slice(lo, hi), ys, xs)[ls - lo, np.arange(ls.size)]


def _local(p):
    try:
        import toolchain_env as TE
        return TE.local_path(p)
    except Exception:                                   # noqa: BLE001 -- a bare path outside the toolchain
        return Path(p)


class LineStack:
    def __init__(self, reg, zpath=None):
        self.zpath = Path(zpath) if zpath is not None else _local(reg['zarr'])
        meta = json.loads((self.zpath / '.zarray').read_text(encoding='utf-8'))
        if (meta.get('compressor') is not None or meta.get('filters') or len(meta['shape']) != 3
                or np.dtype(meta['dtype']) != np.uint8 or meta.get('order', 'C') != 'C'
                or meta['chunks'][0] != meta['shape'][0]):
            raise ValueError(f'{self.zpath}: not a sheet volume a line can be read through (uncompressed uint8, '
                             'whole-depth chunks)')
        self.D, self.ch, self.cw = (int(x) for x in meta['chunks'])
        self.vshape = tuple(int(x) for x in meta['shape'])
        self.sep = meta.get('dimension_separator', '.')
        self.fill = int(meta.get('fill_value') or 0)
        self.frs = [dict(crop=[int(x) for x in f['crop']], source=[int(x) for x in f['source']],
                         **({'turn': f['turn']} if f.get('turn') else {}))
                    for f in reg['fragments']]
        H, W = self.vshape[1:]
        for f in self.frs:             # the build reads every source rect whole: one outside is another volume
            FT.check_fragment(f)       # the crop is the turned size of the source (fragment_turn, 2026-10-24)
            c0, r0, c1, r1 = f['crop']
            u0, v0, u1, v1 = f['source']
            if min(c0, r0, u0, v0) < 0 or u1 > W or v1 > H:
                raise ValueError(f'{self.zpath}: fragment crop {f["crop"]} source {f["source"]} lies outside the sheet '
                                 f'volume {self.vshape}: not the volume this line was built from (rebuild the line)')
        self.shape = (self.D, int(reg['height']), int(reg['width']))
        self.dtype = np.dtype(np.uint8)
        self.ndim = 3
        self.nbytes = self.shape[0] * self.shape[1] * self.shape[2]
        self._cache, self._cache_bytes, self._lock = OrderedDict(), 0, threading.Lock()

    # ------------------------------------------------------------------ chunks
    def _chunk_path(self, cy, cx):
        return self.zpath / f'0{self.sep}{cy}{self.sep}{cx}'

    def _chunk(self, key):
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        p = self._chunk_path(*key)
        try:
            a = np.fromfile(p, np.uint8).reshape(self.D, self.ch, self.cw)
        except FileNotFoundError:
            a = None                                    # absent: the fill value
        with self._lock:
            self._cache[key] = a
            self._cache_bytes += a.nbytes if a is not None else 0
            while self._cache_bytes > CACHE_BYTES and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes if old is not None else 0
        return a

    def _read_source(self, out, t0, t1, s0, s1, layers):
        """out[:, :, :] = vol[layers, t0:t1, s0:s1] (out pre-filled with the fill value)."""
        keys = [(cy, cx) for cy in range(t0 // self.ch, (t1 - 1) // self.ch + 1)
                for cx in range(s0 // self.cw, (s1 - 1) // self.cw + 1)]
        missing = [k for k in keys if k not in self._cache]
        if len(missing) > 1:
            import os
            missing.sort(key=lambda k: os.stat(self._chunk_path(*k)).st_ino if self._chunk_path(*k).exists() else 0)
            with ThreadPoolExecutor(min(READ_THREADS, len(missing))) as ex:
                list(ex.map(self._chunk, missing))
        for cy, cx in keys:
            a = self._chunk((cy, cx))
            if a is None:
                continue
            y0, y1 = max(t0, cy * self.ch), min(t1, cy * self.ch + self.ch)
            x0, x1 = max(s0, cx * self.cw), min(s1, cx * self.cw + self.cw)
            out[:, y0 - t0:y1 - t0, x0 - s0:x1 - s0] = a[layers, y0 - cy * self.ch:y1 - cy * self.ch,
                                                         x0 - cx * self.cw:x1 - cx * self.cw]

    # ------------------------------------------------------------------ indexing
    def _norm(self, k, n):
        if isinstance(k, (int, np.integer)):
            i = int(k) + (n if k < 0 else 0)
            if not 0 <= i < n:
                raise IndexError(f'index {k} is out of bounds for axis with size {n}')
            return i, i + 1, True
        if isinstance(k, slice):
            a, b, st = k.indices(n)
            if st != 1:
                raise IndexError('LineStack takes step-1 slices; index the returned array for steps')
            return a, max(a, b), False
        raise IndexError(f'LineStack takes ints and slices, not {type(k).__name__}')

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in key):
            i = next(j for j, k in enumerate(key) if k is Ellipsis)
            key = key[:i] + (slice(None),) * (3 - (len(key) - 1)) + key[i + 1:]
        key = key + (slice(None),) * (3 - len(key))
        if len(key) != 3:
            raise IndexError('too many indices for a 3-d line stack')
        l0, l1, ld = self._norm(key[0], self.shape[0])
        r0, r1, rd = self._norm(key[1], self.shape[1])
        c0, c1, cd = self._norm(key[2], self.shape[2])
        out = np.full((l1 - l0, r1 - r0, c1 - c0), self.fill, np.uint8)
        layers = slice(l0, l1)
        for f in self.frs:                              # in order: a later fragment over an earlier one
            fc0, fr0, fc1, fr1 = f['crop']
            a0, b0, a1, b1 = max(fc0, c0), max(fr0, r0), min(fc1, c1), min(fr1, r1)
            if a0 >= a1 or b0 >= b1:
                continue
            # the crop rect's source rect (a turn maps rectangles to rectangles: its corners' bounds), read, turned
            s0, t0, s1, t1 = source_rect(f, a0, b0, a1, b1)
            win = np.full((l1 - l0, t1 - t0, s1 - s0), self.fill, np.uint8)
            self._read_source(win, t0, t1, s0, s1, layers)
            out[:, b0 - r0:b1 - r0, a0 - c0:a1 - c0] = FT.apply(win, FT.turn_of(f))
        idx = tuple(0 if d else slice(None) for d in (ld, rd, cd))
        return out[idx]

    def points(self, layers, ys, xs):
        """self[layers, ys, xs] for 1-D pixel arrays -> (layers, n): each pixel's fragment (a later one over an earlier),
        its source position, and only those chunks read."""
        ys, xs = np.asarray(ys, np.int64), np.asarray(xs, np.int64)
        l0, l1, _ = self._norm(layers, self.shape[0]) if isinstance(layers, slice) else (int(layers), int(layers) + 1, 0)
        out = np.full((l1 - l0, ys.size), self.fill, np.uint8)
        if not ys.size:
            return out
        if ys.min() < 0 or xs.min() < 0 or ys.max() >= self.shape[1] or xs.max() >= self.shape[2]:
            raise IndexError('a pixel index is outside the line')
        src_y = np.full(ys.size, -1, np.int64)
        src_x = np.full(ys.size, -1, np.int64)
        for f in self.frs:                              # in order: a later fragment over an earlier one
            c0, r0, c1, r1 = f['crop']
            m = (xs >= c0) & (xs < c1) & (ys >= r0) & (ys < r1)
            src_x[m], src_y[m] = FT.crop_to_source(f, xs[m], ys[m])
        on = np.flatnonzero(src_y >= 0)
        keys = (src_y[on] // self.ch) * (1 << 32) + src_x[on] // self.cw
        for key in np.unique(keys):
            sel = on[keys == key]
            a = self._chunk((int(key >> 32), int(key & 0xFFFFFFFF)))
            if a is not None:
                out[:, sel] = a[l0:l1, src_y[sel] % self.ch, src_x[sel] % self.cw]
        return out

    def __array__(self, dtype=None, copy=None):
        a = self.materialize()
        return a if dtype is None else a.astype(dtype, copy=False)

    def materialize(self):
        """The whole stack: one disk-ordered pass when the crops are disjoint (stacks_one_pass), else window reads."""
        import readerv2_annotate as A
        if A.crops_disjoint(self.frs) and self.frs:
            return A.stacks_one_pass(self.zpath, [('line', self.shape[1], self.shape[2], self.frs)])['line']
        return self[:, :, :]
