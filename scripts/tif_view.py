"""Read-only array views of TIFF rasters that may be plain or compressed (2026-10-21).

Block exports (sheet_layers --tifxyz: x/y/z/mask.tif and the vcrender masks) are written in deflate-compressed strips
since 2026-10-21 -- a block's sheet canvas is ~90% filler, and written plain it put ~4.6 GB a block on the mechanical
D: (the user: "so don't do that").  A compressed file cannot be memory-mapped.  open_view(path) returns
tifffile.memmap for a plain file (the old behaviour, unchanged) and otherwise a TifView: the same read-only indexing
over tifffile's zarr store, decoding only the strips (or tiles) an index touches.  Old plain exports and new packed
ones read the same through it.
"""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import tifffile

STRIP_CACHE_BYTES = 512 << 20       # decoded strips a TifView keeps for pointwise reads (a memmap had the page cache)


def open_view(path, shape=None):
    """Read-only TIFF; a coordinate ledger's shape defers opening until pixels are requested."""
    if shape is not None:
        return DeferredTifView(path, shape)
    blocks = Path(f'{path}.blocks.json')
    if blocks.is_file():
        from block_mask import BlockMask
        return BlockMask(blocks)
    try:
        return tifffile.memmap(str(path), mode='r')
    except ValueError:                                  # compressed / tiled / not contiguous: not memory-mappable
        return TifView(path)


def close_view(view):
    """Release a view open_view returned (a memmap's mapping or a TifView's store)."""
    if callable(getattr(view, 'close', None)):
        view.close()
    elif getattr(view, '_mmap', None) is not None:
        view._mmap.close()


class DeferredTifView:
    """A float32 coordinate plane whose ledger supplies its shape; open only on the first pixel read.

    A point lookup on one block must not open thousands of unrelated TIFFs on a large sheet. The actual file
    shape and dtype are checked when used, so a stale ledger cannot silently change coordinate indexing.
    """
    def __init__(self, path, shape):
        self._view = None
        self.path, self.shape = path, tuple(int(n) for n in shape)
        if len(self.shape) != 2 or any(n <= 0 for n in self.shape):
            raise ValueError(f'{path}: invalid coordinate ledger shape {self.shape}')
        self.dtype, self.ndim = np.dtype(np.float32), len(self.shape)
        self.size = int(np.prod(self.shape, dtype=np.int64))
        self.nbytes = self.size * self.dtype.itemsize

    def _open(self):
        if self._view is None:
            view = open_view(self.path)
            if view.shape != self.shape or view.dtype != self.dtype:
                close_view(view)
                raise ValueError(f'{self.path}: coordinate TIFF differs from its ledger shape/dtype')
            self._view = view
        return self._view

    def __getitem__(self, key):
        return self._open()[key]

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self._open(), dtype=dtype)
        return a.copy() if copy else a

    def __len__(self):
        return self.shape[0]

    def close(self):
        if self._view is not None:
            close_view(self._view)
            self._view = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _is_index_array(k):
    return isinstance(k, (list, np.ndarray)) and not isinstance(k, (str, bytes))


class TifView:
    """numpy-style read-only indexing of one TIFF page through tifffile's zarr store: basic indexing (ints, slices,
    Ellipsis), pointwise integer arrays (v[rows, cols]), one integer array beside slices (v[rows, c0:c1]) and a
    full-shape boolean mask, each with numpy's result shape and values; anything else reads the bounding box of the
    index and applies it there.  Pointwise reads of a striped 2-D page go through an LRU of decoded strips
    (STRIP_CACHE_BYTES), so repeated reads near the same rows decode each strip once."""

    def __init__(self, path):
        import zarr
        self.path = str(path)
        self._store = tifffile.imread(self.path, aszarr=True)
        try:
            self._z = zarr.open(self._store, mode='r')
            with tifffile.TiffFile(self.path) as tf:
                pg = tf.pages[0]
                band = 0 if pg.is_tiled else int(getattr(pg, 'rowsperstrip', 0) or 0)
        except Exception:
            self._store.close()
            raise
        self.shape = tuple(int(s) for s in self._z.shape)
        self.dtype = np.dtype(self._z.dtype)
        self.ndim = len(self.shape)
        self.size = int(np.prod(self.shape, dtype=np.int64))
        self._band = min(band, self.shape[0]) if self.ndim == 2 and band > 0 else 0
        self._cache, self._cache_bytes = OrderedDict(), 0

    def close(self):
        if self._store is not None:
            self._store.close()
            self._store = None
        self._cache.clear()
        self._cache_bytes = 0

    def _strip(self, b):
        """Decoded rows [b * band, (b + 1) * band) of a striped 2-D page, from the LRU when held."""
        hit = self._cache.get(b)
        if hit is not None:
            self._cache.move_to_end(b)
            return hit
        r0 = b * self._band
        a = np.asarray(self._z[r0:min(self.shape[0], r0 + self._band)])
        self._cache[b] = a
        self._cache_bytes += a.nbytes
        while self._cache_bytes > STRIP_CACHE_BYTES and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._cache_bytes -= old.nbytes
        return a

    def _points(self, r, c):
        """v[r, c] for flat, wrapped, in-bounds row and column arrays, strip by strip."""
        out = np.empty(r.size, self.dtype)
        bands = r // self._band
        for b in np.unique(bands):
            m = bands == b
            out[m] = self._strip(int(b))[r[m] - int(b) * self._band, c[m]]
        return out

    def __del__(self):                                  # `del view` releases the file, as it did a memmap
        try:
            self.close()
        except Exception:                               # noqa: BLE001 -- interpreter shutdown
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __len__(self):
        return self.shape[0]

    @property
    def nbytes(self):
        """The decoded size, as a memmap's (annotator_frame_cache budgets its RAM copies by it)."""
        return self.size * self.dtype.itemsize

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self._z[...])
        return a if dtype is None else a.astype(dtype, copy=False)

    def _expand(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if any(k is None for k in key):
            raise IndexError('TifView does not insert axes (None); index the returned array instead')
        n_ell = sum(1 for k in key if k is Ellipsis)
        if n_ell > 1:
            raise IndexError('an index can only have a single ellipsis')
        if n_ell:
            i = next(j for j, k in enumerate(key) if k is Ellipsis)
            fill = self.ndim - (len(key) - 1)
            key = key[:i] + (slice(None),) * fill + key[i + 1:]
        if len(key) > self.ndim:
            raise IndexError(f'too many indices for a {self.ndim}-d TIFF view')
        return key + (slice(None),) * (self.ndim - len(key))

    def _axis_index(self, k, n):
        a = np.asarray(k)
        if a.dtype == bool:
            return a
        if not np.issubdtype(a.dtype, np.integer):
            raise IndexError('arrays used as indices must be of integer (or boolean) type')
        if a.size and (a.min() < -n or a.max() >= n):
            raise IndexError(f'index out of bounds for axis with size {n}')
        return np.where(a < 0, a + n, a)

    def __getitem__(self, key):
        k0 = key[0] if isinstance(key, tuple) and len(key) == 1 else key
        if _is_index_array(k0) and np.asarray(k0).dtype == bool and np.asarray(k0).ndim > 1:
            m = np.asarray(k0)
            if m.shape != self.shape:
                raise IndexError(f'a boolean index of shape {m.shape} does not match the view {self.shape}')
            return np.asarray(self._z.vindex[m])
        key = self._expand(key)
        adv = [i for i, k in enumerate(key) if _is_index_array(k)]
        if not adv:
            return np.asarray(self._z[key])
        key = tuple(self._axis_index(k, n) if _is_index_array(k) else k for k, n in zip(key, self.shape))
        if len(adv) == self.ndim and all(np.asarray(key[i]).dtype != bool for i in adv):
            arrays = np.broadcast_arrays(*key)
            if arrays[0].size == 0:
                return np.empty(arrays[0].shape, self.dtype)
            flat = tuple(a.reshape(-1) for a in arrays)
            if self._band:
                return self._points(*flat).reshape(arrays[0].shape)
            return np.asarray(self._z.vindex[flat]).reshape(arrays[0].shape)
        if len(adv) == 1 and all(isinstance(k, slice) for i, k in enumerate(key) if i != adv[0]) and \
                np.asarray(key[adv[0]]).dtype != bool and np.asarray(key[adv[0]]).ndim == 1:
            return np.asarray(self._z.oindex[key])
        # general case: the bounding box of the index, then numpy's own indexing inside it
        box, local = [], []
        for k, n in zip(key, self.shape):
            if _is_index_array(k):
                a = np.asarray(k)
                if a.dtype == bool:
                    idx = np.flatnonzero(a)
                    lo, hi = (int(idx.min()), int(idx.max()) + 1) if idx.size else (0, 0)
                    box.append(slice(lo, hi))
                    local.append(a[lo:hi])
                else:
                    lo, hi = (int(a.min()), int(a.max()) + 1) if a.size else (0, 0)
                    box.append(slice(lo, hi))
                    local.append(a - lo)
            elif isinstance(k, slice):
                box.append(k)
                local.append(slice(None))
            else:
                i = int(k)
                i = i + n if i < 0 else i
                if not 0 <= i < n:
                    raise IndexError(f'index {k} is out of bounds for axis with size {n}')
                box.append(slice(i, i + 1))
                local.append(0)
        return np.asarray(self._z[tuple(box)])[tuple(local)]
