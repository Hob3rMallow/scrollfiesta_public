"""Read rectangles from native block masks without composing a whole-scroll TIFF.

The logical raster stays on the original sheet grid. Missing columns and the
rows below a shortened block are zero. Only overlapping TIFFs are opened.
"""
from __future__ import annotations

import bisect
import json
import itertools
from pathlib import Path

import numpy as np
import tifffile

import tif_view as TV


class BlockMask:
    def __init__(self, manifest):
        self.path = Path(manifest)
        doc = json.loads(self.path.read_text(encoding='utf-8'))
        if doc.get('schema') != 'sheet-block-mask-v1':
            raise ValueError(f'{manifest}: unsupported block mask')
        self.shape = tuple(doc['shape'])
        if len(self.shape) != 2 or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError(f'{manifest}: invalid shape')
        self.dtype, self.ndim, self.nbytes = np.dtype('uint8'), 2, 0
        self.blocks = sorted(doc['blocks'], key=lambda b: b['col0'])
        end = 0
        for b in self.blocks:
            c, h, w = b['col0'], b['shape'][0], b['shape'][1]
            if any(type(n) is not int for n in (c, h, w)) or c < end or h <= 0 or w <= 0 or h > self.shape[0] or c+w > self.shape[1]:
                raise ValueError(f'{manifest}: overlapping or out-of-bounds block')
            end = c+w
        self.ends = [b['col0'] + b['shape'][1] for b in self.blocks]

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 3 and key[0] is Ellipsis:
            key = key[1:]
        if isinstance(key, tuple) and len(key) == 2 and not any(isinstance(k, slice) for k in key):
            return self.points(*key)
        if not isinstance(key, tuple) or len(key) != 2 or not all(isinstance(k, slice) for k in key):
            raise IndexError('block mask reads require two slices')
        y0, y1, dy = key[0].indices(self.shape[0])
        x0, x1, dx = key[1].indices(self.shape[1])
        if dy != 1 or dx != 1:
            raise IndexError('block mask reads require unit strides')
        result = np.zeros((max(0, y1-y0), max(0, x1-x0)), dtype=np.uint8)
        if y1 <= y0 or x1 <= x0:
            return result
        for b in itertools.islice(self.blocks, bisect.bisect_right(self.ends, x0), None):
            c, (h, w) = b['col0'], b['shape']
            if c >= x1:
                break
            a, z, bottom = max(x0, c), min(x1, c+w), min(y1, h)
            if bottom <= y0:
                continue
            view = self._open(b)
            try:
                result[:bottom-y0, a-x0:z-x0] = view[y0:bottom, a-c:z-c]
            finally:
                TV.close_view(view)
        return result

    def _open(self, block):
        path = self.path.parent / block['path']
        with tifffile.TiffFile(path) as tf:
            if tf.series[0].shape != tuple(block['shape']) or tf.series[0].dtype != self.dtype:
                raise ValueError(f'{path}: block mask changed shape or dtype')
        return TV.open_view(path)

    def points(self, rows, cols):
        """Scattered samples, grouped by block; gaps and shortened tails stay zero."""
        arrays = []
        for values, n in zip((rows, cols), self.shape):
            a = np.asarray(values)
            if not np.issubdtype(a.dtype, np.integer):
                raise IndexError('block mask point indices must be integers')
            if np.any((a < -n) | (a >= n)):
                raise IndexError('block mask point index out of bounds')
            arrays.append(np.where(a < 0, a+n, a))
        ys, xs = np.broadcast_arrays(*arrays)
        yy, xx = ys.ravel(), xs.ravel()
        result = np.zeros(ys.size, np.uint8)
        ids = np.searchsorted(self.ends, xx, side='right')
        order = np.argsort(ids, kind='stable')
        groups, starts = np.unique(ids[order], return_index=True)
        for k, lo, hi in zip(groups, starts, list(starts[1:]) + [len(order)]):
            if k == len(self.blocks):
                continue
            b = self.blocks[k]
            points = order[lo:hi]
            points = points[(xx[points] >= b['col0']) & (yy[points] < b['shape'][0])]
            if not points.size:
                continue
            view = self._open(b)
            try:
                result[points] = view[yy[points], xx[points]-b['col0']]
            finally:
                TV.close_view(view)
        return result.reshape(ys.shape)

    def close(self):
        pass
