"""Barycentric lift of sparse reader addresses on the original measured mesh."""
import ctypes as C
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import sheet_trail_guard as guard
from sheet_trail_grid import need


class Faces:
    """Index a measured mesh once and stream its face spans once per block."""

    def __init__(self, dll_path, source, blocks, guard_dll_path):
        need(0 < len(source.v) < 2**31 and 0 < len(source.f) < 2**31, 'face lookup mesh size')
        for arr, shape, dtype in ((source.uv, (len(source.v), 2), '<f8'),
                                  (source.v, (len(source.v), 3), '<f4'),
                                  (source.f, (len(source.f), 3), '<i4')):
            need(arr.dtype == np.dtype(dtype) and arr.shape == shape and
                 arr.flags.c_contiguous and arr.ctypes.data % 4 == 0, 'face lookup mesh format')
        self.bounds = []
        for b in blocks:
            l, r = int(b['col0']), int(b['col1'])
            h, w = map(int, b['mask_shape'])
            need(0 <= l < r < 2**31 and 0 < h < 2**31 and r - l == w and
                 (not self.bounds or self.bounds[-1][1] <= l), 'face lookup block bounds')
            self.bounds.append((l, r, h))
        need(self.bounds, 'no face lookup blocks')
        self.source = source
        self.lib = C.CDLL(str(Path(dll_path).resolve(strict=True)))
        p, i = C.c_void_p, C.c_int
        self.lib.trail_faces.argtypes = [p, p, i, p, i, p, i, i, i, i, p, p, i, p, p, p]
        self.lib.trail_faces.restype = i
        self.spans = guard.ranges(guard.library(Path(guard_dll_path).resolve(strict=True)),
                                  source, blocks)

    def lookup(self, block_idx, u, v):
        """Return ZYX points, unit normals, and conflicting hits in query order.

        Addresses are absolute integer cells before adding the half-pixel offset.
        Missing, conflicting or degenerate surfaces have no point or normal.
        """
        need(0 <= block_idx < len(self.bounds), 'face lookup block')
        l, r, h = self.bounds[block_idx]
        u, v = np.asarray(u), np.asarray(v)
        need(u.ndim == 1 and u.shape == v.shape and len(u) < 2**31, 'face lookup addresses')
        n = len(u)
        out = np.full((n, 3), np.nan, '<f8')
        normal = np.full((n, 3), np.nan, '<f4')
        conflict = np.zeros(n, bool)
        if not n:
            return out, normal, conflict
        need(u.dtype.kind in 'iu' and v.dtype.kind in 'iu' and int(u.min()) >= l and
             int(u.max()) < r and int(v.min()) >= 0 and int(v.max()) < h, 'address outside block')
        u = np.require(u, '<i4', ['C', 'A'])
        v = np.require(v, '<i4', ['C', 'A'])
        s = self.source
        spans = self.spans[block_idx]
        if len(spans):
            rc = self.lib.trail_faces(
                s.uv.ctypes.data, s.v.ctypes.data, len(s.v), s.f.ctypes.data, len(s.f),
                spans.ctypes.data, len(spans), l, r-l, h, u.ctypes.data, v.ctypes.data, n,
                out.ctypes.data, normal.ctypes.data, conflict.ctypes.data)
            need(rc == 0, ('measured face lookup failed', block_idx, rc))
            invalid = conflict | ~np.isfinite(normal).all(axis=1)
            out[invalid] = np.nan
            normal[invalid] = np.nan
        return out, normal, conflict


def selftest(dll_path, guard_dll_path):
    # The diagonal is shared by opposite windings. Three overlapping faces
    # disagree on depth in the second block, even though the last two agree.
    uv = np.array([[0, 0], [12, 0], [0, 12], [12, 12],
                   [16, 0], [28, 0], [16, 12]], '<f8')
    uv = np.vstack((uv, uv[4:]))
    # A real VESMESH with an odd vertex count stores doubles at 4 mod 8.
    packed = np.ndarray(uv.shape, dtype='<f8', buffer=bytearray(4+uv.nbytes), offset=4)
    packed[:] = uv
    uv = packed
    xyz = np.column_stack((uv + [20, 40], np.full(len(uv), 100))).astype('<f4')
    xyz[7:, 2] += .02
    tri = np.array([[0, 1, 2], [4, 5, 6], [1, 2, 3], [7, 8, 9], [7, 8, 9]], '<i4')
    blocks = [dict(col0=i, col1=i+16, mask_shape=[16, 16]) for i in (0, 16, 32)]
    lookup = Faces(dll_path, SimpleNamespace(uv=uv, v=xyz, f=tri), blocks, guard_dll_path)
    pos, normals, conflicts = lookup.lookup(0, [9, 0, 8, 15], [9, 0, 3, 1])
    np.testing.assert_allclose(pos[:3], [[29.5, 49.5, 100], [20.5, 40.5, 100], [28.5, 43.5, 100]])
    np.testing.assert_allclose(normals[:3], [[0, 0, -1], [0, 0, 1], [0, 0, -1]])
    need(not conflicts.any() and np.isnan(pos[3]).all() and np.isnan(normals[3]).all(),
         'face lookup diagonal and misses')
    pos, normals, conflicts = lookup.lookup(1, [16, 31], [0, 1])
    need(conflicts.tolist() == [True, False] and np.isnan(pos).all() and np.isnan(normals).all(),
         'face lookup disagreement')
    need(np.isnan(lookup.lookup(2, [33], [2])[0]).all(), 'block with no measured faces')
    need(lookup.lookup(0, [], [])[0].shape == (0, 3), 'empty face query')
    for bad in (-1, 16, 2**32):
        try:
            lookup.lookup(0, [bad], [0])
        except ValueError:
            continue
        raise ValueError('face lookup accepted invalid address')
