"""Exact, incremental 3-D hold-out queries for repeated annotation rounds.

Only geometry is cached, never labels/classes or hold-out decisions for an old
snapshot. Each round selects its current labelled pixels; new pixels are queried.
The candidate coordinates, radius, region mapping, source-file stamps, report /
ledger contents and implementation identify a cache. No full-strip XYZ arrays.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np

from workspace_lock import locked, write_json_atomic

DTYPE = np.dtype([('idx', '<i8'), ('distance', '<f8')])


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def surface_identity(oc, root):
    """Small metadata hashes + stamps of immutable XYZ/mask exports, not huge rereads.

    Exports must not be edited with their size AND timestamps deliberately restored.
    Normal rewrites, replacements, ledger edits and source relocations invalidate.
    """
    root = Path(root)
    metadata, folders = {}, []
    if oc.get('sheet_blocks_report'):
        p = root / oc['sheet_blocks_report']
        raw = p.read_bytes()
        metadata[str(p.resolve())] = hashlib.sha256(raw).hexdigest()
        for b in json.loads(raw.decode('utf-8-sig'))['blocks']:
            p = root / b['ledger']
            metadata[str(p.resolve())] = sha(p) if p.exists() else None
            folders.append(p.parent / p.name.replace('_ledger.json', ''))
    else:
        folders.append(root / oc['sheet_tifxyz'])
    files = {}
    for folder in set(folders):
        for axis in ('x', 'y', 'z', 'mask'):
            p = folder / f'{axis}.tif'
            s = p.stat()
            files[str(p.resolve())] = [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]
    return dict(metadata=metadata, files=files)


def sparse_points(reg, indices, shape, lookup):
    """Same last-fragment-wins mapping as pixel_maps, only at requested pixels.

    Return points, positions in indices, and mapped count. Out-of-region / missing
    fragments / invalid surface pixels are unlocated, as in label_points.
    """
    ys, xs = np.divmod(indices, shape[1])
    r, c = np.full(len(indices), -1, np.int64), np.full(len(indices), -1, np.int64)
    h, w = min(shape[0], reg['height']), min(shape[1], reg['width'])
    for fragment in reg['fragments']:
        x0, y0, x1, y1 = fragment['crop']
        sx, sy = fragment['source'][:2]
        sel = (xs >= x0) & (xs < min(x1, w)) & (ys >= y0) & (ys < min(y1, h))
        c[sel], r[sel] = sx + xs[sel] - x0, sy + ys[sel] - y0
    mapped = np.flatnonzero((r >= 0) & (c >= 0))
    order = mapped[np.lexsort((c[mapped], r[mapped]))]
    pts, ok = lookup(r[order], c[order])
    return pts[ok], order[ok], len(mapped)


class Proximity:
    def __init__(self, surface, vox, *, workers=8):
        self.surface = np.ascontiguousarray(surface, dtype=np.float32)
        self.vox = float(vox)
        if not np.isfinite(self.surface).all() or not np.isfinite(vox) or vox <= 0:
            raise ValueError('Non-finite surface or invalid proximity radius')
        self.workers, self.tree = workers, None
        self.identity = dict(surface_sha256=hashlib.sha256(self.surface.tobytes()).hexdigest(),
                             shape=list(self.surface.shape), vox=self.vox)
        self.bounds = ((self.surface.min(0) - 4 * vox, self.surface.max(0) + 4 * vox)
                       if len(surface) else None)

    def distances(self, pts):
        from scipy.spatial import cKDTree
        out = np.full(len(pts), np.inf, np.float64)
        if self.bounds is None:
            return out
        lo, hi = self.bounds
        sel = np.flatnonzero((pts >= lo).all(1) & (pts <= hi).all(1))
        if len(sel):
            if self.tree is None:
                self.tree = cKDTree(self.surface)
            out[sel], _ = self.tree.query(pts[sel], k=1, workers=self.workers, distance_upper_bound=4 * self.vox)
        return out

    def query(self, reg, lab, lookup, *, cache_dir, geometry, validate_geometry):
        return self.query_indices(reg, np.flatnonzero(lab), lab.shape, lookup, cache_dir=cache_dir,
                                  geometry=geometry, validate_geometry=validate_geometry)

    def query_indices(self, reg, indices, shape, lookup, *, cache_dir, geometry, validate_geometry):
        """Return held flat indices, nearest remaining distance and cache evidence.

        Distances stay float64, including at the radius boundary. NaN means an
        unlocated pixel; inf means located but outside the bounded distance query.
        """
        start = time.monotonic()
        indices = np.asarray(indices,dtype=np.int64)
        if indices.ndim!=1 or (len(indices)>1 and not np.all(indices[1:]>indices[:-1])):
            raise ValueError('Proximity query needs sorted unique pixel indices')
        if len(indices) and (indices[0]<0 or indices[-1]>=int(shape[0])*int(shape[1])):
            raise ValueError('Proximity query pixel lies outside its explicit canvas')
        identity = dict(schema=1, candidate=self.identity, geometry=geometry,
                        region={k: reg[k] for k in ('width', 'height', 'fragments')},
                        label_shape=list(shape), implementation=sha(__file__))
        key = digest(identity)
        folder = Path(cache_dir)
        data_path, meta_path = folder / f'{key}.npy', folder / f'{key}.json'
        with locked(folder / f'{key}.lock'):
            old = np.empty(0, DTYPE)
            if data_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                if meta['identity'] != identity or sha(data_path) != meta['sha256']:
                    raise ValueError(f'Invalid proximity cache: {data_path}')
                old = np.load(data_path, allow_pickle=False)
                if old.dtype != DTYPE or old.ndim != 1 or len(old) != meta['pixels']:
                    raise ValueError(f'Invalid proximity cache array: {data_path}')
            positions = np.searchsorted(old['idx'], indices)
            hits = positions < len(old)
            hits[hits] &= old['idx'][positions[hits]] == indices[hits]
            distances = np.full(len(indices), np.nan, np.float64)
            distances[hits] = old['distance'][positions[hits]]
            missing = indices[~hits]
            if len(missing):
                points, located, _ = sparse_points(reg, missing, shape, lookup)
                fresh = np.full(len(missing), np.nan, np.float64)
                fresh[located] = self.distances(points)
                distances[~hits] = fresh
                validate_geometry()
                added = np.empty(len(missing), DTYPE)
                added['idx'], added['distance'] = missing, fresh
                merged = np.concatenate([old, added])
                merged = merged[np.argsort(merged['idx'], kind='stable')]
                tmp = data_path.with_name(data_path.name + '.' + uuid.uuid4().hex + '.tmp')
                try:
                    with tmp.open('wb') as f:
                        np.save(f, merged, allow_pickle=False)
                    checksum = sha(tmp)
                    os.replace(tmp, data_path)
                    write_json_atomic(meta_path, dict(identity=identity, sha256=checksum, pixels=len(merged)))
                finally:
                    tmp.unlink(missing_ok=True)
            else:
                validate_geometry()
        held = indices[distances < self.vox]
        rest = distances[(distances >= self.vox) & np.isfinite(distances)]
        stats = dict(key=key, pixels=int(len(indices)), reused=int(hits.sum()), queried=int(len(missing)),
                     located=int(np.count_nonzero(~np.isnan(distances))), seconds=round(time.monotonic() - start, 3))
        return held, float(rest.min()) if len(rest) else float('inf'), stats
