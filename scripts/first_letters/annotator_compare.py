"""Read-only physical correspondence for before/after review; never changes geometry or ink."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/ink'))
import label_port as LP
from workspace_lock import geometry_identity, write_json_atomic
from annotator_frame_cache import FrameCache, region_reader


class RegionIndex:
    """Coarse discovery, exact local cell checks. Bounded index memory on a full line."""
    def __init__(self, workspace, region, stride=16, xyz=None, valid=None, cache_size=0, geometry_cache_bytes=0):
        self.workspace, self.region = workspace, region
        self.geometry_cache = None
        if xyz is not None:
            self.frames = lambda r,c: LP.cell_frames(xyz,r,c)
        else:
            self.frames,self.geometry_cache = region_reader(workspace,region,geometry_cache_bytes)
        self.valid = valid if valid is not None else np.asarray(Image.open(Path(workspace) / region['dir'] / 'valid.png')) > 0
        stride = min(stride,4) if self.valid.size < 1_000_000 else stride
        self.stride = stride
        rr, cc = np.nonzero(self.valid[::stride, ::stride])
        rr, cc = rr*stride, cc*stride
        use = (rr < region['height']-1) & (cc < region['width']-1)
        rr, cc = rr[use], cc[use]
        # Include narrow islands missed by the regular grid, without indexing every pixel.
        tiles = np.logical_or.reduceat(np.logical_or.reduceat(self.valid,
                   np.arange(0,self.valid.shape[0],stride),axis=0),np.arange(0,self.valid.shape[1],stride),axis=1)
        extra_r,extra_c = [],[]
        for ty,tx in zip(*np.nonzero(tiles & ~self.valid[::stride,::stride])):
            r,c = np.nonzero(self.valid[ty*stride:min((ty+1)*stride,region['height']-1),
                                      tx*stride:min((tx+1)*stride,region['width']-1)])
            if len(r):
                mid=len(r)//2;extra_r.append(ty*stride+r[mid]);extra_c.append(tx*stride+c[mid])
        rr=np.concatenate((rr,np.asarray(extra_r,np.int64)));cc=np.concatenate((cc,np.asarray(extra_c,np.int64)))
        P, n = self.frames(rr, cc)
        good = np.isfinite(P).all(1) & np.isfinite(n).all(1)
        self.rr, self.cc, self.P = rr[good], cc[good], P[good]
        self.tree = cKDTree(self.P) if good.any() else None
        self.raw_frames = self.frames
        if cache_size is None:
            # Vectorized RAM reads beat per-cell bookkeeping. On mapped sources,
            # avoid repeated page faults instead (profiled PHerc1203 line07).
            cache_size = 0 if (self.geometry_cache or {}).get('resident_bytes') else 250_000
        self.frame_cache = FrameCache(self.raw_frames,region['width'],region['height'],
                                     (self.rr,self.cc,self.P,n[good]),cache_size) if cache_size else None
        if self.frame_cache is not None:
            self.frames = self.frame_cache

    def cache_frames(self, max_pixels=32_000_000):
        """Reuse exact float64 cell frames during dense label transfer on a bounded canvas.

        Large strip indexes stay sparse. A canvas below the cap uses at most
        1.54 GB for both arrays, built in row blocks with the same frame function.
        """
        if self.valid.size > max_pixels or getattr(self, '_frames_cached', False):
            return False
        h, w = self.valid.shape
        points = np.empty((h, w, 3), np.float64)
        normals = np.empty_like(points)
        original = self.raw_frames
        for start in range(0, h, 32):
            stop = min(h, start + 32)
            rr = np.repeat(np.arange(start, stop), w)
            cc = np.tile(np.arange(w), stop - start)
            p, n = original(rr, cc)
            points[start:stop] = p.reshape(stop-start, w, 3)
            normals[start:stop] = n.reshape(stop-start, w, 3)
        def cached(r, c):
            if np.any((r < 0) | (r >= h) | (c < 0) | (c >= w)):
                return original(r, c)
            return points[r, c], normals[r, c]
        self.frames = cached
        self._frames_cached = True
        return True

    def match(self, P, n, progress=None):
        size = len(P)
        rr, cc = np.full(size, -1, np.int64), np.full(size, -1, np.int64)
        shifted = np.zeros(size); sign = np.ones(size)
        if self.tree is None:
            return rr, cc, shifted, sign
        for first in range(0, size, 2048):
            if progress is not None:
                progress(first,size)
            last = min(size, first+2048)
            p, normal = P[first:last], n[first:last]
            good = np.isfinite(p).all(1) & np.isfinite(normal).all(1)
            inds = np.flatnonzero(good)
            if not len(inds):
                continue
            p, normal = p[good], normal[good]
            d, ix = self.tree.query(p, k=min(8,len(self.P)), distance_upper_bound=self.stride*2)
            if d.ndim == 1:
                d, ix = d[:,None], ix[:,None]
            # No nearby coarse cell can pass any of the following exact checks.
            # Other strips can contain millions of labels entirely outside this canvas.
            nearby = np.isfinite(d).any(1)
            if not nearby.any():
                continue
            inds, p, normal = inds[nearby], p[nearby], normal[nearby]
            d, ix = d[nearby], ix[nearby]
            candidates = []
            for k in range(d.shape[1]):
                safe = np.minimum(ix[:,k], len(self.P)-1)
                r, c = self.rr[safe].copy(), self.cc[safe].copy()
                use = np.isfinite(d[:,k])
                # Project to the candidate's local tangent plane twice, then check actual cells.
                for _ in range(2):
                    q, m = self.frames(r,c)
                    dc_sign = np.where(c < self.region['width']-2, 1, -1)
                    dr_sign = np.where(r < self.region['height']-2, 1, -1)
                    qu, _ = self.frames(r, c+dc_sign)
                    qv, _ = self.frames(r+dr_sign, c)
                    u, v, delta = (qu-q)*dc_sign[:,None], (qv-q)*dr_sign[:,None], p-q
                    a = np.einsum('ij,ij->i',u,u); b = np.einsum('ij,ij->i',u,v); e = np.einsum('ij,ij->i',v,v)
                    det = a*e-b*b
                    up = np.einsum('ij,ij->i',u,delta); vp = np.einsum('ij,ij->i',v,delta)
                    usable = np.isfinite(det) & (det > 1e-8)
                    den = np.where(usable, det, 1)
                    dc = np.rint(np.nan_to_num((e*up-b*vp)/den, nan=0, posinf=0, neginf=0))
                    dr = np.rint(np.nan_to_num((a*vp-b*up)/den, nan=0, posinf=0, neginf=0))
                    use &= usable & (np.abs(dc) <= self.stride*3) & (np.abs(dr) <= self.stride*3)
                    c = np.clip(c+np.clip(dc,-self.stride*3,self.stride*3).astype(np.int64),0,self.region['width']-2)
                    r = np.clip(r+np.clip(dr,-self.stride*3,self.stride*3).astype(np.int64),0,self.region['height']-2)
                q,m = self.frames(r,c)
                ok,h,t,cs = LP.agree(p,normal,q,m)
                ok &= use & self.valid[r,c]
                candidates.append((r,c,q,m,ok,np.where(ok,np.abs(h)+t,np.inf),cs))
            costs = np.stack([v[5] for v in candidates],1)
            chosen = np.argmin(costs,1); row = np.arange(len(inds))
            keep = np.isfinite(costs[row,chosen])
            qs = np.stack([v[2] for v in candidates],1)[row,chosen]
            ms = np.stack([v[3] for v in candidates],1)[row,chosen]
            # Two distinct accepted surfaces are ambiguous; do not silently pick a wrap.
            for candidate in candidates:
                separation = np.abs(np.einsum('ij,ij->i',candidate[2]-qs,ms))
                keep &= ~(candidate[4] & (separation > 1.5))
            dest = first+inds[keep]
            rr[dest] = np.stack([v[0] for v in candidates],1)[row,chosen][keep]
            cc[dest] = np.stack([v[1] for v in candidates],1)[row,chosen][keep]
            shifted[dest] = np.einsum('ij,ij->i',p-qs,ms)[keep]
            sign[dest] = np.einsum('ij,ij->i',normal,ms)[keep]
        if progress is not None:
            progress(size,size)
        return rr, cc, shifted, sign


def build(workspace, before, after, output, spacing=64, expected_before_rect=None, frame_cache_size=None,
          geometry_cache_bytes=4 << 30):
    """Sparse, physically checked review anchors and coverage changes, not image registration."""
    from explore import frames_for_region
    import annotation_ownership as ownership
    from pipeline_progress import report
    workspace, output = Path(workspace), Path(output)
    before = dict(before, **json.loads((workspace / before['dir'] / 'region.json').read_text()))
    after = dict(after, **json.loads((workspace / after['dir'] / 'region.json').read_text()))
    result = dict(schema='annotator-comparison-v1', before=before['name'], after=after['name'], spacing=spacing,
                  before_geometry=geometry_identity(dict(before,path=workspace/before['dir'])),
                  after_geometry=geometry_identity(dict(after,path=workspace/after['dir'])))
    # A close-up of part of a line never promised to carry the rest of that line.
    # Keep correspondence against the whole source, but audit loss only in the request.
    rect = expected_before_rect or [0,0,before['width'],before['height']]
    result['expected_before_rect'] = list(rect)
    def expected(r,c):
        return (c>=rect[0]) & (r>=rect[1]) & (c<rect[2]) & (r<rect[3])
    for source,target,label in ((before,after,'after_to_before'),(after,before,'before_to_after')):
        started = time.monotonic()
        report(text=f'Comparison {label}: indexing surface geometry')
        index = RegionIndex(workspace, source, cache_size=frame_cache_size,geometry_cache_bytes=geometry_cache_bytes)
        valid = np.asarray(Image.open(workspace/target['dir']/'valid.png')) > 0
        r,c = np.nonzero(valid[::spacing,::spacing]); r,c=r*spacing,c*spacing
        use = (r < target['height']-2) & (c < target['width']-2)
        if label == 'before_to_after':
            use &= expected(r,c)
        r,c=r[use],c[use]
        P,n = frames_for_region(workspace,target,r,c)
        def progress(done,total):
            report(text=f'Comparison {label}: checking {done:,}/{total:,} physical anchors',completed=done,total=total)
        sr,sc,shift,sign = index.match(P,n,progress=progress)
        keep = sr >= 0
        anchors = np.stack((c[keep],r[keep],sc[keep],sr[keep],shift[keep],sign[keep]),1)
        result[label] = np.round(anchors,4).tolist()
        result['added' if label == 'after_to_before' else 'lost'] = np.stack((c[~keep],r[~keep]),1).tolist()
        if label == 'before_to_after':
            cls,dep,_ = LP.replay(workspace/'labels',before['name'],valid.shape)
            ar,ac = np.nonzero(cls > 0)
            inside = expected(ar,ac)
            ar,ac = ar[inside],ac[inside]
            P,n = frames_for_region(workspace,before,ar,ac)
            def annotations(done,total):
                report(text=f'Comparison: checking {done:,}/{total:,} annotation pixels',completed=done,total=total)
            tr,tc,shift,sign = index.match(P,n,progress=annotations)
            same = ownership.allows(ownership.RegionCuts(workspace,before),ownership.RegionCuts(workspace,source),
                                   ar,ac,P,n,tr,tc,index.frames)
            unresolved = ~same | (np.abs(np.rint(dep[ar,ac]*sign+shift)) > 10)
            result['annotation_foreign_sheet'] = int(((tr >= 0) & ~same).sum())
            result['annotation_pixels'] = len(ar)
            result['annotations_needing_attention'] = int(unresolved.sum())
            result['annotation_tiles'] = np.unique(np.stack((ac[unresolved]//spacing,ar[unresolved]//spacing),1),axis=0).tolist()
        report(text=f'Comparison {label} complete in {time.monotonic()-started:.1f}s')
        print(f'[comparison cache] {label}: frames '
              f'{index.frame_cache.stats() if index.frame_cache is not None else "disabled"}; '
              f'geometry RAM {index.geometry_cache}',flush=True)
        del index  # Release source planes before constructing the opposite direction's index.
    write_json_atomic(output, result, allow_nan=False)
    return result
