"""Exact, bounded memoization of read-only surface frames for physical review."""
from collections import OrderedDict
import copy

import numpy as np


def region_reader(workspace, region, max_bytes=4 << 30):
    """Read referenced immutable planes sequentially when they fit the RAM budget.

    Only this comparison's reader owns the copies. Shared readers, exports and
    geometry are unchanged; a source exceeding the cap keeps its mapped reader.
    """
    import explore as E
    if not max_bytes:
        return (lambda r,c:E.frames_for_region(workspace,region,r,c)),dict(resident_bytes=0,limit_bytes=0)
    segment = (region.get('exploration') or {}).get('segment') or (region.get('pipeline_preview') or {}).get('segment')
    groups = []
    sheet = None
    planes = None
    if segment:
        planes = E.segment_planes(segment)
        groups = [planes]
    else:
        sheet = copy.copy(E.sheet_reader(str(workspace),region['sheet']))
        if sheet.blocks:
            sheet.blocks = [dict(b) for b in sheet.blocks]
            selected = [b for b in sheet.blocks if any(f['source'][0]<b['c1'] and b['c0']<f['source'][2]
                                                       for f in region['fragments'])]
            groups = [b['xyz'] for b in selected]
        else:
            groups = [sheet.xyz]
    size = sum(p.nbytes for group in groups for p in group)
    copied = bool(max_bytes and size<=max_bytes)
    if copied:
        from pipeline_progress import report
        report(text=f'Comparison: loading {size/(1<<30):.2f} GiB of source geometry sequentially into RAM')
        arrays = [[np.array(p,copy=True) for p in group] for group in groups]
        for group in arrays:
            for p in group:p.flags.writeable=False
        if segment:
            planes = arrays[0]
        elif sheet.blocks:
            for b,a in zip(selected,arrays):b['xyz']=a
        else:
            sheet.xyz = arrays[0]
    def read(r,c):
        return E.frames_for_region(workspace,region,r,c,sheet=sheet,planes=planes)
    return read,dict(source_bytes=size,resident_bytes=size if copied else 0,limit_bytes=max_bytes)


class FrameCache:
    """Reuse the index's known frames and retain only queried extra cells.

    A cache belongs to one immutable RegionIndex. It never reads neighbouring
    pixels speculatively or changes matching tolerances, normals, or precision.
    """
    def __init__(self, reader, width, height, known, max_entries=250_000):
        self.reader, self.width, self.height = reader, int(width), int(height)
        self.max_entries = max(0, int(max_entries))
        r,c,self.points,self.normals = known
        keys = np.asarray(r,np.int64)*self.width+np.asarray(c,np.int64)
        self.order = np.argsort(keys)
        self.keys = keys[self.order]
        self.entries = OrderedDict()
        self.requests = self.known_hits = self.cache_hits = self.reads = 0

    def __call__(self, r, c):
        r,c = np.asarray(r,np.int64),np.asarray(c,np.int64)
        # Preserve the underlying reader's boundary behaviour, without key aliases.
        if np.any((r<0)|(r>=self.height)|(c<0)|(c>=self.width)):
            return self.reader(r,c)
        keys,inverse = np.unique(r*self.width+c,return_inverse=True)
        values = np.empty((len(keys),6),np.float64)
        self.requests += len(r)
        known = np.zeros(len(keys),bool)
        if len(self.keys):
            pos = np.minimum(np.searchsorted(self.keys,keys),len(self.keys)-1)
            known = self.keys[pos]==keys
            src = self.order[pos[known]]
            values[known,:3],values[known,3:] = self.points[src],self.normals[src]
            self.known_hits += int(known.sum())
        missing = []
        for i in np.flatnonzero(~known):
            key = int(keys[i])
            old = self.entries.pop(key,None)
            if old is None:
                missing.append(i)
            else:
                self.entries[key] = old
                values[i] = old
                self.cache_hits += 1
        if missing:
            selected = keys[missing]
            p,n = self.reader(selected//self.width,selected%self.width)
            fresh = np.column_stack((p,n))
            values[missing] = fresh
            self.reads += len(selected)
            if self.max_entries:
                for i,row in zip(missing,fresh):
                    self.entries[int(keys[i])] = row.copy()
                    if len(self.entries)>self.max_entries:
                        self.entries.popitem(last=False)
        result = values[inverse]
        return result[:,:3],result[:,3:]

    def stats(self):
        return dict(requests=self.requests,known_hits=self.known_hits,cache_hits=self.cache_hits,
                    cells_read=self.reads,entries=len(self.entries),limit_entries=self.max_entries)
