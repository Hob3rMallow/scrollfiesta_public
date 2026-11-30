"""Labelled-pixel arrays on an explicit, potentially scroll-sized crop grid.

Dense historical labels remain readable. Compact records store sorted int64
pixel indices, values at those pixels, and bad-pixel indices separately. A
filter clears flags without changing indices, so OOF receipts retain their
original crop-frame coordinates.
"""
from __future__ import annotations

import numpy as np


def compact(lab):
    if 'indices' in lab:
        return lab
    idx = np.flatnonzero(lab['pos'] | lab['neg']).astype(np.int64)
    out = dict(shape=np.asarray(lab['pos'].shape, np.int64), indices=idx)
    for key in ('pos', 'neg', 'depth', 'site', 'stroke', 'aoi'):
        if key in lab:
            out[key] = lab[key].ravel()[idx].copy()
    if 'bad' in lab:
        out['bad_indices'] = np.flatnonzero(lab['bad']).astype(np.int64)
    return out


def shape(lab):
    return tuple(int(n) for n in lab['shape']) if 'indices' in lab else lab['pos'].shape


def indices(lab):
    on = lab['pos'] | lab['neg']
    return lab['indices'][on] if 'indices' in lab else np.flatnonzero(on)


def values(lab, key, idx):
    if 'indices' in lab:
        return lab[key][np.searchsorted(lab['indices'], idx)]
    return lab[key].ravel()[idx]


def clear_ink(lab, idx):
    pos = lab['pos'].copy()
    slots = np.searchsorted(lab['indices'], idx) if 'indices' in lab else idx
    pos.ravel()[slots] = False
    return pos


def near_held(lab, sites, buffer):
    """Euclidean site exclusion on labelled pixels, with no full-frame EDT.

    EDT distances are distances to integer pixel centres. An exact cKDTree
    query and the same <= comparison preserve boundary pixels at the buffer.
    """
    from scipy.spatial import cKDTree
    on = lab['pos'] | lab['neg']
    held = on & np.isin(lab['site'], list(sites))
    drop = np.zeros(lab['pos'].shape, bool)
    if not held.any() or buffer < 0:
        return drop
    drop[held] = True
    slots = np.flatnonzero(on & ~held)
    if not len(slots) or buffer == 0:
        return drop
    h, w = shape(lab)
    cell = max(1,int(np.ceil(buffer)))
    rows,cols = (h+cell-1)//cell,(w+cell-1)//cell
    hy, hx = np.divmod(lab['indices'][held], w)
    held_bins = (hy//cell)*cols+hx//cell
    occupied = np.unique(held_bins)
    def adjacent(y,x,known):
        """A radius <= cell can touch only these nine bins; no geometric approximation."""
        by,bx = y//cell,x//cell
        near = np.zeros(len(y),bool)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                ry,cx = by+dy,bx+dx
                inside = (ry>=0)&(ry<rows)&(cx>=0)&(cx<cols)
                key = ry*cols+cx
                at = np.searchsorted(known,key)
                near |= inside & (at<len(known)) & (known[np.minimum(at,len(known)-1)]==key)
        return near
    def members(keys,known):
        if not len(known):
            return np.zeros(len(keys),bool)
        at=np.searchsorted(known,keys)
        return (at<len(known)) & (known[np.minimum(at,len(known)-1)]==keys)
    candidates=[]
    for start in range(0,len(slots),262144):
        take=slots[start:start+262144]
        y,x=np.divmod(lab['indices'][take],w)
        bins=(y//cell)*cols+x//cell
        unique=np.unique(bins)
        uy,ux=np.divmod(unique,cols)
        nearby=unique[adjacent(uy*cell,ux*cell,occupied)]
        candidates.append(take[members(bins,nearby)])
    slots=np.concatenate(candidates)
    if not len(slots):
        return drop
    # Most sites are separated by the site's 300-pixel linking rule. Only
    # boundary bins that might reach another site's labels need a search tree.
    qy,qx=np.divmod(lab['indices'][slots],w)
    query_bins=np.unique((qy//cell)*cols+qx//cell)
    uy,ux=np.divmod(occupied,cols)
    include=members(held_bins,occupied[adjacent(uy*cell,ux*cell,query_bins)])
    tree = cKDTree(np.column_stack((hy[include], hx[include])))
    # Bound query scratch independently of the number of labels in the scroll.
    for start in range(0, len(slots), 262144):
        take = slots[start:start+262144]
        y, x = np.divmod(lab['indices'][take], w)
        distance, _ = tree.query(np.column_stack((y, x)), k=1, eps=0)
        drop[take] = distance <= buffer
    return drop


def bad_pixels(lab):
    if 'indices' in lab:
        return np.divmod(lab.get('bad_indices', np.empty(0, np.int64)), shape(lab)[1])
    bad = lab.get('bad')
    return np.nonzero(bad) if bad is not None else (np.empty(0, np.int64), np.empty(0, np.int64))
