"""Refit small enclosed native fills when the solver moved their provisional rim.

The old reader stays immutable. A candidate replaces a complete unpublished
island or nothing. No other inferred columns can supply its boundary conditions.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from sheet_trail_cracks import dot, normalized, oriented, unit
from sheet_trail_grid import need

VERSION = 'fixed-reader-rim-v1'
RADIUS = 32
MAX_AREA = 512
FOUR = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])


@dataclass
class Island:
    u: int
    v: int
    flip: bool
    mask: np.ndarray
    holes: np.ndarray
    seeds: np.ndarray

    def coords(self, select):
        y, x = np.nonzero(select)
        return (x+self.u).astype('i4'), (y+self.v).astype('i4')


def discover(grade, origin, windows, u, v, eligible):
    """Find two-axis cracks sharing an isolated, independently supported fill."""
    h, w = grade.shape
    x, y = u-origin, v
    j = np.flatnonzero(eligible & (x>0) & (y>0) & (x<w-1) & (y<h-1))
    if len(j) < 2:
        return
    kinds = grade[y[j,None]+FOUR[:,0], x[j,None]+FOUR[:,1]].reshape(-1,2,2)
    candidates = j[((kinds.min(2)==2) & (kinds.max(2)==5)).all(1)]
    if len(candidates) < 2:
        return
    # Each crop has one orientation and owner. Never truncate at a halo.
    seen = set()
    for core, bounds, flip in windows:
        l, t, r, b = bounds
        local = candidates[(u[candidates]>=l) & (u[candidates]<r) &
                           (v[candidates]>=t) & (v[candidates]<b)]
        if len(local) < 2:
            continue
        for i in local:
            cx, cy = int(u[i]), int(v[i])
            if i in seen or not (core[0]<=cx<core[2] and core[1]<=cy<core[3]):
                continue
            left, top = max(l,cx-RADIUS), max(t,cy-RADIUS)
            g = grade[top:min(b,cy+RADIUS+1), left-origin:min(r,cx+RADIUS+1)-origin]
            labels, _ = ndimage.label((g==0) | (g==2))
            label = labels[cy-top,cx-left]
            if not label:
                continue
            mask = labels==label
            y0, x0 = np.where(mask)
            if (len(y0)>MAX_AREA or min(x0.min(),y0.min())<2 or
                    x0.max()+2>=g.shape[1] or y0.max()+2>=g.shape[0]):
                continue
            box = np.s_[y0.min()-2:y0.max()+3, x0.min()-2:x0.max()+3]
            mask, g = mask[box], g[box]
            left += int(x0.min())-2
            top += int(y0.min())-2
            rim = ndimage.binary_dilation(mask, np.ones((5,5), bool)) & ~mask
            holes = mask & (g==0)
            if not (g[rim]==5).all() or 4*holes.sum()>mask.sum():
                continue
            a, d = u[local]-left, v[local]-top
            valid = (a>=0) & (a<g.shape[1]) & (d>=0) & (d<g.shape[0])
            picks = local[valid][mask[d[valid],a[valid]]]
            if len(picks)<2:
                continue
            seen.update(picks)
            seeds = np.zeros_like(mask)
            seeds[v[picks]-top,u[picks]-left] = True
            yield Island(left,top,flip,mask,holes,seeds)


def solve(mask, source):
    """Minimize sum of squared edges plus squared five-point Laplacians.

    Only the unknowns are solved. Two rings of pinned reader points constrain
    position and first derivative. No CT value is interpolated.
    """
    ids = np.flatnonzero(mask)
    rows = np.flatnonzero(ndimage.binary_dilation(mask))
    w = mask.shape[1]
    columns = rows[:,None]+np.array([0,-1,1,-w,w])
    lap = sparse.csr_matrix((np.tile([4.,-1.,-1.,-1.,-1.],len(rows)),
                            (np.repeat(np.arange(len(rows)),5),columns.ravel())),
                            shape=(len(rows),mask.size))
    model = lap[mask.ravel()[rows]] + lap[:,ids].T @ lap
    pts = source.astype('f8').reshape(-1,3)
    pts[ids] = 0
    pts[ids] = spsolve(model[:,ids], -(model@pts))
    return pts.reshape(source.shape).astype('f4')


def fit(scan, island, pn, ct):
    mask, holes = island.mask, island.holes
    rim = ndimage.binary_dilation(mask,np.ones((5,5),bool)) & ~mask
    raw = rim | (mask & ~holes)
    points, normals = pn[:,:,0], pn[:,:,1]
    if not (np.isfinite(pn[raw]).all() and (points[raw]>0).all()):
        return None
    # A single bad corner is insufficient. The original reader must be
    # separated in depth from retained faces along both axes at two sites.
    y, x = np.where(island.seeds)
    yy, xx = y[:,None]+FOUR[:,0], x[:,None]+FOUR[:,1]
    error = abs(dot(points[yy,xx]-points[y,x][:,None], normals[yy,xx]))
    if np.count_nonzero(((error>3.) & rim[yy,xx]).sum(1)==2)<2:
        return None
    checked = scan.columns(points[raw],normals[raw])
    if not ((abs(np.floor(checked)-ct[raw]).max(1)<=1) & (ct[raw].std(1)>=6)).all():
        return None
    p = solve(mask, points)
    y,x = np.where(mask)
    n = normals.copy()
    n[mask] = unit(np.cross(p[y,x+1]-p[y,x-1],p[y+1,x]-p[y-1,x]))
    if island.flip:
        n[mask] *= -1
    shift = p[mask]-points[mask]
    travel = np.linalg.norm(shift,axis=1)
    transverse = shift-dot(shift,n[mask])[:,None]*n[mask]
    supported = points[mask,0]>0
    if not ((travel[supported]<=4.5).all() and
            (np.linalg.norm(transverse[supported],axis=1)<=1.25).all() and
            (dot(n[mask],normals[mask])[supported]>=.80).all()):
        return None
    travel[~supported] = 0
    geom = np.stack((p,n),axis=2)
    if island.flip:
        geom = geom[:,::-1]
    if not oriented(geom,np.flatnonzero(mask[:,::-1] if island.flip else mask)).all():
        return None
    yy, xx = y[:,None]+FOUR[:,0], x[:,None]+FOUR[:,1]
    d = p[yy,xx]-p[y,x][:,None]
    a, b = n[mask][:,None], n[yy,xx]
    if not ((dot(a,b)>=.86) & (abs(dot(d,a))<=1.5) & (abs(dot(d,b))<=1.5) &
            (dot(d,d)>=.7**2) & (dot(d,d)<=1.35**2)).all():
        return None
    profiles = scan.columns(p[mask], n[mask], np.arange(-16,17))
    center = profiles[:,6:27]
    if not (np.isfinite(profiles).all() and (profiles>0).all() and (center.std(1)>=6).all()):
        return None
    return p, n, travel, profiles


def qualify(island, proposal, ct, rendered):
    """Accept or reject the whole render using its final, quantized CT bytes."""
    mask = island.mask
    p, n, travel, profiles = proposal
    if (not rendered.any(1).all() or
            (abs(rendered.astype('i2')-np.floor(profiles[:,6:27]))>1).any()):
        return None
    stacks = ct.copy()
    stacks[mask] = rendered
    y,x = np.where(mask)
    yy,xx = y[:,None]+FOUR[:,0], x[:,None]+FOUR[:,1]
    bank = normalized(stacks[yy,xx].reshape(-1,21)).reshape(len(y),4,21)
    real = dot(bank,normalized(rendered)[:,None])
    wrong = np.maximum(*(dot(bank,normalized(q)[:,None])
                         for q in (profiles[:,:21],profiles[:,12:])))
    ok = (real>=.60) & (real>wrong+.06)
    rim = ~mask[yy,xx]
    # The rim is the only source of evidence outside the fit. Demand
    # agreement on both reader edges at each disputed corner.
    if (not (ok.sum(1)>=2).all() or ok[rim].mean()<.90 or
            not ok[rim & island.seeds[mask,None]].all() or np.median(real[rim])<.80):
        return None
    # Neighbours in the same fitted island can agree even on a wrong layer.
    # Every vertex needs a chain of CT-supported edges back to a fixed sample.
    backed = np.zeros_like(mask)
    backed[~mask] = True
    while True:
        supported = (ok & backed[yy,xx]).any(1)
        if supported.all():
            break
        if np.array_equal(backed[mask],supported):
            return None
        backed[mask] = supported
    best = np.argsort(-np.where(ok,real,-np.inf),axis=1)[:,:2]
    rows = np.arange(len(y))[:,None]
    if ((real.mean(1)<.60).any() or
            (real[rows,best].min(1)<=wrong[rows,best].max(1)+.06).any()):
        return None
    def witness(j):
        k = best[:,j]
        return np.column_stack((xx[np.arange(len(y)),k]+island.u,
                                yy[np.arange(len(y)),k]+island.v)).astype('i4')
    u,v = island.coords(mask)
    return dict(u=u,v=v,grade=np.full(len(y),6,'u1'),basis=np.zeros(len(y),'u1'),
                point=p[mask],normal=n[mask],z=rendered,
                real=real[rows,best].min(1),wrong=wrong[rows,best].max(1),
                witness_a=witness(0),witness_b=witness(1),width=np.ones(len(y),'i8'),
                refit_vox=travel,refit_corr=real.mean(1),
                island=np.full(len(y),(int(u[0])<<32)+int(v[0]),'i8'),
                replaces_native=~island.holes[mask])


def clear(island, points, spec, source, index):
    """Check the local mesh against itself and the surrounding measured sheets."""
    import trailfill_guard as guard
    mask = island.mask
    keep = ndimage.binary_dilation(mask,np.ones((3,3),bool))
    ids = np.full(mask.shape,-1,'i4')
    ids[keep] = np.arange(keep.sum())
    pts, edit = points[keep], mask[keep]
    a,b,c,d = ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:]
    faces = np.concatenate([np.stack(t,axis=-1).reshape(-1,3) for t in ((a,b,d),(d,c,a))])
    faces = faces[(faces>=0).all(1)&edit[faces].any(1)]
    mesh,tab,_,_ = index
    need(source.path.samefile(mesh),'clearance reference')
    # Proximity to the continuation in the SAME reader is expected. Only
    # waive the distance test for faces that actually touch the fixed rim
    # in UV and scanner coordinates. Always check for intersections.
    charts = guard.candidate_charts(pts,faces,edit,np.full(len(pts),-1),tab,4.)
    rim = ndimage.binary_dilation(mask,np.ones((5,5),bool)) & ~mask
    with guard.Collision(spec['path'],spec['sha256'],pts,faces,edit,4.) as check:
        for k in charts:
            row = tab[k]
            lo,hi = int(row['v0']),int(row['v1'])
            f = source.f[int(row['f0']):int(row['f1'])]
            if not len(f):
                continue
            need(lo<=f.min() and f.max()<hi,'mixed chart')
            v = source.v[lo:hi]
            xy = np.floor(source.uv[lo:hi]).astype('i8')-[island.u,island.v]
            x,y = xy.T
            j = np.flatnonzero((x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0]))
            adjacent = np.zeros(len(v),bool)
            if len(j):
                adjacent[j] = (rim[y[j],x[j]] &
                               (np.linalg.norm(points[y[j],x[j]]-v[j],axis=1)<=1.25))
            local = f-lo
            same = adjacent[local].any(1)
            if same.any():
                check.compare(v,local[same],near=False)
            if (~same).any():
                check.compare(v,local[~same])
        return not check.flags[edit].any() and (check.d2[edit]>=9.).all()


def prepare(grade, origin, windows, keys, basis, veto, missed, xyz):
    """Check every hole in each component, including rejected candidates."""
    u, v = (keys>>32).astype('i4'), (keys & 0xffffffff).astype('i4')
    free = ~veto & ~missed & ~np.isfinite(xyz[:,0])
    for obj in discover(grade,origin,windows,u,v,free & (basis==2)):
        x,y = obj.coords(obj.holes)
        query = (x.astype('i8')<<32)+y
        j = np.searchsorted(keys,query)
        if (j>=len(keys)).any() or not (keys[j]==query).all():
            continue
        # A missing center can lack triangle support only in an otherwise
        # surrounded single notch. Unknown or rejected faces stay forbidden.
        if (not free[j].all() or not np.isin(basis[j],[0,2]).all() or
                np.count_nonzero(basis[j]==0)>1):
            continue
        if (basis[j]==0).any():
            q = j[basis[j]==0]
            neighbors = grade[v[q,None]+FOUR[:,0], u[q,None]-origin+FOUR[:,1]]
            if not ((neighbors>0).sum()==3 and (neighbors==5).sum()>=2):
                continue
        yield obj, j


def bank_keys(obj):
    m = ndimage.binary_dilation(obj.mask, np.ones((5,5),bool)) & ~obj.holes
    x,y = obj.coords(m)
    return (x.astype('i8')<<32)+y


def candidates(items, scan, bank, pn, ct, surface, measured, collision):
    """All lookups use the unmodified block. Each fit has an independent fixed rim."""
    for obj, j in items:
        x,y = obj.coords(obj.mask & ~obj.holes)
        if measured(x,y):
            continue
        geom = np.zeros((*obj.mask.shape,2,3),'f4')
        raw = np.zeros((*obj.mask.shape,21),'u1')
        idx = bank_keys(obj)
        k = np.searchsorted(bank,idx)
        need((bank[k]==idx).all(),'incomplete island rim')
        loc = ((idx&0xffffffff)-obj.v, (idx>>32)-obj.u)
        geom[loc], raw[loc] = pn[k], ct[k]
        geom[obj.holes] = surface[j]
        proposal = fit(scan,obj,geom,raw)
        if proposal is not None and collision(obj,proposal[0]):
            yield obj, proposal, raw


def merge(data, groups, render):
    """Render once, then commit each qualified group atomically before publication."""
    if not groups:
        return data
    pos = np.concatenate([p[0][obj.mask] for obj,p,_ in groups])
    nrm = np.concatenate([p[1][obj.mask] for obj,p,_ in groups])
    z = render(pos,nrm)
    parts = []
    start = 0
    for obj,proposal,raw in groups:
        end = start+int(obj.mask.sum())
        part = qualify(obj,proposal,raw,z[start:end])
        if part is not None:
            parts.append(part)
        start = end
    if not parts:
        return data
    replacement = {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    if not data:
        return replacement
    def ids(d):
        return (d['u'].astype('i8')<<32)+d['v']
    keep = ~np.isin(ids(data),ids(replacement))
    clean = {k:v[keep] for k,v in data.items()}
    clean.update(island=np.zeros(keep.sum(),'i8'),replaces_native=np.zeros(keep.sum(),bool))
    need(clean.keys()==replacement.keys(),'unrecognized repair fields')
    return {k:np.concatenate((v,replacement[k])) for k,v in clean.items()}


def release_native(delta, mask, origin, u, v):
    """Retire only the named provisional grade-2 samples. Never clear an original."""
    need(delta is not None,'missing provisional fill')
    du,dv,g,_,_ = delta
    old = (du.astype('i8')<<32)+dv
    keys = (u.astype('i8')<<32)+v
    drop = np.isin(old,keys)
    need(np.array_equal(np.sort(old[drop]),np.sort(keys)) and (g[drop]==2).all() and
         (mask[v,u-origin]==255).all(),'island would replace protected material')
    mask[v,u-origin] = 0
    return tuple(a[~drop] for a in delta)
