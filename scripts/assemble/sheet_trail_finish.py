"""Final, additive CT pass over the frozen post-fill block grid.

Operate on each owned strip with a halo. Project sparse addresses into scanner
space once per block, keeping the full 21-layer image out of working memory.
The native renderer supplies every byte installed in the reader.
"""
from collections import defaultdict
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import tifffile

from sheet_trail_cracks import (Scan, brackets, close_cracks, dot, line_indices,
                                measured_faces, tif_nodes, unit)
from sheet_trail_faces import Faces
import sheet_trail_islands as islands
from sheet_trail_grid import log, need, read, save, sha, space, ssd
from sheet_trail_guard import LIMIT_VOX
from sheet_trail_prefill import stacks
from sheet_trail_render import extract

WIDTH = 6
CORE = 1024
# A bank can be WIDTH+1 away, with two more neighbour rings used for
# agreement and orientation. No output in the halo is ever installed.
HALO = WIDTH + 5


def profile(campaign, plan):
    root = ssd(campaign.run['paths'][3])
    pin = plan.get('joined_scan_index')
    if pin:
        need(ssd(pin['root']) == root and sha(ssd(pin['path'])) == pin['sha256'], 'scan manifest')
    return dict(schema='joined-ct-cracks-v1', grade=6, width=WIDTH, layers=21,
                boundary_refit='opposed-source-fill-v1',
                island_refit=islands.VERSION,
                scan=str(root), metadata=sha(ssd(root/'.zarray')), index=pin)


class ReaderScan(Scan):
    """Read the same scalar level as vc_render, including sparse masked scans."""
    def __init__(self, binding):
        self.root = ssd(binding['scan'])
        meta = self.root/'.zarray'
        need(sha(meta) == binding['metadata'], 'scanner metadata changed')
        info = read(meta)
        self.shape = np.array(info['shape'])
        need(len(self.shape) == 3 and np.dtype(info['dtype']) == np.uint8, 'expected 3-D 8-bit CT')
        self.simple = (info['chunks'] == [128]*3 and info['order'] == 'C' and
                       not info['filters'] and info['compressor'] is None)
        self.sep = info.get('dimension_separator', '.')
        self.digests = {}
        self.pins = None
        pin = binding['index']
        if pin:
            need(sha(ssd(pin['path'])) == pin['sha256'] and self.simple, 'chunk manifest')
            self.pins = read(pin['path'])
        if not self.simple:
            import zarr
            self.array = zarr.open_array(str(self.root), mode='r')
        self.chunk = lru_cache(maxsize=768)(self._read)

    def _read(self, z, y, x):
        key = f'{z}/{y}/{x}'
        if self.simple:
            path = self.root/self.sep.join(map(str, (z,y,x)))
            if self.pins is not None and key not in self.pins:
                return None
            if not path.exists():
                need(self.pins is None, 'missing verified scanner cube')
                return None
            raw = ssd(path).read_bytes()
            need(len(raw) == 128**3, 'incomplete scanner cube')
            if self.pins is not None and key not in self.digests:
                need(hashlib.md5(raw).hexdigest() == self.pins[key], 'scanner cube changed')
            data = np.frombuffer(raw, 'u1').reshape((128,)*3)
        else:
            data = self.array[z*128:z*128+128, y*128:y*128+128, x*128:x*128+128]
            if data.shape != (128,)*3:
                padded = np.zeros((128,)*3, 'u1')
                padded[tuple(slice(n) for n in data.shape)] = data
                data = padded
        digest = hashlib.sha256(data).hexdigest()
        need(self.digests.setdefault(key, digest) == digest, 'scan changed during repair')
        return data


def native(points, normals, campaign, renderer, folder, threads):
    """One independent six-node tangent stencil per proposed sampling ray."""
    n = unit(normals)
    dx = unit(np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)]))
    dy = unit(np.cross(n, dx))
    need((dot(np.cross(dx, dy), n) > .9999).all(), 'normal handedness')
    y, x = np.divmod(np.arange(len(points)), 256)
    y, x = y*4+1, x*4+1
    # vc_render shrinks chunks on tiny arrays. Keep the standard 128-row
    # chunk even for a block with just one sample. Padding has no valid nodes.
    grid = np.full((max(128,int(y.max())+4), 1026, 3), -1., 'f4')
    for j,i in ((0,0),(0,1),(1,0),(1,1),(1,2),(2,1)):
        grid[y+j,x+i] = points + (i-.5)*dx + (j-.5)*dy
    seg = folder/'seams'
    seg.mkdir()
    for j,axis in enumerate('zyx'):
        tifffile.imwrite(seg/(axis+'.tif'), grid[:,:,j], metadata=None)
    bounds = np.vstack([points.min(0)-4, points.max(0)+4])[:,::-1]
    save(seg/'meta.json', dict(type='seg',uuid='seams',format='tifxyz',scale=[1.,1.],
                               bbox=bounds.tolist(),uv_origin=[0,0]))
    run = campaign.run
    argv = [renderer, '--volume', ssd(run['paths'][3]), '--scale','1','--group-idx','0',
            '--segmentation',seg,'--num-slices','21','--slice-step','1','--flip-normals',
            '--zarr-output',folder/'ct.zarr','--pyramid','0','--cache-gb','2','--voxel-size',
            run['config']['voxel_um'],'--voxel-unit','micrometer','--zarr-compressor','none']
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads))
    with (folder.parent/'renderer.log').open('ab') as trace:
        subprocess.run(list(map(str,argv)), cwd=folder, env=env, stdin=subprocess.DEVNULL,
                       stdout=trace, stderr=subprocess.STDOUT, check=True)
    return extract(folder/'ct.zarr/0', list(grid.shape[:2]), y, x)


def read_banks(blocks, starts, guards, u, v):
    """Source addresses may be donors from other blocks, including reflected strips."""
    ids = np.searchsorted(starts, u, side='right')-1
    result = np.zeros((len(u),2,3), 'f4')
    for i in np.unique(ids):
        need(i >= 0, 'source block')
        block = blocks[i]
        ledger = read(ssd(block['ledger']))
        root = ssd(ledger['segment'])
        stamp = read(guards[i].with_suffix('.json'))['inputs']
        need(sha(block['ledger']) == stamp['ledger'] and ledger['render']['flip_normals']
             and ledger['node_grid']['origin_uv'] == [int(starts[i]),0], 'stale bank geometry')
        idx = np.flatnonzero(ids == i)
        h,w = ledger['node_grid']['shape_hw']
        col = u[idx].astype('i8')-starts[i]
        row = v[idx].astype('i8')
        for lo, hi, *_, flip in ledger['pieces']:
            if flip:
                sel = (col >= lo-1) & (col < hi)
                col[sel] = lo + hi - 2 - col[sel]
        ok = (col >= 0) & (col+2 < w) & (row >= 0) & (row+2 < h)
        idx, col, row = idx[ok], col[ok], row[ok]
        if not len(idx):
            continue
        paths = [ssd(root/(axis+'.tif')) for axis in 'zyx']
        need([[p.stat().st_size,p.stat().st_mtime_ns] for p in paths] == stamp['nodes'], 'changed TIFXYZ')
        # Bound peak memory even for strips spanning more than a billion cells.
        for j in range(0, len(idx), 800000):
            sel = slice(j,j+800000)
            addr = (row[sel]*w+col[sel])[:,None] + [0,1,w,w+1,w+2,2*w+1]
            unique, inv = np.unique(addr, return_inverse=True)
            y,x = np.divmod(unique,w)
            nodes = np.stack([tif_nodes(p,x,y) for p in paths], axis=1)
            z = nodes[inv.reshape(addr.shape)]
            a,up,left,mid,right,down = z.transpose(1,0,2)
            normal = np.cross(right-left,down-up)
            good = (np.isfinite(z).all((1,2)) & (z>0).all((1,2)) &
                    (np.linalg.norm(normal,axis=1)>1.e-6))
            for first,last in ((a,up),(a,left),(up,mid),(left,mid),(mid,right),(mid,down)):
                good &= dot(first-last,first-last) <= LIMIT_VOX**2
            take = idx[sel][good]
            result[take,0] = ((a+up+left+mid)*.25)[good]
            result[take,1] = unit(normal[good])
    return result


def crops(bounds, core=CORE):
    left,top,right,bottom = map(int,bounds)
    for x in range(left,right,core):
        for y in range(top,bottom,core):
            r,b = min(x+core,right),min(y+core,bottom)
            yield (x,y,r,b), (max(left,x-HALO),max(top,y-HALO),min(right,r+HALO),min(bottom,b+HALO))


def inside(u,v,rect):
    l,t,r,b = rect
    return (u>=l)&(u<r)&(v>=t)&(v<b)


def ids_in(keys, rect):
    """keys are ordered by absolute u, then v."""
    lo,hi = np.searchsorted(keys, np.asarray([rect[0],rect[2]],'i8') << 32)
    rows = keys[lo:hi] & 0xffffffff
    return lo + np.flatnonzero((rows>=rect[1]) & (rows<rect[3]))


def addresses(u,v):
    return (u.astype('i8')<<32) + v


def decode(keys):
    return (keys>>32).astype('i4'), (keys&0xffffffff).astype('i4')


def targets(grade, origin, rect):
    """Use the full mask for the search. Only collect data for the sparse boundary."""
    l,t,r,b = rect
    block = grade[t:b,l-origin:r-origin]
    pairs = brackets((block>0)&(block<255),block==255,WIDTH)
    positions = np.unique(line_indices(pairs)[3])
    y,x = np.divmod(positions,block.shape[1])
    return x+l,y+t


def withheld(c, regions, u, v):
    """A cell owns the nearest even lattice node, as in prefill.site_map."""
    x0,y0,w,h = c.regions[regions,1:5].T
    x,y = (u-x0+1)//2,(v-y0+1)//2
    ok = (x>=0)&(x<w)&(y>=0)&(y<h)
    result = np.ones(len(u),bool)
    pos = y[ok]*w[ok]+x[ok]
    a = c.totals[regions[ok],3]+pos//8
    result[ok] = ((c.packed[a] >> (7-pos%8))&1) != 0
    return result


def find_hits(keys,u,v):
    query = addresses(u,v)
    j = np.searchsorted(keys,query)
    ok = (j<len(keys)) & (keys[np.minimum(j,len(keys)-1)] == query)
    return np.flatnonzero(ok), j[ok]


def retained(c, jobs, keys, basis, surface, blocked, missed=None):
    """Reconstruct retained faces, recording incompatible overlaps as exclusions."""
    for k in jobs:
        stem = c.folder/f'{k//1000:04d}'/f'{k:07d}'
        note = read(stem.with_suffix('.json'))
        if note['status'] != 'patch':
            continue
        path = stem.with_suffix('.npz')
        need(sha(path) == note['patch'] and note['campaign'] == c.key, 'changed retained patch')
        with np.load(path) as patch:
            uv = patch['uv'].astype('i8')+note['origin']
            pos, faces, support = patch['xyz'],patch['faces'],patch['support']
            need(not patch['banks'].any(), 'open bank')
            if missed is not None:
                # An accepted interior node owns exactly four neighbouring
                # unit cells. Other withheld sites must stay unavailable.
                accepted = uv[patch['interior']]
                for dx,dy in ((0,0),(-1,0),(0,-1),(-1,-1)):
                    _,dst = find_hits(keys,accepted[:,0]+dx,accepted[:,1]+dy)
                    missed[dst] = False
        for first in range(0,len(faces),65536):
            f = faces[first:first+65536]
            q = uv[f]
            low = q.min(1)
            score = support[f].max(1)
            for offset in ((0,0),(0,1),(1,0),(1,1)):
                p = low+offset
                hit,dest = find_hits(keys,*p.T)
                if not len(hit):
                    continue
                d = 2*(q[hit]-p[hit,None,:])-1
                prev = np.roll(d,1,axis=1)
                weights = d[:,:,0]*prev[:,:,1]-d[:,:,1]*prev[:,:,0]
                ok = (weights.min(1)>=0)|(weights.max(1)<=0)
                hit,dest,weights = hit[ok],dest[ok],weights[ok]
                triangle = pos[f[hit]]
                edges = triangle[:,1:]-triangle[:,:1]
                det = weights.sum(1)
                normal = unit(np.cross(edges[:,0],edges[:,1]))*(-np.sign(det)[:,None])
                centre = (triangle*np.roll(weights,1,axis=1)[:,:,None]).sum(1)/det[:,None]
                bad = (basis[dest]>0) & (np.linalg.norm(centre-surface[dest,0],axis=1)>1.5)
                blocked[dest[bad]] = True
                np.maximum.at(basis,dest,score[hit])
                surface[dest,0] = centre
                surface[dest,1] = normal

def boundary(grade, origin, keys):
    """The two ends of each bracket and every one-ring witness are in this set."""
    u,v = decode(keys)
    h,w = grade.shape
    out = []
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx == dy == 0:
                continue
            x,y = u-origin+dx, v+dy
            ok = (x>=0)&(x<w)&(y>=0)&(y<h)
            x,y = x[ok],y[ok]
            keep = (grade[y,x]>0)&(grade[y,x]<255)
            out.append(addresses(x[keep]+origin,y[keep]))
    return np.unique(np.concatenate(out))


def measurements(bank, grade, origin, volume, delta, trace, files, lift):
    """Collect only stencils used by a witness or a local fold check."""
    u,v = decode(bank)
    kinds = grade[v,u-origin]
    pn = np.zeros((len(u),2,3),'f4')
    ct = np.zeros((len(u),21),'u1')
    source = kinds==5
    if source.any():
        ct[source] = stacks(volume,np.column_stack((u[source],v[source])))
    if delta is not None:
        au,av,g,z,_ = delta
        j,q = find_hits(bank,au,av)
        need(np.array_equal(g[j],kinds[q]) and len(q)==int((~source).sum()),'addition lookup')
        ct[q] = z[j]
        alias = g[j]==1
        if alias.any():
            count = len(trace['source_u'])
            need((j[alias]<count).all() and (g[:count]==1).all(), 'alias sequence')
            u[q[alias]] = trace['source_u'][j[alias]]
            v[q[alias]] = trace['source_v'][j[alias]]
        for path in files:
            with np.load(path) as f:
                j,q = find_hits(bank,f['u'],f['v'])
                take = np.isin(kinds[q],[2,3,4])
                j,q = j[take],q[take]
                if len(q):
                    need(np.array_equal(f['z'][j],ct[q]) and not pn[q].any(),'native bank')
                    pn[q,0],pn[q,1] = f['point'][j],f['normal'][j]
    old = source|(kinds==1)
    if old.any():
        pn[old] = lift(u[old],v[old])
    return pn,ct


def spans(pieces, block, ledger):
    """Clip to one protected strip and one continuous handedness at a time."""
    origin = block['col0']
    h,w = block['mask_shape']
    hand = np.zeros(w,bool)
    for lo,hi,*_,flip in ledger['pieces']:
        if flip:
            hand[max(0,lo-1):hi] = True
    cuts = np.flatnonzero(np.diff(hand))+origin+1
    left = np.searchsorted(pieces[:,1],origin,side='right')
    right = np.searchsorted(pieces[:,0],origin+w)
    for i in range(left,right):
        a,b,t,y = map(int,pieces[i,:4])
        a,b,t,y = max(a,origin),min(b,origin+w),max(t,0),min(y,h)
        edge = [a,*cuts[(cuts>a)&(cuts<b)],b]
        for l,r in zip(edge,edge[1:]):
            if r>l and y>t:
                yield i,(l,t,r,y),bool(hand[l-origin])


def make_batch(scan, grade, origin, windows, keys, bank, pn, ct, face, basis, surface, veto, missed):
    """Solve each halo against the unchanged input. Map local witnesses back to sheet UV."""
    outputs = []
    for core,rect,flip in windows:
        l,t,r,b = rect
        j = ids_in(keys,rect)
        if not len(j):
            continue
        q = ids_in(bank,rect)
        g = grade[t:b,l-origin:r-origin].copy()
        if flip:
            g = g[:,::-1].copy()
        flags = g==255
        g[flags] = 0
        grid = np.zeros((*g.shape,2,3),'f4')
        raw = np.zeros((*g.shape,21),'u1')
        surf = np.zeros_like(grid)
        mark = np.zeros_like(g)
        skip = np.zeros_like(flags)
        def local(packed):
            u,v = decode(packed)
            return v-t,(r-1-u if flip else u-l)
        a,d = local(bank[q])
        grid[a,d] = pn[q]
        raw[a,d] = ct[q]
        # Rejected stencils have no geometric role, even on a second bracket.
        bad = pn[q,0,0]<=0
        flags[a[bad],d[bad]] = True
        g[a[bad],d[bad]] = 0
        y,x = local(keys[j])
        flags[y,x] |= veto[j]
        skip[y,x] = missed[j]
        mark[y,x] = basis[j]
        surf[y,x] = surface[j]
        if flip:
            surf[y,x,1] *= -1
        use = np.isfinite(face[0][j,0]) & ~missed[j] & ~veto[j]
        if use.any():
            flags |= measured_faces(g,grid,mark,surf,skip,y[use],x[use],face[0][j[use]],face[1][j[use]])
        data, _ = close_cracks(scan,raw,g,flags,grid,mark,surf,skip,WIDTH)
        if data is None or not len(data['index']):
            continue
        def sheet(pos):
            y,x = np.divmod(pos,r-l)
            return (r-1-x if flip else x+l).astype('i4'),(y+t).astype('i4')
        u,v = sheet(data['index'])
        keep = inside(u,v,core)
        if not keep.any():
            continue
        take = data['index'][keep]
        need((g.flat[take]==0).all() and not flags.flat[take].any(), 'protected crack')
        payload = dict(u=u[keep],v=v[keep],grade=np.full(keep.sum(),6,'u1'),basis=data['direct'][keep])
        for name in ('point','normal','z','real','wrong','width','refit_vox','refit_corr'):
            payload[name] = data[name][keep]
        for name,k in (('witness_a','left'),('witness_b','right')):
            anchors = data[k][keep]
            need(np.isin(g.flat[anchors],[1,2,3,5]).all(),'invalid witness')
            payload[name] = np.column_stack(sheet(anchors))
        outputs.append(payload)
    return {k:np.concatenate([a[k] for a in outputs]) for k in outputs[0]} if outputs else {}


class Finish:
    def __init__(self,c,report,guards,renderer,dll,threads,binding,dest):
        self.c,self.guards,self.renderer,self.threads = c,guards,renderer,threads
        self.blocks = report['blocks']
        self.starts = np.asarray([b['col0'] for b in self.blocks])
        self.root = dest/'cracks'
        self.root.mkdir(parents=True,exist_ok=True)
        self.scan = ReaderScan(binding)
        self.binding = binding
        self.dll = dll
        self.finder = None
        self.chart_index = None
        self.strips = np.load(getattr(c,'parent',c.root)/'strips.npy')[:,1]
        self.jobs = defaultdict(list)
        for k,row in enumerate(c.jobs):
            self.jobs[int(row[0])].append(k)
        self.proof = {}
        self.stats = defaultdict(int)

    def compute(self,i,grade,pieces,volume,delta,trace,files):
        block = self.blocks[i]
        origin = block['col0']
        windows,sites = [],[]
        for strip,rect,flip in spans(pieces,block,read(block['ledger'])):
            for core,box in crops(rect):
                x,y = targets(grade,origin,box)
                keep = inside(x,y,core)
                if keep.any():
                    windows.append((core,box,flip))
                    sites.append(addresses(x[keep],y[keep]))
        if not sites:
            return {},0
        keys = np.sort(np.concatenate(sites))
        need(np.all(np.diff(keys)>0),'duplicate crack ownership')
        u,v = decode(keys)
        region = self.strips[np.searchsorted(pieces[:,0],u,side='right')-1]
        missed = withheld(self.c,region,u,v)
        basis = np.zeros(len(keys),'u1')
        surface = np.zeros((len(keys),2,3),'f4')
        veto = np.zeros(len(keys),bool)
        patch_ids = [k for p in np.unique(region) for k in self.jobs[p]]
        retained(self.c,patch_ids,keys,basis,surface,veto,missed)
        if self.finder is None:
            self.finder = Faces(self.dll,self.c.sources[0],self.blocks,self.dll.with_name('sheet_trail_guard.dll'))
        xyz,n,conflict = self.finder.lookup(i,u,v)
        veto |= conflict
        bank = boundary(grade,origin,keys)
        updates = list(islands.prepare(grade,origin,windows,keys,basis,veto,missed,xyz))
        if updates:
            bank = np.unique(np.concatenate([bank]+[islands.bank_keys(obj) for obj,_ in updates]))
        def lift(x,y):
            return read_banks(self.blocks,self.starts,self.guards,x,y)
        pn,ct = measurements(bank,grade,origin,volume,delta,trace,files,lift)
        data = make_batch(self.scan,grade,origin,windows,keys,bank,pn,ct,(xyz,n),basis,surface,veto,missed)
        if data:
            j,q = find_hits(keys,data['u'],data['v'])
            need(len(j)==len(data['u'])==len(np.unique(q)) and not veto[q].any(),'non-candidate repair')
            need(not (missed[q] & (basis[q]==0)).any(),'withheld interior')
        if not updates:
            return data,len(keys)
        def measured(x,y):
            pos,_,bad = self.finder.lookup(i,x,y)
            return bad.any() or np.isfinite(pos[:,0]).any()
        def collision(obj,points):
            if self.chart_index is None:
                from trailfill_guard import chart_index
                self.chart_index = chart_index(self.c.layout)
            return islands.clear(obj,points,self.c.run['tools']['contact'],self.c.sources[0],self.chart_index)
        groups = list(islands.candidates(updates,self.scan,bank,pn,ct,surface,measured,collision))
        return data,len(keys),*groups

    def render(self,points,normals):
        z = np.empty((len(points),21),'u1')
        for j in range(0,len(points),131072):
            cut = slice(j,j+131072)
            with tempfile.TemporaryDirectory(dir=self.root,ignore_cleanup_errors=True) as tmp:
                z[cut] = native(points[cut],normals[cut],self.c,self.renderer,Path(tmp),self.threads)
        return z

    def apply(self,i,mask,flags,pieces,volume,delta,trace,files):
        """Complete an entire block after the ordinary additive fill, before writing chunks."""
        base = self.root/f'b{i:05d}'
        packet = base.with_suffix('.npz')
        record = base.with_suffix('.json')
        block = self.blocks[i]
        origin = block['col0']
        space(self.root,3)
        digest = hashlib.sha256(mask)
        for arr in (delta or ()):
            digest.update(np.ascontiguousarray(arr))
        binding = dict(block=int(i), mask_and_delta=digest.hexdigest(), exclusions=sha(self.guards[i]),
                       source=sha(block['ledger']), profile=self.binding)
        if record.exists():
            rec = read(record)
            need(rec['inputs']==binding and rec['sha256']==sha(packet), 'stale crack cache')
        else:
            grade = (mask>0).astype('u1')*5
            if delta is not None:
                u,v,g,_,_ = delta
                grade[v,u-origin] = g
            grade[flags[1],flags[0]] = 255
            data,possible,*groups = self.compute(i,grade,pieces,volume,delta,trace,files)
            count = len(data.get('u',()))
            rejected = 0
            if count:
                z = self.render(data['point'],data['normal'])
                valid = z.any(1) & (np.abs(z.astype('i2')-data['z']).max(1)<=1)
                data['z'] = z
                # A ray close to a quantisation boundary may not survive the
                # native floating-point stencil. Leave that address empty.
                rejected = int((~valid).sum())
                if rejected:
                    need(valid.any(), 'no crack samples reproduced by renderer')
                    log('Withholding unreproduced CT columns',i,rejected)
                    data = {k:v[valid] for k,v in data.items()}
            data = islands.merge(data,groups,self.render)
            count = len(data.get('u',()))
            if count:
                data['strip'] = (np.searchsorted(pieces[:,0],data['u'],side='right')-1).astype('i4')
            tmp = base.with_suffix('.pending.npz')
            np.savez_compressed(tmp,**data)
            with np.load(tmp) as d:
                need(all(np.array_equal(d[key],value) for key,value in data.items()), 'crack readback')
            tmp.replace(packet)
            kinds = np.asarray(data.get('basis',[]))
            replacements = int(np.count_nonzero(data.get('replaces_native',())))
            rec = dict(inputs=binding,sha256=sha(packet),count=count,eligible=possible+replacements,rejected_render=rejected,
                       replaces_native=replacements,island_cells=int(np.count_nonzero(data.get('island',()))),
                       refitted=int(np.count_nonzero(data.get('refit_vox',()))),
                       original=int((kinds==5).sum()),retained=int(np.isin(kinds,[2,3,4]).sum()),
                       shared=int((kinds==4).sum()),between=int((kinds==0).sum()))
            save(record,rec)
            del grade,data
        self.proof[packet.name] = rec['sha256']
        self.proof[record.name] = sha(record)
        for k in ('count','eligible','original','retained','shared','between','rejected_render','refitted',
                  'island_cells','replaces_native'):
            self.stats[k] += rec[k]
        need(rec['count']==rec['original']+rec['retained']+rec['between'], 'crack provenance')
        if rec['count']==0:
            return delta
        with np.load(packet) as q:
            extra = tuple(q[k] for k in ('u','v','grade','z','strip'))
            if rec['replaces_native']:
                drop = q['replaces_native']
                need(drop.sum()==rec['replaces_native'] and (q['island'][drop]>0).all(),'replacement count')
                delta = islands.release_native(delta,mask,origin,q['u'][drop],q['v'][drop])
        u,v,g,z,s = extra
        need(len(u)==len(np.unique(addresses(u,v)))==rec['count'] and (g==6).all() and
             z.dtype==np.uint8 and z.shape==(len(u),21) and z.any(1).all() and
             ((s>=0)&(s<len(pieces))).all() and ((pieces[s,0]<=u)&(u<pieces[s,1])&
             (pieces[s,2]<=v)&(v<pieces[s,3])).all() and not mask[v,u-origin].any(),
             'occupied or invalid crack cells')
        mask[v,u-origin] = 255
        log('Cracks',i,len(u),'of',rec['eligible'],'cumulative',self.stats['count'])
        return extra if delta is None else tuple(np.concatenate(pair) for pair in zip(delta,extra,strict=True))
