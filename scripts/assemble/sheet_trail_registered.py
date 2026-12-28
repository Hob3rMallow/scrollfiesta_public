"""Recompute global interior topology *after* installing physically registered contacts."""
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

from sheet_trail_plan import holes, log, need, read, save, sha, slab, space, ssd, tasks
from sheet_trail_run import Campaign


def compatible(faces, owner, pos, normals):
    """Retain existing edges. Test every new cross-piece edge against both original tangent planes."""
    ok = np.ones(len(faces), bool)
    for j in range(3):
        a, b = faces[:, j], faces[:, j-1]
        k = np.flatnonzero(owner[a] != owner[b])
        if not len(k):
            continue
        a, b = a[k], b[k]
        delta = pos[a] - pos[b]
        dot = lambda x, y: np.einsum('ij,ij->i', x, y)
        ok[k] &= ((dot(delta, delta) <= 25.) & (np.abs(dot(delta, normals[a])) <= 1.5)
                  & (np.abs(dot(delta, normals[b])) <= 1.5) & (dot(normals[a], normals[b]) >= .91))
    return ok


def place_sites(grid, sites):
    """Use an immutable input grid. All four original coordinates must remain recoverable."""
    if not len(sites):
        return grid
    result = grid.copy()
    ids = sites[:, 0]
    need(ids.min() >= 0 and ids.max() < result.size and not result.flat[ids].any()
         and len(np.unique(ids)) == len(ids) and np.all(sites[:, 3] > 0), 'Occupied or invalid seed')
    result.flat[ids] = sites[:, 3]
    return result


def cropped_sites(sites, width, box):
    l, t, r, b = box
    y, x = np.divmod(sites[:, 0], width)
    use = (x >= l) & (x < r) & (y >= t) & (y < b)
    result = sites[use].copy()
    result[:, 0] = (y[use]-t)*(r-l) + x[use]-l
    return result


def registered_regions(c, package):
    doc = read(package)
    need(doc['schema'] == 'registered-sheet-patches-v1' and doc['binding']['campaign'] == c.key,
         'Patch package belongs to a different campaign')
    groups = defaultdict(list)
    for item in doc['accepted']:
        groups[item['region']].append(item)
    for i, group in sorted(groups.items()):
        rows = []
        for item in group:
            path = package.parent / f"{item['id']}.npz"
            need(sha(path) == item['sha256'], 'Changed registration')
            with np.load(path) as z:
                data = z['sites']
            donor = c.regions[item['donor']]
            u, v = data[:, 1:3].T
            x, y = (u-donor[1])//2, (v-donor[2])//2
            need(not np.any((u | v) & 1) and np.all((x>=0) & (x<donor[3]) & (y>=0) & (y<donor[4]))
                 and np.array_equal(slab(donor, c.index)[y, x], data[:,3]), 'Changed donor geometry')
            rows.append(np.column_stack([data, np.full(len(data), item['id'], 'i8')]))
        yield i, np.concatenate(rows)


def focus_tasks(i, g, hole, sites, wanted, halo, pad=24):
    """Cover selected registrations plus a small rim, with disjoint cores and the full production halo."""
    h, w = g.shape
    mask = np.isin(sites[:, 4], list(wanted))
    if not mask.any():
        return
    ids = sites[mask]
    boxes = []
    for pid in np.unique(ids[:,4]):
        y, x = np.divmod(ids[ids[:,4] == pid, 0], w)
        l, t = max(0, x.min()-pad), max(0, y.min()-pad)
        r, b = min(w, x.max()+pad+1), min(h, y.max()+pad+1)
        # Merge intersecting cores only. Overlapping read halos are intentional.
        while True:
            match = next((q for q in boxes if q[0] < r and q[1] < b and l < q[2] and t < q[3]), None)
            if match is None:
                break
            boxes.remove(match)
            l,t,r,b = min(l,match[0]),min(t,match[1]),max(r,match[2]),max(b,match[3])
        boxes.append((l,t,r,b))
    for l,t,r,b in boxes:
        for job in tasks(i, g[t:b,l:r], hole[t:b,l:r], 640, halo):
            _, a, q, e, f, *_, n = job
            a, q, e, f = a+l, q+t, e+l, f+t
            yield [i, a, q, e, f, max(0,a-halo), max(0,q-halo), min(w,e+halo), min(h,f+halo), n]


def plan(c, package, root, focus=()):
    """Plan either the complete sheet or an explicitly bounded validation run.

    Reuse a previous result only when the entire core, halo, ownership and
    interior bitmap match. The parent is always read-only.
    """
    package = ssd(package)
    root.mkdir(exist_ok=True, parents=True)
    root = ssd(root)
    space(root, 6)
    need(not root.samefile(c.root), 'A new repair directory is required')
    policy = c.run['policy']
    core, halo = policy['core_nodes'], policy['halo_nodes']
    contract = dict(parent=str(c.root), parent_hash=c.key, package=str(package),
                    package_hash=sha(package), focus=sorted(set(focus)))
    ready = root/'registered.json'
    if ready.exists():
        need(read(ready)['binding'] == contract, 'Existing registered campaign differs')
        return read(ready)
    need(not (root/'pieces').exists(), 'Unidentified previous repair')
    packets = read(package)
    need(set(focus) <= {p['id'] for p in packets['accepted']}, 'Missing focus placement')
    need(sha(c.root/'index.i32') == c.doc['index_hash'], 'Changed base geometry index')
    parent = {tuple(map(int, job)): k for k, job in enumerate(c.jobs)}
    changed = set()
    data, inherited, files, summary = [], [], {}, []
    bits = root/'registered.bits'
    shutil.copyfile(c.root/'interior.bits', bits)
    with bits.open('r+b') as stream:
        for i, sites in registered_regions(c, package):
            if focus and not np.isin(sites[:,4], focus).any():
                continue
            changed.add(i)
            original = slab(c.regions[i], c.index)
            grid = place_sites(original, sites)
            hole = holes(grid)
            delta = int(hole.sum()) - int(c.totals[i, 2])
            summary.append(dict(region=i, nodes=len(sites), before=int(c.totals[i,2]),
                                after=int(hole.sum()), difference=delta))
            stream.seek(int(c.totals[i,3]))
            stream.write(np.packbits(hole, axis=None).tobytes())
            path = root / f'sites_{i}.npy'
            np.save(path, sites)
            files[path.name] = sha(path)
            jobs = (focus_tasks(i,grid,hole,sites,focus,halo) if focus else tasks(i,grid,hole,core,halo))
            for job in jobs:
                prior = parent.get(tuple(job), -1) if not focus else -1
                if prior >= 0:
                    box = job[5:9]
                    l, t, r, b = box
                    if (len(cropped_sites(sites, grid.shape[1], box)) or
                            not np.array_equal(hole[t:b,l:r], c.interior(i, box))):
                        prior = -1
                data.append(job)
                inherited.append(prior)
            del grid, hole
    if not focus:
        for k, job in enumerate(c.jobs):
            if int(job[0]) not in changed:
                data.append(job)
                inherited.append(k)
    todo = np.asarray(data, 'i8').reshape(-1, 10)
    np.save(root/'registered_jobs.npy', todo)
    np.save(root/'parent_jobs.npy', np.asarray(inherited, 'i8'))
    for name in ('registered.bits','registered_jobs.npy','parent_jobs.npy'):
        files[name] = sha(root/name)
    n = int(todo[:,9].sum())
    if not focus:
        need(n == c.run['summary']['hole_nodes'] + sum(q['difference'] for q in summary),
             'Updated hole census does not match task ownership')
    record = dict(schema='registered-trailfill-v1', binding=contract, hashes=files, regions=summary,
                  material=packets['total'], windows=len(todo), recompute=inherited.count(-1), hole_nodes=n)
    save(ready, record)
    log('Registered grid', len(summary), 'regions', len(todo), 'windows', inherited.count(-1), 'new solves', n, 'holes')
    return record


class Registered(Campaign):
    def __init__(self, root):
        root = ssd(root)
        rec = read(root/'registered.json')
        spec = rec['binding']
        super().__init__(Path(spec['parent']))
        self.parent = self.root
        self.previous_key = self.key
        self.previous_jobs = self.jobs
        self.package = ssd(spec['package'])
        need(rec['schema'] == 'registered-trailfill-v1' and spec['parent_hash'] == self.key and
             sha(self.package) == spec['package_hash'], 'Registration parent changed')
        self.root = root
        self.key = sha(root/'registered.json')
        self.folder = root/'pieces'
        self.folder.mkdir(exist_ok=True)
        self.packed = np.memmap(root/'registered.bits','u1','r')
        self.jobs = np.load(root/'registered_jobs.npy')
        self.prior = np.load(root/'parent_jobs.npy')
        self.sites = {}
        for name, digest in rec['hashes'].items():
            path = root/name
            need(sha(path) == digest, ('Registered input changed', name))
            if name.startswith('sites_'):
                self.sites[int(path.stem.split('_')[1])] = np.load(path, mmap_mode='r')
        self.run['summary'].update(hole_nodes=rec['hole_nodes'], windows=rec['windows'])
        self.focus = spec['focus']

    def seed_grid(self, i, box):
        grid, _ = super().seed_grid(i, box)
        if i not in self.sites:
            return grid, None
        sites = cropped_sites(self.sites[i], self.regions[i,3], box)
        return place_sites(grid, sites), sites

    def window(self, k, scratch):
        prev = int(self.prior[k])
        if prev >= 0:
            source = self.parent/'pieces'/f'{prev//1000:04d}'/f'{prev:07d}'
            note = source.with_suffix('.json')
            target = self.folder/f'{k//1000:04d}'/f'{k:07d}'
            marker = target.with_suffix('.json')
            if note.is_file() and not marker.exists():
                old = read(note)
                need(np.array_equal(self.jobs[k], self.previous_jobs[prev]) and
                     old['campaign'] == self.previous_key and old['k'] == prev and
                     ('patch' in old) == (old['status'] == 'patch'), 'Inconsistent inherited window')
                target.parent.mkdir(exist_ok=True)
                if 'patch' in old:
                    tmp = target.with_suffix('.pending.npz')
                    shutil.copyfile(source.with_suffix('.npz'), tmp)
                    need(sha(tmp) == old['patch'], 'Changed inherited triangles')
                    tmp.replace(target.with_suffix('.npz'))
                save(marker, dict(old, campaign=self.key, k=k, reused=prev, parent_receipt=sha(note)))
        return super().window(k, scratch)
