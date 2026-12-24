"""Selective ownership of original triangles along measured donor bridges.

The receiving chart retains its ID. A donor-side fragment gets a temporary
slot in the snapshot, backed by a disjoint original-face mask. Never apply
these slot numbers to the frozen assembly's chart index.
"""
import csv
import hashlib
import shutil

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from global_closeup import read, require, save, sha
from global_closeup_chart_partition import (COUNT, HEADER, MAGIC, PART, PATCH,
                                           POINT, sections, snapshot_header)
from global_closeup_joint_graph import cell_keys, connect, donor_grid, grid_edges


def components(grid):
    """Return per-face labels and the exact edge-connected pixel count."""
    _,faces,uv,h = grid
    a,b,diagonal = grid_edges(faces,uv,h)
    labels = connect(a,b,len(faces))
    area = np.bincount(labels)*(h*(h+1)//2)
    area -= h*np.bincount(labels[a[diagonal]],minlength=len(area))
    return labels,area


def routes(before, after, moved, limit=250000):
    """Find shortest paths across missing chart material to qualifying remnants.

    Contract each measured surviving component. A face that vanished despite
    retaining all its owners cannot be used to infer a bridge.
    """
    chart,faces,uv,h = before
    _,new_faces,new_uv,step = after
    require(h==step and chart.min()>=0 and chart.max()<len(moved), 'Invalid donor grid')
    labels,area = components(after)
    source = np.flatnonzero(area>=limit)
    if not len(source):
        return []
    old = cell_keys(uv,faces,h)
    new = cell_keys(new_uv,new_faces,h)
    _,i,j = np.intersect1d(old,new,assume_unique=True,return_indices=True)
    node = np.full(len(faces),-1,'<i4')
    node[i] = labels[j]
    missing = np.flatnonzero((node<0) & moved[chart[faces]].any(1))
    if not len(missing):
        return []
    node[missing] = len(area)+np.arange(len(missing))
    l,r,_ = grid_edges(faces,uv,h)
    a,b = node[l],node[r]
    live = (a>=0)&(b>=0)&(a!=b)
    a,b = a[live],b[live]
    n = len(area)+len(missing)
    graph = coo_matrix((np.ones(len(a),np.float64),(a,b)),shape=(n,n)).tocsr()
    graph.data[:] = 1.
    dist,pred,_ = dijkstra(graph,directed=False,indices=source.astype('i4'),
                           min_only=True,return_predecessors=True)
    result = []
    for start in np.flatnonzero((area<limit)&np.isfinite(dist[:len(area)])):
        k = start
        path = []
        while pred[k]>=0:
            k = pred[k]
            if k>=len(area):
                path.append(missing[k-len(area)])
        if path:
            vertices = np.unique(faces[path])
            vertices = vertices[moved[chart[vertices]]]
            result.append((int(area[start]),vertices,int(start)))
    return sorted(result,key=lambda x:(-x[0]/len(x[1]),x[2]))


def source_metric(xyz,uv):
    """Original 3-D triangle area and both flattening stretches, as in chart_refit."""
    p,q = (xyz[:,i].astype(float)-xyz[:,0] for i in (1,2))
    u,v = (uv[:,i]-uv[:,0] for i in (1,2))
    def dot(a,b):
        return np.einsum('ij,ij->i',a,b)
    a,b,c = dot(p,p),dot(q,q),dot(p,q)
    d = a*b-c*c
    require(np.all(d>0) and np.isfinite(uv).all(), 'Invalid source triangle')
    trace = (b*dot(u,u)+a*dot(v,v)-2*c*dot(u,v))/d
    delta = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    hi = .5*(trace+np.sqrt(np.maximum(0.,trace*trace-4*delta*delta/d)))
    return .5*np.sqrt(d),(hi<=1.21)&(trace-hi>=.81)


def nearest_faces(triangles, points, max_distance=np.inf):
    """Closest source UV face in range, or -1. Break ties by face ID.

    Registered context can borrow a chart label from the same region even
    thousands of voxels away. Never move that context by nearest ID alone.
    """
    from scipy.spatial import cKDTree
    require(max_distance>=0 and len(triangles)>0 and np.isfinite(triangles).all() and np.isfinite(points).all(),
            'Invalid chart geometry')
    centres = triangles.mean(axis=1)
    radius = np.linalg.norm(triangles-centres[:,None],axis=2).max()
    tree = cKDTree(centres)
    result = np.full(len(points),-1,'<i4')
    # A centroid is a feasible point. The triangle inequality excludes
    # triangles whose centres are farther away than this bound.
    for n in range(0,len(points),256):
        q = points[n:n+256]
        nearest = tree.query(q)[0]
        close = np.flatnonzero(nearest<=max_distance+radius+1e-7)
        if not len(close):
            continue
        q = q[close]
        hits = tree.query_ball_point(q,nearest[close]+radius+1e-7,return_sorted=True)
        count = np.fromiter(map(len,hits),int,count=len(q))
        require((count>0).all(), 'Missing source triangle')
        ids = np.concatenate(hits)
        offset = np.cumsum(count)-count
        p = np.repeat(q,count,axis=0)
        pos = triangles[ids]
        ab = np.roll(pos,-1,axis=1)-pos
        ap = p[:,None]-pos
        cross = ab[:,:,0]*ap[:,:,1]-ab[:,:,1]*ap[:,:,0]
        inside = ((cross>=0).all(1)|(cross<=0).all(1)) & (np.abs(cross.sum(1))>0)
        length = np.sum(ab*ab,axis=2)
        t = np.clip(np.sum(ap*ab,axis=2)/np.maximum(length,1e-30),0.,1.)
        distance = np.sum((ap-t[:,:,None]*ab)**2,axis=2).min(1)
        distance[inside] = 0.
        best = np.minimum.reduceat(distance,offset)
        face = np.minimum.reduceat(
            np.where(distance==np.repeat(best,count),ids,len(triangles)),offset)
        result[n+close] = np.where(best<=max_distance**2,face,-1)
    return result


def split_metric(area,inside,keep):
    result = []
    for side in [keep,~keep]:
        total = float(area[side].sum())
        if not total or not np.isfinite(total):
            return None
        fraction = float(area[side & inside].sum())/total
        if fraction<.90:
            return None
        result.append(dict(faces=int(side.sum()),area=total,within10=fraction))
    return result


def original_uv(placement,xy):
    _,origin,rot,shift = placement
    return (xy-shift)@rot+origin


class Mesh:
    """Read only the original indexed charts touched by a proposed bridge."""
    def __init__(self,pool,regions):
        from global_closeup_chart_joints import source_geometry
        from global_closeup_extract import header
        self.idx,self.ref,self.xyz,self.uv = source_geometry(pool,regions)
        path = pool/'stage6_repaired.vmesh'
        nv,nf = header(path)
        self.faces = np.memmap(path,'<i4','r',64+28*nv,(nf,3))

    def chart(self,c):
        require(0<=c<len(self.ref) and self.ref[c]>=0, 'Unknown source chart')
        row = self.idx[self.ref[c]]
        faces = self.faces[row['f0']:row['f1']]
        require(len(faces) and faces.min()>=row['v0'] and faces.max()<row['v1'],
                'Face crosses the source chart')
        uv = self.uv[faces]
        area,band = source_metric(self.xyz[faces],uv)
        return int(row['f0']),uv,area,band


def split_path(mesh,before,vertices,old,placements,width):
    """Return a band of original faces around a path of adjacent donor triangles."""
    from scipy.spatial import cKDTree
    chart,_,uv,h = before
    require(np.isfinite(width) and width>=h, 'A bridge needs at least one grid pitch of support')
    splits = {}
    for c in np.unique(chart[vertices]):
        if old[c] not in placements:
            return None
        part = placements[old[c]]
        route = original_uv(part,uv[vertices[chart[vertices]==c]])
        _,tri,area,band = mesh.chart(c)
        keep = cKDTree(route).query(tri.mean(1))[0]<=width
        support = nearest_faces(tri,route,h)
        if (support<0).any():
            return None
        keep[support] = True
        if split_metric(area,band,keep) is None:
            return None
        splits[int(c)] = keep
    return splits


def records(folder, wanted):
    """Seek past unrelated grids, including on full-scroll snapshots."""
    pending = set(wanted)
    with (folder/'active/sections.bin').open('rb') as stream:
        n = snapshot_header(stream)[0]
        for _ in range(n):
            header = stream.read(PATCH.itemsize)
            h = np.frombuffer(header,PATCH)[0]
            size = (int(h['data'])+int(h['fill']))*POINT.itemsize
            key = int(h['id'])
            if key in pending:
                nodes = stream.read(size)
                count = COUNT.unpack(stream.read(COUNT.size))[0]
                require(0<count<=h['charts'] and len(nodes)==size, 'Invalid selected section')
                members = stream.read(count*PART.itemsize)
                require(len(members)==count*PART.itemsize, 'Truncated member table')
                yield key,(header,nodes,COUNT.pack(count),members)
                pending.remove(key)
                if not pending:
                    return
            else:
                stream.seek(size,1)
                count = COUNT.unpack(stream.read(COUNT.size))[0]
                stream.seek(count*PART.itemsize,1)
    require(not pending,'Missing section in parent grid')


def prepare(mesh, masks, old, active, frames, section):
    """Validate an exact two-way partition of each touched chart."""
    plan = []
    high = old.max()
    for c in sorted(masks):
        require(0<=c<len(old) and old[c]>=0 and active[c]>high and
                active[c] in frames and frames[active[c]][0]==section and
                old[c] in frames and frames[old[c]][0]!=section, 'Not a surviving donor')
        first,tri,area,band = mesh.chart(c)
        mask = masks[c]
        require(mask.dtype==bool and mask.shape==area.shape, 'Invalid face mask')
        metric = split_metric(area,band,mask)
        require(metric is not None, 'Empty or out-of-band fragment')
        entry = dict(chart=int(c),slot=len(old)+len(plan),first=first,faces=len(area),
                     donor=frames[old[c]][0],old_part=int(old[c]),new_part=int(active[c]),
                     returned=metric[0],retained=metric[1])
        plan.append((entry,mask,tri))
    require(plan, 'No supported cuts')
    return plan


def samples(grid, h, c, frame, tri, mask):
    ids = np.flatnonzero(grid['chart']==c)
    xy = grid['uv'][ids].astype(float)*int(h['step'])
    face = nearest_faces(tri,original_uv(frame,xy),int(h['step']))
    found = face>=0
    return ids[found][mask[face[found]]]


def prune_seams(grid, keep, seams):
    """Discard extrapolations if either of their measured anchors was cut."""
    for row in seams:
        if int(row['anchored']):
            node,a,b = (int(row[k]) for k in ('node','left','right'))
            require(min(a,b,node)>=0 and max(a,b,node)<len(grid) and
                    grid['chart'][a]>=0 and grid['chart'][b]>=0 and
                    grid['chart'][a]!=grid['chart'][b], 'Invalid seam endpoints')
            keep[node] &= keep[a] and keep[b]


def edit_section(record, plan, frames, owners, section, joint, parent_record=None):
    head,nodes,size,blob = record
    h = np.frombuffer(head,PATCH)[0].copy()
    points = np.frombuffer(nodes,POINT)
    members = np.frombuffer(blob,PART).copy()
    parts = members['original']
    require(members['depth'].min()>=0 and members['depth'].max()<=6, 'Growth depth exceeded')
    by_id = {int(k):i for i,k in enumerate(parts['id'])}
    require(len(by_id)==len(parts), 'Repeated part')
    if h['id']==section:
        keep = np.ones(len(points),bool)
        for e,mask,tri in plan:
            p = parts[by_id[e['new_part']]]
            require(p['charts']==1 and p['faces']==e['faces'] and
                    np.isclose(p['area'],e['returned']['area']+e['retained']['area'],rtol=1e-6),
                    'Changed receiver chart')
            ids = samples(points,h,e['chart'],frames[e['new_part']],tri,mask)
            keep[ids] = False
            p['faces'],p['area'] = e['retained']['faces'],e['retained']['area']
        with (joint/'seams.csv').open(newline='') as f:
            prune_seams(points,keep,csv.DictReader(f))
        points = points[keep]
    else:
        source = np.frombuffer(parent_record[0],PATCH)[0]
        require(all(h[k]==source[k] for k in ('id','x','y','w','h','step')), 'Changed donor grid')
        original = np.frombuffer(parent_record[1],POINT)
        chunks = [points]
        for e,mask,tri in plan:
            if e['donor']!=h['id']:
                continue
            part = e['old_part']
            ids = samples(original,h,e['chart'],frames[part],tri,mask)
            require(len(ids), 'No original donor samples')
            block = original[ids]
            block['chart'] = e['slot']
            chunks.append(block)
            p = parts[by_id[part]]
            p['charts'] += 1
            p['faces'] += e['returned']['faces']
            p['area'] += e['returned']['area']
        points = np.concatenate(chunks)
        key = points['uv'][:,1].astype('i8')*int(h['w'])+points['uv'][:,0]
        order = np.argsort(key)
        require(np.all(np.diff(key[order])>0), 'Collision with existing donor sample')
        points = points[order]
    data = points['chart'][points['chart']>=0]
    ids,count = np.unique(owners[data],return_counts=True)
    require(set(ids)<=by_id.keys(), 'Unowned section samples')
    counts = dict(zip(ids,count))
    parts['data'] = [counts.get(k,0) for k in parts['id']]
    if h['id']==section:
        require(all(counts.get(e['new_part'],0)>0 for e,_,_ in plan), 'Emptied receiver chart')
    for field in ('charts','faces','area'):
        h[field] = parts[field].sum()
    h['data'],h['fill'] = len(data),len(points)-len(data)
    return h.tobytes(),points.tobytes(),size,members.tobytes()


def partition(base, dest, joint, originals, frames, plan, section, regions):
    """Stream the partition, preserving every untouched record byte for byte."""
    src = base/'active'
    stage = dest/'snapshot.partial'
    stage.mkdir(parents=True)
    edits = [e for e,_,_ in plan]
    donors = {e['donor'] for e in edits}
    owners = np.fromfile(src/'parts.i32','<i4')
    require(len(owners)==len(regions) and all(owners[e['chart']]==e['new_part'] and
            e['slot']==len(owners)+j for j,e in enumerate(edits)), 'Inconsistent source slots')
    labels = np.append(owners,np.array([e['old_part'] for e in edits],'<i4'))
    source = np.append(regions,regions[[e['chart'] for e in edits]])
    seen = set()
    total = [0,0,0]
    with (src/'sections.bin').open('rb') as f, (stage/'sections.bin').open('xb') as w:
        n,p,c,t = snapshot_header(f)
        require(c==np.sum(owners>=0), 'Original snapshot does not match owner table')
        w.write(HEADER.pack(MAGIC,n,p,c+len(plan),t))
        expected = read(joint/'verified.json')
        for record in sections(f,n):
            h = np.frombuffer(record[0],PATCH)[0]
            k = int(h['id'])
            if k==section or k in donors:
                require(k not in seen, 'Duplicate cut section')
                if k==section:
                    digest = hashlib.sha256(HEADER.pack(MAGIC,1,int(h['charts']),int(h['charts']),int(h['faces'])))
                    for data in record:
                        digest.update(data)
                    require(digest.hexdigest()==expected['active/sections.bin'] and
                            sha(joint/'seams.csv')==expected['seams.csv'], 'Changed receiver or seam order')
                record = edit_section(record,plan,frames,labels,section,joint,originals.get(k))
                h = np.frombuffer(record[0],PATCH)[0]
                seen.add(k)
            total[0] += COUNT.unpack(record[2])[0]
            total[1] += int(h['charts'])
            total[2] += int(h['faces'])
            for data in record:
                w.write(data)
    require(seen==donors|{section} and total==[p,c+len(plan),t], 'Unbalanced selective cut')
    labels.tofile(stage/'parts.i32')
    if (src/'placements.csv').exists():
        shutil.copyfile(src/'placements.csv',stage/'placements.csv')
    source.tofile(dest/'regions.i32')
    with (dest/'returned.u8').open('xb') as f:
        for _,mask,_ in plan:
            mask.astype('u1').tofile(f)
    save(dest/'cuts.json',dict(original_slots=len(owners),original_charts=c,original_faces=t,
                              section=section,edits=edits))
    stage.rename(dest/'active')
    return {name:sha(dest/name) for name in ('cuts.json','returned.u8','regions.i32','active/parts.i32')}


def readback(folder, hashes, mesh, old, active, regions):
    """Reconcile the mask bytes with the original mesh and the assignment tables."""
    for name in ('cuts.json','returned.u8','regions.i32','active/parts.i32'):
        require(sha(folder/name)==hashes[name], 'Changed cut input '+name)
    receipt = read(folder/'cuts.json')
    edits = receipt['edits']
    indices = [e['chart'] for e in edits]
    n = len(old)
    require(n==len(active)==len(regions)==receipt['original_slots'] and indices and
            indices==sorted(set(indices)) and 0<=indices[0]<=indices[-1]<n and
            (active[indices]>old.max()).all() and (old[indices]>=0).all(),
            'Invalid chart split ledger')
    owners = np.fromfile(folder/'active/parts.i32','<i4')
    source = np.fromfile(folder/'regions.i32','<i4')
    require(np.array_equal(owners,np.append(active,old[indices])) and
            np.array_equal(source,np.append(regions,regions[indices])), 'Wrong split owner or source')
    with (folder/'active/sections.bin').open('rb') as f:
        _,_,charts,faces = snapshot_header(f)
    require(charts==len(edits)+receipt['original_charts']==np.sum(owners>=0) and
            faces==receipt['original_faces'], 'Cut totals changed')
    with (folder/'returned.u8').open('rb') as f:
        for j,e in enumerate(edits):
            c = e['chart']
            start,_,area,band = mesh.chart(c)
            bits = np.frombuffer(f.read(len(area)),'u1')
            require(e['slot']==n+j and e['old_part']==old[c] and e['new_part']==active[c] and
                    e['first']==start and e['faces']==len(area)==len(bits) and (bits<=1).all(),
                    'Incorrect source face mapping')
            require(split_metric(area,band,bits.astype(bool))==[e['returned'],e['retained']],
                    'Missing faces or changed split stretch')
        require(not f.read(1), 'Trailing source faces')
    return receipt


def propose(mesh, before, after, old, active, frames, widths=(6,8,12), limit=24):
    """Competing bridges. Try individual paths as well as shared trunks.

    Skip unsupported paths without excluding later independent routes. The
    order only determines what gets tried, never the acceptance criterion.
    """
    require(limit>0 and widths,'Empty cut search')
    paths = routes(before,after,old!=active)
    seen = set()
    for width in widths:
        merged = {}
        for mass,vertices,component in paths[:limit]:
            single = split_path(mesh,before,vertices,old,frames,width)
            if single is None:
                continue
            combined = dict(merged)
            for c,mask in single.items():
                combined[c] = mask | merged[c] if c in merged else mask
            if all(split_metric(*mesh.chart(c)[2:],combined[c]) for c in single):
                merged = combined
            for proposal in (single,merged):
                if not proposal:
                    continue
                digest = hashlib.sha256()
                for c in sorted(proposal):
                    digest.update(int(c).to_bytes(4,'little'))
                    digest.update(proposal[c])
                if digest.digest() not in seen:
                    seen.add(digest.digest())
                    yield proposal


def cut_graph(mesh, grid, masks, owners, frames, *, donor=None):
    """Compress many competing cuts into a single exact deletion graph.

    A sample's label describes which original triangle supports it, shared
    over all alternatives. For a donor, exclude faces that the prior export
    already disproved independently of chart transfer. For a receiver,
    conservatively charge all vertices in the cut to the donor. Native
    re-export is still required for seam anchors, alias and rim decisions.
    """
    from global_closeup_joint_graph import compress
    chart,faces,uv,h = grid
    possible = {}
    for proposal in masks:
        for c,m in proposal.items():
            possible[c] = possible.get(c,False) | m
    keys = sorted(possible)
    # 0 always present. 1 is transferred material outside the candidate.
    labels = np.zeros(len(chart),'<i4')
    if donor is not None:
        after,moved = donor
        _,other,placed,step = after
        require(step==h, 'Changed pitch across cut')
        labels[moved[chart]] = 1
        seen = np.isin(cell_keys(uv,faces,h),cell_keys(placed,other,h))
        faces = faces[seen | labels[faces].any(1)]
    order = np.argsort(chart,kind='stable')
    position = np.searchsorted(chart,keys,sorter=order)
    stops = np.searchsorted(chart,keys,side='right',sorter=order)
    offset = 2
    lookup = {}
    for c,a,b in zip(keys,position,stops):
        ids = order[a:b]
        _,tri,_,_ = mesh.chart(c)
        face = nearest_faces(tri,original_uv(frames[owners[c]],uv[ids]),h)
        found = (face>=0) & possible[c][face]
        labels[ids[found]] = offset+face[found]
        lookup[c] = slice(offset,offset+len(tri))
        offset += len(tri)
    graph = compress(labels,faces,uv,h).compact()
    def measure(selection):
        live = np.full(offset,donor is None,bool)
        live[0],live[1] = True,False
        for c,mask in selection.items():
            live[lookup[c]] = mask if donor is not None else ~mask
        mass = graph.components(live)[2]
        return int(mass.sum()),int(mass[mass<250000].sum()),int(mass.max(initial=0))
    return measure


def rank(options, joint, selected):
    """Rank by useful donor recovery after paying for loss on both sides."""
    _,_,main = joint({})
    r0,v0,_ = joint(selected)
    result = []
    for i,(mask,delta,gain) in enumerate(options):
        require(selected.keys().isdisjoint(mask), 'Donors sharing a source chart')
        r,v,connected = joint(selected | mask)
        coverage = delta+r-r0
        useful = coverage+gain+v0-v
        # Two large disconnected halves still count as useful by area.
        # Protect the largest component separately from the tray metric.
        if (gain>v-v0 and useful>0 and connected*100>=99*max(main,r)
                and (r-v)*100>=(r0-v0)*99):
            result.append(dict(index=i,useful=useful,coverage=coverage,recovered=gain,
                               receiver_debit=r0-v0-r+v,faces=sum(int(m.sum()) for m in mask.values())))
    return sorted(result,key=lambda x:(-x['useful'],-x['coverage'],x['faces']))


def search(parent, prior, joint, donors, mesh, frames, old, active, section, widths, limit,
           *, protect_area=True):
    """Test alternate routes on each donor, then recheck their combined effect."""
    options = {}
    for k in donors:
        before,after = donor_grid(parent,k),donor_grid(prior,k)
        candidates = list(propose(mesh,before,after,old,active,frames,widths,limit))
        if not candidates:
            continue
        graph = cut_graph(mesh,before,candidates,old,frames,donor=(after,old!=active))
        first,tray,large = graph({})
        for mask in candidates:
            area,low,main = graph(mask)
            if (low<tray and area-low>first-tray and main>=large and
                    sum(int(m.sum()) for m in mask.values())>=2):
                options.setdefault(k,[]).append((mask,area-first,tray-low))
        print(f'Donor {k} has {len(options.get(k,[]))} options',flush=True)
    if not options:
        return {},{}
    all_masks = [m for group in options.values() for m,_,_ in group]
    receiver = cut_graph(mesh,donor_grid(prior,section),all_masks,active,frames)
    original = dict(records(parent,options))
    current = dict(records(prior,set(options)|{section}))
    selected,estimates = {},{}
    for k,group in options.items():
        ranked = rank(group,receiver,selected)
        if ranked:
            print(f'Donor {k} useful range up to {ranked[0]["useful"]}, '
                  f'coverage up to {max(r["coverage"] for r in ranked)}',flush=True)
        for score in ranked:
            if protect_area and score['coverage']<0:
                continue
            mask = group[score['index']][0]
            plan = prepare(mesh,mask,old,active,frames,section)
            labels = np.append(active,[e['old_part'] for e,_,_ in plan])
            try:
                edit_section(current[k],plan,frames,labels,section,joint,original[k])
                edit_section(current[section],plan,frames,labels,section,joint)
            except ValueError as err:
                if str(err) not in ('No original donor samples','Emptied receiver chart'):
                    raise
                continue
            selected.update(mask)
            estimates[k] = score
            print(f'Proposed return to {k}',score,flush=True)
            break
    return selected,estimates


def surface_distance(xyz,points):
    """Distance from each scanner-space sample to its assigned 3-D triangle."""
    a,b,c = xyz.astype(float).transpose(1,0,2)
    n = np.cross(b-a,c-a)
    def dot(u,v):
        return np.einsum('ij,ij->i',u,v)
    den = dot(n,n)
    require((den>0).all(),'Degenerate source face')
    inner = np.ones(len(xyz),bool)
    edge = np.full(len(xyz),np.inf)
    for x,y in ((a,b),(b,c),(c,a)):
        q,d = points-x,y-x
        inner &= dot(n,np.cross(d,q))>=0
        t = np.clip(dot(q,d)/dot(d,d),0,1)
        v = q-t[:,None]*d
        edge = np.minimum(edge,dot(v,v))
    return np.sqrt(np.where(inner,dot(points-a,n)**2/den,edge))


def check_samples(folder, mesh, frames):
    """Locate both exported children in their frozen UV frames.

    Each new label has to belong to the donor mask and lie near that
    triangle in scanner space. Unmoved distant context cannot serve as
    evidence for a cut. Check all receiver labels for duplicate claims.
    """
    from global_closeup_extract import header as mesh_header
    ledger = read(folder/'cuts.json')
    raw = np.fromfile(folder/'returned.u8','u1')
    result = folder/'result'
    with (result/'sections.csv').open(newline='') as f:
        table = {int(r['region']):r for r in csv.DictReader(f)}
    path = result/'global_surface.vmesh'
    n,_ = mesh_header(path)
    tags = np.memmap(result/'global_surface_chart.i32','<i4','r',shape=(n,))
    support = np.memmap(result/'global_surface_support.u8','u1','r',shape=(n,))
    xyz = np.memmap(path,'<f4','r',64,(n,3))
    uv = np.memmap(path,'<f8','r',64+12*n,(n,2))
    counts = {}
    for e in ledger['edits']:
        c = e['chart']
        start,t,_,_ = mesh.chart(c)
        mask,raw = raw[:len(t)].astype(bool),raw[len(t):]
        require(len(mask)==len(t) and start==e['first'], 'Incomplete split receipt')
        for returning in (True,False):
            slot = e['slot'] if returning else c
            part = e['old_part'] if returning else e['new_part']
            k = e['donor'] if returning else ledger['section']
            row = table[k]
            v,w,h = (int(row[name]) for name in ('v_begin','v_end','grid_step'))
            ids = np.flatnonzero(tags[v:w]==slot)+v
            require(len(ids) and frames[part][0]==k, 'Missing or misdirected cut samples')
            local = original_uv(frames[part],uv[ids]-[float(row['offset_u']),0.])
            face = nearest_faces(t,local,h)
            found = face>=0
            require(found.any() and (mask[face[found]]==returning).all(),
                    'A surface sample crossed the cut')
            if returning:
                require(found.all(),'Returned sample too far from original UV')
                physical = mesh.xyz[mesh.faces[start+face]]
                gap = surface_distance(physical,xyz[ids])
                measured = int((support[ids]==0).sum())
                require(measured>0 and gap.max()<=h,'Unsupported returned scanner sample')
                counts[c] = dict(donor=k,faces=e['returned']['faces'],samples=len(ids),
                                 measured=measured,max_gap=float(gap.max()))
    require(not len(raw),'Unassigned face masks')
    return counts
