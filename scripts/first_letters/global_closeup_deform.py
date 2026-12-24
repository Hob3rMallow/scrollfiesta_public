"""Bounded nonrigid recovery for the offline Global chart rejoin stage.

Fit one smooth displacement in the receiver plane for a whole fragment.
Sample it at original vertices only. The pinned fitter still sees the same
scan coordinates, faces, and anchor charts. Exported coordinates are checked
against these same triangles and are never snapped to the receiver.
"""
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from global_closeup import read, require, save, sha
from global_closeup_chart_joints import POSES
from global_closeup_chart_partition import HEADER, MAGIC, COUNT
from global_closeup_selective import source_metric


MAX_MOVE = 6.
MAX_GRADIENT = .18


def coords(mesh,row):
    c = int(row['chart'])
    require(0<=c<len(mesh.ref) and mesh.ref[c]>=0, 'Missing original chart')
    rec = mesh.idx[mesh.ref[c]]
    sl = slice(int(rec['v0']),int(rec['v1']))
    f = mesh.faces[rec['f0']:rec['f1']]-int(rec['v0'])
    require(len(f)>0 and f.min()>=0 and f.max()<sl.stop-sl.start, 'Invalid original faces')
    x = np.asarray(mesh.xyz[sl],float)
    u = mesh.uv[sl]-(rec['lo']+rec['hi'])*.5
    q = (u[:,0]+1j*u[:,1])*row['rotation']+row['center']
    return x,np.column_stack((q.real,q.imag)),f


def rim(mesh,row):
    """Exposed source edges and a local orthonormal UV to XYZ basis."""
    x,q,f = coords(mesh,row)
    pairs = np.sort(np.stack((f,np.roll(f,1,axis=1)),axis=2).reshape(-1,2),axis=1)
    sides,count = np.unique(pairs,axis=0,return_counts=True)
    ids = np.unique(sides[count==1])
    # UV to XYZ tangent via nearest measured samples.
    near = cKDTree(q).query(q[ids],k=min(10,len(q)))[1]
    du = q[near]-q[ids,None]
    dx = x[near]-x[ids,None]
    J = np.linalg.pinv(du)@dx
    u,s,vt = np.linalg.svd(J,full_matrices=False)
    good = (s[:,1]>.8)&(s[:,0]<1.2)
    return x[ids][good],q[ids][good],(u@vt)[good]


def matches(mesh,table,ids):
    """Infer in-plane offsets from measured rims, never from generated fill.

    The two rims need not meet at identical samples. Subtract the physical
    separation projected into their common tangent plane. Normal separation
    or disagreement of the two frames excludes parallel layers and folds.
    """
    fixed = [(a,rim(mesh,a)) for a in table if a['chart'] not in ids]
    for p in table:
        if p['chart'] not in ids:
            continue
        x,q,J = rim(mesh,p)
        for a,(y,r,K) in fixed:
            if not len(y):
                continue
            dist,i = cKDTree(y).query(x)
            dx = x-y[i]
            change = np.einsum('nij,nj->ni',.5*(J+K[i]),dx)
            d = (r[i]-q)+change
            residual = dx-np.einsum('nij,ni->nj',J,change)
            keep = (dist<=7.) & (np.linalg.norm(residual,axis=1)<=1.4) & (np.linalg.norm(d,axis=1)<=8.)
            keep &= ((J*K[i]).sum((1,2))>=1.94)
            if keep.sum()>=5 and np.linalg.norm(np.ptp(q[keep],axis=0))>=10:
                yield int(p['chart']),int(a['chart']),q[keep],d[keep]


def displacement(q,field):
    weights = np.asarray(field['weights'])
    return np.exp(-cdist(q,field['centres'],'sqeuclidean')/(2*field['radius']**2))@weights


def estimate(pairs,radius,gain):
    """Regularized radial basis fit, withholding every fourth rim pair."""
    if len({entry[1] for entry in pairs})<2:
        return None
    q = np.concatenate([x[2] for x in pairs])
    d = np.concatenate([x[3] for x in pairs])
    test = np.concatenate([np.arange(len(x[2]))%4==0 for x in pairs])
    bins,inverse = np.unique(np.floor(q[~test]/16),axis=0,return_inverse=True)
    if len(bins)>512:
        return None
    centre = np.stack([q[~test][inverse.ravel()==i].mean(0) for i in range(len(bins))])
    g = np.exp(-cdist(q[~test],centre,'sqeuclidean')/(2*radius**2))
    w = np.linalg.solve(g.T@g+.3*np.eye(len(centre)),g.T@d[~test])
    field = dict(centres=centre.tolist(),weights=(w*gain).tolist(),radius=radius,gain=gain)
    change = displacement(q[test],field)
    def rms(v):
        return float(np.sqrt(np.mean((v*v).sum(1))))
    before,after = rms(d[test]),rms(d[test]-change)
    # A uniform offset is a rigid retry. Require evidence for spatial variation.
    if before<.5 or after>min(2.,.75*before) or rms(change-change.mean(0))<.3:
        return None
    # Strong support along a long edge must not conceal a bad short seam.
    for _,_,pos,delta in pairs:
        left = delta[::4]
        right = left-displacement(pos[::4],field)
        if rms(right)>min(2.,max(.5,rms(left))):
            return None
    field.update(controls=len(q)-int(test.sum()),withheld=int(test.sum()),before=before,after=after,
                 seams=[[a,b,len(x)] for a,b,x,_ in pairs])
    return field


def metric(x,uv,warped,f):
    """Check the actual linear map on every triangle, including skinny faces."""
    a,b = uv[f],warped[f]
    area,old = source_metric(x[f],a)
    _,new = source_metric(x[f],b)
    u,v = [t[:,1:]-t[:,:1] for t in (a,b)]
    if np.any(np.abs(np.linalg.det(u))<1.e-12):
        return None
    grad = np.linalg.solve(u,v-u)
    move = float(np.linalg.norm(warped-uv,axis=1).max())
    slope = float(np.linalg.svd(grad,compute_uv=False).max())
    ratios = [float(area[m].sum()/area.sum()) for m in (old,new)]
    # A displacement gradient below one precludes a sign flip or collapse.
    if not (move<=MAX_MOVE and slope<=MAX_GRADIENT and min(ratios)>=.90):
        return None
    return dict(before=ratios[0],after=ratios[1],max_move=move,max_gradient=slope)


def warp(mesh,row,field):
    """Return absolute source UVs, displaced UVs and original local face IDs."""
    x,q,f = coords(mesh,row)
    rec = mesh.idx[mesh.ref[row['chart']]]
    uv = mesh.uv[rec['v0']:rec['v1']]
    z = row['rotation']
    delta = displacement(q,field)@np.array([[z.real,-z.imag],[z.imag,z.real]])
    return x,uv,uv+delta,f


def subset(mesh,table,ids,field):
    """Construct a small, independently indexed view for native chart-refit."""
    data = []
    adjusted = table.copy()
    checks = {}
    for pose in adjusted:
        c = int(pose['chart'])
        rec = mesh.idx[mesh.ref[c]]
        if c in ids:
            x,uv,q,f = warp(mesh,pose,field)
            check = metric(x,uv,q,f)
            if not check:
                return None
            checks[str(c)] = check
            # The fitter subtracts the indexed bbox centre. Compensate for
            # its change, leaving the true source pose in the final ledger.
            offset = .5*(q.min(0)+q.max(0)-rec['lo']-rec['hi'])
            pose['center'] += pose['rotation']*complex(*offset)
        else:
            x,_,f = coords(mesh,pose)
            q = mesh.uv[rec['v0']:rec['v1']]
        data.append((c,x.astype('<f4'),q,f))
    return data,adjusted,checks


def write_pool(path,data):
    nv = sum(len(x) for _,x,_,_ in data)
    nf = sum(len(f) for _,_,_,f in data)
    mesh = path/'stage6_repaired.vmesh'
    with mesh.open('xb') as stream:
        stream.write(struct.pack('<8s4I5Q',b'VESMESH1',1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
        for _,x,_,_ in data:
            x.tofile(stream)
        for _,_,q,_ in data:
            q.tofile(stream)
        v = 0
        for _,x,_,f in data:
            (f+v).astype('<i4').tofile(stream)
            v += len(x)
    with (path/'stage6_repaired_chart.i32').open('xb') as tags, \
            (path/'stage6_repaired.vmesh.chartidx').open('xb') as index:
        index.write(struct.pack('<8s2I6Q',b'VMCHIDX1',1,3,nv,nf,mesh.stat().st_size,nv*4,0,len(data)))
        v = t = 0
        for c,x,q,f in data:
            np.full(len(x),c,'<i4').tofile(tags)
            index.write(struct.pack('<ii4Q10d',c,0,v,v+len(x),t,t+len(f),
                                    *x.min(0),*x.max(0),*q.min(0),*q.max(0)))
            v += len(x)
            t += len(f)


def restore_frames(source,native,out,table):
    """Unpack the native fit using the full pool's region IDs and origins."""
    from global_closeup_rejoin import local_record
    h,_,base = local_record(source)
    r,points,parts = local_record(native)
    require(np.array_equal(parts['original']['id'],table['part']) and
            np.array_equal(base['original']['id'],table['part']) and
            np.array_equal(base['original']['faces'],parts['original']['faces']) and
            np.array_equal(base['depth'],parts['depth']), 'Changed source during local fit')
    block = parts.copy()
    block['source'] = base['source']
    block['pose'] = base['pose']
    for j,name in enumerate(('x','y')):
        block['pose'][:,2+j] += h[name]-r[name]
        block['original'][name] = base['original'][name]
    stage = out/'active'
    stage.mkdir()
    with (stage/'sections.bin').open('xb') as f:
        f.write(HEADER.pack(MAGIC,1,len(table),len(table),int(r['faces'])))
        f.write(r.tobytes())
        points.tofile(f)
        f.write(COUNT.pack(len(table)))
        block.tofile(f)
    with (source/'active/placements.csv').open(newline='') as src, \
            (stage/'placements.csv').open('x',newline='') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst,reader.fieldnames)
        writer.writeheader()
        for row,b in zip(reader,block,strict=True):
            require(int(row['region'])==b['original']['id'], 'Mismatched original pose')
            writer.writerow(dict(row,tx=float(b['pose'][2]),ty=float(b['pose'][3])))
    shutil.copyfile(native/'chart_stretch.csv',out/'chart_stretch.csv')
    table.tofile(out/'selected.bin')


def fit(source,mesh,regions,exe,out,threads,pairs,radius,gain):
    """Run a native refit on the field if every source chart qualifies."""
    from global_closeup_rejoin import local_record
    field = estimate(pairs,radius,gain)
    if field is None:
        return 'weak_evidence'
    table = np.fromfile(source/'selected.bin',POSES)
    info = read(source/'hypothesis.json')
    data = subset(mesh,table,info['charts'],field)
    if data is None:
        return 'distortion'
    charts,adjusted,checks = data
    h,_,parts = local_record(source)
    require(np.all(parts['depth']==parts['depth'][0]),'Mixed join depths')
    native = out/'native'
    native.mkdir(parents=True)
    write_pool(native,charts)
    adjusted.tofile(native/'selected.bin')
    ids = table['chart']
    labels = np.full(ids.max()+1,-1,'<i4')
    labels[ids] = regions[ids]
    labels.tofile(native/'regions.i32')
    with (native/'fit.log').open('xb') as log:
        result = subprocess.run([exe,'chart-refit',native,native,str(parts['depth'][0]),str(h['step']),'-'],
                                env=dict(os.environ,OMP_NUM_THREADS=str(threads),VESUVIUS_CLOSEUP_CUDA_FIT='0'),
                                stdout=log,stderr=log)
    if result.returncode and b'joint fit outside stretch band' in (native/'fit.log').read_bytes():
        return 'native_distortion'
    result.check_returncode()
    restore_frames(source,native,out,table)
    save(out/'hypothesis.json',dict(info,deformation=field,source_checks=checks))
    return 'fitted'


def material_maps(folder,mesh=None):
    """Recover the exact pre/post UV triangles from the hashed joint plan.

    The rigid placement maps *displaced* source UVs into the section.
    Read original indexed material, never provisional refit geometry.
    """
    from global_closeup import storage
    from global_closeup_score import part_ids
    from global_closeup_selective import Mesh
    meta = read(folder/'inputs.json')
    if 'chart_joint' not in meta:
        return {}
    name = Path(meta['physical']['chart_joint_joint_plan'])
    require(sha(name)==meta['chart_joint']['plan'], 'Changed joint plan')
    plan = read(name)
    groups = [e for e in plan.get('rejoined',[]) if 'deformation' in e]
    if not groups:
        return {}
    selected = Path(meta['physical']['chart_joint_joint_selection'])
    require(sha(selected)==plan['selected'], 'Changed deformation poses')
    poses = {int(e['chart']):e for e in np.fromfile(selected,POSES)}
    owners = part_ids(folder)
    if mesh is None:
        pool = storage.layout_reads(meta['physical']['pool'])
        require((pool/'stage6_repaired.vmesh').samefile(meta['physical']['mesh']),
                'Different source for local deformation')
        regions = np.fromfile(name.parent/'regions.i32','<i4')
        mesh = Mesh(pool,regions)
    result = {}
    for group in groups:
        for c in group['charts']:
            pose = poses[c]
            part = int(pose['part'])
            require(owners[c]==part and part not in result, 'Wrong deformed chart ownership')
            x,uv,q,f = warp(mesh,pose,group['deformation'])
            check = metric(x,uv,q,f)
            old = group['source_checks'][str(c)]
            require(check and all(np.isclose(check[k],old[k],rtol=1.e-7,atol=1.e-9) for k in check),
                    'Deformed source metric changed')
            result[part] = uv[f],q[f]
    return result


def map_pixels(triangles,points):
    """Barycentric forward map for strip credit. Outside points get no claim."""
    from global_closeup_selective import nearest_faces
    before,after = triangles
    selected = nearest_faces(before,points,1.e-7)
    keep = np.flatnonzero(selected>=0)
    a = before[selected[keep]]
    b = after[selected[keep]]
    uv = np.linalg.solve((a[:,1:]-a[:,:1]).transpose(0,2,1),
                         (points[keep]-a[:,0])[:,:,None])[:,:,0]
    weights = np.column_stack((1.-uv.sum(1),uv))
    inside = (weights>=-1.e-8).all(1)
    return keep[inside],np.einsum('ij,ijk->ik',weights[inside],b[inside])


def displaced_neighbours(base,trial,section,groups,lost):
    """Identify transfers near lost neighbour faces for removal and replay.

    Proximity only vetoes a trial. It never qualifies material for transfer.
    If the loss cannot be localized, the caller still requires a passing
    whole-window export and fails the trial.
    """
    from global_closeup_extract import header
    from global_closeup_joint_graph import cell_keys, donor_grid

    def xyz(folder,k):
        path = folder/'result/global_surface.vmesh'
        with (folder/'result/sections.csv').open(newline='') as fp:
            row, = [r for r in csv.DictReader(fp) if int(r['region'])==k]
        start,stop = int(row['v_begin']),int(row['v_end'])
        return np.memmap(path,'<f4','r',64,(header(path)[0],3))[start:stop]

    current = xyz(trial,section)
    labels,_,_,step = donor_grid(trial,section)
    exclude = set()
    for k in lost:
        _,before,a,h = donor_grid(base,k)
        _,after,b,p = donor_grid(trial,k)
        require(h==p,'Changed neighbouring grid pitch')
        missing = ~np.isin(cell_keys(a,before,h),cell_keys(b,after,h))
        if not missing.any():
            continue
        tree = cKDTree(xyz(base,k)[np.unique(before[missing])])
        for group in groups:
            if 'deformation' not in group:
                continue
            points = current[np.isin(labels,group['charts'])]
            if np.any(tree.query(points)[0]<=max(step,h)):
                exclude.add(group['charts'][0])
    return exclude


def retries(sources,mesh,regions,exe,root,threads,chosen,log):
    """Retry only failed rigid placements. Prefer the broad smooth fit."""
    cache = {}
    for radius,gain in ((64,.95),(48,1.),(80,.8),(36,.9),(56,.7)):
        batch = []
        for path in sources:
            proposal = read(path/'hypothesis.json')
            key = proposal['charts'][0]
            if key in chosen:
                continue
            if key not in cache:
                table = np.fromfile(path/'selected.bin',POSES)
                cache[key] = list(matches(mesh,table,proposal['charts']))
            out = root/str(radius)/path.name
            status = fit(path,mesh,regions,exe,out,threads,cache[key],radius,gain)
            log.append(dict(charts=proposal['charts'],radius=radius,gain=gain,status=status))
            if status=='fitted':
                batch.append(out)
        if batch:
            yield radius,batch


def nearby(x,faces,lo,hi):
    """Broad phase. Reject only triangles wholly beyond one side of a box."""
    code = np.zeros(len(x),np.uint8)
    for axis in range(3):
        code |= (x[:,axis]<lo[axis]).astype('u1')<<(axis*2)
        code |= (x[:,axis]>hi[axis]).astype('u1')<<(axis*2+1)
    return (code[faces[:,0]] & code[faces[:,1]] & code[faces[:,2]])==0


def audit_neighbours(folder,section,groups,solver,out,threads):
    """Check every new face against the other exported sections in 3-D.

    Cull whole sections, then triangles against padded per-fragment bounds.
    The native intersection index tests the remaining pairs. Preserve
    vertex identity and ignore unrelated pairs between two old surfaces.
    """
    from global_closeup_extract import header
    from global_closeup_joint_reserve import CONTACT, audit_surface
    result = folder/'result'
    mesh = result/'global_surface.vmesh'
    nv,nf = header(mesh)
    x = np.memmap(mesh,'<f4','r',64,(nv,3))
    uv = np.memmap(mesh,'<f8','r',64+12*nv,(nv,2))
    faces = np.memmap(mesh,'<i4','r',64+28*nv,(nf,3))
    chart = np.memmap(result/'global_surface_chart.i32','<i4','r')
    with (result/'sections.csv').open(newline='') as fp:
        rows = np.array([[int(r[k]) for k in ('region','v_begin','v_end','f_begin','f_end')]
                         for r in csv.DictReader(fp)],dtype='i8')
    rows = rows[rows[:,1]<rows[:,2]]
    require(len(chart)==nv and (rows[0,[1,3]]==0).all() and
            np.array_equal(rows[-1,[2,4]],[nv,nf]) and
            np.array_equal(rows[:-1,[2,4]],rows[1:,[1,3]]), 'Incomplete section ranges')
    (_,a,b,start,end), = rows[rows[:,0]==section]
    changed = np.zeros(end-start,bool)
    boxes = []
    for group in groups:
        if 'deformation' not in group:
            continue
        members = np.isin(chart[a:b],group['charts'])
        incident = members[faces[start:end]-a].any(1)
        require(incident.any(),'Missing deformed faces')
        changed |= incident
        vertices = x[faces[start:end][incident].ravel()]
        # The ownership predicate pads by one voxel. Round outwards.
        boxes.append((np.nextafter(vertices.min(0)-1.,-np.inf,dtype='f4'),
                      np.nextafter(vertices.max(0)+1.,np.inf,dtype='f4')))
    fresh = np.flatnonzero(changed)+start
    require(len(fresh),'No new faces to audit')
    lo = np.minimum.reduceat(x,rows[:,1],axis=0)
    hi = np.maximum.reduceat(x,rows[:,1],axis=0)
    others = []
    for lower,upper in boxes:
        hits = (rows[:,0]!=section)&(lo<=upper).all(1)&(hi>=lower).all(1)
        for _,a,b,start,end in rows[hits]:
            keep = nearby(x[a:b],faces[start:end]-a,lower,upper)
            if keep.any():
                others.append(np.flatnonzero(keep)+start)
    other = np.unique(np.concatenate(others)) if others else np.empty(0,'i8')
    selected = np.concatenate((fresh,other))
    ids,local = np.unique(faces[selected],return_inverse=True)
    n,m = len(ids),len(selected)
    path = out/'neighbours.vmesh'
    with path.open('xb') as f:
        f.write(struct.pack('<8s4I5Q',b'VESMESH1',1,0x01020304,3,64,n,m,64,64+12*n,64+28*n))
        x[ids].tofile(f)
        uv[ids].tofile(f)
        local.astype('<i4').tofile(f)
    pairs = out/'neighbours.bin'
    audit_surface(solver,path,pairs,[0,n,0,m],threads)
    entries = np.fromfile(pairs,CONTACT)
    crossed = entries[(entries['a']<len(fresh))^(entries['b']<len(fresh))]
    report = dict(new_faces=len(fresh),nearby_faces=len(other),pairs=len(crossed),
                  overlaps=int(crossed['overlap'].sum()),crossings=int(crossed['crossing'].sum()),
                  examples=selected[np.column_stack((crossed['a'],crossed['b']))[:16]].tolist())
    save(out/'neighbour_audit.json',report)
    require(not len(crossed),'Recovered surface intersects a neighbouring section')
    return report
