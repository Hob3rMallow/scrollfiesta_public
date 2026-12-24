"""Verify where the physical triangles obstructing an installed seam ended up."""
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require
from global_closeup_compare_extensions import records
from global_closeup_metrics import ISLAND, MAP
from global_closeup_score import rows


def intersections(triangles, seam):
    """Intersect triangle interiors. A shared edge has zero area."""
    candidates = np.flatnonzero(((triangles.max(axis=1)>seam.min(axis=0)) &
                                 (triangles.min(axis=1)<seam.max(axis=0))).all(axis=1))
    if not len(candidates):
        return candidates
    def separated(x, y):
        delta = np.roll(x,-1,axis=1)-x
        offset = y[:,None,:,:]-x[:,:,None,:]
        determinant = (delta[:,:,None,0]*offset[:,:,:,1]-delta[:,:,None,1]*offset[:,:,:,0])
        sign = np.sign(delta[:,0,0]*delta[:,1,1]-delta[:,0,1]*delta[:,1,0])
        require(np.all(sign!=0),'Empty source triangle')
        tolerance = 1.e-7*np.abs(delta).max(axis=2)
        return ((determinant*sign[:,None,None]).max(axis=2)<=tolerance).any(axis=1)
    block = triangles[candidates]
    return candidates[~(separated(block,seam[None]) | separated(seam[None],block))]


def verify_portion(data, row, active):
    """Recheck the size cap against both actual counts on the installed cut."""
    witnesses,strong,span,_,rms,n=struct.unpack_from('<ii3dQ',data,40)
    count=int(row['links'])
    support=float(row['span'])
    physical=float(row['moved'])
    pixels=int(row['new_donor_pixels'])
    require(-witnesses>=strong>=2 and span>=6 and 0<=rms<=.95 and
            n>=count==len(active)>=2 and support>=6 and physical>0 and pixels>0,
            'Invalid short contour support')
    used={struct.unpack_from('<i',data,80+40*k)[0] for k in range(n)}
    require(len(used)==n and set(active)<=used,'Mismatched short contour contacts')
    limit=50000 if min(count,strong)>=3 and min(span,support)>=7 else 5000
    require(max(physical,pixels)<=limit,'Measured portion exceeds seam support')
    return dict(proposal=int(row['proposal']),donor=int(row['donor']),pixels=pixels,
                moved=physical,contacts=count,extent=support,limit=limit)


def verify_campaign_trims(prior, trial):
    folder = trial.parent
    base = Path(read(folder/'source.json')['parent'])
    first = read(folder/'partition.json')['inherited_cuts']
    job=folder.parent/'campaign.json'
    portions=job.is_file() and bool(read(job).get('portion_support'))
    return verify_trims(base, prior, trial, list(rows(folder/'clips.csv'))[first:],portions)


def checked_blocks(dest,prior,portions):
    """Require ordinary, conditional and optional guided poses in block order."""
    job=dest.parent/'campaign.json'
    meta=read(job) if job.is_file() else {}
    limit=meta.get('direct_limit',0)
    boundary=None
    if limit:
        from global_closeup_direct_rims import check_direct
        from hashlib import sha256
        check_direct(dest,meta['binary'],prior,limit,meta.get('group_minimum',0))
        work=dest/'direct'
        proof=read(work/'append.json')
        tail=(work/'pivots.bin').read_bytes() if proof['poses'] else b''
        if proof.get('group_poses'):tail+=(work/'groups/pivots.bin').read_bytes()
        combined=(dest/'pivots.bin').read_bytes()
        boundary=len(combined)-len(tail)
        require(boundary>=0 and combined[boundary:]==tail and
                sha256(combined[:boundary]).hexdigest()==proof['original']['pivots.bin'],
                'Changed ordinary or guided pivot block')
        del combined,tail
    started=False
    seen=offset=0
    for a,b,n,data in records(dest/'pivots.bin'):
        deferred=struct.unpack_from('<i',data,40)[0]<0
        require(not deferred or portions,'Unexpected deferred contour')
        if boundary is not None and offset>=boundary:
            require(not deferred and (seen or offset==boundary),'Expected a complete guided pose')
            seen+=1
        else:
            require(deferred or not started,'Ordinary pivot after contour-only block')
            started|=deferred
        offset+=len(data)
        yield a,b,n,data,deferred
    if limit:require(seen==proof['poses']+proof.get('group_poses',0),'Incomplete guided pose block')


def verify_trims(base, prior, trial, clips, portions=False):
    """Replay the UV obstruction using the frozen, uncut section coordinates."""
    src, dest = prior.parent, trial.parent
    mesh = base/'result/global_surface.vmesh'
    nv,nf = map(int,np.fromfile(mesh,'<u8',2,offset=24))
    uv = np.memmap(mesh,'<f8',mode='r',offset=64+12*nv,shape=(nv,2))
    faces = np.memmap(mesh,'<i4',mode='r',offset=64+28*nv,shape=(nf,3))
    split = np.fromfile(src/'split_corners.u32','<u4')
    if len(split):
        from global_closeup_scan_comparison import primary_vertices
        second = primary_vertices(prior)
    else:
        second = np.empty(0,'<i4')
    labels, after = [np.memmap(path/'face_component.i32','<i4',mode='r') for path in (src,dest)]
    require(len(labels)==len(after)==nf,'Unexpected face partition')
    parts = np.fromfile(src/'components.bin',ISLAND)
    mapping = np.fromfile(trial/'map.bin',MAP)
    ancestor = np.fromfile(dest/'ancestor.i32','<i4')
    sections = [(int(r['f_begin']),int(r['f_end']),float(r['offset_u']),int(r['v_begin']),int(r['v_end']))
                for r in rows(base/'result/sections.csv')]
    signs = np.fromfile(src/'orientation.i8','i1') if (src/'orientation.i8').exists() else np.ones(len(sections))
    require(len(signs)==len(sections) and np.all(np.abs(signs)==1),'Missing section orientation')
    def local(side, vertices):
        sec = parts['section'][side]
        _,_,x0,begin,end = sections[sec]
        require(vertices.min()>=begin and vertices.max()<end,'Vertex outside original section')
        result = uv[vertices].copy()
        if signs[sec]<0:
            # In the native mesh the flipped section reflects about its
            # full original width before any cut or rigid placement.
            result[...,0] = max(x0,uv[begin:end,0].max())-result[...,0]
        else:
            result[...,0] -= x0
        return result
    start = sum(1 for name in ('diagnostic.bin','proposals.bin') for _ in records(src/name))
    which = {int(row['proposal'])-start: row for row in clips if int(row['proposal'])>=start}
    chosen = np.fromfile(dest/'connections.bin',dtype=[('id','<i4'),('flip','<i4'),('quality','<f8')])
    links = {}
    offset = (prior/'joints.bin').stat().st_size//48
    for row in clips:
        count = int(row['links'])
        use = chosen[offset:offset+count]
        require(len(use)==count and len(set(use['id']))==count, 'Incomplete installed connection ledger')
        links[int(row['proposal'])] = dict(zip(map(int,use['id']),map(int,use['flip'])))
        offset += count
    require(offset==len(chosen),'Unaccounted connections')
    affected, blocked, report = set(),set(),[]
    fits=0
    installed=[]
    for index,(a,b,n,data,deferred) in enumerate(checked_blocks(dest,prior,portions)):
        fits+=deferred
        if index not in which:
            continue
        row = which.pop(index)
        active = links[index+start]
        if deferred:
            installed.append(verify_portion(data,row,active))
        require({a,b}=={int(row['donor']),int(row['anchor'])}, 'Mismatched seam proposal')
        cs,sn,tx,ty = struct.unpack_from('<4d',data,8)
        rot = np.array([[cs,sn],[-sn,cs]])
        delta = np.array([tx,ty])
        for k in range(n):
            mid,*raw,mask = struct.unpack_from('<8i',data,80+40*k)
            if mid not in active or not mask:
                continue
            require(mask in (1,2) and active[mid]==int(raw[2]==raw[5]),
                    'Different seam diagonal or unknown cut side')
            side = a if mask==1 else b
            target = int(row['new_donor'] if side==int(row['donor']) else row['new_anchor'])
            require(ancestor[target]==side,'Wrong receiving portion')
            ids = np.array(raw)
            original = ids-np.searchsorted(second,ids,side='right')
            require(original.min()>=0 and original.max()<nv,'Bad seam vertex')
            xy = np.empty((6,2))
            left = np.array([True,True,False,True,False,False])
            xy[left] = local(a,original[left])
            xy[~left] = local(b,original[~left])
            if mask==1:
                xy[~left] = xy[~left]@rot + delta
            else:
                xy[left] = (xy[left]-delta)@rot.T
            first,stop = sections[parts['section'][side]][:2]
            ids = first + np.flatnonzero(labels[first:stop]==side)
            triangles = local(side,faces[ids])
            hits = np.union1d(*(intersections(triangles,t) for t in xy.reshape(2,3,2)))
            actual = ids[hits]
            owners = after[actual]
            require(len(actual)>0 and np.all(ancestor[owners]==side) and
                    np.all(mapping['frame'][owners]!=mapping['frame'][target]),
                    'Obstruction missing or still on the receiving page')
            blocked.update(map(int,actual))
            affected.add(target)
            report.append(dict(match=mid,source=side,placed=target,faces=list(map(int,actual))))
    require(not which,'Unknown pivot')
    result=dict(moved_parts=len(affected),joints=len(report),retained_faces=len(blocked),details=report)
    if portions:
        result['portions']=dict(proposed=fits,installed=len(installed),details=installed)
    return result
