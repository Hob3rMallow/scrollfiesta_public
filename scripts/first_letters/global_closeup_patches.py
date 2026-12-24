'''Measure edge-connected components of candidate material without changing an atlas.'''
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from global_closeup import read, require, save, sha, storage


def groups(faces):
    '''Corner-only contacts stay separate, including across holes and folds.'''
    n = len(faces)
    if not n:
        return 0, np.empty(0, dtype=np.int32)
    ends = faces.astype(np.uint64)
    following = np.roll(ends, -1, axis=1)
    keys = ((np.minimum(ends, following) << 32) | np.maximum(ends, following)).ravel()
    order = np.argsort(keys, kind='stable')
    same = keys[order[1:]] == keys[order[:-1]]
    left = order[1:][same] // 3
    right = order[:-1][same] // 3
    graph = coo_matrix((np.ones(len(left), dtype='i4'), (left, right)), shape=(n,n))
    return connected_components(graph, directed=False)


def edge_hash(a,b):
    """Coarse unordered edge lookup. A hash match alone is never a contact."""
    def key(x):
        v=x.view('<u4')
        return ((v[:,0].astype('u8')<<32)|v[:,1]) ^ (v[:,2].astype('u8')*np.uint64(0x9E3779B97F4A7C15))
    x,y=key(a),key(b)
    h=np.minimum(x,y)*np.uint64(0xBF58476D1CE4E5B9) ^ np.maximum(x,y)
    h=(h^(h>>30))*np.uint64(0x94D049BB133111EB)
    return h^(h>>31)


def edge_contacts(faces, xyz, occupied, boundary, positions, block=1000000):
    """Exact complete edge coincidences across the two independent tessellations."""
    # Remove internal edges by original vertex ID before comparing world positions.
    v=faces.astype('u8')
    w=np.roll(v,-1,axis=1)
    ids=((np.minimum(v,w)<<32)|np.maximum(v,w)).ravel()
    order=np.argsort(ids)
    same=ids[order[1:]]==ids[order[:-1]]
    keep=np.ones(len(order),bool)
    keep[:-1]&=~same
    keep[1:]&=~same
    open_edge=order[keep]
    del ids,v,w,keep,order,same
    points=np.ascontiguousarray(xyz,dtype='<f4')
    a=points[open_edge//3,open_edge%3]
    b=points[open_edge//3,(open_edge+1)%3]
    keys=edge_hash(a,b)
    order=np.argsort(keys,kind='stable')
    keys=keys[order]
    table=np.zeros(1<<26,bool)
    mask=len(table)-1
    table[keys & mask]=True
    for first in range(0,len(boundary),block):
        edge=boundary[first:first+block,:2]
        require(edge.min()>=0 and edge.max()<len(positions),'Invalid retained vertex')
        left,right=positions[edge[:,0]],positions[edge[:,1]]
        query=edge_hash(left,right)
        hit=np.flatnonzero(table[query & mask] & ~occupied[first:first+len(edge)])
        start=np.searchsorted(keys,query[hit])
        stop=np.searchsorted(keys,query[hit],side='right')
        while len(hit):
            use=start<stop
            hit,start,stop=hit[use],start[use],stop[use]
            if not len(hit):
                break
            source=order[start]
            # Check both endpoint coordinates in full, allowing either order.
            def equal(x,y):
                return np.all(x==y,axis=1)
            forward=equal(a[source],left[hit]) & equal(b[source],right[hit])
            reverse=equal(a[source],right[hit]) & equal(b[source],left[hit])
            for i in np.flatnonzero(forward | reverse):
                yield int(open_edge[source[i]]),int(first+hit[i])
            start+=1


def check_edges(atlas, source, out, ids, faces, xyz, group, area):
    from global_closeup_metrics import MAP
    folder=atlas.parent
    for filename in ('halfedges.bin','matches.bin'):
        require(storage.identity((folder/filename).stat())==source['cut']['bindings'][filename],
                'Changed partition '+filename)
    surface=atlas/'result/global_surface.vmesh'
    nv=int(np.fromfile(surface,'<u8',1,offset=24)[0])
    positions=np.memmap(surface,'<f4','r',64,(nv,3))
    boundary=np.memmap(folder/'halfedges.bin',mode='r',dtype='<i4').reshape(-1,3)
    matches=np.memmap(folder/'matches.bin',mode='r',dtype='<i4').reshape(-1,6)[:,:2]
    applied=np.fromfile(atlas/'joints.bin','<i4').reshape(-1,12)
    mapping=np.fromfile(atlas/'map.bin',MAP)
    used=np.zeros(len(boundary),bool)
    require(np.all((applied[:,2]>=0)&(applied[:,2]<len(matches))), 'Unknown installed probe')
    installed=matches[applied[:,2]]
    require(np.all((installed>=0)&(installed<len(used))), 'Invalid assigned boundary')
    used[installed]=True
    require(used.sum()==len(applied)*2,'Invalid installed edges')
    # Check the atlas's actual indexing before interpreting a zero result.
    # Every joint must reference exactly the endpoints of its two edges.
    ends=boundary[installed,:2].reshape(-1,4)
    same=ends[:,:,None]==applied[:,None,3:9]
    require(same.any(axis=2).all() and same.any(axis=1).all(), 'Changed installed edge vertices')
    if len(ends):
        nf=int(np.fromfile(surface,'<u8',1,offset=32)[0])
        seams=np.memmap(surface,'<i4','r',64+28*nv+12*(nf-2*len(ends)),(len(ends),6))
        require(np.array_equal(seams,applied[:,3:9]), 'Seams do not index this surface')
        # Temporarily expose only a sampled set of known matches in memory.
        # The test must rediscover all of them before examining the patch set.
        sample=np.arange(0,len(ends),max(1,len(ends)//64))
        synthetic=np.arange(len(sample)*3).reshape(-1,3)
        hits=edge_contacts(synthetic,positions[seams[sample,:3]],np.zeros(len(sample)*2,bool),
                           boundary[installed[sample].ravel()],positions)
        seen={i//3 for i,j in hits if i//3==j//2}
        require(len(seen)==len(sample),'Could not recover known boundary edges')
    links={}
    with (out/'shared_edges.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['patch','source_face','source_side','atlas_edge','island','component'])
        for local,k in edge_contacts(faces,xyz,used,boundary,positions):
            island=int(boundary[k,2])
            root=int(mapping['root'][island])
            patch=int(group[local//3])
            links.setdefault(patch,set()).add(root)
            writer.writerow([patch,ids[local//3],local%3,k,island,root])
    return dict(available_edges=int((~used).sum()),tested_joint_controls=len(sample) if len(ends) else 0,
                touching_patches=len(links),
                touching_area=float(sum(area[j] for j in links)),
                touching_two_components=sum(len(v)>1 for v in links.values()))


def report(atlas, out, check=False):
    partition = atlas.parent
    source = read(partition/'source.json')
    info = read(Path(source['parent'])/'inputs.json')
    survey = atlas/'unmapped'
    receipt = read(survey/'run.json')
    result = receipt['survey']
    raw = survey/'faces/candidates.i32'
    require(receipt['rc'] == 0 and receipt['inputs'] == sha(partition/'source.json') and
            sha(raw) == result['candidates_sha256'] and
            sha(Path(source['parent'])/'inputs.json') == source['input_hash'], 'Source or candidates changed')
    for relative, signature in receipt['export_bindings'].items():
        require(storage.identity((partition/relative).stat()) == signature, 'Changed export '+relative)
    layout = storage.layout_reads(info['physical']['layout'], seed=True)
    mesh = layout/'stage6_repaired.vmesh'
    chart = layout/'stage6_repaired_chart.i32'
    for key, p in [('mesh', mesh), ('chart', chart)]:
        require(p.samefile(info['physical'][key]) and storage.identity(p.stat()) == info['bindings'][key],
                'Changed repaired '+key)
    n, nf = map(int, np.fromfile(mesh, '<u8', 2, offset=24))
    ids = np.fromfile(raw, '<i4')
    require(len(ids) == result['faces'] and (not len(ids) or
            (0 <= ids[0] <= ids[-1] < nf and (ids[1:] > ids[:-1]).all())), 'Invalid source face IDs')
    f = np.memmap(mesh, '<i4', 'r', 64+28*n, (nf,3))[ids]
    require(((f >= 0) & (f < n)).all(), 'Invalid vertices')
    labels = np.memmap(chart, '<i4', 'r', shape=(n,))[f]
    require((labels[:,[0]] == labels).all(), 'Face crosses a source chart')
    uv = np.memmap(mesh, '<f8', 'r', 64+12*n, (n,2))[f]
    xyz = np.memmap(mesh, '<f4', 'r', 64, (n,3))[f].astype('f8')
    # Recheck both singular values on the indexed faces in the original UV.
    delta = uv[:,1:]-uv[:,[0]]
    det = np.linalg.det(delta)
    require((abs(det) > 1e-12).all(), 'Singular flat triangle')
    transform = np.linalg.inv(delta) @ (xyz[:,1:]-xyz[:,[0]])
    scale = np.linalg.svd(transform, compute_uv=False)
    require(((scale >= 1/1.1) & (scale <= 1/.9)).all(), 'Scale outside limits')
    count, group = groups(f)
    weights = .5 * abs(det)
    area = np.bincount(group, weights=weights, minlength=count)
    size = np.bincount(group, minlength=count)
    starts = np.full(count, len(f), dtype=np.int64)
    np.minimum.at(starts, group, np.arange(len(f)))
    indices = np.argsort(-area, kind='stable')
    physical = .5*np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]), axis=1)
    world = np.bincount(group, weights=physical, minlength=count)
    require((labels[:,0] == labels[starts[group],0]).all(), 'Connected charts disagree')
    lo = np.full((count,3), np.inf)
    hi = np.full((count,3), -np.inf)
    np.minimum.at(lo, group, xyz.min(axis=1))
    np.maximum.at(hi, group, xyz.max(axis=1))
    summary = dict(score=sha(atlas/'score.json'), survey=sha(survey/'run.json'), faces=len(f),
                   charts=len(np.unique(labels[:,0])), components=count, single_faces=int((size==1).sum()),
                   flat_area=float(area.sum()), world_area=float(world.sum()), maximum=float(area.max(initial=0)),
                   flipped_faces=int((det<0).sum()), credited=0,
                   at_least={str(x):int((area >= x).sum()) for x in (256,1000,5000,250000)})
    out.mkdir(parents=True, exist_ok=False)
    with (out/'largest.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chart','example_face','faces','flat_area','world_area','z0','y0','x0','z1','y1','x1'])
        for k in indices[:200]:
            j = starts[k]
            writer.writerow([labels[j,0],ids[j],size[k],area[k],world[k],*lo[k],*hi[k]])
    if check:
        summary['edges']=check_edges(atlas,source,out,ids,f,xyz,group,area)
    save(out/'patches.json',summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--edge-check', action='store_true', help='Compare full candidate edges to unused atlas edges in 3-D')
    args = parser.parse_args()
    report(args.atlas.resolve(strict=True),args.out,args.edge_check)
