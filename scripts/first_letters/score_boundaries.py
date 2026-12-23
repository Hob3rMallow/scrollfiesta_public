"""Compare all six boundary pairs without treating synthetic fill or duplicate faces as observed area."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import label
import tifffile

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT/'examples/first_mesh/boundaries.json').read_text())


def read(path):
    return json.loads(path.read_bytes())


def mesh(path):
    data = path.read_bytes()
    header = struct.unpack_from('<8sIIIIQQQQQ',data)
    magic, version, endian, flags, size, nv, nt, xyz, uv, faces = header
    if (magic,version,endian,flags,size) != (b'VESMESH1',1,0x01020304,3,64):
        raise ValueError(f'Expected VESMESH1 with double UVs in {path}')
    vertices = np.frombuffer(data,'<f4',nv*3,xyz).reshape(-1,3).astype(float)
    flat = np.frombuffer(data,'<f8',nv*2,uv).reshape(-1,2)
    triangles = np.frombuffer(data,'<u4',nt*3,faces).reshape(-1,3)
    return vertices, flat, triangles


def area(verts, faces):
    p,q,r = verts[faces].transpose(1,0,2)
    return np.linalg.norm(np.cross(q-p,r-p),axis=1)/2


def surface(review, um):
    # Conservative identity: same three keyed source vertices in the same input cubes.
    # Spatial coincidence of differently triangulated surfaces still needs a separate audit.
    v,uv,f = mesh(review/'stage6_repaired.vmesh')
    src,cube = (np.fromfile(review/f'stage6_repaired_{k}.i32','<i4').astype(np.int64)
                for k in ('source_vertex','cube'))
    if len(v) != len(src) or len(v) != len(cube):
        raise ValueError('Source vertex map length mismatch')
    keyed = ((src>=0)&(cube>=0))[f].all(axis=1)
    identities = np.sort(((cube<<32)+src)[f[keyed]],axis=1)
    unique = np.unique(identities,axis=0,return_index=True)[1]
    base = area(v,f)
    chosen = f[keyed][unique]
    a = base[keyed][unique]
    p,q,r = v[chosen].transpose(1,0,2)
    length = np.linalg.norm(q-p,axis=1)
    valid = (length>1e-10)&(a>1e-10)
    # Coordinates of each 3D triangle in its own tangent plane.
    first = length[valid]
    dot = ((q-p)*(r-p)).sum(axis=1)[valid]/first
    local = np.zeros((len(first),2,2))
    local[:,0,0],local[:,0,1],local[:,1,1] = first,dot,2*a[valid]/first
    flat = uv[chosen[valid]]
    jac = (flat[:,1:]-flat[:,:1]).transpose(0,2,1) @ np.linalg.inv(local)
    s = np.linalg.svd(jac,compute_uv=False)
    passes = ((s>=.90)&(s<=1.10)).all(axis=1)
    fill = 0.
    if (review/'stage6_fill.vmesh').exists():
        more,_,added = mesh(review/'stage6_fill.vmesh')
        fill = area(more,added).sum()
    scale = (um/1000)**2
    return dict(keyed_mm2=round(a.sum()*scale,6),unkeyed_mm2=round(base[~keyed].sum()*scale,6),
                duplicate_faces=int(keyed.sum()-len(unique)),separate_fill_mm2=round(fill*scale,6),
                stretch_pct=round(100*a[valid][passes].sum()/a.sum(),3) if a.sum() else None)


def score(folder, r):
    segments = folder/'segments'
    pieces = read(segments/'tifxyz_index.json')['pieces']
    if {p['dir'] for p in pieces} != set(r['audits']):
        raise ValueError('Mismatched export index')
    for rel,expected in r['output_sha256'].items():
        if hashlib.sha256((segments/rel).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Changed segment {rel}')
    components = []
    crossings = 0
    for name, audit in r['audits'].items():
        m = tifffile.imread(segments/name/'mask.tif')>0
        if m.sum()!=audit['valid_before'] or audit['bad_edges']:
            raise ValueError(f'Grid audit failed at {name}')
        valid = m[:-1,:-1]&m[1:,:-1]&m[:-1,1:]&m[1:,1:]
        groups,count = label(valid)
        components.extend(np.bincount(groups.ravel(),minlength=count+1)[1:].tolist())
        x = tifffile.imread(segments/name/'x.tif')
        for dim in [0,1]:
            side = (x.swapaxes(0,dim)<r['box_l0_zyx'][4]+128)
            ok = m.swapaxes(0,dim)
            crossings += int(((side[1:]!=side[:-1])&ok[1:]&ok[:-1]).sum())
    stats = read(folder/'assembly/bottom_up.json')
    steps = r['steps']
    peak = max((row.get('peak_rss_sample_bytes') or 0 for row in steps.values()))
    return dict(segments=len(pieces),empty_rejected=len(r.get('rejected',[])),points=r['valid_points'],
                quads=sum(components),components=len(components),largest_quads=max(components,default=0),
                crossings=crossings,contested=sum(p['cells_contested'] for p in pieces),
                stacked_pairs=stats['stacked_layer_pairs'],**surface(folder/'review',r['voxel_um']),
                seconds=round(r['seconds'],2),peak_mib=round(peak/2**20,1) if peak else None,
                rss_method=steps['mesh'].get('rss_method','unavailable'),
                disk_mib=round(sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())/2**20,2),
                **{k+'_s':round(steps.get(k,{}).get('seconds',0),3)
                   for k in ('stitch','mesh','inventory','assemble','review','export')},
                audit_s=round(sum(step['seconds'] for k,step in steps.items() if k.startswith('audit_')),3))


def report(root, out):
    rows = []
    for case in CASES:
        key = case['id']
        arms = []
        for arm in ('off','on'):
            folder = root/key/arm
            r = read(folder/'receipt.json')
            # The demo marker has a provenance note. The region driver normalizes the
            # metadata for a single shared face. Compare TIFF bytes and marker semantics.
            marker = 'sheet_colours.json'
            tiles = {name:sha for name,sha in case['sha256'].items() if name!=marker}
            inputs = {name:sha for name,sha in r['inputs'].items() if name!=marker}
            staged = folder/'input/cubes_PRED'
            for name,sha in r['inputs'].items():
                if hashlib.sha256((staged/name).read_bytes()).hexdigest()!=sha:
                    raise ValueError(f'Changed input {name}')
            if (r['status']!='complete' or inputs!=tiles or r['box_l0_zyx']!=case['box']
                  or read(staged/marker)['tiles'] != dict(count=2,core_cubes=1,halo_cubes=1,class_colours=31)
                  or r['mode']!='tiles' or r['stitch']!=(arm=='on') or r['scroll']!=case['scroll']
                  or r['voxel_um']!=case['voxel_um'] or r['threads']!=4):
                raise ValueError(f'Incomplete or mismatched case {key} {arm}')
            arms.append([r[k] for k in ('inputs','engines','axis_sha256','pitch_vox')])
            rows.append(dict(case=key,stitch=arm,**score(folder,r)))
        if arms[0]!=arms[1]:
            raise ValueError(f'Mismatched engines or calibration for {key}')
    with out.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('csv',type=Path)
    args=ap.parse_args()
    report(args.root,args.csv)
