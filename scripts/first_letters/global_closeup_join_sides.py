"""Check both sides of each preserved join separately at the exported pixel phase."""
import csv
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

from global_closeup import read,require,save,sha
from global_closeup_metrics import MAP


def recount_sides(prior,trial,library):
    before=np.fromfile(prior/'map.bin',MAP)
    after=np.fromfile(trial/'map.bin',MAP)
    require(len(before)==len(after) and np.array_equal(after['root'][before['root']],after['root']),
            'Changed incoming groups')
    old=np.flatnonzero(before['root']==np.arange(len(before)))
    count=np.bincount(after['root'][old],minlength=len(before))
    groups=old[count[after['root'][old]]>1]
    require(len(groups)>0 and count.max()==2,'Expected only disjoint unions')
    ids=np.full(len(before),-1,dtype=np.int32)
    ids[groups]=np.arange(len(groups))
    lookup=ids[before['root']]
    src=trial/'result'
    path=src/'global_surface.vmesh'
    with path.open('rb') as stream:
        magic,ver,endian,flags,header,nv,nf,xyz,uv,faces=struct.unpack('<8s4I5Q',stream.read(64))
    require((magic,ver,endian,flags,header,xyz)==(b'VESMESH1',1,0x01020304,3,64,64) and
            uv==64+12*nv and faces==uv+16*nv and path.stat().st_size==faces+12*nf,'Bad export layout')
    xy=np.memmap(path,'<f8','r',uv,(nv,2))
    triangles=np.memmap(path,'<i4','r',faces,(nf,3))
    # The original triangle prefix is verified against the source by
    # verify_trial. Neither existing nor additional bridges earn area.
    labels=np.memmap(trial.parent/'face_component.i32','<i4','r')
    require(len(labels)==read(trial/'score.json')['mesh']['original_faces']<=nf,'Wrong original face prefix')
    pieces=[[] for _ in groups]
    for start in range(0,len(labels),2_000_000):
        tags=labels[start:start+2_000_000]
        require(tags.min()>=0 and tags.max()<len(lookup),'Unknown original island')
        which=lookup[tags]
        hit=np.flatnonzero(which>=0)
        if not len(hit):continue
        hit=hit[which[hit].argsort(kind='stable')]
        for section in np.split(hit,np.flatnonzero(np.diff(which[hit]))+1):
            pieces[which[section[0]]].append((section+start).astype('<i4'))
    with (src/'frames.csv').open(newline='') as f:
        pages={int(r['frame']):[int(r[k]) for k in ('x0','width','height')] for r in csv.DictReader(f)}
    with (prior/'result/components.csv').open(newline='') as f:
        expected={int(r['component']):int(r['rerasterized_pixels']) for r in csv.DictReader(f)
                  if ids[int(r['component'])]>=0}
    scan=ct.CDLL(str(library.resolve(strict=True))).gc_pixel_contacts
    scan.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]
    scan.restype=ct.c_int
    result=[]
    for root,blocks in zip(groups,pieces,strict=True):
        require(blocks,'Incoming group vanished')
        tr=triangles[np.concatenate(blocks)]
        vertices,index=np.unique(tr,return_inverse=True)
        require(vertices.min()>=0 and vertices.max()<nv and len(tr)<2**31,'Invalid exported vertex')
        corners=np.ascontiguousarray(index.reshape(-1,3),dtype=np.int32)
        points=np.ascontiguousarray(xy[vertices])
        zeros=np.zeros(len(points),np.int32)
        page=np.array(pages[after['frame'][root]],np.int32)
        require(len(page)==3 and min(page[1:])>0 and int(page[1])*int(page[2])<1_500_000_000,
                'Unbounded frame')
        parent=np.zeros(1,np.int32)
        pixels=np.zeros(1,np.int64)
        contacts=np.zeros(1,np.int64)
        rc=scan(len(tr),*[a.ctypes.data for a in (corners,points,zeros,zeros)],1,
                *[a.ctypes.data for a in (page,parent,pixels,contacts)],1)
        require(not rc and not contacts[0] and pixels[0]>=expected[root],
                f'Lost original area on component {root}, {expected[root]} to {pixels[0]} (rc={rc})')
        result.append(dict(component=int(root),joined=int(after['root'][root]),faces=len(tr),
                           prior=expected[root],exported=int(pixels[0])))
    return dict(groups=len(result),raster=sha(library),prefix=len(labels),components=result)


def verify_final_replay(prior,trial,exe,summary):
    """Replay the complete seam graph and independently measure every joined side."""
    from global_closeup_arrivals import assemble_all
    from global_closeup_components import review_paths
    from global_closeup_reschedule import SEAM
    _,library=review_paths(trial,exe)
    replay,_,_,_,graph=assemble_all(trial,SEAM)
    installed=np.fromfile(trial/'map.bin',MAP)
    require(np.all(replay['depth']<=installed['depth']) and installed['depth'].max()<=6 and
            graph['joints']==summary['kept_joints']+summary['new_joints'],
            'Final graph could not be assembled in six rounds')
    sides=recount_sides(prior,trial,library)
    require(sides['groups']==2*summary['joined'],'Missing original side')
    receipt=trial.parents[1]/'final_replay.json'
    proof=dict(schedule=graph,sides=sides,source=summary['prior'],map=summary['map'],
               seams=summary['seams'],score=sha(trial/'score.json'),binary=sha(exe))
    if not receipt.exists():save(receipt,proof)
    require(read(receipt)==proof,'Final graph or original pixel measurements changed')
    return sha(receipt)
