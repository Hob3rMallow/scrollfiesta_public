"""Regression for Global chart joints. Run with the path of the Global executable."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import global_closeup_chart_joints as joints
import global_closeup_chart_partition as partition
import global_closeup_joint_reserve as reserve
from global_closeup_joint_graph import Graph, cell_keys, compress, observed_cut
from global_closeup import ROOT, read, save, sha, storage
from global_closeup_extract import header
from global_closeup_mode import parse_args
from global_closeup_score import by_owner, joint_accounting, joint_impact
from global_closeup_test import fixture


def refused(callback, message):
    try:
        callback()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError('Expected rejection of '+message)


def index(folder):
    """Index the normal Global synthetic fixture with one deliberately stretched chart."""
    path = folder/'stage6_repaired.vmesh'
    nv,nf = header(path)
    x = np.memmap(path,'<f4','r',64,(nv,3))
    uv = np.memmap(path,'<f8','r+',64+12*nv,(nv,2))
    f = np.memmap(path,'<i4','r',64+28*nv,(nf,3))
    labels = np.fromfile(folder/'stage6_repaired_chart.i32','<i4')
    uv[labels==6,0] *= 1.25
    uv.flush()
    triangles = labels[f[:,0]]
    assert (triangles[:,None]==labels[f]).all()
    with path.with_suffix('.vmesh.chartidx').open('wb') as out:
        out.write(struct.pack('<8s2I6Q',b'VMCHIDX1',1,3,nv,nf,path.stat().st_size,4*nv,0,len(np.unique(labels))))
        for k in np.unique(labels):
            i,j = np.flatnonzero(labels==k)[[0,-1]]
            a,b = np.flatnonzero(triangles==k)[[0,-1]]
            p,q = x[i:j+1],uv[i:j+1]
            out.write(struct.pack('<ii4Q10d',k,0,i,j+1,a,b+1,*p.min(0),*p.max(0),*q.min(0),*q.max(0)))


def partial_admission(folder):
    """Only 100 of 1,342 faces were accepted at the PHerc0175A pass-41 crossing."""
    trial=folder/'proposal'
    first=trial/'grow1'
    first.mkdir(parents=True)
    save(trial/'source.json',{'seed':'synthetic'})
    save(first/'proposal_grow1_surface_report.json',
         dict(adopt=dict(charts=1),uv_translation=[0,0],schema='ink-closeup-completion-v1',
              frame='source UV retained; integer translation only'))
    (first/'proposal_grow1_adopt_pool0_round0.csv').write_text(
        'source_chart,reason,reflect,split_kept_faces,split_dropped_faces,corr\n1,5,0,100,1242,44\n')
    regions=np.arange(2)
    with patch.object(joints,'seed_poses',return_value=(0,[(0,1,0,50,0)])):
        _,poses,counts=joints.local_poses(trial,regions,(None,regions,None,None),count=1)
    assert set(poses)=={0} and counts['events']==counts['split']==1
    for size in (1,16,17,150):
        ids=np.random.default_rng(size).permutation(np.repeat(np.arange(size),5))
        groups=list(by_owner(ids))
        assert [g for g,_ in groups]==list(range(size))
        for g,idx in groups:
            assert np.array_equal(np.arange(len(ids))[idx],np.flatnonzero(ids==g))


def accounting_test(folder):
    """One donor loses its root, a singleton disappears, a third part splits."""
    case = folder/'accounting'
    (case/'active').mkdir(parents=True)
    (case/'parent_placements.csv').write_text('region,section\n2,2\n3,2\n4,2\n5,5\n6,6\n')
    np.array([2,3,4,5,6,6],'<i4').tofile(case/'parent_parts.i32')
    np.array([7,-1,-1,8,9,-1],'<i4').tofile(case/'joint_parts.i32')
    np.array([7,3,4,8,9,6],'<i4').tofile(case/'active/parts.i32')
    physical={'chart_joint_'+f.name:f for f in case.iterdir() if f.is_file()}
    meta=dict(physical=physical,bindings={k:storage.identity(p.stat()) for k,p in physical.items()},
              chart_joint=dict(section=7,sections=3,distinct_parts=6,transferred=3,
                               assignments=sha(case/'active/parts.i32')))
    groups={3:[3,4],7:[7,8,9]}
    counts=joint_accounting(case,meta,groups,2)
    assert counts['retired_edges']==1 and counts['remaining_parent_edges']==1
    refused(lambda:joint_accounting(case,meta,groups,1),'Missing growth edge')
    refused(lambda:joint_accounting(case,meta,{3:[3,6],7:[7,8,9]},2),'section membership')
    parent=case/'parent'
    (parent/'active').mkdir(parents=True)
    for name in ('placements.csv','parts.i32'):
        path=parent/'active'/name
        shutil.copyfile(case/('parent_'+name),path)
        key='chart_joint_parent_'+name
        meta['physical'][key]=str(path)
        meta['bindings'][key]=storage.identity(path.stat())
    meta['physical']['chart_joint_joint_parts.i32']=str(case/'joint_parts.i32')
    meta['chart_joint'].update(old_sections=3)
    save(parent/'inputs.json',{})
    save(case/'inputs.json',meta)
    (case/'active/placements.csv').write_text('region,section\n3,3\n4,3\n6,6\n7,7\n8,7\n9,7\n')
    for base,total,table in [(parent,21,'2,1\n5,9\n6,11\n'),(case,33,'3,25\n6,5\n7,3\n')]:
        (base/'coverage.csv').write_text('section,connected_tray\n'+table)
        (base/'score').mkdir()
        save(base/'score/score.json',dict(inputs_sha256=sha(base/'inputs.json'),
                                         export=dict(pixels=1000,connected_tray=total)))
    impact=joint_impact(parent,case)
    assert (impact['change'],impact['donor_change'],impact['other_change'])==(12,9,0)
    assert [(d['remainder'],d['change']) for d in impact['donors']]==[(3,24),(6,-6),(None,-9)]


def reservation_test(folder, solver):
    # Two triangles form a square. A third meets it at a corner only.
    uv=np.array([[0,0],[4,0],[0,4],[4,4],[8,4],[4,8]])
    faces=np.array([[0,1,2],[1,2,3],[3,4,5]],'<i4')
    graph=compress(np.array([0,0,0,1,2,2]),faces,uv,4).compact()
    assert graph.measure()==(26,26,2)
    assert graph.measure(np.array([True,False,True]))==(10,10,1)
    assert graph.measure(np.zeros(3,bool))==(0,0,0)
    assert compress(np.zeros(6,int),faces,uv,4).measure()==(26,26,2)
    # Edge contraction must preserve both diagonal debits.
    parallel=Graph(np.array([[0]*3,[1]*3]),np.array([20,20]),np.array([[0,1,4],[1,0,4]]),4)
    assert parallel.measure()==parallel.compact().measure()==(32,32,1)
    refused(lambda:compress(np.zeros(6,int),np.repeat(faces[:1],3,0),uv,4),'Non-manifold')
    # A retained triangle disappears during ownership. The cut graph must
    # stop counting it while keeping the chart-dependent triangle available.
    labels=np.array([0,0,0,1,2,2])
    np.testing.assert_array_equal(cell_keys(uv,faces,4),cell_keys(uv,faces[:,::-1],4))
    refused(lambda:cell_keys(uv,faces[[0,0]],4),'Duplicate')
    refused(lambda:cell_keys(uv+1,faces,4),'Misaligned')
    observed,lost=observed_cut((labels,faces,uv,4),(labels,faces[:1],uv,4),
                               np.array([True,False,False]))
    assert lost==1 and observed.measure()==(16,16,1)
    # A returned bridge and its detached dependant stay with their owners.
    donor=Graph(np.array([[0]*3,[1]*3,[2]*3]),np.array([150000,1,150000]),
                np.array([[0,1,0],[1,2,0]]),4)
    receiver=Graph(np.array([[3]*3,[1]*3,[4]*3]),np.array([500000,1,10]),
                   np.array([[0,1,0],[1,2,0]]),4)
    moved=np.array([False,True,False,True,True])
    cut,estimate=reserve.return_bridge(donor,receiver,moved,np.array([1]),np.arange(5),3)
    assert cut.tolist()==[3] and estimate['returned']==[1,4] and estimate['estimated_recovery']==300000
    assert moved.tolist()==[False,True,False,True,True]
    refused(lambda:reserve.return_bridge(donor,receiver,moved,np.array([4]),np.arange(5),3),
            'No qualifying bridge')

    # A pair touching only in 3-D, a correctly placed join and a short
    # contact cannot veto a chart. A 292-pixel tear of a known seam can.
    poses=np.zeros(5,joints.POSES)
    poses['chart']=np.arange(5)
    poses['rotation']=1
    poses['center']=[0,292,292,0,292]
    links=np.zeros(4,joints.LINKS)
    links['b']=[1,2,3,4]
    links['samples']=30
    links['span']=[115,115,115,4]
    links['cosine']=1.
    pairs,gaps=reserve.conflicts(links,poses,np.array([1,1,2,1,1]),np.zeros(5,complex))
    assert pairs.tolist()==[[0,1]] and gaps.tolist()==[292.]
    impact=reserve.assess(dict(change=-10,total_coverage_change=-5,donors=[dict(change=4),dict(change=-14)]))
    assert impact['useful_change']==5 and impact['gross_loss']==4 and not impact['preserves_donors']
    proof = dict(change=-10,total_coverage_change=5,before=14,after=4,new_section=0,other_change=0,
                 donor_change=-10,donors=[dict(parent=1,before=0,after=4,change=4,transferred=1),
                                          dict(parent=2,before=14,after=0,change=-14,transferred=1)])
    assert reserve.qualify(proof)['failures']==['donor_fragmentation']
    refused(lambda:reserve.qualify(dict(proof,after=8)),'Inconsistent full export')
    refused(lambda:reserve.qualify(dict(proof,donors=[])),'donor rows')
    clean = dict(proof,donors=[dict(parent=2,before=14,after=4,change=-10,transferred=1)])
    assert reserve.qualify(clean)['preserves_donors']
    assert reserve.qualify(dict(clean,total_coverage_change=-1))['failures']==['lost_surface']
    if solver is None:
        return
    # Chart 2 is a bridge between two pieces smaller than 250k. Its loss
    # to the donor is far more expensive than returning it. Of the torn
    # pair keep 0, which carries most of the connected area.
    ids=np.arange(4,dtype='<i4')
    receiver=Graph(np.repeat(ids[:,None],3,1),np.array([300000,20000,2000,100000]),
                   np.array([[0,1,0],[0,2,0],[0,3,0]]),4)
    donor=Graph(np.array([[4]*3,[2]*3,[5]*3]),np.array([160000,2000,160000]),
                np.array([[0,1,0],[1,2,0]]),4)
    place=folder/'reserve'
    place.mkdir()
    selected=reserve.solve(solver,place,6,ids,np.ones(4,int),pairs,receiver,{1:donor})
    assert ids[selected].tolist()==[0,3]
    subprocess.run([solver,place/'graphs.bin',place/'next.i32',place/'subset.i32'],check=True)
    assert np.fromfile(place/'next.i32','<i4').tolist()==[0,3]
    np.testing.assert_array_equal(reserve.refit_subset(receiver,ids,np.array([1,1,2,3]),3,pairs),[0,2,3])
    refused(lambda:reserve.refit_subset(receiver,ids,np.array([1,1,2,3]),1,pairs),'inside the original seed')
    np.testing.assert_array_equal(reserve.refine(poses[:4],np.ones(4,int),np.arange(6),0,
                                                 receiver,{1:donor},selected)[0],[0,3])

    # A bridge carried by two charts cannot be recovered by toggling either
    # on its own. Releasing them together repairs the seed, unless doing so
    # splits a larger component in the donor or violates a source seam.
    bridge = Graph(np.array([[0]*3,[1,2,2]]),np.array([300000,180000]),np.array([[0,1,0]]),4)
    stable = Graph(np.array([[3]*3]),np.array([300000]),np.empty((0,3),int),4)
    for tag,old,bad,wanted in [('bridge',stable,[],[0,1,2]),('cut',donor,[],[0]),
                               ('seam',stable,[[1,2]],[0])]:
        trial = folder/tag
        trial.mkdir()
        reserve.solve(solver,trial,6,ids[:3],np.ones(3,int),np.array(bad,int).reshape(-1,2),
                      bridge,{1:old})
        ids[:1].tofile(trial/'seed.i32')
        args = [solver,trial/'graphs.bin',trial/'out.i32',trial/'seed.i32']
        subprocess.run(args,check=True)
        assert np.fromfile(trial/'out.i32','<i4').tolist()==[0]
        subprocess.run([*args,'paired'],check=True)
        assert np.fromfile(trial/'out.i32','<i4').tolist()==wanted

    # A transverse crossing has perpendicular normals. It evades the
    # near-parallel duplicate test. Check nonzero vertex and face offsets.
    xyz=np.array([[0,0,0],[1,0,0],[0,1,0],
                  [0,0,0],[4,0,0],[0,4,0],[1,1,-1],[1,1,1],[4,1,1],
                  [0,0,0],[4,0,0],[0,4,0]],'<f4')
    uv=np.zeros((12,2),'<f8')
    uv[6:9,0]=292
    mesh=place/'audit.vmesh'
    with mesh.open('wb') as f:
        f.write(struct.pack('<8s4I5Q',b'VESMESH1',1,0x01020304,3,64,12,4,64,64+12*12,64+28*12))
        xyz.tofile(f)
        uv.tofile(f)
        np.arange(12,dtype='<i4').tofile(f)
    result=reserve.audit_surface(solver,mesh,place/'contacts.bin',[3,9,1,3],1)
    assert result==dict(pairs=1,crossings=1,overlaps=0,max_gap=292.)
    more=reserve.audit_surface(solver,mesh,place/'all.bin',[3,12,1,4],4)
    assert more==dict(pairs=3,crossings=2,overlaps=1,max_gap=292.)


def seam_test(folder, run):
    """Hold geometry and probability fixed. Change only the CT evidence for the seam."""
    trial=folder/'gap'
    shutil.copytree(folder/'active',trial/'active')
    shutil.copyfile(folder/'selected.bin',trial/'selected.bin')
    path=trial/'active/sections.bin'
    info=np.memmap(path,partition.PATCH,'r+',partition.HEADER.size,(1,))
    n=int(info['data'][0])+int(info['fill'][0])
    points=np.memmap(path,partition.POINT,'r+',partition.HEADER.size+partition.PATCH.itemsize,(n,))
    mask=(np.abs(points['xyz'][:,2]-48)<1)&(points['chart']>=0)
    assert mask.sum()>=10
    points['chart'][mask]=-1
    info['data']-=int(mask.sum())
    info['fill']+=int(mask.sum())
    points.flush()
    info.flush()
    del points,info
    for kind in ('prob','solid','trough'):
        z=folder/kind/'0'
        (z/'0/0').mkdir(parents=True)
        save(z/'meta.json',dict(zarr_format=2,shape=[128]*3,chunks=[128]*3,dtype='|u1',
             compressor=None,fill_value=0,order='C',filters=None,dimension_separator='/'))
        (z/'meta.json').rename(z/'.zarray')
        tile=np.full((128,128,128),130,'u1')
        if kind=='prob':
            tile.fill(0)
            tile[49:52]=np.array([80,255,80],'u1')[:,None,None]
        elif kind=='trough':
            tile[50]=0
        tile.tofile(z/'0/0/0')
    for kind in ('solid','trough'):
        out=folder/('bridge_'+kind)
        out.mkdir()
        run('chart-seams',trial,out,folder/'prob',folder/kind,2)
        with (out/'seams.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        assert rows
        assert (sum(int(row['anchored']) for row in rows)>0)==(kind=='solid')


def exercise(folder,exe):
    accounting_test(folder)
    partial_admission(folder)
    fixture(folder)
    index(folder)
    def run(*args):
        subprocess.run([exe,*map(str,args)],check=True,env=dict(os.environ,VESUVIUS_CLOSEUP_CUDA_FIT='0'))
    for threads in [1,4]:
        run('chart-contacts',folder,folder/f'links{threads}',threads)
    assert (folder/'links1').read_bytes()==(folder/'links4').read_bytes()
    links = np.fromfile(folder/'links1',joints.LINKS)
    pairs = set(zip(links['a'],links['b']))
    assert {(0,1),(1,9)} <= pairs and (0,2) not in pairs
    regions = np.fromfile(folder/'regions.i32','<i4')
    np.arange(len(regions),dtype='<i4').tofile(folder/'proposed.i32')
    run('chart-check',folder,folder)
    with (folder/'rejected.csv').open() as f:
        assert [int(r['chart']) for r in csv.DictReader(f)]==[6]
    # In the seed frame charts 0, 1 and 9 form a continuous strip.
    # A true physical alias whose placement is 300 px away must not pull it.
    poses = {0:(1,24+24j,100,0),1:(1,65+24j,100,1),9:(1,87+24j,100,2)}
    spur = links[links['a']==0][:1].copy()
    spur['b'] = 2
    ids,r,t,q = joints.reconcile({**poses,2:(1,365+24j,100,1)},np.r_[links,spur],regions)
    assert q['used']==2 and q['p95_after'] < q['p95_before'] and t[2]==365+24j
    assert np.all(np.abs(np.abs(r)-1)<1.e-8) and q['max_center_shift']<=2.000001
    refused(lambda:joints.reconcile({**poses,9:(1,500+24j,100,2)},links,regions),'No supported')
    keep = ids!=2
    chosen = np.empty(3,joints.POSES)
    chosen['chart'],chosen['part'],chosen['rotation'],chosen['center']=ids[keep],[11,12,13],r[keep],t[keep]
    chosen.tofile(folder/'selected.bin')
    run('chart-refit',folder,folder,6,4)
    seam_test(folder,run)
    run('publish',folder,1)
    run('measure-joint',folder,16,250000,2,11)
    result=joints.connected_report(folder,11,0)
    joints.check_connected(result)
    assert result['connected_groups']==3 and result['share']>.99
    assert all(v['vertices']==v['on_seed'] for v in result['groups'])
    refused(lambda:joints.check_connected(dict(result,share=.5,connected_faces=result['faces']//2)),'edge-connected')
    refused(lambda:reserve.check_contacts(result,[123]),'measured branch')
    # Only an audited complete proposal may be transferred.
    save(folder/'plan.json',dict(partial_passes=3))
    refused(lambda:partition.transfer(folder,folder,folder/'copy'),'partial')
    for bad in ([0,0],[1,0],[0,2],[-1,1],[1,99],[0.5,1.]):
        refused(lambda:partition.retain_connected(folder,folder,folder/'subset',transfer_charts=bad),
                'Invalid connected transfer subset')
    with (folder/'active/sections.bin').open('rb') as f:
        count,parts,charts,faces=partition.snapshot_header(f)
        assert (count,parts,charts)==(1,3,3)
        (head,nodes,_,blob),=partition.sections(f,count)
    meta=np.frombuffer(head,partition.PATCH)[0]
    members=np.frombuffer(blob,partition.PART).copy()
    assert (members['depth']==6).all()
    old=np.fromfile(folder/'active/parts.i32','<i4')
    cut={11:[1,int(members['original'][0]['faces']),0.]}
    info,points,rest=partition.remainder(meta,nodes,members,cut,old==11,old)
    assert info['charts']==2 and info['id']==12 and info['faces']==faces-cut[11][1]
    assert (points['chart']!=0).all() and rest['original']['id'].tolist()==[12,13]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe',type=Path)
    parser.add_argument('--solver',type=Path)
    args=parser.parse_args()
    exe=args.exe.resolve(strict=True)
    base=['--source','frozen','--out','trial','--experimental','--exe',str(exe)]
    refused(lambda:parse_args(base+['--through','joint']),'--joint-piece')
    refused(lambda:parse_args(base+['--joint-solver','solver']),'--joint-piece')
    refused(lambda:parse_args(base+['--joint-piece','0','--trace','2']),'before tracing')
    assert parse_args(base+['--joint-piece','0','--through','joint']).joint_piece==0
    assert parse_args(base+['--joint-piece','0','--joint-solver','solver']).joint_solver==Path('solver')
    (ROOT/'selftest').mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/'selftest',prefix='global_chart_joint_') as temp:
        reservation_test(Path(temp),args.solver.resolve(strict=True) if args.solver else None)
        exercise(Path(temp),exe)
    print('Global joint tests passed for matched, displaced, stretched and disconnected charts.')


if __name__=='__main__':
    main()
