"""Regression tests for source-face cuts and shared-edge donor paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from global_closeup import ROOT, save, sha
import global_closeup_selective as cut
from global_closeup_joint_graph import compress
from global_closeup_score import chart_assignment
from global_closeup_selective_trial import delta


def strip(length):
    xy = np.array([(i,j) for j in range(2) for i in range(length+1)],float)
    faces = np.array([face for i in range(length) for face in
                      [(i,i+1,i+length+1),(i+1,i+length+2,i+length+1)]],'<i4')
    return (xy[:,0]==4).astype('<i4'),faces,xy,1


class Geometry(unittest.TestCase):
    def test_path_requires_an_actual_transfer(self):
        chart,f,uv,h = strip(6)
        grid = chart,f,uv,h
        after = chart,f[(chart[f]==0).all(1)],uv,h
        self.assertEqual(cut.routes(grid,after,np.zeros(2,bool),3),[])
        moves = np.array([False,True])
        paths = cut.routes(grid,after,moves,3)
        self.assertEqual(len(paths),1)
        self.assertTrue(np.array_equal(paths[0][1],np.flatnonzero(chart)))
        self.assertEqual(paths[0][0],1)
        self.assertEqual(int(cut.components(grid)[1].sum()),compress(*grid).measure()[0])
        self.assertFalse(cut.routes(grid,after,moves,100))

    def test_triangle_lookup(self):
        tri = np.array([[[0,0],[5,0],[0,1]],[[5,0],[5,1],[0,1]]],float)
        points = np.array([[0,0],[4,.9],[2.5,.5],[5.2,.4],[.1,.8]])
        self.assertEqual(cut.nearest_faces(tri,points).tolist(),[0,1,0,1,0])
        self.assertEqual(cut.nearest_faces(tri,points[:0]).size,0)
        self.assertEqual(cut.nearest_faces(tri,np.array([[2000,40],[1,1]]),4).tolist(),[-1,1])
        frame = (3,np.array([2,8]),np.array([[0.,-1],[1.,0]]),np.array([21,57]))
        local = (points-frame[1])@frame[2].T+frame[3]
        np.testing.assert_allclose(cut.original_uv(frame,local),points)

    def test_context_labels_do_not_move_remote_samples(self):
        mesh = Synthetic()
        frame = (3,np.zeros(2),np.eye(2),np.zeros(2))
        old = np.array([3,3])
        grid = np.array([1,1]),None,np.array([[2.,0],[1996.,80]]),1
        self.assertIsNone(cut.split_path(mesh,grid,np.array([1]),old,{3:frame},1))
        h,pts,_,_ = record(3,[1,1],[2,1996],2,1.)
        selected = cut.samples(np.frombuffer(pts,cut.POINT),np.frombuffer(h,cut.PATCH)[0],1,
                               frame,mesh.chart(1)[1],np.array([True,True]))
        self.assertEqual(selected.tolist(),[0])

    def test_two_large_halves_are_still_a_broken_sheet(self):
        masks = [{k:np.ones(2,bool)} for k in (1,2)]
        def measure(choice):
            if not choice:
                return 1000000,0,1000000
            return 999990,0,777000 if 1 in choice else 999990
        scores = cut.rank([(m,10,20000) for m in masks],measure,{})
        self.assertEqual([s['index'] for s in scores],[1])
        self.assertEqual(scores[0]['useful'],20000)
        metrics = delta({1:(100,10,1),2:(200,5,1),3:(900,0,1)},
                        {1:(105,0,1),2:(202,6,1),3:(892,0,1)},[1,2],3)
        self.assertEqual(metrics['regressions'],[2])
        self.assertEqual((metrics['coverage_change'],metrics['useful_change']),(-1,8))

    def test_both_children_need_original_area(self):
        tri = np.array([[[0,0],[1,0],[0,1]]]*3,float)
        source = np.dstack((tri,np.zeros((3,3))))
        tri[1,1,0] = 1.2
        area,ok = cut.source_metric(source,tri)
        self.assertEqual(ok.tolist(),[True,False,True])
        mask = np.array([True,True,False])
        self.assertIsNone(cut.split_metric(area,ok,mask))
        self.assertIsNone(cut.split_metric(area,ok,~mask))
        self.assertIsNone(cut.split_metric(area,ok,np.ones(3,bool)))
        metric = cut.split_metric(np.array([9.,1.,4.]),ok,mask)
        self.assertEqual([x['within10'] for x in metric],[.9,1.])

    def test_removed_anchors(self):
        pts = np.zeros(4,cut.POINT)
        pts['chart'] = [1,2,1,2]
        keep = np.array([False,True,True,True])
        cut.prune_seams(pts,keep,[dict(anchored=1,node=2,left=0,right=1),
                                    dict(anchored=0,node=3,left=0,right=1)])
        self.assertEqual(keep.tolist(),[False,True,False,True])

    def test_scanner_distances(self):
        triangles = np.array([[[0,0,0],[1,0,0],[0,1,0]]]*4)
        points = np.array([[.5,.25,3.],[.25,-4,0],[-3,-4,0],[1,1,0]])
        np.testing.assert_allclose(cut.surface_distance(triangles,points),[3,4,5,np.sqrt(.5)])


def record(part, ids, cols, faces, area):
    h = np.zeros(1,cut.PATCH)
    h['id'],h['charts'],h['faces'],h['area'] = part,len(set(ids)),faces,area
    h['w'],h['h'],h['step'],h['data'] = 10,4,1,len(ids)
    pts = np.zeros(len(ids),cut.POINT)
    pts['uv'][:,0] = cols
    pts['normal'][:,2] = 1
    pts['chart'] = ids
    parts = np.zeros(1,cut.PART)
    parts['original'] = h
    parts['pose'][:,0] = 1.
    parts['depth'] = 6
    return h.tobytes(),pts.tobytes(),cut.COUNT.pack(1),parts.tobytes()


class Synthetic:
    def chart(self,c):
        assert c==1
        triangles = np.array([[[2.,0],[3,0],[2,1]],[[3,0],[4,0],[2,1]]])
        return 50,triangles,np.full(2,.5),np.ones(2,bool)


class Snapshots(unittest.TestCase):
    def test_selective_transfer(self):
        with TemporaryDirectory(dir=ROOT/'selftest',prefix='selective_') as tmp:
            base = Path(tmp)
            stage = base/'active'
            stage.mkdir()
            joint = base/'joint'
            joint.mkdir()
            dest = base/'trial'
            old = np.array([3,3,6],'<i4')
            active = np.array([3,9,6],'<i4')
            regions = np.array([1,1,2],'<i4')
            active.tofile(stage/'parts.i32')
            parent = record(3,[0,1,1],[0,2,4],4,2.)
            left = record(3,[0],[0],2,1.)
            right = record(9,[1,1],[2,4],2,1.)
            other = record(6,[2],[4],1,.5)
            with (stage/'sections.bin').open('wb') as w:
                w.write(cut.HEADER.pack(cut.MAGIC,3,3,3,5))
                for rec in [left,right,other]:
                    w.write(b''.join(rec))
            (joint/'seams.csv').write_text('node,left,right,anchored\n')
            (joint/'fixture').write_bytes(cut.HEADER.pack(cut.MAGIC,1,1,1,2)+b''.join(right))
            save(joint/'verified.json',{'active/sections.bin':sha(joint/'fixture'),'seams.csv':sha(joint/'seams.csv')})
            mesh = Synthetic()
            frames = {k:(k,np.zeros(2),np.eye(2),np.zeros(2)) for k in [3,9]}
            masks = {1:np.array([True,False])}
            plan = cut.prepare(mesh,masks,old,active,frames,9)
            hashes = cut.partition(base,dest,joint,{3:parent},frames,plan,9,regions)
            def verify():
                return cut.readback(dest,hashes,mesh,old,active,regions)
            self.assertEqual(verify()['original_faces'],5)
            results = dict(cut.records(dest,{3,9,6}))
            self.assertEqual(results[6],other)
            for k,ids,nf in [(3,[0,3],3),(9,[1],1)]:
                h,nodes,_,parts = results[k]
                self.assertEqual(np.frombuffer(nodes,cut.POINT)['chart'].tolist(),ids)
                self.assertEqual(np.frombuffer(h,cut.PATCH)['faces'][0],nf)
                self.assertEqual(np.frombuffer(parts,cut.PART)['depth'][0],6)
            self.assertEqual(np.fromfile(dest/'active/parts.i32','<i4').tolist(),[3,9,6,3])
            (dest/'active/placements.csv').write_text('region,source_region\n3,1\n6,2\n9,1\n')
            (dest/'result').mkdir()
            (dest/'result/owners.csv').write_text('region,section\n3,3\n6,6\n9,9\n')
            np.array([0,1,3,3,2],'<i4').tofile(dest/'result/global_surface_chart.i32')
            meta = dict(charts=3,selective_cut=dict(slots=1))
            assignment = chart_assignment(dest,meta)
            self.assertEqual(assignment[:,0].tolist(),[0,1,2,1])
            self.assertEqual(assignment[:,5].tolist(),[0,1,2,3])
            self.assertEqual(assignment[:,3].sum(),5)
            (dest/'returned.u8').write_bytes(bytes([1,1]))
            with self.assertRaisesRegex(ValueError,'Changed cut'):
                verify()
            hashes['returned.u8'] = sha(dest/'returned.u8')
            with self.assertRaisesRegex(ValueError,'Missing faces'):
                verify()
            (dest/'returned.u8').write_bytes(bytes([2,0]))
            hashes['returned.u8'] = sha(dest/'returned.u8')
            with self.assertRaisesRegex(ValueError,'Incorrect source face'):
                verify()
            with self.assertRaisesRegex(ValueError,'Changed receiver'):
                (joint/'seams.csv').write_text('')
                cut.partition(base,base/'again',joint,{3:parent},frames,plan,9,regions)


if __name__=='__main__':
    (ROOT/'selftest').mkdir(exist_ok=True)
    unittest.main()
