"""Regression checks for local deformation after failed rigid seam fits."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import global_closeup_deform as deform
import global_closeup_score as score


def fixture():
    """One flat chart between rims which pull in opposite directions."""
    xyz,uv,faces,idx,poses = [],[],[],[],[]
    v = t = 0
    for c,(x0,x1,shift) in enumerate([(0,80,0),(-32,0,-2),(80,112,2)]):
        x,y = np.meshgrid(np.arange(x0,x1+1,4.),np.arange(0.,65.,4.))
        p = np.column_stack((x.ravel(),y.ravel()))
        a = np.arange(len(p)).reshape(x.shape)[:-1,:-1].ravel()
        b = a+x.shape[1]
        f = np.vstack((np.column_stack((a,a+1,b)),np.column_stack((b,a+1,b+1))))
        q = p+[8000000.,0.]
        idx.append(dict(v0=v,v1=v+len(p),f0=t,f1=t+len(f),lo=q.min(0),hi=q.max(0)))
        xyz.append(np.column_stack((p,np.zeros(len(p)))))
        uv.append(q)
        faces.append(f+v)
        poses.append((c,101+c,1+0j,complex(*p.mean(0))+shift))
        v += len(p)
        t += len(f)
    mesh = SimpleNamespace(ref=np.arange(3),idx=idx,xyz=np.concatenate(xyz),
                           uv=np.concatenate(uv),faces=np.concatenate(faces))
    return mesh,np.array(poses,deform.POSES)


class Deformation(unittest.TestCase):
    def test_disagreeing_rims_share_one_smooth_map(self):
        mesh,table = fixture()
        before = mesh.uv.copy()
        pairs = list(deform.matches(mesh,table,[0]))
        field = deform.estimate(pairs,64,.95)
        self.assertGreater(field['withheld'],0)
        self.assertLess(field['after'],.25*field['before'])
        data,adjusted,checks = deform.subset(mesh,table,[0],field)
        self.assertGreaterEqual(checks['0']['after'],.9)
        self.assertLessEqual(checks['0']['max_gradient'],.18)
        for i,(_,x,q,f) in enumerate(data):
            old,plane,faces = deform.coords(mesh,table[i])
            np.testing.assert_array_equal(x,old)
            np.testing.assert_array_equal(f,faces)
            r = mesh.idx[i]
            uv = before[r['v0']:r['v1']]
            if i:
                np.testing.assert_array_equal(q,uv)
                np.testing.assert_array_equal(adjusted[i],table[i])
            else:
                self.assertLess(np.max((q-uv)[plane[:,0]==0,0]),-1.)
                self.assertGreater(np.min((q-uv)[plane[:,0]==80,0]),1.)
        np.testing.assert_array_equal(before,mesh.uv)

    def test_rotated_chart_and_changed_bbox(self):
        mesh,table = fixture()
        pose = table[0]
        pose['rotation'] = 1j
        field = dict(centres=[[40,70]],weights=[[1.,-.5]],radius=48)
        _,q,_ = deform.coords(mesh,pose)
        data,adjusted,_ = deform.subset(mesh,table,[0],field)
        warped = data[0][2]
        relative = warped-.5*(warped.min(0)+warped.max(0))
        z = adjusted[0]['center']+1j*(relative[:,0]+1j*relative[:,1])
        np.testing.assert_allclose(np.c_[z.real,z.imag],q+deform.displacement(q,field),atol=1.e-8)

    def test_parallel_layer_and_single_anchor_fail(self):
        mesh,table = fixture()
        mesh.xyz[mesh.idx[2]['v0']:,2] += 3.
        pairs = list(deform.matches(mesh,table,[0]))
        self.assertEqual([p[1] for p in pairs],[1])
        self.assertIsNone(deform.estimate(pairs,64,.95))
        self.assertIsNone(deform.estimate(pairs+pairs,64,.95))

    def test_no_deformation_for_uniform_or_unconfirmed_shift(self):
        mesh,table = fixture()
        table['center'][2] -= 4.
        pairs = list(deform.matches(mesh,table,[0]))
        self.assertIsNone(deform.estimate(pairs,64,.95))
        for _,_,_,delta in pairs:
            delta[::4] *= -1
        self.assertIsNone(deform.estimate(pairs,64,.95))

    def test_short_seam_cannot_hide_behind_long_rims(self):
        mesh,table = fixture()
        pairs = list(deform.matches(mesh,table,[0]))
        _,_,q,d = pairs[0]
        # New short control pulling against a well supported edge.
        pairs.append((0,3,q[:5],-.5*d[:5]))
        self.assertIsNone(deform.estimate(pairs,64,.95))

    def test_triangle_crossing_box_without_an_inside_vertex(self):
        xyz = np.array([[-4.,0.,0.],[4.,0.,0.],[0.,5.,0.],[3.,3.,1.],[2.,4.,0.]])
        keep = deform.nearby(xyz,np.array([[0,1,2],[1,3,4]]),-np.ones(3),np.ones(3))
        self.assertEqual(keep.tolist(),[True,False])

    def test_reject_fold_excess_motion_and_stretch(self):
        mesh,table = fixture()
        x,q,f = deform.coords(mesh,table[0])
        self.assertIsNone(deform.metric(x,q,q+[5.,5.],f))
        self.assertIsNone(deform.metric(x,q,(q-40)*1.101+40,f))
        self.assertIsNone(deform.metric(x,(q-40)*1.101+40,q,f))
        folded = q.copy()
        folded[0,0] += 5.
        self.assertIsNone(deform.metric(x,q,folded,f))

    def test_pixel_credit_uses_original_ordinals_and_face_interpolation(self):
        old = np.array([[[0.,0.],[4.,0.],[0.,4.]]])
        new = old.copy()
        new[0,1,0] += .25
        points = np.array([[4.,4.],[2.,2.],[-.1,1.],[1.,2.]])
        ids,xy = deform.map_pixels((old,new),points)
        np.testing.assert_array_equal(ids,[1,3])
        np.testing.assert_allclose(xy,[[2.125,2.],[1.0625,2.]])
        ids,xy = deform.map_pixels((old,new),points[[0,2]])
        self.assertEqual((len(ids),xy.shape),(0,(0,2)))

    def test_warped_mask_ordinal_credited_once_with_rigid_neighbour(self):
        # Two pure faces cover the same original pixels. The first is
        # displaced by -4 in U and the second has an ordinary pose.
        tri = np.array([[[0.,0.],[2.,0.],[0.,2.]]])
        source = tri+[4.,0.]
        uv = np.vstack((tri[0],source[0]))
        views = uv,np.arange(6).reshape(2,3),np.repeat([0,1],3),np.ones(2)
        pose = (7,np.zeros(2),np.eye(2),np.zeros(2))
        row = dict(region=7,f_begin=0,f_end=2,grid_step=2,offset_u=0)
        mask = SimpleNamespace(points=lambda _:np.array([[.5,.5],[4.5,.5],[5.5,.5]]))
        pieces = np.array([[0,6,0,2,3,1]])
        direct = []
        with patch.object(Path,'is_file',return_value=True), \
                patch.object(Path,'exists',return_value=False), \
                patch.object(score,'read',return_value={'chart_joint':{}}), \
                patch.object(score,'views',return_value=views), \
                patch.object(score,'rows',return_value=[row]), \
                patch.object(score,'part_ids',return_value=np.arange(2)), \
                patch.object(score,'placements',return_value={0:pose,1:pose}), \
                patch.object(score.np,'memmap',return_value=np.ones(2)), \
                patch.object(deform,'material_maps',return_value={0:(source,tri)}):
            claims = score.claims(Path('.'),pieces,mask,{7},direct)
        self.assertEqual(claims,[(0,0,7,3,2)])
        self.assertEqual(direct,claims)


if __name__=='__main__':
    unittest.main()
