"""Offline stage-order, reflection, ownership and publication checks."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile

import sheet_trail_finish as finish
from sheet_trail_cracks_test import Plane
from sheet_trail_grid import read, save, sha
from sheet_trail_publish import publish, verify


class TestPostFill(TestCase):
    def test_halo_and_hand(self):
        for flip in (False,True):
            g = np.full((17,25),5,'u1')
            g[8,10:14] = 0
            g[9,12] = 255
            g[7,11] = 2
            g[7,12] = 1
            box = (30,0,55,17)
            x,y = finish.targets(g,30,box)
            keys = np.sort(finish.addresses(x,y))
            bank = finish.boundary(g,30,keys)
            u,v = finish.decode(bank)
            pn = np.zeros((len(u),2,3),'f4')
            pn[:,0] = np.column_stack((100-u if flip else u,20+v,np.full(len(v),30)))
            pn[:,1,2] = 1
            ct = Plane().columns(pn[:,0],pn[:,1]).astype('u1')
            windows = [(a,b,flip) for a,b in finish.crops(box,core=12)]
            n = len(keys)
            missing = np.full((n,3),np.nan)
            result = finish.make_batch(Plane(),g,30,windows,keys,bank,pn,ct,(missing,missing),
                                       np.zeros(n,'u1'),np.zeros((n,2,3),'f4'),np.zeros(n,bool),np.zeros(n,bool))
            np.testing.assert_array_equal(np.sort(result['u']),[40,41,42,43])
            np.testing.assert_array_equal(result['v'],[8]*4)
            np.testing.assert_array_equal(result['grade'],[6]*4)
            for key in ('witness_a','witness_b'):
                x,y = result[key].T
                self.assertTrue(np.isin(g[y,x-30],[1,2,5]).all())

    def test_post_fill_disjoint_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            source = base/'volume/0'
            source.mkdir(parents=True)
            save(source/'.zarray',dict(shape=[21,9,12],chunks=[21,128,128],compressor=None,dtype='|u1',
                                       fill_value=0,order='C',dimension_separator='.'))
            z = np.zeros((21,128,128),'u1')
            z[:,4,3] = 67
            z.tofile(source/'0.0.0')
            mask = np.zeros((9,12),'u1')
            mask[4,3] = 255
            tifffile.imwrite(base/'before.tif',mask)
            save(base/'mask.blocks.json',dict(schema='sheet-block-mask-v1',shape=[9,12],
                 blocks=[dict(col0=0,shape=[9,12],path='before.tif')]))
            save(base/'source.json',{})
            block = dict(k=0,col0=0,col1=12,mask_shape=[9,12],complete_px=1,ledger=str(base/'source.json'))
            report = dict(zarr=str(source.parent),mask=str(base/'mask'),mask_storage='blocks',blocks=[block],
                          grid=dict(origin_uv=[0,0],step_uv=[1,1]),complete_px=1)
            ledger = dict(source_w=12,source_h=9,piece_list=[[0,12,0,9,1,1,0]],
                          main_area_vox2=1,tray_area_vox2=0,covered_px=1)
            cut = base/'cut.npz'
            np.savez(cut,x=np.array([6]),y=np.array([4]),reason=np.array([2]))
            path = base/'native.npz'
            np.savez(path,u=np.array([5]),v=np.array([4]),grade=np.array([3],'u1'),z=np.full((1,21),87,'u1'))
            np.save(base/'strips.npy',np.array([[0,0]]))
            binding = dict(grade=6)
            stages = []
            def compute(i,grade,*args):
                stages.append(i)
                np.testing.assert_array_equal(grade[4,3:7],[5,0,3,255])
                return dict(u=np.array([4]),v=np.array([4]),grade=np.array([6],'u1'),basis=np.array([5]),
                            point=np.ones((1,3)),normal=np.ones((1,3)),z=np.full((1,21),96,'u1')),1
            def build():
                case = SimpleNamespace(root=base,jobs=[])
                obj = finish.Finish(case,report,[cut],'renderer',None,1,binding,base/'output')
                obj.compute = compute
                return publish(report,ledger,[path],base/'output','draft',dict(cracks=binding),[cut],finish=obj)
            with patch.object(finish,'ReaderScan'),patch.object(finish,'native',return_value=np.full((1,21),97,'u1')):
                ready = verify(build())
                self.assertEqual((ready['cracks'],ready['filled'],ready['added']),(1,1,2))
                self.assertEqual(verify(build()),ready)
                self.assertEqual(stages,[0])
                out = Path(read(ready['report'])['zarr'])/'0/0.0.0'
                ct = np.fromfile(out,'u1').reshape(21,128,128)
                np.testing.assert_array_equal(ct[:,4,3:7],np.tile([67,97,87,0],(21,1)))
                self.assertEqual((source/'0.0.0').read_bytes(),z.tobytes())
                (base/'output/cracks/b00000.npz').write_bytes(b'invalid')
                with self.assertRaises(ValueError):
                    verify(ready)
                with self.assertRaises(ValueError):
                    build()


class FixedRimTest(TestCase):
    def setUp(self):
        self.scan = Plane()
        self.g = np.full((18,18),5,'u1')
        self.g[5:13,5:13] = 2
        self.g[5,[5,12]] = 0
        self.bounds = (100,0,118,18)
        self.keys = finish.addresses(np.array([105,112]),np.array([5,5]))
        self.basis = np.array([2,2])
        self.veto = np.zeros(2,bool)
        self.missed = self.veto.copy()
        self.xyz = np.full((2,3),np.nan)
        self.isl = finish.islands

    def find(self):
        return list(self.isl.prepare(self.g,100,[(self.bounds,self.bounds,False)],self.keys,
                                     self.basis,self.veto,self.missed,self.xyz))

    def inputs(self, flip=False):
        obj, _ = self.find()[0]
        obj.flip = flip
        y,x = np.indices(obj.mask.shape)
        pn = np.zeros((*y.shape,2,3),'f4')
        pn[:,:,0] = np.stack((40-x if flip else 10+x,20+y,30+obj.mask*3.5),axis=2)
        pn[:,:,1,2] = 1
        ct = self.scan.columns(pn[:,:,0].reshape(-1,3),pn[:,:,1].reshape(-1,3))
        ct = ct.astype('u1').reshape(*y.shape,21)
        ct[obj.holes] = 0
        return obj, pn, ct

    def test_frozen_boundary_and_reflection(self):
        for flip in (False,True):
            obj,pn,ct = self.inputs(flip)
            before = pn.copy()
            proposal = self.isl.fit(self.scan,obj,pn,ct)
            self.assertIsNotNone(proposal)
            np.testing.assert_array_equal(before,pn)
            result = self.isl.merge({},[(obj,proposal,ct)],
                                    lambda p,n:self.scan.columns(p,n).astype('u1'))
            self.assertEqual(len(result['u']),64)
            self.assertEqual(result['replaces_native'].sum(),62)
            np.testing.assert_allclose(result['point'][:,2],30.,atol=.001)
            np.testing.assert_allclose(result['normal'][:,2],1.,atol=.001)
            self.assertTrue((result['real']>result['wrong']+.06).all())

    def test_exclusions_cannot_trigger_or_anchor_an_island(self):
        for arr,idx,value in [(self.missed,0,True),(self.veto,1,True),(self.xyz,(0,0),10.),
                              (self.g,(7,6),3),(self.g,(7,6),4),(self.g,(3,9),255),
                              (self.g,(7,8),1),(self.g,(7,6),0)]:
            original = arr[idx]
            arr[idx] = value
            self.assertFalse(self.find())
            arr[idx] = original

    def test_small_steps_and_stale_rim_are_untouched(self):
        obj,pn,ct = self.inputs()
        old = ct.copy()
        ct[2,1,5] = 255
        self.assertIsNone(self.isl.fit(self.scan,obj,pn,ct))
        pn[obj.mask,0,2] = 30.1
        self.assertIsNone(self.isl.fit(self.scan,obj,pn,old))

    def test_one_bad_native_ray_keeps_whole_previous_patch(self):
        obj,pn,ct = self.inputs()
        proposal = self.isl.fit(self.scan,obj,pn,ct)
        def render(p,n):
            z = self.scan.columns(p,n).astype('u1')
            z[7,5] = 0
            return z
        original = dict(u=np.array([105]),v=np.array([5]))
        self.assertIs(self.isl.merge(original,[(obj,proposal,ct)],render),original)

    def test_only_unpublished_grade_two_may_be_replaced(self):
        mask = np.full((4,4),255,'u1')
        delta = (np.array([101,102]),np.array([1,1]),np.array([1,2]),
                 np.ones((2,21),'u1'),np.array([0,0]))
        for x in [100,101]:
            with self.assertRaises(ValueError):
                self.isl.release_native(delta,mask,100,np.array([x]),np.array([1]))
            self.assertTrue(mask.all())
        updated = self.isl.release_native(delta,mask,100,np.array([102]),np.array([1]))
        self.assertEqual(updated[0].tolist(),[101])
        self.assertEqual(mask[1,2],0)
