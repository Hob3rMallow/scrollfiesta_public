"""Offline checks used by the registered Python archive. No service or real readers required."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from sheet_trail_publish import *
import sheet_trail_guard as geo

class TestRecord(unittest.TestCase):
    def test_single_site_frame_solve(self):
        from sheet_trail_run import fit_rejection
        text='[ink_closeup] fill trails seed: lattice 12 x 12\r\nERROR: trail fill: the frames have no solution\r\n'
        self.assertEqual(fit_rejection(1,text,1),'single_site_frame_solve')
        self.assertIsNone(fit_rejection(1,text,2))
        self.assertIsNone(fit_rejection(2,text,1))
        self.assertIsNone(fit_rejection(1,text+'ERROR: I/O error',1))
        self.assertIsNone(fit_rejection(1,text.replace('the frames have no solution','out of memory'),1))
        self.assertEqual(fit_rejection(1,'ERROR: SLIM flattening failed',1),'flattening')

    def test_strip_spanning_chart_intervals(self):
        from sheet_trail_prefill import check_handedness
        hand=np.array([[0,6,0],[8,14,0],[19,25,1],[27,32,0]])
        check_handedness(np.array([[0,14],[8,18],[25,30]]),hand)
        for interval in [[8,19],[1,32],[24,26]]:
            with self.assertRaises(ValueError):check_handedness(np.array([interval]),hand)

    def test_registered_hole_topology_and_sampling(self):
        import sheet_trail_registered as reg
        # The only opening in a ring connects the interior to the outside.
        g=np.zeros((9,9),'u4')
        g[1:-1,1:-1]=1
        g[2:-2,2:-2]=0
        g[1,4]=0
        sites=np.array([[13,102,42,2,99]],'i8')
        original=g.copy()
        closed=reg.place_sites(g,sites)
        self.assertFalse(holes(g).any())
        self.assertEqual(holes(closed).sum(),25)
        self.assertTrue(np.array_equal(original,g))
        with self.assertRaises(ValueError):reg.place_sites(closed,sites)
        with self.assertRaises(ValueError):reg.place_sites(g,np.vstack([sites,sites]))
        self.assertEqual(reg.cropped_sites(sites,9,[3,1,7,4])[0,0],1)
        self.assertFalse(len(reg.cropped_sites(sites,9,[0,1,4,4])))
        # Same real plane, independent UV origins. Evaluating face 2 at
        # the target coordinate instead of (102,42) would be out of bounds.
        ref=SimpleNamespace(f=np.array([[0,1,2],[3,4,5]]),
            uv=np.array([[0,0],[6,0],[0,6],[100,40],[106,40],[100,46]],'f8'),
            v=np.array([[2,2,9],[8,2,9],[2,8,9]]*2,'f4'),id=np.arange(6,dtype='i4'))
        with tempfile.TemporaryDirectory() as temp, patch('sheet_trail_run.storage.surface_reads',side_effect=lambda p:p):
            src=make_seed(Path(temp)/'seed',np.array([[1,1],[1,2]]),[0,0],[ref],[2],np.array([[3,102,42,2,99]]))
            self.assertEqual(src.xyz[3].tolist(),[4,4,9])
            self.assertEqual(src.uv[3].tolist(),[2,2])
            self.assertEqual(src.chart[3],3)
            self.assertEqual(src.nf,2)
            del src
        f=np.array([[0,1,2]])
        p=np.array([[1,1,0],[3,1,0],[1,2,2.]])
        normals=np.array([[0,0,1]]*3)
        self.assertFalse(reg.compatible(f,np.array([0,0,1]),p,normals).any())

    def test_island_witnesses(self):
        from sheet_trail_prefill import backed
        a=np.full((14,48),-1,'i4')
        a[:12,:12]=np.arange(144).reshape(12,12)
        a[:12,-12:]=a[:12,:12]
        pairs=np.array([[[x,0],[x,0]] for x in range(3)])
        keep,_,_,n=backed(a,12,pairs,[0,0],[0,0])
        self.assertEqual((int(keep.sum()),n),(144,3))
        self.assertFalse(keep[:,36:].any())
        self.assertFalse(backed(a,12,pairs[[0,0,1]],[0,0],[0,0])[0].any())

    def test_geometry(self):
        from pathlib import Path
        lib=geo.library(Path(sys.argv[0]).resolve().parent/'sheet_trail_guard.dll')
        y,x=np.indices((7,8))
        pos=np.array([y+20,x+3,np.full_like(x,100)],'f4')
        self.assertFalse(geo.screen(lib,[],[],0,pos,[]).any())
        # Only the extra neighbor used for the central difference is bad.
        pos[2,2,3]+=9
        flags=geo.screen(lib,[],[],0,pos,[])
        self.assertEqual(flags[1,1],2)
        self.assertEqual(flags[0,0],0)
        pos[2,2,3]-=9
        # Competing face, at large absolute U. Aligned duplicate is harmless.
        base=13000000
        uv=np.array([[base+1,1],[base+3,1],[base+1,3]],'f8')
        s=SimpleNamespace(uv=uv,f=np.array([[0,1,2]],'i4'),
                          v=np.array([[21,4,100],[21,6,100],[23,4,100]],'f4'))
        span=[np.array([[0,1]],'i4')]
        self.assertFalse(geo.screen(lib,[s],span,base,pos,[]).any())
        s.v[:,2]+=12
        flags=geo.screen(lib,[s],span,base,pos,[])
        self.assertEqual(flags[1,1],1)
        self.assertEqual(flags[4,2],0)
        nodes,cells=geo.columns(9,[[2,7,0,1,0,1,1]])
        self.assertEqual(nodes.tolist(),[0,1,6,5,4,3,2,7,8])
        self.assertEqual(cells.tolist(),[0,6,5,4,3,2,1,7,8])

    def test_tile_stencil(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'part.npz'
            uv=np.array([[254,0],[256,0],[256,2],[258,2],[258,0]],'i4')
            np.savez(p,uv=uv,xyz=np.ones((5,3)),support=np.ones(5),faces=np.array([[0,1,2],[1,3,2],[1,4,3]]),
                     interior=np.ones(5,bool),banks=np.zeros(5,'u1'))
            for flip in (0,1):
                tiles=list(split_tiles(dict(origin=[0,0]),p,np.array([[1,512,flip]])))
                self.assertEqual(len(tiles),2)
                self.assertEqual(tiles[flip][1][:,0].max(),TILE+2)
                self.assertEqual(len(tiles[flip][3]),3)

    def test_holes(self):
        g=np.zeros((11,15),'i4')
        g[1:10,1:14]=1
        g[2:7,2:6]=0
        g[1:5,9]=0
        h=holes(g)
        self.assertEqual(int(h.sum()),20)
        rows=list(tasks(0,g,h,3,2))
        self.assertEqual(sum(row[-1] for row in rows),20)
        self.assertGreater(len(rows),1)
        self.assertEqual(list(tasks(1,g,np.zeros_like(h),3,2)),[])
        with self.assertRaises(ValueError):boxes(np.array([0,1]),np.array([[0,0],[5,0]]),np.array([[6,8],[9,10]]))

    def test_mirrored_tile(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'part.npz'
            uv=np.array([[0,0],[2,0],[2,2],[0,2]],'i4')
            np.savez(p,uv=uv,xyz=np.ones((4,3)),support=np.array([1,2,3,4]),faces=np.array([[0,1,2],[0,2,3]]),
                     interior=np.ones(4,bool),banks=np.zeros(4,'u1'))
            mark=eligibility(uv,np.array([[0,1,2]]),np.array([1,2,3,4]),(3,3),np.zeros(2,int))
            self.assertEqual(mark[1,0],0)
            self.assertEqual(mark[0,1],3)
            key,local,*_=next(split_tiles(dict(origin=[512,0]),p,np.array([[500,550,1]])))
            self.assertEqual(key%2,1)
            self.assertEqual(local[:,0].tolist(),[256,254,254,256])
            self.assertEqual((key//2000000)*256+255-254,513)

    def test_corrupt_window(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            c=SimpleNamespace(folder=folder,key='campaign',jobs=np.array([[0]*9+[1]]),regions=np.array([[42]]),
                              run={'summary':{'hole_nodes':1}})
            with self.assertRaises(FileNotFoundError):receipts(c)
            f=folder/'0000/0000000.json'
            f.parent.mkdir()
            d=dict(campaign=c.key,k=0,holes=1,region=42,status='no_proposal',retained=0)
            save(f,d)
            self.assertEqual(receipts(c)['counts']['no_proposal'],1)
            save(f,dict(d,campaign='stale'))
            with self.assertRaises(ValueError):receipts(c)

    def test_publish(self):
        # Two blocks share a chunk. Include a tray, a pre-existing valid cell, a
        # cut outside a fragment, an untouched linked chunk and a true addition.
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp).resolve()
            orig=base/'source'
            v=orig/'volume/0'
            v.mkdir(parents=True)
            save(v/'.zarray',dict(shape=[21,3,256],chunks=[21,128,128],compressor=None,dtype='|u1',
                                  fill_value=0,order='C',dimension_separator='.'))
            data=np.zeros((21,128,128),'u1')
            data[:,1,3]=99
            data.tofile(v/'0.0.0')
            data.tofile(v/'0.0.1')
            ib=[];blocks=[]
            for i,(u,end) in enumerate([(0,32),(32,256)]):
                mask=np.zeros((3,end-u),'u1')
                mask[1,3 if i==0 else 99]=255
                name=f'b{i}.tif'
                tifffile.imwrite(orig/name,mask)
                ib.append(dict(col0=u,shape=list(mask.shape),path=name))
                blocks.append(dict(k=i,col0=u,col1=end,mask_shape=list(mask.shape),complete_px=1))
            save(orig/'mask.tif.blocks.json',dict(schema='sheet-block-mask-v1',shape=[3,256],blocks=ib))
            report=dict(zarr=str(v.parent),mask=str(orig/'mask.tif'),mask_storage='blocks',blocks=blocks,
                        grid=dict(origin_uv=[0,0],step_uv=[1,1]),complete_px=2)
            ledger=dict(source_w=256,source_h=3,piece_list=[[1,9,0,3,1,1,0],[40,140,0,3,1,1,1]],
                        main_area_vox2=1,tray_area_vox2=1,covered_px=2)
            p=base/'pixels.npz'
            np.savez(p,u=np.array([3,5,30,41]),v=np.ones(4,int),grade=np.array([2,2,3,4]),
                     z=np.full((4,21),17,'u1'))
            cuts=[base/'left.npz',base/'right.npz']
            np.savez(cuts[0],x=np.array([3]),y=np.array([1]),reason=np.array([2]))
            np.savez(cuts[1],x=np.array([],int),y=np.array([],int),reason=np.array([],int))
            with patch('sheet_trail_publish.space'):
                result=publish(report,ledger,[p],base/'target','draft',dict(frozen=True),cuts)
                verify(result)
                self.assertEqual(result['added'],2)
                self.assertEqual(result['pieces_changed'],2)
                self.assertEqual(result['excluded'],1)
                self.assertEqual(read(result['ledger'])['covered_px'],3)
                dest=Path(read(result['report'])['zarr'])/'0'
                self.assertTrue((v/'0.0.1').samefile(dest/'0.0.1'))
                self.assertFalse((v/'0.0.0').samefile(dest/'0.0.0'))
                self.assertEqual((v/'0.0.0').read_bytes(),data.tobytes())
                data[:,1,3]=0
                data[:,1,[5,41]]=17
                self.assertEqual((dest/'0.0.0').read_bytes(),data.tobytes())
                result2=publish(report,ledger,[p],base/'target','draft',dict(frozen=True),cuts)
                self.assertEqual(result,result2)
                # A real stack placed at 5 takes priority over the filler
                # at that same site. The other proposed column still lands.
                alias=base/'1.npz'
                np.savez(alias,u=np.array([5]),v=np.array([1]),su=np.array([131]),sv=np.array([1]),
                         z=np.full((1,21),99,'u1'))
                pkg=base/'patches.json'
                pin=dict(evidence='contact',report='input',mask=sha(orig/'mask.tif.blocks.json'),
                         exclusions=[sha(f) for f in cuts])
                row=dict(id=1,base=0,pixels=1,sha256=sha(alias))
                save(pkg,dict(schema='registered-sheet-patches-v1',binding=pin,accepted=[row],total=dict(pixels=1,unique=1)))
                identity=dict(registration=dict(evidence='contact',package=sha(pkg)),input_report='input')
                new=publish(report,ledger,[p],base/'derived','draft',identity,cuts,registered=pkg)
                verify(new)
                self.assertEqual((new['added'],new['registered'],new['filled']),(2,1,1))
                raw=np.fromfile(Path(read(new['report'])['zarr'])/'0/0.0.0','u1').reshape(21,128,128)
                self.assertTrue((raw[:,1,5]==99).all() and (raw[:,1,41]==17).all())
                with np.load(base/'derived/edits/b00.npz') as q:
                    self.assertEqual(q['source_u'].tolist(),[131])
                    self.assertEqual(q['grade'].tolist(),[1])
                alias.write_bytes(b'invalid')
                with self.assertRaises(ValueError):publish(report,ledger,[p],base/'other','draft',identity,cuts,registered=pkg)
                with self.assertRaises(ValueError):check_source(read(result['report']),read(result['ledger']))
                (dest/'0.0.0').write_bytes(b'broken')
                with self.assertRaises(ValueError):verify(result)

def test():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestRecord)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
if __name__=='__main__':test()
