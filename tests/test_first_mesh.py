"""The demo preflight and VC3D safeguards must work without scientific Python."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts/first_letters'),str(ROOT/'integrations/vc3d')]
import small_region as region
import focus


def args(*extra):
    parser = argparse.ArgumentParser()
    region.configure(parser,False)
    a = parser.parse_args(['--grid',str(region.SAMPLE.parent/'grid'),'--box',*map(str,region.BOX),
             '--voxel-um','8.64','--scroll','PHerc0343','--out',str(ROOT/'output/dry-run-test'),
             '--mode','tiles',*extra])
    a.action = 'region'
    return a


class FirstMesh(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(region.ref.sha(region.SAMPLE),region.DIGEST)
        with zipfile.ZipFile(region.SAMPLE) as z:
            for file,_ in region.cubes(region.BOX):
                self.assertEqual(z.read(file),(region.SAMPLE.parent/'grid/cubes_PRED'/file).read_bytes())

    def test_boundaries(self):
        base = region.SAMPLE.parent
        cases = json.loads((base/'boundaries.json').read_bytes())
        self.assertEqual(len(cases),6)
        with zipfile.ZipFile(base/'boundary_cases.zip') as z:
            for case in cases:
                self.assertEqual({n for n,_ in region.cubes(case['box'])},
                                 set(case['sha256'])-{'sheet_colours.json'})
                for name,expected in case['sha256'].items():
                    self.assertEqual(hashlib.sha256(z.read(case['id']+'/cubes_PRED/'+name)).hexdigest(),expected)

    def test_calibration(self):
        for params,reason in [(['--voxel-um','9.362'],'8.64'),(['--pitch','4'],'both'),
                              (['--scroll','PHerc0306B'],'no frozen axis'),
                              (['--scroll','Other'],'--axis'),(['--threads','0'],'threads')]:
            with self.subTest(params=params),self.assertRaisesRegex(ValueError,reason):
                region.validate(args(*params))

    def test_bounds(self):
        for box,reason in [([11903,12032,3840,3968,4864,5120],'multiples'),
                           ([11904,12032,3840,3968,4864,4992],'two adjacent'),
                           ([0,128,3840,3968,4864,5120],'outside'),
                           ([0,2560,3840,3968,4864,5120],'12-cube')]:
            with self.assertRaisesRegex(ValueError,reason):
                region.validate(args('--box',*map(str,box)))

    def test_axis_crossing_with_sparse_rows(self):
        rows = [(0,1,500),(500,1,0)]
        self.assertTrue(region.intersects_axis(rows,[128,256,0,128,128,384]))
        self.assertFalse(region.intersects_axis(rows,[128,256,128,256,128,384]))

    def test_unverified_only(self):
        for dst in [ROOT,ROOT/'verified_patches/new',ROOT/'VeRifIeD_PaTcHeS/new']:
            with self.assertRaisesRegex(ValueError,'unverified'):
                region.publish(ROOT,dst,'example')
        for name in ['..','../foo','a/b','a.b','']:
            with self.assertRaisesRegex(ValueError,'prefix'):
                region.publish(ROOT,ROOT/'output/fresh',name)

    def test_focus_coordinates(self):
        cfg = ROOT/'integrations/vc3d/example.json'
        cmd,dest,tag = focus.request(cfg,[4992,3904,11968])
        i = cmd.index('--box')
        self.assertEqual(list(map(int,cmd[i+1:i+7])),region.BOX)
        self.assertTrue(dest.name.startswith('focus_'))
        with self.assertRaisesRegex(ValueError,'XYZ'):
            focus.request(cfg,[0,1,float('nan')])

    def test_immutable_profiles(self):
        before = {name:region.ref.sha(p) for name,p in region.ref.CASES.items()}
        profile = region.ref.read(region.ref.CASES['PHERC0343'])
        altered = deepcopy(profile)
        altered['box_l0_zyx'] = region.BOX
        with self.assertRaisesRegex(ValueError,'32-cube'):
            region.ref.check_profile(altered)
        self.assertEqual(before,{name:region.ref.sha(p) for name,p in region.ref.CASES.items()})

    def test_input_checks(self):
        try:
            import numpy, tifffile
        except ImportError:
            self.skipTest('optional input readers')
        self.assertEqual(region.validate(args())['pitch'],14)
        with self.assertRaisesRegex(ValueError,'missing predictions'):
            region.validate(args('--grid',str(ROOT/'absent')))
        with self.assertRaisesRegex(ValueError,'already exists'):
            region.validate(args('--out',str(ROOT)))
        with self.assertRaisesRegex(ValueError,'marker'):
            region.validate(args('--mode','binary'))

    def test_ome_spacing_and_axes(self):
        try:
            import zarr
        except ImportError:
            self.skipTest('optional Zarr')
        from unittest.mock import patch
        class Group(dict):
            pass
        fake=Group()
        meta={'axes':[dict(name=a,unit='micrometer') for a in 'xyz'],
              'datasets':[dict(path='0',coordinateTransformations=[dict(type='scale',scale=[13]*3)])]}
        fake.attrs={'multiscales':[meta]}
        with patch.object(zarr,'open',return_value=fake):
            with self.assertRaisesRegex(ValueError,'axes'):
                region.open_volume('unused',region.BOX,8.64)
            meta['axes'].reverse()
            with self.assertRaisesRegex(ValueError,'spacing'):
                region.open_volume('unused',region.BOX,8.64)


if __name__ == '__main__':
    unittest.main()
