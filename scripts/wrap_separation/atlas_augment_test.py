"""Automatic and reviewed admission controls, including one real native fit."""
import json
import os
import struct
import unittest

import numpy as np

from atlas_mesh_first_test import inputs, sheet, scratch
from atlas_mesh_first import load_tile
from atlas_augment import _direct, _connected, _profile_point, _supported_front, augment_tiles, fit_and_augment
from atlas_reference_review import review_faces


class Augmentation(unittest.TestCase):
    def test_remote_island_cannot_keep_the_original_rim_vote(self):
        s = sheet()
        uv = s.uv
        rim = np.flatnonzero(uv[:, 0] == uv[:, 0].max())
        rim = rim[np.argsort(uv[rim, 1])]
        self.assertEqual(_supported_front(uv, s.faces, rim), len(rim)-1)
        far = s.faces[~np.isin(s.faces, rim).any(1)]
        self.assertEqual(_supported_front(uv, far, rim), 0)
        one = s.faces[~np.isin(s.faces, rim[2:]).any(1)]
        self.assertEqual(_supported_front(uv, one, rim), 1)

    def test_profile_interpolation_stops_at_missing_triangle(self):
        uv = np.array([[0, 0], [6, 0], [0, 6]])
        xyz = np.column_stack((np.zeros(3), uv))
        normals = np.tile([1, 0, 0], (3, 1))
        args = uv, xyz, normals, np.array([[0, 1, 2]])
        x, n = _profile_point(*args, np.array([2, 2]), {})
        np.testing.assert_allclose(x, [0, 2, 2])
        np.testing.assert_allclose(n, [1, 0, 0])
        self.assertIsNone(_profile_point(*args, np.array([4, 4]), {}))

    def test_direct_rectangle_excludes_holes_and_inferred_vertices(self):
        s = sheet()
        q = s.uv[s.faces].min(axis=1)
        lo = q.min(0)
        lookup = {tuple(uv-lo): j for j, uv in enumerate(s.uv)}
        controls = dict(xyz=s.xyz, observed=len(s.xyz), faces=s.faces, uv=s.uv)
        # The first triangle crosses an interior cell absent from the source.
        tri = np.array([[lookup[0, 0], lookup[6, 0], lookup[0, 6]],
                        [lookup[0, 0], lookup[2, 0], lookup[2, 2]],
                        [lookup[0, 2], lookup[2, 2], len(s.xyz)]])
        np.testing.assert_array_equal(_direct(controls, tri), [True, True, False])
        controls['faces'] = s.faces[(q != lo+[2, 2]).any(1)]
        np.testing.assert_array_equal(_direct(controls, tri), [False, True, False])

    def test_no_attachment_across_one_corner(self):
        tri = np.array([[0, 1, 2], [2, 3, 4], [4, 3, 5]])
        np.testing.assert_array_equal(_connected(tri), [False, True, True])

    @unittest.skipUnless(os.environ.get('VESUVIUS_QUADRIBBON_BIN'), 'provide the Release binary')
    def test_admission_from_raw_observations_and_rejections(self):
        root = scratch.make('atlas_augment')
        scratch.cleanup_on_pass(self, root)
        data = root/'tile.npz'
        primary = sheet()
        ct, cuts, evidence = inputs()
        ct[:] = np.arange(1, 49)[:, None, None]
        arrays = dict(**evidence, ct=ct, cuts=cuts, origin=np.zeros(3, int))
        for name in ('f0', 'measured', 'fill', 'grow'):
            n = 0 if name in ('fill', 'grow') else None
            arrays[name+'_xyz'] = primary.xyz[:n]
            arrays[name+'_faces'] = primary.faces[:n]
            arrays[name+'_region'] = primary.owner[:n]
        np.savez(data, **arrays)
        trial = root/'trial'
        result = fit_and_augment([data], load_tile, os.environ['VESUVIUS_QUADRIBBON_BIN'], trial)
        changed = result['changed'][1]
        self.assertEqual(len(changed['patches']), 1)
        self.assertGreaterEqual(changed['added_faces'], 8)
        folder = trial/'automatic/tile_0001'
        path = folder/'augmented.vmesh'
        with path.open('rb') as fp:
            magic, ver, endian, flags, header, nv, nf, v, u, f = struct.unpack('<8s4I5Q', fp.read(64))
        self.assertEqual((magic, flags, v, u, f), (b'VESMESH1', 0, 64, 0, 64+12*nv))
        xyz = np.fromfile(path, '<f4', nv*3, offset=v).reshape(-1, 3)
        tri = np.fromfile(path, '<i4', nf*3, offset=f).reshape(-1, 3)
        np.testing.assert_array_equal(xyz[:len(primary.xyz)], primary.xyz)
        np.testing.assert_array_equal(tri[:len(primary.faces)], primary.faces)
        self.assertGreaterEqual(tri[len(primary.faces):].min(), len(primary.xyz))
        with np.load(folder/'provenance.npz') as origin:
            key = int(origin['patch'][0])
            self.assertEqual(key, 100000)
            self.assertTrue((origin['region'] == 19).all())
            ctrl = trial/'fit'/f'controls_{key}.npz'
            with np.load(ctrl) as c:
                self.assertTrue((origin['observation'] < c['observed']).all())
        receipt = trial/'fit/receipt.json'
        def near(q, meshes, radius):
            return dict(d=np.zeros(len(q)), cos=np.ones(len(q)))
        def check(labels, aligned=False):
            return review_faces(receipt, [(w, primary.xyz, primary.faces) for w in labels], near,
                                np.ones((1, 6)), np.array([123]), np.array(['w1']),
                                np.array([True]), np.array([aligned]))
        self.assertFalse(check(['w1', 'w2'])['approved'])
        self.assertFalse(check(['w1'], True)['approved'])
        self.assertFalse(check(['w2'])['approved'])
        ok = check(['w1'])
        self.assertEqual(ok['approved'][key]['queries'], [123])
        approved = root/'approved.json'
        approved.write_text(json.dumps(ok))
        reviewed = augment_tiles([data], load_tile, receipt, root/'review', review=approved)
        self.assertEqual(reviewed['changed'][1]['hashes'], changed['hashes'])
        ok['approved'][key]['faces'].append(999999)
        approved.write_text(json.dumps(ok))
        with self.assertRaisesRegex(ValueError, 'invalid independent review'):
            augment_tiles([data], load_tile, receipt, root/'bad', review=approved)
        ct[0, 0, 0] += 1
        np.savez(data, **arrays)
        with self.assertRaisesRegex(ValueError, 'changed since fitting'):
            augment_tiles([data], load_tile, receipt, root/'stale')
        self.assertFalse((root/'stale/manifest.json').exists())
        ctrl.write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError, 'control data changed'):
            augment_tiles([data], load_tile, receipt, root/'corrupt')


if __name__ == '__main__':
    unittest.main()
