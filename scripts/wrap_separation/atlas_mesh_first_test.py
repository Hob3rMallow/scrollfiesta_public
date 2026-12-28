"""Controls for fixed primary surfaces and the final Atlas fit."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selftest_scratch as scratch
from atlas_extra_surface import extract, trace_candidates
from atlas_mesh_sequence import Mesh, PlacedSupport, Policy
from atlas_late_fit import Barrier, FixedLayout, combine, compact, disjoint
from atlas_mesh_first import digest, load_tile, run_tiles
from atlas_inset import retry_tiles


def sheet(start=28, end=37, region=19, height=12):
    m = np.zeros((48,)*3, bool)
    m[height, start:end, 10:23] = True
    s = extract(m)
    return Mesh(s.vertices, s.faces, np.full(len(s.vertices), region, 'i4'), s.uv)


def inputs():
    ct = np.ones((48,)*3, 'u1')
    mask = np.zeros(ct.shape, bool)
    mask[12, 10:23, 10:23] = True
    return ct, np.zeros_like(mask), dict(old=np.zeros_like(mask), new=mask,
        flags=mask.astype('u1')*12, source=mask.astype('u1'))


class AtlasSequence(unittest.TestCase):
    def setUp(self):
        self.primary = sheet()
        self.patch = sheet(10, 23, 7)
        self.ct, self.cuts, self.data = inputs()
        self.plan, why = PlacedSupport(self.primary).propose(self.patch)
        self.assertEqual(why, 'supported')

    def layout(self, primary=None, measured=None, prior=()):
        return FixedLayout(primary or self.primary, measured or self.primary, prior, self.ct, self.cuts, [0]*3)

    def curved_pair(self):
        rim = sheet(10, 23, 7)
        target = sheet(30, 37)
        for m in (rim, target):
            m.xyz[:, 0] += .03*(m.xyz[:, 1]-22)**2
        return rim, target

    def test_curved_recovery_with_known_hidden_band(self):
        rim, measured = self.curved_pair()
        self.assertIsNone(PlacedSupport(measured, Policy(curved=False)).propose(rim)[0])
        plan, why = PlacedSupport(measured).propose(rim)
        self.assertEqual((why, plan.kind, plan.span), ('supported', 'curved', 4))
        x = plan.mesh.xyz[plan.observed:]
        np.testing.assert_allclose(x[:, 0], 12+.03*(x[:, 1]-22)**2, atol=.08)
        self.assertEqual(self.layout(measured, measured).screen(plan).reason, 'ok')
        np.testing.assert_array_equal(plan.mesh.xyz[plan.anchor], np.einsum(
            'ij,ijk->ik', plan.barycentric, measured.xyz[measured.faces[plan.source_face]]).astype('f4'))

    def test_staggered_measured_rim_requires_continuous_faces(self):
        x = np.array([[12, y+d, x] for d in (-.25, .25)
                      for y, x in [(28, 10), (30, 12), (32, 14)]], 'f4')
        t = np.array([[0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2]])
        measured = Mesh(x, t, np.full(6, 19))
        plan, why = PlacedSupport(measured).propose(self.patch)
        self.assertEqual(why, 'supported')
        self.assertEqual(plan.kind, 'curved')
        np.testing.assert_array_equal(plan.mesh.xyz[plan.anchor, 1], [28, 30, 32])
        self.assertTrue(np.all(np.isin(plan.anchor, plan.mesh.faces)))
        uv = plan.mesh.uv[plan.mesh.faces]
        self.assertTrue((np.linalg.det(uv[:, 1:]-uv[:, :1]) > 0).all())
        # Same owner and ray hits, but separated strips without shared vertices.
        isolated = Mesh(x[t.ravel()], np.arange(t.size).reshape(-1, 3), np.full(t.size, 19))
        self.assertIsNone(PlacedSupport(isolated).propose(self.patch)[0])

    def test_curve_rejects_distractor_and_broken_backing(self):
        rim, measured = self.curved_pair()
        _, parallel = self.curved_pair()
        parallel.xyz[:, 0] += 3
        parallel.owner[:] = 20
        self.assertIsNone(PlacedSupport(parallel).propose(rim)[0])
        parallel.xyz[:, 0] -= 2
        self.assertEqual(PlacedSupport(combine([parallel, measured])).propose(rim)[1],
                         'competing_regions')
        # Retain all the vertices on both sides of a missing row of faces.
        broken = rim.faces[rim.xyz[rim.faces, 1].min(axis=1) != 18]
        self.assertIsNone(PlacedSupport(measured).propose(Mesh(rim.xyz, broken, rim.owner, rim.uv))[0])

    def test_staggered_rim_is_manifold_in_all_directions(self):
        rim, measured = self.curved_pair()
        q = rim.xyz[rim.faces]
        faces = rim.faces[(q[:, :, 1].min(1) < 20) | (q[:, :, 2].min(1) < 16)]
        ids, rev = np.unique(faces.ravel(), return_inverse=True)
        for rot in range(4):
            basis = np.linalg.matrix_power(np.array([[0, 1], [-1, 0]]), rot)
            def transform(m, idx, tri):
                x = m.xyz[idx].copy()
                x[:, 1:] = (x[:, 1:]-24) @ basis + 24
                return Mesh(x, tri, m.owner[idx], m.uv[idx] @ basis)
            m = transform(measured, slice(None), measured.faces)
            c = transform(rim, ids, rev.reshape(-1, 3))
            plan, why = PlacedSupport(m).propose(c)
            self.assertEqual(why, 'supported')
            self.assertEqual(plan.kind, 'curved')
            self.assertEqual(plan.edge_count, 6)
            uv, tri = plan.mesh.uv, plan.mesh.faces
            self.assertEqual(len(np.unique(uv, axis=0)), len(uv))
            edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
            edge, counts = np.unique(edges, axis=0, return_counts=True)
            self.assertEqual(len(uv)-len(edge)+len(tri), 1)
            self.assertLessEqual(counts.max(), 2)
            self.assertTrue((np.linalg.det(uv[tri[:, 1:]]-uv[tri[:, :1]]) > 0).all())

    def test_no_ownership_by_proximity(self):
        parallel = sheet(height=16)
        plan, why = PlacedSupport(parallel).propose(self.patch)
        self.assertIsNone(plan)
        self.assertEqual(why, 'insufficient_placed_support')
        doubled = combine([self.primary, sheet(region=20)])
        plan, why = PlacedSupport(doubled).propose(self.patch)
        self.assertIsNone(plan)
        self.assertEqual(why, 'competing_regions')
        self.assertEqual(self.layout(measured=doubled).screen(self.plan).reason, 'other_region')

    def test_control_never_exported(self):
        p = self.plan
        self.assertEqual((p.region, p.span, p.edge_count), (19, 3, 6))
        control = np.einsum('ij,ijk->ik', p.barycentric, self.primary.xyz[self.primary.faces[p.source_face]])
        np.testing.assert_array_equal(p.mesh.xyz[p.anchor], control)
        result = self.layout().screen(p)
        self.assertEqual(result.reason, 'ok')
        out, inferred, ref = compact(p, p.mesh, np.arange(len(p.mesh.xyz)), result.keep)
        self.assertTrue(inferred.any() and (~inferred).any())
        self.assertFalse(np.isin(p.anchor, ref).any())
        self.assertTrue((out.xyz[:, 1] <= 26).all())
        np.testing.assert_array_equal(p.mesh.xyz[:p.observed], self.patch.xyz)

    def test_f0_and_fill_vetoes(self):
        obstacle = sheet(18, 25, 41)
        self.assertEqual(self.layout(primary=obstacle).screen(self.plan).reason, 'unexplained_primary')
        self.assertEqual(self.layout(prior=[obstacle]).screen(self.plan).reason, 'prior_fill_or_growth')
        same_region = sheet(24, 31, 19)
        result = self.layout(prior=[same_region]).screen(self.plan)
        self.assertEqual(result.reason, 'ok')
        self.assertTrue((self.plan.mesh.xyz[self.plan.mesh.faces[result.keep], 1] <= 22).all())

    def test_missing_ct_and_cuts(self):
        self.ct[12, 24, 12] = 0
        self.assertEqual(self.layout().screen(self.plan).reason, 'missing_ct')
        self.cuts[12, 24, 12] = True
        self.assertEqual(self.layout().screen(self.plan).reason, 'explicit_cut')

    def test_profile_halo_requires_exact_registered_core(self):
        def build(vol):
            return FixedLayout(self.primary, self.primary, [], self.ct, self.cuts,
                               [100, 200, 300], profile_ct=vol)
        padded = np.pad(self.ct, 12, constant_values=2)
        scene = build(padded)
        np.testing.assert_array_equal(scene.profile_origin, [88, 188, 288])
        np.testing.assert_array_equal(scene.ct, self.ct)
        with self.assertRaises(ValueError):
            build(padded[1:])
        padded[19, 23, 45] = 0
        with self.assertRaises(ValueError):
            build(padded)

    def test_short_trace_cannot_back_a_longer_extension(self):
        support = PlacedSupport(self.primary)
        plan, reason = support.propose(sheet(18, 23, 5))
        self.assertIsNone(plan)
        self.assertEqual(reason, 'short_observed_run')
        plan, reason = support.propose(sheet(16, 23, 5))
        self.assertEqual(reason, 'supported')
        self.assertEqual(plan.span, 3)

    def test_reserved_foreground_works_without_a_triangle(self):
        layout = self.layout()
        self.data['old'][12, 11, 11] = True
        layout.reserve(self.data)
        self.assertEqual(layout.screen(self.plan).reason, 'reserved_foreground')
        self.data['old'][:] = False
        self.data['flags'][12, 15, 13] = 1
        layout.reserve(self.data)
        self.assertEqual(layout.screen(self.plan).reason, 'reserved_foreground')
        self.data['flags'][12, 15, 13] = 12
        self.data['old'][12, 28, 14] = True
        layout.reserve(self.data)
        self.assertEqual(layout.screen(self.plan).reason, 'ok')

    def test_rim_is_evidence_and_primary_unchanged(self):
        a = self.data
        a['old'][12, 23, 11] = True
        prior = a['old'].copy()
        observed = trace_candidates(a['old'], a['new'], a['flags'], self.ct, a['source'], self.cuts)
        self.assertTrue(observed[12, 22, 11])
        self.assertFalse((observed & prior).any())
        np.testing.assert_array_equal(a['old'], prior)

    def test_distance_interior_and_exclusion(self):
        obstacle = Mesh(np.array([[0., 0, 0], [20., 0, 0], [0., 20, 0]]),
                        np.array([[0, 1, 2]]), np.full(3, 9))
        query = np.array([[5, 5, .2], [5, 5, 2.], [9, 11.1, 0], [-.1, -.1, 0]])
        b = Barrier(obstacle)
        np.testing.assert_array_equal(b.nearby(query, 1.91), [True, False, True, True])
        self.assertFalse(b.nearby(query, 1.91, exclude=9).any())

    def test_conflicting_additions_are_not_welded(self):
        alternate, _ = PlacedSupport(self.primary).propose(sheet(10, 23, 9))
        points = {7: self.plan.mesh.xyz, 9: alternate.mesh.xyz}
        self.assertEqual([p.patch for p in disjoint([alternate, self.plan], points)], [7])

    @unittest.skipUnless(os.environ.get('VESUVIUS_QUADRIBBON_BIN'), 'provide the Release binary for integration')
    def test_from_prepared_tile_through_final_native_fit(self):
        root = scratch.make('atlas_mesh_first')
        scratch.cleanup_on_pass(self, root)
        tile = root/'input.npz'
        data = dict(**self.data, ct=self.ct, cuts=self.cuts, origin=np.array([0]*3))
        for layer in ('f0', 'measured', 'fill', 'grow'):
            n = 0 if layer in ('fill', 'grow') else None
            data[layer+'_xyz'] = self.primary.xyz[:n]
            data[layer+'_faces'] = self.primary.faces[:n]
            data[layer+'_region'] = self.primary.owner[:n]
        np.savez(tile, **data)
        saved = tile.read_bytes()
        receipt = run_tiles([tile], load_tile, os.environ['VESUVIUS_QUADRIBBON_BIN'], root/'trial')
        self.assertEqual(receipt['decisions'], {'review': 1})
        self.assertGreater(receipt['inferred'], 0)
        self.assertEqual(len(receipt['hashes']), 5)
        self.assertEqual(tile.read_bytes(), saved)

        # An already admitted patch must not enter the inset retry. Even an
        # empty retry checks the original evidence and decision bindings.
        source = root/'trial'/'receipt.json'
        admission = root/'admission.json'
        verdict = dict(receipt=digest(source), stage='augmented_world',
                       decisions={k: dict(decision='added') for k in receipt['emitted']})
        admission.write_text(json.dumps(verdict))
        engine = os.environ['VESUVIUS_QUADRIBBON_BIN']
        result = retry_tiles([tile], load_tile, source, admission, engine, root/'retry')
        self.assertEqual(result['stage'], 'review_only')
        self.assertEqual(result['emitted'], [])
        self.assertEqual(result['patches'], [])
        self.assertTrue((root/'retry'/'inset_source.json').is_file())
        data['old'][0, 0, 0] = True
        np.savez(tile, **data)
        with self.assertRaisesRegex(ValueError, 'unchanged input'):
            retry_tiles([tile], load_tile, source, admission, engine, root/'stale')
        verdict['decisions'] = {}
        admission.write_text(json.dumps(verdict))
        with self.assertRaisesRegex(ValueError, 'incomplete admission'):
            retry_tiles([tile], load_tile, source, admission, engine, root/'incomplete')


if __name__ == '__main__':
    unittest.main()
