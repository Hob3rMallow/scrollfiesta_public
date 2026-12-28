"""Regression tests for fitting complete attachments and moving measured reader pixels."""

import json
import unittest
from unittest.mock import patch

import check_scroll_contact_banks as audit
import extension_seam as seam
import make_scroll_contact_cases as cases
import numpy as np
import reflow_scroll_comparison as reflow
import scroll_comparison as sc
import scroll_contact_layout as cl


class ContourTests(unittest.TestCase):
    def banks(self, n=144):
        z = np.random.default_rng(12).integers(30, 190, size=(21, n, 1)).astype('u1')
        new = np.repeat(z, 120, axis=2)
        old = new.copy()
        old[:, :, 72:] = 0
        return old, new, old.any(0)

    def test_full_patch_and_setback(self):
        original, new, parent = self.banks()
        # The last 8 columns of the original bank sample the wrong depth.
        original[:, :, 64:72] = new[::-1, :, 64:72]
        extra, use, stats = seam.choose(original, new, parent, ~parent)
        np.testing.assert_array_equal(extra, ~parent)
        self.assertTrue(np.all(use[:, 64:]))
        self.assertFalse(use[:, :45].any())
        self.assertLess(stats['baseline']['same_pixel']['median'], 0.30)
        self.assertGreater(stats['odd']['same_pixel']['median'], 0.99)

    def test_held_depth_failure(self):
        old, new, parent = self.banks()
        new[1::2] = 220 - new[1::2]
        with self.assertRaisesRegex(ValueError, 'Held-out'):
            seam.choose(old, new, parent, ~parent)

    def test_short_break_hidden_by_good_average(self):
        old, new, parent = self.banks(1200)
        new[:, 400:450, :] = 220 - new[:, 400:450, :]
        with self.assertRaisesRegex(ValueError, 'Local discontinuity'):
            seam.choose(old, new, parent, ~parent)

    def test_no_mixing_isolated_contacts(self):
        parent = np.zeros((100, 60), bool)
        parent[5::5, :20] = True
        # Only the ends of the strips have exterior support.
        exterior = np.zeros_like(parent)
        exterior[:, 20:] = True
        extra, _ = seam.attached(parent, np.ones_like(parent), exterior, minimum=8)
        self.assertFalse(extra.any())

    def test_no_transition_beyond_crop(self):
        area = np.s_[2:6, 2:6]
        p = np.zeros((8, 8), bool)
        use = np.ones((4, 4), bool)
        p[0, 0] = True
        seam.check_context(p, area, use)
        p[1, 4] = True
        with self.assertRaisesRegex(ValueError, 'beyond'):
            seam.check_context(p, area, use)


class PlacementTests(unittest.TestCase):
    def test_depth_is_required_on_each_island_and_each_bank(self):
        cells = np.array([[[5, 4], [2, 1]], [[5, 9], [2, 6]], [[5, 14], [2, 11]]])
        repeated = cells.copy()
        repeated[1, 1] = repeated[0, 1]
        groups = {1: [cells], 2: [cells, cells], 3: [repeated]}
        distance = np.ones(12)
        depth = np.zeros(12)
        cosine = np.ones(12)
        # Perfect contact on the first component cannot rescue the second.
        depth[8] = 6
        with patch.object(cases, 'overlap_distances', return_value=(None, distance, depth, cosine)):
            stats, held = cl.depth_check(None, groups)
        self.assertEqual(held, {2, 3})
        self.assertEqual([r['distinct'] for r in stats], [3, 3, 2, 2])

    def test_overlap_and_missing_faces_do_not_count_as_good_edges(self):
        d = np.array([5, 8, 4, 1, np.nan, 5.1])
        gap = np.array([1.5, 6, 1.6, 0, np.nan, 0])
        orientation = np.array([0.91, 0.96, 1, 0.7, np.nan, 1])
        info = audit.measure(d, gap, orientation)
        self.assertEqual(
            (info['close'], info['parallel_step'], info['unresolved'], info['other']), (1, 1, 1, 3)
        )
        self.assertIsNone(audit.measure(d[:0], gap[:0], orientation[:0])['normal_gap'])

    def test_cell_centres_and_both_surface_normals(self):
        uv = np.array([[[10, 12], [200, 13]], [[10, 15], [200, 16]]])
        xyz = np.array([[0, 0, 0], [0, 3, 4], [1, 1, 1], [np.nan] * 3])
        normals = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 1], [np.nan] * 3])
        with patch.object(cases, 'lift', return_value=(xyz, normals)) as lift:
            _, distance, depth, cos = cases.overlap_distances(None, uv)
        np.testing.assert_array_equal(lift.call_args.args[1], uv.reshape(-1, 2) + 0.5)
        self.assertEqual((distance[0], depth[0], cos[0]), (5, 4, 0))
        self.assertTrue(np.isnan([distance[1], depth[1], cos[1]]).all())

    def test_witness_offsets_are_in_original_sheet_coordinates(self):
        groups = {}
        cells = [np.array([[[5, 1], [11, 3]]])]
        cl.record_banks(
            groups,
            cells,
            {'id': 5, 'origin': [703, 419]},
            {'source': [30, 120, 51, 129]},
            {'source': [880, 2, 920, 22], 'x': 700, 'y': 420},
        )
        np.testing.assert_array_equal(groups[5][0], [[[35, 121], [894, 4]]])

    def test_provisional_main_contact_removes_parent_overlap(self):
        source = {'id': 1, 'turn': 'none', 'source': [0, 0, 32, 96]}
        base = {'id': 2, 'turn': 'none', 'source': [32, 0, 64, 96], 'x': 30, 'y': 0}
        # In trial coordinates two columns of the source cover the other bank.
        mask = np.ones((96, 64), 'u1')
        y = np.arange(8, 88, 5)
        x = np.full_like(y, 30)
        obs = np.column_stack((x, y))
        stack = np.tile(np.arange(21), (len(y), 1))
        markers = {
            'p': np.ones(len(y)),
            'r': np.full(len(y), 2),
            'left': stack,
            'right': stack,
            'x': obs,
            'y': obs + [2, 0],
        }
        fit = {
            'id': 1,
            'base': 2,
            'veto': '',
            'origin': [0, 0],
            'shape': [96, 32],
            'grid_step': 48,
            'matrix': [[1, 0, 0], [0, 1, 0]],
        }
        with sc.selftest_scratch.scratch('scroll_main_pairs') as d:
            (d / 'positions.json').write_text(json.dumps([fit, dict(fit, veto='ambiguous rim')]))
            np.savez(d / 'position_fields.npz', **{'1': np.zeros((3, 2, 2))})
            [(row, index)] = cases.main_projections(d, {1: source, 2: base}, mask, markers)
        self.assertEqual(row['paired_after'], len(y))
        self.assertTrue((index[:, :30] >= 0).all() and (index[:, 30:] == -1).all())
        witnesses = cases.shoulders(index, 32, mask[:, 32:], obs, obs, [-30, 0], np.eye(2))
        self.assertGreaterEqual(len(witnesses), 3)
        self.assertEqual(cases.shoulders(index, 32, mask[:, 32:] * 0, obs, obs, [-30, 0], np.eye(2)), [])
        self.assertTrue(all(a[0] < 30 and b[0] >= 0 for a, b in witnesses))

    def test_no_vote_reversal_or_clipping(self):
        a = sc.Piece(1, [0, 0, 8, 3], 24, x=2, y=1)
        b = sc.Piece(2, [8, 0, 12, 3], 12, x=12, y=1)
        outlines = {p.id: np.array([[0] * 3, [p.w] * 3]) for p in (a, b)}
        doc = {'gap': 1, 'width': 21, 'pieces': [{'id': 1}, {'id': 2}], 'recovery': {'pieces': []}}
        links = {'a': np.array([1]), 'b': np.array([2]), 'du': np.array([0.0]), 'wt': np.array([6])}
        thicker = outlines.copy()
        thicker[2] = reflow.expanded(b, outlines[2], np.ones((3, 4), bool), (8, 1))
        moves, _, n = reflow.solve(doc, {1: a, 2: b}, outlines, thicker, links, reach=5)
        self.assertEqual(n, 1)
        self.assertGreaterEqual(moves.get(2, 0) - moves.get(1, 0), 3)
        with self.assertRaises(reflow.NoPlacement):
            reflow.solve(doc, {1: a, 2: b}, outlines, thicker, links, reach=1)
        links['du'] = np.array([-11.0])
        with self.assertRaises(reflow.NoPlacement):
            reflow.solve(doc, {1: a, 2: b}, outlines, thicker, links, reach=5)

    def test_rotation_is_one_to_one(self):
        xy = np.indices((78, 131)).reshape(2, -1).T
        for angle in [-2.8, -0.63, -0.03, 0, 1.570796, 2.12]:
            c, s = np.cos(angle), np.sin(angle)
            matrix = np.array([[c, -s, 300.0], [s, c, 60.0]])
            uv = cl.rigid_cells(xy, matrix, [29, 57])
            ideal = (xy + 0.5) @ matrix[:, :2].T + matrix[:, 2] - 0.5
            self.assertEqual(len(uv), len(np.unique(uv, axis=0)))
            self.assertLess(np.max(np.linalg.norm(uv - ideal, axis=1)), 2.25)

    def test_each_visible_island_needs_both_contacts(self):
        ids = np.full((4, 80), -1, 'i4')
        ids[0, :3] = [0, 1, 2]
        ids[0, 50:53] = [50, 51, 52]
        left = np.array([[0, 0], [1, 0], [2, 0], [50, 0], [51, 0], [52, 0]])
        right = left.copy()
        right[3:, 0] -= 48
        keep, count, details = cl.support(ids, 80, left, right)
        self.assertEqual((keep.sum(), count, len(details)), (3, 3, 1))
        self.assertTrue(keep[0, :3].all())
        self.assertEqual(cl.support(ids, 80, left, left)[0].sum(), 6)

    def test_resampling_never_creates_coverage(self):
        ids = np.array([[1, 2, 2, 4], [1, 2, -1, 3]])
        measured, display = cl.count_sources(ids, 0, 2, 2)
        self.assertEqual(measured.tolist(), [2, 2])
        self.assertEqual(display.tolist(), [4, 3])

    def test_reversible_without_overwrite(self):
        img = np.zeros((4, 5, 3), 'u1')
        img[1, 1] = [90, 120, 50]
        lut = np.array([[0, 0, 0], [90, 120, 50]], 'u1')
        codes = np.ones((1, 1), '<u2')
        remove = [(np.s_[1:2, 1:2], codes)]
        add = [(np.s_[1:2, 2:3], codes)]
        new = cl.patch_tile(img, lut, remove, add)
        self.assertFalse(new[1, 1].any())
        np.testing.assert_array_equal(img, cl.patch_tile(new, lut, remove, add, reverse=True))
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            cl.patch_tile(img, lut, [], remove)


if __name__ == '__main__':
    unittest.main()
