"""Tests for choosing and independently checking reader contacts before export."""

import unittest
from unittest.mock import patch

import make_scroll_contact_cases as cases
import numpy as np
import scroll_contact_selection as select


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            'id': 5,
            'base': 7,
            'ct_bins': 6,
            'close3': 22,
            'held_median': 1,
            'source': {'source': [200, 10, 260, 19], 'area': 540},
            'matrix': [[1, 0, 100], [0, 1, 20]],
            'origin': [100, 20],
            'shape': [9, 60],
            'grid_step': 48,
        }
        self.anchor = {'id': 7, 'x': 100, 'y': 20, 'turn': 'none', 'source': [300, 10, 360, 19]}
        self.field = np.zeros((2, 3, 2))
        self.xy = np.column_stack((np.arange(0, 60, 3), np.ones(20, int)))
        self.uv = np.stack((self.xy + [200, 10], self.xy + [300, 10]), axis=1)
        self.data = np.tile(np.arange(21, dtype='u1'), (20, 2, 1))
        self.idx = np.arange(540, dtype='i4').reshape(9, 60)
        self.held = {'uv': self.uv, 'data': self.data, 'positions': self.xy}
        self.discovery = {
            'p': np.array([5]),
            'r': np.array([7]),
            'x': np.array([[200, 12]]),
            'y': np.array([[300, 12]]),
        }
        self.observations = {
            'p': np.full(20, 5),
            'r': np.full(20, 7),
            'left': self.data[:, 0],
            'right': self.data[:, 1],
            'x': self.uv[:, 0],
            'y': self.uv[:, 1],
        }

    def pose(self, x, base):
        return dict(self.row, base=base, matrix=[[1, 0, 100 + x], [0, 1, 20]], ct_bins=5)

    def test_contacts_are_compared_before_available_area(self):
        poorer = dict(self.pose(3, 4), added=10**8)
        self.assertIs(select.select([poorer, self.row]), self.row)
        self.assertIsNone(select.select([self.row, self.pose(16, 4)]))
        self.assertIsNone(select.select([self.row, self.pose(-10, 4), self.pose(10, 8)]))
        self.assertIsNone(select.select([]))

    def test_far_corner_disagreement(self):
        other = dict(self.row, base=4, matrix=[[0.8, -0.6, 100], [0.6, 0.8, 20]])
        self.assertFalse(select.compatible(self.row, other))
        with self.assertRaises(ValueError):
            select.compatible(self.row, dict(other, id=19))

    def test_two_anchors_do_not_share_witnesses(self):
        other = dict(self.observations, r=np.full(20, 8), right=self.data[:, 1, ::-1])
        samples = {k: np.concatenate((v, other[k])) for k, v in self.observations.items()}
        left, right = cases.main_contacts(self.row, samples, self.anchor)
        np.testing.assert_array_equal(left, self.xy)
        np.testing.assert_array_equal(right, self.xy)
        with self.assertRaisesRegex(ValueError, 'Insufficient CT'):
            cases.main_contacts(dict(self.row, base=8), samples, dict(self.anchor, id=8))

    def test_geometry_is_fixed_before_correlations(self):
        d = np.ones(20)
        h = np.zeros(20)
        cos = np.ones(20)
        d[0] = 3.01
        h[1] = 0.76
        cos[2] = 0.90
        self.observations['x'][3, 0] += 13
        ids = select.probe_set(self.row, self.anchor, self.field, self.observations, np.arange(20), d, h, cos)
        np.testing.assert_array_equal(ids, np.arange(4, 20))
        evidence = select.evaluate(self.row, self.observations, ids)
        self.assertEqual(evidence['ct'], 16)
        self.assertIsNone(select.evaluate({}, self.observations, ids[:11]))
        self.data[:, 1] = self.data[:, 0, ::-1]
        self.assertIsNone(select.evaluate({}, self.observations, ids))

    def test_matching_excludes_both_banks_and_repeated_cells(self):
        n = 6
        xy = np.column_stack(
            (np.arange(2 * n), np.zeros(2 * n), np.tile(np.arange(n), 2), np.zeros(2 * n))
        ).astype(int)
        xy[8, :2] = xy[9, :2]
        xyz = np.column_stack((xy[:, 2] * 8, np.zeros((2 * n, 2))))
        normals = np.tile([0.0, 0.0, 1.0], (2 * n, 1))
        xyz[10, 2] = 1.6
        xyz[11] = np.nan
        pairs = select.independent_pairs(xy, xyz, normals, n, xy[[0, 7], :2])
        self.assertEqual(pairs.tolist(), [[2, 8]])
        self.assertEqual(select.independent_pairs(xy, xyz, normals, n, xy[:, :2]).shape, (0, 2))

    def replay(self):
        geo = (None, np.ones(20), np.zeros(20), np.ones(20))
        with patch.object(cases, 'overlap_distances', return_value=geo):
            return select.verify_independent(self.row, self.anchor, self.idx, self.discovery, self.held, None)

    def test_independent_replay_and_pixel_identity(self):
        self.assertEqual(self.replay()['islands'], [{'probes': 20, 'positive': 20}])
        self.idx[1, 0] = 12
        with self.assertRaisesRegex(ValueError, 'outside visible donor'):
            self.replay()

    def test_reusing_one_endpoint_invalidates_the_check(self):
        self.discovery['y'][0] = self.uv[1, 1]
        with self.assertRaisesRegex(ValueError, 'Reused'):
            self.replay()

    def test_rejects_unbacked_island_and_reversed_profiles(self):
        self.idx[5, :] = -1
        with self.assertRaisesRegex(ValueError, 'island'):
            self.replay()
        self.data[:, 1] = self.data[:, 0, ::-1]
        with self.assertRaisesRegex(ValueError, 'CT confirmation'):
            self.replay()

    def test_clipping_requires_original_material(self):
        mask = np.ones((9, 60), dtype='u1')
        blocked = np.zeros(mask.shape, bool)

        def clip():
            return select.retain(
                self.row, mask, blocked, self.field, self.observations, self.anchor, min_area=128
            )

        result, index = clip()
        self.assertEqual(result['distinct'], 540)
        np.testing.assert_array_equal(index, self.idx)
        blocked[:, 22:] = True
        self.assertIsNone(clip())
        mask[0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'Changed source'):
            clip()


class DenseLiftingTests(unittest.TestCase):
    def test_barycentric_shared_edges_conflicts_and_degeneracy(self):
        uv = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [0, 0], [2, 0], [0, 2]], float)
        xyz = np.column_stack((uv, [0, 0, 0, 0, 4, 4, 4])).astype('f4')
        q = np.array([[0.5, 0.5], [1, 1], [1.5, 1.5], [3, 3]])
        result = np.full((4, 3), np.nan)
        normals = np.full_like(result, np.nan)
        multiple = np.zeros(4, bool)

        def lift(faces):
            cases._many_faces(q, np.arange(4), np.array(faces), xyz, uv, result, normals, multiple)

        lift([[0, 1, 2], [3, 2, 1], [0, 1, 1]])
        np.testing.assert_allclose(result[:3, :2], q[:3])
        np.testing.assert_array_equal(normals[:3, 2], np.ones(3))
        self.assertTrue(np.isnan(result[3]).all())
        self.assertFalse(multiple.any())
        lift([[4, 5, 6], [0, 1, 2]])
        self.assertEqual(multiple.tolist(), [True, True, False, False])


if __name__ == '__main__':
    unittest.main()
