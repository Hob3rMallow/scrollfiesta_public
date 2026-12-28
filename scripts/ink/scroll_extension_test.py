"""Geometry, sampling and mask checks for adding a registered local scan."""

import unittest

import numpy as np
import register_scroll_extension as reg
import scan_surface_extension as scan
import scroll_comparison as sc


class RegistrationTest(unittest.TestCase):
    def test_reflected_pose(self):
        p = np.array([[9, 1], [3, 5], [7, 8], [2, 4]], float)
        q = p[:, ::-1] + [5, 7]
        r, t = reg.fit(p, q)
        np.testing.assert_allclose(p @ r + t, q)
        self.assertAlmostEqual(np.linalg.det(r), -1.0)

    def test_duplicate_coverage_fails_closed(self):
        xyz = np.array([[0.0, 1.0, 0.0], [5, 1, 0], [0, 1, 4]])
        uv = xyz[:, ::2]
        axis = np.array([[0, 0, 0], [10, 0, 0]], float)
        _, _, a, _, over = scan.sample_grid(np.array([[0, 1, 2]]), xyz, uv, axis)
        self.assertEqual(over, 0)
        np.testing.assert_allclose(a[0, 0], [0.5, 1, 0.5])
        _, _, b, _, over = scan.sample_grid(np.array([[0, 1, 2], [0, 1, 2]]), xyz, uv, axis)
        self.assertGreater(over, 0)
        self.assertTrue(np.isnan(b).all())

    def test_no_holes_or_crossings(self):
        old = np.zeros((9, 15, 3), 'u1')
        old[:, :3] = 255
        old[:, 13:] = 255
        ref = np.zeros((5, 9, 15), 'u1')
        ref[:, :, :3] = 140
        layers = np.full_like(ref, 120)
        layers[1, :, 8] = 0
        high = np.ones((9, 15), bool)
        data, rims = scan.admissible(old, ref, layers, high, clear=2, min_seam=5)
        self.assertEqual(data.sum(), 45)
        self.assertEqual(max(rims), 9)
        self.assertFalse(data[:, 8:].any())
        layers[:] = 99
        data, _ = scan.admissible(old, ref, layers, high, clear=2, min_seam=5)
        self.assertFalse(data[:, 11:].any())
        self.assertFalse(data[:, :3].any())

    def test_choose_reader_depth(self):
        data = np.random.default_rng(3).integers(30, 201, size=(21, 16, 16))
        ok = np.ones((16, 16), bool)
        self.assertTrue(scan.reader_direction(data, data[::-1], ok)[0])
        with self.assertRaisesRegex(ValueError, 'No clear'):
            scan.reader_direction(data, data[::-1] * 0 + 120, ok)

    def test_different_old_poses_are_not_one_match(self):
        p = {k: sc.Piece(k, [5 * k, 0, 5 * k + 4, 4], 16) for k in range(2)}
        anchors = [
            {
                'usable': True,
                'samples': 25,
                'id': k,
                'offset': [3 * k, 0],
                'matrix': np.eye(2),
                'prediction': [3 * k, 0],
            }
            for k in p
        ]
        result = reg.touches(anchors, p, np.ones((4, 10), 'u1'))
        self.assertEqual(result[0]['mask_overlap'], 4)
        self.assertEqual(result[0]['disagreement'], 3)


if __name__ == '__main__':
    unittest.main()
