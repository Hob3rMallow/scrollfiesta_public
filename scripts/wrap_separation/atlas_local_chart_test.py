"""Metric preservation, fold rejection and high-address precision."""
import unittest

import numpy as np
from atlas_local_chart import flatten, intersecting, rigid
from atlas_alignment import bounded_placement


class Charts(unittest.TestCase):
    def test_bounded_fit_separates_spatial_test_contacts(self):
        src = np.array([[i, j] for i in range(0, 30, 6) for j in range(0, 30, 6)], float)
        xyz = np.column_stack((src, np.zeros(len(src))))
        dst = (src*[1.012, .988])[:, ::-1]+[12_100_000.125, 150.25]
        result = bounded_placement(src, src, dst, xyz)
        self.assertLess(result.error.max(), .15)
        self.assertLess(result.instability, .15)
        self.assertLess(np.linalg.det(result.linear), 0.)
        dst[result.held] += .3
        changed = bounded_placement(src, src, dst, xyz)
        np.testing.assert_array_equal(changed.uv, result.uv)
        self.assertGreater(changed.error.max(), result.error.max())
        dst[result.held] += 2.
        with self.assertRaisesRegex(ValueError, 'contact residual'):
            bounded_placement(src, src, dst, xyz)

    def test_unsupported_extrapolation_fails_closed(self):
        src = np.array([[i, j] for i in range(0, 30, 6) for j in range(0, 30, 6)], float)
        xyz = np.column_stack((src, np.zeros(len(src))))
        with self.assertRaisesRegex(ValueError, 'change in scale'):
            bounded_placement(src, src, src*1.1, xyz)
        with self.assertRaisesRegex(ValueError, 'change in position'):
            bounded_placement(src*20, src, src*1.018, xyz)
        with self.assertRaisesRegex(ValueError, 'spatial support'):
            bounded_placement(src, src, src, xyz*0)

    def test_curved_strip_unrolls_isometrically(self):
        t = np.linspace(-.92, .92, 15)
        x = np.array([[8*np.cos(a), 8*np.sin(a), y] for a in t for y in range(3)])
        quad = np.array([[i, i+3, i+4, i+1] for i in range(len(x)-3) if i % 3 != 2])
        tri = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        original = x.copy()
        chart = flatten(x, tri)
        self.assertEqual(chart.in_band, 1.)
        self.assertLess(chart.initial_in_band, .9)
        self.assertLess(chart.rms, chart.initial_rms*.01)
        np.testing.assert_array_equal(original, x)
        self.assertFalse(intersecting(chart.uv[tri], chart.uv[tri], same=True))

    def test_folded_and_degenerate_rejected(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        with self.assertRaises(ValueError):
            flatten(x, np.array([[0, 1, 2], [2, 0, 3]]))
        with self.assertRaises(ValueError):
            flatten(x[:3], np.array([[0, 0, 1], [0, 1, 2]]))

    def test_reader_coordinates_preserve_fractional_offsets(self):
        x = np.array([[0., 0.], [0., 2.], [4., 2.], [4., 0.]])
        y = x[:, ::-1]+[12123456.125, 325.0625]
        rot, delta = rigid(x, y)
        np.testing.assert_allclose(x @ rot+delta, y, rtol=0., atol=1.e-8)
        self.assertAlmostEqual(abs(np.linalg.det(rot)), 1.)
        with self.assertRaises(ValueError):
            rigid(x*0, y)
        a = y[[0, 1, 2]][None]
        b = y[[0, 2, 3]][None]
        self.assertFalse(intersecting(a, b))
        self.assertTrue(intersecting(a, b, padding=.05))
        self.assertTrue(intersecting(a, a+.001))
        self.assertFalse(intersecting(a, b+5))


if __name__ == '__main__':
    unittest.main()
