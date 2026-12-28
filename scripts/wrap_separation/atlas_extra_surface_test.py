"""Synthetic controls for extracting detached Atlas observations in Z,Y,X order."""
import unittest

import numpy as np

from atlas_extra_surface import _height, extract, observations


class ExtraSurface(unittest.TestCase):
    def test_thin_trace_skips_empty_sampling_origins(self):
        mask = np.zeros((20,)*3, bool)
        mask[8, 3:6, 3:16] = True
        self.assertEqual([len(extract(mask, phase=i).faces) for i in range(4)], [12, 10, 0, 0])
        with self.assertRaises(ValueError):
            extract(mask, phase=4)

    def test_observation_exclusions(self):
        shape = (31, 31, 31)
        original = np.zeros(shape, bool)
        candidate = np.ones(shape, bool)
        flags = np.full(shape, 12, 'u1')
        ct = np.ones(shape, 'u1')
        source = np.ones(shape, 'u1')
        cuts = np.zeros(shape, bool)
        original[10, 10, 10] = True
        flags[20, 20, 20] = 1
        flags[16, 8, 11] = 4
        source[16, 8, 12:14] = [0, 2]
        ct[16, 8, 14] = 0
        cuts[16, 8, 15] = True
        candidate[16, 8, 16] = False
        expected = np.zeros(shape, bool)
        expected[6:-6, 6:-6, 6:-6] = True
        expected[8:13, 8:13, 8:13] = False
        expected[17:24, 17:24, 17:24] = False
        expected[16, 8, [11, 12, 14, 15, 16]] = False
        np.testing.assert_array_equal(observations(original, candidate, flags, ct, source, cuts), expected)
        with self.assertRaises(ValueError):
            observations(original, candidate, flags, ct[1:], source, cuts)
        with self.assertRaises(TypeError):
            observations(original, candidate, flags, ct, source, cuts.astype('u1'))

    def test_parallel_sheets_with_reused_uv_in_all_axes(self):
        mask = np.zeros((24, 24, 24), bool)
        mask[7:9, 6:17, 6:17] = True
        mask[13:15, 6:17, 6:17] = True
        for axis in range(3):
            with self.subTest(axis=axis):
                surface = extract(mask.swapaxes(0, axis))
                f = surface.faces
                self.assertEqual(len(f), 100)
                labels = surface.trace[f]
                self.assertTrue(np.all(labels == labels[:, :1]))
                self.assertEqual(len(np.unique(labels)), 2)
                self.assertEqual(len(np.unique(surface.uv, axis=0)), 36)
                z = surface.vertices[:, axis]
                np.testing.assert_array_equal(np.unique(z), [7.5, 13.5])
                self.assertTrue(np.all(z[f] == z[f[:, :1]]))
                a, b, c = surface.vertices[f].transpose(1, 0, 2)
                np.testing.assert_array_equal(np.cross(b-a, c-a)[:, axis], 4)
                a, b, c = surface.uv[f].transpose(1, 0, 2)
                x, y = b-a, c-a
                np.testing.assert_array_equal(x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0], 4)

    def test_multiple_intervals_and_thick_rays_have_no_height(self):
        points = np.array([[i, 0, 0] for i in (0, 1, 4, 5)] +
                          [[i, 1, 0] for i in range(7)] +
                          [[i, 2, 0] for i in range(6)])
        height, _, _, _ = _height(points, 0)
        np.testing.assert_array_equal(height, [[np.nan, np.nan, 2.5]])

    def test_missing_interior_pixel_invalidates_whole_footprint(self):
        mask = np.zeros((24, 24, 24), bool)
        mask[10, 6:17, 6:17] = True
        mask[10, 11, 11] = False
        s = extract(mask)
        self.assertEqual(len(s.faces), 48)
        corners = s.vertices[s.faces, 1:]
        self.assertTrue(np.all(((corners.min(axis=1) > 11) | (corners.max(axis=1) < 11)).any(axis=1)))

    def test_empty_and_insufficient_support(self):
        mask = np.zeros((12, 12, 12), bool)
        self.assertEqual(extract(mask).vertices.shape, (0, 3))
        mask[5, 3:6, 3:6] = True
        self.assertEqual(extract(mask).faces.shape, (0, 3))
        self.assertEqual(len(extract(mask, min_quads=1).faces), 2)
        with self.assertRaises(ValueError):
            extract(mask.astype('u1'))


if __name__ == '__main__':
    unittest.main()
