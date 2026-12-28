"""Controls for subpixel registration and depth comparisons on existing CT."""
import unittest

import numpy as np

import scroll_patch_registration as reg


class RegistrationTest(unittest.TestCase):
    def test_grid_uses_pixel_centers_with_no_support_beyond_source(self):
        field = np.zeros((2, 2, 2))
        matrix = [[1, 0, 1200001], [0, 1, 21]]
        actual = reg.raster((4, 5), matrix, (1200000, 20), field, 48, (2, 3))
        expected = np.full((4, 5), -1)
        expected[1:3, 1:4] = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(actual, expected)

    def test_quarter_turn_and_local_translation(self):
        field = np.zeros((2, 2, 2))
        matrix = [[0, -1, 2], [1, 0, 0]]
        arr = reg.raster((3, 2), matrix, (0, 0), field, 48, (2, 3))
        np.testing.assert_array_equal(arr, [[3, 0], [4, 1], [5, 2]])
        field[:, :, 0] = 1
        shifted = reg.raster((3, 2), matrix, (0, 0), field, 48, (2, 3))
        np.testing.assert_array_equal(shifted, [[0, -1], [1, -1], [2, -1]])

    def test_smooth_displacements_reduce_error_on_unseen_points(self):
        xy = np.indices((9, 9)).reshape(2, -1).T.astype(float) * 24
        residual = .03 * (xy - 96)
        train = np.arange(len(xy)) % 5 != 1
        field = reg.grid_fit(xy[train], residual[train], (192, 192))
        got = reg.inverse(xy[~train], np.eye(2, 3), (0, 0), field, 48)
        self.assertLess(np.mean(abs(got - xy[~train] - residual[~train])), .6)
        self.assertLessEqual(reg.corner_bound(field, 48), .0850001)

    def test_extreme_observations_stay_bounded(self):
        xy = np.array([[0., 0], [48, 0], [0, 48], [48, 48]])
        v = reg.grid_fit(xy, -xy*2, (48, 48))
        self.assertAlmostEqual(reg.corner_bound(v, 48), .085)
        with self.assertRaises(ValueError):
            reg.raster((2, 3), np.eye(2, 3), (0, 0), v*2, 48, (2, 3))
        with self.assertRaises(ValueError):
            reg.check_rigid([[1, 0, 0], [.1, 1, 0]])

    def test_bounded_long_seam_does_not_shrink_around_outlier(self):
        xy = np.indices((9, 19)).reshape(2, -1).T.astype(float) * 24
        residual = np.column_stack([.06*(xy[:, 1]-216), .015*(xy[:, 0]-96)])
        train = np.arange(len(xy)) % 5 != 1
        noisy = residual.copy()
        noisy[0] += [55, -25]
        field = reg.constrained_grid_fit(xy[train], noisy[train], (432, 192))
        mapped = reg.inverse(xy[~train], np.eye(2, 3), (0, 0), field, 48)
        err = np.linalg.norm(mapped - xy[~train] - residual[~train], axis=1)
        self.assertLess(np.median(err), .25)
        self.assertLessEqual(reg.corner_bound(field, 48), .0850001)
        early = reg.constrained_grid_fit(xy, xy*1.5, (432, 192), iterations=1)
        self.assertLessEqual(reg.corner_bound(early, 48), .0850001)
        with self.assertRaises(ValueError):
            reg.constrained_grid_fit(xy, residual, (432, 192), iterations=0)

    def test_depth_screen_ignores_missing_stacks_and_checks_reverse(self):
        t = np.arange(21, dtype=np.uint8)
        src = np.array([t, t, t*0, t])
        dst = np.array([t, t[::-1], t, t*0])
        good, score, reverse = reg.compare_profiles(src, dst)
        np.testing.assert_array_equal(good, [True, True, False, False])
        np.testing.assert_allclose(score, [1, -1])
        np.testing.assert_allclose(reverse, [-1, 1])
        with self.assertRaises(ValueError):
            reg.compare_profiles(src, dst[:, :19])


if __name__ == '__main__':
    unittest.main()
