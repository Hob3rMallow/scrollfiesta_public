"""Offline checks for supplementary reader columns after native hole fill."""
import unittest

import numpy as np

from sheet_trail_cracks import Scan, brackets, close_cracks, measured_faces, oriented


class Plane:
    def columns(self, points, normals, depth=None):
        d = np.arange(-10, 11) if depth is None else np.asarray(depth)
        z = points[:, 2:3] - 30 + normals[:, 2:3] * d
        return (30 + 110 * np.exp(-np.square(z / 2))).astype('f4')


class CrackTests(unittest.TestCase):
    def setUp(self):
        self.scan = Plane()
        y, x = np.indices((9, 11))
        self.grade = np.full(y.shape, 5, 'u1')
        self.grade[4, 5:7] = 0
        self.flags = np.zeros_like(self.grade)
        self.mark = np.zeros_like(self.grade)
        self.withheld = np.zeros_like(self.grade, bool)
        self.pn = np.zeros((*y.shape, 2, 3), 'f4')
        self.pn[:, :, 0] = np.stack((10 + x, 20 + y, np.full_like(x, 30)), axis=-1)
        self.pn[:, :, 1, 2] = 1
        self.full = self.pn.copy()
        self.surface = np.zeros_like(self.pn)
        self.ct = self.scan.columns(self.pn[:, :, 0].reshape(-1, 3),
                                    self.pn[:, :, 1].reshape(-1, 3)).astype('u1').reshape(9, 11, 21)
        self.ct[self.grade == 0] = 0
        self.pn[self.grade == 0] = 0

    def solve(self):
        return close_cracks(self.scan, self.ct, self.grade, self.flags, self.pn,
                            self.mark, self.surface, self.withheld)

    def test_recovery_preserves_existing_addresses(self):
        inputs = (self.grade, self.ct, self.pn)
        original = [a.copy() for a in inputs]
        data, stats = self.solve()
        self.assertEqual(stats['added'], 2)
        np.testing.assert_array_equal(data['index'], [49, 50])
        np.testing.assert_allclose(data['point'], self.full[4, 5:7, 0])
        np.testing.assert_array_equal(data['z'], self.ct[3, 5:7])
        for a, b in zip(inputs, original):
            np.testing.assert_array_equal(a, b)

    def test_ownership_and_withholding(self):
        self.flags[4, 5] = 1
        self.withheld[4, 6] = True
        self.assertEqual(self.solve()[1]['added'], 0)
        self.mark[4, 5:7] = 2
        self.surface[4, 5:7] = self.full[4, 5:7]
        data, stats = self.solve()
        self.assertEqual(stats['retained_face'], 1)
        np.testing.assert_array_equal(data['index'], [50])

    def test_shared_depth_cannot_anchor_or_witness(self):
        self.grade[self.grade > 0] = 4
        self.mark[4, 5:7] = 5
        self.surface[4, 5:7] = self.full[4, 5:7]
        self.assertEqual(self.solve()[1]['added'], 0)

    def test_reject_flat_or_nonreproducible_profiles(self):
        original = self.ct.copy()
        self.ct[self.grade > 0] = 50
        self.assertEqual(self.solve()[1]['added'], 0)
        self.ct[:] = original
        self.ct[self.grade > 0] += 8
        self.assertEqual(self.solve()[1]['added'], 0)

    def test_reject_reversed_triangles_including_diagonal(self):
        dest = np.array([49])
        self.assertTrue(oriented(self.full, dest)[0])
        self.full[5, 6, 0] = [15.25, 23.75, 30]
        self.assertFalse(oriented(self.full, dest)[0])

    def test_measured_face_uses_existing_orientation_and_vetoes_conflicts(self):
        self.mark[4, 5:7] = 3
        self.surface[4, 5:7] = self.full[4, 5:7]
        self.surface[4, 6, 0, 2] += 4
        veto = measured_faces(self.grade, self.pn, self.mark, self.surface, self.withheld,
                              np.array([4, 4]), np.array([5, 6]), self.full[4, 5:7, 0],
                              -self.full[4, 5:7, 1])
        np.testing.assert_array_equal(np.flatnonzero(veto), [50])
        self.flags[veto] = 1
        data, stats = self.solve()
        self.assertEqual(stats['measured_face'], 1)
        np.testing.assert_array_equal(data['index'], [49])
        np.testing.assert_allclose(data['normal'], [[0, 0, 1]])

    def test_brackets_stop_at_boundaries_and_rejections(self):
        mask = np.zeros((2, 10), bool)
        mask[0, [0, 7]] = True
        mask[1, 1] = True
        blocked = np.zeros_like(mask)
        self.assertFalse(len(brackets(mask, blocked, 5)))
        np.testing.assert_array_equal(brackets(mask, blocked, 6), [[0, 7, 7, 1]])
        blocked[0, 3] = True
        self.assertFalse(len(brackets(mask, blocked, 6)))

    def transition(self, step=1.7):
        # A retained triangle (2) ends one cell before the original reader (5).
        # Its centre is continuous with the fill, too deep for the other side.
        self.grade[4, 4] = 2
        self.grade[4, 6] = 5
        self.mark[4, 5] = 2
        self.surface[4, 5] = self.full[4, 5]
        self.pn[4, 6] = self.full[4, 6]
        self.pn[4, 6, 0, 2] += step
        self.ct[4, 6] = self.scan.columns(*self.pn[4, 6, :, None, :])[0]

    def test_refit_uses_both_original_stacks_and_native_depth_order(self):
        self.transition()
        old = self.pn.copy()
        data, report = self.solve()
        self.assertEqual(report['refitted'], 1)
        self.assertEqual(report['added'], 1)
        self.assertEqual((data['left'][0], data['index'][0], data['right'][0]), (48, 49, 50))
        self.assertEqual(data['direct'][0], 0)
        self.assertAlmostEqual(float(data['refit_vox'][0]), .85, places=5)
        np.testing.assert_allclose(data['point'], [[15., 24., 30.85]])
        np.testing.assert_array_equal(data['z'], self.scan.columns(
            data['point'], data['normal']).astype('u1'))
        np.testing.assert_array_equal(self.pn, old)

    def test_do_not_move_a_passing_face(self):
        self.transition(step=1.3)
        data, report = self.solve()
        self.assertEqual(report['refitted'], 0)
        np.testing.assert_array_equal(data['point'], self.full[4, 5:6, 0])
        self.assertEqual(data['direct'][0], 2)

    def test_refit_rejects_contested_ineligible_or_displaced_surfaces(self):
        self.transition()
        for arr, index, value in (
            (self.flags, (4, 5), 1), (self.withheld, (4, 5), True),
            (self.mark, (4, 5), 5), (self.mark, (4, 5), 4),
            (self.grade, (4, 4), 3), (self.grade, (4, 6), 4),
            (self.grade, (3, 5), 2),  # competing axis
            (self.ct, (4, 6, 0), 255), (self.pn, (4, 6, 0, 2), 34.),
        ):
            with self.subTest(index=index, value=value):
                before = arr[index]
                arr[index] = value
                self.assertEqual(self.solve()[1]['added'], 0)
                arr[index] = before

    def test_refit_requires_two_independent_common_plane_checks(self):
        self.transition()
        sample = self.scan.columns
        def missing_side(points, normals, depth=None):
            data = sample(points, normals, depth)
            # The midpoint and witnesses are good, only one projected ray is absent.
            data[(points[:, 0] == 14) & (abs(points[:, 2]-30.85) < .01)] = np.nan
            return data
        self.scan.columns = missing_side
        self.assertEqual(self.solve()[1]['added'], 0)

    def test_scan_interpolates_verified_halo_only(self):
        scan = Scan.__new__(Scan)
        scan.shape = np.array([128, 128, 256])
        ramp = np.broadcast_to(np.arange(128, dtype='u1'), (128, 128, 128))
        scan.chunk = lambda z, y, x: ramp if x == 0 else ramp + 128
        points = np.array([[2, 3, 127.5], [2, 3, 121.25], [2, 3, -1]], 'f4')
        np.testing.assert_allclose(scan.sample(points), [127.5, 121.25, np.nan])
        scan.chunk = lambda z, y, x: ramp if x == 0 else None
        np.testing.assert_allclose(scan.sample(points), [np.nan, 121.25, np.nan])


if __name__ == '__main__':
    unittest.main()
