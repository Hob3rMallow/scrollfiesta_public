"""Checks for geometric qualification on matched source charts."""

import unittest

import numpy as np
from check_boundary_fit import fraction, metric
from retain_boundary_joins import rollback_groups


class BoundaryTest(unittest.TestCase):
    def test_cut_on_both_edges(self):
        vertices = np.array([[-1, -1, 1], [-1, 1, 1], [0, 1, 2], [-1, 0, 2], [0, 0, 0]], float)
        np.testing.assert_allclose(fraction(vertices, 0), [0.25, 0.75, 1, 2 / 3, 0])

    def test_jacobian(self):
        vertices = np.array([[[0.0, 0, 0], [2.0, 0, 0], [0, 1.0, 0]]] * 3)
        page = vertices[:, :, :2].copy()
        page[1, 1] *= 1.101
        page[2, 2] = [0, 0]
        areas, valid, good = metric(vertices, page)
        np.testing.assert_allclose(areas, 1)
        self.assertEqual(valid.tolist(), [True, True, False])
        self.assertEqual(good.tolist(), [True, False, False])

    def test_revert_whole_groups(self):
        self.assertEqual(
            rollback_groups([0, 0, 1, 2, 3], [4, 4, 4, 5, 6], [1, 2, 3, 9, 11], [2], [2]), {4, 5}
        )
        with self.assertRaisesRegex(ValueError, 'split'):
            rollback_groups([1, 1], [0, 1], [1, 2], [], [])


if __name__ == '__main__':
    unittest.main()
