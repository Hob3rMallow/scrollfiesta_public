import unittest
import numpy as np
from reader_guard import screen, apply_mask


class GuardTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:8, :9]
        self.nodes = np.stack([x+30, y+40, np.full(x.shape, 70)], -1).astype(float)
        self.uv = np.array([[-2, -2], [10, -2], [10, 10], [-2, 10]], float)
        self.vertices = np.column_stack([self.uv+[30, 40], np.full(4, 70)])
        self.faces = np.array([[0, 1, 2], [2, 3, 0]])
        self.valid = np.ones((6, 7), dtype='u1')

    def codes(self):
        return screen(self.nodes, self.vertices, self.uv, self.faces, self.valid)

    def test_flat_clipped_triangles(self):
        self.assertFalse(self.codes().any())

    def test_exact_threshold_and_over(self):
        self.vertices[:, 2] += 4.5
        self.assertFalse(self.codes().any())
        self.vertices[:, 2] += .001
        self.assertTrue((self.codes() == 1).all())

    def test_jump_and_ownership(self):
        self.nodes[3, 4, 2] += 9
        self.assertEqual(self.codes()[2, 2], 3)
        self.assertEqual(self.codes()[1, 3], 3)
        self.assertEqual(self.codes()[1, 2], 0)

    def test_jump_only_with_opposite_offsets(self):
        self.nodes[3, 3, 2] -= 3
        self.nodes[3, 4, 2] += 3
        self.assertEqual(self.codes()[2, 2], 2)

    def test_inactive_and_missing(self):
        self.nodes[0, 0, :] = np.nan
        self.assertEqual(self.codes()[0, 0], 4)
        self.valid[0, 0] = 0
        self.assertEqual(self.codes()[0, 0], 0)

    def test_invalid_mesh(self):
        self.faces[0, 1] = -1
        with self.assertRaises(ValueError):
            self.codes()

    def test_no_material_synthesized(self):
        self.valid[2, 2] = 0
        self.nodes[4, 4, 2] += 9
        flags = self.codes()
        d = np.full((21, 6, 7), 45)
        m, c = apply_mask(self.valid, flags, d)
        self.assertEqual(m[2, 2], 0)
        self.assertTrue((d == 45).all())
        self.assertTrue((c[:, flags != 0] == 0).all())
        self.assertTrue((c[:, flags == 0] == 45).all())


if __name__ == '__main__':
    unittest.main()
