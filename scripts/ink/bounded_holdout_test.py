import unittest
import numpy as np
from bounded_holdout import Proximity
import proximity_cache as PC


class BoundedHoldoutTests(unittest.TestCase):
    def test_strict_radius_and_float64_boundary(self):
        points = np.array([[0, 0, 0], [np.nextafter(20., 0.), 0, 0],
                           [20., 0, 0], [np.nextafter(20., 21.), 0, 0],
                           [80, 0, 0]], np.float64)
        result = Proximity(np.zeros((1, 3)), 20, workers=1).distances(points)
        np.testing.assert_array_equal(result < 20, [True, True, False, False, False])
        self.assertEqual(result.dtype, np.float64)

    def test_exact_decisions_match_broader_query(self):
        rng = np.random.default_rng(121)
        surface = rng.uniform(0, 1000, (1000, 3)).astype(np.float32)
        points = np.concatenate([surface[:300] + rng.uniform(-25, 25, (300, 3)),
                                 rng.uniform(-100, 1100, (3000, 3))])
        old = PC.Proximity(surface, 20, workers=1)
        new = Proximity(surface, 20, workers=1)
        a, b = old.distances(points), new.distances(points)
        np.testing.assert_array_equal(a < 20, b < 20)
        np.testing.assert_array_equal(a[a < 20], b[a < 20])
        self.assertNotEqual(old.identity, new.identity)

    def test_bounds_do_not_round_a_near_float64_point_outside(self):
        surface = np.array([[4090.000244140625, 0, 0]], np.float32)
        point = surface.astype(np.float64) + [20 - 1e-7, 0, 0]
        self.assertLess(Proximity(surface, 20, workers=1).distances(point)[0], 20)


if __name__ == '__main__':
    unittest.main()
