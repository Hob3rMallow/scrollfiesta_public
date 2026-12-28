"""Exercise aligned, fixed-size crop proposals on chart bounding boxes."""
import unittest

from check_lateral_coverage import check


class LateralCoverage(unittest.TestCase):
    job = dict(chunk_size=128, box_zyx=[128, 640, 128, 640, 256, 768],
               shape=[768, 1024, 1024])

    def test_end_faces_do_not_move_a_clean_box(self):
        report = check(self.job, [[128, 180, 300]], [[640, 600, 700]])
        self.assertFalse(report['crop_risk'])
        self.assertIsNone(report['proposal'])

    def test_recentre_y_preserving_x_and_z(self):
        report = check(self.job, [[128, 420, 300]], [[640, 640.01, 720]])
        self.assertTrue(report['crop_risk'])
        self.assertEqual(report['contacts']['Y'], {'low': 0, 'high': 1})
        plan = report['proposal']
        self.assertEqual(plan['shift_chunks_zyx'], [0, 1, 0])
        self.assertEqual(plan['target_bbox_l0_zyx'], [128, 640, 256, 768, 256, 768])
        self.assertEqual(plan['bbox_l0_zyx'], [0, 768, 128, 896, 128, 896])
        self.assertEqual(plan['centre_zyx'], [384, 512, 512])

    def test_negative_x(self):
        report = check(self.job, [[128, 220, 259]], [[640, 500, 520]])
        self.assertEqual(report['proposal']['shift_chunks_zyx'], [0, 0, -1])

    def test_no_translation_can_retain_both_sides(self):
        report = check(self.job, [[128, 129, 270]], [[640, 640, 500]])
        self.assertEqual(report['unresolved_axes'], ['Y'])
        self.assertIsNone(report['proposal'])

    def test_empty_mismatched_and_invalid(self):
        for low, high in [([], []), ([[130, 0, 280]], [[600, 601, 710]]),
                          ([[130, 500, 300]], [[600, float('nan'), 700]])]:
            with self.assertRaises(ValueError):
                check(self.job, low, high)


if __name__ == '__main__':
    unittest.main()
