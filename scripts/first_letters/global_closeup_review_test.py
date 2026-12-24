"""Regression checks for PHerc0358 Global 3's last line and mixed small-chart trays."""
import unittest

import numpy as np

from global_closeup_review import classify, pack


class ReviewTests(unittest.TestCase):
    @staticmethod
    def row(i, x, y, size, n):
        return dict(group=i, frame=1, x0=400, y0=200, du=x-400, dv=y-200,
                    width=size+1, height=size+1, retained=n, bridge=0)

    @staticmethod
    def ledger(total):
        return dict(main_pieces=1, compact_width=2048, max_line_pixels=2048*2048,
                    params=dict(piece_gap_vox=48, line_gap_vox=96), margin=96,
                    piece_list=[[0, 500, 0, 500, 250000, 250000., 0], [532, 580, 0, 81, total, float(total), 1]],
                    line_list=[[96, 500, 0], [692, 81, 1]],
                    fragment_list=[[0, 0, 0, 500, 0, 500, 0], [1, 1, 532, 580, 0, 81, 0]],
                    tray_area_vox2=total, covered_px=250000+total)

    def test_single_triangle_and_square_are_archived(self):
        mask = np.zeros((81, 48), np.uint8)
        mask[0:4, :4] = np.tri(4)
        mask[9:13, :4] = 1
        source = self.ledger(26)
        groups = [self.row(0, 532, 0, 4, 10), self.row(1, 532, 9, 4, 16)]
        census = list(classify(1, source["piece_list"][1], groups, [1, 2], mask, 1024))
        reader, mapping = pack(source, census)
        self.assertFalse(mapping)
        self.assertEqual(reader["lines"], 1)
        self.assertEqual(reader["covered_px"], 250000)
        self.assertEqual(reader["review_selection"]["archived_pixels"], 26)
        self.assertEqual(source["covered_px"], 250026)
        self.assertEqual(int(mask.sum()), 26)

    def test_filter_individual_groups_with_identical_x_range(self):
        mask = np.zeros((81, 48), np.uint8)
        mask[0:32, :32] = 1
        mask[37:69, :32] = 1
        mask[73:77, 0:4] = np.tri(4)
        mask[73:81, 10:18] = 1
        groups = [self.row(0, 532, 0, 32, 1024), self.row(1, 532, 37, 32, 1024),
                  self.row(2, 532, 73, 4, 10), self.row(3, 542, 73, 8, 64)]
        source = self.ledger(int(mask.sum()))
        census = list(classify(1, source["piece_list"][1], groups, [130, 148, 1, 4], mask, 1024))
        result, lookup = pack(source, census)
        self.assertEqual(result["piece_list"][0], source["piece_list"][0])
        self.assertEqual(result["fragment_list"][0], source["fragment_list"][0])
        self.assertEqual(result["fragment_list"][1:], [[1, 1, 532, 564, 0, 32, 0], [2, 1, 532, 564, 37, 69, 80]])
        self.assertEqual([row["group"] for row in lookup], [0, 1])
        self.assertEqual(result["tray_area_vox2"], 2048)
        self.assertEqual(result["review_selection"]["archived_pixels"], 74)
        self.assertEqual(result["review_selection"]["groups"], dict(selected=2, one_or_two_faces=1, below_minimum=1))
        with self.assertRaises(ValueError):
            pack(source, census + census[:1])
        with self.assertRaises(ValueError):
            list(classify(1, source["piece_list"][1], groups[:-1], [130, 148, 1, 4], mask, 1024))

    def test_large_two_face_primitive_does_not_qualify(self):
        mask = np.ones((32, 32), np.uint8)
        source = self.ledger(1024)
        census = list(classify(1, [532,564,0,32,1024,1024.,1],
                               [self.row(0,532,0,32,1024)], [2], mask, 1024))
        reader, _ = pack(source, census)
        self.assertEqual(reader["tray_pieces"], 0)


if __name__ == "__main__":
    unittest.main()
