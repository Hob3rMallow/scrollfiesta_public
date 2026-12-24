"""Unsampled geometry survives selection without adding a crop to the reader."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from global_closeup_review import classify, digest, inventory, pack


class UnsampledReview(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.display = Path(tmp.name)/"display"
        self.directory = self.display/"result"
        self.directory.mkdir(parents=True)
        src = Path(tmp.name)/"atlas"/"result"
        src.mkdir(parents=True)
        ids = src/"global_surface_component.i32"
        np.array([0, 0, 0, 1, 1, 1, 2], dtype="<i4").tofile(ids)
        np.arange(3, dtype="<i4").tofile(self.directory/"component_group.i32")
        self.cert = dict(contract=dict(source=str(src.parent), inputs={ids.name: digest(ids)}),
                         stats=dict(total=251024, groups=3, faces=7, unsampled_faces=1))
        self.ledger = dict(main_pieces=1, compact_width=2048, max_line_pixels=2048**2,
                           params=dict(piece_gap_vox=48, line_gap_vox=96), margin=96,
                           piece_list=[[0, 500, 0, 500, 250000, 250000., 0],
                                       [532, 564, 0, 32, 1024, 1024., 1]],
                           line_list=[[96, 500, 0], [692, 32, 1]],
                           fragment_list=[[0, 0, 0, 500, 0, 500, 0], [1, 1, 532, 564, 0, 32, 0]],
                           tray_area_vox2=1024, covered_px=251024)
        self.mask = np.ones((32, 32), np.uint8)
        self.groups = [
            dict(group=0, frame=0, x0=0, y0=0, du=0, dv=0, width=500, height=500, retained=250000, bridge=0),
            dict(group=1, frame=1, x0=200, y0=0, du=332, dv=0, width=32, height=32, retained=1024, bridge=0),
            dict(group=2, frame=1, x0=200, y0=0, du=332, dv=36, width=3, height=3, retained=0, bridge=0)]

    def census(self):
        with (self.directory/"translations.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(self.groups[0]))
            writer.writeheader()
            writer.writerows(self.groups)
        (self.directory/"frames.csv").write_text(
            "frame,x0,width,height,retained_pixels,bridge_pixels\n"
            "0,0,500,500,250000,0\n1,532,32,39,1024,0\n")
        self.cert["files"] = {p.name: digest(p) for p in self.directory.iterdir()}
        (self.display/"connected.json").write_text(json.dumps(self.cert))
        return inventory(self.display, self.ledger, lambda _: self.mask)

    def test_between_centres_outside_tight_crop(self):
        selected, excluded = self.census()
        self.assertEqual(excluded, dict(group=2, frame=1, source=[532,535,36,39],
                                        faces=1, pixels=0, reason="unsampled"))
        result, mapping = pack(self.ledger, [selected, excluded])
        self.assertEqual([r["group"] for r in mapping], [1])
        self.assertEqual(result["covered_px"], 251024)
        self.assertEqual(result["review_selection"]["archived_pixels"], 0)
        self.assertEqual(int(self.mask.sum()), 1024)

    def test_zero_needs_matching_face_receipt(self):
        del self.cert["stats"]["unsampled_faces"]
        with self.assertRaisesRegex(ValueError, "Unsampled face count"):
            self.census()
        self.cert["stats"]["unsampled_faces"] = 2
        with self.assertRaisesRegex(ValueError, "Unsampled face count"):
            self.census()

    def test_sample_even_after_neighbour_consumed(self):
        self.groups[2]["dv"] = 31
        with self.assertRaisesRegex(ValueError, "Sample in unsampled"):
            self.census()
        self.assertTrue(self.mask.all())

    def test_wrong_frame_extent(self):
        self.groups[2]["dv"] = 37
        with self.assertRaisesRegex(ValueError, "outside frame"):
            self.census()

    def test_no_implicit_permission(self):
        with self.assertRaisesRegex(ValueError, "Unverified unsampled"):
            list(classify(1, self.ledger["piece_list"][1], self.groups[1:],
                          [3,3,1], self.mask, 1024))

    def test_missing_real_pixels_remain_an_error(self):
        self.groups[1]["retained"] -= 1
        with self.assertRaisesRegex(ValueError, "Wrong mask"):
            self.census()
        self.groups[1].update(retained=1025, bridge=-1)
        with self.assertRaisesRegex(ValueError, "Invalid group"):
            self.census()


if __name__ == "__main__":
    unittest.main()
