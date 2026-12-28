"""Conservative ordering, collision handling and all-pixel replay."""

import json
import unittest
from unittest.mock import patch

import check_scroll_comparison as qa
import numpy as np
import recover_scroll_comparison as rec
import scroll_comparison as sc
import scroll_comparison_insert as insert


class TestInsertion(unittest.TestCase):
    def test_strict_coverage_target_cannot_average_away_a_gap(self):
        rows = [
            {'row': i + 1, 'width': 10, 'surface': n, 'base': n - 1, 'added': 1}
            for i, n in enumerate([53, 100])
        ]
        report = {
            'height': 10,
            'width': 20,
            'verification': {'source_pixels': 153},
            'recovery': {'coverage': {'rows': rows, 'native_row_width': 10, 'native_height': 10}},
        }
        score = qa.coverage_target(report, 2, 53)
        self.assertEqual(score['additional_pixels_required'], 1)
        self.assertFalse(score['passed'])
        self.assertTrue(qa.coverage_target(report, 2, 52)['passed'])

    def test_evidence_is_rechecked_after_placement(self):
        main = [sc.Piece(i, [0, 0, 2, 2], 4, x=x, y=4) for i, x in enumerate((1, 6, 10, 28, 31))]
        p = sc.Piece(8, [30, 0, 32, 2], 4)
        profiles = {r.id: np.array([[0, 0], [2, 2]]) for r in main + [p]}
        votes = {8: [(q.id, 1 if q.x < 20 else -1, 0.0, 10) for q in main]}
        selected, _ = insert.add_tray(main, [p], profiles, votes, 40, 30, 4, 1)
        self.assertEqual(len(selected), 1)
        self.assertEqual((p.x, p.y), (19, 4))
        self.assertEqual(len(insert.confirm(main, selected, votes, 40, 1)), 1)
        self.assertIsNone(insert.crossing_intervals(p, votes[8][:4], {q.id: q for q in main}, 40, 1))
        votes[8].append((9, 1, 0.0, 12))
        main.append(sc.Piece(9, [0, 0, 2, 2], 4, x=24))
        self.assertFalse(insert.confirm(main, selected, votes, 40, 1))

    def test_tinted_pixels_are_excluded_and_target_strict(self):
        base = {'height': 10, 'width': 12, 'verification': {'source_pixels': 52, 'tinted_hole_pixels': 6}}
        p = sc.Piece(0, [0, 0, 2, 1], 2, x=9)
        columns = np.array([6] * 2 + [5] * 8 + [0, 0])
        got = rec.coverage(base, [sc.asdict(p)], {0: np.ones((1, 2))}, columns, 10)['rows']
        self.assertEqual((got[0]['surface'], got[0]['missing_to_exceed_53']), (53, 1))
        self.assertEqual((got[1]['width'], got[1]['surface']), (2, 1))

    def test_rotated_addition_tiles_and_readback(self):
        with sc.selftest_scratch.scratch('compare_added') as root:
            ledger = root / 'ledger.json'
            ledger.write_text(json.dumps({'piece_list': [[0, 1, 0, 1, 1, 1, 0], [1, 4, 0, 2, 4, 4, 1]]}))
            image = np.zeros((518, 523, 3), 'u1')
            image[3, 3] = 240
            base = root / 'base.tif'
            digest = sc.write_pyramid(
                base, root / 'preview.png', image.shape[:2], sc.overview_tiles(image), root, {}
            )
            report = {
                'schema': 'scroll-comparison-v1',
                'sheet': 'demo',
                'ledger': str(ledger),
                'tiff': 'base.tif',
                'pieces': [{'id': 0}],
                'tray_pieces_excluded': 1,
                'tray_area_vox2': 4,
                'order': {'scan_mid_y': 511},
                'base_sha256': 'test',
                'source': 'ink',
                'width': 523,
                'height': 518,
                'gap': 1,
                'levels': [0, 1],
                'voxel_um': 1,
                'verification': {
                    'source_pixels': 1,
                    'verified_pixels': 1,
                    'tinted_hole_pixels': 0,
                    'native_rgb_tile_sha256': digest,
                },
            }
            manifest = base.with_suffix('.json')
            manifest.write_text(json.dumps(report))
            p = sc.Piece(1, [1, 0, 4, 2], 4, 'rot180', x=511, y=511, votes=52, agreement=1.0, samples=21)
            row = dict(**sc.asdict(p), anchor=510, span=50)
            codes = np.array([[1, 0, 500], [0, 0x3C01, 122]], '<u2')
            native = np.pad(codes > 0, ((0, 0), (1, 0)))
            key = insert.mask_hash(codes)
            columns = np.zeros(report['width'], 'i8')
            columns[3] = 1
            target = root / 'new.tif'
            with patch.object(rec.tray, 'predictor', return_value=lambda *args: codes):
                result = rec.publish(manifest, target, root, ([row], {}, columns, {'1': key}), workspace=root)
            with patch.object(insert, 'source_masks', return_value=native):
                check = qa.replay_recovery(result, target, sc.read(ledger), rec.sha(ledger), root)
            self.assertEqual(check['checked_added_pixels'], 4)
            self.assertGreaterEqual(check['checked_tiles'], 3)
            with self.assertRaisesRegex(ValueError, 'Overlap'):
                list(rec.composite(base, report, [dict(row, x=2, y=3)], {1: np.ones_like(codes)}))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                rec.validate(report, sc.read(ledger), [row, row])
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                rec.maps(report, [row], {'1': 'wrong'}, root)


if __name__ == '__main__':
    unittest.main()
