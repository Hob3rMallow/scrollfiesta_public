"""Exercise the reader-to-panorama path on small, known surfaces."""
import json
import struct
import unittest

import numpy as np
from scipy import ndimage
import tifffile

import scroll_comparison as sc
import check_scroll_comparison as qa
import scroll_comparison_tray as tray
from scroll_comparison_layout import incident_samples
import selftest_scratch as st


class ScrollComparisonTest(unittest.TestCase):
    def test_unused_vertices_never_vote(self):
        faces = np.array([[0, 1, 4], [1, 4, 6]], dtype=np.int32)
        np.testing.assert_array_equal(incident_samples(9, faces, 2), [True, False, True, True, False])
        with self.assertRaisesRegex(ValueError, 'Face index'):
            incident_samples(6, faces, 2)

    def test_tray_plate_requires_unique_masked_candidates(self):
        with st.scratch('scroll_candidates') as root:
            csv = root/'pieces.csv'
            ledger = dict(piece_list=[[0, 2, 1, 3, 3, 3, 0], [4, 6, 2, 4, 3, 3, 1]])
            for ids in ('0', '1\n1', '-1'):
                csv.write_text('piece\n'+ids+'\n')
                with self.assertRaises(ValueError):
                    list(tray.source_rows(ledger, csv))
            csv.write_text('piece\n1\n')
            rows = list(tray.source_rows(ledger, csv))
            self.assertEqual(rows, [(1, (4, 2, 6, 4), 3)])
            report = dict(sheet='Fixture', levels=(.25, .75))
            target = root/'tray.png'
            codes = np.array([0, 1, 1, 0], '<u2')
            codes.tofile(root/'1.bin')
            with self.assertRaisesRegex(ValueError, 'Invalid code map'):
                tray.atlas(report, rows, root, target, width=1600)
            self.assertFalse(target.exists())
            codes[-1] = 0x3c01
            codes.tofile(root/'1.bin')
            tray.atlas(report, rows, root, target, width=1600)
            self.assertTrue(target.exists())

    def test_ray_votes_overrule_a_noisy_prior_and_have_a_fallback(self):
        # Ribbon claims inner, outer, middle. Both radius and the axis move with Z.
        pieces = [sc.Piece(i, (i*100, 0, i*100+80, 512), 40000) for i in range(3)]
        axis = np.array([[0, 2000, 2000], [512, 2048, 2000]])
        uv, points = [], []
        for i, radius in enumerate([300, 500, 400]):
            for j in range(48):
                for z in (2, 5, 210, 217, 412, 425):
                    a = 2*np.pi*(j+.25)/96
                    r = radius + z*.21 + 90*np.sin(a*3)
                    if j == 4 and i == 0:
                        r += 500
                    uv.append((i*100+j, z))
                    points.append((z, 2000+z*48/512+r*np.sin(a), 2000+r*np.cos(a)))
        stats = sc.order_pieces(pieces, np.array(uv, float), np.array(points), axis)
        self.assertEqual([p.id for p in sorted(pieces, key=lambda p: p.score)], [1, 2, 0])
        self.assertGreater(stats['fitted_agreement'], stats['ribbon_agreement'])
        self.assertLess(stats['fitted_agreement'], 1)
        stats = sc.order_pieces(pieces, np.array(uv[:3], float), np.array(points[:3]), axis)
        self.assertEqual(stats['ray_pairs'], 0)
        self.assertTrue(pieces[0].score < pieces[1].score < pieces[2].score)
        self.assertIsNone(pieces[1].agreement)

    def test_silhouettes_interlock_but_keep_a_gap(self):
        a = np.arange(24)[None, :] <= np.arange(24)[:, None]
        b = np.fliplr(np.flipud(a))
        profiles = {0: sc.outline(a), 1: sc.outline(b)}
        pieces = [sc.Piece(i, (0, 0, 24, 24), int(m.sum()), top=-12) for i, m in enumerate((a, b))]
        width, height, origin = sc.pack(pieces, profiles, 24, 2)
        self.assertEqual((height, origin), (24, 12))
        self.assertLess(width, 48)
        canvas = np.zeros((24, width), bool)
        for p, m in zip(pieces, (a, b)):
            padded = ndimage.maximum_filter(canvas, size=5)
            self.assertFalse((padded[:, p.x:p.x+24] & m).any())
            canvas[:, p.x:p.x+24] |= m
        self.assertEqual(canvas.sum(), a.sum()+b.sum())

    def test_packing_never_buys_width_with_vertical_drift(self):
        # Two broad fragments lie at the bottom. Stacking them would save
        # almost half the width but put one at a false height.
        pieces = [sc.Piece(i, (0, 0, 200, 12), 2400, top=36.7) for i in range(2)]
        pieces.append(sc.Piece(2, (0, 0, 12, 15), 180, top=-69.1))
        profiles = {p.id: sc.outline(np.ones((p.h, p.w))) for p in pieces}
        width, height, origin = sc.pack(pieces, profiles, 100, 4)
        self.assertEqual((height, origin), (119, 69))
        self.assertEqual([p.y for p in pieces], [106, 106, 0])
        self.assertEqual(pieces[1].x, 204)
        self.assertEqual(width, 404)
        self.assertLessEqual(max(abs(p.y-origin-p.top) for p in pieces), .5)

    def test_scan_and_reader_orientation_set_the_vertical_offset(self):
        # One measured piece at each end of a reversed scan. The second
        # reader crop is itself upside down. The third piece has no samples.
        pieces = [sc.Piece(i, (20*i, 5, 20*i+10, 15), 100) for i in range(3)]
        pieces[1].turn = 'rot180'
        uv = np.array([[1, 5], [2, 8], [21, 8], [22, 5]], float)
        zyx = np.array([[100, 10, 0], [97, 10, 0], [3, 10, 0], [0, 10, 0]], float)
        axis = np.array([[0, 0, 0], [100, 0, 0]])
        stats = sc.order_pieces(pieces, uv, zyx, axis, top_to_bottom=False)
        self.assertEqual(stats['scan_mid_z'], 50)
        profiles = {p.id: sc.outline(np.ones((10, 10))) for p in pieces}
        _, height, origin = sc.pack(pieces, profiles, stats['scan_height'], 2)
        self.assertEqual((height, origin), (100, 50))
        self.assertEqual([p.y for p in pieces], [0, 90, 45])

    def test_compaction_preserves_direct_votes_even_in_reverse(self):
        # A,B both at the top, C,D both at the bottom. Interleave rather
        # than forcing the lower pieces to begin at the centre of B.
        pieces = [sc.Piece(i, (0, 0, 40, 10), 400, score=i, top=-20 if i<2 else 10)
                  for i in range(4)]
        profiles = {p.id: sc.outline(np.ones((p.h, p.w))) for p in pieces}
        order, stats = sc.compact(pieces, profiles, 40, 2, {(0, 1), (3, 2)})
        width, _, _ = sc.pack(pieces, profiles, 40, 2, sequence=order)
        self.assertLess(width, stats['uncompacted_width'])
        self.assertEqual(width, 82)
        self.assertEqual([p.y for p in pieces], [0, 0, 30, 30])
        self.assertLess(pieces[0].x, pieces[1].x)
        self.assertLess(pieces[2].x, pieces[3].x)
        order, stats = sc.compact(pieces, profiles, 40, 2, {(0, 1), (2, 1), (2, 3)})
        self.assertEqual(order, pieces)
        self.assertEqual(stats['moved'], 0)

    def test_small_holes_across_window_edges_and_true_tears(self):
        a = np.ones((60, 4300), np.uint16)
        a[3:8, 4092:4100] = 0
        a[29:59, 4092:4102] = 0  # exactly 300, leave black
        a[0:2, 10:30] = 0
        self.assertEqual(sc.mark_holes(a, 17), 40)
        self.assertEqual(a[5, 4096], 17)
        self.assertEqual(a[0, 11], 0)
        self.assertEqual(a[40, 4096], 0)

    def test_global_image_wraps_after_scaling(self):
        with st.scratch('scroll_global') as root:
            source = root/'whole.tif'
            native = np.random.default_rng(9).integers(0, 256, size=(186, 1062, 3), dtype=np.uint8)
            tifffile.imwrite(source, native, photometric='rgb')
            strip = sc.scaled_copy(source, width=106)
            wrapped = sc.scaled_copy(source, downsample=10, row_width=32)
            expected = tifffile.imread(strip)
            self.assertEqual(expected.shape, (19, 106, 3))
            a = tifffile.imread(wrapped)
            with tifffile.TiffFile(wrapped) as f:
                self.assertFalse(f.is_bigtiff)
                self.assertEqual(len(f.pages), 1)
                page = f.pages[0]
                self.assertFalse(page.is_tiled)
                self.assertFalse(page.subifds)
                self.assertEqual((page.rowsperstrip, page.compression, page.predictor), (32, 8, 2))
            self.assertEqual(a.shape, (76, 32, 3))
            unfolded = np.concatenate(np.split(a, 4, axis=0), axis=1)
            np.testing.assert_array_equal(unfolded[:, :106], expected)
            self.assertFalse(unfolded[:, 106:].any())
            np.testing.assert_array_equal(sc.stack_rows(expected[:, :96], 32), a[:57])

    def test_full_export(self):
        with st.scratch('scroll_comparison') as root:
            self.example(root)

    def example(self, root):
        def save(path, obj):
            path.write_text(json.dumps(obj), encoding='utf-8')

        # A single asymmetrical piece broken at a line end with different Y offsets.
        h, w, cut = 75, 2301, 811
        original = np.random.default_rng(8).random((h, w)).astype(np.float16)
        original[3, 100] = 0.
        mask = np.ones((h, w), bool)
        mask[:3, :cut] = False
        mask[-7:, cut:] = False
        original[~mask] = np.nan
        count = int(mask.sum())
        ledger = root/'strip.json'
        layout = root/'layout'
        layout.mkdir()
        name = 'Example42'
        axis = root/'axis.csv'
        axis.write_text('z,y,x\n0,0,0\n75,0,0\n')
        config = root/'config.json'
        save(config, dict(sheets=[dict(sheet=name, prefix=name, scroll='Example',
                                       closeup=dict(axis=str(axis), voxel_um=10.), z_top_to_bottom=True)]))
        verts = np.array([[3, 10, 200], [4, 11, 201], [5, 12, 202]], '<f4')
        uv = np.array([[1, 3], [2, 4], [3, 5]], '<f8')
        header = struct.pack('<8s4I5Q', b'VESMESH1', 1, 0x01020304, 3, 64, 3, 1, 64, 100, 148)
        (layout/'stage6_repaired.vmesh').write_bytes(header + verts.tobytes() + uv.tobytes()
                                                    + np.arange(3, dtype='<i4').tobytes())
        (layout/'stage6_repaired_chart.i32').write_bytes(bytes(12))
        lines, fragments = [], []
        for i, (l, t, r, b) in enumerate([(0, 3, cut, h), (cut, 0, w, h-7)]):
            region = f'{name}_line{i+1:02d}'
            folder = root/region
            folder.mkdir()
            crop = [0, 0, r-l, b-t]
            fragments.append([0, i, l, r, t, b, 0])
            valid = mask[t:b, l:r].astype('u1')
            tifffile.imwrite(folder/'valid.tif', valid)
            np.save(folder/'base_prob.npy', original[t:b, l:r])
            entry = dict(name=region, dir=region, line=i, width=r-l, height=b-t, sheet=name)
            lines.append(entry)
            save(folder/'region.json', dict(**entry, ledger=str(ledger), view=dict(rotate=180),
                 checks=dict(base_sha256='fixture'), validity='valid.tif', surface_px=int(valid.sum()),
                 fragments=[dict(piece=0, crop=crop, source=[l, t, r, b])]))
        save(ledger, dict(schema='vesuvius-sheet-strip-v1', layout=str(layout), params=dict(du=1, dv=1),
                          piece_list=[[0,w,0,h,count,count,0]], line_list=[[0,h,0],[h,h,0]],
                          fragment_list=fragments, main_area_vox2=count, main_pieces=1, tray_pieces=0, tray_area_vox2=0))
        target = root/'compare.tif'
        save(root/'workspace.json', dict(regions=lines[:1]))
        with self.assertRaisesRegex(ValueError, 'missing main fragments'):
            sc.export('Example', target, root, config, gap=8)
        save(root/'workspace.json', dict(regions=lines+[dict(lines[0], name='Example42_line01_history')]))
        save(root/'job.json', dict(scroll='Example', voxel_um=4.))
        with self.assertRaisesRegex(ValueError, 'same scroll and voxel size'):
            sc.export('example', target, root, config, source_job=root/'job.json')
        from trailfill_guard import CHART, INDEX
        mesh = layout/'stage6_repaired.vmesh'
        stat = mesh.stat()
        chart = np.zeros(1, CHART)
        chart['v1'], chart['f1'] = 3, 1
        chart['lo'], chart['hi'] = verts.min(0), verts.max(0)
        idx = INDEX.pack(b'VMCHIDX1', 1, 3, 3, 1, stat.st_size, 12, int(stat.st_mtime), 1)
        (layout/'stage6_repaired.vmesh.chartidx').write_bytes(idx+chart.tobytes())
        save(root/'job.json', dict(scroll='Example', voxel_um=10., chunk_size=128,
                                  box_zyx=[0, 128, 0, 128, 128, 256], shape=[128, 256, 512]))
        report = sc.export('example', target, root, config, gap=8, tighten=True, source_job=root/'job.json')
        self.assertFalse(report['order']['lateral_coverage']['crop_risk'])
        self.assertFalse(any(report['order']['lateral_coverage']['incident_samples_by_piece'].values()))
        self.assertEqual(report['order']['compaction']['changed_comparisons'], 0)
        self.assertEqual(report['verification']['source_pixels'], count)
        self.assertEqual(report['split_pieces'], 1)
        self.assertEqual(report['line_count'], 2)
        self.assertLessEqual(report['order']['max_vertical_shift_px'], .5)
        self.assertTrue(target.with_suffix('.png').is_file())
        self.assertEqual(sc.read(target.with_suffix('.json'))['piece_count'], 1)
        expected, levels = sc.ink_display.show(original, mask)
        # Reader's tiny-hole rule only applies to holes fully inside a piece.
        self.assertEqual(report['levels'], levels)
        with tifffile.TiffFile(target) as f:
            got = f.pages[0].asarray()
            np.testing.assert_array_equal(got[8:-8, 8:-8], expected[::-1, ::-1])
            overview = np.asarray(sc.Image.fromarray(got).reduce(2))
            np.testing.assert_array_equal(f.series[0].levels[1].asarray(), overview)
        # The exact half-resolution level includes the partial final row and column.
        half = sc.scaled_copy(target, downsample=2, row_width=300)
        np.testing.assert_array_equal(tifffile.imread(half), sc.stack_rows(overview, 300))
        result = qa.check(target.with_suffix('.json'), half, root, level=1, width=300)
        self.assertEqual(result['exact_rgb_matches'], 2)
        self.assertTrue(result['global_image']['tiff_png_equal'])
        with self.assertRaisesRegex(ValueError, 'Wrong scale'):
            qa.verify_wrap(target, half, 1, 301)
        wrong = tifffile.imread(half)
        wrong[0, 0, 0] ^= 1
        half.with_suffix('.png').write_bytes(sc.imagecodecs.png_encode(wrong))
        with self.assertRaisesRegex(ValueError, 'PNG differs'):
            qa.verify_wrap(target, half, 1, 300)
        scaled = sc.scaled_copy(target, downsample=10, row_width=100)
        self.assertEqual(tifffile.imread(scaled).shape, (27, 100, 3))
        with self.assertRaises(FileExistsError):
            sc.export('Example', target, root, config)


if __name__ == '__main__':
    unittest.main()
