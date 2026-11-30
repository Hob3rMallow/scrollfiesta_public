"""Full-sheet holdout regressions, with small synthetic surfaces and labels."""
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

import sheet_holdout as H
import proximity_cache as PC
import ink_label_data as LD
from ink_refresh_test import test_directory


class SheetHoldoutTests(unittest.TestCase):
    def test_replay_preserves_legacy_format_and_opts_c21_into_compact_storage(self):
        import readerv2_annotate as A
        cases = [({}, {}, False), ({'schema': 'c21-submission-loo-v1'}, {}, True),
                 ({}, {'compact_labels': True}, True),
                 ({'schema': 'c21-submission-loo-v1'}, {'compact_labels': False}, False)]
        with test_directory() as td:
            root = Path(td)
            for number, (identity, options, expected) in enumerate(cases):
                run = root / str(number); run.mkdir()
                (run / 'labels.json').write_text('{"regions": {}}')
                manifest = dict(identity, config=dict(scroll='toy', **options))
                with patch.object(A, 'set_status'), patch.object(A, 'build_labels', return_value={'regions': {}}) as build:
                    H.replay_labels(run, manifest, root)
                self.assertEqual(build.call_args.kwargs['compact'], expected)

    def test_full_prepare_retry_preserves_replay_and_excludes_other_strip(self):
        self.prepare_retry(False)

    def test_compact_prepare_retry_preserves_replay_and_excludes_other_strip(self):
        self.prepare_retry(True)

    def prepare_retry(self, compact_storage):
        import fl_ship as Ship
        import readerv2_annotate as A
        with test_directory() as td:
            root = Path(td)
            run = root / 'run'; run.mkdir()
            source = root / 'source'; source.mkdir()
            target = root / 'target'; target.mkdir()
            for folder, width in [(source, 20), (target, 10)]:
                y, x = np.indices((10, width))
                for axis, values in [('x', x*10), ('y', y*10), ('z', x*0), ('mask', x*0+1)]:
                    tifffile.imwrite(folder/(axis+'.tif'), values.astype(np.float32))
            ledger = root / 'source_ledger.json'
            H.write(ledger,dict(window=dict(col0=0,col1=20)))
            report = root / 'source_report.json'
            H.write(report,dict(grid=dict(shape_hw=[10,20]),blocks=[dict(col0=0,col1=20,ledger=str(ledger))]))
            fragments=[dict(source=[0,0,10,10],crop=[0,0,10,10]),dict(source=[12,0,20,10],crop=[12,0,20,10])]
            regs=[dict(name='L1',width=20,height=10,layers_report=str(report),
                       fragments=[dict(fragments[0],closeup='cu1'),fragments[1]]),
                  dict(name='L2',width=20,height=10,layers_report=str(report),fragments=fragments)]
            candidate=dict(n=1,id='c1',closeup='cu1',region='L1',crop_rects=[[1,1,4,4]],
                           source=dict(seg=str(target)),inputs={str(p):PC.sha(p) for p in target.glob('*.tif')})
            manifest=dict(workspace=str(root),candidates=[candidate],config=dict(scroll='S',proximity_vox=20))
            pos,neg=np.zeros((10,20),bool),np.zeros((10,20),bool)
            pos[2,2]=pos[2,8]=pos[8,18]=True
            neg[3,3]=neg[8,17]=True
            def build(ws, dest, scroll, **options):
                summary=dict(regions={r['name']:dict(ink_px=3,background_px=2) for r in regs})
                lab=dict(pos=pos,neg=neg)
                if compact_storage:lab=LD.compact(lab)
                for r in regs:np.savez(dest/f'labels_{r["name"]}.npz',**lab)
                H.write(dest/'labels.json',summary)
                return summary
            sh=SimpleNamespace(scroll='S',lines='L',plane_px=1,C={},log=lambda *a:None)
            with patch.object(Ship,'Ship',return_value=sh),patch.object(A,'ws_regions',return_value=regs), \
                 patch.object(A,'recipe',return_value='toy'),patch.object(A,'RECIPES',{'toy':.1}), \
                 patch.object(A,'set_status'),patch.object(A,'build_labels',side_effect=build) as replay:
                H.prepare(run,manifest,root)
                first={n:dict(np.load(run/f'labels_{n}.npz')) for n in ('L1','L2')}
                H.prepare(run,manifest,root)
                self.assertEqual(replay.call_count,1)
            self.assertTrue(H.read(run/'holdout_certificate.json')['ok'])
            plan = H.read(run/'holdout/plan.json')
            self.assertEqual(plan['surface']['query_radius_vox'], 20)
            held = H.read(run/'labels.json')['leave_one_out']['held']
            self.assertTrue(all(h['remaining_distance_lower_bound_vox'] == 20 for h in held.values()))
            for name in ('L1','L2'):
                self.assertFalse(LD.values(first[name],'pos',np.array([2*20+8]))[0])
                self.assertTrue(LD.values(first[name],'pos',np.array([8*20+18]))[0])
                with np.load(run/f'labels_{name}.npz') as latest:
                    for key in ('pos','neg'):np.testing.assert_array_equal(latest[key],first[name][key])

    def test_whole_fragments_not_just_candidate_rectangles(self):
        regs = [dict(name='A', fragments=[dict(closeup='cu1', crop=[2, 3, 70, 40]),
                                         dict(closeup='unrelated', crop=[80, 0, 95, 40])]),
                dict(name='B', fragments=[dict(closeup='cu1', crop=[1, 1, 12, 15])])]
        cs = [dict(closeup='cu1', region='A', crop_rects=[[30, 10, 40, 20]])]
        self.assertEqual(H.packed_rectangles(regs, cs),
                         {'A': [(2, 3, 70, 40), (30, 10, 40, 20)], 'B': [(1, 1, 12, 15)]})

    def test_full_valid_canvas_includes_pixels_outside_claim(self):
        with test_directory() as td:
            seg = Path(td)
            y, x = np.indices((8, 10))
            mask = np.ones((8, 10), np.uint8)
            mask[1, 1] = 0
            for axis, values in [('x', x * 10), ('y', y * 10), ('z', x * 0), ('mask', mask)]:
                tifffile.imwrite(seg / (axis + '.tif'), values.astype(np.float32))
            q = dict(n=1, id='c1', closeup='cu1', region='A', source=dict(seg=str(seg)),
                     rect_canvas=[3, 3, 5, 5], inputs={str(p): PC.sha(p) for p in seg.glob('*.tif')})
            points, identity = H.full_surface(q)
            self.assertEqual(identity['canvas'], [0, 0, 10, 8])
            self.assertEqual(len(points), 79)
            query = PC.Proximity(points, 2.0, workers=1)
            # The labelled corners are nowhere near the little claim rectangle.
            distances = query.distances(np.array([[0, 0, 0], [0, 70, 90], [0, 10, 10]], np.float32))
            np.testing.assert_array_equal(distances[:2], [0, 0])
            self.assertTrue(np.isinf(distances[2]))  # invalid canvas pixel is not a target
            tifffile.imwrite(seg / 'mask.tif', np.ones((8, 10), np.float32))
            with self.assertRaises(ValueError): H.full_surface(q)

    def fixture(self, root):
        shape = (10, 20)
        pos, neg = np.zeros(shape, bool), np.zeros(shape, bool)
        pos[2, 2] = pos[2, 8] = pos[8, 18] = True
        neg[3, 3] = neg[8, 17] = True
        held = np.array([42, 48, 63], np.int64)
        counts = H.remove_indices({'pos': pos, 'neg': neg}, held)
        q = dict(n=1, id='c1', closeup='cu1', region='A', canvas=[0, 0, 10, 10],
                 surface_points=100, inputs={'mask': 'sha'})
        H.write(root / 'holdout/plan.json', dict(scope=H.SCOPE, candidates=[q],
                rectangles={'A': [[0, 0, 10, 5]]}, plane_px=0, proximity_vox=20,
                surface=dict(shape=[100, 3])))
        H.write(root / 'labels.json', dict(regions={'A': dict(ink_px=3, background_px=2)},
                leave_one_out=dict(scope=H.SCOPE, candidates=[1], plan=str(root / 'holdout/plan.json'),
                held={'A': dict(**counts, pixels=3, min_remaining_vox=20.0, unlocated_excluded=0,
                                cache=dict(pixels=2, located=2))})))
        np.savez(root / 'labels_A.npz', pos=pos, neg=neg)
        np.savez(root / 'holdout/excluded_A.npz', idx=held)
        return q, pos, neg

    def test_certificate_rejects_leak_outside_small_claim(self):
        with test_directory() as td:
            root = Path(td)
            q, pos, neg = self.fixture(root)
            self.assertTrue(H.certify(root, expected=[q])['ok'])
            pos[2, 8] = True  # full-fragment label beyond a small x=1..4 claim
            np.savez(root / 'labels_A.npz', pos=pos, neg=neg)
            result = H.certify(root, expected=[q])
            self.assertFalse(result['ok'])
            self.assertFalse(next(c for c in result['checks'] if c['check'].startswith('no label inside'))['ok'])

    def test_standard_certificate_entry_point_checks_full_sheet_scope_without_rewriting(self):
        import holdout_cert
        with test_directory() as td:
            root=Path(td)
            self.fixture(root)
            H.certify(root)
            original=(root/'holdout_certificate.json').read_bytes()
            result=holdout_cert.certify(root,write=False)
            self.assertTrue(result['ok'])
            self.assertEqual(result['scope'],H.SCOPE)
            self.assertEqual((root/'holdout_certificate.json').read_bytes(),original)

    def test_certificate_rejects_other_strip_proximity_leak(self):
        with test_directory() as td:
            root = Path(td)
            q, pos, neg = self.fixture(root)
            plan = H.read(root / 'holdout/plan.json')
            plan['rectangles'] = {}  # the recorded exclusions still cover physically matching labels
            H.write(root / 'holdout/plan.json', plan)
            pos[2, 8] = True
            np.savez(root / 'labels_A.npz', pos=pos, neg=neg)
            result = H.certify(root, expected=[q])
            self.assertFalse(next(c for c in result['checks'] if c['check'].startswith('all recorded'))['ok'])

    def test_certificate_rejects_missing_candidate_and_unlocated_label(self):
        with test_directory() as td:
            root = Path(td)
            q, _, _ = self.fixture(root)
            self.assertFalse(H.certify(root, expected=[q, dict(q, n=2, id='c2')])['ok'])
            labels = H.read(root / 'labels.json')
            labels['leave_one_out']['held']['A']['cache']['located'] = 1
            H.write(root / 'labels.json', labels)
            self.assertFalse(H.certify(root, expected=[q])['ok'])

    def test_certificate_rejects_missing_or_overremoved_arrays(self):
        with test_directory() as td:
            root = Path(td)
            q, pos, neg = self.fixture(root)
            pos[8, 18] = False
            np.savez(root / 'labels_A.npz', pos=pos, neg=neg)
            self.assertFalse(H.certify(root, expected=[q])['ok'])
            (root / 'labels_A.npz').unlink()
            self.assertFalse(H.certify(root, expected=[q])['ok'])


if __name__ == '__main__':
    unittest.main()
