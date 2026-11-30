"""Workflow regression checks with no GPU use or live workspace changes."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import threading
import uuid

import ink_refresh as R


@contextmanager
def test_directory():
    # Windows Python's 0700 TemporaryDirectory ACL excludes the restricted test token.
    base = R.ROOT / 'selftest'
    path = base / uuid.uuid4().hex
    path.mkdir(parents=True)
    try:
        yield str(path)
    finally:
        assert path.resolve().parent == base.resolve()
        R.shutil.rmtree(path)


class RefreshTests(unittest.TestCase):
    def test_finished_basemap_is_metadata_but_fragments_and_valid_mask_are_geometry(self):
        with test_directory() as td:
            root = Path(td)
            live, frozen = root/'live', root/'frozen'
            region, snapshot = live/'regions/line', frozen/'regions/line'
            region.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            old = dict(name='line', width=10, height=10, fragments=[dict(source=[0,0,10,10])],
                       checks=dict(base_sha256='base'))
            R.write(region/'region.json', old)
            R.write(snapshot/'region.json', old)
            (region/'valid.png').write_bytes(b'original mask')
            R.write(live/'workspace.json', dict(regions=[dict(name='line',scroll='S')]))
            manifest = dict(workspace=str(live), frozen_workspace=str(frozen), config=dict(scroll='S'),
                            regions=dict(line=dict(path=str(region),region_sha256=R.sha(region/'region.json'),
                                                   valid_sha256=R.sha(region/'valid.png'))))
            R.write(region/'region.json', dict(old, checks=dict(base_sha256='base', reverse_share_ge_05=0.0)))
            R.assert_geometry(manifest, 'line')
            R.write(region/'region.json', dict(old, fragments=[dict(source=[1,0,11,10])]))
            with self.assertRaises(RuntimeError):
                R.assert_geometry(manifest, 'line')
            R.write(region/'region.json', old)
            (region/'valid.png').write_bytes(b'changed mask')
            with self.assertRaises(RuntimeError):
                R.assert_geometry(manifest, 'line')

    def test_full_sheet_scope_is_all_candidates_and_legacy_rounds_stay_explicit(self):
        m = dict(config=dict(holdout_candidate=5, proximity_vox=20), candidates=[dict(n=n) for n in range(1, 6)])
        self.assertFalse(R.held_out(m, 1))
        self.assertTrue(R.held_out(m, 5))
        m['config']['holdout_scope'] = 'all_candidate_sheets'
        self.assertTrue(all(R.held_out(m, n) for n in range(1, 6)))
        self.assertIn('All 5 candidate sheets', R.holdout_description(m))
        self.assertIn('Both ink and background', R.holdout_description(m))

    def test_workspace_transaction_matches_running_closeup_protocol(self):
        import os
        import closeup_splice as C
        with test_directory() as td:
            path=Path(td)/'closeups/workspace.lock'
            with R.workspace_transaction(path):
                self.assertEqual(path.read_text().split()[0],str(os.getpid()))
                with self.assertRaises(SystemExit):
                    with C.Lock(path,wait_s=0):self.fail('close-up entered during refresh publication')
            self.assertFalse(path.exists())
            with C.Lock(path):
                refresh=R.workspace_transaction(path);refresh.wait_s=0
                with self.assertRaises(SystemExit):
                    with refresh:self.fail('refresh entered during close-up publication')
            self.assertFalse(path.exists())
            with R.workspace_transaction(path):pass
            self.assertFalse(path.exists())

    def test_snapshot_retries_concurrent_stroke_save(self):
        with test_directory() as td:
            root = Path(td)
            (root/'labels').mkdir()
            source = root/'labels/line_edits.jsonl'
            source.write_text('{"stroke":1}\n')
            copy = R.shutil.copy2
            changed = False

            def racing_copy(src,dst):
                nonlocal changed
                result = copy(src,dst)
                if not changed:
                    source.write_text('{"stroke":1}\n{"stroke":2}\n')
                    changed = True
                return result

            with patch.object(R.shutil,'copy2',racing_copy):
                manifest = R.copy_labels(root,root/'snapshot',['line'])
            self.assertEqual((root/'snapshot'/source.name).read_bytes(),source.read_bytes())
            self.assertEqual(manifest[source.name]['sha256'],R.sha(source))

    def test_retired_numbers_and_drafts(self):
        with test_directory() as td:
            root = Path(td)
            (root/'finetune/r99').mkdir(parents=True)
            (root/'finetune/removed/old/runs/r102').mkdir(parents=True)
            self.assertEqual(R.allocate_run(root).name,'r103')
        self.assertTrue(R.served(dict(scroll='S'),'S'))
        for extra in [dict(preview={'id':1}),dict(pipeline_preview=True),dict(exploration=dict(draft=True))]:
            self.assertFalse(R.served(dict(scroll='S',**extra),'S'))

    def test_all_beauties_precede_every_strip_and_resume_reuses_ids(self):
        with test_directory() as td:
            root = Path(td)
            manifest = dict(frozen_workspace=str(root/'frozen'),config=dict(scroll='S',holdout_candidate=5,
                            gpu='any',gpu_lock=True),
                            candidates=[dict(n=n) for n in range(1,6)],regions={'line1':{},'line2':{}})
            R.write(root/'refresh/manifest.json',manifest)
            submitted = []
            jobs = {}

            def fake_api(route,body=None):
                if route=='jobs':
                    jid = len(submitted)+1
                    submitted.append(body)
                    jobs[jid] = dict(id=jid,state='queued')
                    return jobs[jid]
                return jobs[int(route.split('/')[1])]

            with patch.object(R,'api',fake_api):
                R.submit(root)
                R.submit(root)
            self.assertEqual(len(submitted),11)
            stages = [s['argv'][5] for s in submitted]
            self.assertEqual(stages,['prepare','train']+['beauty']*5+['report','map','map','finish'])
            self.assertEqual(submitted[2]['argv'][-1],'5')
            for i,spec in enumerate(submitted):
                expected = ([2] if stages[i] == 'beauty' else [3,4,5,6,7] if stages[i] == 'report'
                            else [8] if stages[i] == 'map' else [9,10] if stages[i] == 'finish'
                            else [i] if i else [])
                self.assertEqual(spec['after'],expected)
                cpu = stages[i] in ('prepare','report','finish')
                self.assertEqual(spec['resources']['gpu'],'none' if cpu else 'any')
                self.assertEqual(spec['resources']['gpu_lock'],not cpu)

    def test_split_preparation_releases_large_cpu_reservation_before_holdout(self):
        with test_directory() as td:
            root = Path(td)
            R.write(root/'refresh/manifest.json', dict(frozen_workspace=str(root/'frozen'),
                    config=dict(scroll='S',holdout_candidate=1,holdout_scope='all_candidate_sheets',split_prepare=True),
                    candidates=[dict(n=1)],regions={'line':{}}))
            submitted=[]
            def api(route,body=None):
                submitted.append(body)
                return dict(id=len(submitted))
            with patch.object(R,'api',api): R.submit(root)
            labels,holdout,train=submitted[:3]
            self.assertEqual([p['argv'][5] for p in submitted[:3]],['labels','prepare','train'])
            self.assertEqual([p['resources']['mem_gb'] for p in submitted[:3]],[64,24,64])
            self.assertEqual([p['resources']['gpu'] for p in submitted[:2]],['none','none'])
            self.assertEqual(holdout['after'],[1])
            self.assertEqual(train['after'],[2])

    def test_independent_map_workers_overlap_and_keep_both_receipts(self):
        with test_directory() as td:
            root = Path(td)
            R.write(root/'refresh/manifest.json',dict(frozen_workspace=str(root/'frozen'),source_files={}))
            overlap = threading.Barrier(2)

            def fake_map(run,manifest,frozen,name):
                # This times out with the former whole-run worker lock.
                overlap.wait(timeout=3)
                R.write(run/'refresh/published'/f'{name}.json',dict(region=name))

            with patch.object(R,'map_strip',fake_map), patch.dict(R.os.environ,ORCH_JOB_ID='test'):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(R.worker,root,'map',name) for name in ('line1','line2')]
                    for f in futures: f.result(timeout=10)
            self.assertEqual(set(R.read(root/'refresh/executed_sources.json')),{'map:line1','map:line2'})
            stages = R.read(root/'refresh/progress.json')['stages']
            self.assertEqual({k:v['state'] for k,v in stages.items()},
                             {'map:line1':'complete','map:line2':'complete'})
            self.assertEqual(len(list((root/'refresh/published').glob('*.json'))),2)

    def test_independent_beauty_workers_overlap_and_keep_both_receipts(self):
        with test_directory() as td:
            root = Path(td)
            R.write(root/'refresh/manifest.json',dict(frozen_workspace=str(root/'frozen'),source_files={}))
            overlap = threading.Barrier(2)

            def fake_beauty(run,manifest,frozen,number):
                overlap.wait(timeout=3)
                R.write(run/'refresh/beauty'/f'cand{number}'/'complete.json',dict(candidate=number))

            with patch.object(R,'beauty',fake_beauty), patch.dict(R.os.environ,ORCH_JOB_ID='test'):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(R.worker,root,'beauty',str(n)) for n in (1,2)]
                    for f in futures: f.result(timeout=10)
            self.assertEqual(set(R.read(root/'refresh/executed_sources.json')),{'beauty:1','beauty:2'})
            stages = R.read(root/'refresh/progress.json')['stages']
            self.assertEqual({k:v['state'] for k,v in stages.items()},
                             {'beauty:1':'complete','beauty:2':'complete'})
            self.assertEqual(len(list((root/'refresh/beauty').glob('*/complete.json'))),2)

    def test_geometry_or_retirement_refuses_publication(self):
        with test_directory() as td:
            root = Path(td)
            pack = root/'region'; pack.mkdir()
            (pack/'region.json').write_text('{}')
            (pack/'valid.png').write_bytes(b'mask')
            R.write(root/'workspace.json',dict(regions=[dict(name='line',scroll='S')]))
            manifest = dict(workspace=str(root),config=dict(scroll='S'),regions={'line':dict(path=str(pack),
                            region_sha256=R.sha(pack/'region.json'),valid_sha256=R.sha(pack/'valid.png'))})
            R.assert_geometry(manifest,'line')
            (pack/'valid.png').write_bytes(b'changed')
            with self.assertRaises(RuntimeError): R.assert_geometry(manifest,'line')
            (pack/'valid.png').write_bytes(b'mask')
            R.write(root/'workspace.json',dict(regions=[dict(name='line',scroll='S',pipeline_preview=True)]))
            with self.assertRaises(RuntimeError): R.assert_geometry(manifest,'line')

    def test_incomplete_artifact_gate(self):
        with test_directory() as td:
            p = Path(td)/'figure.png'; p.write_bytes(b'complete')
            expected = R.sha(p)
            R.verify_artifacts({str(p):expected})
            p.write_bytes(b'partial')
            with self.assertRaises(ValueError): R.verify_artifacts({str(p):expected})


if __name__=='__main__':
    unittest.main()
