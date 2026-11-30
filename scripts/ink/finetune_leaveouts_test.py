"""Small geometry, immutable-input and Linux scheduling checks; no GPU training."""
from pathlib import Path, PurePosixPath
import argparse
import copy
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/ink')]
import selftest_scratch as S
import finetune_leaveouts as L
import submission_c21_loo as C
import submission_c21_loo_test as geometry_tests


class LeaveoutTests(unittest.TestCase):
    def fixture(self, root):
        # The production geometry test has two complete translated fragments
        # on distinct coordinate blocks, with an unpainted gap between them.
        reg,_,_=geometry_tests.CandidateGeometryTests().fixture(root)
        reg.update(scroll='PHercTEST',sheet='test-sheet')
        volume=root/'layers';volume.mkdir();L.write(volume/'.zarray',dict(shape=[21,10,206],chunks=[21,10,10]))
        reg['zarr']=str(volume)
        folder=reg['path'];ws=root/'workspace with spaces';ws.mkdir();(ws/'labels').mkdir()
        entry=dict(name=reg['name'],scroll=reg['scroll'],sheet=reg['sheet'],dir=str(folder))
        L.write(folder/'region.json',{k:v for k,v in reg.items() if k!='path'})
        L.write(ws/'workspace.json',dict(regions=[entry]))
        (ws/'labels'/f'{reg["name"]}_edits.jsonl').write_text('{"kind":"ink","points":[[2,2]],"r":1,"depth":0}\n')
        checkpoint=root/'base.pth';checkpoint.write_bytes(b'fixture checkpoint; never trained')
        reader=root/'reader.json'
        L.write(reader,dict(model=dict(checkpoint=str(checkpoint),sha256=L.sha(checkpoint),label='fixture base'),
                            sheets=[dict(sheet=entry['sheet'],voxel_um=9.362)],workspace=str(ws)))
        args=argparse.Namespace(workspace=str(ws),scroll='PHercTEST',sheet=None,reader_config=str(reader),
            voxel_um=None,leave_out=['line1'],candidate=[],output=str(root/'campaign'),gpu='any',threads=8,
            memory_gb=32,reverse=False)
        return args,ws,entry,reg

    def test_region_aliases_are_exact_or_unambiguous(self):
        a=dict(name='A_line10');b=dict(name='B_line10')
        self.assertEqual(L.resolve_region('line010',[a]),a)
        self.assertEqual(L.resolve_region('A_line10',[a,b]),a)
        for value in ('line10','line1','missing'):
            with self.assertRaises(ValueError):L.resolve_region(value,[a,b])

    def test_whole_region_covers_every_fragment_in_native_coordinates(self):
        with S.scratch('ben_leaveout_geometry') as root:
            args,ws,entry,reg=self.fixture(root)
            selected=L.whole_region(entry,reg,9.362)
            C.verify_selection_sources(reg,selected)
            q=C.snapshot_surface(reg,selected,root/'surface-copy')
            import sheet_holdout as H
            points,identity=H.full_surface(dict(q,n=1))
            self.assertEqual(identity['surface_points'],72)
            self.assertEqual(points.shape,(72,3))
            self.assertEqual(H.packed_rectangles([reg],[q])[reg['name']],[(1,1,7,7),(8,3,14,9)])

    def test_plan_preserves_workspace_and_binds_selections_and_reader(self):
        with S.scratch('ben_leaveout_plan') as root,redirect_stdout(io.StringIO()):
            args,ws,entry,reg=self.fixture(root)
            original={str(p):L.sha(p) for p in ws.rglob('*') if p.is_file()}
            config=L.plan(args);cfg=L.read(config)
            self.assertTrue(cfg['private_runs']);self.assertEqual(cfg['train_mem_gb'],32)
            self.assertEqual(cfg['candidates'],[L.whole_region(entry,reg,9.362)['id']])
            self.assertEqual(original,{str(p):L.sha(p) for p in ws.rglob('*') if p.is_file()})
            L.checked_config(config)
            with self.assertRaisesRegex(ValueError,'not empty'):L.plan(args)
            L.write(cfg['candidate_store'],dict(candidates=[]))
            with self.assertRaisesRegex(ValueError,'Planned input changed'):L.checked_config(config)

    def test_missing_geometry_and_stale_candidate_fail_before_submission(self):
        with S.scratch('ben_leaveout_reject') as root:
            args,ws,entry,reg=self.fixture(root)
            candidate=L.whole_region(entry,reg,9.362)
            candidate['sheet_rects'][0]['sheet_rect']=[0,0,1,1]
            L.write(ws/'submission_candidates.json',dict(candidates=[candidate]))
            args.leave_out=[];args.candidate=[candidate['id']]
            with self.assertRaisesRegex(ValueError,'no longer matches'):L.plan(args)
            (root/'block0/x.tif').unlink()
            with self.assertRaisesRegex(ValueError,'native surface geometry'):L.plan(args)

    def test_freeze_uses_private_candidates_and_pinned_reader(self):
        with S.scratch('ben_leaveout_freeze') as root,redirect_stdout(io.StringIO()):
            args,ws,entry,reg=self.fixture(root)
            config=L.plan(args);cfg=L.read(config)
            self.assertFalse((ws/'submission_candidates.json').exists())
            with patch.dict(os.environ,{'RV2A_CONFIG':cfg['reader_config']}):
                import readerv2_annotate as A
                old=A.CONFIG
                try:
                    def pin(out):
                        binding=out/'code_binding.json';L.write(binding,dict(files={}))
                        return dict(path=str(binding),sha256=L.sha(binding),files=0)
                    with patch.object(C,'pin_runtime',side_effect=pin):C.freeze(config)
                finally:A.CONFIG=old
            out=Path(args.output);snap=L.read(out/'snapshot.json')
            self.assertEqual(len(snap['candidates']),1)
            runs=L.read(out/'runs.json')['candidates']
            self.assertTrue(Path(runs['1']).is_relative_to(out))
            manifest=L.read(Path(runs['1'])/'refresh/manifest.json')
            self.assertEqual(manifest['config']['holdout_scope'],'all_candidate_sheets')
            self.assertEqual(manifest['candidates'][0]['crop_rects'],[[1,1,7,7],[8,3,14,9]])
            self.assertEqual(manifest['base']['label'],'fixture base')

    def test_linux_jobs_keep_reader_and_separate_gpu_stage(self):
        with S.scratch('ben_leaveout_jobs') as root,redirect_stdout(io.StringIO()):
            args,_,_,_=self.fixture(root);config=L.plan(args);submitted=[]
            cfg=L.read(config);cfg['python_executable']='/ben/env/bin/python';L.write(config,cfg)
            def api(route,body):
                submitted.append(body);return dict(id=100+len(submitted))
            with patch.object(C.I,'api',side_effect=api),patch.object(L.TE,'venv_python',return_value=PurePosixPath('/ben/env/bin/python')):
                C.submit(config)
            self.assertEqual(len(submitted),6)
            for job in submitted:
                self.assertEqual(job['argv'][0],'/ben/env/bin/python')
                self.assertEqual(job['env']['RV2A_CONFIG'],str(Path(args.output)/'reader_config.json'))
            gpu=[j for j in submitted if j['resources']['gpu']!='none']
            self.assertEqual(len(gpu),1);self.assertEqual(gpu[0]['resources']['gpu'],'any')
            self.assertTrue(gpu[0]['resources']['gpu_lock'])
            self.assertEqual(gpu[0]['resources']['mem_gb'],32)


if __name__=='__main__':unittest.main()
