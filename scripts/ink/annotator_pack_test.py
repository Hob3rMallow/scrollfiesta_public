"""Result ZIP selection, a read-only round trip, safe publication, and the native headless command."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock
import zipfile

import numpy as np
import tifffile

import annotation_zip as Z
import annotation_surfaces as AS
import annotator_pack as P
import selftest_scratch as SS

EXE = None


class PackTests(unittest.TestCase):
    def setUp(self):
        self.root = SS.make('annotator_pack')
        SS.cleanup_on_pass(self, self.root)
        self.ws, self.cfg, _, _ = Z._fixture(self.root, np.random.default_rng(42))
        self.report = self.root / 'vols/S1_layers_report.json'
        blocks = []
        self.coordinates = {}
        for k, col0 in ((0, 0), ('cu:test', 512)):
            folder = self.root / 'surfaces' / str(col0)
            segment = folder / 'surface_tifxyz'
            segment.mkdir(parents=True)
            rr, cc = np.mgrid[:65, :513].astype(np.float32)
            for axis, data in zip('xyz', (100 + col0 + cc, 200 + rr, 300 + rr / 8)):
                path = segment / (axis + '.tif')
                tifffile.imwrite(path, data)
                self.coordinates[(col0, axis)] = path.read_bytes()
            tifffile.imwrite(segment / 'mask.tif', np.ones((65, 513), np.uint8))
            Z.R.H.write(segment / 'meta.json', dict(type='seg', shape=[65, 513]))
            mask = folder / 'sheet_mask.tif'
            tifffile.imwrite(mask, np.ones((64, 512), np.uint8))
            ledger = folder / 'surface_tifxyz_ledger.json'
            Z.R.H.write(ledger, dict(segment=str(segment), sheet_mask=str(mask),
                                     closeup='cu:test' if col0 else None,
                                     window=dict(col0=col0, col1=col0 + 512),
                                     piece_fields=['col0', 'col1', 'row0', 'row1', 'reflected'],
                                     pieces=[[1, 512, 1, 64, int(bool(col0))]]))
            blocks.append(dict(k=k, col0=col0, col1=col0 + 512, ledger=str(ledger),
                               render=str(folder / 'render.zarr'), block_volume=str(folder / 'sheet.zarr')))
        Z.R.H.write(self.report, dict(blocks=blocks, blocks_from=str(self.root / 'surfaces'),
                                     depth=21, step_vox=1, offset_vox=0))
        for region in (self.ws / 'regions').glob('*/region.json'):
            info = Z.R.H.read(region)
            Z.R.H.write(region, dict(info, layers_report=str(self.report)))
        spec = Z.R.H.read(self.ws / 'workspace.json')
        for row in spec['regions']:
            row['sheet'] = 'S1'
        spec['regions'][-1]['pipeline_preview'] = dict(stage='ct')
        Z.R.H.write(self.ws / 'workspace.json', spec)
        # The newest workspace run is unrelated to S1; it must not travel.
        other = self.ws / 'finetune/r99/PHercOther/fold_all'
        other.mkdir(parents=True)
        (other / 'model.pth').write_bytes(b'other scroll model')
        Z.R.H.write(other.parent.parent / 'status.json', dict(done=True, stage='done'))
        self.cp = self.root / 'config with spaces.json'
        Z.R.H.write(self.cp, self.cfg)
        self.destination = self.root / 'Dropbox & result files'

    def test_roundtrip_current_views_models_and_labels(self):
        before = Z._tree(self.ws)
        with mock.patch.object(Z, 'verify', side_effect=AssertionError('packing must not reverify')):
            rec = P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage')
        self.assertEqual(rec['verification'], 'not_requested')
        archive = Path(rec['zip'])
        self.assertEqual(rec['lines'], ['A', 'A_rows'])
        self.assertEqual(rec['runs'], 'r01,r02')
        self.assertEqual(Z._tree(self.ws), before)
        self.assertEqual(Z.R.H.sha256(archive), rec['sha256'])
        self.assertFalse(Z.verify(archive)['bad'])
        with zipfile.ZipFile(archive) as z:
            top = Z.zip_layout(z)
            members = z.namelist()
            self.assertFalse(any('/B/' in n or '/r99/' in n for n in members))
            self.assertFalse(any(n.endswith('/stack.npy') or n.endswith('/.zarray') for n in members))
            self.assertFalse(any('/closeup_inputs/' in n or n.endswith('/CLOSEUPS.json') for n in members))
            self.assertFalse(any(n.endswith('_rv2_bq.tif') for n in members))
            info = json.loads(z.read(f'{top}/workspace/regions/A/region.json'))
            self.assertNotIn('published_model', info)
            self.assertTrue(info['zarr'].startswith('volume/'))
        installed = Z.install(archive, self.root / 'installed', cfg=self.cfg)
        for path in (self.ws / 'labels').glob('*edits*.jsonl'):
            self.assertEqual((installed / 'workspace/labels' / path.name).read_bytes(), path.read_bytes())
        self.assertEqual(Z._tree(self.ws), before)
        self.assertTrue(archive.with_suffix('.zip.sha256').is_file())
        self.assertEqual(rec['surfaces']['surfaces'], 2)
        self.assertEqual(rec['surfaces']['closeups'], ['cu:test'])
        self.assert_surface_coordinates(installed)

    def assert_surface_coordinates(self, folder):
        manifest = Z.R.H.read(folder / 'SURFACES.json')
        for surface in manifest['surfaces']:
            ledger = Z.R.H.read(folder / surface['ledger'])
            segment = Path(ledger['segment'])
            self.assertTrue(segment.is_relative_to(folder.resolve()))
            self.assertTrue(Path(ledger['sheet_mask']).is_file())
            for axis in 'xyz':
                self.assertEqual((segment / (axis + '.tif')).read_bytes(),
                                 self.coordinates[(surface['window']['col0'], axis)])
        for report in manifest['reports']:
            for block in Z.R.H.read(folder / report['path'])['blocks']:
                self.assertTrue(Path(block['ledger']).is_file())
                self.assertTrue(Path(block['render']).is_relative_to(folder.resolve()))

    def test_reversed_depth_is_explicit_and_survives_export(self):
        path = self.root / 'surfaces/512/surface_tifxyz_ledger.json'
        ledger = Z.R.H.read(path)
        # The flag already includes the carried grid's reflection. Neither flip
        # nor the original render's reversal can reverse it a second time.
        ledger.update(layers_reversed=True, render_layers_reversed=False, flip='flip_lr')
        Z.R.H.write(path, ledger)
        rec = P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage')
        with zipfile.ZipFile(rec['zip']) as z:
            top = Z.zip_layout(z)
            surfaces = json.loads(z.read(f'{top}/SURFACES.json'))['surfaces']
            for surface in surfaces:
                reverse = bool(surface['closeup'])
                rule = surface['depth_order']
                self.assertEqual(rule['layers_reversed'], reverse)
                self.assertEqual(rule['render_flip_normals'], not reverse)
                self.assertFalse(rule['reverse_after_render'])
                saved = json.loads(z.read(f"{top}/{surface['ledger']}"))
                self.assertEqual(bool(saved.get('layers_reversed')), reverse)
                for axis in 'xyz':
                    self.assertEqual(z.read(f"{top}/{surface['files'][axis+'.tif']}"),
                                     self.coordinates[(surface['window']['col0'], axis)])
        # Respect a non-default reference render and reject ambiguous strings.
        self.assertFalse(AS.depth_order(dict(render=dict(flip_normals=False)))['render_flip_normals'])
        self.assertTrue(AS.depth_order(dict(render=dict(flip_normals=False), layers_reversed=True))['render_flip_normals'])
        with self.assertRaises(ValueError):
            AS.depth_order(dict(layers_reversed='false'))

    def test_standalone_relocation_after_moving_without_repo(self):
        rec = P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage')
        unpacked = self.root / 'unpacked'
        with zipfile.ZipFile(rec['zip']) as z:
            top = Z.zip_layout(z)
            z.extractall(unpacked)
        folder = unpacked / top
        moved = self.root / 'another machine'
        folder.rename(moved)
        proc = subprocess.run([sys.executable, '-I', str(moved / 'restore_surface_paths.py'), str(moved)],
                              cwd=moved, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_surface_coordinates(moved)
        # Both the ordinary and reflected close-up retain the same sampled world positions.
        import label_port as LP
        samples = []
        for ws in (self.ws, moved / 'workspace'):
            sheet = LP.Sheet(ws, 'S1')
            samples.append(sheet.cells(np.array([5, 33]), np.array([10, 710])))
            for block in sheet.blocks:
                for xyz in block['xyz']:
                    LP.TV.close_view(xyz)
        for original, relocated in zip(samples[0], samples[1]):
            np.testing.assert_array_equal(original, relocated)
        installed = Z.install(rec['zip'], self.root / 'installed', cfg=self.cfg)
        sheet = LP.Sheet(installed / 'workspace', 'S1')
        actual = sheet.cells(np.array([5, 33]), np.array([10, 710]))
        for before, after in zip(samples[0], actual):
            np.testing.assert_array_equal(before, after)
        for block in sheet.blocks:
            for xyz in block['xyz']:
                LP.TV.close_view(xyz)

    def test_missing_coordinate_refuses_publication_and_unsafe_reference_refuses_relocation(self):
        (self.root / 'surfaces/512/surface_tifxyz/z.tif').unlink()
        with self.assertRaises(FileNotFoundError):
            P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage')
        self.assertFalse(self.destination.exists())
        before = self.cp.read_bytes()
        Z.R.H.write(self.root / 'SURFACES.json', dict(schema='annotation-surfaces-v1', references=[
            dict(json=self.cp.name, pointer=['workspace'], path='../escape', kind='output')]))
        with self.assertRaises(ValueError):
            AS.relocate(self.root)
        self.assertEqual(self.cp.read_bytes(), before)

    def test_dry_run_and_exact_selection_write_nothing(self):
        rec = P.pack(Z, 'a_rows', self.cp, self.destination, dry_run=True)
        self.assertEqual(rec['lines'], ['A_rows'])
        self.assertFalse(self.destination.exists())
        for name in ('S', 'A*', 'B', '../S1'):
            with self.assertRaises(ValueError):
                P.pack(Z, name, self.cp, self.destination, dry_run=True)

    def test_named_runs_do_not_scan_unrelated_history(self):
        original = Z.run_models
        def only_selected(path):
            self.assertEqual(Path(path).name, 'r02')
            return original(path)
        with mock.patch.object(Z, 'run_models', side_effect=only_selected):
            self.assertEqual([p.name for p in Z.choose_runs(self.ws, 'r02')], ['r02'])
            self.assertEqual(Z.choose_runs(self.ws, 'none'), [])

    def test_explicit_completed_run_keeps_only_its_model_and_maps(self):
        rec = P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage', runs='r02')
        self.assertEqual(rec['runs'], 'r02')
        with zipfile.ZipFile(rec['zip']) as z:
            members = z.namelist()
            self.assertTrue(any('/r02/' in name and name.endswith('/model.pth') for name in members))
            self.assertTrue(any('_ftall-r02_' in name for name in members))
            self.assertFalse(any('/r01/' in name or '_ftall-r01_' in name for name in members))
        for runs in ('r99', 'r404', 'r02,../r01', ''):
            with self.assertRaisesRegex(ValueError, 'completed fine-tunes with maps'):
                P.pack(Z, 'S1', self.cp, self.destination, dry_run=True, runs=runs)
        Z.R.H.write(self.ws / 'finetune/r02/status.json', dict(done=False, stage='maps'))
        with self.assertRaisesRegex(ValueError, 'completed fine-tunes with maps'):
            P.pack(Z, 'S1', self.cp, self.destination, dry_run=True, runs='r02')

    def test_worker_volume_snapshot_stays_out_without_losing_training_provenance(self):
        run = self.ws / 'finetune/r02'
        volumes = run / 'offload/input/volumes'
        array = volumes / 'v0'
        array.mkdir(parents=True)
        (array / '.zarray').write_text('{}')
        (array / '0.0.0').write_bytes(b'raw CT voxels')
        extra = run / 'offload/other.zarr'
        extra.mkdir()
        (extra / '0.0.0').write_bytes(b'other raw voxels')
        (run / 'stack.npy').write_bytes(b'depth layers')
        provenance = run / 'offload/bundle.json'
        provenance.write_text('{"snapshot":"hash and source provenance"}')
        labels = run / 'offload/input/workspace/labels/A_edits.jsonl'
        labels.parent.mkdir(parents=True)
        labels.write_text('{"frozen":"training labels"}\n')
        original = os.scandir
        def no_volume_walk(path):
            self.assertFalse(Path(path).is_relative_to(volumes))
            self.assertFalse(Path(path).is_relative_to(extra))
            return original(path)
        with mock.patch.object(os, 'scandir', no_volume_walk):
            rec = P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage', runs='r02')
        with zipfile.ZipFile(rec['zip']) as z:
            top = Z.zip_layout(z)
            prefix = f'{top}/workspace/finetune/r02/'
            self.assertEqual(z.read(prefix + 'offload/bundle.json'), provenance.read_bytes())
            self.assertEqual(z.read(prefix + 'offload/input/workspace/labels/A_edits.jsonl'), labels.read_bytes())
            self.assertFalse(any('/volumes/' in name or '/other.zarr/' in name
                                 or name.endswith('/stack.npy') for name in z.namelist()))
        # An explicitly volume-carrying export retains the original behavior.
        self.assertIn(array / '0.0.0', list(Z.run_files(run, volume=True)))

    def test_omitted_volume_is_never_stat_ed_during_a_rebuild(self):
        (self.ws / 'regions/A/stack.part.npy').write_bytes(b'active depth rebuild')
        original = Path.is_file
        def avoid_volume_stat(path):
            self.assertNotIn(path.name, Z.VOLUME_PACK_FILES)
            return original(path)
        with mock.patch.object(Path, 'is_file', avoid_volume_stat):
            rec = P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage')
        self.assertTrue(Path(rec['zip']).is_file())

    def test_read_ahead_preserves_bytes_and_rejects_short_reads(self):
        path = self.root / 'surface bytes.tif'
        data = np.random.default_rng(44).integers(0, 256, 1048613, dtype=np.uint8).tobytes()
        path.write_bytes(data)
        chunks = list(Z.file_chunks(path, len(data), chunk_size=8192, workers=4))
        self.assertEqual(b''.join(chunks), data)
        self.assertTrue(all(len(x) == 8192 for x in chunks[:-1]))
        with self.assertRaisesRegex(RuntimeError, 'short read'):
            list(Z.file_chunks(path, len(data) + 10, chunk_size=8192, workers=4))

    def test_missing_base_fails_before_export(self):
        self.cfg['model']['sha256'] = '0' * 64
        Z.R.H.write(self.cp, self.cfg)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            P.pack(Z, 'S1', self.cp, self.destination, staging=self.root / 'stage')
        self.assertFalse(self.destination.exists())
        self.assertFalse((self.root / 'stage').exists())

    def test_publication_refuses_overwrite_or_changed_copy(self):
        source = self.root / 'source.zip'
        source.write_bytes(b'original')
        target = self.destination / 'result.zip'
        sha = hashlib.sha256(b'original').hexdigest()
        published, actual_sha = P.publish(source, target)
        self.assertEqual(published, target)
        self.assertEqual(actual_sha, sha)
        with self.assertRaises(FileExistsError):
            P.publish(source, target, sha)
        self.assertEqual(target.read_bytes(), b'original')
        with self.assertRaisesRegex(ValueError, 'changed'):
            P.publish(source, self.destination / 'changed.zip', '0' * 64)
        self.assertEqual([p.name for p in self.destination.iterdir()], ['result.zip'])

    def test_publication_keeps_staged_zip_when_destination_cannot_fit_it(self):
        source = self.root / 'staged.zip'
        source.write_bytes(b'complete archive')
        with mock.patch.object(P.shutil, 'disk_usage', return_value=mock.Mock(free=0)):
            with self.assertRaisesRegex(OSError, 'completed ZIP remains'):
                P.publish(source, self.destination / 'offline.zip')
        self.assertEqual(source.read_bytes(), b'complete archive')
        self.assertFalse(self.destination.exists())

    def test_native_command_and_exit_codes(self):
        if EXE is None:
            self.skipTest('pass the annotator executable to exercise the native CLI')
        env = dict(os.environ, RV2A_CONFIG='missing-global-config.json', CUDA_VISIBLE_DEVICES='-1',
                   ORCH_JOB_ID='fixture', PYTHONUTF8='1')
        common = [str(EXE), '--pack-result']
        help_result = subprocess.run(common + ['--help'], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn('--dropbox', help_result.stdout)
        command = common + ['S1', '--config', str(self.cp), '--output-dir', str(self.destination),
                            '--staging', str(self.root / 'staging with spaces')]
        run = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('"status": "complete"', run.stdout)
        archives = list(self.destination.glob('*.zip'))
        self.assertEqual(len(archives), 1)
        self.assertFalse(Z.verify(archives[0])['bad'])
        run = subprocess.run(common + ['missing sheet', '--config', str(self.cp), '--dropbox',
                                       str(self.root / 'never created')],
                             capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(run.returncode, 1)
        self.assertIn('No served sheet or line', run.stderr)
        self.assertFalse((self.root / 'never created').exists())


if __name__ == '__main__':
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        EXE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
