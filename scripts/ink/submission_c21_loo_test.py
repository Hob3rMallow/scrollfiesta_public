"""Candidate crops must retain complete, correctly translated source geometry."""
import json
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selftest_scratch as S
import submission_c21_loo as L
import sheet_holdout as H


class CandidateGeometryTests(unittest.TestCase):
    def test_audited_ownership_source_must_remain_unchanged(self):
        import sheet_colour_mask as SCM
        with S.scratch('c21_mask_source_audit') as root:
            spec=dict(box='boxA',colours='frozen-source')
            audit=dict(files={},sources={'boxA':dict(setting=spec,generation='generation-a')},engine_sha256='engine-a')
            L.write(root/'masking_source_audit.json',audit)
            manifest=dict(sources={},runtime=dict(path=str(root/'code_binding.json')))
            with patch.object(SCM,'setting',return_value=spec),patch.object(SCM,'source_signature',return_value='generation-a') as signature, \
                 patch.object(SCM,'engine',return_value={'sha256':'engine-a'}) as engine:
                L.check_sources(manifest)
                signature.return_value='changed-generation'
                with self.assertRaisesRegex(ValueError,'ownership source changed'):L.check_sources(manifest)
                signature.return_value='generation-a';engine.return_value={'sha256':'changed-engine'}
                with self.assertRaisesRegex(ValueError,'ownership engine changed'):L.check_sources(manifest)

    def fixture(self, root):
        region = root / 'region'; region.mkdir()
        valid = np.zeros((10, 16), np.uint8)
        valid[1:7, 1:7] = 255; valid[3:9, 8:14] = 255
        Image.fromarray(valid).save(region / 'valid.png')
        fragments = [dict(piece=-1,crop=[1,1,7,7], source=[100,2,106,8], closeup='first'),
                     dict(piece=-2,crop=[8,3,14,9], source=[200,1,206,7], closeup='second')]
        blocks = []
        arrays = []
        for i, start in enumerate((100, 200)):
            mesh = root / f'block{i}'; mesh.mkdir()
            tifffile.imwrite(mesh / 'mask.tif', np.full((10,6), 255, np.uint8))
            values = np.arange(60, dtype=np.float32).reshape(10,6) + start
            for axis in 'xyz': tifffile.imwrite(mesh / f'{axis}.tif', values)
            ledger = root / f'block{i}_ledger.json'
            ledger.write_text(json.dumps(dict(window=dict(col0=start, col1=start+6))))
            blocks.append(dict(ledger=str(ledger), col0=start, col1=start+6))
            arrays.append(values)
        report = root / 'layers_report.json'; report.write_text(json.dumps(dict(blocks=blocks)))
        reg = dict(name='PHercTEST_line01', path=region, width=16, height=10, fragments=fragments,
                   layers_report=str(report), zarr='unused')
        candidate = dict(id='candidate', region=reg['name'], display_rect=[6,4,10,8], crop_rects=[[6,4,10,8]])
        return reg, candidate, arrays

    def test_complete_fragments_and_exact_translated_coordinates(self):
        with S.scratch('c21_loo_geometry') as root:
            reg, candidate, arrays = self.fixture(root)
            q = L.snapshot_surface(reg, candidate, root / 'candidate')
            self.assertEqual(q['canvas_bounds'], [1,1,14,9])
            self.assertEqual(q['rect_canvas'], [5,3,9,7])
            self.assertEqual(q['crop_rects'], [[1,1,7,7],[8,3,14,9]])
            mask = tifffile.imread(Path(q['source']['seg']) / 'mask.tif') > 0
            self.assertEqual(mask.shape, (8,13)); self.assertEqual(int(mask.sum()), 72)
            coordinates = tifffile.imread(Path(q['source']['seg']) / 'x.tif')
            np.testing.assert_array_equal(coordinates[:6,:6], arrays[0][2:8])
            np.testing.assert_array_equal(coordinates[2:8,7:13], arrays[1][1:7])
            self.assertFalse(mask[:,6].any())
            self.assertEqual(H.packed_rectangles([reg], [q])[reg['name']], [(1,1,7,7),(8,3,14,9)])

    def test_displayed_geometry_cannot_be_missing(self):
        with S.scratch('c21_loo_missing_geometry') as root:
            reg, candidate, _ = self.fixture(root)
            mask = tifffile.memmap(root / 'block0/mask.tif')
            mask[2,0] = 0; mask.flush(); del mask
            with self.assertRaisesRegex(ValueError, 'Displayed pixels disagree'):
                L.snapshot_surface(reg, candidate, root / 'candidate')

    def test_snapshot_tolerates_map_diagnostics_but_rejects_geometry_changes(self):
        with S.scratch('c21_loo_snapshot') as root:
            ws = root / 'live'; frozen = root / 'frozen'
            live = ws / 'regions/line'; copied = frozen / 'regions/line'
            live.mkdir(parents=True); copied.mkdir(parents=True); (ws / 'labels').mkdir()
            info = dict(width=10, height=8, fragments=[], checks=dict(base_sha256='old'))
            L.write(ws / 'workspace.json', dict(regions=[dict(name='line')]))
            L.write(live / 'region.json', info)
            for folder in (live, copied): Image.fromarray(np.ones((8,10),np.uint8)).save(folder / 'valid.png')
            regions = dict(line=dict(path=str(live), training_geometry_sha256=L.training_geometry_sha(info),
                                     valid_sha256=L.I.sha(live / 'valid.png')))
            workspace_sha = L.I.sha(ws / 'workspace.json')
            info['checks'] = dict(base_sha256='new', forward_share_ge_05=.1)
            L.write(live / 'region.json', info)
            L.verify_frozen_inputs(ws, frozen, workspace_sha, regions, {})
            info['fragments'] = [dict(crop=[0,0,10,8], source=[100,0,110,8])]
            L.write(live / 'region.json', info)
            with self.assertRaisesRegex(ValueError, 'training geometry changed'):
                L.verify_frozen_inputs(ws, frozen, workspace_sha, regions, {})

    def test_pinned_runtime_preserves_original_bytes_after_live_edit(self):
        with S.scratch('c21_loo_runtime') as root:
            source = root / 'scripts/ink/recipe.py'; source.parent.mkdir(parents=True)
            source.write_bytes(b'VALUE = 1\n')
            out = root / 'output/campaign'
            record = L.pin_runtime(out, root=root)
            source.write_bytes(b'VALUE = 2\n')
            binding = L.I.read(record['path'])
            frozen = binding['files']['scripts/ink/recipe.py']
            self.assertEqual((root / frozen['frozen']).read_bytes(), b'VALUE = 1\n')
            self.assertEqual(L.I.sha(root / frozen['frozen']), frozen['sha256'])
            self.assertEqual(record['files'], 1)

    def test_saved_source_identity_and_moved_replacement_holdout(self):
        with S.scratch('c21_loo_replacement') as root:
            reg, candidate, _ = self.fixture(root)
            candidate['sheet_rects'] = [dict(piece=-1,sheet_rect=[105,5,106,8]), dict(piece=-2,sheet_rect=[200,2,202,6])]
            original = L.verify_selection_sources(reg, candidate)
            current = copy.deepcopy(reg)
            current['fragments'][0]['crop'] = [21,11,27,17]
            current['fragments'][1].update(closeup='third', crop=[38,13,44,19], source=[300,1,306,7])
            patches = [dict(id='middle', replaces_closeups=['second']),
                       dict(id='third', replaces_closeups=['middle'])]
            held = L.current_holdout_fragments(original, current, patches)
            self.assertEqual([f['crop'] for f in held], [[21,11,27,17],[38,13,44,19]])
            self.assertEqual([f['closeup'] for f in held], ['first','third'])
            self.assertEqual(original[1]['closeup'], 'second')
            reg['fragments'][0]['source'] = [1000,2,1006,8]
            with self.assertRaisesRegex(ValueError, 'no longer matches'):
                L.verify_selection_sources(reg, candidate)
            with self.assertRaisesRegex(ValueError, 'no resolved current canvas'):
                L.current_holdout_fragments(original, dict(fragments=current['fragments'][1:]), patches)


if __name__ == '__main__':
    unittest.main()
