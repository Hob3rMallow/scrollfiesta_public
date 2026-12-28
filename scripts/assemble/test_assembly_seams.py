"""Physical seam witnesses and proposed release identity."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_audit
import selftest_scratch as st
from assemble import check_assembly_seams as seams


class SeamCases(unittest.TestCase):
    def test_separate_review_for_recovered_rim(self):
        with st.scratch('seam_scopes') as root:
            catalogs = root/'cases'
            catalogs.mkdir()
            plans = []
            (root/'run_layer_assembly.json').write_text(json.dumps(dict(engine_sha256='x')))
            for name, scope in [('main', {}), ('boundary', dict(seam_scope='rim'))]:
                (catalogs/(name+'.json')).write_text(json.dumps(dict(scroll='Demo', **scope)))
                plan = root/(name+'.json')
                plan.write_text(json.dumps(dict(sheet='Demo_test', review_dir=name, assembly_run=str(root),
                                                **scope)))
                plans.append(plan)
            def replay(catalog, review):
                self.assertEqual(catalog.stem, review.name)
                return dict(cases_sha256='test', layout=str(review), passed=True,
                            cases=[dict(name='join', checked=1, failures=[])])
            with patch.object(seams, 'run', side_effect=replay):
                role = 'asm_ribbon_assembly'
                with self.assertRaisesRegex(ValueError, 'rim'):
                    seams.qualification(role, dict(sha256='x'), plans[:1], catalogs)
                result = seams.qualification(role, dict(sha256='x'), plans, catalogs)
                self.assertEqual({r['seam_scope'] for r in result}, {None, 'rim'})

    def test_sealed_windows_driver(self):
        with st.scratch('assembly_identity') as root:
            path = root/'inventory.json'
            data = json.dumps(dict(engine=dict(path='program', sha256='actual'))).encode()
            path.write_bytes(data)
            record = dict(schema='layer-assembly-driver-v2', engine='program', status='complete',
                          completed_through='assembly',
                          input_identity=dict(path=str(path), sha256=seams.hashlib.sha256(data).hexdigest()))
            self.assertEqual(seams.assembly_digest(record), 'actual')
            for args in [dict(status='failed'), dict(engine='substitute'), dict(engine_sha256='claimed')]:
                with self.assertRaises(ValueError):
                    seams.assembly_digest({**record, **args})
            path.write_bytes(data+b' ')
            with self.assertRaisesRegex(ValueError, 'changed'):
                seams.assembly_digest(record)

    def test_screen_cannot_qualify_a_release(self):
        pair = [[1, 0, 0], [1, 2, 0]]
        probe = dict(schema='native-seam-candidates-v1', comparisons=[
            dict(status='compared', cubes=['a', 'b'], contacts=[
                 dict(opposed=False, pair=pair), dict(opposed=True, pair=pair)]),
            dict(status='missing', cubes=['c', None], contacts=[])])
        with st.scratch('seam_screen') as root:
            path = root/'contacts.json'
            path.write_text(json.dumps(probe))
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                seams.run(path, root)
            with patch.object(seams, 'project', return_value=[None, None]):
                result = seams.run(path, root, screen=True)
            self.assertEqual((result['opposed'], result['missing_sides']), (1, 1))
            self.assertNotIn('passed', result)
            self.assertEqual(result['cases'][0]['checked'], 1)
            self.assertEqual(result['cases'][0]['failures'][0]['reason'], 'missing or ambiguous face')

    def test_inside_not_nearest_or_orphan(self):
        tri = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]],
                        [[0., 0, 0], [0, 0, 0], [0, 1, 0]]])
        hit, weights = seams.face_hits(np.array([.25, .5, 0.]), tri, .002)
        self.assertEqual(hit.tolist(), [0])
        np.testing.assert_allclose(weights, [[.25, .25, .5]])
        for p in ([.25, .5, .1], [.7, .4, 0]):
            self.assertFalse(len(seams.face_hits(np.array(p), tri, .002)[0]))

    def test_split_jump_duplicate_and_missing(self):
        pair = [[0, 0, 0], [0, 0, 3]]
        catalog = [dict(name='keep', expect='continuous', pairs=[pair]),
                   dict(name='avoid', expect='separate', pairs=[pair])]
        points = np.array(pair*2)
        addresses = [(1, np.array([0, 0])), (1, np.array([0, 3])),
                     (1, np.array([0, 0])), (2, np.array([0, 3]))]
        self.assertFalse(any(c['failures'] for c in seams.assess(catalog, points, addresses)))
        for i, replacement, why in [(1, addresses[3], 'split'), (0, None, 'missing'),
                                    (1, (1, np.array([7, 9])), 'discontinuous'),
                                    (3, addresses[1], 'conflicting')]:
            trial = list(addresses)
            trial[i] = replacement
            failure = seams.assess(catalog, points, trial)[i//2]['failures']
            self.assertIn(why, failure[0]['reason'])

    def test_candidate_identity_and_promotion(self):
        with st.scratch('seam_promotion') as root:
            folder = root/'configs'/'assembly_seams'
            folder.mkdir(parents=True)
            (folder/'demo.json').write_text(json.dumps(dict(scroll='Demo')))
            record = root/'run_layer_assembly.json'
            record.write_text(json.dumps(dict(engine_sha256='real')))
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(sheet='Demo_42', assembly_run=str(root), review_dir=str(root),
                                            engines=dict(asm_ribbon=dict(sha256='different')))))
            role = 'asm_ribbon_assembly'
            proof = dict(cases_sha256='c', layout='review', passed=True,
                         cases=[dict(name='join', checked=2, failures=[])])
            with patch.object(seams, 'run', return_value=proof) as replay:
                with self.assertRaisesRegex(ValueError, 'candidate ran'):
                    seams.qualification(role, dict(sha256='different'), [plan], folder)
                with self.assertRaisesRegex(ValueError, 'candidate ran'):
                    seams.qualification(role, dict(sha256='real', twins=dict(worker=dict(sha256='new'))),
                                        [plan], folder, previous=dict(sha256='real'))
                replay.assert_not_called()
                self.assertEqual(seams.qualification(role, dict(sha256='local',
                                 twins=dict(worker=dict(sha256='real'))), [plan], folder)[0]['witnesses'], 2)
                old = dict(engine='a', path='a', sha256='old')
                hit = dict(engine='b', path='b', sha256='real')
                reg = dict(roles={role: dict(record=old, candidates=[hit])})
                registry = root / 'configs/engines.json'
                registry.write_text(json.dumps(reg))
                original = registry.read_bytes()
                with patch.object(engine_audit, 'ROOT', root):
                    with self.assertRaisesRegex(ValueError, 'seam evidence'):
                        engine_audit.promote(role, 'b', 'test', path=registry)
                    proof['passed'] = False
                    with self.assertRaisesRegex(ValueError, 'replay failed'):
                        engine_audit.promote(role, 'b', 'test', path=registry, seam_plans=[plan])
                    self.assertEqual(registry.read_bytes(), original)
                    proof['passed'] = True
                    new, previous = engine_audit.promote(role, 'b', 'test', path=registry, seam_plans=[plan])
                    self.assertEqual(new['seam_replay'][0]['witnesses'], 2)
                    saved = json.loads(registry.read_bytes())['roles'][role]
                    self.assertEqual(saved['record'], new)
                    self.assertEqual(saved['superseded'][0], previous)
                    self.assertEqual(previous['sha256'], 'old')


if __name__ == '__main__':
    unittest.main()
