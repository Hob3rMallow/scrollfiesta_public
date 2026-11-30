"""Check scheduler placement without connecting to an SSH host or starting training."""
from pathlib import Path
import os
import unittest
from unittest.mock import patch

import ink_round_parallel as maps


class MapWorkerTests(unittest.TestCase):
    def test_annotation_worker_selection(self):
        toolchain = maps.M.D.TE
        with (patch.dict(os.environ, {'ORCH_MACHINE': '', 'SCROLLFIESTA_WORKER': ''}),
              patch.object(toolchain, 'remote_machines', return_value={'lab': {}, 'backup': {}})):
            with self.assertRaises(ValueError):
                toolchain.ssh_worker()
            os.environ['SCROLLFIESTA_WORKER'] = 'backup'
            self.assertEqual(toolchain.ssh_worker(), 'backup')
            os.environ['ORCH_MACHINE'] = 'lab'
            self.assertEqual(toolchain.ssh_worker(), 'lab')
            self.assertEqual(toolchain.ssh_worker('backup'), 'backup')
            with self.assertRaises(ValueError):
                toolchain.ssh_worker('absent')
        with (patch.dict(os.environ, {'ORCH_MACHINE': '', 'SCROLLFIESTA_WORKER': ''}),
              patch.object(toolchain, 'remote_machines', return_value={'solo': {}})):
            self.assertEqual(toolchain.ssh_worker(), 'solo')

    def test_named_worker_and_local_card_can_share_a_name(self):
        workers = {'box': {'gpus': [{'name': 'cuda'}], 'map_workers': 2, 'map_gpu_mem_gb': 6},
                   'cpu-box': {'gpus': []}}
        with (patch.object(maps.M.D.TE, 'remote_machines', return_value=workers),
              patch.object(maps.M.D.TE, 'machine', return_value={'gpus': [{'name': 'box'}]})):
            self.assertEqual(maps.worker_targets(), ['ssh:box', 'ssh:box', 'local:box'])
            local = maps.worker_spec(Path('ws'), Path('run'), 1, 'local:box', 0)['resources']
            remote = maps.worker_spec(Path('ws'), Path('run'), 1, 'ssh:box', 1)['resources']
            self.assertEqual(local['gpu'], 'box')
            self.assertNotIn('machine', local)
            self.assertEqual((remote['machine'], remote['gpu_mem_gb']), ('box', 6))
            self.assertEqual(maps.remote_name('box'), 'box')
            self.assertEqual(maps.worker_targets(machine='box'), ['ssh:box', 'ssh:box'])
            with self.assertRaises(ValueError):
                maps.worker_targets(machine='cpu-box')

    def test_local_only_and_remote_only(self):
        with (patch.object(maps.M.D.TE, 'remote_machines', return_value={}),
              patch.object(maps.M.D.TE, 'machine', return_value={'gpus': [{'name': 'gpu0'}]})):
            self.assertEqual(maps.worker_targets(), ['local:gpu0'])
        with (patch.object(maps.M.D.TE, 'remote_machines', return_value={'gpu-box': {'gpus': [{}]}}),
              patch.object(maps.M.D.TE, 'machine', return_value={})):
            self.assertEqual(maps.worker_targets(), ['ssh:gpu-box'])


if __name__ == '__main__':
    unittest.main()
