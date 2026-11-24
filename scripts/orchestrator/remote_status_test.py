"""Remote completion regression tests, including a full-disk write via /dev/full."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import selftest_scratch as S
import remote_status as R


class CompletionTests(unittest.TestCase):
    def test_missing_empty_invalid_and_valid_exit(self):
        with S.scratch('remote_status_receipts') as d:
            self.assertEqual(R.status(d)['state'], 'absent')
            for raw in ['', '{"exit":', '[]', '{"exit":false,"reason":"exited"}', '{"exit":999,"reason":"exited"}']:
                (d / 'exit.json').write_text(raw)
                self.assertEqual(R.status(d)['state'], 'absent', raw)
            (d / 'exit.json').write_text('{"exit":3,"reason":"exited"}')
            self.assertEqual(R.status(d)['exit'], 3)

    def test_pid_reuse_boot_change_and_zombie(self):
        with S.scratch('remote_status_identity') as d:
            proc, job = d / 'proc', d / 'job'
            job.mkdir()
            (proc / 'sys/kernel/random').mkdir(parents=True)
            (proc / 'sys/kernel/random/boot_id').write_text('boot-one')
            (proc / '123').mkdir()
            fields = ['S'] + ['0'] * 18 + ['456']
            (proc / '123/stat').write_text('123 (a name with ) parentheses) ' + ' '.join(fields))
            ident = R.identity(123, proc)
            self.assertEqual(ident, dict(pid=123, start_ticks=456, boot_id='boot-one'))
            (job / 'runner_identity.json').write_text(json.dumps(ident))
            self.assertEqual(R.status(job, proc)['state'], 'running')
            fields[19] = '457'
            (proc / '123/stat').write_text('123 (replacement) ' + ' '.join(fields))
            self.assertEqual(R.status(job, proc)['state'], 'absent')
            fields[19] = '456'
            (proc / '123/stat').write_text('123 (original) ' + ' '.join(fields))
            (proc / 'sys/kernel/random/boot_id').write_text('boot-two')
            self.assertEqual(R.status(job, proc)['state'], 'absent')
            (proc / 'sys/kernel/random/boot_id').write_text('boot-one')
            fields[0] = 'Z'
            (proc / '123/stat').write_text('123 (zombie) ' + ' '.join(fields))
            self.assertEqual(R.status(job, proc)['state'], 'absent')

    @unittest.skipUnless(sys.platform == 'linux', 'Linux runner integration')
    def test_runner_disk_full_completion(self):
        with S.scratch('remote_status_full_disk') as d:
            (d / 'cmd.sh').write_text('exit 3\n')
            (d / 'exit.json.tmp').symlink_to('/dev/full')
            r = subprocess.run(['bash', str(ROOT / 'scripts/orchestrator/remote_run.sh'), str(d), '60'],
                               cwd=ROOT, capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 74, r.stderr)
            self.assertFalse((d / 'exit.json').exists())
            self.assertEqual(R.status(d)['state'], 'absent')

    @unittest.skipUnless(sys.platform == 'linux', 'Linux runner integration')
    def test_runner_refuses_start_without_identity(self):
        with S.scratch('remote_status_full_start') as d:
            (d / 'cmd.sh').write_text('touch "' + str(d / 'must_not_run') + '"\n')
            (d / 'runner_identity.json').symlink_to('/dev/full')
            r = subprocess.run(['bash', str(ROOT / 'scripts/orchestrator/remote_run.sh'), str(d), '60'],
                               cwd=ROOT, capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 97, r.stderr)
            self.assertFalse((d / 'must_not_run').exists())

    @unittest.skipUnless(sys.platform == 'linux', 'Linux runner integration')
    def test_disk_floor_refuses_before_start(self):
        with S.scratch('remote_status_disk_floor') as d:
            (d / 'cmd.sh').write_text('touch "' + str(d / 'must_not_run') + '"\n')
            r = subprocess.run(['bash', str(ROOT / 'scripts/orchestrator/remote_run.sh'), str(d), '60', '1000000000'],
                               cwd=ROOT, capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse((d / 'must_not_run').exists())
            self.assertEqual(R.status(d)['exit'], 75)
            self.assertEqual(R.status(d)['reason'], 'disk_floor')

    @unittest.skipUnless(sys.platform == 'linux', 'Linux runner integration')
    def test_disk_floor_stops_running_group(self):
        with S.scratch('remote_status_disk_fall') as d:
            fake = d / 'bin'
            fake.mkdir()
            df = fake / 'df'
            df.write_text('#!/bin/bash\nif [ -e "' + str(d / 'started') + '" ]; then free=1; else free=999999999; fi\n'
                          'echo "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
                          'echo "test 1000000000 1 $free 1% /"\n')
            df.chmod(0o755)
            (d / 'cmd.sh').write_text('touch "' + str(d / 'started') + '"\nexec sleep 120\n')
            r = subprocess.run(['bash', str(ROOT / 'scripts/orchestrator/remote_run.sh'), str(d), '60', '100'], cwd=ROOT,
                               env=dict(os.environ, PATH=str(fake) + os.pathsep + os.environ['PATH']),
                               capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((d / 'started').exists())
            self.assertEqual(R.status(d)['reason'], 'disk_floor')
            self.assertNotEqual(R.status(d)['exit'], 0)
            self.assertFalse(R.active(d, 'command'))


if __name__ == '__main__':
    unittest.main()
