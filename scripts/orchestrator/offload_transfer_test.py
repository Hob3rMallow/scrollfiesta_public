"""A noisy full-disk receiver and a timed-out transfer must fail without hanging."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import offload as O
import remote_job
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import selftest_scratch as S


def transfer_host(root):
    return SimpleNamespace(locate=lambda machine, path: ((str(root), 'remote'), Path(path).name),
                           shell_path=remote_job.shell_path, ssh=lambda *args, **kwargs: (0, b'', ''),
                           tool=lambda name, machine: 'unused-ssh')


class TransferTests(unittest.TestCase):
    def test_large_receiver_stderr_does_not_deadlock(self):
        with S.scratch('offload_diskfull') as root:
            source=root/'chunk';source.write_bytes(b'x'*131072)
            rj = transfer_host(root)
            launch=subprocess.Popen
            code='import sys;sys.stderr.write("disk full\\n"*250000);sys.stderr.flush();sys.stdin.buffer.read();sys.exit(1)'
            def receiver(cmd,**kwargs):return launch([sys.executable,'-c',code],**kwargs)
            with patch.object(subprocess,'Popen',side_effect=receiver):
                self.assertIsNone(O.push_inputs(rj,dict(name='test',ssh='test'),[str(source)]))

    def test_timeout_is_reported_and_child_is_reaped(self):
        import io
        with S.scratch('offload_timeout') as root:
            source=root/'chunk';source.write_bytes(b'bytes')
            rj = transfer_host(root)
            class Child:
                def __init__(self):self.stdin=io.BytesIO();self.killed=False;self.waits=0
                def poll(self):return None if not self.killed else -1
                def kill(self):self.killed=True
                def wait(self,timeout=None):
                    self.waits+=1
                    if not self.killed:raise subprocess.TimeoutExpired('test',timeout)
                    return -1
            child=Child()
            with patch.object(subprocess,'Popen',return_value=child):
                self.assertIsNone(O.push_inputs(rj,dict(name='test',ssh='test'),[str(source)]))
            self.assertTrue(child.killed);self.assertEqual(child.waits,2)


if __name__=='__main__':unittest.main()
