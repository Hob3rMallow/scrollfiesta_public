"""closeup_seed.header: the two native mesh formats, and every way a file can disagree with its own header."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/first_letters')]
import closeup_seed as seed


def mesh(wide=False, **change):
    """Three vertices, one face, float64 UV."""
    nv, nf, uv = 3, 1, 16
    h = dict(magic=b'VESMESH2' if wide else b'VESMESH1', version=2 if wide else 1, endian=0x01020304,
             flags=7 if wide else 3, size=64, nv=nv, nf=nf, vo=64, uo=64 + 12*nv, fo=64 + (12 + uv)*nv)
    body = bytes((12 + uv)*nv + (24 if wide else 12)*nf)
    h.update(change)
    return seed.HEADER.pack(*h.values()) + body


class Header(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.vmesh'
            path.write_bytes(data)
            return seed.header(path)

    def test_both_formats(self):
        for wide in (False, True):
            h = self.read(mesh(wide))
            self.assertEqual((h['nv'], h['nf'], h['uo'], h['fo']), (3, 1, 100, 148))

    def test_disagreements(self):
        bad = [mesh(False, version=2), mesh(True, version=1), mesh(False, flags=7), mesh(True, flags=3),
               mesh(True, flags=4), mesh(True, magic=b'VESMESH1'), mesh(False, magic=b'VESMESH2'),
               mesh(False, magic=b'VESMESH3'), mesh(True)[:-1], mesh(True) + b'\0', mesh(False) + bytes(12), mesh()[:40]]
        for data in bad:
            with self.assertRaises(ValueError):
                self.read(data)


if __name__ == '__main__':
    unittest.main()
