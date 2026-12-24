"""Certified sparse scanner mapping. A lost measured chunk must never turn into fill."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from global_closeup_native_prep import scanner, verified_fill, sha


class ScannerPolicy(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.raw = self.base/"raw.zarr"
        self.first = self.raw/"0/0/0/0"
        self.first.parent.mkdir(parents=True)
        self.first.write_bytes(bytes([19])*128**3)
        self.job = dict(id="test", socratic_atlas="a"*64)
        self.record = self.base/("a"*64+".json")
        shape = [128,128,384]
        spec = dict(shape=shape, chunks=[128]*3, dtype="|u1", fill_value=0,
                    order="C", dimension_separator="/", compressor=None, filters=None)
        path = self.raw/"0/.zarray"
        path.write_text(json.dumps(spec))
        ct, scan = scanner(self.raw)
        self.data = dict(schema="global-scanner-inventory-v1", id="test", campaign="a"*64,
                         metadata=sha(path), shape=shape, tiles=1, inventory="b"*64,
                         occupancy=hashlib.sha256(bytes([1])).hexdigest(),
                         root=str(self.raw), identity=scan["identity"],
                         box=[0,1,0,1,0,2], implicit=1)

    def apply(self, ct, scan):
        self.record.write_text(json.dumps(self.data))
        return verified_fill(self.raw, ct, scan, self.job, self.base)

    def test_only_certified_region_filled(self):
        ct, scan = scanner(self.raw)
        real = ct[1][0,0,0]
        result = self.apply(ct, scan)
        self.assertEqual(result["sparse"]["implicit"], 1)
        self.assertEqual(len(ct[2]), 2)
        self.assertEqual(ct[1].tolist(), [[[real,ct[2][1].ctypes.data,0]]])
        self.assertFalse(ct[2][1].flags.writeable)
        self.assertFalse(np.any(ct[2][1]))
        self.assertEqual(list(self.first.parent.iterdir()), [self.first])

    def test_no_policy_keeps_strict_table(self):
        ct, scan = scanner(self.raw)
        self.assertEqual(verified_fill(self.raw,ct,scan,self.job,self.base),scan)
        self.assertEqual(np.count_nonzero(ct[1]),1)

    def test_wrong_address_even_when_count_matches(self):
        ct, scan = scanner(self.raw)
        ct[1][0,0,:] = [0,ct[1][0,0,0],0]
        with self.assertRaisesRegex(ValueError, "tiles differ"):
            self.apply(ct, scan)
        self.assertEqual(len(ct[2]),1)

    def test_missing_measured_chunk(self):
        ct, scan = scanner(self.raw)
        ct[1][0,0,0] = 0
        with self.assertRaisesRegex(ValueError, "tiles differ"):
            self.apply(ct, scan)
        self.assertFalse(ct[1].any())

    def test_wrong_campaign_grid_count_or_scanner_identity(self):
        ct, scan = scanner(self.raw)
        for key, value in (("campaign","c"*64), ("identity","d"*64), ("id","other"),
                           ("box",[0,1,0,1,0,4]), ("implicit",2), ("metadata","e"*64)):
            with self.subTest(field=key):
                original = self.data[key]
                self.data[key] = value
                with self.assertRaises(ValueError):
                    self.apply(ct, scan)
                self.assertEqual(np.count_nonzero(ct[1]),1)
                self.data[key] = original

    def test_nonzero_zarr_fill_cannot_use_zero_tile(self):
        ct, scan = scanner(self.raw)
        path = self.raw/"0/.zarray"
        data = json.loads(path.read_bytes())
        data["fill_value"] = 3
        path.write_text(json.dumps(data))
        self.data["metadata"] = sha(path)
        with self.assertRaisesRegex(ValueError, "Changed scanner"):
            self.apply(ct, scan)
        with self.assertRaisesRegex(ValueError, "Unsupported CT grid"):
            scanner(self.raw)


if __name__ == "__main__":
    unittest.main()
