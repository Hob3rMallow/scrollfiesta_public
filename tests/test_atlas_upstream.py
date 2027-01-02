"""Offline tests for the F0 and Atlas asset helper. No torch, GPU or model downloads."""
import ast
import contextlib
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_atlas_upstream as assets


def digest(data):
    return hashlib.sha256(data).hexdigest()


class FrozenInputs(unittest.TestCase):
    def test_downloads_match_the_predictors_own_pins(self):
        source = ROOT / "engines/surface_prediction/socratic_method/atlas/models.py"
        pins = {node.targets[0].id: node.value.value for node in ast.parse(source.read_bytes()).body
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)}
        tree = hashlib.sha256()
        for name in sorted(assets.DINOVOL):
            url, sha = assets.FILES[name]
            self.assertTrue(url.endswith("/" + name))
            tree.update(name.encode() + b"\0" + bytes.fromhex(sha))
        self.assertEqual(tree.hexdigest(), pins["VILLA_SHA"])
        self.assertEqual(assets.FILES["model.py"][1], pins["MODEL_SHA"])
        self.assertEqual(assets.FILES["g256.pt"][1], pins["BASE_SHA"])
        self.assertEqual(assets.FILES["atlas-mini-h.safetensors"][1], pins["ATLAS_SHA"])
        self.assertEqual(assets.F0_SHA, pins["F0_SHA"])


class Preparation(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.old = Path(self.temp) / "old"
        self.new = Path(self.temp) / "new"
        self.src = "dinovol_2/example.py"
        self.code = b"pass\n"
        self.f0 = Path(self.temp) / "f0.pt"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(assets, "DINOVOL", {self.src: digest(self.code)}))
        self.enterContext(patch.object(assets, "FILES", {
            self.src: ("code", digest(self.code)),
            "g256.pt": ("teacher", digest(b"weights")),
        }))
        self.enterContext(patch.object(assets, "F0_SHA", digest(b"f0")))
        self.fetch = self.enterContext(patch.object(assets, "urlopen"))

    def test_repair_into_a_clean_folder(self):
        (self.old / "dinovol_2").mkdir(parents=True)
        (self.old / self.src).write_bytes(b"pass\r\n")
        (self.old / "dinovol_2/extra.py").write_bytes(b"")
        (self.old / "g256.pt").write_bytes(b"weights")
        self.fetch.side_effect = [io.BytesIO(self.code), io.BytesIO(b"f0")]
        assets.prepare(self.new, reuse=self.old, f0=self.f0)
        self.assertEqual([c.args[0] for c in self.fetch.call_args_list], ["code", assets.F0])
        self.assertEqual((self.old / self.src).read_bytes(), b"pass\r\n")
        self.assertFalse((self.new / "dinovol_2/extra.py").exists())
        assets.prepare(self.new, check=True, f0=self.f0)

    def test_diagnostics_are_offline_and_do_not_overwrite(self):
        (self.old / "dinovol_2").mkdir(parents=True)
        (self.old / self.src).write_bytes(b"pass\r\n")
        (self.old / "dinovol_2/other.py").write_bytes(b"")
        (self.old / "dinovol_2/ignored.pyc").write_bytes(b"")
        self.f0.write_bytes(b"pointer")
        with self.assertRaises(ValueError) as error:
            assets.prepare(self.old, check=True, f0=self.f0)
        message = str(error.exception)
        for reason in ["CRLF", self.src, "other.py", "Missing g256.pt", "Wrong SHA-256", "f0.pt"]:
            self.assertIn(reason, message)
        self.assertNotIn("ignored.pyc", message)
        with self.assertRaisesRegex(ValueError, "CRLF"):
            assets.prepare(self.old)
        self.assertEqual((self.old / self.src).read_bytes(), b"pass\r\n")
        self.fetch.assert_not_called()

    def test_failed_download_can_resume_without_partial_files(self):
        self.fetch.side_effect = [io.BytesIO(self.code), io.BytesIO(b"truncated"), io.BytesIO(b"weights")]
        with self.assertRaisesRegex(ValueError, "Wrong SHA-256 for g256.pt"):
            assets.prepare(self.new)
        self.assertEqual(list(self.new.iterdir()), [self.new / "dinovol_2"])
        assets.prepare(self.new)
        assets.prepare(self.new, check=True)
        self.assertEqual([c.args[0] for c in self.fetch.call_args_list], ["code", "teacher", "teacher"])

    def test_mistyped_reuse_directory_does_not_trigger_downloads(self):
        with self.assertRaisesRegex(ValueError, "--reuse"):
            assets.prepare(self.new, reuse=self.old)
        self.fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
