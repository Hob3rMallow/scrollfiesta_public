"""CPU checks of the paired predictor's optional MLP volume, without model weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines/surface_prediction"))
sys.path.insert(0, str(ROOT / "scripts/flatten/neural_scroll"))
try:
    import numpy as np
    import tifffile
    import volume
    from socratic_method.atlas import engine
except ImportError as missing:
    if __name__ == "__main__":
        print(f"skipped: {missing}", file=sys.stderr)
        sys.exit(77)
    raise unittest.SkipTest(str(missing))


class PairedVolume(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.grid, self.cache, self.output = root / "grid", root / "cache", root / "output"
        raw = self.grid / "cubes_RAW"
        raw.mkdir(parents=True)
        self.manifest = self.grid / "manifest.json"
        self.info = dict(scroll="test", chunk_size=128, target_bbox_l0_zyx=[0, 128, 0, 128, 128, 384],
                         source_volume_shape_zyx=[128, 128, 384])
        self.manifest.write_text(json.dumps(self.info))
        self.level = self.grid / "source_level0.zarray"
        self.level.write_text(json.dumps({"zarr_format": 2, "dtype": "|u1", "shape": [128, 128, 384]}))
        cube = np.zeros((128,) * 3, dtype="u1")
        for x in (0, 128, 256):
            tifffile.imwrite(raw / f"z00000_y00000_x{x:05d}.tif", cube, photometric="minisblack")
        self.field = np.zeros_like(cube, dtype="f4")
        self.field[1, 2, :5] = [0.25, 0.34999, 0.35, 0.65, 1.0]
        self.model = Mock(return_value=(self.field, np.zeros_like(self.field)))
        self.name = "z00000_y00000_x00128"

    def test_reused_context_renders_at_both_origins_and_resumes(self):
        engine.run_grid(self.grid, self.cache, self.output, predictor=self.model, save_f0=True)
        self.model.assert_called_once()
        with np.load(self.cache / (self.name + ".npz")) as pair:
            # The first two near-threshold values quantize identically. Decisions use full precision.
            self.assertEqual(pair["flags"][1, 2, :5].tolist(), [0, 0, 1, 3, 3])
            self.assertEqual(pair["f0_u8"][1, 2, :5].tolist(), [64, 89, 89, 166, 255])
        resumed = self.output.with_name("resumed")
        engine.run_grid(self.grid, self.cache, resumed, predictor=self.model, save_f0=True)
        self.model.assert_called_once()
        for path in (self.output, resumed):
            v = volume.Volume(path / "f0.zarr")
            self.assertEqual(v.shape, (128, 128, 384))
            self.assertEqual(v.box((1, 2, 128), (2, 3, 133)).ravel().tolist(), [64, 89, 89, 166, 255])
            self.assertEqual(v.box((1, 2, 256), (2, 3, 261)).ravel().tolist(), [64, 89, 89, 166, 255])
            self.assertEqual(v.missing, 0)
            self.assertFalse((path / "f0.zarr/0/0/0/0").exists())
            self.assertTrue((path / "cubes_PRED/present.json").is_file())

    def test_split_job_and_corrupt_field(self):
        engine.predict_grid(self.grid, self.cache, predictor=self.model, save_f0=True)
        engine.select_grid(self.grid, self.cache, self.output, save_f0=True)
        saved = self.cache / (self.name + ".npz")
        with np.load(saved) as data:
            arrays = dict(data)
        arrays["f0_u8"][0, 0, 0] = 255
        np.savez_compressed(saved, **arrays)
        bad = self.output.with_name("bad")
        with self.assertRaisesRegex(ValueError, "corrupt F0"):
            engine.select_grid(self.grid, self.cache, bad, save_f0=True)
        self.assertFalse((bad / "f0.zarr/0/.zarray").exists())
        self.assertFalse((bad / "cubes_PRED/present.json").exists())

    def test_old_caches_still_select_masks_but_cannot_supply_probabilities(self):
        engine.run_grid(self.grid, self.cache, self.output, predictor=self.model)
        self.assertFalse((self.output / "f0.zarr").exists())
        with np.load(self.cache / (self.name + ".npz")) as data:
            self.assertEqual(set(data.files), {"flags", "metadata"})
        with self.assertRaisesRegex(ValueError, "fresh cache"):
            engine.run_grid(self.grid, self.cache, self.output.with_name("retry"),
                            predictor=self.model, save_f0=True)
        with self.assertRaisesRegex(ValueError, "fresh cache"):
            engine.select_grid(self.grid, self.cache, self.output.with_name("split"), save_f0=True)
        self.model.assert_called_once()

    def test_shape_is_required_before_prediction(self):
        self.level.unlink()
        del self.info["source_volume_shape_zyx"]
        self.manifest.write_text(json.dumps(self.info))
        with self.assertRaisesRegex(ValueError, "source_volume_shape_zyx"):
            engine.run_grid(self.grid, self.cache, self.output, predictor=self.model, save_f0=True)
        self.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
