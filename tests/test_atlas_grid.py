"""Synthetic CPU tests of the paired predictor's scan boundaries and RAW coverage."""
import json
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines/surface_prediction"))
try:
    import numpy as np
    import tifffile
    from socratic_method.atlas import engine
    from socratic_method.atlas.grid_inputs import LEVEL_META, prepare_grid
except ImportError as missing:
    if __name__ == "__main__":
        print(f"skipped: {missing}", file=sys.stderr)
        sys.exit(77)
    raise unittest.SkipTest(str(missing))


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.grid = self.root / "grid"
        self.cache = self.root / "cache"
        self.output = self.root / "output"
        self.raw = self.grid / "cubes_RAW"
        self.model = Mock()

    def manifest(self, box, shape, **extra):
        self.raw.mkdir(parents=True, exist_ok=True)
        info = dict(scroll="synthetic", chunk_size=128, target_bbox_l0_zyx=box,
                    source_volume_shape_zyx=shape, **extra)
        (self.grid / "manifest.json").write_text(json.dumps(info))

    def test_crop_masquerading_as_whole_scan_fails_before_work(self):
        self.manifest([0, 128, 0, 256, 0, 256], [128, 256, 256])
        for y, x in product((0, 128), repeat=2):
            (self.raw / (engine.format_cube_id((0, y, x)) + ".tif")).touch()
        with self.assertRaisesRegex(ValueError, "unverified scan edge"):
            engine.run_grid(self.grid, self.cache, self.output, predictor=self.model, save_f0=True)
        with self.assertRaisesRegex(ValueError, "unverified scan edge"):
            engine.predict_grid(self.grid, self.cache, predictor=self.model)
        with self.assertRaisesRegex(ValueError, "unverified scan edge"):
            engine.select_grid(self.grid, self.cache, self.output)
        self.model.assert_not_called()
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.output.exists())

    def test_every_requested_corner_checked_before_first_prediction(self):
        self.manifest([128, 256, 128, 256, 128, 384], [384, 384, 512])
        for p in product(range(0, 384, 128), range(0, 384, 128), range(0, 512, 128)):
            if p != (256, 256, 384):
                (self.raw / (engine.format_cube_id(p) + ".tif")).touch()
        engine._grid(self.grid, targets=["z00128_y00128_x00128"], save_f0=True)
        with self.assertRaisesRegex(ValueError, "unexpected cube"):
            engine._grid(self.grid, targets=["z00129_y00128_x00128"])
        with self.assertRaisesRegex(ValueError, "z00256_y00256_x00384.tif"):
            engine.run_grid(self.grid, self.cache, self.output, predictor=self.model)
        self.model.assert_not_called()
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.output.exists())

    def test_metadata_disagreement_is_never_a_padding_request(self):
        self.manifest([128, 256] * 3, [256] * 3, sources={"raw": "../scan.zarr"})
        level = self.root / "scan.zarr/0"
        level.mkdir(parents=True)
        meta = dict(zarr_format=2, dtype="|u1", shape=[384] * 3)
        (level / ".zarray").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            engine._grid(self.grid)
        self.manifest([128, 256] * 3, [384] * 3)
        (self.grid / LEVEL_META).write_text(json.dumps(meta))
        (self.raw / "z00384_y00128_x00128.tif").touch()
        with self.assertRaisesRegex(ValueError, "contradicts"):
            engine._grid(self.grid)

    def test_wrong_level_or_translated_crop_cannot_establish_a_scan_boundary(self):
        root = self.root / "scan.zarr"
        (root / "1").mkdir(parents=True)
        (root / "1/.zarray").write_text("{}")
        self.manifest([0, 128] * 3, [128] * 3, sources={"raw": "../scan.zarr/1"})
        with self.assertRaisesRegex(ValueError, "native level 0"):
            engine._grid(self.grid)
        offset = {"type": "translation", "translation": [128, 0, 0]}
        dataset = {"path": "0", "coordinateTransformations": [offset]}
        (root / ".zattrs").write_text(json.dumps({"multiscales": [{"datasets": [dataset]}]}))
        self.manifest([0, 128] * 3, [128] * 3, sources={"raw": "../scan.zarr"})
        with self.assertRaisesRegex(ValueError, "shifted"):
            engine._grid(self.grid)

    def test_preparation_keeps_real_partial_edges_and_refuses_incomplete_source(self):
        try:
            import zarr
        except ImportError:
            self.skipTest("prepare-grid needs zarr")
        level = self.root / "scan.zarr/0"
        level.mkdir(parents=True)
        shape = [150, 96, 100]
        meta = dict(zarr_format=2, shape=shape, chunks=[128] * 3, dtype="|u1",
                    fill_value=0, compressor=None, filters=None, order="C")
        (level / ".zarray").write_text(json.dumps(meta))
        (level / "0.0.0").write_bytes(bytes([13]) * 128**3)
        with self.assertRaisesRegex(ValueError, "missing level 0 source chunk"):
            prepare_grid(self.grid, level.parent, "synthetic", [0, 128] * 3)
        self.assertFalse(self.grid.exists())
        (level / "1.0.0").write_bytes(bytes([23]) * 128**3)
        prepare_grid(self.grid, level, "synthetic", [0, 128] * 3)
        self.assertEqual((self.grid / LEVEL_META).read_bytes(), (level / ".zarray").read_bytes())
        self.assertEqual(len(list(self.raw.glob("*.tif"))), 2)
        info, *_ = engine._grid(self.grid, save_f0=True)
        self.assertEqual(info["source_volume_shape_zyx"], shape)
        raw = engine.context(self.grid, (0, 0, 0), shape)
        expected = np.zeros((192,) * 3, dtype="u1")
        expected[32:160, 32:128, 32:132] = 13
        expected[160:182, 32:128, 32:132] = 23
        np.testing.assert_array_equal(raw, expected)
        # A worker with just the grid can still establish the true boundary.
        self.manifest([0, 128] * 3, None)
        self.assertEqual(engine._grid(self.grid, save_f0=True)[0]["source_volume_shape_zyx"], shape)
        self.model.return_value = (np.zeros((128,) * 3, dtype="f4"),) * 2
        engine.predict_grid(self.grid, self.cache, predictor=self.model)
        # A changed neighbor must invalidate selection even when the target cube is unchanged.
        path = self.raw / "z00128_y00000_x00000.tif"
        cube = tifffile.imread(path)
        cube[1, 2, 3] += 1
        tifffile.imwrite(path, cube, photometric="minisblack")
        with self.assertRaisesRegex(ValueError, "RAW context changed"):
            engine.select_grid(self.grid, self.cache, self.output)
        self.assertFalse((self.output / "cubes_PRED/present.json").exists())


if __name__ == "__main__":
    unittest.main()
