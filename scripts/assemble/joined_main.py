"""Verify each companion before handing control to the joined-sheet engine."""
import ctypes
import hashlib
import os
from pathlib import Path
import sys

folder = Path(sys.argv[0]).resolve().parent
root = folder.parents[2]
for name, expected in PINS.items():
    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
        raise ValueError("Changed joined-sheet engine companion " + name)

os.environ["JOINED_ENGINE_ROOT"] = str(root)
os.environ["JOINED_ENGINE_POLICY"] = str(folder / "joined_sheet_trailfill.json")
sys.path[1:1] = [str(root / "scripts"), str(root / "scripts/first_letters")]
if sys.argv[1:] == ["--selftest"]:
    ctypes.CDLL(str(folder / "sheet_trail_grid.dll")).sheet_grid
    ctypes.CDLL(str(folder / "trail_guard.dll"))
    from sheet_trail_test import test
    test()
    from sheet_trail_faces import selftest
    selftest(folder / "sheet_trail_faces.dll", folder / "sheet_trail_guard.dll")
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(["sheet_trail_cracks_test", "sheet_trail_finish_test"])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
else:
    from joined_sheet_trailfill import main
    main()
