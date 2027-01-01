"""examples/placement: strip_unroll puts a made-up roll back, and the example's checks notice when it does not.

Finds the tool like the example does: $STRIP_UNROLL, then build/, then the PATH.  Skipped without numpy and tifffile,
and where the tool was never built; $STRIP_UNROLL naming a file that is not there is a failure.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/placement"))
try:
    import numpy as np
    import tifffile
except ImportError as missing:
    if __name__ == "__main__":
        print(f"skipped: {missing}", file=sys.stderr)
        sys.exit(77)                            # ctest reports this as skipped
    raise unittest.SkipTest(str(missing))

import demo
import roll_tables as tables


class TableFile(unittest.TestCase):
    def test_records_have_the_sizes_the_tool_asks_for(self):
        size = {name: dtype.itemsize for name, dtype in tables.INPUT.items()}
        self.assertEqual(size, dict(piece=28, patch=20, join=24, layer=68, sample=24, contact=36, owner=8, row=16, box=8))
        self.assertEqual((tables.PLAN["place"].itemsize, tables.CUT["part"].itemsize, tables.CUT["torn"].itemsize), (56, 4, 12))

    def test_round_trip_and_refusals(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.tab"
            box, row = np.array([768.], "<f8"), np.zeros(0, tables.INPUT["row"])
            tables.save(path, {"box": box, "row": row})
            back = tables.load(path, {name: tables.INPUT[name] for name in ("box", "row")})
            self.assertEqual((back["box"].tolist(), len(back["row"])), ([768.], 0))
            for layout in ({"piece": tables.INPUT["piece"]}, {"box": np.dtype("<f4")}):
                with self.assertRaises(ValueError):
                    tables.load(path, layout)
            path.write_bytes(path.read_bytes()[:-9])
            with self.assertRaises(ValueError):
                tables.load(path, {"box": tables.INPUT["box"], "row": tables.INPUT["row"]})


class MadeUpRoll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = demo.find_tool()
        if cls.tool is None:
            named = os.environ.get("STRIP_UNROLL")
            if named:
                raise FileNotFoundError(f"STRIP_UNROLL names {named}, which is not there")
            raise unittest.SkipTest("strip_unroll is not built")
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.folder = Path(cls.scratch.name)
        cls.pieces = demo.make(cls.folder)
        demo.run(cls.tool, cls.folder)
        cls.table = tables.load(cls.folder / "roll.tab", tables.INPUT)
        cls.cut = tables.load(cls.folder / "cut.tab", tables.CUT)
        cls.at = {p.name: i for i, p in enumerate(cls.pieces)}

    def plan(self):
        return tables.load(self.folder / "plan.tab", tables.PLAN)

    def turns(self, change):
        """The numbers --turns finds for a changed table, and what the example says about them."""
        table = {name: records.copy() for name, records in self.table.items()}
        change(table)
        roll, out = self.folder / "changed.tab", self.folder / "changed_turns.tab"
        tables.save(roll, table)
        code = subprocess.run([str(self.tool), "--turns", str(roll), str(out)], capture_output=True).returncode
        return code, demo.check_turns(self.pieces, tables.load(out, tables.TURNS)["patch"], "turns") if code == 0 else None

    def test_the_roll_comes_back(self):
        faults, lines = demo.check(self.pieces, self.folder)
        self.assertEqual(faults, [])
        self.assertEqual(len(lines), 4)

    def test_only_the_pieces_that_change_layer_are_cut(self):
        self.assertEqual(demo.check_cut(self.pieces, self.cut), [])
        self.assertEqual(sorted(set(self.cut["piece"]["id"][self.cut["part"] > 0].tolist())),
                         sorted(100 + self.at[name] for name in demo.SWAPPED))
        # The cuts are the joins the mesh made between the two halves: one in each band.
        patch = self.table["patch"]["piece"]
        torn = [(self.pieces[patch[a]].name, self.pieces.truth[b] - self.pieces.truth[a]) for a, b, _ in self.cut["torn"].tolist()]
        self.assertEqual(sorted(torn), sorted(2 * [(demo.SWAPPED[0], 1), (demo.SWAPPED[1], -1)]))

    def test_a_missing_or_wrong_cut_is_noticed(self):
        whole = {name: records.copy() for name, records in self.cut.items()}
        part = int(np.nonzero(whole["part"])[0][0])
        first = int(np.nonzero(whole["piece"]["id"] == whole["piece"]["id"][part])[0][0])
        whole["patch"]["piece"][whole["patch"]["piece"] == part] = first
        self.assertIn(f"part {first} ", " ".join(demo.check_cut(self.pieces, whole)))

    def test_a_wrong_turn_is_noticed(self):
        plan = self.plan()
        plan["place"]["turn"][5] += 1
        faults, _, _ = demo.check_plan(self.pieces, self.cut, plan)
        self.assertEqual(len(faults), 1)
        self.assertIn("piece 5 ", faults[0])

    def test_a_moved_or_turned_piece_is_noticed(self):
        for column, change in ("x", 25.), ("y", -25.), ("angle", .1):
            with self.subTest(column=column):
                plan = self.plan()
                plan["place"][column][3] += change
                self.assertTrue(demo.check_plan(self.pieces, self.cut, plan)[0])

    def test_a_piece_parked_by_mistake_is_noticed(self):
        plan = self.plan()
        plan["place"]["parked"][self.at["copy"]] = 0
        self.assertIn("is parked 0, not 1", demo.check_plan(self.pieces, self.cut, plan)[0][0])

    def test_a_damaged_page_is_noticed(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in "old.tif", "covered.tif", "new.tif.json", "plan.json":
                shutil.copyfile(self.folder / name, folder / name)
            good = tifffile.imread(self.folder / "new.tif")

            def faults(change, axes="YXS"):
                page = good.copy()
                change(page)
                tifffile.imwrite(folder / "new.tif", page, photometric="rgb", metadata={"axes": axes})
                return " ".join(demo.check_page(self.pieces, self.plan(), folder)[0])

            def shift(page):
                page[200:300, 2000:2100] = page[200:300, 2020:2120].copy()

            def erase(page):
                page[200:300, 2000:2100] = 0

            def under(page):
                page[-1, 7] ^= 1

            self.assertEqual(faults(lambda page: None), "")
            self.assertIn("wrong RGB axes", faults(lambda page: None, axes="YXC"))
            self.assertIn("from its place", faults(shift))
            self.assertIn("do not add up", faults(erase))
            self.assertIn("lines under the rows changed", faults(under))

    def test_only_the_layers_correct_the_wrong_joins(self):
        slipped = self.at[demo.SLIPPED]

        def no_layers(table):
            patch, layer = table["patch"]["piece"], table["layer"]
            table["layer"] = layer[(patch[layer["p"]] != slipped) & (patch[layer["q"]] != slipped)]

        self.assertEqual(self.turns(lambda table: None), (0, []))
        code, faults = self.turns(no_layers)
        self.assertEqual((code, len(faults)), (0, 1))
        self.assertIn(f"piece {slipped} ", faults[0])

    def test_bad_tables_are_refused(self):
        def missing(table):
            del table["layer"]

        def other_records(table):
            table["join"] = table["join"][["a", "b", "m", "kind", "weight"]].copy()
            table["join"] = np.array(table["join"].tolist(), [(n, "<i4") for n in "abmc"] + [("w", "<f4")])

        def unknown_piece(table):
            table["contact"]["q"][0] = len(self.pieces)

        for change in missing, other_records, unknown_piece:
            with self.subTest(change=change.__name__):
                self.assertEqual(self.turns(change), (1, None))


if __name__ == "__main__":
    unittest.main()
