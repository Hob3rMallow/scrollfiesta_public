# Placement on a made-up roll

A small roll with known answers for `strip_unroll`, the tool that lays the
pieces of a scroll out by turn and angle ([how it works](../../docs/PLACEMENT.md)).

```sh
cmake --build build --config Release --target strip_unroll
python -m pip install numpy tifffile
python examples/placement/demo.py --out placement_demo
```

```text
roll      33 pieces of a sheet of 4 turns, 7,439 px long
turns     256 of 256 patches on their turn; one piece has nothing that tells it
cut       2 pieces cut where they change layer, 35 parts in all
contacts  the two sides lie 1.0 px apart in the median, 3.5 px at most (on the old page 1,585 px)
page      every pixel within 3.2 px of its place: 5,573,196 shown, 44,772 under other papyrus on the second page, 0 on neither
PASS in 1.9 s, files in placement_demo
```

The exit code is 0 when everything is right, 1 when anything is wrong and 2
when the tool is not found. `--tool` names it, `--seed` makes another roll.
Without `--out` nothing is kept.

## What the roll contains

The sheet has four turns, broken into eight pieces a turn. The pieces are
packed in random order on a page of two rows. The largest one brings its right
turn number. The others bring a wrong one or none. Some of them make trouble,
as in a real scroll:

| Piece | Trouble | Expected |
|---|---|---|
| One is missing | The layers around the hole face each other two turns apart | The numbers around it stay right |
| One is joined to the wrong layer | The mesh took two layers for one | The layers outvote the joins |
| Two that lie over each other have swapped their right halves | The mesh changed layer half way | Each is cut there, and the halves go to their own turns |
| One is shown turned by a quarter | Its rows run up and down | It is turned back |
| A small copy of the middle of another | It claims a place that is taken | It is parked below the roll |
| A second small copy | Nothing tells its turn | It is parked as unknown |

The colour of every pixel says where on the sheet it belongs, so the check can
measure how far each one lies from its place.

This shows that the tool is right when the evidence is good. It says nothing
about how good the evidence from a real scan is. For that see
[the limits](../../docs/PLACEMENT.md#limits).

## Files

- `demo.py` makes the roll, runs the four commands and checks the result.
- `roll_tables.py` reads and writes the table format. Copy it to write tables
  for your own roll.
- [`tests/test_placement_example.py`](../../tests/test_placement_example.py)
  also damages the results on purpose, to show that the checks notice.

With `--out`, the folder holds the inputs (`roll.tab`, `owner.tif`, `old.tif`),
the results (`turns.tab`, `cut.*`, `cut_owner.tif`, `plan.*`, `new.tif`,
`covered.tif`, `new.tif.json`)
and the tool's messages (`run.log`).
