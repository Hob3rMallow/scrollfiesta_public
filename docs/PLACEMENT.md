# Placement: a page that follows the roll

The flattened pieces of a scroll are usually packed on a page one after the
other, to save space. Two pieces that touch in the scan can then lie a hand's
width apart, next to pieces from the other side of the roll.

`strip_unroll` (December 2026) lays the same pieces out by where they are in
the roll. Across the page is the way along the sheet, counted in turns from
the outside in. Down the page is height in the scan. It works on the finished
page images. A piece is moved, or moved and turned, as a whole. Where a piece
changes to another layer on the way, it is cut there first. Nothing is
stretched or redrawn.

This is a first version with known errors. Read [the limits](#limits) before
you rely on a turn number.

The [December presentation layouts](../examples/december_layouts/README.md)
ship with their actual `plan.tab`, `plan.csv`, transforms and an offline viewer.
For those two layouts we estimated one offset per intact original from mesh
contacts, then used the rigid planner. The four-stage workflow below can
also split a piece where it changes layer.

## How it works

1. **Turn numbers.** Along one piece, the angle around the axis can be
   followed without a break, so the piece's own turns are known up to one
   whole number. `strip_unroll` finds these numbers for all pieces at once.
   Three kinds of evidence count: how many sheets the scan shows between two
   neighbouring layers, where the rim of one piece goes on as the rim of
   another, and whether the fibres on the two sides of a gap look alike. The
   best numbers for this evidence are found by exact minimum cuts. The fit then
   runs again with less weight on evidence that disagrees. The largest pieces,
   from 100 cm² at 9.596 µm, keep the number they bring.
2. **Cuts.** A mesh can change to another layer on the way. So every cell of a
   piece, 1/16 turn by 256 voxels, gets a number of its own, and a change of
   the number inside a piece has a price for every voxel of mesh it would cut.
   Where the evidence is worth that price, the piece is cut. The parts keep
   their shape and their angle and move apart by whole turns. The largest
   pieces are not cut.
3. **One common frame.** A smooth map from (turn, height) to the page is
   fitted to measured points of all pieces and to every contact that meets at
   the same turn (least squares). It gives each piece one position and, where
   a piece stands wrong, one rotation.
4. **Parking and paging.** Where pieces claim the same place, the larger one
   stays on top. A piece with more than 35% of its papyrus under larger ones,
   or with nothing that tells its turn, is parked in a band below the roll.
   The strip is broken into rows where there is least papyrus, and the old
   page's pixels are copied to their new places.

## Try it

```sh
cmake --build build --config Release --target strip_unroll
python -m pip install numpy tifffile
python examples/placement/demo.py
```

The [example](../examples/placement/README.md) rolls up a made-up sheet,
breaks it into 33 pieces, packs them at random, runs the four commands below
and compares every turn number, contact and pixel with the truth. It takes a few
seconds.

`strip_unroll` is built with the other sheet tools. It needs what they need
(libtiff, LAPACK) and zlib's headers. On Debian and Ubuntu `libtiff-dev`
brings those. Without them CMake says that it skips the tool.

## Commands

```text
strip_unroll --turns ROLL.tab OUT.tab
strip_unroll --cut   ROLL.tab OWNER.tif CUT
strip_unroll --plan  CUT.tab CUT_owner.tif PREFIX
strip_unroll --page  CUT.tab PLAN.tab CUT_owner.tif OLD.tif NEW.tif [COVERED.tif]
strip_unroll --selftest
```

| Command | Writes |
|---|---|
| `--turns` | The turn numbers alone: a table with one `int32` per patch (section `patch`). A summary goes to the console. |
| `--cut` | The turn numbers, and the pieces cut where theirs change. `CUT.tab` and `CUT_owner.tif` are the two inputs again, with every part as a piece of its own. `CUT.csv` lists the cuts and `CUT.json` sums up the numbers and the cuts. |
| `--plan` | Positions, parking and row breaks: `PREFIX.tab` for the next step, `PREFIX.csv` for people and `PREFIX.json` with the summary. |
| `--page` | `NEW.tif`, the pieces at their new places, and `NEW.tif.json`, which accounts for every pixel. `COVERED.tif` gets the papyrus that lies directly under another piece. |

The exit code is 0 on success and nonzero on any error. A table or page is only
put in place once it is complete.

`--plan` does not look for turn numbers. It uses the ones in the table, which
`--cut` puts there. Given `ROLL.tab` and `OWNER.tif` it lays the pieces out
uncut, by the numbers they bring. That only works if these are good: with those
of the example the strip does not fit on the page.

In `PREFIX.csv`, `id` and `part` name the part of a piece, with part 0 the
largest. `whole_turns` is its number, `strip_x` and
`row_y` are the centre of the piece on the new strip and `turned_deg` its
rotation there. `parked` is 0, 1 (mostly under larger pieces) or 2 (nothing
tells its turn). `misfit_px` says how far its points lie from the common frame
on average, and `hidden_share` how much of it lies under larger pieces.

## Input: the table

`ROLL.tab` holds what was measured on the meshes and the scan.
[`examples/placement/roll_tables.py`](../examples/placement/roll_tables.py)
reads and writes the format with numpy and can be copied into your own code.

The file is little-endian: the 8 bytes `ROLLTAB1`, a `uint32` number of
sections, and then for each section a 16-byte name padded with zeros, a
`uint32` record size, a `uint32` zero, a `uint64` record count and the
records. All nine sections below must be there, and a record of another size is
refused. `i` is `int32` and `f` is `float32`.

Four conventions hold everywhere:

- Turns count **inwards** along the sheet. The turn of a point is the angle
  `psi` of its piece there plus the piece's whole number.
- A height `z` is in voxels from the top of the box.
- On a page, and on a piece that is not turned, x or `u` grows inwards along the
  sheet and y or `v` grows with `z`. Mirrored pieces have to be flipped first.
- Pieces and patches are referred to by their index in the table, from 0.

| Section | Fields | Meaning |
|---|---|---|
| `piece` | `i id`, `f u v x y angle area` | A piece as the old page shows it. (`u`, `v`): its centre, in pixels from its top left corner. (`x`, `y`): where that centre lies on the old strip, taken as one long row. `angle`: how far the piece was turned there, in radians. `area`: pixels of papyrus. |
| `patch` | `i piece own`, `f psi z area` | A small part of a piece. `own`: the turn number the piece brings from an earlier layout, or -2147483648 for none. `psi`: the angle followed along the piece, in turns. `area`: voxels². |
| `join` | `i a b m kind`, `f weight length` | Patch `a` goes on as patch `b`. If that is right, number(`b`) - number(`a`) = `m`. `kind`: 0 for an open seam between rims, 1 for a join the mesh made inside a piece, 2 for a comparison of the fibres on two rims. `weight`: the log odds that it is right, at least 0. Only for kind 2 it may be negative, which speaks against `m`. `length`: voxels. |
| `layer` | `i p q step hit`, `f rays`, `f chance[12]` | Rays towards the axis that leave patch `p` and meet patch `q`. There are number(`q`) - number(`p`) + `step` turns between them. `chance`: how likely the scan makes 0, 1, 2 ... turns, the last entry standing for 11 or more. `hit`: 1 if `q` is the next layer of the mesh, 2 if it is the next but one, which only tells that the two pieces face each other. `rays`: how many rays, where 1,024 cover a whole cell (1/16 turn by 256 voxels). |
| `sample` | `i piece`, `f psi z radius u v` | A measured point of a piece. `radius`: voxels from the axis. (`u`, `v`): the point on the piece as shown, in pixels. |
| `contact` | `i p q step`, `f pu pv qu qv gap_u gap_v` | A point on the rim of piece `p` and the point of another piece `q` next to it in the scan. They are the same place on the sheet if number(`q`) - number(`p`) = `step`. `gap`: the way from `p`'s rim to `q`'s along the sheet, in pixels of `p`. |
| `owner` | `i id piece` | The piece that pixels with this code move with, or -1 for none. The index is the code. Entry 0 is (0, -1). At most 16,384 entries. The code whose `id` is the piece's own `id` is its body, which can be cut. Other codes of the piece are papyrus attached to it. They stay whole and go with the part that has most of them. |
| `row` | `i start end left top` | A row of the old page: its strip columns from `start` up to `end` begin at page column `left` and line `top`. At most 16 rows. |
| `box` | one `float64` | The height of the box in voxels. |

`CUT.tab` has two sections more. `part` is one `int32` per piece: 0 for the
largest part of piece `id`, or for all of it, and 1, 2 ... for the others.
`torn` (`i a b`, `f length`) lists the joins of the mesh that were cut.

`sample` and `contact` place the pieces, and `patch`, `join` and `layer` number
them. Cuts follow the samples: a pixel goes with the nearest sample of its
piece. A point (`u`, `v`) of a piece lies at (`x`, `y`) + R(`angle`) · ((`u`,
`v`) - centre).

## Input: the two pages

- **`OWNER.tif`** says for every pixel of the old page which piece it moves
  with: one band of `uint16` in tiles of 512 pixels, `code + 16384 * class`,
  and 0 where there is nothing. Class 0 is the piece's own papyrus. Class 1 is
  papyrus of another piece that was attached to it by inference. Class 2 was
  grown from it into a gap. Where two pieces meet on the new page, class 0
  covers class 1, class 1 covers class 2, and then the larger piece covers the
  smaller.
- **`OLD.tif`** is the page itself: 8-bit RGB in tiles of 512 pixels, as wide
  as the owner page and at least as high. Lines below the owner page are
  copied unchanged.

All rows have the same height, with two empty lines between them. The output
pages are deflated BigTIFFs with half-size levels. Black means empty.

## Result on PHerc0139

This is the earlier comparison used to illustrate splitting in slide 18.
The [native 9.362 µm sample](../examples/december_layouts/PHerc0139)
uses a different acquisition and layout.

The run covers a box of 42³ blocks at 9.596 µm: 1,985 pieces on a page of
seven rows, with 4.1 billion pixels of papyrus. On a desktop computer, with 16
threads, the cuts took 96 seconds, the plan 42 seconds and the page 2 minutes
18 seconds.

485 pieces were cut, which makes 2,623 parts. The cuts open 0.12% of the joined
length of the meshes. 2.4% of the papyrus is not in the largest part of its
piece. The largest part cut off has 8.6 cm², and half of them have about
0.02 cm² or less. The largest piece, 817 cm², stays whole.

The table compares the page with packed pieces and the page by turn. It covers
rows 1 to 4 of the packed page, the outer part of the roll, where 1,568 pieces
share 1,406 cm² (2,048 parts). The other three rows hold 417 pieces with
1,975 cm² (575 parts).

| Rows 1 to 4 | Packed | By turn |
|---|---:|---:|
| Distance between the two sides of a contact, median over 2,241 pairs of parts | 11,713 px (112 mm) | 78 px (0.7 mm) |
| The same where neither part is parked, 1,055 pairs | | 22 px (0.2 mm) |
| Contacts whose two sides lie within 100 px | 0.2% | 52.5% |
| The same where neither part is parked | | 95.1% |
| Groups of touching parts that hold half of the papyrus | 38 | 15 |
| Groups that hold 90% | 487 | 99 |
| Largest group | 87.5 cm² | 138.0 cm² |

Pairs count by the length of their contact. Two parts touch when at least 20
points of their contact are shown within 100 px.

All of this counts only contacts that meet by the numbers the tool itself
found: 41.8% of the 2,048,278 contact points in the table. It shows that the
page honours the numbers, not that the numbers are right.

Where the scan is sure that two neighbouring layers are one turn apart, the
result has 89.2% of them one turn apart, 5.4% on the same turn or in the wrong
order, 5.1% two turns apart and 0.4% more. Of the open joins between pieces,
46% hold by weight. Of the comparisons of fibres, 98% of the weight against a
turn holds, but only 26% of the weight for one.

## Limits

- **The turn numbers are not solved.** We checked them with fibres that people
  traced by hand and that the fit never saw. A link counts when one fibre runs
  over two pieces that do not face each other:

  | Links that agree | Earlier layout | By turn |
  |---|---:|---:|
  | Rows 1 to 4 (246 links) | 102 (41%) | 117 (48%) |
  | Rows 5 to 7 (79 links) | 58 (73%) | 45 (57%) |
  | All 332, with 7 between the two parts | 162 (49%) | 164 (49%) |

  So the new numbers agree better in the broken rows, worse in the good ones,
  and no better overall. The links come from only 97 fibres: for all of them
  together the change is 0.6 points, with a 95% range from -12 to +14. Most
  links that disagree are off by one turn.
- **The outer rows may be shifted as a block.** All of them together may sit a
  turn or two too far in or out. Nothing in the evidence settles that.
- **Some papyrus is covered.** 2.5% of the measured papyrus lies under other
  pieces. Nearly all of that is on the second page. 1.1 cm² lies under two or
  more pieces and is on neither page. The old page still shows all of it.
- **1,187 of the 2,623 parts are parked.** They are small, the largest 1.2 cm²,
  and hold 3.7% of the papyrus. 858 of them, 84 cm², come from rows 1 to 4. In
  the band a part lies as near to its own column as there is room.
- **Not every change of layer is found, and a cut can be wrong.** A piece is
  cut only where the evidence outweighs the mesh, and never inside one cell.
  The five largest pieces are not checked at all.
- **The strip begins and ends on a cell of 8 pixels,** so a few columns of the
  first and last piece can fall off. `NEW.tif.json` counts them as `outside`.
- **New rolls need input tables.** The [December examples](../examples/december_layouts/README.md)
  include finished plans and grouped contact equations. The original full
  owner rasters and intermediate C input tables are separate. For a new
  roll, use the table formats above and the example writer.

The placement uses nothing from [the MLP](NEURAL_SCROLL.md), from published
windings or from hand-traced fibres. It does use one other network, our fibre
model, which finds fibres in the CT. 11,353 of the 833,742 joins of kinds 0 and
1 are bundles of its fibres that run from piece to piece. They carry 19% of the
weight of those joins between pieces. The 328,400 comparisons of kind 2 are made
from its fibres alone.

## Making tables for your own roll

This is how the columns were filled for PHerc0139:

- **`psi`**: the angle around the roll's axis, followed from triangle to
  triangle along each piece, so that it does not jump at a full turn.
- **`join`**: seams the mesh left open between two rims (kind 0) and the joins
  inside the pieces (kind 1). The weight is the log odds of being right, from
  the share of right joins of the same kind and length. Bundles of fibres that
  run from piece to piece were added as open joins. For kind 2, the fibres that
  end at two rims were compared over the height: their order, distances and
  strengths. Four in five of these comparisons speak against the turn.
- **`layer`**: rays from each patch towards the axis. The mesh gives the next
  layers they meet. The scan gives the sheets of papyrus between them, as
  chances, because sheets that are pressed together cannot be counted safely.
- **`contact`**: rims of two pieces that lie next to each other in the scan.
- **`own`**: the number from the earlier layout. It is only a start for the
  search, except for the largest pieces. The largest piece should bring a good
  one, since the numbers of all others follow from it.

The settings are the `UNROLL_*` and `ROLL_TURNS_*` constants in
[`pipeline_constants.h`](../src/common/pipeline_constants.h), each with the
reason for its value. They were chosen on PHerc0139. Pixel sizes among them
assume about one pixel per voxel.
