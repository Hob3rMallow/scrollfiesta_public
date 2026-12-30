# Placement: a page that follows the roll

The flattened pieces of a scroll are usually packed on a page one after the
other, to save space. Two pieces that touch in the scan can then lie a hand's
width apart, next to pieces from the other side of the roll.

`strip_unroll` (December 2026) lays the same pieces out by where they are in
the roll. Across the page is the way along the sheet, counted in turns from
the outside in. Down the page is height in the scan. It works on the finished
page images: a piece is moved, or moved and turned, as a whole. Nothing is
stretched, cut or redrawn.

This is a first version with known errors. Read [the limits](#limits) before
you rely on a turn number.

## How it works

1. **Turn numbers.** Along one piece, the angle around the axis can be
   followed without a break, so the piece's own turns are known up to one
   whole number. `strip_unroll` finds that number for all pieces at once. Two
   kinds of evidence count: how many sheets the scan shows between two
   neighbouring layers, and where the rim of one piece goes on as the rim of
   another. The best numbers for this evidence are found by exact minimum
   cuts. The fit then runs again with less weight on evidence that disagrees.
   The largest pieces, from 100 cm² at 9.596 µm, keep the number they bring.
2. **One common frame.** A smooth map from (turn, height) to the page is
   fitted to measured points of all pieces and to every contact that meets at
   the same turn (least squares). It gives each piece one position and, where
   a piece stands wrong, one rotation.
3. **Parking and paging.** Where pieces claim the same place, the larger one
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
breaks it into 33 pieces, packs them at random, runs the three commands below
and compares every turn number, contact and pixel with the truth. It takes a few
seconds.

`strip_unroll` is built with the other sheet tools. It needs what they need
(libtiff, LAPACK) and zlib's headers. On Debian and Ubuntu `libtiff-dev`
brings those. Without them CMake says that it skips the tool.

## Commands

```text
strip_unroll --turns ROLL.tab OUT.tab
strip_unroll --plan  ROLL.tab OWNER.tif PREFIX
strip_unroll --page  ROLL.tab PLAN.tab OWNER.tif OLD.tif NEW.tif [COVERED.tif]
strip_unroll --selftest
```

| Command | Writes |
|---|---|
| `--turns` | The turn numbers alone: a table with one `int32` per piece (section `piece`). A summary goes to the console. |
| `--plan` | Turn numbers, positions, parking and row breaks: `PREFIX.tab` for the next step, `PREFIX.csv` for people and `PREFIX.json` with the summary. |
| `--page` | `NEW.tif`, the pieces at their new places, and `NEW.tif.json`, which accounts for every pixel. `COVERED.tif` gets the papyrus that lies directly under another piece. |

The exit code is 0 on success and nonzero on any error. A table or page is only
put in place once it is complete.

In `PREFIX.csv`, `whole_turns` is the number that was found, `strip_x` and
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
records. All nine sections must be there, and a record of another size is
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
| `join` | `i a b m closed`, `f weight length` | Patch `a` goes on as patch `b`. If that is right, number(`b`) - number(`a`) = `m`. `closed`: 1 for a join the mesh made inside a piece, 0 for an open seam between rims. `weight`: the log odds that it is right, at least 0. `length`: voxels. |
| `layer` | `i p q step hit`, `f rays`, `f chance[12]` | Rays towards the axis that leave patch `p` and meet patch `q`. There are number(`q`) - number(`p`) + `step` turns between them. `chance`: how likely the scan makes 0, 1, 2 ... turns, the last entry standing for 11 or more. `hit`: 1 if `q` is the next layer of the mesh, 2 if it is the next but one, which only tells that the two pieces face each other. `rays`: how many rays, where 1,024 cover a whole cell (1/16 turn by 256 voxels). |
| `sample` | `i piece`, `f psi z radius u v` | A measured point of a piece. `radius`: voxels from the axis. (`u`, `v`): the point on the piece as shown, in pixels. |
| `contact` | `i p q step`, `f pu pv qu qv gap_u gap_v` | A point on the rim of piece `p` and the point of another piece `q` next to it in the scan. They are the same place on the sheet if number(`q`) - number(`p`) = `step`. `gap`: the way from `p`'s rim to `q`'s along the sheet, in pixels of `p`. |
| `owner` | `i id piece` | The piece that pixels with this code move with, or -1 for none. The index is the code. Entry 0 is (0, -1). At most 16,384 entries. |
| `row` | `i start end left top` | A row of the old page: its strip columns from `start` up to `end` begin at page column `left` and line `top`. At most 16 rows. |
| `box` | one `float64` | The height of the box in voxels. |

`sample` and `contact` place the pieces, and `patch`, `join` and `layer` number
them. A point (`u`, `v`) of a piece lies at (`x`, `y`) + R(`angle`) · ((`u`,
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

The run covers a box of 42³ blocks at 9.596 µm: 1,985 pieces on a page of
seven rows, with 4.1 billion pixels of papyrus. On a desktop computer the plan
took 57 seconds and the page five minutes. The table compares the page with
packed pieces and the page by turn. It covers rows 1 to 4 of the packed page,
the outer part of the roll, where 1,568 pieces share 1,405 cm². The other
three rows hold 417 pieces with 1,977 cm².

| Rows 1 to 4 | Packed | By turn |
|---|---:|---:|
| Distance between the two sides of a contact, median over 2,192 pairs of pieces | 12,102 px (116 mm) | 102 px (1.0 mm) |
| The same where neither piece is parked, 879 pairs | | 23 px (0.2 mm) |
| Contacts whose two sides lie within 100 px | 0.2% | 50.0% |
| The same where neither piece is parked | | 94.2% |
| Groups of touching pieces that hold half of the papyrus | 34 | 13 |
| Groups that hold 90% | 417 | 95 |
| Largest group | 87.5 cm² | 138.6 cm² |

Pairs count by the length of their contact. Two pieces touch when at least 20
points of their contact are shown within 100 px.

All of this counts only contacts that meet by the numbers the tool itself
found: 45.3% of the 2,048,278 contact points in the table. It shows that the
page honours the numbers, not that the numbers are right.

Where the scan is sure that two neighbouring layers are one turn apart, the
result has 84.6% of them one turn apart, 8.7% on the same turn or in the wrong
order, 5.8% two turns apart and 1.0% more. Of the open joins between pieces,
47% hold by weight.

## Limits

- **The turn numbers are not solved.** We checked them with fibres that people
  traced by hand and that the fit never saw. A link counts when one fibre runs
  over two pieces that do not face each other:

  | Links that agree | Earlier layout | By turn |
  |---|---:|---:|
  | Rows 1 to 4 (246 links) | 102 (41%) | 120 (49%) |
  | Rows 5 to 7 (79 links) | 58 (73%) | 39 (49%) |
  | All 332, with 7 between the two parts | 162 (49%) | 161 (48%) |

  So the new numbers agree better in the broken rows, worse in the good ones,
  and no better overall. The links come from only 97 fibres, and neither
  change is certain. Most links that disagree are off by one turn.
- **The outer rows may be shifted as a block.** All of them together may sit a
  turn or two too far in or out. Nothing in the evidence settles that.
- **Some papyrus is covered.** 4.5% of the measured papyrus lies under other
  pieces. 4.3% is on the second page. The remaining 0.2% (7 cm²) lies under two
  or more pieces and is on neither page. The old page still shows all of it.
- **941 of the 1,985 pieces are parked.** They are small, the largest 1.1 cm²,
  and hold 3.9% of the papyrus. 736 of them, 102 cm², come from rows 1 to 4.
  In the band a piece lies as near to its own column as there is room.
- **A piece gets one number.** Where a mesh changes layer within a piece, part
  of it is on the wrong turn.
- **The strip begins and ends on a cell of 8 pixels,** so a few columns of the
  first and last piece can fall off. `NEW.tif.json` counts them as `outside`.
- **You have to make the tables.** Ours came from one-off scripts over meshes,
  scan and layout, which are not part of this repository. This page and the
  example define what the tool expects.

The placement uses nothing from the [neural scroll](NEURAL_SCROLL.md), from published
windings or from hand-traced fibres. It does use one other network: 11,353 of
the 833,742 joins are bundles of fibres that our fibre model finds in the CT.
They carry 19% of the weight of the joins between pieces.

## Making tables for your own roll

This is how the columns were filled for PHerc0139:

- **`psi`**: the angle around the roll's axis, followed from triangle to
  triangle along each piece, so that it does not jump at a full turn.
- **`join`**: seams the mesh left open between two rims. The weight is the log
  odds of being right, from the share of right joins of the same kind and
  length, between 0 and 6. Bundles of fibres that run from piece to piece were
  added as open joins.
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
