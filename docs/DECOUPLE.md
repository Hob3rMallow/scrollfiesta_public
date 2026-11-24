# The untangler: decoupling touching wraps

Where two wraps of a scroll press together, the surface prediction fuses them.
The mesher's connected-components pass then sees one piece. It builds one sheet
that runs along one wrap and continues along the next, and the assembler
inherits a join that skips a turn. `sheet_decouple` runs on the prediction grid
before meshing and pulls such places apart.

```text
prediction grid ──> sheet_decouple ──> grid_pipeline ──> sheet_assemble ──> ...
 (cubes_PRED)        (sheet colours)    (colour-aware      (unchanged)
                                         components)
```

It writes a copy of the grid in which every foreground voxel carries a **sheet
colour** instead of 1. The colours are a proper colouring of the touching
sheets, so two sheets that touch never share a colour. A marker,
`cubes_PRED/sheet_colours.json`, tells the mesher to join voxels only within
one colour. Every other reader still sees a binary prediction (any nonzero
voxel is foreground). Without the marker the mesher is unchanged, byte for
byte.

The tool is the development tree's decoupler of record of 4 November 2026,
with its stitch across tile faces.

## What it does

1. **Fields.** A 3-D Euclidean distance transform of the foreground, its
   ridge (the medial voxels), local sheet normals from a PCA over a geodesic
   ball, and the local band thickness. The median thickness `t_med` and the
   wrap pitch are measured from the grid.
2. **Tangles.** Three kinds of place are tangled. *Merged bands* are thicker
   than 1.6 × `t_med`. *Junctions* are branch points of the 2-D skeleton,
   supported in consecutive slices in three directions. *Contact bridges* are
   where a probe along a sheet's normal meets another layer across a gap, and
   that layer is reachable through the foreground within a few hops without
   turning more than 60°. A fold's apex turns 90°, so a fold is never a
   bridge.
3. **Segments, regions and ports.** Removing the tangles leaves clean
   segments. Each tangled region has ports: one per branch of a sheet that
   leaves it, read 4 to 6 voxels out from the region, each with a frame
   (tangent, normal, side and rank).
4. **Evidence.** Clean segments are cut into patches. Patches carry
   continuity edges and stacking pairs, found by probing along the normals, with
   a layer offset and an orientation.
5. **Decisions.** For every region, every non-crossing partial matching of
   its ports is scored locally, from the alignment of the ports' tangents,
   normals and offsets and their thickness. A bounded walk from each pair's two
   seeds then counts the places where the layer order disagrees. A greedy
   start is improved by exact search on small clusters of regions, then by
   simulated annealing, then by a polishing pass. Unmatched ports end in a
   short stub with a gap behind it, so ended sheets never meet face to face.
6. **Layers.** The prediction also bridges neighbouring wraps away from any
   tangle. A multicut of the patch graph (greedy additive edge contraction:
   continuity attracts, hard stacking pairs repel) cuts the clean networks
   into layers.
7. **Paint.** Each sheet is painted in a colour that differs from every sheet
   it touches. The ledgers record every decision.

The search is deterministic: the same grid gives the same bytes, with any
thread count.

## Running it

```text
sheet_decouple <in_grid> <out_grid> [--threads N] [--subgrid z0 z1 y0 y1 x0 x1]
               [--tiled] [--tile-part K N]
sheet_decouple --stitch <tiled_grid> <out_grid> [--threads N]
sheet_decouple --selftest
```

`<in_grid>/cubes_PRED/` holds the usual 128³ `uint8` prediction cubes. The
output grid gets a `cubes_PRED/` of the same cubes, painted, plus the marker.
Mesh the output grid as any other:

```powershell
build\Release\sheet_decouple.exe GRID output\grid_dec --threads 32
build\Release\grid_pipeline.exe output\grid_dec output\mesh `
  --halo 13 --trim-inset 0 --skip-weld
build\Release\sheet_assemble.exe output\mesh\dump output\sheet configs\default.json
```

A grid wider than 12 cubes per axis is untangled in tiles. Stitch it into a
new grid, and mesh that one:

```powershell
build\Release\sheet_decouple.exe GRID output\grid_tiles --threads 32
build\Release\sheet_decouple.exe --stitch output\grid_tiles output\grid_dec --threads 32
```

The mesher logs `MeshExtract: sheet colours armed` for each cube that reads
the marker. The output grid has no `cubes_RAW`; give later stages the CT path
they already use. Read [the limits](#limits) before untangling a block that
contains the scroll's axis.

**Tiles.** A grid of up to 12 cubes per axis is one window. A larger grid, or
any grid with `--tiled`, runs in tiles of 8³ cubes, each in a window with a
one-cube halo, and writes only its core cubes. Each tile parity class owns its
own 31 colours, so neighbouring tiles never share a colour value. A tiled grid
on its own therefore splits every sheet at a tile face. `--tile-part K N` runs
every N-th tile from K, so N processes can share one output grid. Run them
with the same N and `K = 0 .. N-1`.

**The stitch.** `--stitch` reads a tiled grid, once every tile is written, and
writes a new grid in which each sheet keeps one colour across the tile faces.
Two pieces on either side of a face become one sheet only when each is the
other's best partner and they share at least half of the smaller one's
cross-section on that face (`DC_STITCH_MIN_OVERLAP_FRAC`). A join is refused
when it would put two pieces the untangler kept apart into one sheet: pieces
of different colours within 2 voxels of each other (`DC_STITCH_CONTACT_VOX`)
always stay apart. The whole grid is then coloured again. The stitch changes
no decision of the untangler and no voxel's foreground, and two runs write the
same bytes.

**Memory.** The window is held in RAM with its fields. On C4 (294 cubes in one
window, see below) the public build peaked at 10.5 GB, 6% above the previous
engine of record. The development tree measured that previous engine at 59 GB
for a 12³-cube window, and at about 37 GB per process for a 32³-cube grid in
tiles.

## Outputs

| File | Contents |
|---|---|
| `cubes_PRED/*.tif` | The painted cubes (0 background, 1..255 sheet colours). |
| `cubes_PRED/sheet_colours.json` | The marker: policy, `t_med`, pitch, sheet and colour counts, the constants (or the tile layout). A stitched grid's marker adds `stitched`: tiles, pieces, sheets, joins made and refused, colours. |
| `decouple_summary.json` | Counts and timings for every step. |
| `decisions.csv` | One row per tangled region: kind, size, ports, the chosen and runner-up pairings, scores, conflicts, and whether evidence decided it. |
| `ports.csv`, `segments.csv`, `patches.csv`, `intra.csv`, `stacks.csv` | The graph the decisions were made on. |

A tiled run writes these per tile under `tiles/<tile>/`, and one
`tiles/tiles_part<K>of<N>.csv`. The stitch writes only `cubes_PRED/`. A grid
without foreground is copied unchanged with an empty marker.

The policy is in `src/common/pipeline_constants.h` (`DC_*`). It was tuned on
PHerc0358 at about 9 µm, where a band is about 4.5 voxels thick and the wraps
are about 13 voxels apart. Every reach is in voxels: check them before running
another resolution or a much less compressed scroll.

## Measured

**Same output as the development engine.** On C4, a 294-cube (6 × 7 × 7)
crop of PHerc0358, the public build writes all 294 cubes and every ledger CSV
byte-identical to the development tree's engine of record, in both the tiled
and the single-window mode, and at 4, 16 and 32 threads. Only paths and timings
differ in the JSON. Its stitch writes the record's bytes too: 296 of 296 files
for C4 untangled in 2-cube tiles by a test build (48 tiles), and 1,730 of 1,730
for a 10³-cube PHerc0358 block in 8³-cube tiles. The C4 run took 38 s at 16
threads, against 153 s for the previous engine. It found 39,374 tangled regions
and 3,483 ports, painted 39,470 sheets in 5 colours, and erased 5.9 M of 97.2 M
foreground voxels (6.0%) at gaps and moats. The selftest log matches the
record's line for line, apart from timings.

**The mesher.** Without the marker, the 200 meshes of the PHerc0139 4×5×5
grid are byte-identical to those of the previous mesher.

**PHerc0358, a 10³-cube block (development tree).** The development tree's
first assembly pass ran on the same block four ways: without the untangler,
untangled as one window, untangled in 8³-cube tiles, and in tiles then
stitched (the way every grid wider than 12 cubes runs):

| | Without | One window | Tiles | Tiles, stitched |
|---|---:|---:|---:|---:|
| Joins the assembler refused as stacked | 1,224 | 532 | 528 | 531 |
| Stacked joins its certificate found fusing two wraps | 842 | 298 | 274 | 315 |
| Stacked layer pairs inside one piece | 6,343 | 1,867 | 1,108 | 1,393 |
| Pieces | 20,048 | 17,675 | 16,083 | 17,201 |
| Largest piece (voxels²) | 1.79 M | 2.13 M (+19%) | 1.50 M (−16%) | 2.08 M (+16%) |
| Source area (voxels²) | 93.8 M | 90.2 M (−3.9%) | 90.1 M (−4.0%) | 90.2 M (−3.9%) |
| Area flattened within 10% of an isometry | 0.99974 | 0.99981 | 0.99978 | 0.99980 |

Every mode removes most of the wrong joins. In tiles alone the largest piece
shrank: a sheet that crosses a tile face was split there, and this assembler
pass did not rejoin every such split. Stitched, the largest piece is 2.08 M,
against 2.13 M in one window.

**PHerc0139 4×5×5 with this repository's assembler: do not untangle around
the axis.** This block contains the scroll's axis. Untangling took 5 s at 32
threads (363 sheets, 3 colours, 40,700 voxels erased), and all 100 cubes
meshed with their colours armed. `sheet_assemble` then placed 61 charts
instead of 645, and coverage fell from 88.9% to 9.2%. The cause is the layer
cut (step 6). Around the axis whole turns fit inside the window, so one
continuous sheet lies stacked on itself, and the multicut cuts its own spiral.
The pose graph's largest component fell from 279 charts to 65, and placement
could not bridge the pieces. Built without the layer cut (an experiment, not
shipped), the same run placed 650 charts at 89.8% coverage. The development
tree measured the untangler with a different assembler, which builds up from
small pieces.

In a large tiled run this happens only near the axis. On its PHerc0358 and
PHerc0211 32³-cube grids, the development tree found whole turns inside a
window only within about 125 to 275 voxels of the axis, 0.5 to 1% of the
material. There the cut split big sheets into big pieces and dropped none.

## Limits

- **Not around the scroll's axis, with `sheet_assemble`.** Where whole turns
  fit in one window, the layer cut splits the spiral itself. In a small box
  around the axis that is the whole box: on the PHerc0139 4×5×5 reference,
  `sheet_assemble`'s coverage fell from 88.9% to 9.2%. Do not untangle such a
  box for now. In a large run only the windows near the axis are affected.
- The untangler removes wrong joins. It does not by itself make pieces
  large. On the PHerc0358 10³ block the largest piece grew by 19% in one
  window, and by 16% in stitched tiles.
- **Stitch a tiled grid before meshing.** Unstitched, every sheet that
  crosses a tile face is cut there: on the 10³ block the largest piece shrank
  by 16%. Do not merge separate `--subgrid` runs into one grid instead: their
  colours are not coordinated, so two sheets could share a colour across a
  subgrid face and the mesher would join them.
- It erases material where sheets end: 4 to 6% of the foreground so far.
- A decision near a tile face sees only its tile's window.
- The constants are tuned for one scroll at one resolution.
