# Release notes

## December 2026 update

- [Explore the layouts in the presentation](../examples/december_layouts/README.md).
  The full PHerc0175A and PHerc0257 plans place 77.2% and 75.9% of the
  mapped papyrus by area. The contact solver, training samples, regional
  checkpoints and local MLP fits let you repeat the checks. Median error
  on withheld pieces improved, but the 90th percentile rose on both scrolls.
  The nine-row PHerc0139 layout includes a registered example from the
  9.362 µm native scan. The older PHerc0139 scores and piece counts below
  belong to the historical comparison.
- [Speed up growing and joining pieces on Windows](SHEET_ASSEMBLY.md#december-grow-and-join).
  The first 11,800 pieces in round one of PHerc0257 took 7.3 minutes
  instead of 22.9 hours on 16 threads. The full round took 2.6 hours.
  The CMake build also enables OpenMP for concurrent cubes in `grid_pipeline`.
- [Fit one sheet through a whole roll](NEURAL_SCROLL.md). A small network per
  scroll, the MLP, returns the radius of every turn at once, in order, so two
  turns can never touch or cross. A fit takes three to four minutes on one GPU.
  On 1 cm of PHerc0139 it puts 81% of the
  [hand-traced papyrus](NEURAL_SCROLL.md#against-hand-tracing) on the right turn.
  Two runs of villa's spiral fitter without corrections reach 22% and 28% there.
  It is one scroll and not a blind test, and on three others the spiral stays on
  its sheets as well or better. On blocks it never saw, the median error is 1.20
  to 3.85 voxels on four scrolls. In 27 slices the sheet reaches 68% to 97% of the
  predicted papyrus within 3 voxels; moved half a turn it reaches 16% to 47%.
  `python fiesta.py mlp-demo output/neural-demo` fits a made-up roll and checks it against the truth.
- [Grow many close-ups at once](CLOSEUP_OWNERSHIP.md) with one owner for each
  place in the scan and crack repair against the CT. Four rows of PHerc0139
  gained 114.9 cm² (+7.5%) of inferred positions. No join is proven.
- [Lay a whole roll out by turn and angle](PLACEMENT.md) with `strip_unroll`:
  turn numbers by exact minimum cuts, one common frame by least squares, then
  rigid moves. A piece that changes layer on the way is cut there. On PHerc0139
  485 of 1,985 pieces were cut into 2,623 parts, 1,187 parts are parked below
  the roll with 3.7% of the papyrus, and 2.5% lies under other pieces. The turn
  numbers are not solved.
  Try it on a [made-up roll](../examples/placement/README.md).
- Fixes from the same month:
  - The mesher built from this source kept only the 20 largest components of a
    cube. It now keeps every component above the size floor. On eight crowded
    PHerc0139 cubes that adds 112,126 triangles and changes none of the
    1,551,250 that were there. All 100 meshes of the PHerc0139 4×5×5 fixture stay
    byte-identical. The pinned mesher recipes keep their own sources.
  - [Joined-sheet repair](PHERC0139.md#repair-before-reader-intake) closes the
    narrow cracks that remain after the fill and refits filled islands that step
    away from their surroundings.
  - `closeup_seed.py` reads the wide mesh format (VESMESH2). An intake whose
    pieces are all in the tray stops with a message. Close-up settings wait for
    their readers instead of failing after five seconds.
  - Global close-up arrival schedules are computed in one pass: 0.008 s instead
    of 10.8 s for 2,000 islands, with the same answers.
- [Trace a path across damaged papyrus](../examples/papyrus_paths/README.md)
  on three scrolls. Replay 50 routes, inspect the 19 flagged PHerc0139
  transitions and test 92 separate point collections with public reference support.
- [Check the CT reader](../examples/reader_guard/README.md) on two overlapping
  sheets. Inspect six comparisons from PHerc0139 and reconcile 38 human
  reference surfaces, eight mesh replays and 177,778 paired ink marks.
- [Recover missing surfaces](PHERC0139.md) with an optional uncapped extraction,
  paired Socratic and Atlas predictions, measured controls and a final
  quadribbon fit. The output is a review supplement.
- Build the updated layer assembly and windowed close-up engines. The
  joined-sheet intake verifies hole repair and competing face masks before
  registering a derived reader. Keep the source volume and plan for replay.

- Rebuild whole sheets as [Global close-ups](GLOBAL_CLOSEUP.md). The
  `global_closeup` record attaches small pieces and joins qualifying sheets
  while keeping every original triangle. Its last pass joins intact groups
  and preserves both sides of every join within six rounds. On PHerc0175A
  at 42³ it joined 174 groups and made 154 hidden groups visible, with no
  overlaps and no chart losing area. The recipe rebuilds the record's
  objects identically, and the release includes the drivers of the
  PHerc0175A reference run and 13 test suites.
- Inspect a PHerc0343 seam offline and rebuild the same real geometry
  with [one command](FIRST_MESH.md). The demo builds and checks the engines
  pinned by the PHerc0343 reference reconstruction.
- Convert bounded grids and local Zarr predictions to checked tifxyz.
  Optional CT inputs produce three scanner-space views. Empty grids are
  set aside with their native audits. [Stage segments for VC3D](../integrations/vc3d/README.md).
- Rebuild and score [six boundary comparisons](DECEMBER.md) on two scans.
  The full-size recorded jobs and their calibration requirements are unchanged.
- [Test the release with an independent operator](FIELD_TEST.md).
- The 59 engine roles resolve to 57 records. The new records cover the
  grow-join assembler with parallel layer grouping and growth threads off the
  Windows heap lock (`asm_ribbon`), its opt-in layer-assembly and grow-only
  builds (`asm_ribbon_assembly`, `asm_ribbon_grow`), the ridge grower
  (`grower`), `sheet_fuse`, the bounded tifxyz export, 64-bit VESMESH2
  renders in `sheet_layers_blocks` and the close-up seed tools, the faster
  fibre completion in `ink_closeup`, and the 32 GB fibre-seed claim in
  `closeup_place`, and the Global close-up engine (`global_closeup`).
  [Engine records](WORKSTATION.md#build-an-engine-of-record)
- The three reference reconstructions still build and check their pinned
  November engines. Those engines are alternatives of their roles, and
  `engines/build.py --engine` builds them from `engines/reference/`.
- The orchestrator and annotator keep their November records. Their December
  changes serve one private deployment.

## November 2026 workstation release

- The production `main_p30m` ink checkpoint ships with all 157 holdout arrays,
  an inference command and the scorer for the E1, E2 and E4 panels.
  [Model card and recorded results](../models/main_p30m/README.md)
- The native annotator opens rendered CT and ink maps, saves labels and
  exchanges surface-backed reviews as checked ZIP archives. The orchestrator
  runs jobs locally or on a configured SSH worker. Each worker can set
  `bin_dir` to its own compiled tools. [Workstation guide](WORKSTATION.md)
- The 47 engine roles resolve to 45 records. Source recipes include the
  November 23 slab grow-join assembler, with the Windows x64 and Linux
  AArch64 baselines used in the recorded builds. [Engine recipes](../engines/sources.json)

## November 2026 update: the untangler

`sheet_decouple` pulls touching wraps apart in the prediction grid before
meshing. See [DECOUPLE.md](DECOUPLE.md).

- **Where wraps touch, the prediction fuses them.** The mesher then builds one
  sheet across two wraps, and the assembler inherits a join that skips a turn.
  `sheet_decouple` finds the tangles (merged bands, junctions and contact
  bridges). It follows each branch out to where the wraps are clean. At every
  tangle it searches the non-crossing pairings of the branches. Each pairing is
  scored by local fit and by agreement with the layer order measured around
  it. A multicut then cuts the clean networks into layers.
- **Sheet colours.** The output grid's voxels carry a proper colouring of the
  sheets, and `cubes_PRED/sheet_colours.json` marks it. With the marker, the
  mesher's connected components join voxels only within one colour. Without
  it, the mesher is unchanged: the PHerc0139 4×5×5 grid's 200 meshes are
  byte-identical.
- **Grids of any size.** Grids larger than 12 cubes per axis run in 8³-cube
  tiles with a one-cube halo, and neighbouring tiles use disjoint colours.
  `sheet_decouple --stitch` then gives each sheet one colour across the tile
  faces. It joins two pieces only where they continue each other, and never
  two that the untangler kept apart. `--tile-part K N` spreads the tiles over
  processes.
- **The development tree's engine.** On a 294-cube PHerc0358 crop, the public
  build reproduces the development tree's engine of record of 4 November byte
  for byte, in tiled and single-window modes and at any thread count. Its
  stitch does too, on that crop in 48 tiles and on a 10³-cube block. The crop
  takes 38 s at 16 threads.
- **Fewer wrong joins.** On a 10³-cube PHerc0358 block, the development tree's
  first assembly pass refused 532 joins as stacked with the untangler, against
  1,224 without it. Stacked layer pairs inside one piece fell from 6,343 to
  1,867. The untangler erases 3.9% of the source area where sheets end.
- **Piece size.** Untangled as one window, the same block's largest piece grew
  by 19%. In tiles alone it shrank by 16%, because sheets were cut at tile
  faces. Stitched, it grew by 16%.
- **Faster TIFF loads and saves, in every tool.** A TIFF file of up to 64 MiB
  now moves between disk and memory outside the libtiff lock, so parallel
  loaders overlap their disk transfers. libtiff itself still runs one call at
  a time, and writes the same bytes.
- **The scroll's axis.** Four Python helpers for the umbilicus table, also for
  a scroll that is tilted or off centre in its scan. They extend a table from
  the CT where the mesh tracker abstains, smooth it, render sections
  perpendicular to it to check it by eye, and measure the scroll's tilt. See
  [SHEET_ASSEMBLY.md](SHEET_ASSEMBLY.md).
- **Known issue: not around the scroll's axis with `sheet_assemble`.** Where
  whole turns fit in the window, the untangler's layer cut splits the spiral
  itself. The PHerc0139 4×5×5 reference contains the axis. Untangled, it lost
  `sheet_assemble`'s large components: 61 charts placed instead of 645, and
  coverage fell from 88.9% to 9.2%. Without the layer cut (an experiment, not
  shipped) it placed 650 charts at 89.8% coverage. In a large tiled run only
  the windows near the axis are affected.

## October 2026 update: close-ups, fibre tools, a better mesher

### Close-ups and fibre tools

Seven new tools come from the development tree's close-up chain:
`ink_closeup`, `fiber_flatten`, `closeup_strip_turn`, `vmesh_fiber_rigid`,
`closeup_repair`, `tifxyz_snap` and `vcr_gpu`, along with `sheet_strip
--closeup-window`. See [CLOSEUPS.md](CLOSEUPS.md).

- **Close-ups.** Any region of an assembled sheet becomes one continuous,
  isometric surface. Every nearby chart is an observation, and a robust fused
  surface fills holes and borders. SLIM flattens it with the scroll axis down
  the rows. The render writes the 21-layer surface volume at one pixel per
  voxel, with a CT bake and a provenance map.
- **Growth.** A close-up grows past its box by adopting charts from pools,
  including charts no assembly placed, and bridges gaps along the F0
  prediction ridge. On the PHerc0139 4×5×5 reference, a 400 × 350 px seed grew
  from 15,092 to 59,391 data nodes in 38 s.
- **Fibre alignment.** Fibres are measured physically, from the CT's fibre
  cross or from an inferred 3-D fibre field. The close-up is then re-flattened
  so the fibres run along the page axes: angular local/global least squares
  from a checked SLIM start, and XYZ never moves. `fiber_flatten` re-flattens a
  canvas along a fibre field. `closeup_strip_turn` and `vmesh_fiber_rigid`
  apply exact rigid turns.
- **Repair and snap.** `closeup_repair` removes duplicate fill, wrong-side
  fill and flaps from a close-up surface. `tifxyz_snap` snaps any tifxyz
  segment onto the papyrus recto edge read in the RAW CT. On the 4×5×5 demo
  close-up, 82.3% of nodes find the edge, and the median offset from it falls
  from +0.44 to +0.01 voxels.
- **Surface volumes on the GPU.** `vcr_gpu` renders villa's
  `vc_render_tifxyz` surface volume on an NVIDIA GPU and refuses any option it
  does not reproduce. On the demo close-up, its 21 layers are voxel-identical
  to `vc_render_tifxyz`'s, in 0.3 s against 6 s. It loads the CUDA driver and
  NVRTC at run time, so building it needs no CUDA toolkit.
- **Completion in one process.** `ink_closeup <job.json> --complete-chain`
  runs a close-up's completion passes in one process. It reads the pools
  once, keeps each pass's surface in memory and writes only the final pass's
  mesh. Exact speedups come with it: the surface fit's data sums, incremental
  refits, parallel hole solves, KD-tree builds and normals. On the
  development tree's six-pass completion of a PHerc0306B close-up, the stage
  went from 1,794 s at 16 threads to 147 s at 32, and every output stayed
  byte-identical.
- **Back into the strip.** `sheet_strip --closeup-window` places a close-up
  back into its reading strip at native scale, clear of stationary fragments.
  `sheet_strip` also reads its blocks from a list file (`@blocks.txt`), turns
  pieces, and can bound each line's pixels.
- **The development tree's engines.** `ink_closeup` is its engine of record
  of 30 October. It reproduces all eight outputs of the record's hard
  qualification replay byte for byte, and all 36 files of its six-pass
  completion run. `vcr_gpu`'s output is byte-identical to the development
  tree's. All 130 recorded close-up window jobs plan identically to the record
  engine's.
- `vmesh_tifxyz --canvas --native-grid` exports a close-up as one tifxyz at one
  sample per voxel. `meta.json` now records `uv_origin`, which the re-UV reads.

### Mesher: radius 8, clip-at-box and B2G

The per-cube mesher now matches the development tree's mesher of record. Its
meshes change.

- The step-0 MLS kernel radius goes from 12 to 8 voxels. At 12 it reached the
  neighbouring sheet where bands are thin and close together, and projected
  two sheets onto one surface in the gap.
- With a halo, the final trim cuts every chart at the exact cube box, so
  adjacent cubes' charts end on the same plane. `--trim-inset` now only sets
  how far the step-0 cloud reaches into the halo.
- The B2G CVT defaults: three topology retries, early probe aborts and the
  manifold guard. Earlier releases left them out to keep their meshes
  byte-identical.
- `cube_mesh` writes only final meshes unless given `--full-dumps`. An opt-in
  `--surface f0-inner` places the surface on the prediction's inner boundary.
- On the 4×5×5 fixture with production flags (`--halo 13 --trim-inset 0`), all
  1,201 meshes are byte-identical to the record executable's.
- Against the previous mesher on the same fixture: mesh area within 1 voxel
  of a predicted band centre goes from 94.1% to 97.4%, area 2+ voxels off from
  1.08% to 0.13%, and stacked duplicates at cube faces from 0.09% to 0.01%.
- `sheet_assemble` on the new meshes, through audit: coverage goes from 81.3%
  to 88.9%, placed charts from 590 to 645, overlapping triangle pairs from 209
  to 59, strict bad faces from 72,255 to 6,226, and unresolved seams from 1,324
  to 814. One chart still fails the metric audit, and its worst face is now far
  more stretched: the largest singular value goes from 11.4 to 558.

### Shared modules

The close-up engine needs the development tree's current SLIM, sparse solver,
contact walk, RAW, TIFF and Zarr readers and exception handling. Those modules
now match the development tree, with this repository's own fixes kept.

- **On their own, they leave the mesher and weld unchanged.** On the 4×5×5
  fixture, all 1,181 meshes and the weld log were byte-identical to the
  previous build's, both with the default trim and with `--trim-inset 0`.
- **`sheet_assemble` output changes slightly.** The development tree's SLIM
  and sparse-solver changes move chart flattenings at floating-point level.
  They include a stable matrix assembly order: duplicate entries are now summed
  in input order, not in the order an unstable sort left them. On the 4×5×5
  reference, with the previous meshes, the cleaned charts of 13 of the 100
  cubes differ. Through audit, coverage goes from 81.13% to 81.27%,
  overlapping triangle pairs from 213 to 209, strict bad faces from 73,483 to
  72,255, and the singular-value range from [0.023, 13.2] to [0.116, 11.4].
  Unresolved seams go from 1,314 to 1,324. Repeated runs are byte-identical.
- The exception stack is thread-local, so a `RAISE` on an OpenMP worker can no
  longer jump into another thread's frame.
- **Contact tests finish instead of giving up.** A material-boundary test
  whose gather overflowed its 512 segments, or whose band test ran out of
  pieces or witness candidates, used to leave its pair unmeasured. A
  certificate walk then reported its overlaps as a lower bound, and an
  objective walk failed. Now the test is retried with up to 64 times the
  storage and 256 times the work budget, and measured. A pair that still
  cannot finish says which limit stopped it.
- **Off the Windows heap lock.** In MSVC builds, arena chunks, the sparse
  solver's temporaries and AMD's workspace come from each thread's own heap,
  as TAUCS's blocks already did. In the development tree, 57% of a 32-thread
  assembly's thread samples were waiting on the process heap's lock in
  exactly these places. Only allocation changes.
- **`AsmRelation` has no implicit padding.** GCC 16 at `-O3` copied relations
  member by member and left stack bytes in the two padding holes, which
  `AsmStore` and the resume files then wrote. The holes are named, zeroed
  members now, and a compile-time check keeps new padding out. The layout and
  file formats are unchanged.
- The vendored CLAPACK, the CMake build's last-resort LAPACK, compiles with
  GCC 14 and later.
- These last four changes and the completion stage leave the 4×5×5 outputs
  as they were with the new mesher: the 1,201 meshes, the weld log and a full
  `sheet_assemble` run through audit are byte-identical, reports apart from
  timings.

### Tests

- `ctest` runs every new tool's selftest, plus `ink_closeup
  --material-contact-selftest`; 25 tests in all. They pass in a Release build
  and under MSVC AddressSanitizer. `vcr_gpu`'s GPU selftest needs an NVIDIA
  driver, so `ctest` runs its storage selftest unless the build sets
  `-DSCROLLFIESTA_GPU_TESTS=ON`. Its GPU selftest passes on an RTX PRO 6000.

### Known issues

- `grid_weld`'s exact chart disk certificate still fails on the 4×5×5
  fixture with the new mesher (787 of 807 charts are disks; 762 of 781
  before), so the weld writes no `welded.obj`. `sheet_assemble` and
  `scroll_whole` read the per-cube meshes and are unaffected.
- The default `sheet_strip` page mode needs a review layout with
  `ribbon_layout.json`, which this repository writes only from a qualified
  layout (`sheet_assemble --winding-order`). The updated `sheet_strip` was
  therefore checked by its selftest and the 130 close-up window replays, not
  on a real strip page.

## October 2026

### Contributed fixes

Thanks to everyone who built, measured and fixed ScrollFiesta this month.
Merged in this release:

- **#12** (TAUIL-Abd-Elilah): one 2-D Clipper2 ABI in every build. The CMake
  build linked both `Clipper2` and `Clipper2Z` and leaked `USINGZ` into the 2-D
  hole-fill wrapper, so a Linux build meshed 99 of the 100 reference cubes and
  lost 16 of 64 PHerc. 1203 cubes to a crash in hole filling (#26, jo-tud).
- **#14** (tesinclair) and **#21** (evilaliv3): a clean clone builds on Linux
  with GCC 14 and 15, without root; `build-deps.sh` stages the vendored zlib
  and libtiff when the host has no libtiff package.
- **#23** (evilaliv3): the vendored CLAPACK declares `integer` as `int`, which
  is what TAUCS passes on LP64 systems.
- **#24** (rk23): native AppleClang builds with libomp, and Mach memory
  sampling on macOS.
- **#16** (kadenpool): `reorder_welded_to_xyz` keeps texture coordinates, so
  atlas meshes go into villa's `vc_obj2tifxyz`.
- **#22** (anveshrd): an exception from `Clipper2_union` refuses one hole
  instead of ending the process, with a regression test for the loop that
  threw it.
- **#17** (evilaliv3): the bounded nearest-neighbour search in the resplit
  assignment. The exact assignment below replaced that loop in this same
  release.

### Mesher

- **Faster, same meshes.** The development tree's exact speedups are in: the
  KD tree, MLS kernel, resplit assignment, CVT/RVD (an exact double tier for
  the bisector predicates, a whole-triangle filter, a tight candidate radius),
  ball pivoting, the vertex weld, Hoppe orientation and both multicut solvers.
  On the 100-cube PHerc0139 4×5×5 fixture, all 1,181 meshes and the weld log
  are byte-identical to the September release's, in two runs of each build.
  Per-cube work fell 1.9× and the grid's wall time 2.3× (171–178 s → 76 s,
  32 cubes at a time, one thread each, Windows/MSVC).
- `grid_pipeline` starts the longest cubes first.
- **Triangle.** A polygon that passes one vertex twice no longer makes
  Triangle follow an uninitialised pointer, which could end in an internal
  error, an endless loop or heap corruption depending on what the heap held.
  The hole filler has refused such polygons since September; now every caller
  is safe.
- **Watchdog (Windows).** Triangle's hole-fill watchdog bounds the worker's
  CPU time instead of wall time and stops it only inside Triangle. Under load
  the old 10 s wall bound abandoned holes, so meshes depended on machine load,
  and it could hang the process at exit.
- `cube_mesh --selftest` checks every fast path against its reference, plus
  the duplicate-vertex polygon and the watchdog; `ctest` runs it.

### Builds and CI

- CI's ASan job had failed since the September release. The assembler's
  local-failure cache keyed each attempt partly on the addresses of two
  per-call stack objects, which ASan moves on every call, so identical
  attempts never hit the cache. The key ignores those addresses now, and the
  cache's selftest repeats its attempt from a deeper stack to check it.
- The same job found two memory errors, both fixed: the conflict audit read
  its report cells after the arena restore that released them, and Triangle's
  exact arithmetic loaded one element past the end of an expansion (results
  unchanged).
- GCC and Clang no longer fuse `a*b+c` (`-ffp-contract=off`), so every build
  computes what MSVC computes; this is the cause of the macOS contact-gradient
  failure reported in #25. The exact predicates get `-frounding-math
  -fno-fast-math`, as their README requires.

### Known issues

- On the reference 4×5×5 fixture, `grid_weld`'s exact chart disk certificate
  fails (762 of 781 charts are disks), so the weld writes no `welded.obj` and
  its log ends `grid_weld: I/O failure`. `grid_pipeline` reports this as
  non-fatal. The per-cube meshes that `scroll_whole` and `sheet_assemble`
  read are unaffected.
- Not merged yet: #25, whose gradient change alters assembler output on every
  platform (this release removes the FMA contraction it reports instead), and
  #11 and #13, which change unrolling defaults.
