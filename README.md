# ScrollFiesta

## December 2026 presentation

**[Explore the full layouts and run the MLP](examples/december_layouts/README.md)**  ·
[Assembly speedup](docs/SHEET_ASSEMBLY.md#december-grow-and-join) ·
[Cutting pieces at layer changes](docs/PLACEMENT.md)

| Proposed layout | Pieces placed | Original mask area placed | Inspect a join |
|---|---:|---:|---|
| [PHerc0175A](examples/december_layouts/PHerc0175A/overview.png) | 2,643 of 4,478 | 77.2% | [167411 and 177900](examples/december_layouts/PHerc0175A/join.png) |
| [PHerc0257](examples/december_layouts/PHerc0257/overview.png) | 1,930 of 3,098 | 75.9% | [191376 and 192980](examples/december_layouts/PHerc0257/join.png) |

The offline viewer includes every piece, including those set aside. The
release includes the plans, contact solver, native samples, fitted weights
and checks on withheld pieces. The global order still has large errors.

On PHerc0139 the MLP fits 125 turns in a region of the native 9.362 µm scan.
The [row 8 example](examples/december_layouts/PHerc0139) gives the scanner
coordinates of every pixel in a CT crop from the nine-row layout.

[**See the three-scroll results**](examples/papyrus_paths/README.md) ·
[Offline viewer](examples/papyrus_paths/OPEN.html) ·
[92 winding constraints for review](examples/papyrus_paths/same_winding.json)

## One sheet through a whole roll

Our meshes come in thousands of pieces. A small network, the MLP, now puts them
on one sheet. For any direction from the scroll axis it returns the radius of
every turn at once, in order, so two turns can never touch or cross. A fit takes
three to four minutes on one GPU in the original tests.

### Historical comparison on PHerc0139

The eight-row image and hand-tracing scores below come from an earlier
9.596 µm volume. The current native example above uses a different acquisition.

[![The whole fitted sheet in eight rows, with 14 cm of it close up](docs/figures/mlp_pherc0139_sheet.jpg)](docs/NEURAL_SCROLL.md)

The Vesuvius Challenge has published 37 of these turns traced by hand. We checked
our sheet against them on 1 cm of the scroll. Then we ran the spiral fitter from
[villa](https://github.com/ScrollPrize/villa) on the same box, twice, without
corrections by hand.

[![The traced turns, coloured by the turn each fit puts them on](docs/figures/mlp_pherc0139_right_turn.jpg)](docs/NEURAL_SCROLL.md#against-hand-tracing)

| On the hand-traced turns | The spiral, two runs | The MLP |
|---|---:|---:|
| Traced papyrus on the right turn | 22%, 28% | **81%** |
| Turns counted from the first to the last, median (35 is right) | 39, 40 | **35** |
| Still on the same sheet after 1 cm | 62%, 61% | **73%** |
| Still on the same sheet after 3 cm | 54%, 53% | **67%** |

This is one scroll, and it is not a blind test: we had checked the page layout
that numbers our turns against the same tracings. On three other scrolls, where
nothing is traced, the spiral stayed on its sheets as well as the MLP or better.
[Side by side on the papyrus, how we measured, and the limits](docs/NEURAL_SCROLL.md#against-hand-tracing)

### Try the MLP

Try it on a made-up roll with a known answer. This takes a minute or two and needs
no GPU. Then [fit your own scroll](docs/NEURAL_SCROLL.md#fit-your-own-scroll).

```sh
python -m pip install -r scripts/flatten/neural_scroll/requirements.txt
python fiesta.py mlp-demo output/neural-demo
```

## Make a papyrus segment you can open in VC3D

Start with a surface prediction.
Export a flat grid whose points still tell you where to look in the original CT.

1. **Inspect the seam.** Open [the offline comparison](examples/first_mesh/OPEN.html)
   in a browser after downloading the example. Toggle the CT and check where two
   pieces of PHerc0343 meet. The [tifxyz segment](examples/first_mesh/sample/on/PHerc0343_p003)
   is ready to inspect. GitHub displays the HTML source, so open the local file.
2. **Make the mesh.** From the repository or Windows kit root, run the command
   below with Python 3.11+. The source build also needs a compiler and CMake.
   The two prepared prediction cubes are included. This CPU demo needs no CT
   download, model weights, scheduler or additional Python packages.
3. **Try your own region.** [Choose a grid or Zarr box](docs/FIRST_MESH.md)
   and [stage the result for VC3D](integrations/vc3d/README.md).

```sh
python fiesta.py demo
```

The Windows reference run made **7 segments and 170,884 valid points** in about
18 seconds after setup. Look in `output/first-mesh/segments`. These surfaces
need visual review. [All six comparisons](docs/DECEMBER.md) include one where
stitching increased fragmentation.

**Other tasks** · [Build prerequisites](docs/FIRST_MESH.md#setup)
· [Large reference jobs](docs/REFERENCE_SCROLLS.md)
· [Read ink](models/main_p30m/README.md)
· [Annotate](docs/WORKSTATION.md)
· [Documentation map](docs/README.md)

## Follow papyrus through damage on three scrolls

On 50 large pieces from PHerc0139, PHerc0175A and PHerc0257, a path through
occupied tiles spanned at least 20 mm on all 50. A straight row reached that
far on 27. Open the [results and limitations](examples/papyrus_paths/README.md)
or download the folder and open [the viewer](examples/papyrus_paths/OPEN.html).
Switch between flattened fibres, the scanner slice and predicted ink.

[![Three scrolls with matching CT sections and mesh paths](examples/papyrus_paths/three-scrolls.jpg)](examples/papyrus_paths/README.md)

The PHerc0139 mesh preserved nearly the same ink F1 as the public grid at
177,778 paired sites. We found 19 local reference discontinuities on its
longest path. The [92 exported stretches](examples/papyrus_paths/runs.csv)
exclude the uncertain transitions and use the human references for selection.

## Check which sheet the ink reader samples

On PHerc0139, a mesh face was 1.28 voxels from the human reference, yet the
reader sampled CT 11.83 voxels away. [Open six paired comparisons](examples/reader_guard/README.md)
to see the CT and the same scanner slice before and after screening. On 38
public surfaces the combined check withheld 4,621 of 4,677 severe disagreements
and 0.32% of aligned controls. It leaves ambiguous areas blank.

Try the two-sheet example without model weights or a native build. Use a new
output directory each time.

```sh
python -m pip install -r scripts/reader_guard/requirements.txt
python fiesta.py guard-demo output/reader-guard
```

[Screen your own CT](scripts/reader_guard/README.md) · [Surface recovery and hole repair](docs/PHERC0139.md)

## Why trace a sheet in 3D?

The Herculaneum scrolls preserve writing inside rolls of carbonized papyrus
too fragile to open. Given a three-dimensional X-ray computed tomography
(CT) scan of a roll, we want to recover a flat image of the writing on one
face of the sheet. Consider two successive turns, the lengths of papyrus
that pass around the roll one revolution apart. Where they press together,
a reconstruction can run along one turn and continue along the next. When
flattened, the result can look like a single page even though it puts marks
from different parts of the scroll next to each other.

ScrollFiesta follows the sheet in three dimensions and keeps the location
in the original scan of each pixel on the flattened page. This lets us ask
two questions about a possible stroke. Does the surface under it follow the
same turn of the scroll? Does the ink prediction persist when we test the
reader on an area we kept out of training? In November we release the
complete reconstruction pipeline, our trained ink reader and its evaluation
data, and the annotator, ink audit tools and job scheduler we use to answer
those questions.

## Reconstructing one turn

We begin with a *surface prediction*, a 3D grid estimating where the papyrus
lies. At a contact, one connected region in the grid can contain parts of two
turns. We compare the directions of the pieces entering the contact and
their order in the roll before deciding which pieces continue one another.
We build each piece as a mesh of triangles, join pieces across scan blocks
and flatten the resulting sheet. At each pixel of the flat image we then
sample the original CT at 21 positions perpendicular to the sheet. The
middle image follows its surface. The other 20 show the same locations at
successive depths on either side. [Separating touching turns](docs/DECOUPLE.md) · [Assembling the sheet](docs/SHEET_ASSEMBLY.md)

## Detecting and testing a possible stroke

Our ink reader takes these 21 images and estimates the probability of ink at
each surface pixel. Nearby papyrus can enter the depth samples, so we first
use the CT intensity along each column to suppress material from the next
turn. The network learns which local changes through depth accompany ink
and how those changes fit together across the page. We can test whether
depth order matters by reversing the images while keeping the trained
model and the pixels we score fixed. On one PHerc0343 window we reserved
for evaluation, mean ink probability on 42,055 hand-marked ink pixels fell
from **0.647 to 0.123**. The release includes this window and its labels so
you can repeat the experiment. [Ink model, evaluation data and commands](models/main_p30m/README.md)

The **annotator** is the desktop application in which we compare a prediction
with the CT. If a possible letter ends at the edge of a reconstructed patch,
we can build a *close-up*. This fits a new continuous surface through nearby
patches and samples the CT again, recovering material the first image may
have missed. We can then mark a *candidate*, an area of possible writing
whose position and physical size we want another reader to inspect. On a
sheet with 3D geometry, we can exclude that area while adapting the model
to annotations elsewhere on the scroll, then score the candidate again.
[Annotator and candidate workflow](docs/WORKSTATION.md) · [Close-up example](docs/CLOSEUPS.md)

The **ink audit** addresses a different question. If adapting the reader made
it call background ink, which training annotation might explain the change?
We mark the error, replay the training steps and rank the strokes by their
estimated influence there. We can then repeat the training with one stroke
removed and measure the change at the same pixels. [Recorded PHerc0211 audit](docs/inkaudit.md)

## Repeating a reconstruction

The **orchestrator** is the scheduler that runs these jobs. A job records the
program and resources it needs. A worker's JSON entry specifies how to reach
it over SSH, where its matching checkout lives and where to find its compiled
programs. We include the reconstruction scripts, scan coordinates, numerical
settings and program versions for our PHerc0343, PHerc0306B and PHerc0211
runs. To reconstruct one of these regions from CT, supply the original scan
and the companion Socratic Method surface predictor. The ink experiment
above uses just the released model and data. [Reference scrolls](docs/REFERENCE_SCROLLS.md) · [Running jobs](docs/WORKSTATION.md#schedule-local-and-remote-jobs) · [Surface predictor](https://github.com/Hob3rMallow/socratic_method)

## Native geometry tools

The original unrolling tools run in this order.

```text
grid_pipeline -> scroll_whole -> scroll_unroll
```

An optional branch lays the patches out in a flat atlas using
`atlas_overlap_fix` and `atlas_ribbon_fit`. The default path runs on CPU.
The per-cube moving least squares projection also has a CubeCL CUDA/HIP backend.

To assemble the per-cube meshes directly into flat sheets and sample the CT,
use the native sheet assembler.

```text
grid_pipeline -> sheet_assemble -> sheet_strip / sheet_layers / vmesh_tifxyz
```

`sheet_assemble` flattens each mesh patch, called a *chart*, and places it
according to its turn around the scroll. It repairs gaps at cube boundaries,
checks for overlap and measures distortion against the original triangles.
[Native assembly stages](docs/SHEET_ASSEMBLY.md)

`ink_closeup` rebuilds a selected region. The fibre tools can align the
result to the papyrus fibres before the renderer samples the scan.

```text
sheet_assemble -> ink_closeup -> closeup_repair / fiber_flatten / vmesh_fiber_rigid
               -> vcr_gpu (surface volume) -> sheet_strip --closeup-window
```

[Close-up tools and settings](docs/CLOSEUPS.md)

A *Global close-up* rebuilds a whole sheet as one atlas. `global_closeup`
refits the pieces too small to read and attaches them where the scan
supports a contact, then joins qualifying sheets. Every original triangle
is kept, and no piece grows past six rounds. On PHerc0175A at 42³ the
record joined 174 groups onto main charts and made 154 previously hidden
groups visible, with no overlaps. [Global close-ups](docs/GLOBAL_CLOSEUP.md)

The `closeup_ownership` library grows many close-ups at once, crosses narrow
cracks where the CT shows the sheet going on, and decides in the scan which
piece shows which papyrus. [Competing close-ups](docs/CLOSEUP_OWNERSHIP.md)

`strip_unroll` lays the flattened pieces of a whole roll out by turn and angle,
and cuts a piece where it changes layer on the way. On PHerc0139 the two sides
of a contact in the outer rows lie 78 px apart in the median instead of
11,713 px. The turn numbers are not solved: hand-traced fibres agree with 48% of
them in rows 1 to 4 (41% before) and 57% in rows 5 to 7 (73% before).
[Placement](docs/PLACEMENT.md)

To separate touching turns before meshing, run `sheet_decouple` on the
prediction. A grid wider than 12 cubes per axis is processed in tiles. The
stitch step reconciles the sheet labels at tile boundaries.

```text
sheet_decouple [-> sheet_decouple --stitch] -> grid_pipeline -> sheet_assemble -> ...
```

[Untangling and stitching](docs/DECOUPLE.md)

This repository is under active development. The public C API is versioned,
but pipeline outputs and experimental command-line options may still change.
For the updated research write-up, see [submission.pdf](submission.pdf).
The [September release check](submission_update/release/README.md) includes
the PHerc0139 4×5×5 CT sheet, audit, and commands. For
curated example results, start with
[output/canonical_best/README.md](output/canonical_best/README.md). The August 2026 exhibit and its claim ledger are indexed in [submission_update/gallery/README.md](submission_update/gallery/README.md).

## What the pipeline produces

- resumable per-cube meshes and diagnostics;
- global cube registration, placement, and seam audits;
- UV unrolls with overlap ownership and surface snapping;
- full-resolution RAW texture TIFFs and readable PNG previews;
- OBJ geometry plus JSON/CSV metrics for review and regression checks.

Retired experimental `scroll_unwrap`, `scroll_atlas`, and `scroll_ribbon`
front ends are not part of the supported package.

## Build and test

The portable build requires CMake 3.24 or newer and C17/C++17 compilers.
Top-level builds enable the library, command-line tools, tests, TIFF support,
and install rules by default.

On Windows, first stage the vendored libtiff and zlib libraries, then build
with either CMake or Visual Studio 2022:

```powershell
.\build-deps.ps1
cmake -S . -B build -A x64 `
  -DSCROLLFIESTA_BUILD_TOOLS=ON `
  -DSCROLLFIESTA_BUILD_TESTS=ON
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

The checked-in solution remains available for native MSBuild workflows:

```powershell
.\build-deps.ps1
msbuild scrollfiesta.sln -p:Configuration=Release -p:Platform=x64 -m
```

On Linux, install a C/C++ toolchain, libtiff and a BLAS/LAPACK
(`liblapack-dev`). Without root or a libtiff package, `./build-deps.sh` builds
the vendored zlib and libtiff into `deps/prefix`, where CMake finds them. Then
run:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSCROLLFIESTA_BUILD_TOOLS=ON \
  -DSCROLLFIESTA_BUILD_TESTS=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

On macOS with AppleClang, the full build uses libtiff, libomp and the system
Accelerate LAPACK. With those dependencies available, use the same CMake
commands as above (Ninja is optional). CMake searches the standard prefixes
and the Intel and Apple Silicon Homebrew libomp prefixes. For a custom
runtime location, set `SF_LIBOMP_INCLUDE_DIR` and `SF_LIBOMP_LIBRARY`.
Use `-DSCROLLFIESTA_OPENMP=OFF` for a serial build without libomp.

`vcr_gpu` builds without a CUDA toolkit: it loads the NVIDIA driver and NVRTC
when it runs. `ctest` runs its storage selftest; configure with
`-DSCROLLFIESTA_GPU_TESTS=ON` on a machine with an NVIDIA GPU to add the GPU
selftest (NVRTC beside `vcr_gpu`, see [docs/CLOSEUPS.md](docs/CLOSEUPS.md)).

For a dependency-light library and API test build, disable the CLI and TIFF:

```bash
cmake -S . -B build \
  -DSCROLLFIESTA_BUILD_TOOLS=OFF \
  -DSCROLLFIESTA_WITH_TIFF=OFF \
  -DSCROLLFIESTA_BUILD_TESTS=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

`scroll_whole` and `sheet_assemble` need a BLAS/LAPACK, which backs the TAUCS
Cholesky in their ribbon, metric and repair solves. The build takes the first
it finds: libraries staged by `build-deps`, then a system LAPACK, then the
vendored CLAPACK source under `deps/clapack/` (correct anywhere, but roughly a
minute of extra compilation). If none is available, `scroll_whole` and
`sheet_assemble` are skipped and the rest of the toolchain still builds.
Library-only and embedded builds never look for one.

The low-level [`src/Makefile`](src/Makefile) remains available for the core
GCC per-cube/grid build. CMake is the build of record for the full supported
toolchain and is what CI exercises.

## Supported executables

| Executable | Purpose |
|---|---|
| `sheet_decouple` | Untangle touching wraps in a prediction grid before meshing; paint each sheet its own colour; `--stitch` carries the colours across tile faces (November 2026). |
| `cube_mesh` | Mesh one 128³ prediction cube. |
| `grid_pipeline` | Mesh a prediction grid in parallel and write resumable per-cube output. |
| `grid_weld` | Directly weld already-meshed cubes when a flat weld is useful. |
| `scroll_whole` | Register and place usable cubes in one scroll frame. |
| `scroll_unroll` | Unroll, snap, relax, and bake textures and diagnostics. |
| `atlas_overlap_fix` | Repair and audit winding ownership in a registered atlas. |
| `atlas_ribbon_fit` | Fit the terminal collision-free ribbon through a solved atlas. |
| `sheet_assemble` | Assemble a per-cube mesh pile into audited, flattened sheets (September 2026). |
| `obj_bake_raw` | Bake RAW CT texture through a flattened mesh (used by `sheet_assemble`). |
| `ribbon_verdict` | Score a flattened sheet against its acceptance gates (used by `sheet_assemble`). |
| `strip_unroll` | Lay the flattened pieces of a roll out by turn and angle; write the page and what is hidden on it (December 2026). |
| `sheet_strip` | Flow a sheet review's bake into strip pages in spiral order, small pieces in a tray. |
| `sheet_reading` | Flip mirror-imaged pieces of a sheet image or strip page into reading handedness. |
| `sheet_layers` | Render the surface-volume layers along the inward normal on the sheet grid, for ink detection. |
| `vmesh_tifxyz` | Export flattened pieces as VC3D tifxyz segments. |
| `scroll_axis_track` | Derive the scroll axis (umbilicus) table from a mesh pile. |
| `swirl_slim` | Cut radius-gated bridges in a marbled VMESH region and SLIM-refine each freed piece. |
| `ink_closeup` | Rebuild one region of a sheet as a continuous close-up; grow and complete it, fibre-align it, render its surface volume (October 2026). |
| `fiber_flatten` | Re-flatten a tifxyz canvas along a 3-D fibre field. |
| `closeup_strip_turn` | Turn a close-up rigidly onto its strip piece's frame. |
| `vmesh_fiber_rigid` | Rotate a whole sheet onto its measured fibre axes. |
| `closeup_repair` | Remove duplicate fill, wrong-side fill and flaps from a close-up surface. |
| `tifxyz_snap` | Snap any tifxyz segment onto the papyrus recto edge in the RAW CT. |
| `vcr_gpu` | Render villa's `vc_render_tifxyz` surface volume on an NVIDIA GPU, voxel for voxel. |

Small diagnostic tools are also built when `SCROLLFIESTA_BUILD_TOOLS=ON`.
Run a tool with no arguments for usage, or with `--selftest` where supported.

## Input grid

Starting from raw CT? [Set up F0 and Atlas](docs/SURFACE_PREDICTION.md)
to fetch the exact model files and test inference on a synthetic cube.
[`prepare-grid`](docs/SURFACE_PREDICTION.md#prepare-a-grid) reads the original
scan shape and includes the surrounding cubes automatically.
For the MLP, use `--save-f0` on the first prediction to save the probability
volume alongside the masks.

A prepared grid contains matching 128 × 128 × 128 multipage `uint8` TIFF
cubes:

```text
<grid>/cubes_PRED/z#####_y#####_x#####.tif
<grid>/cubes_RAW/z#####_y#####_x#####.tif
```

`PRED` is the binary recto-surface mask. `RAW` is the grayscale CT volume used
for snapping and texture baking. Filenames encode the cube's world-space
`(z,y,x)` origin; adjacent cubes differ by 128.

[`python/scripts/carve_grid_tifs.py`](python/scripts/carve_grid_tifs.py) can
carve both trees from OME-Zarr sources and rejects an accidentally all-zero RAW
carve. See [python/README.md](python/README.md) for that optional workflow.

<a id="minimal-end-to-end-run"></a>

## Earlier scroll_unroll workflow

Use this path to reproduce earlier atlas results. For new tifxyz segments
start with [First mesh](docs/FIRST_MESH.md).

With Windows release binaries and a prepared `GRID` directory:

```powershell
build\Release\grid_pipeline.exe GRID output\run --halo 13
build\Release\scroll_whole.exe output\run\dump output\run_placed
build\Release\scroll_whole.exe output\run_placed --reregister --audit
build\Release\scroll_unroll.exe output\run_placed output\run_unroll `
  --raw GRID\cubes_RAW --steps 12345 --id run
```

Stages `12345` mean base bake, seam join/relax, overlap ownership, CT surface
snap, and final relaxation. Large generated data belongs under `output/` and is
ignored unless deliberately curated into `output/canonical_best/`.

The detailed stages, expected artifacts, overlap repair, ribbon fitting, and
review requirements are documented in
[docs/PIPELINE.md](docs/PIPELINE.md).

<a id="public-configuration"></a>

## Historical PHerc0139 configuration

The figures here describe the older 100-cube calibration. December's small
region workflow uses the recorded geometry engines and separate scan priors.

[`configs/default.json`](configs/default.json) is the single configuration for
the native sheet assembler and optional quadribbon tool. It uses PHerc0139
4×5×5 calibration and the supporting [`configs/axis.csv`](configs/axis.csv).
Set `raw_source.path`, `bake.exe`, and `verdict.exe` for your local data and
build; replace the geometry calibration and axis table for other datasets.
Paths are relative to the working directory.

The staged sheet workflow and its reference commands are documented in
[docs/SHEET_ASSEMBLY.md](docs/SHEET_ASSEMBLY.md). On the saved 100-cube fixture,
this configuration completes through audit but is **not geometry-qualified**
(47.4% area coverage, 171 overlapping triangle pairs). It is a starting
configuration, not a validated reproduction of the curated atlas result.

## C library

The supported public API is declared in one header:
[`include/scrollfiesta.h`](include/scrollfiesta.h). It exposes mesh cleanup,
split/repair operations, CVT/RVD remeshing, developability fairing, topology
surgery, BPA reconstruction, MLS/LOP projection, and the in-memory
volume-to-mesh pipeline.

Two consumption models are supported:

1. Runtime loading through `sf_get_api`, which keeps allocator and compiler/CRT
   boundaries explicit. [`tests/api_dlopen.c`](tests/api_dlopen.c) is the
   complete example.
2. Build-time linking with CMake:

   ```cmake
   FetchContent_Declare(
     scrollfiesta
     GIT_REPOSITORY <this-repository>
     GIT_TAG vX.Y.Z
   )
   set(SCROLLFIESTA_BUILD_TOOLS OFF)
   set(SCROLLFIESTA_WITH_TIFF OFF)
   FetchContent_MakeAvailable(scrollfiesta)
   target_link_libraries(your_app PRIVATE scrollfiesta::scrollfiesta)
   ```

The main build switches are `SCROLLFIESTA_BUILD_TOOLS`,
`SCROLLFIESTA_BUILD_TESTS`, `SCROLLFIESTA_WITH_TIFF`,
`SCROLLFIESTA_OPENMP`, and `SCROLLFIESTA_INSTALL`. Top-level builds default
them on; embedded builds default to the library-only shape.

API coordinates use ordinary `(x,y,z)` voxel units. Internally the pipeline
uses `(z,y,x)`, and CLI-written OBJ vertex columns follow that internal order.
Do not interchange those OBJ files with true-XYZ API meshes without converting
the axes and winding as documented in the public header.

A ScrollFiesta operation may be called from any thread, but the library
serializes operations per process. Individual operations can parallelize
internally through `sf_common_opts.n_threads`.

## Repository map

| Path | Contents |
|---|---|
| `include/` | Versioned public C API. |
| `src/` | Core algorithms and command-line front ends. |
| `configs/` | One public configuration and its PHerc0139 reference axis. |
| `tests/` | Direct-link, runtime-load, and embedding smoke tests. |
| `scripts/` | Build helpers, data conversion, diagnostics, and module tests. |
| `python/` | Optional data preparation and ROI interoperability tools. |
| `sample_outputs/` | Small public examples. |
| `output/canonical_best/` | Curated Git LFS result bundle and checksums. |
| `submission_update/` | LaTeX source and figures for the current paper. |
| `deps/` | Vendored dependencies and their upstream notices. |

The documentation map in [docs/README.md](docs/README.md) distinguishes current
interfaces from historical implementation notes.

## Contributing and merge readiness

See [CONTRIBUTING.md](CONTRIBUTING.md) for build profiles, validation
expectations, artifact rules, and the review checklist used while changes are
being integrated for the submission.

## License

ScrollFiesta's own code is MIT-licensed. Vendored dependencies retain their
own terms. In particular, GCoptimization and Triangle carry redistribution or
commercial-use restrictions. Review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
before distributing a binary or derived package.
