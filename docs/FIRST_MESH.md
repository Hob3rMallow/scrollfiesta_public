# Make a segment from a surface prediction

Open [the offline example](../examples/first_mesh/OPEN.html) in a local browser.
Switch between the CT and the overlay. Find the break on the control at X = 4992.
Then look at [the actual result](../examples/first_mesh/sample/on/PHerc0343_p003).
Every sample has a scanner position, so you can check whether a join leaves the sheet.

## Setup

Use Python 3.11 or newer. Run these commands from the package root in a writable
directory. A short local path works best with Windows build tools.

- **Offline example** — extract the archive and open `OPEN.html`. You have the
  finished segments and no programs to install. Use the source or Windows kit to rebuild.
- **Windows x64 review kit** — extract it, run `python fiesta.py doctor` and
  expect eight verified executables. If Windows reports a missing MSVCP, VCRUNTIME
  or VCOMP DLL, install the Microsoft Visual C++ x64 runtime. A hash mismatch
  means you should verify the archive and extract it into a fresh directory.
- **Windows source** — install Visual Studio 2022 with Desktop development with
  C++, a Windows SDK, CMake 3.24+ and PowerShell. Use a Developer PowerShell
  prompt. The first demo builds the vendored libraries and the eight local tools.
  Check `build/geometry.log` for any missing compiler or library.
- **Linux source** — use GCC and G++, OpenMP, Git, Make, CMake 3.24+ and
  Python 3.11+. On Ubuntu 24.04 the build packages are `build-essential cmake
  git libtiff-dev zlib1g-dev python3`. Use `python3` if there is no `python` command.
  The project includes the geometry sources. The large Git LFS assets used for
  ink evaluation and older exhibits are optional for this demo.

```sh
python fiesta.py demo
python fiesta.py demo --no-stitch
```

These create `output/first-mesh` and `output/control`. Choose a **new** `--out`
for each repeat. The Windows example uses about 12–16 MiB of working files per
variant. The offline inspection download is about 3 MB and the Windows preview
is about 12 MB. Allow extra space for the source checkout and compilers. Setup takes
minutes on our workstation. The stitched run took 18.1 s after setup, with four
workers on a Threadripper PRO 7985WX. The hardware, timing scope and other
cases are in [the measurements](DECEMBER.md). Speed varies with fragmentation.

Expect 7 stitched segments with 170,884 valid points and 9 control segments
with 170,228 points on the Windows reference build. The tested Linux ARM64
build differed by one point in each direction. Check the actual grid
connectivity separately with NumPy, SciPy and tifffile.

```sh
python -m pip install numpy scipy tifffile
python examples/first_mesh/verify.py
python examples/first_mesh/check.py --off output/control/segments --on output/first-mesh/segments
python fiesta.py vc3d output/first-mesh output/for-review/segments --prefix first
```

The last command rereads the hashes, assigns distinct IDs, and copies the grids
to a new directory as unverified patches. Keep the `segments` directory separate
from your verified work. [VC3D details](../integrations/vc3d/README.md).

## Choose a region

Use a **surface prediction**. Raw CT alone needs an upstream segmentation
step. `--ct` adds a review display only. Install the input readers for this route.

```sh
python -m pip install numpy tifffile zarr psutil
python fiesta.py region --scroll PHerc0343 --voxel-um 8.64 --box 11904 12032 3840 3968 4864 5120 --grid examples/first_mesh/grid --mode tiles --out output/my-tiles --plan
```

This dry run is read-only. Remove `--plan` to process the supplied example.
To replace the example, choose a local root containing `cubes_PRED` or a local
Zarr. Here is the equivalent request for a [0,1] probability volume and matching CT.

```sh
python fiesta.py region --scroll PHerc0343 --voxel-um 8.64 --box 11904 12032 3840 3968 4864 5120 --zarr predictions.zarr --threshold 0.5 --ct raw.zarr --out output/my-region
```

- Bounds are **Z start, Z end, Y start, Y end, X start, X end** in full
  scan voxels. Ends are exclusive. Each bound is a multiple of 128. The
  limit of 12 cubes along each axis keeps the job in a single untangler window.
  Include surrounding cubes if you want more context at the crop edges.
- A grid uses `cubes_PRED/z11904_y03840_x04864.tif` and corresponding
  absolute origins every 128 voxels. Each file is uint8, shape 128×128×128
  in Z,Y,X order. Binary values are 0 for background and 1 or 255 for the surface.
  Missing files stop the run. A crop with no foreground stops before meshing.
- Supply an origin-aligned 3D local Zarr array, or an OME group with level
  `0` and Z,Y,X axes. No additional channels, offsets or resampling. For binary
  masks use uint8 or bool. For probabilities pass a threshold in (0,1].
  Values equal to the threshold count as surface. Array metadata can be
  incomplete. Confirm the orientation, origin, spacing and stored chunks.
  Unwritten Zarr chunks read back as the array fill value.
- The built-in priors cover PHerc0343 at 8.640 µm and PHerc0211 at 9.362 µm
  **inside their recorded boxes**. See [profile coordinates](../configs/region_jobs/fl_c32).
  Axis tables are estimates. PHerc0306B needs a measured axis. For another
  scan or crop provide `--axis axis.csv --pitch 14`, replacing 14 with the
  measured spacing between turns in voxels. Use header `Z_l0,y_l0,x_l0`
  with increasing integer Z and finite Y,X at least spanning the first and
  last slab centres. A custom calibration uses the PHerc0343 assembly recipe.
  Validate it locally before relying on the result.
- `binary` is the default. `untangle` separates touching turns in coarse
  scans near 9 µm and refuses crops crossing the axis. `stitched` accepts
  pre-stitched labelled grids. `tiles` is for two original edge cubes
  sharing one tile face. Both labelled modes require `sheet_colours.json`.
  The example models a single shared face using small tiles. Avoid using
  `tiles` for an arbitrary pair of same-tile cubes.
- `--threads 4` caps workers. `--plan` checks paths, calibration, bounds,
  grid presence and space for the input payload. Contents are checked when
  staged. The untangler prints a rough RAM estimate extrapolated from one
  12³ run. With psutil it checks available RAM too. Other tools and temporary
  files need additional space. Start small. `--no-build` refuses missing tools.

## Read the result

- `receipt.json` records completion, bounds, input and engine digests,
  stage commands, timings, audits, rejected exports and per-file hashes.
  It contains local paths. Redact those before sharing.
- `segments/tifxyz_index.json` lists kept grids. Open each folder's X,Y,Z
  TIFFs with its mask. Zero flagged edges checks continuity of the exported
  coordinates. Check layer identity against CT separately.
- `REVIEW.html` appears with `--ct`. Choose a segment and toggle grid
  crossings at three axial cuts. Colour cycles repeat. A projection can
  hide a layer switch. Inspect nearby slices and full-resolution masks.
- `rejected/` and `export_index.json` retain zero-sample exports and the
  original index when applicable. Any grid discrepancy or bad edge stops
  handoff. For partial runs inspect `failure`, the stage log and
  `mesh/pipeline_summary.csv`. Keep the failed run and use a fresh `--out`.
- The tifxyz exporter disables seam filling and bridging. It reads
  `stage6_repaired.vmesh`. Review fill is measured separately. Earlier
  processing can repair holes. Inspect source support before treating a
  point as observed material.
