# Make a segment from two PHerc0343 cubes

Open **[OPEN.html](OPEN.html)** in a browser to inspect the result offline. Look at the line down the middle of the two-color patch. Switch to the CT at the seam and the cross-section to see what lies under it.

**Already working with surfaces?** Open the [stitched segment](sample/on/PHerc0343_p003) with a tifxyz reader. The [control](sample/off/PHerc0343_p003) is in a separate folder with the same segment ID. Compare them in separate projects or sessions. The scan coordinate system is PHerc0343, 8.640 µm, level 0, scan 20250521140437. Both folders include float32 x, y and z TIFFs, a validity mask and metadata.

## Reproduce the seam

The standalone inspection kit contains the finished surfaces. For a new run,
use the December source or Windows kit. Run these commands from its root.

```sh
python fiesta.py demo
python fiesta.py demo --no-stitch
```

The geometry run needs Python 3.11+ and the eight native tools. The source
edition builds them automatically with CMake and the platform compiler.
See docs/FIRST_MESH.md in the full package. No model or GPU is needed.
The optional check below uses NumPy, SciPy and tifffile. Run it from
the directory containing this file.

```sh
python check.py
```

Compare against [measurements.json](measurements.json). We count a quadrilateral when all four vertex positions are valid. Two quadrilaterals are connected if they share an edge. We count components within each segment and sum across segments. An edge crossing is a horizontal or vertical pair of valid grid points on opposite sides of X = 4992. Counts of points and quads are **not** physical area. Zero flagged edges means the exported grids passed the native discontinuity check. It does not rule out a switch onto the next turn.

## What changed

- We extracted two unaltered 128³ uint8 TIFFs from adjacent tiles of the PHerc0343 reference region after untangling and before stitching. The half-open bounds in Z, Y, X are [11904, 12032), [3840, 3968), [4864, 5120). These cubes lie in the larger Dragon block. We chose a boundary with substantial surface coverage.
- The original tile cores were eight cubes wide. The small fixture declares each edge cube as its own tile so the stitch sees their single shared face. It has no other neighbors. The prepared predictions contain context from the parent run. This is a local demonstration of the stitching step.
- The driver loads the public profile and its calibrated axis, verifies the registered binaries and restricts the commands to the two cubes. Both arms use the same mesher, bottom-up assembly, ribbon exporter and native tifxyz writer. The exporter groups adjoining charts within four UV voxels and keeps all sizes. Export seam filling and bridging are disabled in both arms. Earlier assembly can fill small holes.
- We chose the fourth-largest segment for inspection after measuring all outputs. Over 99.9% of its points in each direction have a counterpart within one scan voxel. Displayed CT intensities are trilinear samples at quad centers with a shared display range of 25–180. The cut planes show the actual intersections of the exported quads with the original CT. The flat views retain their own UV grids. The cross-sections share scanner coordinates.
- The public engines ran on Windows x64 on a Threadripper PRO 7985WX with at most four workers. Times cover stitching if enabled, meshing, assembly, export and native grid audits. They exclude setup, the upstream prediction, the CT display and the separate comparison. Repeating each calculation reproduced every coordinate TIFF byte for byte on this machine. The local Villa reader and mask-based calculation agreed on all 16 segments.
- Both arms use November code. This comparison isolates one change. It cannot establish performance across scrolls, validity of the physical join or a whole-scroll result.

Source CT courtesy of the Vesuvius Challenge, [PHerc0343 scan](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0/.zarray). The viewer uses blocks 93/30/38 and 93/30/39. The full CT is external. [Public profile and surface recipe](https://github.com/Hob3rMallow/scrollfiesta_public/tree/2eff02240fb131f8248ebc43079235ca980cd57f/configs/region_jobs/fl_c32). This is a local trial package for review. The six-case panel also uses [PHerc0211](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0/.zarray).
