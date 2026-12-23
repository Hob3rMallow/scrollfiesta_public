# What changed when we stitched the tile boundary?

**The useful result is a segment someone can check in the scan.** In six small
development crops, stitching reduced the number of connected pieces four times.
There was one tie and one regression. The largest connected patch grew slightly
in every crop, while the assembler reported more stacked pairs in all six.
More edge crossings alone cannot establish a correct join.

Open the [PHerc0343 comparison](../examples/first_mesh/OPEN.html) locally.
The evidence archive adds CT views of every row, all segment grids, redacted
receipts, stage logs, geometry and a separate blinded review folder.

| Scan and Y start | Components off → on | Largest patch in quads | Stacked pairs | Seconds |
|---|---:|---:|---:|---:|
| PHerc0211 3712 | 15 → 14 | 33,070 → 33,181 | 30 → 34 | 16.17 → 17.84 |
| PHerc0211 3840 | 15 → 12 | 32,574 → 32,772 | 59 → 61 | 21.68 → 23.03 |
| PHerc0211 4096 | **23 → 26** | 32,132 → 32,368 | **142 → 191** | 31.50 → 39.50 |
| PHerc0343 3840 | 10 → 7 | 39,809 → 40,010 | 23 → 26 | 18.61 → 18.14 |
| PHerc0343 3456 | 11 → 9 | 34,215 → 34,435 | 41 → 47 | 20.86 → 23.16 |
| PHerc0343 3584 | 26 → 26 | 24,944 → 25,988 | 14 → 15 | 12.30 → 12.90 |

The example is deliberately instructive. The two cases closest to the median
component change (−1.5) are PHerc0211 Y3712 and PHerc0343 Y3456. The most
fragmented stitched case on PHerc0211 is also the slowest. Both initial runs
there stopped on an empty 3×3 grid generated from a single face. The revised
driver retains rejected directories and records why they failed. Repeating
the same inputs set aside 3 empty exports with stitching off and 13 with it on.
All reported counts exclude those grids. Check this regression before
broadening the stitching recommendation.

## What this test isolates

We use the public November geometry family at `2eff02240fb131f8248ebc43079235ca980cd57f`
with the December driver. The switch varies **one stitching pass** after
untangling. Both arms share inputs, calibration, engines, worker limit, mesher,
assembly, UV grouping and export settings. Each pair has one shared face
between two 128³ predictions extracted from different eight-cube tiles.
The fixtures emulate the two edge cubes as adjacent one-cube tiles.
The parent predictions already contain context from larger runs. The six
sites include the known example and five additional nonempty edge pairs
from the same two development jobs. These observations are correlated.

This experiment cannot measure an October-to-November release gain. The
October baseline would need a runnable archived revision and identical starting
inputs. Record inaccessible stages as unavailable. The earlier PHerc0358
10³ experiment in [the untangler study](DECOUPLE.md) also shows the tradeoff
between larger pieces and more stacked pairs. The larger experiment uses a
different protocol. The preview does not establish whole-scroll coverage,
independent adoption or unseen-scroll performance.

## Rebuild and inspect

From the source or Windows kit root after [setup](FIRST_MESH.md), run

```sh
python -m pip install numpy scipy tifffile
python scripts/first_letters/boundaries.py output/panel
python scripts/first_letters/score_boundaries.py output/panel output/measurements.csv
```

To add CT, install Zarr and append `--ct ROOT` to the first script. It expects
`ROOT/PHerc0211/raw.zarr/0` and `ROOT/PHerc0343/raw.zarr/0`. Source scans and
prior tables are listed in [the profiles](../configs/region_jobs/fl_c32).
The panels are derived from Vesuvius Challenge scans PHerc0211 at 9.362 µm
and PHerc0343 at 8.640 µm. See [bounds and SHA-256](../examples/first_mesh/boundaries.json),
[all measurements](december-geometry.csv) and [Linux agreement](december-linux.json).

- A quad needs all four grid samples. Components share edges in the same
  segment. A crossing counts a valid grid edge straddling the X face.
  `contested` counts export conflicts. `stacked_pairs` comes from the native
  assembly diagnostic. Neither diagnostic measures confirmed turn switches.
- In `stage6_repaired.vmesh`, keyed area counts each triangle once by its sorted
  three (cube, source vertex) identities. We report unkeyed area and exact
  duplicate counts separately. Distinct triangulations can cover the same
  physical sheet. This metric cannot establish unique observed coverage.
  The separate `stage6_fill.vmesh` area is excluded from the exported mesh.
  Prior repair may still affect the exported points.
- Stretch is the percentage of **keyed 3D area** for which both singular
  values of the triangle's 3D-to-UV map lie in [0.9,1.1]. This aggregate
  cannot certify a per-chart production threshold or a correct turn.
- One measured execution per arm, alternating order. Median time across
  regions was 19.7 s off and 20.6 s on. Windows x64, Threadripper PRO 7985WX,
  shared machine, up to four workers, CPU only. These times cover native
  stages and audits, excluding build, preparation, prediction and CT displays.
  `windows_process` is the largest individual stage driver's peak working set.
  It misses separate cube workers. Install psutil to sample the whole process
  tree. Disk includes logs, intermediate files and the CT view for that run.
  Active human minutes and total peak RAM were not measured for this panel.

## Reproduction and independent review

The demo built from source on Windows x64 and Ubuntu ARM64. Linux returned
170,885 stitched and 170,227 control samples, one point different per arm.
Both agree on segment and component counts. Every point had a counterpart
within one voxel in both directions. The regression check
`python examples/first_mesh/verify.py` allows a 0.1% count difference and
requires at least 99.9% of points within one voxel each way. These tolerances
were chosen after measuring the two builds. They test software reproducibility.

For independent review share only `blind/` from the evidence archive. A seeded
shuffle selects one axial cut per crop and assigns A/B independently. Preserve
the key separately. Inspect all crossings on that cut, then inspect the
largest change and the regression on neighboring planes. Report disagreements,
uncertainty and any missing support. No blinded ratings have been collected.

Before claiming generalisation, freeze a useful patch size with reviewers,
repeat on independently selected easy, compressed and near-axis regions
including PHerc0306B, and run each operator's usual tracer with matched time,
hardware and intervention budgets. Record gaps, duplicate material, uncertain
alignment and every failure. [Field protocol](FIELD_TEST.md)
