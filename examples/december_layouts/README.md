# December 2026 layouts and the MLP

Open [Full_layouts.html](Full_layouts.html) locally in a browser. **Continuous strip**
follows the proposed order in one line. **Full layout** folds the strip into
rows that read from left to right. Enter an original piece number, click
repeatedly on an overlap to see the pieces underneath, or select **Unplaced**
to see every mask set aside. **Locate CT example** shows the registered
texture for a piece on the map. The viewer works offline.

| Slide 14 layout | Placed | Set aside | Original mask area placed | Span including gaps |
|---|---:|---:|---:|---:|
| [PHerc0175A](PHerc0175A/overview.png) | 2,643 of 4,478 | 1,835 | 77.2% | 10.96 m |
| [PHerc0257](PHerc0257/overview.png) | 1,930 of 3,098 | 1,168 | 75.9% | 7.95 m |

Each plan covers a 42 × 42 × 42 block region. The rigid moves preserve each
original's shape. Gaps count towards the span, so the span cannot establish
the original length of the scroll. **Layer order is still uncertain.** See
the [whole-piece test](#whole-piece-test) before using these assignments.

## Start here

Run from the repository root. The HTML viewer and four regional checkpoints
use Git LFS. To fetch just those files in an existing clone, run

```sh
git lfs pull --include="examples/december_layouts/**"
```

For the demo from the last slide, fit a synthetic roll with a known answer.
Use a new output folder on each run. Append `--device cpu` to force CPU execution.

```sh
python -m pip install -r scripts/flatten/neural_scroll/requirements.txt
python fiesta.py mlp-demo output/neural-demo
```

The first command below verifies the plans, sample partitions, local joins,
local MLP predictions and the PHerc0139 coordinate maps without LFS. The
second also solves both contact graphs, checks the offline viewer and
scores the saved regional checkpoints. It uses CUDA when available.

```sh
python examples/december_layouts/verify.py
python examples/december_layouts/verify.py --solve --viewer --models
```

## Fit or query a regional surface

To reuse the trained MLP and look up a pixel on its flattened strip, run

```sh
python scripts/flatten/neural_scroll/placement.py examples/december_layouts/PHerc0257 output/fit257 --saved
python scripts/flatten/neural_scroll/query.py output/fit257 600000 2700
```

The query returns the signed turn and scanner X, Y, Z in native voxels.
The origin of the turn numbers is arbitrary. The MLP's continuous surface
and the rigid plan have different horizontal coordinates. The model extends
through gaps and can extrapolate outside scan support. A returned point
alone does not establish that papyrus is present.

To recompute the turn assignments and train from the published samples, run

```sh
python scripts/flatten/neural_scroll/placement.py examples/december_layouts/PHerc0175A output/fit175 --solve
```

Either command accepts either regional folder. The full fit uses 34,000
steps with whole pieces withheld, followed by a 6,000-step refit on all
eligible samples. It needs no detector volume. For a short CPU exercise,
append `--device cpu --steps 6 --refit 2 --width 64 --depth 1 --no-grid` to
the training command. Those settings test the code only. Use `--prepare-only`
to stop after reconstructing and hashing the original training arrays.

| Regional files | What they contain |
|---|---|
| `record.json`, `axis.csv` | Acquisition, bounds, orientation, fit settings, checksums, results and scanner axis in Z, Y, X |
| `plan.tab`, `plan.csv`, `plan.json` | [Rigid planner](../../docs/PLACEMENT.md) output, including rotations, stacking, parking and page cuts |
| `material.csv` | One row per original. Map source ribbon coordinates to the plan with `x = m00*u + m01*v + tx` and `y = m10*u + m11*v + ty`. |
| `turns.csv`, `contacts.npz` | Before and after offsets and grouped training equations `offset[a] - offset[b] = delta` with their weights |
| `anchors.npz` | Zero-based piece index, local angular branch, fraction of a turn, box-relative Z, radius and weight for each native sample |
| `blocked.pt`, `refit.pt` | Regional MLP checkpoints before and after adding the withheld pieces |
| `rim.npz`, `held.npz`, `local.pt` | Matched rim cells, held mesh nodes and the local MLP for each slide 15 pair |

The original input tables, full owner rasters and raw CT volumes are outside
this example. The viewer folds each plan to fit the screen independently of
the C planner's page cuts. In `material.csv`, `parked_display` marks pieces
set aside by this layout. `excluded_from_fit` preserves the earlier training
mask so both sets of turn assignments can be compared on the same samples.

## Whole-piece test

[The contact solver](../../scripts/flatten/neural_scroll/contact_order.py)
uses normal separation between nearby pieces to estimate layer differences.
It counts each piece pair once per spatial cell and adds weaker radial
constraints between separated groups. About one in ten unordered pairs was
reserved from both sets of constraints. The solver then rounds and adjusts
one offset per original. A local branch follows each piece across the angular seam.

The MLP test withholds entire originals from training. The placement solver
can still see their geometry. These are internal checks with the same scanner
samples and fit budget before and after the change. The revised assignments
improve the medians while the 90th percentile gets worse on both scrolls.

| Recorded baseline → revised | [PHerc0175A](PHerc0175A/record.json) | [PHerc0257](PHerc0257/record.json) |
|---|---:|---:|
| Assigned layers | 361 → 126 | 247 → 96 |
| Presumed neighbours one layer apart, weighted | 12.8% → 51.9% | 18.1% → 42.6% |
| Withheld samples nearest the assigned layer | 10.9% → 49.3% | 13.4% → 41.9% |
| Median radial error in voxels | 23.90 → 12.17 | 21.57 → 18.78 |
| 90th percentile radial error in voxels | 137.45 → 145.56 | 133.76 → 193.98 |

The verifier can rescore the revised checkpoints. The baseline scores and
contact holdout scores are recorded results. The refit has seen the withheld
pieces, so its errors cannot measure generalization.

## Local fits and possible ink

| Slide 15 pair | Median gap on reserved rim cells | Median error on held nodes |
|---|---:|---:|
| [PHerc0175A, 167411 and 177900](PHerc0175A/join.png) | 23.0 → 6.5 px on 188 of 555 cells | 0.073 voxels on 235,976 nodes |
| [PHerc0257, 191376 and 192980](PHerc0257/join.png) | 109.8 → 4.8 px on 84 of 254 cells | 0.080 voxels on 203,784 nodes |

Each colour marks one original. The local alignment uses mutually nearest
rim cells in 3D, reserves every third 96-pixel band for scoring, then fits
one rotation and translation with all matches. The local MLP maps flat
positions to scanner Z, Y, X. It withholds about 10% of 16 × 16 blocks from
both its coarse interpolation and training. These selected examples test
interpolation of an already aligned pair. They cannot prove the join.

To train [the local fitter](../../scripts/flatten/neural_scroll/local_fit.py)
on your own verified nodes, supply `nodes.npz` with `uv` (N × 2 local pixel
coordinates) and `zyx` (N × 3 native scanner positions). Supply `nodes.json`
beside it with `width`, `height`, the NPZ file's `sha256` and an `acquisition`
object in the format of the corresponding record. The published `held.npz`
contains only test nodes. Keep those nodes out of training.

```sh
python scripts/flatten/neural_scroll/local_fit.py nodes.npz output/local-fit
```

Slide 16 shows **another piece**, PHerc0175A 151507. Compare the [CT](PHerc0175A/ct.png)
and [reader prediction](PHerc0175A/prediction.png). The geometry comes from
`piece151507.pt`. The reader used 128 × 128 patches at stride 48. Moving
the patch origins by 24 pixels gave a score correlation of 0.9814. The
reader helped select the example. The marks remain unconfirmed.

## Native source records

All three sources are ESRF acquisitions at native level 0. Each
`record.json` identifies the volume, source URL, voxel size and bounds.

| Scroll | Acquisition | Volume | µm per voxel | Z range, upper end excluded |
|---|---|---|---:|---|
| [PHerc0139](PHerc0139/record.json) | 20250720065842 | 20250728140407 | 9.362 | 3712–9088 |
| [PHerc0175A](PHerc0175A/record.json) | 20250511125731 | 20250521115057 | 8.640 | 3840–9216 |
| [PHerc0257](PHerc0257/record.json) | 20250720113058 | 20250821151750 | 9.362 | 6400–11776 |

The PHerc0139 run used 23,029,882 points and 125 turns. Its record gives
all nine row offsets. The [row 8 CT crop](PHerc0139/PHerc0139_MLP_Row08_quarter_CT.tif)
and [tifxyz segment](PHerc0139/PHerc0139_MLP_Row08_quarter) are quarter-scale
exports of the corrected, leveled result. Index the X, Y and Z TIFFs at the
same row and column as the CT. Their values are already absolute native
voxel coordinates. Use the mask to check support.

For the earlier hand-tracing comparison on slide 17, see [the MLP and the spiral](../../docs/NEURAL_SCROLL.md#against-hand-tracing).
For slide 18, see the [Windows assembly timings](../../docs/SHEET_ASSEMBLY.md#december-grow-and-join)
and [cutting pieces where they change layer](../../docs/PLACEMENT.md).
