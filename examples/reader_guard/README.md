# When the mesh is close but the reader samples another sheet

**PHerc0139 Â· CT sampling before ink inference**

In a folded scroll, two papyrus surfaces can land on the same flat coordinates. The winning surface can look perfectly smooth. A check that only searches for long edges can miss the switch. The reader can then feed the ink model a profile from the wrong place.

[Run the portable guard](../../scripts/reader_guard/README.md) Â· [Inspect six paired comparisons](OPEN.html) Â· [Check the counts](results/ablation.csv)

![Line 69 at w049, original and screened CT and XY sections](figures/L69_owner.png)

The marked point on line 69 has a mesh face only **1.28 voxels** from the registered human surface. The longest local edge is **1.02 voxels**. Yet the actual CT centre is **11.83 voxels** from the reference. The original XY section shows which band the reader follows. Rust marks samples the guard withholds. The gap remains open for a later assignment.

## What changes in the pipeline

Before sending the CT stack to the ink model, replay all triangles at the six grid nodes used to compute the sample centre and its normal. Withhold a cell if a competing face disagrees with an exported node by more than 4.5 working voxels, or a stencil edge exceeds 4.5. Clear every depth in the derived profile and update the validity mask. The original files remain available. No human coordinates or labels enter the decision. The guard requires access to the candidate faces before they are reduced to one position per address.

## Measured result

We applied the native check across a 77-line PHerc0139 reconstruction and tested it against 38 registered public surfaces. Of 2,650,221 systematic reference samples, 1,940,482 had both a valid reader address and a triangle within three working voxels. At **4,677** of those addresses, the actual CT centre was more than six voxels from the reference. These are severe projection disagreements. Registration uncertainty can contribute to them.

The comparison uses the same addresses and the same reference coordinates in each row. A control is an original valid sample with a centre within three voxels and absolute normal cosine at least 0.8. There were 1,918,649 such controls. The controls and severe disagreements are separate groups.

| Exclusion rule | Severe disagreements withheld | Severe disagreements left | Aligned controls withheld |
|---|---:|---:|---:|
| Original reader | 0 | 4,677 | 0 |
| Edge length only | 557 | 4,120 | 328 |
| Competing faces only | 4,607 | 70 | 6,012 |
| Both checks | **4,621** | **56** | **6,130** |

Both checks withheld **98.80%** of the severe disagreements at a cost of **0.32%** of aligned controls. The owner check accounts for most of the gain. Adding the edge check to it catches another 14 severe disagreements and withholds 118 more aligned samples. An application that values coverage more highly may choose differently.

The combined check caught more severe disagreements than the edge check on **all 38 reference surfaces**. It caught at least 95% on 36 of them. The lowest rate was 54 of 58 on w045. The largest share of aligned controls withheld was 414 of 37,397 on w036 (1.11%). The [per-surface counts](results/segments.csv) include all cases, including those outside our illustrations.

| Reader line | Severe disagreements | Edge check caught | Both checks caught | Aligned controls withheld by both checks |
|---|---:|---:|---:|---:|
| 69 | 2,166 | 256 | 2,146 | 3,078 of 1,102,645 |
| 72 | 1,455 | 146 | 1,443 | 1,499 of 251,642 |
| 74 | 792 | 107 | 775 | 1,219 of 434,353 |
| All other lines | 264 | 48 | 257 | 334 of 130,009 |

Across the entire layout the guard excluded 34,865,233 of 4,100,935,999 active cells (0.85%). Each is a reader address. Multiple reference samples can map to one address. Excluded cells have uncertain support, so counting every exclusion as a corrected error would overstate the evidence. The guard withholds **89.93%** of one selected line 72 crop, a practical reason to review local coverage before applying a global rule.

## Sampling and limitations

We used [Vesuvius Challenge PHerc0139 data](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html#PHerc0139/segments/) registered to volume `20260102150214`. The reconstruction covers a 42 Ã— 42 Ã— 42 cube box at 9.596 Âµm per working voxel. The [measurement record](results/measurements.json) gives exact bounds and input fingerprints. Dividing the source coordinates by four maps the public coordinates to this grid.

We sampled every fourth row and column from offset two. We required valid direct neighbors for normal estimation, an in-box centre and a local area estimate between 1 and 125 squared working voxels. For each point we located the nearest triangle among measured, filled and grown layers, followed its UV to the reader, and reconstructed the actual four-corner centre and six-node normal, including reflections. An independent calculation from the saved nodes agreed with the recorded centres within 0.002 voxel. The 4.5-voxel limit was inherited from seam handling.

The public surfaces cover only part of the scan. The comparison is descriptive on one scroll, with spatially correlated samples. The reports do not establish a change in transcription accuracy. Some other failures occur before assembly. A missing triangle, a collision in a flat map and a wrong ink prediction require different interventions.

The example panels use the three lines with the most severe disagreements. On each line we sorted owner-only and owner-plus-edge cases by CT distance rounded to three decimals and took the upper middle case of each group. The crops illustrate the mechanism. Their error rates must not be extrapolated to other regions. The human CT panel follows the original human orientation, using trilinear sampling on a locally interpolated reference grid. The reference and reader panels share an anchor and can differ in orientation and sampling. The two XY panels use the same raw slice and contour conventions. Missing areas are left dark.

## Reproducing the checks

From the root of this checkout with Python 3.11 or later, run

```sh
python -m pip install -r scripts/reader_guard/requirements.txt
python fiesta.py guard-demo output/reader-guard
python scripts/reader_guard/test_reader_guard.py
python examples/reader_guard/check_results.py
```

Use a new destination for each demo. Open [OPEN.html](OPEN.html) from a local copy to switch between the real examples. The commands above use the synthetic fixture and the published tables. The six original CT input stacks are separate and are unnecessary for these commands.

For the commands below, start in this example directory.

1. Run the [seven tests and two-plane example](../../scripts/reader_guard/README.md). The demo expects 285 flagged cells and verifies every value in the 21-plane output.
2. Run `python check_results.py` to reconcile all 38 segment rows, the fixed denominators and the comparison table. This checks the supplied summaries. Repeating the full experiment requires the original packed meshes, reader grids and source volume.
3. If you have a separate copy of the six-crop fixture set, run `python check_results.py path/to/fixtures`. This invokes the CLI on six real TIFXYZ crops and compares all decoded decisions against the native output. The portable implementation matched all **837,941 active crop cells**. The cases may overlap. This count measures agreement between implementations and does not add observations to the main result.

[Segment data](results/segments.csv) Â· [Valid samples by reader line](results/lines.csv) Â· [Example coordinates](results/cases.csv) Â· [Method comparison](results/ablation.csv)

CT and human reference data courtesy of the [Vesuvius Challenge](https://scrollprize.org/data_browser) and the segmentation team. All figures derive from PHerc0139. The original data terms apply to source material.
