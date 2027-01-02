# The MLP: one sheet through a whole roll

Our meshes come in thousands of pieces. The MLP (December 2026) fits one surface
through all of them. It is a small network, a multilayer perceptron, that learns
a single scroll. You give it a direction from the scroll axis and a height, and
it returns the radius of **every** turn there, in order. The fit takes three to
four minutes on one GPU for a box of 5,376 voxels a side. The result is one flat
strip with a scanner position behind every pixel.

**[Run the December fits](../examples/december_layouts/README.md)** from
the published layouts or start with the saved checkpoints. The placement
fitter can learn from the mesh samples alone. A second, local fitter maps
coordinates on a piece or a registered pair directly to scanner coordinates.
The [PHerc0139 sample](../examples/december_layouts/PHerc0139) comes from
ESRF acquisition `20250720065842`, volume `20250728140407`, native level 0
at 9.362 µm. It includes a quarter-scale CT export and its registered XYZ maps.

![A slice of PHerc0139 with the fitted sheet](figures/neural_scroll_pherc0139.jpg)

*Earlier PHerc0139 comparison, slice 6400. Left: all 125 turns of the fitted sheet, dark outside and
light inside. Middle and right: the marked detail, without and with the sheet.
Blue lies within 2 voxels of the surface prediction, yellow within 6, magenta
farther away: gaps, crowded places and errors.*

On that earlier acquisition the sheet puts 81% of the hand-traced papyrus on the right turn
([below](#against-hand-tracing)). It still has errors, and on other scrolls the
turn numbers are unchecked. Read [the limits](#limits) before you rely on one.

## How it works

1. **Points.** Surface points with normals are drawn from the meshes, evenly
   by area.
2. **Winding depth.** Each point pushes one turn's worth of area inwards along
   its normal. The sum is a vector field whose potential grows by one per turn.
   A Poisson solve finds that potential for the whole box, and a second solve
   makes it follow the sheets.
3. **Turn numbers.** The depth minus the angle around the axis, rounded, is the
   turn of a point. Surface crossings give the depth a rough scale. The search
   follows the angle as depth increases, counting each wrap across the seam.
   It can finish on any turn. The range of well-supported labels determines
   how many turns the MLP fits. If the search does little better than the same
   search in the opposite direction, the tool warns you and uses a linear
   depth estimate. Gaps and folds can make that estimate unreliable.
4. **The network.** Angle and height go in as waves of growing frequency. Out
   comes an inner radius, a span, and a binary subdivision of that span into
   turns, with 3.5 voxels added to every step. Two turns can come close, but
   they cannot touch, cross or swap, whatever the weights are. The sheet goes on
   across the seam: turn *t* at the end of a circle is turn *t* + 1 at its
   start, with the same slope.
5. **Training.** The network is pulled to the measured radii and to the right
   number of turns outside each point. At random places, also where no mesh was
   found, all turns together should bend little and lie on the surface
   prediction. 6% of the scroll is withheld in blocks to measure the error.
6. **Refinement.** The surface is sampled, and every radius moves to the
   nearest ridge of the prediction, held by its neighbours and by the meshes.
7. **Flattening.** Lengths along the sheet and the drift between heights are
   measured on the surface, and one least-squares solve gives each point its
   place on a flat strip. One pixel is one voxel.

## Try it

```sh
python -m pip install -r scripts/flatten/neural_scroll/requirements.txt
python fiesta.py mlp-demo output/neural-demo
```

The demo rolls up a made-up sheet of 12 turns around a drifting axis. A third of
its mesh is missing, some pieces sit between two turns and the prediction has
holes. The fitter has to find all 12 turns on its own. The demo exports the
result and compares it with the truth in about a minute on a CPU.

```text
Against the truth: median error 0.04 voxels, 100.0% of the sheet on the right turn (100% inside the holes), length off by 1.1%, smallest gap 3.50 voxels, 54 s
PASS
```

## Fit your own scroll

Verify the acquisition, volume and level of every input before fitting.
Meshes, predictions and the axis must refer to the same native level 0 frame.
For PHerc0139 use the 9.362 µm acquisition above. The historical comparison
below uses another coordinate system.

If you are starting from raw cubes, [run F0 and Atlas with `--save-f0`](SURFACE_PREDICTION.md)
on the first pass. Use the resulting `f0.zarr` for `--prediction` and the
region run's `mesh/` directory for `--meshes`. The binary masks alone
cannot recover the probability volume.

```sh
cd scripts/flatten/neural_scroll
python run.py FIT --bounds Z0 Z1 Y0 Y1 X0 X1 --axis axis.csv \
    --meshes GRID_RUN --prediction surface.zarr
python export.py FIT segments
```

| Input | What it is |
|---|---|
| `--bounds` | The box, in voxels of the volume that was meshed. Its height must be a multiple of 8. |
| `--axis` | The scroll axis: CSV with columns z, y, x, covering the height of the box. |
| `--meshes` | The output folder of `grid_pipeline`, or one assembled mesh (`.vmesh`). A mesh with its `_chart.i32` file beside it also gets the consistency check. |
| `--prediction` | The surface prediction the meshes were made from: a Zarr volume, `uint8`. |
| `--direction` | `1` if the sheet runs inwards with growing `atan2(y, x)`, otherwise `-1`. |
| `--cell` | Cell of the depth grid, 24 voxels by default. About the distance between two turns works best. |

**No turn count is required.** The run continues from depth through labels
automatically. The crossing statistics are diagnostics. On the demo, the
90th percentile is about 9.4 crossings and the fit finds 12 turns.
`inputs.json` records the count in `turns` and how it was determined in
`turn_source` (`phase`, `linear_depth` or `fixed`).

If an older run stopped after depth, repeat the same command with
`--start labels` to reuse the saved depth and mesh samples. Leave out
`--turns`. The optional `--turns N` reproduces the old fixed-count search.
The standalone `python anchors.py FIT` also infers the count.

`--start STAGE` goes on from any stage. A box of 5,376 voxels a side needs 16 to
18 GB of GPU memory for training, about 30 GB for the refinement and 14 to 17 GB
of disk space for the cached prediction. Smaller boxes need less, and
`--width 512 --steps 8000` makes a quick first try.

`export.py` writes the strip as `tifxyz` segments for VC3D, 20,000 pixels at a
time, and leaves out every place where the prediction shows no papyrus.
`query.py FIT X Y` gives the scanner position of one strip pixel.
`sections.py FIT PREDICTION SCAN Z...` draws the sheet over slices of the scan
(this one also needs `opencv-python`).

**Turn numbers from elsewhere.** If you know the turns better than the depth
does, from hand-traced fibres for example, call `anchors.store` with your own
points and go on with `--start prediction`.

## Against hand tracing

This is the historical comparison from slide 17. Its scores apply only to the earlier volume.

The Vesuvius Challenge has published 37 turns of PHerc0139 that were traced by
hand, w023 to w059. They run through the middle of the roll. We compared our
sheet with them on 1 cm of the scroll: slices 5,888 to 6,911 of volume
20260102150214, at 9.596 µm. On the same box we ran the spiral, the whole-roll
fitter in [villa](https://github.com/ScrollPrize/villa), twice with different
seeds.

![Slice 6400 with the traced turns, for the spiral and for the MLP](figures/mlp_pherc0139_right_turn.jpg)

*Slice 6400 with the traced turns, coloured by the number each fit gives them.*

| | The spiral, run 1 | The spiral, run 2 | The MLP |
|---|---:|---:|---:|
| Traced papyrus on the right turn | 22% (18 to 26) | 28% (24 to 32) | **81%** (78 to 83) |
| On the right turn or one beside it | 44% | 43% | **98%** |
| Turns from w023 to w059, median (35 is right) | 39 | 40 | **35** |
| Still on the same sheet after 1 mm | 79% (78 to 81) | 79% (77 to 80) | **88%** (87 to 89) |
| ... after 1 cm | 62% (59 to 64) | 61% (58 to 63) | **73%** (70 to 75) |
| ... after 3 cm | 54% (51 to 57) | 53% (50 to 55) | **67%** (64 to 69) |
| Hand-traced fibres within a quarter turn | 42% (38 to 45) | 42% (39 to 46) | **59%** (55 to 62) |

The ranges in brackets are 95%, from redrawing whole blocks of the tracing (for
the last row, whole fibres).

- **Right turn.** Each of 2.9 million traced points gets the number of the
  nearest fitted sheet. A fit may start counting anywhere, so each one gets the
  constant shift that suits it best.
- **The count.** By their names w023 and w059 are 36 turns apart. It is 35,
  because w050 is only a short extra piece. We left it out, and also w041 and
  w046, which lie on a neighbour's sheet.
- **Same sheet.** We follow a traced turn along its row. The fit passes if both
  ends lie on the same fitted sheet.
- **Fibres.** The rule of the community's
  [public test](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair), in our
  own code: a fibre runs in one sheet, so its turn number should not change.
  Counted are the samples within a quarter turn of the fibre's median.

### The same places side by side

![Four places on the papyrus: hand-traced, the spiral and the MLP, each with the scan straightened along the traced sheet](figures/mlp_pherc0139_side_by_side.jpg)

*Four places of 2 cm by 1 cm, each drawn on the surface of its own method. Red:
nearer to another traced sheet than to this one. The strips show the scan
straightened along the traced sheet, with the tracing in white, the spiral in
blue and the MLP in orange. We fixed the places by a rule before we looked: every
ninth traced turn from w026, each a quarter turn further round.*

### What this test does not show

- **It is one centimetre of one scroll.** Nobody has traced turns on our other
  scrolls. There we can only ask whether a fit stays on the same sheet for 1 cm.
  On its own surface tracks the spiral does better on all three:

  | Same sheet after 1 cm (spiral / MLP) | On the spiral's tracks | On our meshes, withheld from our fit |
  |---|---:|---:|
  | PHerc0139 | 79% / 79% | 41% / 68% |
  | PHerc0175A | 54% / 49% | 29% / 31% |
  | PHerc0257 | 67% / 42% | 4% / 7% |
  | PHerc0358 | 50% / 13% | 14% / 9% |

  Our PHerc0358 fit used a scroll axis that was 6 to 16 mm off.
- **It is not a blind test.** No tracing went into the fit. But its turn numbers
  come from our [page placement](PLACEMENT.md), and we had checked that program
  against the same turns and fibres while we wrote it.
- **The spiral ran without help.** 30,000 steps on surface tracks from villa's own
  extractor, with the published normals and spacing. It had no patches, no
  annotations and no winding model. With corrections it does better.
- **Others are better at counting.** On the slices of the public test (5,320 to
  7,980) our sheet counts all 35 turns right at 62% of the places. The repaired
  spiral and [sheetwalk](https://github.com/musicowololo-source/sheetwalk) reach
  91%. There 53.5% of the hand-traced fibres stay within a quarter turn on our
  sheet, and 55.1% on the best published one, by
  [AndreasHad04](https://github.com/AndreasHad04/pherc139-unrolled).

The sheet we tested has 7.5 million training points and turn numbers from the
page placement, not from step 3 above. The table below lists an earlier fit of
the same scroll.

## Results

These are the original four runs. See the [revised regional fits](../examples/december_layouts/README.md#whole-piece-test)
for the contact-based assignments and their errors on withheld pieces.

All four boxes are 5,376 voxels a side. The errors are measured on blocks the
network never saw, at the points from large, clear pieces, first for the network
alone and then after refinement.

| Scroll | Voxel | Turns | Points | Fit | Error (median, voxels) | Within 3 voxels |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 9.596 µm | 125 | 4,561,797 | 182 s | 2.84 → 1.35 | 74% |
| PHerc0358 | 9.362 µm | 98 | 7,023,391 | 227 s | 4.23 → 1.20 | 63% |
| PHerc0175A | 8.64 µm | 148 | 15,002,602 | 189 s | 4.45 → 2.14 | 58% |
| PHerc0257 | 9.362 µm | 93 | 7,654,927 | 172 s | 5.28 → 3.85 | 45% |

The slices of the scan show how much of the papyrus the surface finds: the share
of the prediction that lies within 3 voxels of the fitted sheet. As a control we
moved the same sheet half a turn, to where it should not be.

| Scroll | Slices | Fitted sheet | Half a turn off |
|---|---:|---:|---:|
| PHerc0139 | 7 | 91% to 97% | 16% to 28% |
| PHerc0358 | 6 | 69% to 84% | 17% to 26% |
| PHerc0175A | 7 | 68% to 88% | 31% to 47% |
| PHerc0257 | 7 | 73% to 85% | 25% to 42% |

The other way round, along the sheet: 56% to 69% of its length on PHerc0139 lies
within 2 voxels of the prediction, against 10% to 15% for the control. On
PHerc0175A it is 42% to 57%. On PHerc0358 and PHerc0257 it is only 9% to 33% and
4% to 24%, because the prediction there shows little papyrus. The rest crosses
gaps, missing papyrus or places where the fit is wrong.

The turn numbers of PHerc0139 come from an early run of our
[page placement](PLACEMENT.md), which has been replaced since. Its rows 1 to 4
were off by one to three turns, and the network learned that. The other three
scrolls use the depth of step 2 alone.

The historical checks below used the fixed-count version of step 3 and a
PyTorch version of the refinement kernel. We checked it against the original
run of PHerc0139: the network gives identical radii, the refinement agrees to
0.013 voxels on the 61 million radii we compared, and the flat strip to 0.001
pixels. The 7.6 million labels of PHerc0257 were identical because the
fixed-count search fell back to linear depth. A short fit with this package on
1,024 voxels of PHerc0139 (9,000 steps instead of 34,000) went from 3.38 to 1.45
voxels on the withheld blocks.

## Limits

- **Automatic counts and individual turn numbers can be wrong.** The one sheet
  we could check, PHerc0139, got its numbers from the page placement. The
  earlier fixed-count search gave 99% to 100% of the points the right turn
  on eight made-up rolls. On PHerc0139 and PHerc0257 it found no more
  agreement than in the wrong winding direction. The withheld blocks cannot
  verify turn numbers because their labels come from the same depth.
- **The surface can change sheets on the way.** We took pairs of points from one
  connected piece of mesh, both within 3 voxels of the fit. On PHerc0175A 27%
  of these pairs landed on two different turns, on PHerc0257 25%.
- **One radius per turn and direction.** Where a layer folds back over itself,
  the ray crosses it three times and the fit can only follow one of them.
- **It always returns every turn**, also through gaps, missing papyrus and air.
  Use the export, which leaves those places out, and look at slices.
- A whole turn can still slip where large parts of the mesh are missing.

The page placement does not use this network, and the network does not replace
the meshes. It gives them one common order to be checked against.

## Files of a fit

| File | Content |
|---|---|
| `frame.json`, `axis.csv` | The box, the axis for every voxel of height, rays per turn, turns |
| `mesh.samples` | Surface points and normals |
| `flux.npz`, `oriented.npz` | The winding depth before and after it follows the sheets |
| `observations.npy`, `hold.npy`, `inputs.json` | Training points (angle, height, turn, radius, weight), the withheld ones, and how far depth and angle agree |
| `f0.npy` | The prediction along rays from the axis |
| `fit/blocked.pt`, `fit/refit.pt` | The network without and with the withheld blocks |
| `fit/radii.npy` | The refined surface: row (4 voxels), turn, ray |
| `fit/u.npy`, `fit/layout.json` | The flat coordinate and the size of the strip |
| `fit/fit.json`, `fit/*_grid.json`, `fit/probe.json` | Scores |

The unit tests are in `tests/test_neural_scroll.py`.
