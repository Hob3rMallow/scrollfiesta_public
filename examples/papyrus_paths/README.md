# Following papyrus through gaps and folds

[Open the offline viewer](OPEN.html) · [Inspect 50 pieces](pieces.csv) · [Download the point collections](same_winding.json) · [Read the methods](METHODS.md)

**Can a flat mesh carry a path around damage while keeping a link to the scan?**
We followed the longest horizontal connections on 50 large pieces from three scrolls. Every piece has a path spanning 20 mm through occupied mesh tiles. Only 27 have a straight row that long under the same checks. Requiring three more tile layers of clearance from holes and edges still leaves 43.

![One matched XY slice and flattened fibre view per scroll, with the path and median spans](three-scrolls.jpg)

The hardest example to read in this figure is the middle one. On PHerc0175A the path turns down between two holes, follows the edge of the lower hole, then turns down again. In the scanner this small region bends sharply back on itself. Open **PHerc0175A · line 14**, stop 2, and toggle the overlay to check the fibres.

## What survived the jump from layout to scanner?

We took the top 10 PHerc0139 pieces and top 20 each on PHerc0175A and PHerc0257 by planned covered pixels, before scoring the paths. The table reports median horizontal spans in millimetres. A route may move up and down to bypass a tear. Those detours earn no extra horizontal distance.

| Scroll | Pieces | Straight row | Routed | Routed after inset | Centre brighter than paired offsets |
|---|---:|---:|---:|---:|---:|
| PHerc0139 | 10 | 37.0 | 147.9 | 72.2 | 38,352 / 49,214 |
| PHerc0175A | 20 | 27.5 | 58.6 | 48.3 | 18,475 / 25,066 |
| PHerc0257 | 20 | 15.1 | 38.2 | 21.7 | 11,145 / 15,621 |

We resampled the raw CT along the path and eight working voxels to either side along the local normal. **All 50 pieces** had higher mean signal on the path than at the paired offsets. At individual locations this held for 67,972 of 89,901 usable profiles. Six more lacked a stable normal. Adjacent samples are correlated. A neighbouring sheet can also be bright.

The straight row is a control for how much horizontal reach is lost by forbidding detours on an existing mesh. The comparison measures large pieces, with no estimate of total scroll coverage. There is no matched spiral reconstruction using these same inputs.

## Where can a second unroller trust a path?

On **PHerc0139 line 69**, the route spans 1,154.4 mm in the layout and winds about 14.85 turns around the estimated axis. That does **not** certify 14.85 turns on one sheet. We checked every eighth working voxel along the route against 38 registered public surfaces. At a three-voxel tolerance, 10,597 points matched exactly one surface, 1,708 had competing surfaces and 3,984 lacked a match.

Of 9,918 adjacent pairs with one match at each end, 9,899 stayed on one reference grid within the local step limit. The [19 exceptions](review.csv) include 17 changes of surface and two jumps within w054. Try **19 transitions to review** in the viewer. At point 3,882 the path takes a single native tile step while the reference column changes from about 2,148 to 414. A reference seam or overlapping segmentation can also cause a change. Treat these as review sites.

We exported only consecutive stretches with a unique match, one reference ID and small steps in the human grid. The [92 stretches](runs.csv) cover **431.68 mm of travel across 17 reference surfaces**, in separate collections. Each contains at least 33 points. The human data select these stretches after routing. They are reference-assisted examples, unsuitable as an independent test set for a model trained on them.

The [Vesuvius Challenge winding guide](https://vesuviuschallenge.org/open_problems/winding_annotations) explains how local constraints can help a global fit. The [Villa point loader](https://github.com/ScrollPrize/villa/blob/84c449f94e7eeb3b05abdef2c5715be524725e15/spiral-fitting/point_collection.py) loaded all 5,716 exported XYZ points with their original order and relative same-winding semantics. Their effect on a downstream spiral fit remains unmeasured.

## Does sampling the mesh preserve ink?

We ran the same frozen ink model on our reader and on the human surfaces. The test uses paired human-labelled sites. The ink sites are a separate sample of the unroll, away from the exact route.

| Paired sites | Count | Mesh F1 | Public grid F1 |
|---|---:|---:|---:|
| Eight labelled surfaces | 177,778 | 0.7649 | 0.7650 |
| Line 69 | 101,247 | 0.7662 | 0.7659 |
| Public validation mask | 7,446 | 0.7065 | 0.7038 |
| w041 | 13,043 | 0.7992 | 0.8177 |

For the 95,730 sites with valid left and right controls, F1 was 0.7721 on the mesh and 0.7672 on the human grid. Moving the sampling address left or right by 128 pixels (1.23 mm) dropped F1 to 0.4746 and 0.4467. The small differences between the two unrolls do not establish a winner. **w041 remains weaker** on the mesh, with 1,442 missed ink sites versus 1,195 on the human grid.

[Compare predictions with the marks in the viewer](OPEN.html#ink). The w044 crop has 6,446 false positives and 2,546 missed positives. Switch off the overlay to see the model scores alone. Unmarked regions remain unknown. No transcription or unseen-scroll accuracy is claimed.

## Check the release locally

Keep this directory together. Open `OPEN.html` locally in a browser. GitHub shows its source. For a numerical replay with Python 3.11 or later, run the following in this directory.

```sh
python -m pip install numpy scipy
python check.py --full
```

The check recomputes the routes from released eligibility masks, checks their XYZ positions and CT statistics, reconstructs the 92 collections from the projection table, and recomputes ink scores from the [label and score counts](ink.csv). [Methods and inputs](METHODS.md) describes the optional replay against the original surfaces.

The scans, registered surfaces and human ink labels come from the [Vesuvius Challenge](https://scrollprize.org/data_browser). Their source terms apply to the data and derived examples. These measurements use the frozen original readers, before the later registered repair and Atlas rerun.
