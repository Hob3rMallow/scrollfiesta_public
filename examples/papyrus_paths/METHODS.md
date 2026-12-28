# Three-scroll replay notes

[Results](README.md) · [Offline viewer](OPEN.html) · [Point collections](same_winding.json)

## Frozen inputs

| Key | Scan | Working voxel | Reader | First piece |
|---|---|---:|---|---:|
| 139 | PHerc0139 / 20260102150214, level 2 | 9.596 µm | `PHerc0139c42own6t8whole_z03712` | 74615 |
| 175 | PHerc0175A / 20250521115057, level 0 | 8.640 µm | `PHerc0175Ac42socraticglobal_z03840` | 4825 |
| 257 | PHerc0257 / 20250821151750, level 0 | 9.362 µm | `PHerc0257c42socraticglobal_z06400` | 4005 |

The three 42³ reconstructions have different surface predictions and assembly histories. We sorted each original piece list by descending covered pixel count. The smaller PHerc0139 sample includes the very large continuous layouts. All original ranks are present, including pieces split across reader lines or superseded by close-ups. [pieces.csv](pieces.csv) records planned and exported counts separately. Its x0,y0,x1,y1 identify a half-open source rectangle on the original sheet. The coordinates in `*-route.csv` are local to the piece. The viewer adds the reader origin to show line addresses.

The PHerc0257 line 3 close-up is a previously selected reading candidate. It uses a later refinement and has local scale warnings. It appears separately for comparison. Its path uses the close-up reader mask and contributes to none of the 50-piece statistics. Model predictions on PHerc0175A and PHerc0257 are exploratory.

## Geometry test

1. Use a single piece in its original orientation. Start with its native exported cell mask. Withhold the PHerc0139 reader guard flags for competing owners and discontinuous stencils. On the largest piece, the exported mask excluded 2,003,567 cells counted by the reader. No export-only cells were found. Requiring both masks invalidated four tiles of the initial walk and changed the walk from 16,281 to 16,289 points. The horizontal span stayed at 120,304 pixels. The other two largest-piece masks agreed with their reader masks on complete tiles.
2. Starting at the piece origin, use complete 8 × 8 tiles. All 64 pixels must pass. Read the centre node and every native mesh edge on both tile centre lines. Require lengths between 0.8 and 1.2 working voxels. Also remove the two endpoints of any neighbour chord outside 6.4–9.6 voxels. These checks cover the traversed centre lines. They cannot rule out sheet switches between nearby surfaces.
3. Use four-neighbour connectivity. Select the component with greatest column range. Ties take the first in raster order. Search from all its leftmost tiles to the first rightmost tile reached by breadth-first search. The straight control uses the longest uninterrupted horizontal sequence anywhere in the same mask. Span equals the difference in endpoint columns times 8 times the working voxel size. Travel along the path also includes vertical steps. The inset measure repeats the component search after three four-neighbour erosions. A 20 mm span is a descriptive threshold. The individual measurements allow other thresholds.
4. For the scanner check, compute a normal from native grid nodes two pixels either side of each centre in both directions. Require a cross product length above 6 square voxels. Orient the normal field consistently for each piece using the estimated axis. Sample the original uint8 scanner volume by nearest voxel at signed offsets −16 through +16. Exclude incomplete profiles. Compare the centre with the mean at −8 and +8. This is a material contrast check. The reconstruction used the same scan and a neighbouring sheet can also be bright.

[trace.py](trace.py) implements the tile test and search. For a small new piece use `python trace.py piece.npz walk.npz`. Supply a boolean `mask` of shape (H, W) after any guard, plus `nodes` of shape (H+1, W+1, 3) in working ZYX voxels. For large blocked exports, screen in horizontal bands with a one-node overlap and apply the neighbour check to all tile centres together. The [released archive](routes.npz) starts after screening. It contains, for example, `139-01_ok` (eligible bits packed along columns), `width` (number of tile columns), `path` (tile row and column), `ps` (ZYX), `norm`, `img` (33 CT samples) and `valid` (profile flag), each with the same piece prefix. The chord sum joins tile centres. The PHerc0139 run lengths instead sum all native centre-line edges between those centres.

The overview images show the largest piece on each scroll. Survey views cover the route at fixed index intervals with a few extra detail stops on PHerc0139. The 19 review views are centred on the first endpoint of each flagged step. XY samples are 416 × 416 crops at rounded working XYZ. A black margin in the first PHerc0139 view falls outside locally available CT. The flat views cover 3,072 × 2,048 reader pixels in native orientation. PHerc0257 normally displays rotated by 180° in the reader. [view_bounds.json](view_bounds.json) gives the point index, local left and top, then nonzero CT percentiles 1 and 99 for display. Negative indices denote the separate ink examples. Ink scores use a fixed linear display range from 0.15 to 0.90. No image synthesis or interpolation across holes enters the numerical tests.

## Check the human surfaces

Download the registered tifxyz axes listed in [surfaces.csv](surfaces.csv) from [PHerc0139 segments](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html#PHerc0139/segments/). Preserve their segment directories. For an optional full reprojection with Python 3.11+ run the following.

```sh
python -m pip install numpy scipy tifffile imagecodecs
python reproject.py /path/to/PHerc0139/segments
```

The script checks all 114 axis files against SHA-256. Divide registered XYZ by four to obtain working coordinates. Split every cell on its upper left to lower right diagonal. Discard triangles with a missing vertex, any edge over 10 voxels or squared cross product at most 1. Keep perpendicular projections inside a triangle, at most six working voxels away. For each point and surface, retain the nearest such hit. [projections.csv](projections.csv) contains 17,782 hits with triangle row, column, orientation and barycentric coefficients. The title surface is coded 100 in [reference.csv](reference.csv).

Count distinct surfaces within three working voxels. A usable edge needs unique hits at both endpoints, identical surface IDs and a reference-grid step of at most four nodes. The nominal step is about 1.6 nodes. [review.csv](review.csv) lists disagreements for pairs with two unique hits. It excludes all other pairs with missing or ambiguous evidence. A run must pass at every step for at least 32 steps. This is a test at discrete points on the mesh. No claims are made about the spaces between them.

Each collection uses level-0 XYZ on volume `20260102150214`, scale 2.399 µm. IDs are the zero-based route indices plus one. Order by point ID within each collection. The file omits `wind_a` and sets `winding_is_absolute` false. Keep the collections separate. The Villa loader and annotation normalizer at revision `84c449f94e7eeb3b05abdef2c5715be524725e15` accepted them. There has been no global fitting trial with these constraints.

## Ink comparison

Use the frozen main_p30m checkpoint `ca4a2064eeaff35b1d8c3d9fb138bbb5a0693c755d73e398277c29737790bb31`. Of 221,278 supervised mesh nodes in the study region, 177,778 had both usable scores after guard, centre distance ≤3 and signed normal cosine ≥0.8. The public grid uses its own local frame and 21 trilinear CT samples one working voxel apart. Unsupervised areas contribute no negatives. The public validation subset is reported separately. Training overlap has not been excluded.

[ink.csv](ink.csv) groups sites by reference label, predicted class at the original 0.50 threshold and score rounded to the nearest 0.001. F1 uses the original classes. ROC AUC uses the rounded scores with half credit for ties. Subsets overlap. For the address control require both horizontal offsets to be in bounds, valid, unflagged and have finite positive model scores on line 69. The overlay depicts supervised sites in a selected w044 crop, expanded for display. All counts use original sites.

Reproducing the mesh, render or ink inference upstream of these tables requires the scan volumes, surface predictions, original meshes, layout, registration and model. The images and measurements derive from [Vesuvius Challenge data](https://scrollprize.org/data_browser) and retain the source terms.
