# Protect CT samples where two sheets share a flat address

A surface renderer has to choose a 3D position for each flat grid node. If two sheets project to the same address, the chosen sheet can look smooth while the reader samples the wrong layer. This tool masks suspect cells before ink inference and preserves the original files.

## Try the example

Use Python 3.10 or newer with NumPy and tifffile. From this directory, run

```sh
python -m pip install -r requirements.txt
python -B test_reader_guard.py
python -B demo.py example
```

The demo constructs two planes separated by 12 voxels. Their flat addresses overlap. The exported grid alone looks perfectly smooth. The program finds 285 affected cells out of 6,048 active cells. The demo checks the flag map, mask, all 21 CT planes and the unchanged input CT. Use a fresh output name on the next run.

## Use a real surface

```sh
python reader_guard.py nodes mesh.npz valid.tif screened --ct ct.tif --limit 4.5
```

Supply the original candidates that were available **before** assigning a unique owner to each node. A mesh triangulated from the winning TIFXYZ alone has already discarded the competing surfaces. The command expects a crop or block that fits in memory. Keep each crop within one orientation and piece, and use local UV in the stored node order.

* The TIFXYZ folder contains floating-point `x.tif`, `y.tif` and `z.tif` arrays of shape H × W. The reader convention treats nonpositive Z or a nonfinite coordinate as missing.
* Supply a triangular mesh as a NumPy archive with `xyz` of shape N × 3 in **X, Y, Z** order, `uv` of shape N × 2 in **column, row** order, and zero-based integer `faces` of shape M × 3. XYZ and node coordinates must use the same voxel grid. UV uses pixel units with the top-left node at (0, 0). Duplicate seam vertices if needed. Include all triangles touching the crop, even if their vertices lie outside it.
* For a crop of width w and height h, export **w + 2** columns and **h + 2** rows of nodes. Supply a matching h × w integer validity TIFF, with zero for absent cells. The two extra columns and rows support the renderer's normal calculation. Preserve this margin between tiles. Transform reflected source pieces into the stored orientation before cropping.
* The optional CT TIFF is one grayscale plane or a depth-first grayscale stack of shape D × h × w. For production, give the tool the full stack. Apply this before ink inference so a rejected neighbor cannot supply CT to a subsequent prediction.

For example, if the original packed UV addresses have already been transformed into exported node order, convert a triangular mesh with

```python
import numpy as np
np.savez("mesh.npz", xyz=np.asarray(points_xyz, dtype="f4"),
         uv=np.asarray(node_uv, dtype="f8") - [crop_left, crop_top],
         faces=np.asarray(triangles, dtype="i4"))
```

Keep the UV computation in double precision, especially on long packed sheets. A half-pixel texture offset or a transposed coordinate axis changes the answer.

## What the mask means

Four corner nodes define the CT centre. Two more nodes extend the horizontal and vertical differences used for its normal. For a cell starting at column u and row v, the footprint is

```text
           u      u+1     u+2
v          A ───── B
           │       │
v+1        C ───── D ───── E
                   │
v+2                F
```

At every covered integer node the tool interpolates **each** candidate triangle in 3D using barycentric weights. A conflict occurs when a candidate lies farther from the exported node than the limit. A separate check tests all six edges shown. The 4.5-voxel setting comes from this project's unit-pitch seam tolerance. Recalibrate it for other spacings, sampling stencils or coordinate systems.

| Value in reason.tif | Meaning |
|---:|---|
| 0 | No rejection, or the input cell was already inactive |
| 1 | Competing face |
| 2 | Excessive edge length |
| 3 | Both tests fired |
| 4 | Incomplete footprint on an active cell |

The tool writes `valid.tif`, `reason.tif`, `counts.json` and, if supplied, `ct.tif` in a new directory. It clears withheld addresses at every depth and preserves all other values. Keep the mask when reading these outputs. A zeroed profile indicates missing evidence.

## Limits

This is a conservative exclusion step. It cannot choose the correct owner, restore a missing sheet, certify all retained cells or find every overlap contained inside one grid cell. It can reject a correct owner when another face competes. Inspect local losses before adopting a mask. The NumPy implementation is for blocks and examples. The large PHerc0139 run used a native block implementation with the same ownership and edge tests. The portable implementation additionally rejects incomplete active stencils.
