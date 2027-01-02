# F0 and Atlas from raw CT cubes

**Rebuild the predictor after pulling** to enable the automatic grid checks.
For [the MLP](NEURAL_SCROLL.md#fit-your-own-scroll), include `--save-f0` on the first
prediction to get both the repaired masks and `f0.zarr` in one GPU run.
The default cache keeps only threshold decisions.

## Fix a DINOvol hash mismatch

From the repository root, give the [setup helper](../scripts/prepare_atlas_upstream.py)
a **new** destination and your old `--upstream` directory. Replace `OLD_ATLAS`
with the path containing `dinovol_2`. The helper needs only Python 3.11+.

```sh
python scripts/prepare_atlas_upstream.py output/atlas-upstream --reuse OLD_ATLAS
```

Keep your existing `--f0` argument. Use **`--upstream output/atlas-upstream`**
on the next run. The helper leaves the original tree alone, copies
matching files and fetches missing or changed
sources. It checks local weights and stops on a bad checkpoint. Omit
`--reuse` for a fresh download. Rerun after an interrupted transfer to
reuse completed files.

To diagnose an existing directory offline, run
`python scripts/prepare_atlas_upstream.py OLD_ATLAS --check`. Add
`--f0 PATH` to check that checkpoint too. This lists extra, missing and
modified files, including CRLF conversions, without importing the downloaded code.

## Start from scratch

The following PowerShell example downloads about 3.1 GB including F0.
The helper checks every file against the [predictor's pins](../engines/surface_prediction/socratic_method/atlas/models.py).
See the [upstream terms](../engines/surface_prediction/NOTICE).

```powershell
$upstream = "output/atlas-upstream"
$checkpoint = "output/f0.pt"
python scripts/prepare_atlas_upstream.py $upstream --f0 $checkpoint
```

For inference use a CUDA GPU with BF16 support, a CUDA build of PyTorch and
its matching torchvision. The engine queries `nvidia-smi` and checks the
configured power limit (default maximum 600.5 W). We tested Python 3.12
with PyTorch 2.11.0+cu128 and torchvision 0.26.0. In that environment run

```powershell
python -m pip install "numpy>=2" scipy tifffile numcodecs scikit-image safetensors einops timm==1.0.22 dynamic-network-architectures==0.4.4
python engines/build.py surface_prediction --register
$predict = (python scripts/engine_audit.py resolve surface_prediction | ConvertFrom-Json).path
python -IB $predict --selftest
python -IB scripts/prepare_atlas_upstream.py $upstream --f0 $checkpoint --check --smoke-test $predict --save-f0
```

The archive's `--selftest` tests selection and repair without weights.
**`--smoke-test`** runs both models on synthetic layers with an empty cache,
then checks the published mask and, with `--save-f0`, the probability
volume. It uses temporary storage and no CT data.

## Prepare a grid

Verify the acquisition, volume ID and native level 0 before carving cubes.
For PHerc0139 use ESRF `20250720065842`, volume `20250728140407`, 9.362 µm,
113 keV. Use the original full scan as the source. A cropped Zarr can
itself report a locally valid shape.

For a local uint8 Zarr v2, let the predictor read the full shape, carve
the surrounding cubes and write the manifest. Give it a new directory
and the target box in absolute level 0 voxels. This example uses a
synthetic scan. Replace the source, name and box with your own.

```powershell
python -m pip install zarr
$grid = "output/raw-grid"
python -IB $predict prepare-grid $grid --raw synthetic.zarr --scroll synthetic --box 128 256 128 384 128 384
```

The command reads `0/.zarray` and copies it to `source_level0.zarray`
inside the grid. It checks that every required source chunk exists.
Missing chunks in a partial mirror can otherwise read back as zeros.
Keep this metadata with the TIFFs when moving the grid to another machine.

### Check an existing grid

Set `$grid` to the directory containing `manifest.json` and `cubes_RAW/`.
To check the dimensions and presence of the required TIFFs without
weights, a GPU or output files, run

```powershell
python -IB $predict check-grid $grid --save-f0
```

`run`, `predict` and `select` check automatically. For a shard, `check-grid`
and `predict` accept the same `--targets` file. The example above predicts
four cubes and reads 48 including their neighbours. Its manifest includes

```json
{
  "scroll": "synthetic",
  "chunk_size": 128,
  "target_bbox_l0_zyx": [128, 256, 128, 384, 128, 384],
  "source_volume_shape_zyx": [384, 512, 512]
}
```

Use absolute voxel bounds Z start/end, Y start/end, X start/end, aligned
to 128 with exclusive ends. Give the **full scan shape** for boundary
padding. The older `bbox_l0_zyx` field alone does not specify the target.
Each `cubes_RAW/z00000_y00000_x00000.tif` style file holds a 128³ uint8
cube in Z,Y,X order. Supply all target cubes and one surrounding layer
of in-scan neighbours, including corners. The model reads a 32-voxel halo.

**If a check fails**, keep the target in scan coordinates and rebuild
from the original scan with `prepare-grid`. Shrinking the scan dimensions
to the target can create a false surface at the crop boundary. We observed
seven turns on a six-turn synthetic roll with that mistake.

Interior targets with complete neighbours work without a metadata copy.
When the 32-voxel halo crosses a real scan edge, the predictor checks
the full shape against the original level 0 metadata before allowing
zero padding. For older grids, point `sources.raw` at the local scan root
or copy its original `0/.zarray` to `$grid/source_level0.zarray`. An
inconsistent shape or missing in-scan neighbour stops the job.

## Run a grid

```powershell
$cache = "output/pair-cache"
$output = "output/selected"
python -IB $predict run $grid $cache $output --f0 $checkpoint --upstream $upstream --save-f0
```

Use a job-specific cache and a new output directory. To resume on the
same inputs, keep the cache and choose a fresh output path. For split
jobs pass `--save-f0` to **both** `predict` and `select`. Use `--workers 1`
for serial selection. Omit `--save-f0` throughout if you only need masks.

Wait for `$output/cubes_PRED/present.json`. Pass `$output` to
[`fiesta.py region --grid`](FIRST_MESH.md#choose-a-region) in binary mode.
The masks have already been repaired. Keep `provenance.json` and `audit/`.
The region command accepts up to 12 cubes along each axis. For a custom
scan, supply an axis CSV with header `Z_l0,y_l0,x_l0` covering the full
box and a measured `--pitch` in voxels between adjacent turns. For larger
grids, run [`grid_pipeline`](SHEET_ASSEMBLY.md) directly and pass its
output directory to the MLP.

## Pass the result to the MLP

If the region run wrote `output/region`, use `--meshes output/region/mesh`
and `--prediction output/selected/f0.zarr` from the repository root.
Use the same level 0 box and axis. No target turn count is needed.

`--save-f0` reads the full shape from the original metadata or
`source_volume_shape_zyx`. It stores the F0
probabilities in the cache and writes a 3D uint8 Zarr v2 at level `0` in
absolute scan coordinates. Each target cube uses 2 MiB in the volume
plus its compressed cache entry. Chunks outside the target box read as
zero. The encoding matches `f0_prob_zarr`, rounding the float16 F0
probabilities multiplied by 255. Selection uses the original unrounded
probabilities. `provenance.json` includes a SHA-256 for each F0 chunk.

If you already ran without `--save-f0`, the masks and cached decisions
cannot reconstruct the probabilities. Use an existing verified F0 volume
in the same scan frame or rerun prediction with a fresh cache and output.

## Exact upstream layout

The predictor hashes **every** Python path and its bytes under `dinovol_2`.
A full [Villa checkout](https://github.com/ScrollPrize/villa/tree/f05d1c52784fff342df1ce7dd9d35b397fac2e0e/dinovol/dinovol_2)
includes extra files. Keep these 15 files with original LF endings,
including all four `__init__.py` files. Per-file SHA-256 values and
pinned download URLs are in the [helper](../scripts/prepare_atlas_upstream.py).

```text
atlas-upstream/
  model.py
  atlas-mini-h.safetensors
  g256.pt
  dinovol_2/
    __init__.py
    model/
      __init__.py  backbone.py  dinov2_eva.py  model.py  patch_encode_decode.py  rope.py
    ops/
      __init__.py  channel_norm.py  fp8_inference.py  point_embeddings.py
      precision.py  selected_interpolation.py
    training/
      __init__.py  checkpoint.py
```

The [F0 checkpoint](https://github.com/Hob3rMallow/socratic_method/blob/7f86cbf8d38155b37fdd39449c6775ec50344b6c/releases/c3-f0-200k-20260907/checkpoint_f0_00200000.pt)
is separate. If fetching manually, use the 409,674,095-byte Git LFS file.
