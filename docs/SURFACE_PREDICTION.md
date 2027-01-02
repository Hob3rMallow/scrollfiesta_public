# F0 and Atlas from raw CT cubes

## Fix a DINOvol hash mismatch

From the repository root, give the [setup helper](../scripts/prepare_atlas_upstream.py)
a **new** destination and your old `--upstream` directory. Replace `OLD_ATLAS`
with the path containing `dinovol_2`. The helper needs only Python 3.11+.

```sh
python scripts/prepare_atlas_upstream.py output/atlas-upstream --reuse OLD_ATLAS
```

Keep your existing `--f0` argument. Use **`--upstream output/atlas-upstream`**
on the next run. An existing predictor build works. The helper leaves the
original tree alone, copies matching files and fetches missing or changed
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
python -IB scripts/prepare_atlas_upstream.py $upstream --f0 $checkpoint --check --smoke-test $predict
```

The archive's `--selftest` tests selection and repair without weights.
**`--smoke-test`** runs both models on synthetic layers with an empty cache,
then checks the published mask. It uses temporary storage and no CT data.

## Run a grid

Verify the acquisition, volume ID and native level 0 before carving cubes.
For PHerc0139 use ESRF `20250720065842`, volume `20250728140407`, 9.362 µm,
113 keV. Set `$grid` to the folder containing `manifest.json` and `cubes_RAW/`.
This example describes a synthetic 128 × 128 × 512 volume.

```json
{
  "scroll": "synthetic",
  "chunk_size": 128,
  "target_bbox_l0_zyx": [0, 128, 0, 128, 0, 512],
  "source_volume_shape_zyx": [128, 128, 512]
}
```

Use absolute voxel bounds Z start/end, Y start/end, X start/end, aligned
to 128 with exclusive ends. Give the **full scan shape** for boundary
padding. The older `bbox_l0_zyx` field alone does not specify the target.
Each `cubes_RAW/z00000_y00000_x00000.tif` style file holds a 128³ uint8
cube in Z,Y,X order. Supply all target cubes and one surrounding layer
of in-scan neighbours, including corners. The model reads a 32-voxel halo.

```powershell
$grid = "output/raw-grid"
$cache = "output/pair-cache"
$output = "output/selected"
python -IB $predict run $grid $cache $output --f0 $checkpoint --upstream $upstream
```

Use a job-specific cache and a new output directory. To resume on the
same inputs, keep the cache and choose a fresh output path. `predict` and
`select` can also run separately. Use `--workers 1` for serial selection.

Wait for `$output/cubes_PRED/present.json`. Pass `$output` to
[`fiesta.py region --grid`](FIRST_MESH.md#choose-a-region) in binary mode.
The masks have already been repaired. Keep `provenance.json` and `audit/`.

For [the MLP](NEURAL_SCROLL.md#fit-your-own-scroll), the region run's
`mesh/` directory is a valid `--meshes` input. Plan for a separate
`--prediction` volume in the same scan frame. The binary TIFFs and
the threshold decisions in the pair cache cannot recover the original
F0 probabilities.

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
