# PHerc0139 from surface prediction to CT sampling

[Follow the line 69 path and compare three scrolls](../examples/papyrus_paths/README.md) ·
[Inspect the six CT comparisons](../examples/reader_guard/README.md) ·
[Run the two-sheet demo](../scripts/reader_guard/README.md) ·
[Fit additional surfaces](../scripts/wrap_separation/ATLAS_AUGMENT.md)

A mesh triangle can be close to a human surface while the reader takes its CT
profile from another turn. Other failures begin earlier. We followed 2,650,221
systematic positions on 38 public surfaces through the PHerc0139 reconstruction
of volume `20260102150214`. One working voxel measures 9.596 µm.

## Where material disappeared

The [geometry table](../examples/reader_guard/results/by_winding.csv) records
2,047,400 positions with a joined face within three voxels. Among the 114,256
positions with no face within six voxels, 114,046 were already missing at the
last cube mesh, 176 lacked complete evidence and 34 had nearby triangles before
assembly. In two 64 × 64 windows on w058 and w059, neither model voted foreground
near 421 of 483 missing positions. [Stage counts](../examples/reader_guard/results/meshing_summary.csv)
measure positions, which can share the same triangle or component.

The extractor kept the largest 20 eligible components in each cube. A 783-voxel
component on w059 ranked 22nd. We replayed eight selected cubes including a
control with the same overlap handling and size floor. Removing the cap kept
**285,342 original triangles** by exact vertex comparison and added 36,320.
Of 130 previously missing positions brought within six voxels, 64 also passed
the stricter three-voxel and absolute normal cosine ≥ 0.8 test. The
[replay table](../examples/reader_guard/results/mesh-replay.csv) covers these
targeted cubes only. Additional triangles still need sheet assignment.

## Which Atlas traces belong on the sheet?

Mesh F0 first and hold the measured layout fixed. Use observed Atlas traces
only where the already placed hybrid supports the continuation. Treat previous
fill, growth and competing turns as obstacles. Fit quadribbon after collecting
the evidence. Keep the added faces in a separate file for review.

![A curved trace and the corresponding scanner slice on w047](../examples/reader_guard/figures/w047.png)

Moving the front inward by one observed row increased the separation from
a protected sample from 5.64 to 8.14 voxels. The teal trace follows the
observations. The gap to the pinned controls remains open.

In a selected pilot, 49 patches from extraction and six from Atlas covered
90 previously missed reference positions on 27 windings. Human references
informed both selection and acceptance. None of the additions came within six
voxels of 2,079,142 aligned controls in that pilot, which included extra ink
samples. Only six patches passed the placement checks on the original lines.
Their 236 triangles fit 993 previously vacant positions. The overlays below
show geometry. They carry no ink predictions.

![Teal additions in six vacant areas on four lines](../examples/reader_guard/figures/published.png)

## What a better surface can change

At the same 177,778 labeled positions we ran the frozen main_p30m reader on
the original and human surfaces. Each pair required a retained reader centre
within three voxels and signed normal cosine ≥ 0.8. The human input used its
own orientation and context, with 21 trilinear samples at unit depth spacing.
At threshold 0.50, the original reader disagreed with 30,700 labels. Sampling
the human unroll resolved 6,394 and introduced 6,056, leaving 30,362.
**24,306 errors persisted on both surfaces.** The [paired counts](../examples/reader_guard/results/paired_ink.csv)
include false positives and false negatives. Neither w058 nor w059 had public
ink labels in this comparison.

These tests distinguish missing geometry from sampling conflicts and ink
disagreements. They do not establish improved transcription accuracy.

## Build and check the engines

Use Python 3.11+ and the [workstation prerequisites](WORKSTATION.md#build-an-engine-of-record).
We tested the commands on Windows x64. Run from the repository root. The
[portable demo](../scripts/reader_guard/README.md) only needs NumPy and tifffile.
For the native geometry and repair checks, install the other dependencies below.

```powershell
./build-deps.ps1
python -m pip install numpy scipy tifffile opencv-python-headless
python engines/build.py mesher --engine cube_mesh_bk2c_baseline --register
python engines/build.py mesher --engine cube_mesh_bk2c_uncapped --register
python engines/build.py asm_ribbon_assembly --register
python engines/build.py atlas_quadribbon --register
python engines/build.py atlas_augmentation --register
python engines/build.py ink_closeup --register
python engines/build.py closeup_trailfill --register
python engines/build.py closeup_trailfill_export --register
python engines/build.py joined_sheet_trailfill --register
$atlas = (python scripts/engine_audit.py resolve atlas_augmentation | ConvertFrom-Json).path
$repair = (python scripts/engine_audit.py resolve joined_sheet_trailfill | ConvertFrom-Json).path
python -IB $atlas --selftest
python -IB $repair --selftest
python tests/test_joined_intake.py
python examples/reader_guard/check_results.py
```

The two meshers are alternatives. The historical mesher remains the default.
The layer assembly recipe is the December 26 zones2 build. It preserves the
six-round ceiling and 90% minimum per chart for original 3D area within ±10%
stretch. Select the previous recipe with
`--engine sheet_assemble_20261221_afgw8b_area90_field45`.

The build binds each Python archive to local binary hashes. Rebuild the
corresponding archive after changing the fitter, solver or exporter. The
[Atlas guide](../scripts/wrap_separation/ATLAS_AUGMENT.md) defines tile fields,
curved continuation, review, inset retries and the final placement checks.

### Starting from raw cubes

If you already have the prediction volumes, skip this step. The
[paired predictor](../engines/surface_prediction/socratic_method/atlas/engine.py)
also requires PyTorch and scikit-image. For inference, supply a CUDA-capable
environment, safetensors, the F0 checkpoint and a matching upstream Atlas
directory containing the model implementation, weights and DINOVOL code.
[Model hashes](../engines/surface_prediction/socratic_method/atlas/models.py)
identify the inputs. The [notice](../engines/surface_prediction/NOTICE)
describes the separate upstream terms.

```powershell
python engines/build.py surface_prediction --register
$predict = (python scripts/engine_audit.py resolve surface_prediction | ConvertFrom-Json).path
python -IB $predict --selftest
python -IB $predict run $grid $cache $output --f0 $checkpoint --upstream $upstream
```

Use a grid with `manifest.json` and 128³ uint8 TIFFs in `cubes_RAW/`. The
`predict` and `select` subcommands allow separate machines to share a cache.
The cache holds binary decisions. The self-test uses a synthetic crossing and
a supported gap, without loading external weights.

## Repair before reader intake

The [intake](../scripts/first_letters/lead_intake.py) checks for a composed
ribbon or grow/join layout after merging CT blocks and before registering
the sheet. The [repair policy](../configs/joined_sheet_trailfill.json) covers
every physical region including trays. It reserves contested addresses, floods
from outside each region to locate enclosed gaps, solves twice and rereads
the derived chunks and masks. It preserves the original volume. If the masks,
ledger, plan or engine hashes disagree, intake stops.

On a workstation with a completed assembly and the registered `vc_render`
renderer, use the following commands with an existing assembly plan and a new
destination. The plan provides the original job ID, experiment and review
directories, job configuration and hash, sheet and box, axis hash, local and
worker assembly hashes and absolute engine paths. The assembly audit must certify
source preservation, contact checks and geometry. Leave the source plan intact.

```powershell
python scripts/assemble/freeze_joined.py $sourcePlan $newPlan
$env:VESUVIUS_RUN_SPEC = (Resolve-Path $newPlan).Path
```

Run the workstation's annotator-first intake for that job with this environment.
For a reimport, use a separate sheet identity and fresh output directory.
The intake writes a request beside the layer report. To resume a prepared
request or check the resulting publication directly, run

```powershell
python -IB $repair ensure $request
python -IB $repair verify $receipt
```

The receipt is `joined_ready.json` beside the request. When approved native
contacts are available, the derived build also accepts a pinned
`registered_patches` evidence manifest before computing the interior. This
option came with an earlier variant (e37cfc3e6fe7) and is part of the current
record, 02946f1a6554. A comparison image alone cannot supply those contacts.

The current record adds a second pass over the narrow cracks that remain after
the fill. It fills them from verified 21-layer CT columns, then refits small
filled islands that step more than three voxels away from the surface around
them. If a check fails, the earlier result stays.

For a reviewed [contact layout](../scripts/ink/scroll_contact_layout.py),
use the original campaign directory, its layer report, the approved
`contact-comparison-v2` JSON and a fresh destination. The input faces and
all 21 sample values come from the original reader. The evidence builder
checks their identities before writing `evidence.json` and `pairs.npz`.

```powershell
python scripts/ink/scroll_patch_prefill.py $campaign $report $comparison $evidence
```

The comparison and registration tools additionally use Pillow and imagecodecs.
Only use the optional `--relocations` argument with reviewed, reversible moves.
Keep the original donor addresses available.

Five local trials reproduced 136,757 added CT columns on replay. Of those,
62,268 carried independent support, 41,651 were inferred and 32,838 lay near
other surfaces. The final two classes remain uncertain. Full-size windows can
produce different boundaries. The [reader comparison](../examples/reader_guard/README.md)
covers the original layout and includes the cost of masking aligned controls.

The source CT, human segmentations and labels are from the
[Vesuvius Challenge](https://scrollprize.org/data_browser). The published
summaries can be checked without a scanner volume. Repeating the full
measurements requires the original scan, predictions, meshes, reader grids,
frozen model and reference registration.
