# Reconstruct the recorded First Letters regions

First Letters prizes recognize the first readings from individual scrolls.
The project ledger records awards on three scrolls for which we have
reconstruction jobs. Each job describes a box in one particular CT scan.
We divide the box into 32 cubes on each side. Each cube is 128 voxels wide,
where a voxel is one sample of the 3D scan. This gives us a box 4096 voxels
on each side. The profiles below describe ScrollFiesta’s reconstructions,
and the dates are when the ledger recorded the awards. [Prize ledger](../configs/ink/fl_prize_status.json)

| Scroll | Prize recorded | Voxel size | Level-0 box, half-open Z / Y / X | Recorded job |
| --- | --- | --- | --- | --- |
| PHerc0343 | Oct 8, 2026 | 8.640 µm | 9984–14080 / 1792–5888 / 2944–7040 | [PHerc0343 JSON](../configs/region_jobs/fl_c32/pherc0343_c32_z09984.json) |
| PHerc0306B | Nov 2, 2026 | 8.640 µm | 7808–11904 / 1920–6016 / 2816–6912 | [PHerc0306B JSON](../configs/region_jobs/fl_c32/pherc0306b_c32_z07808b.json) |
| PHerc0211 | Nov 14, 2026 | 9.362 µm | 6656–10752 / 1664–5760 / 1408–5504 | [PHerc0211 JSON](../configs/region_jobs/fl_c32/pherc0211_c32_z06656b.json) |

The jobs share 13 reconstruction *engine records*. Each record identifies
the version of a compiled program that performed a stage of the run.
Three of these roles, `asm_ribbon`, `sheet_layers_blocks` and `tifxyz`, have
newer records since December. The registry keeps the pinned engines as
alternatives, and the build stage builds them from `engines/reference/`. The
surface recipe also identifies F0, the model that predicts papyrus in the
scan, and the repair program that fills short gaps in its prediction. The
recipe specifies the 16 overlapping depth windows where that repair runs.
The public profiles retain the original job and template checksums.
PHerc0343 and PHerc0211 include the measured axis of the roll and its
*pitch*, the radial distance between successive turns. For PHerc0306B the
archive preserved the starting estimate. The runner fits the axis from the
CT and measures pitch from the F0 predictions.
[Engine pins](../configs/region_jobs/fl_c32/engines.json) ·
[Surface recipe](../configs/region_jobs/fl_c32/surface_recipe.json) ·
[Assembly configuration](../configs/region_jobs/fl_c32/assembly_template.json)

## Inspect or build a job

From the repository root, print the crop, surface prediction command, repair
windows and native reconstruction commands. The plan needs only Python and
the checkout. Substitute any scroll in the table.

```sh
python scripts/first_letters/reconstruct_scroll.py PHerc0306B plan
python scripts/first_letters/reconstruct_scroll.py PHerc0306B build
```

The build command compiles and registers the source revisions in
`build/engines/<record>/`. It uses the native build dependencies described in the
workstation guide. Local executable checksums can differ across toolchains.
Each run records the hashes of the actual binaries it uses.
[Build guide](WORKSTATION.md) · [Runner](../scripts/first_letters/reconstruct_scroll.py)

## Run from CT

Use a local mirror of the Zarr v2 volume named by the profile's `raw_url`. Keep
its original coordinates, level-0 shape and 128-voxel chunk grid. Install the
ScrollFiesta Python package with the ink dependencies. To generate surface
predictions, also install the public Socratic Method inference CLI and its F0
checkpoint, and put `socratic-predict` on the path. Its checkpoint digest and
the job's threshold of 0.35 are in the surface recipe.
[Socratic Method inference](https://github.com/Hob3rMallow/socratic_method/blob/main/docs/predict.md)

```sh
python scripts/first_letters/reconstruct_scroll.py PHerc0211 all --raw /data/PHerc0211/raw.zarr --work output/pherc0211-reference
```

The runner generates F0 predictions, prepares renderer-readable CT, fits or
loads the axis, and applies the native additive repair in the recorded windows.
Each pair of core layers comes from the window that owned it in the generated
job. The native stages separate touching wraps, stitch tile colors, mesh the
cubes, assemble a sheet, export a winding-aware ribbon and sample 21 CT layers
with surface geometry. The final directory contains a layers report, validity
mask, geometry and the surface-aligned CT stack. The checkpoint and scorer can
read windows from that stack. [Ink model and inference](../models/main_p30m/README.md)

## Resume from existing inputs

Supply a repaired `cubes_PRED` grid to start at untangling. For PHerc0306B also
supply its original F0 predictions so the runner can measure pitch. To start
one step earlier, supply only `--f0-grid`. Use `--render-raw` when an existing
uncompressed 128³ uint8 Zarr or native RAW cube directory is available.

```sh
python scripts/first_letters/reconstruct_scroll.py PHerc0306B all --raw /data/PHerc0306B/raw.zarr --fixed-grid /data/PHerc0306B/f0_fixed --f0-grid /data/PHerc0306B/f0_pred --work output/pherc0306b-reference
```

Use the same arguments on a retry. The output directory records input paths,
configuration and completed stages. Each native stage can also be requested
separately. `--threads N` caps the recorded workers. The original bottom-up
assembly has a five-hour work budget, so different host speeds can affect the
result. The recorded configs request a zero minimum piece area. The pinned
assembler rejects literal zero in checkpoint mode. The runner supplies the
smallest positive normal double for that one argument so every positive-area
piece qualifies. The winding-ribbon exporter accepts the original zero.
The full-volume scans and generated intermediate grids are external
inputs or outputs. The smaller PHerc0343 ink example runs from the checkout.

## Inspect the original candidate records

Two earlier submission packages survived in the development archive. Their
original claim JSON preserves the model digest, image crop, candidate windows
and measured area. The associated configs retain the archived models and
tool checksums. The historic fine-tunes and workspaces are required to rerun
those exact submissions. Their geometry and model identities differ from the
current 32³ profiles above.

| Scroll | Archived ScrollFiesta case | Original claim | Historical build and render settings |
| --- | --- | --- | --- |
| PHerc0343 | Dragon region, October 4 draft. Another team received the prize. | [Claim JSON](../examples/first_letters/pherc0343_20261004/claim.json) | [Dragon configuration](../configs/first_letters/pherc0343_dragon_submission.json) |
| PHerc0211 | Candidate 5, October 10. The primary 18.22 × 21.73 mm window covers 3.9277 cm² on the 3D surface. | [Claim JSON](../examples/first_letters/pherc0211_20261010/claim.json) | [Candidate configuration](../configs/first_letters/pherc0211_cand5_submission.json) · [Legend variant](../configs/first_letters/pherc0211_cand5_submission_legend.json) |

For PHerc0306B the archive contains the generated reconstruction job. Its
available records include no ScrollFiesta submission claim.

The archival driver defaults to the PHerc0343 config. Set
`FL_SUBMISSION_CONFIG` to the path of either PHerc0211 config to use that
case. Use its local self-test to exercise the claim geometry and map checks.
[Historical submission driver](../scripts/first_letters/fl_submission.py)

```sh
python scripts/first_letters/fl_submission.py --selftest
```
