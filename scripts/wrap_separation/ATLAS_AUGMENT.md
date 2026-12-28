# Mesh-first Atlas augmentation

## Engine of record

First [build the native engine and archive](../../docs/PHERC0139.md#build-and-check-the-engines).

Resolve `atlas_augmentation` and its native `atlas_quadribbon` fitter from the local engine registry at the start of a run. Pin both digests for the entire run. The archive verifies the adjacent native quadribbon executable before use. The registered [driver](atlas_record.py) requires the same frozen F0 and placed layout at fit and export time. It keeps the primary meshes fixed and writes review supplements separately from the live reader.

From the repository root in PowerShell, with an ordered set of NPZ paths in `$tiles` and a new SSD directory in `$destination`

```powershell
$pin = python -B scripts/engine_audit.py resolve atlas_augmentation | ConvertFrom-Json
$native = python -B scripts/engine_audit.py resolve atlas_quadribbon | ConvertFrom-Json
$archive = $pin.path
$quadribbon = $native.path
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $pin.sha256) { throw 'Atlas engine changed' }
if ((Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path (Split-Path $archive) quadribbon.exe)).Hash -ne $native.sha256) { throw 'Atlas native fitter changed' }
python -IB $archive --selftest
if ($LASTEXITCODE) { throw 'Atlas controls failed' }
python -IB $archive fit --out "$destination/fit" @tiles
if ($LASTEXITCODE) { throw 'Atlas fit failed' }
```

First mesh pure F0. Propose additional observations only with measured support from the placed hybrid and keep fill and growth as obstacles. The final native fit runs after those checks. Use [review_faces](atlas_reference_review.py) to make an independent decision on the fitted geometry using the registered reference surfaces and protected controls. Save its JSON result to `$approval`. Run the following stages in order, stopping on any error.

```powershell
$receipt = "$destination/fit/receipt.json"
python -IB $archive review --out "$destination/review" --receipt $receipt --review $approval @tiles
if ($LASTEXITCODE) { throw 'Atlas review failed' }
python -IB $archive inset --out "$destination/inset" --receipt $receipt --admission "$destination/review/manifest.json" @tiles
if ($LASTEXITCODE) { throw 'Atlas inset failed' }
```

If the inset retry emits candidates, repeat the independent review against its own receipt. Only observed triangles can pass. Check the two sets together for duplicates, sheet separation, per-chart stretch, held-out alignment and occupancy in the final repaired reader before publication. A fit receipt alone grants no placement.

## Direct development runs

Use the pinned quadribbon executable with global fitting and fixed-control support. Supply a fresh output directory on SSD and an ordered list of NPZ tiles. For example, from the repository root in PowerShell

```powershell
python scripts/wrap_separation/atlas_augment.py --engine $quadribbon --threads 2 --out $destination @tiles
```

For tiled data loaded directly from a run, call `fit_and_augment(tiles, load, engine, destination, threads=2)`. The loader returns a `FixedLayout` and evidence dictionary. Each invocation must return the same geometry, observations, masks and CT. The script checks the content fingerprint again before writing additions. [load_tile](atlas_mesh_first.py) implements the file contract.

| NPZ field | Meaning |
| --- | --- |
| `origin` | Integral world Z,Y,X at voxel zero |
| `f0_xyz`, `f0_faces` | Immutable primary vertices (float32) and triangle indices |
| `measured_xyz`, `measured_faces`, `measured_region` | Measured placed hybrid with one protected region per vertex |
| `fill_*`, `grow_*` | Same fields as measured, for exclusion only. Use explicit empty arrays for absent layers |
| `ct`, `flags`, `source` | Matching uint8 volumes for CT, evidence flags and vote provenance |
| `profile_ct` (optional) | Registered raw CT with a symmetric halo on each axis and a byte-identical central `ct`. Use the same scan at the same resolution. The PHerc0139 run reads 12 extra voxels on each side. |
| `old`, `new`, `cuts` | Matching boolean volumes for the original prediction, evaluated Atlas alternative and explicit cuts |

Use complete local geometry, including adjacent faces or layers within the search and clearance margins. Coordinate units are working voxels. Keep all tile origins distinct and all tiles in a batch in the same coordinate system. The PHerc0139 study used 256³ tiles with 24 voxels of surrounding placed geometry. Its measured hybrid was already placed before proposal generation.

## What the command does

1. Load F0 and all barriers. Recover new, uncut, CT-bearing Atlas votes. Test the four possible origins of the stride-two observation grid. A cell requires a complete, single-interval observation footprint. Differing proposed region IDs on one trace block admission.
2. Try a straight continuation. If its support is insufficient, estimate the height slope and curvature from connected inward cells. Adjacent starts can differ by one cell. Prefer a common terminal row. When the measured rim also steps by one cell, follow adjacent triangles on the same owner. Check the forward and reverse height predictions, the measured tangent and the whole backing band. The proposed distance cannot exceed the depth of observed support. Each rim control has an actual measured triangle and barycentric weights.
3. Screen the full paths for competing geometry, original foreground, missing CT and cuts. Resolve overlapping proposals before fitting. Run quadribbon once on the complete selected bank with measured controls fixed. Verify four checkpoints, repeat the checks on the fitted result and trim away the control strip.
4. Keep an edge-connected piece of at least eight faces over complete observed cells. Verify that at least two consecutive supporting rim edges remain. Require adequate CT agreement across both ends of the temporary bridge. Evaluate even depth offsets from −10 through 10. When coarsening removes a vertex, sample the exact UV point inside a surviving triangle. Missing triangles provide no evidence.
5. Append qualifying faces after the F0 prefix. Verify the output and write the manifest last. The automatic path requires at least three original support edges, a 10th-percentile CT correlation of at least 0.75 at both ends and a conservative two-voxel clearance. Treat it as a candidate for evaluation. CT and distance alone can miss a wrong winding.

The optional halo only supplies CT profiles at the tile edge. The fit still uses the original tile. The export records the profile volume origin, shape and SHA-256. Never supply artificial padding to replace missing scan data.

## Independent reference review

For a separate review, call [review_faces](atlas_reference_review.py) on `fit/receipt.json`, the registered meshes and the fixed query grid. The supplied distance function must return linear distances and signed cosines to actual triangles. A unique winding must agree with at least 75% of the sampled patch, with a consistent sign. Retain only directly observed faces where **every** sampled point is within three voxels with absolute cosine at least 0.8. A second winding within 3.91 voxels, including near the controls, blocks the patch. Require a retained gap hit and exclude additions within six voxels of an aligned control. Persist the returned object as JSON together with the reference identity.

```powershell
python scripts/wrap_separation/atlas_augment.py --receipt "$destination/fit/receipt.json" --review $approved --out $reviewed @tiles
```

The review file is an independent approval input tied to the fit receipt. Keep it and its reference hashes with the run. This route uses two or more original support edges, a CT floor of 0.60 and a conservative one-voxel clearance. It repeats the retained-rim, observation coverage and ownership checks. Automatic and reviewed exports are alternatives from the same fit. Do not union them.

If using extra full-resolution reference samples, deduplicate by winding, row and column against the entire original query set, including its ink supervision. Keep the original gap and control classifications for repeated positions.

## Retry a withheld rim

When the original contact front fails review, [atlas_inset.py](atlas_inset.py) can try moving that front one observed row inward. Provide the complete admission manifest from the original fit and the same ordered input tiles and engine.

```powershell
python scripts/wrap_separation/atlas_inset.py --receipt "$destination/fit/receipt.json" --admission "$reviewed/manifest.json" --engine $quadribbon --out $retry @tiles
```

The retry excludes previously added patches. It checks hashes and rebuilds connected backing on the original side and owner. It fits a new strip using the observed trend and the measured endpoint tangent. The new `receipt.json` is for review only. Check `inset_source.json` for the two parent hashes, review the new receipt independently and recheck combined 3D clearance before using either result. Patch IDs are local to the panel and fit. Never copy approval from the first attempt.

## Inspect flat alignment separately

[atlas_local_chart.flatten](atlas_local_chart.py) unfolds a compact, connected addition without changing XYZ. Check for a unique owner using nearby measured contacts. Fit reader coordinates with `rigid` on the training contacts only. For residual failures, [bounded_placement](atlas_alignment.py) estimates a correction with a 2.5% scale limit, a maximum one-voxel displacement and a one-voxel stability limit under removal of each training block. Spatial blocks span six working voxels. The test set participates only in validation.

These routines do not establish page ownership. Recheck distortion, surviving contacts, 3D separation, and overlap against every measured, filled and grown triangle as well as every other addition before using a placement. Recompute for each changed layout. The [PHerc0139 continuation report](../../docs/PHERC0139.md) documents the tested inputs, rejected projections and separate reader export.

## Output contract

- `fit/receipt.json` contains the engine hash, tile fingerprints, phase, trace and decisions. The control NPZs preserve the source lattice, measured face IDs, weights and ray endpoints.
- `automatic/manifest.json` or the reviewed manifest lists changed tiles, unchanged tile indices and per-patch decisions. Only changed tiles get a new mesh. Keep unchanged tiles from the frozen baseline.
- `tile_NNNN/augmented.vmesh` is a world-only VESMESH1. The first `f0_vertices` and `f0_faces` belong to F0. Every later face references only later vertices. The additions remain separate from the measured layout.
- `provenance.npz` stores F0 component IDs, supplemental patch and region IDs, local UV, observation references and supplement vertex and face indices. Never promote local UVs to reader UVs. Discard an output without its completed manifest.
- A change to F0, the placed sheet, prior fill, growth or voting inputs requires a fresh run. The [PHerc0139 report](../../docs/PHERC0139.md) records the validation limits and the tested engine.

## Regression checks

Set `VESUVIUS_QUADRIBBON_BIN` to the pinned Release executable to include both native integration tests, then run the following from this directory.

```powershell
python -B -m unittest -v atlas_extra_surface_test atlas_mesh_first_test atlas_augment_test atlas_local_chart_test
```
