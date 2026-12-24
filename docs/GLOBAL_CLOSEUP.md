# Global close-ups

A [close-up](CLOSEUPS.md) rebuilds one region of a sheet. A Global close-up
rebuilds a whole generated sheet as one offline atlas. A sheet's reading-strip
plan leaves many pieces too small to read on their own ("kibble"). The
Global engine refits those pieces in their registered context and tests
their open edges against CT and probability profiles. Where the scan supports
a contact, it attaches them to a receiving surface. It also joins qualifying
sheets. Every original triangle is kept, and no piece grows past six rounds.

This release carries the Global 5 engine of record,
`global_closeup_20261214_preserved_565f185d`, and the Python drivers deployed
with it for the PHerc0175A 42³ reference run. Global 5 keeps the Global 4
surface, attaches intact groups after convergence, preserves both sides of
every join and replays the complete join graph within six rounds.

## What a campaign does

`scripts/first_letters/global_closeup_mode.py` builds an offline atlas from a
frozen generated sheet. The original sheet, labels, assembly, strip plan and
close-up requests stay in place. The stages are:

- **Section fit.** The sections of the generated sheet are fitted into one
  offline atlas. `--balance` first repairs local stretch defects. Every
  measured face keeps its original world position and index.
- **Recovery.** Open rims are sampled for CT and probability profiles. A small
  piece joins a receiver only on scan-supported contacts that pass the
  residual, stretch and collision tests. With `--converge`, the whole-sheet
  fit and search repeat on the new contours after each verified gain, up to
  `--recovery-passes`. Each pass inherits the physical ownership, installed
  seams and round of every piece. A group of small pieces can qualify on its
  own. The search stops on no gain, on complete recovery or at the pass limit.
- **Joins between qualifying sheets.** These are tried on the updated mesh,
  repeated on the verified union and audited.
- **Preserved joins (Global 5).** A final pass rebuilds the schedule of the
  existing joins from the depth recorded in each original section's
  placement. An edge-connected component moves together with every island
  that shares one of its vertices. No existing seam, scanner-space vertex
  position or original face changes. A join needs a receiver of at least
  250,000 pixels on both grids and a second component of at least 128
  measured pixels. It also needs four independent confirmations, a span of at
  least 12 voxels, an RMS error of at most 1.1 voxels and two usable links
  six voxels apart on both rims. The complete new graph must replay in at
  most six rounds.
- **Audits.** The independent readback finds every input triangle once, at
  its exact world position and with its vertex provenance. The geometry
  audit counts incident, within-frame and cross-frame intersections and
  triangles outside the stretch band. The chart gate keeps at least 90% of
  each chart's original 3-D area within ±10% stretch. The review then plans
  the reader lines. A group shown on its own needs at least 1,024 pixels
  and three faces.

Kibble counts an original undersized strip pixel at most once. Its
destination must be edge-connected, reach 250,000 pixels before and after
packing without new seam area, and have at least two cross-source triangles.
Repacking earns no credit. These are geometry measurements. Ink and
legibility still need rendering.

## Build the engine

```powershell
python engines/build.py global_closeup --register
build\engines\global_closeup_20261214_preserved_565f185d\global_closeup.exe --selftest-joints
```

The recipe in `engines/global_closeup/` is the record's own CMake project: the
executable, the pixel-contact library and, on x64 Windows, the native layer
renderer, over TAUCS, CLAPACK, BLAS and f2c. The record was built on
14 December from the development tree's uncommitted working state. Its sources were recovered
from the build's compiler logs: 123 input files over 14 translation units,
and the dependency files whose recorded versions differ from this
repository's (the recipe's `deps/` overlay).

With the record's compiler (Visual Studio 2022, cl 19.44.35222), every
section of every object matches the record build's own objects: the 14
objects of the engine and its two libraries, and all 1,675 objects of the four
solver libraries. Only the source paths compiled into them differ. The two
libraries differ from the record's only in their link timestamps. The
executable has the record's size; the longer source paths move its
read-only data, so it is not byte-identical.

`engines/build.py` installs `global_closeup.exe`, `global_closeup_layers.dll`
and `global_closeup_pixels.dll` in `build/engines/<engine>/`. It also writes
the record's profile, `global_closeup.json`, with this build's digests. The
record's own digests stay under `record`. `--register` adds the build to
`configs/engines.local.json`, which the drivers resolve. The record resolver
checks both Windows libraries, so record campaigns run on x64 Windows. The
CMake project keeps the development tree's Linux targets for the engine and
its pixel library. They were not built for this release.

## Run a campaign

The drivers need Python 3.11 or newer with NumPy, SciPy and tifffile. The
rendered-mask checks also use `opencv-python-headless`. Build and register the
assembly record first (`python engines/build.py asm_ribbon --register`). A
campaign pins the afgw8b assembler with its 90% stretch-band policy, which made
the sheet.

```powershell
python scripts/first_letters/global_closeup_mode.py --job-dir JOB --out OUT --threads 16
```

`JOB` is a completed generated job. Its `plan.json` names the frozen job
config, the scan, the scroll axis and the review directory, whose
`closeup_context` is the layout. `ink_all/annotator_prep.json` must hold a
finished strip plan, and `ink_all/annotator_inputs` the CT layers and their
mask. Without `--experimental`, the driver uses
the Global record and its two libraries. It applies the recorded campaign:
`--recover --converge --recovery-passes 6 --groups-first --recover-scan
--contour-poses --small-pieces --portion-support --pair-edges --refit-whole
--receiver-fits --reroute --fit-joints --preserve-joins --radius 32
--neighbours 6 --step 4 --halo 8 --min-links 2`. A `--job-dir` or `--sheet`
run also balances first. These options imply the others. `--recover` adds
chain search, conservative trimming, packing, face-preserving
repartitioning, exact footprints, normal orientation and staggered contacts.
`--converge` adds `--join-large`, and `--fit-joints` adds `--trim-seams`. Use a
new output directory for every run. `--experimental --exe CANDIDATE` runs a
trial binary under an isolated profile.

Inspect `OUT/recovery.json` for the selected campaign, original-pixel
retention, the recovery passes, the joins between qualifying sheets and the
verified review plan in `OUT/review`. `OUT/result.json` stays bound to the
first audited result. The preserved-join pass writes its own folder:

| File in `OUT/preserved_joins` | What it checks |
| --- | --- |
| `joins.json` | Rigid movement, one use per page, the old seam prefix and the new link endpoints |
| `preservation.json` | Original material on each side of every union, eligibility, and credit by original strip |
| `final_replay.json` | Each incoming side measured separately, and the new seam history replayed from source |
| `source_readback.json` | Original triangles once, exact scanner coordinates and vertex provenance |
| `partition/assembly/validation/audit.json` | Incident, within-frame and cross-frame intersections, and triangles outside the stretch band |

Two machine settings are optional:

- `configs/shared_closeup_mesh_storage.json` is a workstation's storage
  policy. It lists the SSD volumes and the reserve kept on each, and the
  drivers then require every input on those volumes. Without it, inputs are
  read in place, and a new search needs 64 GiB free at the destination.
- `configs/annotator_ssd.json` names a separate annotator installation for
  `--sheet` runs and the line reader. Without it, this repository is the
  installation. The reader replay applies the connected-chart line rule that
  the record was qualified with, using this repository's reader helpers.

Publishing an atlas into an annotator installation is not part of this
repository. That step is `global_closeup_intake.py`, with the publication
step of `global_closeup_native_prep.py`, and it needs that installation's
`annotator_storage` and `annotator_take_in` modules.

## Tests

```powershell
$exe = "build/engines/global_closeup_20261214_preserved_565f185d/global_closeup.exe"
python scripts/first_letters/global_closeup_test.py $exe
python scripts/first_letters/global_closeup_preserved_test.py $exe
python scripts/first_letters/global_closeup_chart_joints_test.py $exe
python scripts/first_letters/global_closeup_layers_test.py build/engines/global_closeup_20261214_preserved_565f185d/global_closeup_layers.dll
python scripts/first_letters/global_closeup_record_test.py
```

`global_closeup_test.py` runs the synthetic sheets with one and four workers
and compares them. Its fixtures include offset rims with a positive and a
negative scan, a three-fragment tree, deterministic rollback, and unchanged
original triangle coordinates across a partition.
`global_closeup_preserved_test.py` blocks round-six contacts and replays a
valid earlier schedule. It changes saved clocks and event ranges, simulates a
compensated area loss, and compares one worker with four. The record test
checks the registry entry, both libraries and the recorded defaults. The
`components`, `corner_guard`, `deform`, `native_prep`, `rejoin`, `review`,
`selective` and `unsampled` suites run without arguments. Set
`GLOBAL_CLOSEUP_PIXELS` to the built `global_closeup_pixels.dll` to include
the pixel-contact test of the `components` suite. All 13 suites pass with
this repository's build.

## Results

The record was qualified on two scans. Each comparison started from the
selected Global 4 atlas and replayed it with the Global 5 pass.

| | PHerc0358 32³ | PHerc0175A 42³ |
| --- | ---: | ---: |
| Original faces preserved | 235,135,767 | 1,009,437,108 |
| Prior physical links kept | 56,996 | 315,410 |
| Additional physical links | 187 | 1,056 |
| New whole-group joins | 50 | 174 |
| Groups promoted into main charts | 48 | 174 |
| Previously hidden groups now visible | 35 | 154 |
| Hidden pixels now visible | 11,578 | 50,171 |
| Charts with more area / less area | 304 / 0 | 177 / 0 |
| Maximum replay depth | 6 | 6 |
| Audit conflicts / faces outside the band | 0 / 0 | 0 / 0 |

The PHerc0175A audit checked 1,010,070,040 faces, bridges included. Each new
link adds two bridge faces. The searches are rigid. PHerc0175A section
1171436 kept all 10,752,315 of its measured pixels, but two large
attachments stay separate: their measured contacts could not align both
complete groups safely, and a further neighbour was already at round six.
Local deformation and selective cuts are not part of the record.

The PHerc0175A 42³ reference run is a full campaign with the deployed drivers.
Its atlas has 1,200,001,298 faces and 634,590,265 vertices over 92,569 joins,
with no overlaps and no faces outside the stretch band. The preserved-join
pass joined 174 groups with 1,051 links. The reader kept 153 main lines
and 176 fragment lines from 4,838 main charts and 78,327 fragments. These
counts describe this one input. A new scan gives different counts.

## Provenance

The drivers are the deployment of the PHerc0175A reference run, as locked by
its release manifest. That is 50 Global drivers and `closeup_mesh_storage.py`.
Eight more drivers from the record's qualification package are here because
the main suites use them: `contacts`, `group_fits`, `group_survey`,
`isolation`, `joint_fits`, `patches`, `targets` and `timing`. This repository
makes five changes to them:

- They resolve engines through this machine's registered builds, because a
  rebuild is not byte-identical to its record.
- A second build of the assembly record, the Linux worker's, is pinned only
  where the registry lists one, as `twins.worker`.
- The storage policy and the separate annotator installation are optional.
- The reader replay carries the connected-chart line rule.
- The record resolver accepts this machine's build by its folder name.

[Engine recipe](../engines/global_closeup) · [Role registry](../configs/engines.json) · [Source revisions](../engines/sources.json)
