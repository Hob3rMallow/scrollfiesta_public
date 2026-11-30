# ScrollFiesta workstation

A model prediction assigns an ink probability to each pixel on a flattened
sheet. To decide whether a mark merits a closer look, we need to find the
same spot in the original scan. The **annotator** displays the model's map
over the CT layers sampled there and records what a reviewer marks. If a
training stroke appears to have taught the model a mistake, **inkaudit**
can trace an error through a training run. The **orchestrator** schedules
these computations locally or on another machine.

## Build the desktop tools

Build from the repository root with the native dependencies in the main
build instructions. The Windows build uses MSVC x64 and Direct3D 11. The
Linux desktop build uses GLFW and OpenGL. Without GLFW the Linux build
provides the headless test paths. [Repository build instructions](../README.md)

```sh
cmake -S . -B build/workstation -DSCROLLFIESTA_BUILD_WORKSTATION=ON -DSCROLLFIESTA_BUILD_TESTS=ON
cmake --build build/workstation --config Release --target annotator inkaudit orchestrator
ctest --test-dir build/workstation -C Release -R "annotator|inkaudit|orchestrator" --output-on-failure
```

The commands below use the executable names. With Visual Studio the three
executables are under `build/workstation/src/workstation/Release`. With a
single-configuration Linux generator they are under `build/workstation/src/workstation`.

## Open a render in the annotator

Install the ink dependencies and generate the PHerc0343 probability map in
the model card. A *workspace* is a directory containing the CT layers,
prediction and reviewer annotations for the region. Create one for the
same window shown in the release talk. [Ink model and inference](../models/main_p30m/README.md)

```sh
python scripts/annotator/prepare_workspace.py models/main_p30m/holdouts/windows/p0343_test_c_line02_f004_ct.npy output/annotator/example --scroll PHerc0343 --map output/ink/example.tif
annotator --config output/annotator/example/reader.json
```

The preparer creates a new directory and prints its reader config. Supply
your own stack and scroll ID to review another render. The map is optional.
The native viewer lets you inspect depth, overlay ink, mark ink or background,
and save edits to the workspace. For a pre-existing workspace, point
`configs/ink/readerv2_annotate.local.json` at its directory or pass its own
reader config with `--config`. `inkaudit` provides the companion map audit.

On a surface-backed sheet, select **Close-ups** and draw a box to rebuild that
part of the sheet. The engine can adopt neighboring charts and resample the
CT on the grown surface. Compare the result in the app before applying it.
[Close-up engine and worked example](CLOSEUPS.md)

Save a candidate as a rectangle, or trace an area and mark letter centers.
The annotator records its scroll, region, pixel coordinates and physical
size in `submission_candidates.json`. The reference jobs supply the voxel
scale for the three prize-resolved scrolls. A surface-backed workspace can
use its saved candidate ID with `--candidate ID` in the leave-out command
below. [Reference scrolls](REFERENCE_SCROLLS.md)

To investigate a fine-tuned map, open the workspace in `inkaudit`, mark the
false positive or false negative, and replay the training run. The results
link a mark to ranked training strokes and a measured removal test.
[Ink audit workflow and PHerc0211 example](inkaudit.md)

Use the annotator's Tools menu to save or open a workspace ZIP. To export one
sheet or line with its surface geometry, run this command on a workspace with a layers report.

```sh
annotator --pack-result SHEET --config CONFIG --output-dir FOLDER
```

The ZIP and its SHA-256 file appear in that folder. The default export
directory is `output/handoffs/exports`.

For an annotated sheet with fragment geometry, list its regions, choose the
omissions, and submit the saved plan to a running orchestrator. Replace the
workspace, scroll, sheet and region below with the values from your own data.

```sh
python scripts/ink/finetune_leaveouts.py list --workspace WS --scroll SCROLL
python scripts/ink/finetune_leaveouts.py plan --workspace WS --scroll SCROLL --sheet SHEET --leave-out REGION --output output/leaveouts
python scripts/ink/finetune_leaveouts.py submit output/leaveouts/leaveouts.json
python scripts/ink/finetune_leaveouts.py status output/leaveouts/leaveouts.json
```

## Schedule local and remote jobs

Start `orchestrator serve` from the checkout. Its default config listens on
loopback port 8790 and stores the queue under `output/orchestrator`. In a second
terminal, `orchestrator status` shows capacity and `orchestrator jobs` shows
the queue. Register local CUDA cards with `python scripts/toolchain/detect_machine.py`.
The generated `configs/machine.local.json` holds their names, indices and roles.

The default SSH registry is empty. To add a worker, create
`configs/machines.local.json` with the entry below. The key names the worker
in jobs, `ssh` names a noninteractive OpenSSH host alias, and `root` is the
worker's matching checkout, either absolute or relative to its SSH home.

```json
{
  "machines": {
    "worker": {
      "ssh": "compute-box",
      "root": "scrollfiesta",
      "bin_dir": "install/bin",
      "python": "python/.venv/bin/python",
      "slot": "worker_jobs",
      "slot_capacity": 1
    }
  }
}
```

Set `bin_dir` to the directory containing tools compiled for that host. A
relative path starts at the worker's checkout. An absolute path such as
`/opt/scrollfiesta/bin` can point to a shared installation. The dispatcher
prepends this directory to the worker's `PATH` for the command and its child
processes. Python-only workers can omit the field.

Install the same checkout revision, Python dependencies and required model
files on the worker. The SSH worker runs Linux with Bash, tar and Python. The
controller needs OpenSSH `ssh` and `scp`.
`ssh_client` and `scp_client` can select specific executables on the controller.
Reload the service after changing its machine registry.

To check a particular worker's installation, run the sheet reader there by
name. The scheduler reserves the worker's slot and the controller relays its
logs, stop requests and exit code.

```sh
orchestrator run --machine worker --mem 1 --threads 1 -- python scripts/orchestrator/remote_job.py -- sheet_reading --selftest
```

The remote wrapper also accepts `{bin}/sheet_reading` to invoke that exact
path, and repeated `--push PATH` and `--pull PATH` before the command for job
inputs and outputs.

To let the scheduler choose a machine, submit the example job. Its `argv`
names the command and its `place.engines` lists the compiled tools it needs.
Put `sheet_reading` on the controller's `PATH` as well if the job can run
locally. [Example job JSON](../configs/examples/reading-job.json)

```sh
orchestrator submit configs/examples/reading-job.json
```

The worker checks the tools in `place.engines` before running the job. If a
required tool is missing, the scheduler can place the job elsewhere. For
roles that use different builds of the same executable, point `bin_dir` at
`build/engines` after building the roles on the worker. The dispatcher uses
the record's subdirectory to select the matching build.

The example registry includes a CPU worker and a GPU worker. The GPU example
shows how to set card capacity, share slots and configure NUMA placement.
Choose names, SSH aliases and resource limits for your own hosts.
[Example machine registrations](../configs/examples/machines.json)

For annotation-series jobs, put the worker's name in the campaign JSON
`machine` field. Re-ink batches accept `--machine worker`. A controller
with one registered SSH worker can infer the name. Controllers with several
workers can set `SCROLLFIESTA_WORKER` for batch commands. Staged jobs
transfer their inputs and check their frozen source and checkpoint hashes
against the worker's checkout.

With an empty machine registry, annotation intake schedules base maps on
the controller. It uses a local GPU when available and otherwise uses the CPU.

## Build an engine of record

The registry maps 47 roles to 45 engine records. Several roles use different
revisions of `sheet_assemble`, `sheet_strip` or `sheet_layers`. Select the role
when building so the input files, compile definitions and executable match.
The build helper requires Python 3.11 or newer. On Windows, stage the native
libraries with `./build-deps.ps1`. The `carve` role also needs a C-Blosc2 SDK
with `include` and `lib` under `BLOSC2_ROOT`.

```sh
python engines/build.py
python engines/build.py asm_ribbon --register
python scripts/engine_audit.py resolve asm_ribbon
python engines/build.py closeup_ridgegrow --prepare-only
```

`--prepare-only` materializes the role's source tree under `build/engine-src`.
`--register` records the new executable and its checksum for this machine
in `configs/engines.local.json`. The shared registry preserves the original
records' hashes. The ink entry also records the checksum of the public
checkpoint after its three training paths were made portable.
The November 23 `asm_ribbon` record includes the slab
grow-join changes. Its Windows x64 build uses the LQA27 baseline. On Linux
AArch64 the build helper selects the recorded LQA25 sources and applies the
same optimizations. Both original executable digests are recorded in the
registry and source recipes.

All 16 project sources of the historical
sheet-strip texture build were identified from its debug symbols. The
October 4 reading-ribbon assembler was reconstructed from its source history
and the frozen executable. Its original debug symbols and complete source
receipt are unavailable.
[Role registry](../configs/engines.json) · [Source revisions](../engines/sources.json)

The `vc_render` role includes the upstream Volume Cartographer source archive
at `6e53201ac026f7ed9dd82db6af3f9fa64466b322`. Use `python engines/build.py vc_render --prepare-only`
to extract it, or `python engines/build.py vc_render --register` with the
upstream dependencies installed. The helper accepts `--cmake-arg=-D...` for
custom dependency locations. On Windows it uses `VCPKG_ROOT` when set.
[Upstream notices](../engines/vc_render/NOTICE)
