# Reader-v2 ink annotator: PHerc0211 rows and the PHerc0343 "dragon" tip

A browser-based tool for painting ink labels on two candidate regions of Herculaneum papyrus, and for fine-tuning
the reader-v2 ink detector on those labels, one model per scroll, with an honest held-out score.

- **Region PHerc0211_rows** (scroll PHerc0211): rows of letter-like strokes on five sheet pieces.
- **Region PHerc0343c_dragon** (scroll PHerc0343): the tip of the "dragon", a row of round, letter-sized forms
  along the fibres.

Both regions were found by screening the First Letters sheets with reader-v2. **This is screening only: no letters
are claimed.**

> **Confidential.** These regions are candidates for a First Letters prize submission. The prize rules require the
> work to stay confidential until the prize is announced. Do not post, publish or share images, maps, labels or data
> from this package.

The package holds no labels and no fine-tuned models. You start from the published reader-v2 model: its map is the
overlay, and every retrain begins from it.

---

## 1. Quick start (a person at the keyboard)

1. **Unzip** `readerv2_annotator_20260929.zip` to a short local path, for example `C:\readerv2_annotator\`. Avoid
   OneDrive-synced folders.
   - Why short: PyTorch's files sit up to 173 characters deep, and Windows limits a path to 260 characters.
   - If this folder's path is longer than about 50 characters, setup puts its Python environment in
     `%LOCALAPPDATA%\rv2a\venv` instead of `python\.venv`, and says so. That works, but the environment then lives
     outside this folder.
2. **Double-click `setup.bat`** (once). It needs **Python 3.11 to 3.14, 64-bit**; 3.12 is recommended.
   - If Python is missing, setup says so. Install it with `winget install -e --id Python.Python.3.12`,
     `py install 3.12` (the Python install manager) or from python.org, then run `setup.bat` again.
   - Setup downloads 0.5 to 3 GB of packages and ends with `verify: ALL ... CHECKS PASSED`.
3. **Double-click `start_annotator.bat`.** A console window runs the local server, and the browser opens
   <http://127.0.0.1:8765/>. Keep the window open while you work; close it to stop.
4. **Annotate** (section 5). Labels save themselves every 3 seconds.
5. **Retrain** with the "Retrain on my labels" button (section 6) and read the scores in the panel.
6. **Send your work back**: zip the folder `workspace\labels` (small), plus `workspace\finetune` if the runs are
   wanted (large: 130 MB per trained model).

---

## 2. Requirements

| | |
|---|---|
| OS | Windows 10 or 11, 64-bit |
| Python | 3.11 to 3.14, 64-bit (3.12 recommended). Setup makes its own environment, in `python\.venv` (or `%LOCALAPPDATA%\rv2a\venv` when this folder's path is long), and records its interpreter in `python\venv.txt`. |
| Disk | 1.1 GB unpacked (a 0.63 GB zip), plus about 5 GB for the GPU build of PyTorch (1 GB for the CPU build), plus about 0.5 GB per retrain run |
| Memory | 8 GB works; 16 GB or more is comfortable |
| Browser | Edge, Chrome or Firefox (all local; the viewer library ships in the package) |
| Internet | only for `setup.bat` (pip and PyTorch downloads) |
| GPU (optional) | NVIDIA with 4 GB or more for retraining. Measured: 2.2 GB peak while training. Driver 580 or newer gives the CUDA 13.0 build; driver 528 or newer gives the CUDA 12.6 build (not for RTX 50 / Blackwell). Without a usable GPU, retraining runs on the CPU and takes hours. |

The viewer and the painting never need a GPU or PyTorch. Only the Retrain button does.

---

## 3. Decanting, step by step (for an agent setting this up)

Run these in **PowerShell** from the folder that holds the zip. Each step says what success looks like.

```powershell
# 1. Unpack (creates .\readerv2_annotator\)
Expand-Archive .\readerv2_annotator_20260929.zip -DestinationPath . -Force
cd .\readerv2_annotator

# 2. Check the unpacked files against the manifest. Needs any Python 3; stdlib only.
py -3 tools\verify_package.py --manifest
#    -> "PASS <n> files match MANIFEST.sha256" and "verify: ALL 1 CHECKS PASSED"

# 3. Python 3.11-3.14, 64-bit. Lists the installed versions; install 3.12 if none fits:
py -0p
#    winget install -e --id Python.Python.3.12      (or: py install 3.12)

# 4. Set up (non-interactive). Optionally force the PyTorch build first:
#    $env:ANNOTATOR_TORCH = 'cpu'   # or 'cu126' / 'cu130'; default: chosen from nvidia-smi
$env:ANNOTATOR_NO_PAUSE = '1'
.\setup.bat
#    -> exit code 0; last lines: "verify: ALL 7 CHECKS PASSED" and "Setup complete."
#       With no CUDA GPU there is a "NOTE retraining runs on the CPU" line instead of the GPU check (6 checks).
#       The first lines say where the Python environment went: python\.venv, or %LOCALAPPDATA%\rv2a\venv when this
#       folder's path is too long. Either way its interpreter is recorded in python\venv.txt:
$py = (Get-Content python\venv.txt -TotalCount 1).Trim()

# 5. End-to-end retraining smoke test: a few training steps per scroll on synthetic labels, in a temp folder; the
#    workspace is not touched. 1-3 minutes on a GPU, several on a CPU.
& $py tools\smoke_retrain.py
#    -> "PASS PHerc0211: ..." and "PASS PHerc0343: ...", the expected retrain time here, "smoke_retrain: OK"

# 6. Start the server. For a person: .\start_annotator.bat (opens the browser). Headless, for an agent:
$env:PYTHONPATH = "$PWD\python\src"
Start-Process -FilePath $py -WorkingDirectory $PWD -WindowStyle Hidden -ArgumentList 'scripts\first_letters\fl10_ink_explorer.py','--workspace','workspace','--port','8765'
Start-Sleep 5
Invoke-RestMethod http://127.0.0.1:8765/api/meta | Select-Object api, title, @{n='regions';e={$_.regions.name}}
#    -> api 5, title "Reader-v2 candidate blocks", regions PHerc0211_rows, PHerc0343c_dragon
```

Then open <http://127.0.0.1:8765/> in a browser. It shows the PHerc0211_rows sheet image. Moving the mouse over
papyrus draws two cross-sections under the image.

**Do not** run `scripts\ink\readerv2_annotate.py build`. It rebuilds the regions from the full sheets, which are
not in this package. It stops with a missing-file error and changes nothing.

**Getting results back** from the machine: `workspace\labels\` (the painted masks and every stroke), and optionally
`workspace\finetune\rNN\` (the runs) and `workspace\regions\*\ft_maps\*_ftall-rNN_*.tif` (their maps).

---

## 4. What is in the package

```
readerv2_annotator\
  README.md                  this file
  setup.bat                  one-time setup: Python environment + packages + verify
  start_annotator.bat        starts the server and opens the browser
  requirements.txt           pinned packages (PyTorch is installed separately, to match the GPU)
  MANIFEST.sha256            sha256 of every shipped file
  PACK_INFO.json             provenance: source commit, what was excluded, and the checks made when packing
  python\venv.txt            (written by setup) the environment's python.exe
  tools\bootstrap.py         makes the environment (in this folder, or %LOCALAPPDATA%\rv2a\venv if the path is long)
  tools\setup_env.py         installer (chooses the PyTorch build from nvidia-smi)
  tools\verify_package.py    checks: files, packages, selftests, region data, device
  tools\smoke_retrain.py     short end-to-end retraining test that does not touch the workspace
  configs\ink\readerv2_annotate.json   the workspace's configuration (regions, scrolls, model, recipe)
  model\reader-v2-step040000.pth       the reader-v2 checkpoint (138 MB, MIT; model\README_hf.md)
  scripts\first_letters\fl10_ink_explorer.py / .html   the annotator: local web server + page
  scripts\first_letters\fl10_ink_hunt.py, fl10_ink_finetune.py   shared helpers (paths, rasteriser, loss, scores, model loader)
  scripts\ink\readerv2_annotate.py     retraining: labels -> per-scroll fine-tunes -> held-out scores -> maps
  python\src\scrollunwrap\ink9um.py    loads the vendored model runtime
  vendor\villa-ink-runtime\            the model code (ScrollPrize/villa, MIT), unmodified subset
  vendor\openseadragon-4.1.1\          the zoomable-image viewer (BSD-3-Clause)
  workspace\
    workspace.json           the two regions, their scrolls, the retrain command
    labels\                  YOUR LABELS (empty at the start)
    finetune\                retrain runs rNN (empty at the start)
    regions\PHerc0211_rows\, regions\PHerc0343c_dragon\    one region pack each (section 8)
```

---

## 5. Using the annotator

**Layout.** On the left, the controls and a "How to use" summary. In the middle, the region image. Below it, the
cross-sections. At the bottom, a status line: the sheet coordinates (u, v) and piece under the cursor, and the view
on screen.

**The image and depth.** The page opens on the big-sheet view, the same pixels as the published strip page (the
maximum over ±4 voxels about the surface). The surface volume behind it has 21 layers, from depth −10 to +10 voxels
along the sheet normal. Depth 0 is the mesh surface; **+ is inward** (toward the scroll centre, the recto side);
**− is outward**.

| Key / control | Does |
|---|---|
| mouse wheel, drag | zoom and pan the image; arrow keys pan, `+` / `-` zoom, `0` resets the view |
| `W` / `S` (or `]` / `[`) | one voxel deeper / shallower; the first step switches to the depth sweep |
| `A` / `D` | narrow / widen the ± band the view takes its maximum over (0 = one layer, sharpest) |
| `F` | next image filter: CT, local contrast, high-pass, fibres suppressed, crackle energy, back to the sheet view |
| Contrast, Gain, Offset | display only |
| "Back to the TIFF view" | the opening view again |

**Ink maps** (Ink overlay).

| Map | What it is |
|---|---|
| reader-v2 (follows depth) | the reader-v2 base model through this tool's own inference, the model every retrain starts from |
| best quality (mean of 3 windows) | the published reader-v2 screen: the mean of three 17-layer windows |
| plain command (centred window) | reader-v2 as its author runs it |
| window −2 layers / window +2 layers | single windows, for depth sensitivity |
| reader-v2, layer order reversed | a control: real ink should mostly disappear when the layer order is reversed |
| ink_9um seed 42 (released) | an independent model, for comparison |
| Hecate 9.6 µm (team model, context-apron render) | the Vesuvius Challenge team's Hecate model, an independent check at its own 9.6 µm sampling, mapped back onto this grid |
| Hecate 9.6 µm, layer order reversed (control) | Hecate's reversal control: a real recto ink signal should drop |
| fine-tuned, latest run (follows depth) | appears after your first retrain: that run's model of this region's scroll |

The reader-v2 and Hecate maps read the same context-apron render as the image (section 8). The two older comparison
maps, reader-v2 reversed and ink_9um, were made on the first render of the same surface.

`O` shows / hides the overlay, `B` blinks it, `M` shows the model only (hides the CT). "Colour" and "Opacity" are
display only.

**What you see is the data, pixel for pixel.** One image pixel is one voxel of the scan along the papyrus (measured:
1.000 voxel between neighbouring pixels, median). Image tiles are lossless PNG, and when you zoom in, each voxel is
drawn as a sharp block with no smoothing. The only blur is the scan's own resolution (level 0, the finest there is,
about 9 µm per voxel for these scrolls) and the trilinear sampling that reader-v2's input also uses.

**Painting labels.** Press `P` for paint mode, then `1` ink (red), `2` not ink (cyan), `3` unsure (yellow), `E`
erase; the Brush slider sets the size. `P` again returns to navigating. Every stroke is saved within 3 seconds to
`workspace\labels\<region>_{ink,notink,unsure}.png` and logged in `<region>_edits.jsonl`, and **records the depth
it was painted at**: strokes in the sheet view count as depth 0, strokes in the depth sweep as the depth on screen.

**Clear annotations** removes every label of the region on screen, after a confirmation. The files are not deleted:
they move to `workspace\labels\cleared\<region>_<time>\`. To restore them, stop the server and move them back.
Retrain runs already made keep their own copies.

**Cross-sections** (below the image). Two slices through the point under the cursor: across its row and down its
column. They are drawn **in true shape**: one zoom for both axes, with depth running top (outward, −10) to bottom
(inward, +10).
- The dashed yellow line is the surface (depth 0).
- The cyan lines and the cyan bar in the margin mark the depths the image is showing.
- Red ticks mark the point.
- Under each section, a thin strip shows your labels along the line, and a coloured strip shows the chosen ink map.
- On the right, the CT value is plotted against depth at the point.
- Hovering a section reads out the depth, offset and CT value.

**Click the image** (or press `X`) to **pin** the point: a yellow cross marks it, and the sections stay while you
move away. `X` or "Pin the point" returns to following the cursor. The wheel over the sections zooms them, the `−` /
`+` / `fit` buttons do the same, and the bar above them drags to resize the panel.

**What to paint, so that retraining can help.**
- A model only learns where your labels **disagree** with it. Painting ink where reader-v2 already fires, and
  nothing else, cannot beat reader-v2.
- The most useful labels are **not ink** on false positives (bright reader-v2 blobs that are not writing, such as
  cracks, fibres or edges), **ink** on strokes reader-v2 misses, and labels on **both** regions.
- Each scroll trains its own model, so the dragon (PHerc0343) needs its own labels.
- Background comes automatically: every pixel 20 to 48 px from painted ink counts as "not ink" for training. Use
  `3` unsure for anything you would rather leave out.
- Held-out scores need at least **two sites per scroll**: groups of strokes more than about 300 px apart.
- Paint at the depth where the ink shows best; the depth is recorded with each stroke. The sheet view counts as
  depth 0.

---

## 6. Retraining ("Retrain on my labels")

The button snapshots the labels as saved at that moment and starts a new run `workspace\finetune\rNN`. It is greyed
out while a run is going. A run that died without finishing blocks the button for 15 minutes.

**Remove all runs** (under it) clears the panel and the fine-tuned maps out of the overlay list, after a
confirmation. Every run folder, launch log and fine-tuned map moves to `workspace\finetune\removed\<time>\`; delete
that folder to free the disk space. Your labels stay, and new runs keep counting on from the removed ones (after r05
comes r06).

The panel's table gets **one row per run and scroll**:

| Column | Meaning |
|---|---|
| run | `rNN` and the scroll it trained |
| strokes, sites | that scroll's labels |
| base | held-out ROC AUC of **reader-v2 as it is** on your labels |
| tuned | held-out ROC AUC of the fine-tuned model: each site scored by a model trained **without** that site |
| bright | the same score for plain CT brightness in the view you painted in. A model has learned more than "bright = ink" only if it beats this. |
| sites | a figure of each held-out site: CT, base and fine-tuned maps, with the labels outlined |

**What a run does** (fixed before any score is seen). For **each scroll with ink labels**:
1. Link strokes within 300 px into sites.
2. Train one model per site on the scroll's other sites (leave-one-site-out), dropping labels within 128 px of the
   held-out site.
3. Score each held-out site against the untouched reader-v2 and the brightness control. The pooled scores are the
   headline.
4. Train one more model on **all** the scroll's labels. It makes the "fine-tuned, latest run" maps of that
   scroll's regions, for your eyes only; it is never scored.

**Model and recipe.**
- Every model starts from `model\reader-v2-step040000.pth`: 400 steps, batch 16, SGD with lr 1e-3 (a tenth of
  reader-v2's own step), momentum 0.9, cosine schedule, seed 42.
- Inputs are 17 of the 21 layers with ±2 layers of jitter, 128 px patches, rotations and flips.
- The loss is BCE (label smoothing 0.5) plus Dice on labelled pixels. The "anchored" recipe adds the same weight of
  BCE toward reader-v2's own map on unlabelled surface pixels, so a few labels change the model where they are
  without recalibrating it everywhere else.
- Maps average the three best-quality windows with 4-way flip test-time augmentation.

**How long.**

| Hardware | Per fold | Maps of both regions |
|---|---|---|
| RTX PRO 6000 (measured) | about 1 minute | about 2 minutes |
| CPU of a fast 64-core workstation (measured; a laptop is slower) | 17 to 26 minutes | 20 to 60 minutes |

A run with 5 sites on one scroll trains 6 models. A test run with 3 sites on PHerc0211 and 2 on PHerc0343 (7 models)
took 8 minutes on the RTX PRO 6000. `tools\smoke_retrain.py` prints the estimate for the machine it runs on.

**Command-line equivalent** (the button runs exactly this; its output goes to `workspace\finetune\launch_*.log`):

```powershell
$env:PYTHONPATH = "$PWD\python\src"
& (Get-Content python\venv.txt -TotalCount 1).Trim() scripts\ink\readerv2_annotate.py run --workspace "$PWD\workspace"
```

`readerv2_annotate.py eval --run rNN` and `maps --run rNN` redo one stage of an existing run.

**Reading the scores.** "tuned" above "base" on held-out sites means the labels taught the model something that
generalises to new places on that scroll. If "tuned" also beats "bright", it is more than brightness. A tuned model
that loses to base usually means the labels mostly agree with reader-v2, or are too few. The maps of the
all-labels model are for looking, never evidence.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| setup: "No Python 3.11 to 3.14 was found" | `winget install -e --id Python.Python.3.12` (or `py install 3.12`), open a new window, run `setup.bat` again |
| setup fails on downloads | a proxy or firewall: set `HTTPS_PROXY`; the pip commands setup runs are printed (lines starting with `>`), so they can be run by hand with the interpreter in `python\venv.txt` |
| "This folder's path is too long for PyTorch's files", or `WinError 206 ... too long` | move the folder to a short path such as `C:\readerv2_annotator`, or enable Windows long paths (administrator: `New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`); then delete the environment (next row) and run `setup.bat` again |
| setup used the wrong Python, or a broken environment ("half-installed") | delete the environment folder (the one named on setup's first line: `python\.venv` or `%LOCALAPPDATA%\rv2a\venv`) and `python\venv.txt`, then run `setup.bat` again |
| removing the package | delete this folder, and `%LOCALAPPDATA%\rv2a` if setup put the environment there |
| verify: "retraining runs on the CPU" on a machine with an NVIDIA GPU | check `nvidia-smi`; update the driver (580+ for the CUDA 13.0 build); then `set ANNOTATOR_TORCH=cu130` (or `cu126`) and run `setup.bat` again |
| the page is blank, or shows old controls | hard-reload with Ctrl+F5; look for errors in the server's console window |
| "This page is newer than the running explorer server" | close the server window and start `start_annotator.bat` again |
| port 8765 is in use | `set ANNOTATOR_PORT=8766` in a console, then run `start_annotator.bat` from that console |
| "Retrain on my labels" is greyed out | a run is going: its progress shows under the button and in `workspace\finetune\launch_*.log`; after a crash the button frees itself within 15 minutes |
| a run says "failed" | the error is in its `status.json` and the latest `launch_*.log`. "no ink labels to train on" means paint some ink first |
| CUDA out of memory | close other GPU programs; the fine-tune needs about 2.5 GB |
| the machine runs short of memory | `set FL10_CACHE_GB=2` before `start_annotator.bat` (the view cache is a quarter of RAM, at most 24 GB, by default) |
| the status line shows no world x, y, z | expected: this package has no 3-D surface files, so it shows the sheet (u, v) and piece instead; the "VC3D" button is off |

---

## 8. Technical reference

**Region pack** (`workspace\regions\<region>\`):

| File | Content |
|---|---|
| `stack.npy` | `uint8 [21, H, W]`: the surface volume on the strip page's pixel grid, from the **context-apron render** (below). Layer 10 is the mesh surface; layer index increases **inward**; 1 layer = 1 voxel of the native scan, sampled trilinearly from its level 0. Memory-mapped by the viewer. |
| `valid.png` | the surface mask (255 = papyrus surface). The viewer shows everything outside it black. |
| `sheet_ct.tif` | the big-sheet image of the same pixels: the max over ±4 voxels, window 0..255 |
| `base_prob.npy` | `float16 [H, W]`: reader-v2 through this tool's inference (the "base" of every score) |
| `maps\*.tif`, `maps\catalog.json` | published maps as `uint8` (value = 255 × probability); `catalog.json` gives their names |
| `ft_maps\*_k+00_base_readerv2bq.tif` | the base map for the follow-depth overlay; retrains add `*_ftall-rNN_*.tif` here |
| `region.json` | the region: its scroll, size, `fragments` (each sheet piece's rectangle on the crop, `crop`, and on its source sheet, `source`, as `[x0, y0, x1, y1]`), the volume path, and build checks |
| `source_layers.zarr\0` | the 21-layer surface volume of the **whole source sheet** (Zarr v2, `[21, H, W]`, chunks 21 × 128 × 128), holding only the chunks within 128 px of the region's fragments. Retraining and maps read the model's context from here in the sheet's own coordinates; absent chunks read as 0. |
| `layers_report.json` | how that volume was rendered (mesh, scan, orientation checks) |

The crop and the sheet are linked by the fragments: crop pixel (x, y) inside a fragment shows source pixel
`(source[0] + x − crop[0], source[1] + y − crop[1])`. `verify_package.py` checks that `stack.npy` is exactly this
crop of `source_layers.zarr`.

**The context-apron render.** The volume carries context-only geometry in holes and up to 64 px past each sheet
piece's border: a local continuation of the surface (`sheet_layers --apron`). A model's 128 px window near an edge
therefore sees papyrus-like context instead of zeros. Those pixels are outside `valid.png`: they are never labels,
never scored, and shown black. On held-out PHerc0139 papyrus with the team's ink ground truth, the apron lifted the
stock reader-v2's AUC on our renders from 0.844 to 0.876, level with the team's own renders (0.880).

**Labels** (`workspace\labels\`): `<region>_ink.png`, `_notink.png`, `_unsure.png` (uint8 masks on the crop grid, 255 =
painted) and `<region>_edits.jsonl`: one JSON line per stroke, with time, class, erase flag, radius, points in crop
pixels, and the view (depth `k`, filter `f`, band, overlay). Retraining replays the stroke log with the viewer's own
rasteriser and checks the replay against the masks.

**A run** (`workspace\finetune\rNN\`):
- `recipe.json`, `status.json`, `labels_snapshot\`, `labels.json` (sites and their scrolls), and `labels_<region>.npz`.
- Per scroll, in `<scroll>\`: `fold_<site>\` and `fold_all\` (each with `model.pth`, `receipt.json` and
  `train_log.jsonl`), `eval.json` (the held-out scores and the protocol text), `controls.json` (brightness),
  `eval_site<k>.npz` and `heldout_sites.png`.

**The model**:
- `reader-v2-step040000.pth` (sha256 `654ec5acec2b6c4788d9cb326e2f0b8c2c730584949a934ef775db7f6ab5d3a6`, Hugging
  Face `domenicor046/reader-v2`, MIT), a drop-in for ScrollPrize's `ink_9um`.
- Contract: 17 centred layers of a 21-layer, 1-voxel-step surface volume, layer order inward, per-patch robust
  normalisation (`tifxyz_robust`), 128 px patches.
- It is loaded by the vendored villa runtime (`koine_machines`, ScrollPrize/villa revision 517652227b, MIT).

**Source.** The regions were cut from the reader-v2 best-quality strip pages of the First Letters 10³ sheets
PHerc0211_10x10x10 and PHerc0343_c_10x10x10 (page boxes in `configs\ink\readerv2_annotate.json`). They were packed
by `scripts/ink/pack_readerv2_annotator.py` in the vesuvius-c repository; `PACK_INFO.json` records the commit and
the checks, including that each trimmed volume reproduces the full volume's predictions bit for bit. Before
packing, the base maps correlated with the published apron best-quality maps at r = 0.936 (PHerc0211_rows) and
r = 0.945 (PHerc0343c_dragon); each region's `region.json` keeps these checks.

**Licences.**
- reader-v2 checkpoint: MIT (`model\README_hf.md`).
- villa runtime: MIT (`vendor\villa-ink-runtime\LICENSE`).
- OpenSeadragon: BSD-3-Clause (`vendor\openseadragon-4.1.1\LICENSE.txt`).
- The vesuvius-c scripts (`scripts\`, `python\src\`, `tools\`): unpublished code shared for this collaboration.
  Ask the sender before redistributing it.
