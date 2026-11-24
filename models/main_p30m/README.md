# main_p30m ink reader

Given a flattened sheet of papyrus, we want to estimate where ink lies on
the face we reconstructed. Flattening preserves the position of each pixel
in the original X-ray computed tomography (CT) scan. At each pixel we
sample the scan at 21 positions along a line perpendicular to the sheet.
Stacking the samples at each depth gives us 21 unsigned 8-bit images. Image
10, counting from zero, lies on the surface. The production model
`main_p30m` takes this stack at **coarse scan spacing of roughly 8.6–9.6 µm**
and returns a 2D map with one estimated probability of ink per pixel.

A neighbouring turn can lie close enough to fall inside the stack. A *turn
mask* uses the intensity profile through each pixel to suppress samples from
that neighbouring sheet. A 3D convolutional network then learns local
patterns across depth. A 2D U-Net, a network that combines fine detail with
features from a wider area, uses those patterns to predict ink across the
page. We average predictions from three overlapping sets of 17 layers. In
the final training run we sampled 30 million patches. One quarter of the
draws presented the layers in reverse order with a background target.
Native fine-scan renders require a model calibrated to their sampling.
[Architecture](training/architecture.json) · [Final training recipe](training/main_p.json)

A *holdout* is material reserved for evaluation. On the included PHerc0343
window used in the release talk, a human reader marked 42,055 pixels as ink.
Keeping the trained weights and these pixels fixed, we measured a mean ink
probability of 0.647 in the recorded depth order and 0.123 after reversal.
Both commands below use that window. The evaluation table further down
covers the full panels.

The checkpoint is 138,390,091 bytes. Its SHA-256 is
`4f576a3b267d88f77373d8fef00910bb2ea8e60f00c7359b3da896c7ba8106d6`.
The original training checkpoint had SHA-256
`ca4a2064eeaff35b1d8c3d9fb138bbb5a0693c755d73e398277c29737790bb31`. The public package uses checkout-relative training paths.
All 508 model state entries and all 264 tensor storages match the original.
The checkpoint and all 157 evaluation arrays are stored in Git LFS.

## Run inference

From the repository root, activate a Python 3.11–3.13 environment and install
the reader dependencies. Install the appropriate PyTorch and torchvision
wheels first if your GPU requires a particular build.

```sh
git lfs pull --include="models/main_p30m/**"
python -m pip install -e ./python -r python/requirements-ink.txt
python scripts/ink/inkcx_accept.py verify
python scripts/ink/predict.py models/main_p30m/holdouts/windows/p0343_test_c_line02_f004_ct.npy output/ink/example.tif --device cpu
python scripts/ink/predict.py models/main_p30m/holdouts/windows/p0343_test_c_line02_f004_ct.npy output/ink/reversed.tif --device cpu --reverse
```

`predict.py` also accepts multipage TIFF and `--device cuda`. The output is a
float32 TIFF in [0, 1]. `--reverse` reverses the layers after the turn mask
has been applied. To repeat the measurement in the talk, select the human
ink label (value 1) and average each map over those same pixels.

```python
import numpy as np
import tifffile

labels = np.load("models/main_p30m/holdouts/windows/p0343_test_c_line02_f004_lab.npy")
ink = labels == 1
for name in ("example", "reversed"):
    probability = tifffile.imread(f"output/ink/{name}.tif")
    print(name, ink.sum(), round(float(probability[ink].mean()), 3))
```

To inspect the prediction over the CT, open this window in the annotator.
[Workstation example](../../docs/WORKSTATION.md#open-a-render-in-the-annotator)

## Evaluate the checkpoint

```sh
python scripts/ink/inkcx_accept.py run main_p30m=models/main_p30m/model.pth --gpu 0 --out output/ink/evaluation
```

Use `--gpu cpu` for CPU evaluation, or `--only E1`, `--only E2`, or `--only E4`
for a single panel. The scorer writes maps and a `run.json` with results by
scroll. The published measurements and the sample identities, registrations
and checksums are included here. [Recorded evaluation](evaluation.json) · [Holdout manifest](holdouts/manifest.json)

| Panel | Held-out material | Recorded result |
| --- | --- | --- |
| E1 | 15 human-labelled tiles registered to coarse CT, from PHerc0841, PHerc0009B and PHerc0500P2 | Pooled average precision 0.7657, ROC AUC 0.8784 |
| E2 | 41 PHerc0343 windows and 5 PHerc0211 windows, with ring and painted-background labels | Ring-label average precision 0.7302 and 0.4684 respectively |
| E4 | Four 113 keV PHerc0139 crops covering ink on w047 and known blank material on w053 | w047 ROC AUC 0.9307, w053 blank flag 0.0517 |

PHerc0343 was the E2 acceptance set. The smaller, selectively labelled
PHerc0211 set was reported separately. The E4 blank flag is the fraction of
valid blank pixels scoring at or above the 20th percentile of w047 ink.

## Training and leave-outs

The production run used 468,750 batches of 64 patches in its final stage.
The recipes record the architecture, seed stages, sampling counts, reversed
negatives, excluded items, label registration and overlap gates. The gate and
label-shift files describe the training corpus. The complete training CT
corpus is an external input. Inference and the three evaluation panels run
entirely from the files in this release. [Training chain](training/main_p_chain.json) · [Final training recipe](training/main_p.json) · [Corpus gate](training/gate.json)

Region and candidate leave-out fine-tuning starts from this checkpoint and a
workspace containing CT geometry and saved annotations. The planner records
the omissions and verifies the checkpoint before it submits the jobs.
[Workstation guide](../../docs/WORKSTATION.md)
