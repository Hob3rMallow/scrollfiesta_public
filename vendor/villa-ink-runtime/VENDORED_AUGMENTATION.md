# Vendored: villa's ink training augmentation (2026-10-12)

- **Source:** https://github.com/ScrollPrize/villa at commit `4eecd08fd91d1afa2beedc0d2edc3b09d2d79bda` (main, 2026-10-12), MIT (see LICENSE).
- **Why:** the worker ink model's B0 reproduction (record `D:\vesuvius\experiments\2026-10-12_worker_ink_model`) replays the koine lineage that produced reader-v2 / G12k. Their training configs name `augmentation_preset: "default"`, which is defined here. The trainer `scripts/ink/inkcx_koine.py` uses this exact code rather than a re-implementation.
- **Files:**
  - `vesuvius/models/augmentation/**`: the whole package, 53 files, as upstream.
  - `vesuvius/ink_detection/data/augmentations.py`: the presets (`build_augmentations`, `create_default_training_transforms`).
  - Empty `__init__.py` files for `vesuvius/ink_detection` and `vesuvius/ink_detection/data`.
- **Patches**, both import-only, so the transforms' arithmetic is untouched:
  1. `transforms/noise/gaussian_blur.py`:
     - drops the unused `from skimage.data import camera`;
     - makes `fft_conv_pytorch` optional. It is used only when `force_use_fft=True`; the default preset sets `benchmark=False`, so the direct conv path runs as upstream.
  2. `transforms/spatial/spatial.py`:
     - drops the unused `import pandas`;
     - moves `import SimpleITK` into its `__main__` demo.
- **Dependencies at use:** torch, numpy, scipy only. skimage, SimpleITK, pandas and fft_conv_pytorch are not needed. The worker venv has none of those four.
