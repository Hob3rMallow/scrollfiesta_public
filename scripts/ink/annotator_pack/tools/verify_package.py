"""Check the unpacked annotator: file checksums, the Python packages, both tools' selftests, the region data, and the
device retraining will use. setup.bat runs it at the end; run it again any time.

    python\\.venv\\Scripts\\python.exe tools\\verify_package.py     # everything (about a minute)
    python tools\\verify_package.py --manifest                        # checksums only: any Python 3, no packages

Exit code 0 = every check passed. Retraining on the CPU is reported as a NOTE, not a failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS: list[bool] = []


def check(ok, what):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    return ok


def manifest():
    """Every file listed in MANIFEST.sha256 is present and unchanged (files made by using the annotator are extra)."""
    rows = [s.split(maxsplit=1) for s in (ROOT / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines() if s.strip()]
    missing, changed = [], []
    for digest, name in rows:
        p = ROOT / name.lstrip('*')
        if not p.is_file():
            missing.append(name)
            continue
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(8 << 20), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            changed.append(name)
    check(not missing and not changed, f'{len(rows)} files match MANIFEST.sha256'
          + (f'; MISSING {missing[:5]}' if missing else '') + (f'; CHANGED {changed[:5]}' if changed else ''))


def packages():
    import importlib
    got, bad = [], []
    for m in ('numpy', 'scipy', 'PIL', 'tifffile', 'zarr', 'torch', 'torchvision', 'timm', 'einops', 'yaml'):
        try:
            got.append(f"{m} {getattr(importlib.import_module(m), '__version__', '?')}")
        except Exception as e:  # noqa: BLE001 -- report every missing package
            bad.append(f'{m} ({type(e).__name__}: {e})')
    check(not bad, 'packages: ' + ', '.join(got) + (f'; MISSING {bad}' if bad else ''))


def selftest(name, args, marker):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'python' / 'src'), PYTHONUNBUFFERED='1')
    r = subprocess.run([sys.executable, *args], cwd=str(ROOT), env=env, capture_output=True, text=True)
    ok = r.returncode == 0 and marker in r.stdout
    check(ok, f'{name} selftest')
    if not ok:
        print((r.stdout + r.stderr)[-3000:], flush=True)


def regions():
    """Each region: stack.npy is exactly its crop of the shipped sheet volume (the volume retraining reads), and the
    mask, base map and published maps are there with the region's size."""
    import numpy as np
    import zarr
    from PIL import Image
    ws = ROOT / 'workspace'
    for r in json.loads((ws / 'workspace.json').read_text(encoding='utf-8'))['regions']:
        d = ws / r['dir']
        info = json.loads((d / 'region.json').read_text(encoding='utf-8'))
        st = np.load(d / 'stack.npy', mmap_mode='r')
        vol = zarr.open(str(ROOT / info['zarr']), mode='r')
        crop = np.zeros(st.shape, np.uint8)
        for f in info['fragments']:
            c0, r0, c1, r1 = f['crop']
            s0, t0, s1, t1 = f['source']
            crop[:, r0:r1, c0:c1] = np.asarray(vol[:, t0:t1, s0:s1])
        hw = st.shape[1:]
        valid = np.asarray(Image.open(d / 'valid.png')) > 0
        base = np.load(d / 'base_prob.npy', mmap_mode='r')
        cat = json.loads((d / 'maps' / 'catalog.json').read_text(encoding='utf-8'))
        ok = (st.shape == (r['depth'], r['height'], r['width']) and np.array_equal(crop, st) and valid.shape == hw
              and base.shape == hw and all((d / 'maps' / c['file']).is_file() for c in cat))
        check(ok, f"{r['name']} (scroll {r.get('scroll')}): stack {st.shape} = its crop of the sheet volume; "
                  f"{int(valid.sum()):,} surface px; {len(cat)} published maps + the reader-v2 base map")


def device():
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        x = torch.ones(1 << 20, device='cuda')
        check(float(x.sum()) == float(1 << 20), f'retraining runs on the GPU: {p.name}, {p.total_memory / 2**30:.0f} GB '
                                                 f'(torch {torch.__version__}, CUDA {torch.version.cuda})')
    else:
        print(f'NOTE retraining runs on the CPU (torch {torch.__version__} sees no CUDA device): a full retrain takes '
              'hours there. With an NVIDIA GPU, see README.md "Troubleshooting".', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', action='store_true', help='checksums only (any Python 3, no packages needed)')
    a = ap.parse_args()
    print(f'package: {ROOT}', flush=True)
    manifest()
    if not a.manifest:
        packages()
        selftest('annotator (explorer)', ['scripts/first_letters/fl10_ink_explorer.py', '--selftest'],
                 'explorer selftest: OK')
        selftest('retraining (readerv2_annotate)', ['scripts/ink/readerv2_annotate.py', 'selftest'],
                 'readerv2_annotate selftest: OK')
        regions()
        device()
    n, bad = len(RESULTS), RESULTS.count(False)
    print(f'\nverify: ALL {n} CHECKS PASSED' if not bad else f'\nverify: {bad} OF {n} CHECKS FAILED', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
