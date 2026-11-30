"""Install the annotator's packages into the running Python (the environment tools/bootstrap.py made and recorded in
python/venv.txt), then check the package.

PyTorch comes from the PyTorch index that fits this machine (nvidia-smi):
  NVIDIA driver >= 580 and a Turing-or-newer GPU (compute capability >= 7.5)  -> CUDA 13.0 build (cu130)
  NVIDIA driver >= 528 and a pre-Blackwell GPU                                  -> CUDA 12.6 build (cu126)
  no NVIDIA GPU, or a driver too old for the GPU                                -> CPU build (retraining is slow)
ANNOTATOR_TORCH=cpu|cu126|cu130 forces the build. The viewer itself never needs PyTorch. Order: the pinned packages
(not timm, which would pull a CPU PyTorch), then PyTorch from its index, then the rest with torch and torchvision
held at their versions (a constraints file), so nothing can swap the PyTorch build afterwards.

    <the environment's python.exe> tools\\setup_env.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TORCH = ('torch==2.13.0', 'torchvision==0.28.0')
INDEX = 'https://download.pytorch.org/whl/{}'


def gpus():
    """[(name, driver 'major.minor', compute capability or None)] from nvidia-smi; [] without an NVIDIA driver."""
    for query in ('name,driver_version,compute_cap', 'name,driver_version'):   # old drivers lack compute_cap
        try:
            r = subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader'], capture_output=True,
                               text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return []
        if r.returncode == 0 and r.stdout.strip():
            out = []
            for line in r.stdout.strip().splitlines():
                f = [s.strip() for s in line.split(',')]
                cc = None
                if len(f) > 2:
                    try:
                        cc = float(f[2])
                    except ValueError:
                        cc = None
                out.append((f[0], f[1], cc))
            return out
    return []


def choose(found):
    forced = os.environ.get('ANNOTATOR_TORCH', '').strip().lower()
    if forced:
        if forced not in ('cpu', 'cu126', 'cu130'):
            raise SystemExit(f'ANNOTATOR_TORCH={forced!r}: use cpu, cu126 or cu130')
        return forced, 'forced by ANNOTATOR_TORCH'
    if not found:
        return 'cpu', 'no NVIDIA GPU found (nvidia-smi): the viewer works; retraining runs on the CPU (slow)'
    name, driver, cc = found[0]
    try:
        major = int(driver.split('.')[0])
    except ValueError:
        major = 0
    what = f'{name}, driver {driver}, compute capability {cc if cc is not None else "unknown"}'
    if major >= 580 and (cc is None or cc >= 7.5):
        return 'cu130', what
    if major >= 528 and (cc is None or cc < 12.0):
        return 'cu126', what
    return 'cpu', (f'{what}: this driver is too old for a CUDA build that supports this GPU; update the NVIDIA driver '
                   '(>= 580) and run setup.bat again to train on the GPU')


def pip(*args):
    cmd = [sys.executable, '-m', 'pip', *args]
    print('>', ' '.join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def torch_broken():
    """A PyTorch left half-installed (no RECORD) by an interrupted or failed install: pip cannot replace it."""
    from importlib import metadata
    try:
        d = metadata.distribution('torch')
    except metadata.PackageNotFoundError:
        return False
    return d.version is None or d.files is None


def main():
    print(f'Python {sys.version.split()[0]} at {sys.executable}', flush=True)
    if torch_broken():
        print(f'\nERROR: an earlier install left PyTorch half-installed in {sys.prefix}. Delete that folder and '
              'python\\venv.txt, then run setup.bat again.')
        return 1
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        print('This package needs Python 3.11 to 3.14 (3.12 recommended): delete python\\.venv, install '
              'Python 3.12 and run setup.bat again.')
        return 1
    if pip('install', '--upgrade', 'pip'):
        print('WARNING: could not upgrade pip; continuing with the one there is')
    # the pinned packages first (not timm: it would pull a CPU PyTorch), then PyTorch from its index (it finds numpy
    # and pillow pinned already), then the rest
    pins = [s.split('#')[0].strip() for s in (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines()]
    pins = [s for s in pins if s]
    if pip('install', *[s for s in pins if not s.startswith('timm')]):
        print('\nERROR: the packages did not install (network, proxy or disk?). See README.md, "Troubleshooting".')
        return 1
    build, why = choose(gpus())
    print(f'\nPyTorch build: {build} ({why})\n', flush=True)
    if pip('install', *TORCH, '--index-url', INDEX.format(build)):
        print(f'\nWARNING: PyTorch did not install from {INDEX.format(build)}. The next step installs the CPU build '
              'from PyPI instead (retraining on the CPU). See README.md, "Troubleshooting".\n', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        hold = Path(tmp) / 'constraints.txt'
        hold.write_text('\n'.join(TORCH) + '\n', encoding='utf-8')
        if pip('install', '-r', str(ROOT / 'requirements.txt'), '-c', str(hold)):
            print('\nERROR: the packages did not install (network, proxy or disk?). See README.md, "Troubleshooting".')
            return 1
    print('\nChecking the package (tools\\verify_package.py) ...\n', flush=True)
    return subprocess.run([sys.executable, str(ROOT / 'tools' / 'verify_package.py')]).returncode


if __name__ == '__main__':
    sys.exit(main())
