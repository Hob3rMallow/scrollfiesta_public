"""Make the annotator's Python environment (setup.bat runs this with any Python 3.11-3.14), then install into it.

Where: python\\.venv inside this folder when Windows can hold PyTorch's files there, else %LOCALAPPDATA%\\rv2a\\venv.
PyTorch's wheels hold files 173 characters deep (licence files) and Windows' limit is 259 characters per path unless
long paths are enabled (LongPathsEnabled = 1, an administrator setting), so the environment's site-packages folder
must be at most 85 characters long: this folder must be at most about 52 (C:\\readerv2_annotator is fine; a folder
under Downloads\\<zip name>\\ usually is not). The chosen interpreter is written to python\\venv.txt, which
start_annotator.bat reads.

    <python 3.11-3.14> tools\\bootstrap.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / 'python' / 'venv.txt'
LONGEST = 173                    # the longest file path inside the PyTorch 2.13 wheels, relative to site-packages
MAX_PATH = 259


def long_paths_enabled():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\FileSystem') as k:
            return winreg.QueryValueEx(k, 'LongPathsEnabled')[0] == 1
    except OSError:
        return False


def fits(venv):
    return len(str(venv / 'Lib' / 'site-packages')) + 1 + LONGEST <= MAX_PATH


def python_of(venv):
    return venv / 'Scripts' / 'python.exe'


def choose():
    inside = ROOT / 'python' / '.venv'
    if python_of(inside).exists():
        return inside, 'the existing environment in this folder'
    if long_paths_enabled():
        return inside, 'inside this folder (Windows long paths are enabled)'
    if fits(inside):
        return inside, 'inside this folder'
    local = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'rv2a' / 'venv'
    if fits(local):
        return local, (f'outside this folder: its path ({len(str(ROOT))} characters) is too long for PyTorch\'s files '
                       '(Windows\' 260-character limit)')
    return None, None


def main():
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        print(f'bootstrap: Python {sys.version.split()[0]} cannot be used; install Python 3.12 (README.md).')
        return 1
    venv, why = choose()
    if venv is None:
        print(f'\nThis folder\'s path is too long for PyTorch\'s files: {ROOT}\n'
              'Move the folder to a short path such as C:\\readerv2_annotator and run setup.bat there, or enable long\n'
              'paths (administrator PowerShell, then sign out and in):\n'
              '    New-ItemProperty -Path HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem -Name LongPathsEnabled '
              '-Value 1 -PropertyType DWORD -Force')
        return 1
    py = python_of(venv)
    print(f'Python environment: {venv}\n  ({why})', flush=True)
    if not py.exists():
        print(f'Creating it with Python {sys.version.split()[0]} ({sys.executable}) ...', flush=True)
        venv.parent.mkdir(parents=True, exist_ok=True)
        if subprocess.run([sys.executable, '-m', 'venv', str(venv)]).returncode or not py.exists():
            print('ERROR: could not create the Python environment.')
            return 1
    RECORD.write_text(str(py) + '\n', encoding='utf-8')
    return subprocess.run([str(py), str(ROOT / 'tools' / 'setup_env.py')]).returncode


if __name__ == '__main__':
    sys.exit(main())
