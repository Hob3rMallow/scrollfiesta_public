"""Resolve machine-specific Python, GPU, software and data paths for a checkout.

Run toolchain_env.py where to show the effective settings, or --selftest to check path rebasing.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
IS_WINDOWS = os.name == 'nt'
MACHINE_FILES = ('configs/machine.local.json', 'configs/machine.json')
_DRIVE = re.compile(r'^[A-Za-z]:[\\/]')
_UNC = re.compile(r'^(\\\\|//)[^\\/]+[\\/]')


def venv_python(root=None):
    """The interpreter of the repo's venv (the one the orchestrator's jobs and the tools' argv must name), else this
    interpreter (a packed annotator or a CI runner whose Python already has the requirements)."""
    base = Path(root or ROOT) / 'python' / '.venv'
    for rel in (('Scripts', 'python.exe'), ('bin', 'python')) if IS_WINDOWS else (('bin', 'python'), ('bin', 'python3')):
        p = base.joinpath(*rel)
        if p.is_file():
            return p
    return Path(sys.executable)


def exe(name):
    """A native tool's file name on this OS: `exe('ink_closeup')` -> ink_closeup.exe on Windows, ink_closeup elsewhere."""
    name = str(name)
    if IS_WINDOWS:
        return name if name.lower().endswith('.exe') else name + '.exe'
    return name[:-4] if name.lower().endswith('.exe') else name


def app_data_dir(app):
    """Where a GUI tool keeps its settings, log and crash files (src/annotator/ann_platform.cpp app_data_dir):
    %LOCALAPPDATA%/<app> on Windows; elsewhere $LOCALAPPDATA/<app> when the variable is set (the test harnesses
    point it at their scratch), else ${XDG_STATE_HOME:-~/.local/state}/<app>."""
    la = os.environ.get('LOCALAPPDATA')
    if IS_WINDOWS:
        return Path(la or 'C:/') / app
    if la:
        return Path(la) / app
    xs = os.environ.get('XDG_STATE_HOME')
    return Path(xs) / app if xs else Path.home() / '.local' / 'state' / app


# subprocess creationflags of a child that must not open a console window (Windows; 0 elsewhere)
NO_WINDOW = getattr(__import__('subprocess'), 'CREATE_NO_WINDOW', 0)


def tool(path):
    """A configured tool path (a registry entry, a frozen job's bin/x.exe) as the file this OS runs: on POSIX a path
    ending in .exe that does not exist is tried without the suffix; on Windows a suffix-less path gains .exe when only
    that exists. The path is returned unchanged when neither form exists (the caller reports the missing tool)."""
    p = Path(path)
    if p.exists():
        return p
    alt = p.with_name(exe(p.name))
    return alt if alt.exists() else p


def config_file(rel, env=None, root=None):
    """The file this machine uses for a tracked config (repo-relative `rel`): the path the environment variable
    `env` names when set, else `<stem>.local<suffix>` beside it when that exists (gitignored: a new machine's own
    workspace, cards and close-up contexts), else the tracked file. Read and write the same path."""
    if env and os.environ.get(env):
        return Path(os.environ[env])
    p = Path(root or ROOT) / rel
    local = p.with_name(p.stem + '.local' + p.suffix)
    return local if local.is_file() else p


def machine(root=None):
    """The machine file as a dict ({} without one): gpus, roles and the optional path_map."""
    for rel in MACHINE_FILES:
        p = Path(root or ROOT) / rel
        if p.is_file():
            return json.loads(p.read_text(encoding='utf-8-sig'))
    return {}


def remote_machines(root=None):
    """SSH worker definitions from the same local override as the native scheduler."""
    path = config_file('configs/machines.json', root=root)
    if not path.is_file():
        return {}
    machines = json.loads(path.read_text(encoding='utf-8-sig'))['machines']
    return {key: value for key, value in machines.items() if not key.startswith('_')}


def ssh_worker(name=None):
    """Resolve a worker from a job, an explicit choice or a single configured SSH machine."""
    machines = remote_machines()
    selected = name or os.environ.get('ORCH_MACHINE') or os.environ.get('SCROLLFIESTA_WORKER')
    if not selected and len(machines) == 1:
        return next(iter(machines))
    if selected in machines:
        return selected
    choices = ', '.join(sorted(machines)) or '(none configured)'
    raise ValueError(f'Choose an SSH worker from configs/machines.local.json with --machine or '
                     f'SCROLLFIESTA_WORKER. Available workers: {choices}. Requested: {selected!r}')


_UUIDS = []


def gpu_uuids():
    """The NVIDIA cards' uuids on this machine (`nvidia-smi -L`, once per process): [] when nvidia-smi runs and lists
    none, None when it is not installed or fails (no driver: a CPU box, a CI runner)."""
    if not _UUIDS:
        import subprocess
        try:
            r = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=20)
            _UUIDS.append(re.findall(r'UUID:\s*(GPU-[0-9a-fA-F-]+)', r.stdout) if r.returncode == 0 else None)
        except (OSError, subprocess.SubprocessError):
            _UUIDS.append(None)
    return _UUIDS[0]


def card_missing(pin):
    """The GPU uuids of a CUDA_VISIBLE_DEVICES value this machine does not have ([] when all are here, or when it
    cannot tell: no nvidia-smi, or the pin is an index)."""
    have = gpu_uuids()
    if not pin or have is None:
        return []
    return [u for u in str(pin).split(',') if u.strip().startswith('GPU-') and u.strip() not in have]


def check_card(pin, what):
    """Refuse a card pin naming a card this machine does not have (2026-10-13: SPICYBOY's uuid in a tracked config
    hid every card on other machines, and torch then ran on the CPU without a word)."""
    missing = card_missing(pin)
    if missing:
        have = gpu_uuids() or []
        raise RuntimeError(f'{what}: card {", ".join(missing)} is not on this machine (it has: '
                           f'{", ".join(have) or "no NVIDIA card"}). Name this machine\'s cards in '
                           'configs/machine.local.json (python scripts/toolchain/detect_machine.py), or pick the card '
                           'for this run (RV2A_GPU / CUDA_VISIBLE_DEVICES).')


def _slashes(s):
    return str(s).replace('\\', '/')


def _is_foreign_absolute(s):
    """An absolute path written on another OS: a drive or UNC path read on POSIX, a POSIX path read on Windows."""
    if IS_WINDOWS:
        return s.startswith('/') and not _UNC.match(s)
    return bool(_DRIVE.match(s) or _UNC.match(s))


def path_map(root=None):
    """The machine file's "path_map" {prefix written elsewhere: prefix here}, longest prefix first, prefixes
    normalised to forward slashes without a trailing slash (e.g. {"D:/vesuvius": "/data/vesuvius"})."""
    m = machine(root).get('path_map') or {}
    pairs = [(_slashes(k).rstrip('/'), _slashes(v).rstrip('/')) for k, v in m.items() if not str(k).startswith('_')]
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def _repo_entries(root):
    try:
        return {e.name.lower() for e in Path(root).iterdir()}
    except OSError:
        return set()


def local_path(p, root=None, pmap=None, base=None):
    """`p` as a path on this machine.

    - relative: under `base` (default the repo root; a workspace folder for workspace.json's region dirs);
    - absolute and present here: unchanged (everything SPICYBOY wrote, read on SPICYBOY);
    - a machine file path_map prefix: replaced (data trees outside the repo, D:/vesuvius on SPICYBOY);
    - inside another machine's checkout: the tail after the checkout folder, when that tail starts with one of this
      repo's top-level entries and exists here (D:\\work\\vesuvius-c\\output\\x on a Linux box,
      /home/u/vesuvius-c/output/x on SPICYBOY -- whatever the other checkout's folder was called);
    - otherwise unchanged (the caller reports what is missing).
    Matching is case-insensitive for prefixes written on Windows."""
    root = Path(root or ROOT)
    if p is None:
        return None
    s = str(p)
    if not s:
        return Path(base) if base is not None else root
    if not (os.path.isabs(s) or _DRIVE.match(s) or _UNC.match(s) or s.startswith('/')):
        return (Path(base) if base is not None else root) / Path(_slashes(s))
    if not _is_foreign_absolute(s) and Path(s).exists():
        return Path(s)
    fs = _slashes(s)
    for pre, rep in (pmap if pmap is not None else path_map(root)):
        win = bool(_DRIVE.match(pre) or _UNC.match(pre))
        hit = fs.lower().startswith(pre.lower() + '/') or fs.lower() == pre.lower() if win else \
            fs.startswith(pre + '/') or fs == pre
        if hit:
            return Path(rep + fs[len(pre):])
    parts = (PureWindowsPath(s) if (_DRIVE.match(s) or _UNC.match(s)) else PurePosixPath(fs)).parts[1:]
    tops = _repo_entries(root)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() in tops:
            cand = root.joinpath(*parts[i:])
            if cand.exists():
                return cand
    return Path(s)


def rel_to_root(p, root=None):
    """A path under the repo as a repo-relative POSIX string; any other path as an absolute string."""
    root = Path(root or ROOT).resolve()
    q = Path(p)
    if not q.is_absolute():
        return _slashes(q)
    try:
        return q.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(q)


def where():
    """This machine's answers, as a new box's first check (bootstrap prints it)."""
    return dict(root=str(ROOT), os=os.name, venv_python=str(venv_python()), venv_exists=venv_python() != Path(sys.executable),
                machine_file=next((r for r in MACHINE_FILES if (ROOT / r).is_file()), None),
                readerv2_config=str(config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG')),
                closeup_contexts=str(config_file('configs/annotator/closeup_contexts.json', 'CLOSEUP_CONTEXTS')),
                engines_local=(ROOT / 'configs/engines.local.json').is_file(), path_map=dict(path_map()))


def selftest():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as S                      # scratch under <repo>/selftest/, removed after a pass
    fails = 0

    def check(c, msg):
        nonlocal fails
        if not c:
            fails += 1
            print('FAIL', msg)

    tmp = S.make('toolchain_env')
    try:
        root = tmp / 'clone'
        for d in ('configs', 'output/ink_vcrender_20260929/boxes', 'python/.venv'):
            (root / d).mkdir(parents=True)
        zarr = root / 'output/ink_vcrender_20260929/boxes/b00_layers.zarr'
        zarr.mkdir()
        # exe / tool
        check(exe('ink_closeup') == ('ink_closeup.exe' if IS_WINDOWS else 'ink_closeup'), 'exe suffix')
        # the GUI tools' folder: LOCALAPPDATA when set (any OS), as ann_platform.cpp app_data_dir
        saved = os.environ.get('LOCALAPPDATA')
        os.environ['LOCALAPPDATA'] = str(tmp / 'appdata')
        check(app_data_dir('VesuviusAnnotator') == tmp / 'appdata' / 'VesuviusAnnotator', 'app data folder from LOCALAPPDATA')
        if saved is None:
            del os.environ['LOCALAPPDATA']
        else:
            os.environ['LOCALAPPDATA'] = saved
        check(app_data_dir('X').name == 'X', 'app data folder without LOCALAPPDATA')
        check(exe('vmesh_tifxyz.exe') == ('vmesh_tifxyz.exe' if IS_WINDOWS else 'vmesh_tifxyz'), 'exe idempotent')
        t = root / ('bin/tool' if IS_WINDOWS else 'bin/tool')
        t.parent.mkdir()
        (t.parent / exe('tool')).write_bytes(b'x')
        check(tool(t.parent / 'tool.exe') == t.parent / exe('tool') and tool(t.parent / 'tool') == t.parent / exe('tool'),
              'tool() finds the OS form')
        # venv_python: none -> this interpreter; with the OS layout -> the venv's
        check(venv_python(root) == Path(sys.executable), 'no venv -> sys.executable')
        vp = root / 'python/.venv' / ('Scripts/python.exe' if IS_WINDOWS else 'bin/python')
        vp.parent.mkdir(parents=True)
        vp.write_bytes(b'')
        check(venv_python(root) == vp, 'venv layout of this OS')
        # local_path: relative, present absolute, a SPICYBOY path read elsewhere, a Linux path read here, path_map
        check(local_path('output/ink_vcrender_20260929/boxes/b00_layers.zarr', root, []) == zarr, 'relative -> root')
        check(local_path(str(zarr), root, []) == zarr, 'present absolute unchanged')
        spicy = r'D:\work\vesuvius-c\output\ink_vcrender_20260929\boxes\b00_layers.zarr'
        linux_path = '/home/worker/vesuvius-c/output/ink_vcrender_20260929/boxes/b00_layers.zarr'
        ben = '/home/ben/scrollfiesta/output/ink_vcrender_20260929/boxes/b00_layers.zarr'
        for name, s in (('Windows checkout', spicy), ('Linux checkout', linux_path), ('another clone folder', ben)):
            got = local_path(s, root, [])
            if _is_foreign_absolute(s) or not Path(s).exists():
                check(got == zarr, f'{name} path re-based onto this checkout ({got})')
        check(local_path(r'D:\work\vesuvius-c\output\missing\x.zarr', root, []) == Path(r'D:\work\vesuvius-c\output\missing\x.zarr'),
              'a missing tail is returned unchanged (the caller reports it)')
        data = tmp / 'data_here'
        (data / 'scrolls/PHerc0211').mkdir(parents=True)
        pm = [(_slashes(r'G:/vesuvius'), _slashes(str(data)))]
        got = local_path(r'G:\Vesuvius\scrolls\PHerc0211', root, pm)
        check(got == data / 'scrolls/PHerc0211', f'path_map, case-insensitive drive prefix ({got})')
        # config_file: tracked, then the .local copy, then the environment variable
        cfg = root / 'configs' / 'thing.json'
        loc = root / 'configs' / 'thing.local.json'
        cfg.write_text('{}', encoding='utf-8')
        check(config_file('configs/thing.json', root=root) == cfg, 'tracked config')
        loc.write_text('{}', encoding='utf-8')
        check(config_file('configs/thing.json', root=root) == loc, '.local.json wins')
        try:
            os.environ['TOOLCHAIN_ENV_SELFTEST_CFG'] = str(tmp / 'x.json')
            check(config_file('configs/thing.json', 'TOOLCHAIN_ENV_SELFTEST_CFG', root=root) == tmp / 'x.json',
                  'the environment variable wins')
        finally:
            os.environ.pop('TOOLCHAIN_ENV_SELFTEST_CFG', None)
        # machine(): the local file wins; path_map read, longest prefix first
        (root / 'configs/machine.json').write_text(json.dumps(dict(roles=dict(annotation='any'))), encoding='utf-8')
        check(machine(root).get('roles') == dict(annotation='any'), 'tracked machine file')
        (root / 'configs/machine.local.json').write_text(json.dumps(dict(
            path_map={'D:/vesuvius': '/data/v', 'D:/vesuvius/scrolls': '/fast/scrolls', '_doc': 'x'})), encoding='utf-8')
        check(path_map(root) == [('D:/vesuvius/scrolls', '/fast/scrolls'), ('D:/vesuvius', '/data/v')],
              f'path_map from the local machine file, longest first ({path_map(root)})')
        # rel_to_root
        check(rel_to_root(zarr, root) == 'output/ink_vcrender_20260929/boxes/b00_layers.zarr', 'rel_to_root')
        check(rel_to_root('output/a.json', root) == 'output/a.json', 'rel_to_root of a relative path')
    finally:
        if fails == 0:
            S.remove(tmp)
        else:
            print(f'scratch kept for inspection: {tmp}')
    print(f'toolchain_env selftest: {fails} failure(s)')
    return 1 if fails else 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['--selftest']:
        sys.exit(selftest())
    if sys.argv[1:2] == ['where']:
        print(json.dumps(where(), indent=1))
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
