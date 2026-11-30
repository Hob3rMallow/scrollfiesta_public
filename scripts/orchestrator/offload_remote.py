"""The remote half of scripts/orchestrator/offload.py (2026-11-03): runs on the offload machine, from its repo mirror's
root, inside the remote job's cmd.sh (scripts/orchestrator/remote_job.py; REMOTE_JOB_DIR = the job's own folder).

  1. Each `exact` folder of $REMOTE_JOB_DIR/offload.json is made to hold only the files the controller's box holds
     (they were pushed just before): anything else there is moved into $REMOTE_JOB_DIR/aside/<i>/ -- never deleted.
  2. The command runs (its output is the job's log; its exit code is this process's).
  3. When it succeeded, each `collect` path is copied into $REMOTE_JOB_DIR/out/<i>, which comes back with the job
     folder; a collect path the command did not make fails the job (exit 3).

    python scripts/orchestrator/offload_remote.py -- COMMAND [ARGS...]
    python scripts/orchestrator/offload_remote.py --selftest
"""
from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ENGINE_REGISTRY = Path(__file__).resolve().parents[2] / 'configs/engines.json'


def say(msg):
    print(f'[offload_remote] {msg}', flush=True)


def make_exact(folder, keep, aside):
    """Move every file of `folder` that `keep` (relative POSIX paths) does not list into `aside`; the files moved."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    keep = set(keep)
    moved = []
    for f in sorted(p for p in folder.rglob('*') if p.is_file() or p.is_symlink()):
        r = f.relative_to(folder).as_posix()
        if r in keep:
            continue
        dst = Path(aside) / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(dst))
        moved.append(r)
    return moved


def collect(src, dst):
    """Copy the file or folder `src` to `dst`; False when `src` does not exist."""
    src, dst = Path(src), Path(dst)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    else:
        return False
    return True


def tool_name(name):
    if not isinstance(name, str) or name in ('', '.', '..') or '/' in name or '\\' in name or '\0' in name:
        raise ValueError(f'expected a compiled tool or role name, got {name!r}')
    return name


def installed(path):
    return path.is_file() and os.access(path, os.X_OK)


def installed_roles(directory, roles):
    """Map each declared role to its native executable name and installed path."""
    if not roles:
        return {}
    records = json.loads(ENGINE_REGISTRY.read_text(encoding='utf-8'))['roles']
    versions = {}
    for entry in records.values():
        record = entry['record']
        binary = Path(record['path']).name.removesuffix('.exe')
        versions.setdefault(binary, set()).add(record['engine'])

    programs = {}
    for role in roles:
        tool_name(role)
        binary = role
        candidates = [directory / role]
        if role in records:
            record = records[role]['record']
            binary = Path(record['path']).name.removesuffix('.exe')
            candidates.insert(0, directory / record['engine'] / binary)
            if len(versions[binary]) == 1:
                candidates.append(directory / binary)
        program = next((p for p in candidates if installed(p)), None)
        if program is None:
            raise ValueError(f'missing executable for {role} in {directory}')
        programs[role] = (binary, program)
    return programs


def worker_command(command, spec):
    """Resolve compiled programs on this worker before changing any job inputs."""
    if not spec.get('native') and not spec.get('engines'):
        return command, None
    if not spec.get('bin_dir'):
        raise ValueError('bin_dir is required for compiled tools')
    directory = Path(spec['bin_dir']).absolute()
    if not directory.is_dir():
        raise ValueError(f'worker bin_dir does not exist: {directory}')
    programs = installed_roles(directory, spec.get('engines') or [])
    if spec.get('native'):
        name = tool_name(command[0])
        choices = {path for binary, path in programs.values() if binary == name}
        if name in programs:
            program = programs[name][1]
        elif len(choices) == 1:
            program, = choices
        elif choices:
            raise ValueError(f'multiple declared roles provide {name}; dispatch the role by name')
        else:
            program = directory / name
        if not installed(program):
            raise ValueError(f'missing executable: {program}')
        command = [str(program), *command[1:]]

    # Versioned builds can live below bin_dir. Their subprocesses use ordinary PATH lookup too.
    folders = [str(p.parent) for _, p in programs.values() if p.parent != directory]
    folders.append(str(directory))
    if os.environ.get('PATH'):
        folders.extend(os.environ['PATH'].split(os.pathsep))
    return command, dict(os.environ, PATH=os.pathsep.join(dict.fromkeys(folders)))


def main(argv):
    if argv[:1] == ['--selftest']:
        return selftest()
    if '--' not in argv or argv.index('--') == len(argv) - 1:
        say('usage: offload_remote.py -- COMMAND [ARGS...]')
        return 2
    command = argv[argv.index('--') + 1:]
    job = Path(os.environ.get('REMOTE_JOB_DIR') or '.')
    try:
        spec = json.loads((job / 'offload.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        say(f'no readable offload.json in {job} ({e})')
        return 2
    try:
        command, env = worker_command(command, spec)
    except (OSError, ValueError) as e:
        say(str(e))
        return 76  # kOffloadRefused: let the scheduler try another placement
    for i, (folder, keep) in enumerate((spec.get('exact') or {}).items()):
        moved = make_exact(folder, keep, job / 'aside' / str(i))
        if moved:
            say(f'{folder}: {len(moved)} file(s) the controller does not have moved aside ({", ".join(moved[:5])}'
                f'{" ..." if len(moved) > 5 else ""})')
    try:
        rc = subprocess.call(command, env=env)
    except OSError as e:
        if not spec.get('native') or e.errno not in (errno.ENOENT, errno.ENOEXEC, errno.EACCES):
            raise
        say(f'cannot start compiled tool {command[0]}: {e}')
        return 76
    if rc == 0:
        for i, path in enumerate(spec.get('collect') or []):
            if not collect(path, job / 'out' / str(i)):
                say(f'{path}: the command did not make it')
                return 3
    return rc


def selftest():
    """make_exact, collect, the wrapper's exit codes and a missing output; scratch under <repo>/selftest, removed after a
    pass (scripts/selftest_scratch.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import selftest_scratch as S
    fails = []
    with S.scratch('offload_remote') as d:
        f = d / 'ink'
        (f / 'sub').mkdir(parents=True)
        for n in ('a.tif', 'sub/b.tif', 'stale.tif', 'sub/stale2.tif'):
            (f / n).write_text(n)
        moved = make_exact(f, ['a.tif', 'sub/b.tif'], d / 'aside')
        if moved != ['stale.tif', 'sub/stale2.tif'] or (f / 'stale.tif').exists() or not (d / 'aside' / 'sub' / 'stale2.tif').exists():
            fails.append(f'make_exact {moved}')
        if not collect(f, d / 'out' / '0') or not (d / 'out' / '0' / 'sub' / 'b.tif').exists() or collect(d / 'none', d / 'x'):
            fails.append('collect')
        job = d / 'job'
        job.mkdir()
        (job / 'offload.json').write_text(json.dumps(dict(exact={str(f): ['a.tif']}, collect=[str(f / 'made.txt')])))
        env = dict(os.environ, REMOTE_JOB_DIR=str(job))
        code = f'open({str(f / "made.txt")!r}, "w").write("m")'
        rc = subprocess.call([sys.executable, __file__, '--', sys.executable, '-c', code], env=env)
        if rc != 0 or (job / 'out' / '0').read_text() != 'm' or (f / 'sub' / 'b.tif').exists():
            fails.append(f'main {rc}')
        rc = subprocess.call([sys.executable, __file__, '--', sys.executable, '-c', 'raise SystemExit(5)'], env=env)
        if rc != 5:
            fails.append(f'exit code {rc}')
        (job / 'offload.json').write_text(json.dumps(dict(collect=[str(d / 'never')])))
        rc = subprocess.call([sys.executable, __file__, '--', sys.executable, '-c', 'pass'], env=env)
        if rc != 3:
            fails.append(f'a missing output {rc}')

        tools = d / 'host tools'
        tools.mkdir()
        spec = dict(bin_dir=str(tools), native=True, engines=['sheet_reading', 'asm_ribbon_reading'])
        for name in ('sheet_reading', 'sheet_assemble'):
            (tools / name).touch()
            (tools / name).chmod(0o755)
        (job / 'offload.json').write_text(json.dumps(dict(spec, exact={str(f): []})))
        rc = subprocess.call([sys.executable, __file__, '--', 'sheet_assemble'], env=env)
        if rc != 76 or not (f / 'a.tif').exists():
            fails.append('a missing record must refuse the placement before changing the inputs')

        roles = json.loads(ENGINE_REGISTRY.read_text(encoding='utf-8'))['roles']
        record = tools / roles['asm_ribbon_reading']['record']['engine']
        record.mkdir()
        assembler = record / 'sheet_assemble'
        assembler.touch()
        assembler.chmod(0o755)
        for name in ('asm_ribbon_reading', 'sheet_assemble'):
            cmd, child_env = worker_command([name, 'file with spaces'], spec)
            if cmd != [str(assembler), 'file with spaces'] or child_env['PATH'].split(os.pathsep)[:2] != [str(record), str(tools)]:
                fails.append(f'wrong installed build or child PATH for {name}')
        cmd, _ = worker_command(['sheet_reading'], dict(spec, engines=[]))
        if cmd != [str(tools / 'sheet_reading')]:
            fails.append('a native command can use a flat tools installation')
        cmd, child_env = worker_command(['python', 'job.py'], dict(spec, native=False))
        if cmd != ['python', 'job.py'] or child_env['PATH'].split(os.pathsep)[0] != str(record):
            fails.append('Python jobs inherit the selected engine directory')
        if fails:                                     # inside the scratch block: kept for inspection
            raise AssertionError(f'offload_remote selftest: {fails}')
    print('offload_remote selftest: PASS (inputs, outputs, exit codes and compiled worker tools)', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
