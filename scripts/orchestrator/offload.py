"""Run a portable job on the SSH machine chosen by the orchestrator.

Inputs are mapped relative to the configured checkout or data mirrors. Locally staged
outputs are installed after a successful job. The checkout on each worker is preinstalled.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UNREACHABLE = 75                       # EX_TEMPFAIL: the orchestrator's kOffloadUnreachable
WRAPPER = 'scripts/orchestrator/offload_remote.py'
JOBS_ROOT = 'output/offload_jobs'
PUSH_STREAMS = 4                       # parallel tar streams of an input push (push_inputs)
_DRIVE = re.compile(r'^[A-Za-z]:')


class Unreachable(SystemExit):
    """The machine could not be reached, or could not take the job now: exit 75, the job runs again here."""

    def __init__(self, why):
        super().__init__(UNREACHABLE)
        self.why = why

    def __str__(self):
        return self.why


REFUSED = 76                           # the orchestrator's kOffloadRefused: this job cannot run on that machine


class Refused(SystemExit):
    """exec: this portable job cannot run on that machine (a path no mirror reaches, a native tool, a venv it lacks): exit
    76 -- the orchestrator runs it again here and never places it there again; the machine is not marked down."""

    def __init__(self, why):
        super().__init__(REFUSED)
        self.why = why

    def __str__(self):
        return self.why


def say(msg):
    print(f'[offload {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def placed(environ=None):
    """The machine the orchestrator placed this attempt on (ORCH_MACHINE), or None when it runs here."""
    e = os.environ if environ is None else environ
    return (e.get('ORCH_MACHINE') or '').strip() or None


def _rj():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import remote_job
    return remote_job


def unfold(p):
    """Resolve a path against this checkout; preserve absolute paths for configured mirrors."""
    s = str(p)
    if not (os.path.isabs(s) or _DRIVE.match(s)):
        s = str(ROOT / s.replace('\\', '/'))
    return s.replace('\\', '/').rstrip('/') if len(s) > 3 else s.replace('\\', '/')


def portable(m, p):
    """A local path as the machine's command sees it (relative to its repo mirror, or ../<mirror>/... for a mirror root);
    Unreachable when the path cannot reach that machine."""
    try:
        return _rj().remote_path(m, unfold(p))
    except SystemExit as e:
        raise Unreachable(f'{m["name"]}: {e}') from None


def files_under(d):
    """The files of a local folder, relative to it, as sorted POSIX paths ([] when it does not exist)."""
    d = Path(_native_path(d))
    if not d.is_dir():
        return []
    return sorted(p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file())


def gpu_free_gib(rj, m):
    """The machine's free card memory in GiB (nvidia-smi; the least free card), or raise Unreachable."""
    cards = m.get('gpus') or []
    index = int(cards[0].get('index', 0)) if cards else 0
    rc, out, err = rj.ssh(m, f'nvidia-smi -i {index} --query-gpu=memory.free --format=csv,noheader,nounits', timeout=45)
    if rc != 0:
        raise Unreachable(f'{m["name"]}: cannot read its card memory (ssh {rc}: {err.strip()[:200]})')
    try:
        return min(float(x) for x in out.decode('utf-8', 'replace').split()) / 1024.0
    except ValueError:
        raise Unreachable(f'{m["name"]}: unreadable card memory {out[:200]!r}') from None


def _manifest_of(paths):
    """{absolute local file path: (size, whole seconds of its mtime)} of files and folders (os.scandir: nothing opened)."""
    out = {}

    def walk(d):
        try:
            entries = list(os.scandir(d))
        except OSError:
            return
        for e in entries:
            try:
                if e.is_dir():
                    walk(e.path)
                elif e.is_file():
                    st = e.stat()
                    out[e.path.replace('\\', '/')] = (st.st_size, int(st.st_mtime))
            except OSError:
                continue
    for p in paths:
        if os.path.isdir(p):
            walk(p)
        elif os.path.isfile(p):
            st = os.stat(p)
            out[str(p).replace('\\', '/')] = (st.st_size, int(st.st_mtime))
    return out


def push_inputs(rj, m, paths):
    """Send changed files grouped by mirror root. Return the count or None to request SCP fallback."""
    import subprocess
    import tarfile
    import tempfile
    local = _manifest_of(paths)
    if not local:
        return 0
    groups = {}                                       # (local base, remote base) -> {relative path: (size, mtime)}
    for f, sm in local.items():
        base, rel = rj.locate(m, f)
        groups.setdefault(base, {})[rel] = sm
    pushed = 0
    for (lbase, rbase), files in groups.items():
        dirs = sorted({r.rsplit('/', 1)[0] if '/' in r else '.' for r in files})
        rc, out, err = rj.ssh(m, f'cd {rj.shell_path(rbase)} 2>/dev/null && for d in {" ".join(shlex.quote(d) for d in dirs)}; do '
                                 f'[ -d "$d" ] && find "$d" -maxdepth 1 -type f -printf "%p\\t%s\\t%T@\\n"; done; true', timeout=120)
        if rc != 0:
            return None
        remote = {}
        for line in out.decode('utf-8', 'replace').splitlines():
            parts = line.split('\t')
            if len(parts) == 3:
                try:
                    remote[parts[0][2:] if parts[0].startswith('./') else parts[0]] = (int(parts[1]), int(float(parts[2])))
                except ValueError:
                    continue
        changed = sorted(r for r, sm in files.items() if remote.get(r) != sm)
        if not changed:
            continue
        # PUSH_STREAMS parallel tar streams, the files dealt out largest first: many small files read one after the
        # other leave an NVMe idle between requests (2026-11-03: one stream pushed 870 zarr files in 29-91 s)
        lanes = [[] for _ in range(max(1, min(PUSH_STREAMS, len(changed))))]
        sizes = [0] * len(lanes)
        for r in sorted(changed, key=lambda x: -files[x][0]):
            k = sizes.index(min(sizes))
            lanes[k].append(r)
            sizes[k] += files[r][0]
        errors = []

        def stream(lane):
            cmd = [rj.tool('ssh', m), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15', m['ssh'],
                   f'mkdir -p {rj.shell_path(rbase)} && cd {rj.shell_path(rbase)} && tar -x -f -']
            proc = None
            try:
                # A full remote disk can emit one tar error per chunk. An
                # unread stderr PIPE fills and deadlocks both transfer ends.
                with tempfile.TemporaryFile() as stderr:
                    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr)
                    with tarfile.open(fileobj=proc.stdin, mode='w|', format=tarfile.PAX_FORMAT) as tar:
                        for r in lane:
                            src = os.path.join(lbase, *r.split('/'))
                            st = os.stat(src)
                            ti = tarfile.TarInfo(r)
                            ti.size, ti.mtime, ti.mode = st.st_size, st.st_mtime, 0o644
                            with open(src, 'rb') as fh:
                                tar.addfile(ti, fh)
                    proc.stdin.close()
                    if proc.wait(timeout=600) != 0:
                        stderr.seek(0)
                        errors.append(f'tar push to {m["name"]}: {stderr.read(300).decode("utf-8", "replace")}')
            except Exception as e:
                if proc is not None:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    if proc.stdin and not proc.stdin.closed:
                        try:proc.stdin.close()
                        except OSError:pass
                errors.append(f'tar push to {m["name"]} failed: {e}')
                return

        import threading
        threads = [threading.Thread(target=stream, args=(lane,), daemon=True) for lane in lanes if lane]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            say('; '.join(errors))
            return None
        pushed += len(changed)
    return pushed


def pull_folder(rj, m, rel):
    """Collect a repository-relative folder over SSH, restricting archive members to its destination."""
    import subprocess
    import tarfile
    import tempfile
    dest = ROOT / rel
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [rj.tool('ssh', m), '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
           '-o', 'ServerAliveCountMax=4', m['ssh'],
           f'cd {rj.shell_path(m["root"] + "/" + rel)} && tar -c -f - .']
    # SSH must not inherit the job's open stdin. Tar stops at its archive end,
    # before SSH necessarily reaches EOF: drain the remaining stdout before
    # waiting. Keep stderr off a pipe so diagnostics cannot block the transfer.
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
        try:
            with tarfile.open(fileobj=proc.stdout, mode='r|') as tar:
                _extract_data(tar, dest)
            proc.communicate(timeout=600)
        except (OSError, tarfile.TarError, subprocess.TimeoutExpired) as e:
            proc.kill()
            proc.communicate()
            say(f'pull of {rel} from {m["name"]} failed: {e}')
            return 1
        finally:
            proc.stdout.close()
        if proc.returncode != 0:
            errors.seek(0)
            say(f'pull of {rel} from {m["name"]}: {errors.read().decode("utf-8", "replace")[:300]}')
            return 1
    return 0


def _native_path(path):
    """CopyFile2 needs extended paths even in a long-path-aware Python build."""
    value=os.path.abspath(os.fspath(path))
    if os.name!='nt' or value.startswith('\\\\?\\'):return value
    return '\\\\?\\UNC\\'+value[2:] if value.startswith('\\\\') else '\\\\?\\'+value


def _extract_data(archive, destination):
    """Keep tar's confinement checks while supporting long Windows evidence names."""
    import tarfile
    destination = _native_path(destination)
    def checked(member, path):
        member = tarfile.data_filter(member, path)
        # tar -c . emits ./ prefixes. Extended Windows paths do not normalize
        # these components, so normalize only after the standard safety filter.
        if member is None:return None
        name=os.path.normpath(member.name)
        if name==os.curdir:
            if member.isdir():return None  # tar -c . also includes the archive root itself
            raise tarfile.FilterError('Archive entry names its destination directory')
        return member.replace(name=name)
    archive.extractall(path=destination, filter=checked)


def place(src, dest):
    """Put the file or folder `src` (from the remote job's folder) at `dest` here: each file copied beside its
    destination and renamed over it, so a reader never sees a half-written file. Returns the files placed."""
    src, dest = Path(_native_path(src)), Path(_native_path(dest))
    pairs = [(src, dest)] if src.is_file() else [(f, dest / f.relative_to(src)) for f in sorted(src.rglob('*')) if f.is_file()]
    for f, d in pairs:
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(d.name + '.offload-tmp')
        shutil.copy2(_native_path(f), _native_path(tmp))
        os.replace(_native_path(tmp), _native_path(d))
    return len(pairs)


def run(machine, command, *, push=(), exact=(), collect=(), env=None, name=None, lease_s=None, poll_s=5.0,
        unreachable_s=300.0, min_gpu_free_gib=0.0, log=None, engines=(), native=False, worker=None):
    """The command on `machine` (see the module docstring). push: inputs; exact: pushed folders the machine must hold
    exactly; collect: outputs brought back on success; env: exported there; log: a local file the remote log is appended
    to (beside the relay into this job's own log). Returns the command's exit code; Unreachable (exit 75) when the machine
    cannot be reached or cannot take it."""
    rj = _rj()
    try:
        m = worker if worker is not None else rj.machine(machine)
    except SystemExit as e:
        raise Unreachable(f'{machine}: {e}') from None
    if lease_s is None:
        lease_s = m.get('lease_s', 300)
    push = [unfold(p) for p in push]
    exact = [unfold(p) for p in exact]
    collect = [unfold(p) for p in collect]
    for p in exact:
        if p not in push:
            push.append(p)
    spec = dict(exact={portable(m, p): files_under(p) for p in exact}, collect=[portable(m, p) for p in collect])
    if engines or native:
        if not m.get('bin_dir'):
            raise Refused(f'{machine}: bin_dir is required for compiled tools')
        spec.update(bin_dir=m['bin_dir'], engines=list(engines), native=native)
    for p in push:
        portable(m, p)                                  # every input can reach the machine, or nothing starts
    present = [p for p in push if Path(p).exists()]
    if min_gpu_free_gib > 0:
        free = gpu_free_gib(rj, m)
        if free < min_gpu_free_gib:
            raise Unreachable(f'{machine}: {free:.0f} GiB of card memory free, {min_gpu_free_gib:.0f} needed')
        say(f'{machine}: {free:.0f} GiB of card memory free')

    def prepare(local, rel):
        (local / 'offload.json').write_text(json.dumps(spec, indent=1), encoding='utf-8')

    args = ['--machine', machine, '--lease', str(int(lease_s)), '--poll', str(poll_s), '--unreachable', str(unreachable_s),
            '--jobs-root', JOBS_ROOT, '--name', name or f'offload {" ".join(command)[:120]}']
    for k, v in (env or {}).items():
        args += ['--env', f'{k}={v}']
    t_in = time.monotonic()
    try:
        pushed_in = push_inputs(rj, m, present) if present else 0
    except Exception as e:                              # noqa: BLE001 -- any doubt: SCP through remote_job below
        say(f'input push by tar: {e}; falling back to SCP')
        pushed_in = None
    if pushed_in is None:
        for p in present:
            args += ['--push', p]
    else:
        say(f'inputs: {pushed_in} file(s) pushed to {machine} ({time.monotonic() - t_in:.1f} s)')
    args += ['--', '{python}', '-u', WRAPPER, '--', *command]
    a = rj.from_orchestrator(rj.parser().parse_args(args))
    t0 = time.monotonic()
    try:
        rc = rj.run(a, m=m, prepare=prepare, fetch=lambda rel: pull_folder(rj, m, rel))
    except Unreachable:
        raise
    except SystemExit as e:                             # before the command started: sync, start or an earlier attempt
        raise Unreachable(f'{machine}: {e.code}') from None
    job = ROOT / rj.LAST_JOB if rj.LAST_JOB else None
    if log and job is not None and (job / 'log').exists():
        with open(log, 'ab') as out:
            out.write(f'\n==== offloaded to {machine}: {rj.LAST_JOB} (exit {rc}) ====\n'.encode())
            out.write((job / 'log').read_bytes())
    if rc == UNREACHABLE:
        raise Unreachable(f'{machine}: unreachable during the run, or it could not take the job (exit 75)')
    if rc == 0:
        for i, p in enumerate(collect):
            src = job / 'out' / str(i)
            if not src.exists():
                say(f'{p}: the machine sent nothing back')
                return 3
            n = place(src, p)
            say(f'{p}: {n} file(s) back from {machine}')
    say(f'{machine}: exit {rc} after {time.monotonic() - t0:.0f} s')
    return rc


# ----------------------------------------------------------------------------------------------------- selftest
def selftest(live=None):
    """Offline: placed(), local path handling, portable() for the repo and a mirror root, place(). --live MACHINE:
    an offloaded command with an exact folder (a stale remote file moved aside), an output collected and placed here
    through a junction (Windows), an unreachable machine as exit 75. Scratch only under <repo>/selftest (both sides),
    removed after a pass."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as S
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)
            print(f'FAIL {what}', flush=True)

    check(placed({'ORCH_MACHINE': 'worker'}) == 'worker' and placed({}) is None and placed({'ORCH_MACHINE': ' '}) is None, 'placed()')
    check(unfold('output/a/b.json') == str(ROOT / 'output/a/b.json').replace('\\', '/'), 'a relative path is under the repo')
    m = dict(name='t', ssh='t', root='vesuvius-c', python='python/.venv/bin/python', sync='x',
             mirrors={str(ROOT.parent / 'Ext_Mirror'): 'ext-mirror'})
    check(portable(m, 'output/a/b.json') == 'output/a/b.json', 'a repo path stays repo-relative')
    check(portable(m, str(ROOT.parent / 'Ext_Mirror' / 'S' / 'x')) == '../ext-mirror/S/x', 'a mirror root path')
    try:
        portable(m, str(ROOT.parent / 'elsewhere' / 'x'))
        check(False, 'a path outside the repo and the mirror roots is refused')
    except Unreachable as e:
        check(e.code == UNREACHABLE, 'refused as unreachable (75)')
    # exec (step 1): an attempt's command and env as the machine runs them, and what is refused (exit 76)
    mx = dict(m, pythons={'ink': 'python/.venv/bin/python'}, arch='aarch64')
    py = str(ROOT / 'python' / '.venv' / 'Scripts' / 'python.exe')
    att = dict(argv=[py, '-u', str(ROOT / 'scripts' / 'x.py'), '--out=' + str(ROOT / 'output' / 'y'), 'ink'], cwd=str(ROOT),
               env={'PYTHONPATH': f'{ROOT / "python" / "src"};{ROOT / "scripts"}', 'ORCH_JOB_ID': '5', 'CUDA_VISIBLE_DEVICES': '',
                    'FL_SUBMISSION_CONFIG': 'output/x.json'}, threads=8, place=dict(python='ink'))
    cmd, env, native = attempt_command(att, mx)
    check(not native, 'a Python job uses the worker interpreter')
    check(cmd == ['{python:ink}', '-u', 'scripts/x.py', '--out=output/y', 'ink'], f'exec translates argv ({cmd})')
    check(env == {'PYTHONPATH': 'python/src:scripts', 'FL_SUBMISSION_CONFIG': 'output/x.json', 'OMP_NUM_THREADS': '8',
                  'PYTHONUNBUFFERED': '1'}, f'exec translates env, drops ORCH_*/CUDA_* ({env})')
    cmd, _, _ = attempt_command(dict(att, place={}), mx)
    check(cmd[0] == '{python}', 'no place.python: the default venv')
    compiled = dict(mx, bin_dir='installed tools/bin')
    cmd, _, native = attempt_command(dict(att, argv=[r'C:\local build\SheetTool.EXE', 'input file'],
                                          place={'engines': ['SheetTool']}), compiled)
    check(native and cmd == ['SheetTool', 'input file'], 'the job selects the host build and preserves arguments and case')
    cmd, _, native = attempt_command(dict(att, place={'engines': ['sheet_reading']}), compiled)
    check(not native and cmd[0] == '{python}', 'a Python controller can use the worker tools')
    for what, bad in (('a native tool', dict(att, argv=[str(ROOT / 'output' / 'engines' / 'e' / 'tool.exe'), 'x'])),
                      ('native engines', dict(att, place=dict(engines=['vc_render']))),
                      ('a path no mirror reaches', dict(att, argv=[py, str(ROOT.parent / 'elsewhere' / 'x.py')])),
                      ('another working directory', dict(att, cwd=str(ROOT / 'output'))),
                      ('a venv the machine lacks', dict(att, place=dict(python='crossres')))):
        try:
            attempt_command(bad, mx)
            check(False, f'exec refuses {what}')
        except Refused as e:
            check(e.code == REFUSED, f'{what}: exit 76 ({e.code})')
    with S.scratch('offload') as d:
        from unittest.mock import patch

        attempt = d / 'attempt.json'
        attempt.write_text(json.dumps(dict(machine='worker', argv=['sheet_reading', '--selftest'],
                                           bin_dir='installed tools/bin', place={'engines': ['sheet_reading']})))
        rj = _rj()

        def check_dispatch(args, m, prepare, fetch):
            prepare(d, 'job')
            manifest = json.loads((d / 'offload.json').read_text())
            check(m['bin_dir'] == manifest['bin_dir'] == 'installed tools/bin' and
                  manifest['engines'] == ['sheet_reading'] and manifest['native'],
                  'the worker receives the tool directory captured at admission')
            return 0

        with patch.object(rj, 'machine', return_value=dict(compiled, name='worker', bin_dir='changed/bin')), \
             patch.object(rj, 'run', side_effect=check_dispatch):
            check(exec_attempt(attempt) == 0, 'native JSON dispatch')
        src = d / 'src'
        (src / 'sub').mkdir(parents=True)
        (src / 'a.txt').write_text('a')
        (src / 'sub' / 'b.txt').write_text('b')
        dest = d / 'dest'
        (dest / 'sub').mkdir(parents=True)
        (dest / 'sub' / 'b.txt').write_text('old')
        (dest / 'keep.txt').write_text('keep')
        check(place(src, dest) == 2 and (dest / 'a.txt').read_text() == 'a' and (dest / 'sub' / 'b.txt').read_text() == 'b' and
              (dest / 'keep.txt').read_text() == 'keep' and not list(dest.rglob('*.offload-tmp')), 'place() merges, replaces, keeps')
        check(files_under(src) == ['a.txt', 'sub/b.txt'] and files_under(d / 'nothing') == [], 'files_under()')
        long_dest=dest/('nested_'+'x'*110)/('map_'+'y'*110+'.tif.inputs.npz')
        check(len(str(long_dest))>260,'the long-path regression exceeds MAX_PATH')
        native_dest=Path(_native_path(long_dest))
        check(place(src/'a.txt',long_dest)==1 and native_dest.read_text()=='a','place() handles long evidence paths')
        check(not native_dest.with_name(native_dest.name+'.offload-tmp').exists(),'long-path publication leaves no partial file')
        copied=d/'copied'
        check(place(long_dest.parent,copied)==1 and (copied/long_dest.name).read_text()=='a',
              'place() traverses and copies a long source path')
        check(files_under(long_dest.parent)==[long_dest.name],'files_under() includes long source paths')
        native_dest.unlink()  # scratch cleanup also runs on Python builds without long-path awareness
        import io
        import tarfile
        payload=io.BytesIO()
        member_name='./nested_'+'p'*105+'/map_'+'q'*105+'.tif.inputs.npz'
        with tarfile.open(fileobj=payload,mode='w') as archive:
            item=tarfile.TarInfo('.');item.type=tarfile.DIRTYPE;archive.addfile(item)
            item=tarfile.TarInfo(member_name);item.size=4;archive.addfile(item,io.BytesIO(b'ink!'))
        payload.seek(0)
        with tarfile.open(fileobj=payload,mode='r|') as archive:_extract_data(archive,d/'received')
        received=Path(_native_path(d/'received'/member_name))
        check(len(str(received))>260 and received.read_bytes()==b'ink!', 'tar output collection handles long evidence paths and ./ names')
        received.unlink()
        malicious=io.BytesIO()
        with tarfile.open(fileobj=malicious,mode='w') as archive:
            item=tarfile.TarInfo('../escaped.txt');item.size=1;archive.addfile(item,io.BytesIO(b'x'))
        malicious.seek(0)
        try:
            with tarfile.open(fileobj=malicious,mode='r|') as archive:_extract_data(archive,d/'received')
            check(False,'tar output collection rejects traversal')
        except tarfile.FilterError:pass
        check(not (d/'escaped.txt').exists(),'tar output confinement remains enforced')
    if live:
        rj = _rj()
        mm = rj.machine(live)
        t = time.monotonic()
        with S.scratch('offload_push') as d:          # the tar push: what differs only, mtimes kept, then nothing
            (d / 'z' / '0' / '1').mkdir(parents=True)
            for i in range(5):
                (d / 'z' / '0' / '1' / f'c{i}').write_bytes(os.urandom(1000 + i))
            (d / 'one.json').write_text('{"a": 1}')
            n1 = push_inputs(rj, mm, [str(d / 'z'), str(d / 'one.json')])
            n2 = push_inputs(rj, mm, [str(d / 'z'), str(d / 'one.json')])
            (d / 'one.json').write_text('{"a": 22}')
            n3 = push_inputs(rj, mm, [str(d / 'z'), str(d / 'one.json')])
            rel = d.relative_to(ROOT).as_posix()
            _, out, _ = rj.ssh(mm, f'cd {rj.shell_path(mm["root"] + "/" + rel)} && cat one.json && md5sum z/0/1/c3')
            import hashlib
            want = hashlib.md5((d / 'z' / '0' / '1' / 'c3').read_bytes()).hexdigest()
            check(n1 == 6 and n2 == 0 and n3 == 1 and b'"a": 22' in out and want.encode() in out,
                  f'the tar push sends what differs only ({n1}, {n2}, {n3}; {out[:120]!r})')
            if fails:
                raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
            rj.ssh(mm, f'rm -rf -- {rj.shell_path(mm["root"] + "/" + rel)}')
        with S.scratch('offload_exec') as d:          # exec: an attempt file as the orchestrator writes it, run there
            (d / 'in.txt').write_text('from controller')
            rel = d.relative_to(ROOT).as_posix()
            code = (f'import os, socket; os.makedirs("{rel}/out", exist_ok=True); '
                    f'open("{rel}/out/r.txt", "w").write(open("{rel}/in.txt").read() + " on " + socket.gethostname() + '
                    f'" threads " + os.environ["OMP_NUM_THREADS"])')
            ap = d / 'attempt.json'
            ap.write_text(json.dumps(dict(schema='orchestrator-attempt-v1', job=0, attempt=1, name='offload exec selftest',
                                          machine=live, argv=[sys.executable, '-c', code], cwd=str(ROOT), env={}, threads=3,
                                          gpu_mem_gb=0, place=dict(inputs=[str(d / 'in.txt')], outputs=[str(d / 'out')], exact=[],
                                                                   python='', engines=[]))), encoding='utf-8')
            rc = exec_attempt(str(ap))
            got = (d / 'out' / 'r.txt').read_text() if (d / 'out' / 'r.txt').exists() else ''
            check(rc == 0 and got.startswith('from controller on ') and got.endswith(' threads 3'),
                  f'exec ran the attempt there and brought its output back ({rc}, {got!r})')
            if fails:
                raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
            rj.ssh(mm, f'rm -rf -- {rj.shell_path(mm["root"] + "/" + rel)}')
        with S.scratch('offload_live') as d:
            rel = d.relative_to(ROOT).as_posix()
            # the close-ups' layout: a junction ABOVE the folders a job reads and writes (output/annotator_closeups ->
            # an external volume), with a plain folder on platforms without junctions
            real = d / 'real'
            (real / 'stage' / 'ink').mkdir(parents=True)
            (real / 'stage' / 'ink' / 'old.tif').write_text('old map')
            (real / 'stage' / 'in.txt').write_text('input')
            j = d / 'j'
            if os.name == 'nt':
                import subprocess
                subprocess.run(['cmd', '/c', 'mklink', '/J', str(j), str(real)], check=True, capture_output=True)
            else:
                real.rename(j)
                real = j
            ink = j / 'stage' / 'ink'
            # a stale file only the machine has: moved aside before the command, never collected back
            rj.ssh(mm, f'mkdir -p {rj.shell_path(mm["root"] + "/" + rel + "/j/stage/ink")} && echo stale > {rj.shell_path(mm["root"] + "/" + rel + "/j/stage/ink/stale.tif")}')
            cmd = ['bash', '-c', f'ls {rel}/j/stage/ink > {rel}/j/stage/ink/listing.txt; cat {rel}/j/stage/in.txt > {rel}/j/stage/ink/new.tif; '
                                 'echo "[orch] status offload selftest"']
            rc = run(live, cmd, push=[str(j / 'stage' / 'in.txt')], exact=[str(ink)], collect=[str(ink)], name='offload selftest',
                     lease_s=120, poll_s=2, min_gpu_free_gib=1)
            target = real / 'stage' / 'ink'
            check(rc == 0, f'the offloaded command succeeded ({rc})')
            check((target / 'new.tif').exists() and (target / 'new.tif').read_text() == 'input', 'its output came back, through the junction')
            listing = (target / 'listing.txt').read_text().split() if (target / 'listing.txt').exists() else []
            check('stale.tif' not in listing and 'old.tif' in listing, f'the exact folder held only what this box has ({listing})')
            check(not (target / 'stale.tif').exists() and (target / 'old.tif').read_text() == 'old map', 'nothing stale came back')
            if os.name == 'nt':
                attrs = subprocess.run(['cmd', '/c', 'fsutil', 'reparsepoint', 'query', str(j)], capture_output=True, text=True)
                check(attrs.returncode == 0, 'the junction is still a junction')
            try:
                run(live, ['bash', '-c', 'exit 75'], name='offload selftest 75', lease_s=60, poll_s=2)
                check(False, 'a command that cannot take the job (exit 75) raises Unreachable')
            except Unreachable as e:
                check(e.code == UNREACHABLE, 'exit 75 is Unreachable')
            check(run(live, ['bash', '-c', 'exit 4'], name='offload selftest 4', lease_s=60, poll_s=2) == 4, 'an exit code is relayed')
            try:
                run('nosuch', ['true'])
                check(False, 'an unknown machine raises Unreachable')
            except Unreachable:
                pass
            if fails:
                raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
            if os.name == 'nt':
                os.rmdir(j)                           # the junction itself, never what it points to
            rj.ssh(mm, f'rm -rf -- {rj.shell_path(mm["root"] + "/" + rel)}')                    # the remote scratch, by its exact path
    if fails:
        raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
    print('offload selftest: PASS (placed, local paths, portable paths, place' +
          (f'; live on {live}: exact folder, output back through a junction, exit 75 -> Unreachable, exit codes)' if live else ')'),
          flush=True)
    return 0


# ------------------------------------------------------------------------------------------- exec (step 1, the runner)
_PYTHONS = ('python', 'python.exe', 'python3', 'python3.exe', 'pythonw.exe')


def _local_abs(x):
    """An absolute controller path, including Windows paths in saved job records."""
    return bool(_DRIVE.match(x)) or x.startswith('\\\\') or x.startswith('//') or (os.name != 'nt' and x.startswith('/'))


def translate_arg(m, x):
    """An argv element or env value as machine m reads it: a local absolute path under the repo or a configured mirror root -> its path there, relative to the repo mirror; --opt=PATH likewise; a ';'-separated list of such paths
    (PYTHONPATH) -> ':'-separated; anything else unchanged. Refused when an absolute path cannot reach the machine."""
    if _local_abs(x):
        if ';' in x:
            return ':'.join(translate_arg(m, part) for part in x.split(';') if part)
        try:
            return _rj().remote_path(m, unfold(x))
        except SystemExit as e:
            raise Refused(f'{x}: {e}') from None
    if x.startswith('-') and '=' in x:
        k, v = x.split('=', 1)
        if _local_abs(v):
            return f'{k}={translate_arg(m, v)}'
    return x


def attempt_command(a, m):
    """Translate a portable job to the checkout, interpreter and compiled tools of its worker."""
    place = a.get('place') or {}
    argv = list(a.get('argv') or [])
    if not argv:
        raise Refused('the attempt has no command')
    cwd = a.get('cwd') or ''
    if cwd and os.path.normcase(os.path.abspath(unfold(cwd))) != os.path.normcase(os.path.abspath(str(ROOT))):
        raise Refused(f'its working directory {cwd} is not the repo root')
    head = argv[0].replace('\\', '/').rsplit('/', 1)[-1]
    python = head.lower() in _PYTHONS
    if (not python or place.get('engines')) and not m.get('bin_dir'):
        raise Refused(f'{m["name"]}: bin_dir is required for compiled tools')
    if python:
        key = place.get('python') or ''
        if key and key not in (m.get('pythons') or {}):
            raise Refused(f'the machine has no venv "{key}" (configs/machines.json pythons: {sorted(m.get("pythons") or {})})')
        head = f'{{python:{key}}}' if key else '{python}'
    elif head.lower().endswith('.exe'):
        head = head[:-4]
    out = [head] + [translate_arg(m, x) for x in argv[1:]]
    env = {}
    for key, value in (a.get('env') or {}).items():
        if key.startswith(('ORCH_', 'CUDA_')):
            continue
        if key in ('PATH', 'PYTHONPATH'):
            separator = ';' if ';' in value or _DRIVE.match(value) else os.pathsep
            env[key] = ':'.join(translate_arg(m, part) for part in value.split(separator))
        else:
            env[key] = translate_arg(m, value)
    env.setdefault('OMP_NUM_THREADS', str(int(a.get('threads') or 1)))
    env.setdefault('PYTHONUNBUFFERED', '1')
    return out, env, not python


def exec_attempt(path):
    """The runner of a placed portable job (the orchestrator launches `offload.py exec <attempt.json>` here): its command
    on the attempt's machine through run() -- inputs pushed, exact folders made exact, outputs brought back -- and its exit
    code; 75 when the machine cannot be reached or take it, 76 when this job cannot run there."""
    a = json.loads(Path(path).read_text(encoding='utf-8'))
    machine = a.get('machine') or placed()
    if not machine:
        raise Refused('the attempt names no machine')
    rj = _rj()
    try:
        m = rj.machine(machine)
    except SystemExit as e:
        raise Unreachable(f'{machine}: {e}') from None
    if 'bin_dir' in a:
        try:
            m['bin_dir'] = rj.checked_bin_dir(machine, a['bin_dir'])
        except SystemExit as e:
            raise Refused(str(e)) from None
    argv, env, native = attempt_command(a, m)
    place = a.get('place') or {}
    say(f'job {a.get("job")} attempt {a.get("attempt")} on {machine}: {" ".join(argv)[:300]}')
    return run(machine, argv, push=place.get('inputs') or [], exact=place.get('exact') or [], collect=place.get('outputs') or [],
               env=env, name=a.get('name') or f'job {a.get("job")}', min_gpu_free_gib=float(a.get('gpu_mem_gb') or 0),
               engines=place.get('engines') or [], native=native, worker=m)


def probe(out=None):
    """The whole path as an orchestrator job sees it (submit it with `orchestrator run --offload --gpu any ... --
    python scripts/orchestrator/offload.py --probe`): placed on a machine (ORCH_MACHINE), a CUDA matmul there and its
    report brought back to <out>/probe.json; placed here, the same on this box's assigned card. Exit 0 when the card
    answered."""
    out = Path(out or ROOT / JOBS_ROOT / f'probe_{os.environ.get("ORCH_JOB_ID", "adhoc")}_{int(time.time())}')
    code = ('import json, os, socket, time, torch; t = time.time(); a = torch.randn(4096, 4096, device="cuda"); '
            's = float((a @ a).sum()); torch.cuda.synchronize(); '
            'r = dict(host=socket.gethostname(), card=torch.cuda.get_device_name(0), seconds=round(time.time() - t, 3), '
            'cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), finite=s == s); '
            'os.makedirs("PROBE_OUT", exist_ok=True); '
            'json.dump(r, open(os.path.join("PROBE_OUT", "probe.json"), "w")); print(r)')
    machine = placed()
    if machine:
        m = _rj().machine(machine)
        rel = portable(m, out)
        say(f'placed on {machine} by the orchestrator: the probe runs there')
        rc = run(machine, ['{python}', '-c', code.replace('PROBE_OUT', rel)], collect=[str(out)], name='offload probe',
                 lease_s=120, poll_s=2)
    else:
        say('placed here by the orchestrator (no ORCH_MACHINE): the probe runs on this box')
        import subprocess
        rc = subprocess.call([sys.executable, '-c', code.replace('PROBE_OUT', str(out).replace('\\', '/'))])
    rep = out / 'probe.json'
    if rc == 0 and rep.exists():
        say(f'probe: {rep.read_text(encoding="utf-8")}')
        return 0
    say(f'probe failed (exit {rc})')
    return 1 if rc == 0 else rc


def main(argv=None):
    import argparse
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ['exec']:                          # exec <attempt.json>: the runner of a placed portable job
        if len(args) != 2:
            say('usage: offload.py exec <attempt.json>')
            return 2
        return exec_attempt(args[1])
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--live', help='--selftest: also run real commands on this machine')
    p.add_argument('--probe', action='store_true', help='run as an offloadable orchestrator job: a CUDA matmul where '
                                                        'the orchestrator placed it, the report brought back')
    a = p.parse_args(argv)
    if a.selftest:
        return selftest(a.live)
    if a.probe:
        return probe()
    p.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
