"""Run a command in a matching ScrollFiesta checkout on a configured Linux SSH worker.

    python scripts/orchestrator/remote_job.py --machine worker --push input --pull result -- {python} job.py
    python scripts/orchestrator/remote_job.py --attach JOB

The controller transfers the declared data, relays logs, forwards a stop request and returns the
remote exit code. A lease stops an orphaned worker. Reattaching resumes log and output collection.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
MACHINES = ROOT / 'configs' / 'machines.json'
JOBS_ROOT = 'output/remote_jobs'
RUNNER = 'scripts/orchestrator/remote_run.sh'
STATUS = 'scripts/orchestrator/remote_status.py'
ATTACH_TAIL = 65536             # --attach relays the log from this many bytes before its end (context for the dashboard)
LAST_JOB = None                 # the repo-relative job folder of the latest run() in this process (for callers)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def say(msg):
    print(f'[remote_job {datetime.datetime.now():%H:%M:%S}] {msg}', flush=True)


def checked_bin_dir(name, directory):
    if not isinstance(directory, str) or not directory or ':' in directory or '\0' in directory:
        raise SystemExit(f'machines.{name}.bin_dir must be one nonempty POSIX directory for PATH')
    return directory


def machine(name, path=None):
    if path is None:
        local = MACHINES.with_name('machines.local.json')
        path = local if local.is_file() else MACHINES
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))['machines']
    if name not in cfg:
        raise SystemExit(f'unknown machine {name!r}; configs/machines.json has {sorted(cfg)}')
    if name in ('.', '..') or not re.fullmatch(r'[A-Za-z0-9._-]+', name):
        raise SystemExit(f'invalid worker name {name!r}')
    m = dict(cfg[name], name=name)
    if str(m.get('ssh', '')).startswith('-'):
        raise SystemExit(f'invalid SSH alias for {name!r}')
    m.setdefault('python', 'python3')
    if 'bin_dir' in m:
        checked_bin_dir(name, m['bin_dir'])
    for k in ('ssh', 'root', 'slot'):
        if not m.get(k):
            raise SystemExit(f'configs/machines.json: machine {name!r} has no {k!r}')
    return m


def tool(name, m=None):
    client = (m or {}).get(name + '_client') or name
    found = shutil.which(client)
    if not found:
        raise SystemExit(f'cannot find {name} client {client!r}')
    return found


def shell_path(path):
    """A remote path is absolute or relative to the SSH user's home."""
    return shlex.quote(path) if path.startswith('/') else '"$HOME"/' + shlex.quote(path)


def ssh(m, script, timeout=120):
    """Run a bash script on the machine; (returncode, stdout bytes, stderr text).  BatchMode: never a prompt."""
    encoded = script.encode('utf-8')
    # Git SSH truncated a measured 8,650-character command. Long scripts travel
    # over stdin instead; -n would discard that script and must not be present.
    streamed = len(encoded) >= 7000
    argv = [tool('ssh', m), *([] if streamed else ['-n']), '-o', 'BatchMode=yes',
            '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
            '-o', 'ServerAliveCountMax=4', m['ssh'], 'bash -s' if streamed else script]
    try:
        r = subprocess.run(argv, input=encoded if streamed else None, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, b'', f'ssh timed out after {timeout} s'
    return r.returncode, r.stdout, r.stderr.decode('utf-8', 'replace')


def mirror_roots(m):
    """(local folder, remote folder under the remote home) of the repo and of the machine's other mirror roots
    (configs/machines.json "mirrors", e.g. {"D:/vesuvius": "vesuvius"}: the region jobs of the 10-10 data layout live
    outside the repo; 2026-10-12)."""
    return [(os.path.abspath(str(ROOT)), m['root'])] + [(os.path.abspath(k), v) for k, v in (m.get('mirrors') or {}).items()]


def locate(m, path):
    """A local path (absolute, or repo-relative) -> ((local base, remote base), the path relative to that base, with
    its case kept: the machine's file system is case-sensitive). Anything outside the repo and the mirror roots
    cannot reach the machine."""
    a = os.path.abspath(str(path if Path(path).is_absolute() else ROOT / path))
    for base, remote in sorted(mirror_roots(m), key=lambda r: -len(r[0])):     # the most specific root wins
        nb, na = os.path.normcase(base).rstrip('\\/'), os.path.normcase(a)
        if na == nb or na.startswith(nb + os.sep):
            return (base, remote), a[len(nb):].lstrip('\\/').replace('\\', '/')
    raise SystemExit(f'{a} is outside the repo and the mirror roots of {m["name"]} '
                     f'({", ".join(b for b, _ in mirror_roots(m))}): it cannot reach that machine')


def remote_path(m, path):
    """A local path as the machine's command sees it: relative to the repo mirror, its working directory; a mirror
    root's path through ../ (all mirror roots live under the remote home)."""
    (base, remote), rel = locate(m, path)
    if base == mirror_roots(m)[0][0]:
        return rel or '.'
    import posixpath
    # A relative root is anchored at the remote home. Absolute mirrors can be used directly.
    if remote.startswith('/'):
        return posixpath.join(remote, rel) if rel else remote
    if m['root'].startswith('/'):
        raise SystemExit('a mirror for an absolute checkout root also needs an absolute remote path')
    return posixpath.relpath(posixpath.join(remote, rel), m['root'])


def by_base(m, paths):
    """{(local base, remote base): [relative paths]} in the order given."""
    groups = {}
    for p in paths:
        base, rel = locate(m, p)
        groups.setdefault(base, []).append(rel)
    return groups


def sync_paths(m, verb, paths, list_dir=None):
    for base, rels in by_base(m, paths).items():
        rc = sync(m, 'push' if verb == 'push-list' else verb, *rels, base=base)
        if rc:
            return rc
    return 0


def sync(m, verb, *paths, base=None):
    """Copy selected files or directories. The worker already has the application and model."""
    local, remote = base or (str(ROOT), m['root'])
    ssh_bin = tool('ssh', m)
    scp = m.get('scp_client') or str(Path(ssh_bin).with_name('scp' + Path(ssh_bin).suffix))
    for path in paths:
        relative = PurePosixPath(path)
        if not path or relative.is_absolute() or '..' in relative.parts or relative == PurePosixPath('.'):
            raise ValueError(f'expected a file or directory under its mirror root, got {path!r}')
        parent = str(PurePosixPath(remote) / relative.parent)
        opts = [scp, '-S', ssh_bin, '-o', 'BatchMode=yes', '-p', '-r']
        if verb == 'push':
            rc, _, err = ssh(m, 'mkdir -p -- ' + shell_path(parent))
            if rc:
                say(err)
                return rc
            args = ['./' + relative.as_posix(), m['ssh'] + ':' + parent + '/']
        elif verb == 'pull':
            (Path(local) / relative.parent).mkdir(parents=True, exist_ok=True)
            args = [m['ssh'] + ':' + str(PurePosixPath(remote) / relative), './' + str(relative.parent)]
        else:
            raise ValueError(f'unknown transfer {verb!r}')
        rc = subprocess.call(opts + args, cwd=local)
        if rc:
            return rc
    return 0


def command_script(m, argv, env, job, created):
    """cmd.sh: cd to the mirror root, export the machine's env and --env, exec the command ({python}, {python:NAME}
    from the machine's pythons, {root}, and {bin} for its compiled tools directory)."""
    fill = {'{python}': m['python']}
    fill.update({f'{{python:{k}}}': v for k, v in (m.get('pythons') or {}).items()})
    directory = m.get('bin_dir')
    paths = {'{root}': '"$PWD"'}
    if directory:
        paths['{bin}'] = ('' if directory.startswith('/') else '"$PWD"/') + shlex.quote(directory)

    def arg(a):
        for k, v in fill.items():
            a = a.replace(k, v)
        if '{python' in a:
            raise SystemExit(f'unknown interpreter in {a!r}: the machine has {sorted(fill)}')
        if '{bin}' in a and not directory:
            raise SystemExit('{bin} requires bin_dir in the worker configuration')
        return ''.join(paths.get(part, shlex.quote(part)) for part in re.split(r'(\{root\}|\{bin\})', a) if part) or "''"

    lines = ['#!/usr/bin/env bash', f'# remote_job {job}, {created}',
             f'cd {shell_path(m["root"])} || exit 97']
    for k, v in env.items():
        if not k.replace('_', 'a').isalnum() or k[0].isdigit():
            raise SystemExit(f'bad environment name {k!r}')
        lines.append(f'export {k}={shlex.quote(str(v))}')
    if directory:
        lines.append('export PATH=' + paths['{bin}'] + '${PATH:+":$PATH"}')
    lines.append('exec ' + ' '.join(arg(a) for a in argv))
    return '\n'.join(lines) + '\n'


def supersede(m, jobs_root, orch_id, wait_s=300, poll_s=5):
    """A later attempt of an orchestrator job must never run beside an earlier one on the machine.  After a reboot of
    this box the earlier remote job runs on until its lease expires (lease_s: 43200 s since 2026-11-21, was 1800 s), longer than the orchestrator's
    recovery hold (600 s), so a requeue (on_reboot requeue, or by hand) could start a second copy writing the same
    outputs (2026-10-12: job 6107, a training chain that resumes from its own checkpoints).  Every earlier attempt of
    this job id (<jobs_root>/<machine>_j<id>_*) without an exit record whose process still lives is asked to stop (its
    stop file: the runner TERMs its group, KILLs after 30 s) and waited for; one with a dead process (the machine went
    down with it) is only reported.  Returns the folders stopped; refuses to start when one does not stop in wait_s."""
    if not orch_id:
        return []
    prefix = shlex.quote(f'{jobs_root}/{m["name"]}_j{orch_id}_')
    alive = f'python3 {STATUS} --is-active "$d"'
    rc, out, err = ssh(m, f'cd {shell_path(m["root"])} 2>/dev/null || exit 0; for d in {prefix}*; do [ -d "$d" ] || continue; '
                          f'if {alive}; then touch "$d/stop"; echo "LIVE $d"; '
                          f'else echo "DEAD $d"; fi; done', timeout=60)
    if rc != 0:
        raise SystemExit(f'cannot check {m["name"]} for earlier attempts of job {orch_id} (ssh {rc}: {err.strip()[:200]}); '
                         'not starting a possible second copy')
    rows = [ln.split(' ', 1) for ln in out.decode('utf-8', 'replace').splitlines() if ' ' in ln]
    for _, d in (r for r in rows if r[0] == 'DEAD'):
        say(f'earlier attempt {d}: no active remote process')
    live = [d for kind, d in rows if kind == 'LIVE']
    if not live:
        return []
    say(f'stopping {len(live)} earlier attempt(s) of job {orch_id} still running on {m["name"]}: {" ".join(live)}')
    deadline, left = time.monotonic() + wait_s, live
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        probe = ' '.join(f'd={shlex.quote(d)}; if {alive}; then echo "$d"; fi;' for d in left)
        rc, out, _ = ssh(m, f'cd {shell_path(m["root"])} && {probe}', timeout=60)
        if rc == 0:
            left = out.decode('utf-8', 'replace').split()
            if not left:
                say(f'earlier attempt(s) stopped: {" ".join(live)}')
                return live
    raise SystemExit(f'earlier attempt(s) of job {orch_id} still run on {m["name"]} after {wait_s} s: {left}; '
                     'not starting a second copy (stop them, then requeue)')


def consume_stop(path):
    """Remove the stop file: after it was acted on, and at the start of an attempt -- one there already is left from an
    earlier attempt (the orchestrator never deletes a stop file, and on a saturated disk its touch lands minutes late:
    2026-10-12, job 6107's touch waited 7+ min in the writer queue, so a requeue would have stopped at once).
    True when one was there."""
    if not path:
        return False
    try:
        Path(path).unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError as e:
        say(f'could not remove the stop file {path}: {e}')
        return False


def split_poll(out, marker):
    """One poll's stdout -> (new log bytes, exit record or None).  The script prints the log tail, then a newline and
    the job's random marker, then exit.json if it exists."""
    tag = b'\n' + marker.encode()
    i = out.rfind(tag)
    if i < 0:
        return None, None                                # a garbled reply: poll again
    tail = out[i + len(tag):].strip()
    try:
        doc = json.loads(tail) if tail else None
    except ValueError:
        return None, None
    if doc is not None and not isinstance(doc, dict):
        return None, None
    return out[:i], doc


def completion(doc, absent_since, current, grace=30):
    """Require sustained process absence: a quick exit can precede its receipt.

    A lost exit code is reported as controller I/O failure (74), never success.
    This path does not need any writes on the exhausted remote filesystem.
    """
    if doc and type(doc.get('exit')) is int and 0 <= doc['exit'] <= 255 and isinstance(doc.get('reason'), str):
        return doc, None
    if not doc or doc.get('state') != 'absent':
        return None, None
    absent_since = current if absent_since is None else absent_since
    if current - absent_since >= grace:
        return dict(exit=74, reason='lost_exit_record', detail=doc.get('detail'),
                    remote_exit_unknown=True, ended=now()), absent_since
    return None, absent_since


def run(a, m=None, prepare=None, fetch=None):
    """One remote job; m: the machine entry (default: configs/machines.json's a.machine). The command gets its job folder
    as REMOTE_JOB_DIR (repo-relative): what it leaves there comes back with the folder at its end (2026-11-03,
    scripts/orchestrator/offload.py collects outputs that way, never through this box's junctions). prepare(local job
    folder, its repo-relative path), when given, runs after the folder is written and before it is pushed (offload.py
    writes the manifest of its exact inputs there). fetch(repo-relative job folder), when given, brings the folder back at
    the end for a streamed collection (offload.py uses tar over SSH)."""
    m = m or machine(a.machine)
    superseded = supersede(m, a.jobs_root, os.environ.get('ORCH_JOB_ID'))
    stale_stop = consume_stop(a.stop_file)
    if stale_stop:
        say(f'removed a stop file left from before this attempt: {a.stop_file}')
    lease = int(a.lease or m.get('lease_s') or 1800)
    min_free_gb = getattr(a, 'min_free_gb', 0)
    if min_free_gb < 0:
        raise SystemExit('--min-free-gb must be nonnegative')
    env = dict(m.get('env') or {})
    if m.get('gpus'):
        index = str(m['gpus'][0].get('index', 0))
        env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        env.setdefault('CUDA_VISIBLE_DEVICES', index)
        env.setdefault('RV2A_GPU', env['CUDA_VISIBLE_DEVICES'])
    for kv in a.env:
        k, _, v = kv.partition('=')
        env[k] = v
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    job = f'{m["name"]}_{("j" + os.environ["ORCH_JOB_ID"]) if os.environ.get("ORCH_JOB_ID") else "adhoc"}_{stamp}_{uuid.uuid4().hex[:8]}'
    rel = str(PurePosixPath(a.jobs_root) / job)
    global LAST_JOB
    LAST_JOB = rel
    local = ROOT / rel
    local.mkdir(parents=True, exist_ok=False)
    created = now()
    argv = list(a.command)
    if argv and argv[0] == '--':
        argv = argv[1:]
    if not argv:
        raise SystemExit('no command (after --)')
    env['REMOTE_JOB_DIR'] = rel                     # the job's own folder, pulled back at its end (run's docstring)
    (local / 'cmd.sh').write_bytes(command_script(m, argv, env, job, created).encode())
    record = dict(job=job, machine=m['name'], ssh=m['ssh'], root=m['root'], command=argv, env=env, lease_s=lease,
                  push=a.push, push_list=a.push_list, pull=a.pull, code=False, name=a.name, created=created,
                  orch_job_id=os.environ.get('ORCH_JOB_ID'), orch_attempt=os.environ.get('ORCH_ATTEMPT'),
                  superseded=superseded, stale_stop_removed=stale_stop, min_free_gb=min_free_gb)
    if m.get('bin_dir'):
        record['bin_dir'] = m['bin_dir']
    (local / 'remote_job.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    if prepare is not None:
        prepare(local, rel)
    say(f'{job}: {" ".join(argv)[:300]}')
    print(f'[orch] stage remote: {m["name"]} ({m["ssh"]}) {job}', flush=True)
    t0 = time.monotonic()
    if a.push and sync_paths(m, 'push', a.push):
        raise SystemExit('input push failed')
    if a.push_list:
        lines = [ln.strip() for ln in Path(a.push_list).read_text(encoding='utf-8').splitlines() if ln.strip()]
        if sync_paths(m, 'push-list', lines, list_dir=local):
            raise SystemExit('input push-list failed')
    if sync(m, 'push', rel):
        raise SystemExit('job folder push failed')
    rc, out, err = ssh(m, f'cd {shell_path(m["root"])} && {{ setsid nohup bash {RUNNER} {shlex.quote(rel)} {lease} {min_free_gb} '
                          f'> {shlex.quote(rel)}/runner.log 2>&1 < /dev/null & }} && echo STARTED')
    if rc or b'STARTED' not in out:
        raise SystemExit(f'remote start failed ({rc}): {err.strip()[:500]}')
    say(f'started on {m["name"]} (lease {lease} s); sync took {time.monotonic() - t0:.0f} s')
    print(f'[orch] status running on {m["name"]}', flush=True)
    return follow(a, m, rel, local, record, lease, t0, fetch=fetch)


def attach(a, m=None):
    """--attach JOB: take over a job that an earlier controller started and that may still run (2026-10-28: a reboot of
    this box killed the controllers of two remote jobs hours into their rounds; a requeue supersedes -- stops -- the
    earlier attempt, and without a controller the lease stops it after lease_s).  JOB is its folder under --jobs-root;
    its local remote_job.json gives the machine, the lease and the pulls.  Nothing is synced or started: the log is
    relayed from its last ATTACH_TAIL bytes, the lease renewed and the stop file forwarded; on exit the record's
    outputs and the job folder are pulled back and the remote exit code returned, as by the controller that started
    it.  A job that ended meanwhile is collected the same way."""
    argv = list(a.command)
    if argv and argv[0] == '--':
        argv = argv[1:]
    if not a.attach or PurePosixPath(a.attach.replace('\\', '/')).name != a.attach or a.attach in ('.', '..'):
        raise SystemExit(f'--attach takes a job folder name under --jobs-root (e.g. worker_j27394_20261028T210413Z), '
                         f'not {a.attach!r}')
    if argv or a.push or a.push_list or a.pull or a.env or a.lease or a.min_free_gb:
        raise SystemExit('--attach takes no command, push, pull, env, lease or disk reserve: the job already has its own')
    rel = str(PurePosixPath(a.jobs_root) / a.attach)
    local = ROOT / rel
    try:
        record = json.loads((local / 'remote_job.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'--attach {a.attach}: no readable remote_job.json in {local} ({e})')
    if 'remote_exit' in record:
        raise SystemExit(f'--attach {a.attach}: already collected (remote exit {record["remote_exit"].get("exit")}, '
                         f'{record["remote_exit"].get("reason")})')
    if a.machine and a.machine != record.get('machine'):
        raise SystemExit(f'--attach {a.attach}: it runs on {record.get("machine")}, not {a.machine}')
    m = m or machine(record['machine'])
    if sync(m, 'push', STATUS):                     # the poll reads the exit record with it; the runner already runs
        raise SystemExit('remote control sync failed')
    q = shlex.quote(rel)
    rc, out, err = ssh(m, f'cd {shell_path(m["root"])} || exit 97; test -d {q} || exit 96; '
                          f'stat -c %s {q}/log 2>/dev/null || echo 0')
    if rc == 96:
        raise SystemExit(f'--attach {a.attach}: no such job folder on {m["name"]}')
    if rc:
        raise SystemExit(f'--attach {a.attach}: cannot read it on {m["name"]} (ssh {rc}: {err.strip()[:200]})')
    try:
        size = int(out.split()[-1])
    except (ValueError, IndexError):
        raise SystemExit(f'--attach {a.attach}: unreadable log size {out[-200:]!r}')
    off = max(0, size - ATTACH_TAIL)
    stale_stop = consume_stop(a.stop_file)
    if stale_stop:
        say(f'removed a stop file left from before this attempt: {a.stop_file}')
    record.setdefault('attached', []).append(dict(at=now(), orch_job_id=os.environ.get('ORCH_JOB_ID'),
                                                  orch_attempt=os.environ.get('ORCH_ATTEMPT'), log_bytes=size,
                                                  relayed_from=off, stale_stop_removed=stale_stop))
    (local / 'remote_job.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    global LAST_JOB
    LAST_JOB = rel
    say(f'attached to {a.attach} on {m["name"]}: relaying its log from byte {off} of {size}')
    print(f'[orch] stage remote: {m["name"]} ({m["ssh"]}) {a.attach} (attached)', flush=True)
    print(f'[orch] status running on {m["name"]} (attached)', flush=True)
    try:                                            # the job's whole run, as its own controller would have counted it
        began = datetime.datetime.fromisoformat(record['created'])
        t0 = time.monotonic() - max(0.0, (datetime.datetime.now(datetime.timezone.utc) - began).total_seconds())
    except (KeyError, TypeError, ValueError):
        t0 = time.monotonic()
    return follow(a, m, rel, local, record, int(record.get('lease_s') or m.get('lease_s') or 1800), t0, off)


def follow(a, m, rel, local, record, lease, t0, off=0, fetch=None):
    """Follow a started job until it ends -- each poll ONE ssh call: renew its lease, relay its log from byte off,
    forward the stop file, read its exit record -- then pull the record's outputs and the job folder back, finish
    remote_job.json and return the exit code for the orchestrator (75: the machine stayed unreachable)."""
    marker = f'@@remote_job_{uuid.uuid4().hex}@@'
    stop_sent, last_contact, backoff, done = False, time.monotonic(), a.poll, None
    absent_since, partial = None, off > 0              # an attach starts mid-line: relay from the next whole line
    while done is None:
        time.sleep(backoff)
        stop = a.stop_file and Path(a.stop_file).exists() and not stop_sent
        qrel = shlex.quote(rel)
        script = (f'cd {shell_path(m["root"])} || exit 97; '
                  f'{"touch " + qrel + "/stop; " if stop else ""}touch {qrel}/lease; '
                  f'[ -f {qrel}/log ] && tail -c +{off + 1} {qrel}/log; printf "\\n{marker}"; '
                  f'python3 {STATUS} {qrel}')
        rc, out, err = ssh(m, script)
        if rc != 0:
            silent = time.monotonic() - last_contact
            say(f'ssh failed ({rc}: {err.strip()[:200]}); no contact for {silent:.0f} s')
            if silent > a.unreachable:
                say(f'unreachable for {silent:.0f} s > {a.unreachable} s: giving up; the remote job stops itself '
                    f'when its lease ({lease} s) runs out')
                return 75
            backoff = min(60, backoff * 2)
            continue
        new, exit_doc = split_poll(out, marker)
        if new is None:
            if time.monotonic() - last_contact > a.unreachable:
                say('remote status protocol unreadable beyond unreachable timeout')
                return 75
            continue
        last_contact, backoff = time.monotonic(), a.poll
        if stop:
            stop_sent = True
            consume_stop(a.stop_file)
            say('stop file seen: the remote job was asked to stop')
        if new:
            off += len(new)
            if partial:
                i = new.find(b'\n')
                new, partial = (new[i + 1:], False) if i >= 0 else (b'', True)
            if new:
                sys.stdout.buffer.write(new)
                sys.stdout.flush()
        done, absent_since = completion(exit_doc, absent_since, time.monotonic())
    say(f'remote exit {done["exit"]} ({done["reason"]}) after {time.monotonic() - t0:.0f} s')
    pulled = {p: sync_paths(m, 'pull', [p]) for p in record.get('pull') or []}
    print(f'[orch] status Collecting completed outputs from {m["name"]}', flush=True)
    if fetch is not None:
        pulled[rel] = fetch(rel) or 0
    else:
        pulled[rel] = sync(m, 'pull', rel)
    record.update(ended=now(), seconds=round(time.monotonic() - t0, 1), remote_exit=done, pulled=pulled)
    (local / 'remote_job.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    if any(pulled.values()):
        say(f'pull failed for {[p for p, r in pulled.items() if r]}')
    rc = int(done['exit'])
    if rc == 0 and (done['reason'] != 'exited' or any(pulled.values())):
        rc = 1
    print(f'[orch] status {m["name"]}: exit {done["exit"]} ({done["reason"]})', flush=True)
    return rc


# ----------------------------------------------------------------------------------------------------- selftest
def selftest(live=None):
    """Offline: cmd.sh quoting and placeholders, the poll-reply split, configs/machines.json.  --live MACHINE: real
    jobs there -- exit code and log relayed, an output pulled back, a stop file honoured, an orphaned job stopped by
    its lease.  Scratch only under <repo>/selftest (both sides), removed after a pass."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as S
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)
            print(f'FAIL {what}', flush=True)

    m = dict(name='t', ssh='t', root='vesuvius-c', python='python/.venv/bin/python', sync='x',
             pythons=dict(crossres='crossres_pred/.venv/bin/python'))
    # Preserve literal UTF-8 script bytes across the Windows command-size
    # boundary, without discarding stdin or altering SSH authentication.
    from unittest.mock import patch
    worker = dict(m, root='/srv/scroll work', ssh='lab-box')
    check("cd '/srv/scroll work' || exit 97" in command_script(worker, ['{python}', '--version'], {}, 'j', 'now'),
          'absolute worker root with spaces')
    for directory, quoted in (('compiled tools/$slot', '"$PWD"/\'compiled tools/$slot\''),
                              ('/opt/tools {bin}', "'/opt/tools {bin}'")):
        script = command_script(dict(worker, bin_dir=directory), ['{bin}/reader', '--path={bin}/a b'],
                                {'PATH': '/usr/bin'}, 'j', 'now')
        check('export PATH=/usr/bin\nexport PATH=' + quoted + '${PATH:+":$PATH"}' in script,
              'the worker tools precede the job PATH')
        check('exec ' + quoted + '/reader --path=' + quoted + "'/a b'" in script,
              'explicit tool paths remain one argument with literal spaces and shell characters')
    check('export PATH=' not in command_script(m, ['{python}'], {}, 'j', 'now'), 'legacy workers inherit PATH')
    try:
        command_script(m, ['{bin}/reader'], {}, 'j', 'now')
        check(False, 'an explicit tool path requires bin_dir')
    except SystemExit as e:
        check('bin_dir' in str(e), 'missing bin_dir diagnostic')
    with patch.object(sys.modules[__name__], 'tool', return_value='/opt/ssh'), \
         patch.object(sys.modules[__name__], 'ssh', return_value=(0, b'', '')) as prepare_dir, \
         patch.object(subprocess, 'call', return_value=0) as copy:
        check(sync(worker, 'push', 'input data/file.txt') == 0, 'push a declared input')
        check(prepare_dir.call_args.args[1] == "mkdir -p -- '/srv/scroll work/input data'", 'quote remote parent')
        check(copy.call_args.args[0][-2:] == ['./input data/file.txt', 'lab-box:/srv/scroll work/input data/'],
              'SCP receives the input and SSH destination as separate arguments')
    reply = subprocess.CompletedProcess([], 7, b'out', b'err')
    for script, streamed in (('x' * 6999, False), ('x' * 7000, True), ('\u03b1' * 3500, True)):
        with patch.object(subprocess, 'run', return_value=reply) as run:
            check(ssh(m, script, timeout=17) == (7, b'out', 'err'), 'SSH result contract')
            argv = run.call_args.args[0]
            options = run.call_args.kwargs
            check(('-n' not in argv) == streamed and argv[-2] == m['ssh'], 'SSH stdin and host contract')
            check(argv[-1] == ('bash -s' if streamed else script), 'long SSH script uses a short command')
            check(options['input'] == (script.encode('utf-8') if streamed else None), 'SSH script bytes preserved')
            check('BatchMode=yes' in argv and options['timeout'] == 17, 'SSH unattended timeout preserved')
    check('exec crossres_pred/.venv/bin/python x.py' in command_script(m, ['{python:crossres}', 'x.py'], {}, 'j', 'now'),
          '{python:NAME} names one of the machine\'s venvs')
    try:
        command_script(m, ['{python:nope}'], {}, 'j', 'now')
        check(False, 'an unknown {python:NAME} is refused')
    except SystemExit:
        pass
    s = command_script(m, ['{python}', '-c', 'print("a b $HOME")', '--out={root}/o x'], {'A_B': "it's"}, 'j', 'now')
    check("export A_B='it'\"'\"'s'" in s, f'env quoting {s}')
    check('exec python/.venv/bin/python -c \'print("a b $HOME")\'' in s, f'arg quoting {s}')
    check('--out="$PWD"\'/o x\'' in s, f'{{root}} inside an argument {s}')
    try:
        command_script(m, ['x'], {'BAD-NAME': '1'}, 'j', 'now')
        check(False, 'a bad env name is refused')
    except SystemExit:
        pass
    mk = '@@remote_job_x@@'
    check(split_poll(b'line 1\npart' + b'\n' + mk.encode(), mk) == (b'line 1\npart', None), 'poll split, running')
    check(split_poll(b'\n' + mk.encode() + b'{"exit": 3, "reason": "exited"}\n', mk) == (b'', dict(exit=3, reason='exited')),
          'poll split, exited')
    check(split_poll(b'garbled', mk) == (None, None), 'poll split, garbled')
    check(split_poll(b'\n' + mk.encode() + b'{"exit":', mk) == (None, None), 'poll split, truncated receipt')
    check(split_poll(b'\n' + mk.encode() + b'[]', mk) == (None, None), 'poll split, wrong receipt type')
    absent = dict(state='absent', detail='empty exit record')
    check(completion(absent, None, 10) == (None, 10), 'absence starts a grace period')
    check(completion(absent, 10, 39) == (None, 10), 'receipt publication race gets time to finish')
    lost, _ = completion(absent, 10, 40)
    check(lost['exit'] == 74 and lost['remote_exit_unknown'], 'dead process without receipt fails, never succeeds')
    check(completion(dict(state='running'), 10, 40) == (None, None), 'a live process clears absence')
    completed = dict(exit=3, reason='exited')
    check(completion(completed, 10, 20) == (completed, None), 'valid late receipt wins during grace period')
    with S.scratch('remote_registry') as d:
        config = d / 'machines.json'
        config.write_text(json.dumps({'machines': {'test-worker': {'ssh': 'box', 'slot': 'jobs', 'root': 'a b'}}}))
        worker = machine('test-worker', config)
        check(worker['python'] == 'python3' and worker['ssh'] == 'box', 'read a user-defined SSH worker')
        for bad in (None, '', ['/bin'], '/one:/two', 'invalid\0path'):
            config.write_text(json.dumps({'machines': {'test-worker': dict(worker, bin_dir=bad)}}))
            try:
                machine('test-worker', config)
                check(False, f'invalid bin_dir {bad!r} accepted')
            except SystemExit as e:
                check('test-worker.bin_dir' in str(e), 'invalid bin_dir names the field')
    examples = ROOT / 'configs/examples/machines.json'
    check(machine('worker', examples)['bin_dir'] == 'install/bin' and
          machine('gpu-worker', examples)['bin_dir'] == '/opt/scrollfiesta/bin', 'example worker tool locations')
    # mirror roots: a repo path stays relative to the repo mirror; a mirror root's path keeps its case and goes through
    # ../; anything else is refused
    ext = os.path.abspath(str(ROOT.parent / 'Ext_Mirror'))
    mt = dict(m, mirrors={ext: 'ext-mirror'})
    check(locate(mt, 'output/x/y.tif') == ((os.path.abspath(str(ROOT)), 'vesuvius-c'), 'output/x/y.tif') and
          remote_path(mt, ROOT / 'output' / 'x') == 'output/x', 'a repo path')
    check(remote_path(mt, ext + os.sep + 'Scrolls' + os.sep + 'PHerc0846A') == '../ext-mirror/Scrolls/PHerc0846A' and
          remote_path(mt, ext) == '../ext-mirror', 'a mirror root path, case kept')
    check(remote_path(dict(mt, root='a/b'), ext + '/x') == '../../ext-mirror/x', 'a nested repo mirror climbs further')
    try:
        locate(mt, os.path.abspath(str(ROOT.parent / 'elsewhere' / 'x')))
        check(False, 'a path outside the repo and the mirror roots is refused')
    except SystemExit:
        pass
    g = by_base(mt, ['output/a', ext + '/b', 'output/c'])
    check(list(g.values()) == [['output/a', 'output/c'], ['b']], f'paths grouped by base ({g})')
    # an orchestrator job on a machine: --machine and --stop-file come from it; a different machine is refused
    a = from_orchestrator(parser().parse_args(['--', 'x']), {'ORCH_MACHINE': 'worker', 'ORCH_STOP_FILE': 'D:/s/STOP'})
    check(a.machine == 'worker' and a.stop_file == 'D:/s/STOP', 'the machine and the stop file come from the orchestrator')
    a = from_orchestrator(parser().parse_args(['--machine', 'worker', '--stop-file', 'mine', '--', 'x']), {'ORCH_MACHINE': 'worker'})
    check(a.machine == 'worker' and a.stop_file == 'mine', 'given ones that agree are kept')
    try:
        from_orchestrator(parser().parse_args(['--machine', 'other', '--', 'x']), {'ORCH_MACHINE': 'worker'})
        check(False, 'a machine other than the admitted one is refused')
    except SystemExit:
        pass
    a = from_orchestrator(parser().parse_args(['--', 'x']), {})
    check(a.machine is None and a.stop_file is None, 'outside the orchestrator nothing is implied')
    # a stop file is consumed: after it was acted on, and when one is left from before an attempt
    with S.scratch('remote_job_stop') as d:
        f = d / 'STOP'
        f.write_text('stop')
        check(consume_stop(str(f)) and not f.exists(), 'a stop file is consumed')
        check(not consume_stop(str(f)) and not consume_stop(None), 'no stop file: nothing to consume')
    # --attach: a job folder name only, nothing of its own to run, push or pull; it reads the earlier controller's
    # record and refuses a job already collected or one on another machine (all before any ssh)
    for bad in (['--attach', 'a/b'], ['--attach', 'a\\b'], ['--attach', '..'], ['--attach', 'j', '--', 'x'],
                ['--attach', 'j', '--pull', 'o'], ['--attach', 'j', '--env', 'A=1'], ['--attach', 'j', '--lease', '9']):
        try:
            attach(parser().parse_args(bad), m)
            check(False, f'--attach refuses {bad}')
        except SystemExit:
            pass
    with S.scratch('remote_job_attach') as d:
        rel_root = d.relative_to(ROOT).as_posix()
        for name, rec, extra in (('none', None, []), ('done', dict(machine='t', remote_exit=dict(exit=0, reason='exited')), []),
                                 ('other', dict(machine='t'), ['--machine', 'worker'])):
            if rec is not None:
                (d / name).mkdir()
                (d / name / 'remote_job.json').write_text(json.dumps(rec), encoding='utf-8')
            try:
                attach(parser().parse_args(['--attach', name, '--jobs-root', rel_root, *extra]), m)
                check(False, f'--attach refuses a job {name}')
            except SystemExit:
                pass
    if live:
        with S.scratch('remote_job') as d:
            rel_root = d.relative_to(ROOT).as_posix()
            mm = machine(live)

            def job(cmd, *extra):
                ns = parser().parse_args(['--machine', live, '--jobs-root', rel_root, '--no-code', '--poll', '2',
                                          *extra, '--', *cmd])
                return run(ns)
            out = f'{rel_root}/pulled.txt'
            rc = job(['bash', '-c', f'echo hello from $(hostname); echo "[orch] status remote selftest"; '
                                    f'echo data > {out}; exit 3'], '--pull', out)
            check(rc == 3, f'exit code relayed ({rc})')
            check((ROOT / out).read_text().strip() == 'data', 'the --pull output came back')
            stop = d / 'STOP'
            import threading
            threading.Timer(8, lambda: stop.write_text('stop')).start()
            t = time.monotonic()
            rc = job(['bash', '-c', 'sleep 600'], '--stop-file', str(stop))
            check(rc != 0 and time.monotonic() - t < 120, f'the stop file stopped it ({rc}, {time.monotonic() - t:.0f} s)')
            jobs = sorted(p for p in d.iterdir() if p.is_dir())
            check(any(json.loads((p / 'remote_job.json').read_text())['remote_exit']['reason'] == 'stopped'
                      for p in jobs if (p / 'remote_job.json').exists() and 'remote_exit' in json.loads(
                          (p / 'remote_job.json').read_text())), 'the stopped job says so')
            # a mirror root (a folder outside the repo, e.g. D:/vesuvius): here a scratch folder mapped to its own
            # remote folder -- pushed, read and written by the command through ../, pulled back
            ext_local = d / 'ext'
            (ext_local / 'In').mkdir(parents=True)
            (ext_local / 'In' / 'a.txt').write_text('mirrored')
            (ext_local / 'Listed').mkdir()
            (ext_local / 'Listed' / 'c.txt').write_text('listed')
            (d / 'list.txt').write_text(str(ext_local / 'Listed' / 'c.txt') + '\n')     # a push-list line under a mirror
            ext_remote = f'vesuvius-c-selftest-ext-{os.getpid()}'
            if mm['root'].startswith('/'):
                ext_remote = str(PurePosixPath(mm['root']).parent / ext_remote)
            mx = dict(mm, mirrors={str(ext_local): ext_remote})
            out_dir = remote_path(mx, ext_local / 'Out')
            ns = parser().parse_args(['--machine', live, '--jobs-root', rel_root, '--no-code', '--poll', '2',
                                      '--push', str(ext_local / 'In'), '--push-list', str(d / 'list.txt'),
                                      '--pull', str(ext_local / 'Out'), '--',
                                      'bash', '-c', f'mkdir -p {out_dir} && '
                                      f'cp {remote_path(mx, ext_local / "In" / "a.txt")} {out_dir}/b.txt && '
                                      f'cp {remote_path(mx, ext_local / "Listed" / "c.txt")} {out_dir}/d.txt'])
            rc = run(ns, m=mx)
            check(rc == 0 and (ext_local / 'Out' / 'b.txt').read_text() == 'mirrored' and
                  (ext_local / 'Out' / 'd.txt').read_text() == 'listed',
                  f'a mirror root: pushed (--push and --push-list), used through ../ and pulled back ({rc})')
            ssh(mm, f'rm -rf -- {shell_path(ext_remote)}')                             # its remote folder, by exact path
            # --attach: jobs whose controller is gone (a reboot of this box), started here by hand with no controller
            # and a lease that outlives the wait, are followed and collected by a new one -- exit code, log relayed
            # from a whole line, the record's pull, the attach recorded; one that ended meanwhile is collected too
            for name, cmd in (('attach_live', f'echo early line; sleep 15; echo late line; '
                                              f'echo attached > {rel_root}/attached.txt; exit 5'),
                              ('attach_done', 'echo quick line; exit 0')):
                (d / name).mkdir()
                (d / name / 'cmd.sh').write_bytes(command_script(mm, ['bash', '-c', cmd], {}, name, now()).encode())
                (d / name / 'remote_job.json').write_text(json.dumps(dict(
                    job=name, machine=live, lease_s=300, created=now(),
                    pull=[f'{rel_root}/attached.txt'] if name == 'attach_live' else [])), encoding='utf-8')
                sync(mm, 'push', f'{rel_root}/{name}')
                ssh(mm, f'cd {shell_path(mm["root"])} && {{ setsid nohup bash {RUNNER} {rel_root}/{name} 300 '
                        f'> {rel_root}/{name}/runner.log 2>&1 < /dev/null & }}')
            time.sleep(8)                                           # attach_done has ended, attach_live sleeps on
            import contextlib
            import io
            for name, code, line in (('attach_live', 5, b'late line'), ('attach_done', 0, b'quick line')):
                buf = io.BytesIO()
                w = io.TextIOWrapper(buf, encoding='utf-8', write_through=True)
                with contextlib.redirect_stdout(w):
                    rc = main(['--attach', name, '--jobs-root', rel_root, '--poll', '2'])
                rec = json.loads((d / name / 'remote_job.json').read_text(encoding='utf-8'))
                check(rc == code and rec.get('remote_exit', {}).get('exit') == code and len(rec.get('attached', [])) == 1,
                      f'{name}: attached and collected, exit {code} ({rc}, {rec.get("remote_exit")})')
                check(line in buf.getvalue(), f'{name}: its log relayed ({buf.getvalue()[-300:]!r})')
            check((ROOT / rel_root / 'attached.txt').read_text().strip() == 'attached', "the record's pull came back")
            try:
                main(['--attach', 'attach_live', '--jobs-root', rel_root])
                check(False, 'a collected job is not attached again')
            except SystemExit:
                pass
            # an orphan: a lease of 15 s and a controller that never polls -> the runner stops it
            orphan = f'{rel_root}/orphan'
            (ROOT / orphan).mkdir()
            (ROOT / orphan / 'cmd.sh').write_bytes(b'exec sleep 600\n')      # LF: a CRLF line is `sleep 600\r`
            sync(mm, 'push', orphan)
            ssh(mm, f'cd {shell_path(mm["root"])} && {{ setsid nohup bash {RUNNER} {orphan} 15 > {orphan}/runner.log '
                    f'2>&1 < /dev/null & }}')
            time.sleep(60)
            _, o, _ = ssh(mm, f'cat {shell_path(mm["root"] + "/" + orphan + "/exit.json")} 2>/dev/null')
            check(b'lease_expired' in o, f'an orphaned job stops at lease expiry ({o!r})')
            # a requeue never runs beside its earlier attempt: a live "earlier attempt" of job 999999 is stopped by
            # supersede() (its stop file -> TERM) and waited for; one whose process is gone is only reported
            early = f'{rel_root}/{mm["name"]}_j999999_20000101T000000Z'
            (ROOT / early).mkdir()
            (ROOT / early / 'cmd.sh').write_bytes(b'exec sleep 600\n')
            sync(mm, 'push', early)
            ssh(mm, f'cd {shell_path(mm["root"])} && {{ setsid nohup bash {RUNNER} {early} 600 > {early}/runner.log '
                    f'2>&1 < /dev/null & }}')
            time.sleep(5)
            dead = f'{rel_root}/{mm["name"]}_j999999_20000101T000001Z'
            ssh(mm, f'cd {shell_path(mm["root"])} && mkdir -p {dead} && echo 4194303 > {dead}/pid')   # no exit, no process
            t = time.monotonic()
            got = supersede(mm, rel_root, '999999', wait_s=120, poll_s=2)
            check(got == [early] and time.monotonic() - t < 90, f'supersede stopped the live earlier attempt ({got})')
            _, o, _ = ssh(mm, f'cat {shell_path(mm["root"] + "/" + early + "/exit.json")} 2>/dev/null')
            check(b'stopped' in o, f'the earlier attempt says it was stopped ({o!r})')
            check(supersede(mm, rel_root, '999999') == [], 'nothing is left to supersede')
            check(supersede(mm, rel_root, None) == [], 'a job outside the orchestrator supersedes nothing')
            if fails:                                 # inside the scratch block: both sides kept for inspection
                raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
            ssh(mm, f'rm -rf -- {shell_path(mm["root"] + "/" + rel_root)}')         # the remote scratch, by its exact path
    if fails:
        raise AssertionError(f'{len(fails)} selftest failure(s): {fails}')
    print("remote_job selftest: PASS (cmd.sh quoting and placeholders, poll split, machines.json, the orchestrator's "
          "machine and stop file, --attach refusals" +
          (f'; live on {live}: exit code + log + pull, stop file, --attach to a live and an ended job, lease expiry, '
           'an earlier attempt superseded)' if live else ')'),
          flush=True)
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--machine')
    p.add_argument('--push', action='append', default=[], help='an input to push before the job (repo-relative, or under a mirror root)')
    p.add_argument('--push-list', help='a file of inputs to push, one per line (repo-relative, or under a mirror root)')
    p.add_argument('--pull', action='append', default=[], help='an output to pull after the job (repo-relative, or under a mirror root)')
    p.add_argument('--no-code', action='store_true', help=argparse.SUPPRESS)  # older job specifications
    p.add_argument('--env', action='append', default=[], help='K=V exported for the job (after the machine env)')
    p.add_argument('--lease', type=int, help="seconds a job outlives a silent controller (default: the machine's)")
    p.add_argument('--poll', type=float, default=10.0)
    p.add_argument('--min-free-gb', type=int, default=0,
                   help='remote filesystem reserve in GiB, checked before launch and every 5 seconds; 0 disables')
    p.add_argument('--unreachable', type=float, default=1500.0, help='give up after this long without contact')
    p.add_argument('--stop-file', help="the orchestrator's graceful stop file (orchestrator run --stop-file)")
    p.add_argument('--name', help='a label for the record')
    p.add_argument('--jobs-root', default=JOBS_ROOT)
    p.add_argument('--attach', help='follow and collect a job an earlier controller started (its folder under '
                                    '--jobs-root), e.g. after a reboot of this box; no command')
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--live', help='--selftest: also run real jobs on this machine')
    p.add_argument('command', nargs=argparse.REMAINDER)
    return p


def from_orchestrator(a, environ=None):
    """--machine and --stop-file default to what the orchestrator gives a job on another machine (ORCH_MACHINE,
    ORCH_STOP_FILE).  The machine it was admitted for -- by that machine's slot -- is the one it runs on: a different
    --machine is refused."""
    environ = os.environ if environ is None else environ
    admitted = environ.get('ORCH_MACHINE')
    if admitted and a.machine and a.machine != admitted:
        raise SystemExit(f'--machine {a.machine}, but the orchestrator admitted this job for {admitted} (by its slot): '
                         f'give the job resources.machine {a.machine}')
    a.machine = a.machine or admitted
    if not a.stop_file and environ.get('ORCH_STOP_FILE'):
        a.stop_file = environ['ORCH_STOP_FILE']
    return a


def main(argv=None):
    a = parser().parse_args(argv)
    if a.selftest:
        return selftest(a.live)
    a = from_orchestrator(a)
    if a.attach:
        return attach(a)
    if not a.machine:
        raise SystemExit('--machine is required (or run it as an orchestrator job with resources.machine)')
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
