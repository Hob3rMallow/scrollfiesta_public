"""Hand the heavy part of a job to the orchestrator as a child job and wait for it (vesuvius-c-70, 2026-11-03).

The caller stays a light local controller. It decides its inputs when it runs (the close-up ink step re-resolves its
models at every run), calls run() for the heavy part, and publishes what the child wrote after run() returns. Outputs of
a run elsewhere come back atomically per FILE, not per set, so a consumer that needs the whole set must wait for run().

A child gets a `place` block only when the caller passes portable=True. Then it may run on any machine the orchestrator
chooses. Until that path is qualified, callers pass portable=False, and the child runs here under the orchestrator's
normal admission, holding its own card. Job code never reads ORCH_MACHINE.

The protocol is docs/orchestrator.md's "Script clients", as fl_sweep.OrchJob does it:
- one submit_key, made before the first try, for every retry of the submit (a 503, or a reply that never came);
- a controller that runs again takes over its child that still waits or runs (the same name, found by its parent tag)
  instead of submitting another one; an earlier child that has finished is left as it is;
- the parent's stop (ORCH_STOP_FILE) stops the child: the child's stop file first, then a cancel after a grace (the
  orchestrator's own grace covers a remote run's TERM).
The child's log is mirrored into the caller's log file as it grows.

    python scripts/orchestrator/compute.py --selftest
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = ('succeeded', 'failed', 'cancelled', 'lost', 'blocked', 'interrupted')
LIVE = ('queued', 'held', 'starting', 'running', 'stopping')
# the orchestrator sets these for each job itself; a child never inherits its parent's (a controller's
# CUDA_VISIBLE_DEVICES is '' -- the child must get the card ITS admission picked)
RESERVED_ENV = ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'OMP_NUM_THREADS', 'VESUVIUS_THREADS', 'ORCH_JOB_ID',
                'ORCH_ATTEMPT', 'ORCH_URL', 'ORCH_STOP_FILE', 'ORCH_MACHINE')
STOP_GRACE_S = 60.0


def url():
    return os.environ.get('ORCH_URL') or 'http://127.0.0.1:8790'


def request(method, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else (b'' if method == 'POST' else None)
    req = urllib.request.Request(url() + path, data=data, method=method, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8', 'replace'))


# What "no card" looks like in this process. The orchestrator gives a card-less job CUDA_VISIBLE_DEVICES ''. Importing
# readerv2_annotate rewrites that to '-1': on Windows, assigning '' deletes the variable, and CUDA then sees every card
# (2026-10-13, job 6981). closeup_splice imports readerv2_annotate before cmd_ink calls controller(). Until 2026-11-04
# only '' counted, so every close-up ink step from 11-03 21:31 EST on took the inline path and ran its inference on the
# CPU: 5-12 h each instead of ~2 min (vesuvius-c-28's report; jobs 31504-32039).
NO_CARD = ('', '-1')


def controller():
    """True when this process is an orchestrator job admitted without a card (CUDA_VISIBLE_DEVICES '' as the orchestrator
    sets it, or '-1' after readerv2_annotate's import pin; see NO_CARD): its GPU work belongs in a child job. False
    outside the orchestrator, and for a job holding a card (it does the work itself)."""
    return bool(os.environ.get('ORCH_JOB_ID')) and os.environ.get('CUDA_VISIBLE_DEVICES') in NO_CARD


def own_env(env):
    """A child's own variables as the caller names them, without the reserved ones. A child does not inherit its
    parent's environment: the orchestrator starts it with its own plus these, so name every variable the work needs
    (e.g. the step's RV2A_GPU_FRACTION), not a whole os.environ copy."""
    return {str(k): str(v) for k, v in (env or {}).items() if k not in RESERVED_ENV}


def added_env(env):
    """What a full environment `env` sets beyond this process's own (a caller that built dict(os.environ, X=...))."""
    return {str(k): str(v) for k, v in (env or {}).items() if k not in RESERVED_ENV and os.environ.get(k) != str(v)}


class Child:
    """One heavy step as a child job of this orchestrator job, with poll() / wait() like Popen. Its exit code is 0 when
    the job succeeded, else its exit code (1 when it has none)."""

    def __init__(self, argv, *, name, owner, tags, resources, log, label, cwd=None, env=None, priority=None,
                 portable=False, place=None, submit_tries=30, retry_s=10.0):
        self.parent = os.environ.get('ORCH_JOB_ID') or ''
        self.attempt = os.environ.get('ORCH_ATTEMPT') or '0'
        self.parent_tag = f'compute-parent:{self.parent or "none"}'
        self.logp, self.off, self.src, self.code = Path(log), 0, None, None
        spec = dict(name=str(name), owner=str(owner), argv=[str(a) for a in argv], cwd=str(cwd or ROOT),
                    resources=dict(resources), mem_cap=False, tags=[str(t) for t in tags] + [self.parent_tag],
                    meta=dict(parent=self.parent, parent_attempt=self.attempt, label=str(label), log=str(self.logp)),
                    submit_key=f'compute:{self.parent or "none"}:{self.attempt}:{label}:{uuid.uuid4().hex}')
        if priority is not None:
            spec['priority'] = priority
        extra = own_env(env)
        if extra:
            spec['env'] = extra
        if portable:
            spec['place'] = dict(place or {})
        self.spec = spec
        self.id = self.live()
        taken = self.id is not None
        for k in range(submit_tries):
            if self.id:
                break
            try:
                self.id = int(request('POST', '/api/jobs', spec)['id'])
            except (OSError, ValueError, KeyError) as e:
                if k == submit_tries - 1:
                    raise RuntimeError(f'orchestrator submit failed: {e!r}')
                time.sleep(retry_s)
        self.note(f'{"took over" if taken else "submitted"} child job {self.id} ({name})')

    def note(self, text):
        self.logp.parent.mkdir(parents=True, exist_ok=True)
        with self.logp.open('a', encoding='utf-8') as f:
            f.write(f'[compute] {time.strftime("%H:%M:%S")} {text}\n')

    def live(self):
        """This parent's child of the same name that still waits or runs, or None (a controller that runs again takes
        it over instead of submitting another)."""
        import urllib.parse
        if not self.parent:
            return None
        try:
            jobs = request('GET', f'/api/jobs?tag={urllib.parse.quote(self.parent_tag)}&limit=200')
        except (OSError, ValueError):
            return None
        for j in jobs if isinstance(jobs, list) else []:
            if j.get('name') == self.spec['name'] and j.get('state') in LIVE:
                return int(j['id'])
        return None

    def _mirror(self, j):
        if not self.src and j.get('log_path'):
            self.src = Path(j['log_path'])
        if self.src and self.src.exists():
            with self.src.open('rb') as f:
                f.seek(self.off)
                data = f.read()
            if data:
                with self.logp.open('ab') as g:
                    g.write(data)
                self.off += len(data)

    def poll(self):
        if self.code is not None:
            return self.code
        try:
            j = request('GET', f'/api/jobs/{self.id}')
        except (OSError, ValueError):
            return None
        j = j.get('job', j) if isinstance(j, dict) else {}
        self._mirror(j)
        if j.get('state') in TERMINAL:
            self.code = 0 if j['state'] == 'succeeded' else (int(j.get('exit_code') or 0) or 1)
            self.note(f'child job {self.id} ended {j["state"]} (exit {j.get("exit_code")})')
        return self.code

    def stop(self, grace_s=None, poll_s=2.0):
        """The child stopped: its stop file, then a cancel when it has not ended within grace_s (STOP_GRACE_S)."""
        grace_s = STOP_GRACE_S if grace_s is None else grace_s
        self.note(f'stopping child job {self.id}')
        for path in (f'/api/jobs/{self.id}/stop', None):
            if path is None:
                try:
                    request('POST', f'/api/jobs/{self.id}/cancel')
                except (OSError, ValueError):
                    pass
                break
            try:
                request('POST', path)
            except (OSError, ValueError):
                pass
            t0 = time.time()
            while time.time() - t0 < grace_s:
                if self.poll() is not None:
                    return self.code
                time.sleep(poll_s)
        t0 = time.time()
        while self.poll() is None and time.time() - t0 < grace_s:
            time.sleep(poll_s)
        return self.code

    def wait(self, poll_s=5.0):
        stop = os.environ.get('ORCH_STOP_FILE')
        while self.poll() is None:
            if stop and os.path.exists(stop):
                self.stop()
                raise SystemExit(143)
            time.sleep(poll_s)
        return self.code


def run(argv, **kw):
    """The child's exit code, after it ended (see Child)."""
    poll_s = kw.pop('poll_s', 5.0)
    return Child(argv, **kw).wait(poll_s=poll_s)


# ---------------------------------------------------------------------------------------------------- selftest
def selftest():
    """Against a fake orchestrator: a submit retried on a 503 with one key; the child's own variables only; takeover of
    a live child by a controller that runs again; the log mirrored; the exit code; the parent's stop -> the child's stop
    file, then a cancel."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as S
    jobs, posts, fails = {}, [], []
    state = dict(busy=1, next=500)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            import urllib.parse
            u = urllib.parse.urlparse(self.path)
            if u.path == '/api/jobs':
                tag = urllib.parse.parse_qs(u.query).get('tag', [''])[0]
                return self.send(200, [dict(id=i, **{k: v for k, v in j.items() if k != 'spec'})
                                       for i, j in jobs.items() if tag in j['spec']['tags']])
            i = int(u.path.rsplit('/', 1)[1])
            j = jobs[i]
            return self.send(200, dict(job=dict(id=i, state=j['state'], exit_code=j.get('exit_code'),
                                                log_path=j['log_path'], name=j['spec']['name'])))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'null')
            posts.append((self.path, body))
            if self.path == '/api/jobs':
                if state['busy']:
                    state['busy'] -= 1
                    return self.send(503, dict(error='busy'))
                for i, j in jobs.items():
                    if j['spec']['submit_key'] == body['submit_key']:
                        return self.send(200, dict(id=i, duplicate=True))
                i = state['next']
                state['next'] += 1
                jobs[i] = dict(spec=body, state='queued', log_path=str(td / f'{i}.log'), name=body['name'])
                return self.send(201, dict(id=i))
            i = int(self.path.split('/')[3])
            jobs[i]['state'] = 'stopping' if self.path.endswith('/stop') else 'cancelled'
            return self.send(200, dict(ok=True))

    def check(c, m):
        if not c:
            fails.append(m)

    td = S.make('compute_selftest')
    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    saved = {k: os.environ.get(k) for k in ('ORCH_URL', 'ORCH_JOB_ID', 'ORCH_ATTEMPT', 'ORCH_STOP_FILE', 'CUDA_VISIBLE_DEVICES',
                                            'COMPUTE_SELFTEST_X')}
    try:
        os.environ.update(ORCH_URL=f'http://127.0.0.1:{srv.server_port}', ORCH_JOB_ID='77', ORCH_ATTEMPT='2',
                          CUDA_VISIBLE_DEVICES='', COMPUTE_SELFTEST_X='same')
        check(controller(), 'a card-less orchestrator job is a controller')
        log = td / 'step.log'
        kw = dict(name='[t] ink: inference', owner='annotator', tags=['closeup', 'cuT', 'ink-compute'],
                  resources=dict(mem_gb=24, threads=8, gpu='any'), log=log, label='ink', priority=9, retry_s=0.01,
                  env=dict(RV2A_GPU_FRACTION='0', CUDA_VISIBLE_DEVICES='', ORCH_JOB_ID='77'))
        c = Child(['python', 'x.py'], **kw)
        subs = [b for p, b in posts if p == '/api/jobs']
        check(len(subs) == 2 and subs[0]['submit_key'] == subs[1]['submit_key'], 'the 503 retry kept one submit_key')
        sp = jobs[c.id]['spec']
        check(sp['env'] == dict(RV2A_GPU_FRACTION='0'), f'the child carries its own variables, never the reserved ({sp.get("env")})')
        check(added_env(dict(os.environ, FL_SUBMISSION_CONFIG='c.json', COMPUTE_SELFTEST_X='same')) == dict(FL_SUBMISSION_CONFIG='c.json'),
              'added_env: what a full environment adds')
        check('compute-parent:77' in sp['tags'] and sp['priority'] == 9 and 'place' not in sp, 'tags / priority / no place')
        check(sp['meta']['parent'] == '77' and sp['meta']['parent_attempt'] == '2', 'the parent in meta')
        jobs[c.id]['state'] = 'running'
        Path(jobs[c.id]['log_path']).write_text('inference line 1\n', encoding='utf-8')
        check(c.poll() is None and 'inference line 1' in log.read_text(encoding='utf-8'), 'the log mirrored while it runs')
        c2 = Child(['python', 'x.py'], **kw)
        check(c2.id == c.id and len([b for p, b in posts if p == '/api/jobs']) == 2, 'a controller run again took over')
        jobs[c.id].update(state='succeeded', exit_code=0)
        check(c.wait(poll_s=0.01) == 0, 'succeeded -> 0')
        c3 = Child(['python', 'x.py'], **dict(kw, label='ink2'))
        jobs[c3.id].update(state='failed', exit_code=7)
        check(c3.wait(poll_s=0.01) == 7, 'failed -> its exit code')
        stopf = td / 'parent.stop'
        stopf.write_text('stop', encoding='utf-8')
        os.environ['ORCH_STOP_FILE'] = str(stopf)
        c4 = Child(['python', 'x.py'], **dict(kw, label='ink3'))
        jobs[c4.id]['state'] = 'running'
        globals()['STOP_GRACE_S'] = 0.05
        try:
            c4.wait(poll_s=0.01)
            check(False, "the parent's stop raised nothing")
        except SystemExit as e:
            check(e.code == 143, 'the parent stopped -> 143')
        paths = [p for p, _ in posts if p.startswith(f'/api/jobs/{c4.id}/')]
        check(paths[:1] == [f'/api/jobs/{c4.id}/stop'] and f'/api/jobs/{c4.id}/cancel' in paths,
              f"the child's stop file, then a cancel ({paths})")
        os.environ.pop('ORCH_STOP_FILE', None)
        c5 = Child(['python', 'x.py'], **dict(kw, label='ink4', portable=True, place=dict(inputs=['D:/a'], outputs=['D:/b'])))
        check(jobs[c5.id]['spec'].get('place') == dict(inputs=['D:/a'], outputs=['D:/b']), 'portable -> the place block')
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        check(controller(), "readerv2_annotate's no-card pin '-1' is still a controller")
        # The production order (2026-11-04): a card-less job's '' goes through readerv2_annotate's import pin before
        # controller() is asked, as in closeup_splice.py ink. Run it in a fresh interpreter, with the environment the
        # orchestrator gives such a job.
        import subprocess
        paths = [str(ROOT / p) for p in ('scripts/first_letters', 'scripts/ink', 'scripts', 'scripts/orchestrator')]
        probe = subprocess.run(
            [sys.executable, '-c', f'import sys; sys.path[:0] = {paths!r}; import readerv2_annotate, os, compute; '
                                   'print("PROBE", repr(os.environ.get("CUDA_VISIBLE_DEVICES")), compute.controller())'],
            env=dict(os.environ, ORCH_JOB_ID='77', CUDA_VISIBLE_DEVICES=''), cwd=str(ROOT), capture_output=True,
            text=True, timeout=600)
        line = [ln for ln in probe.stdout.splitlines() if ln.startswith('PROBE ')]
        check(probe.returncode == 0 and line == ["PROBE '-1' True"],
              f'after readerv2_annotate\'s import pin a card-less job is still a controller (rc {probe.returncode}, '
              f'{line or probe.stderr[-400:]})')
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        check(not controller(), 'a job holding a card is no controller')
    finally:
        srv.shutdown()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if fails:
        print('compute selftest: FAIL', fails, f'(scratch kept: {td})')
        return 1
    S.remove(td)
    print('compute selftest: PASS')
    return 0


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if sys.argv[1:] == ['--selftest']:
        raise SystemExit(selftest())
    raise SystemExit(__doc__)
