"""An orchestrator job's Python ends at its first uncaught exception, in any thread.

The user, 2026-10-13: "if we have a Python runtime error, this should immediately kill the job and cause it to error
out". Without this, an exception in the main thread still waits at exit for every non-daemon thread, and an exception
in a worker thread only ends that thread: the job keeps its claim and its locks while it does nothing (job 6981 sat
an hour on 33 GB). install() prints the traceback, flushes stdout / stderr and leaves with os._exit(1): no atexit,
no thread joins, no library finalizers. It acts only under the workload orchestrator (ORCH_JOB_ID set), so an
interactive run keeps Python's usual behaviour.

    python/.venv/Scripts/python.exe scripts/ink/orch_failfast.py --selftest
"""
import os
import sys
import threading
import traceback

EXIT_CODE = 1


def _die(exc_type, exc, tb, where):
    try:
        sys.stderr.write(f'[orch_failfast] uncaught {exc_type.__name__} in {where}: the job ends now\n')
        traceback.print_exception(exc_type, exc, tb)
        sys.stderr.flush()
        sys.stdout.flush()
    finally:
        os._exit(EXIT_CODE)


def install(force=False):
    """The hooks, when this process is an orchestrator job (or force). Returns whether they were installed."""
    if not (force or os.environ.get('ORCH_JOB_ID')):
        return False
    sys.excepthook = lambda t, e, tb: _die(t, e, tb, 'the main thread')

    def thread_hook(a):
        if a.exc_type is SystemExit:              # a thread's sys.exit() is not an error (Python's own rule)
            return
        _die(a.exc_type, a.exc_value, a.exc_traceback, f'thread {a.thread.name if a.thread else "?"}')
    threading.excepthook = thread_hook
    return True


def selftest():
    import subprocess
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, ORCH_JOB_ID='selftest', PYTHONPATH=here)
    cases = {
        # main raises while a non-daemon thread would keep the process alive for a minute
        'main': ('import threading, time, orch_failfast; orch_failfast.install(); '
                 'threading.Thread(target=time.sleep, args=(60,)).start(); raise RuntimeError("boom")'),
        # a worker thread raises while the main thread would sleep a minute
        'thread': ('import threading, time, orch_failfast; orch_failfast.install(); '
                   'threading.Thread(target=lambda: 1 / 0).start(); time.sleep(60)'),
    }
    fails = 0
    for name, code in cases.items():
        t0 = time.time()
        r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=50)
        took = time.time() - t0
        ok = r.returncode == EXIT_CODE and took < 30 and '[orch_failfast] uncaught' in r.stderr
        print(f'  {name}: exit {r.returncode} in {took:.1f} s -> {"ok" if ok else "FAIL"}', flush=True)
        fails += not ok
    # outside the orchestrator nothing is installed
    plain = dict(os.environ, PYTHONPATH=here)
    plain.pop('ORCH_JOB_ID', None)
    r = subprocess.run([sys.executable, '-c', 'import orch_failfast; print(orch_failfast.install())'], env=plain,
                       capture_output=True, text=True, timeout=50)
    ok = r.stdout.strip() == 'False'
    print(f'  outside the orchestrator: install() -> {r.stdout.strip()} -> {"ok" if ok else "FAIL"}', flush=True)
    fails += not ok
    print(f'orch_failfast selftest: {"PASS" if not fails else f"{fails} FAIL"}', flush=True)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(selftest() if sys.argv[1:] == ['--selftest'] else 2)
