"""Scratch folders for selftests and unit tests (user, 2026-10-12: "put all the selftests into a new selftest/
folder from now on that can be blown out" and "they should clean up after a pass").

Everything a test writes goes under <repo>/selftest/ (the C tools use the same folder: VES_SELFTEST_DIR in
src/common/ves_platform.h), never under output/.  The folder may be deleted at any time.  A test removes its folder
after it passes and keeps it on failure for inspection.

    import selftest_scratch as S
    d = S.make('explore_ui')          # <repo>/selftest/explore_ui_<pid>_<8 hex>, created
    S.remove(d)                        # after a pass; refuses any path outside <repo>/selftest
    with S.scratch('name') as d: ...   # removed when the block exits normally, kept (and printed) on an exception

Test-suite results (output/test_suite/) are evidence, not scratch: they stay where they are.

    python scripts/selftest_scratch.py --selftest
"""
from __future__ import annotations

import contextlib
import gc
import os
import shutil
import stat
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'selftest'


def make(name: str, root: Path | None = None) -> Path:
    """A fresh folder <root or DIR>/<name>_<pid>_<8 hex>; never an existing one."""
    base = Path(root) if root is not None else DIR
    path = base / f'{name}_{os.getpid()}_{uuid.uuid4().hex[:8]}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def _inside(path: Path, base: Path) -> bool:
    try:
        Path(os.path.abspath(path)).relative_to(os.path.abspath(base))
    except ValueError:
        return False
    return Path(os.path.abspath(path)) != Path(os.path.abspath(base))


def _on_error(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)            # read-only files (Windows) cannot be unlinked as they are
    func(path)


def remove(path, base: Path | None = None) -> bool:
    """Delete a scratch file or folder strictly inside DIR (or base); True when it is gone.  Links inside are removed,
    never followed (shutil.rmtree treats junctions and symlinks as links); a link at `path` itself, or a path outside
    the base, is refused (ValueError).  A file this process still holds open (Windows sharing violation, e.g. a numpy
    memmap) is retried once after a garbage collection; if it is still held, the folder stays in the wipeable
    selftest/ with a warning instead of failing a test that passed."""
    p = Path(path)
    b = Path(base) if base is not None else DIR
    if not _inside(p, b):
        raise ValueError(f'refusing to remove {p}: not inside {b}')
    if os.path.islink(p) or os.path.isjunction(p):
        raise ValueError(f'refusing to remove {p}: it is a link')
    for attempt in range(2):
        try:
            if p.is_dir():
                shutil.rmtree(p, onerror=_on_error)
            elif p.exists():
                p.unlink()
            return True
        except OSError as e:
            if attempt == 0:
                gc.collect()                  # drops unreachable memmaps / readers that keep files open
                time.sleep(0.2)
                continue
            print(f'[selftest_scratch] could not remove {p} ({e}); left in the wipeable {b}', file=sys.stderr)
    return False


def cleanup_on_pass(test, path, root: Path | None = None) -> None:
    """unittest: remove `path` after the test (setUp, body, tearDown) passed; keep it when anything failed.
    Looks the test up in its result's failures and errors (unittest records them as they happen; inside a cleanup
    TestCase._outcome.success is reset, so it cannot be used).  Without a result, removes."""
    def done():
        result = getattr(getattr(test, '_outcome', None), 'result', None)
        failed = False
        if result is not None:
            for case, _err in list(getattr(result, 'failures', [])) + list(getattr(result, 'errors', [])):
                if case is test or getattr(case, 'test_case', None) is test:     # subtests carry test_case
                    failed = True
        if failed:
            print(f'[selftest_scratch] kept for inspection: {path}', file=sys.stderr)
        else:
            remove(path, root)
    test.addCleanup(done)


@contextlib.contextmanager
def scratch(name: str, root: Path | None = None):
    """A scratch folder for one test: removed when the block ends normally, kept on an exception."""
    path = make(name, root)
    try:
        yield path
    except BaseException:
        print(f'[selftest_scratch] kept for inspection: {path}', file=sys.stderr)
        raise
    remove(path, root)


def _selftest() -> int:
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / 'selftest'
        outside = Path(tmp) / 'keep'
        outside.mkdir()
        (outside / 'sentinel.txt').write_text('keep')
        with scratch('unit', base) as d:
            (d / 'a' / 'b').mkdir(parents=True)
            (d / 'a' / 'b' / 'c.txt').write_text('x')
            ro = d / 'ro.txt'
            ro.write_text('x')
            os.chmod(ro, stat.S_IREAD)
            link = d / 'a' / 'link'
            try:
                os.symlink(outside, link, target_is_directory=True)
            except OSError:                   # no symlink privilege: a junction instead (Windows)
                import subprocess
                subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(outside)], capture_output=True, check=False)
            fails += not (link / 'sentinel.txt').exists()      # the link is real, so the next check means something
            kept = d
        fails += kept.exists()                               # removed after a normal exit
        fails += not (outside / 'sentinel.txt').exists()     # the link was not followed
        try:
            with scratch('boom', base) as d2:
                raise RuntimeError('expected')
        except RuntimeError:
            pass
        fails += not d2.exists()                             # kept after an exception
        for bad in (outside, base, Path(tmp)):
            try:
                remove(bad, base)
                fails += 1
            except ValueError:
                pass
        remove(d2, base)
        fails += d2.exists()
        # a file held open by this process: no exception, False, folder left; removable once released
        held = make('held', base)
        handle = open(held / 'open.bin', 'wb')
        try:
            gone = remove(held, base)
            fails += (gone or not held.exists()) if os.name == 'nt' else (not gone)
        finally:
            handle.close()
        fails += not remove(held, base) or held.exists()
        # unittest: removed after a passing test, kept after a failing one
        import unittest

        class _Probe(unittest.TestCase):
            def test_pass(self):
                self.path = make('ut_pass', base)
                cleanup_on_pass(self, self.path, base)

            def test_fail(self):
                self.path = make('ut_fail', base)
                cleanup_on_pass(self, self.path, base)
                self.fail('expected')

        paths = {}
        for name in ('test_pass', 'test_fail'):
            case = _Probe(name)
            case.run(unittest.TestResult())
            paths[name] = case.path
        fails += paths['test_pass'].exists()
        fails += not paths['test_fail'].exists()
        remove(paths['test_fail'], base)
    print(f"selftest_scratch selftest: {'PASS' if fails == 0 else 'FAIL'} ({fails} failures)")
    return 1 if fails else 0


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        sys.exit(_selftest())
    print(__doc__)
