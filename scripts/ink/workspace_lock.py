"""Short process lock for atomic workspace metadata read/modify/write transactions."""
from contextlib import contextmanager
import datetime
import json
import os
from pathlib import Path
import time
import uuid


# 2026-11-06: a power cut left every file published in its last minute at full size and all zero bytes -- the annotator
# config, workspace.json, a sheet's layers report, close-up states and history records (NTFS had journaled the rename,
# not the data). A file is now flushed to the disk before it is renamed into place, and the files the annotator cannot
# rebuild keep their last good generation as <name>.prev for annotator_fsck.py.
KEEP_PREV_NAMES = ('readerv2_annotate.json', 'workspace.json', 'state.json', 'request.json')
KEEP_PREV_SUFFIXES = ('_layers_report.json',)


def keeps_prev(path):
    """Whether `path` is one of the annotator's files that keep their last good generation (<name>.prev)."""
    name = Path(path).name
    return name in KEEP_PREV_NAMES or name.endswith(KEEP_PREV_SUFFIXES)


def json_ok(data):
    """A complete JSON document (bytes), the default test of a last good generation."""
    try:
        json.loads(data.decode('utf-8-sig'))
        return True
    except (ValueError, UnicodeDecodeError):
        return False


# A caller that may wait longer for readers than the default 5 s (closeup_splice.edit_config: the annotator config, read
# outside config.lock by every close-up command) passes retry_s; past REPLACE_QUICK_S the poll slows to
# REPLACE_SLOW_POLL_S and on_wait(seconds waited) is called every REPLACE_NOTE_S, so a job can say what it waits for.
# The native twin is closeup_place_records.inc cp_replace_waiting (CP_REPLACE_WAIT_S).
REPLACE_QUICK_S, REPLACE_SLOW_POLL_S, REPLACE_NOTE_S = 5.0, 0.5, 30.0


def replace_ready(tmp, path, retry_s=5, on_wait=None):
    """Publish a finished sibling file when Windows readers release their handles."""
    t0 = time.monotonic()
    deadline, next_note = t0 + retry_s, t0 + REPLACE_QUICK_S
    while True:
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            now = time.monotonic()
            if now >= deadline:
                raise
            if on_wait is not None and now >= next_note:
                on_wait(now - t0)
                next_note = now + REPLACE_NOTE_S
            time.sleep(0.05 if now - t0 < REPLACE_QUICK_S else REPLACE_SLOW_POLL_S)


def _publish(path, data, retry_s, flush=True, on_wait=None):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with open(tmp, 'wb') as f:
            f.write(data)
            f.flush()
            if flush:
                os.fsync(f.fileno())             # FlushFileBuffers on Windows: the data is on the disk before the rename
        replace_ready(tmp, path, retry_s, on_wait)
    finally:
        tmp.unlink(missing_ok=True)


def write_bytes_durable(path, data, *, keep_prev=False, validate=json_ok, retry_s=5, on_wait=None):
    """Publish bytes so that a power cut leaves the old or the new file, never a hole: a temporary file beside the target,
    flushed to the disk, then renamed over it. keep_prev: the target's current content is first kept as <name>.prev
    (renamed into place the same way), but only when it is not empty, not all zero bytes and passes `validate` -- a
    damaged file never replaces a good last generation.
    (2026-11-06 ~21:30 EST, with vesuvius-c-7e) The .prev is NOT flushed: on a saturated D: every flush cost seconds, and a
    close-up's ~13 state writes ran past its 30 s state-lock wait (two close-ups broke). The main file is still flushed
    before its rename, so it is always whole after a power cut; an unflushed .prev can only lose the backup, and
    annotator_fsck trusts a .prev only when it parses as a complete document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if keep_prev and path.exists():
        try:
            old = path.read_bytes()
        except OSError:
            old = b''
        if old and old.count(0) != len(old) and (validate is None or validate(old)):
            _publish(path.with_name(path.name + '.prev'), old, min(retry_s, 5), flush=False)   # a backup: its own 5 s
    _publish(path, data, retry_s, on_wait=on_wait)


def write_text_durable(path, text, *, keep_prev=False, validate=json_ok, retry_s=5, on_wait=None):
    """write_bytes_durable of text as text mode writes it (the platform's line ends, UTF-8)."""
    if os.linesep != '\n':
        text = text.replace('\n', os.linesep)
    write_bytes_durable(path, text.encode('utf-8'), keep_prev=keep_prev, validate=validate, retry_s=retry_s,
                        on_wait=on_wait)


def write_json_rebuildable(path, value):
    """Atomic, unflushed cache/progress publication. Never use for authoritative saved data.

    Power loss may invalidate this file; cache readers must validate the content
    checksum and binding before reuse. Missing/invalid caches are recomputed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=1, ensure_ascii=False) + '\n').encode('utf-8')
    _publish(path, data, retry_s=5, flush=False)


def write_json_atomic(path, value, *, allow_nan=True, keep_prev=None, retry_s=5, on_wait=None):
    """Publish complete JSON durably (write_text_durable), tolerating Windows readers briefly denying delete sharing
    (retry_s; on_wait as _publish). keep_prev None: the annotator's unrebuildable files (keeps_prev) keep their last good
    generation."""
    path = Path(path)
    write_text_durable(path, json.dumps(value, indent=1, ensure_ascii=False, allow_nan=allow_nan) + '\n',
                       keep_prev=keeps_prev(path) if keep_prev is None else keep_prev, retry_s=retry_s, on_wait=on_wait)
    # Small derived history files are published with the metadata,
    # so the annotator never crawls request directories to list a line.
    if path.name in ('state.json', 'request.json', 'accept.json', 'review.json', 'progress.json'):
        import annotator_history
        annotator_history.changed(path)


def geometry_identity(reg):
    """Conservative identity for masks mapped onto a region; rebuilding invalidates them."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import toolchain_env as TE                    # stored paths written on another machine, re-based here
    root = Path(reg['path'])
    paths = [root/'region.json', root/'valid.png']
    if reg.get('layers_report'):
        paths.append(TE.local_path(reg['layers_report']))
    segment = reg.get('exploration', {}).get('segment')
    if segment:
        paths += [TE.local_path(segment)/(k+'.tif') for k in 'xyz']
    stamps = []
    for path in paths:
        stat = path.stat()
        stamps.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    return stamps


def proc_created(pid):
    """A running process's creation time (Windows FILETIME ticks; on POSIX its start time in clock ticks, 0 when
    unreadable), or None when no such process runs. A recorded (pid, creation) pair names one process for good: a later
    process that reuses the pid has another creation time."""
    if os.name != 'nt':
        try:
            os.kill(int(pid), 0)
        except OSError:
            return None
        try:
            with open(f'/proc/{int(pid)}/stat') as f:
                return int(f.read().rsplit(')', 1)[1].split()[19])
        except (OSError, ValueError, IndexError):
            return 0
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))            # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:     # STILL_ACTIVE
            return None
        t = [wintypes.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(h, *(ctypes.byref(x) for x in t)):
            return None
        return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime
    finally:
        k.CloseHandle(h)


def boot_epoch():
    """When the machine booted (seconds since the epoch)."""
    if os.name != 'nt':
        try:
            with open('/proc/uptime') as f:
                return time.time() - float(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            return 0.0
    import ctypes
    k = ctypes.windll.kernel32
    k.GetTickCount64.restype = ctypes.c_uint64
    return time.time() - k.GetTickCount64() / 1000.0


def holder_alive(text):
    """A holder record '<pid> <utc> [<creation time>]' (a lock file, a claim) is held while that very process runs:
    the pid with the creation time it recorded; a record without one, while its pid runs and the record is younger than
    the boot (fl_sweep's claim rule). Unparseable: not held."""
    f = str(text).split()
    try:
        pid = int(f[0])
    except (IndexError, ValueError):
        return False
    if len(f) >= 3 and f[2] != '0':
        try:
            return proc_created(pid) == int(f[2])
        except ValueError:
            return False
    try:
        made = datetime.datetime.fromisoformat(f[1]).timestamp()
    except (IndexError, ValueError):
        return False
    return made > boot_epoch() and proc_created(pid) is not None


class LockBusy(RuntimeError):
    """A live writer still owns a requested byte lock."""


@contextmanager
def locked(path, timeout=30, *, shared=False, on_wait=None):
    """Process byte lock, released by the OS on exit. None waits indefinitely; zero only tries once.

    Shared holders coexist; an exclusive holder excludes both kinds. The optional callback lets scheduled
    workers report contention and lower their memory claim without putting scheduler policy in this module.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        deadline = None if timeout is None else time.monotonic()+timeout
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            import msvcrt
            class Overlapped(ctypes.Structure):
                _fields_ = [('Internal', ctypes.c_size_t), ('InternalHigh', ctypes.c_size_t),
                            ('Offset', wintypes.DWORD), ('OffsetHigh', wintypes.DWORD),
                            ('hEvent', wintypes.HANDLE)]
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                         wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(Overlapped)]
            kernel.LockFileEx.restype = wintypes.BOOL
            kernel.UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                           wintypes.DWORD, ctypes.POINTER(Overlapped)]
            kernel.UnlockFileEx.restype = wintypes.BOOL
            handle, overlap = msvcrt.get_osfhandle(f.fileno()), Overlapped()
            def acquire():
                # The CRT's LK_NBRLCK is exclusive on Windows; LockFileEx supplies actual shared readers.
                if not kernel.LockFileEx(handle, 1 | (0 if shared else 2), 0, 1, 0, ctypes.byref(overlap)):
                    raise ctypes.WinError(ctypes.get_last_error())
            def release():
                if not kernel.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(overlap)):
                    raise ctypes.WinError(ctypes.get_last_error())
        else:
            import fcntl
            def acquire():
                fcntl.flock(f.fileno(), (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            def release():
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                import errno
                if (os.name == 'nt' and exc.winerror != 33) or (os.name != 'nt' and exc.errno not in (errno.EACCES, errno.EAGAIN)):
                    raise
                if deadline is not None and time.monotonic() >= deadline:
                    raise LockBusy(f'Another command holds {path}')
                if on_wait:
                    on_wait(path)
                time.sleep(0.05)
        try:
            yield
        finally:
            f.seek(0)
            release()


@contextmanager
def global_writer_gate(path, timeout=None, on_wait=None):
    """Whole-workspace operations exclude region writers, using a separate OS lock from the legacy PID file."""
    path = Path(path)
    if path.name == 'workspace.lock' and path.parent.name == 'closeups':
        with locked(path.with_name('writers.gate'), timeout=timeout, on_wait=on_wait):
            yield
    else:
        yield
