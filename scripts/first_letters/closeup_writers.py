"""Region-scoped writers and the short catalogue merge boundary.

Lock order: shared workspace gate, sorted region/close-up keys, config/catalogue transactions.
Whole-workspace maintenance takes the gate exclusively. A deployment receipt enables the new protocol only
after legacy waiters have drained. Known region-only legacy writers can finish under PID/creation-time guards;
absent that receipt, use the old lock.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import time

from workspace_lock import locked, LockBusy, holder_alive

RECEIPT = 'granular-writes-v1.json'


def enabled(workspace):
    return (Path(workspace)/'closeups'/RECEIPT).is_file()


def keys(regions=(), closeups=()):
    return sorted({f'region:{str(n).casefold()}' for n in regions if n} |
                  {f'closeup:{str(n).casefold()}' for n in closeups if n})


@contextmanager
def scope(cu, regions=(), closeups=(), wait_s=None):
    W = cu.ws()
    if not enabled(W):
        with cu.Lock(cu.ws_lock(), wait_s=wait_s):
            yield
        return
    names = keys(regions, closeups)
    if not names:
        raise ValueError('A region writer must name its regions or close-up')
    claim = cu.WaitClaim('it waits for region writers')
    began, next_note = time.monotonic(), 0.0

    def waiting(path):
        nonlocal next_note
        claim.lower()
        if time.monotonic() >= next_note:
            cu.report(text=f'Waiting for writer of {", ".join(names)} ({int(time.monotonic()-began)} s)')
            next_note = time.monotonic()+30

    def remaining():
        return None if wait_s is None else max(0, wait_s-(time.monotonic()-began))

    try:
        with ExitStack() as stack:
            stack.enter_context(locked(W/'closeups/writers.gate', timeout=remaining(), shared=True, on_wait=waiting))
            for name in names:
                key = hashlib.sha256(name.encode('utf-8')).hexdigest()
                stack.enter_context(locked(W/'closeups/region_writers'/f'{key}.lock',
                                           timeout=remaining(), on_wait=waiting))
            # A rolling deployment can retain a known old map worker without killing its inference. Its
            # exact process identity, not the deployment helper's lifetime, protects the same targets.
            receipt = json.loads((W/'closeups'/RECEIPT).read_text(encoding='utf-8'))
            for legacy in receipt.get('legacy_writers', []):
                if not set(names).intersection(legacy['keys']):
                    continue
                while holder_alive(legacy['holder']):
                    if remaining() is not None and remaining() <= 0:
                        raise LockBusy(f'Legacy writer still owns {", ".join(names)}')
                    waiting(W/'closeups'/RECEIPT)
                    time.sleep(.1)
            claim.restore()
            cu.report(text=f'Writing {", ".join(names)}')
            yield
    except LockBusy as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        claim.restore()


def preview_regions(cu, cid):
    s = cu.state(cid)
    return [s[k] for k in ('preview', 'draft_preview') if s.get(k)]


def map_scope(cu, mode, cid, wait_s=None):
    regions = (cu.state(cid).get('rebuilt') or []) if mode == 'basemap' else preview_regions(cu, cid)
    return scope(cu, regions, [cid], wait_s=wait_s)


@contextmanager
def accept_scope(cu, cid, req):
    """Lock every strip losing a piece; recheck after waiting so overlapping accepts cannot miss a target."""
    regions = set(cu.affected_lines(cu.ws(), req))
    while True:
        with scope(cu, regions | set(preview_regions(cu, cid)), [cid]):
            current = set(cu.affected_lines(cu.ws(), req))
            if current <= regions:
                yield
                return
        regions |= current
