"""Compact per-line history for the native annotator. No image or geometry reads.

Writers publish one changed request into its affected line files. The GUI reads
only history/<line-key>.json. `rebuild WORKSPACE` migrates old workspaces once;
`refresh REQUEST_DIRECTORY` reconciles an external/manual metadata edit.
"""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

SCHEMA = 'annotator-line-history-v1'
STATE_KEYS = ('id state line preview error failed_step operation accept_finalize orientation_pending '
              'draft_preview comparison comparison_error cancel_errors previous_regions jobs rect '
              'drop_pieces lines improve').split()


def line_key(line):
    value = 14695981039346656037
    for byte in line.encode('utf-8'):
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f'{value:016x}'


def path_for(workspace, line):
    return Path(workspace) / 'history' / (line_key(line) + '.json')


def safe(value):
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [safe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return {} if default is None else default


def empty(line):
    return dict(schema=SCHEMA, line=line, closeups=[], explorations=[])


def summarize(directory):
    state = read(directory / 'state.json')
    if not state.get('id') or not state.get('line'):
        return None
    if directory.parent.name == 'explorations':
        result = dict(state)
        result['progress'] = read(directory / f'r{int(state.get("working", 0)):04d}' / 'progress.json')
        return safe(result)
    result = {k: state[k] for k in STATE_KEYS if k in state}
    request = read(directory / 'request.json')
    source = request.get('source_region') or {}
    page = request.get('page_box') or [0, 0, 0, 0]
    result.update(source_width=source.get('width', page[2]), source_height=source.get('height', page[3]),
                  operation=request.get('operation', state.get('operation', 'closeup')),
                  reevaluation=bool(request.get('reevaluation')), grow_mm=request.get('grow_mm', 0),
                  accepted=read(directory / 'accept.json').get('id') == state['id'],
                  hidden=bool(read(directory / 'review.json').get('hidden')),
                  progress=read(directory / 'progress.json'),
                  whole=bool((state.get('patch') or {}).get('whole_region')),
                  share=(state.get('fit') or {}).get('share', -1))
    return safe(result)


# (2026-11-07, vesuvius-c-92; the user: "promote the damned fix") the history locks WAIT while held, as the close-up state
# lock does since 11-06 (closeup_splice.STATE_LOCK_WAIT_S): with 112 PHerc0211 close-ups refreshing the same lines'
# catalogues on a busy D:, the 30 s default failed close-ups with LockBusy on history/<key>.lock. The locks are OS byte
# locks (released when a holder exits) taken in one order (the request's record, then its lines sorted), and no holder
# waits for anything else while holding one, so an indefinite wait cannot deadlock; a waiter says so every 30 s.
HISTORY_LOCK_WAIT_S = None


def _wait_report(what, every_s=30.0, quiet_s=2.0):
    """locked()'s on_wait: one '[orch] status' line once a wait passes quiet_s (brief contention among the many publishers
    stays silent), then one every every_s seconds of it."""
    import time
    seen = {'t0': None, 'last': None}

    def on_wait(path):
        now = time.monotonic()
        if seen['t0'] is None:
            seen['t0'] = now
        if now - seen['t0'] < quiet_s:
            return
        if seen['last'] is None or now - seen['last'] >= every_s:
            seen['last'] = now
            print(f'[orch] status Waiting for {what} ({now - seen["t0"]:.0f} s; another command is writing it)', flush=True)
    return on_wait


def refresh(directory):
    """Serialize publishers of one request, then merge only its line entries."""
    from workspace_lock import locked, write_json_atomic
    directory = Path(directory)
    kind = directory.parent.name
    if kind not in ('closeups', 'explorations'):
        return
    workspace = directory.parent.parent
    records = workspace / 'history/records'
    with locked(records / (directory.name + '.lock'), timeout=HISTORY_LOCK_WAIT_S,
                on_wait=_wait_report(f'the history record of {directory.name}')):
        previous = read(records / (directory.name + '.json'))
        result = summarize(directory)
        if result is None:
            if directory.exists() or not previous.get('lines'):
                return  # incomplete source publication; keep the last complete entry
            result = dict(id=directory.name, line=previous['lines'][0])
            lines = []
        else:
            lines = sorted({result['line'], *result.get('lines', [])})
        old_lines = previous.get('lines', [])
        with ExitStack() as locks:
            for line in sorted(set(lines + old_lines)):
                locks.enter_context(locked(path_for(workspace, line).with_suffix('.lock'), timeout=HISTORY_LOCK_WAIT_S,
                                           on_wait=_wait_report(f'the history catalogue of {line}')))
            for line in sorted(set(lines + old_lines)):
                path = path_for(workspace, line)
                doc = read(path, empty(line))
                if doc.get('schema') != SCHEMA or doc.get('line') != line:
                    raise ValueError(f'Invalid history catalogue: {path}')
                items = [r for r in doc[kind] if r['id'] != result['id']]
                if line in lines:
                    items.append(result)
                doc[kind] = sorted(items, key=lambda r: r['id'], reverse=True)
                write_json_atomic(path, doc, allow_nan=False)
            write_json_atomic(records / (directory.name + '.json'), dict(lines=lines), allow_nan=False)


def changed(path):
    """Hook for the existing atomic metadata writer; unrelated writes do nothing."""
    path = Path(path)
    if path.name not in ('state.json', 'request.json', 'accept.json', 'review.json', 'progress.json'):
        return
    directory = path.parent
    if directory.parent.name == 'explorations' and directory.name.startswith('ex'):
        refresh(directory)
    elif directory.parent.name == 'closeups' and directory.name.startswith('cu'):
        refresh(directory)
    elif path.name == 'progress.json' and directory.parent.parent.name == 'explorations':
        refresh(directory.parent)


def rebuild(workspace):
    """One-time migration. Runtime readers never call this or enumerate requests."""
    from workspace_lock import locked, write_json_atomic
    workspace = Path(workspace)
    count = 0
    for kind, pattern in [('closeups', 'cu*'), ('explorations', 'ex*')]:
        for directory in (workspace / kind).glob(pattern):
            if directory.is_dir():
                refresh(directory)
                count += 1
    # Explicit empty catalogues make a newly selected line a single small read too.
    for region in read(workspace / 'workspace.json').get('regions', []):
        line = region['name']
        path = path_for(workspace, line)
        with locked(path.with_suffix('.lock')):
            if not path.exists():
                write_json_atomic(path, empty(line), allow_nan=False)
    return count


if __name__ == '__main__':
    action, path = sys.argv[1:3]
    if action == 'rebuild':
        print(f'Indexed {rebuild(Path(path))} saved requests', flush=True)
    elif action == 'refresh':
        refresh(Path(path))
    else:
        raise SystemExit('Usage: annotator_history.py rebuild WORKSPACE | refresh REQUEST_DIRECTORY')
