"""Reap interrupted, unpublished history copies while holding their writer lock."""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import stat

from workspace_lock import LockBusy, locked, write_json_atomic

HOME_NAME = re.compile(r'[0-9a-f]{20}')
STAGING_NAME = re.compile(r'[0-9a-f]{20}\.building_[0-9a-f]{8}')


def _link(path):
    s = path.lstat()
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s, 'st_file_attributes', 0) & 0x400)


def _strings(value):
    if isinstance(value, str):
        yield value.replace('\\', '/').casefold()
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _tree_bytes(path):
    """Count regular files without following any reparse point; refuse the whole tree if one exists."""
    total = 0
    pending = [path]
    while pending:
        current = pending.pop()
        if _link(current):
            raise ValueError(f'reparse point: {current}')
        with os.scandir(current) as entries:
            for entry in entries:
                s = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
                    raise ValueError(f'reparse point: {entry.path}')
                if stat.S_ISDIR(s.st_mode):
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(s.st_mode):
                    total += s.st_size
                else:
                    raise ValueError(f'non-regular file: {entry.path}')
    return total


def prune_home_locked(workspace, home, *, apply=True):
    """Caller MUST hold home's exclusive history.lock for the entire call.

    A dead process releases this OS lock even after a reboot. Published histories, completed
    staging copies, unknown names and catalog references are always retained.
    """
    workspace = Path(workspace).resolve()
    history = workspace / 'region_history'
    home = Path(home).absolute()
    if (_link(history) or _link(home) or home.parent != history
            or not HOME_NAME.fullmatch(home.name) or home.resolve().parent != history):
        raise ValueError(f'unsafe history home: {home}')
    references = list(_strings(json.loads((workspace / 'workspace.json').read_text(encoding='utf-8'))))
    result = []
    for path in sorted(home.iterdir()):
        if not STAGING_NAME.fullmatch(path.name):
            continue
        item = dict(path=str(path), bytes=0, state='retained')
        try:
            if _link(path) or not path.is_dir() or path.resolve().parent != home:
                raise ValueError('not an ordinary direct child of the history home')
            if (path / 'snapshot.json').exists():
                raise ValueError('completed snapshot receipt exists')
            names = [str(path).replace('\\', '/').casefold(),
                     path.relative_to(workspace).as_posix().casefold()]
            if any(name in ref for name in names for ref in references):
                raise ValueError('referenced by workspace catalog')
            item['bytes'] = _tree_bytes(path)
            if apply:
                # The absolute target is verified above and the exclusive lock excludes writers.
                # Recheck the completion marker immediately before deletion.
                if (path / 'snapshot.json').exists():
                    raise ValueError('snapshot completed during inspection')
                shutil.rmtree(path)
                item['state'] = 'removed'
            else:
                item['state'] = 'eligible'
        except (OSError, ValueError) as exc:
            item['reason'] = str(exc)
        result.append(item)
    return result


def prune_history(workspace, *, apply=False):
    workspace = Path(workspace).resolve()
    history = workspace / 'region_history'
    result = []
    if not history.exists():
        return result
    if _link(history):
        raise ValueError(f'unsafe history root: {history}')
    for home in sorted(history.iterdir()):
        if not HOME_NAME.fullmatch(home.name) or _link(home) or not home.is_dir():
            continue
        if not any(STAGING_NAME.fullmatch(p.name) for p in home.iterdir()):
            continue
        try:
            with locked(home / 'history.lock', timeout=0):
                items = prune_home_locked(workspace, home, apply=apply)
                result.extend(items)
                for item in items:
                    print(json.dumps(item), flush=True)
        except LockBusy:
            result.append(dict(path=str(home), bytes=0, state='busy'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    before = shutil.disk_usage(args.workspace).free
    items = prune_history(args.workspace, apply=args.apply)
    receipt = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   workspace=str(args.workspace.resolve()), apply=args.apply,
                   free_before=before, free_after=shutil.disk_usage(args.workspace).free,
                   removed_bytes=sum(i['bytes'] for i in items if i['state'] == 'removed'), items=items)
    write_json_atomic(args.receipt, receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'items'}), flush=True)


if __name__ == '__main__':
    main()
