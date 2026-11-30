"""Read remote job completion without writing to its possibly full filesystem.

Process identity includes Linux boot ID and start ticks, so a reused PID cannot
keep an abandoned job alive. Legacy attempts without identities remain readable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def identity(pid, proc=Path('/proc')):
    try:
        fields = (proc / str(int(pid)) / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        return dict(pid=int(pid), start_ticks=int(fields[19]),
                    boot_id=(proc / 'sys/kernel/random/boot_id').read_text().strip())
    except (OSError, ValueError, IndexError):
        return None


def active(job, name, proc=Path('/proc')):
    p = job / (name + '_identity.json')
    try:
        saved = json.loads(p.read_text())
        return bool(saved) and identity(saved['pid'], proc) == saved
    except (OSError, ValueError, KeyError, TypeError):
        # Old runners wrote only the command PID. No signals are sent using this
        # weaker check; supersede requests stop through this job's own stop file.
        if name == 'command' and not p.exists():
            try:
                return identity(int((job / 'pid').read_text().strip()), proc) is not None
            except (OSError, ValueError):
                pass
        return False


def status(job, proc=Path('/proc')):
    try:
        doc = json.loads((job / 'exit.json').read_text())
        if (isinstance(doc, dict) and type(doc.get('exit')) is int and 0 <= doc['exit'] <= 255
                and isinstance(doc.get('reason'), str)):
            return doc
        problem = 'invalid exit record'
    except FileNotFoundError:
        problem = 'missing exit record'
    except (OSError, ValueError):
        problem = 'unreadable or empty exit record'
    alive = [n for n in ('runner', 'command') if active(job, n, proc)]
    return dict(state='running' if alive else 'absent', active=alive, detail=problem)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('job', nargs='?', type=Path)
    ap.add_argument('--identity', type=int)
    ap.add_argument('--is-active', action='store_true')
    a = ap.parse_args()
    if a.identity is not None:
        result = identity(a.identity)
        print(json.dumps(result))
        return 0 if result else 1
    if a.job is None:
        ap.error('job is required')
    doc = status(a.job)
    if a.is_active:
        return 0 if doc.get('state') == 'running' else 1
    print(json.dumps(doc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
