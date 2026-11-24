"""The data layout on D:\\vesuvius (2026-10-10; user: "we need some sort of a directory structure on D that is human
readable and cleanable"): standard paths, per-scroll skeletons, and space by tier.  D:\\vesuvius\\README.md is the human
description; D:\\vesuvius\\layout.json the rules this module reads.  It never deletes anything.

    python/.venv/Scripts/python.exe scripts/layout.py scroll <SCROLL> [--voxel-um X] [--raw PATH ...]   make a scroll skeleton
    python/.venv/Scripts/python.exe scripts/layout.py experiment <topic>          make experiments/<date>_<topic> (prints it)
    python/.venv/Scripts/python.exe scripts/layout.py report [path]               space by tier (walks the tree; slow on TBs)
    python/.venv/Scripts/python.exe scripts/layout.py tier <path>                 the tier of one path
    python/.venv/Scripts/python.exe scripts/layout.py --selftest

In code: `import layout; layout.job_dir('PHerc0800', 'c21_z18944')`, `layout.experiment_dir('ribbon_ab')`."""
from __future__ import annotations

import datetime
import fnmatch
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get('VESUVIUS_DATA', 'D:/vesuvius'))
SCROLL_DIRS = ('raw', 'jobs', 'sheets', 'ink', 'edits')


def rules(root=None):
    return json.loads((Path(root or ROOT) / 'layout.json').read_text(encoding='utf-8'))


def scroll_dir(scroll, root=None):
    return Path(root or ROOT) / 'scrolls' / scroll


def job_dir(scroll, job_id, root=None):
    return scroll_dir(scroll, root) / 'jobs' / job_id


def sheets_dir(scroll, root=None):
    return scroll_dir(scroll, root) / 'sheets'


def ink_dir(scroll, model, root=None):
    return scroll_dir(scroll, root) / 'ink' / model


def experiment_dir(topic, date=None, root=None):
    d = date or datetime.date.today().isoformat()
    return Path(root or ROOT) / 'experiments' / f'{d}_{topic}'


def write_readme(path, title, body, tier, made_by):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    r = path / 'README.md'
    if not r.exists():
        r.write_text(f'# {title}\n\n{body}\n\n- tier: **{tier}** (D:\\vesuvius\\README.md)\n- made by: {made_by}\n'
                     f'- created: {datetime.date.today().isoformat()}\n', encoding='utf-8')
    return r


def make_scroll(scroll, voxel_um=None, raws=(), made_by='scripts/layout.py', root=None):
    """The scroll skeleton: README (facts) + raw/jobs/sheets/ink/edits, each with its own README."""
    s = scroll_dir(scroll, root)
    facts = [f'- voxel size: {voxel_um} um' if voxel_um else '- voxel size: (unknown)']
    facts += [f'- raw zarr: `{r}`' for r in raws] or ['- raw zarr: (none recorded)']
    write_readme(s, scroll, 'One folder per scroll. Facts (from configs/region_jobs at creation):\n\n' + '\n'.join(facts),
                 'per-subfolder', made_by)
    notes = dict(raw=('REBUILDABLE', 'Local mirrors of the scroll\'s zarrs, or a note where they live (G:\\vesuvius holds most).'),
                 jobs=('per-job', 'Region jobs (region_job.py EXP), one folder per box. Tiers inside a job: layout.json '
                                  '"job_subdirs".'),
                 sheets=('KEEP', 'Strip pages, CT pages and tifxyz exports of this scroll\'s sheets, one folder per sheet.'),
                 ink=('KEEP', 'Ink maps, one folder per model (G12k, fine-tunes).'),
                 edits=('KEEP', 'Hand edits, extensions, hold-out (LOO) and fine-tune runs on this scroll: <yyyy-mm-dd>_<what>.'))
    for d in SCROLL_DIRS:
        tier, body = notes[d]
        write_readme(s / d, f'{scroll} / {d}', body, tier, made_by)
    return s


def tier_of(path, root=None):
    """KEEP / REBUILDABLE / SCRATCH / EXPIRE / per-job ... for a path under the root, by layout.json."""
    root = Path(root or ROOT)
    rl = rules(root)
    try:
        rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return 'outside'
    parts = rel.split('/')
    if not parts or parts == ['.'] or parts[0] == '':
        return 'root'
    if parts[0] != 'scrolls':
        return rl['top'].get(parts[0], 'unknown')
    if len(parts) < 3:
        return 'per-scroll'
    if parts[2] != 'jobs':
        return rl['scroll_dirs'].get(parts[2], 'unknown')
    if len(parts) < 5:
        return 'per-job'
    sub = '/'.join(parts[4:])
    best = None
    for r in rl['job_subdirs']:
        pat = r.get('path') or r.get('glob')
        if 'path' in r and (sub == pat or sub.startswith(pat + '/')):
            if best is None or len(pat) > len(best[0]):
                best = (pat, r['tier'])
        elif 'glob' in r and (fnmatch.fnmatch(sub, pat) or fnmatch.fnmatch(sub.split('/')[0], pat)
                              or any(fnmatch.fnmatch('/'.join(sub.split('/')[:k]), pat) for k in range(1, len(sub.split('/')) + 1))):
            if best is None or len(pat) > len(best[0]):
                best = (pat, r['tier'])
    return best[1] if best else 'KEEP'


def report(path=None, root=None):
    """Bytes by tier under path (default: the root), walking every file."""
    root = Path(root or ROOT)
    tot = {}
    for dirpath, _, files in os.walk(path or root):
        t = tier_of(dirpath, root)
        n = 0
        for f in files:
            try:
                n += os.stat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
        tot[t] = tot.get(t, 0) + n
    return tot


def selftest():
    fails = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'layout.json').write_text(json.dumps(dict(
            top=dict(scrolls='per-scroll', annotation='KEEP', experiments='EXPIRE', scratch='SCRATCH'),
            scroll_dirs=dict(raw='REBUILDABLE', jobs='per-job', sheets='KEEP', ink='KEEP', edits='KEEP'),
            job_subdirs=[dict(path='grid/cubes_RAW', tier='REBUILDABLE'), dict(path='f0_bands', tier='SCRATCH'),
                         dict(path='mesh', tier='KEEP'), dict(glob='*ink_all/tmp', tier='SCRATCH'),
                         dict(glob='*ink_all', tier='KEEP'), dict(glob='superseded_box*', tier='SCRATCH')])), encoding='utf-8')
        s = make_scroll('PHercX', 8.64, ['G:/x.zarr'], 'selftest', root)
        if not all((s / d / 'README.md').exists() for d in SCROLL_DIRS) or '8.64' not in (s / 'README.md').read_text():
            print('  FAIL: scroll skeleton'); fails += 1
        j = job_dir('PHercX', 'c21_z00001', root)
        cases = {j / 'grid' / 'cubes_RAW' / 'a.tif': 'REBUILDABLE', j / 'f0_bands' / 'b1': 'SCRATCH', j / 'mesh': 'KEEP',
                 j / 'ink_all' / 'tmp' / 'x': 'SCRATCH', j / 'axial_ink_all': 'KEEP', j / 'superseded_box1' / 'q': 'SCRATCH',
                 j / 'stages': 'KEEP', s / 'sheets' / 'a': 'KEEP', root / 'experiments' / '2026-10-10_t': 'EXPIRE',
                 root / 'scratch' / 'z': 'SCRATCH', Path('C:/elsewhere'): 'outside'}
        for p, want in cases.items():
            got = tier_of(p, root)
            if got != want:
                print(f'  FAIL: tier_of {p} -> {got}, want {want}'); fails += 1
        e = experiment_dir('ab', '2026-10-10', root)
        if e.name != '2026-10-10_ab':
            print(f'  FAIL: experiment_dir {e}'); fails += 1
    print(f'[selftest] layout {"FAIL" if fails else "PASS"} ({fails} failures)')
    return 1 if fails else 0


def main(a):
    if a[:1] == ['--selftest']:
        return selftest()
    if a[:1] == ['scroll'] and len(a) >= 2:
        vox, raws, i = None, [], 2
        while i < len(a):
            if a[i] == '--voxel-um':
                vox, i = float(a[i + 1]), i + 2
            elif a[i] == '--raw':
                raws.append(a[i + 1]); i += 2
            else:
                i += 1
        print(make_scroll(a[1], vox, raws))
        return 0
    if a[:1] == ['experiment'] and len(a) == 2:
        d = experiment_dir(a[1])
        write_readme(d, d.name, 'An experiment (fill in: question, inputs, result).', 'EXPIRE', os.environ.get('USERNAME', '?'))
        print(d)
        return 0
    if a[:1] == ['tier'] and len(a) == 2:
        print(tier_of(a[1]))
        return 0
    if a[:1] == ['report']:
        for t, n in sorted(report(a[1] if len(a) > 1 else None).items(), key=lambda kv: -kv[1]):
            print(f'{t:12s} {n / 1e9:10.1f} GB')
        return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
