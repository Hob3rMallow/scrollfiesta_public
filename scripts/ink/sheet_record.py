"""Per-sheet records: what the annotator has for each sheet and where it lives (2026-10-13; the user, after the PHerc1218
tile-cut sheet sat in the annotator for 15 h with no base map while the TM3R re-ink was reported complete: "Shore all of
this up ... so this can't happen again. Ideally, per-sheet, we have a json record or something indicating what we have
and what is where. I feel like that's what's missing here.").

A record is DERIVED from what is on disk, never hand-kept, so it cannot drift from the truth; tools refresh it after
they change a sheet and anyone can rebuild it at any time:

  - the sheet: configs/ink/readerv2_annotate.json "sheets" (prefix, box, scroll, provenance note, accepted close-ups);
  - its lines: the annotator workspace (workspace.json regions whose name starts with the prefix; their close-ups,
    history snapshots and previews), each line's base map (base_prob.npy + region.json checks.base_sha256 against the
    configured base model), catalogue maps, fine-tune maps (ft_maps/*_ftall-<run>_*), labels (labels/<line>_*);
  - where the parts are: the layers zarr + its report, the block inkall it came from, the strip ledger, the published
    maps, and (--worker) the worker mirror's copy of the zarr chunks and the lines;
  - what is pending: the orchestrator's live jobs whose name or argv names the sheet's prefix, box or sheet;
  - the audit: every served line must carry the configured base (else `no_base` / `stale_base`, an error unless a
    live job is making it: `base_pending`), the zarr must exist, no .partial map may be left behind.

Records land in the data layout's sheet folder (D:/vesuvius/scrolls/<SCROLL>/sheets/<sheet>/sheet_record.json, KEEP;
scripts/layout.py) with a per-scroll index.json beside the sheet folders.

    python/.venv/Scripts/python.exe scripts/ink/sheet_record.py build [SHEET ...] [--worker] [--no-jobs] [--dry]
    python/.venv/Scripts/python.exe scripts/ink/sheet_record.py audit [SHEET ...] [--worker] [--board AUTHOR]
    python/.venv/Scripts/python.exe scripts/ink/sheet_record.py show SHEET
    python/.venv/Scripts/python.exe scripts/ink/sheet_record.py --selftest

`audit` exits 1 when any served line is off the configured base with nothing live making it.  In code (a tool that
changed a sheet): `import sheet_record; sheet_record.refresh(lines=[...])` -- never raises.
Analysis tooling around the annotator (Python); it reads the deliverables and changes none of them.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import toolchain_env as TE  # noqa: E402

CONFIG = TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG')
ORCH_URL = os.environ.get('ORCH_URL', 'http://127.0.0.1:' + os.environ.get('ORCH_PORT', '8790'))
SCHEMA = 'vesuvius-sheet-record-v1'
LIVE = ('queued', 'running', 'held', 'blocked', 'interrupted')
BASE_MAKERS = ('worker_reink.py', 'basemaps', 'tm3r_reink')     # a live job with one of these in its name/argv/tags makes bases
FT_MAP = re.compile(r'_ftall-(r\d+)_')
CU_ID = re.compile(r'(cu\d{8}T\d{6}Z(?:_[0-9a-f]{6})?)')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def utc(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec='seconds')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False, default=str), encoding='utf-8')
    os.replace(tmp, path)


def clean(v):
    """JSON-safe: NaN / inf (region.json can carry a NaN pearson) become None."""
    if isinstance(v, float) and (v != v or v in (float('inf'), float('-inf'))):
        return None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


def non_finite(v, path=''):
    """Key paths holding NaN / inf: Python's json writes them as bare NaN / Infinity, which strict JSON readers refuse
    (2026-10-13: readerv2_annotate's base step stored base_vs_published_bq_pearson = NaN where no published map exists,
    worker_reink copied it into 48 region.json files, and close-up accepts broke on them)."""
    if isinstance(v, float) and (v != v or v in (float('inf'), float('-inf'))):
        return [path or '.']
    if isinstance(v, dict):
        return [p for k, x in v.items() for p in non_finite(x, f'{path}.{k}' if path else str(k))]
    if isinstance(v, list):
        return [p for i, x in enumerate(v) for p in non_finite(x, f'{path}[{i}]')]
    return []


def rel(p):
    """Repo-relative when inside the repo (records stay readable when the drive letter changes), else as given."""
    if not p:
        return p
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(p).replace('\\', '/')


def local(p):
    p = Path(str(p))
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------------------------- what is on disk
def configured_base(cfg, scroll):
    """The base a scroll's lines must carry: config 'model', overridden by 'model_by_scroll' (readerv2_annotate.base_spec)."""
    spec = dict(cfg['model'])
    spec.update((cfg.get('model_by_scroll') or {}).get(scroll) or {})
    return dict(label=spec.get('label'), sha256=spec.get('sha256'), checkpoint=spec.get('checkpoint'))


def kind_of(r):
    """line | closeup | history | preview | closeup_ct | exploration -- only line and closeup carry a base map."""
    name = r['name']
    if r.get('preview') or r.get('pipeline_preview') or (r.get('exploration') or {}).get('draft'):
        return 'preview'
    if '_history_' in name:
        return 'history'
    if r.get('exploration'):
        return 'exploration'
    if name.startswith('cu') and name.endswith('_ct'):
        return 'closeup_ct'
    if CU_ID.search(name):
        return 'closeup'
    return 'line'


def parent_line(name):
    m = CU_ID.search(name)
    return name[:m.start()].rstrip('_') if m else name.split('_history_')[0]


def label_state(labels_dir, name):
    """The line's label files: stroke log size / count / last write, the painted masks present, bad-pixel marks."""
    out = {}
    edits = labels_dir / f'{name}_edits.jsonl'
    if edits.exists():
        st = edits.stat()
        with open(edits, 'rb') as f:
            n = sum(1 for ln in f if ln.strip())
        out.update(edit_records=n, edits_bytes=st.st_size, last_edit_utc=utc(st.st_mtime))
    masks = [k for k in ('ink', 'notink', 'unsure', 'letter') if (labels_dir / f'{name}_{k}.png').exists()]
    if masks:
        out['masks'] = masks
    if (labels_dir / f'{name}_bad.png').exists():
        out['bad_px_mask'] = True
    return out


def line_state(ws, r, base):
    """One workspace region as the record shows it: kind, size, base map (and whether it is the configured one),
    catalogue, fine-tune runs, labels, leftovers."""
    d = ws / r['dir']
    reg = {}
    if (d / 'region.json').exists():
        try:
            reg = read(d / 'region.json')
        except (OSError, ValueError) as e:
            reg = {'_error': str(e)}
    kind = kind_of(dict(r, **{k: reg[k] for k in ('exploration',) if k in reg}))
    checks = reg.get('checks') or {}
    s = dict(name=r['name'], kind=kind, dir=rel(d), width=reg.get('width', r.get('width')),
             height=reg.get('height', r.get('height')), page_box=reg.get('page_box', r.get('page_box')),
             surface_px=reg.get('surface_px'), built_utc=reg.get('built_utc'))
    if kind in ('closeup', 'history'):
        s['of_line'] = parent_line(r['name'])
    if reg.get('_error'):
        s['region_json_error'] = reg['_error']
    bad = non_finite(reg) + [f'workspace.json:{p}' for p in non_finite(r)]
    if bad:
        s['non_finite'] = bad
    bp = d / 'base_prob.npy'
    sha = checks.get('base_sha256')
    s['base'] = dict(sha12=sha[:12] if sha else None, file=bp.exists(),
                     made_utc=utc(bp.stat().st_mtime) if bp.exists() else None,
                     configured=bool(sha and bp.exists() and sha == base['sha256']),
                     label=base['label'] if sha and sha == base['sha256'] else None,
                     forward_share_ge_05=checks.get('forward_share_ge_05'), source=checks.get('base_source'))
    if (d / 'superseded_base').is_dir():
        s['base']['superseded'] = sorted(p.name for p in (d / 'superseded_base').iterdir())
    cat = d / 'maps' / 'catalog.json'
    if cat.exists():
        try:
            c = read(cat)
            items = c if isinstance(c, list) else c.get('maps', [])
            s['catalog'] = [m.get('id') for m in items if isinstance(m, dict)]
        except (OSError, ValueError) as e:
            s['catalog_error'] = str(e)
    ft = d / 'ft_maps'
    if ft.is_dir():
        names = [p.name for p in ft.iterdir()]
        s['finetunes'] = sorted({m.group(1) for n in names if n.endswith('.tif') for m in [FT_MAP.search(n)] if m},
                                key=lambda x: int(x[1:]))
        partial = sorted(n for n in names if n.endswith('.partial'))
        if partial:
            s['partial_files'] = partial
    lab = label_state(ws / 'labels', r['name'])
    if lab:
        s['labels'] = lab
    if reg.get('zarr'):
        s['zarr'] = rel(reg['zarr'])
    return s, reg


def sheet_paths(regs, entry, cfg):
    """Where the sheet's parts are, from its lines' region.json (zarr, layers report, ledger) and the reports they name."""
    w = {}
    first = next((g for g in regs if g.get('zarr')), {})
    if first.get('zarr'):
        z = local(first['zarr'])
        w['layers_zarr'] = dict(path=rel(z), exists=z.exists())
        meta = z / '.zarray'
        if meta.exists():
            m = read(meta)
            w['layers_zarr'].update(shape=m.get('shape'), chunks=m.get('chunks'))
    if first.get('layers_report'):
        rp = local(first['layers_report'])
        w['layers_report'] = rel(rp)
        if rp.exists():
            try:
                rr = read(rp)
                w['layers_zarr'] = dict(w.get('layers_zarr') or {}, chunks_written=rr.get('chunks_written'))
                if rr.get('blocks_from'):
                    w['ink_blocks'] = rel(rr['blocks_from'])
                    w['region_job'] = rel(Path(rr['blocks_from']).parent)
            except (OSError, ValueError):
                pass
    if first.get('ledger'):
        lp = local(first['ledger'])
        w['strip_ledger'] = dict(path=rel(lp), exists=lp.exists())
        if lp.exists():
            try:
                led = read(lp)
                w['strip_ledger'].update(lines=led.get('lines'), pieces=led.get('pieces'),
                                         main_area_vox2=led.get('main_area_vox2'), tray_area_vox2=led.get('tray_area_vox2'))
                if led.get('layout'):
                    w['strip_layout'] = rel(led['layout'])
                if led.get('texture'):
                    w['ct_texture'] = rel(led['texture'])
            except (OSError, ValueError):
                pass
    outs, label = entry.get('ink_outs'), entry.get('publish_label')
    if outs and label:
        pub = local(outs) / f'{entry["sheet"]}_{label}_bestquality_ink.tif'
        w['published_map'] = dict(model=entry.get('published_model') or entry.get('model_tag'), path=rel(pub),
                                  exists=pub.exists())
    w['annotator_workspace'] = rel(local(cfg['workspace']))
    return w


# ---------------------------------------------------------------------------------------------- the orchestrator
def orch_get(path, timeout=20):
    import urllib.request
    with urllib.request.urlopen(ORCH_URL + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def live_jobs(get=orch_get):
    """The orchestrator's live jobs with their argv (the listing has names only; a re-ink job's name carries its TAG,
    not the lines). None when the orchestrator does not answer."""
    try:
        listing = get('/api/jobs?limit=1200')
    except Exception:
        return None
    out = []
    for j in listing:
        if j.get('state') not in LIVE:
            continue
        try:
            full = get(f'/api/jobs/{j["id"]}')
            full = full.get('job', full)
        except Exception:
            full = j
        tags = j.get('tags') or full.get('tags') or []
        out.append(dict(id=j['id'], state=j.get('state'), owner=j.get('owner'), name=j.get('name'),
                        reason=j.get('reason'), tags=tags,
                        text=' '.join([str(j.get('name') or '')] + [str(a) for a in (full.get('argv') or [])]
                                      + [str(t) for t in tags])))
    return out


def jobs_for(jobs, keys):
    if jobs is None:
        return None
    ks = [k.lower() for k in keys if k]
    return [{k: j[k] for k in ('id', 'state', 'owner', 'name', 'reason')} | dict(_text=j['text'])
            for j in jobs if any(k in j['text'].lower() for k in ks)]


# ---------------------------------------------------------------------------------------------- the worker mirror
def worker_state(zarr_rel, names, machine=None, workspace=None):
    """Count mirrored chunks and served regions on the chosen worker."""
    import shlex
    try:
        sys.path.insert(0, str(ROOT / 'scripts' / 'orchestrator'))
        import remote_job as RJ
        m = RJ.machine(TE.ssh_worker(machine))
        ws = RJ.remote_path(m, workspace or read(CONFIG)['workspace'])
        zarr = RJ.remote_path(m, zarr_rel)
    except (OSError, ValueError, SystemExit) as exc:
        return dict(error=str(exc))
    py = ("import json, os, pathlib, sys\n"
          "ws, zarr = map(pathlib.Path, sys.argv[1:3])\n"
          "regions = {r['name'] for r in json.loads((ws/'workspace.json').read_text())['regions']}\n"
          "print('ZARR', sum(not n.startswith('.z') for _,_,files in os.walk(zarr) for n in files) "
          "if zarr.is_dir() else 'none')\n"
          "print('REG', *(n for n in sys.argv[3:] if (ws/'regions'/n).is_dir()))\n"
          "print('WS', *(n for n in sys.argv[3:] if n in regions))")
    command = shlex.join([m['python'], '-c', py, ws, zarr, *names])
    script = f'cd {RJ.shell_path(m["root"])} && {command}'
    try:
        rc, out, err = RJ.ssh(m, script, timeout=120)
    except Exception as e:
        return dict(error=str(e)[:200])
    if rc != 0:
        return dict(error=f'ssh {rc}: {err.strip()[:200]}')
    o = {ln.split(' ', 1)[0]: (ln.split(' ', 1) + [''])[1].strip() for ln in out.decode('utf-8', 'replace').splitlines()}
    z = o.get('ZARR', 'none')
    return dict(checked_utc=now(), zarr_chunks=None if z in ('none', '') else int(z),
                regions=sorted(o.get('REG', '').split()), workspace_entries=sorted(o.get('WS', '').split()))


# ---------------------------------------------------------------------------------------------- record + audit
def audit(rec):
    """The record's flags, worst first. A served line (kind line / closeup) off the configured base is an ERROR unless
    a live job names it (then `base_pending`, a warning): the failure the user hit on 2026-10-13."""
    flags = []
    base = rec['base']['configured']
    jobs = rec.get('jobs')
    makers = [j for j in (jobs or []) if any(k in j.get('_text', '').lower() for k in BASE_MAKERS)]
    pend = ' '.join(j['_text'] for j in makers).lower()     # a close-up or map job naming a line does not make its base
    missing, stale, pending = [], [], []
    for ln in rec['lines']:
        if ln['kind'] not in ('line', 'closeup'):
            continue
        b = ln['base']
        if b['configured']:
            continue
        if ln['name'].lower() in pend:
            pending.append(ln['name'])
        elif not b['file'] or not b['sha12']:
            missing.append(ln['name'])
        else:
            stale.append(ln['name'])
    tag = f"{base['label']} {(base['sha256'] or '')[:12]}"
    if missing:
        flags.append(dict(level='error', code='no_base', lines=missing,
                          text=f'{len(missing)} served line(s) have NO base map; the configured base is {tag}. '
                               f'Queue: scripts/ink/worker_reink.py queue {rec["scroll"]} <TAG> --prefix {rec["prefix"]}'))
    if stale:
        flags.append(dict(level='error', code='stale_base', lines=stale,
                          text=f'{len(stale)} served line(s) carry a base that is not the configured {tag}'))
    if pending:
        ids = sorted({j['id'] for j in makers if any(n.lower() in j['_text'].lower() for n in pending)})
        flags.append(dict(level='warn', code='base_pending', lines=pending, jobs=ids,
                          text=f'{len(pending)} line(s) off the configured base, being made by job(s) {ids}'))
    z = rec['where'].get('layers_zarr') or {}
    if z and not z.get('exists'):
        flags.append(dict(level='error', code='zarr_missing', text=f'the layers zarr is gone: {z.get("path")}'))
    pub = rec['where'].get('published_map') or {}
    if pub and not pub.get('exists'):
        flags.append(dict(level='warn', code='published_missing', text=f'published map missing: {pub.get("path")}'))
    nan = [ln['name'] for ln in rec['lines'] if ln.get('non_finite')]
    if nan:
        keys = sorted({k for ln in rec['lines'] for k in ln.get('non_finite', [])})
        flags.append(dict(level='warn', code='non_finite_json', lines=nan, keys=keys,
                          text=f'{len(nan)} region record(s) hold NaN/Infinity ({", ".join(keys)}): invalid strict JSON '
                               '(broke close-up accepts on 2026-10-13); the writer should store null'))
    partial = [f'{ln["name"]}: {p}' for ln in rec['lines'] for p in ln.get('partial_files', [])]
    if partial:
        flags.append(dict(level='warn', code='partial_files', files=partial,
                          text=f'{len(partial)} .partial map file(s) left by an interrupted map job'))
    if jobs is None:
        flags.append(dict(level='info', code='no_orchestrator', text='the orchestrator did not answer: pending jobs unknown'))
    worker = rec['where'].get('worker_mirror')
    if worker and not worker.get('error'):
        served = [ln['name'] for ln in rec['lines'] if ln['kind'] in ('line', 'closeup')]
        absent = [n for n in served if n not in worker.get('regions', [])]
        if worker.get('zarr_chunks') is None or absent:
            flags.append(dict(level='info', code='worker_partial',
                              text=f'worker mirror: zarr chunks {worker.get("zarr_chunks")}, {len(absent)} of {len(served)} '
                                   'served lines absent (worker_reink chunks/prep push them)'))
    order = dict(error=0, warn=1, info=2)
    return sorted(flags, key=lambda f: order[f['level']])


def build_record(entry, cfg, spec, ws, jobs, worker=False):
    """The record of one configured sheet."""
    prefix, scroll = entry['prefix'], entry['scroll']
    base = configured_base(cfg, scroll)
    regions = [r for r in spec.get('regions', []) if r['name'].startswith(prefix)]
    cu_ids = {m.group(1) for r in regions for m in [CU_ID.search(r['name'])] if m}
    cu_ids |= {p.get('id') for p in entry.get('patches') or [] if p.get('id')}
    regions += [r for r in spec.get('regions', []) if kind_of(r) == 'closeup_ct'
                and any(r['name'].startswith(c) for c in cu_ids) and r not in regions]
    lines, regs = [], []
    for r in regions:
        s, reg = line_state(ws, r, base)
        lines.append(s)
        regs.append(reg)
    served = [s for s in lines if s['kind'] in ('line', 'closeup')]
    rec = dict(schema=SCHEMA, sheet=entry['sheet'], scroll=scroll, box=entry.get('box'), prefix=prefix,
               record=dict(updated_utc=now(), by='scripts/ink/sheet_record.py', config=rel(CONFIG)),
               provenance=dict(added=entry.get('_added'), z_top_to_bottom=entry.get('z_top_to_bottom')),
               base=dict(configured=base, lines_served=len(served),
                         lines_on_configured=sum(1 for s in served if s['base']['configured'])),
               where=sheet_paths(regs, entry, cfg),
               closeups=[dict(id=p.get('id'), line=p.get('line'), model=p.get('model'), closeup=p.get('closeup'),
                              created_utc=p.get('created_utc'), accepted=True) for p in entry.get('patches') or []],
               lines=lines)
    runs = sorted({r for s in served for r in s.get('finetunes', [])}, key=lambda x: int(x[1:]))
    rec['finetunes'] = []
    for run in runs:
        st = ws / 'finetune' / run / 'status.json'
        info = read(st) if st.exists() else {}
        rec['finetunes'].append(dict(run=run, lines_with_maps=sum(1 for s in served if run in s.get('finetunes', [])),
                                     done=info.get('done'), stage=info.get('stage'), finished_utc=info.get('finished_utc'),
                                     leave_one_out=info.get('leave_one_out')))
    rec['jobs'] = jobs_for(jobs, [prefix, entry.get('box'), entry['sheet']])
    if worker and rec['where'].get('layers_zarr', {}).get('path'):
        rec['where']['worker_mirror'] = worker_state(rec['where']['layers_zarr']['path'].rsplit('/0', 1)[0] + '/0',
                                               [s['name'] for s in served], workspace=ws)
    rec['audit'] = audit(rec)
    return clean(rec)


def public(rec):
    """The record as written: the job argv text is only for matching."""
    out = dict(rec)
    if out.get('jobs') is not None:
        out['jobs'] = [{k: v for k, v in j.items() if k != '_text'} for j in out['jobs']]
    return out


def record_path(scroll, sheet, data_root=None):
    import layout
    return layout.sheets_dir(scroll, data_root) / sheet / 'sheet_record.json'


def write_record(rec, data_root=None):
    import layout
    path = record_path(rec['scroll'], rec['sheet'], data_root)
    layout.write_readme(path.parent, f'{rec["scroll"]} / sheets / {rec["sheet"]}',
                        'The sheet\'s record (sheet_record.json: what the annotator has for this sheet and where every part '
                        'lives; derived from disk by scripts/ink/sheet_record.py, rebuilt by the tools that change the '
                        'sheet), and its strip pages, CT pages and tifxyz exports.', 'KEEP', 'scripts/ink/sheet_record.py')
    write_atomic(path, public(rec))
    return path


def write_index(recs, data_root=None):
    """Per scroll: sheets/index.json lists every recorded sheet with its counts and worst flag."""
    import layout
    by = {}
    for r in recs:
        by.setdefault(r['scroll'], []).append(r)
    paths = []
    for scroll, rs in by.items():
        p = layout.sheets_dir(scroll, data_root) / 'index.json'
        old = read(p) if p.exists() else dict(sheets={})
        sheets = old.get('sheets') or {}
        for r in rs:
            sheets[r['sheet']] = dict(record=f'{r["sheet"]}/sheet_record.json', updated_utc=r['record']['updated_utc'],
                                      lines_served=r['base']['lines_served'],
                                      lines_on_configured=r['base']['lines_on_configured'],
                                      flags=[f'{f["level"]}:{f["code"]}' for f in r['audit']])
        write_atomic(p, dict(schema='vesuvius-sheet-index-v1', scroll=scroll, updated_utc=now(), sheets=sheets))
        paths.append(p)
    return paths


def load(cfg_path=None):
    cfg = read(cfg_path or CONFIG)
    ws = local(cfg['workspace'])
    return cfg, read(ws / 'workspace.json'), ws


def sheet_keys(e):
    """The names a configured sheet answers to: sheet, prefix, box, and its scroll (= every sheet of that scroll)."""
    return {k for k in (e['sheet'], e['prefix'], e.get('box'), e.get('scroll')) if k}


def select(cfg, names=(), lines=()):
    """The configured sheets named (by sheet, prefix, box or scroll), or owning one of the lines, or all of them."""
    out = []
    for e in cfg.get('sheets') or []:
        if (not names and not lines) or sheet_keys(e) & set(names) or any(ln.startswith(e['prefix']) for ln in lines):
            out.append(e)
    return out


def unknown_names(cfg, names):
    """The names that select no configured sheet. 2026-10-13: `audit --scroll PHerc1218` (no such flag; the scroll
    name then matched no sheet) printed "0 sheet(s), 0 with errors" and exited 0 -- an audit of nothing must not read
    as a clean audit."""
    known = set().union(*(sheet_keys(e) for e in cfg.get('sheets') or [])) if cfg.get('sheets') else set()
    return [n for n in names if n not in known]


CLI_FLAGS = ('--worker', '--no-jobs', '--dry')


def parse_cli(rest):
    """(names, board, problems) of build / audit / show's arguments; problems = unknown flags and a --board without
    its author."""
    names, board, problems = [], None, []
    i = 0
    while i < len(rest):
        x = rest[i]
        if x == '--board':
            if i + 1 >= len(rest) or rest[i + 1].startswith('--'):
                problems.append('--board needs an author')
            else:
                board = rest[i + 1]
                i += 1
        elif x.startswith('--'):
            if x not in CLI_FLAGS:
                problems.append(f'unknown option {x} (options: {", ".join(CLI_FLAGS + ("--board AUTHOR",))})')
        else:
            names.append(x)
        i += 1
    return names, board, problems


def build(names=(), lines=(), worker=False, jobs=True, write=True, cfg_path=None, data_root=None, get=orch_get):
    cfg, spec, ws = load(cfg_path)
    live = live_jobs(get) if jobs else []
    recs = [build_record(e, cfg, spec, ws, live, worker) for e in select(cfg, names, lines)]
    if write:
        for r in recs:
            r['record']['path'] = str(write_record(r, data_root))
        write_index(recs, data_root)
    return recs


def refresh(lines=(), sheets=(), **kw):
    """For a tool that just changed lines or sheets: rebuild their records; never raises (a record must not fail the
    tool that feeds it). Returns the paths written, or the error text."""
    try:
        return [r['record'].get('path') for r in build(names=sheets, lines=lines, **kw)]
    except Exception as e:                          # noqa: BLE001 (the caller's work is done; the record is a report)
        return f'sheet_record.refresh failed: {e}'


def summary(rec):
    b = rec['base']
    out = [f'{rec["sheet"]} ({rec["scroll"]}, box {rec["box"]}): {b["lines_on_configured"]}/{b["lines_served"]} served '
           f'lines on {b["configured"]["label"]} {(b["configured"]["sha256"] or "")[:12]}']
    kinds = {}
    for ln in rec['lines']:
        kinds[ln['kind']] = kinds.get(ln['kind'], 0) + 1
    out.append('  regions: ' + ', '.join(f'{k} {n}' for k, n in sorted(kinds.items())))
    w = rec['where']
    if w.get('layers_zarr'):
        out.append(f'  zarr {w["layers_zarr"].get("path")} (exists {w["layers_zarr"].get("exists")}, '
                   f'{w["layers_zarr"].get("chunks_written")} chunks)')
    if w.get('worker_mirror'):
        out.append(f'  worker mirror {json.dumps({k: v for k, v in w["worker_mirror"].items() if k != "regions"})[:200]}')
    if rec['finetunes']:
        out.append('  fine-tunes: ' + ', '.join(f'{f["run"]} ({f["lines_with_maps"]} lines, done {f["done"]})'
                                               for f in rec['finetunes']))
    if rec.get('jobs'):
        out.append('  live jobs: ' + ', '.join(f'{j["id"]} {j["state"]}' for j in rec['jobs']))
    for f in rec['audit']:
        out.append(f'  [{f["level"]}] {f["code"]}: {f["text"]}' + (f' -- {", ".join(f["lines"][:6])}'
                                                                 + (' ...' if len(f['lines']) > 6 else '')
                                                                 if f.get('lines') else ''))
    if rec['record'].get('path'):
        out.append(f'  record {rec["record"]["path"]}')
    return '\n'.join(out)


def post_board(rec, author):
    """One board notice per sheet with an error, keyed on its flags (the same flags again is a no-op)."""
    import urllib.request
    errs = [f for f in rec['audit'] if f['level'] == 'error']
    if not errs:
        return None
    key = hashlib.sha1(json.dumps([(f['code'], f.get('lines')) for f in errs]).encode()).hexdigest()[:12]
    body = dict(author=author, to='all', topic='ink', message_key=f'sheet_record:{rec["sheet"]}:{key}',
                text='SHEET RECORD AUDIT: ' + summary(rec))
    req = urllib.request.Request(ORCH_URL + '/api/board', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode()).get('id')


# ---------------------------------------------------------------------------------------------- selftest
def selftest():
    import selftest_scratch as SS
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)
            print('FAIL', what)

    good, old = 'a' * 64, 'b' * 64
    with SS.scratch('sheet_record') as root:
        ws, data = root / 'ws', root / 'data'
        zarr = root / 'boxes' / 'S1_c21tc' / 'layers.zarr' / '0'
        zarr.mkdir(parents=True)
        (zarr / '.zarray').write_text(json.dumps(dict(shape=[21, 100, 200], chunks=[21, 128, 128])))
        cfg = dict(workspace=str(ws), model=dict(checkpoint='m.pth', sha256=good, label='TM3R'),
                   sheets=[dict(prefix='S1c21tc_z1', box='S1_c21tc_z1', scroll='S1', sheet='S1_c21_z1_tc',
                                patches=[dict(id='cu20261013T000000Z_aaaaaa', line='S1c21tc_z1_line01')]),
                           dict(prefix='S1c21_z1', box='S1_c21_z1', scroll='S1', sheet='S1_c21_z1')])
        regions = []

        def line(name, sha=None, base_file=False, ft=(), partial=False, **extra):
            d = ws / 'regions' / name
            (d / 'maps').mkdir(parents=True)
            checks = dict(base_sha256=sha) if sha else {}
            write_atomic(d / 'region.json', dict(name=name, zarr=str(zarr), width=10, height=5, checks=checks))
            write_atomic(d / 'maps' / 'catalog.json', [dict(id='rv2_bq')])
            if base_file:
                (d / 'base_prob.npy').write_bytes(b'x')
            if ft or partial:
                (d / 'ft_maps').mkdir()
            for run in ft:
                (d / 'ft_maps' / f'{name}_k+00_ftall-{run}_readerv2bq.tif').write_bytes(b'x')
            if partial:
                (d / 'ft_maps' / f'{name}_k+00_ftall-r9_readerv2bq.partial').write_bytes(b'x')
            regions.append(dict(name=name, dir=f'regions/{name}', scroll='S1', **extra))

        line('S1c21_z1_line01', good, True, ft=('r9', 'r10'))                  # main sheet, on the base
        reg1 = ws / 'regions' / 'S1c21_z1_line01' / 'region.json'                # + a NaN check, as worker_reink copied it
        reg1.write_text(json.dumps(dict(read(reg1), checks=dict(base_sha256=good, base_vs_published_bq_pearson=float('nan')))),
                        encoding='utf-8')
        line('S1c21_z1_line02', old, True, partial=True)                       # stale base + a leftover .partial
        line('S1c21_z1_line02_history_0123456789', old, True)                  # history: never audited
        line('S1c21tc_z1_line01')                                              # tc: no base at all
        line('S1c21tc_z1_line02')                                              # tc: no base, a live job makes it
        line('S1c21tc_z1_line01_cu20261013T000000Z_aaaaaa', good, True)        # close-up on the base
        regions.append(dict(name='cu20261013T000000Z_aaaaaa_ct', dir='regions/cu_ct', scroll='S1', sheet='cu_ct'))
        write_atomic(ws / 'workspace.json', dict(regions=regions))
        (ws / 'labels').mkdir()
        (ws / 'labels' / 'S1c21tc_z1_line01_edits.jsonl').write_text('{"a":1}\n{"a":2}\n')
        (ws / 'labels' / 'S1c21tc_z1_line01_ink.png').write_bytes(b'x')
        (ws / 'finetune' / 'r10').mkdir(parents=True)
        write_atomic(ws / 'finetune' / 'r10' / 'status.json', dict(done=True, stage='done'))
        cfg_path = root / 'cfg.json'
        write_atomic(cfg_path, cfg)

        jobs_listing = [dict(id=7, state='queued', name='TM3R re-ink S1 t: post', owner='o'),
                        dict(id=8, state='succeeded', name='old S1c21tc_z1_line01', owner='o'),
                        dict(id=9, state='running', name='annotator: close-up of S1c21tc_z1_line01 [0 0 9 9]', owner='a')]
        argv = {7: ['worker_reink.py', 'post', 'S1', 'S1c21tc_z1_line02']}

        def get(path):
            if path.startswith('/api/jobs?'):
                return jobs_listing
            jid = int(path.rsplit('/', 1)[1])
            return dict(job=dict(id=jid, argv=argv.get(jid, [])))

        recs = {r['sheet']: r for r in build(cfg_path=cfg_path, data_root=data, get=get)}
        check(set(recs) == {'S1_c21_z1_tc', 'S1_c21_z1'}, f'both sheets recorded: {sorted(recs)}')
        tc, main = recs['S1_c21_z1_tc'], recs['S1_c21_z1']
        kinds = {ln['name']: ln['kind'] for ln in tc['lines']}
        check(kinds == {'S1c21tc_z1_line01': 'line', 'S1c21tc_z1_line02': 'line',
                        'S1c21tc_z1_line01_cu20261013T000000Z_aaaaaa': 'closeup',
                        'cu20261013T000000Z_aaaaaa_ct': 'closeup_ct'}, f'tc kinds {kinds}')
        codes = {f['code']: f for f in tc['audit']}
        check(codes.get('no_base', {}).get('lines') == ['S1c21tc_z1_line01'], f'tc no_base {codes.get("no_base")}')
        check(codes.get('base_pending', {}).get('jobs') == [7], f'tc pending via argv {codes.get("base_pending")}')
        check(tc['audit'][0]['level'] == 'error', 'errors first')
        check(tc['base']['lines_served'] == 3 and tc['base']['lines_on_configured'] == 1, f'tc counts {tc["base"]}')
        l1 = next(ln for ln in tc['lines'] if ln['name'] == 'S1c21tc_z1_line01')
        check(l1['labels'].get('edit_records') == 2 and l1['labels'].get('masks') == ['ink'], f'labels {l1["labels"]}')
        check([j['id'] for j in tc['jobs']] == [7, 9], f'the live jobs that name the sheet: {tc["jobs"]}')
        # job 9 (a close-up of line01) names line01 but makes no base: line01 stays an error, not pending
        check(codes.get('base_pending', {}).get('lines') == ['S1c21tc_z1_line02'], 'a close-up job is not a base maker')
        mcodes = {f['code'] for f in main['audit']}
        check(mcodes == {'stale_base', 'partial_files', 'non_finite_json'}, f'main flags {mcodes}')
        nf = next(f for f in main['audit'] if f['code'] == 'non_finite_json')
        check(nf['lines'] == ['S1c21_z1_line01'] and nf['keys'] == ['checks.base_vs_published_bq_pearson'], f'NaN flag {nf}')
        check(json.loads((data / 'scrolls' / 'S1' / 'sheets' / 'S1_c21_z1' / 'sheet_record.json').read_text(),
                         parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))) is not None,
              'the record itself is strict JSON')
        stale = next(f for f in main['audit'] if f['code'] == 'stale_base')
        check(stale['lines'] == ['S1c21_z1_line02'], 'the history snapshot is never audited')
        check([f['run'] for f in main['finetunes']] == ['r9', 'r10'] and main['finetunes'][1]['done'] is True,
              f'fine-tunes in run order {main["finetunes"]}')
        check(main['where']['layers_zarr']['exists'] and main['where']['layers_zarr']['shape'] == [21, 100, 200],
              f'zarr {main["where"].get("layers_zarr")}')
        p = data / 'scrolls' / 'S1' / 'sheets' / 'S1_c21_z1_tc' / 'sheet_record.json'
        check(p.exists() and (p.parent / 'README.md').exists(), 'record + README in the layout sheet folder')
        on_disk = read(p)
        check(all('_text' not in j for j in on_disk['jobs']), 'argv text is not written')
        idx = read(data / 'scrolls' / 'S1' / 'sheets' / 'index.json')
        check(set(idx['sheets']) == {'S1_c21_z1_tc', 'S1_c21_z1'} and
              'error:no_base' in idx['sheets']['S1_c21_z1_tc']['flags'], f'index {idx}')
        # a refresh by line touches only that line's sheet and keeps the other in the index
        paths = refresh(lines=['S1c21_z1_line01'], cfg_path=cfg_path, data_root=data, get=get)
        check(isinstance(paths, list) and len(paths) == 1 and 'S1_c21_z1' in paths[0], f'refresh by line {paths}')
        check(set(read(data / 'scrolls' / 'S1' / 'sheets' / 'index.json')['sheets']) == {'S1_c21_z1_tc', 'S1_c21_z1'},
              'the index keeps sheets a refresh did not touch')
        # the orchestrator down: records still build, the audit says jobs are unknown and pending lines are errors
        def down(path):
            raise OSError('no service')
        r2 = build(names=['S1_c21_z1_tc'], cfg_path=cfg_path, data_root=data, get=down, write=False)[0]
        c2 = {f['code']: f for f in r2['audit']}
        check(r2['jobs'] is None and 'no_orchestrator' in c2 and len(c2['no_base']['lines']) == 2, f'orch down {c2}')
        # the fix: give the tc line the base -> its error clears
        (ws / 'regions' / 'S1c21tc_z1_line01' / 'base_prob.npy').write_bytes(b'x')
        write_atomic(ws / 'regions' / 'S1c21tc_z1_line01' / 'region.json',
                     dict(name='S1c21tc_z1_line01', zarr=str(zarr), checks=dict(base_sha256=good)))
        r3 = build(names=['S1c21tc_z1'], cfg_path=cfg_path, data_root=data, get=get, write=False)[0]
        check('no_base' not in {f['code'] for f in r3['audit']}, f'fixed line clears {r3["audit"]}')
        check(refresh(lines=['x'], cfg_path=root / 'missing.json') .startswith('sheet_record.refresh failed'),
              'refresh never raises')
        # NaN in region.json checks (a real case) is written as null
        check(clean(dict(a=float('nan'), b=[1.0, float('inf')])) == dict(a=None, b=[1.0, None]), 'NaN cleaned')
        check(parent_line('L_line09_cu20261013T034806Z_45e0f1') == 'L_line09' and
              parent_line('L_line07_history_c6e99cc082') == 'L_line07', 'parent line')
        # a scroll name selects that scroll's sheets; a name nothing answers to, or an unknown option, is an error
        # (2026-10-13: `audit --scroll PHerc1218` audited nothing and exited 0)
        check({e['sheet'] for e in select(cfg, ['S1'])} == {'S1_c21_z1_tc', 'S1_c21_z1'}, 'a scroll selects its sheets')
        check(unknown_names(cfg, ['S1', 'S1c21tc_z1', 'S1_c21_z1_tc', 'S1_c21tc_z1']) == [], 'every key is known')
        check(unknown_names(cfg, ['PHerc1218', 'S1']) == ['PHerc1218'], 'an unknown name is reported')
        n, b, pr = parse_cli(['--scroll', 'S1', '--board', 'me', '--worker'])
        check(n == ['S1'] and b == 'me' and len(pr) == 1 and '--scroll' in pr[0], f'parse_cli {n} {b} {pr}')
        check(parse_cli(['S1', '--board'])[2] == ['--board needs an author'], 'a --board without its author')
    print(f'sheet_record selftest: {len(fails)} failure(s)')
    return 1 if fails else 0


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] in ('--selftest', 'selftest'):
        return selftest()
    cmd, rest = a[0], a[1:]
    if cmd not in ('build', 'audit', 'show'):
        raise SystemExit(__doc__)
    names, board, problems = parse_cli(rest)
    cfg, _, _ = load()
    missing = unknown_names(cfg, names)
    if missing:
        known = sorted({e['sheet'] for e in cfg.get('sheets') or []})
        problems.append(f'no configured sheet answers to {", ".join(missing)} (a sheet, prefix, box or scroll; '
                        f'sheets: {", ".join(known)})')
    if problems:
        for p in problems:
            print(f'sheet_record {cmd}: {p}', file=sys.stderr)
        return 2
    if cmd == 'show':
        for e in select(cfg, names):
            p = record_path(e['scroll'], e['sheet'])
            print(p.read_text(encoding='utf-8') if p.exists() else f'{e["sheet"]}: no record yet ({p})')
        return 0
    recs = build(names=names, worker=('--worker' in rest), jobs='--no-jobs' not in rest, write='--dry' not in rest)
    for r in recs:
        print(summary(r))
        if board:
            pid = post_board(r, board)
            if pid:
                print(f'  board #{pid}')
    if cmd == 'audit':
        bad = [r['sheet'] for r in recs if any(f['level'] == 'error' for f in r['audit'])]
        print(f'sheet_record audit: {len(recs)} sheet(s), {len(bad)} with errors' + (f': {", ".join(bad)}' if bad else ''))
        return 1 if bad else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
