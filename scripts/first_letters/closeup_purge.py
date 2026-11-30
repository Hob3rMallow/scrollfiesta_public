"""Delete removed close-ups (2026-10-30, the user: "let me add something to clean out the close-up history. i.e. everything
there that has been removed should be deleted or cancelled"; then: delete "Everything", from "a button in the annotator").

A removed close-up is a discarded or cancelled one: the annotator's Remove... on a result that was never applied. Its live
jobs are cancelled; then its workspace record (with its archived preview), its output folder, the history regions it
published and the labels painted on its preview are deleted, and the history catalogues drop it. An ACCEPTED close-up is
never touched, listed or not: Remove... on one only hides it, and the applied line is rebuilt from it. A close-up that a
kept one names (a re-evaluation's original, a replaced result) is kept too. Nothing of a sheet or a strip changes.
A tree holding a link (junction or symlink) is skipped whole: a junction tree is never deleted recursively.

    closeup_splice.py purge-removed --plan <plan.json>     what would go, with sizes; changes nothing
    closeup_splice.py purge-removed --apply <plan.json>    delete exactly the planned close-ups that are still removed
    closeup_splice.py purge-removed --plan-retired <plan.json>   (2026-10-31, the user: "We should delete close-ups for all
        removed close-ups and also all retired sheets ... we are regenerating all said sheets, and we'll make new
        closeups on them") removed close-ups, every close-up whose line's sheet the annotator no longer serves (any
        state), output folders with no workspace state older than the first served sheet, and the close-up preview /
        history labels of unserved sheets; --apply re-checks each by its reason. Line labels are never touched.
    closeup_splice.py purge-removed --plan-archived <sheet prefix> <plan.json>   (2026-11-11, the user, on PHerc0358 run 2's
        close-ups an archive took out of the strips and its dead drafts: "Delete entirely") one served sheet's close-ups
        that carry archived_utc (any state) and its discarded / cancelled / failed drafts, minus those a kept close-up
        names or a served sheet still shows; the archive's own label backups (labels/closeups/archive_<id>) stay.

The annotator runs both as orchestrator jobs (Close-ups -> Delete removed...); the plan is what its confirmation shows,
and the apply step writes <plan>.done.json with every action taken.

Every apply skips a close-up whose appended window a SERVED sheet still lists: a layers-report 'cu:' block, or a mask /
CT page / best-quality ink closeups.json entry (appended_windows; 2026-11-11). Deleting its folder would break every new
close-up and strip rebuild on that sheet. Purge the window from the sheet first."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import time

REMOVED = ('discarded', 'cancelled')
SCHEMA = 'annotator-closeup-purge-v1'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {} if default is None else default


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def is_link(path):
    return os.path.islink(path) or (hasattr(os.path, 'isjunction') and os.path.isjunction(path))


def measure(path):
    """(files, bytes, links) of a tree, never following a link."""
    files = size = 0
    links = []
    stack = [Path(path)]
    while stack:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if is_link(e.path):
                links.append(e.path)
            elif e.is_dir(follow_symlinks=False):
                stack.append(Path(e.path))
            else:
                files += 1
                try:
                    size += e.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
    return files, size, links


def live_jobs(cu):
    """Every running, queued or held orchestrator job, in three calls (a removed close-up's live jobs, whatever their age)."""
    import urllib.request
    jobs = []
    for st in ('running', 'queued', 'held'):
        got = json.loads(urllib.request.urlopen(f'{cu.ORCH}/api/jobs?state={st}&limit=5000', timeout=60).read())
        jobs += got.get('jobs', []) if isinstance(got, dict) else got
    return jobs


def removed_closeups(cu):
    """{id: state} of every discarded or cancelled close-up without an acceptance."""
    out = {}
    for p in sorted((cu.ws() / 'closeups').glob('cu*/state.json')):
        s = read(p)
        cid = s.get('id') or p.parent.name
        if s.get('state') in REMOVED and not (p.parent / 'accept.json').exists() and cid == p.parent.name:
            out[cid] = s
    return out


def named_by_kept(cu, removed):
    """{removed id: the kept close-up naming it} (a re-evaluation's original, a replaced result, ...)."""
    found = {}
    for p in sorted((cu.ws() / 'closeups').glob('cu*/*.json')):
        if p.parent.name in removed or p.name not in ('state.json', 'request.json', 'accept.json', 'closeup_config.json'):
            continue
        try:
            text = p.read_text(encoding='utf-8')
        except OSError:
            continue
        for cid in removed:
            if cid not in found and cid in text:
                found[cid] = p.parent.name
    return found


def published_regions(W, cid, dirs):
    """Names of workspace.json regions that are this close-up's: named for it, or stored in one of its folders."""
    names = []
    roots = [Path(d).resolve() for d in dirs]
    for r in read(W / 'workspace.json').get('regions', []):
        name, folder = r.get('name', ''), (W / str(r.get('dir', ''))).resolve()
        if cid in name or any(folder == root or root in folder.parents for root in roots):
            names.append(name)
    return names


def label_files(W, names):
    """The label files of these regions' namespaces (annotator_artifacts.region_label_files' rule)."""
    import annotator_artifacts as artifacts
    out = []
    for n in names:
        out += [str(p) for p in artifacts.region_label_files(W, n)]
    return sorted(set(out))


def measure_dirs(dirs):
    files = size = 0
    links = []
    for d in dirs:
        if is_link(d):
            links.append(d)
            continue
        f, b, ln = measure(d)
        files, size, links = files + f, size + b, links + ln
    return files, size, links


def sheet_of(name):
    """The sheet prefix of a line, close-up preview or history region name ('<prefix>_lineNN...'), else None."""
    return name.split('_line')[0] if isinstance(name, str) and '_line' in name else None


def cid_utc(cid):
    """The UTC time a close-up id carries (cuYYYYMMDDTHHMMSSZ_...), or None."""
    import datetime
    try:
        return datetime.datetime.strptime(cid[2:18], '%Y%m%dT%H%M%SZ').replace(tzinfo=datetime.timezone.utc)
    except (ValueError, TypeError):
        return None


def active_sheets(cu):
    """{prefix: the earliest built_utc of its served lines} for every sheet the annotator config serves."""
    import datetime
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import toolchain_env as TE
    cfg = read(TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG'))
    W = cu.ws()
    regions = read(W / 'workspace.json').get('regions', [])
    out = {}
    for s in cfg.get('sheets', []):
        p, born = s['prefix'], None
        for r in regions:
            if r.get('name', '').startswith(p + '_line'):
                t = (read(W / str(r.get('dir', '')) / 'region.json', {}) or {}).get('built_utc')
                if t:
                    t = datetime.datetime.fromisoformat(t.replace('Z', '+00:00'))
                    born = t if born is None or t < born else born
        out[p] = born
    return out


def appended_windows(cu):
    """{close-up id: sheet} for every close-up whose appended window a SERVED sheet's append metadata still lists: a 'cu:'
    block of its layers report, or an entry of its mask / CT page / best-quality ink '<raster>.closeups.json' sidecar.
    Purged entries (kept under 'purged_blocks' / 'purged') do not count. A sheet reads every listed window
    (label_port.Sheet opens each report block's ledger, the pack builder each appended TIFF), so deleting such a close-up's
    folder breaks every new close-up and strip rebuild on that sheet (2026-11-07 and again 2026-11-11: 202 report blocks
    and 369 sidecar entries of PHerc0358 run 2, see reference_closeup_windows_referenced_by_sheet). An unreadable report
    or sidecar stops the apply: the check must not pass by not reading."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import toolchain_env as TE
    root = Path(__file__).resolve().parents[2]
    cfg = read(TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG'))

    def strict(p):
        if not p.is_file():
            return {}
        try:
            return json.loads(p.read_text(encoding='utf-8-sig'))
        except ValueError as exc:
            raise SystemExit(f'{p}: unreadable ({exc}); cannot tell which close-up windows it lists') from exc

    out = {}
    for se in cfg.get('sheets', []):
        sheet = se.get('sheet')
        ins = se.get('inputs') or {}
        if not sheet or not ins.get('report'):
            continue
        for b in strict(Path(ins['report'])).get('blocks', []):
            k = str(b.get('k', ''))
            cid = b.get('closeup') or (k[3:] if k.startswith('cu:') else None)
            if cid:
                out.setdefault(cid, sheet)
        outs = root / se['ink_outs'] if se.get('ink_outs') else None
        sides = [Path(f"{ins['mask']}.closeups.json")] if ins.get('mask') else []
        if outs is not None:
            sides += [outs / 'ct' / f'{sheet}_ct.tif.closeups.json',
                      *sorted(outs.glob(f'{sheet}_*_bestquality_ink.tif.closeups.json'))]
        for sp in sides:
            for b in strict(sp).get('blocks', []):
                if b.get('id'):
                    out.setdefault(b['id'], sheet)
    return out


def retired_selection(cu, active):
    """{id: (reason, state)}: removed close-ups (any sheet) and every close-up whose line is on a sheet the annotator no
    longer serves (any state, accepted included: the user 2026-10-31, "we are regenerating all said sheets, and we'll
    make new closeups on them"); plus [orphan ids]: output folders with no workspace state, made before the first served
    sheet was built (so on none of them)."""
    sel, states = {}, {}
    for p in sorted((cu.ws() / 'closeups').glob('cu*/state.json')):
        s = read(p) or {}
        cid = p.parent.name
        if (s.get('id') or cid) != cid:
            continue
        states[cid] = s
        sheet = sheet_of(s.get('line'))
        if sheet and sheet not in active:
            sel[cid] = ('retired_sheet', s)
    for cid, s in removed_closeups(cu).items():
        sel.setdefault(cid, ('removed', s))
    born = [t for t in active.values() if t is not None]
    first = min(born) if born else None
    orphans = [d.name for d in sorted(cu.OUT.glob('cu*')) if d.is_dir() and d.name not in states and first is not None
               and cid_utc(d.name) is not None and cid_utc(d.name) < first]
    return sel, orphans


def retired_labels(W, active):
    """Close-up preview and history-snapshot label files (top level of labels/) of sheets no longer served."""
    out = []
    for f in sorted((W / 'labels').glob('*')):
        sheet = sheet_of(f.name)
        if f.is_file() and sheet and sheet not in active and ('_cu20' in f.name or '_history_' in f.name):
            out.append(str(f))
    return out


def plan_retired(cu, path):
    """The retired-sheet purge plan (no size walks: on a busy D: they take hours; remove_tree checks links at apply)."""
    W = cu.ws()
    active = active_sheets(cu)
    sel, orphans = retired_selection(cu, active)
    kept_names = named_by_kept(cu, set(sel))
    jobs = live_jobs(cu)
    entries, skipped = [], []
    for cid, (reason, s) in sorted(sel.items()):
        if cid in kept_names:
            skipped.append(dict(id=cid, reason=f'named by the kept close-up {kept_names[cid]}'))
            continue
        dirs = [str(p) for p in (cu.cdir(cid), cu.OUT / cid, W / 'labels' / 'closeups' / cid) if p.exists()]
        regions = published_regions(W, cid, dirs)
        for r in read(W / 'workspace.json').get('regions', []):    # a preview pack stored under regions/ by its name
            d = W / str(r.get('dir', ''))
            if cid in r.get('name', '') and d.is_dir() and d.parent.resolve() == (W / 'regions').resolve() and str(d) not in dirs:
                dirs.append(str(d))
        previews = [s[k] for k in ('preview', 'draft_preview') if s.get(k)]
        live = [j['id'] for j in jobs if cid in (j.get('tags') or [])]
        entries.append(dict(id=cid, reason=reason, line=s.get('line'), state=s.get('state'), dirs=dirs, regions=regions,
                            labels=label_files(W, sorted(set(regions + previews))), files=None, bytes=None, live_jobs=live))
    for cid in orphans:
        dirs = [str(p) for p in (cu.OUT / cid, W / 'labels' / 'closeups' / cid) if p.exists()]
        entries.append(dict(id=cid, reason='orphan', line=None, state=None, dirs=dirs, regions=[], labels=[],
                            files=None, bytes=None, live_jobs=[j['id'] for j in jobs if cid in (j.get('tags') or [])]))
    doc = dict(schema=SCHEMA, mode='retired', created_utc=now(), workspace=str(W),
               active={k: (v.isoformat() if v else None) for k, v in active.items()}, closeups=entries, skipped=skipped,
               extra_labels=retired_labels(W, active),
               totals=dict(closeups=len(entries), by_reason={r: sum(1 for e in entries if e['reason'] == r)
                                                             for r in ('removed', 'retired_sheet', 'orphan')},
                           live_jobs=sum(len(e['live_jobs']) for e in entries)))
    write(path, doc)
    t = doc['totals']
    print(f"[orch] status retired-sheet purge plan: {t['closeups']} close-ups {t['by_reason']}, {len(doc['extra_labels'])} "
          f"extra labels, {t['live_jobs']} live jobs; {len(skipped)} kept; served: {sorted(active)}", flush=True)
    return doc


def shown_closeups(cu):
    """Ids of the close-ups the served sheets show: the patches of the annotator config's sheets."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import toolchain_env as TE
    cfg = read(TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG'))
    return {p.get('id') for s in cfg.get('sheets', []) if isinstance(s, dict) for p in (s.get('patches') or [])}


def archived_selection(cu, prefix):
    """{id: (reason, state)} of one served sheet's close-ups that its archive took out of the strips ('archived': the
    record carries archived_utc, whatever state it kept -- closeup_archive_sheet.py) and of its dead drafts ('removed':
    discarded or cancelled without an acceptance; 'failed').  The user, 2026-11-11, on PHerc0358 run 2's archived
    close-ups and dead drafts: "Delete entirely"."""
    sel = {}
    for p in sorted((cu.ws() / 'closeups').glob('cu*/state.json')):
        s = read(p) or {}
        cid = p.parent.name
        if (s.get('id') or cid) != cid or sheet_of(s.get('line')) != prefix:
            continue
        if s.get('archived_utc'):
            sel[cid] = ('archived', s)
        elif s.get('state') in REMOVED and not (p.parent / 'accept.json').exists():
            sel[cid] = ('removed', s)
        elif s.get('state') == 'failed':
            sel[cid] = ('failed', s)
    return sel


def plan_archived(cu, path, prefix):
    """The archived-close-up purge plan of one sheet (prefix): archived_selection minus the close-ups a kept one names and
    any close-up a served sheet still shows. No size walks (as plan_retired); remove_tree checks links at apply."""
    W = cu.ws()
    sel = archived_selection(cu, prefix)
    kept_names = named_by_kept(cu, set(sel))
    shown = shown_closeups(cu)
    jobs = live_jobs(cu)
    entries, skipped = [], []
    for cid, (reason, s) in sorted(sel.items()):
        if cid in kept_names:
            skipped.append(dict(id=cid, reason=f'named by the kept close-up {kept_names[cid]}'))
            continue
        if cid in shown:
            skipped.append(dict(id=cid, reason='a served sheet still shows it'))
            continue
        dirs = [str(p) for p in (cu.cdir(cid), cu.OUT / cid, W / 'labels' / 'closeups' / cid) if p.exists()]
        regions = published_regions(W, cid, dirs)
        for r in read(W / 'workspace.json').get('regions', []):    # a preview pack stored under regions/ by its name
            d = W / str(r.get('dir', ''))
            if cid in r.get('name', '') and d.is_dir() and d.parent.resolve() == (W / 'regions').resolve() and str(d) not in dirs:
                dirs.append(str(d))
        previews = [s[k] for k in ('preview', 'draft_preview') if s.get(k)]
        live = [j['id'] for j in jobs if cid in (j.get('tags') or [])]
        entries.append(dict(id=cid, reason=reason, line=s.get('line'), state=s.get('state'), dirs=dirs, regions=regions,
                            labels=label_files(W, sorted(set(regions + previews))), files=None, bytes=None, live_jobs=live))
    doc = dict(schema=SCHEMA, mode='archived', sheet_prefix=prefix, created_utc=now(), workspace=str(W), closeups=entries,
               skipped=skipped, extra_labels=[],
               totals=dict(closeups=len(entries), by_reason={r: sum(1 for e in entries if e['reason'] == r)
                                                             for r in ('archived', 'removed', 'failed')},
                           live_jobs=sum(len(e['live_jobs']) for e in entries)))
    write(path, doc)
    t = doc['totals']
    print(f"[orch] status archived purge plan of {prefix}: {t['closeups']} close-ups {t['by_reason']}, {t['live_jobs']} live "
          f"jobs; {len(skipped)} kept", flush=True)
    return doc


def still_selected(cu, e, active):
    """Why a planned entry may no longer be deleted (None when it may)."""
    cid = e['id']
    reason = e.get('reason', 'removed')
    if reason == 'removed':
        return None if cid in removed_closeups(cu) else 'no longer removed'
    if reason in ('archived', 'failed'):
        s = read(cu.cdir(cid) / 'state.json')
        if s is None:
            return 'its state is gone'
        if cid in shown_closeups(cu):
            return 'a served sheet shows it'
        ok = bool(s.get('archived_utc')) if reason == 'archived' else s.get('state') == 'failed'
        return None if ok else f'no longer {reason}'
    if reason == 'retired_sheet':
        s = read(cu.cdir(cid) / 'state.json')
        if s is None:
            return 'its state is gone'
        sheet = sheet_of(s.get('line'))
        return None if sheet and sheet not in active else f'its sheet {sheet} is served again'
    if reason == 'orphan':
        return None if not (cu.cdir(cid) / 'state.json').exists() else 'it has a workspace state now'
    return f'unknown reason {reason}'


def plan(cu, path):
    from concurrent.futures import ThreadPoolExecutor
    W = cu.ws()
    removed = removed_closeups(cu)
    kept_names = named_by_kept(cu, removed)
    jobs = live_jobs(cu)
    entries, skipped = [], []
    todo = {cid: [str(p) for p in (cu.cdir(cid), cu.OUT / cid, W / 'labels' / 'closeups' / cid) if p.exists()]
            for cid in removed if cid not in kept_names}
    # the walks dominate on a busy D: (one 10 GB output folder of 7,943 files took 30 s): eight at once
    with ThreadPoolExecutor(8) as pool:
        futures = {cid: pool.submit(measure_dirs, dirs) for cid, dirs in todo.items()}
        measured = {}
        for i, (cid, f) in enumerate(futures.items()):
            measured[cid] = f.result()
            print(f'[orch] progress {i + 1}/{len(futures)}', flush=True)
    for cid, s in removed.items():
        if cid in kept_names:
            skipped.append(dict(id=cid, reason=f'named by the kept close-up {kept_names[cid]}'))
            continue
        dirs = todo[cid]
        regions = published_regions(W, cid, dirs)
        previews = [s[k] for k in ('preview', 'draft_preview') if s.get(k)]
        labels = label_files(W, sorted(set(regions + previews)))
        files, size, links = measured[cid]
        live = [j['id'] for j in jobs if cid in (j.get('tags') or [])]
        entry = dict(id=cid, line=s.get('line'), state=s.get('state'),
                     removed_utc=s.get('discarded_utc') or s.get('cancelled_utc'), dirs=dirs, regions=regions,
                     labels=labels, files=files, bytes=size, live_jobs=live)
        if links:
            skipped.append(dict(entry, reason=f'holds links: {links[:3]}'))
        else:
            entries.append(entry)
    doc = dict(schema=SCHEMA, created_utc=now(), workspace=str(W), closeups=entries, skipped=skipped,
               totals=dict(closeups=len(entries), files=sum(e['files'] for e in entries),
                           bytes=sum(e['bytes'] for e in entries), live_jobs=sum(len(e['live_jobs']) for e in entries),
                           lines=len({e['line'] for e in entries})))
    write(path, doc)
    t = doc['totals']
    print(f"[orch] status {t['closeups']} removed close-ups on {t['lines']} lines: {t['bytes'] / 2**30:.2f} GiB in "
          f"{t['files']} files, {t['live_jobs']} live jobs; {len(skipped)} kept", flush=True)
    return doc


def unpublish(W, names):
    """Drop these regions from workspace.json (annotator_artifacts.publish_region's lock)."""
    from workspace_lock import locked, write_json_atomic
    with locked(W / 'explorations/workspace.lock'):
        spec = read(W / 'workspace.json')
        keep = [r for r in spec['regions'] if r['name'] not in names]
        if len(keep) != len(spec['regions']):
            spec['regions'] = keep
            write_json_atomic(W / 'workspace.json', spec)


def remove_tree(path):
    path = Path(path)
    if not path.exists():
        return 'absent'
    if is_link(path):
        os.rmdir(path) if path.is_dir() else os.unlink(path)       # the link itself, never its target
        return 'link unlinked'
    links = measure(path)[2]
    if links:
        raise RuntimeError(f'{path} holds links {links[:3]}: not deleted')
    shutil.rmtree(path)
    return 'removed'


def apply(cu, path):
    import annotator_history
    W = cu.ws()
    doc = read(path)
    if doc.get('schema') != SCHEMA or Path(doc.get('workspace', '')).resolve() != W.resolve():
        raise SystemExit(f'{path} is not a close-up purge plan for {W}')
    retired = doc.get('mode') in ('retired', 'archived')
    active = active_sheets(cu) if doc.get('mode') == 'retired' else {}
    if doc.get('mode') == 'archived':
        kept_names = named_by_kept(cu, set(archived_selection(cu, doc['sheet_prefix'])))
    elif retired:
        kept_names = named_by_kept(cu, set(retired_selection(cu, active)[0]))
    else:
        still = removed_closeups(cu)
        kept_names = named_by_kept(cu, still)
    # A close-up whose window a served sheet still appends is never deleted here (2026-11-11: the archived purge of
    # PHerc0358 run 2 deleted 369 such close-ups and every new close-up on the sheet failed until the windows were purged).
    windows = appended_windows(cu)
    # keep_labels (2026-11-11, PHerc0211 retired after its pack: the user kept "the labels"): no label file and no folder
    # under labels/ is deleted; everything else of the close-up goes as usual
    keep_labels = bool(doc.get('keep_labels'))
    labels_root = (W / 'labels').resolve()
    done = dict(schema=SCHEMA + '-done', plan=str(path), started_utc=now(), deleted=[], skipped=[], keep_labels=keep_labels)
    jobs_now = live_jobs(cu) if retired else []
    for i, e in enumerate(doc['closeups']):
        cid = e['id']
        why = still_selected(cu, e, active) if retired else (None if cid in still else 'no longer removed')
        if why is None and cid in kept_names:
            why = f'now named by {kept_names[cid]}'
        if why is None and cid in windows:
            why = (f'{windows[cid]} still appends its window (layers report / closeups.json sidecars): purge the window '
                   f'first (output/closeup_purge_dead_windows_20261107/purge_dead_windows.py), then delete')
        if why:
            done['skipped'].append(dict(id=cid, reason=why))
            continue
        print(f'[orch] status deleting {cid} ({i + 1}/{len(doc["closeups"])})', flush=True)
        actions = []
        try:
            with ExitStack() as stack:
                stack.enter_context(cu.writers.scope(cu, regions=e['regions'], closeups=[cid]))
                if (cu.cdir(cid) / 'state.json').exists():
                    stopped = cu.cancel_closeup_jobs(cid)            # records the cancel in its state
                else:                                                # an orphan: no state to record one in
                    live = [j['id'] for j in jobs_now if cid in (j.get('tags') or [])]
                    if live:
                        raise RuntimeError(f'live jobs {live} name it')
                    stopped = []
                if stopped:
                    actions.append(dict(cancelled_jobs=stopped))
                regions = published_regions(W, cid, e['dirs'])          # as they are now
                if regions:
                    unpublish(W, set(regions))
                    actions.append(dict(unpublished=regions))
                s = read(cu.cdir(cid) / 'state.json') or {}          # an orphan has none
                previews = [s[k] for k in ('preview', 'draft_preview') if s.get(k)]
                if not keep_labels:
                    for f in sorted(set(e['labels']) | set(label_files(W, sorted(set(regions + e['regions'] + previews))))):
                        if Path(f).exists():
                            Path(f).unlink()
                            actions.append(dict(label=f))
                for d in e['dirs']:
                    if keep_labels and labels_root in Path(d).resolve().parents:
                        actions.append(dict(dir=d, result='kept (labels)'))
                        continue
                    actions.append(dict(dir=d, result=remove_tree(d)))
            annotator_history.refresh(cu.cdir(cid))                     # its catalogue entries go
            (W / 'history/records' / f'{cid}.json').unlink(missing_ok=True)
            done['deleted'].append(dict(id=cid, reason=e.get('reason', 'removed'), line=e['line'], bytes=e['bytes'],
                                        actions=actions))
        except Exception as exc:
            done['skipped'].append(dict(id=cid, reason=f'{type(exc).__name__}: {exc}', actions=actions))
        write(Path(str(path) + '.done.json'), dict(done, updated_utc=now()))
    if retired and not keep_labels:                   # close-up preview / history labels of sheets still not served
        done['labels_deleted'] = []
        for f in doc.get('extra_labels', []):
            sheet = sheet_of(Path(f).name)
            if Path(f).is_file() and sheet and sheet not in active:
                Path(f).unlink()
                done['labels_deleted'].append(f)
    done['finished_utc'] = now()
    write(Path(str(path) + '.done.json'), done)
    print(f"[orch] status deleted {len(done['deleted'])} close-ups "
          f"({sum(d['bytes'] or 0 for d in done['deleted']) / 2**30:.2f} GiB measured); {len(done['skipped'])} kept"
          + (f"; {len(done.get('labels_deleted', []))} extra labels" if retired else '')
          + ('; labels kept' if keep_labels else ''), flush=True)
    return 1 if any('Error' in s.get('reason', '') or 'Exception' in s.get('reason', '') for s in done['skipped']) else 0


def main(cu, args):
    if len(args) == 2 and args[0] == '--plan':
        plan(cu, Path(args[1]))
        return 0
    if len(args) == 2 and args[0] == '--plan-retired':
        plan_retired(cu, Path(args[1]))
        return 0
    if len(args) == 3 and args[0] == '--plan-archived':
        plan_archived(cu, Path(args[2]), args[1])
        return 0
    if len(args) == 2 and args[0] == '--apply':
        return apply(cu, Path(args[1]))
    raise SystemExit('usage: closeup_splice.py purge-removed --plan <plan.json> | --plan-retired <plan.json> | '
                     '--plan-archived <sheet prefix> <plan.json> | --apply <plan.json>')


if __name__ == '__main__':
    sys.exit('run through closeup_splice.py purge-removed')
