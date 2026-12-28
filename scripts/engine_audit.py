"""Engines of record: one source of truth, and an audit that nothing runs on a superseded engine.

User 2026-10-10: "Can I ask you to please make sure that we never have another kerfuffle like this for the engines
again? We should be on the best and shiniest and smoothest or else we are dead in the water." (The kerfuffle: the ten
First Letters 21^3 boxes meshed with cube_mesh_20261005c because fl21_plan.py wrote a hard-coded engine path, while
the PHerc0211 / PHerc1203 21^3 jobs had moved to engine g four days earlier.)

configs/engines.json holds, per ROLE (mesher, grid, asm_ribbon, ink_closeup, annotator, orchestrator, ...): the
engine of RECORD (path + sha256 + why), CANDIDATES waiting for a decision (status says what), ALTERNATIVES, and every
SUPERSEDED engine of the role by sha256.

    resolve(role)                        -> {path, rel, sha256, engine}: what a config generator writes (never a constant)
    python scripts/engine_audit.py audit [--out DIR] [--no-processes]
        every region-job config and its job's frozen manifest (the roles whose stages are still to run), the other
        configs that name an executable, the desktop shortcuts, the running processes, the LIVE SCRIPTS (what the
        orchestrator's running / queued / blocked jobs and the GUI engines run, with their local imports: a binary
        named from a build folder, a superseded engine or an unregistered published one), every published engine in
        output/engines, the registry's own integrity, and the latest test-suite results of each record and
        candidate -> findings (ERROR / WARN / INFO), audit.json + REPORT.html; exit 1 when there is an ERROR
    python scripts/engine_audit.py check <job.json>      one region job (for drivers, at a band or stage start)
    python scripts/engine_audit.py resolve <role>        the record as JSON (for shell scripts)
    python scripts/engine_audit.py adopt <job.json> <role> [--apply]
        the record into a FROZEN job: copied to EXP/bin/<key>_<engine>/, manifest[key] -> it, the previous entry kept as
        <key>_before_<engine>, the config's tools/expected_sha256 updated (backup beside it). A 'band' role (the
        mesher) takes effect at the job's next mesh band; a 'stage' role only before any of its stages has a marker.
        Without --apply it prints what it would do.
    python scripts/engine_audit.py register <role> <exe> [--as candidate|alternative|superseded] [--why ..] [--status ..]
    python scripts/engine_audit.py promote <role> <engine name or path> [--why ..]   (the old record -> superseded)
    python scripts/engine_audit.py register-local <build dir> | register-local <exe> <role>
        THIS machine's engines (configs/engines.local.json, gitignored): resolve() prefers them over the
        records, which are SPICYBOY's published binaries (a fresh clone elsewhere has none of them)
    python scripts/engine_audit.py --selftest

Rules (docs: the registry's _doc): publishing an engine = adding it to configs/engines.json (record or candidate) in
the same change, with its selftest in configs/test_suite.json; config generators call resolve(); drivers call check()
before a stage; the audit runs before any campaign is launched and after any engine is published.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'configs' / 'engines.json'
OUT = ROOT / 'output' / 'engine_audit'
BS = chr(92)
# This machine's engines (2026-10-13, the toolchain port: docs/toolchain-port.md). The registry's records are
# SPICYBOY's published binaries under the gitignored output/engines/, so a fresh clone on another box has none of
# them. `register-local <build dir>` writes configs/engines.local.json (gitignored) with the binaries built there,
# sha-pinned like records, and resolve() prefers them. SPICYBOY has no such file: its resolution is unchanged.
LOCAL_REGISTRY = ('configs', 'engines.local.json')

# region_job's chain (scripts/first_letters/region_job.py CHAIN) and which roles each stage runs
STAGE_ROLES_DEFAULT = None        # taken from the registry's per-role 'stages'
ACTIVE_HOURS = 72                 # a job whose stages/ or logs/ changed within this window counts as live


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def norm(p):
    """A path as the audit compares it: absolute, forward slashes, lower case (Windows)."""
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    s = str(p.resolve()) if p.exists() else str(p)
    return s.replace(BS, '/').lower()


class Hasher:
    """sha256 of files, cached by (size, mtime) in output/engine_audit/sha_cache.json."""

    def __init__(self, cache_path=None):
        self.path = cache_path
        self.cache = {}
        if cache_path and Path(cache_path).exists():
            try:
                self.cache = json.loads(Path(cache_path).read_text(encoding='utf-8'))
            except (OSError, ValueError):
                self.cache = {}
        self.dirty = False

    def sha(self, p):
        p = Path(p)
        if not p.is_absolute():
            p = ROOT / p
        try:
            st = p.stat()
        except OSError:
            return None
        key = norm(p)
        hit = self.cache.get(key)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return hit[2]
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        self.cache[key] = [st.st_size, st.st_mtime_ns, h.hexdigest()]
        self.dirty = True
        return self.cache[key][2]

    def save(self):
        if self.path and self.dirty:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(f'{self.path}.{os.getpid()}.tmp')      # many region_job processes share the cache
            try:
                tmp.write_text(json.dumps(self.cache), encoding='utf-8')
                os.replace(tmp, self.path)
            except OSError:
                pass                                         # a lost cache write costs one more hash, nothing else


class Registry:
    def __init__(self, reg):
        self.reg = reg
        self.roles = reg['roles']
        self.by_sha = {}
        for role, r in self.roles.items():
            for state, items in (('record', [r['record']]), ('candidate', r.get('candidates', [])),
                                 ('alternative', r.get('alternatives', [])), ('superseded', r.get('superseded', []))):
                for e in items:
                    self.by_sha.setdefault(e['sha256'], []).append((role, state, e))

    def classify(self, sha, role=None):
        """(state, role, entry) of an executable's sha256: record / candidate / alternative / superseded /
        unregistered (state for the given role when one is given; a sha the role does not know is 'unregistered')."""
        hits = self.by_sha.get(sha, [])
        if role is not None:
            hits = [h for h in hits if h[0] == role]
        if not hits:
            return 'unregistered', role, None
        order = dict(record=0, candidate=1, alternative=2, superseded=3)
        hits.sort(key=lambda h: order[h[1]])
        return hits[0][1], hits[0][0], hits[0][2]

    def stage_roles(self):
        m = {}
        for role, r in self.roles.items():
            for s in r.get('stages', []):
                m.setdefault(s, []).append(role)
        return m


def load_registry(path=REGISTRY):
    return Registry(json.loads(Path(path).read_text(encoding='utf-8')))


def load_local(path=None):
    """This machine's engines {role: {engine, path, sha256, built_from, registered}} from configs/engines.local.json
    ({} without one)."""
    p = Path(path) if path else ROOT.joinpath(*LOCAL_REGISTRY)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding='utf-8')).get('roles') or {}


RUN_SPEC_ENV = 'VESUVIUS_RUN_SPEC'       # the run's own spec (a take-in plan), named by its runner for a stage's processes


def run_spec_engines(spec_path=None):
    """(spec path, {role: {path, sha256, ...}}) of the engines a run spec pins; (None, None) outside a run.

    A run's runner (annotator_take_in.py run) names its spec in VESUVIUS_RUN_SPEC for every process of a stage, so a tool
    that resolves a role inside a run gets the run's pinned engine, never the live registry (2026-10-28: a take-in's
    block converter resolved the registry's older sheet_layers_blocks and could not read the run's own renders; the
    user: take-ins should be like .borgcfg jobs). Only the spec's location travels in the environment; what runs is
    the spec's. A forwarding stub ({"moved_to": path}) is followed once."""
    p = spec_path or os.environ.get(RUN_SPEC_ENV)
    if not p:
        return None, None
    spec = json.loads(Path(p).read_text(encoding='utf-8-sig'))
    if isinstance(spec.get('moved_to'), str):
        p = spec['moved_to']
        spec = json.loads(Path(p).read_text(encoding='utf-8-sig'))
    engines = spec.get('engines')
    if not isinstance(engines, dict) or not engines:
        raise RuntimeError(f'engine_audit.resolve: the run spec {p} pins no engines ({RUN_SPEC_ENV})')
    return str(p), engines


def resolve(role, registry=None, hasher=None, local=None, run_spec=None):
    """The engine of record: {path (absolute), rel (registry path, relative or absolute), sha256, engine}.
    Raises when the file is missing or its sha256 is not the registered one -- a config must never be written from
    a stale or damaged record. A role named in configs/engines.local.json (this machine's own build) resolves to that
    entry instead, with the same checks (local=True in the result).
    Inside a run (run_spec, else VESUVIUS_RUN_SPEC; run_spec=False ignores it) the role resolves ONLY to the engine the
    run's spec pins, with the same checks (run_spec=<path> in the result); a role the spec does not pin raises."""
    sp, pins = run_spec_engines(run_spec) if run_spec is not False else (None, None)
    if pins is not None:
        if role not in pins:
            raise RuntimeError(f'engine_audit.resolve: the run spec {sp} pins no {role!r} engine -- a run takes its engines '
                               f'only from its spec (it pins {sorted(pins)})')
        e = pins[role]
        p = Path(e['path'])
        p = p if p.is_absolute() else ROOT / p
        h = (hasher or Hasher()).sha(p)
        if h is None:
            raise RuntimeError(f'engine_audit.resolve: the run spec {sp} pins {role} = {e["path"]}, which does not exist')
        if h != e['sha256']:
            raise RuntimeError(f'engine_audit.resolve: the run spec {sp} pins {role} = {e["path"]} at {e["sha256"][:12]}, '
                               f'the file is {h[:12]}')
        return dict(path=str(p).replace(BS, '/'), rel=e['path'], sha256=e['sha256'], engine=e.get('engine'), run_spec=sp)
    loc = load_local() if local is None else local
    if role in loc:
        e = loc[role]
        p = Path(e['path'])
        p = p if p.is_absolute() else ROOT / p
        h = (hasher or Hasher()).sha(p)
        if h is None:
            raise RuntimeError(f'engine_audit.resolve: this machine\'s {role} engine {e["path"]} '
                               f'({"/".join(LOCAL_REGISTRY)}) does not exist')
        if h != e['sha256']:
            raise RuntimeError(f'engine_audit.resolve: this machine\'s {role} engine {e["path"]} is {h[:12]}, '
                               f'{"/".join(LOCAL_REGISTRY)} says {e["sha256"][:12]}: run register-local again')
        return dict(path=str(p).replace(BS, '/'), rel=e['path'], sha256=e['sha256'], engine=e.get('engine'), local=True)
    reg = registry or load_registry()
    if role not in reg.roles:
        raise KeyError(f'engine_audit.resolve: no role {role!r} in {REGISTRY} (roles: {sorted(reg.roles)})')
    e = reg.roles[role]['record']
    p = ROOT / e['path']
    h = (hasher or Hasher()).sha(p)
    if h is None:
        raise RuntimeError(f'engine_audit.resolve: the {role} record {e["path"]} does not exist')
    if h != e['sha256']:
        raise RuntimeError(f'engine_audit.resolve: the {role} record {e["path"]} is {h[:12]}, the registry says {e["sha256"][:12]}')
    return dict(path=str(p).replace(BS, '/'), rel=e['path'], sha256=e['sha256'], engine=e.get('engine'))


def finding(sev, kind, where, msg, role=None, **kw):
    d = dict(severity=sev, kind=kind, where=str(where).replace(BS, '/'), role=role, message=msg)
    d.update(kw)
    return d


# ------------------------------------------------------------------------------------------------- region jobs
def _read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def stage_status(exp, stage):
    m = Path(exp) / 'stages' / f'{stage}.json'
    if not m.exists():
        return None
    try:
        return _read(m).get('status', 'present')
    except (OSError, ValueError):
        return 'unreadable'


SWEEP_DIR = Path('output/first_letters_sweep_20261004')     # fl_sweep.py: settings.json drop list + plan.json


def sweep_plan():
    """(queued ids, dropped ids) of the First Letters sweep: plan.json boxes not in settings.json `drop` are queued
    (they will run when the workers reach them), dropped ones never will."""
    d = ROOT / SWEEP_DIR
    try:
        st = _read(d / 'settings.json')
        plan = _read(d / 'plan.json')
    except (OSError, ValueError):
        return set(), set()
    drop = set(st.get('drop', []))
    ids = {b.get('id') for b in plan.get('boxes', []) if b.get('id')}
    return ids - drop, drop


# (2026-11-17) Region-job configs whose campaigns are retired (the user: "mark anything that can be retired, retired"):
# {config path relative to configs/region_jobs: {why, utc, by}}.  Outside configs/region_jobs, so nothing that globs the
# job configs reads it.  A retired job that is dormant or dropped is only noted (INFO); liveness still wins -- a retired
# config that runs, changed recently, is queued or planned is graded as any live job.
RETIRED_JOBS = ('configs', 'region_jobs_retired.json')


def retired_jobs(path=None):
    """{relative config path (lower case, '/'): entry} of the retired region jobs; {} without the file."""
    p = Path(path) if path else ROOT.joinpath(*RETIRED_JOBS)
    try:
        d = _read(p)
    except (OSError, ValueError):
        return {}
    return {str(k).replace(BS, '/').lower(): v for k, v in (d.get('retired') or {}).items()}


def job_live(exp, live_cfgs, cfg_path, hours=ACTIVE_HOURS):
    """'running' when a controller process names this config, 'recent' when its stages/ or logs/ changed within
    `hours`, else 'idle'."""
    if norm(cfg_path) in live_cfgs or Path(cfg_path).name in live_cfgs:
        return 'running'
    cutoff = time.time() - hours * 3600
    for sub in ('stages', 'logs'):
        d = Path(exp) / sub
        try:
            # Windows directory entries already carry the timestamp. Path.stat
            # reopens every log on the seek-bound output volume; only one recent
            # entry is needed to establish that the job is live.
            with os.scandir(d) as entries:
                if any(p.stat().st_mtime > cutoff for p in entries):
                    return 'recent'
        except OSError:
            pass
    return 'idle'


def role_keys(job, role, r):
    """The tool keys of a job that implement a role: the role's 'keys', or the job's values of its 'select' keys."""
    keys = list(r.get('keys', []))
    for s in r.get('select', []):
        v = job.get(s)
        if s == 'ribbon_tool' and not v:
            v = job.get('asm_tool')
        if v:
            keys.append(v)
    return [k for k in dict.fromkeys(keys) if k in job.get('tools', {})]


def check_job(cfg_path, reg, hasher, live_cfgs=frozenset(), plan=None, retired=None):
    """Findings for one region job: for every role whose stages are still to run, the executable the job WILL run
    (the frozen manifest entry, else the config's tool, which freeze / freeze_tool copies on first use).

    Job state: running (a live controller names the config), recent (stages/ or logs/ changed within ACTIVE_HOURS),
    queued (in the sweep plan, not dropped), planned (not frozen, config written within ACTIVE_HOURS), dropped (the
    sweep's drop list), retired (dormant or dropped, and listed in RETIRED_JOBS), dormant (anything else). A superseded
    engine is an ERROR for running / recent / queued / planned jobs, a WARN for dormant ones, an INFO for dropped and
    retired ones. A missing binary likewise (2026-11-17), except that a dormant job with no folder -- a plan that never
    ran -- is only noted (INFO)."""
    out = []
    cfg_path = Path(cfg_path)
    try:
        job = _read(cfg_path)
    except (OSError, ValueError) as e:
        return [finding('WARN', 'config', cfg_path, f'unreadable: {e}')]
    if 'tools' not in job or 'exp' not in job:
        return out
    exp = ROOT / job['exp']
    frozen = stage_status(exp, 'freeze') == 'complete'
    manifest = {}
    if frozen and (exp / 'bin' / 'manifest.json').exists():
        try:
            manifest = _read(exp / 'bin' / 'manifest.json')
        except (OSError, ValueError):
            manifest = {}
    queued, dropped = plan if plan is not None else sweep_plan()
    jid = job.get('id')
    if jid in dropped:
        live = 'dropped'
    elif frozen:
        live = job_live(exp, live_cfgs, cfg_path)
        if live == 'idle':
            live = 'queued' if jid in queued else 'dormant'
    else:
        young = time.time() - cfg_path.stat().st_mtime < ACTIVE_HOURS * 3600
        live = 'running' if norm(cfg_path) in live_cfgs else ('queued' if jid in queued else ('planned' if young else 'dormant'))
    if live in ('dormant', 'dropped'):
        try:
            rel = cfg_path.resolve().relative_to((ROOT / 'configs' / 'region_jobs').resolve()).as_posix().lower()
        except ValueError:
            rel = None
        if rel and rel in (retired if retired is not None else retired_jobs()):
            live = 'retired'
    for role, r in reg.roles.items():
        stages = r.get('stages', [])
        if not stages:
            continue
        pending = [s for s in stages if stage_status(exp, s) != 'complete']
        if not pending:
            continue
        for key in role_keys(job, role, r):
            if key in manifest:
                exe = exp / manifest[key]['path']
                src = 'manifest'
            else:
                exe = ROOT / job['tools'][key][0]
                src = 'config'
            sha = hasher.sha(exe)
            if sha is None:
                # (2026-11-17) graded by the job's state, as a superseded engine is: a live job's next stage would fail on
                # it (ERROR); a dormant job that ran -- its folder exists -- cannot resume as it is (WARN); a plan that
                # never ran, or a box the sweep dropped, is only noted (INFO): its generator re-resolves the engines when
                # it is launched.  747 such ERRORs were retired configs naming folders an output cleanup had deleted (the
                # user, on the audit: "Maybe... try and clear that mess up?").
                sev = dict(running='ERROR', recent='ERROR', queued='ERROR', planned='ERROR').get(live)
                if sev is None:
                    sev = 'WARN' if live == 'dormant' and exp.exists() else 'INFO'
                out.append(finding(sev, 'job', cfg_path, f'{key}: {exe} does not exist ({src}); job {live}', role,
                                   job=job.get('id'), live=live))
                continue
            state, _, ent = reg.classify(sha, role)
            rec = r['record']
            base = dict(job=job.get('id'), key=key, source=src, sha256=sha, live=live, pending_stages=pending,
                        record=rec['path'])
            pin = (job.get('engine_pins') or {}).get(role)
            if state == 'superseded' and pin:
                out.append(finding('INFO', 'job', cfg_path, f"{job.get('id')}: {key} is a superseded {role} engine, PINNED by the "
                                   f"job's owner: {pin}", role, **base))
            elif state == 'superseded':
                sev = dict(running='ERROR', recent='ERROR', queued='ERROR', planned='ERROR', dormant='WARN').get(live, 'INFO')
                why = f" ({ent['why']})" if ent and ent.get('why') else ''
                out.append(finding(sev, 'job', cfg_path, f"{job.get('id')}: {key} is a SUPERSEDED {role} engine "
                                   f"{(ent or {}).get('path', exe)}{why}; record {rec['path']}; stages still to run "
                                   f"{pending}; job {live}; fix: scripts/engine_audit.py adopt {cfg_path.as_posix()} {role} --apply"
                                   if frozen else f"{job.get('id')}: config names a SUPERSEDED {role} engine "
                                   f"{(ent or {}).get('path', exe)}{why}; record {rec['path']} (fix the generator: resolve('{role}'))",
                                   role, **base))
            elif state == 'unregistered':
                out.append(finding('WARN' if live not in ('dropped', 'dormant', 'retired') else 'INFO', 'job', cfg_path, f"{job.get('id')}: {key} = {exe} (sha {sha[:12]}) is not in the "
                                   f"registry for {role}; record {rec['path']}", role, **base))
            elif state == 'candidate':
                out.append(finding('INFO', 'job', cfg_path, f"{job.get('id')}: {key} runs the {role} CANDIDATE "
                                   f"{ent['path']} ({ent.get('status', '')})", role, **base))
    return out


def region_job_configs():
    d = ROOT / 'configs' / 'region_jobs'
    out = []
    for p in sorted(d.rglob('*.json')):
        rel = p.relative_to(d).as_posix().lower()
        if 'backup' in rel or '_before_' in rel or '/archive' in rel:
            continue
        out.append(p)
    return out


# ------------------------------------------------------------------------------------------------- other configs
# Provenance in a config: what made a record, never launched from it. An accepted close-up's patch keeps the tool
# that planned its window (closeup_splice: patch['fit']['window_plan']['tool']); promoting a newer engine must not make
# every patch it placed an error (2026-10-31, closeup_place v5 -> v8), and rewriting them would falsify the record.
PROVENANCE_KEYS = ('window_plan',
                   # (2026-11-17) the annotator workspace's retired sheets: the record of sheets that left the workspace,
                   # each with the close-up tools it had; nothing launches from them
                   'retired_sheets',
                   # (2026-11-18, vesuvius-c-16) a take-in plan's revision history (annotator_take_in.py revise): each entry
                   # keeps the pin it replaced ({path, old, new}). Moving a plan off a superseded engine wrote that engine's
                   # path into the history and the plan stayed an error (PHerc0358 slab a's take-in, tifxyz). The pins a
                   # stage runs are plan['engines']; nothing launches from revisions[]
                   'revisions')


def exe_strings(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k not in PROVENANCE_KEYS:
                yield from exe_strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from exe_strings(v)
    elif isinstance(o, str) and o.lower().endswith('.exe'):
        yield o


def other_config_findings(reg, hasher, dirs=('configs/annotator', 'configs/first_letters', 'configs/ink', 'configs/orchestrator')):
    out = []
    for d in dirs:
        for p in sorted((ROOT / d).rglob('*.json')):
            rel = p.as_posix().lower()
            if 'backup' in rel or '_before_' in rel:
                continue
            try:
                C = _read(p)
            except (OSError, ValueError):
                continue
            # (2026-11-17) a config's top-level engine_pins {role: why}, as a region job's: the owner holds those roles'
            # engines on purpose -- e.g. a First Letters submission config, the record of the build it made
            pins = C.get('engine_pins') if isinstance(C, dict) and isinstance(C.get('engine_pins'), dict) else {}
            for s in dict.fromkeys(exe_strings(C)):
                exe = Path(s)
                exe = exe if exe.is_absolute() else ROOT / exe
                sha = hasher.sha(exe)
                if sha is None:
                    continue
                state, role, ent = reg.classify(sha)
                if state == 'superseded' and pins.get(role):
                    out.append(finding('INFO', 'config', p.relative_to(ROOT), f'names a superseded {role} engine {s}, '
                                       f'PINNED by its owner: {pins[role]}', role, sha256=sha))
                elif state == 'superseded':
                    rec = reg.roles[role]['record']
                    out.append(finding('ERROR', 'config', p.relative_to(ROOT), f'names a SUPERSEDED {role} engine {s}; '
                                       f'record {rec["path"]}', role, sha256=sha))
    return out


# ------------------------------------------------------------------------------------------------- shortcuts / processes
# Launcher scripts a desktop shortcut may run instead of an engine. Each starts resolve(role)['path'] when it runs, so
# the shortcut follows every promotion by itself (2026-11-06: the annotator's shortcut runs its integrity check,
# annotator_fsck, before it starts the record). {repo-relative script: role}
RESOLVING_LAUNCHERS = {'scripts/ink/start_annotator_checked.py': 'annotator'}


def launcher_of(target, args):
    """'launcher:<script>' when a shortcut runs a Python interpreter on one of RESOLVING_LAUNCHERS, else None."""
    if not Path(target or '').name.lower().startswith('python'):
        return None
    a = (args or '').replace(BS, '/').lower()
    for script in RESOLVING_LAUNCHERS:
        if script.lower() in a:
            return f'launcher:{script}'
    return None


def desktop_shortcuts():
    """{shortcut file name: target path} of the user's desktop (WScript.Shell); a shortcut that runs a resolving
    launcher (RESOLVING_LAUNCHERS) maps to 'launcher:<script>'."""
    ps = ("$sh=New-Object -ComObject WScript.Shell; $d=[Environment]::GetFolderPath('Desktop'); "
          "Get-ChildItem -LiteralPath $d -Filter *.lnk | ForEach-Object { $s=$sh.CreateShortcut($_.FullName); "
          "$_.Name + \"`t\" + $s.TargetPath + \"`t\" + $s.Arguments }")
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out = {}
    for line in r.stdout.splitlines():
        name, _, rest = line.partition('\t')
        target, _, args = rest.partition('\t')
        if name:
            out[name.strip()] = launcher_of(target.strip(), args.strip()) or target.strip()
    return out


def running_processes():
    """[(pid, exe path, command line)] of processes whose exe or command line is under the repo."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -or $_.CommandLine } | ForEach-Object { "
          "\"$($_.ProcessId)`t$($_.ExecutablePath)`t$($_.CommandLine)\" }")
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return []
    root = str(ROOT).replace(BS, '/').lower()
    out = []
    for line in r.stdout.splitlines():
        parts = line.split('\t', 2)
        if len(parts) < 3:
            continue
        pid, exe, cmd = parts
        if root in exe.replace(BS, '/').lower() or root in cmd.replace(BS, '/').lower():
            out.append((pid, exe, cmd))
    return out


def shortcut_findings(reg, hasher, shortcuts):
    out = []
    for role, r in reg.roles.items():
        name = r.get('shortcut')
        if not name:
            continue
        target = shortcuts.get(name)
        if not target:
            out.append(finding('WARN', 'shortcut', name, f'the desktop has no "{name}"', role))
            continue
        if target.startswith('launcher:'):
            script = target[len('launcher:'):]
            if RESOLVING_LAUNCHERS.get(script) == role:
                out.append(finding('OK', 'shortcut', name, f'"{name}" -> {script}, which starts the record '
                                   f'{r["record"]["path"]}', role, target=target))
            else:
                out.append(finding('ERROR', 'shortcut', name, f'"{name}" -> {script}, a launcher of '
                                   f'{RESOLVING_LAUNCHERS.get(script)}, not of {role}', role, target=target))
            continue
        sha = hasher.sha(target)
        state, _, ent = reg.classify(sha, role) if sha else ('missing', role, None)
        if state != 'record':
            sev = 'ERROR' if state in ('superseded', 'missing', 'unregistered') else 'WARN'
            out.append(finding(sev, 'shortcut', name, f'"{name}" -> {target} is {state}; record {r["record"]["path"]}', role,
                               target=target))
        else:
            out.append(finding('OK', 'shortcut', name, f'"{name}" -> the record {r["record"]["path"]}', role, target=target))
    return out


def process_findings(reg, hasher, procs):
    out, seen, live_cfgs = [], set(), set()
    for pid, exe, cmd in procs:
        low = cmd.replace(BS, '/').lower()
        if 'region_job.py' in low:
            for tok in cmd.replace('"', ' ').split():
                if tok.lower().endswith('.json'):
                    live_cfgs.add(norm(tok))
                    live_cfgs.add(Path(tok).name)
        if not exe or not exe.lower().endswith('.exe') or exe in seen:
            continue
        seen.add(exe)
        if str(ROOT).replace(BS, '/').lower() not in exe.replace(BS, '/').lower():
            continue
        sha = hasher.sha(exe)
        if sha is None:
            continue
        state, role, ent = reg.classify(sha)
        if state == 'superseded':
            rec = reg.roles[role]['record']
            out.append(finding('WARN', 'process', exe, f'running a SUPERSEDED {role} engine (pid {pid}); record '
                               f'{rec["path"]} (a band / stage in progress finishes on it; the next one must not)', role, sha256=sha))
        elif state == 'unregistered' and '/output/engines/' in exe.replace(BS, '/').lower():
            out.append(finding('WARN', 'process', exe, f'running an unregistered published engine (pid {pid})', None, sha256=sha))
    return out, live_cfgs


# ------------------------------------------------------------------------------------------------- live scripts
ORCH_URL = 'http://127.0.0.1:8790'
LIVE_STATES = ('running', 'queued', 'blocked', 'waiting', 'held', 'paused')
GUI_SOURCES = ('src/annotator', 'src/inkaudit')       # the GUI engines spawn scripts named in their sources
BUILD_PREFIXES = ('x64/', 'build/')                   # rebuilt in place: never an engine of record
WAIVER = 'engine-audit: ok'                           # on a line: a deliberate pin (an A/B against an old engine)
EXE_LITERAL = re.compile(r"""['"]([^'"\n]*?\.exe)['"]""", re.I)
JSON_LITERAL = re.compile(r"""['"]([^'"\n]*?\.json)['"]""", re.I)
GUI_SCRIPT = re.compile(r'scripts(?:[\\/]+\w+)+\.py')
IMPORT_DIRS = ('scripts/ink', 'scripts/first_letters', 'scripts')   # what the lanes put on sys.path, in order
AB_NAME = re.compile(r'\bA/B\b')                     # a job named as an A/B runs an old engine on purpose


def orchestrator_live_jobs(url=ORCH_URL, timeout=5.0):
    """The orchestrator's running / queued / blocked jobs as [{id, name, owner, state, argv, cwd}], or None when it
    does not answer. Their scripts are what the lanes run next, whatever the region-job configs say."""
    import urllib.request

    def get(path):
        with urllib.request.urlopen(url + path, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    try:
        J = get('/api/jobs?limit=5000')
    except Exception:  # noqa: BLE001
        return None
    jobs = J.get('jobs', J) if isinstance(J, dict) else J
    out = []
    for j in jobs:
        if j.get('state') not in LIVE_STATES:
            continue
        try:
            d = get(f"/api/jobs/{j['id']}")
        except Exception:  # noqa: BLE001
            continue
        d = d.get('job', d) if isinstance(d, dict) else d
        out.append(dict(id=d.get('id', j['id']), name=d.get('name'), owner=d.get('owner'), state=d.get('state', j.get('state')),
                        argv=[str(a) for a in (d.get('argv') or [])], cwd=d.get('cwd'), tags=list(d.get('tags') or [])))
    return out


def _rel(p, root=None):
    """Repo-relative, forward-slash form of a path literal or argv token (paths outside the repo stay as they are)."""
    s = str(p).replace(BS + BS, '/').replace(BS, '/')
    r = str(Path(root or ROOT).resolve()).replace(BS, '/').rstrip('/') + '/'
    return s[len(r):] if s.lower().startswith(r.lower()) else s


def gui_scripts(root=None):
    """{script: reasons} for the scripts the GUI engines spawn (the scripts/../x.py literals in their sources)."""
    root = Path(root or ROOT).resolve()
    out = {}
    for d in GUI_SOURCES:
        srcs = sorted((root / d).glob('*.c*')) + sorted((root / d).glob('*.h')) if (root / d).exists() else []
        for src in srcs:
            for m in GUI_SCRIPT.finditer(src.read_text(encoding='utf-8', errors='replace')):
                q = root / _rel(m.group(0), root)
                if q.exists():
                    out.setdefault(q.resolve(), set()).add(f"{d.split('/')[-1]} ({src.name})")
    return out


def local_imports(path, idx, root):
    """The repo scripts a script imports (any depth, function-level imports too): its own folder first, then the
    folders the lanes put on sys.path. Standard-library names are never repo scripts."""
    import ast
    try:
        tree = ast.parse(Path(path).read_text(encoding='utf-8', errors='replace'))
    except (SyntaxError, ValueError):
        return []
    std = set(getattr(sys, 'stdlib_module_names', ()))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split('.')[0])
    out = []
    for n in sorted(names - std):
        here = Path(path).parent / f'{n}.py'
        if here.exists():
            out.append(here)
            continue
        cands = idx.get(n, [])
        for d in IMPORT_DIRS:
            hit = [c for c in cands if c.parent == root / d]
            if hit:
                out.append(hit[0])
                break
        else:
            if cands:
                out.append(sorted(cands, key=lambda c: (len(c.parts), str(c)))[0])
    return out


def live_scripts(jobs, gui=None, root=None, errors=None):
    """Repo scripts a live job or GUI runs, with local imports; unreadable evidence goes into errors."""
    root = Path(root or ROOT).resolve()
    live, todo = {}, []
    errors = errors if errors is not None else {}

    def failed(q, error, why):
        errors[q] = dict(error=str(error), via=sorted(why))

    def add(q, why):
        # Process argv also contains unrelated users' temporary scripts. Check
        # containment lexically before exists/stat/resolve can touch those paths.
        q = Path(os.path.abspath(q))
        if not q.is_relative_to(root):
            return
        try:
            if not q.is_file():
                return
            resolved = q.resolve()
        except OSError as error:
            failed(q, error, why)
            return
        if not resolved.is_relative_to(root):
            return                                      # an in-repo link to an outside script
        if resolved not in live:
            live[resolved] = set()
            todo.append(resolved)
        live[resolved].update(why)

    for j in jobs:
        for tok in j.get('argv', []):
            if not tok.lower().endswith('.py'):
                continue
            q = Path(tok)
            if not q.is_absolute():
                q = Path(j.get('cwd') or root) / q
            add(q, {f"job {j['id']} {j.get('name') or ''} ({j.get('state')})"})
    try:
        gui = gui if gui is not None else gui_scripts(root)
    except OSError as error:
        failed(Path(error.filename) if error.filename else root, error, {'GUI script discovery'})
        gui = {}
    for q, why in gui.items():
        add(q, why)
    idx = {}
    try:
        if (root / 'scripts').exists():
            for q in (root / 'scripts').rglob('*.py'):
                if '_before_' not in q.name:
                    idx.setdefault(q.stem, []).append(q.resolve())
    except OSError as error:
        failed(Path(error.filename) if error.filename else root / 'scripts', error, {'local import discovery'})
    while todo:
        q0 = todo.pop()
        try:
            imports = local_imports(q0, idx, root)
        except OSError as error:
            failed(q0, error, live[q0])
            continue
        for q in imports:
            add(q, {f'imported by {_rel(q0, root)}'})
    return live


def _exe_kind(rel, reg, hasher, root, roles_by_name):
    """('build' | 'superseded' | 'unregistered-published' | 'unregistered-kind' | None, role, record path) of a binary
    path. 'unregistered-kind': an unregistered binary whose file name is a role's record's (a production kind of tool
    that the registry does not know -- a frozen copy nobody registered, or a fork)."""
    low = rel.lower()
    names = roles_by_name.get(Path(rel).name.lower(), [])
    if low.startswith(BUILD_PREFIXES):
        return 'build', ('/'.join(names) or None), None
    q = Path(rel) if Path(rel).is_absolute() else root / rel
    sha = hasher.sha(q)
    if sha is None:
        return None, None, None
    state, role, _ = reg.classify(sha)
    if state == 'superseded':
        return 'superseded', role, reg.roles[role]['record']['path']
    if state == 'unregistered' and 'output/engines/' in low:
        return 'unregistered-published', None, None
    if state == 'unregistered' and names:
        return 'unregistered-kind', '/'.join(names), None
    return None, None, None


def live_script_findings(reg, hasher, jobs, gui=None, root=None):
    """Live jobs whose command is a superseded / build-folder / unregistered published binary, and live scripts
    (live_scripts) that name one. A line carrying 'engine-audit: ok' is a deliberate pin and is skipped.
    Returns (findings, {live script: reasons})."""
    root = Path(root or ROOT).resolve()
    by_name = {}
    for role, r in reg.roles.items():
        rp = (r.get('record') or {}).get('path')
        if rp:
            by_name.setdefault(Path(rp).name.lower(), []).append(role)
    F = []
    for j in jobs:
        name, state = j.get('name') or '', j.get('state')
        where = f"orchestrator job {j['id']} ({j.get('owner') or '?'}: {name})"
        for tok in [t for t in j.get('argv', []) if t.lower().endswith('.exe')]:
            rel = _rel(tok, root)
            kind, role, rec = _exe_kind(rel, reg, hasher, root, by_name)
            if kind == 'superseded':
                # queued = it will start on it: an error. Running: the band / stage in progress finishes on it. A retry
                # of a band begun on it keeps one engine per band (the owner decides). Blocked: it may never start.
                # An A/B (or a job tagged engine-audit:ok) runs an old engine on purpose.
                if AB_NAME.search(name) or 'engine-audit:ok' in j.get('tags', []):
                    sev, verb, note = 'INFO', 'names', ' (an A/B: deliberate)'
                elif state == 'running':
                    sev, verb, note = 'WARN', 'runs', ''
                elif '_retry' in name:
                    sev, verb, note = 'WARN', 'will start', (' (a retry of a band or stage begun on it: finishing on it keeps '
                                                             'one engine per band; the owner decides)')
                elif state != 'queued':
                    sev, verb, note = 'WARN', 'will start', f' (now {state})'
                else:
                    sev, verb, note = 'ERROR', 'will start', ''
                F.append(finding(sev, 'job', where, f'{verb} a SUPERSEDED {role} engine {rel}; record {rec}{note}', role,
                                 job=j['id'], state=state))
            elif kind == 'build':
                F.append(finding('WARN', 'job', where, f'runs {rel} from a build folder (no engine of record)', role,
                                 job=j['id'], state=j.get('state')))
            elif kind == 'unregistered-published':
                F.append(finding('WARN', 'job', where, f'runs an unregistered published engine {rel}', None, job=j['id'], state=j.get('state')))
    unreadable = {}
    live = live_scripts(jobs, gui, root, unreadable)
    live_cfg = {}                                      # configs a live job is given or a live script names
    for j in jobs:
        for tok in j.get('argv', []):
            if tok.lower().endswith('.json'):
                q = Path(tok)
                q = q if q.is_absolute() else Path(j.get('cwd') or root) / q
                if q.is_file():
                    live_cfg.setdefault(q.resolve(), set()).add(f"job {j['id']}")
    for q in sorted(live):
        try:
            lines = q.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError as error:
            unreadable[q] = dict(error=str(error), via=sorted(live[q]))
            continue
        srel, via = _rel(q, root), sorted(live[q])[:3]
        for i, line in enumerate(lines, 1):
            if WAIVER in line:                         # a deliberate pin: neither its binary nor its config is live
                continue
            for m in JSON_LITERAL.finditer(line):
                c = Path(_rel(m.group(1), root))
                c = c if c.is_absolute() else root / c
                if c.is_file():
                    live_cfg.setdefault(c.resolve(), set()).add(f'{srel}:{i}')
            for m in EXE_LITERAL.finditer(line):
                rel = _rel(m.group(1), root)
                kind, role, rec = _exe_kind(rel, reg, hasher, root, by_name)
                if kind == 'build':
                    fix = (f'take it from engine_audit.resolve({role!r})' if role and '/' not in role
                           else 'publish it under output/engines and register it')
                    F.append(finding('WARN', 'script', f'{srel}:{i}', f'a live script runs {rel} from a build folder: a rebuild '
                                     f'changes the lane with no record; {fix}', role, via=via))
                elif kind == 'superseded':
                    F.append(finding('ERROR', 'script', f'{srel}:{i}', f'a live script names a SUPERSEDED {role} engine {rel}; '
                                     f'record {rec} (a deliberate pin carries "{WAIVER}" on its line)', role, via=via))
                elif kind == 'unregistered-published':
                    F.append(finding('WARN', 'script', f'{srel}:{i}', f'a live script names an unregistered published engine {rel}',
                                     None, via=via))
                elif kind == 'unregistered-kind':
                    F.append(finding('WARN', 'script', f'{srel}:{i}', f'a live script runs an unregistered {role} binary {rel}: '
                                     'register it (engine_audit.py register) or take the record', role, via=via))
    # the live configs: region-job configs are check_job's (with their frozen manifests); a superseded engine in the
    # folders other_config_findings reads is already reported there
    seen_dirs = ('configs/annotator/', 'configs/first_letters/', 'configs/ink/', 'configs/orchestrator/')
    n_cfg = 0
    for q in sorted(live_cfg):
        crel = _rel(q, root)
        if crel.startswith('configs/region_jobs/') or crel in ('configs/engines.json', 'configs/test_suite.json'):
            continue                                   # the registry and the suite name old engines on purpose
        try:
            C = _read(q)
        except (OSError, ValueError):
            continue
        n_cfg += 1
        via = sorted(live_cfg[q])[:3]
        for s_ in dict.fromkeys(exe_strings(C)):
            rel = _rel(s_, root)
            kind, role, rec = _exe_kind(rel, reg, hasher, root, by_name)
            if kind == 'build':
                F.append(finding('WARN', 'config', crel, f'a live config names {rel} in a build folder (no engine of record)', role, via=via))
            elif kind == 'superseded' and not crel.startswith(seen_dirs):
                F.append(finding('ERROR', 'config', crel, f'a live config names a SUPERSEDED {role} engine {rel}; record {rec}', role, via=via))
            elif kind == 'unregistered-published':
                F.append(finding('WARN', 'config', crel, f'a live config names an unregistered published engine {rel}', None, via=via))
            elif kind == 'unregistered-kind':
                F.append(finding('WARN', 'config', crel, f'a live config names an unregistered {role} binary {rel}: register it '
                                 '(engine_audit.py register) or take the record', role, via=via))
    for q, evidence in sorted(unreadable.items()):
        F.append(finding('ERROR', 'script', _rel(q, root),
                         f'cannot inspect live script evidence; audit incomplete: {evidence["error"]}',
                         via=evidence['via']))
    F.append(finding('INFO' if unreadable else 'OK', 'script', 'live scripts',
                     f'{len(live)} live scripts and {n_cfg} live configs discovered ({len(jobs)} live '
                     f'orchestrator jobs + the GUI engines, with their imports); {len(unreadable)} unreadable evidence paths'))
    return F, {_rel(q, root): sorted(v) for q, v in sorted(live.items())}


# ------------------------------------------------------------------------------------------------- registry / tests
def registry_findings(reg, hasher):
    out = []
    for role, r in reg.roles.items():
        for state, items in (('record', [r['record']]), ('candidate', r.get('candidates', [])),
                             ('alternative', r.get('alternatives', []))):
            for e in items:
                h = hasher.sha(ROOT / e['path'])
                if h is None:
                    out.append(finding('ERROR', 'registry', e['path'], f'the {role} {state} does not exist', role))
                elif h != e['sha256']:
                    out.append(finding('ERROR', 'registry', e['path'], f'the {role} {state} is {h[:12]}, registered '
                                       f'{e["sha256"][:12]}', role))
        for c in r.get('candidates', []):
            out.append(finding('WARN', 'decision', c['path'], f'{role} candidate waiting: {c.get("status", "no status")}', role))
    known = set(reg.by_sha)
    for d in sorted((ROOT / 'output' / 'engines').iterdir()) if (ROOT / 'output' / 'engines').is_dir() else []:
        for exe in sorted(d.glob('*.exe')):
            h = hasher.sha(exe)
            if h and h not in known:
                out.append(finding('WARN', 'unregistered', exe.relative_to(ROOT), 'a published engine the registry does not '
                                   'know: register it as a record, candidate, alternative or superseded', None, sha256=h))
    return out


def selftest_executable(argv, root=None):
    """The exact native tool tested, including the repository's scratch wrapper."""
    if not argv:
        return None
    if not Path(argv[0]).stem.lower().startswith('python'):
        return argv[0]
    wrapper = (root or ROOT) / 'scripts/assemble/ribbon_selftest.py'
    if len(argv) == 3 and norm(argv[1]) == norm(wrapper):
        return argv[2]
    remote = (root or ROOT) / 'scripts/assemble/ribbon_remote_selftest.py'
    if len(argv) == 5 and norm(argv[1]) == norm(remote) and argv[3] == '--machine' and argv[4]:
        return argv[2]
    return None


TEST_RANK = {'pass': 0, 'xfail': 1}     # anything else (fail, timeout, missing, ...) ranks 2


def latest_test_results():
    """{normalized exe path: (status, results.json, started)}: the newest result of each TEST of each exe in
    output/test_suite, and of an exe's tests the worst (pass < xfail < anything else; equal: the newer).  (2026-11-17:
    the newest result of any test stood for the exe, so a configured test of the same binary that ran later -- the
    record's --assembly-selftest -- replaced its --selftest, and a newer pass could hide another test's failure.)"""
    newest = {}
    d = ROOT / 'output' / 'test_suite'
    for rj in sorted(d.glob('*/results.json')) if d.is_dir() else []:
        try:
            R = _read(rj)
        except (OSError, ValueError):
            continue
        for t in R.get('tests', []):
            argv = t.get('argv') or []
            exe = selftest_executable(argv)
            if exe is None:
                continue
            key = (norm(exe), t.get('name'))
            stamp = t.get('started') or R.get('started') or ''
            if key not in newest or stamp >= newest[key][2]:
                newest[key] = (t.get('status'), str(rj.relative_to(ROOT)), stamp)
    best = {}
    for (exe, _), hit in newest.items():
        cur = best.get(exe)
        if cur is None or (TEST_RANK.get(hit[0], 2), hit[2]) > (TEST_RANK.get(cur[0], 2), cur[2]):
            best[exe] = hit
    return best


def test_findings(reg, results):
    out = []
    for role, r in reg.roles.items():
        if r.get('selftest') is None:
            continue
        for state, items in (('record', [r['record']]), ('candidate', r.get('candidates', []))):
            for e in items:
                hit = results.get(norm(ROOT / e['path']))
                if hit is None:
                    out.append(finding('WARN', 'tests', e['path'], f'the {role} {state} has no selftest result in '
                                       'output/test_suite (add it to configs/test_suite.json and run the suite)', role))
                elif hit[0] == 'xfail':          # (2026-11-17) the suite's xfail: a check on record as stale, not a failure
                    out.append(finding('OK', 'tests', e['path'], f'the {role} {state} selftest passed, with a check on record '
                                       f'as an expected failure (xfail; {hit[1]}, {hit[2]})', role))
                elif hit[0] != 'pass':
                    out.append(finding('ERROR' if state == 'record' else 'WARN', 'tests', e['path'],
                                       f'the {role} {state} selftest: {hit[0]} ({hit[1]}, {hit[2]})', role))
                else:
                    out.append(finding('OK', 'tests', e['path'], f'the {role} {state} selftest passed ({hit[2]})', role))
    return out


# ------------------------------------------------------------------------------------------------- audit / report
def audit(out_dir=None, processes=True, shortcuts=True, registry_path=REGISTRY):
    reg = load_registry(registry_path)
    hasher = Hasher(OUT / 'sha_cache.json')
    t0 = time.time()
    F = []
    F += registry_findings(reg, hasher)
    procs = running_processes() if processes else []
    pf, live_cfgs = process_findings(reg, hasher, procs)
    F += pf
    plan = sweep_plan()
    retired = retired_jobs()
    for cfg in region_job_configs():
        F += check_job(cfg, reg, hasher, live_cfgs, plan, retired)
    F += other_config_findings(reg, hasher)
    live = {}
    if processes:
        jobs = orchestrator_live_jobs()
        if jobs is None:
            F.append(finding('WARN', 'script', ORCH_URL, 'the orchestrator did not answer: the scripts of its queued jobs were not checked'))
        else:
            lf, live = live_script_findings(reg, hasher, jobs)
            F += lf
    if shortcuts:
        F += shortcut_findings(reg, hasher, desktop_shortcuts())
    F += test_findings(reg, latest_test_results())
    hasher.save()
    counts = {}
    for f in F:
        counts[f['severity']] = counts.get(f['severity'], 0) + 1
    res = dict(created_utc=now_utc(), seconds=round(time.time() - t0, 1), registry=str(registry_path), counts=counts,
               roles={k: dict(record=v['record']['path'], sha256=v['record']['sha256'],
                              candidates=[c['path'] for c in v.get('candidates', [])]) for k, v in reg.roles.items()},
               findings=F, live_scripts=live)
    out = Path(out_dir) if out_dir else OUT / time.strftime('%Y%m%dT%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'audit.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    report(res, reg, out / 'REPORT.html')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'latest.json').write_text(json.dumps(dict(audit=str(out / 'audit.json'), created_utc=res['created_utc'],
                                                     counts=counts), indent=1), encoding='utf-8')
    return res, out


def report(res, reg, path):
    sev_order = dict(ERROR=0, WARN=1, INFO=2, OK=3)
    colour = dict(ERROR='#cf222e', WARN='#bf8700', INFO='#0969da', OK='#1a7f37')
    rows = []
    for f in sorted(res['findings'], key=lambda f: (sev_order.get(f['severity'], 9), f['kind'], f['where'])):
        rows.append(f"<tr><td style='color:{colour.get(f['severity'])};font-weight:600'>{f['severity']}</td><td>{html.escape(f['kind'])}</td>"
                    f"<td>{html.escape(f.get('role') or '')}</td><td class='w'>{html.escape(f['where'])}</td><td>{html.escape(f['message'])}</td></tr>")
    roles = []
    for k, v in reg.roles.items():
        cands = '<br>'.join(f"{html.escape(c['path'])} <span class='m'>({html.escape(c.get('status', ''))})</span>" for c in v.get('candidates', []))
        roles.append(f"<tr><td><b>{html.escape(k)}</b><div class='m'>{html.escape(v.get('doc', ''))}</div></td>"
                     f"<td class='w'>{html.escape(v['record']['path'])}<div class='m'>{v['record']['sha256'][:12]} "
                     f"{html.escape(v['record'].get('why', ''))}</div></td><td class='w'>{cands}</td>"
                     f"<td>{len(v.get('superseded', []))}</td><td>{html.escape(v.get('adopt', ''))}</td></tr>")
    c = res['counts']
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Engine audit</title><style>
:root{{--bg:#fff;--fg:#1f2328;--mut:#59636e;--line:#d1d9e0}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0d1117;--fg:#e6edf3;--mut:#9198a1;--line:#30363d}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0 16px 40px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid var(--line);padding:5px 7px;vertical-align:top;text-align:left}}
.m{{color:var(--mut);font-size:12px}} .w{{word-break:break-all;font-size:12px}}
</style></head><body><h1>Engine audit {html.escape(res['created_utc'])}</h1>
<p>{c.get('ERROR', 0)} errors, {c.get('WARN', 0)} warnings, {c.get('INFO', 0)} notes, {c.get('OK', 0)} checks passed
({res['seconds']:.0f} s). Registry: {html.escape(res['registry'])}.</p>
<h2>Findings</h2><table><tr><th>severity</th><th>kind</th><th>role</th><th>where</th><th>what</th></tr>{''.join(rows)}</table>
<h2>Engines of record</h2><table><tr><th>role</th><th>record</th><th>candidates</th><th>superseded</th><th>adopt</th></tr>{''.join(roles)}</table>
</body></html>"""
    Path(path).write_text(doc, encoding='utf-8')


# ------------------------------------------------------------------------------------------------- adopt
def key_roles(job, reg):
    """{tool key: set of roles the job runs it for} (a key can serve two roles: e.g. a config without ribbon_tool runs
    the ribbon with asm_tool)."""
    m = {}
    for rname, rr in reg.roles.items():
        if not rr.get('stages'):
            continue
        for k in role_keys(job, rname, rr):
            m.setdefault(k, set()).add(rname)
    return m


def plan_adopt(job, role, reg, rec, exp):
    """(new job dict, keys to point at the record, notes) for adopting `role`'s record into `job`, or SystemExit.

    A tool key that also serves another role is never overwritten (2026-10-10, pherc-leads: adopting the ribbon of a
    config whose asm_tool also ran the ribbon swapped the bottom-up's engine): a role selected by config keys gets a
    key of its own (an existing key that already holds the record and serves nobody else, else '<role>_<engine>'), its
    select keys all point at it (inventory_tool and asm_tool together: the bottom-up reads the inventory's .asr), and
    a role that used the shared key only by falling back (the ribbon without ribbon_tool) is pinned to it explicitly
    so it does not change engine with the split. A role chosen by fixed keys (the mesher) refuses instead."""
    r = reg.roles[role]
    new = json.loads(json.dumps(job))
    keys = role_keys(job, role, r)
    if not keys:
        raise SystemExit(f'adopt: the job has no tool for {role}')
    kr = key_roles(job, reg)
    shared = {k: sorted(kr.get(k, set()) - {role}) for k in keys if kr.get(k, set()) - {role}}
    notes = []
    if not shared:
        return new, keys, notes
    if not r.get('select'):
        raise SystemExit(f'adopt: {role} runs tool(s) {sorted(shared)} that also serve {sorted({x for v in shared.values() for x in v})}; '
                         'give it a tool of its own in the config first')
    own = next((k for k, files in job.get('tools', {}).items()
                if files and Path(files[0]).as_posix() == rec['rel'] and not (kr.get(k, set()) - {role})), None)
    eng = rec['engine'] or Path(rec['rel']).parent.name
    own = own or f'{role}_{eng}'
    for k, others in shared.items():
        for o in others:
            orr = reg.roles[o]
            # a role that reached k only through the ribbon fallback keeps k explicitly
            if 'ribbon_tool' in orr.get('select', []) and not job.get('ribbon_tool') and job.get('asm_tool') == k:
                new['ribbon_tool'] = k
                notes.append(f'{o} used {k} by falling back to asm_tool: ribbon_tool = {k} (kept, explicit)')
    for sel in r['select']:
        new[sel] = own
    notes.append(f'{role} shared {sorted(shared)} with {sorted({x for v in shared.values() for x in v})}: '
                 f'it gets its own tool {own} ({", ".join(r["select"])} -> {own})')
    return new, [own], notes


def adopt(cfg_path, role, apply=False, registry=None, hasher=None):
    """The record of `role` into a region job (see the module doc). Returns a list of what it did / would do."""
    reg = registry or load_registry()
    hasher = hasher or Hasher()
    r = reg.roles[role]
    rec = resolve(role, reg, hasher)
    cfg_path = Path(cfg_path)
    job = _read(cfg_path)
    exp = ROOT / job['exp']
    mode = r.get('adopt', 'stage')
    if mode not in ('band', 'stage'):
        raise SystemExit(f'adopt: {role} adopts by {mode!r}, not in a job')
    started = [s for s in r.get('stages', []) if stage_status(exp, s) is not None]
    if mode == 'stage' and started:
        raise SystemExit(f'adopt: {role} is a stage role and its stages {started} have markers already; it can only be '
                         'adopted before they start')
    new_cfg, keys, notes = plan_adopt(job, role, reg, rec, exp)
    acts = list(notes)
    eng = rec['engine'] or Path(rec['rel']).parent.name
    man_p = exp / 'bin' / 'manifest.json'
    frozen = stage_status(exp, 'freeze') == 'complete' and man_p.exists()
    man = _read(man_p) if frozen else {}
    man_changed = False
    pdb = (ROOT / rec['rel']).with_suffix('.pdb')
    # the engine's runtime libraries travel with it (2026-11-05: the PHerc0358 slice's adopted grid_carve copy had no
    # libblosc2.dll, and its carve died at load with STATUS_DLL_NOT_FOUND)
    libs = sorted((ROOT / rec['rel']).parent.glob('*.dll'))
    src_files = [ROOT / rec['rel']] + ([pdb] if pdb.exists() else []) + libs
    for key in keys:
        new_cfg.setdefault('tools', {})[key] = [Path(rec['rel']).as_posix()] + [f.relative_to(ROOT).as_posix() for f in src_files[1:]]
        new_cfg.setdefault('expected_sha256', {})[key] = rec['sha256']
        if not frozen:
            continue
        if key in man and man[key].get('sha256') == rec['sha256']:
            acts.append(f'{key}: the manifest already runs the record')
            continue
        d = exp / 'bin' / f'{key}_{eng}'
        acts.append(f'{key}: copy {rec["rel"]} -> {_rel(d)}; manifest[{key}] -> it'
                    + (f', previous kept as {key}_before_{eng}' if key in man else ' (a new key)'))
        if apply:
            d.mkdir(parents=True, exist_ok=True)
            for f in src_files:
                if not (d / f.name).exists():
                    shutil.copy2(f, d / f.name)
            if hasher.sha(d / Path(rec['rel']).name) != rec['sha256']:
                raise SystemExit(f'adopt: the copy in {d} does not match the record')
            if key in man:
                man[f'{key}_before_{eng}'] = man[key]
            man[key] = dict(path=(d / Path(rec['rel']).name).relative_to(exp).as_posix(), sha256=rec['sha256'],
                            source=rec['rel'], added_utc=now_utc(),
                            added_by=f'scripts/engine_audit.py adopt ({role}, mode {mode}): the engine of record')
            man_changed = True
            with open(exp / 'bin' / 'SHA256SUMS.txt', 'a', encoding='utf-8') as fh:
                fh.write(f'{rec["sha256"]}  {key}_{eng}/{Path(rec["rel"]).name}\n')
    if apply and man_changed:
        tmp = man_p.with_name('manifest.json.tmp')
        tmp.write_text(json.dumps(man, indent=1) + '\n', encoding='utf-8')
        os.replace(tmp, man_p)
    if new_cfg != job:
        acts.append(f'config {cfg_path.name}: tools/expected_sha256 of {keys} -> the record (backup beside it)')
        if apply:
            bak = cfg_path.with_name(cfg_path.stem + f'_before_adopt_{role}_{time.strftime("%Y%m%dT%H%M%S")}.json')
            shutil.copy2(cfg_path, bak)
            tmp = cfg_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(new_cfg, indent=1) + '\n', encoding='utf-8')
            os.replace(tmp, cfg_path)
    return acts


# ------------------------------------------------------------------------------------------------- the driver hook
HOOK_LOG = 'engine_hook.jsonl'           # EXP/logs/: stage starts and the hook's decisions (append-only)


def note_stage_start(exp, stage):
    """Record that `stage` started in this job (EXP/logs/engine_hook.jsonl): a stage interrupted before its marker
    must never resume on another engine."""
    d = Path(exp) / 'logs'
    d.mkdir(parents=True, exist_ok=True)
    with open(d / HOOK_LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(event='stage_start', stage=stage, utc=now_utc())) + '\n')


def stages_started(exp):
    out = set()
    try:
        for line in (Path(exp) / 'logs' / HOOK_LOG).read_text(encoding='utf-8').splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get('event') == 'stage_start':
                out.add(rec.get('stage'))
    except OSError:
        pass
    return out


def role_started(exp, role, r):
    """Has any stage of the role begun in this job? Its marker (any status), a recorded stage start, or the work it
    leaves before a marker (the inventory folder, a bottom-up run folder, a ribbon log) -- conservative on purpose."""
    exp = Path(exp)
    stages = r.get('stages', [])
    if any(stage_status(exp, st) is not None for st in stages) or (set(stages) & stages_started(exp)):
        return True
    if role == 'asm_inventory_bottom_up':
        inv = exp / 'inventory'
        if inv.is_dir() and any(q.name != 'charts' for q in inv.iterdir()):
            return True
        if any(exp.glob('*inventory_bottom_up_*')):
            return True
    if role == 'asm_ribbon' and any(exp.glob('*inventory_bottom_up_*/qc_review/ribbon.log')):
        return True
    return False


def hook(cfg_path, roles, context, stage=None, registry=None, hasher=None, log=print):
    """The engines of record inside a running region job (user 2026-10-10: "never have another kerfuffle like this for
    the engines again"): for each role, the executable the job WILL run (frozen manifest entry, else its config tool);
    when that is a SUPERSEDED engine of the role, adopt the record if it is safe -- a band role (the mesher) at any
    band or stage start, a stage role only while none of its stages has begun (inventory and bottom-up together: the
    bottom-up reads the inventory's .asr) -- and log it; otherwise log a WARN and keep the frozen engine. Returns True
    when the config / manifest changed (the caller reloads its job)."""
    reg = registry or load_registry()
    h = hasher or Hasher(OUT / 'sha_cache.json')
    cfg_path = Path(cfg_path)
    job = _read(cfg_path)
    exp = ROOT / job['exp']
    changed = False
    pins = job.get('engine_pins') or {}
    for role in roles:
        r = reg.roles.get(role)
        if not r:
            continue
        if r.get('stages') and all(stage_status(exp, st) == 'complete' for st in r['stages']):
            continue                     # the role's work is done: its manifest keeps what made it (provenance)
        if role in pins:
            continue                     # the job's owner pinned this role's engine (engine_pins: {role: reason})
        man_p = exp / 'bin' / 'manifest.json'
        man = _read(man_p) if (stage_status(exp, 'freeze') == 'complete' and man_p.exists()) else {}
        for key in role_keys(job, role, r):
            exe = (exp / man[key]['path']) if key in man else (ROOT / job['tools'][key][0])
            sha = h.sha(exe)
            if sha is None:
                continue
            state, _, ent = reg.classify(sha, role)
            if state == 'unregistered':
                log(f'engine: {role} ({key}) runs {exe.name} {sha[:12]}, which the registry does not know (configs/engines.json)')
                continue
            if state != 'superseded':
                continue
            mode = r.get('adopt', 'stage')
            started = role_started(exp, role, r)
            safe = mode == 'band' or (mode == 'stage' and not started)
            rec = r['record']
            if safe:
                try:
                    acts = adopt(cfg_path, role, apply=True, registry=reg, hasher=h)
                    changed = True
                    log(f'engine: {role} ({key}) was the SUPERSEDED {ent["path"]} ({sha[:12]}); adopted the record '
                        f'{rec["path"]} ({rec["sha256"][:12]}) at {context} {stage or ""}: {"; ".join(acts)}')
                    _hook_note(exp, dict(event='adopt', role=role, key=key, was=sha, record=rec['sha256'], context=context, stage=stage))
                except SystemExit as e:
                    log(f'engine: WARN {role} ({key}) runs the SUPERSEDED {ent["path"]}; adopt refused ({e}); the frozen engine runs')
            else:
                log(f'engine: WARN {role} ({key}) runs the SUPERSEDED {ent["path"]} ({sha[:12]}); a stage of the role has '
                    f'begun, so the frozen engine runs (record {rec["path"]})')
                _hook_note(exp, dict(event='kept_superseded', role=role, key=key, sha=sha, context=context, stage=stage))
            break
        if changed:
            job = _read(cfg_path)                           # a split may have moved a select key
    h.save()
    return changed


def _hook_note(exp, rec):
    try:
        d = Path(exp) / 'logs'
        d.mkdir(parents=True, exist_ok=True)
        rec['utc'] = now_utc()
        with open(d / HOOK_LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
    except OSError:
        pass


# ------------------------------------------------------------------------------------------------- register / promote
def _write_registry(reg_dict, path=None):
    path = Path(path or REGISTRY)
    reg_dict['updated_utc'] = now_utc()
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(reg_dict, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def register(role, exe, as_='candidate', why=None, status=None, path=None, hasher=None):
    """Add a published engine to a role, retaining an absolute path for engines outside the workspace.
    as_: candidate (the default), record (only for a new role), alternative or superseded."""
    path = Path(path or REGISTRY)
    reg = json.loads(path.read_text(encoding='utf-8'))
    exe = Path(exe)
    if not exe.is_absolute():
        exe = ROOT / exe
    exe = exe.resolve()
    try:
        rel = exe.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel = exe.as_posix()
    sha = (hasher or Hasher()).sha(exe)
    if sha is None:
        raise SystemExit(f'register: {exe} does not exist')
    if role in reg['roles']:
        r = reg['roles'][role]
        for e in [r['record']] + r.get('candidates', []) + r.get('alternatives', []) + r.get('superseded', []):
            if e['sha256'] == sha:
                raise SystemExit(f'register: {rel} ({sha[:12]}) is already registered for {role}')
    e = dict(engine=exe.parent.name, path=rel, sha256=sha)
    # Take-in resolves capabilities from the registry, so preserve a frozen
    # manifest's declarations only when they describe this exact binary.
    manifest_path = exe.parent / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('sha256') == sha and 'capabilities' in manifest:
            caps = manifest['capabilities']
            if not isinstance(caps, list) or not all(isinstance(c, str) and c for c in caps):
                raise SystemExit(f'register: invalid capabilities in {manifest_path}')
            e['capabilities'] = list(dict.fromkeys(caps))
    if why:
        e['why'] = why
    if status:
        e['status'] = status
    if role not in reg['roles']:
        if as_ != 'record':
            raise SystemExit(f'register: {role} is a new role; register its first engine --as record (and add keys/stages)')
        reg['roles'][role] = dict(doc='', record=e, candidates=[], superseded=[], selftest=['--selftest'], adopt='next_run')
    elif as_ == 'record':
        raise SystemExit(f'register: {role} has a record; register the new engine as a candidate, then promote it')
    else:
        key = dict(candidate='candidates', alternative='alternatives', superseded='superseded')[as_]
        reg['roles'][role].setdefault(key, []).append(e)
    _write_registry(reg, path)
    return e


def register_local(src, role=None, path=None, registry=None, hasher=None):
    """This machine's engines into configs/engines.local.json. `src` a build directory: every role whose record's
    file name (without .exe on POSIX) is there; `src` a file: that one, for `role`. Entries are merged into the file
    (a role registered again is replaced). Returns {role: entry}."""
    reg = registry or load_registry()
    hasher = hasher or Hasher()
    src = Path(src)
    if not src.is_absolute():
        src = Path.cwd() / src
    found = {}
    if src.is_dir():
        for r_name, r in sorted(reg.roles.items()):
            if role and r_name != role:
                continue
            base = Path(r['record']['path']).name
            name = base if os.name == 'nt' else (base[:-4] if base.lower().endswith('.exe') else base)
            if (src / name).is_file():
                found[r_name] = src / name
    elif src.is_file():
        if not role:
            raise SystemExit('register-local: a single executable needs its role: register-local <exe> <role>')
        found[role] = src
    else:
        raise SystemExit(f'register-local: {src} does not exist')
    if not found:
        raise SystemExit(f'register-local: no engine of a registered role in {src}')
    built_from = ''
    try:
        built_from = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), capture_output=True, text=True,
                                    timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    p = Path(path) if path else ROOT.joinpath(*LOCAL_REGISTRY)
    doc = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}
    doc['_doc'] = ('This machine\'s engines (gitignored): engine_audit.resolve(role) returns these instead of the '
                   'registry\'s records, which are SPICYBOY\'s published binaries. Written by `python '
                   'scripts/engine_audit.py register-local <build dir>` (docs/toolchain-port.md).')
    roles = doc.setdefault('roles', {})
    out = {}
    for r_name, exe_path in found.items():
        sha = hasher.sha(exe_path)
        try:
            rel = exe_path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            rel = str(exe_path.resolve()).replace(BS, '/')
        e = dict(engine=f'local_{built_from[:10]}' if built_from else 'local', path=rel, sha256=sha, built_from=built_from,
                 registered=now_utc())
        roles[r_name] = out[r_name] = e
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8')
    return out


def promote(role, engine, why=None, path=None, *, seam_plans=None):
    """A candidate (by engine name or path) becomes the record; the old record moves to superseded."""
    path = Path(path or REGISTRY)
    reg = json.loads(path.read_text(encoding='utf-8'))
    r = reg['roles'][role]
    hit = [c for c in r.get('candidates', []) + r.get('alternatives', []) if engine in (c.get('engine'), c['path'])]
    if len(hit) != 1:
        raise SystemExit(f'promote: {engine} names {len(hit)} candidates of {role}')
    new = hit[0]
    old = dict(r['record'])
    proof = None
    if role in ('asm_ribbon', 'asm_ribbon_assembly', 'asm_ribbon_grow'):
        if __package__:
            from .assemble.check_assembly_seams import qualification
        else:
            from assemble.check_assembly_seams import qualification
        # Run every catalog against the executed candidate before changing the registry.
        proof = qualification(role, new, seam_plans, ROOT / 'configs/assembly_seams', previous=old)
    elif seam_plans:
        raise ValueError('Seam plans apply only to assembly or grow releases')
    old['why'] = (old.get('why', '') + f' -- superseded {now_utc()[:10]} by {new.get("engine")}').strip(' -')
    r['candidates'] = [c for c in r.get('candidates', []) if c is not new]
    r['alternatives'] = [c for c in r.get('alternatives', []) if c is not new]
    new = dict(new)
    new.pop('status', None)
    if why:
        new['why'] = why
    if proof is not None:
        new['seam_replay'] = proof
    new['promoted_utc'] = now_utc()
    r['record'] = new
    r.setdefault('superseded', []).insert(0, old)
    _write_registry(reg, path)
    return new, old


# ------------------------------------------------------------------------------------------------- selftest
def selftest():
    import selftest_scratch as ST
    global ROOT
    fails = []

    def check(c, msg):
        if not c:
            fails.append(msg)

    saved = ROOT
    td = ST.make('engine_audit')
    try:
        ROOT = Path(td)
        eng = ROOT / 'output' / 'engines'
        for name, body in (('m_old', b'mesher old'), ('m_new', b'mesher new'), ('m_cand', b'mesher candidate'),
                           ('a_rec', b'asm record'), ('a_old', b'asm old'), ('x_unreg', b'unregistered'),
                           ('r_rec', b'ribbon record')):
            (eng / name).mkdir(parents=True)
            (eng / name / 'tool.exe').write_bytes(body)
        (eng / 'm_new' / 'rt.dll').write_bytes(b'runtime library')
        h = Hasher()
        S = {n: h.sha(eng / n / 'tool.exe') for n in ('m_old', 'm_new', 'm_cand', 'a_rec', 'a_old', 'x_unreg', 'r_rec')}
        reg = dict(roles=dict(
            mesher=dict(keys=['mesher'], stages=['mesh'], adopt='band', selftest=['--selftest'],
                        record=dict(engine='m_new', path='output/engines/m_new/tool.exe', sha256=S['m_new']),
                        candidates=[dict(engine='m_cand', path='output/engines/m_cand/tool.exe', sha256=S['m_cand'], status='gate')],
                        superseded=[dict(engine='m_old', path='output/engines/m_old/tool.exe', sha256=S['m_old'])]),
            asm=dict(select=['inventory_tool', 'asm_tool'], stages=['assemble'], adopt='stage', selftest=['--selftest'],
                     record=dict(engine='a_rec', path='output/engines/a_rec/tool.exe', sha256=S['a_rec']),
                     superseded=[dict(engine='a_old', path='output/engines/a_old/tool.exe', sha256=S['a_old'])]),
            ribbon=dict(select=['ribbon_tool'], stages=['review'], adopt='stage', selftest=['--selftest'],
                        record=dict(engine='r_rec', path='output/engines/r_rec/tool.exe', sha256=S['r_rec'])),
            gui=dict(shortcut='GUI.lnk', selftest=['--selftest'], adopt='shortcut',
                     record=dict(engine='m_new', path='output/engines/a_rec/tool.exe', sha256=S['a_rec']))))
        rp = ROOT / 'configs' / 'engines.json'
        rp.parent.mkdir(parents=True)
        rp.write_text(json.dumps(reg))
        R = load_registry(rp)
        native = str(eng / 'r_rec' / 'tool.exe')
        wrapped = ['python.exe', str(ROOT / 'scripts/assemble/ribbon_selftest.py'), native]
        check(selftest_executable(wrapped) == native, 'scratch wrapper identifies the tested native engine')
        remote_wrapped = ['python.exe', str(ROOT / 'scripts/assemble/ribbon_remote_selftest.py'), native, '--machine', 'worker']
        check(selftest_executable(remote_wrapped) == native, 'remote scratch wrapper identifies the pinned native engine')
        check(selftest_executable(remote_wrapped[:-2]) is None, 'remote wrapper requires an explicit machine')
        check(selftest_executable(['python.exe','arbitrary_test.py',native]) is None,
              'ordinary Python tests cannot claim a native selftest')
        receipt = ROOT / 'output/test_suite/wrapped/results.json'
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(dict(tests=[dict(argv=wrapped,status='pass',started='2026-01-01')])))
        check(latest_test_results()[norm(native)][0] == 'pass', 'wrapped selftest receipt is recognized')
        receipt.write_text(json.dumps(dict(tests=[dict(argv=wrapped,status='fail',started='2026-01-02')])))
        check(latest_test_results()[norm(native)][0] == 'fail', 'wrapped failure stays a failure')
        # (2026-11-17) the newest result of each TEST, the exe graded by its worst test: another test's newer pass does
        # not hide a failure, and an xfail (a check on record as stale) is not one
        receipt.write_text(json.dumps(dict(tests=[dict(name='a', argv=[native, '--selftest'], status='pass', started='2026-01-03'),
                                                  dict(name='b', argv=[native, '--other'], status='fail', started='2026-01-01')])))
        check(latest_test_results()[norm(native)][0] == 'fail', 'a newer pass of another test does not hide a failure')
        receipt.write_text(json.dumps(dict(tests=[dict(name='a', argv=[native, '--selftest'], status='pass', started='2026-01-03'),
                                                  dict(name='b', argv=[native, '--other'], status='fail', started='2026-01-01'),
                                                  dict(name='b', argv=[native, '--other'], status='xfail', started='2026-01-04')])))
        check(latest_test_results()[norm(native)][0] == 'xfail', 'the newest run of each test counts')
        receipt.unlink()
        check(R.classify(S['m_old'], 'mesher')[0] == 'superseded', 'classify superseded')
        check(R.classify(S['m_new'], 'mesher')[0] == 'record', 'classify record')
        check(R.classify(S['m_cand'], 'mesher')[0] == 'candidate', 'classify candidate')
        check(R.classify(S['x_unreg'])[0] == 'unregistered', 'classify unregistered')
        check(R.classify(S['a_rec'], 'mesher')[0] == 'unregistered', 'a sha known to another role is unregistered for this one')
        check(resolve('mesher', R, h)['sha256'] == S['m_new'], 'resolve')
        (eng / 'm_new' / 'tool.exe').write_bytes(b'tampered')
        try:
            resolve('mesher', R, Hasher())
            check(False, 'resolve must refuse a record whose sha changed')
        except RuntimeError:
            pass
        (eng / 'm_new' / 'tool.exe').write_bytes(b'mesher new')
        # inside a run (a take-in plan pins its engines; the runner names it in VESUVIUS_RUN_SPEC): the pinned engine,
        # never the record; an unpinned role, a changed pinned file and a spec without engines all raise
        spec = ROOT / 'takein' / 'plan.json'
        spec.parent.mkdir(parents=True)
        spec.write_text(json.dumps(dict(engines=dict(mesher=dict(engine='m_cand', path=str(eng / 'm_cand' / 'tool.exe'),
                                                                 sha256=S['m_cand'])))))
        stub = ROOT / 'old_plan.json'
        stub.write_text(json.dumps(dict(moved_to=str(spec))))
        got = resolve('mesher', R, Hasher(), run_spec=str(spec))
        check(got['sha256'] == S['m_cand'] and got['run_spec'] == str(spec), f'resolve takes the run spec pin {got}')
        got = resolve('mesher', R, Hasher(), run_spec=str(stub))
        check(got['sha256'] == S['m_cand'] and got['run_spec'] == str(spec), 'resolve follows a forwarding stub')
        for bad, why in ((lambda: resolve('asm', R, Hasher(), run_spec=str(spec)), 'an unpinned role'),):
            try:
                bad()
                check(False, f'resolve inside a run must refuse {why}')
            except RuntimeError:
                pass
        old_env = os.environ.get(RUN_SPEC_ENV)
        os.environ[RUN_SPEC_ENV] = str(spec)
        try:
            check(resolve('mesher', R, Hasher())['sha256'] == S['m_cand'], 'VESUVIUS_RUN_SPEC names the run spec')
            check(resolve('mesher', R, Hasher(), run_spec=False)['sha256'] == S['m_new'], 'run_spec=False ignores it')
            (eng / 'm_cand' / 'tool.exe').write_bytes(b'tampered candidate')
            try:
                resolve('mesher', R, Hasher())
                check(False, 'resolve must refuse a pinned engine whose sha changed')
            except RuntimeError:
                pass
            (eng / 'm_cand' / 'tool.exe').write_bytes(b'mesher candidate')
            spec.write_text(json.dumps(dict(engines={})))
            try:
                resolve('mesher', R, Hasher())
                check(False, 'resolve must refuse a run spec that pins no engines')
            except RuntimeError:
                pass
        finally:
            if old_env is None:
                os.environ.pop(RUN_SPEC_ENV, None)
            else:
                os.environ[RUN_SPEC_ENV] = old_env
        # this machine's engines (configs/engines.local.json): register-local finds a build's binaries by the
        # records' file names (no .exe on POSIX), resolve() prefers them and checks their sha like a record's
        bd = ROOT / 'build' / 'cmake' / 'bin'
        bd.mkdir(parents=True)
        built = bd / ('tool.exe' if os.name == 'nt' else 'tool')
        built.write_bytes(b'mesher built on this machine')
        got = register_local(bd, registry=R, hasher=Hasher())
        check(sorted(got) == ['asm', 'gui', 'mesher', 'ribbon'], f'register-local by record file name {sorted(got)}')
        loc = resolve('mesher', R, Hasher())
        check(loc.get('local') and loc['sha256'] == Hasher().sha(built), f'resolve prefers the local engine {loc}')
        got = register_local(built, 'mesher', registry=R, hasher=Hasher())
        check(list(got) == ['mesher'] and len(load_local()) == 4, 'register-local of one file merges')
        built.write_bytes(b'rebuilt without registering')
        try:
            resolve('mesher', R, Hasher())
            check(False, 'resolve must refuse a local engine whose sha changed')
        except RuntimeError:
            pass
        check(resolve('mesher', R, Hasher(), local={})['sha256'] == S['m_new'], 'local={} -> the record')
        ROOT.joinpath(*LOCAL_REGISTRY).unlink()
        check(resolve('mesher', R, Hasher())['sha256'] == S['m_new'], 'no local file -> the record')
        # a frozen job on the old mesher with mesh still to run, assemble not started; a planned job; a finished job
        jobs = ROOT / 'configs' / 'region_jobs'
        jobs.mkdir(parents=True)
        exp = ROOT / 'output' / 'jobs' / 'j1'
        (exp / 'stages').mkdir(parents=True)
        (exp / 'bin' / 'mesher').mkdir(parents=True)
        shutil.copy2(eng / 'm_old' / 'tool.exe', exp / 'bin' / 'mesher' / 'tool.exe')
        (exp / 'stages' / 'freeze.json').write_text(json.dumps(dict(status='complete')))
        (exp / 'stages' / 'mesh_band_z0.json').write_text(json.dumps(dict(status='complete')))
        (exp / 'bin' / 'manifest.json').write_text(json.dumps(dict(mesher=dict(path='bin/mesher/tool.exe', sha256=S['m_old']))))
        j1 = dict(id='j1', exp='output/jobs/j1', asm_tool='asm_a', tools=dict(mesher=['output/engines/m_old/tool.exe'],
                                                                              asm_a=['output/engines/a_old/tool.exe']))
        (jobs / 'j1.json').write_text(json.dumps(j1))
        (jobs / 'j1_before_x.json').write_text(json.dumps(j1))            # backups are skipped
        j2 = dict(id='j2', exp='output/jobs/j2', asm_tool='asm_a', tools=dict(mesher=['output/engines/m_new/tool.exe'],
                                                                              asm_a=['output/engines/a_rec/tool.exe']))
        (jobs / 'j2.json').write_text(json.dumps(j2))
        exp3 = ROOT / 'output' / 'jobs' / 'j3'
        (exp3 / 'stages').mkdir(parents=True)
        for s in ('freeze', 'mesh', 'assemble'):
            (exp3 / 'stages' / f'{s}.json').write_text(json.dumps(dict(status='complete')))
        (jobs / 'j3.json').write_text(json.dumps(dict(j1, id='j3', exp='output/jobs/j3')))
        check([p.name for p in region_job_configs()] == ['j1.json', 'j2.json', 'j3.json'], f'configs {[p.name for p in region_job_configs()]}')
        MA = ('mesher', 'asm')                                         # the ribbon role is checked further down
        f1 = [f for f in check_job(jobs / 'j1.json', R, Hasher()) if f['role'] in MA]
        kinds = sorted((f['role'], f['severity'], f['source']) for f in f1)
        check(kinds == [('asm', 'ERROR', 'config'), ('mesher', 'ERROR', 'manifest')], f'j1 findings {kinds}')
        sev = {f['role']: f['severity'] for f in check_job(jobs / 'j1.json', R, Hasher(), plan=(set(), {'j1'})) if f['role'] in MA}
        check(sev == {'asm': 'INFO', 'mesher': 'INFO'}, f'a dropped job is only noted {sev}')
        j4 = dict(j1, id='j4', exp='output/jobs/j4')                 # never frozen, its config written long ago
        (jobs / 'j4.json').write_text(json.dumps(j4))
        old_t = time.time() - 10 * 86400
        os.utime(jobs / 'j4.json', (old_t, old_t))
        sev = {f['role']: f['severity'] for f in check_job(jobs / 'j4.json', R, Hasher(), plan=(set(), set())) if f['role'] in MA}
        check(sev == {'asm': 'WARN', 'mesher': 'WARN'}, f'a dormant unfrozen job is a warning {sev}')
        sev = {f['role']: f['severity'] for f in check_job(jobs / 'j4.json', R, Hasher(), plan=({'j4'}, set())) if f['role'] in MA}
        check(sev == {'asm': 'ERROR', 'mesher': 'ERROR'}, f'a queued job on superseded engines is an error {sev}')
        # (2026-11-17) a retired campaign's dormant job is only noted; liveness still wins
        sev = {f['role']: f['severity'] for f in check_job(jobs / 'j4.json', R, Hasher(), plan=(set(), set()),
                                                           retired={'j4.json': {}}) if f['role'] in MA}
        check(sev == {'asm': 'INFO', 'mesher': 'INFO'}, f'a retired dormant job is only noted {sev}')
        sev = {f['role']: f['severity'] for f in check_job(jobs / 'j4.json', R, Hasher(), plan=({'j4'}, set()),
                                                           retired={'j4.json': {}}) if f['role'] in MA}
        check(sev == {'asm': 'ERROR', 'mesher': 'ERROR'}, f'a retired job queued again is graded live {sev}')
        ROOT.joinpath(*RETIRED_JOBS).write_text(json.dumps(dict(retired={'J4.json': dict(why='test')})))
        check('j4.json' in retired_jobs(), f'the retired list is read, case-folded {retired_jobs()}')
        sev = {f['role']: f['severity'] for f in check_job(jobs / 'j4.json', R, Hasher(), plan=(set(), set())) if f['role'] in MA}
        check(sev == {'asm': 'INFO', 'mesher': 'INFO'}, f'the retired list on disk retires the job {sev}')
        ROOT.joinpath(*RETIRED_JOBS).unlink()
        (jobs / 'j4.json').unlink()
        # (2026-11-17) a missing binary is graded by the job's state as a superseded one is: queued -> ERROR; a plan that
        # never ran (no folder) or a dropped box -> INFO; a dormant job whose folder exists -> WARN
        j5 = dict(j1, id='j5', exp='output/jobs/j5', tools=dict(j1['tools'], mesher=['output/engines/gone/tool.exe']))
        (jobs / 'j5.json').write_text(json.dumps(j5))
        os.utime(jobs / 'j5.json', (old_t, old_t))

        def missing_sev(plan):
            got = [f for f in check_job(jobs / 'j5.json', R, Hasher(), plan=plan) if f['role'] == 'mesher']
            return [f['severity'] for f in got if 'does not exist' in f['message']]
        check(missing_sev(({'j5'}, set())) == ['ERROR'], f'a queued job with a missing binary is an error {missing_sev(({"j5"}, set()))}')
        check(missing_sev((set(), set())) == ['INFO'], f'a plan that never ran is only noted {missing_sev((set(), set()))}')
        check(missing_sev((set(), {'j5'})) == ['INFO'], f'a dropped box is only noted {missing_sev((set(), {"j5"}))}')
        (ROOT / 'output' / 'jobs' / 'j5').mkdir(parents=True)
        check(missing_sev((set(), set())) == ['WARN'], f'a dormant job that ran is a warning {missing_sev((set(), set()))}')
        (jobs / 'j5.json').unlink()
        (ROOT / 'output' / 'jobs' / 'j5').rmdir()
        check([f for f in check_job(jobs / 'j2.json', R, Hasher()) if f['role'] in MA] == [], 'j2 (planned, records) is clean')
        check([f for f in check_job(jobs / 'j3.json', R, Hasher()) if f['role'] in MA] == [], 'j3 (finished) is not flagged')
        # adopt: dry run changes nothing; apply moves the manifest + config; a stage role refuses after its stage started
        acts = adopt(jobs / 'j1.json', 'mesher', apply=False, registry=R, hasher=Hasher())
        check(_read(exp / 'bin' / 'manifest.json')['mesher']['sha256'] == S['m_old'], 'a dry run changed the manifest')
        check(any('manifest[mesher]' in a for a in acts), f'dry-run plan {acts}')
        adopt(jobs / 'j1.json', 'mesher', apply=True, registry=R, hasher=Hasher())
        man = _read(exp / 'bin' / 'manifest.json')
        check(man['mesher']['sha256'] == S['m_new'] and man['mesher_before_m_new']['sha256'] == S['m_old'], f'adopted manifest {man}')
        check(_read(jobs / 'j1.json')['tools']['mesher'] == ['output/engines/m_new/tool.exe', 'output/engines/m_new/rt.dll'],
              'config tools updated, with the runtime library')
        check((exp / 'bin' / 'mesher_m_new' / 'rt.dll').exists(), 'the runtime library travels with the adopted copy')
        check(any(p.name.startswith('j1_before_adopt_mesher_') for p in jobs.iterdir()), 'config backup')
        check([f for f in check_job(jobs / 'j1.json', R, Hasher()) if f['role'] == 'mesher'] == [], 'j1 mesher clean after adopt')
        (exp / 'stages' / 'assemble.json').write_text(json.dumps(dict(status='running')))
        try:
            adopt(jobs / 'j1.json', 'asm', apply=True, registry=R, hasher=Hasher())
            check(False, 'a stage role must refuse once its stage has a marker')
        except SystemExit:
            pass
        # a tool shared by the bottom-up and the ribbon (no ribbon_tool): adopting the ribbon must NOT touch asm_tool's
        # entry (pherc-leads 2026-10-10); adopting the bottom-up pins the ribbon to the old key explicitly
        j5 = dict(id='j5', exp='output/jobs/j5', asm_tool='asm_p', inventory_tool='asm_p',
                  tools=dict(asm_p=['output/engines/a_old/tool.exe']))
        (jobs / 'j5.json').write_text(json.dumps(j5))
        check(sorted(key_roles(j5, R)['asm_p']) == ['asm', 'ribbon'], f'key roles {key_roles(j5, R)}')
        adopt(jobs / 'j5.json', 'ribbon', apply=True, registry=R, hasher=Hasher())
        c5 = _read(jobs / 'j5.json')
        check(c5['asm_tool'] == 'asm_p' and c5['tools']['asm_p'] == ['output/engines/a_old/tool.exe'], f'the bottom-up kept its tool {c5}')
        check(c5['ribbon_tool'] != 'asm_p' and c5['tools'][c5['ribbon_tool']] == ['output/engines/r_rec/tool.exe'], f'the ribbon got its own tool {c5}')
        (jobs / 'j5.json').write_text(json.dumps(j5))
        adopt(jobs / 'j5.json', 'asm', apply=True, registry=R, hasher=Hasher())
        c5 = _read(jobs / 'j5.json')
        check(c5['ribbon_tool'] == 'asm_p' and c5['tools']['asm_p'] == ['output/engines/a_old/tool.exe'], f'the ribbon was pinned to the old key {c5}')
        check(c5['asm_tool'] == c5['inventory_tool'] != 'asm_p' and c5['tools'][c5['asm_tool']] == ['output/engines/a_rec/tool.exe'],
              f'inventory_tool and asm_tool moved together {c5}')
        j6 = dict(id='j6', exp='output/jobs/j6', asm_tool='mesher', tools=dict(mesher=['output/engines/m_old/tool.exe']))
        (jobs / 'j6.json').write_text(json.dumps(j6))
        try:
            adopt(jobs / 'j6.json', 'mesher', apply=True, registry=R, hasher=Hasher())
            check(False, 'a fixed-key role sharing its tool must refuse')
        except SystemExit:
            pass
        for f in ('j5.json', 'j6.json'):
            (jobs / f).unlink()
        for f in jobs.glob('j5_before_adopt_*.json'):
            f.unlink()
        # a frozen job whose EXP lives outside the repo (the 9.362 um boxes in separate storage, 2026-10-13):
        # adopt plans and applies with the absolute folder (its plan text used to crash on relative_to(ROOT))
        with ST.scratch('engine_audit_external') as od:
            exp7 = Path(od) / 'jobs' / 'j7'
            (exp7 / 'stages').mkdir(parents=True)
            (exp7 / 'bin' / 'asm_q').mkdir(parents=True)
            shutil.copy2(eng / 'a_old' / 'tool.exe', exp7 / 'bin' / 'asm_q' / 'tool.exe')
            (exp7 / 'stages' / 'freeze.json').write_text(json.dumps(dict(status='complete')))
            (exp7 / 'bin' / 'manifest.json').write_text(json.dumps(dict(asm_q=dict(path='bin/asm_q/tool.exe', sha256=S['a_old']))))
            j7 = dict(id='j7', exp=exp7.as_posix(), asm_tool='asm_q', inventory_tool='asm_q', ribbon_tool='r_q',
                      tools=dict(asm_q=['output/engines/a_old/tool.exe'], r_q=['output/engines/r_rec/tool.exe']))
            (jobs / 'j7.json').write_text(json.dumps(j7))
            acts = adopt(jobs / 'j7.json', 'asm', apply=False, registry=R, hasher=Hasher())
            check(any(exp7.as_posix().lower() in a.lower() for a in acts), f'outside-repo dry-run plan {acts}')
            adopt(jobs / 'j7.json', 'asm', apply=True, registry=R, hasher=Hasher())
            man7 = _read(exp7 / 'bin' / 'manifest.json')
            check(man7['asm_q']['sha256'] == S['a_rec'] and man7['asm_q_before_a_rec']['sha256'] == S['a_old'] and
                  (exp7 / 'bin' / 'asm_q_a_rec' / 'tool.exe').exists(), f'outside-repo adopt {man7}')
            (jobs / 'j7.json').unlink()
            for f in jobs.glob('j7_before_adopt_*.json'):
                f.unlink()
        # shortcuts, processes, published engines, tests
        sf = shortcut_findings(R, Hasher(), {'GUI.lnk': str(eng / 'a_old' / 'tool.exe')})
        check(sf and sf[0]['severity'] == 'ERROR', f'a shortcut to an engine the role does not know is an error {sf}')
        sf = shortcut_findings(R, Hasher(), {'GUI.lnk': str(eng / 'a_rec' / 'tool.exe')})
        check(sf and sf[0]['severity'] == 'OK', f'a shortcut to the record is ok {sf}')
        # a shortcut that runs a launcher starting resolve(role) follows every promotion: ok for its role only
        gui_role = next(role for role, r in R.roles.items() if r.get('shortcut') == 'GUI.lnk')
        check(launcher_of(r'C:\venv\Scripts\pythonw.exe', r'-B D:\repo\scripts\ink\start_annotator_checked.py')
              == 'launcher:scripts/ink/start_annotator_checked.py', 'a python launcher shortcut is recognised')
        check(launcher_of(r'C:\tools\annotator.exe', r'scripts\ink\start_annotator_checked.py') is None,
              'only a Python interpreter runs a launcher')
        RESOLVING_LAUNCHERS['scripts/selftest_launcher.py'] = gui_role
        try:
            sf = shortcut_findings(R, Hasher(), {'GUI.lnk': 'launcher:scripts/selftest_launcher.py'})
            check(sf and sf[0]['severity'] == 'OK', f'a shortcut to its role\'s resolving launcher is ok {sf}')
            sf = shortcut_findings(R, Hasher(), {'GUI.lnk': 'launcher:scripts/ink/start_annotator_checked.py'})
            check(sf and sf[0]['severity'] == 'ERROR', f'a launcher of another role is an error {sf}')
        finally:
            RESOLVING_LAUNCHERS.pop('scripts/selftest_launcher.py', None)
        pf, live = process_findings(R, Hasher(), [('1', str(eng / 'm_old' / 'tool.exe'), 'x'),
                                                  ('2', 'C:/python.exe', f'python region_job.py {jobs / "j2.json"}')])
        check(len(pf) == 1 and pf[0]['severity'] == 'WARN', f'a running superseded engine is a warning {pf}')
        check('j2.json' in live, 'a live controller marks its config running')
        rf = registry_findings(R, Hasher())
        check(any(f['kind'] == 'unregistered' and 'x_unreg' in f['where'] for f in rf), 'unregistered published engine found')
        check(any(f['kind'] == 'decision' for f in rf), 'a candidate is a pending decision')
        tf = test_findings(R, {norm(eng / 'm_new' / 'tool.exe'): ('pass', 'r.json', 't'),
                               norm(eng / 'a_rec' / 'tool.exe'): ('fail', 'r.json', 't')})
        sev = {(f['role'], f['where'].split('/')[-2]): f['severity'] for f in tf}
        check(sev.get(('mesher', 'm_new')) == 'OK' and sev.get(('asm', 'a_rec')) == 'ERROR' and sev.get(('mesher', 'm_cand')) == 'WARN',
              f'test findings {sev}')
        tf = test_findings(R, {norm(eng / 'a_rec' / 'tool.exe'): ('xfail', 'r.json', 't')})
        check([f['severity'] for f in tf if f['role'] == 'asm' and 'a_rec' in f['where']] == ['OK'],
              f'an expected failure on record is not a record failure {[(f["role"], f["severity"]) for f in tf]}')
        # the driver hook: a band role is adopted at a band start; a stage role only before its stage begins
        exp7 = ROOT / 'output' / 'jobs' / 'j7'
        (exp7 / 'stages').mkdir(parents=True)
        (exp7 / 'bin' / 'mesher').mkdir(parents=True)
        shutil.copy2(eng / 'm_old' / 'tool.exe', exp7 / 'bin' / 'mesher' / 'tool.exe')
        (exp7 / 'stages' / 'freeze.json').write_text(json.dumps(dict(status='complete')))
        (exp7 / 'bin' / 'manifest.json').write_text(json.dumps(dict(mesher=dict(path='bin/mesher/tool.exe', sha256=S['m_old']))))
        j7 = dict(id='j7', exp='output/jobs/j7', asm_tool='asm_a', ribbon_tool='rib',
                  tools=dict(mesher=['output/engines/m_old/tool.exe'], asm_a=['output/engines/a_old/tool.exe'],
                             rib=['output/engines/r_rec/tool.exe']))
        (jobs / 'j7.json').write_text(json.dumps(j7))
        lines = []
        ch = hook(jobs / 'j7.json', ['mesher'], 'band', registry=R, hasher=Hasher(), log=lines.append)
        check(ch and _read(exp7 / 'bin' / 'manifest.json')['mesher']['sha256'] == S['m_new'], f'band hook adopts {lines}')
        check(any('adopted the record' in x for x in lines), f'band hook logs {lines}')
        note_stage_start(exp7, 'assemble')                  # the bottom-up began (no marker yet)
        lines = []
        ch = hook(jobs / 'j7.json', ['asm'], 'stage', stage='assemble', registry=R, hasher=Hasher(), log=lines.append)
        check(not ch and any('WARN' in x and 'frozen engine runs' in x for x in lines), f'a begun stage keeps its engine {lines}')
        check(_read(jobs / 'j7.json')['asm_tool'] == 'asm_a', 'the begun stage kept its config')
        (exp7 / 'logs' / HOOK_LOG).unlink()
        lines = []
        ch = hook(jobs / 'j7.json', ['asm'], 'stage', stage='assemble', registry=R, hasher=Hasher(), log=lines.append)
        check(ch and _read(jobs / 'j7.json')['tools'][_read(jobs / 'j7.json')['asm_tool']] == ['output/engines/a_rec/tool.exe'],
              f'a stage role is adopted before its stage begins {lines}')
        lines = []
        check(not hook(jobs / 'j7.json', ['mesher', 'asm', 'ribbon'], 'stage', stage='review', registry=R, hasher=Hasher(),
                       log=lines.append) and not lines, f'records only: nothing to do, nothing logged {lines}')
        # a job whose mesh is complete keeps its mesher (provenance), even at a later stage or band call
        (exp7 / 'bin' / 'manifest.json').write_text(json.dumps(dict(mesher=dict(path='bin/mesher/tool.exe', sha256=S['m_old']))))
        (exp7 / 'stages' / 'mesh.json').write_text(json.dumps(dict(status='complete')))
        lines = []
        check(not hook(jobs / 'j7.json', ['mesher'], 'band', registry=R, hasher=Hasher(), log=lines.append) and not lines
              and _read(exp7 / 'bin' / 'manifest.json')['mesher']['sha256'] == S['m_old'], f'a meshed job keeps its mesher {lines}')
        (exp7 / 'stages' / 'mesh.json').unlink()
        # engine_pins: the owner holds a role; the hook leaves it, the audit notes it
        j7p = dict(_read(jobs / 'j7.json'), engine_pins=dict(mesher='provenance test'))
        (jobs / 'j7.json').write_text(json.dumps(j7p))
        lines = []
        check(not hook(jobs / 'j7.json', ['mesher'], 'band', registry=R, hasher=Hasher(), log=lines.append), f'a pinned role is left {lines}')
        fp = [f for f in check_job(jobs / 'j7.json', R, Hasher()) if f['role'] == 'mesher']
        check(len(fp) == 1 and fp[0]['severity'] == 'INFO' and 'PINNED' in fp[0]['message'], f'a pin is reported as a note {fp}')
        (jobs / 'j7.json').unlink()
        for f in jobs.glob('j7_before_adopt_*.json'):
            f.unlink()
        # register a new engine as a candidate, refuse a duplicate, promote it: the old record becomes superseded
        (eng / 'm_newer').mkdir()
        (eng / 'm_newer' / 'tool.exe').write_bytes(b'mesher newer')
        manifest = eng / 'm_newer' / 'manifest.json'
        cap_registry = rp.with_name('capability_test.json')
        cap_registry.write_bytes(rp.read_bytes())
        manifest.write_text(json.dumps(dict(sha256='stale', capabilities=['ribbon_piece_grow'])))
        entry = register('mesher', eng / 'm_newer' / 'tool.exe', path=cap_registry, hasher=Hasher())
        check('capabilities' not in entry, 'stale manifest cannot declare capabilities for another binary')
        manifest.write_text(json.dumps(dict(sha256=Hasher().sha(eng / 'm_newer' / 'tool.exe'),
                                            capabilities=['ribbon_piece_grow', 'ribbon_piece_grow'])))
        entry = register('mesher', eng / 'm_newer' / 'tool.exe', why='faster', status='gate', path=rp, hasher=Hasher())
        check(entry.get('capabilities') == ['ribbon_piece_grow'], 'registration retains matching manifest capabilities')
        try:
            register('mesher', eng / 'm_newer' / 'tool.exe', path=rp, hasher=Hasher())
            check(False, 'a duplicate registration must be refused')
        except SystemExit:
            pass
        promote('mesher', 'm_newer', why='gate passed', path=rp)
        R2 = load_registry(rp)
        check(R2.roles['mesher']['record']['engine'] == 'm_newer' and 'status' not in R2.roles['mesher']['record'], 'promoted record')
        check(R2.classify(S['m_new'], 'mesher')[0] == 'superseded', 'the old record is superseded after a promotion')
        check([c['engine'] for c in R2.roles['mesher']['candidates']] == ['m_cand'], 'the promoted candidate left the list')
        # live scripts: what the queued / running jobs and the GUI run, with their local imports
        sd = ROOT / 'scripts'
        for d in ('first_letters', 'ink'):
            (sd / d).mkdir(parents=True, exist_ok=True)
        (sd / 'first_letters' / 'lane.py').write_text("import helper\nTOOL = 'output/engines/a_old/tool.exe'\n"
                                                     "PIN = 'output/engines/a_old/tool.exe'   # engine-audit: ok\n")
        (sd / 'ink' / 'helper.py').write_text("def run():\n    import os\n    return 'build/Release/tool.exe'\n")   # engine-audit: ok (fixture)
        (sd / 'ink' / 'idle.py').write_text("EXE = 'x64/Release/tool.exe'\n")   # engine-audit: ok (fixture)
        (sd / 'ink' / 'gui_tool.py').write_text("EXE = 'output/engines/x_unreg/tool.exe'\nCFG = 'configs/live/tools.json'\n")
        (ROOT / 'output' / 'other' / 'bin').mkdir(parents=True)
        (ROOT / 'output' / 'other' / 'bin' / 'tool.exe').write_bytes(b'a fork nobody registered')
        (ROOT / 'configs' / 'live').mkdir(parents=True)
        (ROOT / 'configs' / 'live' / 'tools.json').write_text(json.dumps(dict(a='output/other/bin/tool.exe', b='output/engines/a_rec/tool.exe')))
        (ROOT / 'configs' / 'live' / 'idle.json').write_text(json.dumps(dict(a='output/other/bin/tool.exe')))
        (ROOT / 'src' / 'annotator').mkdir(parents=True)
        (ROOT / 'src' / 'annotator' / 'app.cpp').write_text('run("scripts' + BS + BS + 'ink' + BS + BS + 'gui_tool.py");\n')
        JL = [dict(id=1, name='lane', owner='t', state='queued', argv=['python.exe', '-u', str(sd / 'first_letters' / 'lane.py')],
                   cwd=str(ROOT)),
              dict(id=2, name='direct', owner='t', state='queued', argv=[str(eng / 'a_old' / 'tool.exe'), 'x']),
              dict(id=3, name='running', owner='t', state='running', argv=[str(eng / 'a_old' / 'tool.exe')]),
              dict(id=4, name='BOTTOM-UP A/B old', owner='t', state='queued', argv=[str(eng / 'a_old' / 'tool.exe')]),
              dict(id=5, name='x mesh_band_z1_retry', owner='t', state='queued', argv=[str(eng / 'a_old' / 'tool.exe')]),
              dict(id=6, name='later', owner='t', state='blocked', argv=[str(eng / 'a_old' / 'tool.exe')])]
        LF, LV = live_script_findings(load_registry(rp), Hasher(), JL)
        got = sorted((f['severity'], f['kind'], f['where'].split(' (')[0]) for f in LF if f['severity'] != 'OK')
        want = sorted([('ERROR', 'script', 'scripts/first_letters/lane.py:2'), ('WARN', 'script', 'scripts/ink/helper.py:3'),
                       ('WARN', 'script', 'scripts/ink/gui_tool.py:1'), ('ERROR', 'job', 'orchestrator job 2'),
                       ('WARN', 'job', 'orchestrator job 3'), ('INFO', 'job', 'orchestrator job 4'),
                       ('WARN', 'job', 'orchestrator job 5'), ('WARN', 'job', 'orchestrator job 6'),
                       ('WARN', 'config', 'configs/live/tools.json')])
        check(got == want, f'live script findings {got}')
        check('scripts/ink/idle.py' not in LV and 'scripts/ink/helper.py' in LV and 'scripts/ink/gui_tool.py' in LV,
              f'live set {sorted(LV)}')
        # a superseded engine as a config's tool pin is an error; as a patch's provenance (fit.window_plan.tool) it is not
        old_exe = str(eng / 'a_old' / 'tool.exe')
        (ROOT / 'configs' / 'ink').mkdir(parents=True, exist_ok=True)
        (ROOT / 'configs' / 'ink' / 'prov.json').write_text(json.dumps(dict(sheets=[dict(
            closeup=dict(tools=dict(asm=old_exe)), patches=[dict(fit=dict(window_plan=dict(tool=old_exe, input='p.json')))])])))
        # (2026-11-17) a retired sheet's close-up tools are provenance; a config's engine_pins hold a role (INFO)
        (ROOT / 'configs' / 'ink' / 'retired.json').write_text(json.dumps(dict(sheets=[], retired_sheets=[dict(
            closeup=dict(tools=dict(asm=old_exe)))])))
        (ROOT / 'configs' / 'ink' / 'pinned.json').write_text(json.dumps(dict(
            engine_pins=dict(asm='the record of a submission build'), tools=dict(asm=old_exe))))
        # (2026-11-18) a take-in plan revised off a superseded engine keeps that engine's path in its revision history only
        (ROOT / 'configs' / 'ink' / 'revised.json').write_text(json.dumps(dict(
            schema='vesuvius.takein/2', rev=2, engines=dict(asm=dict(engine='a_rec', path=str(eng / 'a_rec' / 'tool.exe'))),
            revisions=[dict(rev=2, what=[dict(path='engines.asm', old=dict(engine='a_old', path=old_exe),
                                              new=dict(engine='a_rec', path=str(eng / 'a_rec' / 'tool.exe')))], why='the record changed')])))
        OF = other_config_findings(load_registry(rp), Hasher(), dirs=('configs/ink',))
        got = sorted((f['severity'], str(f['where']).replace(BS, '/')) for f in OF)
        check(got == [('ERROR', 'configs/ink/prov.json'), ('INFO', 'configs/ink/pinned.json')],
              f'provenance is not a pin; retired sheets are provenance; engine_pins hold a role: '
              f'{[(f["severity"], str(f["where"]), f["message"][:80]) for f in OF]}')
    finally:
        ROOT = saved
    if not fails:
        ST.remove(td)
    print(f'engine_audit selftest: {len(fails)} failure(s)' + (''.join(f'\n  FAIL {m}' for m in fails)))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', choices=['audit', 'check', 'resolve', 'adopt', 'register', 'promote', 'register-local'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--no-processes', action='store_true')
    ap.add_argument('--no-shortcuts', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--as', dest='as_', default='candidate', choices=['candidate', 'record', 'alternative', 'superseded'])
    ap.add_argument('--why')
    ap.add_argument('--seam-plan', action='append', type=Path,
                    help='candidate take-in plan for a seam catalog, repeat for each review scope')
    ap.add_argument('--status')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == 'resolve':
        print(json.dumps(resolve(a.args[0]), indent=1))
        return 0
    if a.cmd == 'check':
        reg, h = load_registry(), Hasher(OUT / 'sha_cache.json')
        F = check_job(a.args[0], reg, h)
        h.save()
        for f in F:
            print(f"{f['severity']:5s} {f.get('role') or '':24s} {f['message']}")
        return 1 if any(f['severity'] == 'ERROR' for f in F) else 0
    if a.cmd == 'register':
        e = register(a.args[0], a.args[1], a.as_, a.why, a.status)
        print(f'registered {e["path"]} ({e["sha256"][:12]}) as a {a.as_} of {a.args[0]}')
        return 0
    if a.cmd == 'register-local':
        got = register_local(a.args[0], a.args[1] if len(a.args) > 1 else None)
        for r_name, e in got.items():
            print(f'{r_name:24s} {e["path"]} ({e["sha256"][:12]})')
        print(f'{len(got)} engine(s) in {"/".join(LOCAL_REGISTRY)}; resolve() now returns them on this machine')
        return 0
    if a.cmd == 'promote':
        new, old = promote(a.args[0], a.args[1], a.why, seam_plans=a.seam_plan)
        print(f'{a.args[0]}: record {old["path"]} -> {new["path"]} (the old one is superseded)')
        return 0
    if a.cmd == 'adopt':
        for x in adopt(a.args[0], a.args[1], apply=a.apply):
            print(('APPLIED ' if a.apply else 'WOULD   ') + x)
        return 0
    res, out = audit(a.out, processes=not a.no_processes, shortcuts=not a.no_shortcuts)
    c = res['counts']
    for f in res['findings']:
        if f['severity'] in ('ERROR', 'WARN'):
            print(f"{f['severity']:5s} {f['kind']:12s} {f.get('role') or '':24s} {f['message'][:240]}")
    print(f"engine audit: {c.get('ERROR', 0)} errors, {c.get('WARN', 0)} warnings, {c.get('OK', 0)} ok ({res['seconds']:.0f} s); "
          f"report {out / 'REPORT.html'}")
    return 1 if c.get('ERROR') else 0


if __name__ == '__main__':
    sys.exit(main())
