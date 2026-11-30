"""annotation_zip.py -- an ink annotation workspace's lines, labels and fine-tuned models handed to another machine
as ONE zip, and its install there (2026-10-14; the user: "add support ... for exporting (to ZIPs) line and ink
annotations (so regions, the annotations, and the trained models) so ben can just hand off this as a zip").

    python scripts/ink/annotation_zip.py export [--workspace WS] [--lines NAME,...] [--runs latest|all|none|rNN,...]
                                                [--full] [--out FILE.zip | DIR]
    python scripts/ink/annotation_zip.py show <zip>                   what is in it (its HANDOFF.json, summarised)
    python scripts/ink/annotation_zip.py verify <zip>                 every byte against its MANIFEST.sha256
    python scripts/ink/annotation_zip.py install <zip> [--dest DIR]   default output/handoffs/<name>/
    python scripts/ink/annotation_zip.py selftest

(python = the repo's venv: python/.venv/Scripts/python.exe on Windows, python/.venv/bin/python on Linux.)

EXPORT reads the workspace and writes nothing in it. The workspace is the config's (configs/ink/readerv2_annotate.json,
or its .local.json, or the file RV2A_CONFIG names) unless --workspace names one. The zip holds one folder, <name>/:
  HANDOFF.json        what is in it and where it came from: machine, workspace, git commit, base model(s), the recipe,
                      per line its size and stroke counts, per run its status and models with their SHA-256
  README.md           the same for a person, with the commands below
  MANIFEST.sha256     every other file's SHA-256
  workspace/workspace.json             the source workspace.json cut to the exported lines (its finetune recipe and
                                       pinned robust options, e.g. the ink-only GMM, kept)
  workspace/regions/<line>/region.json each line's definition: size, fragments (crop pixel <-> sheet-volume source
                                       pixel), the volume it reads
  workspace/labels/<line>_*            each line's annotator files: <line>_edits.jsonl (every ink / not ink / unsure
                                       stroke in order: the truth; the masks replay from it), the masks, the undo
                                       journals, the bad-pixel layer (<line>_bad_*), any <line>_edits_unsaved_*.jsonl
  workspace/finetune/<run>/            each exported fine-tune run whole: recipe.json, status.json, labels.json,
                                       labels_snapshot/ (the labels it trained on), the replayed label arrays, and
                                       <scroll>/fold_*/model.pth + receipt.json + train_log.jsonl
  workspace/regions/<line>/ft_maps/<line>_k+00_ftall-<run>_readerv2bq.tif (+ .evidence.json, .inputs.*.npz)
                                       each exported run's map of each exported line
 --lines   the lines (regions) to export: names or globs, comma separated, or 'all'. Default: every line with labels
           (a stroke log or a bad-pixel log).
 --runs    latest (default: the newest finished run with a model), all (every run with a model), none, or named runs
           (a run still making its maps is taken only by name).
 --full    the zip stands alone: also each line's pack (stack.npy, sheet_ct.tif, valid.png, base_prob.npy, maps/, its
           base map), the sheet-volume chunks it reads (those within PATCH px of its fragments, byte for byte, as
           scripts/toolchain/pack_workspace.py cuts them), and the base checkpoint(s) the runs started from. A line is
           3 to 5 GB; without --full a hand-off is the labels, the definitions and the runs (a few hundred MB).
 --maps-from SHA[,SHA]  (--full) carry only the catalog maps (maps/) made with these checkpoints (SHA-256 prefixes):
           catalog.json is rewritten to those rows, the published-map keys (published_model, publish_label,
           ink_outs, model_tag) leave region.json, and region.json's volume paths (zarr, ledger, layers_report) are
           written as the zip's own (volume/...), so no path of the source machine travels. 2026-10-16 (the user:
           nothing G12k in a hand-off): a line's catalog keeps every map ever published on it; the hand-off names
           the model(s) it stands on.
 --title TEXT  the hand-off workspace's title (workspace.json 'title'; the annotator shows it) instead of the source's.
 --no-volume  (--full) leave out every voxel volume: the sheet-volume chunks and the lines' stack.npy (the user,
           2026-10-16: "we don't ever distribute data that can be publically downloaded from the scroll prize repos
           themselves (so no vols.)" -- a layer volume is the public CT resampled along the surface). The packs keep
           their 2-D files (sheet_ct.tif, valid.png, base_prob.npy, maps), the strip ledger and layers report travel,
           and region.json still names the volume's place under the install (volume/<name>/0): the lines open in the
           annotator for 2-D work; depth views, cross-sections, retrains and maps wait for a volume rendered there
           from the lines' tifxyz and the public scan (HANDOFF.json volumes[].carried false, with its shape/chunks).
 --base CKPT[=LABEL]  the base the hand-off names (and --full carries) in place of the config's `model`; the
           per-scroll bases (model_by_scroll) are dropped, so every line of the hand-off reads with this one.
INSTALL checks every byte, then puts the hand-off at output/handoffs/<name>/ (or --dest), never over anything: a
workspace of its own (workspace/) and readerv2_annotate.handoff.json, a config that serves it. Your own workspace is
not touched. Then:
  - carry its labels into your workspace (same crop grid, lines you have not labelled):
        python scripts/ink/readerv2_annotate.py adopt-labels --from output/handoffs/<name>/workspace
  - map your own lines with one of its models:
        python scripts/ink/readerv2_annotate.py sharpmap --ckpt output/handoffs/<name>/workspace/finetune/<run>/<scroll>/fold_all/model.pth --scroll <scroll> --id <id>
  - a --full hand-off opens in the annotator and retrains as it is: RV2A_CONFIG=<dest>/readerv2_annotate.handoff.json
    (annotator.exe, readerv2_annotate.py run|maps; not build/workspace: its config lists no sheets).
Left out: close-up and exploration packs (a line carries its accepted close-ups spliced in), label history
(labels/cleared, migrated, closeups), other runs' maps and experiment maps (leave-one-out), superseded base maps.
Python like pack_workspace.py: it packs and installs; it makes no deliverable.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / 'scripts', ROOT / 'scripts' / 'ink', ROOT / 'scripts' / 'first_letters', ROOT / 'scripts' / 'toolchain'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import readerv2_annotate as R  # noqa: E402
import toolchain_env as TE  # noqa: E402
import pack_workspace as PW  # noqa: E402  -- chunk_plan and the config keys a served copy empties
import pipeline_progress as PP  # noqa: E402

SCHEMA = 'annotation-handoff-v1'
HANDOFFS = Path('output') / 'handoffs'   # the default home of zips and installs, under the repo root
ZIP_LEVEL = 1                   # deflate level: GBs of uint8 layers at --full; 1 is several times faster than 6
ZIP64_AT = 1 << 30              # members this large are written with zip64 headers from the start
MARGIN = R.PATCH                # --full: volume chunks within one patch of a fragment (pack_workspace.py's margin)
RUN_RE = re.compile(r'r\d+')
SKIP_PACK_DIRS = ('superseded_base',)
# --full: the volume's chunk files are read ahead on threads, written in order. A busy RAID serves small files several
# times faster in parallel (SPICYBOY D: 2026-10-16, 300 random 344 KB chunks: 8 files/s alone, 37 on 8 threads)
PREFETCH_THREADS = 16
PREFETCH_AHEAD = 256
VOLUME_PACK_FILES = ('stack.npy', 'stack.part.npy')      # --no-volume: a pack's voxel volume (the line's 21 layers)
PUBLISHED_KEYS = ('published_model', 'publish_label', 'ink_outs', 'model_tag')   # region.json: the published-map overlay


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def git_commit():
    r = subprocess.run(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], cwd=str(ROOT), capture_output=True,
                       text=True)
    return r.stdout.strip() or None


def rel_or_abs(p):
    """A path as configs and region.json write it: relative to the repo root when inside it, else absolute."""
    p = Path(os.path.abspath(p))
    try:
        return p.relative_to(Path(os.path.abspath(ROOT))).as_posix()
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------------- what goes in
def served(entry):
    """A workspace.json region the annotator serves as a line (ws_regions' rule: no preview, no draft)."""
    return not (entry.get('preview') or entry.get('pipeline_preview') or (entry.get('exploration') or {}).get('draft'))


def label_owner(fname, names):
    """The line a labels/ file belongs to: the LONGEST line name N with fname starting N + '_' (lines 'A' and 'A_rows'
    can both exist), or None (a workspace-level file: adopted_*.json and the like)."""
    best = None
    for n in names:
        if fname.startswith(n + '_') and (best is None or len(n) > len(best)):
            best = n
    return best


def label_files(ws, names, all_names):
    """{line: [its files in labels/]} for `names`; ownership decided among every line of the workspace."""
    out = {n: [] for n in names}
    lab = Path(ws) / 'labels'
    if not lab.is_dir():
        return out
    for p in sorted(lab.iterdir()):
        if not p.is_file() or '.part' in p.name or p.name.endswith('.tmp'):
            continue
        n = label_owner(p.name, all_names)
        if n in out:
            out[n].append(p)
    return out


def stroke_stats(name, files):
    """Counts from a line's stroke logs (no replay: a line is up to a few hundred million pixels)."""
    st = dict(strokes=0, ink=0, notink=0, unsure=0, letter=0, erase=0, bad_strokes=0, last_t=None, unsaved_logs=[])
    for p in files:
        if p.name == f'{name}_edits.jsonl':
            for s in p.read_text(encoding='utf-8').splitlines():
                if not s.strip():
                    continue
                try:
                    e = json.loads(s)
                except json.JSONDecodeError:
                    continue
                st['strokes'] += 1
                if e.get('erase'):
                    st['erase'] += 1
                elif e.get('cls') in ('ink', 'notink', 'unsure', 'letter'):
                    st[e['cls']] += 1
                st['last_t'] = e.get('t', st['last_t'])
        elif p.name == f'{name}_bad_edits.jsonl':
            st['bad_strokes'] = sum(1 for s in p.read_text(encoding='utf-8').splitlines() if s.strip())
        elif p.name.startswith(f'{name}_edits_unsaved_'):
            st['unsaved_logs'].append(p.name)          # strokes the annotator could not append to the log
    return st


def choose_lines(ws, spec, lines_arg, intermediates=False):
    """(the exported line names in workspace order, {name: label files})."""
    avail = [r['name'] for r in spec['regions'] if intermediates or served(r)]
    labs = label_files(ws, avail, [r['name'] for r in spec['regions']])
    if not lines_arg:
        chosen = [n for n in avail if any(p.name in (f'{n}_edits.jsonl', f'{n}_bad_edits.jsonl') for p in labs[n])]
    elif lines_arg == 'all':
        chosen = list(avail)
    else:
        pats = [s.strip() for s in lines_arg.split(',') if s.strip()]
        unknown = [q for q in pats if not any(fnmatch.fnmatchcase(n, q) for n in avail)]
        if unknown:
            raise SystemExit(f'--lines: no line of {ws} matches {unknown}')
        chosen = [n for n in avail if any(fnmatch.fnmatchcase(n, q) for q in pats)]
    if not chosen:
        raise SystemExit(f'no line of {ws} has labels: name the lines with --lines (or --lines all)')
    return chosen, {n: labs[n] for n in chosen}


def run_models(run_dir):
    return sorted(Path(run_dir).glob('*/fold_*/model.pth'))


def choose_runs(ws, runs_arg):
    """The run folders to export, oldest first (see --runs)."""
    if runs_arg == 'none':
        return []
    if runs_arg not in (None, '', 'latest', 'all'):
        # Exact selection must not traverse unrelated historical runs (some contain
        # remote or retired directory junctions). Result exports already know their runs.
        out = []
        for name in [s.strip() for s in runs_arg.split(',') if s.strip()]:
            p = Path(ws) / 'finetune' / name
            if not RUN_RE.fullmatch(name) or not p.is_dir():
                raise SystemExit(f'--runs: no run {name} in {Path(ws) / "finetune"}')
            if not run_models(p):
                raise SystemExit(f'--runs: run {name} has no model (status: {read_status(p).get("stage")})')
            out.append(p)
        return sorted(out, key=lambda p: int(p.name[1:]))
    have = sorted((p for p in (Path(ws) / 'finetune').glob('r*') if p.is_dir() and RUN_RE.fullmatch(p.name)),
                  key=lambda p: int(p.name[1:]))
    with_model = [p for p in have if run_models(p)]
    if runs_arg in (None, '', 'latest'):
        # a run still making its maps (status not done, e.g. 'maps (made elsewhere: --train-only)') is not the default:
        # its files may change while they are read; name it to take it
        finished = [p for p in with_model if read_status(p).get('done') and read_status(p).get('stage') == 'done']
        if with_model and finished and finished[-1] != with_model[-1]:
            log(f"runs: {with_model[-1].name} is newer but not finished ({read_status(with_model[-1]).get('stage')!r}); "
                f'taking {finished[-1].name} (name it with --runs to take the newer one)')
        return (finished or with_model)[-1:]
    return with_model


def read_status(run_dir):
    p = Path(run_dir) / 'status.json'
    return R.H.read(p) if p.exists() else {}


def run_files(run_dir, volume=True):
    """Walk a run without entering omitted worker snapshots or other voxel arrays."""
    root = Path(run_dir)
    def fail(error):
        raise error
    for directory, dirs, files in os.walk(root, onerror=fail):
        directory = Path(directory)
        kept = []
        for name in sorted(dirs):
            path = directory / name
            if not volume and (path.relative_to(root).as_posix() == 'offload/input/volumes'
                               or name.endswith('.zarr') or (path / '.zarray').is_file()):
                continue
            kept.append(name)
        dirs[:] = kept
        for name in sorted(files):
            if name.endswith('.tmp') or (not volume and name in VOLUME_PACK_FILES):
                continue
            yield directory / name


def keep_ft_map(fname, line, runs, base):
    """--full: a line's ft_maps file worth carrying -- its base map (base=True) or an exported run's map."""
    if base and fname.startswith(f'{line}_k') and '_base_' in fname:
        return True
    return any(fname.startswith(f'{line}_k') and f'_ftall-{r}_' in fname for r in runs)


def prefetch(paths, threads=PREFETCH_THREADS, ahead=PREFETCH_AHEAD):
    """(path, bytes, mtime) for each path IN ORDER, read up to `ahead` files ahead on `threads` threads; a missing file
    gives (path, None, None) (a sparse zarr's absent chunk)."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    def read(p):
        try:
            return p.read_bytes(), p.stat().st_mtime
        except FileNotFoundError:
            return None, None
    with ThreadPoolExecutor(max(1, threads)) as ex:
        q = deque()
        for p in paths:
            q.append((p, ex.submit(read, Path(p))))
            if len(q) >= ahead:
                pp, f = q.popleft()
                yield (pp, *f.result())
        while q:
            pp, f = q.popleft()
            yield (pp, *f.result())


def catalog_keep(d, maps_from):
    """--maps-from: (the rows of a line's maps/catalog.json made with one of the checkpoints, the file stems those
    rows name). A row without a checkpoint_sha256 (a published map) is never kept."""
    cat = Path(d) / 'maps' / 'catalog.json'
    rows = R.H.read(cat) if cat.exists() else []
    if not isinstance(rows, list):
        raise SystemExit(f'{cat}: expected a list of map rows')
    keep = [r for r in rows if any(str(r.get('checkpoint_sha256') or '').startswith(s) for s in maps_from)]
    return keep, {Path(r['file']).stem for r in keep if r.get('file')}


# ---------------------------------------------------------------------------------------------------- the zip
def file_chunks(path, size, chunk_size=8 << 20, workers=8):
    """Bounded read-ahead for large local files; yield the original bytes in order.

    Eight 8 MiB reads keep the busy RAID supplied without buffering a whole tifxyz.
    The writer still checks the source stamp and hashes every byte in order.
    """
    if size < chunk_size * workers:
        with open(path, 'rb') as source:
            yield from iter(lambda: source.read(chunk_size), b'')
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    def read(offset):
        want = min(chunk_size, size - offset)
        with open(path, 'rb', buffering=0) as source:
            source.seek(offset)
            data = source.read(want)
        if len(data) != want:
            raise RuntimeError(f'{path} changed while exporting: short read at {offset}')
        return data
    offsets = iter(range(0, size, chunk_size))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(read, offset) for offset in [next(offsets) for _ in range(workers)])
        while pending:
            data = pending.popleft().result()
            offset = next(offsets, None)
            if offset is not None:
                pending.append(pool.submit(read, offset))
            yield data


class Writer:
    """Members streamed into one zip under <top>/, each hashed as it is written (MANIFEST.sha256 last)."""

    def __init__(self, path, top):
        self.zf = zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=ZIP_LEVEL)
        self.top, self.sha, self.size = top, {}, {}

    def _info(self, arc, mtime=None):
        zi = zipfile.ZipInfo(f'{self.top}/{arc}', date_time=time.localtime(max(mtime or time.time(), 315532800))[:6])
        # ZipFile.open(ZipInfo, 'w') compresses with the ZipInfo's OWN type and level, not the archive's (2026-10-13:
        # a hand-off packer that relied on the archive's stored 90 GiB raw)
        zi.compress_type = zipfile.ZIP_DEFLATED
        setattr(zi, 'compress_level' if hasattr(zi, 'compress_level') else '_compresslevel', ZIP_LEVEL)
        zi.external_attr = 0o644 << 16
        return zi

    def add_file(self, src, arc):
        if arc in self.sha:
            return False
        src = Path(src)
        before = src.stat()
        size = before.st_size
        h = hashlib.sha256()
        with self.zf.open(self._info(arc, before.st_mtime), 'w', force_zip64=size >= ZIP64_AT) as out:
            for b in file_chunks(src, size):
                h.update(b)
                out.write(b)
        after = src.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'{src} changed while exporting; retry after saving')
        self.sha[arc], self.size[arc] = h.hexdigest(), size
        return True

    def add_bytes(self, arc, data, mtime=None):
        if arc in self.sha:            # a second member of one name: readers disagree on which one is "the" file
            raise SystemExit(f'{arc}: written twice')
        with self.zf.open(self._info(arc, mtime), 'w', force_zip64=len(data) >= ZIP64_AT) as out:
            out.write(data)
        self.sha[arc], self.size[arc] = hashlib.sha256(data).hexdigest(), len(data)

    def add_json(self, arc, obj):
        self.add_bytes(arc, (json.dumps(obj, indent=1, default=str) + '\n').encode('utf-8'))

    def close(self):
        man = ''.join(f'{h}  {a}\n' for a, h in sorted(self.sha.items()))
        with self.zf.open(self._info('MANIFEST.sha256'), 'w') as out:
            out.write(man.encode('utf-8'))
        self.zf.close()


def zip_layout(z):
    """The zip's one top folder, every member checked to stay inside it (no absolute, drive, backslash or '..'
    names: a hand-off comes from another machine)."""
    names = z.namelist()
    tops = {n.split('/', 1)[0] for n in names if n.strip('/')}
    if len(tops) != 1:
        raise SystemExit(f'expected one top folder in the zip, found {sorted(tops)[:5]}')
    top = tops.pop()
    seen = set()
    for n in names:
        q = PurePosixPath(n)
        if not q.parts or '\\' in n or ':' in n or q.is_absolute() or '..' in q.parts or q.parts[0] != top:
            raise SystemExit(f'unsafe member name in the zip: {n!r}')
        key = str(q).casefold()
        if key in seen or any(p.endswith((' ', '.')) or p.split('.')[0].upper() in
                             ('CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                              *(f'LPT{i}' for i in range(1, 10))) for p in q.parts):
            raise SystemExit(f'duplicate or unsafe Windows member name: {n!r}')
        seen.add(key)
    return top


def read_manifest(z, top):
    out = {}
    for line in z.read(f'{top}/MANIFEST.sha256').decode('utf-8').splitlines():
        if line.strip():
            h, arc = line.split('  ', 1)
            out[arc] = h
    return out


# ------------------------------------------------------------------------------------------------------- export
def default_name():
    host = re.sub(r'[^A-Za-z0-9-]+', '-', platform.node() or 'machine').strip('-') or 'machine'
    return f"ANNOTATIONS_{host}_{time.strftime('%Y%m%dT%H%MZ', time.gmtime())}"


def out_path(out):
    """(the zip path, the hand-off name) of --out: a .zip path, a folder for the default name, or nothing."""
    if out and str(out).lower().endswith('.zip'):
        p = Path(out)
        return (p if p.is_absolute() else Path.cwd() / p), p.stem
    d = Path(out) if out else ROOT / HANDOFFS
    name = default_name()
    return (d if d.is_absolute() else Path.cwd() / d) / f'{name}.zip', name


def base_files(cfg, scrolls, run_dirs):
    """The base checkpoints a hand-off's lines and runs stand on, by SHA-256: {sha: dict(path, label, default, scrolls,
    named)} -- the config's default base, an exported scroll's own base (model_by_scroll), and the bases the exported
    runs' receipts name. A sha whose file is not here comes back with path None."""
    want = {}

    def entry(sha, label=None):
        return want.setdefault(sha, dict(path=None, label=label, default=False, scrolls=set(), named=[]))
    d = R.base_spec(None, cfg)
    e = entry(d['sha256'], d.get('label'))
    e['default'] = True
    e['named'].append(d['checkpoint'])
    for s in sorted(scrolls):
        if (cfg.get('model_by_scroll') or {}).get(s):
            spec = R.base_spec(s, cfg)
            e = entry(spec['sha256'], spec.get('label'))
            e['scrolls'].add(s)
            e['named'].append(spec['checkpoint'])
    for rd in run_dirs:
        for rp in sorted(rd.glob('*/fold_*/receipt.json')):
            rec = R.H.read(rp)
            if rec.get('base_sha256'):
                entry(rec['base_sha256'])['named'].append(rec.get('base_checkpoint'))
    for sha, e in want.items():
        for cand in e['named']:
            p = TE.local_path(cand) if cand else None
            if p is not None and p.is_file() and R.H.sha256(p) == sha:
                e['path'] = p
                break
    return want


def export(ws=None, out=None, lines=None, runs='latest', full=False, cfg=None, maps_from=None, ws_text=None,
           volume=True, intermediates=False, source_config=None, surfaces=False):
    """Write the hand-off zip (see the module doc); returns its path. Reads the workspace only. maps_from: --full
    carries only the catalog maps made with these checkpoints (SHA-256 prefixes), see the module doc. ws_text:
    workspace.json top-level keys to set in the hand-off's copy (title, hint, ...; None drops the key). volume=False
    (--no-volume): no voxel volume travels, see the module doc."""
    if maps_from is not None and not full:
        raise SystemExit('--maps-from filters the --full packs: give --full too')
    if not volume and not full:
        raise SystemExit('--no-volume trims the --full packs: give --full too')
    if surfaces and not full:
        raise SystemExit('--surfaces requires --full')
    import annotation_surfaces as AS
    surface_bundle = AS.Bundle(sys.modules[__name__]) if surfaces else None
    t0 = time.time()
    cfg = cfg if cfg is not None else R.config()
    ws = Path(ws) if ws else R.ws_dir()
    spec = R.H.read(ws / 'workspace.json')
    chosen, labs = choose_lines(ws, spec, lines, intermediates=intermediates)
    stable_paths = [ws / 'workspace.json'] + [p for files in labs.values() for p in files]
    stable = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in stable_paths}
    run_dirs = choose_runs(ws, runs)
    run_names = [p.name for p in run_dirs]
    zpath, name = out_path(out)
    if zpath.exists():
        raise SystemExit(f'{zpath} exists: nothing is written')
    zpath.parent.mkdir(parents=True, exist_ok=True)
    partial = zpath.with_name(zpath.name + '.partial')
    PP.report('select', f'{len(chosen)} lines, runs {run_names or "none"}, {"full" if full else "definitions"}')
    log(f'{name}: {len(chosen)} lines from {ws}; runs {run_names or "none"}; '
        f'{"--full: line packs, volume chunks and base" if full else "line definitions only"}')
    entries = {r['name']: r for r in spec['regions']}
    view_stamps = {}
    if surfaces:
        for n in chosen:
            directory = TE.local_path(entries[n]['dir'], base=ws)
            for rel in ('region.json', 'maps/catalog.json'):
                path = directory / rel
                if path.is_file():
                    st = path.stat()
                    view_stamps[path] = (st.st_size, st.st_mtime_ns)
    w = Writer(partial, name)
    rec_lines, volumes, scrolls, pending = [], {}, set(), {}
    try:
        # Capture annotations before streaming the large immutable CT arrays. A
        # user can keep painting once this short snapshot phase has finished.
        label_stats = {}
        for n in chosen:
            for p in labs[n]:
                w.add_file(p, f'workspace/labels/{p.name}')
            label_stats[n] = stroke_stats(n, labs[n])
        for path, stamp in stable.items():
            stat = Path(path).stat()
            if (stat.st_size, stat.st_mtime_ns) != stamp:
                raise RuntimeError(f'{path} changed while taking the annotation snapshot; retry')
        for i, n in enumerate(chosen):
            d = TE.local_path(entries[n]['dir'], base=ws)
            info = R.H.read(d / 'region.json')
            scroll = R.scroll_of(dict(entries[n], **info)) if (info.get('scroll') or info.get('box')
                                                                 or entries[n].get('scroll')) else None
            if scroll:
                scrolls.add(scroll)
            base_arc = f'workspace/regions/{n}'
            if maps_from is not None:      # the published-map keys leave; written after the volume pass, with its paths
                pending[n] = {k: v for k, v in info.items() if k not in PUBLISHED_KEYS}
            else:
                w.add_file(d / 'region.json', f'{base_arc}/region.json')
            maps = []
            ft = d / 'ft_maps'
            if ft.is_dir():
                for p in sorted(ft.iterdir()):
                    if p.is_file() and keep_ft_map(p.name, n, run_names, base=False):
                        w.add_file(p, f'{base_arc}/ft_maps/{p.name}')
                        maps.append(p.name)
            rec = dict(name=n, scroll=scroll, sheet=info.get('sheet') or entries[n].get('sheet'), width=info.get('width'),
                       height=info.get('height'), depth=info.get('depth'), fragments=len(info.get('fragments', [])),
                       closeups=info.get('closeups', []), labels=label_stats[n],
                       label_files=[p.name for p in labs[n]], run_maps=maps, data=bool(full))
            if full:
                kept_rows, stems = catalog_keep(d, maps_from) if maps_from is not None else (None, None)
                for p in sorted(d.rglob('*')):
                    rel = p.relative_to(d)
                    if rel.parts[0] in SKIP_PACK_DIRS or p.name.endswith(('.tmp', '.part.npy')):
                        continue
                    if rel.as_posix() == 'region.json':        # written above (or after the volume pass: --maps-from)
                        continue
                    if not volume and rel.as_posix() in VOLUME_PACK_FILES:
                        continue                               # --no-volume: the line's 21 layers stay behind
                    if not p.is_file():
                        continue
                    if rel.parts[0] == 'ft_maps' and not keep_ft_map(p.name, n, run_names, base=True):
                        continue
                    if stems is not None and rel.parts[0] == 'maps' and (
                            p.name == 'catalog.json' or not any(p.name.startswith(s + '.') for s in stems)):
                        continue                               # --maps-from: another checkpoint's map, or the catalog
                    w.add_file(p, f'{base_arc}/{rel.as_posix()}')
                if kept_rows is not None:
                    w.add_json(f'{base_arc}/maps/catalog.json', kept_rows)
                    rec['catalog'] = [r.get('id') for r in kept_rows]
                zp = TE.local_path(info['zarr'])
                if not (zp / '.zarray').is_file():
                    raise SystemExit(f"{n}: its sheet volume {info['zarr']} is not on this machine: --full cannot "
                                     'carry it (export without --full, or from the machine that has it)')
                v = volumes.setdefault(str(zp), dict(path=zp, rects=[], lines=[], aux={}, boxes=set(), scrolls=set()))
                v['rects'] += [f['source'] for f in info.get('fragments', [])]
                v['lines'].append(n)
                if info.get('box'):
                    v['boxes'].add(info['box'])
                if scroll:
                    v['scrolls'].add(scroll)
                rec['paths'] = {}
                for key in ('ledger', 'layers_report'):
                    if info.get(key) and TE.local_path(info[key]).is_file():
                        v['aux'][key] = TE.local_path(info[key])
            rec_lines.append(rec)
            PP.report(None, f'line {n}', completed=i + 1, total=len(chosen))
            log(f"line {n}: {rec['labels']['strokes']} strokes ({rec['labels']['ink']} ink, {rec['labels']['notink']} "
                f"not ink, {rec['labels']['unsure']} unsure, {rec['labels']['erase']} erases), "
                f"{rec['labels']['bad_strokes']} bad-pixel strokes, {len(labs[n])} label files, {len(maps)} run maps")

        for path, stamp in view_stamps.items():
            st = path.stat()
            if stamp != (st.st_size, st.st_mtime_ns):
                raise RuntimeError(f'{path} changed while taking the view snapshot; retry after the close-up finishes')

        # the sheet volumes (--full): the chunks every exported line reads, once per volume
        rec_volumes, arcs = [], set()
        for k, (key, v) in enumerate(sorted(volumes.items())):
            zp = v['path']
            meta = json.loads((zp / '.zarray').read_text(encoding='utf-8'))
            if meta.get('zarr_format') != 2 or len(meta['shape']) != 3:
                raise SystemExit(f'{zp}: expected a zarr v2 [depth, H, W] array (the layer volume of {v["lines"]})')
            arc = f'volume/{zp.parent.name}/{zp.name}'
            if arc in arcs:
                arc = f'volume/{k}_{zp.parent.name}/{zp.name}'
            arcs.add(arc)
            sep = meta.get('dimension_separator') or '.'
            need = PW.chunk_plan(meta['shape'], meta['chunks'], v['rects'], MARGIN)
            # --no-volume: not even the array metadata (a .zarray without chunks would read as an all-zero volume:
            # a retrain on it would train on nothing without a word); the missing array fails loudly instead
            for f in (('.zarray', '.zattrs') if volume else ()):
                if (zp / f).exists():
                    w.add_file(zp / f, f'{arc}/{f}')
            for f in (('.zgroup', '.zattrs') if volume else ()):
                if (zp.parent / f).exists():
                    w.add_file(zp.parent / f, f'{PurePosixPath(arc).parent.as_posix()}/{f}')
            n_copied, nbytes, tv = 0, 0, time.time()
            cpaths = [zp / sep.join(str(c) for c in ck) for ck in sorted(need)] if volume else []
            for j, (cp, data, mt) in enumerate(prefetch(cpaths)):
                if data is not None:                       # an absent chunk of a sparse volume stays absent
                    w.add_bytes(f'{arc}/{cp.relative_to(zp).as_posix()}', data, mt)
                    n_copied += 1
                    nbytes += len(data)
                if j % 500 == 0:
                    PP.report(None, f'volume {zp.parent.name}', completed=j + 1, total=len(need))
                if j and j % 5000 == 0:
                    el = time.time() - tv
                    log(f'volume {zp.parent.name}: {j} of {len(need)} chunks read, {n_copied} copied '
                        f'({nbytes / 2**30:.2f} GiB) in {el / 60:.1f} min ({j / max(el, 1e-3):.0f} chunks/s)')
            aux = {}
            for akey, ap in v['aux'].items():
                # named for what it is (ledger.json, layers_report.json), not after the file on the source machine:
                # install reads the name from HANDOFF.json's paths, and a source name can carry a superseded model's
                a_arc = f'{PurePosixPath(arc).parent.as_posix()}/{akey}{ap.suffix}'
                if surface_bundle is not None and akey == 'layers_report':
                    surface_bundle.report(ap, a_arc, arc, v['lines'], v['boxes'], v['scrolls'])
                else:
                    w.add_file(ap, a_arc)
                aux[akey] = a_arc
            if surface_bundle is not None and 'layers_report' not in aux:
                raise ValueError(f'{v["lines"]}: no layers report; cannot pack reconstructable surfaces')
            for rec in rec_lines:
                if rec['name'] in v['lines']:
                    rec['paths'] = dict(zarr=arc, **aux)
            rec_volumes.append(dict(original=key, arc=arc, lines=v['lines'], shape=meta['shape'], chunks=meta['chunks'],
                                    dtype=meta.get('dtype'), compressor=meta.get('compressor'),
                                    fill_value=meta.get('fill_value'), dimension_separator=sep,
                                    chunks_meeting=len(need), chunks_copied=n_copied, chunk_bytes=nbytes,
                                    margin_px=MARGIN, carried=bool(volume)))
            log(f'volume {zp}: {n_copied} of {len(need)} chunks ({nbytes / 2**20:.0f} MiB) for {v["lines"]}'
                + ('' if volume else ' -- --no-volume: not carried; region.json names its place under the install'))

        # --maps-from: region.json with the zip's own volume paths (install rewrites them to where it puts them)
        for n, info_s in pending.items():
            rec = next(r for r in rec_lines if r['name'] == n)
            w.add_json(f'workspace/regions/{n}/region.json', dict(info_s, **(rec.get('paths') or {})))

        surface_info = surface_bundle.write(w) if surface_bundle is not None else None
        fiber_info = None
        if full:
            import annotation_fibers as AF
            fiber_info = AF.Bundle(sys.modules[__name__], cfg).write(w, rec_lines)

        # Run provenance and checkpoints, respecting --no-volume for worker input snapshots too.
        rec_runs = []
        for rd in run_dirs:
            for p in run_files(rd, volume=volume):
                w.add_file(p, f'workspace/finetune/{rd.name}/{p.relative_to(rd).as_posix()}')
            models = []
            for m in run_models(rd):
                arc = f'workspace/finetune/{rd.name}/{m.relative_to(rd).as_posix()}'
                rp = m.parent / 'receipt.json'
                rc = R.H.read(rp) if rp.exists() else {}
                models.append(dict(scroll=m.parent.parent.name, fold=m.parent.name, arc=arc, sha256=w.sha[arc],
                                   bytes=w.size[arc], base_sha256=rc.get('base_sha256'), optimizer=rc.get('optimizer'),
                                   robust=rc.get('robust'), steps=rc.get('steps')))
            st = read_status(rd)
            rec_runs.append(dict(run=rd.name, status=dict(stage=st.get('stage'), done=st.get('done'),
                                                          finished_utc=st.get('finished_utc')),
                                 recipe=R.H.read(rd / 'recipe.json') if (rd / 'recipe.json').exists() else None,
                                 models=models))
            log(f"run {rd.name}: {len(models)} model(s), status {st.get('stage')!r}")

        # the base checkpoint(s): named always, carried with --full
        rec_bases = []
        for sha, e in base_files(cfg, scrolls, run_dirs).items():
            b = dict(sha256=sha, label=e['label'], default=e['default'], scrolls=sorted(e['scrolls']),
                     named=e['named'], arc=None)
            if full and e['path'] is not None:
                b['arc'] = f'base/{sha[:12]}_{e["path"].name}'
                w.add_file(e['path'], b['arc'])
            elif full:
                b['missing'] = 'no file with this SHA-256 here: not carried'
            rec_bases.append(b)

        out_spec = {k: v for k, v in spec.items() if k not in ('regions', 'exploration_publications')}
        for k, v in (ws_text or {}).items():            # the receiver's texts (the title the annotator shows, ...)
            if v is None:
                out_spec.pop(k, None)
            else:
                out_spec[k] = v
        out_spec.update(regions=[dict(entries[n], dir=f'regions/{n}') for n in chosen], exploration_publications=[],
                        handoff=name)
        if intermediates:
            for family in ('closeups', 'explorations'):
                directory = ws / family
                for p in sorted(directory.rglob('*.json')) if directory.is_dir() else []:
                    if p.is_file() and not p.is_symlink():
                        w.add_file(p, 'provenance/' + p.relative_to(ws).as_posix())
            out_spec['handoff_intermediates'] = True
        w.add_json('workspace/workspace.json', out_spec)
        left_out = ['close-up and exploration packs (closeups/, explorations/): a line carries its accepted close-ups '
                    'spliced in', 'label history: labels/cleared, labels/migrated, labels/closeups, adopted_*.json',
                    "other runs' maps and experiment maps (leave-one-out ftloo-*)", 'superseded base maps']
        if intermediates:
            left_out[0] = 'unfinished computations not yet listed as workspace views; saved intermediate views and their provenance are included'
        if not full:
            left_out.insert(0, "the lines' data (stack.npy, sheet_ct.tif, valid.png, maps, the sheet volumes) and the "
                               'base checkpoint: export with --full to carry them')
        elif not volume:
            left_out.insert(0, "every voxel volume (--no-volume): the sheet-volume chunks, lines' stack.npy and "
                               'worker training volume snapshots -- '
                               'the public CT resampled along the surface; render it from the tifxyz and the public scan '
                               'into the place region.json names (volumes[] has its shape and chunks)')
        handoff = dict(schema=SCHEMA, name=name, made_utc=R.H.now(), seconds=None,
                       made_by=dict(machine=platform.node(), tool='scripts/ink/annotation_zip.py export',
                                    commit=git_commit(), python=platform.python_version()),
                       source=dict(workspace=str(ws), config=str(source_config or spec.get('config') or R.CONFIG)),
                       region_data='full' if full else 'definitions', volume_carried=bool(full and volume),
                       maps_from=list(maps_from) if maps_from is not None else None,
                       finetune=spec.get('finetune'), base_models=rec_bases,
                       lines=rec_lines, runs=rec_runs, volumes=rec_volumes, left_out=left_out,
                       surfaces=surface_info, fibers=fiber_info,
                       counts=dict(files=len(w.sha) + 3, bytes=sum(w.size.values())))
        handoff['seconds'] = round(time.time() - t0, 1)
        w.add_json('HANDOFF.json', handoff)
        w.add_bytes('README.md', readme(handoff).encode('utf-8'))
        PP.report('manifest', f'{len(w.sha)} files')
        w.close()
    except BaseException:
        w.zf.close()
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, zpath)
    log(f'{zpath}: {len(chosen)} lines, {sum(len(v) for v in labs.values())} label files, {len(run_dirs)} run(s), '
        f'{len(w.sha)} files, {sum(w.size.values()) / 2**20:.0f} MiB in, zip {zpath.stat().st_size / 2**20:.0f} MiB, '
        f'{time.time() - t0:.0f} s')
    return zpath


def readme(h):
    n = h['name']
    surfaces = ('This hand-off includes all original and close-up tifxyz coordinates, masks and ledgers. '
                'See `SURFACES.json` and `DEPTH_REBUILD.md`. For a plain unzip or an older importer, run '
                '`python restore_surface_paths.py /path/to/unpacked/folder` to repair geometry paths.\n\n'
                if h.get('surfaces') else '')
    if (h.get('fibers') or {}).get('entries'):
        surfaces += ('The sheet fiber fields and their original inference evidence are in `FIBERS.json` and '
                     '`fibers/`, including when public CT volumes are omitted. The installer binds these files '
                     'to their receiving location. New close-ups still require matching local RAW and exact '
                     'coverage verification.\n\n')
    lines = '\n'.join(f"- `{r['name']}` ({r['scroll']}, {r['width']} x {r['height']} px): {r['labels']['strokes']} strokes "
                      f"({r['labels']['ink']} ink, {r['labels']['notink']} not ink, {r['labels']['unsure']} unsure, "
                      f"{r['labels']['erase']} erases), {r['labels']['bad_strokes']} bad-pixel strokes"
                      + (f"; UNSAVED stroke logs: {', '.join(r['labels']['unsaved_logs'])}" if r['labels']['unsaved_logs']
                         else '') for r in h['lines'])
    runs = '\n'.join(f"- `{r['run']}` ({r['status']['stage']}): " + ', '.join(
        f"{m['scroll']}/{m['fold']}/model.pth sha256 {m['sha256'][:12]}" for m in r['models'])
        + (f"; recipe {r['recipe'].get('recipe')}, robust {json.dumps(r['recipe'].get('robust'))}" if r.get('recipe') else '')
        for r in h['runs']) or '- none'
    first = h['runs'][-1]['models'][0] if h['runs'] and h['runs'][-1]['models'] else None
    ckpt = (f"output/handoffs/{n}/{first['arc']}" if first else
            f'output/handoffs/{n}/workspace/finetune/<run>/<scroll>/fold_all/model.pth')
    scroll = first['scroll'] if first else '<scroll>'
    mid = f"{map_id_stem(h)}_{h['runs'][-1]['run']}" if h['runs'] else '<id>'
    return f"""# {n}: an ink annotation hand-off

Made {h['made_utc']} on {h['made_by']['machine']} by `scripts/ink/annotation_zip.py export` (repo commit
{h['made_by']['commit']}), from the workspace `{h['source']['workspace']}`. Region data: **{h['region_data']}**.

{surfaces}\
## Lines and their labels

{lines}

## Fine-tune runs (the trained models)

{runs}

## What is where

- `HANDOFF.json`: everything below, with SHA-256s and where it came from. Read it first.
- `workspace/labels/`: the annotator's files per line. `<line>_edits.jsonl` is the truth (every stroke in order); the
  masks replay from it; `<line>_bad_*` is the bad-pixel layer (geometry too distorted to read).
- `workspace/regions/<line>/region.json`: each line's definition (size; fragments map crop pixels to sheet-volume
  source pixels).
- `workspace/finetune/<run>/`: each run whole; the models are `<scroll>/fold_all/model.pth`, its recipe (and pinned
  robust options, such as the ink-only GMM) in `recipe.json`, the labels it trained on in `labels_snapshot/`.
- `workspace/regions/<line>/ft_maps/`: each run's ink map of each line.
- `MANIFEST.sha256`: every file's SHA-256.

## Install, from a clone of the repo (the `gmm` branch or later)

    python scripts/ink/annotation_zip.py install {n}.zip

It checks every byte and puts the hand-off at `output/handoffs/{n}/`, never over anything. Then:

- carry the labels into your own workspace (lines with the same crop grid that you have not labelled):

      python scripts/ink/readerv2_annotate.py adopt-labels --from output/handoffs/{n}/workspace

- map your own lines with a received model:

      python scripts/ink/readerv2_annotate.py sharpmap --ckpt {ckpt} --scroll {scroll} --id {mid}

- a `--full` hand-off opens in the annotator as it is: set `RV2A_CONFIG` to
  `output/handoffs/{n}/readerv2_annotate.handoff.json` (absolute path) and start `annotator.exe`.

Left out: {'; '.join(h['left_out'])}.
"""


def map_id_stem(h):
    """A short catalogue id stem for maps made with a hand-off's models: the machine it came from."""
    return re.sub(r'[^a-z0-9]+', '', str(h['made_by'].get('machine') or 'handoff').lower())[:16] or 'handoff'


# --------------------------------------------------------------------------------------------- show / verify
def show(zpath):
    with zipfile.ZipFile(zpath) as z:
        top = zip_layout(z)
        h = json.loads(z.read(f'{top}/HANDOFF.json'))
    print(f"{h['name']} ({h['schema']}): made {h['made_utc']} on {h['made_by']['machine']}, commit "
          f"{h['made_by']['commit']}; region data {h['region_data']}; {h['counts']['files']} files, "
          f"{h['counts']['bytes'] / 2**20:.0f} MiB")
    for r in h['lines']:
        lb = r['labels']
        print(f"  line {r['name']} ({r['scroll']}, {r['width']}x{r['height']}): {lb['strokes']} strokes "
              f"(ink {lb['ink']}, not ink {lb['notink']}, unsure {lb['unsure']}, erase {lb['erase']}), "
              f"bad {lb['bad_strokes']}" + (f", UNSAVED {lb['unsaved_logs']}" if lb['unsaved_logs'] else ''))
    for r in h['runs']:
        print(f"  run {r['run']} ({r['status']['stage']}): "
              + ', '.join(f"{m['scroll']}/{m['fold']} {m['sha256'][:12]} {m['bytes'] / 2**20:.0f} MiB" for m in r['models'])
              + (f"; recipe {r['recipe'].get('recipe')} robust {r['recipe'].get('robust')}" if r.get('recipe') else ''))
    for b in h['base_models']:
        print(f"  base {b['sha256'][:12]} ({b['label']}): " + (f"in the zip ({b['arc']})" if b.get('arc') else 'not in the zip'))
    return h


def verify(zpath):
    """Every member against MANIFEST.sha256: returns dict(files, bad, missing, extra); ok when all three are empty."""
    with zipfile.ZipFile(zpath) as z:
        top = zip_layout(z)
        man = read_manifest(z, top)
        have = {n[len(top) + 1:] for n in z.namelist() if not n.endswith('/')} - {'MANIFEST.sha256'}
        bad = []
        for arc in sorted(set(man) & have):
            h = hashlib.sha256()
            with z.open(f'{top}/{arc}') as f:
                for b in iter(lambda: f.read(1 << 22), b''):
                    h.update(b)
            if h.hexdigest() != man[arc]:
                bad.append(arc)
    return dict(top=top, files=len(man), bad=bad, missing=sorted(set(man) - have), extra=sorted(have - set(man)))


# ------------------------------------------------------------------------------------------------------ install
def install(zpath, dest=None, cfg=None):
    """Check every byte, then put the hand-off at dest (default output/handoffs/<name>) as a workspace of its own with
    readerv2_annotate.handoff.json beside it; never over anything. Returns dest."""
    zpath = Path(zpath)
    with zipfile.ZipFile(zpath) as z:
        top = zip_layout(z)
        man = read_manifest(z, top)
        h = json.loads(z.read(f'{top}/HANDOFF.json'))
        if h.get('schema') != SCHEMA:
            raise SystemExit(f"{zpath}: schema {h.get('schema')!r}, this tool reads {SCHEMA}")
        names = set()
        for entry in h.get('lines', []):
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', entry.get('name', '')):
                raise SystemExit('unsafe region name in HANDOFF.json')
            name = entry['name'].casefold()
            if name in names:
                raise SystemExit('duplicate region name in HANDOFF.json')
            names.add(name)
        arcs = [arc for entry in h.get('lines', []) for arc in (entry.get('paths') or {}).values()]
        arcs += [b['arc'] for b in h.get('base_models', []) if b.get('arc')]
        for arc in arcs:
            q = PurePosixPath(arc)
            if not q.parts or q.is_absolute() or '..' in q.parts or '\\' in arc or ':' in arc:
                raise SystemExit('unsafe artifact path in HANDOFF.json')
        dest = Path(dest) if dest else ROOT / HANDOFFS / top
        dest = dest if dest.is_absolute() else Path.cwd() / dest
        if dest.exists():
            raise SystemExit(f'{dest} exists: nothing is written')
        stage = dest.with_name(f'.{dest.name}.installing')
        if stage.exists():
            raise SystemExit(f'{stage} exists (an install that stopped): remove it first')
        stage.mkdir(parents=True)
        bad, seen = [], set()
        try:
            for n in z.namelist():
                if n.endswith('/'):
                    continue
                arc = n[len(top) + 1:]
                if arc != 'MANIFEST.sha256' and arc not in man:
                    raise SystemExit(f'{arc}: in the zip but not in its MANIFEST.sha256')
                tgt = stage / arc
                tgt.parent.mkdir(parents=True, exist_ok=True)
                hsh = hashlib.sha256()
                with z.open(n) as f, open(tgt, 'wb') as o:
                    for b in iter(lambda: f.read(1 << 22), b''):
                        hsh.update(b)
                        o.write(b)
                if arc != 'MANIFEST.sha256':
                    seen.add(arc)
                    if hsh.hexdigest() != man[arc]:
                        bad.append(arc)
            missing = sorted(set(man) - seen)
            if bad or missing:
                raise SystemExit(f'{zpath}: {len(bad)} file(s) differ from MANIFEST.sha256 {bad[:5]}, {len(missing)} '
                                 f'missing {missing[:5]}: nothing is installed')
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)       # only the folder this install made
            raise
    rewritten = []
    if h.get('surfaces'):
        if h['surfaces'].get('manifest') != 'SURFACES.json':
            raise SystemExit('Unsupported surface manifest path')
        import annotation_surfaces as AS
        rewritten.extend(AS.relocate(stage, dest))
    if h['region_data'] == 'full':                         # the lines read the volume that came with them
        for r in h['lines']:
            p = stage / 'workspace' / 'regions' / r['name'] / 'region.json'
            info = R.H.read(p)
            if info.get('preview') or info.get('pipeline_preview') or info.get('exploration'):
                info['handoff_source_view'] = {k: info.pop(k) for k in
                    ('preview', 'pipeline_preview', 'exploration') if k in info}
            info['handoff_original'] = {k: info.get(k) for k in r.get('paths', {})}
            for k, arc in r.get('paths', {}).items():
                info[k] = rel_or_abs(dest / arc)
            R.H.write(p, info)
            rewritten.append(p.relative_to(stage).as_posix())
    spec_path = stage / 'workspace/workspace.json'
    imported_spec = R.H.read(spec_path)
    imported_spec['config'] = str(dest / 'readerv2_annotate.handoff.json')
    for entry in imported_spec.get('regions', []):
        if entry.get('name', '').casefold() not in names:
            raise SystemExit('workspace lists a region absent from HANDOFF.json')
        entry['dir'] = 'regions/' + entry['name']
        for key in ('preview', 'pipeline_preview', 'exploration'):
            if key in entry:
                entry.setdefault('handoff_source_view', {})[key] = entry.pop(key)
    R.H.write(spec_path, imported_spec)
    mine = cfg if cfg is not None else R.config()
    hc = dict(mine)
    # A bundle may not inherit this machine's unrelated sheet field pointers.
    hc.pop('sheet_fiber_archives', None)
    hc.pop('sheet_fiber_fields', None)
    hc.pop('sheet_fiber_bundles', None)
    if h.get('fibers'):
        import annotation_fibers as AF
        if h['fibers'].get('manifest') != AF.MANIFEST:
            raise SystemExit('Unsupported fiber manifest path')
        hc[AF.CONFIG_KEY] = AF.bindings(stage, dest)
    for k in PW.CONFIG_EMPTIED:
        if k in hc:
            hc[k] = []
    fin = h.get('finetune') or {}
    hc.update(workspace=rel_or_abs(dest / 'workspace'), title=f'Hand-off: {top}', model_by_scroll={},
              finetune_recipe=fin.get('recipe', hc.get('finetune_recipe', 'anchored')))
    if fin.get('robust'):
        hc['finetune_robust'] = fin['robust']
    else:
        hc.pop('finetune_robust', None)
    notes = []
    carried = [b for b in h['base_models'] if b.get('arc')]
    my_sha = (mine.get('model') or {}).get('sha256')
    default = next((b for b in h['base_models'] if b.get('default')), None)
    if default and default.get('arc'):
        hc['model'] = dict(mine.get('model') or {}, checkpoint=rel_or_abs(dest / default['arc']),
                           sha256=default['sha256'], label=default.get('label') or (mine.get('model') or {}).get('label'))
    elif default and default['sha256'] != my_sha:
        notes.append(f"the hand-off's base model is {default['sha256'][:12]} ({default.get('label')}), yours is "
                     f"{str(my_sha)[:12]}: its runs started from another base; fetch that base before retraining it")
    for b in h['base_models']:
        if b['scrolls'] and b.get('arc'):
            for s in b['scrolls']:
                hc['model_by_scroll'][s] = dict(checkpoint=rel_or_abs(dest / b['arc']), sha256=b['sha256'],
                                                label=b.get('label'))
    hc['_doc'] = (f'The config that serves the hand-off {top} (scripts/ink/annotation_zip.py install): its own '
                  f'workspace, {len(h["lines"])} lines, region data {h["region_data"]}. Use it with '
                  'RV2A_CONFIG=<this file> for annotator.exe and readerv2_annotate.py run|maps|adopt-labels; NOT for '
                  'build or workspace (its sheets are empty, so `workspace` would list no lines).')
    R.H.write(stage / 'readerv2_annotate.handoff.json', hc)
    R.H.write(stage / 'INSTALLED.json', dict(schema='annotation-handoff-install-v1', installed_utc=R.H.now(),
                                             zip=str(zpath), files_checked=len(man), rewritten=rewritten,
                                             config='readerv2_annotate.handoff.json', carried_bases=len(carried),
                                             notes=notes))
    os.replace(stage, dest)
    log(f'installed {top} at {dest}: {len(man)} files checked against MANIFEST.sha256'
        + (f'; {len(rewritten)} region.json now read the volume that came with them' if rewritten else ''))
    for s in notes:
        log(f'NOTE: {s}')
    rel_ws = rel_or_abs(dest / 'workspace')
    print(f'\nnext:\n  carry the labels into your workspace:   python scripts/ink/readerv2_annotate.py adopt-labels '
          f'--from {rel_ws}')
    for r in h['runs']:
        for m in r['models']:
            print(f"  map your lines with {r['run']} {m['scroll']}: python scripts/ink/readerv2_annotate.py sharpmap "
                  f"--ckpt {rel_or_abs(dest / m['arc'])} --scroll {m['scroll']} --id {map_id_stem(h)}_{r['run']}")
    if h['region_data'] == 'full':
        print(f'  open it in the annotator:  RV2A_CONFIG={dest / "readerv2_annotate.handoff.json"}')
        for v in h.get('volumes', []):
            if v.get('carried') is False:
                print(f"  NOTE: the lines' volume was not carried: render it into {dest / v['arc']} (zarr v2 "
                      f"{v.get('dtype')} {v['shape']}, chunks {v['chunks']}) and rebuild each line's stack.npy before "
                      'depth views, cross-sections, retrains or maps; 2-D annotation works without it')
    else:
        print('  (line definitions only: it does not open in the annotator; export with --full for that)')
    return dest


# ----------------------------------------------------------------------------------------------------- selftest
def _fixture(root, rng):
    """A workspace like a real one: lines A, A_rows (a name A is a prefix of) and B, a 2-chunk-wide zarr v2 sheet volume,
    labels on A and A_rows (none on B), runs r01 and r02 (finished), r03 (failed, no model) and r04 (a model, its maps
    still being made), a base checkpoint, and the files an export must leave out."""
    import numpy as np
    import zarr
    from PIL import Image
    ws = root / 'ws'
    vol_p = root / 'vols' / 'S1_layers.zarr' / '0'
    z = zarr.open_array(str(vol_p), mode='w', shape=(21, 64, 1024), chunks=(21, 32, 32), dtype='u1', zarr_format=2,
                        compressor=None, fill_value=0, dimension_separator='.')
    src = rng.integers(1, 255, (21, 64, 1024), dtype=np.uint8)
    z[:] = src
    (root / 'vols' / 'S1_ledger.json').write_text('{"line_list": []}', encoding='utf-8')
    regs = dict(A=dict(w=40, h=20, frags=[dict(piece=1, crop=[0, 0, 40, 20], source=[0, 0, 40, 20])]),
                A_rows=dict(w=30, h=20, frags=[dict(piece=2, crop=[0, 0, 30, 20], source=[700, 30, 730, 50])]),
                B=dict(w=10, h=10, frags=[dict(piece=3, crop=[0, 0, 10, 10], source=[400, 0, 410, 10])]))
    entries = []
    for n, g in regs.items():
        d = ws / 'regions' / n
        (d / 'maps').mkdir(parents=True)
        (d / 'ft_maps').mkdir()
        (d / 'superseded_base').mkdir()
        R.H.write(d / 'region.json', dict(name=n, box='PHercT_c21', scroll='PHercT', sheet='S1', width=g['w'],
                                          height=g['h'], depth=21, fragments=g['frags'], zarr=str(vol_p),
                                          ledger=str(root / 'vols' / 'S1_ledger.json'), published_model='OLDPUB'))
        np.save(d / 'stack.npy', np.zeros((21, g['h'], g['w']), np.uint8))    # compressible: the deflate check
        Image.fromarray(np.full((g['h'], g['w']), 255, np.uint8)).save(d / 'valid.png')
        (d / 'sheet_ct.tif').write_bytes(rng.integers(0, 255, 500, dtype=np.uint8).tobytes())
        # the catalog: a published map (no checkpoint) and a model map with its sidecar (--maps-from keeps the latter)
        (d / 'maps' / f'{n}_rv2_bq.tif').write_bytes(b'published map')
        (d / 'maps' / f'{n}_model_abcdef123456.tif').write_bytes(b'model map')
        (d / 'maps' / f'{n}_model_abcdef123456.json').write_text('{}', encoding='utf-8')
        R.H.write(d / 'maps' / 'catalog.json',
                  [dict(id='rv2_bq', file=f'{n}_rv2_bq.tif', group='published'),
                   dict(id='model_abcdef123456', file=f'{n}_model_abcdef123456.tif', group='models',
                        checkpoint_sha256='abcdef123456' + '0' * 52)])
        (d / 'superseded_base' / 'old.tif').write_bytes(b'old')
        for tag in ('base', 'ftall-r01', 'ftall-r02', 'ftloo-x-r02'):
            (d / 'ft_maps' / f'{n}_k+00_{tag}_readerv2bq.tif').write_bytes(f'{n} {tag}'.encode())
        (d / 'ft_maps' / f'{n}_k+00_ftall-r02_readerv2bq.tif.evidence.json').write_text('{}', encoding='utf-8')
        entries.append(dict(name=n, dir=f'regions/{n}', width=g['w'], height=g['h'], depth=21, scroll='PHercT'))
    R.H.write(ws / 'workspace.json', dict(schema='ink-explorer-workspace-v1', regions=entries,
                                          finetune=dict(recipe='anchored', robust=dict(gmm=True, trim_class='ink')),
                                          exploration_publications=[], title='OLD TITLE', hint='OLD HINT'))
    lab = ws / 'labels'
    (lab / 'cleared').mkdir(parents=True)

    def stroke(t, cls, pts, erase=False):
        return json.dumps(dict(t=t, cls=cls, erase=erase, radius=0, pts=pts, view=dict(f='sheet', k=0))) + '\n'
    (lab / 'A_edits.jsonl').write_text(stroke('t0', 'ink', [[2, 2], [9, 2]]) + stroke('t1', 'notink', [[20, 5], [29, 5]])
                                       + stroke('t2', 'unsure', [[1, 9], [3, 9]]) + stroke('t3', 'ink', [[2, 2], [4, 2]], True),
                                       encoding='utf-8')
    (lab / 'A_bad_edits.jsonl').write_text(json.dumps(dict(t='b0', cls='bad', erase=False, radius=0,
                                                           pts=[[30, 15], [35, 15]])) + '\n', encoding='utf-8')
    (lab / 'A_edits_unsaved_20261014T000000Z.jsonl').write_text(stroke('t4', 'ink', [[5, 5], [6, 5]]), encoding='utf-8')
    (lab / 'A_rows_edits.jsonl').write_text(stroke('t0', 'ink', [[1, 1], [5, 1]]), encoding='utf-8')
    for n in ('A', 'A_rows'):
        for c in ('ink', 'notink', 'unsure'):
            Image.fromarray(np.zeros((regs[n]['h'], regs[n]['w']), np.uint8)).save(lab / f'{n}_{c}.png')
    (lab / 'A_ink.part.png').write_bytes(b'partial')
    (lab / 'adopted_20261001T000000Z.json').write_text('{}', encoding='utf-8')
    (lab / 'cleared' / 'A_edits.jsonl').write_text(stroke('tc', 'ink', [[0, 0], [1, 0]]), encoding='utf-8')
    base = root / 'base' / 'model.pth'
    base.parent.mkdir()
    base.write_bytes(b'base checkpoint ' * 64)
    bsha = R.H.sha256(base)
    for run, stage, model in (('r01', 'done', True), ('r02', 'done', True), ('r03', 'failed', False),
                              ('r04', 'PHercT: maps (made elsewhere: --train-only)', True)):
        rd = ws / 'finetune' / run
        (rd / 'labels_snapshot').mkdir(parents=True)
        shutil.copy2(lab / 'A_edits.jsonl', rd / 'labels_snapshot' / 'A_edits.jsonl')
        R.H.write(rd / 'recipe.json', dict(recipe='anchored', robust=dict(gmm=True, trim_class='ink')))
        R.H.write(rd / 'status.json', dict(run=run, stage=stage, done=stage in ('done', 'failed')))
        if model:
            f = rd / 'PHercT' / 'fold_all'
            f.mkdir(parents=True)
            (f / 'model.pth').write_bytes(f'model {run} '.encode() * 100)
            R.H.write(f / 'receipt.json', dict(base_checkpoint=str(base), base_sha256=bsha, optimizer='adamw',
                                               robust=dict(gmm=True, trim_class='ink'), steps=400))
            np.savez_compressed(rd / 'labels_A.npz', pos=np.zeros((20, 40), bool))
    cfg = dict(workspace=str(ws), model=dict(checkpoint=str(base), sha256=bsha, label='TESTBASE'), model_by_scroll={},
               sheets=[dict(sheet='S1')], regions=[], gpu=dict(role='annotation'), finetune_recipe='anchored')
    return ws, cfg, src, vol_p


def _tree(d):
    return {p.relative_to(d).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(Path(d).rglob('*'))
            if p.is_file()}


def selftest():
    import numpy as np
    import zarr
    import selftest_scratch as SS
    fails = []

    def check(ok, what):
        if not ok:
            fails.append(what)
            print('FAIL', what, flush=True)

    def handoff_of(zp, top):
        with zipfile.ZipFile(zp) as z:
            return json.loads(z.read(f'{top}/HANDOFF.json'))

    os.environ['PIPELINE_PROGRESS'] = '0'
    check(label_owner('A_rows_edits.jsonl', ['A', 'A_rows', 'B']) == 'A_rows', 'the longest line name owns a file')
    pf_root = SS.make('annotation_zip_prefetch')         # read-ahead: order kept, an absent file is (path, None, None)
    pf = [pf_root / f'c{i}' for i in range(40)]
    for i, p in enumerate(pf):
        if i % 7:
            p.write_bytes(bytes([i]) * (i + 1))
    got = list(prefetch(pf, threads=4, ahead=5))
    ok_pf = ([g[0] for g in got] == pf and all((g[1] is None) == (i % 7 == 0) for i, g in enumerate(got)) and
             all(g[1] == bytes([i]) * (i + 1) for i, g in enumerate(got) if i % 7))
    check(ok_pf, f'prefetch: order, data, absent (scratch {pf_root})')
    if ok_pf:
        SS.remove(pf_root)                               # kept for inspection on a failure
    check(label_owner('A_edits.jsonl', ['A', 'A_rows']) == 'A' and label_owner('adopted_x.json', ['A']) is None,
          'label ownership')
    root = SS.make('annotation_zip')                     # removed after a pass, kept for inspection on a failure
    try:
        rng = np.random.default_rng(5)
        ws, cfg, src, vol_p = _fixture(root, rng)
        before = _tree(ws)

        # 1. the default hand-off: labelled lines, their definitions and labels, the newest run with its maps
        zp = export(ws, root / 'out' / 'H1.zip', cfg=cfg)
        check(_tree(ws) == before, 'export writes nothing in the workspace')
        check(not (root / 'out' / 'H1.zip.partial').exists(), 'no partial file left')
        with zipfile.ZipFile(zp) as z:
            names = {n[3:] for n in z.namelist()}
            h = json.loads(z.read('H1/HANDOFF.json'))
            infos = [i for i in z.infolist() if not i.filename.endswith('/')]
            check(all(i.compress_type == zipfile.ZIP_DEFLATED for i in infos), 'every member deflated')
        check([r['name'] for r in h['lines']] == ['A', 'A_rows'], f"labelled lines only {[r['name'] for r in h['lines']]}")
        check('workspace/labels/A_rows_edits.jsonl' in names and 'workspace/labels/A_edits.jsonl' in names,
              'both lines\' stroke logs')
        a = next(r for r in h['lines'] if r['name'] == 'A')
        check('A_rows_edits.jsonl' not in a['label_files'], "A_rows' files are not A's")
        check((a['labels']['ink'], a['labels']['notink'], a['labels']['unsure'], a['labels']['erase'],
               a['labels']['bad_strokes']) == (1, 1, 1, 1, 1), f"stroke counts {a['labels']}")
        check(a['labels']['unsaved_logs'] == ['A_edits_unsaved_20261014T000000Z.jsonl'] and
              'workspace/labels/A_edits_unsaved_20261014T000000Z.jsonl' in names, 'an unsaved stroke log travels, flagged')
        check(not any(s.endswith(('A_ink.part.png', 'adopted_20261001T000000Z.json')) or '/cleared/' in s
                      for s in names), 'temporary files and label history left out')
        check([r['run'] for r in h['runs']] == ['r02'] and 'workspace/finetune/r02/PHercT/fold_all/model.pth' in names
              and 'workspace/finetune/r02/labels_snapshot/A_edits.jsonl' in names
              and not any(s.startswith(('workspace/finetune/r01', 'workspace/finetune/r03', 'workspace/finetune/r04'))
                          for s in names),
              f"the newest finished run with a model, whole {[r['run'] for r in h['runs']]}")
        check('workspace/regions/A/ft_maps/A_k+00_ftall-r02_readerv2bq.tif' in names and
              'workspace/regions/A/ft_maps/A_k+00_ftall-r02_readerv2bq.tif.evidence.json' in names and
              not any(t in s for s in names for t in ('ftall-r01', 'ftloo', '_base_', 'stack.npy', 'superseded')),
              "the run's maps, nothing else of the packs")
        check('workspace/regions/B/region.json' not in names and h['region_data'] == 'definitions', 'B has no labels')
        m = h['runs'][0]['models'][0]
        check(m['sha256'] == R.H.sha256(ws / 'finetune/r02/PHercT/fold_all/model.pth') and m['robust']['gmm'],
              f'model record {m}')
        check(h['base_models'][0]['sha256'] == cfg['model']['sha256'] and h['base_models'][0]['arc'] is None,
              'the base is named, not carried')
        wsj = None
        with zipfile.ZipFile(zp) as z:
            wsj = json.loads(z.read('H1/workspace/workspace.json'))
        check([r['dir'] for r in wsj['regions']] == ['regions/A', 'regions/A_rows'] and
              wsj['finetune']['robust'] == dict(gmm=True, trim_class='ink'), f'the cut workspace.json {wsj["regions"]}')
        v = verify(zp)
        check(not (v['bad'] or v['missing'] or v['extra']), f'verify {v}')
        shown = show(zp)
        check(shown['name'] == 'H1', 'show')
        try:
            export(ws, zp, cfg=cfg)
            check(False, 'an existing zip is refused')
        except SystemExit:
            pass
        h_all = handoff_of(export(ws, root / 'out' / 'H_all.zip', runs='all', cfg=cfg), 'H_all')
        check([r['run'] for r in h_all['runs']] == ['r01', 'r02', 'r04'], 'runs all: every run with a model')
        h4 = handoff_of(export(ws, root / 'out' / 'H4.zip', runs='r04', cfg=cfg), 'H4')
        check([r['run'] for r in h4['runs']] == ['r04'] and h4['runs'][0]['status']['done'] is False,
              'a run still making its maps, taken by name')
        h0 = handoff_of(export(ws, root / 'out' / 'H0.zip', runs='none', lines='B', cfg=cfg), 'H0')
        check(h0['runs'] == [] and [r['name'] for r in h0['lines']] == ['B'], 'runs none, a named unlabelled line')
        for bad_arg in (dict(runs='r03'), dict(runs='r09'), dict(lines='C*')):
            try:
                export(ws, root / 'out' / 'Hx.zip', cfg=cfg, **bad_arg)
                check(False, f'refused: {bad_arg}')
            except SystemExit:
                pass

        # 2. install: every byte checked, a workspace of its own; adopt-labels carries A (same grid) and not A_rows
        dest = install(zp, root / 'inst' / 'H1', cfg=cfg)
        check((dest / 'workspace' / 'labels' / 'A_edits.jsonl').read_bytes() == (ws / 'labels' / 'A_edits.jsonl').read_bytes()
              and (dest / 'workspace/finetune/r02/PHercT/fold_all/model.pth').read_bytes() ==
              (ws / 'finetune/r02/PHercT/fold_all/model.pth').read_bytes(), 'installed files are the originals')
        hc = R.H.read(dest / 'readerv2_annotate.handoff.json')
        check(TE.local_path(hc['workspace']).resolve() == (dest / 'workspace').resolve() and hc['sheets'] == [] and
              hc['finetune_robust'] == dict(gmm=True, trim_class='ink') and hc['model'] == cfg['model'],
              f'the served config {hc}')
        check([r['name'] for r in R.ws_regions(dest / 'workspace')] == ['A', 'A_rows'], 'ws_regions reads it')
        mine = root / 'mine'
        for n, wd in (('A', 40), ('A_rows', 31)):                  # A_rows is one column wider here: another grid
            d = mine / 'regions' / n
            d.mkdir(parents=True)
            info = R.H.read(ws / 'regions' / n / 'region.json')
            R.H.write(d / 'region.json', dict(info, width=wd))
        R.H.write(mine / 'workspace.json', dict(regions=[dict(name=n, dir=f'regions/{n}') for n in ('A', 'A_rows')]))
        rec = R.adopt_labels(dest / 'workspace', mine, stamp='T')
        check(set(rec['regions']) == {'A'} and 'A_rows' in rec['skipped'], f'adopt {rec}')
        c1 = R.replay(ws / 'labels', 'A', (20, 40))[0]
        c2 = R.replay(mine / 'labels', 'A', (20, 40))[0]
        check(np.array_equal(c1, c2) and int((c1 == 1).sum()) > 0, 'the adopted labels replay the same')
        try:
            install(zp, dest, cfg=cfg)
            check(False, 'an install over an existing folder is refused')
        except SystemExit:
            pass

        # 3. a damaged or hostile zip installs nothing
        bad = root / 'out' / 'H1bad.zip'
        with zipfile.ZipFile(zp) as zin, zipfile.ZipFile(bad, 'w', zipfile.ZIP_DEFLATED) as zout:
            for i in zin.infolist():
                data = zin.read(i)
                zout.writestr(i.filename, data + b' ' if i.filename == 'H1/workspace/labels/A_edits.jsonl' else data)
        v = verify(bad)
        check(v['bad'] == ['workspace/labels/A_edits.jsonl'], f'verify finds the changed file {v}')
        try:
            install(bad, root / 'inst' / 'Hbad', cfg=cfg)
            check(False, 'a changed file is refused')
        except SystemExit:
            pass
        check(not (root / 'inst' / 'Hbad').exists() and not (root / 'inst' / '.Hbad.installing').exists(),
              'nothing left of a refused install')
        evil = root / 'out' / 'evil.zip'
        with zipfile.ZipFile(evil, 'w') as zout:
            zout.writestr('E/HANDOFF.json', json.dumps(dict(schema=SCHEMA)))
            zout.writestr('E/../escape.txt', 'x')
        try:
            install(evil, root / 'inst' / 'E', cfg=cfg)
            check(False, 'a member outside the top folder is refused')
        except SystemExit:
            pass
        check(not (root / 'inst' / 'E').exists() and not (root / 'escape.txt').exists() and
              not (root / 'inst' / 'escape.txt').exists(), 'nothing escaped')

        # 4. --full: the packs, the volume chunks the lines read, the base; the installed lines read their own volume
        zf_ = export(ws, root / 'out' / 'HF.zip', lines='A,A_rows', full=True, cfg=cfg)
        with zipfile.ZipFile(zf_) as z:
            check(len(set(z.namelist())) == len(z.namelist()), '--full: no member twice')
            names = {n[3:] for n in z.namelist()}
            hf = json.loads(z.read('HF/HANDOFF.json'))
            st = z.getinfo('HF/workspace/regions/A/stack.npy')
            check(st.compress_size * 10 < st.file_size, f'a zero stack deflates ({st.compress_size} of {st.file_size})')
        vol = hf['volumes'][0]
        # with the 128 px margin, A (x 0..40) meets chunk columns 0..5 and A_rows (x 700..730) columns 17..26, both
        # chunk rows: 32 of the volume's 64 chunks; B (x 400..410) was not exported, so columns 12..13 stay behind
        check(len(hf['volumes']) == 1 and vol['chunks_meeting'] == 32 and vol['chunks_copied'] == 32,
              f'volume chunks {vol}')
        check('workspace/regions/A/stack.npy' in names and 'workspace/regions/A/ft_maps/A_k+00_base_readerv2bq.tif' in names
              and not any('superseded' in s or 'ftall-r01' in s or 'ftloo' in s for s in names), 'the packs, trimmed')
        check('workspace/regions/A/maps/A_rv2_bq.tif' in names and 'workspace/regions/A/maps/A_model_abcdef123456.tif'
              in names and hf['lines'][0]['paths']['ledger'].endswith('/ledger.json') and hf['maps_from'] is None,
              'without --maps-from every catalog map travels; the volume aux files carry generic names')
        check(hf['base_models'][0]['arc'] and f"{hf['base_models'][0]['arc']}" in names, 'the base travels')
        dfull = install(zf_, root / 'inst' / 'HF', cfg=cfg)
        hcf = R.H.read(dfull / 'readerv2_annotate.handoff.json')
        check(R.H.sha256(TE.local_path(hcf['model']['checkpoint'])) == cfg['model']['sha256'],
              'the served config names the base that came with it')
        for n in ('A', 'A_rows'):
            info = R.H.read(dfull / 'workspace' / 'regions' / n / 'region.json')
            zi = zarr.open(str(TE.local_path(info['zarr'])), mode='r')
            ok = all(np.array_equal(np.asarray(zi[:, t0:t1, s0:s1]), src[:, t0:t1, s0:s1])
                     for s0, t0, s1, t1 in (f['source'] for f in info['fragments']))
            check(ok and info['handoff_original']['zarr'] == str(vol_p) and
                  Path(TE.local_path(info['zarr'])).resolve().is_relative_to(dfull.resolve()),
                  f'{n} reads its own volume, the same voxels')
        far = zarr.open(str(TE.local_path(R.H.read(dfull / 'workspace/regions/A/region.json')['zarr'])), mode='r')
        check(not np.asarray(far[:, :, 400:432]).any() and np.asarray(far[:, :, 160:192]).any(),
              'a chunk no exported line reads stays behind (reads as the fill value)')

        # 5. --maps-from: only the catalog maps made with the named checkpoints travel (with their sidecars), the
        #    catalog is rewritten to them, the published-map keys leave region.json; --base names another base
        other = root / 'base' / 'other.pth'
        other.write_bytes(b'another base ' * 64)
        cfg_b = dict(cfg, model=dict(checkpoint=str(other), sha256=R.H.sha256(other), label='OTHERBASE'),
                     model_by_scroll=dict(PHercT=cfg['model']))
        zm = export(ws, root / 'out' / 'HM.zip', lines='A', full=True, cfg=cfg_b, maps_from=['abcdef123456'],
                    ws_text=dict(title='NEW TITLE', hint=None))
        with zipfile.ZipFile(zm) as z:
            # every entry of the name, read by its ZipInfo (z.read(name) returns only the last of duplicates)
            regs_m = [json.loads(z.read(i)) for i in z.infolist() if i.filename == 'HM/workspace/regions/A/region.json']
            check(len(set(z.namelist())) == len(z.namelist()) and len(regs_m) == 1 and
                  'published_model' not in regs_m[0], f'--maps-from: one region.json, scrubbed ({len(regs_m)} entries)')
            names = {n[3:] for n in z.namelist()}
            cat = json.loads(z.read('HM/workspace/regions/A/maps/catalog.json'))
            info_m = json.loads(z.read('HM/workspace/regions/A/region.json'))
            hm = json.loads(z.read('HM/HANDOFF.json'))
            wsm = json.loads(z.read('HM/workspace/workspace.json'))
        check(info_m['zarr'] == hm['lines'][0]['paths']['zarr'] and info_m['zarr'].startswith('volume/') and
              info_m['ledger'].endswith('/ledger.json') and not any(str(root) in str(info_m.get(k)) or ':' in
                                                                   str(info_m.get(k)) for k in ('zarr', 'ledger')),
              f"--maps-from: region.json names the zip's own volume paths ({info_m['zarr']}, {info_m['ledger']})")
        check(wsm['title'] == 'NEW TITLE' and 'hint' not in wsm and wsj.get('title') == 'OLD TITLE',
              'ws_text sets and drops the hand-off workspace texts; a plain export keeps them')
        try:
            export(ws, root / 'out' / 'HMx.zip', lines='A', cfg=cfg, maps_from=['abcdef123456'])
            check(False, '--maps-from without --full is refused')
        except SystemExit:
            pass
        check('workspace/regions/A/maps/A_model_abcdef123456.tif' in names and
              'workspace/regions/A/maps/A_model_abcdef123456.json' in names and
              'workspace/regions/A/maps/A_rv2_bq.tif' not in names, 'maps filtered by checkpoint, sidecars kept')
        check([r['id'] for r in cat] == ['model_abcdef123456'] and hm['lines'][0]['catalog'] == ['model_abcdef123456']
              and 'published_model' not in info_m and info_m['width'] == 40
              and info_m['fragments'] == R.H.read(ws / 'regions' / 'A' / 'region.json')['fragments']
              and hm['maps_from'] == ['abcdef123456'], 'the catalog rewritten, the published keys dropped')
        check(sorted(b['sha256'][:12] for b in hm['base_models']) == sorted({cfg['model']['sha256'][:12],
                                                                              cfg_b['model']['sha256'][:12]}) and
              next(b for b in hm['base_models'] if b['default'])['label'] == 'OTHERBASE', 'the bases named by the config')
        dm = install(zm, root / 'inst' / 'HM', cfg=cfg)
        hcm = R.H.read(dm / 'readerv2_annotate.handoff.json')
        info_i = R.H.read(dm / 'workspace/regions/A/region.json')
        check(hcm['model']['sha256'] == cfg_b['model']['sha256'] and hcm['model_by_scroll']['PHercT']['sha256'] ==
              cfg['model']['sha256'] and 'published_model' not in info_i,
              'installed: the named default base and the per-scroll base, no published keys')
        zi_m = zarr.open(str(TE.local_path(info_i['zarr'])), mode='r')
        check(Path(TE.local_path(info_i['zarr'])).resolve().is_relative_to(dm.resolve()) and
              all(np.array_equal(np.asarray(zi_m[:, t0:t1, s0:s1]), src[:, t0:t1, s0:s1])
                  for s0, t0, s1, t1 in (f['source'] for f in info_i['fragments'])) and
              TE.local_path(info_i['ledger']).is_file(),
              '--maps-from installed: the line reads the volume that came with it, its ledger is there')
        rc = main(['export', '--workspace', str(ws), '--lines', 'A', '--runs', 'none', '--full',
                   '--maps-from', 'abcdef123456', '--base', f'{other}=CLI', '--out', str(root / 'out' / 'HC.zip')])
        with zipfile.ZipFile(root / 'out' / 'HC.zip') as z:
            hc_ = json.loads(z.read('HC/HANDOFF.json'))
        check(rc == 0 and hc_['maps_from'] == ['abcdef123456'] and [b for b in hc_['base_models'] if b['default']][0]
              ['label'] == 'CLI' and hc_['lines'][0]['catalog'] == ['model_abcdef123456'], 'the CLI flags')

        # 6. --no-volume: the packs' 2-D files, the ledger and report travel; no stack.npy, no chunk, no .zarray; the
        #    install points region.json at the volume's place (absent until rendered); the base still travels
        zn = export(ws, root / 'out' / 'HN.zip', lines='A,A_rows', full=True, cfg=cfg, maps_from=['abcdef123456'],
                    volume=False)
        with zipfile.ZipFile(zn) as z:
            names_n = {n[3:] for n in z.namelist()}
            hn = json.loads(z.read('HN/HANDOFF.json'))
        vn = hn['volumes'][0]
        check(not any(s.endswith('stack.npy') or s.endswith('.zarray') or '/0/' in s for s in names_n) and
              'workspace/regions/A/sheet_ct.tif' in names_n and 'workspace/regions/A/valid.png' in names_n and
              any(s.endswith('/ledger.json') for s in names_n) and vn['carried'] is False and vn['chunks_copied'] == 0
              and vn['chunks_meeting'] == 32 and vn['shape'] == [21, 64, 1024] and hn['volume_carried'] is False and
              any('--no-volume' in s for s in hn['left_out']) and hn['base_models'][0]['arc'],
              f'--no-volume: no voxel volume travels ({sorted(s for s in names_n if "volume" in s)[:6]})')
        dn = install(zn, root / 'inst' / 'HN', cfg=cfg)
        info_n = R.H.read(dn / 'workspace/regions/A/region.json')
        zp_n = TE.local_path(info_n['zarr'])
        check(Path(zp_n).resolve().is_relative_to(dn.resolve()) and not Path(zp_n).exists() and
              TE.local_path(info_n['ledger']).is_file() and
              [r['name'] for r in R.ws_regions(dn / 'workspace')] == ['A', 'A_rows'],
              '--no-volume installed: region.json names the volume place under the install, absent; the lines serve')
        try:
            export(ws, root / 'out' / 'HNx.zip', lines='A', cfg=cfg, volume=False)
            check(False, '--no-volume without --full is refused')
        except SystemExit:
            pass
    except (Exception, SystemExit) as e:                 # a crash is a failure too; the scratch stays
        import traceback
        traceback.print_exc()
        check(False, f'crashed: {type(e).__name__}: {e}')
    print(f'annotation_zip selftest: {len(fails)} failure(s)', flush=True)
    if not fails:
        SS.remove(root)
    else:
        print(f'scratch kept for inspection: {root}', flush=True)
    return 1 if fails else 0


# ---------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export', help='write a hand-off zip')
    e.add_argument('--workspace', help="the workspace folder (default: the config's)")
    e.add_argument('--lines', help="names or globs, comma separated, or 'all' (default: every line with labels)")
    e.add_argument('--runs', default='latest', help="latest (default) | all | none | rNN,rNN")
    e.add_argument('--full', action='store_true', help="also the lines' packs, the volume chunks they read and the base")
    e.add_argument('--intermediates', action='store_true', help='also saved preview and exploration views and their provenance')
    e.add_argument('--out', help='the .zip to write, or a folder for the default name (default output/handoffs/)')
    e.add_argument('--maps-from', help='--full: only the catalog maps made with these checkpoints travel (SHA-256 '
                                       'prefixes, comma separated); the published-map keys leave region.json')
    e.add_argument('--base', help="the base the hand-off names (--full: carries) instead of the config's: "
                                  'CKPT[=LABEL]; the per-scroll bases are dropped')
    e.add_argument('--title', help="the hand-off workspace's title (the annotator shows it)")
    e.add_argument('--no-volume', action='store_true', help='--full without any voxel volume (no volume chunks, no '
                                                            "stack.npy): public data stays with its publisher")
    e.add_argument('--surfaces', action='store_true', help='--full: include portable tifxyz geometry and ledgers '
                                                         'for reconstructing depth from the public scan')
    for cmd in ('show', 'verify'):
        sub.add_parser(cmd).add_argument('zip')
    i = sub.add_parser('install', help='check every byte and install a hand-off')
    i.add_argument('zip')
    i.add_argument('--dest', help='the folder to create (default output/handoffs/<name>)')
    sub.add_parser('selftest')
    a = ap.parse_args(argv)
    if a.cmd == 'selftest':
        return selftest()
    if a.cmd == 'export':
        cfg = None
        if a.base:
            ck, _, label = a.base.partition('=')
            p = TE.local_path(ck)
            if not p.is_file():
                raise SystemExit(f'--base: {ck} is not a file')
            cfg = dict(R.config())
            cfg['model'] = dict(checkpoint=rel_or_abs(p), sha256=R.H.sha256(p), label=label or p.name)
            cfg['model_by_scroll'] = {}
        export(a.workspace, a.out, lines=a.lines, runs=a.runs, full=a.full, cfg=cfg,
               maps_from=[s.strip() for s in a.maps_from.split(',') if s.strip()] if a.maps_from else None,
               ws_text=dict(title=a.title) if a.title else None, volume=not a.no_volume, intermediates=a.intermediates,
               surfaces=a.surfaces)
        return 0
    if a.cmd == 'show':
        show(a.zip)
        return 0
    if a.cmd == 'verify':
        v = verify(a.zip)
        ok = not (v['bad'] or v['missing'] or v['extra'])
        print(f"{a.zip}: {v['files']} files; " + ('every byte matches MANIFEST.sha256' if ok else
              f"{len(v['bad'])} differ {v['bad'][:5]}, {len(v['missing'])} missing, {len(v['extra'])} not listed"))
        return 0 if ok else 1
    install(a.zip, a.dest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
