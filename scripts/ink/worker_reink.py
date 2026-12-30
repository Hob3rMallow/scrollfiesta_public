"""Re-ink annotation regions on a configured SSH worker with a matching checkout.

Run queue SCROLL TAG [name ...] [--prefix P] [--machine NAME] to submit four
dependent jobs. The controller sends the CT chunks intersecting the regions
and freezes their metadata. The worker computes base maps, then the controller
merges the results only if the source regions still match the snapshot.

Use --model LABEL=CHECKPOINT for comparison maps or --run PATH for the
placement and model in a run specification. Existing batch and result
directories are retained so interrupted jobs can resume.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / 'scripts', ROOT / 'scripts' / 'orchestrator'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


import toolchain_env as TE
import remote_job as RJ
import offload

PULL = 'output/worker_reink'
ORCH_URL = os.environ.get('ORCH_URL', 'http://127.0.0.1:' + os.environ.get('ORCH_PORT', '8790'))
VENV_PY = TE.venv_python()
CHECK_KEYS_FROM_WORKER = ('base_sha256', 'base_source', 'base_vs_published_bq_pearson', 'forward_share_ge_05',
                       'reverse_control', 'reverse_share_ge_05')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha_file(p):
    p = Path(p)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def json_clean(v):
    """Strict JSON: NaN / Infinity -> None, recursively (a NaN in region.json broke close-up accepts, 2026-10-13)."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: json_clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_clean(x) for x in v]
    return v


def write_atomic(p, obj):
    p = Path(p)
    tmp = p.with_name(p.name + '.reink.tmp')
    tmp.write_text(json.dumps(json_clean(obj), indent=1, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)


def repo_relative(path_str):
    return TE.rel_to_root(TE.local_path(path_str))


def local_dir(ws, d):
    return TE.local_path(d, base=ws)


def regions_of(ws, scroll, names=None):
    wj = read(ws / 'workspace.json')
    out = []
    for r in wj.get('regions', []):
        d = local_dir(ws, r['dir'])
        if not (d / 'region.json').exists():
            continue
        if names and r['name'] not in names:
            continue
        if not names and r.get('scroll') != scroll:
            continue
        out.append((r['name'], d))
    return out


def chunk_keys(info, meta, margin=128):
    """The sheet zarr's chunk keys (as stored, e.g. '0/12/345') a line reads: every fragment's source rectangle
    (predict_crop: crop [x0, y0, x1, y1] read at source [sx, sy]) widened by the inference context margin."""
    D, H, W = meta['shape']
    cz, ch, cw = meta['chunks']
    sep = meta.get('dimension_separator', '.')
    keys = set()
    for f in info['fragments']:
        c0, r0, c1, r1 = f['crop']
        sx, sy = f['source'][0], f['source'][1]
        y0, y1 = max(0, sy - margin), min(H, sy + (r1 - r0) + margin)
        x0, x1 = max(0, sx - margin), min(W, sx + (c1 - c0) + margin)
        if y0 >= y1 or x0 >= x1:
            continue
        for z in range(0, (D - 1) // cz + 1):
            for cy in range(y0 // ch, (y1 - 1) // ch + 1):
                for cx in range(x0 // cw, (x1 - 1) // cw + 1):
                    keys.add(sep.join((str(z), str(cy), str(cx))))
    return keys


def local_sizes(zl, keys):
    """{key: size} of the keys stored under zarr folder zl, from ONE directory listing per chunk folder (os.scandir: on
    Windows the entries carry st_size from the listing, no stat per file -- 106k single stats on the saturated D: took
    30+ min, job 7230). A key not listed is not stored: the fill value on both sides."""
    by_dir = {}
    for k in keys:
        d, _, name = k.rpartition('/')
        by_dir.setdefault(d, set()).add(name)
    out = {}
    for d, names in by_dir.items():
        try:
            with os.scandir(zl / d if d else zl) as it:
                for e in it:
                    if e.name in names and e.is_file():
                        out[f'{d}/{e.name}' if d else e.name] = e.stat().st_size
        except FileNotFoundError:
            pass                                        # a chunk row never written: nothing stored there
    return out


def zarr_sync_list(zrel, keys):
    """The (repo-relative) chunk files of keys that are stored here and missing or different on the worker."""
    zl = ROOT / zrel
    here = local_sizes(zl, keys)
    if not here:
        return [], 0
    script = ('import sys, os\n'
              'root = sys.argv[1]\n'
              'for line in sys.stdin:\n'
              '    k = line.strip()\n'
              '    p = os.path.join(root, k)\n'
              '    print(k, os.path.getsize(p) if os.path.exists(p) else -1)\n')
    worker = RJ.machine(TE.ssh_worker())
    checkout = RJ.shell_path(worker['root'])
    command = shlex.join([worker['python'], '-c', script, RJ.remote_path(worker, zl)])
    r = subprocess.run([RJ.tool('ssh', worker), '-o', 'BatchMode=yes', worker['ssh'], f'cd {checkout} && {command}'],
                       input='\n'.join(sorted(here)) + '\n', capture_output=True, text=True, check=True)
    there = {}
    for line in r.stdout.splitlines():
        k, n = line.rsplit(' ', 1)
        there[k] = int(n)
    need = sorted(k for k, n in here.items() if there.get(k) != n)
    return [str(PurePosixPath(zrel) / k) for k in need], len(here)


def push_files(paths, z=None, keys=None):
    worker = RJ.machine(TE.ssh_worker())
    paths = [ROOT / p for p in paths]
    if offload.push_inputs(RJ, worker, paths) is None and RJ.sync_paths(worker, 'push', paths):
        raise RuntimeError(f'Input transfer to {worker["name"]} failed')
    if z is None:
        return []
    left, _ = zarr_sync_list(z, keys)
    if left:
        if RJ.sync_paths(worker, 'push', [ROOT / p for p in left]):
            raise RuntimeError(f'Chunk retry on {worker["name"]} failed')
        left, _ = zarr_sync_list(z, keys)
    return left


def push_metadata(worker, source, destination):
    """Atomically install a small staged file at its workspace location on the worker."""
    folder = shlex.quote(str(PurePosixPath(destination).parent))
    target = shlex.quote(destination)
    script = (f'cd {RJ.shell_path(worker["root"])} && mkdir -p -- {folder} && '
              f'tmp=$(mktemp -- {target}.XXXXXX) && '
              'trap \'rm -f -- "$tmp"\' EXIT && '
              f'cat > "$tmp" && mv -f -- "$tmp" {target}')
    with source.open('rb') as stream:
        subprocess.run([RJ.tool('ssh', worker), '-o', 'BatchMode=yes', worker['ssh'], script],
                       stdin=stream, check=True)


def new_files(name, sha):
    """The files basemaps writes for a line (relative to its folder), given the base's sha256."""
    import readerv2_annotate as RA
    rid = RA.base_reverse_ids(sha)[0]
    return ['base_prob.npy', f'ft_maps/{name}_k+00_base_{RA.MAP_TAG}.tif', f'maps/{name}_{rid}.tif']


def model_spec(arg):
    """'LABEL=PATH' -> dict(label, checkpoint (repo-relative), sha256); the label names the catalog rows.
    'LABEL=PATH1[*w1]+PATH2[*w2][+...]' (2026-10-15) = a map-level ensemble: checkpoint = the spec with repo-relative
    members and normalised weights (it round-trips through argv), sha256 = inkcx_accept's ensemble sha (the members'
    sha256s joined by '+', 'sha*weight' when the weights differ), members = [dict(checkpoint, sha256, weight)]."""
    label, _, spec = arg.partition('=')
    if not label or not spec:
        raise SystemExit(f'--model wants LABEL=PATH, got {arg!r}')
    members = []
    for item in spec.split('+'):
        path, _, wt = item.partition('*')
        if not path:
            continue
        w = float(wt) if wt else 1.0
        if not w > 0:
            raise SystemExit(f'--model {label}: a weight must be positive, got {item!r}')
        p = ROOT / path if not Path(path).is_absolute() else Path(path)
        if not p.exists():
            raise SystemExit(f'--model {label}: no checkpoint at {p}')
        members.append(dict(checkpoint=repo_relative(str(p)), sha256=sha_file(p), weight=w))
    if not members:
        raise SystemExit(f'--model wants LABEL=PATH, got {arg!r}')
    if len(members) == 1:
        return dict(label=label, checkpoint=members[0]['checkpoint'], sha256=members[0]['sha256'])
    import hashlib
    tot = sum(m['weight'] for m in members)
    for m in members:
        m['weight'] = m['weight'] / tot
    equal = all(abs(m['weight'] - 1.0 / len(members)) < 1e-9 for m in members)
    key = '+'.join(m['sha256'] for m in members) if equal else '+'.join(f"{m['sha256']}*{m['weight']:.6f}" for m in members)
    return dict(label=label, checkpoint='+'.join(f"{m['checkpoint']}*{m['weight']:.6g}" for m in members),
                sha256=hashlib.sha256(key.encode()).hexdigest(), members=members)


def ensemble_crop(nets, RA, vol, fragments, rect, dev, rev):
    """One crop's map from [(net, weight)]: a single member's map as it is, else the weighted sum (float32)."""
    import numpy as np
    out = None
    for n_, w in nets:
        p = RA.predict_crop(n_, vol, fragments, rect, dev, reverse=rev)
        if len(nets) == 1:
            return p
        p = np.asarray(p, dtype=np.float32) * np.float32(w)
        out = p if out is None else out + p
    return out


def model_ids(sha):
    """(forward map id, reversed-control id) of a model's catalog rows."""
    return f'model_{sha[:12]}', f'model_{sha[:12]}_reverse'


def model_files(name, sha):
    """The files a model-map run writes for a line (relative to its folder)."""
    mid, rid = model_ids(sha)
    return [f'maps/{name}_{mid}.tif', f'maps/{name}_{rid}.tif', f'maps/{name}_{mid}.json']


def pull_dir(scroll, model=None):
    """The scroll's pull folder, or a model batch's own (its prep records never mix with the base's)."""
    return ROOT / PULL / (scroll if not model else f"{scroll}__{model['label']}")


def has_model_map(d, sha):
    cat = d / 'maps' / 'catalog.json'
    return cat.exists() and any(c.get('id') == model_ids(sha)[0] for c in read(cat))


# ------------------------------------------------------------------------------------------------------- prep
def stage_prep(scroll, names=None, push=True, model=None):
    import readerv2_annotate as RA
    ws = RA.ws_dir()
    spec = RA.base_spec(scroll)
    sha = spec['sha256']
    lines = regions_of(ws, scroll, names)
    if not lines:
        raise SystemExit(f'{scroll}: no region with a region.json in {ws}')
    rec_dir = pull_dir(scroll, model)
    rec_dir.mkdir(parents=True, exist_ok=True)
    stage = rec_dir / '_push'                          # the worker-side region.json copies (zarr path made relative)
    files, zarrs, record = [], {}, dict(scroll=scroll, base=spec, model=model,
                                        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), lines={})
    worker = RJ.machine(TE.ssh_worker()) if push else None
    for name, d in lines:
        info = read(d / 'region.json')
        moved = [] if model else RA.retire_base(d, info, sha)     # a model batch retires nothing
        if moved:
            write_atomic(d / 'region.json', info)
            log(f'{name}: retired here ({", ".join(moved)} -> superseded_base/)')
        local_zarr = repo_relative(info['zarr'])
        remote_info = dict(info, zarr=RJ.remote_path(worker, local_zarr) if worker else local_zarr)
        (stage / name).mkdir(parents=True, exist_ok=True)
        write_atomic(stage / name / 'region.json', remote_info)
        rel = PurePosixPath(repo_relative(str(d)))
        files += [str(rel / 'valid.png'), str(rel / 'maps' / 'catalog.json')]
        zarrs.setdefault(local_zarr, []).append(name)
        record['lines'][name] = dict(dir=str(rel), region_sha=sha_file(d / 'region.json'),
                                     catalog_sha=sha_file(d / 'maps' / 'catalog.json'), retired=moved)
    batch = rec_dir / f"prep_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
    record['record'] = batch.name
    write_atomic(batch, record)
    if not push:
        return record
    log(f'{scroll}: pushing metadata for {len(lines)} lines to {worker["name"]}')
    push_files(files)
    for name, d in lines:
        push_metadata(worker, stage / name / 'region.json', RJ.remote_path(worker, d / 'region.json'))
    # the lines' workspace entries: a sheet that entered the annotator after the mirror's workspace.json was copied is
    # not in it; `run` adds the missing ones (merge_entries)
    batch_names = {n for n, _ in lines}
    ent = stage / f'entries_{batch.stem}.json'
    entries = []
    for region in read(ws / 'workspace.json').get('regions', []):
        if region['name'] in batch_names:
            remote_dir = RJ.remote_path(worker, local_dir(ws, region['dir']))
            remote_ws = RJ.remote_path(worker, ws)
            if posixpath.isabs(remote_dir):
                entry_dir = remote_dir
            else:
                entry_dir = posixpath.relpath(remote_dir, remote_ws)
            entries.append(dict(region, dir=entry_dir))
    write_atomic(ent, entries)
    entries_dir = rec_dir / '_entries'
    push_metadata(worker, ent, RJ.remote_path(worker, entries_dir / ent.name))
    # A fill-only crop can still require array metadata on a new worker.
    record['zarrs'] = {}
    for z, ln in zarrs.items():
        meta = read(ROOT / z / '.zarray')
        keys = set()
        for name in ln:
            keys |= chunk_keys(read(stage / name / 'region.json'), meta)
        meta_files = [str(PurePosixPath(z) / '.zarray')] + [str(PurePosixPath(z).parent / f) for f in ('.zgroup',
                                                              '.zattrs') if (ROOT / z).parent.joinpath(f).exists()]
        need, stored = zarr_sync_list(z, keys)
        record['zarrs'][z] = dict(lines=ln, chunks_read=len(keys), chunks_stored=stored, pushed=len(need))
        write_atomic(batch, record)
        log(f'{scroll}: {z}: {len(keys)} chunks under the fragments, {stored} stored here, {len(need)} to push')
        left = push_files(meta_files + need, z, keys)
        if left:
            raise SystemExit(f'{z}: {len(left)} chunks still differ on the worker after the push')
    log(f'{scroll}: prep done')
    return record


def stage_chunks(scroll, names=None):
    """The sheet chunks the lines read, pushed ahead of prep (no retire, no workspace write)."""
    import readerv2_annotate as RA
    ws = RA.ws_dir()
    lines = regions_of(ws, scroll, names)
    zarrs = {}
    for name, d in lines:
        info = read(d / 'region.json')
        zarrs.setdefault(repo_relative(info['zarr']), []).append(info)
    for z, infos in zarrs.items():
        meta = read(ROOT / z / '.zarray')
        keys = set()
        for info in infos:
            keys |= chunk_keys(info, meta)
        need, stored = zarr_sync_list(z, keys)
        log(f'{scroll}: {z}: {len(keys)} chunks under {len(infos)} lines, {stored} stored here, {len(need)} to push')
        if need:
            meta_files = [str(PurePosixPath(z) / '.zarray')] + [str(PurePosixPath(z).parent / f) for f in
                                                               ('.zgroup', '.zattrs') if (ROOT / z).parent.joinpath(f).exists()]
            left = push_files(meta_files + need, z, keys)
            if left:
                raise RuntimeError(f'{scroll}: {z}: {len(left)} chunks still differ after transfer')


# -------------------------------------------------------------------------------------------------------- run
def merge_entries(wj, entries, names=None):
    """Append to a workspace.json dict the entries (of names, when given) whose region it does not list; later
    entries of a name never replace an earlier one. Returns how many were added."""
    have = {r['name'] for r in wj.setdefault('regions', [])}
    added = 0
    for e in entries:
        if e['name'] in have or (names and e['name'] not in names):
            continue
        wj['regions'].append(dict(e))
        have.add(e['name'])
        added += 1
    return added


def stage_model_maps(ws, lines, model, out):
    """On the worker: a checkpoint other than the base over each line, forward and layer-reversed, into the pull
    folder as catalog rows (never base_prob.npy, never region.json's checks)."""
    import numpy as np
    import zarr
    from PIL import Image
    import readerv2_annotate as RA
    sha, label = model['sha256'], model['label']
    mid, rid = model_ids(sha)
    dev = RA.gpu()
    nets = []
    for mem in model.get('members') or [dict(checkpoint=model['checkpoint'], weight=1.0)]:
        n_, _, _ = RA.F.load_model(ROOT / mem['checkpoint'], dev)
        n_.eval()
        nets.append((n_, float(mem['weight'])))
    src = f"worker_reink.py run --model {label} ({model['checkpoint']})"
    for name, d in lines:
        info = read(d / 'region.json')
        valid = np.asarray(Image.open(d / 'valid.png')) > 0
        rect = [0, 0, info['width'], info['height']]
        vol = RA.open_volume(info)
        t0 = time.time()
        dst = out / name
        (dst / 'maps').mkdir(parents=True, exist_ok=True)
        shares = {}
        for rev, cid in ((False, mid), (True, rid)):
            prob = ensemble_crop(nets, RA, vol, info['fragments'], rect, dev, rev)
            prob[~valid] = 0
            RA.write_map(dst / 'maps' / f'{name}_{cid}.tif', prob, valid)
            shares['reverse_share_ge_05' if rev else 'forward_share_ge_05'] = \
                float((prob[valid] >= 0.5).mean()) if valid.any() else 0.0
        cat = read(d / 'maps' / 'catalog.json') if (d / 'maps' / 'catalog.json').exists() else []
        rows = model_rows(name, model, src)
        write_atomic(dst / 'maps' / 'catalog.json', [c for c in cat if c.get('id') not in (mid, rid)] + rows)
        write_atomic(dst / 'maps' / f'{name}_{mid}.json',
                     dict(model=model, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                          seconds=round(time.time() - t0, 1), **shares))
        log(f"{name}: {label} map {time.time() - t0:.0f}s; p >= .5 on {100 * shares['forward_share_ge_05']:.1f}% "
            f"forward vs {100 * shares['reverse_share_ge_05']:.1f}% reversed")
    write_atomic(out / 'run_done.json', dict(lines=[n for n, _ in lines], model=model,
                                             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))


def model_rows(name, model, src):
    """A line's two catalog rows for a model's maps (the annotator lists group 'models' beside the base)."""
    sha, label = model['sha256'], model['label']
    mid, rid = model_ids(sha)
    return [dict(id=mid, file=f'{name}_{mid}.tif', group='models', label=label, source=src, scale='ink9um',
                 checkpoint_sha256=sha),
            dict(id=rid, file=f'{name}_{rid}.tif', group='models', label=f'{label}, layer order reversed (control)',
                 source=src, scale='ink9um', checkpoint_sha256=sha)]


def stage_run(scroll, names=None, model=None):
    """On the worker: basemaps (or a model's maps), then the new files of each line into the pull folder."""
    import readerv2_annotate as RA
    ws = RA.ws_dir()
    sha = RA.base_spec(scroll)['sha256']
    # this mirror's workspace.json: the batch's lines it lacks (prep pushed their entries), and absolute SPICYBOY region
    # folders -> this mirror's (basemaps finds regions by them); a worker-only file, never pulled back
    wj = read(ws / 'workspace.json')
    added = merge_entries(wj, [e for f in sorted((pull_dir(scroll, model) / '_entries').glob('entries_*.json'))
                               for e in read(f)], names)
    moved = 0
    for r in wj.get('regions', []):
        loc = local_dir(ws, r['dir'])
        if str(loc) != str(ws / r['dir']):
            r['dir'] = str(loc)
            moved += 1
    if moved or added:
        write_atomic(ws / 'workspace.json', wj)
        log(f'this mirror\'s workspace.json: {added} lines added, {moved} region folders mapped onto {ROOT}')
    lines = regions_of(ws, scroll, names)
    found = {n for n, _ in lines}
    if names and found != set(names):
        raise SystemExit(f'{scroll}: regions not in this mirror: {sorted(set(names) - found)}')
    if not lines:                                  # never an empty --only: basemaps would take every region
        raise SystemExit(f'{scroll}: no region to re-ink')
    if model:
        log(f"{scroll}: {model['label']} maps for {len(lines)} lines ({model['checkpoint']})")
        return stage_model_maps(ws, lines, model, pull_dir(scroll, model))
    argv = [sys.executable, '-u', str(HERE / 'readerv2_annotate.py'), 'basemaps', '--scroll', scroll, '--only'] + \
        [n for n, _ in lines]
    log(f'{scroll}: basemaps for {len(lines)} lines with {RA.base_spec(scroll).get("label")}')
    subprocess.run(argv, cwd=ROOT, check=True)
    out = ROOT / PULL / scroll
    for name, d in lines:
        info = read(d / 'region.json')
        if (info.get('checks') or {}).get('base_sha256') != sha:
            raise SystemExit(f'{name}: basemaps left no base by {sha[:12]}')
        dst = out / name
        for f in new_files(name, sha) + ['region.json', 'maps/catalog.json']:
            src = d / f
            if not src.exists():
                if f.startswith('maps/') and 'reverse' in f:
                    continue                           # no reverse control (e.g. a base from the ink run)
                raise SystemExit(f'{name}: {f} missing after basemaps')
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            tmp = dst / (f + '.part')
            with open(src, 'rb') as a, open(tmp, 'wb') as b:
                while True:
                    blk = a.read(1 << 24)
                    if not blk:
                        break
                    b.write(blk)
            os.replace(tmp, dst / f)
        log(f'{name}: staged for the pull')
    write_atomic(out / 'run_done.json', dict(lines=[n for n, _ in lines], sha256=sha,
                                             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))


# ------------------------------------------------------------------------------------------------------- post
def merge_line(d, staged, rec, sha, name):
    """Move one pulled line into its workspace folder: refuse on a concurrent change; merge checks and catalog."""
    if sha_file(d / 'region.json') != rec['region_sha'] or sha_file(d / 'maps' / 'catalog.json') != rec['catalog_sha']:
        return f'{name}: region.json or catalog.json changed since prep -- NOT merged (re-run prep + run for it)'
    if (d / 'base_prob.npy').exists():
        return f'{name}: a base_prob.npy is present (not retired?) -- NOT merged'
    got = read(staged / 'region.json')
    if (got.get('checks') or {}).get('base_sha256') != sha:
        return f'{name}: the pulled base is not {sha[:12]} -- NOT merged'
    info = read(d / 'region.json')
    info.setdefault('checks', {})
    for k in CHECK_KEYS_FROM_WORKER:
        if k in got.get('checks', {}):
            info['checks'][k] = got['checks'][k]
    cat = read(d / 'maps' / 'catalog.json')
    have = {c.get('id') for c in cat}
    add = [c for c in read(staged / 'maps' / 'catalog.json') if c.get('id') not in have]
    for f in new_files(name, sha):
        src = staged / f
        if src.exists():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, d / f)
    if add:
        write_atomic(d / 'maps' / 'catalog.json', cat + add)
    write_atomic(d / 'region.json', info)
    return None


def prep_records(rec_dir):
    """Every prep batch's line records, oldest first, later batches winning a line they share (a model batch's
    folder holds that model's records only)."""
    recs = sorted(rec_dir.glob('prep_*.json')) + ([rec_dir / 'prep.json'] if (rec_dir / 'prep.json').exists() else [])
    lines, base, model = {}, None, None
    for r in sorted(recs, key=lambda q: q.stat().st_mtime):
        d = read(r)
        base = base or d['base']
        if d['base']['sha256'] != base['sha256']:
            raise SystemExit(f'{r}: a prep batch for another base ({d["base"]["sha256"][:12]})')
        if d.get('model'):
            model = model or d['model']
            if d['model']['sha256'] != model['sha256']:
                raise SystemExit(f'{r}: a prep batch for another model ({d["model"]["sha256"][:12]})')
        lines.update(d['lines'])
    return dict(base=base, model=model, lines=lines)


def merge_model_line(d, staged, rec, model, name):
    """Move one pulled model-map line into its workspace folder: refuse on a concurrent change; the maps and the
    catalog rows come in, nothing of the base is touched."""
    if sha_file(d / 'region.json') != rec['region_sha'] or sha_file(d / 'maps' / 'catalog.json') != rec['catalog_sha']:
        return f'{name}: region.json or catalog.json changed since prep -- NOT merged (re-run prep + run for it)'
    sha = model['sha256']
    files = model_files(name, sha)
    if not all((staged / f).exists() for f in files):
        return f'{name}: pulled maps incomplete -- NOT merged'
    mid, rid = model_ids(sha)
    cat = read(d / 'maps' / 'catalog.json')
    rows = [c for c in read(staged / 'maps' / 'catalog.json') if c.get('id') in (mid, rid)]
    if len(rows) != 2:
        return f'{name}: the pulled catalog lacks the model rows -- NOT merged'
    for f in files:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged / f, d / f)
    write_atomic(d / 'maps' / 'catalog.json', [c for c in cat if c.get('id') not in (mid, rid)] + rows)
    return None


def stage_post(scroll, names=None, model=None):
    import readerv2_annotate as RA
    ws = RA.ws_dir()
    sha = RA.base_spec(scroll)['sha256']
    rec_dir = pull_dir(scroll, model)
    prep = prep_records(rec_dir)
    if not model and prep['base']['sha256'] != sha:
        raise SystemExit(f'{scroll}: the configured base changed since prep ({prep["base"]["sha256"][:12]} -> {sha[:12]})')
    if model and (not prep.get('model') or prep['model']['sha256'] != model['sha256']):
        raise SystemExit(f"{scroll}: the prep records are not {model['label']}'s ({model['sha256'][:12]})")
    done, problems = [], []
    for name, d in regions_of(ws, scroll, names):
        if name not in prep['lines']:
            continue
        staged = rec_dir / name
        if not (staged / 'maps' / 'catalog.json' if model else staged / 'region.json').exists():
            problems.append(f'{name}: nothing pulled')
            continue
        err = (merge_model_line(d, staged, prep['lines'][name], model, name) if model
               else merge_line(d, staged, prep['lines'][name], sha, name))
        (problems if err else done).append(err or name)
    write_atomic(rec_dir / 'post.json', dict(done=done, problems=problems, sha256=sha, model=model,
                                             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    log(f'{scroll}: merged {len(done)} lines; {len(problems)} problems' + (': ' + '; '.join(problems) if problems else ''))
    sheet_audit(scroll)
    return done, problems


def sheet_audit(scroll):
    """Rebuild the sheet records (scripts/ink/sheet_record.py) and print the audit of every sheet of SCROLL: a served
    line left off the configured base is said here, at the post that should have covered it (the PHerc1218 tile-cut
    sheet sat 15 h without a base while the re-ink read complete). Never raises: the merge is done."""
    try:
        import sheet_record as SR
        recs = [r for r in SR.build() if r.get('scroll') == scroll]
        for r in recs:
            flags = [f for f in SR.audit(r) if f['level'] in ('error', 'warn')]
            for f in flags:
                log(f"sheet {r['sheet']}: {f['level'].upper()} {f['code']}: {f['text']}")
            if not flags:
                log(f"sheet {r['sheet']}: every served line on the configured base")
        return recs
    except Exception as e:                          # noqa: BLE001 (the records are a report, not the deliverable)
        log(f'{scroll}: sheet records not refreshed: {e}')
        return []


def stage_fixnan(scroll, names=None):
    """Region records holding NaN / Infinity -> strict JSON, each written only if unchanged since read."""
    import readerv2_annotate as RA
    ws = RA.ws_dir()
    fixed = []
    for name, d in regions_of(ws, scroll, names):
        f = d / 'region.json'
        raw = f.read_text(encoding='utf-8')
        info = json.loads(raw)
        if json_clean(info) == json.loads(json.dumps(json_clean(info))) and 'NaN' not in raw and 'Infinity' not in raw:
            continue
        before = sha_file(f)
        tmp = f.with_name(f.name + '.reink.tmp')
        tmp.write_text(json.dumps(json_clean(info), indent=1, allow_nan=False), encoding='utf-8')
        if sha_file(f) != before:                    # changed under us: leave it for the next pass
            tmp.unlink()
            log(f'{name}: changed while fixing -- skipped')
            continue
        os.replace(tmp, f)
        fixed.append(name)
    log(f'{scroll}: {len(fixed)} region records rewritten as strict JSON' + (f': {", ".join(fixed)}' if fixed else ''))
    return fixed


# ------------------------------------------------------------------------------------------------------- queue
STAGES = ('chunks', 'prep', 'run', 'post')
RUN_MARK = ' re-ink on worker: '


def base_label(scroll):
    """The short label of the scroll's configured base ('main_p30m' from 'main_p30m (SGD, 30 M samples)'); 'base'
    when the config cannot be read (the hermetic selftest, a scroll without a workspace)."""
    try:
        import readerv2_annotate as RA
        lab = str(RA.base_spec(scroll).get('label') or '').split()
        return lab[0] if lab else 'base'
    except Exception:                                         # noqa: BLE001 -- a name, never a reason to fail a queue
        return 'base'
LIVE = ('queued', 'held', 'running')


def reink_slot(machine):
    return machine + '_reink'


def holds_slot(job):
    """The job claims the worker_reink slot (resources.slots)."""
    resources = job.get('resources') or {}
    return reink_slot(resources.get('machine', '')) in (resources.get('slots') or [])


def live_worker_runs(jobs):
    """The ids of LEGACY re-ink worker runs still waiting or running: runs named with RUN_MARK that do not hold the
    worker_reink slot (submitted before 2026-10-16). A new batch's run waits for the newest of them. Runs that hold the
    slot need no chain: the orchestrator runs one slot holder at a time however the previous one ended (vesuvius-c-55;
    the old hard `after` let a failed run block every later batch). Give FULL job records: a row without resources
    counts as legacy (the safe side)."""
    return sorted(int(j['id']) for j in jobs if j.get('state') in LIVE and any(mark in (j.get('name') or '') for mark in (RUN_MARK, ' re-ink on the worker: '))
                  and not holds_slot(j))


def names_by_prefix(ws, scroll, prefix, base_sha=None):
    """The workspace's SCROLL regions whose names start with prefix, in workspace order; never a *_history_* snapshot
    (it keeps an earlier state on purpose), nor (given base_sha) a line whose base that checkpoint already made."""
    out = []
    for r in read(ws / 'workspace.json').get('regions', []):
        if r.get('scroll') != scroll or not r['name'].startswith(prefix) or '_history_' in r['name']:
            continue
        if base_sha:
            f = local_dir(ws, r['dir']) / 'region.json'
            if f.exists() and (read(f).get('checks') or {}).get('base_sha256') == base_sha:
                continue
        out.append(r['name'])
    return out


def reink_jobs(scroll, tag, names, model=None, run=None):
    """One batch's four orchestrator jobs, in order. 'after_index' names the earlier jobs of the batch a job waits for
    (queue_batch turns them into ids); the worker run's pull brings the staged outputs back before post may start. A
    model batch's prep / run / post carry --model after the names (busy_lines stops at the option). The worker run claims
    the worker_reink slot. With run (a load_run() dict) the names, submit keys and meta follow run.json v1 (section 7 of
    docs/run-source-of-truth.md): "<id> base_maps <label>: ...", "<id>:base_maps:r<rev>.a<attempt>:<part>"."""
    py, me, n = str(VENV_PY), 'scripts/ink/worker_reink.py', len(names)
    machine = run_worker(run) if run else TE.ssh_worker()
    if not machine:
        raise ValueError('The run must select a configured SSH worker for base_maps')
    env = {'SCROLLFIESTA_WORKER': machine, 'CUDA_VISIBLE_DEVICES': '-1'}
    local = dict(mem_gb=1, threads=1, gpu='none')
    pd = pull_dir(scroll, model)
    stop = str(pd / f'STOP_{tag}')
    lbl = model['label'] if model else base_label(scroll)
    what = f"{lbl} maps" if model else f'{lbl} re-ink'
    opt = ['--model', f"{model['label']}={model['checkpoint']}"] if model else []
    prep_what = 'push the small files' if model else 'retire the old base here, push the small files'
    jobs = [dict(name=f'{what} {scroll} {tag}: push the sheet chunks to {machine} ({n} lines)',
                 argv=[py, '-u', me, 'chunks', scroll] + names, env=env, resources=local, priority=6, after_index=[]),
            dict(name=f'{what} {scroll} {tag}: prep ({n} lines: {prep_what})',
                 argv=[py, '-u', me, 'prep', scroll] + names + opt, env=env, resources=local, priority=6, after_index=[0]),
            dict(name=f'{lbl}{RUN_MARK}{scroll} ({n} lines, {tag})',
                 argv=[py, '-u', 'scripts/orchestrator/remote_job.py', '--machine', machine, '--name', f'reink_{tag}',
                       '--stop-file', stop, '--pull', repo_relative(str(pd)), '--', '{python}', '-u', me, 'run', scroll]
                      + names + opt,
                 env={}, resources=dict(machine=machine, mem_gb=0.25, slots=[reink_slot(machine)]),
                 priority=7, stop_file=stop, after_index=[1]),
            dict(name=f'{what} {scroll} {tag}: post ({n} lines: merge the pulled maps into the workspace)',
                 argv=[py, '-u', me, 'post', scroll] + names + opt, env=env, resources=local, priority=6, after_index=[2])]
    key = f"tm3r_reink:{scroll}:{tag}:" + (f"{model['label']}:" if model else '')
    for stage, j in zip(STAGES, jobs):
        j.update(owner='ink-model', cwd=str(ROOT), tags=['tm3r_reink'], submit_key=key + stage)
    if run:
        what_ = {'chunks': f'push the sheet chunks to {machine} ({n} lines)',
                 'prep': f'prep ({n} lines: {prep_what})', 'run': f'run on {machine} ({n} lines)',
                 'post': f'post ({n} lines: merge the pulled maps into the workspace)'}
        for stage, j in zip(STAGES, jobs):
            j['name'] = f"{run['id']} base_maps {run['base']['label']}: {what_[stage]}"
            j['submit_key'] = f"{run['id']}:base_maps:r{run['rev']}.a{run['attempt']}:{stage}"
            j['meta'] = dict(run=run['id'], stage='base_maps', rev=run['rev'], attempt=run['attempt'], part=stage)
            j['tags'] = ['tm3r_reink', f"run:{run['id']}"]
    return jobs


def orch_post(job):
    """Submit one job; a busy scheduler (503) is retried -- a submit with a submit_key is safe to repeat."""
    import urllib.error
    import urllib.request
    for _ in range(40):
        try:
            req = urllib.request.Request(ORCH_URL + '/api/jobs', data=json.dumps(job).encode(), method='POST',
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return int(json.loads(r.read().decode())['id'])
        except urllib.error.HTTPError as e:
            if e.code != 503:
                raise SystemExit(f'{job["name"]}: the orchestrator refused ({e.code}): {e.read().decode()[:300]}')
        time.sleep(15)
    raise SystemExit(f'{job["name"]}: the orchestrator stayed busy')


def busy_lines(jobs, scroll):
    """The lines that live re-ink jobs of SCROLL name (full job records, with argv): a second batch must not queue them,
    whatever its TAG -- its prep would retire the first batch's fresh base (vesuvius-c-7d's condition for lead_intake)."""
    out = set()
    for j in jobs:
        argv = j.get('argv') or []
        if j.get('state') not in LIVE or 'scripts/ink/worker_reink.py' not in argv:
            continue
        i = argv.index('scripts/ink/worker_reink.py')
        if len(argv) > i + 2 and argv[i + 1] in STAGES and argv[i + 2] == scroll:
            for x in argv[i + 3:]:
                if x.startswith('--'):
                    break                                 # a model batch's --model LABEL=PATH follows the names
                out.add(x)
    return out


def orch_get(path):
    import urllib.request
    with urllib.request.urlopen(ORCH_URL + path, timeout=30) as r:
        return json.loads(r.read().decode())


def queue_batch(scroll, tag, names, after=(), submit=orch_post, live=None, busy=None, model=None, run=None, ledger=True):
    """Submit a batch's four jobs; the first also waits for after, the worker run for the newest live re-ink run (live:
    their ids), and lines a live re-ink job already names are left out (busy; both looked up when None). Returns the
    four ids in stage order, or [] when every line is already being made."""
    if not names:
        raise SystemExit(f'{scroll} {tag}: no line to re-ink')
    if live is None or busy is None:
        listing = orch_get('/api/jobs?tag=tm3r_reink&limit=500')
        recs = []                                   # full records: the slot test needs resources, busy needs argv
        for j in listing:
            if j.get('state') in LIVE:
                r = orch_get(f"/api/jobs/{j['id']}")
                recs.append(r.get('job', r))
        live = live_worker_runs(recs) if live is None else live
        busy = busy_lines(recs, scroll) if busy is None else busy
    skipped = [n for n in names if n in busy]
    names = [n for n in names if n not in busy]
    if skipped:
        log(f'{scroll} {tag}: {len(skipped)} lines already in a live re-ink batch, left out: {", ".join(skipped)}')
    if not names:
        log(f'{scroll} {tag}: nothing to queue')
        return []
    ids = []
    for stage, j in zip(STAGES, reink_jobs(scroll, tag, list(names), model, run)):
        j['after'] = [ids[k] for k in j.pop('after_index')] + ([] if ids else [int(x) for x in after])
        if stage == 'run' and live:
            j['after'].append(max(live))           # a legacy (slot-less) run still on the worker
        ids.append(submit(j))
    log(f'{scroll} {tag}: {len(names)} lines queued: ' + ' -> '.join(f'{s_} {i}' for s_, i in zip(STAGES, ids)))
    if run and ledger:                          # a dry run records nothing
        write_run_ledger(run, names, dict(zip(STAGES, ids)))
    return ids


# ------------------------------------------------------------------------------------------- run.json v1 (--run)
RUN_SCHEMA = 'vesuvius.run/1'


def load_run(path, attempt=1):
    """run.json v1 (docs/run-source-of-truth.md section 7) -> dict(id, rev, attempt, scroll, prefix, run_dir, base,
    base_maps_on, path). The run's stage named 'base_maps' names its model key ('model', default 'ink_base') and its
    placement ('on'); base = models[that key]: {label, path, sha256} or an ensemble {label, sha256, members}."""
    p = Path(path)
    r = read(p)
    if r.get('schema') != RUN_SCHEMA:
        raise SystemExit(f'{p}: schema {r.get("schema")!r}, want {RUN_SCHEMA!r}')
    try:
        st = next((x for x in (r.get('stages') or []) if x.get('name') == 'base_maps'), None)
        key = (st or {}).get('model') or 'ink_base'
        base = r['models'][key]
        out = dict(id=str(r['id']), rev=int(r['rev']), attempt=int(attempt), scroll=str(r['subject']['scroll']),
                   prefix=str(r['subject']['annotator_prefix']), run_dir=Path(r['roots']['run']),
                   base=dict(base), base_maps_on=(st or {}).get('on') if st else None, has_base_maps=st is not None,
                   path=p)
    except (KeyError, TypeError, ValueError) as e:
        raise SystemExit(f'{p}: run.json v1 field missing or malformed: {e!r}')
    if not out['base'].get('label') or not out['base'].get('sha256'):
        raise SystemExit(f'{p}: models.ink_base needs label and sha256')
    if out['attempt'] < 1:
        raise SystemExit(f'{p}: attempt must be >= 1')
    return out


def run_worker(run):
    placement = (run.get('base_maps_on') or '').removeprefix('ssh:')
    workers = TE.remote_machines()
    if placement in workers:
        return placement
    names = [name for name, settings in workers.items() if settings.get('slot') == placement]
    return names[0] if len(names) == 1 else None


def gpu_batch_placement(run):
    if not run.get('has_base_maps'):
        return False, f"{run['id']} r{run['rev']}: the spec has no base_maps stage"
    if not run_worker(run):
        return False, f"{run['id']} r{run['rev']}: base_maps runs on {run.get('base_maps_on')} per the spec"
    return True, ''


def run_base_check(run, configured_sha):
    """The base path makes the annotator's configured base (readerv2_annotate.json), so the run's ink_base must be
    that checkpoint; an ensemble base is not makeable by the base path yet. Returns the base sha or exits."""
    b = run['base']
    if b.get('members'):
        raise SystemExit(f"{run['id']} r{run['rev']}: models.ink_base {b['label']} is an ensemble; the base path makes one "
                         f"checkpoint (readerv2_annotate basemaps). Queue it as a model batch (--model) or change the base.")
    if b['sha256'] != configured_sha:
        raise SystemExit(f"{run['id']} r{run['rev']}: models.ink_base {b['label']} ({b['sha256'][:12]}) is not the annotator's "
                         f"configured base for {run['scroll']} ({configured_sha[:12]}); revise the run or the annotator config "
                         f"first -- one truth.")
    return b['sha256']


def write_run_ledger(run, names, ids):
    """<roots.run>/stages/base_maps/<id>_r<rev>.a<attempt>.json: what this batch was asked to make (never per-line
    truth -- region.json checks.base_sha256 is that)."""
    d = Path(run['run_dir']) / 'stages' / 'base_maps'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{run['id']}_r{run['rev']}.a{run['attempt']}.json"
    write_atomic(f, dict(run=run['id'], rev=run['rev'], attempt=run['attempt'], stage='base_maps',
                         model={k: run['base'][k] for k in ('label', 'sha256', 'path', 'members') if k in run['base']},
                         lines=list(names), jobs=ids, tool='scripts/ink/worker_reink.py queue --run',
                         utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    log(f"{run['id']}: ledger {f}")
    return f


# ---------------------------------------------------------------------------------------------------- selftest
def selftest():
    from unittest.mock import patch
    with (patch.object(TE, 'remote_machines', return_value={'lab': {'slot': 'lab_gpu'}}),
          patch.dict(os.environ, {'ORCH_MACHINE': '', 'SCROLLFIESTA_WORKER': 'lab'})):
        _selftest()


def _selftest():
    import selftest_scratch as SS
    ok = 0
    assert repo_relative(str(ROOT / 'output' / 'a')) == 'output/a'
    assert repo_relative('output/a/b') == 'output/a/b'
    with SS.scratch('worker_reink_sizes') as zs:
        (zs / '0').mkdir()
        for name, n in (('0.1.2', 5), ('0.1.3', 7)):
            (zs / name).write_bytes(b'x' * n)
        (zs / '0' / '7').write_bytes(b'x' * 3)
        assert local_sizes(zs, {'0.1.2', '0.1.3', '0.1.4', '0/7', '0/8', '9/9'}) == {'0.1.2': 5, '0.1.3': 7, '0/7': 3}
    meta = dict(shape=[21, 1000, 5000], chunks=[21, 128, 128], dimension_separator='/')
    info = dict(fragments=[dict(crop=[0, 0, 300, 200], source=[1000, 100]),
                           dict(crop=[300, 0, 400, 200], source=[4900, 900])])
    k = chunk_keys(info, meta)
    # fragment 1: y 0..428 (rows 0-3), x 872..1428 (cols 6-11); fragment 2: y 772..1000 (rows 6-7), x 4772..5000 (37-39)
    assert k == {f'0/{y}/{x}' for y in range(0, 4) for x in range(6, 12)} | \
        {f'0/{y}/{x}' for y in range(6, 8) for x in range(37, 40)}, sorted(k)
    ok += 1
    with SS.scratch('worker_reink') as root:
        d, staged = root / 'ws' / 'regions' / 'L1', root / 'pull' / 'L1'
        for p in (d / 'maps', d / 'ft_maps', staged / 'maps', staged / 'ft_maps'):
            p.mkdir(parents=True, exist_ok=True)
        sha = 'a' * 64
        write_atomic(d / 'region.json', dict(name='L1', zarr='D:\\work\\vesuvius-c\\x.zarr', checks={'other': 1}))
        write_atomic(d / 'maps' / 'catalog.json', [dict(id='base', file='L1_base.tif')])
        rec = dict(region_sha=sha_file(d / 'region.json'), catalog_sha=sha_file(d / 'maps' / 'catalog.json'))
        write_atomic(staged / 'region.json', dict(name='L1', zarr='x.zarr', checks={'base_sha256': sha, 'other': 2,
                                                                                    'reverse_share_ge_05': .1}))
        write_atomic(staged / 'maps' / 'catalog.json', [dict(id='base', file='L1_base.tif'),
                                                         dict(id=f'base_reverse_{sha[:12]}', file='r.tif')])
        files = ['base_prob.npy', 'ft_maps/L1_k+00_base_readerv2bq.tif', f'maps/L1_base_reverse_{sha[:12]}.tif']
        for f in files:
            (staged / f).write_bytes(b'new')
        import types
        global new_files
        orig = new_files
        new_files = lambda name, s: files                 # noqa: E731 (the selftest's fixed names)
        try:
            # a concurrent change is refused
            write_atomic(d / 'region.json', dict(name='L1', zarr='D:\\work\\vesuvius-c\\x.zarr', checks={'other': 9}))
            assert 'changed since prep' in merge_line(d, staged, rec, sha, 'L1')
            write_atomic(d / 'region.json', dict(name='L1', zarr='D:\\work\\vesuvius-c\\x.zarr', checks={'other': 1}))
            rec['region_sha'] = sha_file(d / 'region.json')
            assert merge_line(d, staged, rec, sha, 'L1') is None
        finally:
            new_files = orig
        info = read(d / 'region.json')
        assert info['zarr'] == 'D:\\work\\vesuvius-c\\x.zarr'                      # never rewritten here
        assert info['checks'] == {'other': 1, 'base_sha256': sha, 'reverse_share_ge_05': .1}
        assert [c['id'] for c in read(d / 'maps' / 'catalog.json')] == ['base', f'base_reverse_{sha[:12]}']
        assert all((d / f).read_bytes() == b'new' for f in files) and not (staged / 'base_prob.npy').exists()
        # a second merge refuses: the line now has a base
        rec2 = dict(region_sha=sha_file(d / 'region.json'), catalog_sha=sha_file(d / 'maps' / 'catalog.json'))
        assert 'present' in merge_line(d, staged, rec2, sha, 'L1')
    ok += 1
    # queue: the prefix takes the scroll's lines but never a history snapshot or another scroll's line; the four jobs
    # chain chunks -> prep -> run -> post, the worker run pulls the scroll's folder, the keys are unique per batch
    with SS.scratch('worker_reink_queue') as root:
        regs = [dict(name=n, scroll=s, dir=f'regions/{n}') for n, s in (
            ('S1c21_line01', 'S1'), ('S1c21_line01_history_ab12', 'S1'), ('S1c21_line01_cu20261013T000000Z_aa', 'S1'),
            ('S1c21_line02', 'S2'), ('S1c22_line01', 'S1'), ('S1c21_line03', 'S1'))]
        write_atomic(root / 'workspace.json', dict(regions=regs))
        (root / 'regions' / 'S1c21_line03').mkdir(parents=True)
        write_atomic(root / 'regions' / 'S1c21_line03' / 'region.json', dict(checks=dict(base_sha256='f' * 64)))
        assert names_by_prefix(root, 'S1', 'S1c21_line')[-1] == 'S1c21_line03'
        names = names_by_prefix(root, 'S1', 'S1c21_line', base_sha='f' * 64)     # line03 already has that base
        assert names == ['S1c21_line01', 'S1c21_line01_cu20261013T000000Z_aa'], names
        sent = []

        def fake(job):
            sent.append(job)
            return 900 + len(sent)
        ids = queue_batch('S1', 't1', names, after=[77], submit=fake, live=[], busy=set())     # hermetic: no orchestrator
        assert ids == [901, 902, 903, 904]
        assert [j['argv'][j['argv'].index('scripts/ink/worker_reink.py') + 1] for j in sent] == list(STAGES)
        assert [j['after'] for j in sent] == [[77], [901], [902], [903]]
        # one re-ink run on the worker at a time: a batch's run waits for the newest live one (and only its run does)
        listing = [dict(id=40, state='running', name='main_p30m' + RUN_MARK + 'S0 (3 lines, a)'),
                   dict(id=41, state='queued', name='TM3R re-ink on the worker: S0 (2 lines, b)'),      # an earlier job's name
                   dict(id=42, state='failed', name='main_p30m' + RUN_MARK + 'S0 (1 lines, c)'),
                   dict(id=43, state='queued', name='main_p30m re-ink S0 b: post (2 lines)')]
        assert live_worker_runs(listing) == [40, 41]
        # a run that holds the worker_reink slot is not chained after (the slot keeps one re-ink at a time)
        held = listing + [dict(id=44, state='queued', name='main_p30m' + RUN_MARK + 'S0 (1 lines, d)',
                               resources=dict(machine='lab', mem_gb=0.25, slots=[reink_slot('lab')]))]
        assert live_worker_runs(held) == [40, 41] and holds_slot(held[-1]) and not holds_slot(listing[0])
        sent2 = []
        queue_batch('S1', 't3', names, submit=lambda j: sent2.append(j) or 950 + len(sent2), live=live_worker_runs(listing),
                    busy=set())
        assert [j['after'] for j in sent2] == [[], [951], [952, 41], [953]] and RUN_MARK in sent2[2]['name']
        lbl_ = base_label('S1')                                    # the configured default base's label, or 'base'
        assert sent2[2]['name'].startswith(lbl_ + RUN_MARK) and sent2[1]['name'].startswith(f'{lbl_} re-ink S1 t3: prep')
        assert 'TM3R' not in json.dumps(sent2) or lbl_ == 'TM3R'   # no fixed base name anywhere in a batch
        assert all(j['argv'][-2:] == names for j in sent) and not any('after_index' in j for j in sent)
        remote_job = sent[2]
        assert remote_job['resources']['machine'] == 'lab' and remote_job['argv'][remote_job['argv'].index('--pull') + 1] == f'{PULL}/S1'
        assert remote_job['resources'].get('slots') == [reink_slot('lab')] and not any(holds_slot(j) for j in sent if j is not remote_job)
        # run.json v1 (--run): names / keys / meta from the run; the ledger lands under roots.run; refusals
        rdir = root / 'run_x'
        good = dict(schema=RUN_SCHEMA, id='box_x', rev=3, roots=dict(repo=str(ROOT), run=str(rdir)),
                    subject=dict(scroll='S1', annotator_prefix='S1c21_x', sheet='S1_c21_x'),
                    models=dict(ink_base=dict(label='main_p30m', path='output/m.pth', sha256='ab' * 32)),
                    stages=[dict(name='intake', on='spicyboy'), dict(name='base_maps', model='ink_base', on='lab_gpu')],
                    revisions=[])
        write_atomic(root / 'run.json', good)
        run_ = load_run(root / 'run.json', 2)
        assert run_['id'] == 'box_x' and run_['rev'] == 3 and run_['attempt'] == 2 and run_['prefix'] == 'S1c21_x'
        assert gpu_batch_placement(run_) == (True, '')
        for stg, want in (([dict(name='base_maps', model='ink_base', on='spicyboy_cards')], 'runs on spicyboy_cards'),
                          ([dict(name='intake', on='spicyboy')], 'no base_maps stage')):
            write_atomic(root / 'run_p.json', dict(good, stages=stg))
            ok_, why_ = gpu_batch_placement(load_run(root / 'run_p.json'))
            assert not ok_ and want in why_, why_
        write_atomic(root / 'run_m.json', dict(good, models=dict(good['models'], other=dict(label='o', sha256='cd' * 32)),
                                               stages=[dict(name='base_maps', model='other', on='lab_gpu')]))
        assert load_run(root / 'run_m.json')['base']['label'] == 'o'          # the stage's model key is followed
        assert run_base_check(run_, 'ab' * 32) == 'ab' * 32
        for bad_sha, bad_base in (('cd' * 32, None), ('ab' * 32, dict(label='pp', sha256='ef' * 32, members=[]))):
            r2 = dict(run_, base=bad_base) if bad_base else run_
            if bad_base:
                r2['base']['members'] = [dict(path='a', sha256='1' * 64, weight=0.5)]
            try:
                run_base_check(r2, bad_sha)
                raise AssertionError('a mismatched or ensemble base was accepted')
            except SystemExit:
                pass
        for broken in (dict(good, schema='vesuvius.run/0'), {k: v for k, v in good.items() if k != 'subject'}):
            write_atomic(root / 'run_bad.json', broken)
            try:
                load_run(root / 'run_bad.json')
                raise AssertionError(f'a broken run.json was accepted: {list(broken)}')
            except SystemExit:
                pass
        sent5 = []
        ids5 = queue_batch('S1', 'box_x_r3a2', ['S1c21_x_line01'], submit=lambda j: sent5.append(j) or 980 + len(sent5),
                           live=[], busy=set(), run=run_)
        assert ids5 == [981, 982, 983, 984] and [j['after'] for j in sent5] == [[], [981], [982], [983]]
        assert [j['submit_key'] for j in sent5] == [f'box_x:base_maps:r3.a2:{s_}' for s_ in STAGES]
        assert all(j['name'].startswith('box_x base_maps main_p30m: ') for j in sent5)
        assert all(j['meta'] == dict(run='box_x', stage='base_maps', rev=3, attempt=2, part=s_) for j, s_ in zip(sent5, STAGES))
        assert sent5[2]['resources']['slots'] == [reink_slot('lab')] and 'run:box_x' in sent5[0]['tags']
        led = read(rdir / 'stages' / 'base_maps' / 'box_x_r3.a2.json')
        assert led['lines'] == ['S1c21_x_line01'] and led['jobs'] == dict(zip(STAGES, ids5)) and led['model']['label'] == 'main_p30m'
        assert all(j['resources'].get('gpu') == 'none' for j in sent if j is not remote_job)
        assert len({j['submit_key'] for j in sent}) == 4 and all(':S1:t1:' in j['submit_key'] for j in sent)
        try:
            queue_batch('S1', 't2', [], submit=fake)
            raise AssertionError('an empty batch was queued')
        except SystemExit:
            pass
        # the mirror's workspace.json gains a new sheet's lines (only the batch's), never loses or rewrites one
        wj = dict(regions=[dict(name='A', dir='regions/A')])
        ents = [dict(name='A', dir='other'), dict(name='B', dir='regions/B'), dict(name='C', dir='regions/C')]
        assert merge_entries(wj, ents, ['A', 'B']) == 1
        assert [(r['name'], r['dir']) for r in wj['regions']] == [('A', 'regions/A'), ('B', 'regions/B')]
        assert merge_entries(wj, [dict(name='B', dir='x')]) == 0 and merge_entries(dict(), ents) == 3
        # strict JSON: NaN / Infinity -> null everywhere this tool writes
        write_atomic(root / 'nan.json', dict(checks=dict(p=float('nan'), q=[1.0, float('inf')], r=.5)))
        got = json.loads((root / 'nan.json').read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert got == dict(checks=dict(p=None, q=[1.0, None], r=.5)), got
        # per-line idempotence: lines a live re-ink job of the scroll names are left out, whatever the TAG
        recs = [dict(state='running', argv=['py', '-u', 'scripts/ink/worker_reink.py', 'chunks', 'S1', 'S1c21_line01']),
                dict(state='queued', argv=['py', 'scripts/orchestrator/remote_job.py', '--', '{python}', '-u',
                                           'scripts/ink/worker_reink.py', 'run', 'S1', 'S1c21_line09']),
                dict(state='succeeded', argv=['py', '-u', 'scripts/ink/worker_reink.py', 'post', 'S1', 'S1c21_line05']),
                dict(state='running', argv=['py', '-u', 'scripts/ink/worker_reink.py', 'post', 'S2', 'S1c21_line07'])]
        assert busy_lines(recs, 'S1') == {'S1c21_line01', 'S1c21_line09'}
        sent3 = []
        ids3 = queue_batch('S1', 't4', ['S1c21_line01', 'S1c21_line02'], submit=lambda j: sent3.append(j) or 960 + len(sent3),
                           live=[], busy=busy_lines(recs, 'S1'))
        assert ids3 == [961, 962, 963, 964] and all(j['argv'][-1:] == ['S1c21_line02'] for j in sent3)
        assert queue_batch('S1', 't5', ['S1c21_line01'], submit=lambda j: 1 / 0, live=[], busy={'S1c21_line01'}) == []
    ok += 1
    # --model: a model batch's jobs carry the option after the names, their own pull folder, keys and names with the
    # label; busy_lines still reads the names; the post merges the maps and catalog rows and touches nothing else
    with SS.scratch('worker_reink_model') as root:
        ck = root / 'm.pth'
        ck.write_bytes(b'weights')
        mdl = model_spec(f'r69={ck}')
        assert mdl['label'] == 'r69' and mdl['sha256'] == sha_file(ck) and model_ids(mdl['sha256'])[0] == f"model_{mdl['sha256'][:12]}"
        # an ensemble spec (2026-10-15): members with normalised weights, inkcx_accept's sha, round-trips through argv
        import hashlib
        import numpy as np
        ck2 = root / 'm2.pth'
        ck2.write_bytes(b'other')
        ens = model_spec(f'pt={ck}*3+{ck2}*1')
        assert [round(m['weight'], 6) for m in ens['members']] == [0.75, 0.25] and ens['sha256'] not in (mdl['sha256'], sha_file(ck2))
        assert model_spec(f'pt={ens["checkpoint"]}')['sha256'] == ens['sha256'] and '+' in ens['checkpoint']
        assert model_spec(f'eq={ck}+{ck2}')['sha256'] == hashlib.sha256('+'.join([sha_file(ck), sha_file(ck2)]).encode()).hexdigest()
        for bad in (f'pt={ck}*0+{ck2}', f'pt={ck}+{root / "none.pth"}'):
            try:
                model_spec(bad)
                raise AssertionError(bad)
            except SystemExit:
                pass

        class _RA:
            @staticmethod
            def predict_crop(n_, vol, fr, rect, dev, reverse=False):
                return np.full((2, 2), n_, np.float32)
        e_ = ensemble_crop([(0.2, 0.75), (0.6, 0.25)], _RA, None, None, None, None, False)
        assert e_.dtype == np.float32 and abs(float(e_[0, 0]) - 0.3) < 1e-6
        assert float(ensemble_crop([(0.2, 1.0)], _RA, None, None, None, None, False)[0, 0]) == np.float32(0.2)
        sent4 = []
        ids4 = queue_batch('S1', 'm1', ['S1c21_line01', 'S1c21_line02'], submit=lambda j: sent4.append(j) or 970 + len(sent4),
                           live=[], busy=set(), model=mdl)
        assert ids4 == [971, 972, 973, 974] and [j['after'] for j in sent4] == [[], [971], [972], [973]]
        assert sent4[0]['argv'][-2:] == ['S1c21_line01', 'S1c21_line02'] and '--model' not in sent4[0]['argv']
        for j in sent4[1:]:
            assert j['argv'][-2:] == ['--model', f"r69={mdl['checkpoint']}"] and 'S1c21_line02' in j['argv']
        assert all(':S1:m1:r69:' in j['submit_key'] for j in sent4) and sent4[2]['name'].startswith('r69' + RUN_MARK)
        assert sent4[1]['name'].startswith('r69 maps S1 m1: prep')
        assert sent4[2]['argv'][sent4[2]['argv'].index('--pull') + 1] == f'{PULL}/S1__r69'
        assert busy_lines([dict(state='running', argv=sent4[1]['argv'])], 'S1') == {'S1c21_line01', 'S1c21_line02'}
        d, staged = root / 'ws' / 'regions' / 'L2', root / 'pull' / 'L2'
        (d / 'maps').mkdir(parents=True)
        (staged / 'maps').mkdir(parents=True)
        write_atomic(d / 'region.json', dict(name='L2', checks={'base_sha256': 'b' * 64}))
        (d / 'base_prob.npy').write_bytes(b'base')
        write_atomic(d / 'maps' / 'catalog.json', [dict(id='base', file='L2_base.tif')])
        rec = dict(region_sha=sha_file(d / 'region.json'), catalog_sha=sha_file(d / 'maps' / 'catalog.json'))
        rows = model_rows('L2', mdl, 'test')
        write_atomic(staged / 'maps' / 'catalog.json', [dict(id='base', file='L2_base.tif')] + rows)
        for f in model_files('L2', mdl['sha256']):
            (staged / f).write_bytes(b'map')
        assert merge_model_line(d, staged, rec, mdl, 'L2') is None
        assert [c['id'] for c in read(d / 'maps' / 'catalog.json')] == ['base'] + [r['id'] for r in rows]
        assert all((d / f).read_bytes() == b'map' for f in model_files('L2', mdl['sha256']))
        assert (d / 'base_prob.npy').read_bytes() == b'base' and read(d / 'region.json')['checks'] == {'base_sha256': 'b' * 64}
        assert has_model_map(d, mdl['sha256']) and not has_model_map(d, 'c' * 64)
        rec2 = dict(region_sha=sha_file(d / 'region.json'), catalog_sha='0' * 64)
        assert 'changed since prep' in merge_model_line(d, staged, rec2, mdl, 'L2')
        # prep records of a model batch keep their model; a second model in the same folder is refused
        pdir = root / 'pull_m'
        pdir.mkdir()
        write_atomic(pdir / 'prep_1.json', dict(base=dict(sha256='b' * 64), model=mdl, lines={'L2': rec}))
        assert prep_records(pdir)['model']['sha256'] == mdl['sha256']
        write_atomic(pdir / 'prep_2.json', dict(base=dict(sha256='b' * 64), model=dict(mdl, sha256='c' * 64), lines={}))
        try:
            prep_records(pdir)
            raise AssertionError('two models in one pull folder were accepted')
        except SystemExit:
            pass
    ok += 1
    print(f'worker_reink selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    if '--machine' in a:
        i = a.index('--machine')
        if i + 1 == len(a):
            raise SystemExit('--machine requires a configured SSH worker name')
        os.environ['SCROLLFIESTA_WORKER'] = TE.ssh_worker(a[i + 1])
        del a[i:i + 2]
    cmd = a[0] if a else 'selftest'
    if cmd == 'selftest':
        selftest()
        return
    if cmd == 'queue' and '--run' in a:            # run.json v1 (2026-10-16): the run says the base and the lines
        if '--model' in a or '--prefix' in a:
            raise SystemExit('queue --run takes the base and the lines from the run; no --model / --prefix')
        run = load_run(a[a.index('--run') + 1], int(a[a.index('--attempt') + 1]) if '--attempt' in a else 1)
        ok_, why_ = gpu_batch_placement(run)
        if not ok_:
            log(why_)                                   # the spec places the stage elsewhere: write nothing
            return
        import readerv2_annotate as RA
        sha = run_base_check(run, RA.base_spec(run['scroll'])['sha256'])
        names = names_by_prefix(RA.ws_dir(), run['scroll'], run['prefix'] + '_line', sha)
        tag = f"{run['id']}_r{run['rev']}a{run['attempt']}"
        if not names:
            log(f"{run['id']} r{run['rev']}: nothing to queue (every {run['prefix']}_line* has the {run['base']['label']} base)")
            return
        after = [a[a.index('--after') + 1]] if '--after' in a else []
        if '--dry' in a:
            queue_batch(run['scroll'], tag, names, after, submit=lambda j: print(json.dumps(j, indent=1)) or 0, run=run,
                        live=[], busy=set(), ledger=False)
            return
        queue_batch(run['scroll'], tag, names, after, run=run)
        return
    model = model_spec(a[a.index('--model') + 1]) if '--model' in a else None
    if model and cmd == 'queue':
        import readerv2_annotate as RA
        if model['sha256'] == RA.base_spec(a[1])['sha256']:
            log(f"--model {model['label']} is the configured base of {a[1]}: the base path")
            model = None
    if cmd == 'queue':
        opts = {f: a[a.index(f) + 1] for f in ('--prefix', '--after', '--model') if f in a}
        skip = {i for f in opts for i in (a.index(f), a.index(f) + 1)} | \
            {i for i, x in enumerate(a) if x in ('--dry', '--missing')}
        pos = [x for i, x in enumerate(a[1:], 1) if i not in skip]
        scroll, tag, names = pos[0], pos[1], pos[2:]
        resolve = '--prefix' in opts or '--missing' in a
        if '--prefix' in opts:
            import readerv2_annotate as RA
            sha = RA.base_spec(scroll)['sha256']
            ws = RA.ws_dir()
            found = names_by_prefix(ws, scroll, opts['--prefix'], None if model else sha)
            if model:                                   # lines whose catalog holds the model's map are done
                dirs = dict(regions_of(ws, scroll, found))
                found = [n for n in found if n not in dirs or not has_model_map(dirs[n], model['sha256'])]
            names += [n for n in found if n not in names]
        if '--missing' in a:
            import sheet_record as SR
            for r in SR.build(write=False):
                if r.get('scroll') == scroll:
                    for f in SR.audit(r):
                        if f['code'] in ('no_base', 'stale_base'):
                            names += [n for n in f['lines'] if n not in names]
        if not names and resolve:
            log(f'{scroll} {tag}: nothing to queue (every line found is on the configured base)')
            return
        after = [opts['--after']] if '--after' in opts else []
        if '--dry' in a:
            queue_batch(scroll, tag, names, after, submit=lambda j: print(json.dumps(j, indent=1)) or 0, model=model)
            return
        queue_batch(scroll, tag, names, after, model=model)
        return
    pos = [x for i, x in enumerate(a[1:], 1) if x != '--model' and not (i > 1 and a[i - 1] == '--model')]
    scroll, names = pos[0], pos[1:] or None
    if cmd in ('chunks', 'fixnan'):
        out = {'chunks': stage_chunks, 'fixnan': stage_fixnan}[cmd](scroll, names)
    else:
        out = {'prep': stage_prep, 'run': stage_run, 'post': stage_post}[cmd](scroll, names, model=model)
    if cmd == 'post' and out[1]:
        raise SystemExit(2)                     # a line was not merged: post.json names it


if __name__ == '__main__':
    main()
