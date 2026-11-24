"""Repeat an annotation round: frozen labels -> train -> candidate figures -> every served strip.

    python/.venv/Scripts/python.exe scripts/ink/ink_refresh.py submit configs/ink/refresh_pherc0211.json
    python/.venv/Scripts/python.exe scripts/ink/ink_refresh.py resume <workspace>/finetune/rNN

Heavy stages are separate orchestrator jobs. A retry keeps the same snapshot and model.
Candidate figures are versioned reading previews; existing submission packages are untouched.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.request
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/first_letters'), str(ROOT / 'scripts/ink')]
from workspace_lock import locked, write_json_atomic as write
from pipeline_progress import Progress, now, report
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rp(path):
    return ROOT / path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def api(route, body=None):
    request = urllib.request.Request('http://127.0.0.1:8790/api/' + route,
                                    data=None if body is None else json.dumps(body).encode(),
                                    headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def served(entry, scroll):
    return (entry.get('scroll') == scroll and not entry.get('preview') and not entry.get('pipeline_preview')
            and not entry.get('exploration', {}).get('draft'))


def label_files(ws, names):
    return sorted(p for p in (ws / 'labels').iterdir()
                  if p.suffix in ('.jsonl', '.png') and '.part' not in p.name
                  and any(p.name.startswith(n + '_') for n in names))


def stamps(paths):
    return {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}


def copy_labels(ws, dest, names):
    """The UI writes independently of workspace.lock. Accept only a stable, complete log snapshot."""
    dest.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        paths = label_files(ws, names)
        before = stamps(paths)
        for p in dest.iterdir():
            if p.name not in {q.name for q in paths}:
                p.unlink()                 # only this new snapshot, never the live label directory
        for p in paths:
            shutil.copy2(p, dest / p.name)
        if before != stamps(label_files(ws, names)):
            time.sleep(0.1)
            continue
        result = {}
        incomplete = False
        for p in paths:
            data = (dest / p.name).read_bytes()
            if p.suffix == '.jsonl':
                try:
                    for line in data.decode('utf-8-sig').splitlines():
                        if line.strip():
                            json.loads(line)
                except (ValueError, UnicodeError):
                    incomplete = True
                    break
            result[p.name] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                                  source_mtime_ns=before[str(p)][1])
        if not incomplete:
            return result
        time.sleep(0.1)
    raise RuntimeError('Labels changed throughout snapshot; retry submit after the current save finishes')


def allocate_run(ws):
    for _ in range(50):
        paths = list((ws / 'finetune').glob('r*')) + list((ws / 'finetune/removed').glob('*/runs/r*'))
        ids = [int(p.name[1:]) for p in paths if p.is_dir() and re.fullmatch(r'r\d+', p.name)]
        run = ws / 'finetune' / f'r{max(ids, default=0) + 1:02d}'
        try:
            run.mkdir(parents=True)  # atomic allocation; a competing writer is never overwritten
            return run
        except FileExistsError:
            continue
    raise RuntimeError('Run allocation repeatedly raced another writer')


def workspace_transaction(path):
    # This path is shared with closeup_splice and lead_intake. It uses an O_EXCL
    # ownership file, not workspace_lock.locked's persistent byte-lock file.
    from lead_intake import WsLock
    return WsLock(path, wait_s=7200, stale_s=float('inf'), poll_s=0.1)


def full_sheet_holdout(manifest):
    return manifest['config'].get('holdout_scope') == 'all_candidate_sheets'


def held_out(manifest, number):
    return full_sheet_holdout(manifest) or number == manifest['config']['holdout_candidate']


def holdout_description(manifest):
    cfg = manifest['config']
    if full_sheet_holdout(manifest):
        return (f"All {len(manifest['candidates'])} candidate sheets are held out over their entire displayed "
                f"close-up surfaces. Both ink and background labels are excluded from the full packed fragments "
                f"plus 128 pixels, and from every strip within {cfg['proximity_vox']} voxels in 3D of any full sheet.")
    return (f"Candidate {cfg['holdout_candidate']} is excluded by its rectangle plus 128 pixels and "
            f"{cfg['proximity_vox']} voxels in 3D. The other candidates are reading previews, "
            "not separate holdout evaluations.")


def freeze(config_path):
    import fl_ship as S
    import readerv2_annotate as A
    from workspace_lock import geometry_identity
    cfg = read(config_path)
    ws, scroll = rp(cfg['workspace']), cfg['scroll']
    with workspace_transaction(ws / 'closeups/workspace.lock'):
        workspace = read(ws / 'workspace.json')
        entries = [e for e in workspace['regions'] if served(e, scroll)]
        if not entries:
            raise ValueError(f'No served regions of {scroll}')
        run = allocate_run(ws)
        out = run / 'refresh'
        frozen = out / 'workspace'
        frozen.mkdir(parents=True)
        names = [e['name'] for e in entries]
        labels = copy_labels(ws, run / 'labels_snapshot', names)
        shutil.copytree(run / 'labels_snapshot', frozen / 'labels')
        regions = {}
        for e in entries:
            src = ws / e['dir']
            dest = frozen / 'regions' / e['name']
            dest.mkdir(parents=True)
            info = read(src / 'region.json')
            original = dict(e, **info, path=src)
            regions[e['name']] = dict(path=str(src), region_sha256=sha(src / 'region.json'),
                                       valid_sha256=sha(src / 'valid.png'))
            shutil.copy2(src / 'valid.png', dest / 'valid.png')
            write(dest / 'region.json', info)
            e['dir'] = f'regions/{e["name"]}'
            # Preserve publication masks, checking their original geometry before relocating the snapshot.
            masks = [(p['excludes'], e['name']) for p in workspace.get('exploration_publications', [])
                     if e['name'] in p.get('excludes', {})]
            if info.get('physical_no_train'):
                masks.append((info, 'physical_no_train'))
            for i, (container, key) in enumerate(masks):
                mask = container[key]
                if not isinstance(mask, dict) or mask.get('geometry') != geometry_identity(original):
                    raise ValueError(f'{e["name"]}: publication mask needs a fresh geometry certificate')
                dst = dest / f'exclusion_{i}.png'
                shutil.copy2(mask['path'], dst)
                # This immutable copy was certified against the live geometry above. A string path
                # avoids embedding a self-referential region.json timestamp inside region.json.
                container[key] = str(dst)
            write(dest / 'region.json', info)
        workspace['regions'] = entries
        write(frozen / 'workspace.json', workspace)
        shutil.copy2(ws / 'submission_candidates.json', frozen / 'submission_candidates.json')
        shcfg = read(rp(cfg['ship_config']))
        shcfg.update(workspace=str(frozen), exp=str(out / 'beauty'))
        shcfg['loo'] = dict(shcfg.get('loo', {}), proximity_vox=cfg.get('proximity_vox', 20))
        write(out / 'ship.json', shcfg)
        sh = S.Ship(out / 'ship.json')
        cs = S.stage_candidates(sh)
        if not cs or any(not c.get('closeup') for c in cs):
            raise ValueError('Every candidate needs an accepted rendered close-up before refreshing')
        for q in cs:
            cid = q['closeup']
            dest = frozen / 'closeups' / cid
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ws / 'closeups' / cid / 'state.json', dest / 'state.json')
            c = S.closeup(sh, cid)
            if c is None:
                raise ValueError(f'Candidate {q["n"]} has no complete close-up render')
            q['source'] = {k: str(v) for k, v in c.items()}
            q['rect_canvas'] = S.rect_on_canvas(sh, cid, q['display_rect'])
            if q['rect_canvas'] is None:
                raise ValueError(f'Candidate {q["n"]}: missing canvas transform')
            # Freeze the render/geometry identity; raw CT voxels remain read-only shared inputs.
            q['inputs'] = {str(p): sha(p) for p in [c['subcfg'], c['sub'] / 'render/orient.json',
                                                  c['seg'] / 'mask.tif']}
            for axis in 'xyz':
                p = c['seg'] / f'{axis}.tif'
                q['inputs'][str(p)] = sha(p)
            ct = rp(cfg['beauty_ct'].format(n=q['n']))
            if not ct.is_file():
                # A newly drawn candidate can share an already rendered whole sheet.
                shared = next((other.get('beauty_ct') for other in cs
                               if other.get('closeup') == cid and other.get('beauty_ct')), None)
                if shared:
                    ct = Path(shared)
                else:
                    raise ValueError(f'Missing candidate CT composite: {ct}')
            q['beauty_ct'] = str(ct)
            q['inputs'][str(ct)] = sha(ct)
        write(out / 'beauty/candidates.json', dict(candidates=cs, scroll=scroll, created_utc=now()))
        base = A.config()
        if sha(rp(base['model']['checkpoint'])) != base['model']['sha256']:
            raise ValueError('Base checkpoint differs from the configured identity')
        write(out / 'reader_config.json', base)
        write(out / 'manifest.json', dict(schema='ink-refresh-v1', run=str(run), workspace=str(ws),
              frozen_workspace=str(frozen), config=cfg, snapshot_utc=now(), labels=labels, regions=regions,
              candidates=cs, base=base['model'], source_files={str(p.relative_to(ROOT)): sha(p) for p in
              [Path(__file__), ROOT/'scripts/ink/readerv2_annotate.py', ROOT/'scripts/first_letters/fl_ship.py',
               ROOT/'scripts/ink/proximity_cache.py', ROOT/'scripts/ink/bounded_holdout.py',
               ROOT/'scripts/first_letters/fl_submission.py',
               ROOT/'scripts/ink/sheet_holdout.py', ROOT/'scripts/ink/holdout_cert.py',
               ROOT/'scripts/ink/surface_snapshot.py']}))
        A.set_status(run, 'refresh queued', only_scroll=scroll, scrolls=[scroll], folds=0, done=False)
    print(json.dumps(dict(run=str(run), snapshot_utc=read(out/'manifest.json')['snapshot_utc'],
                          regions=names, candidates=len(cs)), indent=1), flush=True)
    return run


def context(run):
    run = Path(run).resolve()
    manifest = read(run / 'refresh/manifest.json')
    return run, manifest, Path(manifest['frozen_workspace'])


def model_path(run, manifest):
    return run / manifest['config']['scroll'] / 'fold_all/model.pth'


def assert_geometry(manifest, name):
    r = manifest['regions'][name]
    for filename, expected in [('region.json', r['region_sha256']), ('valid.png', r['valid_sha256'])]:
        if sha(Path(r['path']) / filename) != expected:
            if filename == 'region.json' and manifest.get('frozen_workspace'):
                before = read(Path(manifest['frozen_workspace']) / 'regions' / name / filename)
                after = read(Path(r['path']) / filename)
                # A queued basemap may finish after the annotation snapshot. Its checks describe the
                # base prediction, not the pixel mapping; keep every other region field and mask strict.
                before.pop('checks', None)
                after.pop('checks', None)
                if before == after:
                    continue
            raise RuntimeError(f'{name}: geometry changed since the annotation snapshot; begin a new round')
    ws = read(Path(manifest['workspace']) / 'workspace.json')
    if not any(e['name'] == name and served(e, manifest['config']['scroll']) for e in ws['regions']):
        raise RuntimeError(f'{name}: region was retired or became a draft; publication refused')


def prepare(run, m, frozen):
    """CPU-only replay and hold-out: never reserve a GPU during the surface lookup."""
    import fl_ship as S
    import readerv2_annotate as A
    A.CONFIG = run / 'refresh/reader_config.json'
    for name in m['regions']:
        assert_geometry(m, name)
    prepared = run / 'refresh/prepared.json'
    if prepared.exists():
        verify_artifacts(read(prepared)['files'])
        return
    if full_sheet_holdout(m):
        import sheet_holdout
        sheet_holdout.prepare(run, m, frozen)
    else:
        sh = S.Ship(run / 'refresh/ship.json')
        S.prepare_loo(sh, m['config']['holdout_candidate'], run, snapshot=False,
                      proximity_cache_dir=Path(m['workspace']) / 'audit/proximity_cache')
    paths = list(run.glob('labels_*.npz')) + [run/'labels.json', run/'holdout_certificate.json']
    paths += list((run/'holdout').glob('*.json')) + list((run/'holdout').glob('*.npz'))
    write(prepared, dict(prepared_utc=now(), snapshot_utc=m['snapshot_utc'],
                         files={str(p):sha(p) for p in paths}))
    A.set_status(run, 'refresh ready to train', done=False)


def prepare_labels(run, m, frozen):
    import readerv2_annotate as A
    import sheet_holdout
    A.CONFIG = run / 'refresh/reader_config.json'
    if not full_sheet_holdout(m):
        raise ValueError('Separate label preparation requires the full-sheet workflow')
    for name in m['regions']:
        assert_geometry(m, name)
    sheet_holdout.replay_labels(run, m, frozen)


def train(run, m, frozen):
    import readerv2_annotate as A
    import ink_evidence as E
    A.CONFIG = run / 'refresh/reader_config.json'
    if A.gpu().type != 'cuda':
        raise RuntimeError('Training requires its orchestrator-assigned GPU')
    for name in m['regions']:
        assert_geometry(m, name)
    model = model_path(run, m)
    if not (model.parent / 'receipt.json').exists():
        if sha(A.base_checkpoint()) != m['base']['sha256']:
            raise ValueError('Frozen base checkpoint changed')
        verify_artifacts(read(run/'refresh/prepared.json')['files'])
        labels = A.load_labels(frozen, run)
        A.set_status(run, 'refresh training', done=False)
        if not A.train(frozen, run, labels, 'all', m['config']['scroll']):
            raise RuntimeError('No trainable ink/background labels')
    receipt = read(model.parent / 'receipt.json')
    import math
    if receipt['steps'] != A.STEPS or not all(math.isfinite(receipt[k]) for k in ('first_loss_mean25', 'final_loss_mean25')):
        raise ValueError('Incomplete or non-finite training receipt')
    recipe = read(run/'recipe.json')
    recipe['leave_one_out'] = read(run/'labels.json')['leave_one_out']
    recipe['round'] = (f"G12k + current served {m['config']['scroll']} labels; no per-site folds; "
                       + holdout_description(m))
    write(run/'recipe.json',recipe)
    write(run / 'refresh/trained.json', dict(model=str(model), sha256=E.sha256(model), receipt=receipt,
                                            snapshot_utc=m['snapshot_utc']))
    A.set_status(run, 'refresh candidate beauty shots', done=False)


def require_trained(run, m):
    record = read(run / 'refresh/trained.json')
    if sha(model_path(run, m)) != record['sha256']:
        raise ValueError('Model differs from this refresh training receipt')
    return record


def beauty(run, m, frozen, number):
    import numpy as np
    import tifffile
    import torch
    import zarr
    from PIL import Image, ImageDraw
    import fl_ship as S
    import readerv2_annotate as A
    A.CONFIG = run / 'refresh/reader_config.json'
    Image.MAX_IMAGE_PIXELS = None
    trained = require_trained(run, m)
    q = next(c for c in m['candidates'] if c['n'] == number)
    for path, expected in q['inputs'].items():
        if sha(path) != expected:
            raise ValueError(f'Candidate input changed: {path}')
    out = run / 'refresh/beauty' / f'cand{number}'
    out.mkdir(parents=True, exist_ok=True)
    done = out / 'complete.json'
    if done.exists():
        verify_artifacts(read(done)['files'])
        return
    c = {k: Path(v) if k not in ('name', 'cid') else v for k, v in q['source'].items()}
    vol = zarr.open(str(c['sub'] / 'render' / f'{c["name"]}_layers.zarr' / '0'), mode='r')
    valid = tifffile.imread(c['seg'] / 'mask.tif') > 0
    # Carry the annotator's bad marks onto this accepted close-up in the exact packed window.
    reg = next(r for r in A.ws_regions(frozen) if r['name'] == q['region'])
    bad_line = A.replay_bad(run / 'labels_snapshot', reg['name'], (reg['height'], reg['width']))
    bad = np.zeros(valid.shape, bool)
    state = read(frozen / 'closeups' / c['cid'] / 'state.json')
    fr = next(f for f in reg['fragments'] if f.get('closeup') == c['cid'])
    x0, y0, x1, y1 = fr['crop']
    a0, b0, a1, b1 = state['window']
    patch = bad_line[y0:y1, x0:x1]
    if state.get('patch', {}).get('rot180'):
        patch = patch[::-1, ::-1]
    if patch.shape != (b1-b0, a1-a0):
        raise ValueError('Close-up bad-mask transform changed dimensions')
    bad[b0:b1, a0:a1] = patch
    del bad_line, patch
    if bad.any():
        vol = A.BadZeroed(vol, *np.nonzero(bad))
    flip = read(c['sub'] / 'render/orient.json')['inward_is_reversed']
    from fl_submission import Reordered
    vol = Reordered(vol, flip)
    rows, cols = np.nonzero(valid.any(1))[0], np.nonzero(valid.any(0))[0]
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1])+1, int(cols[0]), int(cols[-1])+1
    dev = A.gpu()
    if dev.type != 'cuda':
        raise RuntimeError('Ink refresh requires its orchestrator-assigned GPU')
    model = A.F.load_model(model_path(run, m), dev)[0]
    model.eval()
    prob = np.zeros(valid.shape, np.float32)
    def progress(done, total):
        report(text=f'Candidate {number}: {done}/{total} ink blocks', completed=done, total=total)
    with torch.no_grad():
        prob[r0:r1, c0:c1] = A.predict_blocked(model, vol, r0, r1, c0, c1, dev, block=2048, progress=progress)
    if not np.isfinite(prob).all():
        raise ValueError('Non-finite candidate prediction')
    mask = valid & ~bad
    prob[~mask] = 0
    A.write_map(out / 'ink.tif', prob, mask)
    base_path = c['sub'] / 'ink' / f'{c["name"]}_G12k.tif'
    base = S.gray(tifffile.imread(base_path)).astype(np.float32)/255
    cal = S.calibrate({'G12k': base, run.name: prob}, mask)
    threshold = cal[run.name]['threshold']
    ct = S.stretch(S.gray(tifffile.imread(q['beauty_ct'])), valid)
    ct[~valid] = 0
    rgb = S.overlay(ct, prob*255, mask, threshold)
    full = Image.fromarray(rgb)
    draw = ImageDraw.Draw(full)
    bar = round(10000/m['config']['voxel_um'])
    draw.rectangle((40, full.height-55, 40+bar, full.height-41), fill='white')
    draw.text((40, full.height-78), '1 cm', fill='white')
    full.save(out / 'whole.png')
    rect = q['rect_canvas']
    rect = [max(0,rect[0]), max(0,rect[1]), min(full.width,rect[2]), min(full.height,rect[3])]
    full.crop(rect).save(out / 'candidate.png')
    Image.fromarray(ct).crop(rect).save(out / 'ct.png')
    bw = np.clip((prob-(threshold-.25))/.5, 0, 1)*mask
    Image.fromarray(np.rint(bw*255).astype(np.uint8)).crop(rect).save(out / 'ink.png')
    Image.fromarray(S.overlay(ct, base*255, mask, .5)).crop(rect).save(out / 'base.png')
    files = {str(p): sha(p) for p in out.iterdir() if p.suffix in ('.png', '.tif')}
    write(done, dict(candidate=number, store_id=q['id'], model_sha256=trained['sha256'], calibration=cal,
                     bad_px=int(bad.sum()), rect_canvas=rect, created_utc=now(), files=files,
                     held_out=held_out(m, number), holdout_scope=m['config'].get('holdout_scope', 'candidate_rectangle'),
                     holdout_certificate_sha256=sha(run/'holdout_certificate.json')))


def verify_artifacts(files):
    for path, expected in files.items():
        if not Path(path).is_file() or sha(path) != expected:
            raise ValueError(f'Incomplete or changed artifact: {path}')


def publish_report(run, m, frozen):
    """Refresh the reader's existing report using completed images, with a byte-exact archive."""
    from PIL import Image
    destination = m['config'].get('report_path')
    if not destination:
        return
    path = rp(destination).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = run / 'refresh/published_report.json'
    trained = require_trained(run, m)

    def link(target):
        return quote(Path(os.path.relpath(target, path.parent)).as_posix(), safe='/')

    def figure(source, caption):
        with Image.open(source) as source_image:
            im = source_image.convert('RGB')
            if im.width > 1800:
                im = im.resize((1800, round(im.height * 1800 / im.width)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=82, optimize=True)
        data = base64.b64encode(buf.getvalue()).decode('ascii')
        return (f'<figure><figcaption>{html.escape(caption)} · '
                f'<a href="{link(source)}">Full-resolution PNG</a></figcaption>'
                f'<a href="{link(source)}"><img alt="{html.escape(caption)}" '
                f'src="data:image/jpeg;base64,{data}" width="{im.width}" height="{im.height}"></a></figure>')

    with locked(path.with_suffix('.refresh.lock')):
        if receipt_path.exists():
            receipt = read(receipt_path)
            if Path(receipt['report']) == path and path.exists() and sha(path) == receipt['sha256']:
                return
        # A sibling archive retains the original report's relative links.
        backup = None
        if path.exists():
            previous_sha = sha(path)
            backup = path.with_name(f'{path.stem}_before_{run.name}_{previous_sha[:12]}{path.suffix}')
            if not backup.exists():
                shutil.copy2(path, backup)
            if sha(backup) != previous_sha:
                raise IOError(f'Report archive validation failed: {backup}')
        holdout = m['config']['holdout_candidate']
        candidates = sorted(m['candidates'], key=lambda q: (q['n'] != holdout, q['n']))
        sections, summary = [], []
        for q in candidates:
            n = q['n']
            out = run / 'refresh/beauty' / f'cand{n}'
            record = read(out / 'complete.json')
            verify_artifacts(record['files'])
            if record['model_sha256'] != trained['sha256'] or record['store_id'] != q['id']:
                raise ValueError(f'Candidate {n}: beauty shot belongs to another model or candidate')
            qualifier = ('held out: entire displayed sheet + 3D buffer' if full_sheet_holdout(m)
                         else 'held out: rectangle + 3D proximity' if record['held_out'] else 'reading preview')
            cal = record['calibration'][run.name]
            summary.append(f'<tr><td><a href="#c{n}">Candidate {n}</a></td>'
                           f'<td>{html.escape(q["region"])}</td><td>{qualifier}</td>'
                           f'<td>{cal["threshold"]:.3f}</td><td>{100*cal["share_at_threshold"]:.1f}%</td></tr>')
            parts = [f'<section><h2 id="c{n}">Candidate {n}: {run.name} · {qualifier}</h2>',
                     f'<p class="where">{html.escape(q["region"])} · close-up {html.escape(q["closeup"])}<br>'
                     f'Candidate store {html.escape(q["id"])} · canvas rectangle {record["rect_canvas"]}</p>']
            for filename, caption in [('candidate.png', f'{run.name}: candidate rectangle, calibrated ink overlay'),
                                      ('ink.png', f'{run.name}: the same map, white denotes ink'),
                                      ('ct.png', 'CT: maximum over normal offsets −2 to +2 voxels'),
                                      ('base.png', 'G12k: candidate rectangle, calibrated ink overlay'),
                                      ('whole.png', f'{run.name}: whole close-up with 1 cm scale')]:
                parts.append(figure(out / filename, f'Candidate {n} · {caption}'))
            parts.append('<details><summary>Display calibration and source data</summary><table>'
                         '<tr><th>Map</th><th>Overlay centre</th><th>Share at p ≥ 0.5</th><th>Share at centre</th></tr>')
            for tag in ('G12k', run.name):
                c = record['calibration'][tag]
                parts.append(f'<tr><td>{tag}</td><td>{c["threshold"]:.3f}</td>'
                             f'<td>{100*c["share_at_half"]:.1f}%</td><td>{100*c["share_at_threshold"]:.1f}%</td></tr>')
            parts.append(f'</table><p><a href="{link(out / "ink.tif")}">Uncalibrated ink probability TIFF</a> · '
                         f'<a href="{link(out / "complete.json")}">Image provenance</a></p></details></section>')
            sections.append(''.join(parts))
        archive = (f'<p><a href="{link(backup)}">Previous report: earlier models, claim measurements, '
                   'CT comparisons and submission figures</a>.</p>' if backup else '')
        title = f'{m["config"]["scroll"]} fix2 First Letters candidates: {run.name} beauty shots'
        page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{margin:0;background:#f4f4f2;color:#1b1b1b;font:15px/1.5 Georgia,serif}}
main{{max-width:1500px;margin:0 auto;padding:24px 32px 64px;background:#fff}}
h1{{font-size:26px;margin:0 0 10px}}h2{{font-size:21px;margin:36px 0 10px;border-bottom:1px solid #ccc}}
table{{border-collapse:collapse;margin:10px 0 16px;font:12.5px/1.35 Consolas,monospace}}
th,td{{border:1px solid #ccc;padding:5px 8px;text-align:left;vertical-align:top}}th{{background:#eee}}
figure{{margin:18px 0 28px}}figcaption{{font-size:13.5px}}img{{max-width:100%;height:auto;border:1px solid #ccc;display:block;margin:8px 0 14px}}
.where{{font-size:13px;background:#f7f7f3;border-left:3px solid #999;padding:4px 10px}}
.small{{font-size:13px;color:#444;overflow-wrap:anywhere}}details{{margin:12px 0}}summary{{cursor:pointer}}
@media(max-width:700px){{main{{padding:18px 14px}}table{{font-size:11px}}th,td{{padding:3px}}}}
</style></head><body><main><h1>{html.escape(title)}</h1>
<p>Latest completed candidate views from <b>{run.name}</b>. Annotations frozen
<time datetime="{m['snapshot_utc']}">{m['snapshot_utc']}</time> (UTC). Later annotation strokes belong to the next round.</p>
<p>G12k anchored fine-tune, 400 steps. {holdout_description(m)}</p>
<p>The CT backdrop is the existing max −2..+2 voxel composite on each accepted close-up surface.
Graded orange overlays use a 0.5-wide ramp centred on the threshold that matches G12k's papyrus area at p ≥ 0.5.
The probability TIFFs retain their original values. These are candidate reading views; letter counts and submission claims
from the previous report have not been recomputed for {run.name}.</p>
{archive}<table><tr><th>Candidate</th><th>Annotator strip</th><th>Evaluation</th><th>Overlay centre</th><th>Ink area</th></tr>
{''.join(summary)}</table><p>All {len(m['candidates'])} views were completed before strip mapping began. Images are embedded; use their links for native resolution.</p>
{''.join(sections)}<details><summary>Training provenance</summary>
<p class="small">Model SHA-256: {trained['sha256']}<br>Generated {now()}<br>
<a href="{link(run / 'refresh/trained.json')}">Training receipt</a> ·
<a href="{link(run / 'holdout_certificate.json')}">Holdout certificate</a> ·
<a href="{link(run / 'refresh/beauty/REPORT.html')}">Compact comparison report</a></p>
</details></main></body></html>'''
        temp = path.with_suffix('.refresh.tmp')
        temp.write_text(page, encoding='utf-8')
        os.replace(temp, path)
        write(receipt_path, dict(report=str(path), sha256=sha(path), published_utc=now(),
                                 previous_report=str(backup) if backup else None,
                                 model_sha256=trained['sha256'], source_sha256=sha(Path(__file__))))
    report(text=f'Existing candidate report updated: {path}')


def make_report(run, m, frozen):
    from PIL import Image
    rows = []
    for q in m['candidates']:
        out = run / 'refresh/beauty' / f'cand{q["n"]}'
        record = read(out / 'complete.json')
        verify_artifacts(record['files'])
        figs = []
        for filename, caption in [('ct.png','CT'), ('base.png','G12k'), ('candidate.png',run.name), ('ink.png','Ink')]:
            with Image.open(out / filename) as im:
                im.thumbnail((1300, 1500))
                buf = io.BytesIO(); im.save(buf, format='PNG')
            data = base64.b64encode(buf.getvalue()).decode()
            figs.append(f'<figure><figcaption>{caption}</figcaption><a href="cand{q["n"]}/{filename}" target="_blank">'
                        f'<img alt="Candidate {q["n"]}, {caption}" src="data:image/png;base64,{data}"></a></figure>')
        qualifier = ('held out (entire displayed sheet + 3D buffer)' if full_sheet_holdout(m)
                     else 'held out (rectangle + 3D proximity)' if record['held_out'] else 'reading preview; not separately held out')
        rows.append(f'<h2>Candidate {q["n"]} — {qualifier}</h2><div class="row">{"".join(figs)}</div>'
                    f'<p><a href="cand{q["n"]}/whole.png">Whole close-up with 1 cm scale</a> · '
                    f'<a href="cand{q["n"]}/ink.tif">Ink TIFF</a></p>')
    title = f'{m["config"]["scroll"]} · {run.name} · annotation refresh'
    text = f'''<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{background:#17191c;color:#eee;font:17px system-ui;margin:30px}}.row{{display:flex;gap:12px;align-items:flex-start}}
figure{{margin:0;flex:1;min-width:0}}img{{width:100%;height:auto}}h2{{margin-top:42px}}p{{max-width:1000px}}
a{{color:#ffc428}}@media(max-width:800px){{.row{{display:grid;grid-template-columns:1fr 1fr}}}}</style>
<h1>{html.escape(title)}</h1><p>Annotations frozen {m['snapshot_utc']}. G12k anchored fine-tune, 400 steps.
{holdout_description(m)}
Graded orange overlays use the existing G12k area calibration for display; the probability TIFFs are unchanged.
These are reading previews. Earlier submission figures and packages remain in their versioned folders.</p>
<p>All {len(m['candidates'])} candidate views are complete before strip updates begin. Click any image for full resolution.</p>
{''.join(rows)}'''
    path = run / 'refresh/beauty/REPORT.html'
    tmp = path.with_suffix('.tmp'); tmp.write_text(text, encoding='utf-8'); os.replace(tmp,path)
    publish_report(run, m, frozen)
    write(run / 'refresh/beauty_ready.json', dict(report=str(path), sha256=sha(path), completed_utc=now()))
    report(text=f'Candidate beauty shots ready: {path}')


def map_status(run, m, name):
    import readerv2_annotate as A
    with locked(run/'refresh/status.lock'):
        A.set_status(run, 'refresh strip maps', done=False, current_region=name,
                     strips_complete=len(list((run/'refresh/published').glob('*.json'))),
                     strips_total=len(m['regions']))


def map_strip(run, m, frozen, name):
    gate = read(run / 'refresh/beauty_ready.json')
    verify_artifacts({gate['report']: gate['sha256']})
    return publish_strip(run, m, frozen, name)


def publish_strip(run, m, frozen, name):
    """Stage and certify one map before installing it in the live annotator.

    Candidate refreshes call this through map_strip after their beauty gate;
    annotation-only series have no candidate images to gate on.
    """
    import readerv2_annotate as A
    import ink_evidence as E
    A.CONFIG = run / 'refresh/reader_config.json'
    trained = require_trained(run,m)
    assert_geometry(m,name)
    out = run / 'refresh/published' / (name+'.json')
    if out.exists():
        verify_artifacts(read(out)['files'])
        return
    map_status(run, m, name)
    reg = next(r for r in A.ws_regions(frozen) if r['name'] == name)
    report(text=f'{name}: checking source volume before inference')
    volume_before = E.volume_stamp(ROOT / reg['zarr'])
    staged = reg['path'] / 'ft_maps' / f'{name}_k+00_ftall-{run.name}_{A.MAP_TAG}.tif'
    evidence = Path(str(staged)+'.evidence.json')
    cached = False
    if staged.exists() and evidence.exists():
        try:
            E.load_map_evidence(staged,model_path(run,m),ROOT)
            cached = True
        except (ValueError,OSError):
            pass
    # This stage writes the frozen region pack first, outside the live GUI's map catalogue.
    if not cached:
        report(text=f'{name}: computing ink map')
        A.run_maps(frozen,run,m['config']['scroll'],only=[name],
                   source_stamps={str(ROOT/reg['zarr']):volume_before})
    report(text=f'{name}: checking completed map and source volume')
    doc, _, valid, bad = E.load_map_evidence(staged,model_path(run,m),ROOT)
    if doc['volume'] != volume_before:
        raise RuntimeError('Source volume changed during inference')
    import numpy as np
    import tifffile
    values = tifffile.imread(staged)
    if values.shape != valid.shape or np.any(values[~valid | bad]):
        raise ValueError('Strip validity or bad-pixel check failed')
    del values, valid, bad
    target_dir = Path(m['regions'][name]['path']) / 'ft_maps'
    target_dir.mkdir(parents=True,exist_ok=True)
    paths = [staged, staged.parent/doc['masks'], Path(str(staged)+'.evidence.json')]
    pending = []
    for src in paths:
        dst = target_dir/src.name
        temp = dst.with_name(dst.name+'.refresh-pending')
        shutil.copy2(src,temp)
        if sha(temp) != sha(src):
            raise IOError(f'Copy validation failed: {temp}')
        pending.append((temp,dst))
    with workspace_transaction(Path(m['workspace'])/'closeups/workspace.lock'):
        assert_geometry(m,name)
        # The evidence manifest is installed last; each map name is unique to this run.
        for temp,dst in pending:
            os.replace(temp,dst)
        write(out,dict(region=name,model_sha256=trained['sha256'],published_utc=now(),
                       files={str(dst):sha(dst) for _,dst in pending}))
    map_status(run, m, name)
    report(text=f'{name}: complete map published to annotator')


def finish(run,m,frozen):
    import readerv2_annotate as A
    for name in m['regions']:
        assert_geometry(m,name)
        verify_artifacts(read(run/'refresh/published'/f'{name}.json')['files'])
    beauty_report = rp(m['config']['report_path']) if m['config'].get('report_path') else run/'refresh/beauty/REPORT.html'
    if m['config'].get('report_path'):
        published_report = read(run/'refresh/published_report.json')
        verify_artifacts({published_report['report']:published_report['sha256']})
    A.set_status(run,'done',done=True,finished_utc=now(),scrolls=[m['config']['scroll']],folds=0,
                 maps_finished_by='ink_refresh',beauty_report=str(beauty_report),current_region=None,
                 strips_complete=len(m['regions']),strips_total=len(m['regions']))
    write(run/'refresh/complete.json',dict(finished_utc=now(),strips=list(m['regions']),
              model_sha256=require_trained(run,m)['sha256'],snapshot_utc=m['snapshot_utc']))
    yielded = run/'refresh/yielded_background.json'
    if yielded.exists():
        bg = read(yielded)
        for jid in bg.get('held_jobs',[]):
            if api(f'jobs/{jid}')['state']=='held':
                api(f'jobs/{jid}/release',{})
        pause = Path(bg['pause_path'])
        if pause.exists() and pause.read_text(encoding='utf-8') == bg['pause_text']:
            pause.unlink()
        write(run/'refresh/background_released.json',dict(utc=now(),jobs=bg.get('held_jobs',[])))
    api('board',dict(author='fl21-night-codex',to='all',topic='annotator',
         text=f'{m["config"]["scroll"]} {run.name} refresh complete: {len(m["candidates"])} candidate beauty shots followed by all {len(m["regions"])} served strips. Report: {beauty_report}',
         message_key=f'ink-refresh-{run.name}-complete'))


def submit(run):
    run,m,frozen = context(run)
    cfg = m['config']
    path = run/'refresh/jobs.json'
    jobs = read(path) if path.exists() else {}
    card = cfg.get('gpu','any')     # a card name of the machine file, or any free card (2026-10-13: was SPICYBOY's pro4000)
    order = ([('labels','',64,8,'none',7200)] if cfg.get('split_prepare') else [])
    order += [('prepare','',24 if cfg.get('split_prepare') else 64,8,'none',7200),
              ('train','',64,8,card,7200)]
    numbers = [cfg['holdout_candidate']] + [q['n'] for q in m['candidates'] if q['n'] != cfg['holdout_candidate']]
    order += [('beauty',str(n),16,4,card,3600) for n in numbers]
    order += [('report','',2,1,'none',600)]
    order += [('map',name,16,4,card,7200) for name in m['regions']]
    order += [('finish','',2,1,'none',600)]
    previous = []
    train_jobs, beauty_jobs, report_jobs, map_jobs = [], [], [], []
    for stage,item,mem,threads,gpu,timeout in order:
        dependencies = (train_jobs if stage == 'beauty' else beauty_jobs if stage == 'report'
                        else report_jobs if stage == 'map' else map_jobs if stage == 'finish' else previous)
        key = stage+(':'+item if item else '')
        if key in jobs:
            job = api('jobs/'+str(jobs[key]))
            if job['state'] in ('failed','cancelled'):
                api(f'jobs/{job["id"]}/requeue',dict(reason='Resume the same frozen annotation refresh',after=dependencies))
            previous = [job['id']]
            if stage == 'train': train_jobs = previous
            if stage == 'beauty': beauty_jobs.append(job['id'])
            if stage == 'report': report_jobs = previous
            if stage == 'map': map_jobs.append(job['id'])
            continue
        spec = dict(name=f'{cfg["scroll"]} {run.name} refresh: {stage} {item}'.rstrip(),owner='ink-refresh',
             argv=[str(TE.venv_python()),'-u',str(Path(__file__).resolve()),'worker',str(run),stage]
                  + ([item] if item else []),
             cwd=str(ROOT),env=dict(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(threads),
                                   NUMEXPR_NUM_THREADS='1',RV2A_GPU_FRACTION='0',RV2A_LABEL_WORKERS='2'),
             resources=dict(mem_gb=mem,threads=threads,gpu=gpu,gpu_lock=gpu!='none' and cfg.get('gpu_lock',False),mem_mode='auto',
                            mem_key=f'ink-refresh-v1:{cfg["scroll"]}:{stage}:{threads}'
                                    + (':full-sheets' if stage == 'prepare' and full_sheet_holdout(m) else '')
                                    + (':split' if cfg.get('split_prepare') and stage in ('labels', 'prepare') else '')),
             mem_cap=False,priority=cfg.get('priority',9),after=dependencies,timeout_s=timeout,
             tags=['ink-refresh',cfg['scroll'],run.name],
             submit_key=f'ink-refresh:{run}:{key}:routing-{cfg.get("routing_revision",1)}')
        job = api('jobs',spec)
        jobs[key] = job['id']
        write(path,jobs)
        previous = [job['id']]
        if stage == 'train': train_jobs = previous
        if stage == 'beauty': beauty_jobs.append(job['id'])
        if stage == 'report': report_jobs = previous
        if stage == 'map': map_jobs.append(job['id'])
    print(json.dumps(dict(run=str(run),jobs=jobs),indent=1),flush=True)


def worker(run,stage,item):
    if not os.environ.get('ORCH_JOB_ID'):
        raise RuntimeError('Heavy refresh stages must be submitted through the orchestrator')
    run,m,frozen = context(run)
    if stage == 'publish-report':
        # Republishing completed images can run while strip inference holds worker.lock.
        with Progress(run/'refresh/report_progress.json').stage(stage):
            publish_report(run,m,frozen)
        return
    # Beauties and maps read the frozen model but own separate outputs. Their only shared
    # mutations (source receipts, progress, status, live publication) each have short locks.
    lock_name = f'{stage}_{item}.worker.lock' if stage in ('map', 'beauty') else 'worker.lock'
    with locked(run/'refresh'/lock_name):
        key = stage+(':'+item if item else '')
        sources_path = run/'refresh/executed_sources.json'
        with locked(run/'refresh/executed_sources.lock'):
            sources = read(sources_path) if sources_path.exists() else {}
            sources[key] = dict(utc=now(),files={path:sha(ROOT/path) for path in m['source_files']})
            write(sources_path,sources)
        with Progress(run/'refresh/progress.json').stage(key):
            if stage=='labels': prepare_labels(run,m,frozen)
            elif stage=='prepare': prepare(run,m,frozen)
            elif stage=='train': train(run,m,frozen)
            elif stage=='beauty': beauty(run,m,frozen,int(item))
            elif stage=='report': make_report(run,m,frozen)
            elif stage=='map': map_strip(run,m,frozen,item)
            elif stage=='finish': finish(run,m,frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['submit','resume','worker'])
    parser.add_argument('path',type=Path)
    parser.add_argument('stage',nargs='?',choices=['labels','prepare','train','beauty','report','publish-report','map','finish'])
    parser.add_argument('item',nargs='?',default='')
    args = parser.parse_args()
    if args.command=='submit': submit(freeze(args.path))
    elif args.command=='resume': submit(args.path)
    else: worker(args.path,args.stage,args.item)


if __name__=='__main__':
    main()
