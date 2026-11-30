"""Export one annotated sheet or line to a local ZIP.

annotator --pack-result SHEET_OR_LINE [--config CONFIG] [--output-dir DIR] [--dry-run]
The Python entry point accepts the same arguments. Current served views, saved labels, base models and
finished fine-tunes with maps on these views, and tifxyz geometry with portable ledgers travel in the ordinary
Tools > Open ZIP format. Public CT
volumes, unfinished previews and superseded model maps stay out. No inference or training is started.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import toolchain_env as TE


def select_result(spec, result):
    """Exact sheet or line identity, case insensitive. Never expand a scroll substring or a glob."""
    key = result.casefold()
    available = [r for r in spec['regions'] if not (
        r.get('preview') or r.get('pipeline_preview') or (r.get('exploration') or {}).get('draft'))]
    selected = [r for r in available if str(r.get('sheet', '')).casefold() == key]
    if not selected:
        selected = [r for r in available if r['name'].casefold() == key]
    if not selected:
        raise ValueError(f'No served sheet or line named {result!r}; use its exact workspace name.')
    return selected


def mapped_runs(Z, ws, entries):
    """Only completed runs whose maps belong to this result, not the workspace's latest unrelated training."""
    names = set()
    for entry in entries:
        directory = TE.local_path(entry['dir'], base=ws)
        for path in (directory / 'ft_maps').glob(f"{entry['name']}_k*_ftall-r*_readerv2bq.tif"):
            match = re.search(r'_ftall-(r\d+)_', path.name)
            if match:
                names.add(match[1])
        catalog = directory / 'maps/catalog.json'
        if catalog.exists():
            for row in Z.R.H.read(catalog):
                if Z.RUN_RE.fullmatch(str(row.get('run', ''))):
                    names.add(row['run'])
    chosen = []
    for name in sorted(names, key=lambda n: int(n[1:])):
        run = Path(ws) / 'finetune' / name
        status = Z.read_status(run)
        if status.get('done') and status.get('stage') == 'done' and Z.run_models(run):
            chosen.append(name)
    return ','.join(chosen) or 'none'


def publish(source, target, sha256=None):
    """Hash during the copy and atomically expose the ZIP; never reread it or replace a hand-off."""
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    existing = target.parent
    while not existing.exists():
        existing = existing.parent
    needed = Path(source).stat().st_size
    if shutil.disk_usage(existing).free < needed:
        raise OSError(f'Not enough free space for {needed / 1e9:.1f} GB at {target.parent}; '
                      f'the completed ZIP remains at {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name('.' + target.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        digest = hashlib.sha256()
        with Path(source).open('rb') as src, partial.open('xb') as dst:
            for chunk in iter(lambda: src.read(8 << 20), b''):
                dst.write(chunk)
                digest.update(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        actual_sha = digest.hexdigest()
        if sha256 is not None and actual_sha != sha256:
            raise ValueError('Archive changed during the copy')
        if os.name == 'nt':
            os.rename(partial, target)  # Windows refuses to replace an existing destination.
        else:
            os.link(partial, target)  # POSIX rename replaces: link publishes atomically with no overwrite.
            partial.unlink()
    finally:
        partial.unlink(missing_ok=True)
    return target, actual_sha


def finish(Z, archive, target, plan):
    """Publish a completed export directly, without a second pass over the archive's contents."""
    archive = Path(archive)
    with zipfile.ZipFile(archive) as z:
        handoff = json.loads(z.read(f'{Z.zip_layout(z)}/HANDOFF.json'))
    Z.log(f'Copying completed ZIP to {target}')
    target, sha = publish(archive, target)
    with target.with_suffix('.zip.sha256').open('x', encoding='utf-8') as f:
        f.write(f'{sha}  {target.name}\n')
    receipt = dict(status='complete', **plan, staged_zip=str(archive), bytes=target.stat().st_size,
                   sha256=sha, verification='not_requested', surfaces=handoff['surfaces'],
                   strokes=sum(row['labels']['strokes'] for row in handoff['lines']),
                   ink_maps=[dict(line=row['name'], catalog=row.get('catalog', []),
                                  run_maps=row.get('run_maps', [])) for row in handoff['lines']])
    Z.R.H.write(archive.parent / 'receipt.json', receipt)
    return receipt


def pack(Z, result, config, dropbox=None, workspace=None, dry_run=False, staging=None, runs=None):
    config = Path(config).resolve()
    cfg = Z.R.H.read(config)
    ws = TE.local_path(workspace or cfg['workspace'])
    spec = Z.R.H.read(ws / 'workspace.json')
    entries = select_result(spec, result)
    available = mapped_runs(Z, ws, entries)
    if runs is None:
        runs = available
    else:
        requested = [name.strip() for name in runs.split(',')]
        if not requested or any(not Z.RUN_RE.fullmatch(name) or name not in available.split(',')
                                for name in requested):
            raise ValueError(f'--runs must name completed fine-tunes with maps on this result; available: {available}')
        runs = ','.join(sorted(set(requested), key=lambda name: int(name[1:])))
    run_dirs = Z.choose_runs(ws, runs)
    scrolls = {r['scroll'] for r in entries}
    bases = Z.base_files(cfg, scrolls, run_dirs)
    missing = [sha for sha, base in bases.items() if base['path'] is None]
    if missing:
        raise ValueError(f'Base checkpoint unavailable or checksum mismatch: {missing}')
    model_shas = sorted(set(bases) | {Z.R.H.sha256(p) for rd in run_dirs for p in Z.run_models(rd)})
    settings = Z.R.H.read(TE.config_file('configs/ink/handoff.json')) if dropbox is None else {}
    folder = TE.local_path(dropbox or settings['folder'])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', result).strip('._') or 'result'
    name += '_' + stamp + '_' + uuid.uuid4().hex[:6]
    target = folder / (name + '.zip')
    plan = dict(result=result, workspace=str(ws), config=str(config), lines=[r['name'] for r in entries],
                runs=runs, model_sha256=model_shas, zip=str(target), volume_carried=False, surfaces_carried=True)
    if dry_run:
        return dict(status='planned', **plan)
    stage = Path(staging) if staging else ROOT / 'output/handoffs/packed' / name
    stage.mkdir(parents=True, exist_ok=True)
    Z.log(f'Packing {result}: {len(entries)} views; destination {target}')
    archive = Z.export(ws, stage / (name + '.zip'), lines=','.join(plan['lines']), runs=runs, full=True,
                       cfg=cfg, maps_from=model_shas, ws_text=dict(title=result, hint=None), volume=False,
                       source_config=config, surfaces=True)
    return finish(Z, archive, target, plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', help='Exact sheet name (all its served views) or one line name')
    parser.add_argument('--config', help='Annotator config; default RV2A_CONFIG, local config, then tracked config')
    parser.add_argument('--workspace', help='Override the workspace named by the config')
    parser.add_argument('--output-dir', '--dropbox', dest='destination',
                        help='Destination folder from configs/ink/handoff[.local].json unless supplied')
    parser.add_argument('--dry-run', action='store_true', help='Print selection and destination without writing')
    parser.add_argument('--staging', help='Local archive staging directory; default output/handoffs/packed/<name>')
    parser.add_argument('--runs', help='Only these completed fine-tunes with maps on this result (comma-separated rNN)')
    args = parser.parse_args(argv)
    config = Path(args.config).resolve() if args.config else TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG')
    os.environ['RV2A_CONFIG'] = str(config)  # Bind before the legacy reader's import-time configuration.
    try:
        import annotation_zip as Z
        receipt = pack(Z, args.result, config, args.destination, args.workspace, args.dry_run, args.staging, args.runs)
        print(json.dumps(receipt, indent=2), flush=True)
        return 0
    except (Exception, SystemExit) as error:
        print(f'pack-result failed: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
