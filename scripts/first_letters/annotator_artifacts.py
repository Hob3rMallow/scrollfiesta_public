"""Immutable annotator history and draft packs. Only copies existing tool output pixels.

Source snapshots use copies, never hard links: legacy accept blits stack.npy in place.
Draft packs are excluded from training and cannot be accepted until the caller's audits pass.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np
import tifffile
from PIL import Image
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/ink'))
from workspace_lock import locked, write_json_atomic
import line_stack as LS  # a windowed pack (no stack.npy) is complete
from history_cleanup import prune_home_locked

Image.MAX_IMAGE_PIXELS = None
# free space a history copy must leave on the workspace's disk (concurrent full-line copies exhausted D: after the
# 2026-10-18 reboot); the selftests lower it for their tiny scratch workspaces (a CI runner has ~10 GB free)
HISTORY_RESERVE_BYTES = 32 * 1024**3


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_safe(value):
    """value with every non-finite float as None (JSON null). Legacy region metadata carries NaN (2026-10-13:
    checks.base_vs_published_bq_pearson where no published map existed), and the strict write refused every accept."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write(path, value):
    write_json_atomic(path, json_safe(value), allow_nan=False)


def stamp(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns]


def region_label_files(workspace, name):
    """Select this region's namespace, excluding longer preview/history names."""
    workspace = Path(workspace)
    names = {r['name'] for r in read(workspace / 'workspace.json')['regions']}
    names.add(name)
    children = tuple(n + '_' for n in names if n != name and n.startswith(name + '_'))
    labels = []
    for path in sorted((workspace / 'labels').glob(name + '_*')):
        suffix = path.name[len(name):]
        # A previous snapshot used a bare prefix glob and recursively copied
        # history labels into history labels. Some of those names were never
        # published in workspace.json; they still belong to a history namespace.
        if suffix.startswith('_history_') or (children and path.name.startswith(children)):
            continue
        if path.is_file() and '.part' not in path.name and not path.name.endswith('.tmp'):
            labels.append(path)
    return labels


def publish_region(workspace, region):
    workspace = Path(workspace)
    with locked(workspace / 'explorations/workspace.lock'):
        spec = read(workspace / 'workspace.json')
        old = next((r for r in spec['regions'] if r['name'] == region['name']), None)
        if old is not None and (workspace / old['dir']).resolve() != (workspace / region['dir']).resolve():
            raise ValueError('A preview name already belongs to a different artifact.')
        if old and not region.get('view') and old.get('view') and all(region.get(k)==old.get(k) for k in ('width','height')):
            region = dict(region, view=old['view'])
        spec['regions'] = [r for r in spec['regions'] if r['name'] != region['name']] + [region]
        write(workspace / 'workspace.json', spec)


def _strip_baseline(workspace, home, name):
    """Find a complete strip without close-ups, including histories made before this policy."""
    original = home / 'original.json'
    candidates = ([original] if original.exists() else []) + sorted(home.glob('*/snapshot.json'))
    for path in candidates:
        receipt = read(path)
        if receipt.get('source') != name:
            continue
        dest = (workspace / receipt['region']['dir']).resolve()
        if dest.parent.parent != home.resolve() or not (dest.parent / 'snapshot.json').is_file():
            continue
        if not ((dest / 'region.json').is_file() and (dest / 'valid.png').is_file() and LS.has_stack(dest)):
            continue
        info = read(dest / 'region.json')
        if info.get('closeups') or info.get('preview') or any(f.get('closeup') for f in info.get('fragments', [])):
            continue
        return receipt
    return None


def retire_strip_comparison(review, baseline):
    """Keep old review evidence without serving anchors against a different strip geometry."""
    return dict(review, schema='annotator-comparison-retired-v1',
                original_schema=review.get('original_schema', review.get('schema')), baseline=baseline['region']['name'],
                reason='Comparison needs rebuilding against the original strip without close-ups.')


def snapshot_region(workspace, region, reason, *, baseline=False):
    """Preserve a draft version, or reuse the strip's one immutable baseline before acceptance."""
    workspace = Path(workspace)
    source = workspace / region['dir']
    name = region['name']
    key = hashlib.sha256(name.encode()).hexdigest()[:20]
    home = workspace / 'region_history' / key
    if baseline:
        # Most accepts already have their baseline. They need neither a new scan/copy
        # nor the global copy slot that a different strip's first acceptance occupies.
        with locked(home / 'history.lock'):
            saved = _strip_baseline(workspace, home, name)
            if saved:
                if not (home / 'original.json').exists() or read(home / 'original.json') != saved:
                    write(home / 'original.json', saved)
                print(f'[orch] status Reusing original strip without close-ups: {name}', flush=True)
                return saved
    # Concurrent full-line copies exhausted D: after the 2026-10-18 reboot. Serialize
    # copies across regions so each space check includes the preceding copy's use.
    print(f'[orch] status Waiting for history-copy slot: {name}', flush=True)
    with locked(workspace / 'region_history/copy.lock', timeout=None), locked(home / 'history.lock'):
        if baseline:
            saved = _strip_baseline(workspace, home, name)
            if saved:
                write(home / 'original.json', saved)
                return saved
            info = read(source / 'region.json')
            if info.get('closeups') or any(f.get('closeup') for f in info.get('fragments', [])):
                raise RuntimeError(f'{name}: no preserved strip without close-ups; restore its original '
                                   'baseline before accepting another close-up.')
        for item in prune_home_locked(workspace, home):
            if item['state'] == 'removed':
                print(f"[orch] status Removed interrupted history copy: {item['bytes']/1024**3:.2f} GiB", flush=True)
        files = sorted(p for p in source.rglob('*') if p.is_file() and '.partial' not in p.name
                       and (not baseline or 'superseded_base' not in p.relative_to(source).parts))
        labels = region_label_files(workspace, name)
        signatures = {str(p): stamp(p) for p in files + labels if p.is_file()}
        identity = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()[:20]
        dest = home / identity
        if (dest / 'snapshot.json').exists():
            return read(dest / 'snapshot.json')
        temp = home / (identity + '.building_' + uuid.uuid4().hex[:8])
        started = time.monotonic()
        total = sum(s[0] for s in signatures.values())
        free = shutil.disk_usage(workspace).free
        reserve = HISTORY_RESERVE_BYTES
        if free < total + reserve:
            raise RuntimeError(f'History needs {total/1024**3:.2f} GiB plus {reserve/1024**3:.0f} GiB free space reserve; '
                               f'only {free/1024**3:.2f} GiB free. Source remains unchanged; free space and retry.')
        copied = 0
        print(f'[orch] status Preserving history of {name}: {total/1024**3:.2f} GiB', flush=True)
        try:
            (temp / 'region').mkdir(parents=True)
            for p in files:
                q = temp / 'region' / p.relative_to(source)
                q.parent.mkdir(parents=True, exist_ok=True)
                if signatures[str(p)][0] >= 128*1024**2:
                    print(f'[orch] status Preserving {name}: {p.name} '
                          f'({copied/1024**3:.2f}/{total/1024**3:.2f} GiB copied)', flush=True)
                shutil.copy2(p, q)
                copied += signatures[str(p)][0]
            for p in labels:
                if p.is_file():
                    (temp / 'labels').mkdir(exist_ok=True)
                    shutil.copy2(p, temp / 'labels' / p.name)
            if any(not Path(p).exists() or stamp(p) != s for p, s in signatures.items()):
                raise RuntimeError(f'{name} changed while preserving its history; no replacement was made. Retry after saving labels.')
            archived = json_safe(dict(region, **read(temp / 'region/region.json')))
            if not archived.get('view'):
                served = next((r for r in read(workspace / 'workspace.json')['regions'] if r['name'] == name), {})
                if served.get('view'):
                    archived['view'] = served['view']
            archived.update(name=name + '_history_' + identity[:10], dir=str(dest / 'region'),
                            pipeline_preview=dict(kind='history', source=name, readonly=True),
                            note=f'Saved version of {name}; {reason}; excluded from training')
            write(temp / 'region/region.json', archived)
            receipt = dict(schema='annotator-region-history-v1', source=name, region=archived,
                           labels=str(dest / 'labels'), reason=reason, identity=identity,
                           created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            write(temp / 'snapshot.json', receipt)
            os.replace(temp, dest)
            print(f'[orch] status History preserved for {name}: {total/1024**3:.2f} GiB '
                  f'in {time.monotonic()-started:.0f}s', flush=True)
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)      # a failed snapshot leaves no copy (2026-10-13: 7 had, ~14 GB)
            raise
        original = home / 'original.json'
        if not original.exists():
            write(original, receipt)
        # Reopen saved labels in a separate namespace. No archive is ever written by the UI.
        for p in (dest / 'labels').glob(name + '_*'):
            q = workspace / 'labels' / (archived['name'] + p.name[len(name):])
            if not q.exists():
                shutil.copy2(p, q)
        publish_region(workspace, archived)
        return receipt


def pack_render(dest, *, name, render_name, sub, segment, scroll, source, preview, note, exploration=None):
    """Publish a finished CT pack before ink. Preserve 21 raw layers at one voxel spacing."""
    dest, sub, segment = Path(dest), Path(sub), Path(segment)
    if (dest / 'region.json').exists():
        return read(dest / 'region.json')
    meta = read(segment / 'meta.json')
    if len(meta.get('scale', [])) != 2 or any(abs(float(v)-1) > .02 for v in meta['scale']):
        raise ValueError('Draft preview requires an unscaled physical node raster.')
    settings = read(sub / 'render/render.json')['settings']
    if float(settings['slice_step']) != 1:
        raise ValueError('Draft preview requires one voxel per layer.')
    layers = sub / 'render' / (render_name + '_layers.zarr') / '0'
    vol = zarr.open(str(layers), mode='r')
    if len(vol.shape) != 3 or vol.shape[0] != 21 or vol.dtype != np.uint8:
        raise ValueError('Draft preview requires 21 unchanged uint8 layers.')
    depth, h, w = map(int, vol.shape)
    flip = read(sub / 'render/orient.json')['inward_is_reversed']
    temp = dest.with_name(dest.name + '.building_' + uuid.uuid4().hex[:8])
    (temp / 'maps').mkdir(parents=True)
    stack = np.lib.format.open_memmap(temp / 'stack.npy', mode='w+', dtype=np.uint8, shape=vol.shape)
    # Geometry validity and raw support are separate; never mark the model's context apron as papyrus.
    valid = np.ones((h, w), bool)
    for axis in ('x', 'y', 'z'):
        a = tifffile.imread(segment / (axis + '.tif'))
        if a.shape != (h, w):
            raise ValueError('Geometry and layers disagree on the preview dimensions.')
        valid &= np.isfinite(a) & (a >= 0)
        del a
    ordered = None
    if flip:
        ordered = zarr.open(str(temp / 'layers.zarr/0'), mode='w', shape=vol.shape, chunks=(21,128,128),
                            dtype=np.uint8, compressor=None, dimension_separator='/', zarr_format=2)
    for y in range(0, h, 128):
        block = np.asarray(vol[:, y:y+128, :])
        if flip:
            block = block[::-1]
        stack[:, y:y+128, :] = block
        valid[y:y+128] &= np.any(block != 0, axis=0)
        if ordered is not None:
            ordered[:, y:y+128, :] = block
    stack.flush()
    del stack
    valid[-1, :] = False
    valid[:, -1] = False
    Image.fromarray(valid.astype(np.uint8)*255).save(temp / 'valid.png')
    shutil.copy2(sub / 'render' / (render_name + '_ct_composite.tif'), temp / 'sheet_ct.tif')
    write(temp / 'maps/catalog.json', [])
    write(temp / 'ledger.json', dict(segment=str(segment), piece_fields=['col0','col1','reflected'], pieces=[[1,w,False]]))
    write(temp / 'layers_report.json', dict(ledger=str(dest / 'ledger.json'), offset_vox=0, step_vox=1))
    reg = dict(name=name, dir=str(dest), width=w, height=h, depth=depth, centre=10, scroll=scroll,
               sheet=name, box=name, line=-1, view=dict(rotate=0), note=note,
               zarr=str(dest / 'layers.zarr/0') if flip else str(layers),
               layers_report=str(dest / 'layers_report.json'),
               fragments=[dict(piece=1, crop=[0,0,w,h], source=[0,0,w,h])],
               pipeline_preview=dict(kind='ct', source=source, readonly=True, segment=str(segment)), preview=preview)
    if exploration:
        reg['exploration'] = exploration
    write(temp / 'region.json', reg)
    os.replace(temp, dest)
    return reg


def add_ink(region, path, label='Ink'):
    """Atomic map arrival; an open draft keeps its CT, camera and depth unchanged."""
    dest = Path(region['dir']) / 'maps'
    dest.mkdir(exist_ok=True)
    temp = dest / ('ink.' + uuid.uuid4().hex + '.partial')
    shutil.copy2(path, temp)
    os.replace(temp, dest / 'ink.tif')
    write(dest / 'catalog.json', [dict(file='ink.tif', group='preview', scale='ink9um', label=label)])
