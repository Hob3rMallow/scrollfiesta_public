"""Stable surface lookups for served fragments while unrelated previews append blocks."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import shutil

import proximity_cache as PC
from workspace_lock import write_json_atomic as write


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def relevant_blocks(blocks, fragments):
    """Exactly the possible last-starting-block choices of surface_lookup/searchsorted.

    Keep the predecessor even if it ends before the fragment: it shadows an older
    overlapping block, and dropping it would turn an unlocated pixel into a match.
    """
    ordered = sorted(blocks, key=lambda b: b['col0'])
    starts = [b['col0'] for b in ordered]
    keep = set()
    for f in fragments:
        lo, _, hi, _ = f['source']
        a, b = max(0, bisect_right(starts, lo) - 1), bisect_left(starts, hi)
        keep.update(range(a, b))
    return [ordered[i] for i in sorted(keep)]


def resolved_blocks(report):
    seen, blocks = set(), []
    for item in report['blocks']:
        path = Path(item['ledger']).resolve()
        if str(path).lower() in seen:
            continue
        seen.add(str(path).lower())
        window = read(path).get('window', {})
        blocks.append(dict(ledger=str(path), col0=int(window.get('col0', item['col0'])),
                           col1=int(window.get('col1', item['col1']))))
    return blocks


def snapshot(reg, cache_dir, root, lookup_implementation):
    source = (Path(root) / reg['layers_report']).resolve()
    blocks = relevant_blocks(resolved_blocks(read(source)), reg['fragments'])
    report = dict(blocks=blocks, grid=dict(shape_hw=[max(f['source'][3] for f in reg['fragments']),
                                                    max(f['source'][2] for f in reg['fragments'])]))
    path = Path(cache_dir) / 'geometry' / (PC.digest(report) + '.json')
    if not path.exists():
        write(path, report)
    oc = dict(sheet_blocks_report=str(path))
    geometry = PC.surface_identity(oc, root)
    geometry.update(lookup_sha256=PC.sha(lookup_implementation), filter_sha256=PC.sha(__file__),
                    source_report=str(source), selected_blocks=blocks)
    return oc, geometry


def equivalent_legacy_geometry(old, new, fragments):
    """Prove a whole-report cache still maps this strip identically after append-only previews.

    The old cache saved each ledger hash in original report order. Reconstruct its
    lookup only when every ledger is unchanged and contains its own column window.
    """
    if old.get('lookup_sha256') != new.get('lookup_sha256'):
        return False
    if any(old.get('files', {}).get(p) != stamp for p, stamp in new['files'].items()):
        return False
    blocks = []
    for p, checksum in old['metadata'].items():
        if not p.endswith('_ledger.json'):
            continue
        if not Path(p).is_file() or PC.sha(p) != checksum:
            return False
        window = read(p).get('window', {})
        if 'col0' not in window or 'col1' not in window:
            return False
        blocks.append(dict(ledger=str(Path(p).resolve()), col0=int(window['col0']), col1=int(window['col1'])))
    return bool(blocks) and relevant_blocks(blocks, fragments) == new['selected_blocks']


def reuse_equivalent_cache(query, reg, shape, geometry, cache_dir):
    """Retain exact distances already computed before an unrelated preview was appended."""
    # This is Proximity.query's identity schema. Never reuse across implementation changes.
    identity = dict(schema=1, candidate=query.identity, geometry=geometry,
                    region={k: reg[k] for k in ('width', 'height', 'fragments')},
                    label_shape=list(shape), implementation=PC.sha(PC.__file__))
    folder = Path(cache_dir)
    key = PC.digest(identity)
    target = folder / (key + '.npy')
    if target.exists():
        return
    for path in folder.glob('*.json'):
        meta = read(path)
        old = meta.get('identity', {})
        if any(old.get(k) != v for k, v in identity.items() if k != 'geometry'):
            continue
        if not equivalent_legacy_geometry(old['geometry'], geometry, reg['fragments']):
            continue
        data = path.with_suffix('.npy')
        if not data.is_file() or PC.sha(data) != meta['sha256']:
            raise ValueError(f'Invalid existing distance cache: {data}')
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(data, target)
        write(folder / (key + '.json'), dict(identity=identity, sha256=meta['sha256'], pixels=meta['pixels'],
                                            reused_from=str(path), proof='same referenced ledgers, file stamps and lookup'))
        return
