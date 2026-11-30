"""Read verified additive-repair counts without decoding every fixed-mask TIFF.

The windowed repair publishes per-cube counts and output hashes, then hard-links
each owning window's immutable TIFF into f0_fixed. This reader verifies that
provenance and current file identity/size/time. Any inconsistency returns no
index, so callers retain their ordinary TIFF scan. No model input is generated.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

C = 128
CUBE = re.compile(r'^z(\d{5})_y(\d{5})_x(\d{5})$')
OWNER = re.compile(r'^[A-Za-z0-9_-]+$')


def integer(value, label, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f'Invalid {label}')
    return value


def regular(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
        raise ValueError(f'Not a regular immutable input: {path}')
    return s


def plain_directory(path):
    s = path.lstat()
    if not stat.S_ISDIR(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
        raise ValueError(f'Linked or missing input directory: {path}')


def read_receipt(path, expected=None):
    regular(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'Receipt hash mismatch: {path}')
    receipt = json.loads(data)
    if not isinstance(receipt, dict):
        raise ValueError(f'Receipt must be an object: {path}')
    if receipt.get('status') != 'complete' or receipt.get('erased_voxels') != 0:
        raise ValueError(f'Incomplete or non-additive receipt: {path}')
    return receipt, digest


def span(value, label, layers):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f'Invalid {label}')
    lo, hi = (integer(v, label, layers-1) for v in value)
    if lo > hi:
        raise ValueError(f'Reversed {label}')
    return lo, hi


def coordinates(cid):
    match = CUBE.fullmatch(cid)
    if not match:
        raise ValueError(f'Invalid cube ID: {cid}')
    xyz = tuple(int(v) for v in match.groups())
    if any(v % C for v in xyz):
        raise ValueError(f'Off-grid cube ID: {cid}')
    return xyz


def completion_upper_ns(stamp):
    """Upper edge of the receipt's microsecond, without float timestamp loss.

    NTFS retains 100 ns timestamps. A write preceding datetime.isoformat() can
    otherwise look fractionally newer than its microsecond-truncated receipt.
    """
    elapsed = stamp - datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
    return ((elapsed.days*86400 + elapsed.seconds)*1_000_000 + elapsed.microseconds)*1000 + 999


def load_index(mask):
    """Return counts and their pinned owning-window records; no TIFF payload reads."""
    mask = Path(mask)
    plain_directory(mask)
    plain_directory(mask.parent)
    job = mask.parent.parent
    windows_root = job / 'f0_windows'
    plain_directory(windows_root)
    merged, merged_sha = read_receipt(mask.parent / 'repair_receipt.json')
    if merged.get('schema') != 'region-job-windowed-additive-repair-v1':
        raise ValueError('No supported windowed fixed-mask receipt')
    mapping, windows = merged['layer_window'], merged['windows']
    if not isinstance(mapping, dict) or not isinstance(windows, dict) or not mapping or not windows:
        raise ValueError('Missing window ownership')
    n_layers = len(mapping)
    if set(mapping) != {str(i) for i in range(n_layers)} or set(mapping.values()) != set(windows):
        raise ValueError('Incomplete window ownership')
    records, all_ids, owner_core = {}, set(), {}
    receipt_bytes = 0
    for owner, description in windows.items():
        if not isinstance(owner, str) or not OWNER.fullmatch(owner):
            raise ValueError('Invalid window name')
        lo, hi = span(description['layers'], 'window layers', n_layers)
        first, last = span(description['core'], 'window core', n_layers)
        if first < lo or last > hi:
            raise ValueError('Window core leaves its layers')
        for i in range(first, last+1):
            if i in owner_core or mapping[str(i)] != owner:
                raise ValueError('Overlapping or inconsistent window cores')
            owner_core[i] = owner
        folder = windows_root / f'{owner}_fixed'
        plain_directory(folder)
        plain_directory(folder / 'cubes_PRED')
        receipt_path = folder / 'repair_receipt.json'
        r, _ = read_receipt(receipt_path, description['receipt_sha256'])
        receipt_bytes += receipt_path.stat().st_size
        if r.get('schema') != 'socratic-additive-repair-v1':
            raise ValueError('Unexpected owning-window receipt schema')
        if (not isinstance(r.get('plan'), dict) or not isinstance(r.get('cubes'), dict)
                or not isinstance(r.get('output_files'), list) or not isinstance(r['plan'].get('cube_ids'), list)):
            raise ValueError('Malformed owning-window inventory')
        execution = r['plan']['native_execution']
        if (not isinstance(execution, dict) or execution.get('window') != owner or execution.get('layers') != [lo, hi]
                or execution.get('core_layers') != [first, last]):
            raise ValueError('Window plan disagrees with merged ownership')
        stamp = datetime.datetime.fromisoformat(r['completed_utc'])
        if stamp.tzinfo is None:
            raise ValueError('Window completion time lacks a timezone')
        outputs = {}
        for entry in r['output_files']:
            rel = entry['path']
            cid = Path(rel).stem
            if rel.replace('\\', '/') != f'cubes_PRED/{cid}.tif' or cid in outputs:
                raise ValueError('Duplicate or invalid window output path')
            coordinates(cid)
            if integer(entry['bytes'], 'output byte count') == 0:
                raise ValueError('Empty fixed-mask output file')
            if not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
                raise ValueError('Invalid output digest')
            outputs[cid] = entry
        if (set(outputs) != set(r['cubes']) or set(outputs) != set(r['plan']['cube_ids'])
                or len(r['plan']['cube_ids']) != len(outputs)):
            raise ValueError('Window count/output inventory mismatch')
        counts = {}
        for cid, row in r['cubes'].items():
            before = integer(row['foreground_before'], 'foreground count', C**3)
            added = integer(row['added_voxels'], 'added count', C**3)
            erased = integer(row['erased_voxels'], 'erased count', 0)
            counts[cid] = integer(before+added-erased, 'repaired foreground count', C**3)
        records[owner] = dict(folder=folder, completed_ns=completion_upper_ns(stamp), counts=counts, outputs=outputs,
                              rows=r['cubes'], layers=(lo, hi))
        all_ids.update(outputs)
    if set(owner_core) != set(range(n_layers)) or len(all_ids) != integer(merged['cubes'], 'merged cube count'):
        raise ValueError('Merged cube coverage differs from window inventory')
    origins = {cid: coordinates(cid) for cid in all_ids}
    axes = [sorted({p[k] for p in origins.values()}) for k in range(3)]
    if (not all(axes) or len(axes[0]) != n_layers or len(all_ids) != len(axes[0])*len(axes[1])*len(axes[2])
            or any(any(b-a != C for a, b in zip(v, v[1:])) for v in axes)):
        raise ValueError('Fixed-mask inventory is not the declared contiguous box')
    z0 = axes[0][0]
    index, total_added = {}, 0
    for owner, record in records.items():
        lo, hi = record['layers']
        expected = {cid for cid, p in origins.items() if lo <= (p[0]-z0)//C <= hi}
        if set(record['counts']) != expected:
            raise ValueError('Window cube coordinates disagree with its layer interval')
    for cid, origin in origins.items():
        owner = mapping[str((origin[0]-z0)//C)]
        r = records[owner]
        if cid not in r['counts']:
            raise ValueError('Missing owning-window cube')
        index[cid] = dict(count=r['counts'][cid], bytes=r['outputs'][cid]['bytes'],
                          sha256=r['outputs'][cid]['sha256'], original=r['folder']/'cubes_PRED'/f'{cid}.tif',
                          completed_ns=r['completed_ns'])
        total_added += r['rows'][cid]['added_voxels']
    if total_added != integer(merged['added_voxels'], 'merged added count'):
        raise ValueError('Merged additive count differs from its owning windows')
    present = {p.stem for p in mask.glob('*.tif')}
    if present != all_ids:
        raise ValueError('Current mask cube inventory differs from the receipt')
    return index, dict(merged_receipt_sha256=merged_sha, window_receipts=len(records), receipt_bytes=receipt_bytes,
                       ledger_cubes=len(index))


def select_nonempty(mask, chunks):
    """(ordered selection, report), or (None, failure report) for TIFF fallback."""
    started = time.monotonic()
    try:
        mask = Path(mask)
        index, report = load_index(mask)
        selected = []
        for key in chunks:
            if len(key) != 3 or any(type(v) is not int or v < 0 for v in key):
                raise ValueError('Invalid requested chunk')
            cid = f'z{key[0]*C:05d}_y{key[1]*C:05d}_x{key[2]*C:05d}'
            if cid not in index:
                raise ValueError(f'Requested chunk is outside fixed-mask receipt: {cid}')
            item = index[cid]
            current, original = regular(mask/f'{cid}.tif'), regular(item['original'])
            if (not os.path.samestat(current, original) or not current.st_ino
                    or current.st_size != item['bytes'] or original.st_size != item['bytes']
                    or current.st_mtime_ns > item['completed_ns'] or original.st_mtime_ns > item['completed_ns']):
                raise ValueError(f'Fixed cube identity, size or modification time changed: {cid}')
            if item['count']:
                selected.append(key)
        report.update(ok=True, requested=len(chunks), nonempty=len(selected), seconds=round(time.monotonic()-started, 3))
        return selected, report
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        return None, dict(ok=False, reason=str(error), seconds=round(time.monotonic()-started, 3))


def selftest():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root/'scripts'))
    from selftest_scratch import scratch

    def fixture(base):
        mask = base/'f0_fixed/cubes_PRED'
        mask.mkdir(parents=True)
        ids = [f'z{z:05d}_y00000_x{x:05d}' for z in (0, C) for x in (0, C)]
        merged = dict(schema='region-job-windowed-additive-repair-v1', status='complete', erased_voxels=0,
                      added_voxels=1, cubes=4, layer_window={'0':'A','1':'B'}, windows={})
        for owner, core in (('A',0),('B',1)):
            folder = base/'f0_windows'/f'{owner}_fixed'
            (folder/'cubes_PRED').mkdir(parents=True)
            outputs, counts = [], {}
            for i, cid in enumerate(ids):
                p = folder/'cubes_PRED'/f'{cid}.tif'
                p.write_bytes(bytes([i]))
                counts[cid] = dict(foreground_before=int(i == 1), added_voxels=int(i == 2), erased_voxels=0)
                outputs.append(dict(path=f'cubes_PRED/{cid}.tif', bytes=1, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
                if i//2 == core:
                    os.link(p, mask/p.name)
            r = dict(schema='socratic-additive-repair-v1', status='complete', erased_voxels=0, cubes=counts,
                     completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), output_files=outputs,
                     plan=dict(cube_ids=ids, native_execution=dict(window=owner,layers=[0,1],core_layers=[core,core])))
            data = json.dumps(r).encode()
            (folder/'repair_receipt.json').write_bytes(data)
            merged['windows'][owner] = dict(layers=[0,1],core=[core,core],receipt_sha256=hashlib.sha256(data).hexdigest())
        (mask.parent/'repair_receipt.json').write_text(json.dumps(merged))
        return mask

    chunks = [(0,0,0),(0,0,1),(1,0,0),(1,0,1)]
    with scratch('fixed_mask_index') as temp:
        mask = fixture(temp/'valid')
        selected, report = select_nonempty(mask, list(reversed(chunks)))
        assert report['ok'] and selected == [(1,0,0),(0,0,1)]
        assert select_nonempty(mask, [(0,0,0),(1,0,1)])[0] == []
        assert select_nonempty(mask, [(2,0,0)])[0] is None
        precise = fixture(temp/'timestamp_precision')
        receipt = json.loads((precise.parent.parent/'f0_windows/A_fixed/repair_receipt.json').read_text())
        limit = completion_upper_ns(datetime.datetime.fromisoformat(receipt['completed_utc']))
        p = precise/'z00000_y00000_x00128.tif'
        os.utime(p, ns=(limit, limit))
        assert select_nonempty(precise, chunks)[0] == [(0,0,1),(1,0,0)]
        os.utime(p, ns=(limit+1, limit+1))
        assert select_nonempty(precise, chunks)[0] is None
        for fault in ('missing','replaced','touched','hash','count','coverage','malformed'):
            mask = fixture(temp/fault)
            p = mask/'z00000_y00000_x00128.tif'
            if fault in ('missing','replaced'):
                p.unlink()
                if fault == 'replaced': p.write_bytes(b'\x01')
            elif fault == 'touched':
                os.utime(p, (time.time()+10,time.time()+10))
            elif fault == 'malformed':
                (mask.parent/'repair_receipt.json').write_text('[]')
            else:
                receipt_path = mask.parent.parent/'f0_windows/A_fixed/repair_receipt.json'
                r = json.loads(receipt_path.read_text())
                if fault in ('hash','count'): r['cubes']['z00000_y00000_x00128']['foreground_before'] = C**3+1
                else: r['plan']['cube_ids'].pop()
                data = json.dumps(r).encode();receipt_path.write_bytes(data)
                if fault != 'hash':
                    top = mask.parent/'repair_receipt.json';m = json.loads(top.read_text())
                    m['windows']['A']['receipt_sha256'] = hashlib.sha256(data).hexdigest()
                    top.write_text(json.dumps(m))
            selected, report = select_nonempty(mask, chunks)
            assert selected is None and not report['ok'], fault
    print('fixed_mask_index selftest PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mask', nargs='?', type=Path)
    parser.add_argument('--box', nargs=6, type=int)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if args.mask is None or args.box is None or any(v%C for v in args.box):
        parser.error('Supply mask and a 128-aligned --box z0 z1 y0 y1 x0 x1')
    b = args.box
    chunks = [(z//C,y//C,x//C) for z in range(b[0],b[1],C) for y in range(b[2],b[3],C) for x in range(b[4],b[5],C)]
    selected, report = select_nonempty(args.mask, chunks)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if selected is not None else 1)


if __name__ == '__main__':
    main()
