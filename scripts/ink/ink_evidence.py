"""Input snapshots shared by fine-tune map production and the ink investigator."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
import uuid
import zipfile

import numpy as np


def native_path(path):
    """Use Windows extended paths for deeply nested map evidence and atomic temporaries."""
    value = os.path.abspath(os.fspath(path))
    if os.name != 'nt' or value.startswith('\\\\?\\'):
        return Path(value)
    return Path('\\\\?\\UNC\\' + value[2:] if value.startswith('\\\\') else '\\\\?\\' + value)


def sha256(path):
    h = hashlib.sha256()
    with native_path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def volume_stamp(path):
    """Detect replacement or in-place updates without rereading an entire CT volume per map.

    Chunk names, byte sizes and nanosecond modification times are pinned, together with metadata contents.
    This is a local change detector, not a cryptographic hash of the CT voxels.
    """
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    if path.is_file():
        files = [(path, path.stat())]
    else:
        # Windows directory entries already carry size and nanosecond mtime.
        # Retain those stats instead of opening every chunk again through Path.stat.
        # Sort the same Path objects as the original rglob implementation: the stamp
        # format and ordering stay unchanged, including Windows' case ordering.
        files, pending = [], [path]
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_file():
                        files.append((Path(entry.path), entry.stat()))
                    elif entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
        files.sort(key=lambda item: item[0])
    for p, st in files:
        h.update(json.dumps([p.name if p == path else p.relative_to(path).as_posix(), st.st_size,
                             st.st_mtime_ns], separators=(',', ':')).encode())
        if p.name in ('.zarray', '.zattrs', '.zgroup', 'zarr.json'):
            h.update(p.read_bytes())
    return dict(path=str(path), files=len(files), stamp=h.hexdigest())


def json_region(reg):
    return json.loads(json.dumps(reg, default=str))


def window_record(window, format=None):
    """Fingerprint all CT and labels, tiling bounded windows without materializing them.

    Older records retain their original byte order. The tile format can also be
    recomputed from dense windows by the investigator; it covers every pixel.
    """
    if format is None and getattr(window.vol, 'bounded', False):
        format = 'window-tiles-v1'
    if format not in (None, 'window-tiles-v1'):
        raise ValueError(f'unknown training window fingerprint {format!r}')
    h = hashlib.sha256()
    for a in (window.vol, window.lab):
        if format is None:
            a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(json.dumps(a.shape).encode())
        if format is None:
            h.update(memoryview(a).cast('B'))
        else:
            h.update(b'window-tiles-v1:128')
            rows, cols = a.shape[-2:]
            for y in range(0, rows, 128):
                for x in range(0, cols, 128):
                    key = (slice(y, min(rows, y+128)), slice(x, min(cols, x+128)))
                    if len(a.shape) == 3:
                        key = (slice(None),)+key
                    tile = np.ascontiguousarray(a[key])
                    h.update(memoryview(tile).cast('B'))
    return dict(shape=list(window.vol.shape), ink=len(window.pos), background=len(window.neg), sha256=h.hexdigest(),
                **({'format': format} if format else {}))


def window_records(windows, *, workers=None, progress=None):
    """The same complete window fingerprints, with independent bounded caches.

    Sampled training shares one LRU; concurrent evidence readers must not mutate
    that LRU. Each worker gets a shallow window/view copy and at most 64 MiB of
    private tile cache. Source reads already support training's parallel prefetch.
    No training arrays, masks, RNG state or fingerprint byte order are changed.
    """
    from concurrent.futures import ThreadPoolExecutor
    import copy
    from ink_training_window import WindowVolume, VolumeCache
    windows=list(windows)
    workers=max(1,min(8,int(os.environ.get('RV2A_EVIDENCE_WORKERS','4') if workers is None else workers)))
    workers=min(workers,max(1,len(windows)))
    def one(window):
        if isinstance(window.vol,WindowVolume):
            private=copy.copy(window)
            private.vol=copy.copy(window.vol)
            cache=window.vol.cache
            private.vol.cache=VolumeCache(min(cache.max_bytes,64<<20),tile=cache.tile,workers=1)
            return window_record(private)
        return window_record(window)
    def collect(records):
        result=[]
        for done,record in enumerate(records,1):
            result.append(record)
            if progress:progress(done,len(windows))
        return result
    if workers==1 or not any(isinstance(w.vol,WindowVolume) for w in windows):
        return collect(map(window_record,windows))
    with ThreadPoolExecutor(workers) as pool:
        return collect(pool.map(one,windows))


def atomic_json(path, doc):
    path = native_path(path)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(doc, indent=1), encoding='utf-8')
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def write_map_evidence(path, reg, rects, valid, bad, model_path, model_sha, source):
    """Commit the manifest last: interrupted map/mask publication cannot validate against an old manifest."""
    import sheet_colour_mask as SCM
    path = Path(path)
    masks = path.with_name(path.name + '.inputs.' + uuid.uuid4().hex + '.npz')
    np.savez_compressed(native_path(masks), shape=np.asarray(valid.shape), valid=np.packbits(valid), bad=np.packbits(bad))
    doc = dict(format='ink_map_evidence_v1', region=json_region(reg), rects=rects,
               model=str(Path(model_path).resolve()), model_sha256=model_sha, map_sha256=sha256(path),
               masks=masks.name, masks_sha256=sha256(masks), volume=source,
               sheet_colour_mask=SCM.inference_identity(reg))
    atomic_json(str(path) + '.evidence.json', doc)
    return doc


def _packed_mask(mask, max_pixels=1 << 20):
    """The exact flattened np.packbits stream, including non-byte-aligned rows."""
    h, w = map(int, mask.shape)
    pending = np.empty(0, bool)
    rows = max(1, max_pixels//max(1, w))
    for y in range(0, h, rows):
        for x in range(0, w, max_pixels):
            bits = (np.asarray(mask[y:min(h, y+rows), x:min(w, x+max_pixels)]) != 0).reshape(-1)
            if pending.size:
                bits = np.concatenate((pending, bits))
            count = len(bits)//8*8
            if count:
                yield np.packbits(bits[:count]).tobytes()
            pending = bits[count:].copy()
    if pending.size:
        yield np.packbits(pending).tobytes()


def write_map_evidence_stream(path, reg, rects, valid, bad, model_path, model_sha, source):
    """Publish the existing v1 NPZ contract using bounded mask reads."""
    import sheet_colour_mask as SCM
    if tuple(valid.shape) != tuple(bad.shape):
        raise ValueError('map input mask shapes differ')
    path = Path(path)
    masks = path.with_name(path.name+'.inputs.'+uuid.uuid4().hex+'.npz')
    shape = tuple(map(int, valid.shape))
    try:
        with zipfile.ZipFile(native_path(masks), 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            with archive.open('shape.npy', 'w', force_zip64=True) as out:
                np.lib.format.write_array(out, np.asarray(shape, np.int64), allow_pickle=False)
            for name, mask in (('valid', valid), ('bad', bad)):
                with archive.open(name+'.npy', 'w', force_zip64=True) as out:
                    np.lib.format.write_array_header_1_0(out, dict(descr='|u1', fortran_order=False,
                                                                  shape=((shape[0]*shape[1]+7)//8,)))
                    for chunk in _packed_mask(mask):
                        out.write(chunk)
        doc = dict(format='ink_map_evidence_v1', region=json_region(reg), rects=rects,
                   model=str(Path(model_path).resolve()), model_sha256=model_sha, map_sha256=sha256(path),
                   masks=masks.name, masks_sha256=sha256(masks), volume=source,
                   sheet_colour_mask=SCM.inference_identity(reg))
        atomic_json(str(path)+'.evidence.json', doc)
    except BaseException:
        native_path(masks).unlink(missing_ok=True)
        raise
    return doc


def load_map_evidence(path, model_path, root, cache=None):
    path = Path(path)
    manifest = native_path(str(path) + '.evidence.json')
    if not manifest.exists():
        raise ValueError(f'{path.name}: no inference input snapshot; regenerate maps for this run before explaining it')
    doc = json.loads(manifest.read_text(encoding='utf-8'))
    if doc.get('format') != 'ink_map_evidence_v1':
        raise ValueError(f'{path.name}: unsupported inference input snapshot')
    cache = {} if cache is None else cache

    def digest(p):
        p = Path(p).resolve()
        key = ('hash', str(p))
        if key not in cache:
            cache[key] = sha256(p)
        return cache[key]

    masks = path.parent / doc['masks']
    if masks.parent.resolve() != path.parent.resolve():
        raise ValueError('inference masks must be beside the map')
    for p, expected in ((path, doc['map_sha256']), (masks, doc['masks_sha256']), (model_path, doc['model_sha256'])):
        if digest(p) != expected:
            raise ValueError(f'{Path(p).name}: content differs from the map input snapshot; regenerate this map')
    reg = dict(doc['region'], path=path.parent.parent)
    import sheet_colour_mask as SCM
    if doc.get('sheet_colour_mask')!=SCM.inference_identity(reg):
        raise ValueError(f'{path.name}: sheet ownership differs from the map input snapshot; regenerate this map')
    import sys
    if str(Path(__file__).resolve().parents[1]) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import toolchain_env as TE                    # a zarr path written on another machine, re-based here
    source_path = TE.local_path(reg['zarr'], root=Path(root))
    key = ('volume', str(source_path.resolve()))
    if key not in cache:
        cache[key] = volume_stamp(source_path)
    if cache[key] != doc['volume']:
        raise ValueError(f'{path.name}: source volume changed since inference; regenerate this map')
    with np.load(native_path(masks)) as a:
        shape = tuple(int(x) for x in a['shape'])
        if shape != (reg['height'], reg['width']):
            raise ValueError('inference mask dimensions do not match its geometry')
        n = int(np.prod(shape))
        valid = np.unpackbits(a['valid'], count=n).reshape(shape).astype(bool)
        bad = np.unpackbits(a['bad'], count=n).reshape(shape).astype(bool)
    return doc, reg, valid, bad
