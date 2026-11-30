"""A big sheet's annotator inputs from its region_ink_all block run -- no whole-sheet export or render.

2026-10-06: the PHerc1203 z-tall sheet (785,140 x 5,728) cannot be exported whole beside the running 21^3 jobs
("out of memory for a 785141 x 5729 node grid"), and the 21^3 sheets will be bigger.  Every block of its ink run
already has the villa vc_render_tifxyz render of its sheet window (b<k>/l21.zarr, blosc) and its sheet-grid CT and
mask; this assembles exactly what readerv2_vcrender.py's sheetvol / ctpage stages would have written, with every pixel
mapping done by the C tools:
  1. each block's render copied uncompressed (each stored chunk blosc-decoded, byte for byte: the C reader takes
     uncompressed Zarr v2 only);
  2. sheet_layers --canvas-to-sheet-zarr on it (the block's ledger: canvas -> the block's sheet window, mirror-imaged
     pieces un-reflected) -> the block's sheet-grid volume;
  3. the block volumes copied into one sheet-grid volume, chunk by chunk (a chunk straddling two blocks is read,
     given this block's own columns, written back); blocks are cut in empty columns, so no pixel has two sources;
  4. the sheet mask and the CT page composed from the blocks' own sheet rasters by sheet_layers --sheet-compose;
  5. the report, with verify_vs_render: the sheet volume against every block volume at sampled mask pixels (equal)
     and at sampled pixels outside the mask (zero).
Outputs in <out> = output/ink_vcrender_20260929/boxes/<box>: <tag>_layers.zarr, <tag>_layers_mask.tif,
<tag>_layers_report.json, <tag>_vcrender_ct.tif -- after which readerv2_vcrender.py's sheetvol stage returns at once
and its ctpage stage only cuts the CT strip page.

    python/.venv/Scripts/python.exe scripts/ink/sheet_from_blocks.py <configs/ink/readerv2_vcrender_<box>.json>
    python/.venv/Scripts/python.exe scripts/ink/sheet_from_blocks.py --selftest
"""
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import layer_array as LA

ROOT = Path(__file__).resolve().parents[2]
CH = 128                       # the C converter's chunk (RT_OUT_CHUNK) in rows and columns


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def rpath(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def thread_budget():
    """The orchestrator sets VESUVIUS_THREADS for the whole process tree."""
    n = int(os.environ.get('VESUVIUS_THREADS', os.environ.get('OMP_NUM_THREADS', '16')))
    if not 1 <= n <= 64:
        raise ValueError('Sheet intake CPU claim must be between 1 and 64')
    return n


def volume_workers(budget):
    """(block converters, threads each) for a thread budget: up to 8 converters (2026-10-16, user "Kill it. Fix it.":
    4 converters on a 1-thread intake claim left PHerc0306B's 27 blocks to one converter; a block's decode + convert is
    mostly I/O, so more blocks in flight beat more threads per block)."""
    outer = min(8, budget)
    return outer, max(1, budget // outer)


@contextmanager
def volume_lock(path, wait_s=7200):
    """One writer per sheet; the OS releases this lock if the process dies."""
    import errno
    import msvcrt
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        start=time.monotonic();said=False
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError as e:
                if e.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):raise
                if time.monotonic()-start >= wait_s:
                    raise RuntimeError(f'Sheet volume is still being prepared: {path}') from e
                if not said:log(f'Waiting for the existing sheet-volume writer: {path}');said=True
                time.sleep(min(2,wait_s))
        try:
            yield
        finally:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


# ------------------------------------------------------------------------------------------------ 1. uncompressed
def decompress_array(src, dst, threads=None):
    """Zarr v2 array dir src (any numcodecs compressor) -> dst, the same array uncompressed (compressor null), every
    stored chunk decoded byte for byte under its own key; absent chunks stay absent (fill 0)."""
    import numcodecs
    threads = thread_budget() if threads is None else min(threads, thread_budget())
    # Parallel chunk decoders must not each start a second CPU pool.
    numcodecs.blosc.set_nthreads(1)
    meta = read(Path(src) / '.zarray')
    codec = numcodecs.get_codec(meta['compressor']) if meta.get('compressor') else None
    nbytes = int(np.prod(meta['chunks'])) * np.dtype(meta['dtype']).itemsize
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    out = dict(meta, compressor=None)
    (dst / '.zarray').write_text(json.dumps(out, indent=2) + '\n')
    keys = []
    for dp, _, fs in os.walk(src):
        for f in fs:
            if not f.startswith('.'):
                keys.append(Path(dp, f).relative_to(src))

    def one(k):
        raw = (Path(src) / k).read_bytes()
        b = codec.decode(raw) if codec else raw
        b = bytes(b)
        if len(b) != nbytes:
            raise RuntimeError(f'{src}/{k}: {len(b)} bytes decoded, want {nbytes}')
        o = dst / k
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes(b)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, keys))
    return len(keys)


# ------------------------------------------------------------------------------------------------ 3. merge
def chunk_path(arr, cy, cx):
    return Path(arr) / f'0.{cy}.{cx}'


def merge_block(block_arr, sheet_arr, col0, width, D, threads=None, exe=None):
    """The block's sheet-grid volume (C converter output: (D, H, w) uncompressed, chunks (D, 128, 128), '.' keys)
    into the whole sheet's (same format) at column col0; only the block's own columns [0, width) are written, so a
    chunk shared with a neighbouring block keeps the neighbour's columns.  2026-10-08: a chunk that IS a whole sheet
    chunk (col0 on the 128 grid, the chunk inside the block) is hard-linked -- the same bytes, nothing copied (the
    PHerc0211 fix intake spent most of 30 minutes copying them); 2026-10-09: the links on 16 threads (one at a time,
    82k links took ~4 min on the PHerc0211 fix2 sheet).  Returns (chunks written, chunks linked)."""
    if (Path(block_arr)/'zarr.json').exists() and not (Path(block_arr)/'.zarray').exists():
        return merge_sharded_block(block_arr,sheet_arr,col0,width,D,threads,exe)
    if (Path(sheet_arr)/'zarr.json').exists() and not (Path(sheet_arr)/'.zarray').exists():
        raise ValueError('v2 blocks must be converted before merging into sharded storage')
    n = 0
    files, todo = [], []
    for f in sorted(Path(block_arr).iterdir()):
        if f.name.startswith('.'):
            continue
        _, cy, bx = (int(v) for v in f.name.split('.'))
        b0 = bx * CH                                          # block columns of this chunk: [b0, b0 + 128)
        b1 = min(b0 + CH, width)
        if b1 <= b0:
            continue
        p = chunk_path(sheet_arr, cy, (col0 + b0) // CH)
        if col0 % CH == 0 and b1 - b0 == CH and not p.exists():
            files.append((f, p))                              # a whole sheet chunk of this block alone: a link
        else:
            todo.append((f, cy, b0, b1))

    def link_one(fp):
        try:
            os.link(*fp)
            return None
        except OSError:                                       # a complete chunk on another drive: copy once
            if fp[1].exists():
                return fp
            shutil.copyfile(*fp)
            return False
    with ThreadPoolExecutor(thread_budget() if threads is None else min(threads, thread_budget())) as ex:
        results = list(ex.map(link_one, files))
    failed = [r for r in results if isinstance(r, tuple)]
    copied = sum(r is False for r in results)
    linked = len(files) - len(failed) - copied
    n += copied
    for f, p in failed:
        _, cy, bx = (int(v) for v in f.name.split('.'))
        todo.append((f, cy, bx * CH, min(bx * CH + CH, width)))
    for f, cy, b0, b1 in todo:
        blk = np.frombuffer(f.read_bytes(), np.uint8).reshape(D, CH, CH)
        g0, g1 = col0 + b0, col0 + b1                         # global columns
        for gx in range(g0 // CH, (g1 - 1) // CH + 1):
            s0, s1 = max(g0, gx * CH), min(g1, gx * CH + CH)
            if s1 <= s0:
                continue
            part = blk[:, :, s0 - g0:s1 - g0]                 # chunk column of global s: s - g0
            p = chunk_path(sheet_arr, cy, gx)
            if p.exists():
                cur = np.frombuffer(p.read_bytes(), np.uint8).reshape(D, CH, CH).copy()
            else:
                if not part.any():
                    continue
                cur = np.zeros((D, CH, CH), np.uint8)
            cur[:, :, s0 - gx * CH:s1 - gx * CH] = part
            if p.exists():
                p.unlink()                                    # a hard link: never write through to its block
            p.write_bytes(cur.tobytes())
            n += 1
    return n, linked


MERGE_CAPABILITY = 'merge_sheet_blocks'   # sheet_layers --merge-sheet-blocks: merge_block's v2 path in C (2026-10-28)


def engine_capabilities(path):
    """The capabilities configs/engines.json declares for this binary (any role, record or candidate)."""
    reg = read(ROOT / 'configs' / 'engines.json')
    want = Path(path).resolve()
    caps = set()
    for r in reg['roles'].values():
        for e in [r.get('record', {})] + r.get('candidates', []) + r.get('alternatives', []):
            if e.get('path') and (ROOT / e['path']).resolve() == want:
                caps.update(e.get('capabilities', []))
    return sorted(caps)


def merge_blocks_native(exe, sheet_arr, items, list_path, threads=None):
    """[(chunks written, chunks linked)] of merge_block for each (block_arr, col0, width) of items, merged in that order
    by `exe --merge-sheet-blocks` (src/common/sheet_merge.c, 2026-10-28): merge_block's files and counts, the sheet's
    chunks on OMP threads (the PHerc0358 32^3 intake's Python merge copied 381,044 chunks in 4,959 s).  v2 blocks and
    sheet only; the sharded path stays merge_sharded_block."""
    budget = thread_budget() if threads is None else min(threads, thread_budget())
    Path(list_path).write_text(''.join(f'{int(c0)} {int(w)} {Path(b)}\n' for b, c0, w in items), encoding='utf-8')
    r = subprocess.run([str(exe), '--merge-sheet-blocks', str(sheet_arr), f'@{list_path}'], capture_output=True,
                       text=True, env=dict(os.environ, OMP_NUM_THREADS=str(budget), OMP_THREAD_LIMIT=str(budget)))
    if r.returncode:
        raise RuntimeError(f'native block merge failed (exit {r.returncode}): {r.stderr[-4000:]}')
    out = json.loads(r.stdout)
    if len(out['blocks']) != len(items):
        raise RuntimeError(f'native block merge returned {len(out["blocks"])} blocks for {len(items)}')
    return [(int(b['written']), int(b['linked'])) for b in out['blocks']]


def merge_sharded_block(block_arr,sheet_arr,col0,width,D,threads=None,exe=None):
    """Link aligned shards; the bounded C merger handles arbitrary block cuts."""
    block_arr,sheet_arr=Path(block_arr),Path(sheet_arr)
    source,target=LA.metadata(block_arr),LA.metadata(sheet_arr)
    inner,shards=LA.grid(source);dst_inner,dst_shards=LA.grid(target)
    if (not shards or shards[1]!=1 or inner!=(D,CH,CH) or (inner,shards)!=(dst_inner,dst_shards) or
            source['shape'][0]!=D or source['shape'][2]!=width or target['shape'][0]!=D or
            not 0<source['shape'][1]<=target['shape'][1] or col0<0 or col0+width>target['shape'][2]):
        raise ValueError('sharded intake requires matching vertical shards and block columns inside the target')
    if col0%CH or (width%CH and col0+width!=target['shape'][2]):
        if exe is None:raise ValueError('an unaligned sharded block needs the pinned native merger')
        budget=thread_budget() if threads is None else min(threads,thread_budget())
        result=subprocess.run([str(exe),'--merge-sheet-shards',str(block_arr),str(sheet_arr),str(col0)],
                              env=dict(os.environ,OMP_NUM_THREADS=str(budget),OMP_THREAD_LIMIT=str(budget)),
                              capture_output=True,text=True)
        if result.returncode:raise RuntimeError(f'native shard merge failed: {result.stderr}')
        return int(json.loads(result.stdout)['files_written']),0
    files=[]
    for f in sorted((block_arr/'c/0').glob('*/*')):
        if not f.is_file():raise ValueError(f'not a shard file: {f}')
        sy,cx=int(f.parent.name),int(f.name)
        if not (0<=sy<(source['shape'][1]+CH*shards[0]-1)//(CH*shards[0]) and 0<=cx<(width+CH-1)//CH):
            raise ValueError(f'shard key outside its block: {f}')
        dst=sheet_arr/'c/0'/str(sy)/str(cx+col0//CH)
        if dst.exists():raise FileExistsError(f'overlapping block shard: {dst}')
        dst.parent.mkdir(parents=True,exist_ok=True)
        files.append((f,dst))
    def link(pair):
        source,dest=pair
        try:os.link(source,dest);return True
        except FileExistsError:raise
        except OSError:
            with source.open('rb') as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            return False
    with ThreadPoolExecutor(thread_budget() if threads is None else min(threads,thread_budget())) as pool:
        results=list(pool.map(link,files))
    return results.count(False),results.count(True)


def write_sheet_array(sheet_arr, D, H, W, shard_rows=0):
    sheet_arr = Path(sheet_arr)
    sheet_arr.mkdir(parents=True, exist_ok=True)
    if shard_rows:
        LA.write_group(sheet_arr.parent,{},shard_rows)
        LA.write_sharded_array(sheet_arr,[D,H,W],shard_rows)
        return
    (sheet_arr.parent / '.zgroup').write_text('{\n  "zarr_format": 2\n}\n')
    (sheet_arr / '.zarray').write_text(json.dumps(dict(zarr_format=2, shape=[D, H, W], chunks=[D, CH, CH], dtype='|u1',
                                                       compressor=None, fill_value=0, order='C', filters=None,
                                                       dimension_separator='.'), indent=2) + '\n')


def read_sheet(arr, D, rows, cols):
    """(D, len(rows)) values at pixels (rows[i], cols[i]) of an uncompressed '.'-keyed (D, H, W) array (absent = 0)."""
    out = np.zeros((D, len(rows)), np.uint8)
    cache = {}
    for i, (r, c) in enumerate(zip(rows, cols)):
        key = (r // CH, c // CH)
        if key not in cache:
            p = chunk_path(arr, *key)
            cache[key] = np.frombuffer(p.read_bytes(), np.uint8).reshape(D, CH, CH) if p.exists() else None
        ch = cache[key]
        if ch is not None:
            out[:, i] = ch[:, r % CH, c % CH]
    return out


# ------------------------------------------------------------------------------------------------ main
def output_directory(cfg):
    """The producer's destination; consumers receive exact file references."""
    if cfg.get('output_dir'):
        return rpath(cfg['output_dir'])
    return rpath(cfg.get('output_root', 'output/ink_vcrender_20260929')) / 'boxes' / cfg['controls'][0]['box']


def main(cfg_path):
    cfg = read(cfg_path)
    box = cfg['controls'][0]['box']
    out = output_directory(cfg)
    with volume_lock(out/'sheet_volume.lock'):
        return build(cfg_path)


def sheet_pages(cfg, out, tag, masks, cts):
    """(destination, sheet-compose block arguments, what) of the whole-sheet rasters to compose: the mask always; the
    CT page unless the sheet is annotator-first (2026-10-13, user: "get rid of the big CT TIFF and just do the
    annotator strips first"; vc config 'annotator_first': its lines take their CT view from their own stack)."""
    pages = [(out / f'{tag}_layers_mask.tif', masks, 'mask')]
    if not cfg.get('annotator_first'):
        pages.append((out / f'{tag}_vcrender_ct.tif', cts, 'CT'))
    return pages


def reusable_conversion(directory, tag, ledger, shard_rows=None):
    """A render with clean-cell evidence must not reuse an inward-only cache, nor (2026-11-04) one whose restored cells
    were served depth-REVERSED (10-19..11-04, "depth_normalization": true): only a conversion that kept them in their
    render order ("restored_order": "render") is reused."""
    report=Path(directory)/f'{tag}_layers_report.json'
    array=Path(directory)/f'{tag}_layers.zarr/0'
    if not report.exists() or not LA.exists(array):return False
    if shard_rows is not None and not LA.matches_storage(array,shard_rows):return False
    return not ledger.get('canvas_ct_mask') or read(report).get('restored_order')=='render'


def block_full_origin(ledger):
    """The (u, v) origin of the full sheet grid that a block's windowed export names. (2026-10-28) A 250,000 vox^2 cut
    leaves the ribbon's leading columns empty, so sheet_layers starts the full grid at its first covered column
    (window.full_origin_uv, e.g. [309062.79, 0]); exports without a window are columns of a grid at [0, 0]."""
    return [float(x) for x in (ledger.get('window') or {}).get('full_origin_uv', [0, 0])]


def check_block_grid(k, ledger, c0, c1, H, W, origin):
    """A block's ledger must be columns [c0, c1) of the H x W sheet grid whose origin is `origin` (every block names the
    same full grid: its origin, and its own origin = the full origin + c0 columns)."""
    sg = ledger['sheet_grid']
    o = [float(x) for x in sg['origin_uv']]
    if (not 0 < sg['shape_hw'][0] <= H or sg['shape_hw'][1] != c1 - c0 or
            abs(o[0] - (origin[0] + c0)) > 1e-6 or abs(o[1] - origin[1]) > 1e-6 or
            any(abs(a - b) > 1e-6 for a, b in zip(block_full_origin(ledger), origin)) or
            ledger.get('window', {}).get('full_sheet_shape_hw', [H, W]) != [H, W]):
        raise RuntimeError(f'block {k}: ledger sheet grid {sg} is not columns [{c0}, {c1}) of {H} x {W} at origin {origin}')


def block_ledger_path(run, k):
    return next((run / f'b{k:02d}' / 'export').glob('*_tifxyz_ledger.json'))


def build(cfg_path):
    import tifffile
    budget = thread_budget()
    outer_threads, inner_threads = volume_workers(budget)
    log(f'CPU claim {budget}: {outer_threads} block converters, {inner_threads} threads each')
    cfg = read(cfg_path)
    shard_rows = LA.shard_rows(cfg)
    virtual_mask = bool(cfg.get('annotator_first') and cfg.get('block_mask', False))
    box = cfg['boxes'][0] if isinstance(cfg['boxes'][0], dict) else None
    ctrl = cfg['controls'][0]
    bname = ctrl['box']
    tag = bname.lower()
    out = output_directory(cfg)
    out.mkdir(parents=True, exist_ok=True)
    run = rpath(ctrl['blocks_from'])
    plan = read(run / 'blocks.json')
    H, W = plan['full_hw']
    origin = block_full_origin(read(block_ledger_path(run, plan['blocks'][0]['k'])))
    rep_p = out / f'{tag}_layers_report.json'
    sheet_zarr = out / f'{tag}_layers.zarr'
    if rep_p.exists() and LA.exists(sheet_zarr / '0'):
        log(f'{rep_p} exists: nothing to do')
        return 0
    # Conversion is a separate, lossless operation from the original export.
    # Use the qualified converter rather than the old renderer-run binary.
    sys.path.insert(0,str(ROOT/'scripts'))
    import engine_audit as EA
    converter=EA.resolve('sheet_layers_blocks');exe=Path(converter['path'])
    work = out / ('from_blocks_depth_normalized' + (f'_shards{shard_rows}' if shard_rows else ''))
    work.mkdir(parents=True, exist_ok=True)
    part = out / f'{tag}_layers.zarr.partial'
    merged = work / 'merged.json'                      # the merge finished into part (resume after a later failure)
    if part.exists() and not merged.exists():
        shutil.rmtree(part)
    D = 21
    t0 = time.time()
    blocks, masks, cts = [], [], []
    if merged.exists():
        blocks, masks, cts = (read(merged)[k] for k in ('blocks', 'masks', 'cts'))
        log(f'resuming: the merge of {len(blocks)} blocks into {part.name} is complete')
    else:
        write_sheet_array(part / '0', D, H, W, shard_rows)
    def volume(b):
        """(the dir holding b<k>_layers.zarr / _layers_mask.tif / _layers_report.json, the ledger) of a block: the
        ink run's own (region_ink_all.sheet_volume, made beside its inference) or converted here -- straight from
        the render when it is uncompressed (vcr_gpu), else after decoding it."""
        k, c0, c1 = b['k'], b['col0'], b['col1']
        bd = run / f'b{k:02d}'
        led_p = block_ledger_path(run, k)
        ledger = read(led_p)
        check_block_grid(k, ledger, c0, c1, H, W, origin)
        for vd in (bd / (f'sheet_shards{shard_rows}' if shard_rows else 'sheet'), work):
            if reusable_conversion(vd,f'b{k:02d}',ledger,shard_rows):
                return vd, led_p
        t = time.time()
        src, raw = bd / 'l21.zarr' / '0', None
        if LA.needs_decode(src):
            raw = work / f'b{k:02d}_canvas_raw'
            decompress_array(src, raw / '0', threads=inner_threads)
            (raw / '.zgroup').write_text('{\n  "zarr_format": 2\n}\n')
            src = raw / '0'
        stale = work / f'b{k:02d}_layers.zarr.partial'
        if stale.exists():
            shutil.rmtree(stale)
        with (work / f'b{k:02d}_convert.log').open('w') as lf:
            options=['--zarr-shard-rows',str(shard_rows)] if shard_rows else []
            rc = subprocess.run([str(exe), '--canvas-to-sheet-zarr', str(led_p), str(src), str(work), '--id',
                                 f'b{k:02d}',*options], stdout=lf, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS=str(inner_threads),
                                         OMP_THREAD_LIMIT=str(inner_threads),OPENBLAS_NUM_THREADS='1',
                                         MKL_NUM_THREADS='1',BLOSC_NTHREADS='1')).returncode
        if rc != 0 or not LA.matches_storage(work / f'b{k:02d}_layers.zarr' / '0',shard_rows):
            raise RuntimeError(f'block {k}: canvas-to-sheet-zarr exit {rc} (see {work}/b{k:02d}_convert.log)')
        if raw is not None:
            shutil.rmtree(raw)
        log(f'block {k} [{c0}, {c1}): render -> sheet window volume ({time.time() - t:.0f}s)')
        return work, led_p

    if not merged.exists():
        with ThreadPoolExecutor(outer_threads) as ex:
            vols = list(ex.map(volume, plan['blocks']))
        bvols = [vd / f'b{b["k"]:02d}_layers.zarr' for b, (vd, _) in zip(plan['blocks'], vols)]
        stats = None
        if (MERGE_CAPABILITY in engine_capabilities(exe) and (part / '0' / '.zarray').exists() and
                all((bv / '0' / '.zarray').exists() for bv in bvols)):
            stats = merge_blocks_native(exe, part / '0', [(bv / '0', b['col0'], b['col1'] - b['col0'])
                                                          for b, bv in zip(plan['blocks'], bvols)],
                                        work / 'merge_blocks.txt')
        for i, (b, (vd, led_p)) in enumerate(zip(plan['blocks'], vols)):
            k, c0, c1 = b['k'], b['col0'], b['col1']
            bd = run / f'b{k:02d}'
            bvol = bvols[i]
            bm = read(vd / f'b{k:02d}_layers_report.json')
            n, nl = stats[i] if stats is not None else merge_block(bvol / '0', part / '0', c0, c1 - c0, D, exe=exe)
            blocks.append(dict(k=k, col0=c0, col1=c1, ledger=str(led_p), render=str(bd / 'l21.zarr'),
                               block_volume=str(bvol), chunks_merged=n, chunks_linked=nl,
                               mask=str(vd / f'b{k:02d}_layers_mask.tif'),
                               mask_shape=LA.metadata(bvol / '0')['shape'][1:],
                               complete_px=bm.get('complete_px'), restored_px=bm.get('restored_px', 0),
                               depth_normalization=bm.get('depth_normalization', False),
                               restored_order=bm.get('restored_order')))
            masks += [str(c0), str(vd / f'b{k:02d}_layers_mask.tif')]
            if not cfg.get('annotator_first'):          # annotator-first runs make no per-block CT sheet
                cts += [str(c0), str(next((bd / 'ct').glob('*_ct_sheet.tif')))]
        merged.write_text(json.dumps(dict(blocks=blocks, masks=masks, cts=cts), indent=1) + '\n')
        log(f'merged {len(blocks)} block volumes: {sum(b["chunks_linked"] for b in blocks):,} chunks linked, '
            f'{sum(b["chunks_merged"] for b in blocks):,} copied ({time.time() - t0:.0f}s'
            f'{", native merge" if stats is not None else ""})')
    # 4. mask + CT page: the ink run composed both from the same block rasters with the same tool (region_ink_all
    # ct_page: <tag>_sheet_mask.tif from the exports' sheet masks, which the converter writes back unchanged, and
    # <tag>_ct.tif from the blocks' CT sheets) -- linked; composed here (C) only without them
    own = {}
    ink_masks = sorted((run / 'ct').glob('*_sheet_mask.tif'))
    if len(ink_masks) == 1:
        it = ink_masks[0].name[:-len('_sheet_mask.tif')]
        own = dict(mask=ink_masks[0], CT=run / 'ct' / f'{it}_ct.tif')
    if any(b.get('restored_px', 0) for b in blocks):
        # Legacy CT pages used the inward-only export mask. Compose the actual
        # converted-volume masks so restored cells survive annotator intake.
        own.pop('mask', None)
    for dst, args, what in sheet_pages(cfg, out, tag, masks, cts):
        if virtual_mask and what == 'mask':
            continue
        if dst.exists():
            continue
        if own.get(what) is not None and own[what].exists():
            os.link(own[what], dst)
            continue
        tmp = dst.with_name(dst.stem + '.partial.tif')
        # the blocks in a file (2026-10-25: the PHerc0358 32^3's 569 blocks were a 60 k-character command line, past
        # Windows' 32 k limit); sheet_layers composes the page band by band, never the whole raster in memory
        blist = work / f'compose_{what}_blocks.txt'
        blist.write_text(''.join(f'{args[i]} {args[i + 1]}\n' for i in range(0, len(args), 2)), encoding='utf-8')
        with (work / f'compose_{what}.log').open('w') as lf:
            rc = subprocess.run([str(exe), '--sheet-compose', str(tmp), str(H), str(W), f'@{blist}'], stdout=lf,
                                stderr=subprocess.STDOUT).returncode
        if rc != 0 or not tmp.exists():
            raise RuntimeError(f'sheet-compose {what} exit {rc}')
        tmp.replace(dst)
    # 5. (2026-10-08, user: "Remove unnecessarily defensive tests and busywork") no sampled re-read of the merged volume
    # against the blocks: its chunks are the converter's own files, hard-linked (selftest: merge_block)
    zattrs = LA.group_attrs(blocks[0]['block_volume'])
    zattrs.update(renderer='villa vc_render_tifxyz, per block of the region_ink_all run (canvas of each block\'s '
                           'sheet_layers --tifxyz --window export), moved onto the sheet grid by sheet_layers '
                           '--canvas-to-sheet-zarr per block, blocks merged by sheet_from_blocks.py',
                  ledger=None, canvas=None, blocks_from=str(run))
    LA.write_group(part,zattrs,shard_rows)
    # 2026-10-25: counted in row bands -- tifffile.imread of the PHerc0358 32^3 page (42030 x 3,557,209) was 150 GB,
    # and `mask > 0` another 150 GB: the box went to 0.5 GB free and the intake had to be killed
    if virtual_mask:
        # Native masks stay authoritative. This index describes their placement;
        # it neither resamples pixels nor creates a dense whole-sheet raster.
        mask_blocks = []
        mask_dir = out / 'block_masks'
        mask_dir.mkdir(exist_ok=True)
        for b in blocks:
            src = Path(b['mask'])
            dst = mask_dir / f'b{b["k"]:02d}.tif'
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
            mask_blocks.append(dict(col0=b['col0'], shape=b['mask_shape'], path=str(dst.relative_to(out))))
        sidecar = out / f'{tag}_layers_mask.tif.blocks.json'
        temporary = sidecar.with_suffix('.partial.json')
        temporary.write_text(json.dumps(dict(schema='sheet-block-mask-v1', shape=[H, W], blocks=mask_blocks)))
        temporary.replace(sidecar)
        complete_px = sum(int(b['complete_px']) for b in blocks)
    else:
        complete_px = count_mask_px(out / f'{tag}_layers_mask.tif')
    rep = {'schema': 'sheet-layers-report-v1', 'renderer': 'vc_render_tifxyz', 'ledger': None,
           'canvas': None, 'built_by': 'scripts/ink/sheet_from_blocks.py',
           'grid': {'schema': 'vesuvius-rawtex-grid-v1', 'coordinate_frame': 'absolute_uv',
                    'origin_uv': origin, 'step_uv': [1, 1], 'shape_hw': [H, W],
                    'pixel_center_rule': 'origin + (index + 0.5) * step'},
           'depth': D, 'step_vox': 1.0, 'offset_vox': 0.0, 'complete_px': complete_px,
           'restored_px': sum(b.get('restored_px', 0) for b in blocks),
           'chunks_written': (sum(1 for f in (part / '0/c/0').glob('*/*') if f.is_file()) if shard_rows else
                              sum(1 for f in (part / '0').iterdir() if not f.name.startswith('.'))),
           'zarr': str(sheet_zarr), 'mask': str(out / f'{tag}_layers_mask.tif'), 'blocks_from': str(run), 'blocks': blocks,
           'conversion_engine': converter,
           'mask_storage': 'blocks' if virtual_mask else 'tiff',
           'verify_vs_render': dict(skipped='2026-10-08: the merged chunks are the converter outputs themselves '
                                            '(hard links); no sampled re-read'),
           'seconds': round(time.time() - t0, 1)}
    for attempt in range(60):                          # Windows: a scanner or indexer may hold a fresh file briefly
        try:
            part.replace(sheet_zarr)
            break
        except PermissionError as e:
            if attempt == 59:
                raise
            if attempt % 6 == 0:
                log(f'rename {part.name} -> {sheet_zarr.name}: {e}; retrying')
            time.sleep(5)
    from workspace_lock import write_text_durable   # (2026-11-06 power cut: a report written in place came back all zeros)
    write_text_durable(rep_p, json.dumps(rep, indent=1) + '\n', keep_prev=True)
    # the block volumes' own names for the linked chunks (the merged volume keeps the bytes)
    shutil.rmtree(work, ignore_errors=True)
    for b in blocks:
        if cfg.get('consume_sources', True) and Path(b['block_volume']).parent.name == 'sheet':
            shutil.rmtree(Path(b['block_volume']).parent, ignore_errors=True)
    log(f'{bname}: sheet-grid volume {D} x {H} x {W} from {len(blocks)} blocks ({time.time() - t0:.0f}s)')
    return 0


def count_mask_px(path, band_rows=512):
    """Nonzero pixels of a gray TIFF page, counted in row bands through tifffile's zarr view (only each band's tiles or
    strips are decoded): the PHerc0358 32^3 page is 42030 x 3,557,209 = 150 GB as one array (2026-10-25)."""
    import tifffile
    import zarr
    with tifffile.TiffFile(str(path)) as tf:
        z = zarr.open(tf.aszarr(), mode='r')
        h = int(z.shape[0])
        n = 0
        for y0 in range(0, h, band_rows):
            n += int(np.count_nonzero(np.asarray(z[y0:y0 + band_rows])))
    return n


# ------------------------------------------------------------------------------------------------ selftest
def selftest_native():
    """The block converter record when it declares the native merge, else None."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import engine_audit as EA
    try:
        exe = Path(EA.resolve('sheet_layers_blocks')['path'])
    except Exception:                                   # noqa: BLE001 -- no record on this machine
        return None
    return exe if MERGE_CAPABILITY in engine_capabilities(exe) else None


def selftest(native_exe=None):
    import numcodecs
    import tifffile
    sys.path.insert(0,str(ROOT/'scripts'))
    import selftest_scratch as S
    for n in (1,2,3,4,8,12,16,24,64):
        outer, inner = volume_workers(n)
        assert 1 <= outer <= 8 and 1 <= outer*inner <= n and (n < 24 or (outer, inner) == (8, n // 8))
    rng = np.random.default_rng(5)
    with S.scratch('sheet_from_blocks') as td:
        lock=td/'volume.lock'
        with volume_lock(lock):
            try:
                with volume_lock(lock,wait_s=.01):
                    raise AssertionError('Two sheet-volume writers acquired the same lock')
            except RuntimeError:
                pass
        with volume_lock(lock,wait_s=.01):pass  # released even after a contender fails
        cache=td/'cache';(cache/'b00_layers.zarr/0').mkdir(parents=True)
        (cache/'b00_layers.zarr/0/.zarray').write_text('{}')
        report=cache/'b00_layers_report.json';report.write_text('{}')
        assert reusable_conversion(cache,'b00',{})
        assert not reusable_conversion(cache,'b00',{'canvas_ct_mask':'support.tif'})
        report.write_text('{"depth_normalization":true}')       # restored cells served reversed (10-19..11-04)
        assert not reusable_conversion(cache,'b00',{'canvas_ct_mask':'support.tif'})
        report.write_text('{"depth_normalization":false,"restored_order":"render"}')
        assert reusable_conversion(cache,'b00',{'canvas_ct_mask':'support.tif'})
        (cache/'b00_layers.zarr/0/.zarray').unlink()
        assert not reusable_conversion(cache,'b00',{'canvas_ct_mask':'support.tif'})
        # 0. the banded pixel count equals the whole-array count, tiled-deflate and plain pages alike
        page = (rng.random((1100, 700)) < 0.03).astype(np.uint8) * 255
        tifffile.imwrite(td / 'page_tiled.tif', page, tile=(128, 128), compression='zlib')
        tifffile.imwrite(td / 'page_plain.tif', page)
        want = int(np.count_nonzero(page))
        assert want > 0 and count_mask_px(td / 'page_tiled.tif') == want and count_mask_px(td / 'page_plain.tif', 300) == want
        # 1. decompression is byte-exact, absent chunks stay absent
        src = td / 'src' / '0'
        src.mkdir(parents=True)
        codec = numcodecs.Blosc(cname='lz4', clevel=3, shuffle=1)
        meta = dict(zarr_format=2, shape=[3, 200, 300], chunks=[3, 128, 128], dtype='|u1',
                    compressor=codec.get_config(), fill_value=0, order='C', filters=None, dimension_separator='/')
        (src / '.zarray').write_text(json.dumps(meta))
        chunks = {}
        for cy, cx in ((0, 0), (1, 2)):
            a = rng.integers(0, 255, (3, 128, 128), dtype=np.uint8)
            chunks[(cy, cx)] = a
            (src / '0' / str(cy)).mkdir(parents=True, exist_ok=True)
            (src / '0' / str(cy) / str(cx)).write_bytes(codec.encode(a.tobytes()))
        n = decompress_array(src, td / 'raw' / '0', threads=2)
        assert n == 2
        for (cy, cx), a in chunks.items():
            assert (td / 'raw' / '0' / '0' / str(cy) / str(cx)).read_bytes() == a.tobytes()
        assert not (td / 'raw' / '0' / '0' / '0' / '1').exists()
        assert read(td / 'raw' / '0' / '.zarray')['compressor'] is None
        # 3. merge: two blocks of a 300 x 700 sheet, the second starting at column 320 (= 2.5 chunks: straddles)
        D, H, W = 2, 300, 700

        def block(width, fill):
            arr = td / f'blk{fill}' / '0'
            write_sheet_array(arr, D, H, width)                 # the converter's .zarray (the native merge reads it)
            full = np.zeros((D, H, width), np.uint8)
            full[:, :, :] = fill
            full[:, 140:150, :] = 0                          # an empty band: absent chunks must not be needed
            for cy in range((H + CH - 1) // CH):
                for cx in range((width + CH - 1) // CH):
                    ch = np.zeros((D, CH, CH), np.uint8)
                    part = full[:, cy * CH:(cy + 1) * CH, cx * CH:(cx + 1) * CH]
                    ch[:, :part.shape[1], :part.shape[2]] = part
                    ch[:, :part.shape[1], part.shape[2]:] = 99  # padding past the block: must never be copied
                    (arr / f'0.{cy}.{cx}').write_bytes(ch.tobytes())
            return arr, full
        a1, f1 = block(320, 7)
        a2, f2 = block(380, 9)
        sheet = td / 'sheet' / '0'
        write_sheet_array(sheet, D, H, W)
        merge_block(a1, sheet, 0, 320, D)
        merge_block(a2, sheet, 320, 380, D)
        rows = rng.integers(0, H, 3000)
        cols = rng.integers(0, W, 3000)
        got = read_sheet(sheet, D, rows, cols)
        want = np.where(cols < 320, f1[0, rows, np.minimum(cols, 319)], f2[0, rows, np.maximum(cols - 320, 0)])
        assert (got == want[None]).all(), 'merge lost or overwrote columns'
        assert read(sheet / '.zarray')['shape'] == [D, H, W]
        # 4. (2026-10-08) blocks on the 128 grid: whole chunks are hard links of the block's own files (no copy), a
        # partial last chunk is copied; values as before
        a3, f3 = block(256, 3)
        a4, f4 = block(300, 5)
        sheet2 = td / 'sheet2' / '0'
        write_sheet_array(sheet2, D, H, 556)
        n3, l3 = merge_block(a3, sheet2, 0, 256, D)
        n4, l4 = merge_block(a4, sheet2, 256, 300, D)
        assert (n3, l3) == (0, 6) and (n4, l4) == (3, 6), f'links {(n3, l3)} {(n4, l4)}'
        assert os.path.samefile(a3 / '0.1.1', chunk_path(sheet2, 1, 1))
        assert os.path.samefile(a4 / '0.2.0', chunk_path(sheet2, 2, 2))
        assert not os.path.samefile(a4 / '0.0.2', chunk_path(sheet2, 0, 4))      # the partial chunk: a copy
        rows = rng.integers(0, H, 3000)
        cols = rng.integers(0, 556, 3000)
        got = read_sheet(sheet2, D, rows, cols)
        want = np.where(cols < 256, f3[0, rows, np.minimum(cols, 255)], f4[0, rows, np.maximum(cols - 256, 0)])
        assert (got == want[None]).all(), 'linked merge lost or overwrote columns'
        # 4b. (2026-10-28) the native merge (sheet_layers --merge-sheet-blocks) writes merge_block's files, links and
        # counts: the same blocks merged into fresh sheets, every chunk file compared byte for byte
        native = native_exe if native_exe is not None else selftest_native()
        if native is not None:
            for name, blocks_, width_, want_counts in (
                    ('sheet', [(a1, 0, 320), (a2, 320, 380)], W, None),
                    ('sheet2', [(a3, 0, 256), (a4, 256, 300)], 556, [(n3, l3), (n4, l4)])):
                ref = td / name / '0'
                got_sheet = td / f'{name}_native' / '0'
                write_sheet_array(got_sheet, D, H, width_)
                counts = merge_blocks_native(native, got_sheet, blocks_, td / f'{name}_native.txt', threads=4)
                if want_counts is not None:
                    assert counts == want_counts, f'native counts {counts} != merge_block {want_counts}'
                names = sorted(f.name for f in ref.iterdir() if not f.name.startswith('.'))
                assert names == sorted(f.name for f in got_sheet.iterdir() if not f.name.startswith('.')), name
                for nm in names:
                    assert (ref / nm).read_bytes() == (got_sheet / nm).read_bytes(), f'{name}/{nm} differs'
            assert os.path.samefile(a3 / '0.1.1', td / 'sheet2_native' / '0' / '0.1.1')
            assert not os.path.samefile(a4 / '0.0.2', td / 'sheet2_native' / '0' / '0.0.4')
            # a third block straddling into the second's last chunk, merged after it: both paths agree again
            a5, _ = block(140, 11)
            for target, fn in ((td / 'sheet2' / '0', None), (td / 'sheet2_native' / '0', native)):
                pad = target.parent.parent / f'{target.parent.name}_wide' / '0'
                write_sheet_array(pad, D, H, 700)
                for nm in sorted(f.name for f in target.iterdir() if not f.name.startswith('.')):
                    shutil.copyfile(target / nm, pad / nm)
                if fn is None:
                    c5 = [merge_block(a5, pad, 556, 140, D)]
                else:
                    c5n = merge_blocks_native(fn, pad, [(a5, 556, 140)], td / 'a5_native.txt', threads=3)
            assert c5 == c5n, f'straddling block counts {c5} != {c5n}'
            for nm in sorted(f.name for f in (td / 'sheet2_wide' / '0').iterdir() if not f.name.startswith('.')):
                assert (td / 'sheet2_wide' / '0' / nm).read_bytes() == \
                    (td / 'sheet2_native_wide' / '0' / nm).read_bytes(), f'straddling merge {nm} differs'
            print(f'sheet_from_blocks selftest: native merge {native} matches merge_block', flush=True)
        else:
            print('sheet_from_blocks selftest: no native merger to compare (no engine declares '
                  f'{MERGE_CAPABILITY!r}; pass one: --selftest <sheet_layers.exe>)', flush=True)
    # 5. (2026-10-28) the block grid check: a grid at [0, 0] (no window) and a windowed grid whose full origin is the
    # ribbon's first covered column (a 250,000 vox^2 cut: PHerc0358 gjd2r1, [309062.7890644539, 0]) both pass; a block
    # off its columns, at another full origin, or of another full shape is refused
    def led(c0, c1, full=None, h=97, shape=(300, 700)):
        lg = dict(sheet_grid=dict(origin_uv=[(full or [0, 0])[0] + c0, (full or [0, 0])[1]], shape_hw=[h, c1 - c0]))
        if full is not None:
            lg['window'] = dict(col0=c0, col1=c1, full_sheet_shape_hw=list(shape), full_origin_uv=list(full))
        return lg
    F = [309062.7890644539, 0.0]
    assert block_full_origin(led(0, 320)) == [0.0, 0.0] and block_full_origin(led(0, 320, F)) == F
    check_block_grid(0, led(0, 320), 0, 320, 300, 700, [0.0, 0.0])
    check_block_grid(1, led(320, 700), 320, 700, 300, 700, [0.0, 0.0])
    check_block_grid(0, led(0, 320, F), 0, 320, 300, 700, F)
    check_block_grid(1, led(320, 700, F), 320, 700, 300, 700, F)
    for bad in ((led(0, 320, F), 0, 320, [0.0, 0.0]),                    # the old check's case: refused against [0, 0]
                (led(320, 700, F), 0, 380, F),                           # not its columns
                (led(320, 700, [F[0] + 1, 0.0]), 320, 700, F),           # another full origin
                (led(0, 320, F, shape=(300, 701)), 0, 320, F),           # another full shape
                (led(0, 320, F, h=301), 0, 320, F)):                     # taller than the sheet
        try:
            check_block_grid(9, bad[0], bad[1], bad[2], 300, 700, bad[3])
        except RuntimeError:
            continue
        raise AssertionError(f'block grid check accepted {bad}')
    # annotator-first sheets compose the mask only (their lines' CT comes from their own stacks)
    o = Path('o')
    assert [w for _, _, w in sheet_pages({}, o, 't', ['0', 'm'], ['0', 'c'])] == ['mask', 'CT']
    assert [w for _, _, w in sheet_pages(dict(annotator_first=True), o, 't', ['0', 'm'], [])] == ['mask']
    assert sheet_pages({}, o, 't', ['0', 'm'], ['0', 'c'])[1][0] == o / 't_vcrender_ct.tif'
    print('sheet_from_blocks selftest: OK', flush=True)
    return 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['--selftest'] and len(sys.argv) <= 3:
        sys.exit(selftest(Path(sys.argv[2]) if len(sys.argv) == 3 else None))
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
