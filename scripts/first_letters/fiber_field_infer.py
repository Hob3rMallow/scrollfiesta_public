"""Infer the fibre field used for fibre-aligned flattening and evaluating joins in a CT volume.

Model: villa fiber3d SD2 (scrollprize/lasagna-fiber s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt, trained on
PHercParis4 at 9.6 um; on PHerc0139 out of sample: 5.9 deg from the official field, 4.5 deg from traced fibres), villa
main 5432721. One 192^3 tile per 128^3 chunk of the scan (the tile's core
= the chunk, 32-vox margins discarded), per-tile z-score over the voxels present, bf16 autocast; the 7 outputs decoded
as the villa adapter does (presence = ch 6; direction = lasagna estimate_normal, folded to d_z >= 0).

Output (uncompressed uint8 zarr v2, '/' keys, 128^3 chunks, the scan's full shape and chunk grid -- readable by
src/common/zarr_u8.c): <out>/presence/0 (round(255 p)), <out>/nx/0, <out>/ny/0 (round(127 d + 128) of the unit fibre
direction's x and y in the scan's frame, d folded to d_z >= 0: the official field's encoding, lasagna
encode_normal_nxny_u8); <out>/meta.json; chunks absent = not inferred (fill 0).

    python fiber_field_infer.py <config.json>
config: zarr (the level-0 RAW, uncompressed uint8 '/' chunks), out, checkpoint, and which chunks:
  box_zyx [z0, z1, y0, y1, x0, x1]          every chunk overlapping the box
  mask_cubes <dir of z#####_y#####_x#####.tif>  ... and only chunks whose prediction cube has foreground
  near_tifxyz <tifxyz dir>, near_vox 16     ... or only chunks a surface passes within near_vox of
Also set runtime (the villa checkout) and optionally dependencies (its Python packages).
Resumable (compatible complete chunks already written are skipped). An immutable
inference_identity.json binds the model, raw volume and numerical settings before
the first chunk. Coverage may expand; incompatible or unproven fields are refused.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from fiber_field_io import ChunkWriter, atomic_bytes
from fiber_field_identity import (DECODE_CPU, DECODE_GPU, ENCODING, FieldIdentityError,
                                  checkpoint_hash, field_lock, inspect_field, make_identity,
                                  prepare_field, runtime_identity, verify_checkpoint)

C, MARGIN = 128, 32
TILE = C + 2 * MARGIN
CACHE_CHUNKS = 600                # raw chunks kept in RAM (2 MB each): a tile reads 27, sorted order reuses most
MASK_TIFF_BUFFER_LIMIT = 4 * C**3  # ordinary cube TIFFs are ~2 MiB; larger inputs retain streamed decoding


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def estimate_normal_t(d0z, d1z, d0y, d1y, d0x, d1x, eps=1e-12):
    """lasagna normal_encoding.estimate_normal (villa 5432721) on torch tensors, op for op (the decode on the GPU:
    the numpy version was ~1 s of a chunk's ~2 s)."""
    import math
    import torch

    def ang(a, b):
        c2 = 2.0 * a - 1.0
        s2 = c2 - math.sqrt(2.0) * (2.0 * b - 1.0)
        return torch.atan2(s2, c2) * 0.5
    tz, ty, tx = ang(d0z, d1z), ang(d0y, d1y), ang(d0x, d1x)
    sz, cz, sy, cy, sx, cx = torch.sin(tz), torch.cos(tz), torch.sin(ty), torch.cos(ty), torch.sin(tx), torch.cos(tx)
    n1 = [cz * cy, sz * cy, cz * sy]
    n2 = [cz * cx, sz * cx, sz * sx]
    n3 = [cy * sx, sy * cx, sy * sx]
    s2 = torch.where(n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2] >= 0, 1.0, -1.0)
    n2 = [c * s2 for c in n2]
    s3 = torch.where(n1[0] * n3[0] + n1[1] * n3[1] + n1[2] * n3[2] >= 0, 1.0, -1.0)
    n3 = [c * s3 for c in n3]

    def enc(gx, gy):
        r2 = gx * gx + gy * gy + eps
        c2 = (gx * gx - gy * gy) / r2
        s2_ = 2.0 * gx * gy / r2
        return 0.5 + 0.5 * c2, 0.5 + 0.5 * (c2 - s2_) * (1.0 / math.sqrt(2.0))
    scores = []
    for ncx, ncy, ncz in (n1, n2, n3):
        pz0, pz1 = enc(ncx, ncy)
        py0, py1 = enc(ncx, ncz)
        px0, px1 = enc(ncy, ncz)
        err_z = (pz0 - d0z) ** 2 + (pz1 - d1z) ** 2
        err_y = (py0 - d0y) ** 2 + (py1 - d1y) ** 2
        err_x = (px0 - d0x) ** 2 + (px1 - d1x) ** 2
        tot = (ncx ** 2 + ncy ** 2) * err_z + (ncx ** 2 + ncz ** 2) * err_y + (ncy ** 2 + ncz ** 2) * err_x
        scores.append(1.0 / (tot + eps))
    s1, s2s, s3s = scores
    ex = s1 * n1[0] + s2s * n2[0] + s3s * n3[0]
    ey = s1 * n1[1] + s2s * n2[1] + s3s * n3[1]
    ez = s1 * n1[2] + s2s * n2[2] + s3s * n3[2]
    ne = torch.sqrt(ex ** 2 + ey ** 2 + ez ** 2) + eps
    ex, ey, ez = ex / ne, ey / ne, ez / ne
    wz2 = torch.sqrt(ex ** 2 + ey ** 2 + eps)
    wy2 = torch.sqrt(ex ** 2 + ez ** 2 + eps)
    wx2 = torch.sqrt(ey ** 2 + ez ** 2 + eps)
    r1 = [wz2 * wy2 * c for c in n1]
    r2 = [wz2 * wx2 * c for c in n2]
    r3 = [wy2 * wx2 * c for c in n3]
    s2r = torch.where(r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2] >= 0, 1.0, -1.0)
    r2 = [c * s2r for c in r2]
    s3r = torch.where(r1[0] * r3[0] + r1[1] * r3[1] + r1[2] * r3[2] >= 0, 1.0, -1.0)
    r3 = [c * s3r for c in r3]
    nx, ny, nz = r1[0] + r2[0] + r3[0], r1[1] + r2[1] + r3[1], r1[2] + r2[2] + r3[2]
    nf = torch.sqrt(nx ** 2 + ny ** 2 + nz ** 2) + eps
    return nx / nf, ny / nf, nz / nf


def zarray(shape):
    return dict(zarr_format=2, shape=list(shape), chunks=[C, C, C], dtype='|u1', compressor=None, fill_value=0, order='C',
                filters=None, dimension_separator='/')


_CACHE = {}


def complete_chunk(out, key):
    """Size check only; callers must first validate the field's inference identity."""
    for name in ('presence', 'nx', 'ny'):
        path = Path(out)/name/'0'/str(key[0])/str(key[1])/str(key[2])
        if not path.exists() or path.stat().st_size != C**3:
            return False
    return True


def read_chunk(root, cz, cy, cx):
    key = (str(root), cz, cy, cx)
    if key in _CACHE:
        v = _CACHE.pop(key)
        _CACHE[key] = v                       # most recently used last
        return v
    p = Path(root) / str(cz) / str(cy) / str(cx)
    v = np.frombuffer(p.read_bytes(), np.uint8).reshape(C, C, C) if p.exists() else None
    _CACHE[key] = v
    while len(_CACHE) > CACHE_CHUNKS:
        _CACHE.pop(next(iter(_CACHE)))
    return v


def load_tile(root, shape, cz, cy, cx):
    """The 192^3 input round chunk (cz, cy, cx): the chunk and 32 vox of each neighbour (absent = not present)."""
    z0, y0, x0 = cz * C - MARGIN, cy * C - MARGIN, cx * C - MARGIN
    vol = np.zeros((TILE, TILE, TILE), np.uint8)
    have = np.zeros((TILE, TILE, TILE), bool)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                a, b, c = cz + dz, cy + dy, cx + dx
                if min(a, b, c) < 0 or a * C >= shape[0] or b * C >= shape[1] or c * C >= shape[2]:
                    continue
                ch = read_chunk(root, a, b, c)
                if ch is None:
                    continue
                gz0, gy0, gx0 = a * C, b * C, c * C                # the neighbour chunk's origin
                lz0, ly0, lx0 = max(gz0, z0), max(gy0, y0), max(gx0, x0)
                lz1, ly1, lx1 = min(gz0 + C, z0 + TILE), min(gy0 + C, y0 + TILE), min(gx0 + C, x0 + TILE)
                if lz1 <= lz0 or ly1 <= ly0 or lx1 <= lx0:
                    continue
                vol[lz0 - z0:lz1 - z0, ly0 - y0:ly1 - y0, lx0 - x0:lx1 - x0] = ch[lz0 - gz0:lz1 - gz0, ly0 - gy0:ly1 - gy0,
                                                                                lx0 - gx0:lx1 - gx0]
                have[lz0 - z0:lz1 - z0, ly0 - y0:ly1 - y0, lx0 - x0:lx1 - x0] = True
    return vol, have


def near_chunks(points, shape, radius):
    """The same seven surface-offset probes, deduplicated as scalar chunk IDs.

    Sorting millions of three-field records dominated large-surface startup.
    Bound before packing so outside/negative coordinates cannot alias a valid ID.
    """
    grid = tuple(-(-int(n) // C) for n in shape)
    if min(grid) <= 0 or grid[0] * grid[1] * grid[2] > np.iinfo(np.int64).max:
        raise ValueError('Fibre scan chunk grid cannot be indexed with int64')
    keys = set()
    r = float(radius)
    for d in ((0, 0, 0), (r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)):
        k = np.floor((points + np.array(d))[:, ::-1] / C).astype(np.int64)
        inside = np.all((k >= 0) & (k < np.array(grid)), axis=1)
        k = k[inside]
        ids = (k[:, 0] * grid[1] + k[:, 1]) * grid[2] + k[:, 2]
        for key in np.unique(ids):
            z, rem = divmod(int(key), grid[1] * grid[2])
            y, x = divmod(rem, grid[2])
            keys.add((z, y, x))
    return sorted(keys)


def mask_has_foreground(path):
    """Decode a small mask from one bounded read instead of many file seeks."""
    import io
    import tifffile
    with Path(path).open('rb') as source:
        data = source.read(MASK_TIFF_BUFFER_LIMIT + 1)
        if len(data) <= MASK_TIFF_BUFFER_LIMIT:
            return bool(tifffile.imread(io.BytesIO(data)).any())
        del data
        source.seek(0)
        return bool(tifffile.imread(source).any())


def chunk_list(cfg, shape):
    if 'near_tifxyz' in cfg:
        import tifffile
        seg = Path(cfg['near_tifxyz'])
        X = np.stack([tifffile.imread(seg / f'{k}.tif') for k in 'xyz'], -1)
        P = X[X[..., 0] >= 0][::7].astype(np.float64)              # x, y, z
        del X
        return near_chunks(P, shape, cfg.get('near_vox', 16))
    z0, z1, y0, y1, x0, x1 = cfg['box_zyx']
    out = [(a, b, c) for a in range(z0 // C, -(-z1 // C)) for b in range(y0 // C, -(-y1 // C)) for c in range(x0 // C, -(-x1 // C))]
    if 'mask_cubes' in cfg:
        md = Path(cfg['mask_cubes'])
        from fixed_mask_index import select_nonempty
        indexed, report = select_nonempty(md, out)
        if indexed is not None:
            print(f'[orch] status fixed-mask ledger: {len(indexed)}/{len(out)} nonempty chunks, '
                  f'{report["window_receipts"]} verified window receipts ({report["seconds"]:.1f}s)', flush=True)
            return indexed
        print(f'[orch] status fixed-mask ledger unavailable: {report["reason"]}; reading mask TIFFs', flush=True)
        keep = []
        next_note = time.monotonic() + 15
        for i, (a, b, c) in enumerate(out):
            p = md / f'z{a * C:05d}_y{b * C:05d}_x{c * C:05d}.tif'
            if p.exists() and mask_has_foreground(p):
                keep.append((a, b, c))
            if time.monotonic() >= next_note:
                print(f'[orch] status selecting fibre mask: {i+1}/{len(out)} cubes', flush=True)
                next_note = time.monotonic() + 15
        out = keep
    return out


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    runtime = Path(cfg['runtime'])
    for p in (runtime / 'vesuvius/src', runtime, runtime / 'lasagna'):
        sys.path.insert(0, str(p))
    if cfg.get('dependencies'):
        sys.path.insert(0, cfg['dependencies'])
    import torch
    from vesuvius.neural_tracing.fiber_trace_3d.model import build_fiber_trace_3d_model
    from normal_encoding import estimate_normal
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cpu_decode = bool(cfg.get('decode_cpu', False)) or dev.type != 'cuda'
    runtime_pin = runtime_identity(runtime, cfg.get('dependencies'),
                                   dict(torch=str(torch.__version__), numpy=np.__version__))
    with Path(cfg['checkpoint']).open('rb') as checkpoint:
        checkpoint_sha, checkpoint_stamp = checkpoint_hash(checkpoint)
        if cfg.get('checkpoint_sha256') and cfg['checkpoint_sha256'] != checkpoint_sha:
            raise FieldIdentityError('Checkpoint SHA256 differs from the pinned configuration')
        identity = make_identity(cfg, checkpoint_sha, runtime_pin, chunk=C, tile=TILE, margin=MARGIN,
                                 precision='bf16 autocast' if dev.type == 'cuda' else 'fp32',
                                 decode=DECODE_CPU if cpu_decode else DECODE_GPU)
        with field_lock(cfg['out']):
            infer_field(cfg, identity, checkpoint, checkpoint_stamp, dev, cpu_decode,
                        build_fiber_trace_3d_model, estimate_normal, t0)


def infer_field(cfg, identity, checkpoint, checkpoint_stamp, dev, cpu_decode,
                build_fiber_trace_3d_model, estimate_normal, t0):
    import torch
    src = Path(cfg['zarr'])
    shape = identity['raw']['shape']
    out = Path(cfg['out'])
    inspect_field(out, identity)  # before metadata writes OR size-based chunk reuse
    chunks = chunk_list(cfg, shape)
    todo = [k for k in chunks if not complete_chunk(out, k)]
    log(f'{len(chunks)} chunks selected, {len(todo)} to infer -> {out}')
    if todo:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        verify_checkpoint(checkpoint, checkpoint_stamp)
        model = build_fiber_trace_3d_model(payload['config'])
        model.load_state_dict(payload['model'], strict=True)
        model.eval().to(dev)
    identity_sha = prepare_field(out, identity)
    print(f'[orch] status fibre identity {identity_sha}', flush=True)
    print(f'[orch] stage infer: {len(todo)} chunks on {dev} (decode on {"cpu" if cpu_decode else "gpu"})', flush=True)
    t1 = time.time()
    n_done, n_empty, pres_hi = 0, 0, 0
    with ChunkWriter(out) as writer:
        for i, (cz, cy, cx) in enumerate(todo):
            vol, have = load_tile(src, shape, cz, cy, cx)
            core_have = have[MARGIN:-MARGIN, MARGIN:-MARGIN, MARGIN:-MARGIN]
            if not core_have.any():
                n_empty += 1
                continue
            t = vol.astype(np.float32)
            vals = t[have]
            t = (t - vals.mean()) / max(float(vals.std()), 1e-6)
            t[~have] = 0.0
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                y = model(torch.from_numpy(t)[None, None].to(dev))
            y = y.float().clamp(0, 1)[0, :, MARGIN:-MARGIN, MARGIN:-MARGIN, MARGIN:-MARGIN]
            if cpu_decode:
                y = y.cpu().numpy()
                pres = np.clip(np.round(y[6] * 255), 0, 255).astype(np.uint8)
                _, _, _, nx, ny, nz = estimate_normal(y[0], y[1], y[2], y[3], y[4], y[5])
                flip = np.where(nz < 0, -1.0, 1.0)
                enc_x = np.clip(np.round(nx * flip * 127 + 128), 0, 255).astype(np.uint8)
                enc_y = np.clip(np.round(ny * flip * 127 + 128), 0, 255).astype(np.uint8)
            else:
                with torch.no_grad():
                    nx, ny, nz = estimate_normal_t(y[0], y[1], y[2], y[3], y[4], y[5])
                    flip = torch.where(nz < 0, -1.0, 1.0)
                    enc_x = torch.clamp(torch.round(nx * flip * 127 + 128), 0, 255).to(torch.uint8).cpu().numpy()
                    enc_y = torch.clamp(torch.round(ny * flip * 127 + 128), 0, 255).to(torch.uint8).cpu().numpy()
                    pres = torch.clamp(torch.round(y[6] * 255), 0, 255).to(torch.uint8).cpu().numpy()
            pres[~core_have] = 0
            writer.submit((cz, cy, cx), (np.ascontiguousarray(arr).tobytes() for arr in (enc_x, enc_y, pres)))
            n_done += 1
            pres_hi += int((pres >= 128).sum())
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f'[orch] status infer {i + 1}/{len(todo)} ({time.time() - t1:.0f}s, '
                      f'output wait {writer.wait_seconds:.1f}s)', flush=True)
        print('[orch] status finishing fibre chunk writes', flush=True)
    inference_seconds = time.time()-t1
    meta = dict(config=cfg, scan_shape_zyx=shape, chunk=C, tile=TILE, margin=MARGIN, chunks_selected=len(chunks),
                chunks_inferred_now=n_done, chunks_empty=n_empty, presence_ge05_voxels_now=pres_hi,
                encoding=ENCODING, inference_identity_sha256=identity_sha,
                checkpoint=cfg['checkpoint'], checkpoint_sha256=identity['checkpoint_sha256'],
                villa_commit=identity['runtime']['verified_git_revision'], device=str(dev),
                decode=identity['inference']['decode'], precision=identity['inference']['precision'],
                seconds=round(time.time() - t0, 1),
                inference_seconds=round(inference_seconds, 3),
                output_wait_seconds=round(writer.wait_seconds, 3), output_queue_chunks=writer.max_pending)
    atomic_bytes(out / 'meta.json', json.dumps(meta, indent=1).encode('utf-8'))
    log(f'done: {n_done} chunks inferred, {n_empty} empty ({time.time() - t0:.0f}s)')
    print(f'[orch] stage done: {out}', flush=True)


if __name__ == '__main__':
    main()
