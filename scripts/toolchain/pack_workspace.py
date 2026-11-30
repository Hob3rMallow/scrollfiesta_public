"""pack_workspace.py -- a sample annotation workspace for another machine (the toolchain port, phase 7, 2026-10-13;
docs/toolchain-port.md section 6): a window of whole pieces cut from one line region of this machine's workspace,
with the sheet-volume chunks its inference and training read, so a new box can open it in the annotator, paint,
retrain on it and explain the run, with nothing else from SPICYBOY.

What goes in (a line region is 3-5 GB; a window of a few pieces is a few hundred MB):
  - the region's files cut to the window: stack.npy, sheet_ct.tif, valid.png, base_prob.npy, the base maps
    (ft_maps/<name>_k+00_base_*), the published G12k map and the reversed-order control (maps/, catalog.json);
  - region.json with the window's fragments: their 'crop' / 'page' shifted to the window, 'source' unchanged, so
    every coordinate into the sheet volume is the build's own;
  - the sheet volume (a zarr v2 [depth, H, W] array) with only the chunk files within MARGIN px of the window's
    fragments: same shape, same chunk keys, byte for byte; the strip ledger and the layers report;
  - workspace.json listing the one region, and readerv2_annotate.local.json pointing at it.
What does not: the user's labels, fine-tune runs and the maps fine-tuned on them (a fine-tuned map is the user's
annotations in another form). The recipient paints from the base model.

Checked before it is written out: inference through readerv2_annotate.predict_crop (a stub model that averages its
input layers, on the CPU) gives the same bits from the sparse volume as from the full one, and the cut stack.npy is
the window's crop of the sparse volume. MANIFEST.sha256 lists every file; PACK_INFO.json records where it came from.

    python scripts/toolchain/pack_workspace.py pack --region NAME --pieces P,P,... [--name NAME] [--out DIR] [--zip]
    python scripts/toolchain/pack_workspace.py install <pack folder or .zip>      (into output/<name>/, never over
                                                                                    an existing local config)
    python scripts/toolchain/pack_workspace.py selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts' / 'ink')]
import toolchain_env as TE  # noqa: E402

KEEP_MAPS = ('rv2_bq', 'base_reverse_')     # catalog ids kept: the published G12k map, the reversed-order control
CONFIG_EMPTIED = ('sheets', 'regions', 'closeup_previews', 'lead_areas', 'no_train_areas', 'verify_areas',
                  'retired_regions', 'retired_sheets', 'retired_controls', 'retired_no_train_areas',
                  'retired_verify_areas', 'retired_lead_areas')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- the volume
def chunk_plan(shape, chunks, rects, margin):
    """Chunk keys (iz, iy, ix) of a [depth, H, W] array meeting any source rect [x0, y0, x1, y1] grown by margin
    (pack_readerv2_annotator.chunk_plan, 2026-09-29)."""
    need = set()
    nz = -(-shape[0] // chunks[0])
    for x0, y0, x1, y1 in rects:
        r0, r1 = max(0, y0 - margin), min(shape[1], y1 + margin)
        c0, c1 = max(0, x0 - margin), min(shape[2], x1 + margin)
        if r1 <= r0 or c1 <= c0:
            continue
        for iy in range(r0 // chunks[1], (r1 - 1) // chunks[1] + 1):
            for ix in range(c0 // chunks[2], (c1 - 1) // chunks[2] + 1):
                need.update((iz, iy, ix) for iz in range(nz))
    return need


def sparse_copy(src, dst, rects, margin):
    """A zarr v2 [depth, H, W] array -> dst holding only the chunk files that meet the rects (+ margin), byte for
    byte: the same shape and keys; every other chunk reads as the fill value, as an absent chunk of the source does."""
    meta = json.loads((src / '.zarray').read_text(encoding='utf-8'))
    if meta.get('zarr_format') != 2 or len(meta['shape']) != 3:
        raise SystemExit(f'{src}: expected a zarr v2 [depth, H, W] array')
    sep = meta.get('dimension_separator') or '.'
    need = chunk_plan(meta['shape'], meta['chunks'], rects, margin)
    dst.mkdir(parents=True, exist_ok=True)
    for f in ('.zarray', '.zattrs'):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    n, nbytes = 0, 0
    for key in sorted(need):
        name = sep.join(str(k) for k in key)
        if (src / name).exists():
            (dst / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dst / name)
            n += 1
            nbytes += (dst / name).stat().st_size
    return dict(chunks_meeting=len(need), chunks_copied=n, chunk_bytes=nbytes, margin_px=margin)


# ------------------------------------------------------------------------------------------------- the window
def window_of(info, pieces):
    """[x0, x1) of the crop columns the named pieces' fragments cover; refused when another fragment meets it."""
    mine = [f for f in info['fragments'] if int(f['piece']) in pieces]
    if {int(f['piece']) for f in mine} != set(pieces):
        raise SystemExit(f"pieces {sorted(set(pieces) - {int(f['piece']) for f in mine})} are not in {info['name']}")
    x0, x1 = min(f['crop'][0] for f in mine), max(f['crop'][2] for f in mine)
    other = [int(f['piece']) for f in info['fragments'] if f not in mine and f['crop'][0] < x1 and f['crop'][2] > x0]
    if other:
        raise SystemExit(f'pieces {other} also meet columns {x0}..{x1}: name them too, or other pieces')
    return x0, x1, mine


def cut_info(info, name, x0, x1, frs, paths):
    """region.json for the window: fragments shifted to it ('source' kept), page box moved, sizes and checks."""
    out = {k: v for k, v in info.items() if k not in ('closeups', 'checks', 'carried', 'dir')}
    shifted = []
    for f in frs:
        g = dict(f)
        c0, r0, c1, r1 = f['crop']
        g['crop'] = [c0 - x0, r0, c1 - x0, r1]
        if 'page' in f:
            p0, q0, p1, q1 = f['page']
            g['page'] = [p0 - x0, q0, p1 - x0, q1]
        shifted.append(g)
    pb = info.get('page_box')
    out.update(name=name, width=int(x1 - x0), fragments=shifted, carried=[],
               page_box=[pb[0] + x0, pb[1], int(x1 - x0), pb[3]] if pb else None,
               surface_px=int(sum((f['crop'][2] - f['crop'][0]) * (f['crop'][3] - f['crop'][1]) for f in shifted)),
               sample=dict(of=info['name'], columns=[int(x0), int(x1)], pieces=sorted(int(f['piece']) for f in frs)),
               checks=dict(sample='cut by scripts/toolchain/pack_workspace.py; see PACK_INFO.json'), **paths)
    out['note'] = f"sample: {info['name']} columns {x0}..{x1} (pieces {', '.join(str(int(f['piece'])) for f in frs)})"
    return out


def cut_tif(src, dst, x0, x1):
    import tifffile
    a = tifffile.imread(src)
    tifffile.imwrite(dst, np.ascontiguousarray(a[..., x0:x1]), compression='zlib')


def cut_png(src, dst, x0, x1):
    from PIL import Image
    Image.fromarray(np.asarray(Image.open(src))[:, x0:x1]).save(dst)


def cut_npy(src, dst, x0, x1):
    a = np.load(src, mmap_mode='r')
    np.save(dst, np.ascontiguousarray(a[..., x0:x1]))


def stub_predictions(A, vol, info):
    """predict_crop over the region with a stub model (the mean of its input layers) and no normalisation: a
    function of every voxel inference reads, so two volumes that agree there give the same bits."""
    import torch

    class Mean(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=2) / 64.0

    saved = A.F.robust_norm
    A.F.robust_norm = lambda x: x
    try:
        return A.predict_crop(Mean(), vol, info['fragments'], [0, 0, info['width'], info['height']], torch.device('cpu'))
    finally:
        A.F.robust_norm = saved


# ------------------------------------------------------------------------------------------------------- pack
def pack(a):
    import readerv2_annotate as A
    import zarr
    cfg = A.config()
    ws = A.ws_dir()
    spec = A.H.read(ws / 'workspace.json')
    entry = next((r for r in spec['regions'] if r['name'] == a.region), None)
    if entry is None:
        raise SystemExit(f'{a.region}: not in {ws / "workspace.json"}')
    src_dir = TE.local_path(entry['dir'], base=ws)
    info = A.H.read(src_dir / 'region.json')
    if info.get('closeups') or info.get('patches'):
        raise SystemExit(f'{a.region}: holds close-up patches; choose a line without them for a sample')
    pieces = sorted({int(p) for p in a.pieces.split(',')})
    x0, x1, frs = window_of(info, pieces)
    name = a.name or f"SAMPLE_{a.region}_x{x0}"
    out = Path(a.out) if a.out else ROOT / 'output' / f'workspace_pack_{time.strftime("%Y%m%d")}'
    stage = out / name
    if stage.exists():
        raise SystemExit(f'{stage} exists')
    inst = f'output/{name}'                               # where install puts the pack, relative to the repo root
    wsd, rd = stage / 'workspace', stage / 'workspace' / 'regions' / name
    for d in (rd / 'maps', rd / 'ft_maps', wsd / 'labels', wsd / 'finetune'):
        d.mkdir(parents=True)
    log(f'{name}: {a.region} columns {x0}..{x1} ({x1 - x0} px), pieces {pieces}')

    # the sheet volume: the window's fragments' source rects + MARGIN, chunk files as they are
    zsrc = TE.local_path(info['zarr'])
    zrel = Path('volume') / zsrc.parent.name / zsrc.name
    vol_report = sparse_copy(zsrc, stage / zrel, [f['source'] for f in frs], A.PATCH)
    for f in ('.zgroup', '.zattrs'):
        if (zsrc.parent / f).exists():
            shutil.copy2(zsrc.parent / f, stage / zrel.parent / f)
    log(f"volume: {vol_report['chunks_copied']} of {vol_report['chunks_meeting']} chunks, "
        f"{vol_report['chunk_bytes'] / 2**20:.0f} MiB")
    paths = dict(zarr=f'{inst}/{zrel.as_posix()}')
    for key in ('layers_report', 'ledger'):
        if info.get(key) and TE.local_path(info[key]).exists():
            p = TE.local_path(info[key])
            shutil.copy2(p, stage / 'volume' / p.name)
            paths[key] = f'{inst}/volume/{p.name}'
    cut = cut_info(info, name, x0, x1, frs, paths)

    # the region's files cut to the window
    cut_npy(src_dir / 'stack.npy', rd / 'stack.npy', x0, x1)
    cut_tif(src_dir / 'sheet_ct.tif', rd / 'sheet_ct.tif', x0, x1)
    cut_png(src_dir / 'valid.png', rd / 'valid.png', x0, x1)
    if (src_dir / 'base_prob.npy').exists():
        cut_npy(src_dir / 'base_prob.npy', rd / 'base_prob.npy', x0, x1)
    for t in sorted((src_dir / 'ft_maps').glob(f"{a.region}_k*_base_*.tif")):
        cut_tif(t, rd / 'ft_maps' / t.name.replace(a.region, name, 1), x0, x1)
    cat = json.loads((src_dir / 'maps' / 'catalog.json').read_text(encoding='utf-8'))
    kept = []
    for m in cat:
        if not m['id'].startswith(KEEP_MAPS) or not (src_dir / 'maps' / m['file']).exists():
            continue
        new = dict(m, file=m['file'].replace(a.region, name, 1))
        cut_tif(src_dir / 'maps' / m['file'], rd / 'maps' / new['file'], x0, x1)
        kept.append(new)
    (rd / 'maps' / 'catalog.json').write_text(json.dumps(kept, indent=1) + '\n', encoding='utf-8')
    (rd / 'region.json').write_text(json.dumps(cut, indent=1) + '\n', encoding='utf-8')

    # checks: the sparse volume serves inference bit for bit, and the stack is its crop
    full, sparse = zarr.open(str(zsrc), mode='r'), zarr.open(str(stage / zrel), mode='r')
    p_full, p_sparse = stub_predictions(A, full, cut), stub_predictions(A, sparse, cut)
    same_pred = bool(np.array_equal(p_full, p_sparse))
    stack_ok = bool(np.array_equal(np.load(rd / 'stack.npy', mmap_mode='r'), crop_volume(sparse, cut)))
    log(f'checks: stub inference sparse == full: {same_pred}; stack == the sparse crop: {stack_ok}')
    if not (same_pred and stack_ok):
        raise SystemExit('a check failed; nothing is zipped (the stage is kept for inspection)')

    # workspace.json, the config, the record
    w_entry = dict(entry, name=name, dir=f'regions/{name}', width=cut['width'], page_box=cut['page_box'],
                   note=cut['note'])
    for k in ('verify', 'no_train', 'view'):
        w_entry.pop(k, None)
    model = cfg['model']
    (wsd / 'workspace.json').write_text(json.dumps(dict(
        schema=spec.get('schema', 'ink-explorer-workspace-v1'), created_utc=A.H.now(),
        config='configs/ink/readerv2_annotate.local.json',
        title=f'Sample workspace: {name}', hint=f"A window of {a.region} for trying the toolchain on a new machine. "
                                                "Paint, retrain, explain; screening only.",
        surface_note=spec.get('surface_note', ''), base_model_label=spec.get('base_model_label', model.get('label', '')),
        checkpoint=model['checkpoint'], base_sha256=model['sha256'], base_by_scroll={},
        finetune=spec.get('finetune'), verify_areas=[], no_train_areas=[], regions=[w_entry],
        exploration_publications=[]), indent=1) + '\n', encoding='utf-8')
    local = {k: v for k, v in cfg.items()}
    for k in CONFIG_EMPTIED:
        if k in local:
            local[k] = []
    local.update(workspace=f'{inst}/workspace', title=f'Sample workspace: {name}', model_by_scroll={},
                 _doc=f'The config of the sample workspace {name} (scripts/toolchain/pack_workspace.py install copies it '
                      'to configs/ink/readerv2_annotate.local.json when there is none). Its one region is listed in '
                      'the workspace\'s workspace.json; "sheets" is empty, so `readerv2_annotate.py build` builds '
                      'nothing here.')
    (stage / 'readerv2_annotate.local.json').write_text(json.dumps(local, indent=1) + '\n', encoding='utf-8')
    commit = subprocess.run(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], cwd=str(ROOT), capture_output=True,
                            text=True).stdout.strip()
    files = sorted(p for p in stage.rglob('*') if p.is_file())
    info_rec = dict(schema='workspace-pack-v1', name=name, made_utc=A.H.now(), commit=commit, install_to=inst,
                    source=dict(workspace=str(ws), region=a.region, columns=[int(x0), int(x1)], pieces=pieces,
                                zarr=str(info['zarr'])),
                    base_model=dict(checkpoint=model['checkpoint'], sha256=model['sha256']),
                    volume=vol_report, checks=dict(stub_inference_sparse_equals_full=same_pred,
                                                   stack_equals_sparse_crop=stack_ok),
                    left_out='the user\'s labels, fine-tune runs and the maps fine-tuned on them',
                    bytes=sum(p.stat().st_size for p in files))
    (stage / 'PACK_INFO.json').write_text(json.dumps(info_rec, indent=1) + '\n', encoding='utf-8')
    (stage / 'README.md').write_text(README.format(name=name, region=a.region, x0=x0, x1=x1, pieces=pieces,
                                                   mib=info_rec['bytes'] / 2**20), encoding='utf-8')
    files = sorted(p for p in stage.rglob('*') if p.is_file())
    (stage / 'MANIFEST.sha256').write_text(''.join(f'{sha256_file(p)}  {p.relative_to(stage).as_posix()}\n'
                                                   for p in files), encoding='utf-8')
    log(f'{stage}: {len(files) + 1} files, {info_rec["bytes"] / 2**20:.0f} MiB')
    if a.zip:
        z = out / f'{name}.zip'
        with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for p in sorted(stage.rglob('*')):
                if p.is_file():
                    zf.write(p, f'{name}/{p.relative_to(stage).as_posix()}')
        log(f'{z}: {z.stat().st_size / 2**20:.0f} MiB')
    return stage


def crop_volume(vol, info):
    """The region's [depth, h, w] crop of a sheet volume through its fragments (build_region's rule)."""
    out = np.zeros((vol.shape[0], info['height'], info['width']), np.uint8)
    for f in info['fragments']:
        c0, r0, c1, r1 = f['crop']
        s0, t0, s1, t1 = f['source']
        out[:, r0:r1, c0:c1] = np.asarray(vol[:, t0:t1, s0:s1])
    return out


README = """# {name}: a sample annotation workspace

A window of the line region `{region}` (columns {x0}..{x1}, pieces {pieces}), cut on SPICYBOY by
`scripts/toolchain/pack_workspace.py`, {mib:.0f} MiB. It is for trying the toolchain on a new machine: open it in the
annotator, paint ink and not-ink, retrain, see the fine-tuned map, explain the run in the ink audit. Screening only.

Install, from the repo root (it goes to `output/{name}/`; an existing `configs/ink/readerv2_annotate.local.json` is
never overwritten):

    python scripts/toolchain/pack_workspace.py install <this folder, or its .zip>

The base model (TM3R) comes from the asset manifest: `python scripts/toolchain/fetch_assets.py --from <asset folder>`.
What is in it, and what was checked: PACK_INFO.json. Every file's SHA-256: MANIFEST.sha256.
"""


# ---------------------------------------------------------------------------------------------------- install
def install(src):
    src = Path(src)
    tmp = None
    if src.suffix.lower() == '.zip':
        with zipfile.ZipFile(src) as z:
            tops = {n.split('/', 1)[0] for n in z.namelist() if n.strip('/')}
            if len(tops) != 1:
                raise SystemExit(f'{src}: expected one top folder, found {sorted(tops)}')
            name = tops.pop()
            dest = ROOT / 'output' / name
            if dest.exists():
                raise SystemExit(f'{dest} exists: remove it or install elsewhere')
            tmp = ROOT / 'output' / f'.{name}.installing'
            z.extractall(tmp)
            src = tmp / name
    name = src.name
    info = json.loads((src / 'PACK_INFO.json').read_text(encoding='utf-8'))
    dest = ROOT / info['install_to']
    bad = []
    for line in (src / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
        h, rel = line.split('  ', 1)
        if sha256_file(src / rel) != h:
            bad.append(rel)
    if bad:
        raise SystemExit(f'{len(bad)} file(s) differ from MANIFEST.sha256: {bad[:5]}')
    if src.resolve() != dest.resolve():
        if dest.exists():
            raise SystemExit(f'{dest} exists: remove it or install elsewhere')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if tmp:
            shutil.move(str(src), str(dest))              # extracted for this install: moved, not copied
        else:
            shutil.copytree(src, dest)
    if tmp and tmp.exists():
        shutil.rmtree(tmp)                                # the now empty extraction folder
    cfg = ROOT / 'configs' / 'ink' / 'readerv2_annotate.local.json'
    if cfg.exists():
        print(f'{cfg} exists and is kept. To use the sample, point its "workspace" at {info["install_to"]}/workspace '
              f'(or set RV2A_CONFIG={info["install_to"]}/readerv2_annotate.local.json).')
    else:
        shutil.copyfile(dest / 'readerv2_annotate.local.json', cfg)
        print(f'{cfg} written: the workspace is {info["install_to"]}/workspace')
    print(f'installed {name} at {dest} (MANIFEST checked)')
    return dest


# ---------------------------------------------------------------------------------------------------- selftest
def selftest():
    import selftest_scratch as S
    d = S.make('pack_workspace')
    fails = []

    def check(ok, what):
        if not ok:
            fails.append(what)
            print('FAIL', what)

    # chunk plan: a rect + margin meets the right chunk keys
    need = chunk_plan([21, 1000, 2000], [21, 128, 128], [[300, 100, 400, 200]], 128)
    check(need == {(0, iy, ix) for iy in range(0, 3) for ix in range(1, 5)}, f'chunk plan {sorted(need)}')
    # sparse copy of a real zarr v2 array: copied chunks read the same, absent ones read as the fill value
    import zarr
    src = d / 'src.zarr' / '0'
    z = zarr.open_array(str(src), mode='w', shape=(3, 300, 500), chunks=(3, 128, 128), dtype='u1', zarr_format=2,
                        compressor=None, fill_value=0, dimension_separator='.')
    rng = np.random.default_rng(1)
    z[:] = rng.integers(1, 255, (3, 300, 500), dtype=np.uint8)
    rep = sparse_copy(src, d / 'dst.zarr' / '0', [[10, 10, 50, 50]], 20)
    zs = zarr.open_array(str(d / 'dst.zarr' / '0'), mode='r')
    check(rep['chunks_copied'] == 1 and np.array_equal(zs[:, :128, :128], z[:, :128, :128]) and
          not zs[:, 200:, 300:].any(), f'sparse copy {rep}')
    # the window: whole pieces only, shifted crop / page, source kept
    info = dict(name='R', width=900, height=50, page_box=[96, 1000, 900, 50], fragments=[
        dict(piece=1, crop=[0, 0, 300, 50], page=[96, 1000, 396, 1050], source=[5000, 0, 5300, 50]),
        dict(piece=2, crop=[300, 0, 600, 40], page=[396, 1000, 696, 1040], source=[7000, 3, 7300, 43]),
        dict(piece=3, crop=[600, 0, 900, 50], page=[696, 1000, 996, 1050], source=[9000, 0, 9300, 50])])
    x0, x1, frs = window_of(info, [2])
    cut = cut_info(info, 'S', x0, x1, frs, dict(zarr='output/S/volume/a/0'))
    check((x0, x1) == (300, 600) and cut['fragments'][0]['crop'] == [0, 0, 300, 40] and
          cut['fragments'][0]['source'] == [7000, 3, 7300, 43] and cut['page_box'] == [396, 1000, 300, 50] and
          cut['width'] == 300 and cut['zarr'] == 'output/S/volume/a/0', f'the cut {cut}')
    try:
        window_of(dict(info, fragments=info['fragments'] + [dict(piece=9, crop=[550, 0, 650, 50], source=[0, 0, 100, 50])]),
                  [2])
        fails.append('a window another piece meets was accepted')
    except SystemExit:
        pass
    # cutting files keeps the columns
    a = rng.integers(0, 255, (2, 7, 20), dtype=np.uint8)
    np.save(d / 'a.npy', a)
    cut_npy(d / 'a.npy', d / 'b.npy', 5, 12)
    check(np.array_equal(np.load(d / 'b.npy'), a[..., 5:12]), 'cut npy')
    import tifffile
    tifffile.imwrite(d / 'a.tif', a[0])
    cut_tif(d / 'a.tif', d / 'b.tif', 5, 12)
    check(np.array_equal(tifffile.imread(d / 'b.tif'), a[0][:, 5:12]), 'cut tif')
    print(f'pack_workspace selftest: {len(fails)} failure(s)')
    if not fails:
        S.remove(d)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--region', required=True)
    p.add_argument('--pieces', required=True, help='comma-separated piece ids: whole pieces next to each other')
    p.add_argument('--name')
    p.add_argument('--out')
    p.add_argument('--zip', action='store_true')
    i = sub.add_parser('install')
    i.add_argument('pack')
    sub.add_parser('selftest')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        return selftest()
    if a.cmd == 'install':
        install(a.pack)
        return 0
    pack(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
