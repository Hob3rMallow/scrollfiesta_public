"""Reader-v2 ink maps from villa's OFFICIAL surface-volume renderer, vc_render_tifxyz, on our sheets.

User request (2026-09-29): "render our sheets using the official solution in vc_render_tifxyz in villa before running
ink detection ... re-run the readerv2 model on pherc0343 and pherc211 and pherc1447".

Per box (config configs/ink/readerv2_vcrender.json; every stage resumes from its outputs):
  1. export   -- sheet_layers.exe --tifxyz (native, frozen in <experiment>/bin): the sheet's own depth-zero geometry as
                 a VC3D tifxyz segment on the corners of the big sheet's pixel grid (so the renderer's canvas pixel
                 (r, c) is sheet pixel (r, c)); every mirror-imaged piece reflected to the team's reading handedness;
                 the renderer's canvas mask (clean cell, inward normal, present RAW for all 21 layers) and a ledger
                 (src/flatten/rawtex_tifxyz.h).
  2. render   -- vc_render_tifxyz (ScrollPrize/villa origin/main, frozen in <experiment>/bin/vc_render):
                 --scale 1 --group-idx 0 --num-slices 21 --slice-step 1 --flip-normals --zarr-output.
  3. infer    -- reader-v2 with the author's command on the three 17-layer windows of the author's best-quality
                 script, on the renderer's canvas, masked by the export's canvas mask (as readerv2_bonanza.py).
  4. to sheet -- sheet_layers --canvas-to-sheet moves each window's map onto the big sheet's grid (reflected pieces
                 un-reflected); best quality = the author's rounded mean of the three windows.
  5. publish  -- ink_outs/vcrender/<name>_readerv2_vcrender[_bestquality]_ink.tif (+ strip pages, previews, README).
  6. compare  -- the render against sheet_layers' own volume of the box (vcrender_compare.py), and the maps against
                 the published sheet_layers maps (first set and apron), on all / reflected / team-handed pieces.
Screening only: no letters are claimed.

    python/.venv/Scripts/python.exe scripts/ink/readerv2_vcrender.py [--config CFG] [--list] [--only BOX ...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readerv2_bonanza as bz  # noqa: E402  (box discovery, combine, previews, strips)

ROOT = bz.ROOT
CONFIG = bz.TE.config_file('configs/ink/readerv2_vcrender.json')
PY = bz.PY
read, write, sha, log, now = bz.read, bz.write, bz.sha, bz.log, bz.now


def model_tag(cfg):
    """File-name tag of the model's maps in the box folders (<tag>_<model_tag>_<window>.tif): 'readerv2' unless the
    config runs another reader-v2-family checkpoint (config 'model_tag', e.g. 'G12k', 2026-10-03)."""
    return cfg.get('model_tag', 'readerv2')


def tagged(name, cfg):
    """A box-folder record of the config's model: the reader-v2 set keeps its 09-29 names (receipt.json, ...);
    another model's carry its tag (receipt_G12k.json), so several models can read one rendered box."""
    mt = model_tag(cfg)
    if mt == 'readerv2':
        return name
    stem, _, ext = name.rpartition('.')
    return f'{stem}_{mt}.{ext}'


def model_label(cfg):
    return cfg['model'].get('label', 'reader-v2')


def put(src, dst):
    """bz.place that always replaces: bz.place keeps an existing file of the same size, and a CT bake and the
    renderer's composite of one sheet grid can have the same size."""
    src, dst = Path(src), Path(dst)
    if dst.exists() and not os.path.samefile(src, dst):
        dst.unlink()
    return bz.place(src, dst)


# ---------------------------------------------------------------- binaries
def frozen_bins(exp, cfg):
    return bz.recorded_binaries(exp, ('sheet_layers', 'sheet_strip_texture', 'vc_render'))


# ---------------------------------------------------------------- stages
def export(box, out, exe, cfg):
    tag = box['box'].lower()
    ledger = out / f'{tag}_tifxyz_ledger.json'
    if ledger.exists():
        return read(ledger)
    seg = out / f'{tag}_tifxyz'
    if seg.exists():
        shutil.rmtree(seg)                           # a killed export; the tool refuses to replace a segment
    env = dict(os.environ, OMP_NUM_THREADS=str(cfg['render_threads']))
    t = time.time()
    with (out / 'export.log').open('w') as lf:
        rc = subprocess.run([str(exe), str(Path(box['layout']) / 'stage6_repaired.vmesh'), box['raw'], box['axis'],
                             str(out), '--id', tag, '--tifxyz'], stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0 or not ledger.exists():
        why = [l.strip() for l in (out / 'export.log').read_text(errors='replace').splitlines() if l.startswith('ERROR')]
        raise RuntimeError(f"sheet_layers --tifxyz exit {rc}: {why[0] if why else 'see export.log'}")
    L = read(ledger)
    ms, hd = L['mask_stats'], L['handedness']
    log(f"{box['box']}: exported {L['node_grid']['shape_hw']} nodes, {hd['pieces']} pieces ({hd['reflected']} reflected); "
        f"canvas mask {ms['mask_px']:,} px ({ms['reversed_px']:,} reversed, {ms['polluted_px']:,} polluted, "
        f"{ms['missing_raw_px']:,} missing RAW) ({time.time() - t:.0f}s)")
    return L


def render(box, out, vc_exe, cfg):
    tag = box['box'].lower()
    vc = cfg['vc_render']
    zarr = out / f'{tag}_vcrender.zarr'
    done = out / 'render_done.json'
    if done.exists() and (zarr / '0' / '.zarray').exists():
        return read(done)
    part = out / f'{tag}_vcrender.zarr.partial'
    for p in (part, zarr):
        if p.exists():
            shutil.rmtree(p)
    cmd = [str(vc_exe), '--volume', str(Path(box['raw']) / '0'), '--scale', '1', '--group-idx', '0',
           '--segmentation', str(out / f'{tag}_tifxyz'), '--num-slices', str(vc['num_slices']),
           '--slice-step', str(vc['slice_step']), *(['--flip-normals'] if vc['flip_normals'] else []),
           '--zarr-output', str(part), '--pyramid', '0', '--cache-gb', str(vc['cache_gb']),
           '--voxel-size', str(box['voxel_um']), '--voxel-unit', 'micrometer']
    env = dict(os.environ, OMP_NUM_THREADS=str(vc['threads']))
    t = time.time()
    with (out / 'vc_render.log').open('w') as lf:
        lf.write(' '.join(cmd) + '\n')
        lf.flush()
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0 or not (part / '0' / '.zarray').exists():
        raise RuntimeError(f'vc_render_tifxyz exit {rc} (see {out / "vc_render.log"})')
    part.replace(zarr)
    meta = json.loads((zarr / '0' / '.zarray').read_text())
    rec = dict(cmd=cmd, seconds=round(time.time() - t, 1), shape=meta['shape'], chunks=meta['chunks'],
               compressor=meta['compressor'], finished_utc=now())
    write(done, rec)
    log(f"{box['box']}: vc_render_tifxyz {meta['shape']} ({rec['seconds']:.0f}s)")
    return rec


def infer_all(box, out, cfg):
    """The best-quality windows as concurrent processes on the renderer's canvas (readerv2_bonanza.infer_all)."""
    tag = box['box'].lower()
    inf = cfg['inference']
    if inf.get('reader') == 'main_p30m':
        return bz.production_map(cfg, out / f'{tag}_vcrender.zarr', out / f'{tag}_vcrender_mask.tif',
                                 out / f'{tag}_vcrender_main_p30m_bq_canvas.tif')
    tmp = ROOT / cfg['experiment'] / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ, PYTHONPATH=str(ROOT / 'python/src'), TEMP=str(tmp), TMP=str(tmp), OMP_NUM_THREADS='4',
                    **cfg['gpu_env'])
    code = ('import sys; from scrollunwrap.ink9um import run_vendored_inference; '
            'sys.exit(run_vendored_inference(sys.argv[1:]))')
    tifs, running = {}, []
    t = time.time()
    for window, (lo, hi) in inf['windows'].items():
        tif = out / f'{tag}_vcrender_{model_tag(cfg)}_{window}_canvas.tif'
        tifs[window] = tif
        if tif.exists():
            continue
        part = out / f'{tag}_vcrender_{model_tag(cfg)}_{window}_canvas.partial.tif'
        args = [str(out / f'{tag}_vcrender.zarr' / '0'), str(ROOT / cfg['model']['checkpoint']), str(part),
                '--mask-path', str(out / f'{tag}_vcrender_mask.tif'), '--overlap', str(inf['overlap']),
                '--blend-mode', inf['blend_mode'], '--direction', inf['direction'], '--no-compile', '--gpus', '0',
                '--batch-size', str(inf['batch_size']), '--num-workers', str(inf['num_workers']),
                '--layer-start', str(lo), '--layer-end', str(hi)]
        env = dict(base_env)
        if window in cfg.get('gpu_by_window', {}):          # PCI index (CUDA_DEVICE_ORDER=PCI_BUS_ID)
            env['CUDA_VISIBLE_DEVICES'] = str(cfg['gpu_by_window'][window])
        lf = (out / tagged(f'infer_{window}.log', cfg)).open('w')
        proc = subprocess.Popen([str(PY), '-c', code, *args], stdout=lf, stderr=subprocess.STDOUT, env=env,
                                cwd=str(ROOT))
        running.append((window, lo, hi, proc, lf, part, tif))
    errors = []
    for window, lo, hi, proc, lf, part, tif in running:
        rc = proc.wait()
        lf.close()
        if rc != 0 or not part.exists():
            errors.append(f"window {window} exit {rc} (see {out / tagged(f'infer_{window}.log', cfg)})")
            continue
        part.replace(tif)
        log(f"{box['box']}: {model_label(cfg)} window {window} [{lo},{hi}) done ({time.time() - t:.0f}s)")
    if errors:
        raise RuntimeError('inference ' + '; '.join(errors))
    return tifs


def to_sheet(box, out, exe, canvas_tifs, mtag='readerv2'):
    """Each window's canvas map onto the big sheet's grid (sheet_layers --canvas-to-sheet)."""
    tag = box['box'].lower()
    ledger = out / f'{tag}_tifxyz_ledger.json'
    sheets = {}
    for window, ctif in canvas_tifs.items():
        stif = out / f'{tag}_{mtag}_{window}.tif'
        sheets[window] = stif
        if stif.exists():
            continue
        part = out / f'{tag}_{mtag}_{window}.partial.tif'
        with (out / f"to_sheet_{window}{'' if mtag == 'readerv2' else '_' + mtag}.log").open('w') as lf:
            rc = subprocess.run([str(exe), '--canvas-to-sheet', str(ledger), str(ctif), str(part)], stdout=lf,
                                stderr=subprocess.STDOUT).returncode
        if rc != 0 or not part.exists():
            raise RuntimeError(f'canvas-to-sheet exit {rc} for {window}')
        part.replace(stif)
    return sheets


def stats(box, out, plain, bq, cfg):
    """readerv2_bonanza.stats over the export's sheet-grid mask."""
    import tifffile
    tag = box['box'].lower()
    sj = out / tagged(f'{tag}_ink_stats.json', cfg)
    if sj.exists():
        return read(sj)
    mask = tifffile.imread(out / f'{tag}_vcrender_sheet_mask.tif') > 0
    res = dict(mask_px=int(mask.sum()))
    for key, path in (('plain', plain), ('bestquality', bq)):
        ink = tifffile.imread(path)
        v = ink[mask].astype(np.float32) / 255.0
        q = np.percentile(v, [50, 90, 99, 99.9]) if v.size else [0, 0, 0, 0]
        res[key] = dict(p50=float(q[0]), p90=float(q[1]), p99=float(q[2]), p999=float(q[3]),
                        frac_ge_05=float(np.mean(v >= .5)) if v.size else 0.0)
        H, W = ink.shape
        S = 512
        rows = []
        for y in range(0, max(1, H - S + 1), 256):
            for x in range(0, max(1, W - S + 1), 256):
                m = mask[y:y + S, x:x + S]
                if m.mean() < .6:
                    continue
                p = ink[y:y + S, x:x + S][m]
                rows.append((float((p >= 128).mean()), int(y), int(x)))
        rows.sort(reverse=True)
        res[key]['top_windows_yx_512'] = [dict(y=y, x=x, frac_ge_05=round(f, 4)) for f, y, x in rows[:20]]
    write(sj, res)
    return res


def publish(box, out, plain, bq, cfg):
    """ink_outs/vcrender/<name>_readerv2_vcrender[_bestquality]_ink.tif; png/ previews; ct/ the CT sheet."""
    import tifffile
    outs = ROOT / cfg['ink_outs']
    for sub in ('png', 'ct'):
        (outs / sub).mkdir(parents=True, exist_ok=True)
    tag = box['box'].lower()
    name = box['name']
    lo, hi = cfg['preview']['lo'], cfg['preview']['hi']
    lab = cfg['publish_label']
    files = dict(ink=outs / f'{name}_{lab}_ink.tif', ink_bestquality=outs / f'{name}_{lab}_bestquality_ink.tif',
                 ct=outs / 'ct' / f'{name}_ct.tif', mask=outs / 'masks' / f'{name}_{lab}_mask.tif',
                 tifxyz_ledger=outs / 'masks' / f'{name}_{lab}_tifxyz_ledger.json')
    (outs / 'masks').mkdir(parents=True, exist_ok=True)
    bz.place(plain, files['ink'])
    bz.place(bq, files['ink_bestquality'])
    bz.place(out / f'{tag}_vcrender_sheet_mask.tif', files['mask'])
    shutil.copy2(out / f'{tag}_tifxyz_ledger.json', files['tifxyz_ledger'])
    vct = out / f'{tag}_vcrender_ct.tif'            # the official renderer's CT once the ctpage stage made it
    if vct.exists():
        put(vct, files['ct'])
    elif Path(box['sheet_tif']).exists():
        bz.place(box['sheet_tif'], files['ct'])
    mask = None
    for key in ('ink', 'ink_bestquality'):
        png = outs / 'png' / files[key].with_suffix('.png').name
        if not png.exists():
            if mask is None:
                mask = tifffile.imread(out / f'{tag}_vcrender_sheet_mask.tif') > 0
            bz.preview(files[key], png, mask, lo, hi)
        files[key + '_png'] = png
    ov = outs / 'png' / f'{name}_{lab}_overview.png'
    if not ov.exists() and files['ct'].exists():
        if mask is None:
            mask = tifffile.imread(out / f'{tag}_vcrender_sheet_mask.tif') > 0
        bz.overview(files['ct'], files['ink'], mask, ov, lo, hi)
    files['overview_png'] = ov
    return {k: str(v) for k, v in files.items()}


def compare_render(box, out, cfg):
    """vc_render's layers vs sheet_layers' own volume of the box (vcrender_compare.py), inside both masks."""
    tag = box['box'].lower()
    cj = out / 'render_compare.json'
    if cj.exists():
        return read(cj)
    vol = cfg['compare'].get('layer_volumes', {}).get(box['box'])     # {zarr, mask}: a job's own sheet_layers run
    if vol:
        ours, ours_mask, run = ROOT / vol['zarr'], ROOT / vol['mask'], vol['zarr']
    else:
        for exp in cfg['compare']['layer_runs']:
            ours = ROOT / exp / 'boxes' / box['box'] / f'{tag}_layers.zarr'
            if ours.exists():
                ours_mask, run = ours.parent / f'{tag}_layers_mask.tif', ours.parent.parent.parent.name
                break
        else:
            return dict(skipped='no sheet_layers volume of this box')
    if not ours.exists():
        return dict(skipped=f'no sheet_layers volume at {ours}')
    with (out / 'render_compare.log').open('w') as lf:
        rc = subprocess.run([str(PY), str(ROOT / 'scripts/ink/vcrender_compare.py'), '--ledger',
                             str(out / f'{tag}_tifxyz_ledger.json'), '--vc', str(out / f'{tag}_vcrender.zarr'),
                             '--vc-mask', str(out / f'{tag}_vcrender_mask.tif'), '--ours', str(ours), '--ours-mask',
                             str(ours_mask), '--out', str(cj)], stdout=lf,
                            stderr=subprocess.STDOUT).returncode
    if rc != 0 or not cj.exists():
        return dict(error=f'vcrender_compare exit {rc}')
    r = read(cj)
    log(f"{box['box']}: render vs sheet_layers ({run}): mean r {r['mean_r']:.4f}, "
        f"reversed {r['mean_r_reversed']:.3f}, mean |diff| {r['mean_mad']:.2f} grey")
    return r


def compare_maps(box, out, plain, bq, cfg):
    """The new maps vs the published sheet_layers maps of the same sheet, on all / reflected / team-handed pieces."""
    import tifffile
    tag = box['box'].lower()
    cj = out / tagged('map_compare.json', cfg)
    if cj.exists():
        return read(cj)
    led = read(out / f'{tag}_tifxyz_ledger.json')
    H, W = led['sheet_grid']['shape_hw']
    refl = np.zeros(W, bool)
    for p in led['pieces']:
        if p[6]:
            refl[max(p[0] - 1, 0):min(p[1], W)] = True
    vmask = tifffile.imread(out / f'{tag}_vcrender_sheet_mask.tif') > 0
    new = {'plain': tifffile.imread(plain), 'bestquality': tifffile.imread(bq)}
    res = dict(reflected_columns=int(refl.sum()), sets={})
    for label, pat in cfg['compare']['maps'].items():
        for key in ('plain', 'bestquality'):
            old_p = ROOT / pat.format(name=box['name'], kind='' if key == 'plain' else '_bestquality')
            if not old_p.exists():
                continue
            old = tifffile.imread(old_p)
            if old.shape != (H, W):
                res['sets'][f'{label}_{key}'] = dict(file=str(old_p), error=f'grid {old.shape} != {(H, W)}')
                continue
            both = vmask & (old > 0)
            rec = dict(file=str(old_p))
            for part, sel in (('all', both), ('reflected', both & refl[None, :]), ('team', both & ~refl[None, :])):
                a = new[key][sel].astype(np.float32)
                b = old[sel].astype(np.float32)
                if a.size < 100:
                    rec[part] = dict(px=int(a.size))
                    continue
                rec[part] = dict(px=int(a.size), r=float(np.corrcoef(a, b)[0, 1]), mad=float(np.abs(a - b).mean()),
                                 share_new=float((a >= 128).mean()), share_old=float((b >= 128).mean()))
            res['sets'][f'{label}_{key}'] = rec
    write(cj, res)
    for k, v in res['sets'].items():
        if 'all' in v and 'r' in v['all']:
            log(f"{box['box']}: map vs {k}: r {v['all']['r']:.3f} (reflected {v['reflected'].get('r', float('nan')):.3f}, "
                f"team {v['team'].get('r', float('nan')):.3f}); share>=0.5 {100 * v['all']['share_new']:.2f}% vs "
                f"{100 * v['all']['share_old']:.2f}%")
    return res


def reexport(box, out, exe, cfg):
    """Re-run the export with the build that also writes the CT mask (ledger 'canvas_ct_mask'): the segment, both
    masks and the pieces must come out byte-identical to the first export (whose render and maps stand), else the
    first export is restored and the box fails."""
    tag = box['box'].lower()
    ledger = out / f'{tag}_tifxyz_ledger.json'
    L = read(ledger)
    if 'canvas_ct_mask' in L:
        return L
    names = [f'{tag}_tifxyz', f'{tag}_vcrender_mask.tif', f'{tag}_vcrender_sheet_mask.tif', f'{tag}_tifxyz_ledger.json']
    old = out / 'export_v1'
    old.mkdir(exist_ok=True)
    for n in names:
        if (out / n).exists():
            (out / n).replace(old / n)
    try:
        export(box, out, exe, cfg)
        files = [f'{tag}_tifxyz/{f}' for f in ('x.tif', 'y.tif', 'z.tif', 'mask.tif')] + names[1:3]
        diff = [f for f in files if sha(out / f) != sha(old / f)]
        N = read(ledger)
        if diff or N['pieces'] != L['pieces'] or N['mask_stats'] != L['mask_stats']:
            raise RuntimeError(f're-export differs from the first export: {diff or "pieces/mask stats"}')
    except Exception:
        for n in names:
            p = out / n
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
            if (old / n).exists():
                (old / n).replace(p)
        raise
    shutil.rmtree(old)
    log(f"{box['box']}: re-export byte-identical; CT mask {N['ct_mask_px']:,} px")
    return N


def render_canvases(box, out, led):
    """The vc_render_tifxyz canvases a sheet-grid volume must equal, as [(col0, col1, sheet column - col0 -> canvas
    column, canvas array)]: the box's own blosc render (<tag>_vcrender.zarr, the one reader-v2 read) or, for a sheet
    inked block by block (scripts/ink/region_ink_all.py; control 'blocks_from' = that run's dir; 2026-10-06, the
    PHerc0211 21^3 squares sheet, whose canvas is too wide to infer whole), each block's render of its own --window
    export (b<k>/l21.zarr: the same frozen vc_render_tifxyz on the same sheet geometry -- a window export is tested
    equal to the whole export node for node), mapped by that block's own ledger."""
    import zarr
    from vcrender_compare import sheet_columns
    own = out / f"{box['box'].lower()}_vcrender.zarr"
    if own.exists():
        return [(0, int(led['sheet_grid']['shape_hw'][1]), sheet_columns(led), zarr.open(str(own), mode='r')['0'])]
    if not box.get('blocks_from'):
        raise RuntimeError(f'nothing to verify the sheet volume against: no {own.name} and no blocks_from run')
    run = ROOT / box['blocks_from']
    plan = read(run / 'blocks.json')
    if list(plan['full_hw']) != list(led['sheet_grid']['shape_hw']):
        raise RuntimeError(f"blocks_from {run} is a {plan['full_hw']} sheet, not {led['sheet_grid']['shape_hw']}")
    canvases = []
    for b in plan['blocks']:
        d = run / f"b{b['k']:02d}"
        bl = read(next((d / 'export').glob('*_tifxyz_ledger.json')))
        w = bl.get('window') or {}
        if (w.get('col0'), w.get('col1')) != (b['col0'], b['col1']):
            raise RuntimeError(f"block {b['k']}: ledger window {w} is not the plan's [{b['col0']}, {b['col1']})")
        canvases.append((b['col0'], b['col1'], sheet_columns(bl), zarr.open(str(d / 'l21.zarr'), mode='r')['0']))
    return canvases


def verify_sheet_volume(box, out, n_px=2_000_000, seed=0):
    """The sheet-grid volume must equal the blosc canvas render(s) reader-v2 read (render_canvases) moved by the
    ledgers' rule, exactly, on a sample of mask pixels; zero outside the mask. A mask pixel that no canvas column
    shows counts as differing."""
    import tifffile
    import zarr
    tag = box['box'].lower()
    led = read(out / f'{tag}_tifxyz_ledger.json')
    sv = zarr.open(str(out / f'{tag}_layers.zarr'), mode='r')['0']
    mask = tifffile.imread(out / f'{tag}_layers_mask.tif') > 0
    rr, cc = np.nonzero(mask)
    rng = np.random.default_rng(seed)
    if rr.size > n_px:
        pick = rng.choice(rr.size, n_px, replace=False)
        rr, cc = rr[pick], cc[pick]
    order = np.argsort(cc, kind='stable')
    rr, cc = rr[order], cc[order]
    canvases = render_canvases(box, out, led)
    bad, checked = 0, 0
    for c0, c1, src, cv in canvases:
        for b0 in range(c0, c1, 4096):
            b1 = min(b0 + 4096, c1)
            sel = np.nonzero((cc >= b0) & (cc < b1))[0]
            if sel.size == 0:
                continue
            s = src[cc[sel] - c0]
            bad += int((s < 0).sum())
            sel, s = sel[s >= 0], s[s >= 0]
            if sel.size == 0:
                continue
            a = sv[:, :, b0:b1][:, rr[sel], cc[sel] - b0]
            lo, hi = int(s.min()), int(s.max()) + 1
            b = cv[:, :, lo:hi][:, rr[sel], s - lo]
            bad += int((a != b).any(0).sum())
            checked += sel.size
    off = np.nonzero(~mask[:, :4096].any(0))[0][:64]
    outside = int(np.asarray(sv[:, :, :4096])[:, :, off].any()) if off.size else 0
    return dict(checked_px=checked, differing_px=bad, nonzero_outside_mask_sampled=outside,
                against='own render' if len(canvases) == 1 and canvases[0][0] == 0 and
                (out / f'{tag}_vcrender.zarr').exists() else f"{len(canvases)} block renders of {box['blocks_from']}")


def sheet_volume(box, out, exe, vc_exe, cfg):
    """<tag>_layers.zarr / _layers_mask.tif / _layers_report.json on the big sheet's grid from the official render
    (sheet_layers --canvas-to-sheet-zarr; the renderer writes an uncompressed copy for the native reader, removed
    once the sheet volume is verified equal to the render reader-v2 read)."""
    tag = box['box'].lower()
    rep = out / f'{tag}_layers_report.json'
    if rep.exists() and (out / f'{tag}_layers.zarr' / '0' / '.zarray').exists():
        return read(rep)
    vc = cfg['vc_render']
    raw = out / f'{tag}_vcrender_raw.zarr'
    t = time.time()
    if not (raw / '0' / '.zarray').exists():
        part = out / f'{tag}_vcrender_raw.zarr.partial'
        if part.exists():
            shutil.rmtree(part)
        cmd = [str(vc_exe), '--volume', str(Path(box['raw']) / '0'), '--scale', '1', '--group-idx', '0',
               '--segmentation', str(out / f'{tag}_tifxyz'), '--num-slices', str(vc['num_slices']),
               '--slice-step', str(vc['slice_step']), *(['--flip-normals'] if vc['flip_normals'] else []),
               '--zarr-output', str(part), '--zarr-compressor', 'none', '--pyramid', '0',
               '--cache-gb', str(vc['cache_gb']), '--voxel-size', str(box['voxel_um']), '--voxel-unit', 'micrometer']
        with (out / 'vc_render_raw.log').open('w') as lf:
            lf.write(' '.join(cmd) + '\n')
            lf.flush()
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS=str(vc['threads']))).returncode
        if rc != 0 or not (part / '0' / '.zarray').exists():
            raise RuntimeError(f'uncompressed vc_render_tifxyz exit {rc}')
        part.replace(raw)
    stale = out / f'{tag}_layers.zarr.partial'
    if stale.exists():
        shutil.rmtree(stale)
    with (out / 'sheet_volume.log').open('w') as lf:
        rc = subprocess.run([str(exe), '--canvas-to-sheet-zarr', str(out / f'{tag}_tifxyz_ledger.json'),
                             str(raw / '0'), str(out), '--id', tag], stdout=lf, stderr=subprocess.STDOUT,
                            env=dict(os.environ, OMP_NUM_THREADS=str(cfg['render_threads']))).returncode
    if rc != 0 or not rep.exists():
        raise RuntimeError(f'canvas-to-sheet-zarr exit {rc} (see sheet_volume.log)')
    v = verify_sheet_volume(box, out)
    r = read(rep)
    r['verify_vs_render'] = v
    write(rep, r)
    if v['differing_px'] or v['nonzero_outside_mask_sampled']:
        raise RuntimeError(f'sheet volume does not match the render: {v}')
    shutil.rmtree(raw)
    log(f"{box['box']}: sheet-grid volume {r['depth']} x {r['grid']['shape_hw']} ({r['chunks_written']:,} chunks); "
        f"equal to the render on {v['checked_px']:,} sampled px ({time.time() - t:.0f}s)")
    return r


def ct_page(box, out, exe, vc_exe, strip_exe, cfg):
    """The CT sheet from the official renderer: vc_render_tifxyz's own composite (max over -4..+4 vox along the
    normal, as the review bake's normal-max), moved to the big sheet's grid with the review bake's contrast window
    (1-99% over the CT mask), then the strip page through the CT page's own plan (sheet_strip --texture)."""
    tag, name = box['box'].lower(), box['name']
    vc, ct = cfg['vc_render'], cfg['ct_page']
    sheet_ct = out / f'{tag}_vcrender_ct.tif'
    t = time.time()
    if not sheet_ct.exists():
        cdir = out / 'ct_canvas'
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir()
        cmd = [str(vc_exe), '--volume', str(Path(box['raw']) / '0'), '--scale', '1', '--group-idx', '0',
               '--segmentation', str(out / f'{tag}_tifxyz'), '--composite-collapse', '--accum-type', 'max',
               f"--composite-start={ct['composite'][0]}", f"--composite-end={ct['composite'][1]}",
               '--slice-step', str(vc['slice_step']), *(['--flip-normals'] if vc['flip_normals'] else []),
               '--tif-output', str(cdir), '--cache-gb', str(vc['cache_gb']), '--voxel-size', str(box['voxel_um']),
               '--voxel-unit', 'micrometer']
        with (out / 'vc_render_ct.log').open('w') as lf:
            lf.write(' '.join(cmd) + '\n')
            lf.flush()
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS=str(vc['threads']))).returncode
        tifs = sorted(cdir.glob('*.tif'))
        if rc != 0 or len(tifs) != 1:
            raise RuntimeError(f'vc_render_tifxyz composite exit {rc}, {len(tifs)} TIFs (see vc_render_ct.log)')
        part = out / f'{tag}_vcrender_ct.partial.tif'
        with (out / 'ct_to_sheet.log').open('w') as lf:
            rc = subprocess.run([str(exe), '--canvas-to-sheet', str(out / f'{tag}_tifxyz_ledger.json'), str(tifs[0]),
                                 str(part), '--stretch', str(ct['stretch_pct'][0]), str(ct['stretch_pct'][1])],
                                stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not part.exists():
            raise RuntimeError(f'CT canvas-to-sheet exit {rc}')
        part.replace(sheet_ct)
        shutil.rmtree(cdir)
    sd = out / 'ct_strip'
    sd.mkdir(exist_ok=True)
    stem = sd / f'{name}_vcrender_strip'
    if not Path(str(stem) + '.tif').exists():
        with (out / 'ct_strip.log').open('w') as lf:
            rc = subprocess.run([str(strip_exe), box['layout'], str(stem), '--texture', str(sheet_ct)], stdout=lf,
                                stderr=subprocess.STDOUT).returncode
        if rc != 0 or not Path(str(stem) + '.tif').exists():
            raise RuntimeError(f'sheet_strip --texture exit {rc} for the CT page')
    dst = ROOT / cfg['output_sheets_xyz']
    dst.mkdir(parents=True, exist_ok=True)
    files = dict(sheet=dst / f'{name}_vcrender_sheet.tif', strip=dst / f'{name}_vcrender_strip.tif',
                 strip_png=dst / f'{name}_vcrender_strip.png', strip_preview=dst / f'{name}_vcrender_strip_preview.png',
                 strip_ledger=dst / 'ledgers' / f'{name}_vcrender_strip.json',
                 tifxyz=dst / f'{name}_tifxyz', tifxyz_ledger=dst / 'ledgers' / f'{name}_tifxyz_ledger.json')
    (dst / 'ledgers').mkdir(exist_ok=True)
    bz.place(sheet_ct, files['sheet'])
    for k, suf in (('strip', '.tif'), ('strip_png', '.png'), ('strip_preview', '_preview.png')):
        src = Path(str(stem) + suf)
        if src.exists():
            bz.place(src, files[k])
    shutil.copy2(str(stem) + '.json', files['strip_ledger'])
    files['tifxyz'].mkdir(exist_ok=True)
    if (out / f'{tag}_tifxyz_ledger.json').exists():
        shutil.copy2(out / f'{tag}_tifxyz_ledger.json', files['tifxyz_ledger'])
        for f in (out / f'{tag}_tifxyz').iterdir():
            bz.place(f, files['tifxyz'] / f.name)
    elif box.get('blocks_from'):
        # a sheet too big to export whole (2026-10-06, scripts/ink/sheet_from_blocks.py): its tifxyz is the block
        # run's column-window exports, each a VC3D segment with its own ledger (sheet_grid origin = its first column)
        run = ROOT / box['blocks_from']
        n = 0
        for bd in sorted(run.glob('b[0-9][0-9]')):
            led = next((bd / 'export').glob('*_tifxyz_ledger.json'), None)
            seg = next((bd / 'export').glob('*_tifxyz'), None)
            if led is None or seg is None or not seg.is_dir():
                continue
            shutil.copy2(led, dst / 'ledgers' / f'{name}_{bd.name}_tifxyz_ledger.json')
            (files['tifxyz'] / bd.name).mkdir(exist_ok=True)
            for f in seg.iterdir():
                bz.place(f, files['tifxyz'] / bd.name / f.name)
            n += 1
        files['tifxyz_ledger'] = dst / 'ledgers' / f'{name}_b<k>_tifxyz_ledger.json ({n} blocks)'
    else:
        raise RuntimeError(f'no {tag}_tifxyz_ledger.json and no blocks_from run to publish the tifxyz from')
    ink_ct = ROOT / cfg['ink_outs'] / 'ct'            # the ink maps' own CT references: vc renders only
    ink_ct.mkdir(parents=True, exist_ok=True)
    put(sheet_ct, ink_ct / f'{name}_ct.tif')
    put(Path(str(stem) + '.tif'), ink_ct / f'{name}_ct_strip.tif')
    led = read(str(stem) + '.json')
    log(f"{box['box']}: CT from vc_render -> {files['strip'].name} ({led['page_w']:,} x {led['page_h']:,}; "
        f"{time.time() - t:.0f}s)")
    return {k: str(v) for k, v in files.items()}


def config_name(cfg):
    p = Path(cfg.get('_config_path', CONFIG))
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def kept_sheet_lines(readme_p, dst, mine):
    """The per-sheet lines ('<name>: ...') of an existing README for sheets of this folder that this config does not
    publish: several configs share output_sheets_xyz (2026-10-03: the dragon job's sheet beside the 09-29 set)."""
    if not readme_p.exists():
        return []
    out = []
    for ln in readme_p.read_text(encoding='utf-8').splitlines():
        n = ln.split(': ', 1)[0]
        if ': ' in ln and not ln.startswith(' ') and n not in mine and (dst / f'{n}_vcrender_sheet.tif').exists():
            out.append(ln)
    return out


def sheets_readme(cfg, recs):
    dst = ROOT / cfg['output_sheets_xyz']
    vc = cfg['vc_render']
    kept = kept_sheet_lines(dst / 'README.txt', dst, {r['box']['name'] for r in recs})
    lines = [
        'Our sheets rendered by villa\'s OFFICIAL renderer, vc_render_tifxyz',
        f'Generated {now()} by scripts/ink/readerv2_vcrender.py --stages ctpage (config {config_name(cfg)}; the '
        f'lines of sheets other configs published here are kept).',
        '',
        '<name>_tifxyz/                 the sheet itself as a VC3D tifxyz segment (x/y/z/mask.tif, meta.json; scale 1 =',
        '                               one node per voxel, on the corners of the big sheet\'s pixel grid; mirror-imaged',
        '                               pieces reflected to the team\'s reading handedness -- ledgers/<name>_tifxyz_ledger.json',
        '                               lists them). Load it in VC3D, or render it with vc_render_tifxyz --scale 1 --group-idx 0.',
        '<name>_vcrender_sheet.tif      the CT sheet on the big sheet\'s grid: vc_render_tifxyz\'s composite (max over',
        f"                               {cfg['ct_page']['composite'][0]}..+{cfg['ct_page']['composite'][1]} vox along the normal, like the review bake's normal-max), reflected pieces put",
        f"                               back, the review bake's contrast window ({cfg['ct_page']['stretch_pct'][0]}-{cfg['ct_page']['stretch_pct'][1]}% over the rendered pixels)",
        '<name>_vcrender_strip.tif/.png the same pixels as a strip page: exactly the layout of output_sheets/<name>_strip.tif',
        f"Renderer: {vc['repo']} @ {vc['commit'][:9]} (unmodified; frozen in {cfg['experiment']}/bin/vc_render).",
        'Ink maps from these renders: ink_sheets_xyz/ (reader-v2), unless a sheet\'s line names another folder.',
        '',
    ] + kept
    for r in recs:
        b = r['box']
        if r.get('ct_error'):
            lines.append(f"{b['name']}: NOT PRODUCED ({r['ct_error']})")
            continue
        led = r.get('export') or {}
        hd = led.get('handedness', {})
        ink = '' if cfg['ink_outs'] == 'ink_sheets_xyz' else f"; ink maps {cfg['ink_outs']}/ ({model_label(cfg)})"
        lines.append(f"{b['name']}: {hd.get('pieces', '?')} pieces, {hd.get('reflected', '?')} reflected in the tifxyz; "
                     f"CT mask {led.get('ct_mask_px', 0):,} px; layout {b['layout']}{ink}")
    (dst / 'README.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def readme(cfg, results):
    if cfg['inference'].get('reader') == 'main_p30m':
        return bz.production_readme(cfg, results)
    outs = ROOT / cfg['ink_outs']
    m, vc = cfg['model'], cfg['vc_render']
    lab = cfg['publish_label']
    lines = [
        f'{model_label(cfg)} ink maps on sheets rendered with villa\'s OFFICIAL surface-volume renderer, vc_render_tifxyz',
        f'Generated {now()} by scripts/ink/readerv2_vcrender.py (config {config_name(cfg)}).',
        '',
        'SCREENING ONLY. Nothing here is a verified letter.',
        '',
        'How each map was made:',
        '  1. sheet_layers.exe --tifxyz exports the sheet itself (its mesh, as flattened on the big sheet) as a VC3D',
        '     tifxyz segment: one node per voxel on the corners of the big sheet\'s pixel grid, so the renderer\'s',
        '     canvas pixel (r, c) is big-sheet pixel (r, c). Mirror-imaged pieces are REFLECTED so that every piece has',
        '     the team\'s reading handedness (text reads the right way round, the layers go inward under',
        '     --flip-normals, as for the team\'s own segments).',
        f"  2. vc_render_tifxyz ({vc['repo']} @ {vc['commit'][:9]}, built unmodified) renders it:",
        f"     --scale 1 --group-idx 0 --num-slices {vc['num_slices']} --slice-step {vc['slice_step']} --flip-normals",
        f"  3. {model_label(cfg)} ({Path(m['checkpoint']).name}, sha256 {m['sha256'][:12]}...) runs reader-v2's "
        "author's command",
        '     (--overlap 0.5 --blend-mode hann --direction forward) on the three 17-layer windows [0,17) [2,19) [4,21);',
        '     plain = [2,19), best quality = their mean.',
        '  4. sheet_layers --canvas-to-sheet puts every map back on the big sheet\'s grid (reflected pieces',
        '     un-reflected), so each TIF overlays ct/<name>_ct.tif and the strip pages exactly as the earlier sets do.',
        'Pixels outside masks/<name>_' + lab + '_mask.tif are 0: the renderer did not render them cleanly (piece',
        'borders), their layers would run outward (a piece region whose handedness disagrees with its piece), or a',
        'layer reaches missing CT.',
        '',
        f'Files: <name>_{lab}_ink.tif (plain), <name>_{lab}_bestquality_ink.tif, *_strip.tif (strip pages),',
        '       png/ previews (probability 0.25..0.75 stretched), masks/ (inferred pixels + the tifxyz ledger).',
        'ct/ = the CT these maps overlay: vc_render_tifxyz\'s composite (max -4..+4 vox) with the review',
        'bake\'s 1-99% display window (the renderer writes raw intensities; the window is the bake\'s rule).',
    ]
    if cfg.get('compare', {}).get('maps'):
        lines += ['Compare with ink_outs/<name>_readerv2_ink.tif (our own renderer, first set) and ink_outs/apron/ (our',
                  'renderer + apron).']
    if (outs / 'roi').is_dir():
        lines += ['roi/<region>/ = the regions of interest cropped from the strip pages (CT + every model on the vc renders,',
                  '  numbered TIF + PNG, panels.png, stats.json; scripts/ink/vcrender_all_models.py): pherc0211_squares,',
                  '  pherc0343c_dragon, and pherc0139_letters (reader-v2 on the three renders only).']
    if (outs / 'models').is_dir():
        lines += ['models/ = the same model maps on the big sheet grids (0 outside the region) + overlays.json, for the '
                  'annotator.']
    if cfg.get('_readme_note'):
        lines += [''] + list(cfg['_readme_note'])
    lines.append('')
    for r in results:
        b = r['box']
        lines.append(f"== {b['name']}  ({b['box']}; {b['role']}) ==")
        if r.get('error'):
            lines += [f"    NOT PRODUCED: {r['error']}", '']
            continue
        if 'export' not in r or 'stats' not in r:
            # a sheet inked block by block by region_ink_all (2026-10-06, the PHerc0211 21^3 squares): this driver ran
            # only its ctpage / sheetvol stages, so there are no maps of its own to describe
            sv = r.get('sheet_volume') or {}
            lines += [f"    maps from the job's block inkall ({b.get('blocks_from', '?')}); this driver made the CT page and "
                      f"the annotator's sheet volume only (verified: {(sv.get('verify_vs_render') or {}).get('against', '-')})",
                      '']
            continue
        L, st = r['export'], r['stats']
        ms, hd = L['mask_stats'], L['handedness']
        lines.append(f"    sheet {L['sheet_grid']['shape_hw'][1]:,} x {L['sheet_grid']['shape_hw'][0]:,} px; "
                     f"{ms['mask_px']:,} px inferred; {hd['reflected']} of {hd['pieces']} pieces reflected; "
                     f"{ms['reversed_px']:,} px left out as reversed")
        rc = r.get('render_compare') or {}
        if 'mean_r' in rc:
            lines.append(f"    render vs our sheet_layers volume: mean r {rc['mean_r']:.4f} over 21 layers, "
                         f"mean |diff| {rc['mean_mad']:.2f} grey (reversed order r {rc['mean_r_reversed']:.3f})")
        for k in ('plain', 'bestquality'):
            s = st[k]
            tw = s['top_windows_yx_512'][:3]
            lines.append(f"    {k:11s}: p50 {s['p50']:.3f}  p90 {s['p90']:.3f}  p99 {s['p99']:.3f}  "
                         f"share >= 0.5: {100 * s['frac_ge_05']:.2f}%;  densest 512 px windows (y,x): "
                         + ', '.join(f"({w['y']},{w['x']})" for w in tw))
        for k, v in (r.get('map_compare') or {}).get('sets', {}).items():
            if 'all' in v and 'r' in v['all']:
                lines.append(f"    vs {k}: r {v['all']['r']:.3f} (reflected pieces {v['reflected'].get('r', float('nan')):.3f}, "
                             f"team-handed {v['team'].get('r', float('nan')):.3f})")
        lines.append(f"    layout: {b['layout']}")
        lines.append('')
    (outs / 'README.txt').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='print the boxes and exit')
    ap.add_argument('--only', nargs='+', help='box names to process (default: the config\'s boxes)')
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--stop-after', choices=['export', 'render', 'infer'], help='stop each box after this stage')
    ap.add_argument('--stages', default='main',
                    help='comma list: main (export .. publish), reexport (adds the CT mask, byte-identical), sheetvol '
                         '(the sheet-grid volume the annotator reads), ctpage (CT sheet + strip page -> '
                         'output_sheets_xyz)')
    a = ap.parse_args()
    stages = [s.strip() for s in a.stages.split(',') if s.strip()]
    bad_st = [s for s in stages if s not in ('main', 'reexport', 'sheetvol', 'ctpage')]
    if bad_st:
        raise SystemExit(f'unknown stages {bad_st}')
    cfg = read(a.config)
    cfg['_config_path'] = str(Path(a.config).resolve())
    if 'main' in stages and not a.list and sha(ROOT / cfg['model']['checkpoint']) != cfg['model']['sha256']:
        raise SystemExit(f"{model_label(cfg)} checkpoint identity changed: {cfg['model']['checkpoint']}")
    exp = ROOT / cfg['experiment']
    fl = cfg.get('first_letters')            # the campaign's run dirs were deleted 2026-09-30: controls only then
    have_fl = bool(fl) and (ROOT / fl['experiment'] / 'runs').is_dir()
    known = {b['box']: b for b in bz.controls(cfg) + (bz.first_letters_boxes(cfg) if have_fl else [])}
    want = a.only or cfg['boxes']
    missing = [w for w in want if w not in known]
    if missing:
        raise SystemExit(f'unknown boxes {missing}; known: {sorted(known)}')
    boxes = [known[w] for w in want]
    if a.list:
        for b in boxes:
            print(f"{b['box']:20s} {b['name']}  layout={b['layout']}  raw={b['raw']}")
        return 0
    exe, strip_exe, vc_exe = frozen_bins(exp, cfg)
    index = ROOT / cfg['ink_outs'] / 'index.json'
    prior = {r['box']['box']: r for r in read(index)['results']} if index.exists() else {}
    for box in boxes:
        out = exp / 'boxes' / box['box']
        out.mkdir(parents=True, exist_ok=True)
        receipt = out / tagged('receipt.json', cfg)
        if 'main' in stages or not receipt.exists():
            rec = dict(box=box, started_utc=now(), exe=str(exe), exe_sha256=sha(exe), vc_render=str(vc_exe),
                       vc_render_sha256=sha(vc_exe), strip_exe_sha256=sha(strip_exe),
                       checkpoint=cfg['model']['checkpoint'], checkpoint_sha256=cfg['model']['sha256'],
                       model_label=model_label(cfg), model_tag=model_tag(cfg), config=config_name(cfg))
        else:
            rec = read(receipt)                           # the extra stages add to the box's record
        ct_done = False

        def make_ct_page():
            try:
                rec['ct_page'] = ct_page(box, out, exe, vc_exe, strip_exe, cfg)
                rec.pop('ct_error', None)
            except Exception as e:
                rec['ct_error'] = f'{type(e).__name__}: {e}'
                raise
        try:
            t0 = time.time()
            if 'main' in stages:
                rec['export'] = export(box, out, exe, cfg)
                if a.stop_after == 'export':
                    continue
                if 'ctpage' in stages:            # first: publish then places the renderer's CT, never the bake
                    make_ct_page()
                    ct_done = True
                rec['render'] = render(box, out, vc_exe, cfg)
                rec['render_compare'] = compare_render(box, out, cfg)
                if a.stop_after == 'render':
                    continue
                canvas = infer_all(box, out, cfg)
                if a.stop_after == 'infer':
                    continue
                sheets = to_sheet(box, out, exe, canvas, model_tag(cfg))
                plain = sheets[cfg['inference']['plain']]
                bq = bz.combine(box, out, [sheets[w] for w in cfg['inference']['windows']], model_tag(cfg))
                rec['stats'] = stats(box, out, plain, bq, cfg)
                rec['files'] = publish(box, out, plain, bq, cfg)
                rec['strips'] = bz.strips(box, rec['files'], strip_exe, cfg)
                vstrip = out / 'ct_strip' / f"{box['name']}_vcrender_strip.tif"
                if vstrip.exists():                          # vc-only folder: the renderer's CT strip page
                    put(vstrip, ROOT / cfg['ink_outs'] / 'ct' / f"{box['name']}_ct_strip.tif")
                rec['map_compare'] = compare_maps(box, out, plain, bq, cfg)
                rec['seconds'] = round(time.time() - t0, 1)
                log(f"{box['box']}: published ({rec['seconds']:.0f}s); plain share >= 0.5 "
                    f"{100 * rec['stats']['plain']['frac_ge_05']:.2f}%")
            if 'reexport' in stages:
                rec['export'] = reexport(box, out, exe, cfg)
                rec['export_exe_sha256'] = sha(exe)
            if 'sheetvol' in stages:
                rec['sheet_volume'] = sheet_volume(box, out, exe, vc_exe, cfg)
            if 'ctpage' in stages and not ct_done:
                make_ct_page()
        except Exception as e:                                   # one box never stops the others
            rec['error'] = f'{type(e).__name__}: {e}'
            log(f"{box['box']}: FAILED {rec['error']}")
        rec['finished_utc'] = now()
        write(receipt, rec)
        if a.stop_after:
            continue
        prior[box['box']] = rec
        (ROOT / cfg['ink_outs']).mkdir(parents=True, exist_ok=True)
        write(index, dict(updated_utc=now(), config=cfg['_config_path'], results=list(prior.values())))
        readme(cfg, list(prior.values()))
        if 'ctpage' in stages:
            sheets_readme(cfg, [r for r in prior.values() if 'ct_page' in r or r.get('ct_error')])
    bad = [r for r in prior.values() if r.get('error')]
    log(f'done: {len(prior) - len(bad)} boxes published, {len(bad)} failed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
