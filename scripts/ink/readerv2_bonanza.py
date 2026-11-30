"""Reader-v2 ink maps for every partially unrolled First Letters box, plus the PHerc0139 / PHerc1447 controls.

Per box (config: configs/ink/readerv2_bonanza.json):
  1. render  -- sheet_layers.exe (native; frozen copy in <experiment>/bin) writes the 21-layer surface volume
                of the box's review layout on the review bake's own pixel grid, layer index inward.
  2. infer   -- the vendored villa runtime (koine_machines, merge-ink-pipelines) runs the reader-v2
                checkpoint with the author's command (--overlap 0.5 --blend-mode hann --direction forward
                --no-compile) on the three 17-layer windows of the author's best-quality script; the centred
                window IS the plain command (its default layer selection on a 21-layer volume).
  3. combine -- best quality = the author's rounded mean of the three windows (scripts/infer_best_quality.py).
  4. publish -- ink_outs/<sheet name>_readerv2_ink.tif (plain) and _readerv2_bestquality_ink.tif, both uint8
                probability x 255 on the big sheet's grid; the CT sheet hard-linked as <sheet name>_ct.tif;
                stretched PNG previews and a CT-over-ink overview; README.txt + index.json.
Every stage resumes from its outputs.  Screening only: no letters are claimed.
A config may add sheet_layers flags ("render_flags", e.g. ["--apron"]) and a published-name label
("publish_label", default "readerv2": <sheet name>_<label>_ink.tif ...).

    python/.venv/Scripts/python.exe scripts/ink/readerv2_bonanza.py [--config CFG] [--list] [--only BOX ...]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import engine_audit
import toolchain_env as TE
CONFIG = TE.config_file('configs/ink/readerv2_vcrender.json')
PY = TE.venv_python()
sys.path.insert(0, str(ROOT / 'scripts/first_letters'))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, obj):
    tmp = Path(str(p) + '.partial')
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')
    tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def log(msg):
    print(f'[{datetime.datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


# ---------------------------------------------------------------- boxes
def first_letters_boxes(cfg):
    """Every campaign box with a completed review: the shipped minimum-piece layout when it exists."""
    import fl10_publish_sheets as pub
    fl = cfg.get('first_letters')
    if not fl or not (ROOT / fl['experiment'] / 'runs').is_dir():
        return []
    exp = ROOT / fl['experiment']
    boxes = []
    for run in sorted((exp / 'runs').iterdir()):
        if not (run / 'stages').is_dir():
            continue
        cur = [e for e in pub.entries(run.name) if e['current']]
        if not cur:
            continue
        e = [x for x in cur if x.get('minimum')] or cur          # min_review first (the shipped sheet)
        e = e[0]
        layout = Path(e['review']['layout'])
        region = read(run / 'region.json')
        boxes.append(dict(box=run.name, name=f'{run.name}_10x10x10', sheet_name=e['name'][:-len('_big_sheet')],
                          role='First Letters eligible',
                          layout=str(layout), raw=str(Path(fl['raw_root']) / run.name.split('_')[0] / 'raw.zarr'),
                          axis=str(run / 'axis.csv'), voxel_um=float(region['voxel_um']),
                          sheet_tif=str(e['tif']), minimum_piece=e.get('minimum')))
    return boxes


def controls(cfg):
    out = []
    for c in cfg['controls']:
        c = dict(c)
        for k in ('layout', 'raw', 'axis'):
            c[k] = str(ROOT / c[k])
        c['sheet_tif'] = str(Path(c['layout']) / 'bake' / 'sheet_rawtex.tif')
        out.append(c)
    return out


# ---------------------------------------------------------------- stages
def recorded_binaries(exp, roles):
    """Resolve checksum-verified binaries and retain the identities used for a run."""
    records = [engine_audit.resolve(role) for role in roles]
    bindir = exp / 'bin'
    bindir.mkdir(parents=True, exist_ok=True)
    (bindir / 'SHA256SUMS.txt').write_text(''.join(f'{r["sha256"]}  {r["path"]}\n' for r in records))
    return tuple(Path(r['path']) for r in records)


def frozen_exe(exp, cfg):
    return recorded_binaries(exp, ('sheet_layers', 'sheet_strip_texture'))


def render(box, out, exe, cfg):
    tag = box['box'].lower()
    rep = out / f'{tag}_layers_report.json'
    if rep.exists():
        return read(rep)
    partial = out / f'{tag}_layers.zarr.partial'
    if partial.exists():
        shutil.rmtree(partial)                       # a killed render; the tool refuses stale partials
    env = dict(os.environ, OMP_NUM_THREADS=str(cfg['render_threads']))
    t = time.time()
    with (out / 'sheet_layers.log').open('w') as lf:
        rc = subprocess.run([str(exe), str(Path(box['layout']) / 'stage6_repaired.vmesh'), box['raw'], box['axis'],
                             str(out), '--id', tag, *cfg.get('render_flags', [])], stdout=lf,
                            stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0 or not rep.exists():
        why = [l.strip() for l in (out / 'sheet_layers.log').read_text(errors='replace').splitlines()
               if l.startswith('ERROR')]
        raise RuntimeError(f"sheet_layers exit {rc}: {why[0] if why else 'see ' + str(out / 'sheet_layers.log')}")
    r = read(rep)
    log(f"{box['box']}: rendered {r['grid']['shape_hw']} painted {r['painted_px']:,} + seam {r['seam_filled_px']:,}, "
        f"complete {r['complete_px']:,}; flipped {r['orientation']['flipped']}/{r['orientation']['components']} "
        f"charts, agree {r['orientation']['agree_area']:.4f} ({time.time() - t:.0f}s)")
    return r


def grid_check(box, rep):
    """The volume must sit on the big sheet's grid (same shape and origin as the review bake)."""
    g = Path(box['layout']) / 'bake' / 'sheet_rawtex_grid.json'
    if not g.exists():
        return dict(checked=False, why='no sheet_rawtex_grid.json')
    b = read(g)
    ok = (list(b['shape_hw']) == list(rep['grid']['shape_hw']) and
          all(abs(float(x) - float(y)) < 1e-6 for x, y in zip(b['origin_uv'], rep['grid']['origin_uv'])) and
          list(b['step_uv']) == [1, 1])
    return dict(checked=True, ok=ok, bake=b, layers=rep['grid'])


def production_map(cfg, volume, mask_file, output):
    """Score a rendered sheet with the released model's tiling, turn mask and depth windows."""
    if not output.is_file():
        import tifffile
        import readerv2_annotate as reader
        from inkcx_infer import open_layers
        layers = open_layers(volume)
        mask = tifffile.imread(mask_file) > 0
        if layers.shape != (21, *mask.shape) or layers.dtype != np.uint8:
            raise ValueError(f'Expected a uint8, 21-layer surface render aligned to {mask_file}')
        device = reader.gpu()
        net, _, _ = reader.F.load_model(ROOT / cfg['model']['checkpoint'], device)
        net.eval()
        h, w = mask.shape
        prob = reader.predict_blocked(net, layers, 0, h, 0, w, device)
        prob[~mask] = 0
        partial = output.with_suffix('.partial.tif')
        tifffile.imwrite(partial, np.rint(prob * 255).clip(0, 255).astype(np.uint8),
                         tile=(128, 128), compression='zlib', bigtiff=True)
        partial.replace(output)
    return {'bq': output}


def infer_all(box, out, cfg):
    """The best-quality windows as concurrent processes (the loader and blend, not the GPU, bound one run)."""
    tag = box['box'].lower()
    inf = cfg['inference']
    if inf.get('reader') == 'main_p30m':
        return production_map(cfg, out / f'{tag}_layers.zarr', out / f'{tag}_layers_mask.tif',
                              out / f'{tag}_main_p30m_bq.tif')
    tmp = ROOT / cfg['experiment'] / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ, PYTHONPATH=str(ROOT / 'python/src'), TEMP=str(tmp), TMP=str(tmp), OMP_NUM_THREADS='4',
                    **cfg['gpu_env'])
    code = ('import sys; from scrollunwrap.ink9um import run_vendored_inference; '
            'sys.exit(run_vendored_inference(sys.argv[1:]))')
    tifs, running = {}, []
    t = time.time()
    for window, (lo, hi) in inf['windows'].items():
        tif = out / f'{tag}_readerv2_{window}.tif'
        tifs[window] = tif
        if tif.exists():
            continue
        part = out / f'{tag}_readerv2_{window}.partial.tif'
        args = [str(out / f'{tag}_layers.zarr' / '0'), str(ROOT / cfg['model']['checkpoint']), str(part),
                '--mask-path', str(out / f'{tag}_layers_mask.tif'), '--overlap', str(inf['overlap']),
                '--blend-mode', inf['blend_mode'], '--direction', inf['direction'], '--no-compile', '--gpus', '0',
                '--batch-size', str(inf['batch_size']), '--num-workers', str(inf['num_workers']),
                '--layer-start', str(lo), '--layer-end', str(hi)]
        env = dict(base_env)
        if window in cfg.get('gpu_by_window', {}):          # PCI index (CUDA_DEVICE_ORDER=PCI_BUS_ID)
            env['CUDA_VISIBLE_DEVICES'] = str(cfg['gpu_by_window'][window])
        lf = (out / f'infer_{window}.log').open('w')
        proc = subprocess.Popen([str(PY), '-c', code, *args], stdout=lf, stderr=subprocess.STDOUT, env=env,
                                cwd=str(ROOT))
        running.append((window, lo, hi, proc, lf, part, tif))
    errors = []
    for window, lo, hi, proc, lf, part, tif in running:
        rc = proc.wait()
        lf.close()
        if rc != 0 or not part.exists():
            errors.append(f"window {window} exit {rc} (see {out / f'infer_{window}.log'})")
            continue
        part.replace(tif)
        log(f"{box['box']}: reader-v2 window {window} [{lo},{hi}) done ({time.time() - t:.0f}s)")
    if errors:
        raise RuntimeError('inference ' + '; '.join(errors))
    return tifs


def combine(box, out, tifs, mtag='readerv2'):
    import tifffile
    tag = box['box'].lower()
    bq = out / f'{tag}_{mtag}_bestquality.tif'
    if bq.exists():
        return bq
    acc = None
    for t in tifs:
        a = tifffile.imread(t).astype(np.float32)
        acc = a if acc is None else acc + a
    mean = np.round(acc / len(tifs)).clip(0, 255).astype(np.uint8)
    part = out / f'{tag}_{mtag}_bestquality.partial.tif'
    tifffile.imwrite(part, mean, tile=(128, 128), compression='zlib', bigtiff=True)
    part.replace(bq)
    return bq


def stats(box, out, plain, bq):
    import tifffile
    tag = box['box'].lower()
    sj = out / f'{tag}_ink_stats.json'
    if sj.exists():
        return read(sj)
    mask = tifffile.imread(out / f'{tag}_layers_mask.tif') > 0
    res = dict(mask_px=int(mask.sum()))
    for key, path in (('plain', plain), ('bestquality', bq)):
        ink = tifffile.imread(path)
        v = ink[mask].astype(np.float32) / 255.0
        q = np.percentile(v, [50, 90, 99, 99.9]) if v.size else [0, 0, 0, 0]
        res[key] = dict(p50=float(q[0]), p90=float(q[1]), p99=float(q[2]), p999=float(q[3]),
                        frac_ge_05=float(np.mean(v >= .5)) if v.size else 0.0)
        # 512 px windows (>= 60% surface) ranked by their share of p >= 0.5: where to look first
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


def preview(ink_tif, png, mask, lo, hi):
    import tifffile
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    ink = tifffile.imread(ink_tif).astype(np.float32)
    img = np.clip((ink - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    img[~mask] = 0
    tmp = png.with_suffix('.partial.png')
    Image.fromarray(img).save(tmp, compress_level=1)
    tmp.replace(png)


def overview(ct_tif, ink_tif, mask, png, lo, hi, factor=4, seg_w=6000):
    """CT (top) over ink (bottom), downsampled `factor`x, the long strip cut into segments stacked vertically."""
    import tifffile
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    ct = tifffile.imread(ct_tif)
    ink = tifffile.imread(ink_tif).astype(np.float32)
    H, W = ink.shape
    m = mask
    sel = ct[m]
    clo, chi = (np.percentile(sel, [1, 99]) if sel.size else (0, 255))
    ctn = np.clip((ct.astype(np.float32) - clo) * (255.0 / max(1.0, chi - clo)), 0, 255).astype(np.uint8)
    ctn[~m] = 0
    ikn = np.clip((ink - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    ikn[~m] = 0
    w, h = max(1, W // factor), max(1, H // factor)
    ctd = np.asarray(Image.fromarray(ctn).resize((w, h), Image.BOX))
    ikd = np.asarray(Image.fromarray(ikn).resize((w, h), Image.BOX))
    segs = []
    for x0 in range(0, w, seg_w):
        a, b = ctd[:, x0:x0 + seg_w], ikd[:, x0:x0 + seg_w]
        pad = seg_w - a.shape[1]
        if pad:
            a = np.pad(a, ((0, 0), (0, pad))); b = np.pad(b, ((0, 0), (0, pad)))
        segs.append(np.concatenate([a, np.full((4, seg_w), 96, np.uint8), b, np.full((24, seg_w), 255, np.uint8)]))
    img = np.concatenate(segs)
    tmp = png.with_suffix('.partial.png')
    Image.fromarray(img).save(tmp, compress_level=6)
    tmp.replace(png)


def place(src, dst):
    if dst.exists():
        if dst.stat().st_size == Path(src).stat().st_size:
            return 'kept'
        dst.unlink()
    try:
        os.link(src, dst)
        return 'linked'
    except OSError:
        shutil.copy2(src, dst)
        return 'copied'


def publish(box, out, plain, bq, cfg):
    """ink_outs/<name>_readerv2[_bestquality]_ink.tif on the full ribbon grid; png/ previews; ct/ the CT sheet."""
    import tifffile
    outs = ROOT / cfg['ink_outs']
    for sub in ('png', 'ct'):
        (outs / sub).mkdir(parents=True, exist_ok=True)
    tag = box['box'].lower()
    name = box['name']
    lo, hi = cfg['preview']['lo'], cfg['preview']['hi']
    lab = cfg.get('publish_label', 'readerv2')
    files = dict(ink=outs / f'{name}_{lab}_ink.tif', ink_bestquality=outs / f'{name}_{lab}_bestquality_ink.tif',
                 ct=outs / 'ct' / f'{name}_ct.tif')
    place(plain, files['ink'])
    place(bq, files['ink_bestquality'])
    if Path(box['sheet_tif']).exists():
        place(box['sheet_tif'], files['ct'])
    mask = None
    for key in ('ink', 'ink_bestquality'):
        png = outs / 'png' / files[key].with_suffix('.png').name
        if not png.exists():
            if mask is None:
                mask = tifffile.imread(out / f'{tag}_layers_mask.tif') > 0
            preview(files[key], png, mask, lo, hi)
        files[key + '_png'] = png
    ov = outs / 'png' / f'{name}_{lab}_overview.png'
    if not ov.exists() and files['ct'].exists():
        if mask is None:
            mask = tifffile.imread(out / f'{tag}_layers_mask.tif') > 0
        overview(files['ct'], files['ink'], mask, ov, lo, hi)
    files['overview_png'] = ov
    return {k: str(v) for k, v in files.items()}


def strips(box, files, strip_exe, cfg):
    """Ink strip pages through the CT strip page's own plan; the ledgers must agree with output_sheets'."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    outs = ROOT / cfg['ink_outs']
    (outs / 'strips').mkdir(parents=True, exist_ok=True)
    name = box['name']
    lo, hi = cfg['preview']['lo'], cfg['preview']['hi']
    keys = ['page_w', 'page_h', 'piece_list', 'line_list', 'fragment_list']
    ct_json = ROOT / cfg['strips']['ct_ledgers'] / name / f'{name}_strip.json'
    if name in cfg['strips'].get('ct_ledger_files', {}):          # a job's own strip page (not in ct_ledgers)
        ct_json = ROOT / cfg['strips']['ct_ledger_files'][name]
    ct_page = ROOT / cfg['strips']['ct_pages'] / f'{name}_strip.tif'
    own_ct = False
    if not ct_json.exists():
        # no published CT strip page for this sheet: render one with the default (unchanged) mode
        stem = outs / 'strips' / f'{name}_ct_strip'
        ct_json, ct_page, own_ct = Path(str(stem) + '.json'), Path(str(stem) + '.tif'), True
        if not ct_json.exists():
            with (ROOT / cfg['experiment'] / 'boxes' / box['box'] / 'strip_ct.log').open('w') as lf:
                rc = subprocess.run([str(strip_exe), box['layout'], str(stem)], stdout=lf,
                                    stderr=subprocess.STDOUT).returncode
            if rc != 0 or not ct_json.exists():
                raise RuntimeError(f'sheet_strip (CT page) exit {rc}')
    ct_ledger = read(ct_json)
    res = dict(ct_ledger=str(ct_json), ct_page_rendered_here=own_ct)
    if ct_ledger and Path(ct_ledger['layout'].replace('/', os.sep)) != Path(box['layout']):
        res['ct_layout_differs'] = ct_ledger['layout']
    lab = cfg.get('publish_label', 'readerv2')
    for key, label in (('ink', f'{lab}_ink'), ('ink_bestquality', f'{lab}_bestquality_ink')):
        stem = outs / 'strips' / f'{name}_{label}_strip'
        tif = outs / f'{name}_{label}_strip.tif'
        if not tif.exists():
            with (ROOT / cfg['experiment'] / 'boxes' / box['box'] / f'strip_{key}.log').open('w') as lf:
                rc = subprocess.run([str(strip_exe), box['layout'], str(stem), '--texture', files[key]],
                                    stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0 or not Path(str(stem) + '.tif').exists():
                raise RuntimeError(f'sheet_strip --texture exit {rc} for {key}')
            Path(str(stem) + '.tif').replace(tif)
        led = read(str(stem) + '.json')
        res[key] = dict(tif=str(tif), ledger=str(stem) + '.json', page_hw=[led['page_h'], led['page_w']],
                        pixels_conserved=led['pixels_conserved'],
                        same_layout_as_ct_page=(all(led[k] == ct_ledger[k] for k in keys) if ct_ledger else None))
        view = outs / 'png' / f'{name}_{label}_strip.png'
        if not view.exists():
            import tifffile
            page = tifffile.imread(tif).astype(np.float32)
            img = np.clip((page - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
            tmp = view.with_suffix('.partial.png')
            Image.fromarray(img).save(tmp, compress_level=6)
            tmp.replace(view)
        res[key]['view_png'] = str(view)
    if ct_ledger and ct_page.exists() and res['ink']['same_layout_as_ct_page']:
        place(ct_page, outs / 'ct' / f'{name}_ct_strip.tif')
        res['ct_strip'] = str(outs / 'ct' / f'{name}_ct_strip.tif')
    return res


def production_readme(cfg, results):
    model = cfg['model']
    lines = [f"{model['label']} sheet ink maps", '',
             f"Checkpoint SHA-256 {model['sha256']}",
             'Each unsigned 8-bit map stores 255 times the predicted probability of ink.',
             'The reader applies its turn mask and averages three 17-layer depth windows.',
             'Pixels outside the surface mask have value zero.',
             'index.json records the inputs, geometry, output paths and status for each sheet.', '']
    for record in results:
        lines.append(f"{record['box']['box']}  {record.get('error') or 'complete'}")
    (ROOT / cfg['ink_outs'] / 'README.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def readme(cfg, results):
    if cfg['inference'].get('reader') == 'main_p30m':
        return production_readme(cfg, results)
    outs = ROOT / cfg['ink_outs']
    m = cfg['model']
    lab = cfg.get('publish_label', 'readerv2')
    cfg_rel = Path(cfg.get('_config_path', CONFIG))
    cfg_rel = cfg_rel.relative_to(ROOT).as_posix() if cfg_rel.is_relative_to(ROOT) else str(cfg_rel)
    lines = [
        'Reader-v2 ink maps on partially unrolled First Letters sheets (+ PHerc0139 / PHerc1447 controls)',
        f'Generated {now()} by scripts/ink/readerv2_bonanza.py (config {cfg_rel}).',
        '',
        *cfg.get('readme_note', []),
        'SCREENING ONLY. Nothing here is a verified letter. Reader-v2 was trained on other PHerc0139 segments,',
        'so PHerc0139 is a positive control only in the sense that ink is expected in that scroll.',
        '',
        f"Model: {m['checkpoint']}, sha256 {m['sha256']}",
        'Input: a 21-layer surface volume rendered natively (sheet_layers.exe) from each box\'s review layout on',
        '       the big sheet\'s own pixel grid (1 px = 1 voxel), layers 1 voxel apart along the surface normal,',
        '       layer index increasing INWARD (toward the scroll axis, the recto side), depth 0 = the mesh.',
        '       Each chart\'s normals are oriented inward by an area-weighted vote against the box\'s axis table.',
        '       Seams narrower than 2 px between charts are filled (vmesh_tifxyz v2 rule) so the model sees',
        '       continuous papyrus; pixels without full CT support are masked out.',
        'Files (<name> = the sheet name used in output_sheets, e.g. PHerc0211_10x10x10):',
        f"  <name>_{lab}_ink.tif".ljust(45) + "the author's command (--overlap 0.5 --blend-mode hann",
        '                                             --direction forward): uint8 = ink probability x 255, on the',
        "                                             full winding-ribbon grid of the box's CT bake (ct/<name>_ct.tif)",
        f"  <name>_{lab}_bestquality_ink.tif".ljust(45) + "the author's best-quality mode: mean of the 17-layer windows",
        '                                             centred at depth 0 and +-2 layers',
        f'  <name>_{lab}[_bestquality]_ink_strip.tif  ' + 'the same pixels as a strip page: exactly the layout of',
        '                                             output_sheets/<name>_strip.tif (ct/<name>_ct_strip.tif)',
        '  ct/                                        the CT sheet and CT strip page each ink map is aligned with',
        '  png/                                       views: probability 0.25..0.75 stretched to black..white;',
        '                                             *_overview.png = CT (upper) over ink (lower), 4x down',
        '  strips/                                    strip-page ledgers (pieces, lines, fragments) and raw PNGs',
        '  candidates/                                where the model responds most: CT | ink | best quality crops',
        'Probabilities are not calibrated (the model trains with BCE label smoothing 0.5): compare maps by eye.',
        '',
    ]
    for r in results:
        b = r['box']
        lines.append(f"== {b['name']}  ({b['box']}; {b['role']}) ==")
        if r.get('error'):
            lines += [f"    NOT PRODUCED: {r['error']}", '']
            continue
        rep, st = r['render'], r['stats']
        lines.append(f"    sheet {rep['grid']['shape_hw'][1]:,} x {rep['grid']['shape_hw'][0]:,} px at {b['voxel_um']} um/px; "
                     f"{rep['complete_px']:,} px inferred ({rep['seam_filled_px']:,} seam-filled); grid identical to "
                     f"the CT sheet: {r['grid'].get('ok')}")
        lines.append(f"    orientation: {rep['orientation']['flipped']:,} of {rep['orientation']['components']:,} charts flipped "
                     f"inward, {100 * rep['orientation']['agree_area']:.2f}% of face votes agree with their chart")
        for k in ('plain', 'bestquality'):
            s = st[k]
            tw = s['top_windows_yx_512'][:3]
            lines.append(f"    {k:11s}: p50 {s['p50']:.3f}  p90 {s['p90']:.3f}  p99 {s['p99']:.3f}  "
                         f"share >= 0.5: {100 * s['frac_ge_05']:.2f}%;  densest 512 px windows (y,x): "
                         + ', '.join(f"({w['y']},{w['x']})" for w in tw))
        sp = r.get('strips') or {}
        if sp.get('ink'):
            where = ('ct/' + b['name'] + '_ct_strip.tif (rendered here: output_sheets has no strip page for it)'
                     if sp.get('ct_page_rendered_here') else f"output_sheets/{b['name']}_strip.tif")
            lines.append(f"    strip page {sp['ink']['page_hw'][1]:,} x {sp['ink']['page_hw'][0]:,} px; same layout as "
                         f"{where}: {sp['ink']['same_layout_as_ct_page']}")
        lines.append(f"    layout: {b['layout']}")
        lines.append('')
    (outs / 'README.txt').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='print the boxes and exit')
    ap.add_argument('--only', nargs='+', help='box names to process (default: all)')
    ap.add_argument('--config', type=Path, default=CONFIG, help='run configuration (default: %(default)s)')
    a = ap.parse_args()
    cfg = read(a.config)
    cfg['_config_path'] = str(Path(a.config).resolve())
    if not a.list and sha(ROOT / cfg['model']['checkpoint']) != cfg['model']['sha256']:
        raise SystemExit('reader-v2 checkpoint identity changed')
    exp = ROOT / cfg['experiment']
    boxes = controls(cfg) + first_letters_boxes(cfg)
    if a.only:
        boxes = [b for b in boxes if b['box'] in a.only]
    if a.list:
        for b in boxes:
            print(f"{b['box']:16s} {b['name']}  layout={b['layout']}")
        return 0
    exe, strip_exe = frozen_exe(exp, cfg)
    results = []
    index = ROOT / cfg['ink_outs'] / 'index.json'
    current = {b['box'] for b in controls(cfg) + first_letters_boxes(cfg)}
    prior = {r['box']['box']: r for r in read(index)['results'] if r['box']['box'] in current} if index.exists() else {}
    for box in boxes:
        out = exp / 'boxes' / box['box']
        out.mkdir(parents=True, exist_ok=True)
        rec = dict(box=box, started_utc=now(), exe=str(exe), exe_sha256=sha(exe), strip_exe=str(strip_exe),
                   strip_exe_sha256=sha(strip_exe), checkpoint_sha256=cfg['model']['sha256'])
        try:
            t0 = time.time()
            rep = render(box, out, exe, cfg)
            rec['render'] = rep
            rec['grid'] = grid_check(box, rep)
            if rec['grid'].get('checked') and not rec['grid']['ok']:
                raise RuntimeError('layer grid differs from the CT sheet grid')
            tifs = infer_all(box, out, cfg)
            plain = tifs[cfg['inference']['plain']]
            bq = combine(box, out, [tifs[w] for w in cfg['inference']['windows']])
            rec['stats'] = stats(box, out, plain, bq)
            rec['files'] = publish(box, out, plain, bq, cfg)
            rec['strips'] = strips(box, rec['files'], strip_exe, cfg)
            rec['seconds'] = round(time.time() - t0, 1)
            log(f"{box['box']}: published ({rec['seconds']:.0f}s); plain share >= 0.5 "
                f"{100 * rec['stats']['plain']['frac_ge_05']:.2f}%")
        except Exception as e:                                   # one box never stops the others
            rec['error'] = f'{type(e).__name__}: {e}'
            log(f"{box['box']}: FAILED {rec['error']}")
        rec['finished_utc'] = now()
        write(out / 'receipt.json', rec)
        prior[box['box']] = rec
        results = list(prior.values())
        (ROOT / cfg['ink_outs']).mkdir(parents=True, exist_ok=True)
        write(index, dict(updated_utc=now(), config=cfg['_config_path'], results=results))
        readme(cfg, results)
    bad = [r for r in results if r.get('error')]
    log(f'done: {len(results) - len(bad)} boxes published, {len(bad)} failed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
