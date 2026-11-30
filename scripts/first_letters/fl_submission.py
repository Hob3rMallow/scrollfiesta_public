"""First Letters draft submission: one surface region, rendered by the official renderer, read by the ink models, with
a claim window of at most 4 cm^2 placed from the letter finder's rows. SCREENING / ANALYSIS: the review teams decide
what is legible; this script measures and draws.

User 2026-10-04: "finalize draft submission for First letters prize for pherc0343 dragon region (clipped in green)".

Stages (config configs/first_letters/<id>.json; every stage resumes from its outputs):
  surface  the final completion pass of the close-up (ink_closeup) -> ONE VC3D tifxyz (vmesh_tifxyz, largest piece)
           + its offset to the close-up's own image grid (3-D nearest points)
  render   vc_render_tifxyz (villa, frozen): a node-sized 21-layer canvas sampled at cell centres
           (r+.5, c+.5), with the renderer's nearest-node normal, and its composite CT
  orient   the render's layers against the close-up's own 21 layers (same surface, our renderer): which layer order
           runs inward (the models read layer index inward, depth 0 = the surface)
  ink      every config model on the render (readerv2_annotate.predict: best-quality windows x 4-way flip TTA), plus
           the layer-reversed side test of the 'reverse_controls' models
  letters  the C letter finder (ink_closeup --letters) on each model's map, moved into the close-up's frame and back
  claim    the claim window: claim.height_mm tall, as wide as <= target_cm2 allows (image area AND the tifxyz's 3-D
           surface area inside it), slid along the final model's main row to hold the most letters
  figure   the submission image (CT with the final model's ink, row baselines, 1 cm scale bar, letter sizes), named
           after the tifxyz, + supplementary panels (CT, every model, reversed controls, provenance)
  report   claim.json: canvas window, tifxyz node range, 3-D bounding box, areas, letters, models, checks

    python/.venv/Scripts/python.exe scripts/first_letters/fl_submission.py <stage> [<stage> ...]
Config: FL_SUBMISSION_CONFIG (default configs/first_letters/pherc0343_dragon_submission.json).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / os.environ.get('FL_SUBMISSION_CONFIG', 'configs/first_letters/pherc0343_dragon_submission.json')   # engine-audit: ok (the historical default: the PHerc0343 submission's frozen config)
sys.path.insert(0, str(ROOT / 'scripts/ink'))
import readerv2_annotate as A  # noqa: E402  -- inference (predict), card pinning, model loader
import tif_view as TV  # noqa: E402  -- packed (deflate) block exports since 2026-10-21 (readerv2_annotate puts scripts/ on the path)

F, H = A.F, A.H
import tifffile  # noqa: E402
import zarr  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
log = A.log


def cfg():
    return H.read(CFG_PATH)


C = cfg()
OUT = ROOT / C['out']
NAME = C['name']
UM = float(C['volume']['voxel_um'])
PX_PER_CM = 1e4 / UM


def tool(k):
    path = ROOT / C['tools'][k]
    record = C.get('historical_tools', {}).get(k)
    if record and (not path.is_file() or H.sha256(path) != record['sha256']):
        raise ValueError(f"The historical {k} build for this submission is required at {path}")
    return path


def run(cmd, logp, env=None):
    from pipeline_progress import run_logged
    rc = run_logged(cmd, logp, env=dict(os.environ, **(env or {})), check=False)
    if rc != 0:
        raise RuntimeError(f'{Path(cmd[0]).name} exit {rc} (see {logp})')


# ------------------------------------------------------------------------------------------------------- surface
def pass_ks(passes_dir, prefix, stem):
    """The completion passes k with a render report: <passes_dir>/<prefix><k>/<stem><k>_render_report.json (prefix
    'grow' = the 2026-10-04 grow_loop.sh folders; a region job's own passes are <EXP>/<p>closeup_grow<k>)."""
    out = []
    for p in Path(passes_dir).glob(f'{prefix}*'):
        k = p.name[len(prefix):]
        if k.isdigit() and (p / f'{stem}{k}_render_report.json').exists():
            out.append(int(k))
    return sorted(out)


def final_pass():
    cu = C['closeup']
    if cu.get('final_dir') or cu.get('final_stem'):
        if not cu.get('final_dir') or not cu.get('final_stem'):
            raise ValueError('An explicitly selected surface needs its directory and stem')
        k = int(cu.get('selected_pass', 0))
        if os.environ.get('FL_SUBMISSION_PASS') and int(os.environ['FL_SUBMISSION_PASS']) != k:
            raise ValueError('The requested pass differs from the explicitly selected final surface')
        return k, ROOT / cu['final_dir'], cu['final_stem']
    prefix = cu.get('dir_prefix', 'grow')
    suffix = cu.get('pass_suffix', '')                  # a lettered variant of pass k (cand_extend round s4S: <prefix>4S)
    if os.environ.get('FL_SUBMISSION_PASS'):            # pin a pass while later passes are still being computed
        k = int(os.environ['FL_SUBMISSION_PASS'])
    elif cu.get('pass') is not None:
        k = int(cu['pass'])
    else:
        k = max(pass_ks(ROOT / cu['passes_dir'], prefix, cu['stem']))
    d = ROOT / cu['passes_dir'] / f'{prefix}{k}{suffix}'
    return k, d, f"{cu['stem']}{k}{suffix}"


_PASS = None


def base():
    """Every stage's folder lives under submission/grow<k> of the final pass k, so a later pass never reuses a
    stale render, map or claim."""
    global _PASS
    if _PASS is None:
        k, folder, _ = final_pass()
        _PASS = folder.name if C['closeup'].get('final_dir') else f'grow{k}'
    return OUT / 'submission' / _PASS


def mesh_dir():
    return base() / 'mesh'


def seg_name():
    return f'{NAME}_p000'


def seg_dir():
    return mesh_dir() / seg_name()


def unit_grid(meta):
    scale = meta.get('scale', [])
    return len(scale) == 2 and all(math.isfinite(float(v)) and abs(float(v)-1) <= 1e-7 for v in scale)


def archive_incomplete_submission(folder):
    """Retain a failed, rescaled export and its dependent renders before retry.

    Published/annotated packs may reference their segment paths, so completed
    submissions are immutable; those require a new revision instead.
    """
    folder = Path(folder).resolve()
    if list((folder/'ink').glob('*.tif')) or (folder/'render/orient.json').exists():
        raise ValueError('This completed submission uses a rescaled grid; regenerate as a new revision.')
    archive = folder.with_name(folder.name+'_before_native_grid_'+uuid.uuid4().hex[:10])
    for p in (folder, archive):
        p.relative_to(OUT.resolve())
        if p.parent != (OUT/'submission').resolve():
            raise ValueError(f'Unexpected submission path: {p}')
    folder.rename(archive)
    folder.mkdir()
    log(f'Preserved incomplete rescaled export and renders: {archive}')


def surface():
    k, d, stem = final_pass()
    md = mesh_dir()
    if (md / 'surface.json').exists():
        if unit_grid(H.read(seg_dir()/'meta.json')):
            frozen=C.get('frozen_exporter')
            if frozen and (H.sha256(ROOT/frozen['path'])!=frozen['sha256'] or
                           H.read(md/'export_engine.json')['sha256']!=frozen['sha256']):
                raise ValueError('Saved surface exporter differs from the frozen repair request.')
            if C.get('annotation_canvas') and not H.read(md/'surface.json').get('combined_canvas'):
                raise ValueError('This earlier export kept only the largest component; regenerate as a new revision for the complete canvas.')
            log(f'surface: pass {k} exported already')
            return
        archive_incomplete_submission(base())
    if md.exists():
        # An interrupted exporter is evidence too; never delete its partial output.
        md.rename(md.with_name(md.name+'_incomplete_'+uuid.uuid4().hex[:10]))
    md.mkdir(parents=True)
    log(f'surface: pass {k} ({d})')
    # Export is a separate stage from surface construction. Adopt the registered
    # exporter at this boundary, including requests queued before the grid fix.
    sys.path.insert(0, str(ROOT/'scripts'))
    from engine_audit import resolve
    exporter = C.get('frozen_exporter') or resolve('tifxyz')
    if C.get('frozen_exporter') and H.sha256(ROOT/exporter['path'])!=exporter['sha256']:
        raise ValueError('The frozen surface exporter changed; original canvas retained.')
    export_exe = Path(exporter['path'])
    H.write(md/'export_engine.json', exporter)
    run([export_exe, d / f'{stem}_surface.vmesh', md, '--prefix', NAME, '--top', '1', '--min-area', '10000', '--native-grid',
         *(['--canvas'] if C.get('annotation_canvas') else [])],
        md / 'vmesh_tifxyz.log')
    t = seg_dir()
    if not unit_grid(H.read(t/'meta.json')):
        raise ValueError('Surface exporter changed native voxel sampling; render refused.')
    z = tifffile.imread(t / 'z.tif')
    valid = tifffile.imread(t / 'mask.tif') > 0 if (t / 'mask.tif').exists() else z > 0
    # offset node grid -> the close-up's image grid, from 3-D nearest points (the same surface, two rasters)
    g = zarr.open(str(d / f'{stem}_geometry.zarr' / '0'), mode='r')
    from scipy.spatial import cKDTree
    G = np.stack([np.asarray(g[i, ::2, ::2]) for i in range(3)], -1)
    ok = np.isfinite(G).all(-1)
    gr, gc = np.nonzero(ok)
    tree = cKDTree(G[ok])
    y, x = tifffile.imread(t / 'y.tif'), tifffile.imread(t / 'x.tif')
    rr, cc = np.nonzero(valid)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rr), size=min(4000, len(rr)), replace=False)
    P = np.stack([z[rr[pick], cc[pick]], y[rr[pick], cc[pick]], x[rr[pick], cc[pick]]], 1)
    dist, i = tree.query(P)
    dr, dc = gr[i] * 2 - rr[pick], gc[i] * 2 - cc[pick]
    off = [int(np.median(dr)), int(np.median(dc))]
    rep = dict(created_utc=H.now(), pass_=k, pass_dir=str(d), stem=stem, tifxyz=str(t), shape_hw=list(z.shape),
               combined_canvas=bool(C.get('annotation_canvas',False)),
               valid_nodes=int(valid.sum()), offset_to_closeup_rc=off,
               offset_check=dict(dist_p50=float(np.median(dist)), dist_p99=float(np.percentile(dist, 99)),
                                 dr_iqr=[int(v) for v in np.percentile(dr, [25, 75])],
                                 dc_iqr=[int(v) for v in np.percentile(dc, [25, 75])]),
               vmesh_tifxyz_sha256=H.sha256(export_exe), meta=H.read(t / 'meta.json'))
    rep['pass'] = k
    H.write(md / 'surface.json', rep)
    log(f'surface: pass {k} -> {t.name} {z.shape}, {int(valid.sum()):,} nodes, offset to close-up {off} '
        f"(3-D match p50 {rep['offset_check']['dist_p50']:.2f} vox)")


# -------------------------------------------------------------------------------------------------------- render
def render_dir():
    return base() / 'render'


def render():
    rd = render_dir()
    rd.mkdir(exist_ok=True)
    rc_ = C['render']
    raw = Path(C['volume']['raw_local']) / '0'
    common = ['--volume', raw, '--scale', '1', '--group-idx', '0', '--segmentation', seg_dir(),
              '--slice-step', str(rc_['slice_step']), *(['--flip-normals'] if rc_['flip_normals'] else []),
              '--cache-gb', str(rc_['cache_gb']), '--voxel-size', str(UM), '--voxel-unit', 'micrometer']
    env = dict(OMP_NUM_THREADS=str(rc_['threads']))
    vol = rd / f'{NAME}_layers.zarr'
    if not (vol / '0' / '.zarray').exists():
        part = rd / f'{NAME}_layers.zarr.partial'
        if part.exists():
            shutil.rmtree(part)
        t0 = time.time()
        run([tool('vc_render'), *common, '--num-slices', str(rc_['num_slices']), '--zarr-output', part,
             '--pyramid', '0'], rd / 'vc_render.log', env)
        part.replace(vol)
        log(f'render: {vol.name} {zarr.open(str(vol / "0"), mode="r").shape} ({time.time() - t0:.0f}s)')
    ct = rd / f'{NAME}_ct_composite.tif'
    if not ct.exists():
        cdir = rd / 'ct_canvas'
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir()
        a, b = rc_['ct_composite']
        run([tool('vc_render'), *common, '--composite-collapse', '--accum-type', 'max', f'--composite-start={a}',
             f'--composite-end={b}', '--tif-output', cdir], rd / 'vc_render_ct.log', env)
        tifs = sorted(cdir.glob('*.tif'))
        if len(tifs) != 1:
            raise RuntimeError(f'composite: {len(tifs)} TIFs in {cdir}')
        shutil.copy2(tifs[0], ct)
        log(f'render: {ct.name}')
    H.write(rd / 'render.json', dict(created_utc=H.now(), vc_render=str(tool('vc_render')),
                                     vc_render_sha256=H.sha256(tool('vc_render')), raw=str(raw), settings=rc_,
                                     tifxyz=str(seg_dir())))
    with tifffile.TiffFile(seg_dir()/'z.tif') as tf:
        node_shape = tuple(tf.pages[0].shape)
    if volume().shape != (int(rc_['num_slices']), *node_shape):
        raise ValueError(f'Render {volume().shape} differs from native surface grid {node_shape}; orientation refused.')


def volume():
    return zarr.open(str(render_dir() / f'{NAME}_layers.zarr' / '0'), mode='r')


def canvas_valid():
    t = seg_dir()
    if (t / 'mask.tif').exists():
        valid = tifffile.imread(t / 'mask.tif') > 0
    else:
        valid = tifffile.imread(t / 'z.tif') > 0
    if C.get('cell_support'):
        support = tifffile.imread(ROOT / C['cell_support']) > 0
        if support.shape != valid.shape:
            raise ValueError('Cell support and render canvas have different shapes')
        valid &= support
    return valid


# -------------------------------------------------------------------------------------------------------- orient
def orient():
    """Correlate the render's layers with the close-up's own (ink_closeup render of the same pass) on a sample of
    surface pixels: the order whose layer k matches the close-up's layer k (layer index inward) is the one the
    models read."""
    srf = H.read(mesh_dir() / 'surface.json')
    d, stem = Path(srf['pass_dir']), srf['stem']
    mine = zarr.open(str(d / f'{stem}_layers.zarr' / '0'), mode='r')
    vc = volume()
    valid = canvas_valid()
    if tuple(valid.shape) != tuple(vc.shape[1:]):
        raise ValueError(f'Surface {valid.shape} and rendered CT {vc.shape[1:]} use different grids; regenerate the export.')
    dr, dc = srf['offset_to_closeup_rc']
    # refine the 3-D offset estimate (stride-2 matching leaves a half-pixel ambiguity) by the surface layer's
    # correlation over +-3 px on the three 512 px blocks with the most surface; written back to surface.json
    c_ = vc.shape[0] // 2
    n = 512
    cand = []
    for r0 in range(0, valid.shape[0] - n, n):
        for c0 in range(0, valid.shape[1] - n, n):
            cand.append((int(valid[r0:r0 + n, c0:c0 + n].sum()), r0, c0))
    cand.sort(reverse=True)
    score = {}
    for _, r0, c0 in cand[:3]:
        V = np.asarray(vc[c_, r0:r0 + n, c0:c0 + n]).astype(np.float32)
        for a in range(-3, 4):
            for b in range(-3, 4):
                if r0 + dr + a < 0 or c0 + dc + b < 0:
                    continue
                M = np.asarray(mine[c_, r0 + dr + a:r0 + dr + a + n, c0 + dc + b:c0 + dc + b + n]).astype(np.float32)
                if M.shape != V.shape:
                    continue
                ok = (V > 0) & (M > 0)
                if ok.sum() > 1000:
                    score.setdefault((a, b), []).append(float(np.corrcoef(V[ok], M[ok])[0, 1]))
    if score:
        (a, b), rs = max(score.items(), key=lambda kv: np.mean(kv[1]))
        if (a, b) != (0, 0):
            log(f'orient: offset to the close-up refined by {(a, b)} (surface-layer r {np.mean(rs):.4f} vs '
                f'{np.mean(score.get((0, 0), [float("nan")])):.4f} unrefined)')
        srf['offset_refined_by'] = [a, b]
        srf['offset_estimate_3d'] = srf.get('offset_estimate_3d', [dr, dc])
        dr, dc = dr + a, dc + b
        srf['offset_to_closeup_rc'] = [dr, dc]
        srf['offset_refine_r'] = float(np.mean(rs))
        H.write(mesh_dir() / 'surface.json', srf)
    rr, cc = np.nonzero(valid)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(rr), size=min(200000, len(rr)), replace=False)
    o = np.lexsort((cc[pick], rr[pick]))
    r, c = rr[pick][o], cc[pick][o]
    inside = (r + dr >= 0) & (r + dr < mine.shape[1]) & (c + dc >= 0) & (c + dc < mine.shape[2])
    r, c = r[inside], c[inside]
    if not len(r):
        raise ValueError('No common CT samples for verifying layer orientation.')
    # read both stacks at the sample (block reads: the arrays are chunked 128 px)
    def sample(arr, rows, cols):
        out = np.zeros((arr.shape[0], len(rows)), np.float32)
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        step = 1024
        for a in range(r0, r1, step):
            for b in range(c0, c1, step):
                m = (rows >= a) & (rows < a + step) & (cols >= b) & (cols < b + step)
                if m.any():
                    blk = np.asarray(arr[:, a:min(a + step, arr.shape[1]), b:min(b + step, arr.shape[2])])
                    out[:, m] = blk[:, rows[m] - a, cols[m] - b]
        return out
    V = sample(vc, r, c)
    M = sample(mine, r + dr, c + dc)
    ok = (V.max(0) > 0) & (M.max(0) > 0)
    V, M = V[:, ok], M[:, ok]
    n = V.shape[0]
    same = [float(np.corrcoef(V[k], M[k])[0, 1]) for k in range(n)]
    flip = [float(np.corrcoef(V[k], M[n - 1 - k])[0, 1]) for k in range(n)]
    rep = dict(created_utc=H.now(), samples=int(ok.sum()), r_same_order=same, r_reversed_order=flip,
               mean_same=float(np.mean(same)), mean_reversed=float(np.mean(flip)))
    rep['inward_is_reversed'] = bool(rep['mean_reversed'] > rep['mean_same'])
    H.write(render_dir() / 'orient.json', rep)
    log(f"orient: mean r same order {rep['mean_same']:.3f}, reversed {rep['mean_reversed']:.3f} "
        f"(centre layer {same[n // 2]:.3f}) -> {'REVERSE' if rep['inward_is_reversed'] else 'as rendered'}")


class Reordered:
    """The render with its layers in the models' order (index inward), reversed if orient says so; reverse=True
    gives the layer-reversed side test on top."""

    def __init__(self, vol, flip):
        self.vol, self.flip = vol, flip
        self.shape = vol.shape
        self.dtype = vol.dtype

    def __getitem__(self, key):
        a = np.asarray(self.vol[key])
        return a[::-1] if self.flip else a


# ----------------------------------------------------------------------------------------------------------- ink
def ink_dir():
    return base() / 'ink'


def map_path(tag, reverse=False):
    return ink_dir() / f"{NAME}_{tag}{'_reversed' if reverse else ''}.tif"


def stale_maps(d, models, reverse_controls, name, sha_of):
    """[(map path, recorded model sha256, the registered model's sha256)] of the maps in ink dir `d` that a DIFFERENT
    model made under the same tag (2026-10-10: the per-candidate hold-outs were retrained under their old names and
    ink() kept every map whose file existed -- the report would have shown the old models' maps). A map with no
    recorded sha (made before ink.json kept them) is left alone."""
    made = H.read(d / 'ink.json')['maps'] if (d / 'ink.json').exists() else {}
    out = []
    for m in models:
        want = None
        for rev in ([False, True] if m['tag'] in reverse_controls else [False]):
            mp = d / f"{name}_{m['tag']}{'_reversed' if rev else ''}.tif"
            rec = made.get(mp.name, {})
            if mp.exists() and rec.get('sha256'):
                want = want or sha_of(ROOT / m['path'])
                if rec['sha256'] != want:
                    out.append((mp, rec['sha256'], want))
    return out


def ink(dest=None, models=None, reverse_controls=None):
    """Each model's map of the close-up (and its reversed-layer control when it is a reverse control). dest / models /
    reverse_controls default to this submission's ink folder and configured models; a preview (fl_ship.stage_preview,
    `fl_submission.py preview`) passes its own folder and model, and then the submission is only read."""
    import torch
    import submission_sheet_colour as ownership
    sys.path.insert(0,str(ROOT/'scripts'))
    from pipeline_progress import report
    d = Path(dest) if dest else ink_dir()
    models = C['models'] if models is None else models
    rcs = C.get('reverse_controls', []) if reverse_controls is None else reverse_controls
    d.mkdir(parents=bool(dest), exist_ok=True)
    declaration = ownership.prepare(C, base())
    identity = declaration['identity'] if declaration else None
    names = [f"{NAME}_{m['tag']}{'_reversed' if rev else ''}.tif" for m in models
             for rev in ([False, True] if m['tag'] in rcs else [False])]
    ownership.check_existing_maps(d, names, identity)
    for mp, was, now_ in stale_maps(d, models, rcs, NAME, H.sha256):
        aside = mp.with_name(mp.name + f'_before_{time.strftime("%Y%m%dT%H%M%S")}')
        os.replace(mp, aside)
        log(f'ink: {mp.name} was made by another model under this tag ({was[:12]}, now {now_[:12]}): moved to {aside.name}, remade')
    dev = A.gpu()
    flip = H.read(render_dir() / 'orient.json')['inward_is_reversed']
    # 2026-11-20: an unconfigured box still names itself (a sheet-aware model reads it unmasked unless it requires it)
    vol = ownership.context(Reordered(volume(), flip), declaration, box=None if declaration else ownership.source_box(C))
    valid = canvas_valid()
    h, w = valid.shape
    rows = np.nonzero(valid.any(1))[0]
    cols = np.nonzero(valid.any(0))[0]
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    rec = {}
    for m in models:
        for rev in ([False, True] if m['tag'] in rcs else [False]):
            p = d / f"{NAME}_{m['tag']}{'_reversed' if rev else ''}.tif"
            if p.exists():
                continue
            model = A.F.load_model(ROOT / m['path'], dev)[0]
            model.eval()
            model.exploration_fast = C.get('inference_quality') == 'fast'
            t0 = time.time()
            prob = np.zeros((h, w), np.float32)
            # 2,048-column blocks for bounded memory, blended from the whole span's patch grid (predict_blocked ==
            # one whole-span predict). Before 2026-10-06 each block was an independent span: a hard seam every
            # 2,048 columns in every map (the user saw it at x ~ 2049 on the PHerc1203 cand-1 draft)
            def progress(done,total):
                report(text=f'Ink {m["tag"]}{" reversed" if rev else ""}: {done}/{total} column blocks',
                       completed=done,total=total)
            prob[r0:r1, c0:c1] = A.predict_blocked(model, vol, r0, r1, c0, c1, dev, reverse=rev, block=2048,
                                                  progress=progress)
            prob[~valid] = 0
            A.write_map(p, prob, valid)
            share = float((prob[valid] >= .5).mean())
            rec[p.name] = dict(model=m['tag'], reverse=rev, seconds=round(time.time() - t0, 1), share_ge05=share,
                               sha256=H.sha256(ROOT / m['path']), quality=C.get('inference_quality', 'refined'),
                               sheet_colour_mask=identity)
            log(f"ink: {p.name} ({time.time() - t0:.0f}s) p >= .5 on {100 * share:.2f}%")
            del model
            torch.cuda.empty_cache()
    prev = H.read(d / 'ink.json')['maps'] if (d / 'ink.json').exists() else {}
    prev.update(rec)
    H.write(d / 'ink.json', dict(created_utc=H.now(), layer_order_reversed=flip, maps=prev,
                                         inference='readerv2_annotate.predict: windows (0, 2, 4) of 17 layers x ' +
                                                   ('no TTA (exploration preview), ' if C.get('inference_quality') == 'fast'
                                                    else '4-way flip TTA, ') + '128 px patches, stride 64, Hann blend'))


# ------------------------------------------------------------------------------------------------------- letters
def closeup_frame(img):
    """A canvas-grid image moved into the close-up's own image grid (zero elsewhere)."""
    srf = H.read(mesh_dir() / 'surface.json')
    d, stem = Path(srf['pass_dir']), srf['stem']
    rep = H.read(d / f'{stem}_render_report.json')
    hh, ww = rep['grid']['shape_hw']
    dr, dc = srf['offset_to_closeup_rc']
    out = np.zeros((hh, ww), img.dtype)
    a0, b0 = max(0, dr), max(0, dc)
    a1, b1 = min(hh, dr + img.shape[0]), min(ww, dc + img.shape[1])
    out[a0:a1, b0:b1] = img[a0 - dr:a1 - dr, b0 - dc:b1 - dc]
    return out


def letters():
    srf = H.read(mesh_dir() / 'surface.json')
    d, stem = Path(srf['pass_dir']), srf['stem']
    ld = base() / 'letters'
    ld.mkdir(exist_ok=True)
    dr, dc = srf['offset_to_closeup_rc']
    for m in C['models']:
        p = map_path(m['tag'])
        if not p.exists():
            continue
        tag = m['tag']
        work = ld / tag
        if (work / 'letters.json').exists():
            continue
        work.mkdir(exist_ok=True)
        ink_cf = work / f'{stem}_{tag}_ink_closeupframe.tif'
        tifffile.imwrite(ink_cf, closeup_frame(tifffile.imread(p)), compression='zlib')
        cfgj = H.read(d / f'{stem}.json')
        cfgj['out_dir'] = str(work)
        cfgj['_doc'] = f'letters of {tag} on the submission render (fl_submission.py): the close-up config, out_dir here'
        H.write(work / f'{stem}.json', cfgj)
        for src in d.glob(f'{stem}_*'):                    # the letters stage reads the pass's own files from out_dir
            dst = work / src.name
            if dst.exists() or src.name.endswith('_letters.json'):
                continue
            if src.is_dir():
                if os.name == 'nt':
                    subprocess.run(['cmd', '/c', 'mklink', '/J', str(dst), str(src)], capture_output=True)
                else:
                    os.symlink(src, dst, target_is_directory=True)
            else:
                try:
                    os.link(src, dst)                     # same drive: a hard link, no copy
                except OSError:
                    shutil.copy2(src, dst)
        run([tool('ink_closeup'), work / f'{stem}.json', '--letters', ink_cf, 'base'], work / 'letters.log')
        L = H.read(work / f'{stem}_letters.json')
        for lt in L['letters']:                            # back onto the canvas grid
            lt['cx'] -= dc
            lt['cy'] -= dr
            x0, y0, x1, y1 = lt['box']
            lt['box'] = [x0 - dc, y0 - dr, x1 - dc, y1 - dr]
        for rw in L['rows']:
            rw['x0'] -= dc
            rw['x1'] -= dc
            a0, a1, a2 = rw['curve']                       # y = a0 + a1 x + a2 x^2 in the close-up frame
            # canvas: y' = y - dr, x' = x - dc  ->  y' = a0 + a1 (x' + dc) + a2 (x' + dc)^2 - dr
            rw['curve'] = [a0 + a1 * dc + a2 * dc * dc - dr, a1 + 2 * a2 * dc, a2]
        L['frame'] = 'submission canvas (tifxyz node grid)'
        H.write(work / 'letters.json', L)
        log(f"letters {tag}: {len(L['letters'])} letters, rows {[(r['letters'], round(r['x0']), round(r['x1'])) for r in L['rows']]}, "
            f"median height {L['median_letter_height_px']} px = {L['median_letter_height_mm']} mm")


# --------------------------------------------------------------------------------------------------------- claim
def quad_area_map(t):
    """Per-cell 3-D area (vox^2) of the tifxyz's quad cells (all four corners valid), on the cell grid (h-1, w-1)."""
    z, y, x = (tifffile.imread(t / f'{a}.tif').astype(np.float64) for a in ('z', 'y', 'x'))
    valid = (tifffile.imread(t / 'mask.tif') > 0) if (t / 'mask.tif').exists() else (z > 0)
    P = np.stack([z, y, x], -1)
    a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    t1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    t2 = 0.5 * np.linalg.norm(np.cross(b - d, c - d), axis=-1)
    return np.where(ok, t1 + t2, 0.0), ok


def variants():
    """[(name, height_mm)] of the claim windows: config claim.variants (the first = the primary, the image named
    after the tifxyz), else one window of claim.height_mm."""
    cl = C['claim']
    v = [(x['name'], float(x['height_mm'])) for x in cl.get('variants', [])]
    return v or [('main', float(cl['height_mm']))]


def variant_window(name):
    """An EXPLICIT claim window for variant `name`: config claim.variants[].window_xyxy_canvas ([x0, y0, x1, y1] on
    the canvas), else None (the window is searched along the main row). 2026-10-10 (PHerc0211 candidate 5): the
    report's window is the one the user drew in the annotator, as wide as the candidate rectangle and grown to the
    area limit in height (beauty.user_candidate), and the package must carry THAT window, not the finder's square."""
    for x in C['claim'].get('variants', []):
        if x['name'] == name and x.get('window_xyxy_canvas'):
            return [int(v) for v in x['window_xyxy_canvas']]
    return None


def slide_window(row, lets, hpx, wpx, hh, ww, clamp, cover=None, dys=(0,), min_cover=0.98):
    """The claim window slid along the main row in 16 px steps, centred on the row curve (evaluated inside the row):
    (score = (row letters, letters) fully inside, [x0, y0, x1, y1], letters) of the best, or None.  clamp=False skips
    windows that leave the canvas; clamp=True moves them into it.  Square claims (2026-10-09, user: "proper,
    space-filling squares"): cover(x0, y0, x1, y1) = the papyrus share of a window, the window also tried at the
    vertical offsets dys about the row, and the score (share >= min_cover, row letters, letters, share)."""
    a0, a1, a2 = row['curve']
    best = None
    for x0 in range(int(row['x0']) - wpx, int(row['x1']) + 1, 16):
        if clamp:
            x0 = min(max(x0, 0), ww - wpx)
        x1 = x0 + wpx
        xm = min(max(0.5 * (x0 + x1), row['x0']), row['x1'])   # the row curve only where the row was fitted
        yc = a0 + a1 * xm + a2 * xm * xm
        for dy in dys:
            y0 = int(round(yc - hpx / 2 + dy))
            if clamp:
                y0 = min(max(y0, 0), hh - hpx)
            y1 = y0 + hpx
            if x0 < 0 or x1 > ww or y0 < 0 or y1 > hh:
                continue
            inside = [lt for lt in lets if lt['box'][0] >= x0 and lt['box'][2] <= x1 and lt['box'][1] >= y0
                      and lt['box'][3] <= y1]
            inrow = [lt for lt in inside if lt.get('row') == row['row']]
            if cover is None:
                score = (len(inrow), len(inside))
            else:
                c = cover(x0, y0, x1, y1)
                score = (c >= min_cover, len(inrow), len(inside), round(c, 3))
            if best is None or score > best[0]:
                best = (score, [x0, y0, x1, y1], inside)
    return best


def claim():
    for k, (name, h) in enumerate(variants()):
        res = claim_window(h, name)
        if k == 0:
            H.write(base() / 'claim' / 'claim.json', res)


def claim_window(height_mm, name):
    cl = C['claim']
    final = next(m['tag'] for m in C['models'] if m['role'] == 'final')
    L = H.read(base() / 'letters' / final / 'letters.json')
    valid = canvas_valid()
    hh, ww = valid.shape
    area, okc = quad_area_map(seg_dir())
    cum = np.zeros((hh, ww))                               # summed-area table of the cell areas (cell (i, j) at node)
    cum[1:, 1:] = np.cumsum(np.cumsum(area, 0), 1)

    def a3d(x0, y0, x1, y1):                               # cells fully inside the window [x0, x1) x [y0, y1)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(ww - 1, x1 - 1), min(hh - 1, y1 - 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float(cum[y1, x1] - cum[y0, x1] - cum[y1, x0] + cum[y0, x0])

    vox_cm2 = (UM * 1e-4) ** 2
    hpx = int(round(height_mm / 10.0 * PX_PER_CM))
    wpx = int(math.floor(cl['target_cm2'] / vox_cm2 / hpx))
    row = max(L['rows'], key=lambda r: r['letters'])
    lets = [lt for lt in L['letters']]
    kw = {}
    if cl.get('square'):                                   # 2026-10-09: space-filling squares (see slide_window)
        vs = np.zeros((hh + 1, ww + 1))
        vs[1:, 1:] = np.cumsum(np.cumsum(valid, 0), 1)

        def cover(x0, y0, x1, y1):
            return float(vs[y1, x1] - vs[y0, x1] - vs[y1, x0] + vs[y0, x0]) / max(1, (x1 - x0) * (y1 - y0))
        kw = dict(cover=cover, dys=range(-hpx // 3, hpx // 3 + 1, 32), min_cover=float(cl.get('min_cover', 0.98)))
    fixed = variant_window(name)
    if fixed is not None:                                  # the window is given: no search, the same record
        fx0, fy0, fx1, fy1 = fixed
        fin = [lt for lt in lets if lt['box'][0] >= fx0 and lt['box'][2] <= fx1 and lt['box'][1] >= fy0 and lt['box'][3] <= fy1]
        best = ((True, len([lt for lt in fin if lt.get('row') == row['row']]), len(fin), 0.0) if cl.get('square')
                else (len([lt for lt in fin if lt.get('row') == row['row']]), len(fin)), [fx0, fy0, fx1, fy1], fin)
        log(f'claim {name}: explicit window {fixed} from the config ({len(fin)} letters of {final} fully inside)')
    else:
        best = slide_window(row, lets, hpx, wpx, hh, ww, clamp=False, **kw)
    if best is None:
        # 2026-10-05 (PHerc1203 close-ups): no window centred on the row fits inside the canvas (the row runs near a
        # close-up's edge, or the canvas is smaller than the window) -> the same slide with the window clamped into
        # the canvas; the PHerc0343 claim never reached this branch, so its windows are unchanged
        best = slide_window(row, lets, min(hpx, hh), min(wpx, ww), hh, ww, clamp=True, **kw)
        log(f'claim {name}: no centred window fits the canvas; clamped into it')
    score, win, inside = best
    nrow, nall = score[1:3] if cl.get('square') else score   # square: (on papyrus, row letters, letters, share)
    if cl.get('square'):
        log(f"claim {name}: square {win} covers {score[3]:.1%} papyrus"
            f"{'' if score[0] else ' -- below min_cover: no fully-papyrus square holds the row'}")
    x0, y0, x1, y1 = win
    img_cm2 = (x1 - x0) * (y1 - y0) * vox_cm2
    s3d_cm2 = a3d(x0, y0, x1, y1) * vox_cm2
    t = seg_dir()
    z, y, x = (tifffile.imread(t / f'{a}.tif') for a in ('z', 'y', 'x'))
    m = valid[y0:y1, x0:x1]
    box3d = {k: [float(v[y0:y1, x0:x1][m].min()), float(v[y0:y1, x0:x1][m].max())] for k, v in (('z', z), ('y', y), ('x', x))}
    srf = H.read(mesh_dir() / 'surface.json')
    # provenance inside the window: the pass's provenance map (close-up frame; ink_closeup colours: fill (30, 60,
    # 200), adopted charts B = 20 and R >= 200, observed data otherwise)
    dr_, dc_ = srf['offset_to_closeup_rc']
    pv = np.asarray(Image.open(Path(srf['pass_dir']) / f"{srf['stem']}_provenance.png").convert('RGB'))
    pv = pv[y0 + dr_:y1 + dr_, x0 + dc_:x1 + dc_].astype(np.int16)
    on = pv.sum(-1) > 0
    fill = on & (pv[..., 0] == 30) & (pv[..., 1] == 60) & (pv[..., 2] == 200)
    adopted = on & ~fill & (pv[..., 2] == 20) & (pv[..., 0] >= 200)
    prov = dict(painted_px=int(on.sum()), data_share=float((on & ~fill & ~adopted).sum() / max(1, on.sum())),
                adopted_share=float(adopted.sum() / max(1, on.sum())), fill_share=float(fill.sum() / max(1, on.sum())))
    # isometry inside the window: 3-D length of the tifxyz's unit grid edges (1.0 = isometric)
    P = np.stack([v[y0:y1, x0:x1].astype(np.float64) for v in (z, y, x)], -1)
    eh = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1)[(m[:, 1:] & m[:, :-1])]
    ev = np.linalg.norm(P[1:] - P[:-1], axis=-1)[(m[1:] & m[:-1])]
    iso = {k_: [round(float(q), 4) for q in np.percentile(e_, [1, 5, 50, 95, 99])] for k_, e_ in (('u_edge_vox', eh), ('v_edge_vox', ev))}
    res = dict(created_utc=H.now(), variant=name, height_mm=height_mm, volume=C['volume'], tifxyz=seg_name(),
               canvas_hw=[hh, ww],
               provenance_in_window=prov, isometry_in_window_p1_p5_p50_p95_p99=iso,
               window_xyxy_canvas=win, window_size_px=[x1 - x0, y1 - y0],
               window_size_mm=[round((x1 - x0) * UM / 1000, 2), round((y1 - y0) * UM / 1000, 2)],
               area_image_cm2=round(img_cm2, 4), area_surface3d_cm2=round(s3d_cm2, 4),
               papyrus_px_in_window=int(m.sum()), papyrus_share=float(m.mean()),
               bbox3d_l0_voxels_zyx=box3d, offset_to_closeup_rc=srf['offset_to_closeup_rc'],
               letters_model=final, letters_in_window=len(inside), row_letters_in_window=nrow,
               row=row, letters=[dict(id=lt['id'], box=lt['box'], h_px=lt['box'][3] - lt['box'][1],
                                      w_px=lt['box'][2] - lt['box'][0],
                                      h_mm=round((lt['box'][3] - lt['box'][1]) * UM / 1000, 2),
                                      w_mm=round((lt['box'][2] - lt['box'][0]) * UM / 1000, 2),
                                      mean_p=lt['mean_p'], row=lt.get('row'), zyx=lt.get('zyx')) for lt in inside],
               checks=dict(area_le_max=bool(max(img_cm2, s3d_cm2) <= cl['max_cm2']),
                           letters_ge_min=bool(len(inside) >= cl['min_letters']),
                           **({'space_filling': bool(float(m.mean()) >= float(cl.get('min_cover', 0.98)))}
                              if cl.get('square') else {})),
               rule=('explicit window from the config (claim.variants[].window_xyxy_canvas): the candidate rectangle '
                     'drawn in the annotator, as wide as the rectangle and grown to the area limit in height; letters '
                     'of the final model fully inside' if fixed is not None else
                     'window height_mm tall, as wide as image area <= target_cm2 allows; slid along the main row '
                     'in 16 px steps, centred on the row curve (evaluated inside the row); most row letters, then most '
                     'letters, fully inside'))
    H.write(base() / 'claim' / f'claim_{name}.json', res)
    log(f"claim {name}: window {win} = {x1 - x0} x {y1 - y0} px ({res['window_size_mm']} mm), image {img_cm2:.3f} cm^2, "
        f"3-D surface {s3d_cm2:.3f} cm^2, letters inside {len(inside)} ({nrow} on the main row); 3-D bbox {box3d}; "
        f"provenance {prov}; isometry {iso}")
    return res


# ------------------------------------------------------------------------------------------------------- overlap
OVERLAP_BOUND_VOX = 128.0      # the rule's question is "within ~12 vox"; nothing beyond this bound is searched


def nearest_within(tree, W3, P, bound):
    """Distances (vox) from the label points P to the window's surface points (tree over W3), for the labels within
    `bound` vox only (2026-10-10: the PHerc0211 package's check sat 16+ min querying 27 M label points against the
    whole window: a nearest-neighbour search from FAR away visits most of the tree). Labels outside the window's 3-D
    box grown by `bound` are skipped; the rest are searched with distance_upper_bound and misses dropped."""
    if not len(P) or not len(W3):
        return np.zeros(0)
    lo, hi = W3.min(0) - bound, W3.max(0) + bound
    near = P[(P >= lo).all(1) & (P <= hi).all(1)]
    if not len(near):
        return np.zeros(0)
    d, _ = tree.query(near, k=1, workers=16, distance_upper_bound=bound)
    return d[np.isfinite(d)]


def nearest_points(W3, P, bound):
    """The label points of P inside the window's 3-D box grown by `bound` (the candidates for a near label)."""
    if not len(P) or not len(W3):
        return np.zeros((0, 3), np.float32)
    lo, hi = W3.min(0) - bound, W3.max(0) + bound
    return P[(P >= lo).all(1) & (P <= hi).all(1)]


def window_distances(W3, near, bound):
    """For every window point, the distance (vox) to the nearest of the `near` label points (inf beyond bound)."""
    from scipy.spatial import cKDTree
    if not len(near):
        return np.full(len(W3), np.inf)
    d, _ = cKDTree(near).query(W3, k=1, workers=16, distance_upper_bound=bound)
    return d


def surface_lookup(oc):
    """(lookup(r, c) -> (zyx points float32, located mask), description): sheet pixels (row r, column c of the
    sheet grid the regions' fragments source from) -> 3-D through the annotated sheet's tifxyz. oc['sheet_blocks_report']
    (a box's layers report: per-block tifxyz surfaces, the spliced close-ups' own surfaces among them) or
    oc['sheet_tifxyz'] (one surface). A block is keyed by its export's OWN window (ledger window col0 / col1): a
    report can list a re-spliced close-up twice over one export (PHerc0211 fix2, cu20261009T083236Z, 2026-10-10)."""
    if oc.get('sheet_blocks_report'):
        rep = H.read(ROOT / oc['sheet_blocks_report'])
        seen, blocks = set(), []
        for bk in rep['blocks']:
            lp = Path(bk['ledger'])
            if str(lp).lower() in seen:
                continue
            seen.add(str(lp).lower())
            w = (H.read(lp).get('window') or {}) if lp.exists() else {}
            c0, c1 = int(w.get('col0', bk['col0'])), int(w.get('col1', bk['col1']))
            blocks.append((c0, c1, lp.parent / lp.name.replace('_ledger.json', '')))
        blocks.sort(key=lambda q: q[0])
        col0s = np.array([q[0] for q in blocks])
        cache = {}

        def lookup(r, c):
            pts = np.zeros((len(r), 3), np.float32)
            ok = np.zeros(len(r), bool)
            idx = np.searchsorted(col0s, c, side='right') - 1
            for k in np.unique(idx):
                if k < 0:
                    continue
                b0, b1, t = blocks[k]
                sel = np.nonzero((idx == k) & (c < b1))[0]
                if not len(sel):
                    continue
                if k not in cache:
                    cache[k] = {a: TV.open_view(t / f'{a}.tif') for a in ('z', 'y', 'x', 'mask')}
                mm = cache[k]
                h, w = mm['mask'].shape
                rr, cc = r[sel], c[sel] - b0
                inb = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                sel, rr, cc = sel[inb], rr[inb], cc[inb]
                ok[sel] = np.asarray(mm['mask'][rr, cc]) > 0
                pts[sel] = np.stack([np.asarray(mm[a][rr, cc], np.float32) for a in ('z', 'y', 'x')], 1)
            return pts, ok
        return lookup, f'{len(blocks)} block tifxyz surfaces ({rep["grid"]["shape_hw"]} sheet grid)'
    st = ROOT / oc['sheet_tifxyz']
    mm = {a: TV.open_view(st / f'{a}.tif') for a in ('z', 'y', 'x', 'mask')}

    def lookup1(r, c):
        ok = np.asarray(mm['mask'][r, c]) > 0
        return np.stack([np.asarray(mm[a][r, c], np.float32) for a in ('z', 'y', 'x')], 1), ok
    return lookup1, f'the tifxyz {st}'


def label_points(reg, lab, lookup, return_index=False):
    """(3-D points zyx of a region's labelled pixels `lab` (crop frame), labelled px, note): through the region's
    fragments (crop -> sheet source) and the surface lookup. A label array larger or smaller than the region now
    (the region was rebuilt after the replay) is used over the common top-left area, and the note says so."""
    import readerv2_annotate as RA
    fid, sx, sy = RA.pixel_maps(reg['fragments'], reg['width'], reg['height'])
    note = None
    if lab.shape != fid.shape:
        h, w = min(lab.shape[0], fid.shape[0]), min(lab.shape[1], fid.shape[1])
        note = f'labels {lab.shape} vs region {fid.shape} now: using the common {(h, w)} area'
        lab, fid, sx, sy = lab[:h, :w], fid[:h, :w], sx[:h, :w], sy[:h, :w]
    ys, xs = np.nonzero(lab & (fid >= 0))
    r, c = sy[ys, xs], sx[ys, xs]
    o = np.lexsort((c, r))
    pts, ok = lookup(r[o], c[o])
    if return_index:                                     # (points, crop rows, crop cols) of the located labels
        return pts[ok], ys[o][ok], xs[o][ok], int(len(r)), note
    return pts[ok], int(len(r)), note


def overlap():
    """The rule check, in 3-D: the distance from every surface point of each claim window to every TRAINING label
    of the final model (its labels after the exclusions, located through the annotated sheet's tifxyz). Expected:
    nothing within 12 vox (the model reads +-10 layers)."""
    from scipy.spatial import cKDTree
    import readerv2_annotate as RA
    oc = C['overlap']
    labdir = ROOT / oc['labels_dir']
    lookup, how = surface_lookup(oc)
    log(f'overlap: labels located through {how}')
    regs = {r['name']: r for r in RA.ws_regions(ROOT / oc['workspace'])}
    lab_pts = {}
    for f in sorted(labdir.glob('labels_*.npz')):          # the training labels in 3-D, once
        name = f.stem[len('labels_'):]
        if name not in regs:
            log(f'overlap: {name}: not a served region, skipped')
            continue
        L = np.load(f)
        lab = (L['train_pos'] | L['train_neg']) if 'train_pos' in L else (L['pos'] | L['neg'])   # the annotator's arrays (after a hold-out) are pos/neg
        pts, n_px, note = label_points(regs[name], lab, lookup)
        if note:
            log(f'overlap: {name}: {note}')
        lab_pts[name] = pts
        log(f'overlap: {name}: {n_px:,} training px, {len(pts):,} located in 3-D')
    t = seg_dir()
    zyx = [tifffile.imread(t / f'{a}.tif') for a in ('z', 'y', 'x')]
    valid_all = canvas_valid()
    for k, (vname, _) in enumerate(variants()):
        cl = H.read(base() / 'claim' / f'claim_{vname}.json')
        x0, y0, x1, y1 = cl['window_xyxy_canvas']
        valid = valid_all[y0:y1, x0:x1]
        W3 = np.stack([a[y0:y1, x0:x1][valid] for a in zyx], 1).astype(np.float32)
        tree = cKDTree(W3[::2])
        bound = float(oc.get('bound_vox', OVERLAP_BOUND_VOX))
        per, allD, n_lab = {}, [], 0
        for name, P in lab_pts.items():
            d = nearest_within(tree, W3, P, bound)
            n_lab += len(P)
            per[name] = dict(training_px=int(len(P)), near_px=int(len(d)), min_dist_vox=float(d.min()) if len(d) else None,
                             within_12=int((d <= 12).sum()), within_20=int((d <= 20).sum()),
                             within_50=int((d <= 50).sum()))
            allD.append(d)
        d = np.concatenate(allD) if allD else np.zeros(0)
        # the reverse view (2026-10-10, PHerc0211 cand5: training labels 0.4 vox from the window): for EVERY window
        # point its distance to the nearest training label -> how much of the claimed papyrus is near training data,
        # and where (a canvas map: 0.1 vox units, 65535 = beyond the bound; and a picture)
        near_all = [nearest_points(W3, P, bound) for P in lab_pts.values()]
        near_all = np.concatenate([q for q in near_all if len(q)]) if any(len(q) for q in near_all) else np.zeros((0, 3), np.float32)
        wd = window_distances(W3, near_all, bound)
        dm = np.full(valid.shape, 65535, np.uint16)
        dm[valid] = np.where(np.isfinite(wd), np.clip(np.rint(wd * 10), 0, 65534), 65535).astype(np.uint16)
        tifffile.imwrite(base() / 'claim' / f'overlap_{vname}_window_distance.tif', dm, compression='zlib')
        vis = np.zeros(valid.shape + (3,), np.uint8)
        for lim, col in ((50, (60, 60, 160)), (20, (200, 160, 40)), (12, (240, 90, 40)), (4, (255, 0, 0))):
            vis[valid & (dm <= lim * 10)] = col
        vis[valid & (dm == 65535)] = (40, 40, 40)
        Image.fromarray(vis).save(base() / 'claim' / f'overlap_{vname}_window_distance.png')
        n_w = int(valid.sum())
        win_share = {f'within_{lim}_vox': round(float((dm[valid] <= lim * 10).sum()) / max(1, n_w), 4) for lim in (4, 12, 20, 50)}
        res_extra = dict(window_share_near_training=win_share, window_distance_map=str(base() / 'claim' / f'overlap_{vname}_window_distance.tif'))
        res = dict(created_utc=H.now(), variant=vname, window=cl['window_xyxy_canvas'], window_points=int(len(W3)),
                   training_labels=str(labdir), training_px=int(n_lab), searched_within_vox=bound,
                   min_dist_vox=float(d.min()) if len(d) else None, within_12_vox=int((d <= 12).sum()),
                   within_20_vox=int((d <= 20).sum()), per_region=per,
                   rule='"Ink model outputs of this region should not overlap with any training data used." '
                        '(First Letters)')
        res.update(res_extra)
        if n_lab and not len(d):
            res['note'] = f'no training label within {bound:g} vox of the window (the nearest is farther)'
        if not n_lab:
            # 2026-10-05 (PHerc1203 / PHerc0211 leads): a final model with no user labels on this scroll (G12k, I24k,
            # reader-v2 -- trained on public teacher maps of other scrolls) has no training pixel here to measure
            res['note'] = oc.get('no_labels_note', 'the final model has no training labels on this scroll')
        H.write(base() / 'claim' / f'overlap_{vname}.json', res)
        if k == 0:
            H.write(base() / 'claim' / 'overlap.json', res)
        dmin = 'n/a' if res['min_dist_vox'] is None else f"{res['min_dist_vox']:.1f} vox"
        log(f"overlap {vname}: {len(d):,} training px vs {len(W3):,} window points: min distance "
            f"{dmin}, within 12 vox {res['within_12_vox']}, within 20 vox {res['within_20_vox']}")


# -------------------------------------------------------------------------------------------------------- figure
def gray_ct(ct, valid):
    v = ct[valid]
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0, 255)
    return np.clip((ct.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)


def ink_disp(v):
    return np.clip((v.astype(np.float32) / 255.0 - 0.25) / 0.5, 0, 1)


def font(sz):
    for f_ in ('arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(f_, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def scale_bar(dr, x, y, color=(255, 255, 255)):
    L = int(round(PX_PER_CM))
    dr.rectangle([x, y, x + L, y + 14], fill=color)
    dr.text((x, y + 18), f'1 cm = {L} px ({UM} um/px)', fill=color, font=font(34))


def baseline_fit(lets):
    """(k0, k1, lift, used ids): a robust line y = k0 + k1 x through the bottoms of the letters the finder put in a
    text row (row >= 0) near their median height, and the offset that puts it under ~all of them; None when fewer
    than 3 such letters."""
    rows = [q for q in lets if q.get('row') is not None and q['row'] >= 0]
    if len(rows) < 3:
        return None
    hmed = float(np.median([q['h_px'] for q in rows]))
    cy = np.array([0.5 * (q['box'][1] + q['box'][3]) for q in rows])
    near = [q for q, c in zip(rows, cy) if abs(c - np.median(cy)) <= 1.5 * hmed]
    if len(near) < 3:
        return None
    bx = np.array([0.5 * (q['box'][0] + q['box'][2]) for q in near], np.float64)
    by = np.array([q['box'][3] for q in near], np.float64)
    keep = np.ones(len(bx), bool)
    for _ in range(4):
        k1, k0 = np.polyfit(bx[keep], by[keep], 1)
        r = by - (k0 + k1 * bx)
        mad = float(np.median(np.abs(r[keep] - np.median(r[keep])))) + 1e-6
        keep = np.abs(r - np.median(r[keep])) <= max(3.0 * 1.4826 * mad, 25.0)
    return float(k0), float(k1), float(r[keep].max()), [q['id'] for q, kk in zip(near, keep) if kk]   # under all of them


def representative(lets, n=5, gap=40):
    """n well-separated row letters of typical size, largest first (for the px / mm size labels)."""
    rows = [q for q in lets if q.get('row') is not None and q['row'] >= 0] or list(lets)
    if not rows:
        return []
    hmed = float(np.median([q['h_px'] for q in rows]))
    cand = sorted([q for q in rows if 0.6 * hmed <= q['h_px'] <= 1.8 * hmed], key=lambda q: -q['w_px'] * q['h_px'])
    out = []
    for q in cand:
        b = q['box']
        if all(b[2] + gap < o['box'][0] or o['box'][2] + gap < b[0] for o in out):
            out.append(q)
        if len(out) == n:
            break
    return sorted(out, key=lambda q: q['box'][0])


def overlay_rgb(g, p, v):
    """Fibres (CT) in grey, the model's ink in warm colour on top (alpha follows the displayed probability)."""
    rgb = np.repeat(g[..., None].astype(np.float32), 3, 2)
    a = np.clip(p * 1.15, 0, 1)[..., None] * v[..., None]
    warm = np.array([255, 196, 40], np.float32)
    return np.clip(rgb * (1 - 0.85 * a) + warm * 0.85 * a, 0, 255).astype(np.uint8)


def figure():
    fd = base() / 'images'
    fd.mkdir(exist_ok=True)
    valid = canvas_valid()
    ct = tifffile.imread(render_dir() / f'{NAME}_ct_composite.tif')
    if ct.ndim == 3:
        ct = ct[..., 0]
    G = gray_ct(ct, valid)
    big = font(40)
    for k, (vname, _) in enumerate(variants()):
        cl = H.read(base() / 'claim' / f'claim_{vname}.json')
        final = cl['letters_model']
        P = ink_disp(tifffile.imread(map_path(final)))
        x0, y0, x1, y1 = cl['window_xyxy_canvas']
        pad = 160
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(valid.shape[1], x1 + pad), min(valid.shape[0], y1 + pad)
        g, p, v = G[Y0:Y1, X0:X1], P[Y0:Y1, X0:X1], valid[Y0:Y1, X0:X1]
        clean = overlay_rgb(g, p, v)
        im = Image.fromarray(clean.copy())
        dr = ImageDraw.Draw(im)
        wx0, wy0, wx1, wy1 = x0 - X0, y0 - Y0, x1 - X0, y1 - Y0
        dr.rectangle([wx0, wy0, wx1, wy1], outline=(80, 255, 120), width=4)
        bl = baseline_fit(cl['letters'])
        if bl is not None:                                 # the row's baseline, just under the letters
            k0, k1, lift, _ = bl
            xs = np.array([x0, x1], np.float64)
            ys = k0 + k1 * xs + lift + 18
            dr.line([(float(xs[0] - X0), float(ys[0] - Y0)), (float(xs[1] - X0), float(ys[1] - Y0))],
                    fill=(90, 200, 255), width=4)
        scale_bar(dr, wx0 + 20, wy1 + 30)
        for lt in representative(cl['letters']):
            bx0, by0, bx1, by1 = (lt['box'][0] - X0, lt['box'][1] - Y0, lt['box'][2] - X0, lt['box'][3] - Y0)
            dr.rectangle([bx0 - 4, by0 - 4, bx1 + 4, by1 + 4], outline=(255, 90, 90), width=3)
            dr.text((bx0, by0 - 100), f"{lt['w_px']}x{lt['h_px']} px\n{lt['w_mm']}x{lt['h_mm']} mm",
                    fill=(255, 150, 150), font=big)
        dr.text((wx0 + 8, wy0 + 8), f"{seg_name()}  claim window {x1 - x0}x{y1 - y0} px = {cl['area_image_cm2']:.2f} "
                f"cm^2 (3-D surface {cl['area_surface3d_cm2']:.2f} cm^2)", fill=(80, 255, 120), font=big)
        stem = seg_name() if k == 0 else f'{seg_name()}__{vname}'
        im.save(fd / f'{stem}.png')
        Image.fromarray(clean).save(fd / f'{stem}_clean.png')
        log(f'figure {vname}: {stem}.png {im.size} (+ _clean)')
        if k == 0:
            # every model + reversed controls + CT on the primary crop, for the supplementary material
            panels = [('CT (vc_render_tifxyz max -4..+4)', g)]
            for m in C['models']:
                for rev in (False, True):
                    q = map_path(m['tag'], rev)
                    if q.exists():
                        panels.append((f"{m['tag']}{' REVERSED layers' if rev else ''}",
                                       (ink_disp(tifffile.imread(q))[Y0:Y1, X0:X1] * 255).astype(np.uint8)))
            for title, arr in panels:
                Image.fromarray(arr).save(fd / f"{seg_name()}_{title.split(' ')[0]}"
                                               f"{'_reversed' if 'REVERSED' in title else ''}.png")
            W = panels[0][1].shape[1]
            sheet = Image.new('L', (W, sum(a.shape[0] + 50 for _, a in panels)), 0)
            yy = 0
            dd = ImageDraw.Draw(sheet)
            for title, arr in panels:
                dd.text((10, yy + 8), title, fill=255, font=big)
                sheet.paste(Image.fromarray(arr), (0, yy + 50))
                yy += arr.shape[0] + 50
            sheet.save(fd / f'{seg_name()}_models.png')
            log(f'figure: {seg_name()}_models.png {sheet.size}')
    overview(G, valid)


def overview(G, valid):
    """The whole render at half resolution with the user's green box and red holes (carried into this pass in 3-D:
    userrects) and every claim window, over the final model's ink: where the claim sits in what the user boxed."""
    srf = H.read(mesh_dir() / 'surface.json')
    dr_, dc_ = srf['offset_to_closeup_rc']
    final = next(m['tag'] for m in C['models'] if m['role'] == 'final')
    P = ink_disp(tifffile.imread(map_path(final)))
    rgb = overlay_rgb(G, P, valid)
    s = 2
    im = Image.fromarray(rgb).resize((rgb.shape[1] // s, rgb.shape[0] // s), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    cov_p = OUT / 'claim' / 'user_rects_coverage.json'
    k = final_pass()[0]
    rep = next((q for q in (H.read(cov_p)['passes'] if cov_p.exists() else []) if q['k'] == k), None)
    if rep is not None:
        def poly(corners, color, w):
            pts = [((cx - dc_) / s, (cy - dr_) / s) for cx, cy in corners]
            dr.line(pts + [pts[0]], fill=color, width=w)
        poly(rep['green']['corners'], (60, 230, 90), 5)
        for r in rep['red']:
            poly(r['corners'], (240, 50, 50), 4)
    for vname, _ in variants():
        cl = H.read(base() / 'claim' / f'claim_{vname}.json')
        x0, y0, x1, y1 = cl['window_xyxy_canvas']
        dr.rectangle([x0 / s, y0 / s, x1 / s, y1 / s], outline=(255, 255, 255), width=3)
        dr.text((x0 / s + 6, y1 / s + 6), f"claim {vname}: {cl['area_image_cm2']:.2f} cm^2, {cl['letters_in_window']} letters",
                fill=(255, 255, 255), font=font(28))
    dr.text((10, 10), f'{seg_name()} (1/{s} scale): green = the user\'s box, red = the user\'s holes (both carried in 3-D), '
            'white = claim windows; ink = ' + final, fill=(255, 255, 0), font=font(28))
    out = base() / 'images' / f'{seg_name()}_overview.png'
    im.save(out)
    log(f'figure: {out.name} {im.size}')


# ----------------------------------------------------------------------------------------------------- userrects
def closeup_passes():
    """[(k, dir, stem)] of every close-up pass with a render: the dragon job's 1-6, then this package's."""
    cu = C['closeup']
    out = []
    for root in (ROOT / cu['job_dir'], ROOT / cu['passes_dir']):
        for p in root.glob('*grow*'):
            k = p.name.split('grow')[-1]
            if k.isdigit() and (p / f"{cu['stem']}{k}_render_report.json").exists() and p.name in (f'closeup_grow{k}', f'grow{k}'):
                out.append((int(k), p, f"{cu['stem']}{k}"))
    return sorted(set(out))


def userrects():
    """The user's green / red rectangles (drawn on the upright sheet's dragon map) carried into every close-up pass:
    sheet pixels with papyrus inside the green rectangle are matched in 3-D to the pass's geometry (nearest pixel,
    <= 2 vox), an affine sheet -> close-up map is fitted (robust), the rectangles' corners are mapped, and the
    papyrus share inside each mapped rectangle is reported per pass (the red ones: "get the areas above the papyrus
    back in")."""
    from scipy.spatial import cKDTree
    ur = C['user_rects']
    c0, r0 = ur['frame_origin_sheet_cr']
    st = ROOT / ur['sheet_tifxyz']
    mm = {a: TV.open_view(st / f'{a}.tif') for a in ('z', 'y', 'x', 'mask')}
    gx0, gy0, gx1, gy1 = ur['green']
    rows = np.arange(gy0, gy1, 6)
    cols = np.arange(gx0 + c0, gx1 + c0, 6)
    R, Cc = np.meshgrid(rows, cols, indexing='ij')
    R, Cc = R.ravel(), Cc.ravel()
    ok = np.asarray(mm['mask'][R, Cc]) > 0
    R, Cc = R[ok], Cc[ok]
    P = np.stack([np.asarray(mm[a][R, Cc], np.float32) for a in ('z', 'y', 'x')], 1)
    # the sheet's own papyrus share in each rectangle (the "before")
    def sheet_share(box):
        x0, y0, x1, y1 = box
        m = np.asarray(mm['mask'][y0:y1, x0 + c0:x1 + c0]) > 0
        return float(m.mean())
    res = dict(created_utc=H.now(), rects=ur, sheet=dict(green=sheet_share(ur['green']),
                                                          red=[sheet_share(b) for b in ur['red']]), passes=[])
    for k, d, stem in closeup_passes():
        g = zarr.open(str(d / f'{stem}_geometry.zarr' / '0'), mode='r')
        G = np.stack([np.asarray(g[i]) for i in range(3)], -1)
        valid = np.isfinite(G).all(-1)
        gr, gc = np.nonzero(valid)
        tree = cKDTree(G[valid][::2])
        dist, i = tree.query(P, distance_upper_bound=2.0, workers=16)
        hit = np.isfinite(dist)
        src = np.stack([Cc[hit] - c0, R[hit], np.ones(hit.sum())], 1)       # image x, y, 1
        dst = np.stack([gc[::2][i[hit]], gr[::2][i[hit]]], 1).astype(np.float64)
        keep = np.ones(len(src), bool)
        for _ in range(4):                                   # robust affine: drop matches > 3 x median residual
            A_, *_ = np.linalg.lstsq(src[keep], dst[keep], rcond=None)
            e = np.linalg.norm(src @ A_ - dst, axis=1)
            keep = e <= max(4.0, 3 * np.median(e[keep]))
        rep = dict(k=k, stem=stem, matched=int(hit.sum()), of=len(P), affine=A_.T.tolist(),
                   residual_px_p50=float(np.median(e[keep])), residual_px_p90=float(np.percentile(e[keep], 90)),
                   painted_px=int(valid.sum()))

        def mapped_share(box):
            x0, y0, x1, y1 = box
            corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], np.float64) @ A_
            from matplotlib.path import Path as MPath
            bx0, by0 = np.floor(corners.min(0)).astype(int)
            bx1, by1 = np.ceil(corners.max(0)).astype(int)
            bx0, by0 = max(bx0, 0), max(by0, 0)
            bx1, by1 = min(bx1, valid.shape[1]), min(by1, valid.shape[0])
            yy, xx = np.mgrid[by0:by1, bx0:bx1]
            inside = MPath(corners).contains_points(np.stack([xx.ravel() + .5, yy.ravel() + .5], 1)).reshape(yy.shape)
            v = valid[by0:by1, bx0:bx1]
            return dict(share=float(v[inside].mean()) if inside.any() else float('nan'), px=int(inside.sum()),
                        corners=corners.round(1).tolist())
        rep['green'] = mapped_share(ur['green'])
        rep['red'] = [mapped_share(b) for b in ur['red']]
        res['passes'].append(rep)
        log(f"userrects pass {k}: affine residual p50 {rep['residual_px_p50']:.1f} px; papyrus share green "
            f"{rep['green']['share']:.3f}, red {[round(r['share'], 3) for r in rep['red']]} "
            f"(sheet: green {res['sheet']['green']:.3f}, red {[round(v, 3) for v in res['sheet']['red']]})")
    (OUT / 'claim').mkdir(exist_ok=True)
    H.write(OUT / 'claim' / 'user_rects_coverage.json', res)


# -------------------------------------------------------------------------------------------------------- report
def report():
    cl = H.read(base() / 'claim' / 'claim.json')
    rec = dict(created_utc=H.now(), config=str(CFG_PATH.relative_to(ROOT)), surface=H.read(mesh_dir() / 'surface.json'),
               render=H.read(render_dir() / 'render.json'), orient=H.read(render_dir() / 'orient.json'),
               ink=H.read(ink_dir() / 'ink.json'), claim=cl)
    H.write(base() / 'claim' / 'submission_record.json', rec)
    log(f"report: claim {cl['window_xyxy_canvas']} {cl['area_image_cm2']} cm^2 image / {cl['area_surface3d_cm2']} cm^2 "
        f"3-D, {cl['letters_in_window']} letters; checks {cl['checks']}")


STAGES = dict(surface=surface, render=render, orient=orient, ink=ink, letters=letters, claim=claim, figure=figure,
              report=report, userrects=userrects, overlap=overlap)

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for name, stem, k in (('grow1', 's', 1), ('grow3', 's', 3), ('grow2', 's', None),
                              ('closeup_grow1', 'J_closeup_grow', 1), ('closeup_grow2', 'J_closeup_grow', 2),
                              ('closeup_grow2_piece', 'J_closeup_grow', None), ('w3_closeup_grow1', 'J_w3_closeup_grow', 1)):
            (t / name).mkdir()
            if k is not None:
                (t / name / f'{stem}{k}_render_report.json').write_text('{}')
        assert pass_ks(t, 'grow', 's') == [1, 3]                         # grow2 has no render report
        assert pass_ks(t, 'closeup_grow', 'J_closeup_grow') == [1, 2]    # _piece is not a pass
        assert pass_ks(t, 'w3_closeup_grow', 'J_w3_closeup_grow') == [1]
        assert pass_ks(t, 'grow', 'J_closeup_grow') == []
    # claim windows: a row near the canvas top fits no centred window -> only the clamped slide finds one
    lets = [dict(box=[100 + 40 * i, 20, 130 + 40 * i, 60], row=1) for i in range(12)]
    top = dict(row=1, x0=100, x1=560, curve=[40.0, 0.0, 0.0], letters=12)
    assert slide_window(top, lets, 200, 600, 400, 1000, clamp=False) is None
    s, win, inside = slide_window(top, lets, 200, 600, 400, 1000, clamp=True)
    assert win[1] == 0 and win[3] == 200 and s == (12, 12) and len(inside) == 12
    mid = dict(row=1, x0=100, x1=560, curve=[200.0, 0.0, 0.0], letters=12)
    lets2 = [dict(lt, box=[lt['box'][0], 180, lt['box'][2], 220]) for lt in lets]
    a = slide_window(mid, lets2, 200, 600, 400, 1000, clamp=False)
    b = slide_window(mid, lets2, 200, 600, 400, 1000, clamp=True)
    assert a is not None and a[0] == b[0] == (12, 12) and a[1] == [12, 100, 612, 300]   # first x0 >= 0: -500 + 16 * 32
    small = slide_window(top, lets, 200, 600, 150, 500, clamp=True)                 # canvas smaller than the window
    assert small is None or small[1][2] <= 500
    # square claims (2026-10-09): papyrus only in rows 60..440 of a 500-row canvas; the letters' row at y 210; a
    # 300 x 300 square must land fully on papyrus (vertical offset) and, among those, hold the most letters
    valid = np.zeros((500, 1000), bool)
    valid[60:440, :] = True
    vs = np.zeros((501, 1001))
    vs[1:, 1:] = np.cumsum(np.cumsum(valid, 0), 1)

    def cover(x0, y0, x1, y1):
        return float(vs[y1, x1] - vs[y0, x1] - vs[y1, x0] + vs[y0, x0]) / max(1, (x1 - x0) * (y1 - y0))
    row3 = dict(row=1, x0=100, x1=560, curve=[230.0, 0.0, 0.0], letters=12)
    lets3 = [dict(lt, box=[lt['box'][0], 190, lt['box'][2], 230]) for lt in lets]
    s3, w3, in3 = slide_window(row3, lets3, 300, 300, 500, 1000, clamp=False, cover=cover, dys=range(-100, 101, 32))
    assert s3[0] and cover(*w3) >= 0.98 and 54 <= w3[1] and w3[3] <= 446 and len(in3) == s3[2] > 0, (s3, w3)
    assert slide_window(mid, lets2, 200, 600, 400, 1000, clamp=False)[0] == (12, 12)   # the plain score unchanged
    # stale maps (2026-10-10): a map whose recorded model sha differs from the model registered now is found (forward
    # and reversed); a matching one, an unrecorded one and a missing file are not
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        shas = dict(A='a' * 64, B='b' * 64)
        for f in ('N_A.tif', 'N_A_reversed.tif', 'N_B.tif', 'N_C.tif'):
            (d / f).write_bytes(b'x')
        H.write(d / 'ink.json', dict(maps={'N_A.tif': dict(sha256='old'), 'N_A_reversed.tif': dict(sha256='old'),
                                           'N_B.tif': dict(sha256='b' * 64), 'N_C.tif': dict(model='C')}))
        models = [dict(tag='A', path='A'), dict(tag='B', path='B'), dict(tag='C', path='C'), dict(tag='D', path='D')]
        st = stale_maps(d, models, ['A'], 'N', lambda q: shas.get(Path(q).name, 'z' * 64))
        assert sorted(q.name for q, _, _ in st) == ['N_A.tif', 'N_A_reversed.tif'], st
        assert all(now_ == 'a' * 64 for _, _, now_ in st)
    # the bounded nearest-label search equals the exhaustive one inside the bound and skips the far labels
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(3)
    W3 = rng.uniform(0, 100, (5000, 3)).astype(np.float32)
    P = np.concatenate([rng.uniform(-40, 140, (4000, 3)), rng.uniform(2000, 3000, (20000, 3))]).astype(np.float32)
    tree = cKDTree(W3)
    full, _ = tree.query(P, k=1)
    got = nearest_within(tree, W3, P, 30.0)
    want = full[full <= 30.0]
    assert len(got) == len(want) and np.allclose(np.sort(got), np.sort(want)), (len(got), len(want))
    assert len(nearest_within(tree, W3, P[4000:], 30.0)) == 0 and len(nearest_within(tree, W3, P[:0], 30.0)) == 0
    # the reverse view: each window point's distance to the nearest near label equals the exhaustive one (in bound)
    near = nearest_points(W3, P, 30.0)
    wd = window_distances(W3, near, 30.0)
    full_w, _ = cKDTree(P).query(W3, k=1)
    inb = full_w <= 30.0
    assert np.allclose(wd[inb], full_w[inb]) and not np.isfinite(wd[~inb]).any()
    assert not np.isfinite(window_distances(W3, near[:0], 30.0)).any()
    print('fl_submission selftest: PASS')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
        raise SystemExit(0)
    if sys.argv[1:2] == ['preview']:
        # fl_submission.py preview <dest> <tag>=<model path> [...]: those models' maps of this close-up, forward and
        # reversed, into <dest>; nothing of the submission is written (fl_ship.stage_preview)
        if len(sys.argv) < 4 or any('=' not in a for a in sys.argv[3:]):
            raise SystemExit('usage: fl_submission.py preview <dest> <tag>=<model path> [...]')
        ms = [dict(tag=a.split('=', 1)[0], path=a.split('=', 1)[1]) for a in sys.argv[3:]]
        ink(sys.argv[2], ms, [m['tag'] for m in ms])
        raise SystemExit(0)
    if len(sys.argv) < 2 or any(s not in STAGES for s in sys.argv[1:]):
        raise SystemExit(f'usage: fl_submission.py {" | ".join(STAGES)} | preview <dest> <tag>=<model> ...')
    base().mkdir(parents=True, exist_ok=True)
    (base() / 'claim').mkdir(exist_ok=True)
    for s in sys.argv[1:]:
        sys.path.insert(0, str(ROOT / 'scripts'))
        from pipeline_progress import Progress
        with Progress(base() / 'progress.json').stage(s):
            STAGES[s]()
