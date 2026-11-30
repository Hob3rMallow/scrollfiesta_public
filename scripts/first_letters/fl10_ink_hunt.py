"""Ink hunt on user-picked crops of a First Letters big sheet (SCREENING ONLY: no verified letters are claimed).

The crops are sheet pixels of a bake made at origin 0, step 1 (obj_bake_raw --raster-du 1 --raster-dv 1), so a
crop is a UV window of the baked VMESH.  `vmesh_tifxyz --uv-window` exports each padded window as ONE tifxyz with
a node at every integer UV voxel (C, byte-checked); everything below reads that export and analyses it.

  render : tifxyz window -> 28-layer surface volume (scrollunwrap.ink9um.prepare_surface_volume), two variants:
           c9596 = the checkpoints' contract (8.64 um source resampled to 9.596 um in-plane and along the normal),
           n864  = native passthrough (one output pixel per sheet pixel, 1-voxel layer step).
           Normals oriented inward (recto-facing, the canonical layer order) about the box's umbilicus.
  soup   : per-seed weight soups of steps 40k/50k/60k/75k (vendor/ink9um/scripts/weight_soup.py recipe).
  job    : one (region, render, model, recipe, z window) inference on one GPU -> ink.tif + ink_reverse.tif
           + receipt.json (vendored villa koine_machines.inference.infer, pinned revision).
  sweep  : every job of the plan, two GPU queues, priority order; resumable (a job with a receipt is done).

    python/.venv/Scripts/python.exe scripts/first_letters/fl10_ink_hunt.py render|soup|sweep|plan
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]      # the repo (D:/work/vesuvius-c), or a packed annotator's folder
EXP = ROOT / 'output/ink_hunt_pherc0175a_r51_20260927'
PY = ROOT / 'python/.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
if not PY.exists():
    PY = Path(sys.executable)                   # a packed annotator run from another Python with its requirements
RUN = ROOT / 'output/first_letters_10cube_20260926/runs/PHerc0175A'
RAW = Path('G:/vesuvius/first_letters_10cube_20260926/PHerc0175A/raw.zarr')
MODELS = Path('G:/Vesuvius/first_letters_20260912/models/ink9um')
SOUP_SCRIPT = ROOT / 'vendor/ink9um/scripts/weight_soup.py'
VOXEL_UM = 8.64
CUBE = 128
sys.path.insert(0, str(ROOT / 'python/src'))

# user crops (sheet pixels x, y, w, h) and the padded windows exported around them (U0, U1, V0, V1)
REGIONS = {
    'R1': dict(crop=(120872, 0, 14104, 2570), window=(120616, 135232, 0, 2570)),
    'R2': dict(crop=(1612, 0, 8045, 1716), window=(1356, 9913, 0, 1972)),
    # the same windows snapped onto the papyrus midline (vmesh_tifxyz --snap midline, bin/vmesh_tifxyz_snap)
    'R1s': dict(crop=(120872, 0, 14104, 2570), window=(120616, 135232, 0, 2570), tifxyz='R1_snapmid'),
    'R2s': dict(crop=(1612, 0, 8045, 1716), window=(1356, 9913, 0, 1972), tifxyz='R2_snapmid'),
}
RENDERS = {
    # the frozen 09-27 screen input (fl10_ink.py): contract pitch, no hole fill
    'c9596': dict(target_voxel_um=None, fill_holes=0,
                  why='checkpoint contract: 8.64 um resampled to the 9.596 um training pitch; no hole fill'),
    # primary: thin cracks leave only ~6% of pixels a full 64-px model context unfilled; the adapter's harmonic
    # fill of ENCLOSED holes (<= 1024 px, exterior gaps untouched) restores it, as the display bake's void fill does
    'c9596f': dict(target_voxel_um=None, fill_holes=1024,
                   why='checkpoint contract pitch; enclosed holes <= 1024 px harmonically filled'),
    'n864f': dict(target_voxel_um=VOXEL_UM, fill_holes=1024,
                  why='native passthrough: sheet pixel grid, 1-voxel layer step; enclosed holes <= 1024 px filled'),
    # the 2023-24 detectors (Scroll 1 / Scroll 5 at 7.91 um): 65 layers, layer 32 on the mesh (fl10_ink_legacy.py)
    'l791f': dict(target_voxel_um=7.91, fill_holes=1024, depth=65,
                  why='legacy 7.91 um stack: 65 layers at 7.91 um in-plane and along the normal; holes <= 1024 px'),
    # the depth sweep (user 2026-09-27): the sheet grid itself, 65 layers at a 1-voxel normal step (+-32 vox,
    # layer 32 on the mesh, normals inward = recto-facing), to look just above and below the mesh surface
    'd864': dict(target_voxel_um=VOXEL_UM, fill_holes=1024, depth=65,
                 why='depth sweep: native 8.64 um sheet grid, 65 layers at 1 vox, +-32 vox about the mesh'),
}
# the fine-tune inputs (user labels 2026-09-27, painted at depths -28..+32 in the explorer): the contract render
# with its whole stack moved k voxels along the inward normal (k < 0 = outward), one per depth group the user
# painted at (fl10_ink_finetune.py)
FT_DEPTHS = (-28, -9, 4, 16, 21, 25, 32)


def ft_render(k):
    return f'c9596f_k{k:02d}' if k >= 0 else f'c9596f_km{-k:02d}'


def ft_spec(k):
    return dict(target_voxel_um=None, fill_holes=1024, offset=float(k),
                why=f'c9596f with every layer shifted {abs(k)} vox {"inward" if k >= 0 else "outward"} along the normal')


def render_spec(variant):
    """RENDERS entry, or a depth-shifted contract render named by ft_render (any depth the user paints at)."""
    if variant in RENDERS:
        return RENDERS[variant]
    m = re.fullmatch(r'c9596f_k(m?)(\d+)', variant)
    if not m:
        raise KeyError(variant)
    return ft_spec(-int(m.group(2)) if m.group(1) else int(m.group(2)))


for _k in FT_DEPTHS:
    RENDERS[ft_render(_k)] = ft_spec(_k)
LEGACY_MODELS = ('tsf_gp', 'tsf_large', 'tsf_s5', 'tsf_s5jr', 'r3d50_79')
# fraction = the per-process CUDA memory cap: uncapped, each koine job's caching allocator grew to ~30 GB and
# three jobs filled the 96 GB card while the jobs themselves are largely CPU/IO bound (disk-backed blending), so
# throughput comes from more concurrent processes, not bigger ones.
# The cards come from the MACHINE FILE (2026-10-10; docs/toolchain-port.md): configs/machine.local.json, else
# configs/machine.json -- the one place a card is named by hardware id, shared with the orchestrator, annotator.exe
# and inkaudit.exe (src/orchestrator/orch_machine.h). Without one, SPICYBOY's two cards below.
MACHINE_FILES = ('configs/machine.local.json', 'configs/machine.json')


def machine():
    """The machine file as a dict ({} without one): gpus (name, index, uuid, memory_gb, batch, fraction) and roles."""
    for rel in MACHINE_FILES:
        p = ROOT / rel
        if p.is_file():
            return json.loads(p.read_text(encoding='utf-8-sig'))
    return {}


MACHINE = machine()
GPUS = {g['name']: dict(uuid=g.get('uuid', ''), batch=int(g.get('batch', 8)), fraction=float(g.get('fraction', 0.45)),
                        index=g.get('index'))
        for g in MACHINE.get('gpus', [])}
ROLES = MACHINE.get('roles', {})


def role_uuid(role):
    """The uuid of the card a role names ('annotation': readerv2_annotate's own card; 'explain': the ink explainer's),
    or None: the role names 'any' or no listed card, so the caller pins nothing and takes what CUDA offers."""
    g = GPUS.get(ROLES.get(role, ''))
    return (g or {}).get('uuid') or None


STEPS = ('010000', '020000', '030000', '040000', '050000', '060000', '075000')
SOUP_STEPS = ('040000', '050000', '060000', '075000')
DEFAULT_START = 6  # centre 17 of 28 (koine center_crop_layer_indices); the 21-plane training window is 4..24


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(p):
    # (2026-10-28) retried like write's rename: Windows refuses to open a file for the instant another writer renames
    # onto it (PermissionError 13 under concurrent base-map jobs stamping one workspace.json)
    for attempt in range(60):
        try:
            return json.loads(Path(p).read_text(encoding='utf-8-sig'))
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.25)


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    # (2026-10-28) each writer its own temporary file and the rename retried: two base-map jobs starting together on
    # the two cards both stamp the annotator's workspace.json, and Windows refuses a rename onto a file another process
    # holds open (WinError 32: PHerc0358 gjd2r1, job 27304); a shared .tmp name let one writer's file replace the other's
    # (2026-11-06) and flushed to the disk before the rename (workspace_lock.write_text_durable): a power cut left the
    # files published in its last minute at full size and all zero bytes; the annotator's unrebuildable files keep their
    # last good generation (<name>.prev)
    if str(ROOT / 'scripts/ink') not in sys.path:
        sys.path.insert(0, str(ROOT / 'scripts/ink'))
    from workspace_lock import keeps_prev, write_text_durable
    write_text_durable(p, json.dumps(obj, indent=1, default=str), keep_prev=keeps_prev(p), retry_s=15)
    if p.parent.parent.name in ('closeups', 'explorations') and p.name in ('state.json', 'request.json', 'accept.json', 'review.json', 'progress.json'):
        import annotator_history
        annotator_history.changed(p)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


# Per-piece turns (2026-10-03, user: "make sure we also have the right flip"): a workspace region may show some boxes
# of its crop turned in place, turns = [(x0, y0, x1, y1, t)] in crop px, t = flip_lr | flip_ud | rot180, boxes
# disjoint. Each turn is its own inverse, so the same call maps the crop frame to the screen and back.
def turn_img(a, turns):
    """The image (rows and columns its first two axes) with each listed box turned in place."""
    if not turns:
        return a
    out = np.array(a, copy=True)
    for x0, y0, x1, y1, t in turns:
        if not (0 <= x0 < x1 <= a.shape[1] and 0 <= y0 < y1 <= a.shape[0]):
            raise ValueError(f'turn box {(x0, y0, x1, y1)} is not inside the {a.shape[1]} x {a.shape[0]} image')
        blk = a[y0:y1, x0:x1]
        if t in ('flip_lr', 'rot180'):
            blk = blk[:, ::-1]
        if t in ('flip_ud', 'rot180'):
            blk = blk[::-1]
        out[y0:y1, x0:x1] = blk
    return out


def turn_idx(xs, ys, turns):
    """Integer pixel indices (arrays, broadcast) on the screen <-> in the crop frame."""
    X, Y = (np.array(v, dtype=np.int64, copy=True) for v in np.broadcast_arrays(xs, ys))
    if turns:
        X0, Y0 = X.copy(), Y.copy()
        for x0, y0, x1, y1, t in turns:
            m = (X0 >= x0) & (X0 < x1) & (Y0 >= y0) & (Y0 < y1)
            if t in ('flip_lr', 'rot180'):
                X[m] = x0 + x1 - 1 - X0[m]
            if t in ('flip_ud', 'rot180'):
                Y[m] = y0 + y1 - 1 - Y0[m]
    return X, Y


HECATE = Path('G:/Vesuvius/first_letters_20260912/models/hecate')


def models():
    """model id -> checkpoint path: the 14 released ink_9um checkpoints, the two per-seed soups, and Hecate
    (scrollprize/hecate 9.6 um: 16x64x64 patches, needs 9.6 um sampling in-plane AND along the normal)."""
    out = OrderedDict()
    for seed in (42, 43):
        for step in STEPS:
            out[f's{seed}_{int(step) // 1000}k'] = MODELS / f'seed{seed}' / f'step-{step}.pth'
    for seed in (42, 43):
        out[f's{seed}_soupA4'] = MODELS / 'soups' / f'seed{seed}_A4_40-75k.pth'
    out['hecate96'] = HECATE / 'hecate_9.6um.pth'
    import fl10_ink_legacy as legacy
    for m in LEGACY_MODELS:
        out[m] = legacy.LEGACY / legacy.MODELS[m]['dir'] / legacy.MODELS[m]['file']
    return out


def tifxyz_root(region):
    return EXP / 'tifxyz' / REGIONS[region].get('tifxyz', region)


def tifxyz_dir(region):
    root = tifxyz_root(region)
    return root / read(root / 'tifxyz_index.json')['pieces'][0]['dir']


def render_dir(region, variant):
    return EXP / 'render' / f'{region}_{variant}'


# ----------------------------------------------------------------------------------------------- render
class CachedRawSource:
    """Original-byte L0 chunks (uncompressed 128^3 uint8, '/'-separated) of the local RAW mirror, LRU-cached."""
    dtype = np.dtype('uint8')

    def __init__(self, zarr_root: Path, voxel_um: float, cache_chunks: int = 1200):
        self.l0 = zarr_root / '0'
        self.voxel_size_um = voxel_um
        self.description = dict(kind='local_original_byte_L0_mirror', path=str(self.l0))
        self.cache: OrderedDict = OrderedDict()
        self.limit = cache_chunks

    def chunk(self, key):
        c = self.cache.pop(key, None)
        if c is None:
            p = self.l0 / f'{key[0]}/{key[1]}/{key[2]}'
            c = np.fromfile(p, np.uint8).reshape(CUBE, CUBE, CUBE) if min(key) >= 0 and p.exists() else False
        self.cache[key] = c
        while len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return c

    def read_bbox(self, lower, upper):
        from scrollunwrap.ink9um import VolumeRead
        lo = np.asarray(lower, int)
        hi = np.asarray(upper, int)
        shape = tuple(int(v) for v in hi - lo)
        if np.prod(shape) > 1024 ** 3:
            raise ValueError('Unexpectedly large CT request')
        data = np.zeros(shape, np.uint8)
        avail = np.zeros(shape, bool)
        for cz in range(lo[0] // CUBE, (hi[0] - 1) // CUBE + 1):
            for cy in range(lo[1] // CUBE, (hi[1] - 1) // CUBE + 1):
                for cx in range(lo[2] // CUBE, (hi[2] - 1) // CUBE + 1):
                    c = self.chunk((cz, cy, cx))
                    if c is False:
                        continue
                    o = np.array([cz, cy, cx]) * CUBE
                    a = np.maximum(lo, o)
                    b = np.minimum(hi, o + CUBE)
                    src = tuple(slice(a[i] - o[i], b[i] - o[i]) for i in range(3))
                    dst = tuple(slice(a[i] - lo[i], b[i] - lo[i]) for i in range(3))
                    data[dst] = c[src]
                    avail[dst] = True
        return VolumeRead(data, avail, lo)


def axis_rows():
    rows = []
    for line in (RUN / 'axis.csv').read_text().splitlines():
        if line and line[0].isdigit():
            rows.append([float(v) for v in line.split(',')])
    return np.asarray(rows)  # z, y, x


def axis_yx_at(z):
    a = axis_rows()
    return float(np.interp(z, a[:, 0], a[:, 1])), float(np.interp(z, a[:, 0], a[:, 2]))


def orientation_census(tdir):
    """Per-node authored normal (cross(d/du, d/dv) in zyx, as the renderer forms it) against the per-z radial
    direction: how consistently does this window's authored normal point outward?"""
    import tifffile
    x, y, z = (tifffile.imread(tdir / f'{a}.tif').astype(np.float32) for a in 'xyz')
    m = tifffile.imread(tdir / 'mask.tif') > 0
    p = np.stack((z, y, x), -1)
    du = p[1:-1, 2:] - p[1:-1, :-2]
    dv = p[2:, 1:-1] - p[:-2, 1:-1]
    ok = m[1:-1, 2:] & m[1:-1, :-2] & m[2:, 1:-1] & m[:-2, 1:-1] & m[1:-1, 1:-1]
    n = np.cross(du, dv)[ok]
    q = p[1:-1, 1:-1][ok]
    a = axis_rows()
    ay = np.interp(q[:, 0], a[:, 0], a[:, 1])
    ax = np.interp(q[:, 0], a[:, 0], a[:, 2])
    radial = np.stack((np.zeros_like(ay), q[:, 1] - ay, q[:, 2] - ax), -1)
    dot = np.sum(n * radial, -1) / (np.linalg.norm(n, axis=-1) * np.linalg.norm(radial, axis=-1) + 1e-12)
    return dict(nodes=int(ok.sum()), outward_fraction=float(np.mean(dot > 0)),
                abs_cos_quantiles=[float(v) for v in np.quantile(np.abs(dot), (0.1, 0.5, 0.9))],
                median_z=float(np.median(q[:, 0])))


def cmd_render(args):
    from scrollunwrap.ink9um import prepare_surface_volume
    for region in args.regions:
        tdir = tifxyz_dir(region)
        census_path = EXP / 'render' / f'{region}_orientation.json'
        if census_path.exists():
            census = read(census_path)
        else:
            census = orientation_census(tdir)
            write(census_path, census)
        print(f'[{region}] authored normals outward on {100 * census["outward_fraction"]:.2f}% of '
              f'{census["nodes"]} nodes; |cos| p10/50/90 {census["abs_cos_quantiles"]}', flush=True)
        axis_yx = axis_yx_at(census['median_z'])
        for variant in args.variants:
            spec = render_spec(variant)
            if spec.get('depth', 28) != 28:
                import fl10_ink_legacy as legacy
                legacy.render(region, variant)
                continue
            out = render_dir(region, variant)
            receipt = out / 'surface_receipt.json'
            if receipt.exists():
                print(f'[{region} {variant}] rendered already', flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            prepared = prepare_surface_volume(
                tifxyz_dir=tdir, source=CachedRawSource(RAW, VOXEL_UM), output_zarr=out / 'surface.zarr',
                source_voxel_um=VOXEL_UM, target_voxel_um=spec['target_voxel_um'],
                normal_orientation='inward', axis_yx=axis_yx, fill_holes=spec['fill_holes'],
                candidate_id=f'pherc0175a_r51_{region}_{variant}', inference_stride=64,
                normal_offset_voxels=spec.get('offset', 0.0))
            write(receipt, dict(region=region, variant=variant, why=spec['why'], tifxyz=str(tdir),
                                crop=REGIONS[region]['crop'], window=REGIONS[region]['window'], axis_yx=axis_yx,
                                orientation_census=census, prepare=prepared, surface_zarr=str(out / 'surface.zarr'),
                                seconds=round(time.time() - t0, 1), created_utc=now(), screening_only=True))
            print(f'[{region} {variant}] rendered in {time.time() - t0:.0f} s: shape {prepared["shape_dyx"]}, '
                  f'complete {prepared["complete_pixels"]}, model context {prepared["model_context_pixels"]}, '
                  f'orientation {prepared["normal_orientation"]}', flush=True)


# ------------------------------------------------------------------------------------------------- soup
def cmd_soup(args):
    for seed in (42, 43):
        out = MODELS / 'soups' / f'seed{seed}_A4_40-75k.pth'
        if out.exists():
            print(f'{out} present', flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        ins = [str(MODELS / f'seed{seed}' / f'step-{s}.pth') for s in SOUP_STEPS]
        subprocess.run([str(PY), str(SOUP_SCRIPT), '--diag', *ins], check=True)
        subprocess.run([str(PY), str(SOUP_SCRIPT), '-o', str(out), *ins], check=True)
        write(out.with_suffix('.json'), dict(inputs={p: sha256(p) for p in ins}, sha256=sha256(out),
                                             recipe='vendor/ink9um weight_soup.py: float64 mean of steps 40k-75k',
                                             created_utc=now()))
        print(f'{out}: {sha256(out)}', flush=True)


# -------------------------------------------------------------------------------------------------- jobs
def job_id(j):
    w = '' if j['start'] == DEFAULT_START else f'_z{j["start"]:02d}'
    return f'{j["region"]}_{j["render"]}_{j["model"]}_{j["recipe"]}{w}'


def job_dir(j):
    return EXP / 'ink' / j['region'] / j['render'] / j['model'] / (j['recipe'] + ('' if j['start'] == DEFAULT_START
                                                                                 else f'_z{j["start"]:02d}'))


def plan():
    """Every job, in priority order (the frozen screen recipe first, then breadth, then sweeps)."""
    ms = list(models())
    jobs = []

    def add(model, recipe, render='c9596f', start=DEFAULT_START, regions=('R1', 'R2')):
        for region in regions:
            jobs.append(dict(region=region, render=render, model=model, recipe=recipe, start=start))

    key = ('s42_75k', 's43_75k', 's42_soupA4', 's43_soupA4')
    ink9 = [m for m in ms if m != 'hecate96' and m not in LEGACY_MODELS]
    add('hecate96', 'hecate')                          # scrollprize/hecate 9.6 um, both depth directions
    for m in ('s42_75k', 's43_75k'):
        add(m, 'official')                             # tutorial5 / Substack walkthrough: overlap .5, hann, no TTA
    for m in key:
        add(m, 'tta')                                  # frozen ink_tta_v1 recipe (+ the two per-seed soups)
    for m in ('s42_75k', 's43_75k'):
        add(m, 'official', render='n864f')             # ... the walkthrough renders at the scan's own spacing
    add('hecate96', 'hecate', render='c9596')
    for m in ('s42_75k', 's43_75k'):
        add(m, 'tta', render='c9596')                  # frozen screen recipe on its unfilled input
    for m in ink9:
        if m not in key:
            add(m, 'tta')                              # every released step, both seeds
    for m in ink9:
        if m not in ('s42_75k', 's43_75k'):
            add(m, 'official')
    for m in ink9:
        add(m, 'bench')                                # the replication bench: stride 96, gaussian, no TTA
    for m in key:
        add(m, 'tta', render='n864f')                  # native 8.64 um passthrough render
    for start in (4, 8, 5, 7, 2, 10):                  # z windows: the five 17-of-21 positions, then +-4 layers
        for m in key:
            add(m, 'tta', start=start)
    for m in LEGACY_MODELS:
        add(m, 'legacy', render='l791f')               # 2023-24 Scroll 1 / Scroll 5 detectors (fl10_ink_legacy.py)
    return jobs


def inference_args(j, gpu):
    r = render_dir(j['region'], j['render'])
    rec = read(r / 'surface_receipt.json')
    out = job_dir(j)
    a = [rec['surface_zarr'], str(models()[j['model']]), str(out / 'ink.tif'),
         '--mask-path', rec['prepare']['output_inference_mask'], '--direction', 'both',
         '--layer-start', str(j['start']), '--layer-end', str(j['start'] + 17),
         '--batch-size', str(GPUS[gpu]['batch']), '--num-workers', '0', '--no-compile', '--gpus', '0']
    if j['recipe'] == 'tta':
        a += ['--overlap', '.5', '--blend-mode', 'hann', '--tta-mirror', '--tta-batch-size', '4']
    elif j['recipe'] == 'official':
        a += ['--overlap', '.5', '--blend-mode', 'hann']
    elif j['recipe'] == 'bench':
        a += ['--stride', '96', '--blend-mode', 'gaussian']
    else:
        raise ValueError(j['recipe'])
    return a


def hecate_commands(j, gpu):
    """hecate.py as released: central 16 planes, half-patch XY overlap, floored Hann blend, PNG = 255 p.  The
    render spacing is 9.596 um in-plane and along the normal (within the script's 2% check of 9.6)."""
    rec = read(render_dir(j['region'], j['render']) / 'surface_receipt.json')
    if RENDERS[j['render']]['target_voxel_um'] is not None:
        raise ValueError('Hecate 9.6 um needs the 9.596 um contract render')
    out = job_dir(j)
    base = [str(PY), str(HECATE / 'hecate.py'), '--checkpoint', str(models()[j['model']]), '--input',
            rec['surface_zarr'], '--spacing-um', '9.596', '--device', 'cuda', '--precision', 'bf16',
            '--batch-size', str(GPUS[gpu]['batch'])]   # 4x OOMed under the per-job memory cap
    return [base + ['--output', str(out / 'ink.png')], base + ['--output', str(out / 'ink_reverse.png'), '--reverse']]


def run_job(j, gpu):
    out = job_dir(j)
    receipt = out / 'receipt.json'
    if receipt.exists() and read(receipt).get('exit_code') == 0:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPUS[gpu]['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONPATH=str(ROOT / 'python/src'), OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1',
               TMP=str(out), TEMP=str(out), TMPDIR=str(out), FL10_GPU_FRACTION=str(GPUS[gpu]['fraction']))
    cap = ('import os, sys, torch; torch.cuda.set_per_process_memory_fraction('
           'float(os.environ["FL10_GPU_FRACTION"]), 0); ')
    if j['recipe'] == 'hecate':
        commands = [[c[0], '-c', cap + 'import runpy; sys.argv = sys.argv[1:]; '
                     'runpy.run_path(sys.argv[0], run_name="__main__")', *c[1:]] for c in hecate_commands(j, gpu)]
    elif j['recipe'] == 'legacy':
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'python/src'), str(EXP / 'pydeps')])
        b = GPUS[gpu]['batch']
        commands = [[str(PY), str(Path(__file__).resolve().parent / 'fl10_ink_legacy.py'), 'infer', j['region'],
                     j['model'], str(out), str(max(2, b // 2) if j['model'] == 'r3d50_79' else 16 * b)]]
    else:
        code = (cap + 'from scrollunwrap.ink9um import run_vendored_inference; '
                'sys.exit(run_vendored_inference(sys.argv[1:]))')
        commands = [[str(PY), '-c', code, *inference_args(j, gpu)]]
    t0 = time.time()
    rc = 0
    with (out / 'inference.log').open('w') as log:
        for cmd in commands:
            log.write(' '.join(cmd) + '\n')
            log.flush()
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).returncode
            if rc:
                break
    args = commands
    ckpt = models()[j['model']]
    write(receipt, dict(job=job_id(j), **j, gpu=gpu, gpu_uuid=GPUS[gpu]['uuid'], exit_code=rc,
                        seconds=round(time.time() - t0, 1), checkpoint=str(ckpt), checkpoint_sha256=sha256(ckpt),
                        commands=args, outputs=[str(p) for p in sorted(out.glob('ink*.*')) if p.suffix in ('.tif', '.png')],
                        finished_utc=now(), screening_only=True, verified_letters=0))
    return rc


def cmd_sweep(args):
    jobs = [j for j in plan() if j['region'] in args.regions and (not args.recipes or j['recipe'] in args.recipes)]
    pending = [j for j in jobs if not ((job_dir(j) / 'receipt.json').exists()
                                       and read(job_dir(j) / 'receipt.json').get('exit_code') == 0)]
    print(f'{len(jobs)} jobs, {len(pending)} pending on {args.gpus}', flush=True)
    lock = threading.Lock()
    log = EXP / 'logs' / 'sweep_progress.log'

    def ready(j):
        return (render_dir(j['region'], j['render']) / 'surface_receipt.json').exists() and models()[j['model']].exists()

    def worker(gpu):
        while True:
            with lock:
                if not pending:
                    return
                j = next((k for k in pending if ready(k)), None)
                if j is not None:
                    pending.remove(j)
            if j is None:  # every remaining job waits for a render still in progress
                time.sleep(20)
                continue
            t0 = time.time()
            rc = run_job(j, gpu)
            line = f'{now()} {gpu} {job_id(j)} exit {rc} {time.time() - t0:.0f}s'
            with lock, log.open('a') as f:
                f.write(line + '\n')
            print(line, flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def cmd_plan(args):
    for j in plan():
        done = (job_dir(j) / 'receipt.json').exists()
        print(('done ' if done else '     ') + job_id(j))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('render')
    r.add_argument('--regions', nargs='+', default=list(REGIONS))
    r.add_argument('--variants', nargs='+', default=list(RENDERS))
    sub.add_parser('soup')
    s = sub.add_parser('sweep')
    s.add_argument('--regions', nargs='+', default=['R1', 'R2'])
    s.add_argument('--gpus', nargs='+', default=list(GPUS))
    s.add_argument('--recipes', nargs='+', default=None, help='only these recipes (e.g. legacy)')
    sub.add_parser('plan')
    a = ap.parse_args()
    return dict(render=cmd_render, soup=cmd_soup, sweep=cmd_sweep, plan=cmd_plan)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main() or 0)
