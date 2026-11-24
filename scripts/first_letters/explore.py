"""Persistent annotator exploration. Geometry is made by the native tools, never by Python.

Every operation produces an immutable revision and runs as an orchestrator DAG. Packs are
published separately from activation: the annotator flushes strokes before transferring labels.
Use --workspace for isolated tests. No command changes the legacy close-up configuration.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
import struct
from functools import lru_cache

import numpy as np
import tifffile
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/ink'))
import readerv2_annotate as A
import closeup_splice as CU
import fragment_turn as FT
import label_port as LP
from workspace_lock import locked as lock, geometry_identity, write_json_atomic
from closeup_render import render_closeup
import annotator_artifacts as artifacts
sys.path.insert(0, str(ROOT / 'scripts'))
from pipeline_progress import Progress, report, run_logged
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names
import explore_fibers as fibers
import explore_repair as repair

PY = TE.venv_python()
ME = Path(__file__).resolve()
Image.MAX_IMAGE_PIXELS = None


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    write_json_atomic(path, value, allow_nan=False)


def local_repair_settings(job):
    """A bounded local acquisition has its own volume, not the parent's z-window indices."""
    job = dict(job)
    job.pop('fixer_windows', None)
    job.pop('fixer_windows_why', None)
    # Acquisition is limited to 512 cubes (12 GiB at the fixer's 12 bytes/voxel).
    job.update(fixer_threads=8, fixer_max_work_gib=20)
    return job


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def absolute(path):
    return (ROOT / path).resolve()


def signature(path):
    p = Path(path)
    s = p.stat()
    return [str(p.resolve()), s.st_size, s.st_mtime_ns]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def bounds(points, halo=0):
    points = np.asarray(points)
    points = points[np.isfinite(points).all(1)]
    if not len(points):
        raise ValueError('Selection contains no mapped surface. Select papyrus or a supported edge.')
    return np.stack([points.min(0) - halo, points.max(0) + halo], 1).ravel().tolist()


def raster_world_bounds(xyz, valid):
    """Exact bounds without copying every valid point of a full line at once."""
    lo,hi = np.full(3,np.inf),np.full(3,-np.inf)
    for y in range(0,len(valid),128):
        points = xyz[y:y+128][valid[y:y+128]][:,::-1]
        points = points[np.isfinite(points).all(1)]
        if len(points):
            lo=np.minimum(lo,points.min(0));hi=np.maximum(hi,points.max(0))
    return bounds(np.stack([lo,hi]))


def meets(a, b):
    return all(a[2*k] <= b[2*k+1] and b[2*k] <= a[2*k+1] for k in range(3))


def mesh_bounds(path):
    """Read-only index of native mesh extents with bounded working memory."""
    with Path(path).open('rb') as stream:
        magic,version,endian,flags,header,nv,nf,vo,uo,fo = struct.unpack('<8sIIIIQQQQQ',stream.read(64))
    if magic != b'VESMESH1' or version != 1 or endian != 0x01020304 or header != 64 or nv == 0:
        raise ValueError(f'Invalid native mesh: {path}')
    v = np.memmap(path,mode='r',dtype='<f4',offset=vo,shape=(nv,3))
    low,high = np.full(3,np.inf),np.full(3,-np.inf)
    for first in range(0,nv,1000000):
        block=v[first:first+1000000]
        low=np.minimum(low,np.nanmin(block,axis=0)); high=np.maximum(high,np.nanmax(block,axis=0))
    return np.stack([low,high],1).ravel().tolist()


def acquisition_bounds(layout):
    """Native assemblies retain world coordinates inside their acquisition's raw context.

    Use that conservative envelope for discovery; the native connection pass filters individual
    faces exactly. Scanning a 28-GB assembly to rediscover this envelope delays the first request.
    Standalone surfaces without an acquisition receipt still get an exact vertex bounds scan.
    """
    for folder in (Path(layout),*Path(layout).parents):
        path=folder/'region.json'
        if path.exists():
            report=read(path)
            if report.get('raw_context_l0_zyx') and report.get('raw_zarr'):
                return report['raw_context_l0_zyx'],signature(path)
    return None,None


def cube_box(box, shape):
    """Acquire real context for the fixer's minimum 3 x 3 x 3 contiguous prediction grid."""
    out = []
    for k in range(3):
        limit = math.floor(shape[k] / 128) * 128
        lo = max(128, math.floor(box[2*k] / 128) * 128)
        hi = min(limit, math.ceil(box[2*k+1] / 128) * 128)
        if hi <= lo:
            raise ValueError('Requested extension is outside the usable scan boundary.')
        if limit - 128 < 384:
            raise ValueError('The scan has too little real context for a 3-cube repair grid.')
        if hi - lo < 384:
            lo = min(limit-384, max(128, math.floor(((lo+hi)/2-192)/128)*128))
            hi = lo + 384
        out += [lo, hi]
    return out


def grow_rect(rect, direction, mm, voxel_um):
    if direction not in ('left', 'right', 'up', 'down', 'all') or not 0 < mm <= 20 or voxel_um <= 0:
        raise ValueError('Growth needs a direction, 0 < distance <= 20 mm, and a known voxel size.')
    d = mm * 1000 / voxel_um
    x0, y0, x1, y1 = map(float, rect)
    return [x0 - (d if direction in ('left', 'all') else 0),
            y0 - (d if direction in ('up', 'all') else 0),
            x1 + (d if direction in ('right', 'all') else 0),
            y1 + (d if direction in ('down', 'all') else 0)]


def extension_points(xyz, valid, rect, target):
    """Short, local tangent estimates along each selected edge (xyz order). No global plane fit."""
    h, w = valid.shape
    x0, y0, x1, y1 = rect
    rr, cc = np.nonzero(valid[::8, ::8])
    rr, cc = rr * 8, cc * 8
    take = (cc >= x0) & (cc < x1) & (rr >= y0) & (rr < y1)
    rr, cc = rr[take], cc[take]
    if not len(rr):
        raise ValueError('Selection contains no supported surface.')
    pts = []
    for axis, sign, delta in ((1, -1, x0-target[0]), (1, 1, target[2]-x1),
                              (0, -1, y0-target[1]), (0, 1, target[3]-y1)):
        if delta <= 0:
            continue
        along, across = (cc, rr) if axis == 1 else (rr, cc)
        for band in np.unique(across // 64):
            inds = np.flatnonzero(across // 64 == band)
            ii = inds[np.argmin(along[inds]) if sign < 0 else np.argmax(along[inds])]
            r, c = int(rr[ii]), int(cc[ii])
            r2, c2 = (r-sign*8, c) if axis == 0 else (r, c-sign*8)
            if 0 <= r2 < h and 0 <= c2 < w and valid[r2, c2]:
                tangent = (xyz[r, c] - xyz[r2, c2]) / 8
                length = np.linalg.norm(tangent)
                if 0.5 < length < 2:
                    pts.append(np.array([xyz[r2,c2], xyz[r,c], xyz[r,c] + tangent*delta]))
    if not pts and target != list(rect):
        raise ValueError('No reliable tangent at this edge. Select a wider patch of supported papyrus.')
    return np.concatenate(pts) if pts else xyz[rr,cc]


@lru_cache(maxsize=3)
def load_xyz(segment):
    x = np.stack([tifffile.imread(Path(segment) / (k + '.tif')) for k in ('x', 'y', 'z')], -1)
    ok = np.isfinite(x).all(-1) & (x >= 0).all(-1)
    x[~ok] = np.nan
    return x, ok


@lru_cache(maxsize=3)
def sheet_reader(ws, name):
    return LP.Sheet(ws, name)


@lru_cache(maxsize=3)
def segment_planes(segment):
    """The x / y / z planes of a tifxyz segment: memory maps when plain, else lazy views over their compressed
    strips (scripts/tif_view.py; 2026-10-21: packed block exports -- decoding whole 1.2 GB planes into this cache
    was the old fallback)."""
    import tif_view
    return [tif_view.open_view(Path(segment) / (axis + '.tif')) for axis in 'xyz']


def frames_for_region(ws, reg, rr, cc, *, sheet=None, planes=None):
    segment = (reg.get('exploration') or {}).get('segment') or (reg.get('pipeline_preview') or {}).get('segment')
    if segment:
        planes = segment_planes(segment) if planes is None else planes
        h,w = planes[0].shape
        ok = (rr >= 0) & (cc >= 0) & (rr+1 < h) & (cc+1 < w)
        r,c = np.clip(rr,0,h-2),np.clip(cc,0,w-2)
        corners = []
        for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
            p = np.stack([a[r+dy,c+dx] for a in planes],1).astype(np.float64)
            p[~np.isfinite(p).all(1) | (p<0).any(1)] = np.nan
            corners.append(p)
        P,n = LP.bilinear_frame(*corners)
        P[~ok],n[~ok] = np.nan,np.nan
        return P,n
    # Appended close-ups are included in Sheet's block ledger; do not discard those fragments. A turned fragment
    # (chart_turn.py) maps its crop through its turn, as every crop <-> sheet mapping does (2026-10-28: this took
    # the crop offset as is, so a whole-line close-up stage read a turned piece's papyrus at the wrong sheet cells).
    uu, vv = np.full(len(cc), -1, np.int64), np.full(len(rr), -1, np.int64)
    for f in reg['fragments']:
        x0, y0, x1, y1 = f['crop']
        mask = (cc >= x0) & (cc < x1) & (rr >= y0) & (rr < y1) & (uu < 0)
        uu[mask], vv[mask] = FT.crop_to_source(f, cc[mask], rr[mask])
    sheet = sheet_reader(str(ws), reg['sheet']) if sheet is None else sheet
    return sheet.cells(vv, sheet.node_col(uu))


def correspondence(P, n, Q, m, tree=None):
    """Verified nearest surface with explicit ambiguity abstention. xyz throughout."""
    result = np.full(len(P), -1, np.int64)
    good = np.isfinite(P).all(1) & np.isfinite(n).all(1)
    if not len(Q) or not good.any():
        return result
    dist, ix = (tree if tree is not None else cKDTree(Q)).query(P[good], k=min(8, len(Q)), distance_upper_bound=LP.REACH)
    if dist.ndim == 1:
        dist, ix = dist[:, None], ix[:, None]
    safe = np.minimum(ix, len(Q)-1)
    accepted = np.zeros(ix.shape, bool)
    cost = np.full(ix.shape, np.inf)
    for j in range(ix.shape[1]):
        agree, h, t, cs = LP.agree(P[good], n[good], Q[safe[:, j]], m[safe[:, j]])
        accepted[:, j] = agree & np.isfinite(dist[:, j])
        cost[:, j] = np.where(accepted[:, j], np.abs(h) + t, np.inf)
    best = np.argmin(cost, axis=1)
    row = np.arange(len(best))
    chosen = safe[row, best]
    valid = np.isfinite(cost[row, best])
    # Neighboring raster cells may agree; two materially different surfaces may not.
    for j in range(ix.shape[1]):
        separation = np.abs(np.einsum('ij,ij->i', Q[safe[:, j]]-Q[chosen], m[chosen]))
        valid &= ~(accepted[:, j] & (separation > 1.5))
    result[np.flatnonzero(good)[valid]] = chosen[valid]
    return result


class Explorer:
    def __init__(self, workspace):
        self.ws = Path(workspace).resolve()
        self.home = self.ws / 'explorations'

    def directory(self, sid):
        if not sid.startswith('ex') or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in sid):
            raise ValueError('Invalid exploration id')
        return self.home / sid

    def state(self, sid, **changes):
        p = self.directory(sid) / 'state.json'
        if changes:
            with lock(p.with_suffix('.lock')):
                s = read(p)
                s.update(changes, updated_utc=now()); write(p, s)
        else:
            s = read(p)
        return s

    def revision(self, sid, rev):
        if int(rev) < 1:
            raise ValueError('Invalid revision')
        return self.directory(sid) / f'r{int(rev):04d}'

    def region(self, name):
        spec = read(self.ws / 'workspace.json')
        r = next((r for r in spec['regions'] if r['name'] == name), None)
        if r is None:
            raise ValueError(f'Region {name} has been retired; reopen its current replacement.')
        reg = dict(r, **read(self.ws / r['dir'] / 'region.json'))
        if r.get('exploration'):
            reg['exploration'] = r['exploration']
        return reg

    def request(self, line, rect=None, closeup=None, force=False):
        reg = self.region(line)
        if reg.get('exploration') and not force:
            return reg['exploration']['id']
        source_session = self.state(reg['exploration']['id']) if reg.get('exploration') else None
        from_closeup = closeup or (reg.get('preview') or {}).get('id')
        sheet = CU.H.read(CU.cdir(from_closeup)/'request.json')['sheet'] if from_closeup else reg['sheet']
        ctx = source_session['context'] if source_session else CU.sheet_entry(A.config(), sheet)['closeup']
        ctx = json.loads(json.dumps(ctx))
        ctx['render'] = dict(ctx.get('render', CU.DEFAULT_RENDER), threads=16)
        if not closeup:
            closeup = (reg.get('preview') or {}).get('id')
        rect = list(map(int, rect or [0, 0, reg['width'], reg['height']]))
        rect = [max(0, rect[0]), max(0, rect[1]), min(reg['width'], rect[2]), min(reg['height'], rect[3])]
        if rect[2]-rect[0] < 16 or rect[3]-rect[1] < 16:
            raise ValueError('Select at least 16 x 16 pixels of papyrus.')
        valid = np.asarray(Image.open(self.ws / reg['dir'] / 'valid.png')) > 0
        if (not closeup and not source_session and reg.get('page_box') is not None
                and rect == [0, 0, reg['width'], reg['height']]
                and any(f.get('closeup') for f in reg.get('fragments', []))):
            reg, valid = CU.original_region(line)
        seed, shares = CU.box_on_sheet(reg.get('fragments', []), rect, valid)
        seed = CU.seed_on_layout(reg, seed)
        # A selection on an accepted patch should start from that patch's whole surface.
        if not closeup:
            patches = [f for f in reg.get('fragments', []) if f.get('closeup') and
                       f['crop'][0] < rect[2] and f['crop'][2] > rect[0] and
                       f['crop'][1] < rect[3] and f['crop'][3] > rect[1]]
            if patches:
                def covered(f):
                    x0,y0,x1,y1 = f['crop']
                    return int(valid[max(y0,rect[1]):min(y1,rect[3]), max(x0,rect[0]):min(x1,rect[2])].sum())
                patch = max(patches, key=covered)
                if covered(patch) >= 0.5*valid[rect[1]:rect[3],rect[0]:rect[2]].sum():
                    closeup = patch['closeup']
        source = None
        reuse = None
        waiting = []
        if source_session:
            old_pack = read(self.revision(source_session['id'], reg['exploration']['revision']) / 'pack.json')
            source = old_pack['surface']
            seed = [0, 0, 1, 1]
        if closeup:
            area = CU.best_area(closeup)
            summary_path = CU.OUT / area / f'{area}_closeup_summary.json'
            if summary_path.exists():
                source, reuse = self.closeup_seed(closeup, ctx)
            else:
                # The UI can select a close-up while its surface is still being
                # made. Wait through the DAG instead of failing on a missing file.
                current = CU.state(closeup)
                for step in ('closeup', 'render', 'ink'):
                    jid = current.get('jobs', {}).get(step)
                    if not jid:
                        continue
                    job = self.api('GET', f'/api/jobs/{jid}')
                    job = job.get('job', job)
                    if job.get('state') in ('failed', 'blocked', 'cancelled'):
                        raise ValueError(f'Close-up {closeup} needs Retry/resume before Explore can use it.')
                    if job.get('state') != 'succeeded':
                        waiting.append(jid)
                if not waiting:
                    raise ValueError(f'Close-up {closeup} has no completed surface or running job. Retry/resume it first.')
            seed = [0, 0, 1, 1]
        if seed is None:
            raise ValueError('This selection has no mapped papyrus; select a piece or an existing close-up.')
        sid = 'ex' + uuid.uuid4().hex[:16]
        bindir = self.directory(sid)/'bin'; bindir.mkdir(parents=True)
        for tool in ('ink_closeup', 'vmesh_tifxyz'):
            dest = bindir/TE.exe(tool)
            shutil.copy2(ctx['tools'][tool], dest)
            ctx['tools'][tool] = str(dest)
        ctx['tool_identity'] = {k: CU.H.sha256(absolute(v)) for k,v in ctx['tools'].items()}
        ctx['model_identity'] = CU.H.sha256(absolute(ctx['model']['path']))
        write(self.directory(sid) / 'state.json', dict(schema='annotator-exploration-v1', id=sid,
              line=line, rect=rect, sheet=reg['sheet'], scroll=reg['scroll'], context=ctx,
              seed_box=seed, seed_source=source, seed_render=reuse, source_region=reg,
              seed_closeup=closeup, seed_dependencies=waiting,
              created_utc=now(), active=0, ready=0,
              next_revision=1, revisions=[], status='new', jobs={}))
        self.new_revision(sid, 'seed')
        return sid

    def closeup_seed(self, cid, ctx):
        area = CU.best_area(cid)
        summary = read(CU.OUT/area/f'{area}_closeup_summary.json')
        source = str(Path(summary['final_dir'])/summary['final_stem'])
        reuse = None
        try:
            sc, sub, name, _ = CU.closeup_outputs(cid)
            tag = ctx['model']['tag']; mp = sub/'ink'/f'{name}_{tag}.tif'
            rec = read(sub/'ink/ink.json')['maps'].get(mp.name, {})
            meta = read(sub/'mesh'/(name+'_p000')/'meta.json')
            volume = sc['volume']; settings = sc['render']; wanted = ctx.get('render', CU.DEFAULT_RENDER)
            same_volume = (absolute(volume['raw_local']) == absolute(ctx['raw'])
                           and float(volume['voxel_um']) == float(ctx['voxel_um'])
                           and volume.get('volume_id') == ctx.get('volume_id'))
            same_sampling = all(settings.get(k) == wanted.get(k) for k in
                                ('num_slices','slice_step','flip_normals','ct_composite'))
            if (same_volume and same_sampling and (sub/'render/orient.json').exists() and mp.exists()
                    and rec.get('sha256') == CU.H.sha256(absolute(ctx['model']['path']))
                    and len(meta.get('scale', [])) == 2 and all(abs(v-1) < 1e-7 for v in meta['scale'])):
                reuse = dict(sub=str(sub), name=name, segment=str(sub/'mesh'/(name+'_p000')),
                             model_identity=rec['sha256'])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return source, reuse

    def new_revision(self, sid, operation, direction='all', mm=2, rect=None, parent=None, target=None):
        with lock(self.directory(sid) / 'session.lock'):
            s = self.state(sid)
            if s.get('discarded'):
                raise ValueError('This canvas was removed. Create a new canvas from the source line.')
            if s['status'] in ('queued', 'running'):
                raise ValueError('This exploration already has work in progress.')
            if operation != 'seed' and not s['active']:
                raise ValueError('Open the first preview before changing its geometry.')
            if parent is not None and parent != s['active']:
                raise ValueError('The viewed revision is no longer active. Reopen the active canvas before changing it.')
            if operation not in ('seed', 'grow', 'refine', 'repair', *fibers.OPERATIONS):
                raise ValueError(f'Unknown geometry operation: {operation}')
            rev = s['next_revision']; rd = self.revision(sid, rev)
            req = dict(operation=operation, parent=s['active'], direction=direction, mm=float(mm), rect=rect,
                       created_utc=now(), quality='refined' if operation == 'refine' else 'fast', target=target)
            if operation in fibers.OPERATIONS:
                req.update(fiber=fibers.freeze(s['context']), mm=0, rect=None, quality='refined')
            if operation == 'repair':
                prior=read(self.revision(sid,s['active'])/'pack.json')
                req.update(repair=repair.freeze(prior,rect),mm=0,quality='refined')
            if operation == 'grow':
                if direction == 'target':
                    if not rect or not target or len(target) != 2 or not all(math.isfinite(v) for v in target):
                        raise ValueError('Point-directed growth needs a supported edge and a finite target.')
                    dx = max(0, rect[0]-target[0], target[0]-rect[2])
                    dy = max(0, rect[1]-target[1], target[1]-rect[3])
                    if math.hypot(dx,dy)*s['context']['voxel_um']/1000 > 20:
                        raise ValueError('Target is more than 20 mm from the selected edge.')
                else:
                    grow_rect([0, 0, 1, 1], direction, float(mm), s['context']['voxel_um'])
            write(rd / 'request.json', req)
            self.state(sid, next_revision=rev+1, working=rev, status='queued', error='', jobs={})
            self.submit(sid, rev)
        return rev

    def api(self, method, path, body=None):
        url = os.environ.get('EXPLORATION_ORCH', f'http://127.0.0.1:{os.environ.get("ORCH_PORT", "8790")}')
        req = urllib.request.Request(url+path, method=method,
              data=json.dumps(body).encode() if body is not None else None,
              headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)

    def submit(self, sid, rev):
        req = read(self.revision(sid, rev) / 'request.json')
        s = self.state(sid)
        render_rect = s.get('rect')
        if req.get('parent'):
            pack_path = self.revision(sid, req['parent'])/'pack.json'
            if pack_path.exists():
                reg = read(pack_path)['region']
                margin = math.ceil(req.get('mm', 0)*1000/s['context']['voxel_um'])
                render_rect = [0, 0, reg['width']+2*margin, reg['height']+2*margin]
        stages = [('plan', 4, 2, 'none')]
        if req['operation'] == 'grow':
            stages += [('download', 8, 8, 'none'), ('prepare', 16, 8, 'none'),
                       ('predict', 24, 8, 'any'), ('mesh', 48, 16, 'none'), ('assemble', 48, 16, 'none')]
        reuse = bool(req['operation'] == 'seed' and s.get('seed_render'))
        if req['operation'] in fibers.OPERATIONS:
            stages += [('fiber_field', 24, 4, 'any'), ('fiber_align', 32, 4, 'none'), ('fiber_reframe', 16, 2, 'none')]
        if req['operation'] == 'repair':
            stages += [('repair',16,1,'none')]
        if req['operation'] not in ('align','repair'):
            # Fiber completion can visit all pools of a previously grown canvas;
            # measured twelve-pool passes peaked at 97 GB in cand_extend.dance.
            stages += [('surface', 110 if req['operation'] == 'align-closeup' else (1 if reuse else 76), 16, 'none')]
        if req['operation'] == 'align-closeup':
            stages += [('fiber_final_seed', 16, 2, 'none'), ('fiber_final_field', 24, 4, 'any'),
                       ('fiber_final_align', 32, 4, 'none'), ('fiber_final_reframe', 16, 2, 'none')]
        stages += [('render', 1 if reuse else CU.render_memory_gb(render_rect), 16, 'none'),
                   ('preview', 8, 4, 'none'), ('ink', 1 if reuse else 8, 8, 'none' if reuse else 'any'),
                   ('pack', 16, 4, 'none'), ('compare', 16, 4, 'none')]
        pixels = ((render_rect[2]-render_rect[0])*(render_rect[3]-render_rect[1])) if render_rect else None
        Progress(self.revision(sid,rev)/'progress.json', pixels=pixels).expect(
            [v[0] for v in stages], self.home.glob('ex*/r*/progress.json'))
        # A receipt makes the stage reusable without reserving its full memory
        # claim again merely to start a worker that immediately exits.
        stages = [v for v in stages if not (self.revision(sid,rev)/(v[0]+'.done.json')).exists()]
        if (self.revision(sid,rev)/'pack.done.json').exists():
            self.finish_pack(sid,rev,None)  # a remaining optional comparison cannot re-lock the ready pack
        if not stages:
            self.finish_pack(sid,rev,None)
            return
        jobs, after = {}, s.get('seed_dependencies', []) if req['operation'] == 'seed' else []
        attempt = uuid.uuid4().hex[:8]
        self.state(sid, attempt=attempt, jobs={})
        try:
            for step, mem, threads, gpu in stages:
                spec = dict(name=f'Explore {sid} r{rev}: {step}', owner='annotator', cwd=str(ROOT),
                     argv=[str(PY), '-u', str(ME), '--workspace', str(self.ws), 'step', sid, str(rev), step, '--attempt', attempt],
                     resources=dict(mem_gb=mem, threads=threads, gpu=gpu,
                                    slots=['annotator_comparison'] if step == 'compare' else []), mem_cap=False,
                     priority=1 if step == 'compare' else 9, after=after, tags=['exploration', sid, step],
                     env=dict(PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(threads), RV2A_GPU_FRACTION='0'),
                     submit_key=f'explore:{sid}:{rev}:{attempt}:{step}')
                jobs[step] = self.api('POST', '/api/jobs', spec)['id']; after = [jobs[step]]
                self.state(sid, jobs=jobs)
        except Exception as exc:
            self.state(sid, status='failed', error=f'Could not queue {step}: {exc}', jobs=jobs)
            # Already submitted work is canceled by the same path used by the UI.
            self.cancel(sid, failed=True)
            raise

    def cancel(self, sid, failed=False):
        s = self.state(sid)
        write(self.revision(sid, s['working']) / 'cancel.json', dict(utc=now()))
        errors = []
        for jid in s.get('jobs', {}).values():
            try:
                job = self.api('GET', f'/api/jobs/{jid}')
                job = job.get('job', job)
                if job.get('state') in ('succeeded', 'failed', 'cancelled'):
                    continue
                self.api('POST', f'/api/jobs/{jid}/cancel', {})
            except Exception as e:
                errors.append(str(e))
        self.state(sid, status='failed' if failed else 'cancelled', cancel_errors=errors)

    def discard(self, sid):
        # Keep geometry and journals; hide only this session after its workers stop.
        with lock(self.directory(sid)/'session.lock'):
            s = self.state(sid)
            if s.get('discarded'):
                return
            self.cancel(sid)
            with lock(self.revision(sid, s['working'])/'worker.lock'), lock(self.home/'workspace.lock'):
                ws = read(self.ws/'workspace.json')
                removed = [r for r in ws['regions'] if r.get('exploration', {}).get('id') == sid]
                write(self.directory(sid)/'discard.json', dict(utc=now(), regions=removed, state=s))
                ws['regions'] = [r for r in ws['regions'] if r.get('exploration', {}).get('id') != sid]
                ws['exploration_publications'] = [p for p in ws.get('exploration_publications', []) if p['id'] != sid]
                write(self.ws/'workspace.json', ws)
                self.state(sid, status='discarded', discarded=True, discarded_utc=now(), published=0)

    def retry(self, sid):
        s = self.state(sid)
        if s.get('discarded'):
            raise ValueError('This canvas was removed. Create a new canvas from the source line.')
        # An externally killed worker cannot write its own failure state.
        if s['status'] in ('queued', 'running'):
            jobs = [self.api('GET', f'/api/jobs/{j}') for j in s.get('jobs', {}).values()]
            jobs = [j.get('job', j) for j in jobs]
            if any(j.get('state') in ('failed', 'cancelled', 'blocked') for j in jobs):
                s = self.state(sid, status='failed')
        if s['status'] not in ('failed', 'cancelled'):
            raise ValueError('Only failed or cancelled operations can be retried.')
        self.cancel(sid)
        rd = self.revision(sid, s['working'])
        # Older growth requests could acquire only 2 cubes along an axis. Repair needs
        # real neighboring predictions, so redo the spatial plan and its dependent stages.
        with lock(rd/'worker.lock'):
            plan_path = rd/'plan.json'
            if plan_path.exists():
                plan = read(plan_path)
                if plan.get('acquisition'):
                    job = read(Path(plan['acquisition'])/'job.json')
                    if cube_box(plan['box'], job['volume_shape_l0']) != plan['box']:
                        recovery = rd/('before_context_replan_'+uuid.uuid4().hex[:8])
                        recovery.mkdir()
                        shutil.copy2(plan_path, recovery/'plan.json')
                        for marker in rd.glob('*.done.json'):
                            shutil.copy2(marker, recovery/marker.name)
                            marker.unlink()
        p = self.revision(sid, s['working']) / 'cancel.json'
        p.unlink(missing_ok=True)
        self.state(sid, status='queued', error='')
        self.submit(sid, s['working'])

    def run(self, sid, rev, step, attempt=None):
        rd = self.revision(sid, rev)
        if (rd / 'cancel.json').exists():
            raise RuntimeError('Operation cancelled')
        if step == 'compare':
            return self.run_comparison(sid, rev, attempt)
        with lock(rd / 'worker.lock'):
            s = self.state(sid)
            if rev != s['working'] or (attempt is not None and attempt != s.get('attempt')):
                raise RuntimeError('Stale exploration operation')
            if (rd / (step + '.done.json')).exists():
                if step == 'pack':
                    self.finish_pack(sid,rev,attempt)
                return
            self.state(sid, status='running', step=step, detail='')
            start = time.monotonic()
            try:
                acquisition = step in ('download','prepare','predict','mesh','assemble')
                guard = lock(Path(read(rd/'plan.json')['acquisition'])/'acquisition.lock') if acquisition else contextlib.nullcontext()
                with guard, Progress(rd/'progress.json').stage(step):
                    getattr(self, 'step_' + step)(sid, rev)
                current = self.state(sid)
                if ((rd / 'cancel.json').exists() or current['working'] != rev or
                        (attempt is not None and current.get('attempt') != attempt)):
                    return
                write(rd / (step + '.done.json'), dict(seconds=round(time.monotonic()-start, 3), utc=now()))
                if step == 'pack':
                    self.finish_pack(sid,rev,attempt)
            except BaseException as exc:
                if not (rd / 'cancel.json').exists() and (attempt is None or self.state(sid).get('attempt') == attempt):
                    self.state(sid, status='failed', step=step, error=str(exc))
                raise

    def finish_pack(self,sid,rev,attempt):
        rd=self.revision(sid,rev); pack=read(rd/'pack.json')
        path=self.directory(sid)/'state.json'
        with lock(path.with_suffix('.lock')):
            s=read(path)
            if ((rd/'cancel.json').exists() or s['working']!=rev or
                    (attempt is not None and s.get('attempt')!=attempt)):
                return
            s.update(status='ready',ready=rev,step='ready',ready_region=pack['region']['name'],
                     revisions=sorted(set(s['revisions']+[rev])),updated_utc=now(),
                     detail='', comparison=pack['region'].get('comparison'),
                     connections=pack.get('connections',0),connection_review=pack.get('connection_review',{}),
                     geometry_review=pack['region'].get('geometry_review',{}),
                     valid_pixels=pack.get('valid_pixels',0))
            write(path,s)

    def command(self, argv, rd, name, env=None):
        run_logged(argv, rd / (name + '.log'), cwd=ROOT, env=dict(os.environ, **(env or {})))

    def step_plan(self, sid, rev):
        s = self.state(sid); rd = self.revision(sid, rev); req = read(rd / 'request.json')
        if req['operation'] == 'seed' and s.get('seed_closeup') and not s.get('seed_source'):
            source, reuse = self.closeup_seed(s['seed_closeup'], s['context'])
            s = self.state(sid, seed_source=source, seed_render=reuse, seed_dependencies=[])
        ctx = s['context']; source = s.get('seed_source'); target = None; search = 256
        if req['operation'] == 'repair':
            repair.verify(req['repair'])
            parent_dir=self.revision(sid,req['parent'])
            axis=read(parent_dir/'surface.json').get('axis',ctx['axis']) if (parent_dir/'surface.json').exists() else ctx['axis']
            write(rd/'plan.json',dict(source=req['repair']['source'],rect_uv=req['repair']['rect_uv'],axis=axis,
                                     sources=[],box=None,growth_uv=None,search_margin_vox=0))
            return
        box = None
        if req['operation'] == 'seed' and s.get('seed_render'):
            identity=rd/'source_snapshot.json'
            if identity.exists():
                repair.verify_geometry(read(identity),source,s['seed_render']['segment'])
            else:
                write(identity,repair.geometry_snapshot(source,s['seed_render']['segment']))
            write(rd/'plan.json', dict(source=source, growth_uv=None, search_margin_vox=search, sources=[], box=None))
            return
        fiber_axis = ctx.get('axis')
        if req['operation'] in fibers.OPERATIONS:
            parent_dir = self.revision(sid, req['parent'])
            prior = read(parent_dir/'pack.json'); source = prior['surface']
            if (parent_dir/'surface.json').exists():
                fiber_axis = read(parent_dir/'surface.json').get('axis', fiber_axis)
            if req['operation'] == 'align':
                write(rd/'plan.json', dict(source=source, growth_uv=None, sources=[], box=None,
                                          search_margin_vox=256, axis=fiber_axis))
                return
            box = [v+(-search if i%2 == 0 else search) for i,v in enumerate(prior['world_box_zyx'])]
        elif req['parent']:
            prior = read(self.revision(sid, req['parent']) / 'pack.json')
            source = prior['surface']
            xyz, valid = load_xyz(prior['segment'])
            h, w = valid.shape
            rect = req['rect'] or [0, 0, w, h]
            if not (0 <= rect[0] < rect[2] <= w and 0 <= rect[1] < rect[3] <= h):
                raise ValueError('The selected edge is outside this revision; select it again on the current canvas.')
            if req['operation'] == 'grow' and req['direction'] == 'target':
                tx,ty = req['target']
                target = [min(rect[0],tx-32),min(rect[1],ty-32),max(rect[2],tx+32),max(rect[3],ty+32)]
            else:
                target = grow_rect(rect, req['direction'], req['mm'], ctx['voxel_um']) if req['operation'] == 'grow' else list(rect)
            points = extension_points(xyz, valid, rect, target)
            box = bounds(points[:, ::-1], 32)  # region_job world order z,y,x
            # vmesh_tifxyz records the UV origin of its node raster.
            offset = prior['uv_origin']
            scale = prior.get('uv_scale', [1, 1])
            target = [target[0]*scale[0]+offset[0], target[1]*scale[1]+offset[1],
                      target[2]*scale[0]+offset[0], target[3]*scale[1]+offset[1]]
            search = max(256, req['mm']*1000/ctx['voxel_um']+128)
        if box is None and source:
            box=mesh_bounds(source+'_surface.vmesh')
            box=[v+(-search if i%2 == 0 else search) for i,v in enumerate(box)]
        sources = [{'layout': str(absolute(p))} for p in ctx['pool'] + ctx.get('pool_extra', [])]
        if req['operation'] == 'align-closeup':
            # Keep local pools acquired by earlier growths, including multiple
            # generations; those charts may not be in the original scan context.
            ancestor = req['parent']
            while ancestor:
                previous = self.revision(sid, ancestor)
                if (previous/'plan.json').exists():
                    plan = read(previous/'plan.json')
                    sources.extend(plan.get('sources', []))
                    if plan.get('acquisition'):
                        assembled = Path(plan['acquisition'])/'stages/assemble.json'
                        if assembled.exists():
                            sources.append(dict(layout=read(assembled)['run']))
                ancestor = read(previous/'request.json').get('parent', 0)
            sources = list({x.get('surface', x.get('layout')): x for x in sources}.values())
        # Existing close-ups and sessions on this exact volume are discovery sources.
        for path in sorted((self.ws / 'closeups').glob('cu*/state.json')):
            cu = read(path)
            if cu.get('state') in ('discarded', 'failed') or cu.get('sheet', s['sheet']) != s['sheet']:
                continue
            try:
                request = read(path.with_name('request.json'))
                if request['sheet'] != s['sheet']:
                    continue
                area = CU.best_area(cu['id'])
                summary = read(CU.OUT / area / f'{area}_closeup_summary.json')
                stem = str(Path(summary['final_dir']) / summary['final_stem'])
                if stem != source:
                    sources.append(dict(surface=stem, closeup=cu['id']))
            except (OSError, KeyError, ValueError):
                continue
        for path in sorted(self.home.glob('ex*/state.json')):
            other = read(path)
            if other.get('discarded') or other['id'] == sid or other.get('context', {}).get('volume_id') != ctx['volume_id'] or other['scroll'] != s['scroll']:
                continue
            if other.get('active'):
                p = read(self.revision(other['id'], other['active']) / 'pack.json')
                if box is None or meets(box, p['world_box_zyx']):
                    sources.append(dict(surface=p['surface'], session=other['id']))
        index_path=self.home/'source_index.json'
        with lock(self.home/'index.lock'):
            index=read(index_path) if index_path.exists() else {}
            near=[]
            for candidate_number,candidate in enumerate(sources):
                path=Path(candidate['surface']+'_surface.vmesh') if candidate.get('surface') else Path(candidate['layout'])/'stage6_repaired.vmesh'
                if not path.exists(): continue
                stamp=signature(path); key=str(path)
                envelope,envelope_stamp=acquisition_bounds(candidate['layout']) if candidate.get('layout') else (None,None)
                if envelope_stamp: stamp=[stamp,envelope_stamp]
                entry=index.get(key)
                if not entry or entry['stamp']!=stamp:
                    self.state(sid,detail=f'Indexing geometry source {candidate_number+1} of {len(sources)} (cached for later requests)')
                    entry=dict(stamp=stamp,world_box_zyx=envelope if envelope is not None else mesh_bounds(path))
                    index[key]=entry
                if box is None or meets(box,entry['world_box_zyx']):
                    near.append(dict(candidate,world_box_zyx=entry['world_box_zyx']))
            write(index_path,index)
        sources=near
        plan = dict(source=source, growth_uv=target, search_margin_vox=search, sources=sources, box=box)
        if req['operation'] in fibers.OPERATIONS:
            plan['axis'] = fiber_axis
        if req['operation'] == 'grow':
            parent = absolute(ctx['job_dir'])
            job = read(parent / 'job.json')
            box = cube_box(box, job['volume_shape_l0'])
            cubes = math.prod((box[2*k+1]-box[2*k])//128 for k in range(3))
            if cubes > int(ctx.get('max_acquisition_cubes',512)):
                raise ValueError(f'Extension covers {cubes} cubes. Select a shorter edge or smaller distance (limit 512 cubes).')
            identity = dict(box=box, local_repair_version=3, parent=signature(parent/'job.json'),
                            tools=read(parent/'bin/manifest.json'), prior=signature(parent/'axis.csv'),
                            runtime=signature(parent/'bin/f0_runtime/identity.json'))
            identity['predictions'] = [signature(parent/p) for p in ('f0_pred/provenance.json','f0_fixed/repair_receipt.json')
                                       if (parent/p).exists()]
            if (ROOT/'configs/engines.json').exists():
                identity['engine_registry'] = signature(ROOT/'configs/engines.json')
            local = self.home / 'geometry' / digest(identity)[:24]
            local.mkdir(parents=True, exist_ok=True)
            job.update(id=local.name, exp=str(local), box_l0_zyx=box, box_why='annotator local exploration',
                       reuse=dict(exp=str(parent), prior=True, f0=True, mesh=True),
                       orchestrator=dict(enabled=False), asm_seconds=360, asm_workers=16,
                       inventory_threads=16, mesh_workers=8, mesh_threads_per_cube=2, heavy_free_commit_gb=0,
                       subruns={}, preview=False, bottom_up_exclusive=False)
            job = local_repair_settings(job)
            with lock(local/'acquisition.lock'):
                if not (local/'job.json').exists(): write(local/'job.json', job)
            plan.update(acquisition=str(local), box=box, identity=identity)
            (local/'stages').mkdir(exist_ok=True); (local/'logs').mkdir(exist_ok=True)
            with lock(local/'acquisition.lock'):
                if not (local/'stages/freeze.json').exists():
                    def link(a, b):
                        if Path(b).exists():
                            if CU.H.sha256(a) != CU.H.sha256(b): raise ValueError(f'Incomplete tool cache differs: {b}')
                            return b
                        try:
                            os.link(a, b)
                        except OSError:
                            shutil.copy2(a, b)
                        return b
                    shutil.copytree(parent/'bin', local/'bin', copy_function=link, dirs_exist_ok=True)
                    write(local/'stages/freeze.json', dict(status='complete', inherited_from=str(parent)))
            # Count work before expensive stages and show it in the panel.
            cubes = math.prod((box[2*k+1]-box[2*k])//128 for k in range(3))
            self.state(sid, acquisition_box=box, requested_cubes=cubes, cached=bool((local/'stages/assemble.json').exists()))
        write(rd / 'plan.json', plan)

    def region_job(self, sid, rev, stages, directory=None):
        rd = self.revision(sid, rev)
        local = Path(directory or read(rd/'plan.json')['acquisition'])
        self.command([PY, ROOT/'scripts/first_letters/region_job.py', local/'job.json', *stages], rd, 'acquire_'+'_'.join(stages))

    def step_download(self, sid, rev):
        self.region_job(sid, rev, ['region', 'download'])

    def step_prepare(self, sid, rev):
        rd = self.revision(sid, rev); p = read(rd/'plan.json'); local = Path(p['acquisition'])
        job = read(local/'job.json'); parent = absolute(job['reuse']['exp']); old = read(parent/'umbilicus.json')
        rows = old['smoothed']; box = p['box']
        if box[0]+64 < rows[0][0] or box[1]-64 > rows[-1][0]:
            # Fit new slabs from separate data around the axis; retain the parent's rows exactly.
            axdir = local/'axis_context'; axjob = dict(job)
            cy, cx = old['umbilicus_yx_mid']
            axbox = [box[0], box[1], int(cy//128)*128-768, int(cy//128)*128+896,
                     int(cx//128)*128-768, int(cx//128)*128+896]
            axjob.update(exp=str(axdir), id=job['id']+'_axis', box_l0_zyx=axbox)
            write(axdir/'job.json', axjob)
            self.region_job(sid, rev, ['region', 'download', 'umbilicus'], axdir)
            prior = axdir
        else:
            prior = parent
        for name in ('axis.csv', 'umbilicus.json'):
            shutil.copy2(prior/name, local/name)
        shutil.copy2(parent/'pitch.json', local/'pitch.json')
        write(local/'stages/umbilicus.json', dict(status='complete', reused_from=str(prior), local_acquisition=True))
        write(local/'stages/pitch.json', dict(status='complete', reused_from=str(parent)))
        self.region_job(sid, rev, ['carve'])

    def step_predict(self, sid, rev):
        # Also repair acquisitions saved by older versions when their failed step is retried.
        local = Path(read(self.revision(sid, rev)/'plan.json')['acquisition'])
        job = read(local/'job.json')
        fixed = local_repair_settings(job)
        if fixed != job:
            write(local/'job.json', fixed)
        self.region_job(sid, rev, ['f0', 'fixer'])

    def step_mesh(self, sid, rev):
        self.region_job(sid, rev, ['mesh'])

    def step_assemble(self, sid, rev):
        self.region_job(sid, rev, ['inventory'])
        rd=self.revision(sid,rev); local=Path(read(rd/'plan.json')['acquisition']); job=read(local/'job.json')
        marker=local/'stages/assemble.json'
        if marker.exists() and read(marker).get('status')=='complete': return
        attempts=sorted(local.glob('exploration_assembly_*'))
        checkpoints=[p for d in attempts for p in d.glob('hierarchy_state*.asr') if p.stat().st_size > 0]
        seed=max(checkpoints,key=lambda p:p.stat().st_mtime_ns) if checkpoints else local/'inventory/stage4_inventory.asr'
        dest=local/f'exploration_assembly_{len(attempts):03d}'
        tool=read(local/'bin/manifest.json')[job['asm_tool']]
        # Whole-case budgets must exceed the native 170-second finalize reserve.
        # Older saved requests used 60 seconds and failed before loading any charts.
        seconds=max(360,int(job['asm_seconds']))
        dest.mkdir(parents=True,exist_ok=True)
        self.command([local/tool['path'],'--bottom-up-case',seed,dest,seconds,job['asm_min_area'],16],rd,'assemble')
        if not (dest/'stage6_repaired.vmesh').exists() or not (dest/'stage6_repaired_chart.i32').exists():
            raise ValueError(f'Local assembly produced no usable charts: {dest}')
        write(marker,dict(status='complete',run=str(dest),seed=str(seed),utc=now(),budget_seconds=seconds))

    def step_fiber_field(self, sid, rev):
        fibers.field(self, sid, rev)

    def step_fiber_align(self, sid, rev):
        fibers.align(self, sid, rev)

    def step_fiber_reframe(self, sid, rev):
        fibers.reframe(self, sid, rev)

    def step_fiber_final_seed(self, sid, rev):
        fibers.final_stage(self, sid, rev, 'seed')

    def step_fiber_final_field(self, sid, rev):
        fibers.final_stage(self, sid, rev, 'field')

    def step_fiber_final_align(self, sid, rev):
        fibers.final_stage(self, sid, rev, 'align')

    def step_fiber_final_reframe(self, sid, rev):
        fibers.final_stage(self, sid, rev, 'reframe')

    def step_surface(self, sid, rev):
        rd = self.revision(sid, rev); s = self.state(sid); ctx = s['context']; p = read(rd/'plan.json')
        req = read(rd/'request.json')
        fiber_closeup = req['operation'] == 'align-closeup'
        sources = p['sources'][:]
        for tool, expected in ctx.get('tool_identity',{}).items():
            if CU.H.sha256(absolute(ctx['tools'][tool])) != expected:
                raise ValueError(f'{tool} changed during exploration; start a new session with the new tools.')
        if req['operation'] == 'seed' and s.get('seed_render'):
            identity=rd/'source_snapshot.json'
            if not identity.exists():  # old queued seeds may already have a completed plan
                write(identity,repair.geometry_snapshot(s['seed_source'],s['seed_render']['segment']))
            repair.verify_geometry(read(identity),s['seed_source'],s['seed_render']['segment'])
            write(rd/'surface.json', dict(stem=s['seed_source'], pass_=0, reused=s['seed_render']))
            return
        axis = p.get('axis', ctx['axis'])
        if p.get('acquisition'):
            local = Path(p['acquisition'])
            sources.insert(0, dict(layout=read(local/'stages/assemble.json')['run']))
            axis = str(local/'axis.csv')
        # Deduplicate source identities without the legacy four-pool limit.
        sources = list({x.get('surface', x.get('layout')): x for x in sources}.values())
        write(rd/'sources.json', dict(sources=sources))
        cfg = dict(id='surface0', out_dir=str(rd/'grow0'), layout=ctx['layout'], raw=ctx['raw'], axis=axis,
                   voxel_um=ctx['voxel_um'], z_top_to_bottom=ctx['z_top_to_bottom'], seed_box=s['seed_box'],
                   grow_px=0, complete_gaps=True, seed_all_pieces=True, candidate_sources=str(rd/'sources.json'), adopt_audit=True,
                   search_margin_vox=p['search_margin_vox'], adopt=dict(rounds=ctx.get('adopt_rounds',3)))
        if fiber_closeup:
            cfg['surface_source'] = str(rd/'grow0/surface0')
        elif p['source']:
            cfg['surface_source'] = p['source']
        if p['growth_uv'] and not fiber_closeup:
            cfg['growth_uv'] = p['growth_uv']
        passes = 1 if fiber_closeup else (3 if req['quality'] == 'refined' else 1)
        first = 1 if fiber_closeup else 0
        engine = fibers.tool(req['fiber'], 'fiber_closeup') if fiber_closeup else ctx['tools']['ink_closeup']
        for k in range(first, first+passes):
            folder = rd/f'grow{k}'; folder.mkdir(exist_ok=True)
            cfg.update(id=f'surface{k}', out_dir=str(folder))
            if k:
                cfg['surface_source'] = str(rd/f'grow{k-1}'/f'surface{k-1}')
                cfg.pop('growth_uv', None)  # later passes use the predecessor's translated frame
            path = folder/f'surface{k}.json'; write(path, cfg)
            if not (folder/f'surface{k}_surface_report.json').exists():
                self.command([engine, path, '--stop-after', 'surface'], rd, f'surface{k}')
        write(rd/'surface.json', dict(stem=str(folder/f'surface{k}'), pass_=k, config=str(path), axis=axis))

    def step_repair(self, sid, rev):
        repair.run(self,sid,rev)

    def submission_config(self, sid, rev):
        rd = self.revision(sid, rev); s = self.state(sid); ctx = s['context']; surface = read(rd/'surface.json')
        path = rd/'submission.json'
        from engine_audit import resolve
        req = read(rd/'request.json')
        exporter = fibers.tool(req['fiber'], 'tifxyz') if req.get('fiber') else resolve('tifxyz')['path']
        if req.get('repair'):
            repair.verify(req['repair']);exporter=req['repair']['tools']['tifxyz']['path']
        render_tools = dict(ctx['tools'], vmesh_tifxyz=exporter)
        write(path, dict(name=sid+f'_r{rev:04d}', out=str(rd),
              volume=dict(scroll=s['scroll'], volume_id=ctx['volume_id'], voxel_um=ctx['voxel_um'],
                          raw_local=ctx['raw'], s3=ctx.get('s3', ''), z_top_to_bottom=ctx['z_top_to_bottom']),
              closeup=dict(passes_dir=surface.get('passes_dir',str(rd)), dir_prefix='grow', stem='surface', pass_=surface['pass_'],
                           **{'pass': surface['pass_']}, job_dir=ctx['job_dir']),
              tools=render_tools, render=ctx.get('render', CU.DEFAULT_RENDER), annotation_canvas=True,
              frozen_exporter=req['repair']['tools']['tifxyz'] if req.get('repair') else None,
              models=[dict(ctx['model'], role='final')], reverse_controls=[],
              inference_quality=read(rd/'request.json')['quality'], claim={}))
        return path

    def step_render(self, sid, rev):
        rd = self.revision(sid, rev); surface = read(rd/'surface.json'); ctx = self.state(sid)['context']
        if surface.get('reused'):
            return
        from engine_audit import resolve
        req = read(rd/'request.json')
        if req.get('repair'):
            repair.verify(req['repair']);render_engine=req['repair']['tools']['ink_closeup']
        elif req.get('fiber'):
            fibers.tool(req['fiber'], 'fiber_closeup')
            render_engine=req['fiber']['tools']['fiber_closeup']
        else:
            render_engine=resolve('ink_closeup')
        write(rd/'render_engine.json',render_engine)
        render_closeup(Path(render_engine['path']), surface['config'], rd/'reference_render.log')
        self.command([PY, ROOT/'scripts/first_letters/fl_submission.py', 'surface', 'render', 'orient'], rd, 'render',
                     dict(FL_SUBMISSION_CONFIG=str(self.submission_config(sid, rev))))
        if req.get('repair'):
            repair.freeze_render(self,sid,rev)

    def step_ink(self, sid, rev):
        rd = self.revision(sid, rev); ctx = self.state(sid)['context']
        if ctx.get('model_identity') and CU.H.sha256(absolute(ctx['model']['path'])) != ctx['model_identity']:
            raise ValueError('The ink checkpoint changed during exploration. Start a new session with the new model.')
        if read(rd/'surface.json').get('reused'):
            return
        self.command([PY, ROOT/'scripts/first_letters/fl_submission.py', 'ink'], rd, 'ink',
                     dict(FL_SUBMISSION_CONFIG=str(self.submission_config(sid, rev))))

    def render_location(self, sid, rev):
        rd = self.revision(sid, rev); surface = read(rd/'surface.json')
        if surface.get('reused'):
            r = surface['reused']
            return Path(r['sub']), r['name'], Path(r['segment'])
        name = sid+f'_r{rev:04d}'
        sub = rd/'submission'/f'grow{surface["pass_"]}'
        return sub, name, sub/'mesh'/f'{name}_p000'

    def step_preview(self, sid, rev):
        rd = self.revision(sid, rev); s = self.state(sid); surface = read(rd/'surface.json')
        sub, render_name, seg = self.render_location(sid, rev)
        reg = artifacts.pack_render(rd/'region', name=sid+f'_r{rev:04d}', render_name=render_name,
              sub=sub, segment=seg, scroll=s['scroll'], source=s['line'], preview={},
              exploration=dict(id=sid, revision=rev, draft=True, segment=str(seg), surface=surface['stem']),
              note=f'Exploration {sid} r{rev}: CT draft; ink and geometry checks pending')
        artifacts.publish_region(self.ws, reg)
        Progress(rd/'progress.json').preview(reg['name'])
        self.state(sid, draft_region=reg['name'])

    def grid_metadata(self, sid, rev, segment, surface):
        """Recover old exports' UV metadata only after the native grid matches exactly."""
        meta = read(segment/'meta.json')
        if 'uv_origin' in meta or 'uv_min' in meta:
            uv_origin(meta)
            return meta
        # Legacy close-ups can reuse their CT and ink, but their world bbox is NOT
        # a UV origin. Re-export into this revision; never amend the source files.
        from engine_audit import resolve
        rd = self.revision(sid, rev)
        req = read(rd/'request.json') if (rd/'request.json').exists() else {}
        if req.get('fiber'):
            fibers.tool(req['fiber'], 'tifxyz')
            engine = req['fiber']['tools']['tifxyz']
        else:
            engine = resolve('tifxyz')
        identity = dict(surface=signature(surface+'_surface.vmesh'),
                        source=[signature(segment/name) for name in ('meta.json','x.tif','y.tif','z.tif')],
                        exporter=engine)
        receipt = rd/'grid_metadata.json'
        if receipt.exists():
            saved = read(receipt)
            if saved.get('identity') == identity:
                return saved['metadata']
        self.state(sid, detail='Checking coordinate metadata of the saved close-up')
        report(text='Checking legacy close-up coordinates with the native exporter')
        dest = rd/'grid_contract'
        self.command([engine['path'], surface+'_surface.vmesh', dest,
                      '--prefix', 'canvas', '--top', '1', '--min-area', '10000'], rd, 'grid_contract')
        exported = dest/'canvas_p000'
        current = read(exported/'meta.json')
        uv_origin(current)
        if current.get('scale') != meta.get('scale'):
            raise ValueError('Re-exported close-up changed physical sampling; original canvas retained.')
        for key in 'xyz':
            old = tifffile.imread(segment/(key+'.tif'))
            new = tifffile.imread(exported/(key+'.tif'))
            if not np.array_equal(old, new, equal_nan=True):
                raise ValueError(f'Re-exported close-up changed {key} coordinates; original canvas retained.')
        write(receipt, dict(identity=identity, metadata=current, coordinate_identity=True))
        return current

    def step_pack(self, sid, rev):
        rd = self.revision(sid, rev); s = self.state(sid); surface = read(rd/'surface.json')
        sub, render_name, seg = self.render_location(sid, rev)
        if not (rd/'region/region.json').exists():
            self.step_preview(sid, rev)  # already queued work from earlier versions has no preview stage
        d = rd/'region'; reg = read(d/'region.json')
        xyz, valid = load_xyz(seg)
        valid = valid & (np.asarray(Image.open(d/'valid.png')) > 0)
        h, w = valid.shape
        quality = read(rd/'request.json')['quality']
        artifacts.add_ink(reg, sub/'ink'/f'{render_name}_{s["context"]["model"]["tag"]}.tif', f'Ink ({quality})')
        meta = self.grid_metadata(sid, rev, seg, surface['stem'])
        if len(meta.get('scale',[])) != 2 or any(abs(float(v)-1) > 0.02 for v in meta['scale']):
            raise ValueError('Exploration render changed layer count or compressed physical sampling; preview refused.')
        self.audit_geometry(sid, rev, xyz, valid)
        # The exporter writes the node grid origin; fail rather than guess if its contract changes.
        origin = uv_origin(meta)
        reg.pop('pipeline_preview', None)
        reg.pop('preview', None)
        operation = read(rd/'request.json')['operation']
        reg['note'] = f'Exploration {sid}, revision {rev}, {operation}, {quality}; draft excluded from training'
        geometry_review=read(rd/'geometry_audit.json')
        reg['geometry_review']=geometry_review
        if geometry_review.get('retained_distortion'):
            reg['note'] += '; existing distortion retained for review and local repair'
        reg['source_line'] = s['line']
        write(d/'region.json', reg)
        # Human-readable gate outcomes, including rejected connections, remain next to the pack.
        import csv
        joins = []
        for f in sorted(Path(surface['stem']).parent.glob('*_adopt_pool*_round*.csv')):
            for row in csv.DictReader(f.read_text().splitlines()):
                row['audit'] = str(f); joins.append(row)
        write(rd/'connections.json', joins)
        reasons={0:'insufficient contact',1:'short contact',2:'fit disagreement',3:'wrap conflict',4:'already covered',
                 5:'connected',6:'conflicting candidate',7:'distortion',8:'continuity disagreement'}
        counts={label:sum(int(r['reason'])==code for r in joins) for code,label in reasons.items()}
        shift = read(Path(surface['stem']+'_surface_report.json')).get('uv_translation', [0,0])
        overlays = []
        for row in joins:
            box = [float(row.get(k, 'nan')) for k in ('u_min','v_min','u_max','v_max')]
            if not all(math.isfinite(x) for x in box):
                continue
            box = [(v + shift[i%2] - origin[i%2])/meta['scale'][i%2] for i,v in enumerate(box)]
            rms = float(row['rms'])
            overlays.append(dict(rect=box, reason=int(row['reason']), label=reasons.get(int(row['reason']), 'unknown'),
                                 chart=row['source_chart'], rms=rms if math.isfinite(rms) else None))
        write(rd/'region/connections.json', overlays)
        write(d/'region.json', reg)
        pack = dict(region=reg, segment=str(seg), surface=surface['stem'], uv_origin=origin, uv_scale=meta['scale'],
                    world_box_zyx=raster_world_bounds(xyz,valid), quality=quality, valid_pixels=int(valid.sum()),
                    connections=len([r for r in joins if r.get('reason') == '5']),connection_review=counts)
        write(rd/'pack.json', pack)

    def run_comparison(self, sid, rev, attempt):
        """Optional review must never hold a geometrically checked canvas closed."""
        rd = self.revision(sid, rev)
        with lock(rd/'worker.lock'):
            s = self.state(sid)
            if (rd/'cancel.json').exists() or (attempt is not None and attempt != s.get('attempt')):
                return
            if (rd/'compare.done.json').exists():
                return
            try:
                with Progress(rd/'progress.json').stage('compare', 'Canvas ready; building optional comparison'):
                    self.step_compare(sid, rev)
                write(rd/'compare.done.json', dict(utc=now()))
            except (Exception, SystemExit) as exc:
                write(rd/'comparison_error.json', dict(error=str(exc), utc=now()))
                if self.state(sid).get('ready') == rev:
                    self.state(sid, comparison_error=str(exc))
                report(text=f'Canvas remains ready; comparison unavailable: {exc}')

    def step_compare(self, sid, rev):
        from annotator_compare import build
        rd = self.revision(sid,rev);s = self.state(sid)
        pack = read(rd/'pack.json');reg = pack['region'];req = read(rd/'request.json')
        before = read(self.revision(sid,req['parent'])/'pack.json')['region'] if req['parent'] else self.region(s['line'])
        expected_rect = None
        if not req['parent']:
            expected_rect = (read(CU.cdir(s['seed_closeup'])/'request.json')['rect']
                             if s.get('seed_closeup') else s.get('rect'))
        build(self.ws, before, reg, rd/'comparison.json', expected_before_rect=expected_rect)
        reg['comparison'] = str(rd/'comparison.json')
        write(rd/'pack.json', pack)
        # A newer growth may already be running. A review never replaces its state.
        if self.state(sid).get('ready') == rev:
            self.state(sid, comparison=reg['comparison'], comparison_error=None)

    def audit_geometry(self, sid, rev, xyz, valid):
        """Check physical sampling and retention independently of the native connection gates."""
        rd = self.revision(sid,rev); request = read(rd/'request.json')
        rr,cc,_,_ = CU.closeup_cells(xyz,valid,step=16)
        if not len(rr):
            raise ValueError('The new canvas has no supported papyrus.')
        s1,s2 = CU.cell_stretches(xyz,rr,cc)
        report = dict(samples=len(rr), max_stretch_p50=float(np.median(s1)),
                      min_stretch_p50=float(np.median(s2)), scale_tolerance=CU.SCALE_TOL, problems=[])
        # A local native repair certifies every selected/changed face against
        # the original source. Unchanged defects elsewhere are observations,
        # not damage caused by this repair. Likewise, importing an exact saved
        # native mesh/raster must not claim it has suddenly become undistorted.
        scope=None
        if request['operation']=='repair':
            scope=repair.audit_scope(self,sid,rev)
        elif request['operation']=='seed' and (rd/'source_snapshot.json').is_file():
            surface=read(rd/'surface.json')
            if not surface.get('reused'):
                raise ValueError('A source snapshot requires the unchanged saved raster.')
            repair.verify_geometry(read(rd/'source_snapshot.json'),surface['stem'],surface['reused']['segment'])
            scope=dict(qualification='retained_source_snapshot',
                       scope='Existing native source and raster retained exactly; existing distortion is not certified repaired.')
        if scope:
            report.update(scope,retained_distortion=[])
        for k in ('max_stretch_p50','min_stretch_p50'):
            if abs(report[k]-1) > CU.SCALE_TOL:
                message=f'{k}={report[k]:.4f} exceeds the absolute physical scale limit'
                report['retained_distortion' if scope else 'problems'].append(message+' (signal scale)')
        if request['parent']:
            parent = read(self.revision(sid,request['parent'])/'pack.json')
            old,ok = load_xyz(parent['segment'])
            ok = ok & (np.asarray(Image.open(Path(parent['region']['dir'])/'valid.png'))>0)
            _,_,P,n = CU.closeup_cells(old,ok,step=16)
            from annotator_compare import RegionIndex
            index = RegionIndex(self.ws, dict(width=xyz.shape[1],height=xyz.shape[0]), xyz=xyz, valid=valid)
            rows,_,_,_ = index.match(P,n)
            report['retained_parent_fraction'] = float((rows>=0).mean()) if len(rows) else 0
            report['minimum_retained'] = CU.CARRY_MIN
            if report['retained_parent_fraction'] < CU.CARRY_MIN:
                report['problems'].append('The new geometry loses more than 10% of the previous canvas.')
        write(rd/'geometry_audit.json', report)
        if report['problems']:
            raise ValueError('Preview refused: '+ '; '.join(report['problems']))

    def transfer(self, source, target, destination, merge=False, index=None):
        """Transfer painted depth as well as class; originals and unresolved strokes are retained."""
        from annotator_compare import RegionIndex
        import annotation_ownership as ownership
        reg = target['region']
        index = RegionIndex(self.ws, reg) if index is None else index
        valid = index.valid
        if index.tree is None:
            raise ValueError('The new canvas has no supported surface cells; keep the current revision.')
        cls, dep, _ = LP.replay(self.ws/'labels', source['name'], (source['height'], source['width']))
        bad = A.replay_bad(self.ws/'labels', source['name'], cls.shape)
        sr, sc = np.nonzero((cls > 0) | bad)
        out = np.zeros(valid.shape, np.uint8); depths = np.zeros(valid.shape, np.int16)
        logfile = destination/(reg['name']+'_edits.jsonl')
        if merge and logfile.exists():
            out,depths,_ = LP.replay(destination,reg['name'],valid.shape)
        before = out.copy()
        bad_out = np.zeros(valid.shape, bool)
        if merge: bad_out = A.replay_bad(destination,reg['name'],valid.shape)
        source_owner, target_owner = ownership.RegionCuts(self.ws, source), ownership.RegionCuts(self.ws, reg)
        unresolved = foreign_sheet = 0
        for i in range(0, len(sr), 65536):
            r, c = sr[i:i+65536], sc[i:i+65536]
            P, n = frames_for_region(self.ws, source, r, c)
            rr,cc,shift,sign = index.match(P,n)
            keep = rr >= 0
            same = ownership.allows(source_owner,target_owner,r,c,P,n,rr,cc,index.frames)
            foreign_sheet += int((keep & ~same).sum())
            keep &= same
            d = np.rint(np.nan_to_num(dep[r,c] * sign + shift)).astype(np.int16)
            keep &= np.abs(d) <= 10
            for j in np.flatnonzero(keep):
                y, x = rr[j], cc[j]
                if cls[r[j],c[j]] and out[y,x] and (out[y,x] != cls[r[j],c[j]] or depths[y,x] != d[j]):
                    keep[j] = False; continue
                if cls[r[j],c[j]]:
                    out[y,x] = cls[r[j],c[j]]; depths[y,x] = d[j]
                bad_out[y,x] |= bad[r[j],c[j]]
            unresolved += int((~keep).sum())
        records = []
        for label in (1,2,3):
            for depth in np.unique(depths[out == label]):
                added = (out == label) & (depths == depth) & (before == 0)
                if not added.any(): continue
                records.append(dict(cls=LP.NAMES[label], erase=False, radius=0,
                     pts=LP.runs_of(added), utc=now(),
                     view=dict(k=int(depth), m='single', w=0, f='raw', tool='exploration', region=reg['name']),
                     source=dict(region=source['name'], revision=source.get('exploration'))))
        destination.mkdir(parents=True, exist_ok=True)
        # New revisions have a new log; never overwrite an already annotated revision.
        if logfile.exists() and not merge:
            raise ValueError('Target revision already has annotations; reopen it without transferring again.')
        with logfile.open('a' if merge else 'w',encoding='utf-8') as stream:
            stream.write(''.join(json.dumps(e)+'\n' for e in records))
        for label in (1,2,3):
            Image.fromarray((out == label).astype('uint8')*255).save(destination/(reg['name']+'_'+LP.NAMES[label]+'.png'))
        if bad_out.any():
            record = dict(cls='bad', erase=False, radius=0, pts=LP.runs_of(bad_out), utc=now(),
                          view=dict(tool='exploration', region=reg['name']))
            (destination/(reg['name']+'_bad_edits.jsonl')).write_text(json.dumps(record)+'\n', encoding='utf-8')
            Image.fromarray(bad_out.astype('uint8')*255).save(destination/(reg['name']+'_bad.png'))
        return dict(source=source['name'], source_pixels=len(sr), transferred=int(((out > 0)&(before == 0)).sum()),
                    unresolved=unresolved, foreign_sheet=foreign_sheet)

    def activate(self, sid, rev=None, anchor=None, include_neighbor_labels=True):
        with lock(self.directory(sid)/'session.lock'), lock(self.home/'workspace.lock'):
            s = self.state(sid)
            if s.get('discarded'):
                raise ValueError('This canvas was removed. Create a new canvas from the source line.')
            rev = int(rev or s['ready'])
            pack = read(self.revision(sid,rev)/'pack.json'); reg = pack['region']
            ws = read(self.ws/'workspace.json')
            already = next((r for r in ws['regions'] if r['name'] == reg['name'] and not r.get('pipeline_preview')), None)
            source = self.region(s['line']) if not s['active'] else read(self.revision(sid,s['active'])/'pack.json')['region']
            if not already:
                pending = self.revision(sid,rev)/('labels_'+uuid.uuid4().hex)
                from annotator_compare import RegionIndex
                index = RegionIndex(self.ws, reg)
                report(text='Preparing canvas geometry for annotation transfer')
                index.cache_frames()
                report(text=f'Transferring annotations from {source["name"]}')
                receipt = self.transfer(source, pack, pending, index=index)
                receipts = [receipt]
                candidates = read(self.revision(sid,rev)/'sources.json').get('sources',[]) if (self.revision(sid,rev)/'sources.json').exists() else []
                neighbor_sessions = {c['session'] for c in candidates if c.get('session')}
                # A comparison of an already accepted whole line may carry just that line's annotations.
                # Importing unrelated annotated strips can otherwise dominate preparation of an unchanged seed.
                for r in ws['regions'] if include_neighbor_labels else []:
                    if r['name'] == source['name'] or r['name'] == reg['name']:
                        continue
                    ex = r.get('exploration',{})
                    relevant = r.get('sheet') == s.get('sheet')
                    if ex.get('id') in neighbor_sessions:
                        relevant = ex['revision'] == self.state(ex['id']).get('active')
                    if relevant and (self.ws/'labels'/(r['name']+'_edits.jsonl')).exists():
                        report(text=f'Transferring annotations from {r["name"]}')
                        receipts.append(self.transfer(self.region(r['name']),pack,pending,merge=True,index=index))
                write(self.revision(sid,rev)/'labels.json', dict(sources=receipts, unresolved=sum(r['unresolved'] for r in receipts)))
                self.state(sid, unresolved_labels=sum(r['unresolved'] for r in receipts))
                (self.ws/'labels').mkdir(exist_ok=True)
                for path in pending.iterdir():
                    temp = self.ws/'labels'/(path.name+'.explore.tmp')
                    shutil.copy2(path, temp); os.replace(temp, self.ws/'labels'/path.name)
                ws['regions'] = [r for r in ws['regions'] if r['name'] != reg['name']] + [reg]
                write(self.ws/'workspace.json', ws)
            view_anchor = None
            if anchor:
                ar=int(np.clip(anchor[1],0,source['height']-2)); ac=int(np.clip(anchor[0],0,source['width']-2))
                P,n = frames_for_region(self.ws,source,np.array([ar]),np.array([ac]))
                from annotator_compare import RegionIndex
                rr,cc,_,_ = RegionIndex(self.ws,reg).match(P,n)
                if rr[0]>=0: view_anchor=[int(cc[0]),int(rr[0])]
            self.state(sid, active=rev, active_region=reg['name'], view_anchor=view_anchor)
            return reg['name']

    def undo(self, sid, anchor=None):
        s = self.state(sid)
        if s['status'] in ('running', 'queued'):
            raise ValueError('Cancel or finish the current operation before undo.')
        req = read(self.revision(sid, s['active'])/'request.json')
        if not req['parent']:
            raise ValueError('Already at the first revision.')
        return self.activate(sid, req['parent'], anchor)

    def unpublish(self, sid):
        with lock(self.directory(sid)/'session.lock'), lock(self.home/'workspace.lock'):
            ws = read(self.ws/'workspace.json')
            ws['exploration_publications'] = [p for p in ws.get('exploration_publications', []) if p['id'] != sid]
            for r in ws['regions']:
                if r.get('exploration', {}).get('id') == sid:
                    r['exploration']['draft'] = True
            write(self.ws/'workspace.json', ws)
            self.state(sid, published=0)

    def publish(self, sid):
        with lock(self.directory(sid)/'session.lock'), lock(self.home/'workspace.lock'):
            s = self.state(sid)
            if s.get('discarded'):
                raise ValueError('This canvas was removed. Create a new canvas from the source line.')
            rev = s['active']; rd = self.revision(sid,rev)
            pack = read(rd/'pack.json'); name = pack['region']['name']
            ws = read(self.ws/'workspace.json')
            target = next(r for r in ws['regions'] if r['name'] == name)
            # Exclude overlapping *source* training pixels through the same normal/tangent gate.
            from annotator_compare import RegionIndex
            index = RegionIndex(self.ws, target); valid = index.valid
            held_target = np.zeros(valid.shape, bool)
            publication_dir = rd/'publications'/uuid.uuid4().hex
            publication_dir.mkdir(parents=True)
            masks = {}
            for r in ws['regions']:
                if r['name'] == name or r.get('scroll') != s['scroll'] or r.get('preview') or r.get('pipeline_preview') or r.get('exploration',{}).get('draft'):
                    continue
                src = self.region(r['name']); sv = np.asarray(Image.open(self.ws/src['dir']/'valid.png')) > 0
                held = np.zeros(sv.shape, bool)
                for _, (x0,y0,x1,y1), _ in A.no_train_parts(src, ws.get('no_train_areas', [])):
                    held[y0:y1,x0:x1] = True
                if src.get('physical_no_train'):
                    held |= A.exploration_mask(src['physical_no_train'], dict(src,path=self.ws/src['dir']), sv.shape)
                mask = np.zeros(sv.shape, bool)
                for y in range(0, sv.shape[0], 64):
                    rr, cc = np.nonzero(sv[y:y+64]); rr += y
                    if not len(rr):
                        continue
                    P, n = frames_for_region(self.ws, src, rr, cc)
                    tr,tc,_,_ = index.match(P,n)
                    mask[rr[tr >= 0],cc[tr >= 0]] = True
                    q = (tr >= 0) & held[rr,cc]
                    held_target[tr[q],tc[q]] = True
                if mask.any():
                    mp = publication_dir/(r['name']+'.png')
                    Image.fromarray(mask.astype('uint8')*255).save(mp)
                    masks[r['name']] = dict(path=str(mp), geometry=geometry_identity(dict(src,path=self.ws/src['dir'])))
            receipt = dict(id=sid, revision=rev, region=name, excludes=masks, utc=now())
            write(rd/'publication.json', receipt)
            publications = [p for p in ws.get('exploration_publications', []) if p['id'] != sid]
            publications.append(receipt)
            for r in ws['regions']:
                if r.get('exploration',{}).get('id') == sid:
                    r['exploration']['draft'] = r['name'] != name
            if held_target.any():
                from scipy.ndimage import binary_dilation
                # Carry a one-cell correspondence margin; training's normal hold-out buffer remains in force.
                hp = publication_dir/'held_out.png'
                Image.fromarray(binary_dilation(held_target).astype('uint8')*255).save(hp)
                target['physical_no_train'] = dict(path=str(hp), geometry=geometry_identity(dict(target,path=self.ws/target['dir'])))
            else:
                target.pop('physical_no_train', None)
            ws['exploration_publications'] = publications
            write(self.ws/'workspace.json', ws)
            self.state(sid, published=rev)


def uv_origin(meta):
    # Filled in from the native exporter contract, not from image matching.
    for key in ('uv_origin', 'uv_min'):
        if key in meta:
            origin = list(map(float, meta[key]))
            if len(origin) != 2 or not all(math.isfinite(v) for v in origin):
                raise ValueError('tifxyz UV origin must contain two finite coordinates')
            return origin
    raise ValueError(f'tifxyz metadata has no UV origin: {list(meta)}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workspace', default=str(A.ws_dir()))
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('create'); p.add_argument('line'); p.add_argument('rect', type=int, nargs='*'); p.add_argument('--closeup')
    p.add_argument('--new', action='store_true')
    p = sub.add_parser('grow'); p.add_argument('sid'); p.add_argument('direction', choices=['left','right','up','down','all','target'])
    p.add_argument('mm', type=float, nargs='?', default=2); p.add_argument('--rect', type=int, nargs=4)
    p.add_argument('--parent', type=int)
    p.add_argument('--target', type=float, nargs=2)
    p = sub.add_parser('repair');p.add_argument('sid');p.add_argument('--rect',type=int,nargs=4,required=True)
    p.add_argument('--parent',type=int,required=True)
    p = sub.add_parser('step'); p.add_argument('sid'); p.add_argument('rev', type=int); p.add_argument('step')
    p.add_argument('--attempt')
    for cmd in ('refine', *fibers.OPERATIONS, 'activate','undo','publish','unpublish','cancel','discard','retry','status'):
        p = sub.add_parser(cmd); p.add_argument('sid')
        if cmd in ('activate','undo'): p.add_argument('--anchor',type=float,nargs=2)
        if cmd in fibers.OPERATIONS: p.add_argument('--parent',type=int)
    args = ap.parse_args(argv); e = Explorer(args.workspace)
    if args.command == 'create':
        if args.rect and len(args.rect) != 4:
            ap.error('create needs x0 y0 x1 y1')
        print(e.request(args.line, args.rect, args.closeup, force=args.new))
    elif args.command == 'grow':
        print(e.new_revision(args.sid, 'grow', args.direction, args.mm, args.rect, args.parent, args.target))
    elif args.command == 'refine':
        print(e.new_revision(args.sid, 'refine'))
    elif args.command == 'repair':
        print(e.new_revision(args.sid,'repair',rect=args.rect,parent=args.parent))
    elif args.command in fibers.OPERATIONS:
        print(e.new_revision(args.sid, args.command, parent=args.parent))
    elif args.command == 'step':
        e.run(args.sid, args.rev, args.step,args.attempt)
    elif args.command == 'status':
        print(json.dumps(e.state(args.sid), indent=1))
    elif args.command in ('activate','undo'):
        print(getattr(e,args.command)(args.sid,anchor=args.anchor))
    else:
        print(getattr(e, args.command)(args.sid))


if __name__ == '__main__':
    main()
