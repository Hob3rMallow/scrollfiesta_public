"""Close-up splice (2026-10-09, user: "let me select a box in the annotator and run ink_closeup on it. then pack it
back into the strip" -- "you'd better give me a way to preview the output before accepting the swap, too" -- "I
suggest that we remove the old piece (and its annotations) from the existing ribbon - just mask it. That way we don't
double train" -- "don't worry about transferring the strokes").

A box on an annotator strip (a line region of a sheet; crop px [x0, y0, x1, y1]) becomes a close-up packed into that
strip in place of the box:
  request  the box's sheet rect (the strip's fragments inside it) and the pieces that leave the strip: every piece
           with at least DROP_SHARE of its papyrus on the strip inside the box; the chain queued on the orchestrator;
  closeup  the frozen ink_closeup (C) seeded with that rect, then completion passes on the sheet's whole bottom-up run
           (scripts/first_letters/fl_squares.py);
  render   the final pass as ONE tifxyz, villa vc_render_tifxyz (21 layers + CT) and the layer-order check
           (fl_submission.py surface, render, orient: fl_squares_submit.py prep);
  ink      the strip's own base model, best quality, on that render (fl_squares_submit.py ink; any free card);
  stage    a window of the render that holds the box's papyrus (3-D: the box's sheet cells against the
           close-up's cells, expanded by the native strip planner to retain required pieces), appended to the sheet grid -- new chunk files of
           the sheet volume, a '<raster>.closeups.json' window for its mask, CT page and published map
           (readerv2_annotate.Appended), a tifxyz block in the volume report for the label tools -- and the PREVIEW:
           the strip around the box with the close-up in and the old pieces gone (readerv2_annotate.py config
           'closeup_previews'; never trained on). The CT block goes through the sheet's own contrast window (put_ct:
           the sheet's sheet_layers --stretch-values), and the SIGNAL AUDIT (signal_audit.json; user 2026-10-09: "make
           sure it doesn't *compress* signal") compares the paste with the strip at the same 3-D papyrus -- letter
           scale, the 21 layers' contrast and depth scale, the CT page's contrast -- and refuses a close-up that
           rescales any of them;
  accept   the patch into the sheet entry ('patches'), every stroke on the replaced papyrus erased (one exact-run
           erase record per affected strip; the old files kept under labels/closeups/<id>/before/), the affected
           strips rebuilt, the preview gone;
  discard  the preview gone, nothing else changed (the appended window stays, unreferenced).
State: <workspace>/closeups/<id>/state.json (the annotator reads it); outputs: output/annotator_closeups/<id>/.
Python here only plans, links and moves pixels between files; the surfaces, renders and maps are the C tools',
vc_render's and the ink model's.

    closeup_splice.py request <line> <x0> <y0> <x1> <y1> [--no-submit] [--hold-stage] [--improve <hours>]
    closeup_splice.py closeup|render|ink|stage|accept|discard <id>
    closeup_splice.py basemap <id>     -- the base maps of the lines its accept rebuilt, on a card (the accept queues it)
    closeup_splice.py status | reink-all | keep-current [hours]
    closeup_splice.py audit [id ...]   -- the signal audit (staged and accepted close-ups by default)
    closeup_splice.py fix-ct [id ...]  -- CT blocks appended raw put under the sheet's contrast window
    closeup_splice.py restore-pieces <id> [--erase-stale]  -- an accepted close-up cut back to the pieces it carries:
                                       the others back on the strip with their erased strokes; --erase-stale also
                                       erases strokes painted during the accept on the kept patch (old papyrus)
    closeup_splice.py remap-ft <id>    -- the newest fine-tune mapped on the papyrus a restore put back (GPU)
    closeup_splice.py regrow <line> ...  -- lines left shorter than their close-ups rebuilt at full height; ft_maps
                                       padded and each packed close-up's fine-tune map filled in its patch
    closeup_splice.py improve <id> [hours]  -- improve a close-up for a fixed time (default 2 h): rounds of
                                       close-up variations scored on geometry only; the best is staged as the preview
    closeup_splice.py improve-stop <id>      -- end an improve loop after its current round
    closeup_splice.py --selftest
"""
import csv
import datetime
import errno
import json
import math
import re
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
sys.path.insert(0, str(ROOT / 'scripts' / 'first_letters'))
import fragment_turn as FT  # noqa: E402  -- a fragment's turn (2026-10-24): crop px <-> sheet px through it
import readerv2_annotate as A  # noqa: E402  -- config, workspace, fragments, read_rect, Appended
import line_stack as LS  # noqa: E402  -- windowed packs (no stack.npy)
import label_port as LP  # noqa: E402  -- Sheet (sheet pixel -> 3-D), bilinear_frame, replay, masks_png
import fl10_ink_hunt as H  # noqa: E402
import closeup_fibers as fibers
import closeup_mask
from workspace_lock import (write_json_atomic, write_bytes_durable, locked, proc_created, holder_alive,  # noqa: E402
                            global_writer_gate, LockBusy)
import closeup_writers as writers
sys.path.insert(0, str(ROOT / 'scripts'))
from pipeline_progress import Progress, estimate, report, run_logged
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names
import annotator_artifacts as artifacts

Image.MAX_IMAGE_PIXELS = None
PY = TE.venv_python()
ME = Path(__file__).resolve()
ANNOTATE = ROOT / 'scripts/ink/readerv2_annotate.py'
ORCH = os.environ.get('ORCH_URL', 'http://127.0.0.1:' + os.environ.get('ORCH_PORT', '8790'))
OUT = ROOT / 'output' / 'annotator_closeups'
CHUNK = 128                 # the sheet volumes' chunk edge (whole-depth chunks)
DROP_SHARE = 0.5            # a piece with at least this share of its strip papyrus inside the box leaves the strip
MATCH_VOX = 4.0             # a box cell and a close-up cell this close in 3-D are one papyrus point (wraps >= 7 apart)
SAMPLE_PX = 16              # the box's papyrus sampled every SAMPLE_PX px to place the window
MIN_MATCHED = 0.3           # below this share of the box's papyrus found on the close-up, nothing is staged
CARRY_MIN = 0.9             # a piece leaving the strip must be physically present in the retained close-up for this
# 2026-10-24 (the user rejected cu20261024T203929Z_2b6327: its pasted window came back half new material, 7% of it
# adopted from four assembly regions shown in other lines, and nothing had measured it): duplication_check classes
# every window cell by its chart's assembly region (own / adopted / grown) and gates the share of the window that is
# papyrus the annotator already shows in another line
DUP_STEP_PX = 4             # the cell lattice of that check
DUP_MAX = 0.25              # the cells on regions displayed elsewhere are trimmed from the paste (2b6327: 6.6% of its
                            # window, 3346de: 3.2%); above this share the close-up sits on another line's papyrus: refused
                            # share of its papyrus in the box -- else nothing is staged (2026-10-09: the line10 box of
                            # pieces 1966 + 1968 had a close-up of 1966 alone; the accept took 1968 off the strip)
CARRY_PX = 512              # fast translation check; larger displacements need full physical correspondence (pieces
                            # measured on the first 9 close-ups: p99 <= 170 px, max 276 px over 2-20k px boxes)
PREVIEW_MARGIN = 600        # strip px shown on each side of the box and the dropped pieces in the preview
MIN_BOX_PX = 256
REQUEST_LOCK_WAIT_S = 1800  # a request waits this long for another request's dedupe transaction: the holder's few
                            # small writes can stall on D: for minutes (2026-10-13: 6888, 7005 and 7006 gave up after
                            # the old 30 s while the user requested several boxes at once)
WAIT_CLAIM_GB = 1.0         # an orchestrator job's memory claim while it only waits (a lock, a quiet workspace)
CHILD_STALL_S = 120         # a child that printed a Python traceback and then wrote nothing this long has failed
DEFAULT_RENDER = dict(num_slices=21, slice_step=1, flip_normals=True, cache_gb=24, threads=32, ct_composite=[-4, 4])
# orchestrator claims (reservations; mem_cap is off) from the measured peaks of 2026-10-09/10 (vesuvius-c-1f, the user:
# "do the close-ups really take 90 GB?"): closeup median 51.9 / max 70.8 GB over 11 jobs (it grows with the box),
# render max 23.3, ink max 6.7, stage max 29.3 (under its old 24 GB claim); was 90 / 40 / 24 / 24.
# Threads stay the tools' own counts: the orchestrator exports a job's claim as OMP_NUM_THREADS / VESUVIUS_THREADS, so a
# smaller claim would also shrink the tools.  Measured use (2026-10-13, scripts/orchestrator_claim_audit.py): closeup
# mean 8.66 / max 11.59 cores over 47 jobs, render 1.48 / 2.49 over 24, preview 0.18 / 0.53, ink 0.69 / 1.05, stage
# 0.26 / 1.44 -- the admission claim belongs to the orchestrator's autopilot (learned like memory), not to these constants.
STEPS = (('closeup', dict(mem_gb=76, threads=16, gpu='none'), {}),
         ('render', dict(mem_gb=28, threads=32, gpu='none'), {}),
         ('preview', dict(mem_gb=8, threads=4, gpu='none'), {}),
         # ink: 24 GB (2026-10-16: main_p30m, the configured base, batch 64, hit an 8 GB claim on PHerc0306B close-up
         # cu20261016T053307Z_8e67e2 -- 'bad allocation' in conv3d; the line base maps take ~10-15 GB)
         ('ink', dict(mem_gb=24, threads=8, gpu='any'), {'RV2A_GPU_FRACTION': '0'}),
         # Placement, packing and comparison are CPU work. A separate GPU job adds preview base maps after staging.
         ('stage', dict(mem_gb=32, threads=8, gpu='none'), {}))
PREVIEW_RES = next(r for s, r, _ in STEPS if s == 'preview')
INK_RES, STAGE_RES = (next(r for s, r, _ in STEPS if s == name) for name in ('ink', 'stage'))
# closeup_place v19 (capability closeup-ink-compute, 2026-11-03): the chain's ink step is a card-less controller -- its
# inference is cmd_ink's child job (scripts/orchestrator/compute.py), placed by capacity with INK_RES -- measured under
# its own key (closeup:ink_controller:<sheet>), so the inference's learned peaks stay the child's
INK_CONTROLLER_RES = dict(mem_gb=8, threads=2, gpu='none')


def render_memory_gb(rect):
    """Reserve for dense raster intermediates as well as the RAW/mesh working set.

    The 28 GiB small-close-up claim was exceeded by line 7 (43.46 GiB before CT).
    An additional 80 bytes per selected pixel gives that full-line render 50 GiB.
    """
    pixels = max(0, rect[2]-rect[0]) * max(0, rect[3]-rect[1]) if rect else 0
    gib = 1 << 30
    return 28 + (pixels * 80 + gib - 1) // gib


def render_job_resources(cid, req, resources, *, final_surface=True):
    """Group render histories by the actual native RAW box, canvas, mesh and frozen tools."""
    import closeup_render_memory as memory
    base=OUT/cid;summary_path=base/(cid+'_closeup_summary.json')
    cfg=H.read(base/'closeup_config.json') if (base/'closeup_config.json').exists() else {}
    tools=(req.get('fiber') or {}).get('tools') or (req.get('repair') or {}).get('tools') or {}
    engine=tools.get('fiber_closeup') or tools.get('ink_closeup') or {}
    engine=engine.get('sha256') or engine.get('path') or cfg.get('ink_closeup') or 'unknown'
    size=None
    if final_surface and summary_path.exists():
        summary=H.read(summary_path)
        surface=Path(summary['final_dir'])/(summary['final_stem']+'_surface.vmesh')
        if surface.exists():
            size=memory.surface_size(surface)
    plan=memory.plan(size,sheet=req['sheet'],engine=engine,threads=resources['threads'],
                     fallback_gb=render_memory_gb(req['rect']),
                     cache_gb=(cfg.get('render') or DEFAULT_RENDER).get('cache_gb',24))
    # Pending meshes do not share completed-size histories. The final prerequisite
    # refreshes this key before its render dependent can become runnable.
    if size is None:
        pixels=max(0,req['rect'][2]-req['rect'][0])*max(0,req['rect'][3]-req['rect'][1])
        plan['mem_key']+=f':selected-pixels-{memory.bucket(pixels)}'
    write_json(base/'render_memory_plan.json',plan)
    ceiling=resources.get('mem_max_gb',CLOSEUP_MAX_GB)
    # The legacy close-up ceiling can be smaller than a completed render's
    # native RAW box and raster. Let that measured plan set its own ceiling;
    # preserve separately configured limits, including zero (unbounded).
    if plan['complete'] and ceiling==CLOSEUP_MAX_GB:
        ceiling=max(ceiling,plan['mem_gb'])
    return dict(measured_memory(resources,'render',req['sheet'],max_gb=ceiling),
                mem_gb=plan['mem_gb'],mem_key=plan['mem_key'])


def refresh_render_resources(cid, req):
    """Resize this draft's waiting render, including an undersized legacy ceiling."""
    jid=state(cid).get('jobs',{}).get('render')
    if not jid:
        return
    try:
        with urllib.request.urlopen(f'{ORCH}/api/jobs/{jid}',timeout=30) as response:
            job=json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code==404:return
        raise
    job=job.get('job',job)
    if job.get('state') not in ('queued','held'):
        return
    if job.get('owner')!='annotator' or job.get('argv',[])[-2:]!=['render',cid]:
        raise ValueError('Refusing to resize a render job owned by another request')
    resources=render_job_resources(cid,req,job['resources'])
    update={key:resources[key] for key in ('mem_gb','mem_key')}
    if resources['mem_max_gb']!=job['resources'].get('mem_max_gb',0):
        update['mem_max_gb']=resources['mem_max_gb']
    request=urllib.request.Request(f'{ORCH}/api/jobs/{jid}/memory',data=json.dumps(update).encode(),
                                   headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(request,timeout=30) as response:
        changed=json.load(response)
    write_json(OUT/cid/'render_memory_update.json',dict(job=jid,before=job['resources'],requested=update,
               response=changed,utc=H.now()))


CLOSEUP_PAGED_GB = 56     # the closeup claim when ink_closeup pages the sheet (measured peaks 26.4 / 46.8 GB, +20%)
CLOSEUP_PEAK_MARGIN = 1.15  # a sheet's claim over its highest measured closeup peak (closeup_peaks.json)
CLOSEUP_MAX_GB = 120      # never more: 383.5 GB of commit on this machine; the highest closeup peak measured is 82.7 GB
CLOSEUP_MIN_GB = 16       # never less once a sheet has measured peaks (2026-10-25; the smallest measured: 3.7 GB)


def closeup_memory_gb(x):
    """The closeup step's claim for close-up context `x` (layout, pool, tools): STEPS' 76 GB for a whole read, else
    CLOSEUP_PAGED_GB when the engine pages (ink_closeup_20261013_paged and later) and the layout and every bottom-up
    pool have a current <vmesh>.chartidx (written by the first close-up on the sheet, or ink_closeup --build-index).
    2026-10-13 (the user: "I refuse to believe they actually TAKE 76 gb"): the paged reads peaked at 26.4 GB (PHerc1218
    line07, was 42.0) and 46.8 GB (PHerc0211 line04, was 70.0) with byte-identical surfaces
    (output/closeup_paging_ab_20261013)."""
    whole = next(r for s, r, _ in STEPS if s == 'closeup')['mem_gb']
    try:
        m = re.search(r'ink_closeup_(\d{8})', str(Path(x['tools']['ink_closeup']).parent.name))
        if not m or m.group(1) < '20261013':
            return whole
        dirs = [Path(x['layout'])] + [Path(p) for p in x.get('pool', []) if isinstance(p, str)]
        for d in dirs:
            v, i = d / 'stage6_repaired.vmesh', d / 'stage6_repaired.vmesh.chartidx'
            if not i.is_file() or i.stat().st_mtime < v.stat().st_mtime:
                return whole
    except (KeyError, TypeError, OSError):
        return whole
    return CLOSEUP_PAGED_GB


def peaks_path():
    return ws() / 'closeups' / 'closeup_peaks.json'


def closeup_claim_gb(sheet, x, peaks=None):
    """The closeup step's claim on `sheet`: the context's default (closeup_memory_gb) raised to CLOSEUP_PEAK_MARGIN x the
    highest peak a closeup step on this sheet has measured (closeup_peaks.json, by record_closeup_peak), at most
    CLOSEUP_MAX_GB. 2026-10-13: the paged default let five PHerc0211 fix2 close-ups in at once that peaked at 65-83 GB
    each, and the machine's commit ran out (0.4 GB free of 383.5); PHerc1218's peak 48-52 GB."""
    base = closeup_memory_gb(x)
    try:
        seen = (peaks if peaks is not None else H.read(peaks_path())).get(sheet) or []
    except (OSError, ValueError):
        seen = []
    if not seen:
        return base
    # 2026-10-25: a sheet's measured peaks set the claim in BOTH directions (was: never below the paged/whole-read
    # default, so the PHerc0358 32^3, measured at 14.3 GB, kept claiming 56-76 at the head of the queue); the floor
    # CLOSEUP_MIN_GB covers a peak measured on a trivially small close-up
    return float(min(CLOSEUP_MAX_GB, max(CLOSEUP_MIN_GB, math.ceil(max(seen) * CLOSEUP_PEAK_MARGIN))))


def measured_memory(res, step, sheet, tolerance='low', max_gb=None):
    """A step's resources sized by the orchestrator from what the SAME step on the SAME sheet measured (mem_mode auto:
    docs/orchestrator.md "Automatic memory"; `low` = the load-weighted 98th percentile of the last 14 days, +10%,
    shrinking below the fallback after three successful runs).  res['mem_gb'] stays as the cold-start fallback and
    the ceiling is CLOSEUP_MAX_GB.  2026-10-25 (the user: "our memory commitments appear to be a sack of lies"): the
    hand-set claims were wrong both ways on the PHerc0358 32^3 -- fiber_complete claimed 110 GB and peaked at 15-29,
    the base maps claimed 24 and peaked at 87 -- and the 110 GB claim at the head of the queue held every close-up
    behind it while 139 GB of the box was free."""
    return dict(res, slots=list(res.get('slots') or []), mem_mode='auto', mem_key=f'closeup:{step}:{sheet}',
                mem_tolerance=tolerance, mem_max_gb=float(max_gb if max_gb is not None else CLOSEUP_MAX_GB))


def add_peak(path, sheet, peak, keep=20):
    """closeup_peaks.json: `peak` (GB) appended under `sheet`, the last `keep` kept; one writer at a time."""
    path = Path(path)
    with locked(path.with_suffix('.lock')):
        d = H.read(path) if path.exists() else {}
        d[sheet] = (list(d.get(sheet) or []) + [round(float(peak), 1)])[-keep:]
        write_json(path, d)
    return d[sheet]


def record_closeup_peak(cid):
    """The closeup job's measured peak (the orchestrator's record of it) into closeup_peaks.json under the close-up's
    sheet; best effort -- a claim hint, never a failure of the step that calls it (render, right after the closeup)."""
    try:
        jid = (state(cid).get('jobs') or {}).get('closeup')
        if not jid:
            return None
        job = json.loads(urllib.request.urlopen(f'{ORCH}/api/jobs/{int(jid)}', timeout=30).read())
        peak = float(job.get('mem_peak_gb') or 0)
        if peak <= 0:
            return None
        add_peak(peaks_path(), H.read(cdir(cid) / 'request.json')['sheet'], peak)
        return peak
    except Exception as e:                                # noqa: BLE001
        log(f'{cid}: the closeup peak was not recorded ({e!r})')
        return None


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(p, obj):
    write_json_atomic(p, obj)


def rel(p):
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def ws():
    return A.ws_dir()


def ws_lock():
    """Legacy/full-workspace maintenance lock; ordinary writers use closeup_writers' region scopes."""
    return ws() / 'closeups' / 'workspace.lock'


def cdir(cid):
    return ws() / 'closeups' / cid


def state(cid):
    return H.read(cdir(cid) / 'state.json')


# A close-up's state.lock waits while another command holds it (2026-11-06, vesuvius-c-7e; the user: close-ups must not
# depend on disk contention or storage speed).  It used to fail after 30 s: with every state write flushed to the disk, a
# saturated disk made a request's posting loop and its first step's set_state outlast that wait (two whole-chart close-ups
# failed on 11-06 21:02-21:14).  The lock is an OS byte lock, released by the OS when its holder exits, so the wait cannot
# outlive a dead holder; a live one only delays the step, which says so on its status line.
STATE_LOCK_WAIT_S = None


def lock_wait_report(what, every_s=30.0):
    """locked()'s on_wait: one '[orch] status' line when a wait begins, then one every every_s seconds of it."""
    seen = {'t0': None, 'last': None}

    def on_wait(path):
        now = time.monotonic()
        if seen['t0'] is None:
            seen['t0'] = now
        if seen['last'] is None or now - seen['last'] >= every_s:
            seen['last'] = now
            report(text=f'Waiting for {what} ({now - seen["t0"]:.0f} s; another command is writing it)')
    return on_wait


def set_state(cid, **kw):
    p = cdir(cid) / 'state.json'
    with locked(p.with_suffix('.lock'), timeout=STATE_LOCK_WAIT_S, on_wait=lock_wait_report(f'close-up {cid} state')):
        s = H.read(p) if p.exists() else {}
        # A worker finishing after Cancel must not resurrect the draft. Retry explicitly clears the flag.
        if s.get('cancel_requested') and kw.get('cancel_requested', True):
            if kw.get('state') not in (None, 'cancelled', 'discarding', 'discarded'):
                for key in ('state', 'error', 'failed_step'):
                    kw.pop(key, None)
        s.update(kw)
        s['updated_utc'] = H.now()
        write_json(p, s)
    return s


def orch_claim_gb(jid):
    """An orchestrator job's memory claim (GB)."""
    j = json.loads(urllib.request.urlopen(f'{ORCH}/api/jobs/{int(jid)}', timeout=30).read())
    return float(((j.get('job', j)).get('resources') or {}).get('mem_gb') or 0)


def orch_set_claim(jid, gb, reason):
    """An orchestrator job's memory claim set now (POST /api/jobs/ID/claim; a running job's lasts for its run)."""
    body = json.dumps(dict(mem_gb=float(gb), reason=reason, by='closeup_splice')).encode()
    req = urllib.request.Request(f'{ORCH}/api/jobs/{int(jid)}/claim', data=body,
                                 headers={'Content-Type': 'application/json'}, method='POST')
    urllib.request.urlopen(req, timeout=30).close()


class WaitClaim:
    """While an orchestrator job only waits (the workspace writer lock, a quiet workspace) its memory claim is
    WAIT_CLAIM_GB; its own claim comes back when the wait ends. 2026-10-13, the user: "maybe don't let close-ups
    allocate a claim to 32GB of memory when they're still waiting for a close-up writer" (a stage, a basemap and an
    accept held 32 + 32 + 24 GB that way while admission read -10 GB). Best effort: an orchestrator that does not
    answer never fails the step."""

    def __init__(self, why):
        self.why, self.jid, self.gb = why, os.environ.get('ORCH_JOB_ID'), None

    def lower(self):
        if self.gb is not None or not self.jid:
            return
        self.gb = 0.0
        try:
            gb = orch_claim_gb(self.jid)
            if gb > WAIT_CLAIM_GB:
                orch_set_claim(self.jid, WAIT_CLAIM_GB, f'only waiting: {self.why}')
                self.gb = gb
                log(f'orchestrator job {self.jid}: claim {gb:g} -> {WAIT_CLAIM_GB:g} GB while {self.why}')
        except Exception as e:                            # noqa: BLE001
            log(f'orchestrator job {self.jid}: claim not lowered ({e!r})')

    def restore(self):
        if self.gb:
            try:
                orch_set_claim(self.jid, self.gb, f'done waiting: {self.why}')
                log(f'orchestrator job {self.jid}: claim back to {self.gb:g} GB')
            except Exception as e:                        # noqa: BLE001
                log(f'orchestrator job {self.jid}: claim not restored ({e!r})')
        self.gb = None


def run_watched(argv, log_path, stall_s=None):
    """A child with its output appended to log_path; its exit code. A child that printed a Python traceback and has
    written nothing since for stall_s (CHILD_STALL_S) has failed even when its process never ends -- 2026-10-13, job
    6981: readerv2_annotate's build hit CUDA OOM and stayed stuck in the GPU driver's teardown (no threads, never
    exiting) while the accept waited on it, holding the workspace lock for an hour. Such a child is killed (this
    process only, never its tree) and counts as exit 1."""
    stall_s = CHILD_STALL_S if stall_s is None else stall_s
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'ab') as lf:
        start = lf.tell()
        child = subprocess.Popen([str(a) for a in argv], cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    size, since = -1, time.time()
    while True:
        try:
            return child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            now_size = log_path.stat().st_size
        except OSError:
            continue
        if now_size != size:
            size, since = now_size, time.time()
            continue
        if time.time() - since < stall_s:
            continue
        with open(log_path, 'rb') as f:
            f.seek(max(start, size - 16384))
            tail = f.read().decode('utf-8', 'replace')
        cut = tail.rfind('Traceback (most recent call last)')
        if cut < 0:
            continue
        ends = [ln for ln in tail[cut:].splitlines()[1:]
                if re.match(r'[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b', ln)]
        if not ends:
            continue
        log(f'{" ".join(str(a) for a in argv[2:5])}: crashed ({ends[-1][:200]}) and wrote nothing for {stall_s} s: '
            f'killed (pid {child.pid})')
        child.kill()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        return 1


class Lock:
    """An exclusive lock file '<pid> <utc> <creation time>': one close-up at a time appends to a sheet volume or edits
    the annotator config. A holder that is gone (killed or crashed: its __exit__ never ran) is taken over at once.
    2026-10-13: the old age rule (stale_s, 2 h) kept a killed accept's lock for two hours AND broke a live holder's after
    two, so two writers overlapped; stale_s stays for its callers and is unused. While it waits, an orchestrator job
    claims WAIT_CLAIM_GB (WaitClaim). wait_s=None keeps a committed update waiting until its turn."""

    def __init__(self, path, wait_s=900, stale_s=7200):
        self.path, self.wait_s, self.stale_s = Path(path), wait_s, stale_s

    def _take_over(self, text):
        """The lock file of a holder that is gone: renamed aside (one waiter wins), removed when it is still that
        holder's, handed back when a live writer's lock slipped in between."""
        grave = self.path.with_name(f'{self.path.name}.gone.{os.getpid()}.{uuid.uuid4().hex[:6]}')
        try:
            os.rename(self.path, grave)
        except OSError:
            return
        try:
            same = grave.read_text() == text
        except OSError:
            same = False
        if same:
            grave.unlink(missing_ok=True)
            log(f'{self.path.name}: its holder {text.split()[0] if text.split() else "(empty)"} is gone; taken over')
            return
        try:
            os.rename(grave, self.path)
        except OSError:
            log(f'{self.path.name}: a live lock moved aside by mistake could not go back: {grave.name}')

    def __enter__(self):
        # Waiting behind a legacy PID owner must not hold the exclusive gate and block unrelated scoped work.
        self._take_owner()
        wait = None
        def waiting(path):
            nonlocal wait
            if wait is None:
                wait = WaitClaim('it waits for whole-workspace maintenance')
            wait.lower()
        self._gate = global_writer_gate(self.path, timeout=self.wait_s, on_wait=waiting)
        try:
            self._gate.__enter__()
        except LockBusy as exc:
            self.path.unlink(missing_ok=True)
            raise SystemExit(str(exc)) from exc
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise
        finally:
            if wait is not None:
                wait.restore()
        return self

    def _take_owner(self):
        t0 = time.time()
        next_note = t0
        waited = False
        wait = WaitClaim(f'it waits for {self.path.name}')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f'{os.getpid()} {H.now()} {proc_created(os.getpid()) or 0}'.encode())
                os.close(fd)
                wait.restore()
                if waited:                                # 2026-11-20: the annotator stops showing it as waiting
                    report(text=f'Got its turn at {self.path.name} after {int(time.time() - t0)} s')
                return self
            except FileExistsError:
                try:
                    text = self.path.read_text()
                    young = time.time() - self.path.stat().st_mtime < 30
                except OSError:
                    time.sleep(0.2)                       # released or being replaced: look again
                    continue
                if (text.strip() or not young) and not holder_alive(text):     # (a young empty lock is being written)
                    self._take_over(text)
                    time.sleep(0.2)
                    continue
                parts = text.split()
                holder = (f'pid {parts[0]} since {parts[1][11:19]} UTC' if len(parts) > 1 and len(parts[1]) >= 19
                          else 'another writer')
                if self.wait_s is not None and time.time() - t0 >= self.wait_s:
                    wait.restore()
                    # 2026-11-20 (the user): say that the step only waited for the lock, not that its work failed
                    raise SystemExit(f'{self.path}: gave up waiting for this lock after {self.wait_s} s (held by '
                                     f'{holder}); the step itself did not fail')
                wait.lower()
                waited = True
                if time.time() >= next_note:
                    limit = '' if self.wait_s is None else f' of at most {self.wait_s} s'
                    report(text=f'Waiting for its turn at {self.path.name}, held by {holder} '
                                f'({int(time.time()-t0)} s{limit})')
                    next_note = time.time() + 30
                time.sleep(2)

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except OSError:
            pass
        self._gate.__exit__(*exc)


CONTEXTS = TE.config_file('configs/annotator/closeup_contexts.json', 'CLOSEUP_CONTEXTS')   # {sheet: the close-up context}


def sheet_entry(cfg, sheet):
    """The annotator config's entry of a sheet; its close-up context (the assembled run's layout and bottom-up pool,
    the raw volume, the axis, the tools and the strip's base model) from CONTEXTS, else the entry's own 'closeup'."""
    s = next((s for s in cfg.get('sheets', []) if s['sheet'] == sheet), None)
    if s is None:
        raise SystemExit(f'{sheet}: no annotator sheet entry')
    own = s.get('closeup') or {}
    ctx = own if own.get('portable_handoff') else (H.read(CONTEXTS).get(sheet) if CONTEXTS.exists() else None) or own
    if not ctx:
        raise SystemExit(f'{sheet}: no close-up context ({rel(CONTEXTS)}: layout, pool, raw, axis, tools, model)')
    # Resolve new requests from the engine registry; existing requests keep their frozen config.
    sys.path.insert(0, str(ROOT / 'scripts'))
    import engine_audit
    ctx = dict(ctx, tools=dict(ctx['tools']))
    if (cfg.get('sheet_fiber_bundles') or {}).get(sheet):
        # Bind the selected sheet's transported data before request capture.
        # A field stage must never discover a later mutable global catalog.
        ctx['fiber_bundles'] = deepcopy(cfg['sheet_fiber_bundles'][sheet])
    for key, role in (('ink_closeup', 'ink_closeup'), ('vmesh_tifxyz', 'tifxyz'), ('vc_render', 'vc_render')):
        ctx['tools'][key] = engine_audit.resolve(role)['path']
    return dict(s, closeup=ctx)


def busy_annotator_jobs(scroll=None):
    """Running orchestrator jobs of readerv2_annotate.py (retrains, maps, builds): a new region or a rebuilt strip
    under one of them races it (vesuvius-c-1f, 2026-10-09: a run lists workspace.json's regions when it maps them).
    scroll: only jobs of that scroll, or naming none (2026-10-09: a PHerc1203 accept waited out a PHerc0211 retrain's
    maps -- holding the workspace lock, so every close-up stage and discard queued behind it)."""
    try:
        jobs = json.loads(urllib.request.urlopen(f'{ORCH}/api/jobs', timeout=60).read())
    except Exception:
        return []
    out = []
    for j in jobs:
        tags = j.get('tags') or []
        if j.get('state') != 'running' or 'closeup' in tags:
            continue
        try:
            argv = ' '.join(json.loads(urllib.request.urlopen(f"{ORCH}/api/jobs/{j['id']}", timeout=30).read())
                            .get('argv', []))
        except Exception:
            argv = ''
        # These map workers read/install under the same region locks as acceptance
        # and reject changed inputs. Waiting for them while owning a region creates
        # a cycle: their CPU coordinator must wait for this accept to release it.
        # Keep compatibility with already-running workers carrying the old retrain tag.
        if 'parallel-ink-maps' in tags and 'ink_round_parallel.py' in argv:
            continue
        name = j.get('name') or ''
        if ('readerv2_annotate' in argv or 'readerv2_annotate' in name or 'retrain' in tags or 'retrain' in argv
                or 'retrain' in name.lower()):            # incl. the no-folds drivers (retrain_all_0211.py)
            text = ' '.join(tags) + ' ' + name + ' ' + argv
            named = {m.lower() for m in re.findall(r'pherc\d{4}', text, re.I)}
            # another scroll's run: it names a scroll and never this one. 2026-10-31: the test was `scroll not in
            # named` on 'pherc\d{4}' matches, so a lettered scroll (every live request: PHerc0306B) never matched its
            # own jobs ('pherc0306'), and its accepts never waited for its retrains; a substring of the job's text
            if scroll and named and scroll.lower() not in text.lower():
                continue
            out.append(j['id'])
    return out


def wait_quiet(cid, what, scroll=None):
    """Wait while a readerv2_annotate job (of this scroll, or of no named scroll) runs (said every 5 min); an
    orchestrator job claims WAIT_CLAIM_GB meanwhile (WaitClaim)."""
    said = 0.0
    wait = WaitClaim(f'{what} waits for running annotator jobs')
    try:
        while True:
            busy = busy_annotator_jobs(scroll)
            if not busy:
                return
            wait.lower()
            if time.monotonic() - said > 300:
                log(f'{cid}: {what} waits for running annotator jobs {busy}')
                set_state(cid, waiting=f'{what}: annotator jobs {busy} running')
                said = time.monotonic()
            time.sleep(30)
    finally:
        wait.restore()


def wait_settled(paths, quiet_s=5.0, limit_s=120.0):
    """Until none of the files changed for quiet_s (the annotator saving a line it just left), at most limit_s."""
    t0, last, stamp = time.time(), None, time.time()
    while time.time() - t0 < limit_s:
        now = [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in paths]
        if now != last:
            last, stamp = now, time.time()
        elif time.time() - stamp >= quiet_s:
            return True
        time.sleep(1.0)
    return False


def discarded(cid):
    try:
        s = state(cid)
        return s.get('cancel_requested') or s.get('state') in ('cancelled', 'discarding', 'discarded')
    except Exception:
        return False


CONFIG_REPLACE_WAIT_S = 600.0     # closeup_place_records.inc CP_REPLACE_WAIT_S: readers of the config waited out this long


def edit_config(cid, fn):
    """fn(cfg) on the annotator config, read fresh under the config lock; the old file kept beside the close-up."""
    # 2026-11-20 (the user: "close-ups should not fail waiting on the lock"): a committed edit waits for its turn
    with Lock(ws() / 'closeups' / 'config.lock', wait_s=None):
        cfg = A.config()
        back = OUT / cid / 'config_backups'
        back.mkdir(parents=True, exist_ok=True)
        shutil.copy2(A.CONFIG, back / f"readerv2_annotate_{time.strftime('%Y%m%d_%H%M%S')}.json")
        fn(cfg)
        # Every close-up command reads this config outside the lock. While one of them held it open, the 5 s replace
        # retry failed a discard after its turn came. Wait the readers out, as the native twin does.
        write_json_atomic(A.CONFIG, cfg, retry_s=CONFIG_REPLACE_WAIT_S, on_wait=lambda s: print(
            f'[orch] status Waiting for a reader to close {Path(A.CONFIG).name} ({s:.0f} s)', flush=True))


# ------------------------------------------------------------------------------------------------------ request
SEED_GAP = 512             # sheet px: a piece's part of the box joins the seed only this close to it


def box_on_sheet(frs, rect, valid):
    """The box's sheet rect and, per piece, the share of its papyrus on this strip that lies inside the box. The
    rect includes every piece the request would remove. Incidental parts of staying pieces join only within
    SEED_GAP on the sheet grid. Packed strip neighbours can be farther apart there; excluding a leaving piece
    guarantees a later coverage failure even for a whole-line request. None without papyrus; close-ups skipped."""
    x0, y0, x1, y1 = rect
    inside, total, rects = {}, {}, {}
    for f in frs:
        if f.get('closeup'):
            continue
        c0, r0, c1, r1 = f['crop']
        p = int(f['piece'])
        a0, b0, a1, b1 = max(c0, x0), max(r0, y0), min(c1, x1), min(r1, y1)
        if a0 >= a1 or b0 >= b1:
            continue
        m = closeup_mask.count(valid, (a0,b0,a1,b1))
        if not m:
            continue
        inside[p] = inside.get(p, 0) + m
        r = list(LS.source_rect(f, a0, b0, a1, b1))           # the box's part of the piece on the sheet (turn-aware)
        q = rects.get(p)
        rects[p] = r if q is None else [min(q[0], r[0]), min(q[1], r[1]), max(q[2], r[2]), max(q[3], r[3])]
    if not inside:
        return None, {}
    # A selected piece's denominator includes ALL of its strip fragments. Pieces
    # outside the selection cannot affect the answer and need no raster reads.
    for f in frs:
        p = int(f.get('piece', -1))
        if not f.get('closeup') and p in inside:
            total[p] = total.get(p,0) + closeup_mask.count(valid, f['crop'])
    shares = {p: round(inside[p] / max(1, total[p]), 4) for p in inside}
    required = {p for p in inside if shares[p] >= DROP_SHARE}
    order = sorted(inside, key=lambda p: -inside[p])
    order = order[:1] + sorted(order[1:], key=lambda p: p not in required)
    seed = list(rects[order[0]])
    for p in order[1:]:
        r = rects[p]
        if p in required or (r[0] - SEED_GAP < seed[2] and seed[0] < r[2] + SEED_GAP
                             and r[1] - SEED_GAP < seed[3] and seed[1] < r[3] + SEED_GAP):
            seed = [min(seed[0], r[0]), min(seed[1], r[1]), max(seed[2], r[2]), max(seed[3], r[3])]
    return seed, shares


def seed_on_layout(reg, seed):
    """box_on_sheet's rect in the layout's UV, the frame of every seed_box reader (the native seed, ink_closeup, the
    audits). Sheet-grid columns are that UV only on a grid at [0, 0]; a 250k-cut take-in's grid starts at its first
    kept piece (2026-10-28: PHerc0358 c32bk2gjd2r1 at u 309,062.79, where both close-ups seeded 0 of 517 M faces)."""
    path = reg.get('layers_report')
    grid = (H.read(ROOT/path).get('grid') or {}) if path else {}
    step = [float(x) for x in grid.get('step_uv', [1, 1])]
    if step != [1.0, 1.0]:
        raise ValueError(f"{reg.get('sheet')}: close-ups need a sheet grid of 1 px per voxel, not {step}")
    u0, v0 = (float(x) for x in grid.get('origin_uv', [0, 0]))
    if seed is None or not (u0 or v0):
        return seed
    return [seed[0]+u0, seed[1]+v0, seed[2]+u0, seed[3]+v0]


def post(spec):
    req = urllib.request.Request(f'{ORCH}/api/jobs', method='POST', data=json.dumps(spec).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def native_chain_engine():
    """The closeup_place engine when it builds and posts a close-up's job chain (capability 'closeup-chain'), else None.
    Inside a run whose spec pins no closeup_place (VESUVIUS_RUN_SPEC), None: such a run built its chains in Python before
    the native chain existed and still does; a damaged record or pin still fails loudly."""
    try:
        return engine_capable('closeup_place', 'closeup-chain')
    except RuntimeError as e:
        if 'pins no ' in str(e):
            return None
        raise


def ink_offload():
    """True when the closeup_place engine declares 'closeup-ink-offload' (v16, 2026-11-03): the chain's ink job then
    carries resources "offload": true, last, and the orchestrator may run it on another machine (vesuvius-c-9b's engine;
    the user: "it now makes sense to use the worker for ink inference and close-ups"; older engines ignore the key). The
    Python and C chains carry it together: a record without it -- or a rollback to one -- drops it from both. A run whose
    spec pins no closeup_place: False."""
    try:
        return engine_capable('closeup_place', 'closeup-ink-offload') is not None
    except RuntimeError as e:
        if 'pins no ' in str(e):
            return False
        raise


def ink_compute():
    """True when the closeup_place engine declares 'closeup-ink-compute' (v19, 2026-11-03): the chain's ink step is a
    card-less controller (INK_CONTROLLER_RES, no offload flag) and cmd_ink hands its inference to a child job that the
    orchestrator places by capacity (output/worker_capacity_review_20261103). Python and C switch together, as with
    ink_offload. A run whose spec pins no closeup_place: False."""
    try:
        return engine_capable('closeup_place', 'closeup-ink-compute') is not None
    except RuntimeError as e:
        if 'pins no ' in str(e):
            return False
        raise


def ink_resources(step, res):
    """A Python-only post's resources (the re-ink with the newest fine-tune, improve's best round): its ink job may run on
    another machine exactly when the chain's does (ink_offload; cmd_ink's offloaded path), the key last."""
    return dict(res, offload=True) if step == 'ink' and ink_offload() else res


def chain_native(cid, req, hold_stage, start, attempt, engine):
    """submit_chain in C (sheet_strip --closeup-command, op chain; 2026-11-02, closeup_place_chain.inc): the same job specs,
    state.json writes, target.json and render_memory_plan.json, and the same failure (a failed post's cancels and its
    cancel_errors kept). None when the engine leaves the request to Python (a native completed-alignment policy, or a
    request JSON cannot carry), decided before its first write; else the posted jobs {step: id}."""
    folder = (ACCEPT_JOBS / cid) if ACCEPT_JOBS else OUT / cid / 'accept_native'
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    path, result = folder / f'{stem}.chain.json', folder / f'{stem}.result.json'
    try:
        write_json(path, dict(schema='closeup-accept-job-v1', cid=cid, ws=str(ws()), root=str(ROOT), out=str(OUT),
                              config=str(A.CONFIG), py=str(PY), annotate=str(ANNOTATE), me=str(ME), contexts=str(CONTEXTS),
                              op='chain', req=req, hold_stage=bool(hold_stage), start=start, attempt=attempt,
                              result=str(result)))
    except (TypeError, ValueError):
        return None
    proc = subprocess.run([str(engine['path']), '--closeup-command', str(path)], cwd=str(ROOT))
    try:
        res = json.loads(result.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise NativeAcceptError(f'the native chain stopped (exit {proc.returncode}) without a result (job {path})') from None
    if res.get('status') == 'unsupported':
        log(f"{cid}: the native chain does not take it ({res.get('why')}); built in Python")
        return None
    if res.get('status') != 'accepted':
        raise native_error(res.get('error') or f'NativeAcceptError: exit {proc.returncode} (job {path})')
    return res['jobs']


def submit_chain(cid, req, hold_stage=False, start=None, attempt=None):
    """closeup -> render -> ink -> stage on the orchestrator (owner 'annotator', so the annotator lists them);
    hold_stage: the stage job (the only one writing shared files) waits held until released. In C (chain_native) when
    the closeup_place engine carries 'closeup-chain'."""
    engine = native_chain_engine()
    if engine is not None:
        jobs = chain_native(cid, req, hold_stage, start, attempt, engine)
        if jobs is not None:
            return jobs
    jobs, after = {}, []
    attempt = attempt or uuid.uuid4().hex[:10]
    chain = fibers.request_steps(req, STEPS)
    steps = [s for s, _, _ in chain]
    for step, res, env in chain[steps.index(start or steps[0]):]:
        res = fibers.stage_resources(sys.modules[__name__], cid, req, step, res)
        key_step = step
        if step == 'ink' and ink_compute():                  # v19: a controller; the inference is its child job
            res, key_step = dict(INK_CONTROLLER_RES), 'ink_controller'
        if step == 'render':
            res = render_job_resources(cid,req,res)
        elif step == 'closeup':
            try:
                res['mem_gb'] = closeup_claim_gb(req['sheet'], sheet_entry(A.config(), req['sheet'])['closeup'])
            except (KeyError, OSError, ValueError, SystemExit):
                pass                                  # the whole-read claim
        label = 'Merge patches + align fibers' if req.get('merge_before_alignment') else fibers.LABELS[req.get('operation', 'closeup')]
        spec = dict(name=f"[{label} {cid}] {step}: {req['line']} box {req['rect']}", owner='annotator',
                    argv=[str(PY), '-u', str(ME), step, cid], cwd=str(ROOT), mem_cap=False, priority=9, after=after,
                    tags=['closeup', cid, step], env=env,
                    resources=fibers.job_resources(sys.modules[__name__], cid, req, step,
                                                   res if step=='render' else measured_memory(res, key_step, req['sheet'])),
                    submit_key=f'annotator:closeup:{cid}:{attempt}:{step}', hold=bool(hold_stage and step == 'stage'))
        spec = fibers.job_spec(sys.modules[__name__], req, step, spec)
        if step == 'ink' and ink_offload() and not ink_compute():   # cmd_ink knows the remote path; the field goes last
            spec['resources'] = dict(spec['resources'], offload=True)
        try:
            jobs[step] = post(spec)['id']
        except BaseException:
            errors = []
            for jid in jobs.values():
                try:
                    cancel = urllib.request.Request(f'{ORCH}/api/jobs/{jid}/cancel', data=b'{}',
                                                     headers={'Content-Type':'application/json'}, method='POST')
                    urllib.request.urlopen(cancel, timeout=30).close()
                except Exception as exc:
                    errors.append(f'{jid}: {exc}')
            set_state(cid, cancel_errors=errors)
            raise
        set_state(cid, jobs=jobs, attempt=attempt)
        after = [jobs[step]]
    return jobs


def submit_improve(cid, req, hours):
    """One improve job (CPU; it posts the ink and stage of each best round itself): the close-up, then rounds until
    the budget is spent."""
    if req.get('operation', 'closeup') != 'closeup':
        raise ValueError('Automatic geometry improvement is only available for Close-up.')
    return dict(improve=post(dict(
        name=f"[close-up {cid}] improve {float(hours):g} h: {req['line']} box {req['rect']}", owner='annotator',
        argv=[str(PY), '-u', str(ME), 'improve', cid, str(float(hours))], cwd=str(ROOT), mem_cap=False, priority=9,
        after=[], tags=['closeup', cid, 'improve'], env={'OMP_NUM_THREADS': str(IMPROVE_THREADS)},
        resources=dict(mem_gb=48, threads=IMPROVE_THREADS, gpu='none', slots=[]),
        submit_key=f'annotator:closeup:{cid}:improve:{time.strftime("%Y%m%d%H%M%S")}'))['id'])


def original_mask(path, fragments, shape):
    """Crop original ledger fragments without allocating the entire scroll mask.

    Original ledger coordinates belong to the base raster, before appended
    close-ups. Memory-map plain TIFFs and read compressed TIFF tiles on demand.
    """
    return closeup_mask.OriginalMask(path,fragments,shape).window((0,0,shape[1],shape[0]))


REQUEST_LINE_BYTES_PX = 3.2
REQUEST_BASE_GB = 2.0


def request_memory_gb(reg):
    """Request masks now use bounded tiles, including TIFF encoding; line area is not resident."""
    pixels = min(closeup_mask.TILE**2, int(reg['width'])*int(reg['height']))
    return float(math.ceil(REQUEST_BASE_GB + REQUEST_LINE_BYTES_PX * pixels / 1e9))


def claim_own_memory(gb, why):
    """This orchestrator job's own claim raised to `gb` (env ORCH_JOB_ID; best effort, never lowered). 2026-10-25:
    the annotator submits a request with a fixed 4 GB claim, so the request declares its line's real need before it
    allocates it (the user: memory claims are what jobs measurably use)."""
    jid = os.environ.get('ORCH_JOB_ID')
    if not jid:
        return
    try:
        if orch_claim_gb(jid) < gb:
            orch_set_claim(jid, gb, why)
    except Exception as e:                                # noqa: BLE001 -- a claim is bookkeeping, never a failure
        log(f'memory claim {gb} GB not set ({e!r})')


def original_region(line):
    """Resolve seed geometry from the original strip ledger, even after accepted patches hide it."""
    reg = H.read(ws() / 'regions' / line / 'region.json')
    if reg.get('preview') or reg.get('page_box') is None:
        raise ValueError(f'{line}: select its original strip line to regenerate it')
    claim_own_memory(request_memory_gb(reg), f'{line}: bounded original-mask windows')
    se = sheet_entry(A.config(), reg['sheet'])
    cs = A.sheet_cfg(A.config(), se)
    ledger = A.sheet_input(cs, reg, 'strip_ledger')
    reg = dict(reg, dir=str(ws() / 'regions' / line), fragments=A.line_fragments(ledger, reg['page_box'], reg['line']))
    return reg, request_mask(reg)


def request_mask(reg):
    """Use the frozen fragment coordinates, including for an interrupted creator."""
    return closeup_mask.OriginalMask(A.sheet_input(A.config(), reg, 'mask'),
                                    reg['fragments'], (reg['height'],reg['width']))


def finish_request(cid, *, submit=True, hold_stage=False, valid=None):
    """Complete a committed request without replacing its ID, source record, or frozen tools."""
    with locked(cdir(cid)/'creation.lock', timeout=REQUEST_LOCK_WAIT_S):
        req = H.read(cdir(cid)/'request.json')
        s = state(cid)
        if s.get('jobs'):
            return cid                       # Already submitted, including a partial DAG: use retry for that.
        if s.get('state') != 'requested':
            raise ValueError('Only an unsubmitted requested close-up can finish request creation.')
        reg = req['source_region']
        claim_own_memory(request_memory_gb(reg), f'{cid}: bounded original-mask windows')
        source = cdir(cid)/'source_region.json'
        if source.exists() and H.read(source) != reg:
            raise ValueError('The saved original region differs from the immutable request.')
        if not source.exists():
            write_json(source,reg)
        frozen = cdir(cid)/'source_valid.tif'
        legacy = cdir(cid)/'source_valid.png'
        has_mask = False
        if frozen.exists():
            closeup_mask.FrozenMask(frozen,req['rect'],(reg['height'],reg['width']))
            has_mask = True
        elif legacy.exists():
            try:
                with Image.open(legacy) as image:
                    has_mask = image.size == (reg['width'],reg['height'])
                    image.verify()           # CRC/structure only; never decode the entire old line.
            except (OSError,ValueError,SyntaxError):
                has_mask = False             # Retain a partial legacy file as evidence; publish a separate TIFF.
        if not has_mask:
            valid = request_mask(reg) if valid is None else valid
            seed,shares = box_on_sheet(reg['fragments'],req['rect'],valid)
            if seed_on_layout(reg,seed) != req['seed_box'] or {str(k):v for k,v in shares.items()} != {str(k):v for k,v in req['piece_shares'].items()}:
                raise ValueError('Original mask coverage changed since this request was committed.')
            closeup_mask.freeze(frozen,valid,req['rect'])
        progress = cdir(cid)/'progress.json'
        if not progress.exists():
            x0,y0,x1,y1 = req['rect']
            Progress(progress,pixels=(x1-x0)*(y1-y0)).expect(
                [step for step,_,_ in fibers.request_steps(req,STEPS)], (ws()/'closeups').glob('cu*/progress.json'))
        write_json(cdir(cid)/'request_prepared.json',dict(schema='closeup-request-prepared-v1',
                   request_sha256=H.sha256(cdir(cid)/'request.json'), source_mask=frozen.name if frozen.exists() else legacy.name,
                   completed_utc=H.now()))
        if submit:
            improve_h = req.get('request_identity',{}).get('improve_h')
            try:
                set_state(cid,jobs=submit_improve(cid,req,improve_h) if improve_h else
                          submit_chain(cid,req,hold_stage,attempt='request'))
            except BaseException as exc:
                set_state(cid,state='failed',failed_step='submission',error=str(exc))
                raise
    return cid


def cmd_resume_request(cid, submit=True, hold_stage=False):
    finish_request(cid,submit=submit,hold_stage=hold_stage)
    print(cid,flush=True)
    return 0


def cmd_request(line, x0, y0, x1, y1, submit=True, hold_stage=False, improve_h=None,
                grow_mm=0, regenerated_from=None, force=False, operation='closeup', return_id=False,
                assembly_pieces=None):
    if assembly_pieces is not None and operation != 'assembly':
        raise ValueError('Explicit original pieces are only supported for reviewed assembly imports')
    if operation == 'repair':
        if grow_mm or improve_h:
            raise ValueError('Quadribbon repairs the selected surface without adding extra context.')
        import closeup_repair
        cid=closeup_repair.request_region(sys.modules[__name__],line,list(map(int,(x0,y0,x1,y1))),
                                         submit=submit,hold_stage=hold_stage)
        print(cid,flush=True)
        return cid if return_id else 0
    post_alignment = operation == 'closeup' and not improve_h
    chain = fibers.steps(operation, STEPS, post_alignment)
    if operation != 'closeup' and improve_h:
        raise ValueError('Automatic geometry improvement is only available for Close-up.')
    W = ws()
    reg, valid = original_region(line)
    if reg.get('preview') or reg.get('page_box') is None:
        raise SystemExit(f'{line}: not a strip line of a sheet')
    w, h = int(reg['width']), int(reg['height'])
    x0, x1 = sorted((max(0, min(w, int(x0))), max(0, min(w, int(x1)))))
    y0, y1 = sorted((max(0, min(h, int(y0))), max(0, min(h, int(y1)))))
    if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
        raise SystemExit(f'the box {[x0, y0, x1, y1]} is under {MIN_BOX_PX} px on a side')
    context = sheet_entry(A.config(), reg['sheet'])['closeup']
    frozen = fibers.F.freeze(context) if operation in fibers.F.OPERATIONS or post_alignment else None
    seed, shares = box_on_sheet(reg['fragments'], [x0, y0, x1, y1], valid)
    if seed is None:
        raise SystemExit('the box holds no papyrus of the sheet')
    seed = seed_on_layout(reg, seed)
    if not 0 <= float(grow_mm) <= 20:
        raise ValueError('Additional context must be between 0 and 20 mm.')
    # Simultaneous clicks cannot create duplicate work or collide on second-resolution IDs.
    identity = dict(line=line, rect=[x0,y0,x1,y1], grow_mm=float(grow_mm), improve_h=improve_h)
    native_identity = fibers.N.request_identity(frozen)
    if native_identity is not None:
        identity['native_completed_alignment'] = native_identity
    if post_alignment:
        identity['post_closeup_alignment'] = True
    if operation != 'closeup':
        identity['operation'] = operation
    assembly_sources = None
    if assembly_pieces is not None:
        from assembly_sources import capture
        assembly_pieces = sorted(set(map(int, assembly_pieces)))
        if not {p for p, share in shares.items() if share >= DROP_SHARE} <= set(assembly_pieces):
            raise ValueError('The placement rectangle would remove an unselected piece')
        assembly_sources = capture(sys.modules[__name__], reg, assembly_pieces)
        identity['assembly_pieces'] = assembly_pieces
    reused = False
    with locked(W / 'closeups/request.lock', timeout=REQUEST_LOCK_WAIT_S):
        if not force:
            for p in (W / 'closeups').glob('cu*/request.json'):
                old = H.read(p)
                if old.get('request_identity') == identity and (cdir(old['id'])/'state.json').exists() and state(old['id']).get('state') not in ('failed','cancelled','discarded','accepted'):
                    cid,req,reused = old['id'],old,True
                    break
        if not reused:
            cid = 'cu' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
            (cdir(cid)).mkdir(parents=True)
            req = dict(id=cid, created_utc=H.now(), line=line, rect=[x0, y0, x1, y1], sheet=reg['sheet'], box=reg['box'],
                       scroll=reg.get('scroll'), page_box=reg['page_box'], line_index=reg.get('line'), seed_box=seed,
                       piece_shares=shares, drop_pieces=sorted(p for p, s in shares.items() if s >= DROP_SHARE),
                       drop_share=DROP_SHARE, request_identity=identity, grow_mm=float(grow_mm),
                       regenerated_from=regenerated_from, source_region=reg, operation=operation)
            if assembly_sources is not None:
                req.update(assembly_replacement_sources=assembly_sources, drop_pieces=assembly_pieces)
            if frozen:
                req['fiber'] = frozen
            if post_alignment:
                req['post_closeup_alignment'] = True
            write_json(cdir(cid) / 'request.json', req)
            set_state(cid, id=cid, state='requested', line=line, rect=req['rect'], drop_pieces=req['drop_pieces'],
                      piece_shares=shares, created_utc=req['created_utc'], operation=operation)
    if not reused or (state(cid).get('state') == 'requested' and not state(cid).get('jobs')):
        finish_request(cid,submit=submit,hold_stage=hold_stage,
                       valid=valid if not reused or req['source_region'] == reg else None)
    log(f"{cid}: {line} box {req['rect']} -> sheet rect {req['seed_box']}; pieces inside {req['piece_shares']}; "
        f"leaving the strip {req['drop_pieces']}")
    print(cid, flush=True)
    return cid if return_id else 0


def regeneration_source(cid):
    """What 'Regenerate as a new close-up' rebuilds, and what the new close-up descends from (2026-11-05, found by
    vesuvius-c-0f regenerating the 0358 close-ups).  A snapped draft is made from its parent close-up (closeup_snap.py:
    operation 'snap', snap_of / regenerated_from the parent, a frozen snap block), so its regeneration rebuilds the
    PARENT's request -- the new draft gets its own snapped sibling when it stages; asking for 'snap' again carried no snap
    block and its first step failed.  The new close-up descends from the member of the pair that is APPLIED (the most
    recently accepted), so replacement_closeups reaches what the line holds -- a parent's regeneration never reached its
    applied snapped draft (that ancestry runs snap -> parent) and the line would have kept both; with neither applied it
    descends from the parent.  Returns (the request to rebuild, regenerated_from)."""
    def known(member):                                   # a purged sibling has no state any more
        path = cdir(member) / 'state.json'
        return H.read(path) if path.exists() else {}
    req = H.read(cdir(cid) / 'request.json')
    parent = cid
    if req.get('operation') == 'snap':
        parent = known(cid).get('snap_of') or req.get('regenerated_from')
        if not parent:
            raise ValueError('This snapped draft does not name the close-up it was made from.')
        req = H.read(cdir(parent) / 'request.json')
    members = [parent] + [m for m in dict.fromkeys([known(parent).get('snap_draft'), cid]) if m and m != parent]
    applied = []
    for member in members:
        s = known(member)
        if s.get('state') in ('accepted', 'accepting') or s.get('accepted_utc'):
            applied.append((s.get('accepted_utc') or '', member))
    return req, (max(applied)[1] if applied else parent)


def cmd_regenerate(cid, grow_mm=0):
    req, descends = regeneration_source(cid)
    if req.get('operation') == 'repair':
        if grow_mm: raise ValueError('Quadribbon repairs preserve the source surface; extra growth is unavailable.')
        import closeup_repair
        frozen=req['repair']
        print(closeup_repair.request(sys.modules[__name__],frozen['parent_closeup'],
              frozen['selection_region'],frozen['selection_rect']),flush=True)
        return 0
    rect = req['rect']
    if whole_region_request(req):
        # Accepted close-ups can grow the line. Preserve "entire line" instead of silently
        # turning the old dimensions into a partial-box request on the larger region.
        reg = H.read(ws() / 'regions' / req['line'] / 'region.json')
        rect = [0, 0, int(reg['width']), int(reg['height'])]
    return cmd_request(req['line'], *rect, grow_mm=float(req.get('grow_mm',0))+float(grow_mm),
                       regenerated_from=descends, force=True, operation=req.get('operation', 'closeup'))


def cmd_recomplete(cid, passes=None, *, realign=False, additional_context=None, from_original=False,
                   merge_before_alignment=False, submit=True, hold_stage=None):
    """Create a separate draft from the retained surface, or the original region for acquired-mesh repairs."""
    parent = H.read(cdir(cid) / 'request.json')
    # 2026-10-21: a plain close-up with the post-completion realignment can be realigned too (the strip turn of a
    # fibre-framed sheet), always from its completed surface -- never from an earlier realignment's output
    plain = parent.get('operation') == 'closeup' and bool(parent.get('post_closeup_alignment'))
    if parent.get('operation') != 'align-closeup' and not (realign and plain):
        raise ValueError('Only aligned close-ups have this completion reevaluation.')
    if from_original and (realign or not additional_context):
        raise ValueError('Original-region repair requires acquired geometry and the full close-up chain.')
    if merge_before_alignment and not from_original:
        raise ValueError('Merge-before-alignment must start from the original pre-closeup region.')
    config = H.read(squares_config(cid))
    if from_original:
        layout = (ROOT / config['layout']).resolve()
        files = []
        for name in ('sheet_index.json', 'stage6_repaired.vmesh', 'stage6_repaired_chart.i32',
                     'stage6_repaired.vmesh.chartidx'):
            path = layout / name
            st = path.stat()
            files.append(dict(path=str(path), stamp=[st.st_size, st.st_mtime_ns]))
        source_identity = dict(layout=str(layout), seed_box=parent['seed_box'], files=files)
        completed = 0
    else:
        area = best_area(cid)
        summary = H.read(OUT / area / (area + '_closeup_summary.json'))
        source = Path(summary['final_dir']) / summary['final_stem']
        completed_source = (summary.get('post_completion_alignment') or {}).get('source')
        if plain and completed_source:
            source = Path(completed_source)
            summary = dict(summary, final_dir=str(source.parent), final_stem=source.name)
        files = []
        for suffix in ('_surface.vmesh', '_surface_attr.u8', '_surface_chart.i32', '_surface_report.json'):
            path = Path(str(source) + suffix)
            st = path.stat()
            files.append(dict(path=str(path), stamp=[st.st_size, st.st_mtime_ns]))
        source_identity = dict(stem=str(source), files=files)
        completed = max(1, len(summary.get('passes') or []))
    remaining = max(1, int(config.get('passes', 6)) - completed)
    if passes is not None:
        remaining = int(passes)
        if not 1 <= remaining <= 64:
            raise ValueError('Completion passes must be between 1 and 64.')
    # The retained surface belongs to the parent; new computation uses the current registered engine.
    # Copying the parent's frozen tools here silently resurrected its superseded, much slower mesh reader.
    completion_engine = fibers.F.EA.resolve('fiber_closeup')
    frozen = dict(parent['fiber'], tools=dict(parent['fiber'].get('tools', {}), fiber_closeup=completion_engine))
    if realign:
        frozen['tools'].update({role: fibers.F.EA.resolve(role) for role in ('fiber_flatten', 'tifxyz',
                                                                              'closeup_strip_turn')})
    if additional_context:
        if realign:
            raise ValueError('Acquired geometry needs completion before final alignment.')
        import closeup_context
        config,frozen=closeup_context.bind(config,frozen,additional_context)
        frozen['tools'].update({role: fibers.F.EA.resolve(role) for role in ('fiber_flatten','tifxyz')})
    identity = dict(parent.get('request_identity') or {}, reevaluate=cid, completion_source=source_identity,
                    completion_engine=completion_engine)
    if from_original:
        identity.pop('completion_source', None)
        identity.update(original_region_source=source_identity, acquired_from_original=True)
    # Ordering is part of the immutable identity: never revive a draft that aligned before merging.
    identity.pop('merge_before_alignment', None)
    if merge_before_alignment:
        identity['merge_before_alignment'] = True
    if passes is not None:
        identity['completion_passes'] = remaining
    if realign:
        identity.update(post_completion_alignment=True, alignment_tools=frozen['tools'])
    if additional_context:
        identity['additional_context']=additional_context
    with locked(ws() / 'closeups/request.lock', timeout=REQUEST_LOCK_WAIT_S):
        for path in (ws() / 'closeups').glob('cu*/request.json'):
            old = H.read(path)
            if old.get('request_identity') == identity:
                return old['id']
        child = 'cu' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
        req = dict(parent, id=child, created_utc=H.now(), regenerated_from=cid, request_identity=identity,
                   completion_source=source_identity, fiber=frozen, reevaluation='completion-pass-cap-v1')
        req.pop('merge_before_alignment', None)
        if realign:
            req.pop('completion_source', None)
            req.update(post_alignment_source=dict(source_identity, summary=summary),
                       reevaluation='post-completion-alignment-v1')
        if additional_context:
            req.update(additional_context=additional_context,reevaluation='acquired-mesh-context-v1')
        if from_original:
            req.pop('completion_source', None)
            req.pop('post_alignment_source', None)
            req.update(original_region_source=source_identity, reevaluation='acquired-mesh-from-original-v1')
        if merge_before_alignment:
            req.update(merge_before_alignment=True, reevaluation='acquired-mesh-merge-before-alignment-v1')
        write_json(cdir(child) / 'request.json', req)
        source_region = cdir(cid) / 'source_region.json'
        if source_region.exists():
            shutil.copy2(source_region, cdir(child) / source_region.name)
        for name in ('source_valid.png','source_valid.tif'):
            source_valid = cdir(cid) / name
            if source_valid.exists():
                shutil.copy2(source_valid, cdir(child) / source_valid.name)
        purpose = 'Repair original pre-closeup region' if from_original else 'Realign completed surface' if realign else 'Reevaluate capped completion'
        config = dict(config, passes=remaining, fiber=frozen, areas=[dict(id=child, seed_box=req['seed_box'], candidates=[],
                      why=f'{purpose} of {cid}; original retained')])
        write_json(OUT / child / 'closeup_config.json', config)
        set_state(child, id=child, state='requested', line=req['line'], rect=req['rect'],
                  drop_pieces=req['drop_pieces'], piece_shares=req.get('piece_shares'),
                  created_utc=req['created_utc'], operation=req['operation'], reevaluation_of=cid)
    # Existing decisions are authoritative. Expanded replacements of accepted areas
    # require review against their current line; do not silently supersede them.
    hold = (cdir(cid) / 'accept.json').exists() or state(cid).get('state') in ('accepted','accepting')
    if not submit:
        return child
    start = 'fiber_seed' if from_original else 'fiber_final_seed' if realign else 'fiber_complete'
    try:
        submit_chain(child, req, start=start,
                     hold_stage=(hold and not realign) if hold_stage is None else hold_stage)
    except BaseException as exc:
        set_state(child, state='failed', failed_step=start, error=str(exc))
        raise
    return child


def closeup_live_jobs(cid=None):
    jobs = json.loads(urllib.request.urlopen(f'{ORCH}/api/jobs?limit=2000', timeout=30).read())
    if isinstance(jobs, dict):
        jobs = jobs.get('jobs', [])
    if cid:
        s = state(cid)
        known = set(s.get('jobs', {}).values())
        known.update(s.get(key) for key in ('preview_maps_job','preview_maps_wait_job','basemap_job','basemap_wait_job','improve_job'))
        have = {j['id'] for j in jobs}
        for jid in sorted(j for j in known if isinstance(j, int) and j > 0 and j not in have):
            try:
                job = json.loads(urllib.request.urlopen(f'{ORCH}/api/jobs/{jid}', timeout=30).read())
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            job = job.get('job', job)
            if job.get('id') == jid and cid in job.get('tags', []):
                jobs.append(job)
    return jobs


def cancel_closeup_jobs(cid, jobs=None):
    """Stop the draft's workers and downstream queue; leave complete artifacts and original data intact."""
    jobs = closeup_live_jobs(cid) if jobs is None else jobs
    errors, deferred, stopped = [], [], []
    for j in jobs:
        tags = j.get('tags', [])
        if cid not in tags or j.get('state') not in ('running', 'queued', 'held'):
            continue
        if any(t in tags for t in ('accept', 'discard', 'cancel', 'retry', 'regenerate', 'improve-stop')):
            continue  # Never kill this command or an already committed user decision.
        if j['state'] == 'running' and any(t in tags for t in ('stage', 'preview', 'preview_maps')):
            deferred.append(j['id'])  # Let an atomic preview publication release its locks normally.
            continue
        try:
            request = urllib.request.Request(f'{ORCH}/api/jobs/{j["id"]}/cancel', data=b'{}',
                                             headers={'Content-Type':'application/json'}, method='POST')
            urllib.request.urlopen(request, timeout=30).close()
            stopped.append(j['id'])
        except Exception as exc:
            errors.append(f'{j["id"]}: {exc}')
    set_state(cid, cancel_errors=errors, cancelled_jobs=stopped, finishing_publications=deferred)
    if errors:
        raise RuntimeError('Some close-up workers could not be stopped: ' + '; '.join(errors))
    return stopped


def cmd_cancel(cid):
    eng = native_cancel_engine()
    if eng is not None and command_native(cid, 'cancel', eng) is not None:
        return 0                                         # in C (sheet_strip --closeup-command, op cancel)
    with locked(cdir(cid) / 'retry.lock'):
        s = state(cid)
        if (cdir(cid) / 'accept.json').exists() or s.get('state') in ('accepting', 'accepted', 'discarding'):
            raise ValueError('This close-up already has a committed decision.')
        jobs = closeup_live_jobs(cid)
        if any(cid in j.get('tags', []) and any(t in j.get('tags', []) for t in ('accept', 'discard'))
               and j.get('state') in ('queued', 'held', 'running') for j in jobs):
            raise ValueError('This close-up already has a committed decision queued.')
        # Discarded legacy jobs may still have workers: stop those without changing their decision.
        status = 'discarded' if s.get('state') == 'discarded' else 'cancelled'
        updates = dict(state=status, cancel_requested=True, cancelled_utc=H.now())
        if s.get('improve'):
            updates['improve'] = dict(s['improve'], stop=True, running=False)
        set_state(cid, **updates)
        stopped = cancel_closeup_jobs(cid, jobs)
        log(f'{cid}: {status}; stopped jobs {stopped}; completed results retained')
    return 0


def native_retry_engine():
    """The closeup_place engine when it carries the retry (capability 'closeup-retry'), else None; a run whose spec pins
    no closeup_place retries in Python (as native_chain_engine)."""
    try:
        return engine_capable('closeup_place', 'closeup-retry')
    except RuntimeError as e:
        if 'pins no ' in str(e):
            return None
        raise


def cmd_retry(cid):
    """Resume the same draft at its failed stage; keep every completed artifact and previous attempt. In C (sheet_strip
    --closeup-command, op retry) when the closeup_place engine carries 'closeup-retry'; a request it does not take (a
    native completed-alignment policy) is decided before its lock and runs here from the start."""
    engine = native_retry_engine()
    if engine is not None and command_native(cid, 'retry', engine) is not None:
        return 0
    with locked(cdir(cid) / 'retry.lock'):
        s = state(cid)
        if (cdir(cid) / 'accept.json').exists() or s.get('state') in ('accepted', 'accepting', 'discarded', 'discarding', 'staged'):
            raise ValueError('Only interrupted close-ups can be resumed; regenerate a completed result instead.')
        jobs = []
        for jid in s.get('jobs', {}).values():
            try:
                j = json.loads(urllib.request.urlopen(f'{ORCH}/api/jobs/{jid}', timeout=30).read())
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                # The orchestrator archives ended jobs. Live jobs and their dependencies stay in its API.
                # The saved failed step/done markers still identify where this draft must resume.
                continue
            jobs.append(j.get('job', j))
        if any(j.get('state') == 'running' for j in jobs):
            raise ValueError('A worker is still running. Wait for it to finish before resuming.')
        if jobs and not any(j.get('state') in ('failed','cancelled','blocked') for j in jobs) and s.get('state') != 'failed':
            raise ValueError('This close-up is already queued.')
        for j in jobs:
            # Blocked means the dependency failed and the job has ended, not a waiting worker.
            if j.get('state') in ('queued','held'):
                request = urllib.request.Request(f'{ORCH}/api/jobs/{j["id"]}/cancel', data=b'{}',
                                                  headers={'Content-Type':'application/json'}, method='POST')
                urllib.request.urlopen(request, timeout=30).close()
        write_json(cdir(cid) / 'attempts' / (uuid.uuid4().hex + '.json'), s)
        steps = [x[0] for x in fibers.request_steps(H.read(cdir(cid)/'request.json'), STEPS)]
        failed = s.get('failed_step')
        if failed not in steps:
            failed = next((step for step in steps if not (cdir(cid) / (step + '.done.json')).exists()), 'stage')
        failed = fibers.retry_start(sys.modules[__name__], cid, H.read(cdir(cid)/'request.json'), failed)
        set_state(cid, state='requested', cancel_requested=False, cancel_errors=[], error=None, failed_step=None, jobs={})
        try:
            submit_chain(cid, H.read(cdir(cid) / 'request.json'), start=failed)
        except BaseException as exc:
            set_state(cid, state='failed', failed_step=failed, error=str(exc))
            raise
    return 0


# ---------------------------------------------------------------------------------------- closeup, render, ink
def whole_region_request(req):
    return req['rect'] == [0,0,*req['page_box'][2:]]


def squares_config(cid):
    """The fl_squares.py / fl_squares_submit.py config of this close-up (written once)."""
    p = OUT / cid / 'closeup_config.json'
    if p.exists():
        return p
    req = H.read(cdir(cid) / 'request.json')
    x = sheet_entry(A.config(), req['sheet'])['closeup']
    C = dict(_doc=f"annotator close-up {cid} (scripts/first_letters/closeup_splice.py): the box {req['rect']} on "
                  f"{req['line']} ({req['sheet']})",
             name=x['name'], title=f"{req['line']} close-up", out=rel(OUT), ink_closeup=x['tools']['ink_closeup'],
             layout=x['layout'], pool=x['pool'], raw=x['raw'], axis=x['axis'], voxel_um=x['voxel_um'],
             z_top_to_bottom=bool(x['z_top_to_bottom']),
             grow_px=x.get('grow_px', 256) + round(req.get('grow_mm', 0)*1000/x['voxel_um']), complete_gaps=True,
             seed_all_pieces=whole_region_request(req) or bool(req.get('drop_pieces')), annotation_canvas=True,
             sheet_colour_box=req['box'],
             passes=x.get('passes', 6), min_gain=x.get('min_gain', 0.01), square_mm=20.0,
             areas=[dict(id=cid, candidates=[], seed_box=req['seed_box'],
                         why=f"annotator box {req['rect']} on {req['line']}")],
             volume=dict(scroll=req['scroll'], volume_id=x['volume_id'], s3=x.get('s3', ''), raw_local=x['raw'],
                         voxel_um=x['voxel_um'], z_top_to_bottom=bool(x['z_top_to_bottom'])),
             job_dir=x.get('job_dir', ''), submission_tools=x['tools'], render=x.get('render', DEFAULT_RENDER),
             models=closeup_models(req['scroll'])[0], reverse_controls=[])
    if not req.get('original_region_source') and req.get('operation') != 'assembly':
        import closeup_seed
        C['seed_surface'] = closeup_seed.freeze(x['layout'], req.get('source_region') or {})
    native_policy = fibers.N.policy(req)
    if native_policy is not None:
        C['ink_closeup'] = native_policy['engine']['path']
        C['submission_tools'] = dict(C['submission_tools'], ink_closeup=C['ink_closeup'])
    if req.get('fiber'):
        C['fiber'] = req['fiber']
        C['pool_extra'] = x.get('pool_extra', [])
    if x.get('layer_pairs'):        # the sheet's inventory certificate: closeup_fibers.completion_gate passes it to the passes
        C['layer_pairs'] = x['layer_pairs']
    write_json(p, C)
    return p


def cmd_fiber(cid, step):
    if discarded(cid):
        return 0
    req = H.read(cdir(cid)/'request.json')
    if step not in [s for s, _, _ in fibers.request_steps(req, STEPS)]:
        raise ValueError(f'{step} is not part of this request.')
    set_state(cid, state=step, step_started_utc=H.now(), error=None, failed_step=None)
    return fibers.run(sys.modules[__name__], cid, step)


def cmd_closeup(cid):
    import fl_squares
    if discarded(cid):
        return 0
    set_state(cid, state='closeup', step_started_utc=H.now(), error=None, failed_step=None)
    fl_squares.main(str(squares_config(cid)), cid)
    return 0


def cmd_render(cid):
    import fl_squares_submit as FS
    if discarded(cid):
        return 0
    record_closeup_peak(cid)                             # the sheet's next close-ups claim what this one needed
    set_state(cid, state='render', step_started_utc=H.now(), error=None, failed_step=None)
    rc = FS.main(str(squares_config(cid)), cid, 'prep')
    if rc:
        raise SystemExit(f'render: fl_submission exit {rc} (see {OUT / cid}/fl_submission.log)')
    if H.read(cdir(cid)/'request.json').get('operation')=='repair':
        import closeup_repair
        closeup_repair.freeze_render(sys.modules[__name__],cid)
    return 0


def cmd_preview(cid):
    if discarded(cid):
        return 0
    req = H.read(cdir(cid) / 'request.json')
    _, sub, name, _ = closeup_outputs(cid)
    area = best_area(cid)
    reg = artifacts.pack_render(cdir(cid) / 'ct_previews' / area, name=area + '_ct', render_name=name, sub=sub,
              segment=sub / 'mesh' / (name + '_p000'), scroll=req['scroll'], source=req['line'],
              preview=dict(id=cid, line=req['line'], rect=req['rect'], provisional=True),
              note='CT draft; ink and acceptance checks are still pending; excluded from training' + alignment_note(cid))
    artifacts.publish_region(ws(), reg)
    Progress(cdir(cid) / 'progress.json').preview(reg['name'])
    set_state(cid, draft_preview=reg['name'])
    # Ink depends on this job finishing. The checked-preview stage builds the
    # physical comparison after inference; doing it here too can delay ink for hours.
    return 0


def newest_run(scroll, base_sha=None):
    """(run, model path) of the newest finished fine-tune of the scroll -- the annotator's "@ft: newest fine-tune" --
    or (None, None): finetune/rNN with status done, the scroll among its scrolls, and its all-labels model.  base_sha
    (2026-10-16, user: "the actual base used, and the actual annotations"): only a fine-tune whose fold_all/receipt.json
    base_sha256 is that base (0211's r69-r71 started from TM3R, G12k continued)."""
    best = (None, None)
    for d in sorted((ws() / 'finetune').glob('r[0-9]*'), key=lambda q: int(q.name[1:]) if q.name[1:].isdigit() else -1):
        try:
            st = H.read(d / 'status.json')
        except Exception:
            continue
        m = d / scroll / 'fold_all' / 'model.pth'
        ready = st.get('done') or 'maps' in str(st.get('stage', ''))   # its model is final once the line maps begin
        if ready and scroll in str(st.get('scrolls') or st.get('only_scroll') or '') and m.exists():
            if base_sha is not None:
                try:
                    if H.read(m.parent / 'receipt.json').get('base_sha256') != base_sha:
                        continue
                except Exception:
                    continue                       # no receipt: its base is unknown, so it is not this base's
            best = (d.name, m)
    return best


def closeup_models(scroll, base=None, run_fn=None):
    """(models, fine-tune run or None) of a close-up's ink (2026-10-16, user: "it should pull from the actual base
    used, and the actual annotations. shut it down and fix it"): the scroll's configured annotator base
    (readerv2_annotate.base_spec -- main_p30m) as the final model, plus the newest fine-tune of the scroll trained ON
    THAT BASE as the agreement model.  Never the sheet entry's close-up context model (the intake wrote G12k there)."""
    b = base or A.base_spec(scroll)
    label = b.get('label') or 'base'
    tag = re.sub(r'[^A-Za-z0-9_.-]+', '_', label.split(' (')[0]).strip('_') or 'base'
    final = dict(tag=tag, path=rel(ROOT / b['checkpoint']), sha256=b['sha256'], label=label, role='final')
    run, model = (run_fn or newest_run)(scroll, base_sha=b['sha256'])
    models = [final]
    if run:
        models.append(dict(tag=f'ft-{run}', path=rel(model), role='agreement',
                           label=f'{run}: the newest {scroll} fine-tune on {tag}'))
    return models, run


def cmd_ink(cid):
    """The strip's base model and the scroll's newest fine-tune (user 2026-10-09: "make sure also when we close-up a
    region ... we also re-ink it with the current model"): its map goes into the strip's maps of that run, in the
    preview and when accepted."""
    import fl_squares_submit as FS
    if discarded(cid):
        return 0
    set_state(cid, state='ink', step_started_utc=H.now(), error=None, failed_step=None)
    area = best_area(cid)
    p = area_config(cid, area)
    req = H.read(cdir(cid) / 'request.json')
    # the models re-resolved at every ink step (2026-10-16): the configured base + the newest fine-tune on it
    models, run = closeup_models(req['scroll'])
    C = H.read(p)
    if C.get('models') != models:
        log(f'{cid}: ink models {[m["tag"] for m in C.get("models") or []]} -> {[m["tag"] for m in models]} (the '
            f'configured base and the newest fine-tune on it)')
        C['models'] = models
        write_json(p, C)
    compute = None
    if FS._compute().controller():
        # 2026-11-03 (output/worker_capacity_review_20261103; the user: "push stuff wherever ... who has the capacity"):
        # this step holds no card, so it is a controller -- the inference is a child job placed by the orchestrator,
        # with the ink step's former resources (its learned peaks, closeup:ink:<sheet>) and variables. Its outputs are
        # published below, after it ends. portable: a `place` block (vesuvius-c-9b's exec), so it runs wherever it
        # finishes first; fl_squares_submit.portable_ink falls back to here when a path is outside the repo. This only
        # happens under closeup_place v19 (the ink step a controller), promoted after the orchestrator can place it.
        res = fibers.job_resources(sys.modules[__name__], cid, req, 'ink',
                                   measured_memory(dict(INK_RES), 'ink', req['sheet']))
        compute = dict(name=f"[close-up {cid}] ink: inference {area}", owner='annotator', priority=9,
                       tags=['closeup', cid, 'ink-compute'], resources=res, label=f'ink:{area}',
                       env={'RV2A_GPU_FRACTION': '0'}, portable=True)
    rc = FS.main(str(p), area, 'ink', compute=compute)
    if rc:
        raise SystemExit(f'ink: fl_submission exit {rc} (see {OUT / area}/fl_submission.log)')
    set_state(cid, ft_run=run, inked_area=area)
    publish_draft_ink(cid,run)
    return 0


def publish_draft_ink(cid,run=None):
    """Make finished ink visible on the earlier CT draft while acceptance checks run."""
    path=cdir(cid)/'ct_previews'/best_area(cid)/'region.json'
    if not path.exists():
        return False
    _,sub,name,tag=closeup_outputs(cid)
    if run and (sub/'ink'/f'{name}_ft-{run}.tif').exists():
        tag=f'ft-{run}'
    with writers.scope(sys.modules[__name__], [best_area(cid)+'_ct'], [cid]):
        artifacts.add_ink(H.read(path),sub/'ink'/f'{name}_{tag}.tif',f'Ink ({tag})')
    report(text=f'CT draft now includes {tag} ink; acceptance checks are separate')
    return True


def ft_window(cid, run, src, patch):
    """The close-up's map of fine-tune run `run` (fl_submission ink/<name>_ft-<run>.tif, its render canvas) on the
    patch fragment's source rect src (sheet columns from the block's first column patch['source'][0]); None without
    that map."""
    sc, sub, name, _ = closeup_outputs(cid)
    p = sub / 'ink' / f'{name}_ft-{run}.tif'
    if not p.exists():
        return None
    x0, y0, _, _ = patch['window_canvas']
    u0 = src[0] - patch['source'][0]
    v0 = src[1] - patch['source'][1]
    window = canvas_window(tifffile.imread(p), [x0 + u0, y0 + v0, x0 + u0 + src[2] - src[0], y0 + v0 + src[3] - src[1]],
                           patch_turn(patch))
    return FT.apply(window, FT.turn_of(patch))


def ft_window_spec(cid, run, src, patch):
    """ft_window's inputs for the native steps (sheet_strip --closeup-blit's ft, --closeup-ftfit's fills): the map, its
    canvas rect, the canvas turn and the patch's turn; None without that map, as ft_window."""
    sc, sub, name, _ = closeup_outputs(cid)
    p = sub / 'ink' / f'{name}_ft-{run}.tif'
    if not p.exists():
        return None
    x0, y0 = patch['window_canvas'][:2]
    u0, v0 = src[0] - patch['source'][0], src[1] - patch['source'][1]
    rot, flip = FT.turn_of(patch)
    return dict(map=str(p), run=run, rect=[x0 + u0, y0 + v0, x0 + u0 + src[2] - src[0], y0 + v0 + src[3] - src[1]],
                canvas_turn=patch_turn(patch), turn=dict(rot=int(rot), flip=bool(flip)))


# -------------------------------------------------------------------------------------------------------- stage
def best_area(cid):
    """The close-up area whose surface the close-up stands for: an improve round that beat the others (improve), else
    the close-up's own."""
    try:
        return ((state(cid).get('improve') or {}).get('best') or {}).get('area') or cid
    except Exception:
        return cid


def alignment_note(cid):
    """'. <note>' when this close-up's post-completion fibre realignment was refused (closeup_fibers), for its preview
    notes (the annotator's region tooltip); '' otherwise."""
    try:
        note = state(cid).get('alignment_note')
    except Exception:
        note = None
    return f'. {note}' if note else ''


def area_config(cid, area=None):
    """The fl_squares / fl_squares_submit config of one area of a close-up (an improve round has its own)."""
    area = area or best_area(cid)
    return squares_config(cid) if area == cid else OUT / area / 'closeup_config.json'


def area_outputs(area):
    """(submission config, its pass dir, map name, the final model's tag) of one close-up area."""
    sc = H.read(OUT / area / f'{area}_submission.json')
    final = Path(H.read(OUT / area / f'{area}_closeup_summary.json')['final_dir'])
    tag = next(m['tag'] for m in sc['models'] if m['role'] == 'final')
    return sc, ROOT / sc['out'] / 'submission' / final.name, sc['name'], tag


def closeup_outputs(cid):
    """(submission config, its pass dir, map name, the final model's tag) of the close-up (its best improve round)."""
    return area_outputs(best_area(cid))


def crop_to_sheet(frs, xs, ys, pieces=False):
    """Strip crop px -> sheet px (u, v) through the strip's own fragments (-1 off them; packed close-ups skipped);
    pieces: also each px's piece (-1 off them)."""
    u = np.full(xs.size, -1, np.int64)
    v = np.full(xs.size, -1, np.int64)
    pc = np.full(xs.size, -1, np.int64)
    for f in frs:
        if f.get('closeup'):
            continue
        c0, r0, c1, r1 = f['crop']
        m = (xs >= c0) & (xs < c1) & (ys >= r0) & (ys < r1) & (u < 0)
        u[m], v[m] = FT.crop_to_source(f, xs[m], ys[m])       # through the fragment's turn (fragment_turn)
        pc[m] = int(f['piece'])
    return (u, v, pc) if pieces else (u, v)


def closeup_cells(X, ok, step=2):
    """Cell centres and inward frames of the close-up tifxyz (every step-th cell): rows, cols, P (N, 3), n (N, 3)."""
    cv = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    rr, cc = np.nonzero(cv[::step, ::step])
    rr, cc = rr * step, cc * step
    P, n = LP.bilinear_frame(X[rr, cc].astype(np.float64), X[rr, cc + 1].astype(np.float64),
                             X[rr + 1, cc].astype(np.float64), X[rr + 1, cc + 1].astype(np.float64))
    g = np.isfinite(P).all(1) & np.isfinite(n).all(1)
    return rr[g], cc[g], P[g], n[g]


def carried(labels, near):
    """{piece: dict(samples, carried share)} of the box samples' pieces (labels; -1 = off the strip's pieces)."""
    return {str(int(p)): dict(samples=int((labels == p).sum()), carried=round(float(near[labels == p].mean()), 4))
            for p in np.unique(labels) if p >= 0}


def strip_relation(xs, ys, cc, rr):
    """The least-squares linear map strip (x, y) -> close-up (col, row) over matched samples (vesuvius-c-cc's
    closeup_strip_relation, 2026-10-21): its determinant's sign tells a turn (+) from a mirror (-), and its polar
    rotation is the close-up's turn against the strip (degrees)."""
    A = np.column_stack([xs, ys, np.ones(len(xs))]).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, np.column_stack([cc, rr]).astype(np.float64), rcond=None)
    M = coef[:2].T
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    return dict(det=round(float(np.linalg.det(M)), 4), turn_deg=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 2))


def against_strip(o, relation):
    """Why a close-up whose grid runs against the strip's on one axis is not staged: a turn the stage cannot paste
    (the matches' linear map has a positive determinant: realign the close-up) or a mirror (2026-10-21: the stage only
    knows identity, 180 degrees and mirror, and read cu20261021T221752Z_839632's 92.8-degree turn as a mirror)."""
    if relation and relation.get('det', 0) > 0:
        return (f"the close-up is turned {relation['turn_deg']:+.0f} degrees against the strip (orientation {o}: a "
                f"rotation, not a mirror) -- nothing staged; realign the close-up to turn it onto the strip")
    return (f"the close-up is mirrored against the strip (orientation {o}: one axis reversed, seen from the other side) "
            f"-- nothing staged")


def match_offset(xs, ys, P, n, rr, cc, Pc, nc, labels=None, support=None):
    """The box samples (crop xs, ys; 3-D P, n) against the close-up cells: (dx, dy) = the median of close-up col/row
    minus crop x/y over the samples with a close-up cell within MATCH_VOX, the matched share, the spread (median
    absolute deviation, px) and the median normal agreement (> 0: the close-up's layers run the strip's way).
    labels (each sample's piece): 'pieces' = per piece the share of its samples on the close-up within CARRY_PX of
    the window's offset -- what the paste carries of it."""
    if not len(P) or not len(Pc):
        return None
    d, i = cKDTree(Pc).query(P, distance_upper_bound=MATCH_VOX)
    hit = np.isfinite(d)
    if not hit.any():
        res = dict(samples=int(len(P)), matched=0, share=0.0)
        if labels is not None:
            res['pieces'] = carried(labels, hit)
        return res
    ox, oy = cc[i[hit]] - xs[hit], rr[i[hit]] - ys[hit]
    dx, dy = int(round(float(np.median(ox)))), int(round(float(np.median(oy))))
    res = dict(samples=int(len(P)), matched=int(hit.sum()), share=round(float(hit.mean()), 4), dx=dx, dy=dy,
               spread_px=[round(float(np.median(np.abs(ox - dx))), 1), round(float(np.median(np.abs(oy - dy))), 1)],
               side=round(float(np.median(np.sum(n[hit] * nc[i[hit]], 1))), 3),
               dist_vox_p50=round(float(np.median(d[hit])), 2))
    if hit.sum() >= 3 and np.ptp(xs[hit]) > 0 and np.ptp(ys[hit]) > 0:   # does the close-up's grid run the strip's way?
        res['orient'] = [round(float(np.corrcoef(xs[hit], cc[i[hit]])[0, 1]), 3),
                         round(float(np.corrcoef(ys[hit], rr[i[hit]])[0, 1]), 3)]
        res['relation'] = strip_relation(xs[hit], ys[hit], cc[i[hit]], rr[i[hit]])
    if labels is not None:
        near = np.zeros(len(P), bool)
        near[hit] = np.hypot(ox - dx, oy - dy) <= CARRY_PX
        res['pieces'] = carried(labels, near)
        if support is not None:
            # The offset tolerance is the placement gate above, not a second crop.
            # Once a required piece passes it, retain all of its physical matches.
            support.extend(np.column_stack((labels[hit], cc[i[hit]], rr[i[hit]])).tolist())
    return res


def uncarried(fit, drop):
    """The leaving pieces the close-up does not carry ({piece: carried share}), and the staying pieces' box papyrus it
    leaves out ({piece: samples not carried}): the first refuses the stage, the second is logged."""
    lost, hidden = {}, {}
    for p, q in (fit.get('pieces') or {}).items():
        if int(p) in drop and q['carried'] < CARRY_MIN:
            lost[int(p)] = q['carried']
        elif int(p) not in drop and q['carried'] < CARRY_MIN:
            hidden[int(p)] = int(round(q['samples'] * (1.0 - q['carried'])))
    return lost, hidden


def physical_matches(W, X, ok, P, n, window=None):
    """Read-only coverage, independent of pixel displacement; retain the normal/wrap checks.

    A packed crop is checked on its actual cells, so a match outside it cannot make
    a removed piece pass. The native window planner still chooses the crop.
    """
    from annotator_compare import RegionIndex
    valid = np.zeros_like(ok, dtype=bool)
    valid[:-1, :-1] = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    if window is not None:
        x0, y0, x1, y1 = window
        valid[:max(0, y0)] = False
        valid[max(0, y1):] = False
        valid[:, :max(0, x0)] = False
        valid[:, max(0, x1):] = False
    index = RegionIndex(W, dict(width=X.shape[1], height=X.shape[0]), xyz=X, valid=valid)
    return index.match(P, n)


def box_samples(W, reg, rect, required=(), step=SAMPLE_PX, valid=None):
    """The strip box's placement obligations -- crop xs, ys every step px (SAMPLE_PX), valid or on a required piece --
    with their pieces and their 3-D cells on the sheet (P, n): what place_window matches against a close-up, and
    strip_matches hands the native strip turn."""
    x0, y0, x1, y1 = rect
    if valid is None:
        valid = closeup_mask.PngMask(W / 'regions' / reg['name'] / 'valid.png')
    ys, xs = np.mgrid[y0 + step // 2:y1:step, x0 + step // 2:x1:step]
    ys, xs = ys.ravel(), xs.ravel()
    _,_,labels = crop_to_sheet(reg['fragments'],xs,ys,pieces=True)
    # The signal audit checks every geometrically valid sample of a removed piece,
    # including cells outside the old render mask. Use those same obligations here.
    k = valid[ys, xs] | np.isin(labels,list(required))
    xs, ys = xs[k], ys[k]
    u, v, pc = crop_to_sheet(reg['fragments'], xs, ys, pieces=True)
    k = u >= 0
    sheet = LP.Sheet(W, reg['sheet'])
    P, n = sheet.cells(v[k], sheet.node_col(u[k]))
    g = np.isfinite(P).all(1) & np.isfinite(n).all(1)
    return xs[k][g], ys[k][g], pc[k][g], P[g], n[g]


def strip_matches(req, reg, X, ok):
    """The box's papyrus matched in 3-D (within MATCH_VOX) between its strip and a close-up canvas (X, ok), as the stage
    matches them (place_window): float64 rows (close-up col, row, strip crop x, y) -- the input of the native strip
    turn (closeup_strip_turn; closeup_fibers' fiber_final_align on a fibre-framed sheet)."""
    # Final alignment uses the request's immutable coordinates. Another accepted
    # close-up can be rebuilding the live line mask while this worker reads it.
    valid = None
    if req.get('id'):
        frozen, legacy = cdir(req['id'])/'source_valid.tif', cdir(req['id'])/'source_valid.png'
        if frozen.exists():
            valid = closeup_mask.FrozenMask(frozen, req['rect'], (reg['height'], reg['width']))
        elif legacy.exists():
            valid = closeup_mask.PngMask(legacy)
    xs, ys, _, P, _ = box_samples(ws(), reg, req['rect'], req['drop_pieces'], valid=valid)
    rr, cc, Pc, _ = closeup_cells(X, ok)
    if not len(P) or not len(Pc):
        return np.zeros((0, 4))
    d, i = cKDTree(Pc).query(P, distance_upper_bound=MATCH_VOX)
    hit = np.isfinite(d)
    return np.column_stack([cc[i[hit]], rr[i[hit]], xs[hit], ys[hit]]).astype(np.float64)


def place_window(W, reg, rect, X, ok, support=None, required=()):
    x0, y0, x1, y1 = rect
    xs, ys, labels, P, n = box_samples(W, reg, rect, required)
    rr, cc, Pc, nc = closeup_cells(X, ok)
    fit = match_offset(xs, ys, P, n, rr, cc, Pc, nc, labels=labels, support=support)
    # Fibre alignment can bend/repack a piece by far more than 512 px while
    # retaining its papyrus. The offset check is not evidence of physical loss.
    # Do this after the existing orientation correction, never to excuse a mirror.
    if fit and 'dx' in fit and uncarried(fit, set(required))[0] and not any(o < -0.5 for o in fit.get('orient', [])):
        del rr, cc, Pc, nc
        report(text='Placement: checking physical coverage beyond the translation tolerance')
        tr, tc, _, sign = physical_matches(W, X, ok, P, n)
        hit = tr >= 0
        fit.update(offset_pieces=fit['pieces'], pieces=carried(labels, hit), coverage='physical',
                   matched=int(hit.sum()), share=round(float(hit.mean()), 4))
        if hit.any():
            fit['side'] = round(float(np.median(sign[hit])), 3)
        if support is not None:
            support.clear()
            support.extend(np.column_stack((labels[hit], tc[hit], tr[hit])).tolist())
        report(text=f'Placement: {int(hit.sum()):,}/{len(hit):,} source samples physically matched')
    if not fit or fit['share'] < MIN_MATCHED:
        raise SystemExit(f'the close-up holds too little of the box\'s papyrus to place it: {fit}')
    return [x0 + fit['dx'], y0 + fit['dy'], x1 + fit['dx'], y1 + fit['dy']], fit


def place_whole_canvas(W, reg, rect, X, ok, valid=None):
    """A whole line may be repacked and rotated per piece; verify coverage in physical space."""
    from explore import frames_for_region
    from annotator_compare import RegionIndex
    if valid is None:
        valid=closeup_mask.PngMask(W/'regions'/reg['name']/'valid.png')
    x0,y0,x1,y1=rect
    rr,cc=np.mgrid[y0+SAMPLE_PX//2:y1:SAMPLE_PX,x0+SAMPLE_PX//2:x1:SAMPLE_PX]
    rr,cc=rr.ravel(),cc.ravel();use=valid[rr,cc];rr,cc=rr[use],cc[use]
    _,_,labels=crop_to_sheet(reg['fragments'],cc,rr,pieces=True)
    P,n=frames_for_region(W,reg,rr,cc)
    good=np.isfinite(P).all(1)&np.isfinite(n).all(1)&(labels>=0)
    P,n,labels=P[good],n[good],labels[good]
    index=RegionIndex(W,dict(width=X.shape[1],height=X.shape[0]),xyz=X,valid=ok)
    tr,tc,_,sign=index.match(P,n);hit=tr>=0
    if not len(P) or not hit.any():
        raise ValueError('The complete canvas has no physically matching selected papyrus.')
    fit=dict(samples=len(P),matched=int(hit.sum()),share=float(hit.mean()),pieces=carried(labels,hit),
             side=float(np.median(sign[hit])),rot180=False,whole_region=True,dx=0,dy=0)
    return [0,0,X.shape[1]-1,X.shape[0]-1],fit


def sheet_displayed_spans(W, sheet):
    """The sheet columns the annotator shows for a sheet: every line region's fragments' source u-ranges, sorted
    [(u0, u1, line, piece)]. Pieces are disjoint rectangles of the sheet, so the spans do not overlap."""
    spans = []
    for rj in sorted((W / 'regions').glob('*/region.json')):
        if rj.parent.name.startswith('cu'):
            continue
        try:
            r = H.read(rj)
        except (OSError, ValueError):
            continue
        if r.get('sheet') != sheet or r.get('line') is None or r.get('closeup'):
            continue
        for f in r.get('fragments', []):
            if f.get('closeup'):
                continue
            s = f['source']
            spans.append((int(s[0]), int(s[2]), r['name'], int(f.get('piece', -1))))
    spans.sort()
    return spans


def sheet_layout_dir(req):
    """The assembly layout the sheet was rendered from (the first original block's render receipt names its mesh)."""
    cfg = A.config()
    rep = H.read(A.sheet_input(cfg, req, 'report'))
    led = next((b['ledger'] for b in rep.get('blocks', []) if b.get('ledger') and not str(b.get('k', '')).startswith('cu:')
                and not b.get('closeup')), rep.get('ledger'))
    return Path(H.read(ROOT / led)['mesh']).parent


def regions_displayed(layout, regions, spans):
    """Of the assembly regions asked for, those shown in a line: a region is displayed where one of its charts'
    origin (region_pack.csv du, sheet px) lies in a displayed span -> {region: sorted [(line, piece)]}."""
    out = {}
    if not spans or not regions:
        return out
    starts = np.array([s[0] for s in spans], np.float64)
    ends = np.array([s[1] for s in spans], np.float64)
    want = set(int(r) for r in regions)
    with open(layout / 'region_pack.csv', newline='') as f:
        for row in csv.DictReader(f):
            R = int(row['protected_region'])
            if R not in want:
                continue
            du = float(row['du'])
            i = int(np.searchsorted(starts, du, side='right')) - 1
            if i >= 0 and du < ends[i]:
                out.setdefault(R, set()).add((spans[i][2], spans[i][3]))
    return {R: sorted(v) for R, v in out.items()}


def closeup_cell_sources(cid, Pc):
    """Each close-up cell's chart (the nearest vertex of the close-up's final surface, whose verts are (z,y,x)) and
    that chart's assembly region (-1: a chart the close-up grew, not in the sheet index)."""
    import closeup_seed as S
    summ = H.read(OUT / cid / f'{cid}_closeup_summary.json')
    stem = Path(summ['final_dir']) / summ['final_stem']
    vm = Path(f'{stem}_surface.vmesh')
    h = S.header(vm)
    with S.mapped(vm, '<f4', h['vo'], (h['nv'], 3)) as xyz:
        _, iv = cKDTree(np.ascontiguousarray(xyz[:, ::-1], dtype=np.float64)).query(np.asarray(Pc, np.float64))
    chart = np.fromfile(f'{stem}_surface_chart.i32', '<i4')[iv]
    index = OUT / cid / 'seed_layout' / 'sheet_index.json'
    if not index.exists():
        req = H.read(cdir(cid) / 'request.json')
        index = Path(sheet_entry(A.config(), req['sheet'])['closeup']['layout']) / 'sheet_index.json'
    charts = H.read(index)['charts']
    ids = np.array([c['id'] for c in charts], np.int64)
    regs = np.array([c['region'] for c in charts], np.int64)
    order = np.argsort(ids)
    ids, regs = ids[order], regs[order]
    j = np.clip(np.searchsorted(ids, chart), 0, max(len(ids) - 1, 0))
    region = np.where((len(ids) > 0) & (ids[j] == chart), regs[j], -1) if len(ids) else np.full(len(chart), -1)
    return chart, region


def duplication_check(cid, W, reg, req, X, ok, win):
    """What the pasted window would show besides the box's own papyrus, by source, and whether any of it is papyrus
    the annotator already shows in another line (2026-10-24: the user rejected cu20261024T203929Z_2b6327, whose box
    came back half new material with nothing saying what it was: 43% grown by the completion passes and 7% adopted
    from four assembly regions 50-900k sheet px away -- the strip's left/right neighbours are NOT the physical
    neighbours, they lie 600-1300 vox off in 3-D, so a check against them measures nothing).
    Every window cell (DUP_STEP_PX lattice) is classed by its chart: own (the regions the paste replaces), adopted
    (another assembly region's chart) or grown; an adopted region is `displayed` when one of its charts' origin lies
    in a line's fragment. The share of the window on displayed foreign regions is the duplication: above DUP_MAX the
    paste is refused (the same papyrus would be shown twice); the grown share is reported, not gated (the close-up's
    own contact guards own it)."""
    rr, cc, Pc, _ = closeup_cells(X, ok, step=DUP_STEP_PX)
    inw = (cc >= win[0]) & (cc < win[2]) & (rr >= win[1]) & (rr < win[3])
    rr, cc, Pc = rr[inw], cc[inw], Pc[inw]
    if not len(Pc):
        return duplication_summary(np.zeros(0, object), np.zeros(0, np.int64), np.zeros(0, bool), set(), {})
    _, _, _, P_own, _ = box_samples(W, reg, req['rect'], req['drop_pieces'], step=DUP_STEP_PX)
    new = np.ones(len(Pc), bool)
    if len(P_own):
        d, _ = cKDTree(P_own).query(Pc, distance_upper_bound=MATCH_VOX)
        new = ~np.isfinite(d)
    _, region = closeup_cell_sources(cid, Pc)
    kind, own = cell_kinds(region, new)
    regs = np.unique(region[kind == 'adopted']).tolist()
    shown = regions_displayed(sheet_layout_dir(req), regs, sheet_displayed_spans(W, req['sheet']))
    out = duplication_summary(kind, region, new, own, shown)
    out['_trim'] = (rr[trim_cells(kind, region, shown)], cc[trim_cells(kind, region, shown)])
    return out


def cell_kinds(region, new, own_min=0.02):
    """Each cell's kind from its chart's assembly region (-1 = grown): 'own' (a region holding at least own_min of the
    cells matched to the box's papyrus -- the seed's regions; a foreign chart touching the box's rim within MATCH_VOX
    does not become own), 'adopted' (another region's chart) or 'grown'."""
    region, new = np.asarray(region, np.int64), np.asarray(new, bool)
    kind = np.where(region < 0, 'grown', 'adopted').astype(object)
    matched = region[~new]
    own = set(int(r) for r in np.unique(matched) if r >= 0 and (matched == r).mean() >= own_min)
    kind[np.isin(region, list(own))] = 'own'
    return kind, own


def trim_cells(kind, region, shown):
    """The cells the paste must not show: adopted charts of regions displayed in a line (boolean index)."""
    return (np.asarray(kind, object) == 'adopted') & np.isin(np.asarray(region, np.int64), [int(R) for R in shown])


def duplication_summary(kind, region, new, own, shown):
    kind, region, new = np.asarray(kind, object), np.asarray(region, np.int64), np.asarray(new, bool)
    out = dict(window_cells=int(len(kind)), step_px=DUP_STEP_PX, limit=DUP_MAX, own_regions=sorted(int(r) for r in own),
               kinds={}, kinds_new={}, adopted_regions={}, displayed_share=0.0, grown_share=0.0, new_share=0.0,
               trimmed_cells=0)
    if not len(kind):
        return out
    for label, m in (('kinds', np.ones(len(kind), bool)), ('kinds_new', new)):
        u, n = np.unique(kind[m], return_counts=True)
        out[label] = {str(k): int(v) for k, v in zip(u, n)}
    regs, cnt = np.unique(region[kind == 'adopted'], return_counts=True)
    out['adopted_regions'] = {int(R): dict(cells=int(c), displayed=list(shown.get(int(R), []))) for R, c in zip(regs, cnt)}
    trim = trim_cells(kind, region, shown)
    out['trimmed_cells'] = int(trim.sum())
    out['displayed_share'] = round(float(trim.mean()), 4)
    out['grown_share'] = round(float((kind == 'grown').mean()), 4)
    out['new_share'] = round(float(new.mean()), 4)
    return out


def apply_trim(ok, rows, cols, step=DUP_STEP_PX):
    """The lattice cells (rows, cols = their top-left tifxyz cell) made invalid on the close-up's node grid: every
    node of each step x step block of cells, so the paste's mask, map and CT drop them (a halo of at most step px)."""
    ok = ok.copy()
    for r, c in zip(np.asarray(rows, np.int64), np.asarray(cols, np.int64)):
        ok[r:r + step + 1, c:c + step + 1] = False
    return ok


def place_request(cid, req, reg, X, ok, support=None, rotated=False):
    """Use the same original coverage obligations for staging and improvement rounds."""
    if req.get('assembly_replacement_sources') is not None or not whole_region_request(req):
        win, fit = place_window(ws(), reg, req['rect'], X, ok, support=support,required=req['drop_pieces'])
        if req.get('assembly_replacement_sources') is not None:
            from assembly_sources import measure
            fit = measure(sys.modules[__name__], req, X, ok, fit, support, rotated=rotated)
        for piece in req['drop_pieces']:
            fit['pieces'].setdefault(str(piece), dict(samples=0, carried=0))
        return win, fit
    source_valid = cdir(cid) / 'source_valid.tif'
    if source_valid.exists():
        valid = closeup_mask.FrozenMask(source_valid,req['rect'],(reg['height'],reg['width']))
    else:
        source_valid = cdir(cid) / 'source_valid.png'
        valid = closeup_mask.PngMask(source_valid) if source_valid.exists() else None
    win, fit = place_whole_canvas(ws(), reg, req['rect'], X, ok, valid)
    for piece in req['drop_pieces']:
        fit['pieces'].setdefault(str(piece), dict(samples=0, carried=0))
    return win, fit


def grow_window(win, rect, cv):
    """The box-sized window grown up and down to the close-up's papyrus in its columns (user 2026-10-09: "it feels like
    they seem to be cropping at the bottom of the box. if they need to extend in an axis to get more space, they should
    do so"): down as far as the close-up has papyrus there (the strip line grows), up as far as it has it or the line's
    top allows (the patch's crop top stays >= 0). cv: the close-up's cell mask. Returns (window, up, down)."""
    wx0, wy0, wx1, wy1 = win
    a0, a1 = max(0, wx0), min(cv.shape[1], wx1)
    rows = np.nonzero(cv[:, a0:a1].any(1))[0] if a1 > a0 else np.zeros(0, np.int64)
    if not rows.size:
        return list(win), 0, 0
    top = min(wy0, max(int(rows[0]), wy0 - int(rect[1])))
    bot = max(wy1, int(rows[-1]) + 1)
    return [wx0, top, wx1, bot], wy0 - top, bot - wy1


def window_tool():
    import engine_audit
    return engine_audit.resolve('closeup_window')['path']


def replacement_closeups(req):
    """Explicit regeneration ancestry replaces its own accepted versions, never neighbouring close-ups."""
    replaced = sorted({s['restored_closeup'] for s in req.get('assembly_replacement_sources', [])
                       if s.get('restored_closeup')})
    seen = {req.get('id')}
    parent = req.get('regenerated_from')
    while parent:
        if parent in seen:
            raise ValueError('Cyclic close-up regeneration history')
        seen.add(parent)
        source = H.read(cdir(parent)/'request.json')
        if source.get('line') != req.get('line') or source.get('sheet') != req.get('sheet'):
            raise ValueError('A replacement close-up must belong to the same line and sheet')
        if parent not in replaced:
            replaced.append(parent)
        parent = source.get('regenerated_from')
    return replaced


def finish_window(cid, req, reg, win, fit, ok, support):
    """Keep the native crop 1:1 and let the native strip planner make room for required pieces.

    Retain the median fit for correspondence searches: the crop's left edge may move independently.
    Native plan inputs/results are saved for reproduction; Python only wires their coordinates.
    """
    x0,y0,x1,y1 = req['rect']
    px,py = req['page_box'][:2]
    if req.get('operation') == 'depth-restore':
        # This is a verified exact raster crop, with unchanged world nodes.
        # Its placement is fixed by provenance, including newly unmasked cells.
        import depth_restoration
        depth_restoration.qualify(cid)
        if ok.shape != (y1-y0+1,x1-x0+1) or fit.get('rot180') or fit.get('flip') or fit['side'] < 0:
            raise ValueError('Depth restoration changed its original grid frame')
        return [0,0,x1-x0,y1-y0],dict(fit,exact_source_crop=True),[px+x0,py+y0,px+x1,py+y1]
    whole = whole_region_request(req)
    if whole:
        up,down = 0,max(0,win[3]-(y1-y0))
    else:
        cv = ok[:-1,:-1] & ok[:-1,1:] & ok[1:,:-1] & ok[1:,1:]
        win,up,down = grow_window(win,req['rect'],cv)
    fit = dict(fit,grown_up=up,grown_down=down)
    page = [px+x0,py+y0-up,px+x0+win[2]-win[0],py+y0-up+win[3]-win[1]]
    if whole:
        return win,fit,page
    # Growth has no match on the old strip. Preserve every renderable cell,
    # including new lobes; the duplication gate then checks this entire window.
    # Only measure bounds here: placement and obstacle avoidance remain native.
    rows = np.flatnonzero(cv.any(axis=1))
    cols = np.flatnonzero(cv.any(axis=0))
    if not len(rows) or not len(cols):
        raise ValueError('Close-up has no renderable cells')
    material_bounds = [int(cols[0]),int(rows[0]),int(cols[-1])+1,int(rows[-1])+1]
    fit['complete_material_canvas'] = True
    if req.get('operation') == 'assembly':
        fit['complete_imported_canvas'] = True
    # Use the live line's stationary fragments, including accepted close-ups, so an
    # expanded rectangle cannot cover work accepted since this request was made.
    path = ws()/'regions'/req['line']/'region.json'
    current = H.read(path) if path.exists() else reg
    cx,cy = current.get('page_box',req['page_box'])[:2]
    drop = set(req['drop_pieces'])
    replaced = set(replacement_closeups(req))
    obstacles = [[cx+f['crop'][0],cy+f['crop'][1],cx+f['crop'][2],cy+f['crop'][3]]
                 for f in current['fragments'] if f.get('closeup') not in replaced
                 and (f.get('closeup') or f.get('piece') not in drop)]
    data = dict(window=win,page_rect=page,page_origin=[px,py],canvas=[ok.shape[1]-1,ok.shape[0]-1],
                pad=SAMPLE_PX,required=req['drop_pieces'],matches=support,obstacles=obstacles,
                material_bounds=material_bounds)
    folder = OUT/cid/'window_plans'
    folder.mkdir(parents=True,exist_ok=True)
    source = folder/(uuid.uuid4().hex[:12]+'.json')
    write_json(source,data)
    exe = window_tool()
    proc = subprocess.run([str(exe),'--closeup-window',str(source)],cwd=str(ROOT),capture_output=True,text=True)
    source.with_suffix('.log').write_text(proc.stderr,encoding='utf-8')
    if proc.returncode:
        raise ValueError(f'Close-up window planning failed: {proc.stderr.strip()} (input {source})')
    plan = json.loads(proc.stdout)
    a,b,c,d = plan['window']
    if a > material_bounds[0] or b > material_bounds[1] or c < material_bounds[2] or d < material_bounds[3]:
        raise ValueError('Close-up window planner clipped renderable material; update the closeup_window engine')
    write_json(source.with_suffix('.plan.json'),dict(plan,tool=str(exe)))
    fit['window_plan'] = dict(plan,input=rel(source),tool=str(exe))
    return plan['window'],fit,plan['page_rect']


def destination_collisions(current, patch, page_rect=None):
    """The live line's staying fragments that the patch's destination (page_rect, else its own) would cover: not the
    pieces it removes, not the close-ups it replaces, not its own fragment (a retried accept may have placed it)."""
    px,py = current['page_box'][:2]
    x0,y0,x1,y1 = page_rect or patch['page_rect']
    drop = set(patch['drop_pieces'])
    replaced = set(patch.get('replaces_closeups', []))
    out = []
    for f in current['fragments']:
        if f.get('closeup') in replaced or (f.get('closeup') and f.get('closeup') == patch.get('id')):
            continue
        if not f.get('closeup') and f.get('piece') in drop:
            continue
        a,b,c,d = f['crop']
        if x0 < px+c and px+a < x1 and y0 < py+d and py+b < y1:
            out.append(f)
    return out


def check_expanded_destination(W, req, patch):
    """A neighbouring acceptance since planning must not be overwritten by an expanded preview."""
    if not patch.get('replace_page_rect'):
        return
    if destination_collisions(H.read(W/'regions'/req['line']/'region.json'), patch):
        raise ValueError('The expanded close-up destination now overlaps a staying fragment; restage the preview.')


def plan_window(data, folder, stem):
    """The close-up window planner (role closeup_window) on one input: (plan, input path); files kept in folder."""
    folder.mkdir(parents=True, exist_ok=True)
    source = folder/f'{stem}.json'
    write_json(source, data)
    exe = window_tool()
    proc = subprocess.run([str(exe),'--closeup-window',str(source)],cwd=str(ROOT),capture_output=True,text=True)
    source.with_suffix('.log').write_text(proc.stderr,encoding='utf-8')
    if proc.returncode:
        raise ValueError(f'Close-up window planning failed: {proc.stderr.strip()} (input {source})')
    plan = dict(json.loads(proc.stdout), tool=str(exe))
    write_json(source.with_suffix('.plan.json'), plan)
    return plan, source


def settle_destination(cid, W, req, patch):
    """The destination an accept applies: first applied, first placed (2026-10-31, the user on two refused accepts:
    "Go figure out those failures"). 95dcd9 (line87) and bea618 (line77) were staged beside 791dac and fc91f8, all
    against the line before any was applied; each expanded window (28-44% grown material) was packed into the same
    free band below the line, the neighbour was applied first, and the accept then refused for good: "restage the
    preview", which nothing could do for a decided preview. Their papyrus did not repeat the neighbour's (0.12% / 0.26%
    of cells within MATCH_VOX, scattered; output/annotator_closeup_overlap_20261031). A destination that a fragment
    applied since planning now covers is planned again by the same window planner, from the saved input with the live
    line's stationary fragments as obstacles (finish_window's): the window -- the reviewed content -- must come back
    unchanged, only its place on the strip moves (the planner moves it below what it meets). Returns (patch, move): the
    given patch and None when nothing collides; else the moved patch and the move record (destination_moved)."""
    if not patch.get('replace_page_rect'):
        return patch, None
    current = H.read(W/'regions'/req['line']/'region.json')
    hit = destination_collisions(current, patch)
    if not hit:
        return patch, None
    wp = (patch.get('fit') or {}).get('window_plan') or {}
    source = ROOT/wp['input'] if wp.get('input') else None
    if source is None or not source.exists():
        raise ValueError('The expanded close-up destination now overlaps a staying fragment and its window plan is not '
                         'saved, so it cannot be placed again; regenerate the close-up.')
    cx,cy = current['page_box'][:2]
    drop = set(req['drop_pieces'])
    replaced = set(replacement_closeups(req))
    obstacles = [[cx+f['crop'][0],cy+f['crop'][1],cx+f['crop'][2],cy+f['crop'][3]]
                 for f in current['fragments'] if f.get('closeup') not in replaced and f.get('closeup') != patch.get('id')
                 and (f.get('closeup') or f.get('piece') not in drop)]
    plan, inp = plan_window(dict(H.read(source), obstacles=obstacles), OUT/cid/'window_plans',
                            'accept_' + uuid.uuid4().hex[:12])
    if [int(v) for v in plan['window']] != [int(v) for v in wp.get('window', patch['window_canvas'])]:
        raise ValueError(f"Placing the close-up again changed its window ({plan['window']} for {wp.get('window')}); "
                         'regenerate the close-up.')
    new = [int(v) for v in plan['page_rect']]
    if destination_collisions(current, patch, new):
        raise ValueError(f'The close-up planned again at {new} still overlaps a staying fragment (input {inp}).')
    move = dict(utc=H.now(), page_rect_before=[int(v) for v in patch['page_rect']], page_rect=new,
                because=[[int(f['piece']), f.get('closeup')] for f in hit], plan_input=rel(inp),
                rule='settle_destination: planned again against the live line (first applied, first placed)')
    moved = dict(patch, page_rect=new, destination_moved=move,
                 fit=dict(patch['fit'], window_plan=dict(plan, input=rel(inp))))
    log(f"{cid}: its destination {move['page_rect_before']} is covered by {move['because']} applied since planning; "
        f"planned again at {new}")
    return moved, move


def stroke_side(e, rect):
    """'in' when a stroke record's footprint (its points +- radius) lies inside rect [x0, y0, x1, y1], 'out' when it
    misses rect, 'both' when it crosses rect's edge."""
    q = np.asarray(e['pts'], np.int64).reshape(-1, 2)
    if not len(q):
        return 'out'
    r = int(e.get('radius') or 0)
    a, b = q.min(0) - r, q.max(0) + r
    x0, y0, x1, y1 = rect
    if a[0] >= x0 and b[0] < x1 and a[1] >= y0 and b[1] < y1:
        return 'in'
    if b[0] < x0 or a[0] >= x1 or b[1] < y0 or a[1] >= y1:
        return 'out'
    return 'both'


def shift_preview_records(edits, dx, dy, line, pv, cid, rect=None, move=(0, 0)):
    """shift_records for a preview whose close-up was placed again at accept (settle_destination): the strokes on the
    close-up (inside rect, its crop on the preview) follow it by move as well; a stroke crossing its edge cannot be
    carried exactly, so the accept refuses rather than split it."""
    if rect is None or not any(move):
        return shift_records(edits, dx, dy, line, pv, cid)
    sides = [stroke_side(e, rect) if not e.get('turns') else 'out' for e in edits]
    if 'both' in sides:
        raise ValueError('A stroke on the preview crosses the edge of the close-up, which was placed again at a new '
                         'place on the line; it cannot follow the close-up. Erase or split that stroke on the preview, '
                         'then retry the strip update.')
    out, skipped = [], []
    for e, s in zip(edits, sides):                      # in their order: a later stroke replays over an earlier one
        mx, my = move if s == 'in' else (0, 0)
        o, k = shift_records([e], dx + mx, dy + my, line, pv, cid)
        out += o
        skipped += k
    return out, skipped


def preview_move(s, cid, preview_info):
    """(the close-up's crop on its preview, (dx, dy)) when its accept placed it again (s: the accept's state, its
    destination_moved), else (None, (0, 0))."""
    m = (s or {}).get('destination_moved')
    if not m:
        return None, (0, 0)
    f = next((g for g in preview_info.get('fragments', []) if g.get('closeup') == cid), None)
    if f is None:
        raise ValueError('The close-up was placed again, but its preview holds no fragment of it to move strokes with')
    return [int(v) for v in f['crop']], (m['page_rect'][0] - m['page_rect_before'][0],
                                          m['page_rect'][1] - m['page_rect_before'][1])


def window_of(img, win, fill=0):
    """img[..., y0:y1, x0:x1] of a window that may leave the image (fill outside)."""
    x0, y0, x1, y1 = win
    out = np.full(img.shape[:-2] + (y1 - y0, x1 - x0), fill, img.dtype)
    a0, b0, a1, b1 = max(0, x0), max(0, y0), min(img.shape[-1], x1), min(img.shape[-2], y1)
    if a0 < a1 and b0 < b1:
        out[..., b0 - y0:b1 - y0, a0 - x0:a1 - x0] = img[..., b0:b1, a0:a1]
    return out


TURNS = ('rot180', 'flip_lr', 'flip_ud')   # the close-up canvas turns the stage pastes: each keeps the axes


def as_turn(rot):
    """A canvas turn argument: False / None (as is), True (turned 180 degrees, the original flag) or a TURNS name."""
    if rot is True:
        return 'rot180'
    if not rot:
        return None
    if rot not in TURNS:
        raise ValueError(f'unknown close-up canvas turn {rot!r}')
    return rot


def patch_turn(p):
    """The turn of a close-up's canvas against its strip on a patch, fit or block ledger: 'rot180', 'flip_lr' (columns
    reversed), 'flip_ud' (rows reversed) or None. Records before 2026-10-23 carry only rot180."""
    p = p or {}
    return as_turn(p.get('flip') or bool(p.get('rot180')))


def turn_grid(a, rot):
    """An array whose FIRST two axes are (rows, columns) -- a node grid X (H, W, 3), a mask -- under a canvas turn."""
    t = as_turn(rot)
    if t is None:
        return a
    return np.ascontiguousarray(a[slice(None, None, -1 if t in ('rot180', 'flip_ud') else 1),
                                  slice(None, None, -1 if t in ('rot180', 'flip_lr') else 1)])


def turn_rect(rect, w, h, rot):
    """A [x0, y0, x1, y1) rect of a w x h canvas on the turned canvas (each turn is its own inverse)."""
    t = as_turn(rot)
    a, b, c, d = rect
    if t in ('rot180', 'flip_lr'):
        a, c = w - c, w - a
    if t in ('rot180', 'flip_ud'):
        b, d = h - d, h - b
    return [a, b, c, d]


def canvas_turn(o, relation):
    """(turn, refusal) of a close-up placed against its strip, from the placement's orientation o (the correlations of
    strip x with close-up columns and of strip y with rows) and the matches' linear map: 'rot180' when both axes run
    against the strip (PHerc1203ztfix2 line04/05, 2026-10-09); 'flip_lr' / 'flip_ud' when one does and the map is a
    mirror (det < 0) -- a piece the strip shows reflected for reading (readerv2_annotate.piece_turns: a mirror-handed
    piece reads flip_lr / flip_ud), so the close-up of the same papyrus is pasted reflected the same way (the user,
    2026-10-23: "it's unclear to me that mirroring *should* cause rejection"); a refusal when one axis runs against
    the strip under a positive determinant: a turn, which the strip turn (closeup_strip_turn) has to take out."""
    if not o:
        return None, None
    lr, ud = o[0] < -0.5, o[1] < -0.5
    if lr and ud:
        return 'rot180', None
    if lr == ud:
        return None, None
    if relation and relation.get('det', 0) > 0:
        return None, against_strip(o, relation)
    return ('flip_lr' if lr else 'flip_ud'), None


def canvas_window(img, win, rot=False, fill=0):
    """window_of on a close-up render canvas under a canvas turn (as_turn: True / 'rot180' = turned 180 degrees,
    'flip_lr' / 'flip_ud' = mirrored on one axis). A canvas px (r, c) is the cell whose first node is (r, c) and the
    canvas is node-sized, so the turned cell (R, C) is the canvas px (H - 2 - R, W - 2 - C), a flip on its own axis."""
    t = as_turn(rot)
    if t is None:
        return window_of(img, win, fill)
    x0, y0, x1, y1 = win
    H_, W_ = img.shape[-2], img.shape[-1]
    if t in ('rot180', 'flip_lr'):
        x0, x1 = W_ - 1 - x1, W_ - 1 - x0
    if t in ('rot180', 'flip_ud'):
        y0, y1 = H_ - 1 - y1, H_ - 1 - y0
    out = window_of(img, [x0, y0, x1, y1], fill)
    return np.ascontiguousarray(out[..., slice(None, None, -1 if t in ('rot180', 'flip_ud') else 1),
                                    slice(None, None, -1 if t in ('rot180', 'flip_lr') else 1)])


def closeup_grid(cid, rot=False):
    """The close-up's final tifxyz (x/y/z nodes, valid nodes), under a canvas turn (as_turn) when rot."""
    sc, sub, name, _ = closeup_outputs(cid)
    tx = sub / 'mesh' / f'{name}_p000'
    X = np.stack([tifffile.imread(tx / f'{a}.tif').astype(np.float32) for a in 'xyz'], -1)
    ok = (X > -0.5).all(-1) & (tifffile.imread(tx / 'mask.tif') > 0)
    if as_turn(rot) is not None:
        X, ok = turn_grid(X, rot), turn_grid(ok, rot)
    return X, ok


def write_chunks(zdir, za, st, P):
    """The window stack st (depth, h, w) as whole-depth chunk files of an uncompressed sheet volume, from column P
    (a chunk boundary) and row 0; the chunks' parts past the window are zero."""
    if za.get('compressor') is not None or list(za['chunks']) != [st.shape[0], CHUNK, CHUNK]:
        raise SystemExit(f'{zdir}: not an uncompressed whole-depth {CHUNK} px chunked volume')
    if P % CHUNK:
        raise ValueError('a window starts on a chunk boundary')
    sep = za.get('dimension_separator', '.')
    d, h, w = st.shape
    n = 0
    for j in range(-(-h // CHUNK)):
        for i in range(P // CHUNK, -(-(P + w) // CHUNK)):
            ch = np.zeros((d, CHUNK, CHUNK), np.uint8)
            c0, r0 = i * CHUNK - P, j * CHUNK
            c1, r1 = min(w, c0 + CHUNK), min(h, r0 + CHUNK)
            ch[:, :r1 - r0, :c1 - c0] = st[:, r0:r1, c0:c1]
            key = sep.join(('0', str(j), str(i)))
            # (2026-11-06) flushed to the disk before the rename: a power cut left a window's 19 chunks all zero bytes
            write_bytes_durable(zdir / key, ch.tobytes(order='C'))
            n += 1
    return n


def add_sidecar(raster_path, cid, col0, block_path):
    side = Path(f'{raster_path}.closeups.json')
    sd = H.read(side) if side.exists() else dict(schema='closeup-appended-columns-v1', blocks=[])
    sd['blocks'] = [b for b in sd['blocks'] if b.get('id') != cid] + [dict(id=cid, col0=int(col0), path=rel(block_path))]
    write_json(side, sd)


def sheet_ct_window(rep):
    """(lo, hi, sheet_layers.exe) of the sheet's CT page: the block lane's one contrast window over all blocks
    (<blocks_from>/ct/ct_window.json, applied by that run's frozen <blocks_from>/bin/sheet_layers.exe); None when the
    sheet has none (the signal audit then measures the CT page as it is)."""
    bf = rep.get('blocks_from')
    if not bf:
        return None
    bfp = TE.local_path(bf)                     # written on another machine: re-based (toolchain_env)
    wj, exe = bfp / 'ct' / 'ct_window.json', TE.tool(bfp / 'bin' / 'sheet_layers.exe')
    w = H.read(wj) if wj.exists() else {}
    if 'lo' not in w or 'hi' not in w:
        return None
    if not exe.exists():
        # 2026-10-13 (toolchain port): this used to pass in silence, and the CT block went in without the sheet's
        # contrast window; say so where the job log shows it
        print(f'WARNING: {wj} gives the sheet a CT contrast window, but its run\'s sheet_layers ({exe}) is not '
              'here: the CT block is pasted WITHOUT that window', file=sys.stderr, flush=True)
        return None
    return int(w['lo']), int(w['hi']), exe


def replace_retry(src, dst, tries=10):
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:                          # Windows: a reader has dst open
            if k == tries - 1:
                raise
            time.sleep(1.0 + k)


def window_ct(raw_tif, mask_tif, out_tif, lo, hi, exe):
    """The CT under the sheet's contrast window by the sheet's own sheet_layers: --canvas-to-sheet with an identity
    ledger (no piece reflected, the grid on itself) and --stretch-values LO HI -- the LUT and the zero-off-the-mask rule
    the sheet's CT page went through (RawtexTifxyz_apply_window)."""
    with tifffile.TiffFile(raw_tif) as t:
        h, w = t.pages[0].shape[:2]
    led = Path(out_tif).with_name(Path(out_tif).stem + '_identity_ledger.json')
    write_json(led, dict(schema='closeup-ct-window-identity-v1', node_grid=dict(shape_hw=[h, w]),
                         sheet_grid=dict(shape_hw=[h, w]), pieces=[], canvas_ct_mask=str(mask_tif)))
    part = Path(out_tif).with_name(Path(out_tif).name + '.partial.tif')
    r = subprocess.run([str(exe), '--canvas-to-sheet', str(led), str(raw_tif), str(part), '--stretch-values', str(lo),
                        str(hi)], capture_output=True, text=True)
    if r.returncode or not part.exists():
        raise SystemExit(f'sheet_layers --canvas-to-sheet --stretch-values exit {r.returncode}: {r.stderr[-400:]}')
    replace_retry(part, out_tif)


def put_ct(ob, cid, P, ct, mask, rep):
    """The window's CT block as the sheet's CT page shows CT (user 2026-10-09: "make sure it doesn't *compress*
    signal"): the close-up's render composite is raw, the sheet's page went through one contrast window, and pasted raw
    it showed 0.44 of the strip's contrast at the same papyrus. The raw composite is kept beside it."""
    out, raw, msk = (ob / f'{cid}_{P}_{k}.tif' for k in ('ct', 'ct_raw', 'ct_mask'))
    tifffile.imwrite(raw, ct)                            # uncompressed: the C tool's input
    cw = sheet_ct_window(rep)
    if cw is None:
        shutil.copyfile(raw, out)
        return None
    tifffile.imwrite(msk, mask)
    window_ct(raw, msk, out, *cw)
    write_json(ob / f'{cid}_{P}_ct_window.json', dict(lo=cw[0], hi=cw[1], sheet_layers=str(cw[2]), raw=str(raw),
                                                       mask=str(msk), created_utc=H.now()))
    return [cw[0], cw[1]]


def append_block(cid, reg, se, rect, win, sub, name, tag, X, ok, reverse, rot=False):
    """The window appended to the sheet grid past its columns: (A0 = the old width, P = the window's first column)."""
    cfg = A.config()
    box = reg['box']
    tb = box.lower()
    zdir = A.sheet_input(cfg, se, 'volume')
    rep_p = A.sheet_input(cfg, se, 'report')
    bdir = rep_p.parent
    w, h = win[2] - win[0], win[3] - win[1]           # the window, grown to the close-up's height
    st = canvas_window(zarr.open(str(sub / 'render' / f'{name}_layers.zarr' / '0'), mode='r')[:], win, rot)
    if reverse:
        st = np.ascontiguousarray(st[::-1])
    cv = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]           # canvas px (r, c) = tifxyz cell (r, c)
    mask = (window_of(cv, win, False) & st.any(0)).astype(np.uint8) * 255
    ct = canvas_window(tifffile.imread(sub / 'render' / f'{name}_ct_composite.tif'), win, rot)
    mp = canvas_window(tifffile.imread(sub / 'ink' / f'{name}_{tag}.tif'), win, rot)
    mp[mask == 0] = 0
    ob = OUT / cid / 'block'
    ob.mkdir(parents=True, exist_ok=True)
    imgs = (('mask', mask), ('ct', ct), (tag, mp))     # written once the window's first column P is known: every
    # appended window has its own files (2026-10-09: a re-stage rewrote the block tifxyz that the 3-D placement had
    # just memory-mapped through label_port.Sheet, and Windows refused the write)
    cs = A.sheet_cfg(cfg, se)
    outs = ROOT / cs['ink_outs']
    # 2026-11-20: no time limit. One close-up at a time appends to the sheet volume (~5 min each on the PHerc0358 slab),
    # so a burst of stages queues for hours; 25+ failed after 900 s on 11-20 although nothing was wrong with them (the
    # user: "close-ups should not fail waiting on the lock")
    with Lock(bdir / 'closeups.lock', wait_s=None):
        wait_for_disk(bdir)                                                      # 2026-11-20: never fill the drive
        report(text='Writing into the sheet volume (one close-up at a time)')     # the annotator's stage phase
        za = H.read(zdir / '.zarray')
        rep = H.read(rep_p)
        area = best_area(cid)
        done = [b for b in rep['blocks'] if b.get('closeup') == cid and b.get('window_canvas') == list(win)
                and b.get('area', cid) == area]
        if done:                                          # appended by an earlier try of this stage: reused
            b = done[-1]
            log(f"{cid}: its window is already appended to {box} (block [{b['col0']}, {b['col1']})); reused")
            return int(b['col0']), int(b['col1']) - w
        A0 = int(za['shape'][2])
        if int(rep['blocks'][-1]['col1']) != A0:
            raise SystemExit(f'{box}: its volume ({A0} columns) and report ({rep["blocks"][-1]["col1"]}) disagree')
        if st.shape[0] != int(za['shape'][0]):
            raise SystemExit(f'{box}: a {st.shape} window does not fit the volume {za["shape"]}')
        if h > int(za['shape'][1]):      # a close-up taller than the sheet (user 2026-10-09: "if they need to extend in an
            # axis to get more space, they should do so"): the volume grows rows. Its own columns are read only through
            # their fragments' source rects (rows below the old height) and hold no chunk files past it (fill = 0);
            # the window's chunks fill its new rows. The rasters' appended blocks are window-sized (Appended).
            log(f'{cid}: the sheet volume grows from {za["shape"][1]} to {h} rows for this window')
            za['shape'][1] = h
        P = -(-A0 // CHUNK) * CHUNK
        files = {}
        for key, img in imgs:
            files[key] = ob / f'{cid}_{P}_{key}.tif'
            if key != 'ct':
                tifffile.imwrite(files[key], img, compression='zlib')
        ct_window = put_ct(ob, cid, P, ct, mask, rep)     # the CT under the sheet's contrast window
        nch = write_chunks(zdir, za, st, P)
        for raster, blk in ((A.sheet_input(cfg, se, 'mask'), files['mask']),
                            (outs / 'ct' / f"{reg['sheet']}_ct.tif", files['ct']),
                            (outs / f"{reg['sheet']}_{A.pub_label(cs)}_bestquality_ink.tif", files[tag])):
            add_sidecar(raster, cid, P, blk)
        # the tifxyz block (label tools): node grid = the window's cells + 1, -1 = no surface; columns [A0, P) empty
        off = P - A0
        seg = ob / f'{cid}_{P}_tifxyz'
        seg.mkdir(exist_ok=True)
        x0, y0, x1, y1 = win
        for ai, ax in enumerate('xyz'):
            a = np.full((h + 1, off + w + 1), -1.0, np.float32)
            nod = np.where(ok, X[..., ai], -1.0).astype(np.float32)
            a[:, off:] = window_of(nod, [x0, y0, x1 + 1, y1 + 1], -1.0)
            tifffile.imwrite(seg / f'{ax}.tif', a)                          # uncompressed: memory-mapped
        nm = np.zeros((h + 1, off + w + 1), np.uint8)
        nm[:, off:] = window_of(ok.astype(np.uint8) * 255, [x0, y0, x1 + 1, y1 + 1], 0)
        tifffile.imwrite(seg / 'mask.tif', nm)
        write_json(seg / 'meta.json', dict(type='seg', uuid=f'{cid}_tifxyz', format='tifxyz', scale=[1.0, 1.0],
                                           source='closeup_splice.py (a window of the close-up tifxyz)'))
        led = ob / f'{cid}_{P}_tifxyz_ledger.json'
        write_json(led, dict(
            schema='sheet-tifxyz-ledger-v1', segment=str(seg), uuid=f'{cid}_tifxyz', closeup=cid,
            window=dict(col0=A0, col1=P + w, full_sheet_shape_hw=[int(za['shape'][1]), P + w],
                        rule='sheet column c of this export = column col0 + c of the full sheet grid'),
            node_grid=dict(origin_uv=[A0, 0], shape_hw=[h + 1, off + w + 1],
                           node_rule=f'node (r, c) = close-up node ({y0} + r, {x0} + c - {off})'),
            piece_fields=['col0', 'col1', 'row0', 'row1', 'px_team', 'px_mirror', 'reflected'],
            pieces=[[off + 1, off + w, 1, h, int((mask > 0).sum()), 0, 0]], window_canvas=win,
            # layers_reversed here is against THIS tifxyz's normal (the depth-index rule, annotation_surfaces): a flip
            # reverses the grid's normal but not the render, so a flipped window's stack runs against its grid
            render=rel(sub / 'render'), layers_reversed=bool(reverse) != (as_turn(rot) in ('flip_lr', 'flip_ud')),
            rot180=as_turn(rot) == 'rot180', flip=as_turn(rot) if as_turn(rot) in ('flip_lr', 'flip_ud') else None,
            render_layers_reversed=bool(reverse), ct_window=ct_window))
        rep['blocks'].append(dict(k=f'cu:{cid}', col0=A0, col1=P + w, ledger=str(led), closeup=cid, window_canvas=list(win),
                                  area=area))
        if isinstance(rep.get('grid'), dict):
            rep['grid']['shape_hw'] = [int(za['shape'][1]), P + w]
        za['shape'][2] = P + w
        write_json(zdir / '.zarray', za)
        write_json(rep_p, rep)
    log(f'{cid}: window {win} appended to {box} at columns [{P}, {P + w}) ({nch} chunk files; block [{A0}, {P + w}))')
    return A0, P


def preview_spec(cid, req, se, patch, frs):
    """The preview region: the strip from PREVIEW_MARGIN px before the box (or a dropped piece) to as far after,
    with every accepted patch of the sheet and this one."""
    lp = req['page_box']
    xs = [patch['page_rect'][0], patch['page_rect'][2]]
    for f in frs:
        if not f.get('closeup') and int(f['piece']) in set(req['drop_pieces']):
            xs += [lp[0] + f['crop'][0], lp[0] + f['crop'][2]]
    a = max(lp[0], min(xs) - PREVIEW_MARGIN)
    b = max(patch['page_rect'][2], min(lp[0] + lp[2], max(xs) + PREVIEW_MARGIN))
    if patch.get('whole_region'):
        a,b=lp[0],max(lp[0]+lp[2],patch['page_rect'][2])
    return dict(name=f"{req['line']}_{cid}", box=req['box'], scroll=req['scroll'], sheet=req['sheet'],
                page_box=[a, lp[1], b - a, max(lp[3], patch['page_rect'][3] - lp[1])], line=req['line_index'],
                patches=[p for p in se.get('patches', [])
                         if p['id'] not in {cid, *patch.get('replaces_closeups', [])}] + [patch],
                preview=dict(id=cid, line=req['line'], rect=req['rect'], page_origin=[a, lp[1]]),
                note=(f"PREVIEW of close-up {cid}: {req['line']} with the box {req['rect']} replaced by the close-up "
                      f"and pieces {req['drop_pieces']} gone; accept or discard it in the annotator" + alignment_note(cid)),
                z_top_to_bottom=se.get('z_top_to_bottom'), **{k: se[k] for k in A.SHEET_KEYS if se.get(k)})


def build_checked_preview(cid, req, patch, spec):
    """A new preview has its own files; publishing it must not wait behind full-line rewrites.

    Existing preview packs take their own region writer lock before replacement. The
    catalogue transaction merges one complete pack and preserves concurrent entries.
    """
    W = ws()
    previous = W / 'regions' / spec['name'] / 'region.json'

    def put(cfg):
        cfg['closeup_previews'] = [p for p in cfg.get('closeup_previews', []) if p['name'] != spec['name']] + [spec]

    def build_and_publish():
        check_expanded_destination(W, req, patch)
        report(text='Packing checked preview independently of full-line updates')
        cfg = A.config()
        info, _, _ = A.build_region(spec, cfg, W)
        info['pipeline_preview'] = dict(kind='checked', source=req['line'], readonly=False)
        view = A.region_view(spec, info, cfg)
        if view:
            info['view'] = view
        write_json(previous, info)
        region = dict(A.workspace_regions([spec], [info])[0], **({'view': view} if view else {}))
        with locked(cdir(cid) / 'decision.lock'):
            if discarded(cid) or (cdir(cid) / 'accept.json').exists():
                return False
            edit_config(cid, put)
            artifacts.publish_region(W, region)
        return True

    with Lock(cdir(cid) / 'preview-build.lock', wait_s=7200):
        if discarded(cid) or (cdir(cid) / 'accept.json').exists():
            return False
        if previous.exists():
            with writers.scope(sys.modules[__name__], [spec['name']], [cid]):
                if discarded(cid) or (cdir(cid) / 'accept.json').exists():
                    return False
                check_expanded_destination(W, req, patch)
                old = H.read(previous)
                receipt = artifacts.snapshot_region(W, dict(old, dir=str(previous.parent)), f'before restaging {cid}')
                history = dict(state(cid).get('previous_regions') or {})
                history[receipt['identity']] = receipt['region']['name']
                set_state(cid, previous_regions=history)
                return build_and_publish()
        return build_and_publish()


def place_python(cid, req, reg):
    """The stage's placement in Python: (X, ok, rot, window, fit, page). The record until the native closeup_place
    engine is promoted; assembly imports and replacements and depth restoration keep it (native_placement)."""
    X, ok = closeup_grid(cid)
    support = []
    win, fit = place_request(cid, req, reg, X, ok, support=support)
    o = fit.get('orient')
    rot, why = canvas_turn(o, fit.get('relation'))
    if why:
        raise SystemExit(why)
    if rot != 'rot180' and rot is not None and req.get('assembly_replacement_sources') is not None:
        raise SystemExit(against_strip(o, fit.get('relation')) + ' (assembly replacement sources take no mirror)')
    if rot is not None:                                  # turned 180 degrees, or mirrored on one axis
        X, ok = closeup_grid(cid, rot=rot)
        support.clear()
        win, fit = place_request(cid, req, reg, X, ok, support=support,rotated=True)
        o2 = fit.get('orient')
        if rot != 'rot180':
            if not (o2 and o2[0] > 0.5 and o2[1] > 0.5):
                raise SystemExit(f"the close-up is mirrored against the strip (orientation {o}) and reflecting it "
                                 f"({rot}) does not line it up with the strip (orientation {o2}) -- nothing staged")
            # A flip reverses the grid's normal, not the render: the stack keeps the way the unflipped grid measured.
            fit['side'] = -fit['side']
        log(f"{cid}: the close-up's grid runs against the strip's (orientation {o}): "
            f"{'turned 180 degrees' if rot == 'rot180' else 'reflected (' + rot + ')'} -> {o2}")
    fit['rot180'] = rot == 'rot180'
    fit['flip'] = rot if rot in ('flip_lr', 'flip_ud') else None
    lost, hidden = uncarried(fit, set(req['drop_pieces']))
    if lost:                                             # the accept would take papyrus off the strip with nothing for it
        write_json(OUT / cid / 'coverage_failure.json', dict(
            kind='missing_source_material', minimum_retained=CARRY_MIN, pieces=lost,
            rect=req['rect'], seed_box=req['seed_box'], fit=fit,
            seed_receipt=rel(OUT/cid/'seed_layout/seed.json')
            if (OUT/cid/'seed_layout/seed.json').exists() else None))
        raise SystemExit(
            f"the close-up does not carry piece(s) {sorted(lost)} that the box takes off the strip (share of their box "
            f"papyrus physically retained by the close-up: {lost}; at least {CARRY_MIN} needed) -- nothing staged. "
            "The preview shows the surviving surface; replacing the box would lose the missing material. "
            "Regenerate to use the current surface input; the original remains available.")
    if hidden:
        log(f"{cid}: the patch covers box papyrus of staying pieces that the close-up does not hold (samples of "
            f"{SAMPLE_PX} px): {hidden}")
    win, fit, page = finish_window(cid,req,reg,win,fit,ok,support)
    return X, ok, rot, win, fit, page


def native_placement(req):
    """The closeup_place engine of record for this request, or None: before that role is promoted (no record), and
    for the requests whose placement stays in Python (assembly imports and replacements, depth restoration). A
    damaged or missing record still fails loudly (engine_audit.resolve)."""
    if req.get('assembly_replacement_sources') is not None or req.get('operation') in ('assembly', 'depth-restore'):
        return None
    pinned = request_engine(req, 'closeup_place')
    if pinned is not None:
        return pinned
    import engine_audit
    try:
        return engine_audit.resolve('closeup_place')
    except (KeyError, TypeError):
        return None


def placement_job(cid, req, reg, engine):
    """The closeup_place job (closeup_place.h): where the stage's inputs are and what the request asks."""
    sc, sub, name, _ = closeup_outputs(cid)
    W = ws()
    folder = OUT / cid / 'window_plans'
    folder.mkdir(parents=True, exist_ok=True)
    stem = uuid.uuid4().hex[:12]
    source = folder / (stem + '.json')
    seed = OUT / cid / 'seed_layout/seed.json'
    region = {k: reg[k] for k in ('name', 'width', 'height', 'fragments', 'exploration', 'pipeline_preview')
              if reg.get(k) is not None}
    job = dict(schema='closeup-place-job-v1', cid=cid, grid=str(sub / 'mesh' / f'{name}_p000'), rect=req['rect'],
               page_box=req['page_box'], drop_pieces=req['drop_pieces'], whole_region=whole_region_request(req),
               operation=req.get('operation'), region=region, region_valid=str(W / 'regions' / reg['name'] / 'valid.png'),
               layers_report=str(TE.local_path(reg['layers_report'])),
               live_region=str(W / 'regions' / req['line'] / 'region.json'), replaced=replacement_closeups(req),
               seed_box=req['seed_box'], seed_receipt=rel(seed) if seed.exists() else None,
               coverage_failure=str(OUT / cid / 'coverage_failure.json'),
               window_plan=str(source), window_plan_rel=rel(source), tool=str(engine['path']))
    if job['whole_region']:
        frozen, legacy = cdir(cid) / 'source_valid.tif', cdir(cid) / 'source_valid.png'
        if frozen.exists():
            job['source_valid_tif'] = str(frozen)
        elif legacy.exists():
            job['source_valid_png'] = str(legacy)
    path = folder / (stem + '.place.json')
    write_json(path, job)
    return path


def place_native(cid, req, reg, engine):
    """The stage's placement in C (sheet_strip --closeup-place, 2026-10-28): (X, ok, rot, window, fit, page), the
    Python placement's records value for value (closeup_place_ab.py). A refusal stops the stage as before."""
    job = placement_job(cid, req, reg, engine)
    proc = subprocess.run([str(engine['path']), '--closeup-place', str(job)], cwd=str(ROOT), capture_output=True, text=True)
    job.with_name(job.name.replace('.place.json', '.place.log')).write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native close-up placement failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {job})') from None
    write_json(job.with_name(job.name.replace('.place.json', '.result.json')), res)
    for line in res.get('log', []):
        log(line)
    if res.get('status') == 'refused':
        raise SystemExit(res['refusal'])
    if res.get('status') != 'placed' or proc.returncode:
        raise ValueError(f"Native close-up placement failed: {res.get('error') or proc.stderr.strip()} (job {job})")
    rot = res['rot']
    X, ok = closeup_grid(cid, rot=rot)
    if list(X.shape[:2]) != res['canvas_hw']:
        raise ValueError(f"Native close-up placement read a {res['canvas_hw']} canvas, the stage {list(X.shape[:2])}")
    return X, ok, rot, res['window'], res['fit'], res['page']


def duplication_python(cid, req, reg, X, ok, win):
    """The stage's duplication check in Python: (record, trim rows, trim cols); refuses above DUP_MAX. The record
    until the native closeup_place engine is promoted (native_placement)."""
    dup = duplication_check(cid, ws(), reg, req, X, ok, win)
    trim_rows, trim_cols = dup.pop('_trim', (np.zeros(0, np.int64), np.zeros(0, np.int64)))
    write_json(OUT / cid / 'duplication.json', dup)
    shown = sorted(R for R, v in dup['adopted_regions'].items() if v['displayed'])
    log(f"{cid}: the window's {dup['window_cells']:,} cells: {dup['kinds']} (new material {dup['new_share']:.1%}); "
        f"adopted regions {sorted(dup['adopted_regions'])}, of them displayed in a line {shown} = "
        f"{dup['displayed_share']:.1%} of the window (trimmed; refused above {DUP_MAX:.0%}); grown {dup['grown_share']:.1%}")
    if dup['displayed_share'] > DUP_MAX and not state(cid).get('audit_override'):
        where = {R: dup['adopted_regions'][R]['displayed'][:3] for R in shown}
        raise SystemExit(f"duplication: {dup['displayed_share']:.1%} of the window is papyrus the annotator already "
                         f"shows in another line (regions {where}; limit {DUP_MAX:.0%}): the close-up sits on "
                         f"another line's papyrus; nothing staged (to stage it anyway: closeup_splice.py override_audit {cid})")
    return dup, trim_rows, trim_cols


APPEND_MIN_FREE_GB = 20


def wait_for_disk(path, min_free_gb=None, poll_s=60.0, note_s=300.0, usage=None):
    """Before an append to the sheet volume: wait while the volume's drive has less than APPEND_MIN_FREE_GB free.
    2026-11-20 (vesuvius-c-fd): PHerc0358 slab a's appends add ~1.6 GB each to D: (~25 GB/h overnight) with ~340 still to
    come and 381 GB free; a full D: would fail every writer on it, the sheet volume's included. The append waits for
    space instead (the user: "make sure everything runs and gets through"; nothing is deleted or moved here)."""
    need = APPEND_MIN_FREE_GB if min_free_gb is None else min_free_gb
    usage = usage or shutil.disk_usage
    t0 = time.time()
    next_note = t0
    while True:
        free = usage(str(path)).free / 1e9
        if free >= need:
            return free
        if time.time() >= next_note:
            report(text=f'Waiting for disk space before writing into the sheet volume: {free:.0f} GB free, '
                        f'needs {need:.0f} GB ({int(time.time() - t0)} s)')
            next_note = time.time() + note_s
        time.sleep(poll_s)


REPORT_READ_TRIES = 6


def run_reading_report(run, tries=REPORT_READ_TRIES, pause_s=5.0, note=None):
    """run() -> the CompletedProcess of a native check that reads the sheet's layers report outside closeups.lock.
    2026-11-20 (vesuvius-c-fd): another close-up's append may be replacing the report at that moment (its durable write
    keeps a .prev), and one PHerc0358 stage failed so ("cannot read the layers report ... cannot open file"; the user:
    "make sure everything runs and gets through"). The check only reads, so a run that could not read the report is run
    again, up to `tries` runs, pausing pause_s * k after the k-th; a report that stays unreadable still fails."""
    for k in range(1, tries + 1):
        proc = run()
        if k == tries or 'cannot read the layers report' not in (proc.stdout or '') + (proc.stderr or ''):
            return proc
        if note:
            note(k)
        time.sleep(pause_s * k)


def duplication_native(cid, req, reg, rot, win, engine):
    """The stage's duplication check in C (sheet_strip --closeup-duplication, 2026-10-28): the Python record, log line
    and gate value for value (closeup_place_ab.py). The record comes back as the Python one holds it in memory."""
    W = ws()
    sc, sub, name, _ = closeup_outputs(cid)
    summ = H.read(OUT / cid / f'{cid}_closeup_summary.json')
    stem = Path(summ['final_dir']) / summ['final_stem']
    layout = sheet_layout_dir(req)
    folder = OUT / cid / 'stage_native'
    folder.mkdir(parents=True, exist_ok=True)
    region = {k: reg[k] for k in ('name', 'width', 'height', 'fragments', 'exploration', 'pipeline_preview')
              if reg.get(k) is not None}
    # closeup_cell_sources' index: the close-up's own seed layout, else its sheet entry's close-up layout (a portable
    # hand-off's relocated one too; 2026-11-03) -- looked up only when the first is missing, as there
    seed_index = OUT / cid / 'seed_layout' / 'sheet_index.json'
    sheet_index = [str(seed_index)] + ([] if seed_index.exists() else
                                       [str(Path(sheet_entry(A.config(), req['sheet'])['closeup']['layout']) / 'sheet_index.json')])
    job = dict(schema='closeup-duplication-job-v1', cid=cid, grid=str(sub / 'mesh' / f'{name}_p000'), rot=rot,
               window=[int(v) for v in win], rect=req['rect'], drop_pieces=req['drop_pieces'], region=region,
               region_valid=str(W / 'regions' / reg['name'] / 'valid.png'),
               layers_report=str(TE.local_path(reg['layers_report'])),
               surface=str(Path(f'{stem}_surface.vmesh').resolve()), surface_chart=str(Path(f'{stem}_surface_chart.i32').resolve()),
               sheet_index=sheet_index,
               layout=str(layout), sheet=req['sheet'],
               region_files=[str(p) for p in sorted((W / 'regions').glob('*/region.json'))],
               override=bool(state(cid).get('audit_override')), duplication=str(OUT / cid / 'duplication.json'))
    path = folder / (uuid.uuid4().hex[:12] + '.dup.json')
    write_json(path, job)
    proc = run_reading_report(
        lambda: subprocess.run([str(engine['path']), '--closeup-duplication', str(path)], cwd=str(ROOT),
                               capture_output=True, text=True),
        note=lambda k: (log(f'{cid}: the layers report could not be read (another close-up\'s append replacing it?); '
                            f'reading it again ({k})'),
                        report(text=f'Reading the sheet\'s layers report again (it was being replaced; try {k + 1})')))
    path.with_name(path.name.replace('.dup.json', '.dup.log')).write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native duplication check failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {path})') from None
    write_json(path.with_name(path.name.replace('.dup.json', '.dup_result.json')), res)
    for line in res.get('log', []):
        log(line)
    if res.get('status') == 'refused':
        raise SystemExit(res['refusal'])
    if res.get('status') != 'checked' or proc.returncode:
        raise ValueError(f"Native duplication check failed: {res.get('error') or proc.stderr.strip()} (job {path})")
    dup = res['duplication']
    dup['adopted_regions'] = {int(R): dict(v, displayed=[tuple(x) for x in v['displayed']])
                              for R, v in dup['adopted_regions'].items()}
    trim = np.asarray(res['trim'], np.int64).reshape(-1, 2)
    return dup, trim[:, 0], trim[:, 1]


# ---- ownership among a sheet's close-ups (2026-11-09, output/closeup_dedup_20261109/REPORT.html) ---------------------
# The duplication check above asks whether the window shows papyrus a LINE's piece shows.  It never looked at the other
# close-ups: on PHerc0211 the accepted close-ups showed 73% of their papyrus more than once, every one staged with a
# displayed share of 0 (the user: "the same text is being attached in multiple places ... make sure we use the
# material on the *right* close-up").  closeup_fibers.completion_ownership keeps a completion from adopting what
# another close-up holds; owners_native gives every cell two close-ups show to one of them.
OWN_LIVE = ('requested', 'closeup', 'render', 'ink', 'stage', 'staged', 'accepting', 'accepted')
OWN_SHOWN = ('staged', 'accepting', 'accepted')
HOLDINGS = 'holdings.json'                               # <close-up>/holdings.json (closeup-holdings-v1, the engine's)


def ownership_peers(cid, req):
    """The sheet's other live close-ups, for the ownership rules: every close-up of the request's sheet that is neither
    failed nor discarded -- an accepted one only while the sheet still shows it -- and is no version of this close-up
    itself (the close-ups it regenerates, its snapped twin, their descendants: one family).  Each: id, state, its staged
    or accepted patch, its holdings (a snapped twin's are its family's) and its seed's chart file, where they exist."""
    W = ws()
    requests, states = {}, {}
    for path in (W / 'closeups').glob('cu*/request.json'):
        try:
            r = H.read(path)
        except (OSError, ValueError):
            continue
        if r.get('sheet') != req['sheet']:
            continue
        requests[path.parent.name] = r
        try:
            states[path.parent.name] = H.read(path.parent / 'state.json')
        except (OSError, ValueError):
            pass
    requests[cid] = req

    def root(member):
        seen = set()
        while member not in seen:
            seen.add(member)
            parent = (states.get(member) or {}).get('snap_of') or (requests.get(member) or {}).get('regenerated_from')
            if not parent:
                break
            member = parent
        return member

    mine = root(cid)
    shown = {p['id'] for p in sheet_entry(A.config(), req['sheet']).get('patches', [])}
    peers = []
    for pid in sorted(requests):
        st = states.get(pid)
        if pid == cid or st is None or root(pid) == mine:
            continue
        if st.get('archived_utc'):
            continue        # taken out of the sheet by an archive (closeup_archive_sheet.py), whatever state it kept: a
            #                 staged record whose accept never finished stays 'staged' (2026-11-11: 9bccde took 11% of a re-run)
        if st.get('state') not in OWN_LIVE or (st.get('state') == 'accepted' and pid not in shown):
            continue
        hold = next((str(p) for p in (OUT / pid / HOLDINGS, OUT / root(pid) / HOLDINGS) if p.exists()), None)
        seed = sorted((OUT / pid / 'grow0').glob('*_grow0_surface_chart.i32'))
        peers.append(dict(id=pid, state=st['state'], patch=st.get('patch'), holdings=hold,
                          seed_chart=str(seed[0]) if seed else None))
    return peers


def native_owners_engine(req):
    """The closeup_place engine when it carries the stage's ownership check (capability 'closeup-owners') and this
    request's placement is the engine's (native_placement), else None."""
    return engine_capable('closeup_place', 'closeup-owners', req) if native_placement(req) is not None else None


def owners_native(cid, req, rot, win, page, engine):
    """The stage's ownership check in C (sheet_strip --closeup-owners, closeup_place_own.inc): the window's cells that
    the sheet's other staged or accepted close-ups show too, each given to one close-up -- the one whose seed it is,
    else the one whose completion reached it in the earlier pass, else the one whose request is nearer.  Returns the
    record and the lattice cells that are another close-up's (trimmed from the paste, as the duplication check's).
    Python hands over where things are: the request's rectangle on the canvas, every peer's block and its request's
    rectangle on that block; the engine measures."""
    summ = H.read(OUT / cid / f'{cid}_closeup_summary.json')
    stem = Path(summ['final_dir']) / summ['final_stem']
    sc, sub, name, _ = closeup_outputs(cid)
    folder = OUT / cid / 'stage_native'
    folder.mkdir(parents=True, exist_ok=True)
    px, py = req['page_box'][:2]
    x0, y0, x1, y1 = req['rect']
    ox, oy = win[0] - page[0], win[1] - page[1]          # the page's frame -> the canvas's
    peers = []
    for p in ownership_peers(cid, req):
        pp = p.get('patch')
        blocks = sorted((OUT / p['id'] / 'block').glob('*_tifxyz'))
        if p['state'] not in OWN_SHOWN or not pp or len(blocks) != 1:
            continue
        entry = dict(id=p['id'], state=p['state'], grid=str(blocks[0]), holdings=None, bbox=None, request=None)
        pr = pp['page_rect']
        rr = pp.get('replace_page_rect') or pr
        ledger = Path(str(blocks[0]) + '_ledger.json')   # the block starts `pad` columns before the pasted window
        if ledger.exists():                              # (block column c = close-up column c0 + c - pad)
            pad = int(pp['source'][0]) - int(H.read(ledger)['window']['col0'])
            entry['request'] = [int(rr[0] - pr[0] + pad), int(rr[1] - pr[1]), int(rr[2] - pr[0] + pad), int(rr[3] - pr[1])]
        psumm = OUT / p['id'] / f"{p['id']}_closeup_summary.json"
        if p['holdings'] and psumm.exists():
            ps = H.read(psumm)
            pstem = Path(ps['final_dir']) / ps['final_stem']
            files = {k: Path(f'{pstem}_{k}') for k in ('surface.vmesh', 'surface_chart.i32', 'surface_attr.u8')}
            if all(f.exists() for f in files.values()):
                entry.update(holdings=p['holdings'], surface=str(files['surface.vmesh']),
                             surface_chart=str(files['surface_chart.i32']), surface_attr=str(files['surface_attr.u8']))
        peers.append(entry)
    mine = OUT / cid / HOLDINGS
    job = dict(schema='closeup-owners-job-v1', cid=cid, grid=str(sub / 'mesh' / f'{name}_p000'), rot=rot,
               window=[int(v) for v in win], surface=str(Path(f'{stem}_surface.vmesh').resolve()),
               surface_chart=str(Path(f'{stem}_surface_chart.i32').resolve()),
               surface_attr=str(Path(f'{stem}_surface_attr.u8').resolve()),
               holdings=str(mine) if mine.exists() else None,
               request=[int(px + x0 + ox), int(py + y0 + oy), int(px + x1 + ox), int(py + y1 + oy)],
               owners=str(OUT / cid / 'ownership.json'), peers=peers)
    path = folder / (uuid.uuid4().hex[:12] + '.own.json')
    write_json(path, job)
    proc = subprocess.run([str(engine['path']), '--closeup-owners', str(path)], cwd=str(ROOT), capture_output=True, text=True)
    path.with_name(path.name.replace('.own.json', '.own.log')).write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native ownership check failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {path})') from None
    write_json(path.with_name(path.name.replace('.own.json', '.own_result.json')), res)
    for line in res.get('log', []):
        log(line)
    if res.get('status') == 'refused':
        raise SystemExit(res['refusal'])
    if res.get('status') != 'checked' or proc.returncode:
        raise ValueError(f"Native ownership check failed: {res.get('error') or proc.stderr.strip()} (job {path})")
    trim = np.asarray(res['trim'], np.int64).reshape(-1, 2)
    return res['owners'], trim[:, 0], trim[:, 1]


def audit_native(cid, req, reg, patch, rot, trim_rows, trim_cols, engine, folder=None, record=None):
    """The stage's signal audit in C (sheet_strip --closeup-audit, 2026-10-28): signal_audit's record, problems and log
    line value for value (closeup_place_ab.py audit), on the close-up's grid under the stage's turn and duplication trim.
    The record lands in <out>/<id>/signal_audit.json (record: elsewhere, for the A/B) and comes back as Python holds it."""
    cfg = A.config()
    se = sheet_entry(cfg, req['sheet'])
    cs = A.sheet_cfg(cfg, se)
    outs = ROOT / cs['ink_outs']
    sc, sub, name, tag = closeup_outputs(cid)
    frs = (req.get('source_region') or {}).get('fragments') or A.line_fragments(A.sheet_input(cs, req, 'strip_ledger'),
                                                                              req['page_box'], req['line_index'])
    fit = patch.get('fit') or {}
    job = dict(schema='closeup-audit-job-v1', cid=cid, grid=str(sub / 'mesh' / f'{name}_p000'), rot=as_turn(rot),
               rect=req['rect'], drop_pieces=req['drop_pieces'],
               region=dict(name=reg['name'], width=reg['width'], height=reg['height'], fragments=frs),
               layers_report=str(TE.local_path(reg['layers_report'])), report=str(A.sheet_input(cfg, req, 'report')),
               volume=str(A.sheet_input(cfg, req, 'volume')), closeup_zarr=str(sub / 'render' / f'{name}_layers.zarr' / '0'),
               render_json=str(sub / 'render' / 'render.json'), ct_page=str(outs / 'ct' / f"{req['sheet']}_ct.tif"),
               base_map=str(outs / f"{req['sheet']}_{A.pub_label(cs)}_bestquality_ink.tif"), root=str(ROOT),
               patch=dict(window_canvas=patch['window_canvas'], page_rect=patch['page_rect'], source=patch['source'],
                          whole_region=bool(patch.get('whole_region')),
                          fit={k: fit[k] for k in ('dx', 'coverage') if k in fit}),
               trim=[[int(r), int(c)] for r, c in zip(trim_rows, trim_cols)], created_utc=H.now(), line=req['line'],
               signal_audit=str(record or OUT / cid / 'signal_audit.json'))
    folder = Path(folder or OUT / cid / 'stage_native')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid.uuid4().hex[:12] + '.audit.json')
    write_json(path, job)
    proc = subprocess.run([str(engine['path']), '--closeup-audit', str(path)], cwd=str(ROOT), capture_output=True, text=True)
    path.with_name(path.name.replace('.audit.json', '.audit.log')).write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native signal audit failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {path})') from None
    write_json(path.with_name(path.name.replace('.audit.json', '.audit_result.json')), res)
    for line in res.get('log', []):
        log(line)
    if res.get('status') != 'audited' or proc.returncode:
        raise ValueError(f"Native signal audit failed: {res.get('error') or proc.stderr.strip()} (job {path})")
    au = res['audit']
    au['layers']['corr_by_lag'] = {int(k): v for k, v in au['layers']['corr_by_lag'].items()}
    au['uncarried_staying_samples'] = {int(k): v for k, v in au['uncarried_staying_samples'].items()}
    return au


def append_native(cid, reg, se, win, sub, name, tag, reverse, rot, trim_rows, trim_cols, engine):
    """The stage's append in C (sheet_strip --closeup-append, 2026-10-28): append_block's chunk files, blocks, sidecars,
    tifxyz block and report -- chunk files and JSON byte for byte, TIFFs pixel for pixel (closeup_place_ab.py append) --
    under the sheet's closeups.lock, as append_block holds it. (A0, P)."""
    cfg = A.config()
    cs = A.sheet_cfg(cfg, se)
    outs = ROOT / cs['ink_outs']
    zdir, rep_p = A.sheet_input(cfg, se, 'volume'), A.sheet_input(cfg, se, 'report')
    ob = OUT / cid / 'block'
    ob.mkdir(parents=True, exist_ok=True)
    cw = sheet_ct_window(H.read(rep_p))                  # its blocks_from: an append never changes it
    job = dict(schema='closeup-append-job-v1', cid=cid, box=reg['box'], sheet=reg['sheet'],
               grid=str(sub / 'mesh' / f'{name}_p000'), rot=as_turn(rot), reverse=bool(reverse),
               trim=[[int(r), int(c)] for r, c in zip(trim_rows, trim_cols)], window=[int(v) for v in win],
               render_zarr=str(sub / 'render' / f'{name}_layers.zarr' / '0'),
               ct_composite=str(sub / 'render' / f'{name}_ct_composite.tif'), ink_map=str(sub / 'ink' / f'{name}_{tag}.tif'),
               tag=tag, volume=str(zdir), report=str(rep_p), mask_raster=str(A.sheet_input(cfg, se, 'mask')),
               ct_page=str(outs / 'ct' / f"{reg['sheet']}_ct.tif"),
               base_map=str(outs / f"{reg['sheet']}_{A.pub_label(cs)}_bestquality_ink.tif"),
               block_dir=str(ob), block_rel=rel(ob), render_rel=rel(sub / 'render'), area=best_area(cid),
               ct_window=None if cw is None else dict(lo=int(cw[0]), hi=int(cw[1]), exe=str(cw[2])), created_utc=H.now())
    folder = OUT / cid / 'stage_native'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid.uuid4().hex[:12] + '.append.json')
    write_json(path, job)
    # 2026-11-20: no time limit (see append_block; the user: "close-ups should not fail waiting on the lock")
    with Lock(rep_p.parent / 'closeups.lock', wait_s=None):
        wait_for_disk(rep_p.parent)                                              # 2026-11-20: never fill the drive
        report(text='Writing into the sheet volume (one close-up at a time)')     # the annotator's stage phase
        proc = subprocess.run([str(engine['path']), '--closeup-append', str(path)], cwd=str(ROOT), capture_output=True, text=True)
    path.with_name(path.name.replace('.append.json', '.append.log')).write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native append failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} (job {path})') from None
    write_json(path.with_name(path.name.replace('.append.json', '.append_result.json')), res)
    for line in res.get('log', []):
        log(line)
    if res.get('status') == 'refused':
        raise SystemExit(res['refusal'])
    if res.get('status') not in ('appended', 'reused') or proc.returncode:
        raise ValueError(f"Native append failed: {res.get('error') or proc.stderr.strip()} (job {path})")
    return int(res['a0']), int(res['p'])


def cmd_stage(cid):
    if (cdir(cid) / 'accept.json').exists():
        return 0                                      # a decided preview is immutable, including while queued
    if discarded(cid):
        return 0
    req = H.read(cdir(cid) / 'request.json')
    if req.get('assembly_import'):
        import assembly_components
        assembly_components.require_single_component(req['assembly_import']['sources'], ROOT)
    set_state(cid, state='stage', step_started_utc=H.now(), error=None, failed_step=None)
    repair_scope=None
    if req.get('operation')=='repair':
        import closeup_repair
        repair_scope=closeup_repair.audit(sys.modules[__name__],cid)
    W = ws()
    se = sheet_entry(A.config(), req['sheet'])
    reg = req.get('source_region') or H.read(W / 'regions' / req['line'] / 'region.json')
    sc, sub, name, tag = closeup_outputs(cid)
    if H.read(sub / 'render' / 'orient.json').get('inward_is_reversed'):
        raise SystemExit('the model read this render with its layers reversed; a strip stack is served as rendered')
    whole=whole_region_request(req)
    engine = native_placement(req)
    X, ok, rot, win, fit, page = (place_native(cid, req, reg, engine) if engine is not None
                                  else place_python(cid, req, reg))
    reverse = fit['side'] < 0
    log(f"{cid}: window {win} on the close-up canvas {X.shape[:2]}: {fit}" + (' -- layers reversed' if reverse else ''))
    dup, trim_rows, trim_cols = None, (), ()
    if not whole_region_request(req) and req.get('assembly_replacement_sources') is None:
        report(text="Placement: the window's new material against the neighbouring pieces")
        dup, trim_rows, trim_cols = (duplication_native(cid, req, reg, rot, win, engine) if engine is not None
                                     else duplication_python(cid, req, reg, X, ok, win))
        if len(trim_rows):
            ok = apply_trim(ok, trim_rows, trim_cols)
            report(text=f"Placement: {len(trim_rows):,} lattice cells of regions shown elsewhere trimmed from the paste")
    # The signal audit sees the duplication trim only: papyrus the ownership check gives to another staged or accepted
    # close-up is still carried by the sheet, in that close-up (the user, 2026-11-11, on two PHerc0358 lines whose
    # close-ups reach the same papyrus: "Nearer request" -- keep 2e's rule, and teach the audit to count papyrus
    # another staged close-up shows as carried). The paste takes both trims.
    audit_rows, audit_cols, audit_ok = trim_rows, trim_cols, ok
    own, owners_engine = None, native_owners_engine(req)
    if owners_engine is not None and engine is not None and dup is not None:
        report(text="Placement: the window's papyrus against the sheet's other close-ups")
        own, own_rows, own_cols = owners_native(cid, req, rot, win, page, owners_engine)
        if len(own_rows):
            ok = apply_trim(ok, own_rows, own_cols)
            cells = np.unique(np.concatenate([np.stack([np.asarray(trim_rows, np.int64), np.asarray(trim_cols, np.int64)], 1),
                                              np.stack([own_rows, own_cols], 1)]), axis=0)
            trim_rows, trim_cols = cells[:, 0], cells[:, 1]
            report(text=f"Placement: {len(own_rows):,} lattice cells that are another close-up's trimmed from the paste")
    components = None
    if req.get('assembly_import'):
        import assembly_components
        components = assembly_components.for_patch(sys.modules[__name__], req, cid,
            dict(window_canvas=win, rot180=fit['rot180'], flip=fit['flip']), ok)
    A0, P = (append_native(cid, reg, se, win, sub, name, tag, reverse, rot, trim_rows, trim_cols, engine) if engine is not None
             else append_block(cid, reg, se, req['rect'], win, sub, name, tag, X, ok, reverse, rot))
    w,h = win[2]-win[0],win[3]-win[1]
    patch = dict(id=cid, line=req['line'], line_index=req['line_index'],
                 page_rect=page, source=[P, 0, P + w, h],
                 whole_region=whole,
                 drop_pieces=req['drop_pieces'], window_canvas=win, fit=fit, layers_reversed=bool(reverse),
                 rot180=fit['rot180'], flip=fit['flip'], closeup=rel(OUT / cid), model=tag, created_utc=H.now())
    if components is not None:
        patch['display_components'] = components
    replaced = replacement_closeups(req)
    if replaced:
        patch['replaces_closeups'] = replaced
    if fit.get('window_plan',{}).get('expanded'):
        px,py = req['page_box'][:2]
        x0,y0,x1,y1 = req['rect']
        patch['replace_page_rect'] = [px+x0,py+y0,px+x1,py+y1]
    # The audit runs on EVERY sheet (2026-10-24: the user rejected cu20261024T203929Z_2b6327, a pasted window that
    # duplicated its neighbour's margin and had been staged with the audit skipped). Until then an annotator-first
    # sheet (ct_view 'stack', no sheet CT page or published map; 2026-10-16) was staged unaudited "for the eye test":
    # but the audit's scale, layer and carry gates read the box's layers zarr and the close-up's render, which every
    # sheet has, and only its CT-page and map comparisons need the rasters, which pasted() reports as unmeasured
    # (n=0). A user override (state audit_override: `closeup_splice.py override_audit <cid>`) stages despite problems.
    override = bool(state(cid).get('audit_override'))
    try:                                                 # user 2026-10-09: "make sure it doesn't *compress* signal"
        au = (audit_native(cid, req, reg, patch, rot, audit_rows, audit_cols, engine)   # a repair's scope stays Python
              if engine is not None and repair_scope is None else signal_audit(cid, patch, X, audit_ok))
    except SystemExit:
        raise
    except Exception as e:
        if not override:
            raise RuntimeError(f'Signal audit could not finish; the original region is unchanged: {e}') from e
        au = dict(problems=[f'the audit could not finish: {e}'])
    if review_warnings(au, req):
        write_json(OUT / cid / 'signal_audit.json', au)
        log(f"{cid}: signal audit warnings for the review (not refusals): {'; '.join(au['warnings'])}")
    if au['problems'] and not override:
        raise SystemExit("signal audit: the close-up would not carry the strip's signal unchanged -- "
                         + '; '.join(au['problems']) + f" (to stage it anyway: closeup_splice.py override_audit {cid})")
    if au['problems']:
        au['overridden_by_user'] = state(cid).get('audit_override_utc') or True
        write_json(OUT / cid / 'signal_audit.json', au)
        log(f"{cid}: signal audit problems OVERRIDDEN by the user: {'; '.join(au['problems'])}")
    patch['signal_audit'] = rel(OUT / cid / 'signal_audit.json')
    if dup is not None:
        patch['duplication'] = dup
    if own is not None:
        patch['ownership'] = own
    if repair_scope:
        patch['geometry_review']=repair_scope
    spec = preview_spec(cid, req, se, patch, reg['fragments'])

    if not build_checked_preview(cid, req, patch, spec):
        return 0
    preview_ft_map(cid, spec, req['line'], patch)
    set_state(cid, state='staged', patch=patch, preview=spec['name'], window=win, fit=fit,
              lines=affected_lines(W, req), staged_utc=H.now())
    log(f"{cid}: STAGED -- preview region {spec['name']} (the annotator lists it); accept or discard")
    try:
        import closeup_comparison
        jid = closeup_comparison.submit(sys.modules[__name__], cid)
        log(f'{cid}: optional comparison queued as job {jid}; checked preview is ready')
    except Exception as exc:
        report(text=f'Checked preview is available; comparison unavailable: {exc}')
    try:
        import closeup_preview_maps
        jid = closeup_preview_maps.submit(sys.modules[__name__], cid)
        log(f'{cid}: preview base maps queued as job {jid}; checked preview is ready')
    except Exception as e:                               # the checked draft remains available if submission fails
        log(f'{cid}: preview base maps could not be queued ({e!r})')
    try:
        # 2026-11-04 (the user: "let the user preview it with ink both before and after snap, and then make the
        # decision", "Every new close-up"): a snapped sibling draft, while closeup_place declares closeup-snap
        import closeup_snap
        child = closeup_snap.submit(sys.modules[__name__], cid)
        if child:
            log(f'{cid}: snapped draft {child} requested; Review shows both previews')
    except Exception as e:                               # the checked draft remains available if the request fails
        log(f'{cid}: the snapped draft could not be requested ({e!r})')
    return 0


def native_pvft_engine():
    """The closeup_place engine when it writes the checked preview's fine-tune map (capability 'closeup-pvft'), else
    None (its own capability: an engine with 'closeup-ftfit' alone does not take this operation)."""
    return engine_capable('closeup_place', 'closeup-pvft')


def preview_ft_map(cid, spec, line, patch, native=None):
    """The preview's map of the newest fine-tune inked on the close-up (cmd_ink): the strip's own map of that run around
    the box (the preview is a piece of the strip) and the close-up's in it -- what "@ft: newest fine-tune" shows on the
    strip once accepted. Nothing without that run. native: None = in C when the closeup_place record carries
    'closeup-pvft' (sheet_strip --closeup-ftfit, op preview), False = here, or that engine (a dict)."""
    run = state(cid).get('ft_run')
    if not run:
        return None
    W = ws()
    pv = W / 'regions' / spec['name']
    info = H.read(pv / 'region.json')
    lreg = H.read(W / 'regions' / line / 'region.json')
    h, w = int(info['height']), int(info['width'])
    src = W / 'regions' / line / 'ft_maps' / f'{line}_k+00_ftall-{run}_{A.MAP_TAG}.tif'
    eng = native_pvft_engine() if native is None else (native or None)
    if eng is not None:
        pf = next((f for f in info['fragments'] if f.get('closeup') == cid), None)
        fs = ft_window_spec(cid, run, pf['source'], patch) if pf else None
        off = [info['page_box'][0] - lreg['page_box'][0], info['page_box'][1] - lreg['page_box'][1]] if src.exists() else None
        job = dict(schema='closeup-ftfit-job-v1', op='preview', pack=str(pv),
                   out=f"{spec['name']}_k+00_ftall-{run}_{A.MAP_TAG}.tif", line_map=str(src) if src.exists() else None,
                   offset=off, fill=dict(fs, crop=[int(v) for v in pf['crop']]) if fs else None)
        FTFIT_JOBS.mkdir(parents=True, exist_ok=True)
        path = FTFIT_JOBS / f"{spec['name']}_pv_{uuid.uuid4().hex[:12]}.json"
        write_json(path, job)
        proc = subprocess.run([str(eng['path']), '--closeup-ftfit', str(path)], cwd=str(ROOT), capture_output=True,
                              text=True)
        path.with_suffix('.log').write_text(proc.stderr, encoding='utf-8')
        out_lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
        try:
            res = json.loads(out_lines[-1])
        except (IndexError, ValueError):
            raise ValueError(f'Native preview map failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                             f'(job {path})') from None
        if res.get('status') == 'written' and not proc.returncode:
            log(f"{cid}: preview map of {run} written (the strip's around the box, the close-up's in it)")
            return run
        if res.get('status') != 'unsupported':
            err = res.get('error') or proc.stderr.strip()
            kind = IndexError if err.startswith('boolean index') else FileNotFoundError if err.startswith('[Errno 2]') \
                else ValueError
            raise kind(f"Native preview map failed: {err} (job {path})")
        log(f"{cid}: the native preview map does not take it ({res.get('why')}); written in Python")
    out = np.zeros((h, w), np.uint8)
    if src.exists():
        ox, oy = info['page_box'][0] - lreg['page_box'][0], info['page_box'][1] - lreg['page_box'][1]
        out = window_of(tifffile.imread(src), [ox, oy, ox + w, oy + h])
    pf = next((f for f in info['fragments'] if f.get('closeup') == cid), None)
    fw = ft_window(cid, run, pf['source'], patch) if pf else None
    if fw is not None:
        c0, r0, c1, r1 = pf['crop']
        out[r0:r1, c0:c1] = fw
    out[~(np.array(Image.open(pv / 'valid.png')) > 0)] = 0
    (pv / 'ft_maps').mkdir(exist_ok=True)
    write_tif(pv / 'ft_maps' / f"{spec['name']}_k+00_ftall-{run}_{A.MAP_TAG}.tif", out)
    log(f"{cid}: preview map of {run} written (the strip's around the box, the close-up's in it)")
    return run


# ------------------------------------------------------------------------------------------------- signal audit
AUDIT_PX = 8                # the box's papyrus sampled every AUDIT_PX px for the signal audit
AUDIT_GAP = 4               # samples this many steps apart (32 px) give the local close-up-px-per-strip-px scale
AUDIT_TILE = 2048           # the audit matches the window in column tiles this wide (bounded memory on a 20k px box)
AUDIT_VOX = 1.0             # pairs this close along the normal (and within 0.75 px across it) compare stacks and CT
SQUEEZE = 1.10              # a cell whose 1 px spans more than this many vox along some direction squeezes the papyrus
AUDIT_MIN_PAIRS = 500       # fewer pairs: insufficient signal evidence, never a clean audit
SCALE_TOL = 0.03            # gates (user 2026-10-09: "make sure it doesn't *compress* signal"): the median scales within
CONTRAST_TOL = 0.10         # 1 +- SCALE_TOL, the stack's and the CT page's spread ratios within 1 +- CONTRAST_TOL


def stretches(Ju, Jv):
    """Principal stretches s1 >= s2 (vox per px) of the Jacobians [Ju Jv] ((N, 3) each): s1 > 1 = one px spans more
    than a voxel of papyrus along some direction (the image squeezes the signal there), s2 < 1 = it magnifies."""
    a = np.einsum('ij,ij->i', Ju, Ju)
    b = np.einsum('ij,ij->i', Ju, Jv)
    c = np.einsum('ij,ij->i', Jv, Jv)
    t = 0.5 * (a + c)
    d = np.sqrt(np.maximum(0.25 * (a - c) ** 2 + b * b, 0.0))
    return np.sqrt(t + d), np.sqrt(np.maximum(t - d, 0.0))


def cell_frames(X, rr, cc):
    """Centres and mean edge vectors (Ju along columns, Jv along rows) of tifxyz cells (rr, cc)."""
    X00, X01 = X[rr, cc].astype(np.float64), X[rr, cc + 1].astype(np.float64)
    X10, X11 = X[rr + 1, cc].astype(np.float64), X[rr + 1, cc + 1].astype(np.float64)
    return 0.25 * (X00 + X01 + X10 + X11), 0.5 * ((X01 - X00) + (X11 - X10)), 0.5 * ((X10 - X00) + (X11 - X01))


def cell_stretches(X, rr, cc, batch=2_000_000):
    s1, s2 = np.empty(rr.size), np.empty(rr.size)
    for i in range(0, rr.size, batch):
        _, Ju, Jv = cell_frames(X, rr[i:i + batch], cc[i:i + batch])
        s1[i:i + batch], s2[i:i + batch] = stretches(Ju, Jv)
    return s1, s2


def sub_pixel(X, rr, cc, Q):
    """Where 3-D points Q, each nearest the tifxyz cell (rr, cc), sit on the canvas: (col, row) = the cell's pixel plus
    the tangent-plane step (least squares on its edge vectors), that step (du, dv) and the distance left along the
    normal."""
    C, Ju, Jv = cell_frames(X, rr, cc)
    a, b, c = (np.einsum('ij,ij->i', p, q) for p, q in ((Ju, Ju), (Ju, Jv), (Jv, Jv)))
    D = Q - C
    p, q = np.einsum('ij,ij->i', Ju, D), np.einsum('ij,ij->i', Jv, D)
    det = a * c - b * b
    det = np.where(np.abs(det) > 1e-9, det, np.nan)
    du, dv = (c * p - b * q) / det, (a * q - b * p) / det
    off = np.linalg.norm(D - du[:, None] * Ju - dv[:, None] * Jv, axis=1)
    return cc + du, rr + dv, du, dv, off


def chunk_points(z, rows, cols):
    """z[..., rows, cols] of a chunked (H, W) or (depth, H, W) array, read chunk by chunk (scattered points)."""
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    ch, cw = int(z.chunks[-2]), int(z.chunks[-1])
    out = np.zeros(tuple(z.shape[:-2]) + (rows.size,), z.dtype)
    key = (rows // ch) * (1 << 32) + cols // cw
    for k in np.unique(key):
        m = key == k
        r0, c0 = int(k >> 32) * ch, int(k & 0xFFFFFFFF) * cw
        blk = np.asarray(z[(slice(None),) * (z.ndim - 2) + (slice(r0, r0 + ch), slice(c0, c0 + cw))])
        out[..., m] = blk[..., rows[m] - r0, cols[m] - c0]
    return out


def tif_points(path, rows, cols):
    """A sheet-wide TIFF raster's values at scattered points: memory-mapped, or tile by tile."""
    with closeup_mask.raster(path) as source:
        return np.asarray(source[rows, cols])


def strip_depth_restored(report, v, u):
    """Which strip cells (sheet row v, column u) the take-in served DEPTH-REVERSED (2026-11-04, cu20261104T035116Z_9542be;
    the user: "Redo and debug."). The converter (sheet_layers --canvas-to-sheet-zarr; a block's "depth_normalization")
    reverses the layers of every supported cell outside its export's inward sheet mask -- a minority-handed normal,
    papyrus turned over past the radial direction -- so the strip serves that stack against its surface's own normal. A
    close-up renders every cell along its surface's normal, the order the strip's render had before the reversal (on that
    close-up 5,590 of 121,540 pairs matched only reversed: depth scale 0.96 as served, 0.99 in render order).
    int8 flags: 1 restored, 0 served as rendered, -1 unknown (the block's export mask is missing: compared as served).
    Appended close-up windows ('cu:' blocks) are rendered as they are. C: closeup_place_audit.inc cp_strip_restored."""
    v, u = np.asarray(v, np.int64), np.asarray(u, np.int64)
    flags = np.zeros(v.size, np.int8)
    if not v.size:
        return flags
    rep = H.read(report)
    if rep.get('ledger'):
        blocks = [dict(col0=0, col1=None, ledger=rep['ledger'], depth_normalization=rep.get('depth_normalization'))]
    else:
        blocks = sorted((b for b in rep.get('blocks') or [] if not str(b.get('k', '')).startswith('cu:')),
                        key=lambda b: int(b['col0']))
    if not blocks:
        return flags
    starts = np.array([int(b['col0']) for b in blocks], np.int64)
    bi = np.searchsorted(starts, u, side='right') - 1
    for k in np.unique(bi[bi >= 0]):
        b = blocks[int(k)]
        end = np.iinfo(np.int64).max if b.get('col1') is None else int(b['col1'])
        m = (bi == k) & (u < end)
        if not m.any() or not b.get('depth_normalization'):
            continue
        lp = TE.local_path(b['ledger'])
        led = H.read(lp) if Path(lp).exists() else {}
        mask = TE.local_path(led['sheet_mask']) if led.get('sheet_mask') else None
        if mask is None or not Path(mask).exists():
            flags[m] = -1
            continue
        h, w = (int(x) for x in led['sheet_grid']['shape_hw'])
        r, c = v[m], u[m] - int(b['col0'])
        inb = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        f = np.zeros(int(m.sum()), np.int8)
        if inb.any():
            f[inb] = (tif_points(mask, r[inb], c[inb]) == 0).astype(np.int8)
        flags[m] = f
    return flags


def pcts(x, q=(5, 50, 95, 99)):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return [round(float(v), 4) for v in np.percentile(x, q)] if x.size else None


def spread_match(a, b):
    """Values b (the close-up) against a (the strip) at the same papyrus: the spread ratio (std and IQR; 1 = the same
    contrast, < 1 = the close-up's compressed), the median offset and the correlation. Ratios, not a regression slope:
    the two renders' pixel noise is independent, so a slope of b on a would read below 1 with no compression at all."""
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.size < 2 or a.std() == 0:
        return dict(n=int(a.size))
    qa, qb = np.percentile(a, [25, 50, 75]), np.percentile(b, [25, 50, 75])
    return dict(n=int(a.size), contrast_std=round(float(b.std() / a.std()), 4),
                contrast_iqr=round(float((qb[2] - qb[0]) / max(qa[2] - qa[0], 1e-9)), 4),
                offset_median=round(float(qb[1] - qa[1]), 2), corr=round(float(np.corrcoef(a, b)[0, 1]), 4),
                strip_p5_50_95=pcts(a, (5, 50, 95)), closeup_p5_50_95=pcts(b, (5, 50, 95)))


def audit_ratio_outside(value, tolerance):
    """Inclusive published bounds; subtracting 1 misclassifies 0.97 at the 3% boundary."""
    return value < 1.0 - tolerance or value > 1.0 + tolerance


def depth_scale(ma, mb):
    """The close-up's mean layer profile mb against the strip's ma: mb(k) ~ a + g ma(c + (k - c) s + t) (c the centre
    layer); s = the close-up's layer spacing over the strip's (1 = no squeeze along the normal), t = the surfaces'
    offset in layers, (a, g) a least-squares intensity map per (s, t) so only the depth geometry is fitted (rms relative
    to mb's spread). Search s 0.70..1.40, t -3..3, then refine both together.
    A 0.1-layer offset grid can bias the fitted scale across the 3% audit bound;
    retain the same objective and bounds while resolving scale to 1e-6."""
    ma, mb = np.asarray(ma, np.float64), np.asarray(mb, np.float64)
    if ma.std() == 0 or mb.std() == 0:
        return dict(scale=None)
    k = np.arange(ma.size, dtype=np.float64)
    c = (ma.size - 1) / 2.0
    best = (np.inf, None, None, None)
    ss, ts = 0.01, 0.1
    sv, tv = np.arange(0.70, 1.4001, ss), np.arange(-3.0, 3.0001, ts)
    for level in range(5):
        if level:
            if best[1] is None:
                break
            ss, ts = ss * 0.1, ts * 0.1
            sv = np.arange(max(0.70, best[1] - 20 * ss), min(1.40, best[1] + 20 * ss) + ss * 0.25, ss)
            tv = np.arange(max(-3.0, best[2] - 20 * ts), min(3.0, best[2] + 20 * ts) + ts * 0.25, ts)
        for s in sv:
            for t in tv:
                x = c + (k - c) * s + t
                m = (x >= 0) & (x <= ma.size - 1)
                if m.sum() < (ma.size + 1) // 2:
                    continue
                f, y = np.interp(x[m], k, ma), mb[m]
                fd, yd = f - f.mean(), y - y.mean()
                vf = float(np.dot(fd, fd))
                g = float(np.dot(fd, yd)) / vf if vf > 0 else 0.0
                if g <= 0:
                    continue
                e = float(np.mean((yd - g * fd) ** 2))
                if e < best[0] - 1e-12:
                    best = (e, s, t, g)
    if best[1] is None:
        return dict(scale=None)
    return dict(scale=round(float(best[1]), 6), offset_layers=round(float(best[2]), 5), gain=round(best[3], 4),
                rms=round((best[0] / float(mb.var())) ** 0.5, 4),
                strip_profile=[round(float(x), 2) for x in ma], closeup_profile=[round(float(x), 2) for x in mb])


def signal_audit(cid, patch=None, X=None, ok=None, _source_request=None):
    """Does the close-up carry the strip's signal at the strip's scale (user 2026-10-09: "make sure it doesn't
    *compress* signal")? The paste is 1:1 by construction (window = source = page rect: checked), the layers as the
    strip's (count, spacing, dtype: checked); the rest is measured at the box's papyrus, each strip sample's sheet cell
    against the close-up at the same 3-D point (sub-pixel on its canvas):
      scale    close-up px per strip px between samples AUDIT_GAP steps apart (1 = the letters keep their size);
      flatten  vox per px of the close-up's cells in the window and of the strip's in the box (principal stretches;
               whole-window and spatial distortion tails, plus regression at paired physical points);
      layers   the 21-layer stacks of pairs within AUDIT_VOX: spread ratio (contrast) and the depth scale;
      ct       the CT page the annotator shows, the same pairs.
    Returns the audit (also <out>/<id>/signal_audit.json); 'problems' lists every gate it fails."""
    s = state(cid)
    patch = patch or s.get('patch')
    if not patch:
        raise SystemExit(f'{cid}: not staged (no patch to audit)')
    req = _source_request or H.read(cdir(cid) / 'request.json')
    if _source_request is None and req.get('assembly_replacement_sources') is not None:
        from assembly_sources import signal_audit as audit_sources
        if X is None:
            X, ok = closeup_grid(cid, patch_turn(patch))
        return audit_sources(sys.modules[__name__], cid, req, patch, X, ok)
    W = ws()
    cfg = A.config()
    se = sheet_entry(cfg, req['sheet'])
    cs = A.sheet_cfg(cfg, se)
    outs = ROOT / cs['ink_outs']
    sc, sub, name, tag = closeup_outputs(cid)
    problems = []
    win = [int(x) for x in patch['window_canvas']]
    px0, py0, px1, py1 = patch['page_rect']
    su0, sv0, su1, sv1 = patch['source']
    sizes = dict(window=[win[2] - win[0], win[3] - win[1]], source=[su1 - su0, sv1 - sv0], page_rect=[px1 - px0, py1 - py0])
    if len({tuple(x) for x in sizes.values()}) != 1:
        problems.append(f'the paste is not 1:1 (window, source, page rect sizes {sizes})')
    bdir = A.sheet_input(cfg, req, 'report').parent
    tb = req['box'].lower()
    rep = H.read(A.sheet_input(cfg, req, 'report'))
    zs = zarr.open(str(A.sheet_input(cfg, req, 'volume')), mode='r')
    zc = zarr.open(str(sub / 'render' / f'{name}_layers.zarr' / '0'), mode='r')
    rset = H.read(sub / 'render' / 'render.json').get('settings', {})
    lay = dict(strip=[int(rep.get('depth', zs.shape[0])), float(rep.get('step_vox', 1.0)), str(zs.dtype)],
               closeup=[int(zc.shape[0]), float(rset.get('slice_step', 1.0)), str(zc.dtype)])
    if lay['strip'] != lay['closeup']:
        problems.append(f'the layers differ (count, spacing vox, dtype): {lay}')
    # the box's papyrus on the strip before the patch: its own fragments, sheet cells and their frames
    rx0, ry0, rx1, ry1 = req['rect']
    ledger = A.sheet_input(cs, req, 'strip_ledger')
    frs = (req.get('source_region') or {}).get('fragments') or A.line_fragments(ledger, req['page_box'], req['line_index'])
    gy, gx = np.mgrid[ry0 + AUDIT_PX // 2:ry1:AUDIT_PX, rx0 + AUDIT_PX // 2:rx1:AUDIT_PX]
    ny, nx = gy.shape
    u, v, pcs = crop_to_sheet(frs, gx.ravel(), gy.ravel(), pieces=True)
    sheet = LP.Sheet(W, req['sheet'])
    cn = sheet.node_col(np.maximum(u, 0))
    P, n = sheet.cells(v, cn)
    Pr, _ = sheet.cells(v, cn + 1)
    Pd, _ = sheet.cells(v + 1, cn)
    has = (u >= 0) & np.isfinite(P).all(1) & np.isfinite(n).all(1)
    s1_source, s2_source = stretches(Pr - P, Pd - P)
    s1s, s2s = s1_source[has], s2_source[has]
    import closeup_signal_geometry as geometry
    local_geometry = geometry.Distortion()
    # the close-up's cells over the window (and a margin to match into)
    if X is None:
        X, ok = closeup_grid(cid, patch_turn(patch))
    # In column tiles (a 20k px box has ~90M cells), search the displacement allowed by placement.
    # A 64 px halo wrongly lost repacked neighbours that passed match_offset's CARRY_PX check.
    ih_all, gxs = np.nonzero(has)[0], gx.ravel()
    s1p, s2p, hits = [], [], []
    if patch.get('whole_region') or patch.get('fit', {}).get('coverage') == 'physical':
        rr,cc,_,_=physical_matches(W,X,ok,P[ih_all],n[ih_all],win)
        keep=(rr>=win[1])&(rr<win[3])&(cc>=win[0])&(cc<win[2])
        hits.append((ih_all[keep],rr[keep],cc[keep]))
        rr,cc,_,_=closeup_cells(X,ok,step=SAMPLE_PX)
        inside=(rr>=win[1])&(rr<win[3])&(cc>=win[0])&(cc<win[2])
        rr,cc=rr[inside],cc[inside]
        s1,s2=cell_stretches(X,rr,cc);s1p.append(s1);s2p.append(s2)
        local_geometry.add(s1,s2,rr,cc)
    else:
        b0, b1 = max(0, win[1] - 16), min(X.shape[0] - 1, win[3] + 16)
        for t0 in range(win[0], win[2], AUDIT_TILE):
            t1 = min(win[2], t0 + AUDIT_TILE)
            a0, a1 = max(0, t0 - CARRY_PX), min(X.shape[1] - 1, t1 + CARRY_PX)
            rr, cc, Pc, nc = closeup_cells(X[b0:b1 + 1, a0:a1 + 1], ok[b0:b1 + 1, a0:a1 + 1], step=1)
            rr, cc = rr + b0, cc + a0
            inw = (rr >= win[1]) & (rr < win[3]) & (cc >= t0) & (cc < t1)
            s1, s2 = cell_stretches(X, rr[inw], cc[inw])
            s1p.append(s1)
            s2p.append(s2)
            local_geometry.add(s1,s2,rr[inw],cc[inw])
            dx = patch.get('fit',{}).get('dx',win[0]-rx0)
            sel = ih_all[(gxs[ih_all] + dx >= t0) & (gxs[ih_all] + dx < t1)]
            if sel.size and len(Pc):
                d, j = cKDTree(Pc).query(P[sel], distance_upper_bound=MATCH_VOX, workers=4)
                k = np.isfinite(d)
                sr, sc = rr[j[k]], cc[j[k]]
                inside = (sr >= win[1]) & (sr < win[3]) & (sc >= win[0]) & (sc < win[2])
                hits.append((sel[k][inside], sr[inside], sc[inside]))
            del Pc, nc, rr, cc
    s1c, s2c = np.concatenate(s1p), np.concatenate(s2p)
    ih = np.concatenate([x[0] for x in hits]) if hits else np.zeros(0, np.int64)
    jr = np.concatenate([x[1] for x in hits]) if hits else np.zeros(0, np.int64)
    jc = np.concatenate([x[2] for x in hits]) if hits else np.zeros(0, np.int64)
    # what the paste carries of each piece in the box: its samples with a close-up cell in the window's tiles
    hitm = np.zeros(has.size, bool)
    hitm[ih] = True
    pieces = carried(pcs[has], hitm[has])
    for piece in req['drop_pieces']:
        pieces.setdefault(str(piece), dict(samples=0, carried=0))
    lost, hidden = uncarried(dict(pieces=pieces), set(req['drop_pieces']))
    if lost:
        problems.append(f'pieces {sorted(lost)} leave the strip but the close-up holds only {lost} of their box papyrus '
                        f'(at least {CARRY_MIN})')
    fx, fy, du, dv, off = sub_pixel(X, jr, jc, P[ih])
    # the local scale: close-up px per strip px between samples AUDIT_GAP apart on one fragment of the strip
    pos = np.full((ny * nx, 2), np.nan)
    pos[ih, 0], pos[ih, 1] = fx, fy
    pos = pos.reshape(ny, nx, 2)
    U, V = np.where(has, u, -1).reshape(ny, nx), v.reshape(ny, nx)
    G, L = AUDIT_GAP, AUDIT_GAP * AUDIT_PX
    hx = (pos[:, G:] - pos[:, :-G]) / L
    okh = np.isfinite(hx).all(-1) & (U[:, :-G] >= 0) & (U[:, G:] - U[:, :-G] == L) & (V[:, G:] == V[:, :-G])
    vy = (pos[G:] - pos[:-G]) / L
    okv = np.isfinite(vy).all(-1) & (U[:-G] >= 0) & (V[G:] - V[:-G] == L) & (U[G:] == U[:-G])
    Mh, Mv, ok2 = hx[:ny - G, :nx - G], vy[:ny - G, :nx - G], okh[:ny - G, :nx - G] & okv[:ny - G, :nx - G]
    a2 = Mh[ok2][:, 0] ** 2 + Mh[ok2][:, 1] ** 2
    c2 = Mv[ok2][:, 0] ** 2 + Mv[ok2][:, 1] ** 2
    b2 = Mh[ok2][:, 0] * Mv[ok2][:, 0] + Mh[ok2][:, 1] * Mv[ok2][:, 1]
    t2, d2 = 0.5 * (a2 + c2), np.sqrt(np.maximum(0.25 * (a2 - c2) ** 2 + b2 * b2, 0.0))
    scale = dict(along_rows=pcts(np.linalg.norm(hx[okh], axis=-1)), along_cols=pcts(np.linalg.norm(vy[okv], axis=-1)),
                 sv_max=pcts(np.sqrt(t2 + d2)), sv_min=pcts(np.sqrt(np.maximum(t2 - d2, 0.0))),
                 pairs=[int(okh.sum()), int(okv.sum())])
    # the stacks, the CT page and the map at the same papyrus: the strip's own pixel (its old sheet columns) against
    # the pasted window's pixel nearest the same 3-D point (the appended columns and blocks, as every pack reads them)
    g = (off <= AUDIT_VOX) & (np.abs(du) <= 0.75) & (np.abs(dv) <= 0.75)
    # Compare the same physical samples, independently of whether CT rendered.
    # Source holes do not supply a usable reference Jacobian.
    paired_geometry = geometry.Distortion(paired=True)
    pg = g & np.isfinite(s1_source[ih]) & np.isfinite(s2_source[ih]) & (s2_source[ih] > 0)
    p1,p2 = cell_stretches(X,jr[pg],jc[pg])
    paired_geometry.add(p1,p2,gy.ravel()[ih[pg]],gx.ravel()[ih[pg]],
                        reference=(s1_source[ih[pg]],s2_source[ih[pg]]))
    cr, ccol = np.rint(fy[g]).astype(np.int64) - win[1], np.rint(fx[g]).astype(np.int64) - win[0]
    inside = (cr >= 0) & (cr < sizes['window'][1]) & (ccol >= 0) & (ccol < sizes['window'][0])
    gi = ih[g][inside]
    cr, ccol = cr[inside], ccol[inside]
    sa = chunk_points(zs, v[gi], u[gi]).astype(np.float64)
    sb = chunk_points(zs, cr, su0 + ccol).astype(np.float64)
    unrendered = dict(strip=int((sa == 0).all(0).sum()), closeup=int((sb == 0).all(0).sum()))
    keep = ~((sa == 0).all(0) | (sb == 0).all(0))          # a pixel never rendered on either side compares nothing
    gi, cr, ccol, sa, sb = gi[keep], cr[keep], ccol[keep], sa[:, keep], sb[:, keep]
    # the strip's depth-restored cells compared in their render order, the close-up's (strip_depth_restored)
    restored = strip_depth_restored(A.sheet_input(cfg, req, 'report'), v[gi], u[gi])
    sa[:, restored == 1] = sa[::-1][:, restored == 1]

    def pasted(raster):
        side = Path(f'{raster}.closeups.json')
        if not Path(raster).exists():                    # an annotator-first sheet has no CT page / published map
            return dict(n=0, note=f'{Path(raster).name} does not exist on this sheet: not compared')
        blk = next((b for b in H.read(side)['blocks'] if b.get('id') == cid), None) if side.exists() else None
        if blk is None or int(blk['col0']) != su0:
            return dict(n=0, note=f'no appended block of {cid} at column {su0} in {Path(raster).name}')
        return spread_match(tif_points(raster, v[gi], u[gi]), tifffile.imread(ROOT / blk['path'])[cr, ccol])
    lag = {}
    for k in range(-3, 4):
        x0_, x1_ = max(0, -k), min(sa.shape[0], sa.shape[0] - k)
        lag[k] = round(float(np.corrcoef(sa[x0_:x1_].ravel(), sb[x0_ + k:x1_ + k].ravel())[0, 1]), 4) if gi.size > 1 else None
    layers = dict(spread_match(sa, sb), depth=depth_scale(sa.mean(1), sb.mean(1)) if gi.size else None,
                  corr_by_lag=lag, corr_by_layer=[round(float(np.corrcoef(sa[k], sb[k])[0, 1]), 3) if gi.size > 1 else None
                                                  for k in range(sa.shape[0])],
                  contrast_by_layer=[round(float(sb[k].std() / sa[k].std()), 3) if gi.size > 1 and sa[k].std() > 0 else None
                                     for k in range(sa.shape[0])],
                  strip_depth_restored=dict(pairs=int((restored == 1).sum()), unknown=int((restored < 0).sum())))
    ct = pasted(outs / 'ct' / f"{req['sheet']}_ct.tif")
    mp = pasted(outs / f"{req['sheet']}_{A.pub_label(cs)}_bestquality_ink.tif")   # measured: another inference
    share = (lambda x: round(float(np.mean(x)), 4) if np.size(x) else None)
    au = dict(id=cid, created_utc=H.now(), line=req['line'], rect=req['rect'], window=win, sizes=sizes, layers_meta=lay,
              samples=int(has.sum()), matched=int(ih.size), pairs=int(gi.size), unrendered_pairs=unrendered,
              pieces=pieces, uncarried_staying_samples=hidden, normal_offset_vox=pcts(off), scale=scale,
              flatten=dict(closeup=dict(s1=pcts(s1c), s2=pcts(s2c), area=pcts(s1c * s2c), squeezed=share(s1c > SQUEEZE)),
                           strip=dict(s1=pcts(s1s), s2=pcts(s2s), area=pcts(s1s * s2s), squeezed=share(s1s > SQUEEZE))),
              layers=layers, ct=ct, base_map=mp,
              local_geometry=dict(closeup=local_geometry.report(),paired=paired_geometry.report()),
              gates=dict(scale_tol=SCALE_TOL, contrast_tol=CONTRAST_TOL, min_pairs=AUDIT_MIN_PAIRS, carry_min=CARRY_MIN))
    repair_scope=None
    if req.get('operation')=='repair':
        import closeup_repair
        repair_scope=closeup_repair.audit(sys.modules[__name__],cid)
        au.update(repair_scope,retained_distortion=[])
    geometry_problems, retained = geometry.gate(au['local_geometry']['closeup'],au['local_geometry']['paired'],
                                                repair=bool(repair_scope))
    problems.extend(geometry_problems)
    if repair_scope:
        au['retained_distortion'].extend(retained)
    if gi.size < AUDIT_MIN_PAIRS:
        problems.append(f'the layers: insufficient compared pairs ({gi.size}; {AUDIT_MIN_PAIRS} required)')
    if gi.size >= AUDIT_MIN_PAIRS:
        for what, q in (('letters along the rows', scale['along_rows']), ('letters along the columns', scale['along_cols']),
                        ('the close-up px (largest stretch)', au['flatten']['closeup']['s1']),
                        ('the close-up px (smallest stretch)', au['flatten']['closeup']['s2'])):
            if q and audit_ratio_outside(q[1], SCALE_TOL):
                (au['retained_distortion'] if repair_scope else problems).append(
                    f'{what}: median scale {q[1]} (vox or strip px per px; 1 +- {SCALE_TOL})')
        ds = (layers.get('depth') or {}).get('scale')
        if ds is not None and audit_ratio_outside(ds, SCALE_TOL):
            problems.append(f'the layers: depth scale {ds} against the strip (1 +- {SCALE_TOL})')
        for what, m in (('the layers', layers), ('the CT page', ct)):
            cst = m.get('contrast_std')
            if cst is not None and audit_ratio_outside(cst, CONTRAST_TOL):
                problems.append(f'{what}: contrast {cst} of the strip\'s at the same papyrus (1 +- {CONTRAST_TOL})')
    au['problems'] = problems
    if _source_request is None:
        write_json(OUT / cid / 'signal_audit.json', au)
    log(f"{cid}: signal audit -- {gi.size:,} pairs; scale rows/cols p50 {(scale['along_rows'] or [None] * 2)[1]}/"
        f"{(scale['along_cols'] or [None] * 2)[1]}; close-up s1 p50/p95 {(au['flatten']['closeup']['s1'] or [None] * 3)[1:3]}, "
        f"squeezed {au['flatten']['closeup']['squeezed']} (strip {au['flatten']['strip']['squeezed']}); layers contrast "
        f"{layers.get('contrast_std')}, depth {(layers.get('depth') or {}).get('scale')}; CT contrast {ct.get('contrast_std')}"
        + (f"; PROBLEMS: {problems}" if problems else '; clean'))
    return au


def cmd_audit(ids):
    """The signal audit of the given close-ups (default: every staged or accepted one); a table."""
    d = ws() / 'closeups'
    if not ids:
        ids = [H.read(p)['id'] for p in sorted(d.glob('cu*/state.json')) if H.read(p).get('patch')]
    bad = 0
    for cid in ids:
        try:
            au = signal_audit(cid)
        except Exception as e:
            log(f'{cid}: audit failed: {e!r}')
            bad += 1
            continue
        bad += bool(au['problems'])
    return 1 if bad else 0


def cmd_fix_ct(ids=()):
    """Close-ups appended before put_ct (2026-10-09 ~06:20 EDT) carry their render's RAW CT composite: their CT blocks
    put under the sheet's contrast window (the raw block kept as *_raw.tif; *_window.json marks a block done), then the
    CT of every pack showing one (accepted lines, previews) blitted again in its rect, as blit_line writes it."""
    cfg = A.config()
    W = ws()
    done, packs = [], []
    for se in cfg.get('sheets', []):
        if not se.get('box') or not se.get('sheet'):
            continue
        cs = A.sheet_cfg(cfg, se)
        ct_raster = ROOT / cs['ink_outs'] / 'ct' / f"{se['sheet']}_ct.tif"
        side = Path(f'{ct_raster}.closeups.json')
        if not side.exists() or cs.get('ct_view', 'bake') == 'stack':
            continue
        bdir = A.sheet_input(cfg, se, 'report').parent
        tb = se['box'].lower()
        cw = sheet_ct_window(H.read(A.sheet_input(cfg, se, 'report')))
        if cw is None:
            log(f"{se['sheet']}: its CT page has no contrast window to apply")
            continue
        mside = H.read(Path(f"{A.sheet_input(cfg, se, 'mask')}.closeups.json"))['blocks']
        with Lock(bdir / 'closeups.lock'):
            for b in H.read(side)['blocks']:
                if ids and b['id'] not in ids:
                    continue
                p = ROOT / b['path']
                mark = p.with_name(p.stem + '_window.json')
                if mark.exists():
                    continue
                mb = next(x for x in mside if x['id'] == b['id'] and int(x['col0']) == int(b['col0']))
                raw, msk = p.with_name(p.stem + '_raw.tif'), p.with_name(p.stem + '_mask.tif')
                if not raw.exists():
                    tifffile.imwrite(raw, tifffile.imread(p))
                tifffile.imwrite(msk, tifffile.imread(ROOT / mb['path']))
                window_ct(raw, msk, p, *cw)
                write_json(mark, dict(lo=cw[0], hi=cw[1], sheet_layers=str(cw[2]), raw=str(raw), mask=str(msk),
                                      fixed_utc=H.now(), by='closeup_splice.py fix-ct'))
                done.append(b['id'])
                log(f"{b['id']}: CT block {p.name} put under the window [{cw[0]}, {cw[1]}]")
    with Lock(ws_lock(), wait_s=7200):                   # one workspace writer at a time (stage, accept, discard)
        for rj in sorted((W / 'regions').glob('*/region.json')):
            info = H.read(rj)
            for f in info.get('fragments', []):
                cid = f.get('closeup')
                if not cid or (ids and cid not in ids):
                    continue
                se = sheet_entry(cfg, info['sheet'])
                cs = A.sheet_cfg(cfg, se)
                if cs.get('ct_view', 'bake') == 'stack':
                    continue
                ct_w = block_window(ROOT / cs['ink_outs'] / 'ct' / f"{info['sheet']}_ct.tif", cid, f['source'])
                c0, r0, c1, r1 = f['crop']
                ct = tifffile.imread(rj.parent / 'sheet_ct.tif')
                if np.array_equal(ct[r0:r1, c0:c1], ct_w):
                    continue
                ct[r0:r1, c0:c1] = ct_w
                write_tif(rj.parent / 'sheet_ct.tif', ct)
                packs.append(f'{rj.parent.name}:{cid}')
                log(f'{rj.parent.name}: CT of {cid} blitted again in {f["crop"]}')
    print(json.dumps(dict(blocks=done, packs=packs)), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- accept, discard
def affected_lines(W, req):
    """The strips an accept rebuilds: the box's, and every strip holding a piece that leaves -- never a read-only saved
    version of one, which shares its sheet and pieces (2026-10-13, job 6246: the accept looked for
    regions/<line>_history_<id>/region.json)."""
    drop, out = set(req['drop_pieces']), {req['line']}
    out.update(s['line'] for s in req.get('assembly_replacement_sources', []))
    for r in H.read(W / 'workspace.json')['regions']:
        if r.get('preview') or (r.get('pipeline_preview') or {}).get('readonly') or r.get('sheet') != req['sheet'] or not drop:
            continue
        frs = H.read(W / r['dir'] / 'region.json').get('fragments', [])
        if any(not f.get('closeup') and int(f['piece']) in drop for f in frs):
            out.add(r['name'])
    return sorted(out)


def erase_record(cid, line, rects, now=None):
    """One exact-run erase record over the crop rects [x0, y0, x1, y1] (fl10_ink_finetune.raster, radius 0)."""
    pts = []
    for c0, r0, c1, r1 in rects:
        for yy in range(int(r0), int(r1)):
            pts += [[int(c0), yy], [int(c1) - 1, yy]]
    return dict(t=now or utc_iso(), cls='ink', erase=True, radius=0, pts=pts,
                view=dict(region=line, tool='scripts/first_letters/closeup_splice.py', closeup=cid))


LABEL_JOBS = OUT / 'labels_native'                       # each native label step's job and log (tests point it at scratch)


def utc_iso():
    """The clock of the label records an accept writes (erase_record's 't'; tests pin it)."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def native_labels_engine():
    """The closeup_place engine when it carries the accept's label work (capability 'closeup-labels'), else None."""
    return engine_capable('closeup_place', 'closeup-labels')


def labels_native(job, engine):
    """One label operation in C (sheet_strip --closeup-labels, 2026-10-31): its result, or None when the engine does
    not take it (brush or turned strokes, an unusual mask; nothing written): the caller does it here. An error raises
    what the Python operation raises for the same files (its type and text)."""
    LABEL_JOBS.mkdir(parents=True, exist_ok=True)
    path = LABEL_JOBS / f"{job['line']}_{job['op']}_{uuid.uuid4().hex[:12]}.json"
    write_json(path, dict(job, schema='closeup-labels-job-v1'))
    proc = subprocess.run([str(engine['path']), '--closeup-labels', str(path)], cwd=str(ROOT), capture_output=True,
                          text=True)
    path.with_suffix('.log').write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native label {job["op"]} failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {path})') from None
    if res.get('status') == 'unsupported':
        log(f"{job['line']}: the native label {job['op']} does not take it ({res.get('why')}); done in Python")
        return None
    if res.get('status') != 'done' or proc.returncode:
        err = res.get('error') or proc.stderr.strip()
        name, _, text = err.partition(': ')
        kinds = dict(KeyError=KeyError, ValueError=ValueError, IndexError=IndexError, TypeError=TypeError,
                     AttributeError=AttributeError, FileNotFoundError=FileNotFoundError, OSError=OSError,
                     MemoryError=MemoryError, RuntimeError=RuntimeError)
        if name == 'JSONDecodeError':
            raise json.JSONDecodeError(f'Native label {job["op"]} failed: {text} (job {path})', '', 0)
        if name == 'UnicodeDecodeError':
            raise UnicodeDecodeError('utf-8', b'', 0, 1, f'Native label {job["op"]} failed: {text} (job {path})')
        raise kinds.get(name, ValueError)(f'Native label {job["op"]} failed: {err} (job {path})')
    return res


def erase_labels(cid, W, line, rects, native=None):
    """The strip's strokes on the replaced papyrus erased (old files kept); returns the erased labelled px. native:
    None = in C when the closeup_place record carries 'closeup-labels', False = here, or that engine (a dict)."""
    lab = W / 'labels'
    log_p = lab / f'{line}_edits.jsonl'
    if not log_p.exists() or not rects:
        return 0
    now = utc_iso()
    eng = native_labels_engine() if native is None else (native or None)
    if eng is not None:
        r = labels_native(dict(op='erase', lab=str(lab), line=line, cid=cid, now=now, region=str(W / 'regions' / line /
                                                                                              'region.json'),
                               rects=[[int(v) for v in r] for r in rects]), eng)
        if r is not None:
            return int(r['erased_px'])
    reg = H.read(W / 'regions' / line / 'region.json')
    shape = (int(reg['height']), int(reg['width']))
    before, _, _ = LP.replay(lab, line, shape)
    back = lab / 'closeups' / cid / 'before'
    back.mkdir(parents=True, exist_ok=True)
    for f in [f'{line}_edits.jsonl'] + [f'{line}_{c}.png' for c in LP.CLASSES]:
        if (lab / f).exists():
            shutil.copy2(lab / f, back / f)
    with open(log_p, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(erase_record(cid, line, rects, now)) + '\n')
    after, _, _ = LP.replay(lab, line, shape)
    LP.masks_png(lab, line, after)
    return int(((before > 0) & (after == 0)).sum())


def block_window(raster_path, cid, src):
    """The source rect [u0, v0, u1, v1] of a raster's appended window of this close-up (its '.closeups.json' block)."""
    sd = H.read(Path(f'{raster_path}.closeups.json'))
    b = next(x for x in sd['blocks'] if x.get('id') == cid)
    c = int(b['col0'])
    return window_of(tifffile.imread(ROOT / b['path']), [src[0] - c, src[1], src[2] - c, src[3]])


def write_tif(p, a):
    tmp = p.with_name(p.name + '.partial')
    tifffile.imwrite(tmp, a, compression='zlib')
    replace_retry(tmp, p)


def fit_ft_maps(W, line, clear_rects=(), fill=None):
    """A line's fine-tune and audit maps (ft_maps/*.tif; not the base map's, which the builder writes) at the line's
    size -- rows a grown line added are zero (2026-10-09: lines 08-11 grew past their maps) -- with clear_rects zeroed
    (they predicted papyrus that left) and fill {run: [(crop rect, window)]} written into that run's map; 0 off the
    line's papyrus wherever a map changed. Returns {file: [what changed]}."""
    d = W / 'regions' / line
    info = H.read(d / 'region.json')
    h, w = int(info['height']), int(info['width'])
    valid = None
    out = {}
    for p in sorted((d / 'ft_maps').glob('*.tif')):
        if '_k+00_base_' in p.name:
            continue
        a = tifffile.imread(p)
        what = []
        if a.shape[:2] != (h, w):
            b = np.zeros((h, w), a.dtype)
            hh, ww = min(h, a.shape[0]), min(w, a.shape[1])
            b[:hh, :ww] = a[:hh, :ww]
            what.append(f'{a.shape[0]}x{a.shape[1]} -> {h}x{w}')
            a = b
        for x0, y0, x1, y1 in clear_rects:
            a[y0:y1, x0:x1] = 0
        if clear_rects:
            what.append(f'cleared {len(clear_rects)} rects')
        for run, items in (fill or {}).items():
            if f'_k+00_ftall-{run}_' in p.name:
                for (x0, y0, x1, y1), win in items:
                    a[y0:y1, x0:x1] = win
                what.append(f'{run} filled in {len(items)} patch(es)')
        if what:
            if valid is None:
                valid = np.asarray(Image.open(d / 'valid.png')) > 0
            a[~valid] = 0
            write_tif(p, a)
            out[p.name] = what
    return out


FTFIT_JOBS = OUT / 'ftfit_native'                        # each native fit's job and log (tests point it at scratch)


def native_ftfit_engine():
    """The closeup_place engine when it carries the accept's ft_maps fit (capability 'closeup-ftfit'), else None."""
    return engine_capable('closeup_place', 'closeup-ftfit')


def fit_ft_maps_native(W, line, clear_rects, fills, engine):
    """fit_ft_maps in C (sheet_strip --closeup-ftfit, 2026-10-31): the same files and return value, with each fill as
    ft_window_spec's inputs ({run: [(crop rect, spec)]}) for the engine to read. None when the engine does not take the
    line (a map or a window that is not 8-bit; nothing written): the caller fits it here."""
    job = dict(schema='closeup-ftfit-job-v1', pack=str(W / 'regions' / line),
               clear_rects=[[int(v) for v in r] for r in clear_rects],
               fills=[dict(run=run, items=[dict(spec, crop=[int(v) for v in crop]) for crop, spec in items])
                      for run, items in fills.items()])
    FTFIT_JOBS.mkdir(parents=True, exist_ok=True)
    path = FTFIT_JOBS / f'{line}_{uuid.uuid4().hex[:12]}.json'
    write_json(path, job)
    proc = subprocess.run([str(engine['path']), '--closeup-ftfit', str(path)], cwd=str(ROOT), capture_output=True,
                          text=True)
    path.with_suffix('.log').write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native ft_maps fit failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {path})') from None
    if res.get('status') == 'unsupported':
        log(f"{line}: the native ft_maps fit does not take it ({res.get('why')}); fitted in Python")
        return None
    if res.get('status') != 'fitted' or proc.returncode:
        err = res.get('error') or proc.stderr.strip()
        kind = IndexError if err.startswith('boolean index') else FileNotFoundError if err.startswith('[Errno 2]') \
            else ValueError                              # what fit_ft_maps raises for the same input (numpy, open)
        raise kind(f"Native ft_maps fit failed: {err} (job {path})")
    return res['changed']


def patch_fill_specs(W, info):
    """patch_fills' windows as ft_window_spec inputs ({run: [(crop, spec)]}), for the native fit."""
    fill = {}
    for f in info['fragments']:
        cu = f.get('closeup')
        if not cu or not (ws() / 'closeups' / cu / 'state.json').exists():
            continue
        s = state(cu)
        run = s.get('ft_run')
        if run and s.get('state') == 'accepted' and s.get('patch'):
            spec = ft_window_spec(cu, run, f['source'], s['patch'])
            if spec is not None:
                fill.setdefault(run, []).append((f['crop'], spec))
    return fill


def fit_rebuilt_ft_maps(W, line, info, cid, pf, patch, gone, native=None):
    """An accept's ft_maps fit of a line it rebuilt (the rebuild writes the catalogue, not ft_maps): fit_ft_maps with
    the close-ups already in (patch_fills, at full height) and this one's window, every removed rect and this patch's
    crop cleared. native: None = in C when the closeup_place record carries 'closeup-ftfit', False = here, or that
    engine (a dict)."""
    rects = gone + ([pf['crop']] if pf else [])
    ftrun = state(cid).get('ft_run')
    eng = native_ftfit_engine() if native is None else (native or None)
    if eng is not None:
        fills = patch_fill_specs(W, info)
        spec = ft_window_spec(cid, ftrun, pf['source'], patch) if (pf and ftrun) else None
        if spec is not None:
            fills.setdefault(ftrun, []).append((pf['crop'], spec))
        out = fit_ft_maps_native(W, line, rects, fills, eng)
        if out is not None:
            return out
    fill = patch_fills(W, info)
    win = ft_window(cid, ftrun, pf['source'], patch) if (pf and ftrun) else None
    if win is not None:
        fill.setdefault(ftrun, []).append((pf['crop'], win))
    return fit_ft_maps(W, line, rects, fill)


def preview_pack_dir(W, cid):
    """A close-up's checked preview pack: its served region until the accept archives it (archive_preview), then
    closeups/<id>/preview_pack; None when neither holds one."""
    sp = W / 'closeups' / cid / 'state.json'
    name = H.read(sp).get('preview') if sp.exists() else None
    for d in ([W / 'regions' / name] if name else []) + [W / 'closeups' / cid / 'preview_pack']:
        if (d / 'region.json').exists():
            return d
    return None


def placement_key(f):
    """What must be unchanged for a fragment's map pixels to stay valid: piece, close-up, crop, source and turn."""
    return (int(f['piece']), f.get('closeup'), tuple(int(v) for v in f['crop']), tuple(int(v) for v in f['source']),
            FT.turn_of(f))


def rects_meet(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


BASE_FIT_RULE = ('closeup_splice.py fit_base_map: the base map before the accept at every staying fragment, departed '
                 'fragments cleared, each arrived close-up fragment from its checked preview (the same checkpoint on the '
                 'same fragment)')


def request_engine(req, role):
    """The engine a request froze for a stage-time role, or None when it pins none: req['engine_pins'][role] =
    {engine, sha256}, a registered record, candidate or alternative of the role whose exe and manifest are that binary.
    2026-11-11, the PHerc0358 close-up re-run: the user approved vesuvius-c-2e's closeup_place candidate (closeup-owners)
    for the re-run's drafts, not as the record, so those drafts carry it and every other request keeps the record. The
    snapped draft's request copies its parent's (closeup_snap.child_request), pins included. A pin that names no
    registered engine of the role, or a binary that is not the pinned one, fails loudly."""
    pin = (req.get('engine_pins') or {}).get(role) if isinstance(req, dict) else None
    if not pin:
        return None
    import hashlib
    import engine_audit
    reg = json.loads(Path(engine_audit.REGISTRY).read_text(encoding='utf-8'))
    r = reg.get('roles', {}).get(role) or {}
    hit = [e for e in [r.get('record')] + list(r.get('candidates') or []) + list(r.get('alternatives') or [])
           if e and e.get('engine') == pin.get('engine') and e.get('sha256') == pin.get('sha256')]
    if len(hit) != 1:
        raise RuntimeError(f"{role}: the request pins {pin.get('engine')} ({str(pin.get('sha256'))[:12]}), which is not "
                           f"a registered engine of the role")
    p = Path(hit[0]['path'])
    p = p if p.is_absolute() else Path(engine_audit.ROOT) / p
    try:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        m = json.loads((p.parent / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"{role}: the request's pinned engine {p} cannot be read ({e})") from None
    if sha != pin['sha256'] or not isinstance(m, dict) or m.get('sha256') != sha:
        raise RuntimeError(f"{role}: the request's pinned engine {p} is {sha[:12]}, its manifest says "
                           f"{str(m.get('sha256') if isinstance(m, dict) else None)[:12]}, the pin {pin['sha256'][:12]}")
    return dict(path=str(p).replace(os.sep, '/'), rel=hit[0]['path'], sha256=sha, engine=hit[0].get('engine'), pinned=True)


def engine_capable(role, capability, req=None):
    """The engine of record of a role when the manifest beside its exe lists the capability and describes that exact
    binary (its sha256), else None: the switch that turns a native step on (closeup_fibers.completion_in_engine's rule;
    engine_audit.resolve does not carry capabilities). A damaged record still fails loudly (resolve). req: a request
    whose pinned engine of the role (request_engine) stands in for the record."""
    import engine_audit
    e = request_engine(req, role) if req is not None else None
    if e is None:
        try:
            e = engine_audit.resolve(role)
        except (KeyError, TypeError):
            return None
    try:
        m = json.loads((Path(e['path']).parent / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(m, dict) or m.get('sha256') != e.get('sha256'):
        return None
    return e if capability in (m.get('capabilities') or []) else None


def native_basefit_engine():
    """The closeup_place engine when it carries the accept's base-map carry (capability 'closeup-basefit'), else None."""
    return engine_capable('closeup_place', 'closeup-basefit')


BASEFIT_JOBS = OUT / 'basefit_native'                    # each native carry's job and log (tests point it at scratch)


def basefit_native(W, line, before, sha, src, ink_raster, engine):
    """fit_base_map in C (sheet_strip --closeup-basefit, closeup_place_basefit.inc; 2026-10-31, the user: "get
    closeup_splice.py out of python"): the same maps, base_prob.npy, catalogue and checks. Python hands it what it
    decides elsewhere -- the checkpoint, the ink raster, the reverse ids and the clock -- and reads (how, note)."""
    job = dict(schema='closeup-basefit-job-v1', ws=str(W), line=line, src=str(src), src_text=str(src), before=before,
               sha=sha, root=str(ROOT), ink_raster=None if ink_raster is None else str(ink_raster), map_tag=A.MAP_TAG,
               reverse_ids=list(A.base_reverse_ids(sha)), rule=BASE_FIT_RULE, now=H.now(),
               stamp=time.strftime('%Y%m%dT%H%M%S'))
    BASEFIT_JOBS.mkdir(parents=True, exist_ok=True)
    path = BASEFIT_JOBS / f'{line}_{uuid.uuid4().hex[:12]}.basefit.json'
    write_json(path, job)
    proc = subprocess.run([str(engine['path']), '--closeup-basefit', str(path)], cwd=str(ROOT), capture_output=True,
                          text=True)
    path.with_name(path.name.replace('.basefit.json', '.basefit.log')).write_text(proc.stdout + proc.stderr,
                                                                                  encoding='utf-8')
    out = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(out[-1])
    except (IndexError, ValueError):
        raise ValueError(f'the native base-map carry failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} '
                         f'(job {path})') from None
    if not proc.returncode and res.get('status') in ('carried', 'refused'):
        return (res['how'] if res['status'] == 'carried' else None), res['note']
    raise ValueError(f"the native base-map carry failed: {res.get('error') or proc.stderr.strip()} (job {path})")


def fit_base_map(W, line, before, sha, prev_dir=None, ink_raster=None, native=None):
    """A rebuilt line's base map carried over instead of retired (2026-10-31, the user: "you don't see any ink on the
    line if any closeups have been applied to it"). A close-up that grows its line is rebuilt, not blitted; the rebuild
    retired the line's base map and a GPU basemap job redrew the whole line, so the line showed no ink at all until that
    job ran (PHerc0306B pe20z 10-31: 15 lines blank, 14 jobs queued on two cards, up to an hour). The rebuild keeps every
    staying fragment where it was (piece, crop, source and turn; the labels and ft_maps are padded in place, not moved),
    and a base map is inferred fragment by fragment from the sheet volume, so the map before the accept still holds
    there; each departed fragment's crop is cleared and each arrived close-up fragment is taken from that close-up's
    checked preview, whose base map the same checkpoint inferred on the same fragment. A/B against the basemap job's own
    maps (output/annotator_rebuild_basemap_ab_20261031, lines 81 and 82): staying pixels max |d| 1/255, preview-filled
    close-ups r 0.999999, max |d| 1/255; the close-up's ink-step window (the sidecar blit_line fills a patch from) only
    r 0.97-0.975.
    before: the line's region.json the map was made for; prev_dir: the folder holding that map (ft_maps/*_k+00_base_*,
    base_prob.npy, maps/; default the line's own, where the rebuild leaves them); sha: the current base checkpoint;
    ink_raster: the sheet's best-quality ink raster, whose '.closeups.json' blocks fill a close-up without a preview map.
    Returns (how, note): how 'exact' (map, base_prob.npy and checks written: nothing to infer), 'interim' (the map
    without base_prob.npy and with this checkpoint recorded, so the basemap job's base_maps infers the line anew and
    replaces the map in place: the line keeps ink on screen meanwhile), or None (nothing carried: the caller retires the
    old map and submits the job, as before).
    native: None = in C when the closeup_place record carries 'closeup-basefit' (native_basefit_engine), False = here
    in Python, or an engine {path} (the parity tests)."""
    d = W / 'regions' / line
    src = Path(prev_dir) if prev_dir else d
    eng = native_basefit_engine() if native is None else (native or None)
    if eng is not None:
        return basefit_native(W, line, before, sha, src, ink_raster, eng)
    info = H.read(d / 'region.json')
    h, w, h0, w0 = int(info['height']), int(info['width']), int(before['height']), int(before['width'])
    tifs = sorted((src / 'ft_maps').glob('*_k+00_base_*.tif'))
    if ((before.get('checks') or {}).get('base_sha256') or '') != sha:
        return None, 'the map before the accept is not the current base checkpoint\'s'
    interim = ((before.get('checks') or {}).get('base_fit') or {}).get('exact') is False
    has_prob = (src / 'base_prob.npy').exists()
    if len(tifs) != 1 or (not has_prob and not interim):
        return None, f'no single base map with its base_prob.npy in {src}'
    if h < h0 or w < w0:
        return None, f'the line shrank ({w0} x {h0} -> {w} x {h})'
    prob_shape, prob_dtype = None, None
    if has_prob:
        po = np.load(src / 'base_prob.npy', mmap_mode='r')
        prob_shape, prob_dtype = po.shape, po.dtype
        del po
    old = tifffile.imread(tifs[0])
    if old.shape != (h0, w0) or (has_prob and prob_shape != (h0, w0)):
        return None, f'its map is {old.shape} and base_prob {prob_shape}, not the {h0} x {w0} line it was made for'
    old_keys = {placement_key(f) for f in before['fragments']}
    new_keys = {placement_key(f) for f in info['fragments']}
    departed = [f for f in before['fragments'] if placement_key(f) not in new_keys]
    arrived = [f for f in info['fragments'] if placement_key(f) not in old_keys]
    staying = [f for f in info['fragments'] if placement_key(f) in old_keys]
    if any(not f.get('closeup') for f in arrived):
        return None, 'the rebuild placed a piece anew'
    if any(rects_meet(c['crop'], s['crop']) for c in departed + arrived for s in staying):
        return None, 'a changed fragment shares crop pixels with a staying one'
    fills = []                                           # (fragment, kind, preview (dir, map, crop) | ink window | None)
    for f in arrived:
        cid = f['closeup']
        pv = preview_pack_dir(W, cid)
        pr = H.read(pv / 'region.json') if pv else {}
        pfs = [g for g in pr.get('fragments', []) if g.get('closeup') == cid]
        pt = sorted((pv / 'ft_maps').glob('*_k+00_base_*.tif')) if pv else []
        size = lambda c: (int(c[2]) - int(c[0]), int(c[3]) - int(c[1]))
        same = len(pfs) == 1 and [int(v) for v in pfs[0]['source']] == [int(v) for v in f['source']] \
            and FT.turn_of(pfs[0]) == FT.turn_of(f) and size(pfs[0]['crop']) == size(f['crop'])
        if same and len(pt) == 1 and (pv / 'base_prob.npy').exists() and (pr.get('checks') or {}).get('base_sha256') == sha:
            fills.append((f, 'preview', (pv, pt[0], [int(v) for v in pfs[0]['crop']])))
            continue
        win = None
        if ink_raster is not None:
            try:
                win = FT.apply(block_window(ink_raster, cid, f['source']), FT.turn_of(f))
            except (OSError, StopIteration, KeyError, ValueError):
                win = None
        fills.append((f, 'ink window' if win is not None else 'empty', win))
    # Full inference may leave the historical base_fit note; its new probability array takes precedence.
    exact = has_prob and all(k == 'preview' for _, k, _ in fills)
    valid = np.asarray(Image.open(d / 'valid.png')) > 0

    def carried(prev, fill_of):
        a = np.zeros((h, w), prev.dtype)
        a[:h0, :w0] = prev
        for f in departed + arrived:
            c0, r0, c1, r1 = (int(v) for v in f['crop'])
            a[r0:r1, c0:c1] = 0
        for f, kind, x in fills:
            v = fill_of(kind, x)
            if v is not None:
                c0, r0, c1, r1 = (int(v_) for v_ in f['crop'])
                a[r0:r1, c0:c1] = v
        return A.zero_off_surface(a, valid)

    def crop_of(path, crop):
        c0, r0, c1, r1 = crop
        if path.suffix == '.npy':
            m = np.load(path, mmap_mode='r')
            out = np.array(m[r0:r1, c0:c1])
            del m
            return out
        return tifffile.imread(path)[r0:r1, c0:c1]
    stamp = time.strftime('%Y%m%dT%H%M%S')
    aside = d / 'superseded_base' / f'carried_{stamp}'
    a = carried(old, lambda kind, x: crop_of(x[1], x[2]) if kind == 'preview' else x)
    del old
    write_tif(d / 'ft_maps' / f"{info['name']}_k+00_base_{A.MAP_TAG}.tif", a)
    share = None
    if exact:
        po = np.load(src / 'base_prob.npy', mmap_mode='r')
        p = carried(po, lambda kind, x: crop_of(x[0] / 'base_prob.npy', x[2]).astype(prob_dtype))
        del po
        n = int(valid.sum())
        share = float(sum(int((p[y:y + 4096][valid[y:y + 4096]] >= 0.5).sum()) for y in range(0, h, 4096)) / n) if n else 0.0
        tmp = d / 'base_prob.part.npy'
        np.save(tmp, p)
        del p
        os.replace(tmp, d / 'base_prob.npy')
    elif (d / 'base_prob.npy').exists():                 # base_maps keeps a base_prob.npy of this checkpoint: move it
        aside.mkdir(parents=True, exist_ok=True)
        (d / 'base_prob.npy').replace(aside / 'base_prob.npy')
    # the layer-reversed control (base_maps' region check): as blit_line treats it -- carried, the changed crops
    # cleared, an arrived close-up from its preview's own control when that has one; a control of another size (made
    # for another state of the line) leaves the catalogue, and base_maps makes it anew when it runs
    cat_p = d / 'maps' / 'catalog.json'
    cat = H.read(cat_p) if cat_p.exists() else []
    rev_notes, keep = [], []
    for e in cat:
        p = d / 'maps' / e.get('file', '')
        if e.get('id') not in A.base_reverse_ids(sha) or not p.is_file():
            keep.append(e)
            continue
        r = tifffile.imread(p)
        if r.shape != (h0, w0):
            aside.mkdir(parents=True, exist_ok=True)
            p.replace(aside / p.name)
            rev_notes.append(f"{e['id']} {r.shape[1]} x {r.shape[0]} retired")
            continue

        def rev_fill(kind, x, rid=e['id']):
            if kind != 'preview':
                return None
            pc = H.read(x[0] / 'maps' / 'catalog.json') if (x[0] / 'maps' / 'catalog.json').exists() else []
            q = [x[0] / 'maps' / c['file'] for c in pc if c.get('id') == rid and (x[0] / 'maps' / c.get('file', '')).is_file()]
            return crop_of(q[0], x[2]) if q else None
        write_tif(p, carried(r, rev_fill))
        keep.append(e)
        rev_notes.append(f"{e['id']} carried")
    if len(keep) != len(cat):
        H.write(cat_p, keep)
    ch = info.setdefault('checks', {})
    ch['base_sha256'] = sha
    for k in ('base_source', 'base_vs_published_bq_pearson'):
        if k in (before.get('checks') or {}):
            ch[k] = before['checks'][k]
    for k in ('forward_share_ge_05', 'reverse_share_ge_05', 'reverse_control'):
        ch.pop(k, None)
    if share is not None:
        ch['forward_share_ge_05'] = share
    ch['base_fit'] = dict(rule=BASE_FIT_RULE, utc=H.now(), exact=exact, before=f"{w0} x {h0}", after=f'{w} x {h}',
                          departed=[[int(f['piece']), f.get('closeup')] for f in departed],
                          arrived=[[f['closeup'], kind] for f, kind, _ in fills], reverse=rev_notes)
    H.write(d / 'region.json', info)
    filled = ', '.join(str(g['closeup']) + ': ' + k for g, k, _ in fills) or 'none'
    note = f'{len(departed)} departed, {len(fills)} arrived ({filled})'
    if rev_notes:
        note += '; reverse control: ' + ', '.join(rev_notes)
    return ('exact' if exact else 'interim'), note


def patch_fills(W, info):
    """{run: [(crop, window)]}: in a line's fragments, every accepted close-up inked with a fine-tune (its ft_run) and
    that run's map of it on its patch fragment -- what an accept's blit writes into the run's map, at full height."""
    fill = {}
    for f in info['fragments']:
        cu = f.get('closeup')
        if not cu or not (ws() / 'closeups' / cu / 'state.json').exists():
            continue
        s = state(cu)
        run = s.get('ft_run')
        if run and s.get('state') == 'accepted' and s.get('patch'):
            win = ft_window(cu, run, f['source'], s['patch'])
            if win is not None:
                fill.setdefault(run, []).append((f['crop'], win))
    return fill


def removed_rects(info, patch, drop):
    """Pixels superseded by this patch, including earlier close-ups on a repacked whole line."""
    if patch.get('whole_region') and info.get('line') is not None and info['line'] == patch.get('line_index'):
        return [[0, 0, int(info['width']), int(info['height'])]]
    replaced = set(patch.get('replaces_closeups', []))
    rects = [f['crop'] for f in info['fragments'] if f.get('closeup') in replaced
             or (not f.get('closeup') and int(f['piece']) in drop)]
    if patch.get('replace_page_rect') and info.get('line') == patch.get('line_index'):
        px,py = info['page_box'][:2]
        x0,y0,x1,y1 = patch['replace_page_rect']
        rects.append([max(0,x0-px),max(0,y0-py),min(int(info['width']),x1-px),min(int(info['height']),y1-py)])
    return rects


def blit_stack(path, rects, patch=None):
    """blit_line's stack update, in place: every rect of `rects` ([x0, y0, x1, y1]) zeroed through all layers, then
    `patch` ((r0, r1, c0, c1), array (D, r1 - r0, c1 - c0)) written -- exactly `a[..., y0:y1, x0:x1] = 0` and
    `a[:, r0:r1, c0:c1] = w` on the stack, but as ONE sequential read and write per layer over the row band the rects
    touch (2026-10-16, user: "Do it"): through a memory map of a 4.6 GB stack on the spinning D: a 3,323 x 6,549 rect was
    ~70k random page reads, and the PHerc0306B line05 accept held the workspace lock ~20 min in it.  In place, as the memory
    map wrote (a reader such as the annotator may hold the file open, so a replace might not land).  Returns the bytes
    rewritten."""
    import numpy.lib.format as npf
    bands = [(int(y0), int(y1)) for _, y0, _, y1 in rects]
    if patch is not None:
        (r0, r1, c0, c1), w = patch
        bands.append((int(r0), int(r1)))
    with open(path, 'r+b') as f:
        major, _ = npf.read_magic(f)
        if major not in (1, 2):
            raise ValueError(f'{path}: .npy format {major}.x is not handled here')
        shape, fortran, dtype = (npf.read_array_header_1_0 if major == 1 else npf.read_array_header_2_0)(f)
        if fortran or len(shape) != 3 or dtype != np.uint8:
            raise ValueError(f'{path}: not a C-order 3-D uint8 stack ({shape}, {dtype}, fortran order {fortran})')
        depth, h, wid = (int(v) for v in shape)
        if patch is not None and tuple(w.shape) != (depth, r1 - r0, c1 - c0):
            raise ValueError(f'{path}: the patch is {tuple(w.shape)}, its rect {(depth, r1 - r0, c1 - c0)}')
        off0 = f.tell()
        ymin = max(0, min((y0 for y0, _ in bands), default=0))
        ymax = min(h, max((y1 for _, y1 in bands), default=0))
        if ymax <= ymin:
            return 0
        n = (ymax - ymin) * wid
        raw = bytearray(n)
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(ymax - ymin, wid)
        next_note = 0.0
        report(text=f'{Path(path).parent.name}: updating CT stack ({depth*n/1024**3:.2f} GiB)')
        for k in range(depth):
            off = off0 + (k * h + ymin) * wid
            f.seek(off)
            got, view = 0, memoryview(raw)
            while got < n:
                m = f.readinto(view[got:])
                if not m:
                    raise ValueError(f'{path}: short read at layer {k} ({got} of {n} bytes)')
                got += m
            for x0, y0, x1, y1 in rects:
                buf[max(int(y0), ymin) - ymin:max(min(int(y1), ymax) - ymin, 0), x0:x1] = 0
            if patch is not None:
                buf[r0 - ymin:r1 - ymin, c0:c1] = w[k]
            f.seek(off)
            f.write(raw)
            if time.monotonic() >= next_note or k + 1 == depth:
                report(text=f'{Path(path).parent.name}: CT stack {k+1}/{depth} layers written '
                            f'({(k+1)*n/1024**3:.2f}/{depth*n/1024**3:.2f} GiB)')
                next_note = time.monotonic() + 20
        f.flush()
    return depth * n


def blit_line(W, cid, line, patch, drop, se, cfg):
    """A strip's pack as a rebuild with the patch would leave it, written in place (user 2026-10-09: "This should...
    literally... be a blit"): in the patch's crop rect the window's stack, mask, CT and base map; the dropped
    pieces' fragments emptied; every other map zeroed in both (comparison maps, and a retrain's maps: they predicted
    the old content), the base map files set like the base map. None when the strip holds neither. A patch that
    grows the line is not blitted (apply_patches clips to the old page box: 2026-10-09 lines 08, 09, 11 kept their
    old heights and the close-ups lost their bottom rows) -- ValueError, the caller rebuilds."""
    d = W / 'regions' / line
    info = H.read(d / 'region.json')
    if info.get('line') is not None and info.get('page_box'):
        h_new = A.patched_height(info['line'], info['page_box'], se.get('patches'))
        w_new = A.patched_width(info['line'], info['page_box'], se.get('patches'))
        if h_new > int(info['height']) or w_new > int(info['width']):
            req = H.read(cdir(cid)/'request.json')
            if req.get('assembly_replacement_sources') is None:
                raise ValueError(f"the line grows to {w_new} x {h_new} for the close-up: rebuilt instead")
            from assembly_pack_growth import grow
            info = grow(sys.modules[__name__], W, info, max(h_new,int(info['height'])), max(w_new,int(info['width'])))
    old = info['fragments']
    frs = A.apply_patches(old, [patch], info['page_box'], info.get('line'))
    gone = removed_rects(info, patch, drop)
    pf = next((f for f in frs if f.get('closeup') == patch['id']), None)
    if pf is None and not gone:
        return None
    if pf and pf['crop'][3] > int(info['height']):
        raise ValueError(f"the patch reaches row {pf['crop'][3]} of a {info['height']}-row pack: the line grows")
    cs = A.sheet_cfg(cfg, se)
    box, tb, sheet = info['box'], info['box'].lower(), info['sheet']
    bdir = A.sheet_input(cfg, se, 'report').parent
    outs = ROOT / cs['ink_outs']
    rects = list(gone) + ([pf['crop']] if pf else [])
    stale = stale_maps(d, info)                          # checked before any write (blit_stale_maps)
    # a windowed pack (2026-10-21, lines as windows) has no stack.npy: its stack is its fragments over the sheet volume,
    # and the fragments written below already hold the patch and drop the removed pieces (line_stack_test: the same bytes
    # as the blit). Only the CT view's 'stack' mode still reads the window.
    window = LS.is_window(info)
    if pf:
        c0, r0, c1, r1 = pf['crop']
        src = pf['source']
        zpath = A.sheet_input(cfg, se, 'volume')
        st_w = None if window and cs.get('ct_view', 'bake') != 'stack' else \
            A.read_rect(zpath, zarr.open(str(zpath), mode='r'), src[1], src[3], src[0], src[2])
        m_w = block_window(A.sheet_input(cfg, se, 'mask'), cid, src) > 0
        bq_w = block_window(outs / f'{sheet}_{A.pub_label(cs)}_bestquality_ink.tif', cid, src)
        if cs.get('ct_view', 'bake') == 'stack':      # as write_ct_view: the max of +-4 layers, valid only
            k = st_w.shape[0] // 2
            ct_w = np.asarray(st_w[k - 4:k + 5]).max(0)
            ct_w[~m_w] = 0
        else:
            ct_w = block_window(outs / 'ct' / f'{sheet}_ct.tif', cid, src)
        turn = FT.turn_of(pf)
        st_w = FT.apply(st_w, turn) if st_w is not None else None
        m_w, bq_w, ct_w = (FT.apply(a, turn) for a in (m_w, bq_w, ct_w))

    def clear(a):
        for x0, y0, x1, y1 in rects:
            a[..., y0:y1, x0:x1] = 0
    retired = retire_stale_controls(d, stale)
    if not window:
        blit_stack(d / 'stack.npy', rects, ((r0, r1, c0, c1), st_w) if pf else None)
    valid = np.array(Image.open(d / 'valid.png')) > 0
    clear(valid)
    if pf:
        valid[r0:r1, c0:c1] = m_w
    tmp = d / 'valid.png.partial'
    Image.fromarray((valid * 255).astype(np.uint8)).save(tmp, format='PNG')
    os.replace(tmp, d / 'valid.png')
    ct = tifffile.imread(d / 'sheet_ct.tif')
    clear(ct)
    if pf:
        ct[r0:r1, c0:c1] = ct_w
    write_tif(d / 'sheet_ct.tif', ct)

    # the newest fine-tune's map of the close-up (cmd_ink) fills that run's depth-0 map; other runs' maps predicted the
    # old content and go to zero until a retrain maps the strip again
    ftrun = state(cid).get('ft_run')
    ft_w = ft_window(cid, ftrun, pf['source'], patch) if (pf and ftrun) else None

    def fill_of(name, base_map):
        if not pf:
            return None
        if base_map or '_k+00_base_' in name:
            return bq_w
        if ft_w is not None and f'_k+00_ftall-{ftrun}_' in name:
            return ft_w
        return None

    def redo(p, fill):
        a = tifffile.imread(p)
        clear(a)
        if fill is not None:
            a[r0:r1, c0:c1] = fill
        a[~valid] = 0                                    # as write_maps and base_maps
        write_tif(p, a)
    cat = H.read(d / 'maps' / 'catalog.json') if (d / 'maps' / 'catalog.json').exists() else []
    jobs = [(d / 'maps' / e['file'], fill_of(e['file'], e['id'] == 'rv2_bq')) for e in cat if (d / 'maps' / e['file']).exists()]
    jobs += [(p, fill_of(p.name, False)) for p in sorted((d / 'ft_maps').glob('*.tif'))]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: redo(*j), jobs))
    if (d / 'base_prob.npy').exists():
        prob = np.load(d / 'base_prob.npy').astype(np.float32)
        clear(prob)
        if pf:
            prob[r0:r1, c0:c1] = bq_w.astype(np.float32) / 255.0
        prob[~valid] = 0
        tmp = d / 'base_prob.part.npy'
        np.save(tmp, prob.astype(np.float16))
        os.replace(tmp, d / 'base_prob.npy')
    info.update(fragments=frs, surface_px=int(valid.sum()), built_utc=H.now(),
                closeups=sorted((set(info.get('closeups', [])) - set(patch.get('replaces_closeups', []))) | {cid}),
                blit=dict(closeup=cid, utc=H.now(), maps=len(jobs),
                          rule='closeup_splice.py blit_line: the pack a rebuild with the patch would write'))
    info.setdefault('checks', {})['strip_page'] = 'not compared: close-ups are packed into this strip (closeup_splice.py)'
    H.write(d / 'region.json', info)
    out = dict(patch_rect=pf['crop'] if pf else None, gone=gone, maps=len(jobs), surface_px=int(valid.sum()))
    if retired:
        out['retired'] = retired
    return out


def is_reverse_id(i):
    """A catalogue id of a layer-reversed control (readerv2_annotate.base_reverse_ids of any checkpoint)."""
    return isinstance(i, str) and (i in (A.REVERSE_ID, 'rv2_reverse') or i.startswith('base_reverse_'))


def stale_maps(d, info):
    """The blit's maps of another size than the pack (2026-10-31): the reversed controls among them, to retire; any other
    map of another size refuses the blit. The 10-28 blit A/B (27421) found reversed controls left at an older line
    size (PHerc1203 fix2; live pe20z line47 10-31, 37,323 x 4,864 on a 4,927-row line) -- blit_line's `a[~valid] = 0`
    raised IndexError after the stack, valid.png and some maps were already written, half blitting the pack. A rebuild
    retires such a control (fit_base_map); base_maps makes it anew. Checked before any write; returns [(entry, path)]."""
    h, w = int(info['height']), int(info['width'])
    cat = H.read(d / 'maps' / 'catalog.json') if (d / 'maps' / 'catalog.json').exists() else []
    out = []
    files = [(e, d / 'maps' / e['file']) for e in cat if (d / 'maps' / e['file']).exists()]
    files += [(None, p) for p in sorted((d / 'ft_maps').glob('*.tif'))]
    for e, p in files:
        with tifffile.TiffFile(p) as t:
            s = tuple(int(v) for v in t.pages[0].shape[:2])
        if s == (h, w):
            continue
        if e is None or not is_reverse_id(e.get('id')):
            raise ValueError(f'{p.name} is {s[1]} x {s[0]}, the pack {w} x {h}: a map of another size cannot be blitted; '
                             'rebuild the line')
        out.append((e, p))
    if (d / 'base_prob.npy').exists():
        s = tuple(int(v) for v in np.load(d / 'base_prob.npy', mmap_mode='r').shape)
        if s != (h, w):
            raise ValueError(f'base_prob.npy is {s}, the pack {w} x {h}: a map of another size cannot be blitted; '
                             'rebuild the line')
    return out


def retire_stale_controls(d, stale):
    """The stale reversed controls (stale_maps) out of the catalogue, into superseded_base/blit_<time>/; their ids."""
    if not stale:
        return []
    aside = d / 'superseded_base' / f"blit_{time.strftime('%Y%m%dT%H%M%S')}"
    aside.mkdir(parents=True, exist_ok=True)
    cat = H.read(d / 'maps' / 'catalog.json')
    for _, p in stale:
        replace_retry(p, aside / p.name)
    H.write(d / 'maps' / 'catalog.json', [e for e in cat if not any(e == s for s, _ in stale)])
    log(f"{d.name}: reversed control(s) of another size retired: {', '.join(str(e['id']) for e, _ in stale)}")
    return [str(e['id']) for e, _ in stale]


BLIT_JOBS = None        # the native blit's jobs and logs: <OUT>/<cid>/stage_native; a harness points it at its scratch


def native_blit_engine(req):
    """The closeup_place engine when it carries the accept's blit (capability 'closeup-blit' in its manifest), else
    None; a request whose placement stays in Python (native_placement) keeps its blit here too. (Until 2026-10-31 this
    read resolve()['capabilities'], which resolve never returns: the switch could not turn on.)"""
    return engine_capable('closeup_place', 'closeup-blit', req) if native_placement(req) is not None else None


def blit_native(W, cid, line, patch, drop, se, cfg, engine):
    """blit_line in C (sheet_strip --closeup-blit, 2026-10-28): the same pack files through the native pack builder's
    writers (closeup_place_test.py: pixels, npy and JSON as blit_line leaves them). Python keeps the fragments
    (apply_patches), the cleared rects and the line-growth refusals; a pack the engine cannot take is blitted in
    Python, as is an assembly replacement's growth."""
    d = W / 'regions' / line
    info = H.read(d / 'region.json')
    if info.get('line') is not None and info.get('page_box'):
        h_new = A.patched_height(info['line'], info['page_box'], se.get('patches'))
        w_new = A.patched_width(info['line'], info['page_box'], se.get('patches'))
        if h_new > int(info['height']) or w_new > int(info['width']):
            if H.read(cdir(cid) / 'request.json').get('assembly_replacement_sources') is None:
                raise ValueError(f"the line grows to {w_new} x {h_new} for the close-up: rebuilt instead")
            return blit_line(W, cid, line, patch, drop, se, cfg)
    frs = A.apply_patches(info['fragments'], [patch], info['page_box'], info.get('line'))
    gone = removed_rects(info, patch, drop)
    pf = next((f for f in frs if f.get('closeup') == patch['id']), None)
    if pf is None and not gone:
        return None
    if pf and pf['crop'][3] > int(info['height']):
        raise ValueError(f"the patch reaches row {pf['crop'][3]} of a {info['height']}-row pack: the line grows")
    cs = A.sheet_cfg(cfg, se)
    outs = ROOT / cs['ink_outs']
    ftrun = state(cid).get('ft_run')
    ft = ft_window_spec(cid, ftrun, pf['source'], patch) if (pf and ftrun) else None   # the close-up's map of that run
    job = dict(schema='closeup-blit-job-v1', pack=str(d), cid=cid, fragments=frs, gone=gone,
               rects=list(gone) + ([pf['crop']] if pf else []), pf=pf, window=bool(LS.is_window(info)),
               ct_view=cs.get('ct_view', 'bake'), volume=str(A.sheet_input(cfg, se, 'volume')),
               mask_raster=str(A.sheet_input(cfg, se, 'mask')),
               base_map=str(outs / f"{info['sheet']}_{A.pub_label(cs)}_bestquality_ink.tif"),
               ct_page=str(outs / 'ct' / f"{info['sheet']}_ct.tif"), root=str(ROOT), now=H.now(),
               replaces=patch.get('replaces_closeups', []), ft=ft, stamp=time.strftime('%Y%m%dT%H%M%S'))
    folder = (BLIT_JOBS / cid) if BLIT_JOBS else OUT / cid / 'stage_native'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{uuid.uuid4().hex[:12]}.blit.json'
    write_json(path, job)
    proc = subprocess.run([str(engine['path']), '--closeup-blit', str(path)], cwd=str(ROOT), capture_output=True, text=True)
    path.with_name(path.name.replace('.blit.json', '.blit.log')).write_text(proc.stderr, encoding='utf-8')
    lines = [l for l in proc.stdout.splitlines() if l.lstrip().startswith('{')]
    try:
        res = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f'Native blit failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]} (job {path})') from None
    if res.get('status') == 'unsupported':
        log(f"{cid}: {line}: the native blit does not take this pack ({res.get('why')}); blitted in Python")
        return blit_line(W, cid, line, patch, drop, se, cfg)
    if res.get('status') != 'blitted' or proc.returncode:
        raise ValueError(f"Native blit failed: {res.get('error') or proc.stderr.strip()} (job {path})")
    return res['result']


def pad_labels(W, line, h_new, w_new=None, native=None):
    """Pad label masks on the bottom/right when a line grows; existing pixels and logs stay unchanged. native: as
    erase_labels'."""
    eng = native_labels_engine() if native is None else (native or None)
    if eng is not None and labels_native(dict(op='pad', lab=str(W / 'labels'), line=line, h_new=int(h_new),
                                              w_new=None if w_new is None else int(w_new)), eng) is not None:
        return
    for c in ('ink', 'notink', 'unsure', 'letter', 'bad'):
        p = W / 'labels' / f'{line}_{c}.png'
        if not p.exists():
            continue
        a = np.array(Image.open(p))
        width=max(a.shape[1],w_new or a.shape[1]);height=max(a.shape[0],h_new)
        if a.shape[:2] == (height,width):
            continue
        b = np.zeros((height,width)+a.shape[2:], a.dtype)
        b[:a.shape[0],:a.shape[1]] = a
        tmp = p.with_name(p.name + '.partial')
        Image.fromarray(b).save(tmp, format='PNG')
        os.replace(tmp, p)


def shift_records(edits, dx, dy, line, pv, cid):
    """A preview's stroke records on its line: points shifted by (dx, dy) (the preview's crop origin on the line),
    the view naming the line and where they came from. Records drawn in a turned display frame ('turns') cannot be
    shifted alone and are left out (returned second)."""
    out, skipped = [], []
    for e in edits:
        if e.get('turns'):
            skipped.append(e)
            continue
        out.append(dict(e, pts=[[int(x) + dx, int(y) + dy] for x, y in e['pts']],
                        view=dict(e.get('view') or {}, region=line, from_preview=pv, closeup=cid)))
    return out, skipped


def preview_files(W, pv):
    lab = W / 'labels'
    return [p for p in [lab / f'{pv}_edits.jsonl', lab / f'{pv}_bad_edits.jsonl'] + [lab / f'{pv}_{c}.png' for c in LP.CLASSES]
            if p.exists()]


def keep_preview_labels(cid, W, pv):
    """Archive labels and retain the separate read-only result's label namespace."""
    files = preview_files(W, pv) if pv else []
    if files:
        dest = W / 'labels' / 'closeups' / cid / 'preview'
        dest.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copy2(p, dest / p.name)
    return [p.name for p in files]


def move_tree(source, dest):
    """source's folder moved to dest: a rename on one volume; across volumes (WinError 17 / EXDEV: since 2026-10-31
    07:47 EDT the workspace's regions/ is a junction to H: while its closeups/ stays on D:) copied into
    <dest>.moving_<hex> beside dest, renamed into place, then the source removed -- a source that cannot be removed
    yet (an open file) is left, said in the log: dest is complete."""
    try:
        source.rename(dest)
        return
    except OSError as e:
        if getattr(e, 'winerror', None) != 17 and e.errno != errno.EXDEV:
            raise
    tmp = dest.with_name(f'{dest.name}.moving_{uuid.uuid4().hex[:8]}')
    shutil.copytree(source, tmp)
    tmp.rename(dest)
    try:
        shutil.rmtree(source)
    except OSError as e:
        log(f'{source}: moved to {dest} by copying across volumes; the original could not be removed yet ({e!r})')


def archive_preview(cid, s):
    """Keep accepted and discarded results reopenable without changing the live strip."""
    name = s.get('preview')
    if not name:
        return
    W = ws().resolve()
    served = next((r for r in H.read(W / 'workspace.json')['regions'] if r['name'] == name), {})
    source = (W / 'regions' / name).resolve()
    dest = (cdir(cid) / 'preview_pack').resolve()
    # both sides resolved (2026-10-31): regions/ is a junction to H:, so the resolved source is under H:\...\regions
    source.relative_to((W / 'regions').resolve())
    dest.relative_to((W / 'closeups').resolve())
    if source.exists():
        if dest.exists():
            raise ValueError('The saved preview already exists; refusing to replace a previous result.')
        dest.parent.mkdir(parents=True, exist_ok=True)
        move_tree(source, dest)
    if (dest / 'region.json').exists():
        reg = H.read(dest / 'region.json')
        if not reg.get('view') and served.get('view'):
            reg['view'] = served['view']
        reg.update(dir=str(dest), pipeline_preview=dict(kind='history', source=s['line'], readonly=True))
        write_json(dest / 'region.json', reg)
        artifacts.publish_region(W, reg)


def merge_preview_labels(cid, W, s, req, shape, native=None):
    """The ink labels painted on the close-up's PREVIEW (annotator engine n; user 2026-10-09: "close-ups are just
    geometry changes we want to be able to label them as they can reveal new ink") into its line: every record shifted
    by the preview's origin on the line (the preview is the line's strip from its page_origin: the same crop grid),
    appended after the accept's erase, the line's masks replayed at its (new) size. Returns the records carried.
    native: as erase_labels' (the checks before the first write stay here)."""
    pv = s.get('preview')
    src = W / 'labels' / f'{pv}_edits.jsonl' if pv else None
    if pv and (list((W / 'labels').glob(f'{pv}_edits_unsaved_*.jsonl')) or
               list((W / 'labels').glob(f'{pv}_bad_edits_unsaved_*.jsonl'))):
        raise RuntimeError('The preview has unsaved stroke recovery files; keep it open for recovery before publication')
    bad_src = W / 'labels' / f'{pv}_bad_edits.jsonl' if pv else None
    if not src or (not src.exists() and not bad_src.exists()):
        return 0
    edits = [json.loads(x) for x in src.read_text(encoding='utf-8').splitlines() if x.strip()] if src.exists() else []
    preview_meta = W / 'regions' / pv / 'region.json'
    if not preview_meta.exists():
        preview_meta = cdir(cid) / 'preview_pack' / 'region.json'
    origin = (H.read(preview_meta).get('preview') or {}).get('page_origin')
    lbox = H.read(W / 'regions' / req['line'] / 'region.json')['page_box']
    if not origin:
        return 0
    rect, move = preview_move(s, cid, H.read(preview_meta))   # the close-up's strokes follow a destination placed again
    eng = native_labels_engine() if native is None else (native or None)
    if eng is not None:
        r = labels_native(dict(op='merge', lab=str(W / 'labels'), line=req['line'], pv=pv, cid=cid,
                               dx=int(origin[0]) - int(lbox[0]), dy=int(origin[1]) - int(lbox[1]),
                               rect=None if rect is None else [int(v) for v in rect], move=[int(v) for v in move],
                               shape=[int(shape[0]), int(shape[1])]), eng)
        if r is not None:
            if r['skipped']:
                log(f"{cid}: {r['skipped']} preview strokes drawn in a turned frame were not carried (kept with the "
                    f"preview files)")
            log(f"{cid}: {r['carried']} strokes painted on the preview carried into {req['line']}")
            return int(r['carried'])
    out, skipped = shift_preview_records(edits, int(origin[0]) - int(lbox[0]), int(origin[1]) - int(lbox[1]), req['line'],
                                         pv, cid, rect, move)
    if skipped:
        log(f'{cid}: {len(skipped)} preview strokes drawn in a turned frame were not carried (kept with the preview files)')
    lab = W / 'labels'
    target = lab / f"{req['line']}_edits.jsonl"
    old_text = target.read_text(encoding='utf-8') if target.exists() else ''
    key = lambda e: json.dumps(e, sort_keys=True, separators=(',', ':'))
    have = {key(json.loads(e)) for e in old_text.splitlines() if e.strip()}
    added = [e for e in out if key(e) not in have]
    if added:
        temp = target.with_name(target.name + '.accept.partial')
        temp.write_text(old_text.rstrip('\r\n') + ('\n' if old_text.strip() else '') +
                        ''.join(json.dumps(e) + '\n' for e in added), encoding='utf-8')
        os.replace(temp, target)                         # retry after a crash cannot duplicate half-written strokes
    cls, _, _ = LP.replay(lab, req['line'], shape)
    LP.masks_png(lab, req['line'], cls)
    if bad_src.exists():
        bad_edits = [json.loads(x) for x in bad_src.read_text(encoding='utf-8').splitlines() if x.strip()]
        for e in bad_edits:
            if e.get('turns'):
                info = H.read(preview_meta)
                mask = LP.raster(e['pts'], e['radius'], (info['height'],info['width']), e.pop('turns'))
                e.update(radius=0,pts=LP.runs_of(mask))
        bad_out, _ = shift_preview_records(bad_edits, int(origin[0])-int(lbox[0]), int(origin[1])-int(lbox[1]),
                                            req['line'], pv, cid, rect, move)
        bad_target = lab / f"{req['line']}_bad_edits.jsonl"
        bad_text = bad_target.read_text(encoding='utf-8') if bad_target.exists() else ''
        bad_have = {key(json.loads(e)) for e in bad_text.splitlines() if e.strip()}
        bad_added = [e for e in bad_out if key(e) not in bad_have]
        if bad_added:
            temp = bad_target.with_name(bad_target.name + '.accept.partial')
            temp.write_text(bad_text.rstrip('\r\n') + ('\n' if bad_text.strip() else '') +
                            ''.join(json.dumps(e)+'\n' for e in bad_added), encoding='utf-8')
            os.replace(temp, bad_target)
        bad = A.replay_bad(lab, req['line'], shape)
        Image.fromarray(bad.astype(np.uint8)*255).save(lab / f"{req['line']}_bad.png")
    log(f"{cid}: {len(out)} strokes painted on the preview carried into {req['line']}")
    return len(out)


# 2026-10-30 (the user, after the PHerc0306B pe18 line70 close-up was refused for tiles of stretched cells alone: "the line
# 70 close-up seemed fine, so you should really relax the tolerances. note that we always approve a close-up before adding
# it anyways"): the two local distortion gates are the reviewer's warnings, not refusals. Every other problem still refuses
# the stage (another line's papyrus, the signal's scale / squeeze / contrast carry, an audit that could not finish).
REVIEW_WARNINGS = ('close-up local distortion:', 'paired source geometry regression:')
# 2026-11-04 (the user, asked how a snapped draft should meet the audit after cu20261105T011056Z_311d36 was refused for a
# px scale of 1.037 and a layer depth scale of 1.1: "Warnings for snapped drafts"): label_snap moves neighbouring nodes by
# different amounts along their normals, which stretches the surface and tilts the layers' direction, so for a snapped
# draft (operation 'snap', closeup_snap.py) those two findings are the reviewer's warnings too. Its unsnapped parent still
# passes the whole audit; every other problem still refuses a snapped draft.
SNAP_REVIEW_WARNINGS = ('the close-up px (largest stretch):', 'the layers: depth scale')


def review_warnings(au, req=None):
    """Move the audit's distortion findings from au['problems'] to au['warnings'], kept for the review; returns them.
    req: the close-up's request -- a snapped draft also keeps its stretch and depth-scale findings as warnings."""
    problems = au.get('problems') or []
    keep = REVIEW_WARNINGS + (SNAP_REVIEW_WARNINGS if (req or {}).get('operation') == 'snap' else ())
    moved = [p for p in problems if p.startswith(keep)]
    au['problems'] = [p for p in problems if not p.startswith(keep)]
    if moved:
        au['warnings'] = list(au.get('warnings') or []) + moved
    return moved


def cmd_override_audit(cid):
    """The user's override of a close-up's signal audit (2026-10-16, user: "I should be able to accept a draft even if
    it 'failed'"): its next stage proceeds despite audit problems (recorded in signal_audit.json); then retry the stage."""
    set_state(cid, audit_override=True, audit_override_utc=H.now())
    log(f'{cid}: signal audit override set by the user; retry its stage (closeup_splice.py stage {cid})')
    return 0


def cmd_accept(cid, labels_done=()):
    import closeup_accept
    if state(cid).get('state') == 'accepted':
        return 0
    eng = native_accept_engine(H.read(cdir(cid) / 'request.json'))
    if eng is not None and accept_native(cid, labels_done, eng) is not None:
        return 0                                         # in C; else accepted here, the receipt reused
    decision = closeup_accept.commit(cdir(cid))         # milliseconds, before any admission/reader/writer wait
    req = H.read(cdir(cid) / 'request.json')
    scroll = req.get('scroll')
    wait_quiet(cid, 'the accept', scroll)                # first, OUTSIDE the workspace lock: other close-ups' stages and
    with writers.accept_scope(sys.modules[__name__], cid, req):
        s = state(cid)
        if s.get('state') == 'accepted':
            return 0
        if s.get('state') not in ('staged', 'accepting'):
            raise SystemExit(f"{cid} is {s.get('state')}: cannot finish its saved acceptance")
        # Use the exact checked result that was accepted, even if an improving worker finished later.
        s.update({k: decision['staged'][k] for k in ('patch', 'preview')})
        set_state(cid, state='accepting', accepting_utc=H.now(), accepted_utc=decision['accepted_utc'],
                  accept_finalize=None, error=None)
        try:
            return accept_locked(cid, s, set(labels_done))
        except BaseException as e:
            if state(cid).get('state') != 'accepted':
                set_state(cid, state='staged', accept_finalize=None, error=f'accepted; strip update failed: {e}'[:500])
                restore_accept_preview(cid, s)
            raise


ACCEPT_JOBS = None      # each native accept's job and result: <OUT>/<cid>/accept_native (tests point it at scratch)


def native_accept_engine(req):
    """The closeup_place engine when it carries the accept itself (capability 'closeup-accept'), else None; a request
    whose placement stays in Python (native_placement) keeps its accept here too."""
    return engine_capable('closeup_place', 'closeup-accept', req) if native_placement(req) is not None else None


class NativeAcceptError(RuntimeError):
    """A native accept's failure that has no exception type of its own here; its text is str(e) of what accept_locked
    raises at that point (subprocess.CalledProcessError, json.JSONDecodeError, ...)."""


def native_error(text):
    """The exception accept_locked raises for the native accept's '<ExceptionName>: <str(e)>'."""
    name, _, msg = text.partition(': ')
    if name == 'SystemExit':
        return SystemExit(msg)
    if name == 'KeyError':
        return KeyError(msg[1:-1] if len(msg) > 1 and msg[0] == msg[-1] and msg[0] in '\'"' else msg)
    kinds = dict(ValueError=ValueError, RuntimeError=RuntimeError, OSError=OSError, FileNotFoundError=FileNotFoundError,
                 PermissionError=PermissionError, IndexError=IndexError, TypeError=TypeError, AttributeError=AttributeError,
                 MemoryError=MemoryError)
    return kinds[name](msg) if name in kinds else NativeAcceptError(msg if msg else text)


def native_discard_engine():
    """The closeup_place engine when it carries the discard (capability 'closeup-discard'), else None."""
    return engine_capable('closeup_place', 'closeup-discard')


def native_cancel_engine():
    """The closeup_place engine when it carries the cancel (capability 'closeup-cancel'), else None."""
    return engine_capable('closeup_place', 'closeup-cancel')


def accept_native(cid, labels_done, engine):
    """cmd_accept in C (sheet_strip --closeup-accept, 2026-10-31: closeup_place_accept.inc): the receipt, the waits, the
    writers' scope, the accepting state and accept_locked, with the same files, records and log lines; a failure is kept
    as cmd_accept keeps it (staged, its error, the preview served again). None when the engine does not take this accept
    (decided before accept_locked's first write; the receipt and the accepting state may exist): cmd_accept here takes it
    from the start. A failure raises what cmd_accept raises (its type where it has one, its text)."""
    try:
        tool, tool_error = str(window_tool()), None
    except Exception as e:                               # noqa: BLE001 -- raised where the destination is planned again
        tool, tool_error = None, f'{type(e).__name__}: {e}'
    return command_native(cid, 'accept', engine, labels_done, tool, tool_error)


def command_native(cid, op, engine, labels_done=(), tool=None, tool_error=None):
    """A close-up command in C (sheet_strip --closeup-command, op accept / discard / cancel): None when the engine
    leaves it to Python, else 0; a failure raises what the Python command raises (its type where it has one, its text)."""
    folder = (ACCEPT_JOBS / cid) if ACCEPT_JOBS else OUT / cid / 'accept_native'
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    path, result = folder / f'{stem}.{op}.json', folder / f'{stem}.result.json'
    write_json(path, dict(schema='closeup-accept-job-v1', cid=cid, ws=str(ws()), root=str(ROOT), out=str(OUT),
                          config=str(A.CONFIG), py=str(PY), annotate=str(ANNOTATE), me=str(ME), contexts=str(CONTEXTS),
                          window_tool=tool, window_tool_error=tool_error, labels_done=sorted(labels_done), op=op,
                          result=str(result)))
    proc = subprocess.run([str(engine['path']), '--closeup-command', str(path)], cwd=str(ROOT))
    try:
        res = json.loads(result.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise NativeAcceptError(f'the native accept stopped (exit {proc.returncode}) without a result (job {path})') from None
    if res.get('status') == 'unsupported':
        log(f"{cid}: the native {op} does not take it ({res.get('why')}); done in Python")
        return None
    if res.get('status') != 'accepted':
        raise native_error(res.get('error') or f'NativeAcceptError: exit {proc.returncode} (job {path})')
    return 0


def restore_accept_preview(cid, s):
    """A failed publication keeps the decided preview available for more annotation and a retry."""
    req = H.read(cdir(cid) / 'request.json')
    if not any(se['sheet'] == req['sheet'] for se in A.config().get('sheets', [])):
        return  # Retiring a sheet also retired its previews; failure must not serve them again.
    spec = state(cid).get('accept_preview_spec')
    path = ws() / 'regions' / s.get('preview', '') / 'region.json'
    if spec and path.exists():
        def put(cfg):
            cfg['closeup_previews'] = [p for p in cfg.get('closeup_previews', []) if p['name'] != spec['name']] + [spec]
        edit_config(cid, put)
        artifacts.publish_region(ws(), dict(H.read(path), dir=str(path.parent)))


def accept_locked(cid, s, labels_done):
    """labels_done: strips whose strokes the annotator erased itself (it has them open; the log is its to write)."""
    req = H.read(cdir(cid) / 'request.json')
    W = ws()
    if not any(se['sheet'] == req['sheet'] for se in A.config().get('sheets', [])):
        raise ValueError(f"{req['sheet']}: this sheet is no longer active; the saved acceptance and preview "
                         'are retained. Restore or migrate the sheet before applying this close-up.')
    patch = s['patch']
    if req.get('assembly_import') and not any(p['id'] == cid for p in sheet_entry(A.config(), req['sheet']).get('patches', [])):
        import assembly_components
        assembly_components.require_single_component(req['assembly_import']['sources'], ROOT)
    lines = affected_lines(W, req)
    if req.get('assembly_replacement_sources') is not None:
        # After a partial accept, the configured patch identifies the already
        # started transaction; its normal retry must finish the remaining lines.
        se = sheet_entry(A.config(), req['sheet'])
        if not any(p['id'] == cid for p in se.get('patches', [])):
            from assembly_sources import validate_current
            validate_current(sys.modules[__name__], req)
            from assembly_frames import validate_for_accept
            validate_for_accept(sys.modules[__name__],req,patch)
    if req.get('operation') == 'depth-restore' or req.get('assembly_replacement_sources') is not None:
        check_expanded_destination(W,req,patch)          # their placement is part of what was proven: never moved
    else:                                                # first applied, first placed (2026-10-31)
        patch, move = settle_destination(cid, W, req, patch)
        s['destination_moved'] = move                    # merge_preview_labels moves the close-up's strokes with it
        set_state(cid, destination_moved=move)
    preserve_coordinates = req.get('operation') == 'depth-restore'
    if preserve_coordinates:
        import depth_restoration
        depth_restoration.qualify(cid)
        depth_restoration.check_placement(req,H.read(W/'regions'/req['line']/'region.json'),patch)
        if lines != [req['line']]:
            raise ValueError('An exact depth restoration cannot affect another line')
    drop = set(req['drop_pieces'])
    wait_quiet(cid, 'the accept', req.get('scroll'))     # (a retrain that started since the wait above)
    lab = W / 'labels'
    ours = [ln for ln in lines if ln not in labels_done]
    settle = [lab / f'{ln}{sfx}' for ln in ours for sfx in ('_edits.jsonl', '_ink.png', '_notink.png', '_unsure.png', '_letter.png')]
    if not wait_settled(settle):
        raise SystemExit(f'the label files of {ours} kept changing for 2 min: is a line still open and painted on?')
    if req.get('assembly_replacement_sources') is not None:
        from assembly_pixel_preservation import capture
        capture(sys.modules[__name__], cid, lines, patch, drop)
    saved_path = cdir(cid) / 'before_regions.json'
    saved = {}
    for line in lines:
        info = H.read(W / 'regions' / line / 'region.json')
        saved[line] = artifacts.snapshot_region(W, dict(info, name=line, dir=str(W / 'regions' / line)),
                                                 'Original strip without close-ups', baseline=True)
        write_json(saved_path, saved)
    write_json(cdir(cid) / 'before_regions.json', saved)
    set_state(cid, previous_regions={line: item['region']['name'] for line, item in saved.items()})
    comparison = cdir(cid) / 'comparison.json'
    if comparison.exists():
        review = H.read(comparison)
        if review.get('before') in saved:
            # Its anchors were measured against the then-current strip, which can
            # already contain close-ups. Relabeling them as the original is unsafe.
            review = artifacts.retire_strip_comparison(review, saved[review['before']])
            write_json(comparison, review)
            set_state(cid, comparison=None, comparison_token=None, comparison_error=review['reason'])
    erased = dict(state(cid).get('accept_erased') or {})
    for line in ours:
        if line in erased:
            continue                                  # retry never erases strokes already transferred at publication
        if preserve_coordinates:
            erased[line] = 0
            set_state(cid, accept_erased=erased, original_labels_preserved=True)
            continue
        reg = H.read(W / 'regions' / line / 'region.json')
        rects = removed_rects(reg, patch, drop)
        if line == req['line']:                         # the whole patch (grown past the box), on the line as it is
            px, py = reg['page_box'][:2]
            X0, Y0, X1, Y1 = patch['page_rect']
            rects.append([X0 - px, Y0 - py, X1 - px, min(Y1 - py, int(reg['height']))])
        erased[line] = erase_labels(cid, W, line, rects)
        set_state(cid, accept_erased=erased)

    preview_spec_ = next((p for p in A.config().get('closeup_previews', []) if p['name'] == s['preview']), None)
    if preview_spec_:
        set_state(cid, accept_preview_spec=preview_spec_)
    def put(cfg):
        se = next(s for s in cfg['sheets'] if s['sheet'] == req['sheet'])          # the entry itself, not a copy
        se['patches'] = [p for p in se.get('patches', [])
                         if p['id'] not in {cid, *patch.get('replaces_closeups', [])}] + [patch]
        # Keep the preview served and writable throughout the slow strip update.
    edit_config(cid, put)
    cfg = A.config()
    se = next(x for x in cfg['sheets'] if x['sheet'] == req['sheet'])
    blits, rebuilt = {}, []
    reg0 = H.read(W / 'regions' / req['line'] / 'region.json')
    h_new = A.patched_height(req['line_index'], reg0['page_box'], se.get('patches'))
    w_new = A.patched_width(req['line_index'], reg0['page_box'], se.get('patches'))
    if h_new > int(reg0['height']) or w_new > int(reg0['width']):
        pad_labels(W, req['line'], h_new,w_new)
        log(f"{cid}: {req['line']} grows to {w_new} x {h_new}; its masks padded")
    pre = {line: H.read(W / 'regions' / line / 'region.json') for line in lines}
    for line in lines:
        t = time.time()
        try:
            engine = native_blit_engine(req)
            blits[line] = (blit_native(W, cid, line, patch, drop, se, cfg, engine) if engine is not None
                           else blit_line(W, cid, line, patch, drop, se, cfg))
            log(f'{cid}: {line} blitted ({time.time() - t:.0f}s): {blits[line]}')
        except Exception as e:                           # anything off: the line rebuilt from the sheet instead
            if req.get('assembly_replacement_sources') is not None:
                # Preserve the exact old maps for reviewed assembly imports.
                # A partial pad/blit is retryable; a rebuild/reinference could
                # change unrelated map pixels and invalidate the saved proof.
                raise
            log(f'{cid}: {line} not blitted ({e!r}); rebuilding it')
            rebuilt.append(line)
    redraw, base_fit = [], {}
    if rebuilt:
        # without base maps (2026-10-13): this job holds the workspace on no card, and since the base became TM3R a
        # grown line's map is inferred anew -- twice with its reversed control, on 4 CPU threads, for hours (6981,
        # PHerc0800 line07: every close-up's stage waited behind it). Since 2026-10-31 the line's map is carried over
        # (fit_base_map: its staying fragments' pixels, each close-up's from its checked preview); only a line it
        # cannot carry exactly is inferred anew, on a card (submit_basemap, below), keeping any interim map on screen.
        rc = run_watched(rebuild_argv(rebuilt), OUT / cid / 'annotator_build.log')
        if rc:
            raise SystemExit(f'strip rebuild exit {rc} (see {OUT / cid}/annotator_build.log)')
        for line in rebuilt:
            how = None
            try:
                how, note = carry_base(W, line, pre[line], cfg, se)
            except Exception as e:                       # never fail an accept over its map: retired as before
                note = f'not carried ({e!r})'
            if how is None:
                retire_stale_base(W, line)
            if how != 'exact':
                redraw.append(line)
            base_fit[line] = how or 'retired'
            log(f"{cid}: {line} base map {how or 'retired (the basemap job draws it)'}: {note}")
        for line in rebuilt:                             # the rebuild writes the catalogue, not ft_maps:
            info = H.read(W / 'regions' / line / 'region.json')     # as the blit would leave them, at the new size
            pf = next((f for f in info['fragments'] if f.get('closeup') == cid), None)
            gone = removed_rects(pre[line], patch, drop)
            log(f"{cid}: {line} ft_maps: {fit_rebuilt_ft_maps(W, line, info, cid, pf, patch, gone)}")
    # Only this short final handoff stops preview painting. Each native editor holds a shared lease until its
    # asynchronous label writer has saved and closed; our exclusive lock cannot overtake its last stroke.
    set_state(cid, accept_finalize=uuid.uuid4().hex)
    report(text='Strip ready; saving the accepted preview annotations')
    with locked(cdir(cid) / 'preview.labels.lock', timeout=7200):
        carried_in = merge_preview_labels(cid, W, s, req, (h_new,w_new))
        def remove_preview(cfg):
            cfg['closeup_previews'] = [p for p in cfg.get('closeup_previews', []) if p['preview']['id'] != cid]
        edit_config(cid, remove_preview)
        with open(OUT / cid / 'annotator_build.log', 'ab') as lf:
            subprocess.run([str(PY), '-u', str(ANNOTATE), 'workspace', '--only', *lines], cwd=str(ROOT), stdout=lf,
                           stderr=subprocess.STDOUT, check=True)
        kept = keep_preview_labels(cid, W, s.get('preview'))
        archive_preview(cid, s)
        set_state(cid, state='accepted', lines=lines, erased_px=erased, labels_done=sorted(labels_done), blitted=sorted(blits),
                  rebuilt=rebuilt, base_fit=base_fit, basemap_lines=redraw, preview_strokes_carried=carried_in,
                  preview_label_files=kept, applied_utc=H.now(), accept_finalize=None, error=None)
    log(f'{cid}: ACCEPTED -- {lines} (blitted {sorted(blits)}, rebuilt {rebuilt}, base maps {base_fit}); '
        f'labelled px erased {erased}')
    if redraw:
        try:
            set_state(cid, basemap_job=submit_basemap(cid, redraw))
        except Exception as e:                           # the accept stands; the maps are one command away
            set_state(cid, basemap_error=f'{e!r}'[:500])
            log(f'{cid}: base maps of {redraw} NOT queued ({e!r}); run: closeup_splice.py basemap {cid}')
    return 0


def best_quality_raster(cfg, se, info):
    """The sheet's published best-quality ink raster (its '.closeups.json' sidecar holds each close-up's ink window)."""
    cs = A.sheet_cfg(cfg, se)
    return ROOT / cs['ink_outs'] / f"{info['sheet']}_{A.pub_label(cs)}_bestquality_ink.tif"


def carry_base(W, line, before, cfg, se, prev_dir=None):
    """fit_base_map with this workspace's base checkpoint for the line's scroll and its sheet's ink raster."""
    sha = A.base_spec(A.region_scroll(before), cfg)['sha256']
    return fit_base_map(W, line, before, sha, prev_dir=prev_dir, ink_raster=best_quality_raster(cfg, se, before))


def rebuild_argv(lines):
    """An accept's strip rebuild: packs, catalogue, workspace and label migration, no base maps (submit_basemap)."""
    return [str(PY), '-u', str(ANNOTATE), 'build', '--no-maps', '--no-migrate-labels', '--only', *lines]


def retire_stale_base(W, line):
    """A rebuilt line's base map, made at its old size, moved to superseded_base/ (readerv2_annotate.retire_base, whoever
    made it: no map of the old size fits the new pack); the basemap job makes the new one. Returns the moved files."""
    d = W / 'regions' / line
    info = H.read(d / 'region.json')
    moved = A.retire_base(d, info, '')
    if moved:
        write_json(d / 'region.json', info)
        log(f'{line}: its base map of the old size retired ({", ".join(moved)}); the basemap job makes it anew')
    return moved


def basemap_spec(cid, lines):
    """The job that makes the base maps (and reversed controls) of the lines an accept rebuilt, on any free card."""
    return dict(name=f"[close-up {cid}] basemap: {', '.join(lines)}", owner='annotator',
                argv=[str(PY), '-u', str(ME), 'basemap', cid], cwd=str(ROOT), mem_cap=False, priority=9, after=[],
                # no 'closeup' tag: annotator.exe names a job by its last step tag, and would show the accepted
                # close-up as "now: closeup running"
                tags=[cid, 'basemap'], env={},
                # one thread: the inference is the card's (lead_intake: a basemaps job used 0.10 cores, job 6047)
                resources=dict(mem_gb=32, threads=1, gpu='any', slots=[]),
                submit_key=f'annotator:closeup:{cid}:basemap')


def submit_basemap(cid, lines):
    return post(basemap_spec(cid, lines))['id']


def basemap_lines(s):
    """The lines a close-up's basemap job infers: those its accept could not carry exactly (basemap_lines, 2026-10-31);
    every line it rebuilt, for an accept before then."""
    return list(s['basemap_lines'] if 'basemap_lines' in s else (s.get('rebuilt') or []))


def basemap_infos(W, lines):
    """The region records cmd_basemap hands base_maps, with the carried-map record: retire_base reads it to keep an
    interim map on display until the inference that replaces it has finished."""
    return [H.read(W / 'regions' / ln / 'region.json') for ln in lines if (W / 'regions' / ln / 'region.json').exists()]


def cmd_basemap(cid):
    """basemap <id>: the base maps of the lines its accept rebuilt, on this job's card; only those line writers,
    as the accept (readerv2_annotate's `basemaps` would first retire every region's map that another
    checkpoint made)."""
    lines = basemap_lines(state(cid))
    W = ws()
    def infer():
        infos = basemap_infos(W, lines)
        if infos:
            A.base_maps(W, infos)
        set_state(cid, basemap_done_utc=H.now())
        log(f"{cid}: base maps made for {[i['name'] for i in infos]}")
        return 0
    import closeup_preview_maps
    return closeup_preview_maps.with_writer(sys.modules[__name__], 'basemap', cid, infer)


def cmd_carry_base(line, prev_dir):
    """carry-base <line> --from <region dir>: fit_base_map for a line that an accept before 2026-10-31 left without a
    base map (retired, its basemap job still queued): <region dir> holds the map and the region.json it was made for --
    the line's baseline snapshot (region_history/.../region of a close-up's before_regions.json). A line that has a
    base map again is left alone; a busy line's writer is waited for 30 s."""
    W = ws()
    cfg = A.config()
    before = H.read(Path(prev_dir) / 'region.json')
    info = H.read(W / 'regions' / line / 'region.json')
    se = sheet_entry(cfg, info['sheet'])
    with writers.scope(sys.modules[__name__], [line], wait_s=30):
        if list((W / 'regions' / line / 'ft_maps').glob('*_k+00_base_*.tif')):
            log(f'{line}: it has a base map; nothing carried')
            return 0
        how, note = carry_base(W, line, before, cfg, se, prev_dir=prev_dir)
    log(f"{line}: base map {how or 'NOT carried'} from {prev_dir}: {note}")
    return 0 if how else 1


def i_dir(infos):
    """(selftest helper) the dir base_maps reads for the first region."""
    return infos[0].get('dir') if infos else None


def ct_base(cid, W=None):
    """The close-up's CT draft region (state draft_preview: <cid>_ct, published at the preview step before any ink) gets
    its base map with the configured base, like every line (2026-10-16, user: "they should have base ink ... in particular
    because no fine tuning is done yet").  Resumable: readerv2_annotate.base_maps keeps a map this base already made.
    The caller holds the preview writer and a card. Returns the region name, or None when it has no draft."""
    W = W or ws()
    name = state(cid).get('draft_preview')
    if not name:
        return None
    regs = {r['name']: r for r in H.read(W / 'workspace.json').get('regions', [])}
    if name not in regs:
        return None                                      # not served (an archived draft)
    d = Path(regs[name]['dir'])
    d = d if d.is_absolute() else W / d
    info = H.read(d / 'region.json')
    info.setdefault('dir', str(d))
    A.base_maps(W, [info], reverse=False)
    return name


def cmd_ctbase(*cids):
    """ctbase <id> [<id> ...]: the CT drafts' base maps, holding only each close-up's writer on this job's card."""
    done = []
    for cid in cids:
        with writers.map_scope(sys.modules[__name__], 'preview-maps', cid):
            name = ct_base(cid)
        if name:
            done.append(name)
            log(f'{cid}: CT draft {name} has its base map')
    log(f'ctbase: {len(done)} of {len(cids)} CT drafts have their base maps')
    return 0


def cmd_discard(cid):
    eng = native_discard_engine()
    if eng is not None and command_native(cid, 'discard', eng) is not None:
        return 0                                         # in C (sheet_strip --closeup-command, op discard)
    if (cdir(cid) / 'accept.json').exists():
        raise SystemExit(f"{cid}: the decision is taken")
    with writers.scope(sys.modules[__name__], writers.preview_regions(sys.modules[__name__], cid), [cid]):
        with locked(cdir(cid) / 'decision.lock'):
            s = state(cid)
            if (cdir(cid) / 'accept.json').exists() or s.get('state') in ('accepting', 'accepted'):
                raise SystemExit(f"{cid}: the decision is taken")
            if s.get('state') == 'discarded':
                return 0
            # A failed worker cancellation or workspace refresh can be retried without changing the decision.
            if s.get('state') != 'discarding':
                set_state(cid, state='discarding', discarding_utc=H.now(), cancel_requested=True)
        cancel_closeup_jobs(cid)
        return discard_locked(cid, s)


def discard_locked(cid, s):
    def put(cfg):
        cfg['closeup_previews'] = [p for p in cfg.get('closeup_previews', []) if p['preview']['id'] != cid]
    edit_config(cid, put)
    with open(OUT / cid / 'annotator_build.log', 'ab') as lf:
        subprocess.run([str(PY), '-u', str(ANNOTATE), 'workspace', '--only'], cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT,
                       check=True)
    archive_preview(cid, s)
    kept = keep_preview_labels(cid, ws(), s.get('preview'))          # strokes painted on it: kept aside, not merged
    set_state(cid, state='discarded', discarded_utc=H.now(), preview_label_files=kept)
    log(f'{cid}: discarded')
    return 0


# ----------------------------------------------------------------------------------------------- restore-pieces
def replay_edits(edits, shape):
    """LP.replay over a list of records: class (0 none, 1 ink, 2 not ink, 3 unsure) and painted depth per crop px;
    exact-run records (radius 0) set their runs directly (runs_mask's rule) instead of a full-size mask each."""
    cls = np.zeros(shape, np.uint8)
    dep = np.zeros(shape, np.int16)
    for e in edits:
        if float(e['radius']) <= 0 and not e.get('turns'):
            q = np.asarray(e['pts'], np.int64).reshape(-1, 2, 2)
            if (q[:, 0, 1] != q[:, 1, 1]).any() or (q[:, 1, 0] < q[:, 0, 0]).any():
                raise ValueError('a pixel run must stay on one row and run left to right')
            c = 0 if e.get('erase') else LP.CLASSES[e['cls']]
            k = 0 if e.get('erase') else LP.F.painted_depth(e.get('view', {}))
            for (x0, y), (x1, _) in q:
                if 0 <= y < shape[0]:
                    a, b = max(0, int(x0)), min(shape[1], int(x1) + 1)
                    cls[y, a:b] = c
                    if c:
                        dep[y, a:b] = k
            continue
        m = LP.raster(e['pts'], e['radius'], shape, e.get('turns'))
        if e.get('erase'):
            cls[m] = 0
            continue
        cls[m] = LP.CLASSES[e['cls']]
        dep[m] = LP.F.painted_depth(e.get('view', {}))
    return cls, dep


def trim_cut(rect, frs, keep, lost):
    """The column that splits a patch between the pieces its close-up carries (keep) and those it does not (lost), by
    their crops on the line inside the patch rect [x0, y0, x1, y1]: ('right', X) keeps [x0, X), ('left', X) keeps
    [X, x1); None when no single column does (the pieces interleave) or a side is empty."""
    x0, _, x1, _ = rect

    def span(ps):
        cs = [f['crop'] for f in frs if not f.get('closeup') and int(f['piece']) in ps and f['crop'][0] < x1
              and f['crop'][2] > x0]
        return (min(c[0] for c in cs), max(c[2] for c in cs)) if cs else None
    k, lo = span(set(keep)), span(set(lost))
    if k is None or lo is None:
        return None
    if k[1] <= lo[0] and x0 < lo[0] < x1:
        return 'right', int(lo[0])
    if lo[1] <= k[0] and x0 < lo[1] < x1:
        return 'left', int(lo[1])
    return None


def trimmed_patch(patch, req, side, X):
    """The patch and request cut at line column X (1:1: page rect, source and window move together)."""
    rx0, ry0, rx1, ry1 = req['rect']
    px0, py0, px1, py1 = patch['page_rect']
    su0, sv0, su1, sv1 = patch['source']
    wx0, wy0, wx1, wy1 = patch['window_canvas']
    if side == 'right':
        w = X - rx0
        return (dict(patch, page_rect=[px0, py0, px0 + w, py1], source=[su0, sv0, su0 + w, sv1],
                     window_canvas=[wx0, wy0, wx0 + w, wy1]), dict(req, rect=[rx0, ry0, X, ry1]))
    d = X - rx0
    return (dict(patch, page_rect=[px0 + d, py0, px1, py1], source=[su0 + d, sv0, su1, sv1],
                 window_canvas=[wx0 + d, wy0, wx1, wy1]), dict(req, rect=[X, ry0, rx1, ry1]))


def stale_strokes(edits, cid, accepted_utc):
    """The indices of the strokes painted in the annotator on a line between the accept's erase of close-up cid and
    the accept's end (2026-10-09: the line was open on its old papyrus while it was rewritten)."""
    start = next((i for i, e in enumerate(edits) if e.get('erase') and (e.get('view') or {}).get('closeup') == cid), None)
    if start is None:
        return []
    return [i for i, e in enumerate(edits[start + 1:], start + 1)
            if not e.get('erase') and (e.get('view') or {}).get('tool') == 'annotator.exe' and e.get('t', '') < accepted_utc]


def label_plan(now, base, bef, restore_rects, patch_rect):
    """The labels a restore leaves on a line: now (class, depth) as replayed; in the kept patch rect [x0, y0, x1, y1]
    the replay without the stale strokes (base); in the restored pieces' crops, the labels from before the accept
    where nothing is labelled now (the user's later strokes win). Returns (class, depth, restored px by class, erased
    px by class)."""
    cls, dep = now[0].copy(), now[1].copy()
    if patch_rect is not None and base is not None:
        x0, y0, x1, y1 = patch_rect
        cls[y0:y1, x0:x1], dep[y0:y1, x0:x1] = base[0][y0:y1, x0:x1], base[1][y0:y1, x0:x1]
    erased = {c: int(((now[0] == code) & (cls == 0)).sum()) for c, code in LP.CLASSES.items()}
    restored = {c: 0 for c in LP.CLASSES}
    for x0, y0, x1, y1 in restore_rects:
        sl = (slice(y0, y1), slice(x0, x1))
        m = (cls[sl] == 0) & (bef[0][sl] > 0)
        cls[sl][m], dep[sl][m] = bef[0][sl][m], bef[1][sl][m]
        for c, code in LP.CLASSES.items():
            restored[c] += int((bef[0][sl][m] == code).sum())
    return cls, dep, restored, erased


def plan_records(cid, line, now_cls, cls, dep, what):
    """Exact-run records that turn the replayed labels now_cls into cls (depth dep): one erase record, one paint record
    per (class, painted depth); runs of the changed box only."""
    ch = cls != now_cls
    if not ch.any():
        return []
    ys, xs = np.nonzero(ch)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    sub_ch, sub_c, sub_d = ch[y0:y1, x0:x1], cls[y0:y1, x0:x1], dep[y0:y1, x0:x1]
    t = datetime.datetime.now(datetime.timezone.utc).isoformat()

    def runs(m):
        return [[int(x) + x0, int(y) + y0] for x, y in LP.runs_of(m)]
    view = dict(region=line, tool='scripts/first_letters/closeup_splice.py', closeup=cid, restore=what)
    out = []
    er = sub_ch & (sub_c == 0)
    if er.any():
        out.append(dict(t=t, cls='ink', erase=True, radius=0, pts=runs(er), view=view))
    for c, code in LP.CLASSES.items():
        for k in np.unique(sub_d[sub_ch & (sub_c == code)]):
            m = sub_ch & (sub_c == code) & (sub_d == k)
            out.append(dict(t=t, cls=c, erase=False, radius=0, pts=runs(m), view=dict(view, f='raw', k=int(k))))
    return out


def cmd_restore_pieces(cid, erase_stale=False):
    """An accepted close-up that does not carry every piece it took off the strip goes back to the pieces it carries
    (user 2026-10-09, cu20261009T081307Z, a box of pieces 1966 + 1968 whose close-up held 1966 alone: "Restore piece
    1968"): the patch cut at the column between them (1:1; the appended window stays), the others back on the strip
    with the strokes the accept erased on them where nothing is painted now (from labels/closeups/<id>/before/), the
    strips rebuilt, and the newest fine-tune mapped again on the restored papyrus (remap-ft, a GPU job). erase_stale
    (user: "Erase them"): the strokes painted on the line between the accept's erase and its end -- on the old
    papyrus -- that fall on the kept patch are erased; those on the restored pieces are kept (drawn on them).
    The close-up reads 'accepting' meanwhile, so the annotator holds painting on its lines and reloads them after."""
    W = ws()
    with Lock(ws_lock(), wait_s=7200):
        s = state(cid)
        if s.get('state') != 'accepted':
            raise SystemExit(f"{cid} is {s.get('state')}: only an accepted close-up is restored")
        req = H.read(cdir(cid) / 'request.json')
        patch = s['patch']
        cfg = A.config()
        se = sheet_entry(cfg, req['sheet'])
        cs = A.sheet_cfg(cfg, se)
        ledger = A.sheet_input(cs, req, 'strip_ledger')
        shares = carried_now(cid, s, req, ledger)
        drop = set(req['drop_pieces'])
        lost = sorted(int(p) for p, q in shares.items() if int(p) in drop and q['carried'] < CARRY_MIN)
        log(f'{cid}: carried at its window: {shares}; leaving the strip without being carried: {lost}')
        if not lost:
            log(f'{cid}: every piece it took off the strip is carried: nothing to restore')
            return 0
        keep = sorted(drop - set(lost))
        frs0 = A.line_fragments(ledger, req['page_box'], req['line_index'])
        cut = trim_cut(req['rect'], frs0, keep, lost)
        if cut is None:
            raise SystemExit(f'{cid}: pieces {lost} and {keep} interleave in the box: no single column cuts the patch')
        side, X = cut
        patch2, req2 = trimmed_patch(patch, req, side, X)
        patch2['drop_pieces'] = keep
        rec = dict(utc=H.now(), restored_pieces=lost, cut=[side, X], carried=shares,
                   before=dict(rect=req['rect'], page_rect=patch['page_rect'], source=patch['source'],
                               window_canvas=patch['window_canvas'], drop_pieces=req['drop_pieces']),
                   rule='closeup_splice.py restore-pieces: the patch cut to the pieces its close-up carries')
        patch2['restored'] = rec
        req2.update(drop_pieces=keep, rect_requested=req.get('rect_requested', req['rect']),
                    drop_pieces_requested=req.get('drop_pieces_requested', req['drop_pieces']))
        # the lines holding a restored piece (the box's line, and any other line of the sheet with it)
        lines = {}
        for r in H.read(W / 'workspace.json')['regions']:
            if r.get('preview') or r.get('sheet') != req['sheet']:
                continue
            info = H.read(W / r['dir'] / 'region.json')
            if info.get('line') is None or info.get('page_box') is None:
                continue
            frs = A.line_fragments(ledger, info['page_box'], info['line'])
            rects = [f['crop'] for f in frs if not f.get('closeup') and int(f['piece']) in set(lost)]
            if rects or r['name'] == req['line']:
                lines[r['name']] = dict(rects=rects, shape=(int(info['height']), int(info['width'])))
        run, _ = newest_run(req['scroll'])
        set_state(cid, state='accepting', restoring_utc=H.now())       # the annotator: painting off, reload after
        try:
            wait_quiet(cid, 'the restore', req.get('scroll'))
            lab = W / 'labels'
            if not wait_settled([lab / f'{ln}{sfx}' for ln in lines for sfx in ('_edits.jsonl', '_ink.png', '_notink.png', '_unsure.png', '_letter.png')]):
                raise SystemExit(f'the label files of {sorted(lines)} kept changing for 2 min: is a line open and painted on?')
            labels = {}
            for line, L in lines.items():
                log_p = lab / f'{line}_edits.jsonl'
                edits = [json.loads(x) for x in log_p.read_text(encoding='utf-8').splitlines() if x] if log_p.exists() else []
                bp = lab / 'closeups' / cid / 'before' / f'{line}_edits.jsonl'
                bef_edits = [json.loads(x) for x in bp.read_text(encoding='utf-8').splitlines() if x] if bp.exists() else []
                now = replay_edits(edits, L['shape'])
                base, prect, stale = None, None, []
                if line == req['line'] and erase_stale:
                    stale = stale_strokes(edits, cid, s['accepted_utc'])
                    base = replay_edits([e for i, e in enumerate(edits) if i not in set(stale)], L['shape'])
                    px, py = H.read(W / 'regions' / line / 'region.json')['page_box'][:2]
                    a0, b0, a1, b1 = patch2['page_rect']
                    prect = [a0 - px, max(0, b0 - py), a1 - px, min(L['shape'][0], b1 - py)]
                bef = replay_edits(bef_edits, L['shape'])
                cls, dep, restored, erased = label_plan(now, base, bef, L['rects'], prect)
                recs = plan_records(cid, line, now[0], cls, dep, 'restore-pieces')
                labels[line] = dict(stale_strokes=len(stale), restored_px=restored, erased_px=erased, records=len(recs))
                log(f'{cid}: {line}: {len(stale)} strokes painted during the accept, their px on the kept patch '
                    f'{prect} erased: {erased}; restored px {restored} on {L["rects"]}; {len(recs)} records')
                if not recs:
                    continue
                back = lab / 'closeups' / cid / 'before_restore'
                back.mkdir(parents=True, exist_ok=True)
                for f in [f'{line}_edits.jsonl'] + [f'{line}_{c}.png' for c in LP.CLASSES]:
                    if (lab / f).exists():
                        shutil.copy2(lab / f, back / f)
                with open(log_p, 'a', encoding='utf-8') as fh:
                    for r_ in recs:
                        fh.write(json.dumps(r_) + '\n')
                after, _, _ = LP.replay(lab, line, L['shape'])
                if not np.array_equal(after, cls):
                    raise SystemExit(f'{line}: the replayed log differs from the plan on {int((after != cls).sum())} px '
                                     f'(old files in {back})')
                LP.masks_png(lab, line, after)

            def put(cfg_):
                se_ = next(x for x in cfg_['sheets'] if x['sheet'] == req['sheet'])
                se_['patches'] = [patch2 if p['id'] == cid else p for p in se_.get('patches', [])]
            edit_config(cid, put)                         # a failed rebuild leaves request and state as they were:
            rc = run_watched([PY, '-u', ANNOTATE, 'build', '--only', *sorted(lines)],     # a second run plans the
                             OUT / cid / 'annotator_build.log')                          # same cut again
            if rc:
                raise SystemExit(f'strip rebuild exit {rc} (see {OUT / cid}/annotator_build.log)')
            write_json(cdir(cid) / 'request.json', req2)
            for line in lines:                            # the rebuild may grow a line: its maps and label masks at its
                fit_ft_maps(W, line)                      # size (2026-10-09: line10's masks stayed 3142 rows on a 3268-row
                pad_labels(W, line, int(H.read(W / 'regions' / line / 'region.json')['height']))   # line: no painting)
        except BaseException as e:
            set_state(cid, state='accepted', error=f'restore failed: {e}'[:500])
            raise
        restored = dict(rec, lines={ln: L['rects'] for ln, L in lines.items()}, labels=labels, ft_run=run)
        set_state(cid, state='accepted', patch=patch2, drop_pieces=keep, rect=req2['rect'], window=patch2['window_canvas'],
                  restored=restored, error=None, restored_utc=H.now())
    log(f'{cid}: RESTORED pieces {lost} (patch cut {side} of column {X}; drop {keep}); labels {labels}')
    if run and any(L['rects'] for L in lines.values()):
        j = post(dict(name=f"[close-up {cid}] {run} mapped again on the restored pieces {lost}", owner='annotator',
                      argv=[str(PY), '-u', str(ME), 'remap-ft', cid], cwd=str(ROOT), mem_cap=False, priority=9,
                      after=[], tags=['closeup', cid, 'remap-ft'], env={'RV2A_GPU_FRACTION': '0'},
                      resources=dict(mem_gb=24, threads=INK_RES['threads'], gpu='any', slots=[]),
                      submit_key=f'annotator:closeup:{cid}:remap-ft:{run}:{X}'))['id']
        set_state(cid, restored=dict(restored, remap_job=j))
        log(f'{cid}: {run} map of the restored papyrus: orchestrator job {j}')
    try:
        signal_audit(cid)
    except Exception as e:                               # the audit's own failure never undoes a restore
        log(f'{cid}: the signal audit did not run: {e!r}')
    return 0


def carried_now(cid, s, req, ledger):
    """Recheck accepted coverage using its stored placement policy and original fragments.

    Physical placements must stay inside the retained crop; older translations
    keep their original offset check. Returns {piece: dict(samples, carried)}.
    """
    W = ws()
    frs = (req.get('source_region') or {}).get('fragments') or A.line_fragments(ledger, req['page_box'], req['line_index'])
    x0, y0, x1, y1 = req['rect']
    ys, xs = np.mgrid[y0 + SAMPLE_PX // 2:y1:SAMPLE_PX, x0 + SAMPLE_PX // 2:x1:SAMPLE_PX]
    ys, xs = ys.ravel(), xs.ravel()
    u, v, pc = crop_to_sheet(frs, xs, ys, pieces=True)
    k = u >= 0
    sheet = LP.Sheet(W, req['sheet'])
    P, n = sheet.cells(v[k], sheet.node_col(u[k]))
    g = np.isfinite(P).all(1) & np.isfinite(n).all(1)
    xs, ys, pc, P, n = xs[k][g], ys[k][g], pc[k][g], P[g], n[g]
    X, ok = closeup_grid(cid, patch_turn(s.get('patch')))
    patch = s.get('patch') or {}
    if (patch.get('fit') or s.get('fit') or {}).get('coverage') == 'physical' or patch.get('whole_region'):
        rr, _, _, _ = physical_matches(W, X, ok, P, n, patch['window_canvas'])
        return carried(pc, rr >= 0)
    rr, cc, Pc, _ = closeup_cells(X, ok)
    d, i = cKDTree(Pc).query(P, distance_upper_bound=MATCH_VOX, workers=8)
    hit = np.isfinite(d)
    near = np.zeros(len(P), bool)
    near[hit] = np.hypot(cc[i[hit]] - xs[hit] - s['fit']['dx'], rr[i[hit]] - ys[hit] - s['fit']['dy']) <= CARRY_PX
    return carried(pc, near)


def cmd_remap_ft(cid):
    """The restored pieces' papyrus in the newest fine-tune's map of each line (restore-pieces): predicted on their
    crops as that run's maps step predicts a line (bad pixels zeroed in and out) and written into its map there; the
    rest of the map as the run left it. A GPU job."""
    import torch
    W = ws()
    rs = state(cid).get('restored') or {}
    run = rs.get('ft_run')
    req = H.read(cdir(cid) / 'request.json')
    mp = W / 'finetune' / str(run) / req['scroll'] / 'fold_all' / 'model.pth'
    if not run or not mp.exists():
        raise SystemExit(f'{cid}: no fine-tune model to map with ({run})')
    dev = A.gpu()
    model, _, _ = A.F.load_model(mp, dev)
    model.eval()
    done = {}
    for line, rects in (rs.get('lines') or {}).items():
        d = W / 'regions' / line
        path = d / 'ft_maps' / f"{line}_k+00_ftall-{run}_{A.MAP_TAG}.tif"
        if not rects or not path.exists():
            continue
        with writers.scope(sys.modules[__name__], [line], [cid]):
            fit_ft_maps(W, line)
            info = H.read(d / 'region.json')
            valid = np.asarray(Image.open(d / 'valid.png')) > 0
            vol, valid, nbad = A.bad_for_inference(ws() / 'labels', info, A.open_volume(info), valid)
            prob = tifffile.imread(path).astype(np.float32) / 255.0
            t0 = time.time()
            with torch.no_grad():
                for x0, y0, x1, y1 in rects:
                    prob[y0:y1, x0:x1] = A.predict_crop(model, vol, info['fragments'], [x0, y0, x1, y1], dev)
            A.write_map(path, prob, valid)
        done[line] = dict(rects=rects, seconds=round(time.time() - t0, 1), bad_px=nbad)
        log(f'{cid}: {path.name}: {rects} mapped with {run} ({time.time() - t0:.0f}s)')
    set_state(cid, restored=dict(rs, remapped=done, remapped_utc=H.now()))
    return 0


def cmd_regrow(lines):
    """Lines an accept left at their old height (2026-10-09: blit_line clipped a growing patch to the old page box, so
    lines 08, 09 and 11 lost their close-ups' bottom rows) rebuilt at their patched height, and each line's ft_maps
    fitted: padded to its size, and the map of every packed close-up's fine-tune (ft_run) filled in its patch at full
    height. The line keeps its coordinates (rows are added below), so strokes stay where they were painted."""
    W = ws()
    cfg = A.config()
    force = '--force' in lines
    lines = [ln for ln in lines if ln != '--force']
    with writers.scope(sys.modules[__name__], lines):
        grow, foreign = [], {}
        for line in lines:
            info = H.read(W / 'regions' / line / 'region.json')
            se = sheet_entry(cfg, info['sheet'])
            h_new = A.patched_height(info['line'], info['page_box'], se.get('patches'))
            # another line's close-up shown here (before apply_patches kept patches on their own line, 2026-10-09):
            # its rows of this line's maps held that close-up's predictions -- cleared, the next maps step fills them
            foreign[line] = [f['crop'] for f in info['fragments'] if f.get('closeup')
                             and (W / 'closeups' / f['closeup'] / 'state.json').exists()
                             and state(f['closeup']).get('line') != line]
            if h_new > int(info['height']) or force:
                grow.append(line)
                log(f"{line}: {info['height']} rows (its close-ups need {h_new}); other lines' close-ups shown here "
                    f"{foreign[line]}: rebuilt")
        if grow:
            while busy_annotator_jobs():                  # not under a retrain's maps step
                log(f'regrow waits for running annotator jobs {busy_annotator_jobs()}')
                time.sleep(30)
            log_p = OUT / 'regrow_build.log'
            rc = run_watched([PY, '-u', ANNOTATE, 'build', '--only', *grow], log_p)
            if rc:
                raise SystemExit(f'strip rebuild exit {rc} (see {log_p})')
        out = {}
        for line in lines:
            info = H.read(W / 'regions' / line / 'region.json')
            pad_labels(W, line, int(info['height']))     # the label masks at the line's size (the annotator refuses else)
            out[line] = dict(height=int(info['height']), rebuilt=line in grow, foreign_cleared=foreign.get(line, []),
                             ft_maps=fit_ft_maps(W, line, foreign.get(line, []) if line in grow else (),
                                                 patch_fills(W, info)))
            log(f'{line}: {out[line]}')
    print(json.dumps(out), flush=True)
    return 0


def cmd_reink_all():
    """Every close-up past its ink step and not yet accepted or discarded, inked again with the newest fine-tune and
    staged again (user 2026-10-09: "make sure also when we close-up a region ... we also re-ink it with the current
    model"): an ink job (any free card) and a stage job after it, on the orchestrator."""
    d = ws() / 'closeups'
    out = {}
    for sp in sorted(d.glob('cu*/state.json')) if d.exists() else []:
        s = H.read(sp)
        cid = s.get('id')
        if not (s.get('state') == 'staged' or (s.get('state') == 'failed' and s.get('failed_step') == 'stage')):
            continue
        req = H.read(cdir(cid) / 'request.json')
        run, _ = newest_run(req['scroll'])
        if not run or s.get('ft_run') == run:
            continue
        jobs, after = {}, []
        for step, res, env in (('ink', dict(INK_RES), {'RV2A_GPU_FRACTION': '0'}),
                               ('stage', dict(STAGE_RES), {})):
            jobs[step] = post(dict(name=f"[close-up {cid}] {step} again: the newest fine-tune {run} ({req['line']})",
                                   owner='annotator', argv=[str(PY), '-u', str(ME), step, cid], cwd=str(ROOT), mem_cap=False,
                                   priority=9, after=after, tags=['closeup', cid, step], env=env,
                                   resources=ink_resources(step, dict(res, slots=[])),
                                   submit_key=f'annotator:closeup:{cid}:{step}:reink-{run}'))['id']
            after = [jobs[step]]
        out[cid] = dict(run=run, jobs=jobs)
        log(f"{cid}: re-ink with {run} queued: {jobs}")
    print(json.dumps(out), flush=True)
    return 0


def cmd_keep_current(hours=12.0):
    """Every 5 min for `hours`: staged close-ups re-inked when a newer fine-tune is ready (reink-all), so a preview
    never shows an older fine-tune than the newest (user 2026-10-09: "latest fine-tune will of course be changing as we
    go; don't relabel with an old fine-tune!"). Accepted strips take each retrain's own maps."""
    end = time.time() + float(hours) * 3600
    while time.time() < end:
        try:
            cmd_reink_all()
        except Exception as e:                            # a busy orchestrator or a half-written state: next round
            log(f'keep-current: {e!r}')
        time.sleep(300)
    return 0


def cmd_status():
    d = ws() / 'closeups'
    for p in sorted(d.glob('cu*/state.json')) if d.exists() else []:
        s = H.read(p)
        print(f"{s['id']}: {s.get('state')} | {s.get('line')} {s.get('rect')} | drop {s.get('drop_pieces')} | "
              f"preview {s.get('preview')} | fit {s.get('fit')}")
    return 0


# ------------------------------------------------------------------------------------------------------ improve
# User 2026-10-09: "I would like here is a 'improve' mode - which would basically be 'go grab the components in this
# box; we think there's something interesting/legit here and run a close-up style repacking/optimization/churn on this
# forever to improve it' workload; then replace the component." -- answers: the score is GEOMETRY ONLY (connected
# papyrus, tears, stretch; the ink map is never scored: no hallucination lever), and a FIXED TIME BUDGET.
IMPROVE_MIN_GAIN = 0.01     # a round replaces the best when it shows this share more good papyrus (below: noise)
IMPROVE_STRIDE = 2          # the score reads every IMPROVE_STRIDE-th cell each way (the same for every round)
IMPROVE_ROUND_S = 1500      # a round that would not finish before the budget's end is not started (a close-up + render)
IMPROVE_THREADS = 16        # an improve job's threads (the close-up and the render: OpenMP)
ADOPT_DEFAULTS = dict(rms_px=1.5, normal_deg=20.0, agree_frac=0.9, min_extent_px=24.0, rounds=4)   # CLOSEUP_ADOPT_*


def improve_move(k):
    """Round k's move (k >= 1), cycling; later cycles go further (level). Geometry levers of ink_closeup only:
      passes  more completion passes from the best surface (the adoption gates as they are);
      relax   completion passes from the best with the adoption gates eased (never the 3 vox conflict gate: it keeps
              the neighbouring wraps, >= 7 vox away, out);
      grow    a fresh close-up with a wider margin about the box;
      pool    a fresh close-up whose adoption pool also holds the sheet's other assemblies (context 'pool_extra');
      seed    a fresh close-up from a wider seed rect."""
    cycle = ('passes', 'relax', 'grow', 'pool', 'seed')
    return cycle[(k - 1) % len(cycle)], (k - 1) // len(cycle) + 1


def relaxed_adopt(level):
    """The eased adoption gates of a relax round (level 1, 2, ...)."""
    d = ADOPT_DEFAULTS
    return dict(rms_px=round(d['rms_px'] * (1 + 0.33 * level), 3), normal_deg=d['normal_deg'] + 5.0 * level,
                agree_frac=round(max(0.6, d['agree_frac'] - 0.05 * level), 3),
                min_extent_px=max(8.0, d['min_extent_px'] - 8.0 * level), rounds=d['rounds'] + 2 * level)


def improve_score(cid, req, reg, X, ok):
    """GEOMETRY ONLY: a round's close-up placed on the box as the stage places it (turned when its grid runs against
    the strip's), the pieces leaving the strip carried (else it scores nothing), and its GOOD papyrus in the window
    (grown to the close-up's height): valid cells whose principal stretches stay within SQUEEZE either way -- a tear
    or a squeeze counts nothing -- every IMPROVE_STRIDE-th cell, in px. The ink map is never read."""
    W = ws()
    try:
        support = []
        win, fit = place_request(cid, req, reg, X, ok, support=support)
    except (SystemExit, ValueError) as e:
        return dict(score=0, refused=str(e)[:200])
    o = fit.get('orient')
    rot, why = canvas_turn(o, fit.get('relation'))
    if why:
        return dict(score=0, refused=why)
    if rot is not None:
        X, ok = turn_grid(X, rot), turn_grid(ok, rot)
        support.clear()
        try:
            win, fit = place_request(cid, req, reg, X, ok, support=support,rotated=True)
        except (SystemExit, ValueError) as e:
            return dict(score=0, refused=str(e)[:200])
        o2 = fit.get('orient')
        if rot != 'rot180' and not (o2 and o2[0] > 0.5 and o2[1] > 0.5):
            return dict(score=0, refused=f'mirrored against the strip ({o}); reflecting it ({rot}) gives {o2}')
    lost, hidden = uncarried(fit, set(req['drop_pieces']))
    if lost:
        return dict(score=0, refused=f'pieces {sorted(lost)} not carried {lost}')
    cv = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    try:
        win, fit, _ = finish_window(cid,req,reg,win,fit,ok,support)
    except (ValueError,OSError) as e:
        return dict(score=0,refused=str(e)[:200])
    return dict(window_score(X, cv, win), rot180=rot == 'rot180', flip=rot if rot in ('flip_lr', 'flip_ud') else None,
                window=win, fit_share=fit.get('share'), hidden=hidden)


def window_score(X, cv, win, stride=IMPROVE_STRIDE):
    """Good papyrus px of the window [x0, y0, x1, y1] on the cell mask cv: cells within SQUEEZE both ways."""
    x0, y0, x1, y1 = win
    a0, b0, a1, b1 = max(0, x0), max(0, y0), min(cv.shape[1], x1), min(cv.shape[0], y1)
    if a1 <= a0 or b1 <= b0:
        return dict(score=0, valid_px=0, good_share=0.0)
    rr, cc = np.nonzero(cv[b0:b1:stride, a0:a1:stride])
    rr, cc = rr * stride + b0, cc * stride + a0
    if not rr.size:
        return dict(score=0, valid_px=0, good_share=0.0)
    s1, s2 = cell_stretches(X, rr, cc)
    good = (s1 <= SQUEEZE) & (s2 >= 1.0 / SQUEEZE)
    return dict(score=int(good.sum()) * stride * stride, valid_px=int(rr.size) * stride * stride,
                good_share=round(float(good.mean()), 4))


def improve_round(cid, area, move, level, best_area_):
    """One round's close-up (OUT/<area>/, its own config) and its render (fl_squares_submit prep: the tifxyz and
    vc_render, no card). A fresh move runs fl_squares on a varied config; a passes / relax move runs completion
    passes of ink_closeup from the best round's final surface. Returns a note, or None when the move does not apply."""
    import fl_squares
    import fl_squares_submit as FS
    base = H.read(squares_config(cid))
    C = dict(base, areas=[dict(base['areas'][0], id=area, why=f'improve round of {cid}: {move} (level {level})')])
    note = ''
    if move in ('grow', 'pool', 'seed'):
        if move == 'grow':
            C['grow_px'] = int(base.get('grow_px', 256)) + 128 * level
            note = f"grow_px {C['grow_px']}"
        elif move == 'pool':
            req = H.read(cdir(cid) / 'request.json')
            extra = [x for x in (sheet_entry(A.config(), req['sheet']).get('closeup') or {}).get('pool_extra', [])
                     if x not in base['pool']]
            if not extra:
                return None
            C['pool'] = (list(base['pool']) + extra[:level])[:4]                # ink_closeup takes up to 4 pools
            note = f"pool + {extra[:level]}"
        else:
            x0, y0, x1, y1 = base['areas'][0]['seed_box']
            px, py = int((x1 - x0) * 0.15 * level), int((y1 - y0) * 0.15 * level)
            C['areas'][0]['seed_box'] = [max(0, x0 - px), max(0, y0 - py), x1 + px, y1 + py]
            note = f"seed {C['areas'][0]['seed_box']}"
        (OUT / area).mkdir(parents=True, exist_ok=True)
        write_json(OUT / area / 'closeup_config.json', C)
        fl_squares.main(str(OUT / area / 'closeup_config.json'), area)
    else:
        S0 = H.read(OUT / best_area_ / f'{best_area_}_closeup_summary.json')
        src = Path(S0['final_dir']) / S0['final_stem']
        exe = ROOT / base['ink_closeup']
        stem0 = f"{base['name']}_{area}_closeup"
        cfg0 = dict(layout=base['layout'], pool=base['pool'], raw=base['raw'], axis=base['axis'], voxel_um=base['voxel_um'],
                    seed_box=base['areas'][0]['seed_box'], grow_px=base['grow_px'],
                    seed_all_pieces=bool(base.get('seed_all_pieces', False)),
                    complete_gaps=bool(base.get('complete_gaps', True)), title=f"{base['title']} {area}",
                    z_top_to_bottom=bool(base.get('z_top_to_bottom', True)))
        if move == 'relax':
            cfg0['adopt'] = relaxed_adopt(level)
            note = f"adopt {cfg0['adopt']}"
        n_pass = 3 + level
        prev = fl_squares.surface_size(Path(S0['final_dir']), S0['final_stem'])[0]
        passes, src_dir, src_stem = [], Path(S0['final_dir']), S0['final_stem']
        for j in range(1, n_pass + 1):
            stem, d = f'{stem0}_grow{j}', OUT / area / f'grow{j}'
            d.mkdir(parents=True, exist_ok=True)
            cfg = dict(cfg0, id=stem, out_dir=str(d), surface_source=str(src_dir / src_stem),
                       _doc=f'improve {move} pass {j} of {cid} ({area}): frame = {src_stem}')
            write_json(d / f'{stem}.json', cfg)
            if not (d / f'{stem}_surface_report.json').exists():
                if fl_squares.run_closeup(exe, d / f'{stem}.json', d / 'ink_closeup.log') != 0:
                    break
            n, rep = fl_squares.surface_size(d, stem)
            gain = n / max(prev, 1) - 1.0
            passes.append(dict(k=j, verts=n, gain=round(gain, 4), adopted=(rep.get('adopt') or {}).get('charts')))
            src_dir, src_stem, prev = d, stem, n
            if gain < float(base.get('min_gain', 0.01)) / 2:
                break
        if not passes:
            raise RuntimeError(f'{area}: no completion pass ran from {src}')
        write_json(OUT / area / 'closeup_config.json', C)
        write_json(OUT / area / f'{area}_closeup_summary.json',
                   dict(area=area, final_dir=str(src_dir), final_stem=src_stem, passes=passes, seed_box=cfg0['seed_box'],
                        source=str(src), move=move, level=level))
        note = (note + f'; {len(passes)} passes from {best_area_}').lstrip('; ')
    rc = FS.main(str(OUT / area / 'closeup_config.json'), area, 'prep')
    if rc:
        raise RuntimeError(f'{area}: render exit {rc} (see {OUT / area}/fl_submission.log)')
    return note


def pre_patch_region(req):
    """The box's line as its region file says, with the strip's own fragments (no close-up patches): what a close-up of
    the box is placed against and scored on, before or after an accept."""
    if req.get('source_region'):
        return dict(req['source_region'])
    cfg = A.config()
    cs = A.sheet_cfg(cfg, sheet_entry(cfg, req['sheet']))
    ledger = A.sheet_input(cs, req, 'strip_ledger')
    reg = H.read(ws() / 'regions' / req['line'] / 'region.json')
    return dict(reg, fragments=A.line_fragments(ledger, req['page_box'], req['line_index']))


def area_grid(area):
    sc, sub, name, _ = area_outputs(area)
    tx = sub / 'mesh' / f'{name}_p000'
    X = np.stack([tifffile.imread(tx / f'{a}.tif').astype(np.float32) for a in 'xyz'], -1)
    return X, (X > -0.5).all(-1) & (tifffile.imread(tx / 'mask.tif') > 0)


def drop_round_bulk(area):
    """Keep unchosen rounds too: regeneration must never remove prior evidence."""
    report(text=f'Round {area} retained for later inspection or regeneration')


def post_best(cid, imp):
    """The best round inked (newest fine-tune, any card) and staged: its preview replaces the earlier one."""
    req = H.read(cdir(cid) / 'request.json')
    area = imp['best']['area']
    after = [imp['staging']['stage']] if imp.get('staging', {}).get('stage') else []
    jobs = {}
    for step, res, env in (('preview', dict(PREVIEW_RES), {}),
                           ('ink', dict(INK_RES), {'RV2A_GPU_FRACTION': '0'}),
                           ('stage', dict(STAGE_RES), {})):
        jobs[step] = post(dict(name=f"[close-up {cid}] {step}: improve's best so far {area} ({req['line']})",
                               owner='annotator', argv=[str(PY), '-u', str(ME), step, cid], cwd=str(ROOT), mem_cap=False,
                               priority=9, after=after, tags=['closeup', cid, step, 'improve'], env=env,
                               resources=ink_resources(step, dict(res, slots=[])),
                               submit_key=f'annotator:closeup:{cid}:improve:{area}:{step}'))['id']
        after = [jobs[step]]
    return dict(jobs, area=area, utc=H.now())


def save_improve(cid, imp):
    """The loop's progress into the state, keeping a stop asked for meanwhile (improve-stop writes the same field)."""
    imp['stop'] = bool(imp.get('stop')) or bool((state(cid).get('improve') or {}).get('stop'))
    set_state(cid, improve=imp)


def improve_stop(cid):
    s = state(cid)
    return s.get('state') in ('accepting', 'accepted', 'discarding', 'discarded') or bool((s.get('improve') or {}).get('stop'))


def cmd_improve(cid, hours=2.0):
    """Improve a close-up for `hours` (user 2026-10-09): round 0 = the close-up itself (made here when the request
    asked for improve), then rounds of improve_move, each scored by improve_score (geometry only); a round with
    IMPROVE_MIN_GAIN more good papyrus than the best becomes the best -- inked and staged, so the box's preview is
    always the best so far. Stops at the budget, or when the close-up is accepted / discarded / stopped (state
    improve.stop). Progress in state 'improve' (the annotator shows it)."""
    import fl_squares
    import fl_squares_submit as FS
    hours = float(hours)
    t0 = time.time()
    end = t0 + hours * 3600.0
    req = H.read(cdir(cid) / 'request.json')
    W = ws()
    reg = pre_patch_region(req)                          # scored on the strip's own pieces (an accepted box included)
    if req.get('operation', 'closeup') != 'closeup':
        raise ValueError('Automatic geometry improvement is only available for Close-up.')
    imp = dict(state(cid).get('improve') or {})
    imp.update(budget_h=hours, started_utc=H.now(),
               ends_utc=(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=hours * 3600)).isoformat(),
               running=True, stop=False)
    rounds = list(imp.get('rounds') or [])
    set_state(cid, improve=imp)                         # (a fresh start clears an old stop)
    if not rounds:                                       # round 0: the close-up as made (or made now)
        if not (OUT / cid / f'{cid}_closeup_summary.json').exists():
            set_state(cid, state='closeup', step_started_utc=H.now(), error=None, failed_step=None)
            fl_squares.main(str(squares_config(cid)), cid)
        if not (OUT / cid / f'{cid}_submission.json').exists() or not any(
                (Path(H.read(OUT / cid / f'{cid}_closeup_summary.json')['final_dir'])).glob('*_render_report.json')):
            set_state(cid, state='render', step_started_utc=H.now())
            if FS.main(str(squares_config(cid)), cid, 'prep'):
                raise SystemExit(f'{cid}: render failed (see {OUT / cid}/fl_submission.log)')
        X, ok = area_grid(cid)
        sc = improve_score(cid, req, reg, X, ok)
        rounds.append(dict(k=0, area=cid, move='close-up', score=sc['score'], refused=sc.get('refused'),
                           good_share=sc.get('good_share'), valid_px=sc.get('valid_px'), utc=H.now()))
        if sc['score'] > 0:
            imp['best'] = dict(k=0, area=cid, score=sc['score'])
        imp['rounds'] = rounds
        save_improve(cid, imp)
        log(f"{cid}: improve round 0 (the close-up): {sc}")
        s = state(cid)
        if imp.get('best') and s.get('state') not in ('staged', 'accepting', 'accepted') and not s.get('patch'):
            imp['staging'] = post_best(cid, imp)
            save_improve(cid, imp)
    k = max(r['k'] for r in rounds) + 1
    while time.time() + IMPROVE_ROUND_S < end and not improve_stop(cid):
        move, level = improve_move(k)
        area = f'{cid}_i{k:02d}'
        best = imp.get('best') or dict(area=cid, score=0)
        t = time.time()
        rec = dict(k=k, area=area, move=move, level=level, utc=H.now())
        try:
            note = improve_round(cid, area, move, level, best['area'])
            if note is None:
                rec.update(skipped='the move does not apply here')
            else:
                X, ok = area_grid(area)
                sc = improve_score(cid, req, reg, X, ok)
                rec.update(note=note, score=sc['score'], refused=sc.get('refused'), good_share=sc.get('good_share'),
                           valid_px=sc.get('valid_px'), rot180=sc.get('rot180'), flip=sc.get('flip'))
                if sc['score'] > best['score'] * (1.0 + IMPROVE_MIN_GAIN):
                    rec['best'] = True
                    imp['best'] = dict(k=k, area=area, score=sc['score'], gain_vs_round0=round(
                        sc['score'] / max(1, rounds[0].get('score') or 1) - 1.0, 4))
                    imp['staging'] = post_best(cid, imp)
                    log(f"{cid}: improve round {k} ({move} L{level}) is the new best: {sc['score']:,} good px "
                        f"(was {best['score']:,}); staging it ({imp['staging']})")
                else:
                    drop_round_bulk(area)
        except Exception as e:                           # one round's failure ends nothing
            rec.update(failed=repr(e)[:300])
            drop_round_bulk(area)
        rec['seconds'] = round(time.time() - t, 1)
        rounds.append(rec)
        imp['rounds'] = rounds
        save_improve(cid, imp)
        log(f"{cid}: improve round {k}: {rec}")
        k += 1
    imp.update(running=False, finished_utc=H.now(), why_stopped='stopped' if improve_stop(cid) else 'budget')
    save_improve(cid, imp)
    log(f"{cid}: improve done ({imp['why_stopped']}): {len(rounds)} rounds, best {imp.get('best')}")
    return 0


# ----------------------------------------------------------------------------------------------------- selftest
def selftest():
    from contextlib import contextmanager
    import selftest_scratch as S
    artifacts.HISTORY_RESERVE_BYTES = 64 * 1024**2     # its workspaces are bytes: 32 GiB is more than a CI runner has

    @contextmanager
    def scratch():
        with S.scratch('closeup_splice') as work:
            yield str(work)
    # blit_stack (2026-10-16): the sequential band update equals the numpy assignments it replaces, edges clipped as numpy
    with scratch() as td:
        rng = np.random.default_rng(7)
        a0 = rng.integers(1, 255, (3, 10, 12), dtype=np.uint8)
        sp = Path(td) / 'stack.npy'
        np.save(sp, a0)
        rects = [[2, 1, 5, 4], [9, 6, 15, 12]]           # the second runs past both edges
        wp = rng.integers(1, 255, (3, 3, 4), dtype=np.uint8)
        ref = a0.copy()
        for x0, y0, x1, y1 in rects:
            ref[..., y0:y1, x0:x1] = 0
        ref[:, 5:8, 6:10] = wp
        assert blit_stack(sp, rects, ((5, 8, 6, 10), wp)) == 3 * 9 * 12
        assert np.array_equal(np.load(sp), ref)
        blit_stack(sp, [[0, 0, 3, 2]])                   # no patch
        ref[..., 0:2, 0:3] = 0
        assert np.array_equal(np.load(sp), ref) and blit_stack(sp, []) == 0
        try:
            blit_stack(sp, [], ((0, 2, 0, 2), wp))       # a patch of the wrong shape is refused, nothing written
            raise AssertionError('blit_stack took a wrong-shaped patch')
        except ValueError:
            pass
        assert np.array_equal(np.load(sp), ref)
    # ct_base (2026-10-16): the CT draft of a close-up gets the configured base through base_maps; none without a draft
    with scratch() as td:
        W = Path(td)
        d = W / 'closeups' / 'cuT' / 'ct_previews' / 'cuT'
        d.mkdir(parents=True)
        write_json(d / 'region.json', dict(name='cuT_ct', scroll='PHercX', width=4, height=3))
        write_json(W / 'workspace.json', dict(regions=[dict(name='cuT_ct', dir=str(d))]))
        calls, real_bm, real_state = [], A.base_maps, globals()['state']
        try:
            A.base_maps = lambda w, infos, reverse=True: calls.append((w, [i['name'] for i in infos], i_dir(infos), reverse))
            globals()['state'] = lambda c: dict(draft_preview='cuT_ct') if c == 'cuT' else {}
            assert ct_base('cuT', W) == 'cuT_ct' and calls == [(W, ['cuT_ct'], str(d), False)], calls
            assert ct_base('cuNone', W) is None and len(calls) == 1
        finally:
            A.base_maps, globals()['state'] = real_bm, real_state
    # closeup_models (2026-10-16): the configured base, the newest fine-tune ON that base only, a safe tag
    base = dict(label='main_p30m (SGD, 30 M samples)', checkpoint='models/main_p30m/model.pth',
                sha256='c' * 64)
    seen = []
    ms, run = closeup_models('PHercX', base=base, run_fn=lambda s, base_sha=None: (seen.append(base_sha), (None, None))[1])
    assert run is None and len(ms) == 1 and ms[0]['tag'] == 'main_p30m' and ms[0]['role'] == 'final' \
        and ms[0]['sha256'] == 'c' * 64 and ms[0]['path'] == 'models/main_p30m/model.pth' \
        and seen == ['c' * 64], (ms, run, seen)
    ms, run = closeup_models('PHercX', base=base, run_fn=lambda s, base_sha=None: ('r80', ROOT / 'x' / 'model.pth'))
    assert run == 'r80' and [m['tag'] for m in ms] == ['main_p30m', 'ft-r80'] and ms[1]['role'] == 'agreement', ms
    with scratch() as td:          # newest_run: a fine-tune on another base is never picked
        fw = Path(td) / 'finetune'
        for r, sha in (('r1', 'c' * 64), ('r2', 'd' * 64)):
            (fw / r / 'PHercX' / 'fold_all').mkdir(parents=True)
            (fw / r / 'PHercX' / 'fold_all' / 'model.pth').write_bytes(b'm')
            (fw / r / 'PHercX' / 'fold_all' / 'receipt.json').write_text(json.dumps(dict(base_sha256=sha)))
            (fw / r / 'status.json').write_text(json.dumps(dict(done=True, scrolls=['PHercX'])))
        keep_ws = globals()['ws']
        globals()['ws'] = lambda: Path(td)
        try:
            assert newest_run('PHercX', base_sha='c' * 64)[0] == 'r1'
            assert newest_run('PHercX', base_sha='d' * 64)[0] == 'r2'
            assert newest_run('PHercX', base_sha='e' * 64) == (None, None)
            assert newest_run('PHercX')[0] == 'r2'
        finally:
            globals()['ws'] = keep_ws
    # the closeup claim (2026-10-13): paged only with a paging engine and a current index for the layout and every pool
    with scratch() as td:
        lay, pool = Path(td) / 'lay', Path(td) / 'pool'
        for d in (lay, pool):
            d.mkdir()
            (d / 'stage6_repaired.vmesh').write_bytes(b'm')
        x = dict(layout=str(lay), pool=[str(pool)], tools=dict(ink_closeup=str(Path(td) / 'ink_closeup_20261013_paged' /
                                                                          'ink_closeup.exe')))
        whole = next(r for s, r, _ in STEPS if s == 'closeup')['mem_gb']
        assert closeup_memory_gb(x) == whole                                  # no index yet
        for d in (lay, pool):
            (d / 'stage6_repaired.vmesh.chartidx').write_bytes(b'i')
        assert closeup_memory_gb(x) == CLOSEUP_PAGED_GB
        old = dict(x, tools=dict(ink_closeup=str(Path(td) / 'ink_closeup_20261011_all_pieces' / 'ink_closeup.exe')))  # engine-audit: ok (a test name)
        assert closeup_memory_gb(old) == whole                                # an engine without paging
        t = (pool / 'stage6_repaired.vmesh').stat().st_mtime
        os.utime(pool / 'stage6_repaired.vmesh.chartidx', (t - 60, t - 60))
        assert closeup_memory_gb(x) == whole                                  # a stale pool index
        assert closeup_memory_gb(dict(layout=str(lay))) == whole              # no tools: the whole-read claim
    # the box on the sheet and the leaving pieces
    valid = np.zeros((100, 300), bool)
    valid[10:90, 20:120] = True                       # piece 1: 8,000 px, half of it inside the box below
    valid[10:90, 150:280] = True                      # piece 2: only a sliver inside
    frs = [dict(piece=1, crop=[20, 10, 120, 90], source=[1020, 10, 1120, 90]),
           dict(piece=2, crop=[150, 10, 280, 90], source=[5150, 10, 5280, 90]),
           dict(piece=-1, crop=[0, 0, 10, 10], source=[9000, 0, 9010, 10], closeup='old')]
    seed, shares = box_on_sheet(frs, [70, 0, 160, 100], valid)
    assert shares == {1: 0.5, 2: round(800 / 10400, 4)} and seed == [1070, 10, 1120, 90], (seed, shares)  # 2: far
    frs_near = [frs[0], dict(frs[1], source=[1300, 10, 1430, 90])]                       # 2 next to 1 on the sheet
    assert box_on_sheet(frs_near, [70, 0, 160, 100], valid)[0] == [1070, 10, 1310, 90]
    # the seed rect in the layout's UV (2026-10-28): a 250k-cut grid starts at its first kept piece; [0, 0] is unchanged
    with scratch() as td:
        rep = Path(td) / 'layers_report.json'
        for origin, step, want in [([0, 0], [1, 1], [1070, 10, 1120, 90]),
                                   ([309062.75, 0.0], [1, 1], [310132.75, 10.0, 310182.75, 90.0]),
                                   ([0, 0], [2, 2], ValueError)]:
            rep.write_text(json.dumps(dict(grid=dict(origin_uv=origin, step_uv=step))))
            reg = dict(sheet='S', layers_report=str(rep))
            try:
                got = seed_on_layout(reg, seed)
            except ValueError as exc:
                got = type(exc)
            assert got == want and (want is ValueError or all(type(a) is type(b) for a, b in zip(got, want))), (origin, got)
        rep.write_text(json.dumps(dict(grid=dict(origin_uv=[5, 0], step_uv=[1, 1]))))
        assert seed_on_layout(dict(sheet='S'), seed) == seed                        # no report: a grid at [0, 0]
        assert seed_on_layout(dict(sheet='S', layers_report=str(rep)), None) is None  # no papyrus stays no papyrus
    # the erase record replays to exactly its rects, with the trainers' rasteriser
    e = erase_record('cuT', 'L', [[2, 3, 6, 5], [0, 7, 1, 8]])
    m = A.F.raster(e['pts'], e['radius'], (10, 10))
    want = np.zeros((10, 10), bool)
    want[3:5, 2:6] = True
    want[7, 0] = True
    assert e['erase'] and np.array_equal(m, want)
    # the window offset from 3-D: a flat sheet whose crop (x, y) is close-up cell (y + 7, x - 5)
    yy, xx = np.mgrid[0:40, 0:50].astype(np.float64)
    X = np.stack([xx + 100.0, yy + 200.0, np.full_like(xx, 3000.0)], -1).astype(np.float32)
    ok = np.ones(X.shape[:2], bool)
    rr, cc, Pc, nc = closeup_cells(X, ok, step=1)
    xs, ys = np.array([10, 20, 30]), np.array([5, 9, 20])
    P = np.stack([xs - 5 + 100.5, ys + 7 + 200.5, np.full(3, 3000.0)], -1)
    n = nc[:3] * 0 + nc[0]
    fit = match_offset(xs, ys, P, n, rr, cc, Pc, nc)
    assert (fit['dx'], fit['dy'], fit['share']) == (-5, 7, 1.0) and fit['side'] > 0, fit
    assert match_offset(xs, ys, P + 50.0, n, rr, cc, Pc, nc)['matched'] == 0       # another wrap: no match
    # the close-up's grid against the strip's (2026-10-09, PHerc1203 line04/05: turned 180 degrees): the same sheet
    # read from a turned grid runs against the strip on both axes; the turned window reads canvas px (H-2-R, W-2-C)
    assert fit['orient'] == [1.0, 1.0], fit
    rrr, ccr, Pcr, ncr = closeup_cells(np.ascontiguousarray(X[::-1, ::-1]), np.ascontiguousarray(ok[::-1, ::-1]), step=1)
    fr_ = match_offset(xs, ys, P, n, rrr, ccr, Pcr, ncr)
    assert fr_['orient'][0] < -0.99 and fr_['orient'][1] < -0.99 and fr_['share'] == 1.0, fr_
    # a turn is reported as a turn, a mirror as a mirror (2026-10-21: cu...839632's quarter turn read as "mirrored")
    assert fit['relation']['det'] > 0 and abs(fit['relation']['turn_deg']) < 0.01, fit
    ang = np.radians(92.8)
    tx, ty = np.mgrid[0:30, 0:20].reshape(2, -1).astype(np.float64)
    turned = strip_relation(tx, ty, np.cos(ang) * tx - np.sin(ang) * ty + 40, np.sin(ang) * tx + np.cos(ang) * ty + 9)
    mirrored = strip_relation(tx, ty, tx + 3, -ty + 50)
    assert turned['det'] > 0 and abs(turned['turn_deg'] - 92.8) < 0.01 and mirrored['det'] < 0, (turned, mirrored)
    assert 'turned +93 degrees' in against_strip([0.508, -0.61], turned), against_strip([0.508, -0.61], turned)
    assert 'mirrored' in against_strip([0.9, -0.9], mirrored) and 'mirrored' in against_strip([0.9, -0.9], None)
    img_ = np.arange(6 * 8).reshape(6, 8)
    assert canvas_window(img_, [1, 1, 4, 3], rot=True).tolist() == [[int(img_[6 - 2 - R, 8 - 2 - C]) for C in range(1, 4)]
                                                                    for R in range(1, 3)]
    assert np.array_equal(canvas_window(img_, [1, 1, 4, 3]), img_[1:3, 1:4])
    assert canvas_window(img_, [6, 4, 9, 6], rot=True)[:, -1].tolist() == [0, 0]   # past the turned canvas: fill
    # mirrored on one axis (2026-10-23): the flipped cell (R, C) is canvas px (R, W-2-C) / (H-2-R, C); 'rot180' is the
    # original flag; turn_rect is its own inverse; a flipped grid reads [-1, +1] against the strip with a mirror's
    # determinant -- and a normal against the strip's, which the stage takes back (the render is not flipped)
    assert canvas_window(img_, [1, 1, 4, 3], rot='flip_lr').tolist() == [[int(img_[R, 8 - 2 - C]) for C in range(1, 4)]
                                                                         for R in range(1, 3)]
    assert canvas_window(img_, [1, 1, 4, 3], rot='flip_ud').tolist() == [[int(img_[6 - 2 - R, C]) for C in range(1, 4)]
                                                                         for R in range(1, 3)]
    assert np.array_equal(canvas_window(img_, [1, 1, 4, 3], rot='rot180'), canvas_window(img_, [1, 1, 4, 3], rot=True))
    assert [turn_rect([1, 1, 5, 3], 8, 6, t_) for t_ in TURNS] == [[3, 3, 7, 5], [3, 1, 7, 3], [1, 3, 5, 5]]
    assert all(turn_rect(turn_rect([1, 1, 5, 3], 8, 6, t_), 8, 6, t_) == [1, 1, 5, 3] for t_ in TURNS)
    assert (patch_turn({}), patch_turn({'rot180': True}), patch_turn({'rot180': False, 'flip': 'flip_ud'})) == \
        (None, 'rot180', 'flip_ud')
    assert np.array_equal(turn_grid(X, 'flip_lr'), X[:, ::-1]) and np.array_equal(turn_grid(ok, 'flip_ud'), ok[::-1])
    assert canvas_turn([-0.99, -0.98], None) == ('rot180', None) and canvas_turn([0.99, 0.98], None) == (None, None)
    assert canvas_turn([-0.994, 0.982], mirrored) == ('flip_lr', None) and canvas_turn([0.9, -0.9], None) == ('flip_ud', None)
    tq_, why_ = canvas_turn([0.508, -0.61], turned)
    assert tq_ is None and 'turned +93 degrees' in why_, why_
    rrf, ccf, Pcf, ncf = closeup_cells(turn_grid(X, 'flip_lr'), turn_grid(ok, 'flip_lr'), step=1)
    ff_ = match_offset(xs, ys, P, n, rrf, ccf, Pcf, ncf)
    assert ff_['orient'][0] < -0.99 and ff_['orient'][1] > 0.99 and ff_['relation']['det'] < 0 and ff_['side'] < 0, ff_
    assert canvas_turn(ff_['orient'], ff_['relation']) == ('flip_lr', None)
    # improve (user 2026-10-09): the move cycle, the eased gates (never the conflict gate), the geometry-only score
    assert [improve_move(k) for k in (1, 2, 3, 4, 5, 6, 7)] == [('passes', 1), ('relax', 1), ('grow', 1), ('pool', 1),
                                                                ('seed', 1), ('passes', 2), ('relax', 2)]
    ra = relaxed_adopt(1)
    assert ra == dict(rms_px=1.995, normal_deg=25.0, agree_frac=0.85, min_extent_px=16.0, rounds=6) and 'conflict_vox' not in ra
    assert relaxed_adopt(9)['agree_frac'] == 0.6 and relaxed_adopt(9)['min_extent_px'] == 8.0
    yy2, xx2 = np.mgrid[0:20, 0:30].astype(np.float32)
    Xf = np.stack([xx2 + 50.0, yy2 + 70.0, np.full_like(xx2, 900.0)], -1)          # a flat sheet, 1 vox per px
    cvf = np.ones((19, 29), bool)
    flat = window_score(Xf, cvf, [0, 0, 29, 19], stride=1)
    assert flat == dict(score=19 * 29, valid_px=19 * 29, good_share=1.0), flat
    Xt = Xf.copy()
    Xt[:, 15:, 0] += 3.0                                 # a tear between node columns 14 and 15: those cells span 4 vox
    torn = window_score(Xt, cvf, [0, 0, 29, 19], stride=1)
    assert torn['score'] == 19 * 28 and torn['valid_px'] == 19 * 29, torn
    assert window_score(Xf, cvf, [40, 0, 50, 5]) == dict(score=0, valid_px=0, good_share=0.0)   # off the canvas
    # the improve loop with its tools stubbed: round 0 from a close-up already made, a round must beat the best by
    # IMPROVE_MIN_GAIN, a refused round counts nothing, each new best is inked and staged, a stop asked for meanwhile
    # (improve-stop) ends it after the round in hand and survives the loop's own progress writes
    g = globals()
    names = ('ws', 'OUT', 'pre_patch_region', 'area_grid', 'improve_score', 'improve_round', 'post_best', 'drop_round_bulk',
             'IMPROVE_ROUND_S')
    saved = {k: g[k] for k in names}
    with scratch() as td_:
        Wt = Path(td_)
        try:
            g['ws'], g['OUT'], g['IMPROVE_ROUND_S'] = (lambda: Wt), Wt / 'out', 0
            (Wt / 'closeups' / 'cuI').mkdir(parents=True)
            H.write(Wt / 'closeups' / 'cuI' / 'request.json', dict(line='L', rect=[0, 0, 10, 10], drop_pieces=[]))
            H.write(Wt / 'closeups' / 'cuI' / 'state.json', dict(id='cuI', state='staged', patch=dict(x=1)))
            (Wt / 'out' / 'cuI').mkdir(parents=True)
            H.write(Wt / 'out' / 'cuI' / 'cuI_closeup_summary.json', dict(final_dir=str(Wt), final_stem='s'))
            H.write(Wt / 'out' / 'cuI' / 'cuI_submission.json', {})
            (Wt / 's_render_report.json').write_text('{}')
            scores = iter([1000, 1005, 1200, 0, 1300])    # round 0; +0.5% (no); +20% (best); refused; +8% (best)
            posted, made = [], []
            g['pre_patch_region'] = lambda req: {}
            g['area_grid'] = lambda area: (None, None)
            g['improve_score'] = lambda cid, req, reg, X, ok: dict(score=next(scores), good_share=0.9, valid_px=10)

            def fake_round(cid, area, move, level, best):
                made.append((area, move, best))
                if len(made) == 4:                        # the user stops it during round 4
                    set_state(cid, improve=dict(state(cid).get('improve') or {}, stop=True))
                return f'{move} L{level}'
            g['improve_round'] = fake_round
            g['post_best'] = lambda cid, imp: posted.append(imp['best']['area']) or dict(stage=len(posted))
            g['drop_round_bulk'] = lambda area: None
            assert cmd_improve('cuI', 1.0) == 0
            im = state('cuI')['improve']
            assert [r['k'] for r in im['rounds']] == [0, 1, 2, 3, 4] and im['why_stopped'] == 'stopped', im
            assert im['best']['area'] == 'cuI_i04' and im['best']['score'] == 1300 and posted == ['cuI_i02', 'cuI_i04']
            assert [m[2] for m in made] == ['cuI', 'cuI', 'cuI_i02', 'cuI_i02'] and not im['running']
            assert [m[1] for m in made] == ['passes', 'relax', 'grow', 'pool']
            assert best_area('cuI') == 'cuI_i04' and im['rounds'][2].get('best') and not im['rounds'][1].get('best')
        finally:
            g.update(saved)
    # what the paste carries per piece (2026-10-09, the line10 box of two pieces with a close-up of one): piece 7's
    # samples on the close-up, piece 8's on another wrap -- 8 leaving the strip refuses the stage, 8 staying is logged
    xs2, ys2 = np.array([10, 20, 30, 12, 22, 32]), np.array([5, 9, 20, 6, 10, 21])
    P2 = np.stack([xs2 - 5 + 100.5, ys2 + 7 + 200.5, np.full(6, 3000.0)], -1)
    P2[3:, 2] += 50.0
    lab = np.array([7, 7, 7, 8, 8, 8])
    fit2 = match_offset(xs2, ys2, P2, nc[:6] * 0 + nc[0], rr, cc, Pc, nc, labels=lab)
    assert fit2['pieces'] == {'7': dict(samples=3, carried=1.0), '8': dict(samples=3, carried=0.0)}, fit2['pieces']
    assert uncarried(fit2, {7, 8}) == ({8: 0.0}, {}) and uncarried(fit2, {7}) == ({}, {8: 3})
    assert uncarried(fit, {7}) == ({}, {})                                            # no labels: nothing to judge
    assert carried(np.array([-1, 5, 5, 5, -1, 5]), np.array([1, 1, 0, 1, 1, 1], bool)) == {
        '5': dict(samples=4, carried=0.75)}                                           # -1: off the strip's pieces
    u3, v3, p3 = crop_to_sheet([dict(crop=[0, 0, 10, 10], source=[100, 5, 110, 15], piece=4),
                                dict(crop=[0, 0, 20, 10], source=[0, 0, 20, 10], piece=9, closeup='cuX')],
                               np.array([3, 15]), np.array([2, 2]), pieces=True)
    assert u3.tolist() == [103, -1] and v3.tolist() == [7, -1] and p3.tolist() == [4, -1]
    # the window grows to the close-up's papyrus in its columns: down freely, up only to the line's top
    cvm = np.zeros((60, 40), bool)
    cvm[5:41, 10:20] = True
    assert grow_window([10, 10, 20, 30], [0, 7, 10, 27], cvm) == ([10, 5, 20, 41], 5, 11)
    assert grow_window([10, 10, 20, 30], [0, 2, 10, 22], cvm) == ([10, 8, 20, 41], 2, 11)     # the line's top
    assert grow_window([30, 10, 40, 30], [0, 7, 10, 27], cvm) == ([30, 10, 40, 30], 0, 0)     # no papyrus there
    # window_of pads outside the image
    img = np.arange(20, dtype=np.uint8).reshape(4, 5)
    assert np.array_equal(window_of(img, [3, 2, 7, 5])[:2, :2], img[2:4, 3:5]) and window_of(img, [3, 2, 7, 5])[2:].sum() == 0
    with scratch() as td:
        # chunk files past a sheet volume's columns read back through zarr and readerv2_annotate.read_rect
        zd = Path(td) / 'v.zarr' / '0'
        zd.mkdir(parents=True)
        za = dict(zarr_format=2, shape=[3, 300, 200], chunks=[3, CHUNK, CHUNK], dtype='|u1', compressor=None,
                  fill_value=0, order='C', filters=None, dimension_separator='.')
        write_json(zd / '.zarray', za)
        st = np.random.default_rng(1).integers(1, 255, (3, 150, 140), dtype=np.uint8)
        P = -(-200 // CHUNK) * CHUNK
        assert write_chunks(zd, za, st, P) == 2 * 2
        za['shape'][2] = P + 140
        write_json(zd / '.zarray', za)
        vol = zarr.open(str(zd), mode='r')
        assert np.array_equal(vol[:, :150, P:P + 140], st) and not vol[:, 150:, P:].any()
        assert np.array_equal(A.read_rect(zd, vol, 0, 150, P, P + 140), st)
        # a raster with an appended window, as the build reads it
        base = np.full((300, 200), 9, np.uint8)
        tifffile.imwrite(Path(td) / 'm.tif', base)
        blk = np.full((150, 140), 200, np.uint8)
        tifffile.imwrite(Path(td) / 'b.tif', blk)
        side = dict(schema='closeup-appended-columns-v1', blocks=[dict(id='cuT', col0=P, path=str(Path(td) / 'b.tif'))])
        write_json(Path(td) / 'm.tif.closeups.json', side)
        A._RASTERS.clear()
        r = A.raster(Path(td) / 'm.tif')
        assert r.shape == (300, P + 140) and np.array_equal(r[0:150, P:P + 140], blk) and r[0:5, 0:5].min() == 9
        assert not r[150:, P:].any() and not r[:, 200:P].any()
        A._RASTERS.clear()
        # a grown line's masks: padded at the bottom, the strokes kept
        (Path(td) / 'labels').mkdir()
        m0 = np.zeros((3, 4), np.uint8)
        m0[1, 2] = 255
        Image.fromarray(m0).save(Path(td) / 'labels' / 'L_ink.png')
        pad_labels(Path(td), 'L', 6, native=False)
        m1 = np.array(Image.open(Path(td) / 'labels' / 'L_ink.png'))
        assert m1.shape == (6, 4) and np.array_equal(m1[:3], m0) and not m1[3:].any()
        # a window taller than the volume: its rows grow; the sheet's own columns read zeros past their old height
        zd2 = Path(td) / 'v2.zarr' / '0'
        zd2.mkdir(parents=True)
        za2 = dict(za, shape=[3, 100, 200])
        write_json(zd2 / '.zarray', za2)
        own = np.random.default_rng(2).integers(1, 255, (3, 100, 128), dtype=np.uint8)
        write_chunks(zd2, za2, own, 0)
        tall = np.random.default_rng(4).integers(1, 255, (3, 180, 60), dtype=np.uint8)
        write_chunks(zd2, za2, tall, 256)
        za2['shape'] = [3, 180, 256 + 60]
        write_json(zd2 / '.zarray', za2)
        v2 = zarr.open(str(zd2), mode='r')
        assert np.array_equal(v2[:, :, 256:316], tall) and np.array_equal(v2[:, :100, :128], own)
        assert not np.asarray(v2[:, 100:, :128]).any() and np.array_equal(A.read_rect(zd2, v2, 0, 180, 256, 316), tall)
        # the signal audit's reads: scattered points of a chunked volume and of plain and tiled TIFF rasters
        rng = np.random.default_rng(3)
        pr, pc = rng.integers(0, 150, 500), rng.integers(0, P + 140, 500)
        assert np.array_equal(chunk_points(vol, pr, pc), np.asarray(vol[:])[:, pr, pc])
        ras = rng.integers(0, 255, (70, 90), dtype=np.uint8)
        tifffile.imwrite(Path(td) / 'plain.tif', ras)
        tifffile.imwrite(Path(td) / 'tiled.tif', ras, tile=(16, 16), compression='zlib')
        qr, qc = rng.integers(0, 70, 300), rng.integers(0, 90, 300)
        for f in ('plain.tif', 'tiled.tif'):
            assert np.array_equal(tif_points(Path(td) / f, qr, qc), ras[qr, qc]), f
        # the CT window by the sheet's own sheet_layers: the LUT and zero off the mask
        exe = ROOT / 'output/pherc0211_21cube_20261004/fix2_ink_all/bin/sheet_layers.exe'   # engine-audit: ok (selftest fixture: the fix2 sheet's own frozen build)
        if exe.exists():
            raw = rng.integers(0, 256, (37, 53), dtype=np.uint8)
            msk = (rng.random((37, 53)) > 0.2).astype(np.uint8) * 255
            tifffile.imwrite(Path(td) / 'raw.tif', raw)
            tifffile.imwrite(Path(td) / 'msk.tif', msk)
            window_ct(Path(td) / 'raw.tif', Path(td) / 'msk.tif', Path(td) / 'ct.tif', 100, 205, exe)
            g = np.clip((np.arange(256) - 100.0) / 105.0, 0.0, 1.0)
            lut = np.floor(255.0 * g + 0.5).astype(np.uint8)
            assert np.array_equal(tifffile.imread(Path(td) / 'ct.tif'), np.where(msk > 0, lut[raw], 0))
        else:
            print(f'  (the CT window test skipped: no {exe})')
    # principal stretches (vox per px): an isometry, a squeeze, a shear
    e = np.eye(3)
    s1, s2 = stretches(np.array([e[0], 1.2 * e[0], e[0]]), np.array([e[1], e[1], e[1] + e[0]]))
    assert np.allclose(s1[:2], [1.0, 1.2]) and np.allclose(s2[:2], [1.0, 1.0]), (s1, s2)
    assert np.isclose(s1[2] * s2[2], 1.0) and s1[2] > 1.6               # a shear keeps the area, not the lengths
    # the sub-pixel canvas position of a 3-D point on the flat sheet above (cell (r, c) centre = (c + 100.5, r + 200.5))
    fx_, fy_, du_, dv_, off_ = sub_pixel(X, np.array([7]), np.array([12]), np.array([[112.8, 208.1, 3000.4]]))
    assert np.allclose([fx_[0], fy_[0], du_[0], dv_[0], off_[0]], [12.3, 7.6, 0.3, 0.6, 0.4]), (fx_, fy_, off_)
    # the depth scale of a layer profile, and the contrast ratio
    k = np.arange(21, dtype=np.float64)
    prof = 90 + 30 * np.exp(-0.5 * ((k - 10) / 2.5) ** 2) - 8 * np.exp(-0.5 * ((k - 14) / 1.5) ** 2)
    assert depth_scale(prof, prof)['scale'] == 1.0 and depth_scale(prof, prof)['offset_layers'] == 0.0
    squeezed = np.interp(10 + (k - 10) * 0.8, k, prof)                  # the close-up's layers 0.8 strip layers apart
    assert abs(depth_scale(prof, squeezed)['scale'] - 0.8) <= 0.02, depth_scale(prof, squeezed)
    a_ = np.random.default_rng(5).normal(120, 20, 4000)
    assert spread_match(a_, a_)['contrast_std'] == 1.0 and abs(spread_match(a_, 0.5 * a_ + 60)['contrast_std'] - 0.5) < 1e-3
    # restore-pieces (2026-10-09, the line10 box of 1966 + 1968 whose close-up held 1966): the replay as LP.replay's
    sh = (12, 30)
    eds = [dict(t='a', cls='ink', erase=False, radius=0, pts=[[2, 1], [9, 1], [2, 2], [9, 2]], view=dict(f='raw', k=-1)),
           dict(t='b', cls='notink', erase=False, radius=0, pts=[[20, 5], [26, 5]], view={}),
           dict(t='c', cls='ink', erase=True, radius=0, pts=[[4, 1], [5, 1]], view=dict(closeup='cuZ')),
           dict(t='d', cls='unsure', erase=False, radius=2.0, pts=[[15, 8], [17, 8]], view=dict(f='raw', k=3))]
    with scratch() as td_:
        with open(Path(td_) / 'L_edits.jsonl', 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(json.dumps(e) for e in eds) + '\n')
        c_ref, d_ref, _ = LP.replay(Path(td_), 'L', sh)
    c_my, d_my = replay_edits(eds, sh)
    assert np.array_equal(c_ref, c_my) and np.array_equal(d_ref[c_ref > 0], d_my[c_my > 0])
    # the cut between the carried pieces and the others: right of them, left of them, interleaved (none)
    frs_ = [dict(crop=[10, 0, 40, 9], piece=1), dict(crop=[45, 0, 80, 9], piece=2), dict(crop=[0, 0, 99, 9], piece=9, closeup='cuX')]
    assert trim_cut([5, 0, 75, 9], frs_, [1], [2]) == ('right', 45)
    assert trim_cut([5, 0, 75, 9], frs_, [2], [1]) == ('left', 40)
    assert trim_cut([5, 0, 75, 9], frs_ + [dict(crop=[60, 0, 70, 9], piece=1)], [1], [2]) is None
    assert trim_cut([5, 0, 75, 9], frs_, [], [2]) is None
    p_, r_ = trimmed_patch(dict(page_rect=[105, 50, 175, 59], source=[1000, 0, 1070, 9], window_canvas=[7, 3, 77, 12]),
                           dict(rect=[5, 0, 75, 9]), 'right', 45)
    assert (p_['page_rect'], p_['source'], p_['window_canvas'], r_['rect']) == (
        [105, 50, 145, 59], [1000, 0, 1040, 9], [7, 3, 47, 12], [5, 0, 45, 9])
    p_, r_ = trimmed_patch(dict(page_rect=[105, 50, 175, 59], source=[1000, 0, 1070, 9], window_canvas=[7, 3, 77, 12]),
                           dict(rect=[5, 0, 75, 9]), 'left', 40)
    assert (p_['page_rect'], p_['source'], p_['window_canvas'], r_['rect']) == (
        [140, 50, 175, 59], [1035, 0, 1070, 9], [42, 3, 77, 12], [40, 0, 75, 9])
    # the strokes painted during the accept: after its erase, before its end, by the annotator
    eds2 = [dict(t='1', erase=False, view=dict(tool='annotator.exe')), dict(t='2', erase=True, view=dict(closeup='cuZ')),
            dict(t='3', erase=False, view=dict(tool='annotator.exe')), dict(t='4', erase=False, view=dict(tool='x.py')),
            dict(t='5', erase=True, view=dict(tool='annotator.exe')), dict(t='9', erase=False, view=dict(tool='annotator.exe'))]
    assert stale_strokes(eds2, 'cuZ', '6') == [2] and stale_strokes(eds2, 'cuQ', '6') == []
    # the plan: the stale stroke erased inside the kept patch, kept outside it; the restored piece's old labels back
    # where nothing is painted now (a later stroke wins); its records replay to the plan exactly
    now_c = np.zeros(sh, np.uint8)
    now_d = np.zeros(sh, np.int16)
    now_c[2, 3:6] = 1                                    # a stale stroke on the kept patch [0, 0, 12, 12]
    now_c[4, 20:23] = 2                                  # a stroke on the restored piece [15, 0, 30, 12], drawn later
    base_c, base_d = now_c.copy(), now_d.copy()
    base_c[2, 3:6] = 0
    bef_c = np.zeros(sh, np.uint8)
    bef_d = np.zeros(sh, np.int16)
    bef_c[4, 18:25] = 1                                  # the accept erased these
    bef_d[4, 18:25] = -2
    bef_c[7, 1:4] = 3                                    # outside the restored crop: stays erased
    cls_, dep_, rest_, er_ = label_plan((now_c, now_d), (base_c, base_d), (bef_c, bef_d), [[15, 0, 30, 12]], [0, 0, 12, 12])
    assert cls_[2, 3:6].tolist() == [0, 0, 0] and cls_[4, 20:23].tolist() == [2, 2, 2]
    assert cls_[4, 18:20].tolist() == [1, 1] and cls_[4, 23:25].tolist() == [1, 1] and cls_[7, 1:4].tolist() == [0, 0, 0]
    assert rest_ == dict(ink=4, notink=0, unsure=0, letter=0) and er_ == dict(ink=3, notink=0, unsure=0, letter=0)
    recs_ = plan_records('cuZ', 'L', now_c, cls_, dep_, 'test')
    edits_now = [dict(t='a', cls='ink', erase=False, radius=0, pts=[[3, 2], [5, 2]], view={}),
                 dict(t='b', cls='notink', erase=False, radius=0, pts=[[20, 4], [22, 4]], view={})]
    c2_, d2_ = replay_edits(edits_now + recs_, sh)
    assert np.array_equal(c2_, cls_) and (d2_[4, 18:20] == -2).all() and len(recs_) == 2, recs_
    assert plan_records('cuZ', 'L', cls_, cls_, dep_, 'test') == []
    # a grown line's ft_maps (2026-10-09: lines 08-11 grew past them): padded, stale rects cleared, the run filled,
    # 0 off the papyrus; the base map's file is the builder's and is not touched
    with scratch() as td_:
        Wt = Path(td_)
        dt = Wt / 'regions' / 'L'
        (dt / 'ft_maps').mkdir(parents=True)
        H.write(dt / 'region.json', dict(height=6, width=8))
        vm = np.ones((6, 8), np.uint8) * 255
        vm[5, 7] = 0
        Image.fromarray(vm).save(dt / 'valid.png')
        for nm in ('L_k+00_ftall-r9_readerv2bq.tif', 'L_k+00_ftloo-x_readerv2bq.tif', 'L_k+00_base_readerv2bq.tif'):
            tifffile.imwrite(dt / 'ft_maps' / nm, np.full((4, 8), 50, np.uint8))
        ch_ = fit_ft_maps(Wt, 'L', [[0, 0, 2, 2]], {'r9': [([3, 2, 8, 6], np.full((4, 5), 200, np.uint8))]})
        a9 = tifffile.imread(dt / 'ft_maps' / 'L_k+00_ftall-r9_readerv2bq.tif')
        ax = tifffile.imread(dt / 'ft_maps' / 'L_k+00_ftloo-x_readerv2bq.tif')
        assert a9.shape == (6, 8) and a9[0, 0] == 0 and a9[1, 2] == 50 and a9[4, 3] == 200 and a9[5, 7] == 0
        assert ax.shape == (6, 8) and ax[4, 3] == 0 and ax[0, 0] == 0 and ax[3, 5] == 50
        assert tifffile.imread(dt / 'ft_maps' / 'L_k+00_base_readerv2bq.tif').shape == (4, 8)
        assert sorted(ch_) == ['L_k+00_ftall-r9_readerv2bq.tif', 'L_k+00_ftloo-x_readerv2bq.tif']
        assert fit_ft_maps(Wt, 'L') == {}                                         # at size: nothing to do
    # strokes painted on a PREVIEW (engine n) go into its line on accept: shifted by the preview's origin on the line
    sr_, sk_ = shift_records([dict(t='a', cls='ink', erase=False, radius=0, pts=[[1, 2], [5, 2]], view=dict(region='P')),
                              dict(t='b', cls='ink', erase=False, radius=0, pts=[[0, 0], [1, 0]], turns=[[0, 0, 4, 4, 3]])],
                             100, 0, 'L', 'P', 'cuZ')
    assert sr_[0]['pts'] == [[101, 2], [105, 2]] and sr_[0]['view'] == dict(region='L', from_preview='P', closeup='cuZ')
    assert len(sr_) == 1 and len(sk_) == 1
    with scratch() as td_:
        Wt = Path(td_)
        for nm, rj in (('P', dict(preview=dict(id='cuZ', page_origin=[150, 10]))), ('L', dict(page_box=[50, 10, 300, 20]))):
            (Wt / 'regions' / nm).mkdir(parents=True)
            H.write(Wt / 'regions' / nm / 'region.json', rj)
        (Wt / 'labels').mkdir()
        (Wt / 'labels' / 'L_edits.jsonl').write_text(json.dumps(dict(t='0', cls='notink', erase=False, radius=0,
                                                                        pts=[[0, 0], [3, 0]], view={})) + chr(10), encoding='utf-8')
        (Wt / 'labels' / 'P_edits.jsonl').write_text(json.dumps(dict(t='1', cls='ink', erase=False, radius=0,
                                                                        pts=[[2, 4], [6, 4]], view={})) + chr(10), encoding='utf-8')
        assert merge_preview_labels('cuZ', Wt, dict(preview='P'), dict(line='L'), (20, 300), native=False) == 1
        ink_ = np.asarray(Image.open(Wt / 'labels' / 'L_ink.png')) > 0
        notink_ = np.asarray(Image.open(Wt / 'labels' / 'L_notink.png')) > 0
        assert ink_[4, 102:107].all() and int(ink_.sum()) == 5 and notink_[0, 0:4].all()
        assert keep_preview_labels('cuZ', Wt, 'P') == ['P_edits.jsonl']
        assert (Wt / 'labels' / 'closeups' / 'cuZ' / 'preview' / 'P_edits.jsonl').exists()
        assert (Wt / 'labels' / 'P_edits.jsonl').read_bytes() == (Wt / 'labels' / 'closeups' / 'cuZ' / 'preview' / 'P_edits.jsonl').read_bytes()
    # 2026-10-13 (the user: "Go figure out the close-ups"): accepts and requests that failed.
    # (1) an accept never rebuilds a read-only saved version (history) of a strip, though it shares the sheet and the
    #     leaving piece (6246); previews stay out as before
    with scratch() as td:
        Wt = Path(td)

        def reg_(name, pieces, **kw):
            write_json(Wt / 'regions' / name / 'region.json', dict(name=name, sheet='S', fragments=[dict(piece=p) for p in pieces]))
            return dict(name=name, sheet='S', dir=f'regions/{name}', **kw)
        write_json(Wt / 'workspace.json', dict(regions=[
            reg_('L', [1]), reg_('M', [2]), reg_('N', [3]), reg_('P', [2], preview=dict(id='cuX')),
            reg_('M_history_ab', [2], pipeline_preview=dict(kind='history', source='M', readonly=True))]))
        assert affected_lines(Wt, dict(line='L', sheet='S', drop_pieces=[2])) == ['L', 'M']
    # (2) a request waits for another request's lock instead of failing after 30 s (6888, 7005, 7006); Windows only:
    #     a POSIX lock always waits
    if os.name == 'nt':
        import threading
        with scratch() as td:
            lk = Path(td) / 'request.lock'
            held, release = threading.Event(), threading.Event()

            def hold():
                with locked(lk):
                    held.set()
                    release.wait(10)
            th = threading.Thread(target=hold)
            th.start()
            assert held.wait(10)
            try:
                with locked(lk, timeout=0.3):
                    raise AssertionError('a held lock was taken')
            except RuntimeError:
                pass
            threading.Timer(0.5, release.set).start()
            t0 = time.monotonic()
            with locked(lk, timeout=REQUEST_LOCK_WAIT_S):
                waited = time.monotonic() - t0
            th.join()
            assert 0.2 <= waited < 10, waited
    # (3) a snapshot of a region whose metadata holds NaN is strict JSON with null (6924, 6981), and a snapshot that
    #     fails leaves no .building_ copy (7 had leaked, ~14 GB)
    with scratch() as td:
        Wt = Path(td)
        d = Wt / 'regions' / 'L'
        d.mkdir(parents=True)
        (d / 'region.json').write_text(json.dumps(dict(name='L', sheet='S', checks=dict(r=float('nan'), ok=0.5))),
                                       encoding='utf-8')
        (d / 'stack.npy').write_bytes(b'x')
        (Wt / 'labels').mkdir()
        write_json(Wt / 'workspace.json', dict(regions=[]))
        info = dict(H.read(d / 'region.json'), name='L', dir=str(d))
        real = artifacts.write

        def boom(p, v):
            raise OSError('simulated disk failure')
        artifacts.write = boom
        try:
            artifacts.snapshot_region(Wt, info, 'selftest')
            raise AssertionError('the simulated failure did not surface')
        except OSError:
            pass
        finally:
            artifacts.write = real
        assert not list((Wt / 'region_history').rglob('*.building_*'))
        rec = artifacts.snapshot_region(Wt, info, 'selftest')
        text = (Path(rec['region']['dir']) / 'region.json').read_text(encoding='utf-8')
        assert 'NaN' not in text and json.loads(text)['checks'] == dict(r=None, ok=0.5), text
        assert rec['region']['checks']['r'] is None
        assert [r['name'] for r in H.read(Wt / 'workspace.json')['regions']] == [rec['region']['name']]
    # (4) an accept's rebuild makes no base maps (6981: hours on its 4 CPU threads, holding the workspace): the old
    #     size's map leaves the pack whoever made it, the reversed control and other maps stay, and the maps follow in a
    #     one-thread card job of the close-up
    assert rebuild_argv(['L'])[-5:] == ['build', '--no-maps', '--no-migrate-labels', '--only', 'L']
    with scratch() as td:
        Wt = Path(td)
        d = Wt / 'regions' / 'L'
        (d / 'ft_maps').mkdir(parents=True)
        write_json(d / 'region.json', dict(name='L', checks=dict(base_sha256='ab' * 32, forward_share_ge_05=0.1, other=1)))
        np.save(d / 'base_prob.npy', np.zeros((2, 2), np.float16))
        (d / 'ft_maps' / 'L_k+00_base_tm3r.tif').write_bytes(b't')
        (d / 'ft_maps' / 'L_k+00_r65.tif').write_bytes(b'r')
        moved = retire_stale_base(Wt, 'L')
        assert sorted(moved) == ['L_k+00_base_tm3r.tif', 'base_prob.npy'], moved
        assert (d / 'superseded_base' / ('ab' * 6) / 'base_prob.npy').exists() and (d / 'ft_maps' / 'L_k+00_r65.tif').exists()
        assert H.read(d / 'region.json')['checks'] == dict(other=1)
        assert retire_stale_base(Wt, 'L') == []
    # (4b) 2026-10-31 (the user: "you don't see any ink on the line if any closeups have been applied to it"): a rebuilt
    #     line's base map is carried over -- staying fragments as they were, departed ones cleared, an arrived close-up
    #     from its checked preview (exact: map, base_prob.npy and checks); from the close-up's ink window when its preview
    #     has no map (interim: the map only, base_prob.npy moved aside, so the basemap job infers the line anew)
    sha_t = 'c' * 64
    rid = A.base_reverse_ids(sha_t)[0]

    def carry_scene(Wt, preview_map=True):
        d = Wt / 'regions' / 'L'
        (d / 'ft_maps').mkdir(parents=True)
        (d / 'maps').mkdir()
        before = dict(name='L', sheet='S', width=10, height=4, checks=dict(base_sha256=sha_t, base_source='inferred'),
                      fragments=[dict(piece=1, crop=[0, 0, 4, 4], source=[100, 0, 104, 4]),
                                 dict(piece=2, crop=[5, 0, 9, 4], source=[200, 0, 204, 4])])
        old = np.zeros((4, 10), np.uint8)
        old[:, 0:4], old[:, 5:9] = 10, 20
        tifffile.imwrite(d / 'ft_maps' / 'L_k+00_base_readerv2bq.tif', old)
        np.save(d / 'base_prob.npy', (old / 255).astype(np.float16))
        tifffile.imwrite(d / 'maps' / f'L_{rid}.tif', np.full((4, 10), 3, np.uint8))
        H.write(d / 'maps' / 'catalog.json', [dict(id=rid, file=f'L_{rid}.tif'), dict(id='other', file='L_other.tif')])
        H.write(d / 'region.json', dict(before, height=6, checks=dict(strip_page='x'), fragments=[
            before['fragments'][0], dict(piece=-1, closeup='cuA', crop=[5, 1, 9, 6], source=[1000, 0, 1004, 5])]))
        vm = np.full((6, 10), 255, np.uint8)
        vm[5, 9] = 0
        Image.fromarray(vm).save(d / 'valid.png')
        (Wt / 'closeups' / 'cuA').mkdir(parents=True)
        H.write(Wt / 'closeups' / 'cuA' / 'state.json', dict(preview='P'))
        p = Wt / 'regions' / 'P'
        (p / 'ft_maps').mkdir(parents=True)
        (p / 'maps').mkdir()
        H.write(p / 'region.json', dict(name='P', checks=dict(base_sha256=sha_t), fragments=[
            dict(piece=-1, closeup='cuA', crop=[1, 1, 5, 6], source=[1000, 0, 1004, 5])]))
        pm = np.zeros((6, 6), np.uint8)
        pm[1:6, 1:5] = 200
        if preview_map:
            tifffile.imwrite(p / 'ft_maps' / 'P_k+00_base_readerv2bq.tif', pm)
            np.save(p / 'base_prob.npy', (pm / 255).astype(np.float16))
        tifffile.imwrite(p / 'maps' / f'P_{rid}.tif', np.where(pm > 0, 7, 0).astype(np.uint8))
        H.write(p / 'maps' / 'catalog.json', [dict(id=rid, file=f'P_{rid}.tif')])
        blk = Wt / 'block.tif'                           # the close-up's ink window, as the sheet's sidecar lists it
        tifffile.imwrite(blk, np.full((5, 4), 150, np.uint8))
        raster = Wt / 'S_bq.tif'
        H.write(Path(f'{raster}.closeups.json'), dict(blocks=[dict(id='cuA', col0=1000, path=rel(blk))]))
        return d, before, raster
    with scratch() as td:
        Wt = Path(td)
        d, before, raster = carry_scene(Wt)
        how, note = fit_base_map(Wt, 'L', before, sha_t, ink_raster=raster, native=False)
        a = tifffile.imread(d / 'ft_maps' / 'L_k+00_base_readerv2bq.tif')
        pb = np.load(d / 'base_prob.npy')
        rv = tifffile.imread(d / 'maps' / f'L_{rid}.tif')
        info = H.read(d / 'region.json')
        assert how == 'exact' and a.shape == (6, 10) and pb.shape == (6, 10) and rv.shape == (6, 10), (how, note)
        assert (a[0:4, 0:4] == 10).all() and (a[0, 5:9] == 0).all() and (a[1:6, 5:9] == 200).all(), a
        assert (a[4:6, 0:4] == 0).all() and a[5, 9] == 0 and (a[:, 4] == 0).all()
        assert np.array_equal(pb, np.where(a == 10, np.float16(10 / 255), np.where(a == 200, np.float16(200 / 255), 0)).astype(pb.dtype))
        assert (rv[0:4, 0:4] == 3).all() and (rv[1:6, 5:9] == 7).all() and (rv[0, 5:9] == 0).all()
        ch = info['checks']
        assert ch['base_sha256'] == sha_t and ch['base_source'] == 'inferred' and ch['strip_page'] == 'x'
        assert ch['base_fit']['exact'] is True and ch['base_fit']['arrived'] == [['cuA', 'preview']], ch
        assert ch['base_fit']['departed'] == [[2, None]] and abs(ch['forward_share_ge_05'] - 20 / 59) < 1e-9, ch
        assert [e['id'] for e in H.read(d / 'maps' / 'catalog.json')] == [rid, 'other']
        assert basemap_infos(Wt, ['L', 'gone'])[0]['checks']['base_fit']['exact'] is True    # an exact map keeps its record
        assert basemap_lines(dict(rebuilt=['L', 'M'], basemap_lines=['M'])) == ['M']
        assert basemap_lines(dict(rebuilt=['L'])) == ['L'] and basemap_lines(dict(rebuilt=['L'], basemap_lines=[])) == []
    with scratch() as td:
        Wt = Path(td)
        d, before, raster = carry_scene(Wt, preview_map=False)
        how, note = fit_base_map(Wt, 'L', before, sha_t, ink_raster=raster, native=False)
        a = tifffile.imread(d / 'ft_maps' / 'L_k+00_base_readerv2bq.tif')
        ch = H.read(d / 'region.json')['checks']
        assert how == 'interim' and (a[1:6, 5:9] == 150).all() and (a[0:4, 0:4] == 10).all(), (how, note, a)
        assert not (d / 'base_prob.npy').exists() and len(list((d / 'superseded_base').glob('carried_*/base_prob.npy'))) == 1
        assert ch['base_sha256'] == sha_t and ch['base_fit']['exact'] is False and 'forward_share_ge_05' not in ch
        assert ch['base_fit']['arrived'] == [['cuA', 'ink window']]
        assert A.base_made_by(dict(checks=ch)) == sha_t            # base_maps' retire_base keeps it on screen meanwhile
        interim = basemap_infos(Wt, ['L'])[0]
        assert interim['checks']['base_fit']['exact'] is False
        assert A.retire_base(d, interim, sha_t, 'other conditioning') == []
        assert (d / 'ft_maps' / 'L_k+00_base_readerv2bq.tif').is_file()
    with scratch() as td:                                # refused: a moved piece; another checkpoint's map
        Wt = Path(td)
        d, before, raster = carry_scene(Wt)
        info = H.read(d / 'region.json')
        info['fragments'][0] = dict(piece=1, crop=[0, 2, 4, 6], source=[100, 0, 104, 4])
        H.write(d / 'region.json', info)
        assert fit_base_map(Wt, 'L', before, sha_t, ink_raster=raster, native=False)[0] is None
        assert fit_base_map(Wt, 'L', dict(before, checks=dict(base_sha256='d' * 64)), sha_t, native=False)[0] is None
        assert tifffile.imread(d / 'ft_maps' / 'L_k+00_base_readerv2bq.tif').shape == (4, 10)    # nothing written
        assert (d / 'base_prob.npy').exists() and 'base_fit' not in H.read(d / 'region.json').get('checks', {})
    # (4c) 2026-10-31 (95dcd9, bea618: "Go figure out those failures"): an accept whose expanded destination a close-up
    #     applied since planning now covers is planned again against the live line -- same window, moved below what it
    #     meets -- and the preview's strokes on the close-up follow it; a stroke crossing its edge refuses
    cur = dict(page_box=[100, 1000, 50, 20], fragments=[
        dict(piece=1, crop=[0, 0, 10, 10], source=[0, 0, 10, 10]),                  # stays
        dict(piece=2, crop=[20, 0, 30, 10], source=[20, 0, 30, 10]),                # the patch removes it
        dict(piece=-1, closeup='cuN', crop=[12, 10, 40, 20], source=[90, 0, 118, 10]),   # applied since planning
        dict(piece=-1, closeup='cuP', crop=[0, 10, 8, 20], source=[70, 0, 78, 10])])     # this close-up, retried
    pt = dict(id='cuP', page_rect=[118, 1010, 130, 1016], replace_page_rect=[120, 1000, 130, 1010], drop_pieces=[2],
              window_canvas=[0, 0, 12, 6], fit=dict(window_plan=dict(window=[0, 0, 12, 6])))
    assert [f.get('closeup') for f in destination_collisions(cur, pt)] == ['cuN']
    assert destination_collisions(cur, pt, [100, 1030, 112, 1036]) == []
    assert destination_collisions(cur, dict(pt, replaces_closeups=['cuN'])) == []
    with scratch() as td:
        Wt = Path(td)
        (Wt / 'regions' / 'L').mkdir(parents=True)
        H.write(Wt / 'regions' / 'L' / 'region.json', cur)
        saved = Wt / 'plan_input.json'
        write_json(saved, dict(window=[0, 0, 12, 6], page_rect=[118, 1010, 130, 1016], obstacles=[]))
        pt['fit']['window_plan']['input'] = rel(saved)
        seen, real_plan = [], plan_window

        def fake_plan(data, folder, stem, window=None):     # the planner's rule: down past every obstacle met
            seen.append(data['obstacles'])
            x0, y0, x1, y1 = data['page_rect']
            moved_ = True
            while moved_:
                moved_ = False
                for a, b, c, e in data['obstacles']:
                    if x0 < c and a < x1 and y0 < e and b < y1:
                        y1, y0, moved_ = e + (y1 - y0), e, True
            return dict(window=window or data['window'], page_rect=[x0, y0, x1, y1]), saved
        try:
            globals()['plan_window'] = fake_plan
            req_t = dict(line='L', drop_pieces=[2])
            mp, mv = settle_destination('cuP', Wt, req_t, pt)
            assert mp['page_rect'] == [118, 1020, 130, 1026] and mv['page_rect_before'] == [118, 1010, 130, 1016], mv
            assert mv['because'] == [[-1, 'cuN']] and mp['destination_moved'] == mv and pt['page_rect'] == [118, 1010, 130, 1016]
            assert sorted(seen[0]) == sorted([[100, 1000, 110, 1010], [112, 1010, 140, 1020]]), seen  # not 2, not cuP
            assert settle_destination('cuP', Wt, req_t, dict(pt, page_rect=[100, 1030, 112, 1036])) == \
                (dict(pt, page_rect=[100, 1030, 112, 1036]), None)                          # nothing covers it: kept
            globals()['plan_window'] = lambda data, folder, stem: fake_plan(data, folder, stem, window=[0, 0, 13, 6])
            try:
                settle_destination('cuP', Wt, req_t, pt)
                raise AssertionError('a re-plan that changed the window was taken')
            except ValueError:
                pass
        finally:
            globals()['plan_window'] = real_plan
    e_in = dict(t='i', cls='ink', erase=False, radius=0, pts=[[3, 12], [6, 12]], view={})
    e_out = dict(t='o', cls='ink', erase=False, radius=0, pts=[[30, 2], [33, 2]], view={})
    e_cross = dict(t='x', cls='ink', erase=False, radius=0, pts=[[1, 12], [9, 12]], view={})
    assert [stroke_side(e, [2, 10, 8, 16]) for e in (e_in, e_out, e_cross)] == ['in', 'out', 'both']
    assert stroke_side(dict(e_in, radius=2), [2, 10, 8, 16]) == 'both'
    sp_, sk_ = shift_preview_records([e_out, e_in], 100, 0, 'L', 'P', 'cuZ', [2, 10, 8, 16], (5, 10))
    assert [r['pts'] for r in sp_] == [[[130, 2], [133, 2]], [[108, 22], [111, 22]]] and sk_ == []   # order kept
    assert shift_preview_records([e_in], 100, 0, 'L', 'P', 'cuZ')[0][0]['pts'] == [[103, 12], [106, 12]]
    try:
        shift_preview_records([e_cross], 100, 0, 'L', 'P', 'cuZ', [2, 10, 8, 16], (5, 10))
        raise AssertionError('a stroke crossing the moved close-up was carried')
    except ValueError:
        pass
    sm = dict(destination_moved=dict(page_rect_before=[118, 1010, 130, 1016], page_rect=[118, 1020, 130, 1026]))
    assert preview_move(sm, 'cuP', dict(fragments=[dict(piece=-1, closeup='cuP', crop=[2, 10, 8, 16])])) == \
        ([2, 10, 8, 16], (0, 10))
    assert preview_move({}, 'cuP', dict(fragments=[])) == (None, (0, 0))
    assert preview_move(dict(destination_moved=None), 'cuP', dict(fragments=[])) == (None, (0, 0))
    # (5) a closeup claim follows its sheet's measured peaks (five PHerc0211 fix2 close-ups at the paged 56 GB peaked at
    #     65-83 GB each and exhausted the machine's commit): margin over the highest, in BOTH directions since
    #     2026-10-25 (the PHerc0358 32^3 measured 14.3 GB and kept claiming the 56-76 GB default at the head of the
    #     queue), floored at CLOSEUP_MIN_GB, capped; a sheet without peaks keeps the default
    xd = dict(layout='nowhere')                           # no tools: the whole-read default
    whole = next(r for s, r, _ in STEPS if s == 'closeup')['mem_gb']
    assert closeup_claim_gb('S', xd, peaks={}) == whole
    assert closeup_claim_gb('S', xd, peaks={'S': [50.0, 82.7]}) == math.ceil(82.7 * CLOSEUP_PEAK_MARGIN)
    assert closeup_claim_gb('S', xd, peaks={'S': [10.0]}) == CLOSEUP_MIN_GB
    assert closeup_claim_gb('S', xd, peaks={'S': [30.0]}) == math.ceil(30.0 * CLOSEUP_PEAK_MARGIN)
    assert closeup_claim_gb('S', xd, peaks={'S': [500.0]}) == CLOSEUP_MAX_GB
    assert closeup_claim_gb('T', xd, peaks={'S': [82.7]}) == whole
    # every submitted step carries the orchestrator's automatic sizing, keyed by step and sheet
    mm = measured_memory(dict(mem_gb=40, threads=16, gpu='none'), 'fiber_complete', 'S')
    assert mm == dict(mem_gb=40, threads=16, gpu='none', slots=[], mem_mode='auto', mem_key='closeup:fiber_complete:S',
                      mem_tolerance='low', mem_max_gb=float(CLOSEUP_MAX_GB)), mm
    with scratch() as td:
        pp = Path(td) / 'closeup_peaks.json'
        for k in range(25):
            add_peak(pp, 'S', 40 + k)
        assert H.read(pp)['S'] == [float(40 + k) for k in range(5, 25)]
        assert add_peak(pp, 'T', 51.26) == [51.3] and len(H.read(pp)['S']) == 20
    # (6) the workspace lock (2026-10-13; job 6981; the user: "don't let close-ups allocate a claim to 32GB of memory
    #     when they're still waiting for a close-up writer"): a holder that is gone is taken over at once; a live
    #     holder's lock is waited for with the claim at WAIT_CLAIM_GB and given back; a young empty lock is being written
    with scratch() as td:
        lk = Path(td) / 'workspace.lock'
        gone = subprocess.Popen([sys.executable, '-c', 'pass'])
        gone.wait()
        lk.write_text(f'{gone.pid} {H.now()} 12345')
        t0 = time.time()
        with Lock(lk, wait_s=5):
            assert lk.read_text().split()[0] == str(os.getpid())
        assert time.time() - t0 < 3 and not lk.exists()
        calls, real = [], (orch_claim_gb, orch_set_claim)
        g = globals()
        g['orch_claim_gb'] = lambda jid: 24.0
        g['orch_set_claim'] = lambda jid, gb, why: calls.append(gb)
        had = os.environ.get('ORCH_JOB_ID')
        os.environ['ORCH_JOB_ID'] = '424242'
        try:
            lk.write_text(f'{os.getpid()} {H.now()} {proc_created(os.getpid())}')
            try:
                with Lock(lk, wait_s=1):
                    raise AssertionError('a live holder was taken over')
            except SystemExit:
                pass
            assert calls == [WAIT_CLAIM_GB, 24.0], calls
            lk.write_text('')
            try:
                with Lock(lk, wait_s=1):
                    raise AssertionError('a young empty lock was taken over')
            except SystemExit:
                pass
            # 2026-11-20 (the user: "close-ups should not fail waiting on the lock"): wait_s=None waits out a live holder
            # for as long as it holds; a limited wait that gives up says it only waited
            import threading
            lk.write_text(f'{os.getpid()} {H.now()} {proc_created(os.getpid())}')
            threading.Timer(3.0, lambda: lk.unlink(missing_ok=True)).start()
            t1 = time.time()
            with Lock(lk, wait_s=None):
                assert lk.read_text().split()[0] == str(os.getpid())
            assert 2.5 < time.time() - t1 < 60 and not lk.exists(), time.time() - t1
            lk.write_text(f'{os.getpid()} {H.now()} {proc_created(os.getpid())}')
            try:
                with Lock(lk, wait_s=1):
                    raise AssertionError('a live holder was taken over')
            except SystemExit as e:
                assert 'gave up waiting for this lock' in str(e) and 'did not fail' in str(e), str(e)
            lk.unlink(missing_ok=True)
            # 2026-11-20: a native check that could not read the layers report (an append replacing it) runs again; any
            # other outcome, and a report that stays unreadable, comes back as it was
            from types import SimpleNamespace as _NS
            busy = _NS(stdout='{"status": "failed", "error": "cannot read the layers report x: cannot open file"}', stderr='')
            done = _NS(stdout='{"status": "checked"}', stderr='')
            other = _NS(stdout='{"status": "failed", "error": "something else"}', stderr='')
            seq, notes = [busy, busy, done], []
            got = run_reading_report(lambda: seq.pop(0), pause_s=0, note=notes.append)
            assert got is done and notes == [1, 2] and not seq, (got, notes)
            runs = []
            got = run_reading_report(lambda: runs.append(1) or busy, tries=3, pause_s=0)
            assert got is busy and len(runs) == 3
            runs.clear()
            got = run_reading_report(lambda: runs.append(1) or other, pause_s=0)
            assert got is other and len(runs) == 1
            # 2026-11-20: an append waits while its drive is below the floor, and goes on once space is back
            frees = [50e9, 80e9, 130e9]
            got = wait_for_disk(td, min_free_gb=120, poll_s=0, note_s=0, usage=lambda p: _NS(free=frees.pop(0)))
            assert got == 130 and not frees, (got, frees)
            assert wait_for_disk(td, min_free_gb=1, poll_s=0, usage=lambda p: _NS(free=5e9)) == 5
            # A request raises its own claim when needed, never lowers it. Its mask tiles are bounded.
            calls.clear()
            assert request_memory_gb(dict(width=326043, height=31556)) == 3.0
            claim_own_memory(35.0, 'test')
            claim_own_memory(10.0, 'test')                                 # below the 24 GB the stub holds: kept
            assert calls == [35.0], calls
        finally:
            g['orch_claim_gb'], g['orch_set_claim'] = real
            if had is None:
                os.environ.pop('ORCH_JOB_ID', None)
            else:
                os.environ['ORCH_JOB_ID'] = had
            lk.unlink(missing_ok=True)
    # (7) a child that crashed and then hangs (6981: CUDA OOM, stuck in the GPU driver) fails its step at once; a child
    #     that printed a handled traceback and goes on, and one that exits on its own, keep their exit codes
    with scratch() as td:
        lg = Path(td) / 'child.log'
        hang = ('import sys, time; print("Traceback (most recent call last):"); print("  File x, line 1"); '
                'print("torch.AcceleratorError: CUDA error: out of memory"); print("Search for cudaError"); '
                'sys.stdout.flush(); time.sleep(120)')
        t0 = time.time()
        assert run_watched([sys.executable, '-c', hang], lg, stall_s=2) == 1 and time.time() - t0 < 30
        goes_on = ('import sys, time; print("Traceback (most recent call last):"); print("ValueError: handled"); '
                   'sys.stdout.flush()\nfor k in range(12):\n    time.sleep(1); print(k, flush=True)')
        assert run_watched([sys.executable, '-c', goes_on], lg, stall_s=2) == 0
        assert run_watched([sys.executable, '-c', 'raise SystemExit(3)'], lg, stall_s=2) == 3
    # strip_depth_restored (2026-11-04, cu20261104T035116Z_9542be): a depth-normalized block's cell outside its export's
    # inward sheet mask is restored (1); 'cu:' windows, unnormalized blocks, cells off a block and columns past the last
    # block are served as rendered (0); a missing export mask is unknown (-1) -- as closeup_place's cpt_strip_restored.
    # Those stacks run reversed against the close-up's: put back in order, a mirrored share no longer reads as a squeeze.
    with scratch() as td:
        R = Path(td)
        mask = np.full((4, 10), 255, np.uint8)
        mask[1, 2] = mask[3, 9] = 0
        tifffile.imwrite(R / 'mask0.tif', mask)
        for name, m in (('led0', 'mask0.tif'), ('led1', 'mask0.tif'), ('led3', 'missing_mask.tif')):
            write_json(R / f'{name}.json', dict(sheet_mask=str(R / m), sheet_grid=dict(shape_hw=[4, 10])))
        write_json(R / 'report.json', dict(blocks=[
            dict(k=0, col0=0, col1=10, ledger=str(R / 'led0.json'), depth_normalization=True),
            dict(k='cu:x', col0=20, col1=30, ledger=str(R / 'led0.json'), depth_normalization=True),
            dict(k=1, col0=10, col1=20, ledger=str(R / 'led1.json'), depth_normalization=False),
            dict(k=3, col0=30, col1=40, ledger=str(R / 'led3.json'), depth_normalization=True)]))
        got = strip_depth_restored(R / 'report.json', [1, 0, 3, 5, 1, 1, 1, 1, 2], [2, 2, 9, 2, 12, 25, 33, 45, -1])
        assert got.tolist() == [1, 0, 1, 0, 0, 0, -1, 0, 0], got
        assert strip_depth_restored(R / 'report.json', [], []).size == 0
        k = np.arange(21, dtype=np.float64)
        prof = 100 + 20 * np.exp(-0.5 * ((k - 9.5) / 1.5) ** 2) - 12 * np.exp(-0.5 * ((k - 14) / 1.5) ** 2)
        sb_ = np.repeat(prof[:, None], 200, 1) + np.random.default_rng(3).normal(0, 1, (21, 200))
        sa_ = sb_.copy()
        flip = np.zeros(200, np.int8)
        flip[:60] = 1
        sa_[:, flip == 1] = sa_[::-1][:, flip == 1]          # served reversed, as the converter's restored cells
        assert depth_scale(sa_.mean(1), sb_.mean(1))['scale'] != 1.0
        sa_[:, flip == 1] = sa_[::-1][:, flip == 1]
        assert depth_scale(sa_.mean(1), sb_.mean(1))['scale'] == 1.0
    sp = basemap_spec('cuB', ['L', 'M'])
    assert sp['argv'][-2:] == ['basemap', 'cuB'] and sp['resources']['gpu'] != 'none' and sp['resources']['threads'] == 1
    assert 'basemap' in sp['tags'] and 'cuB' in sp['tags'] and sp['priority'] == 9 and sp['owner'] == 'annotator'
    print('closeup_splice selftest: PASS')
    return 0


def main(argv):
    if argv == ['--selftest']:
        return selftest()
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == 'request':                                  # request <line> x0 y0 x1 y1 [--improve <hours>]
        imp = float(rest[rest.index('--improve') + 1]) if '--improve' in rest else None
        grow = float(rest[rest.index('--grow-mm') + 1]) if '--grow-mm' in rest else 0
        operation = rest[rest.index('--operation') + 1] if '--operation' in rest else 'closeup'
        return cmd_request(*rest[:5], submit='--no-submit' not in rest, hold_stage='--hold-stage' in rest,
                           improve_h=imp, grow_mm=grow, operation=operation)
    if cmd == 'regenerate' and rest:
        return cmd_regenerate(rest[0], float(rest[1]) if len(rest) > 1 else 0)
    if cmd == 'repair' and len(rest)==8 and rest[1]=='--region' and rest[3]=='--rect':
        import closeup_repair
        print(closeup_repair.request(sys.modules[__name__],rest[0],rest[2],list(map(int,rest[4:8]))),flush=True)
        return 0
    if cmd == 'recomplete' and (len(rest) == 1 or (len(rest) == 3 and rest[1] == '--passes')):
        print(cmd_recomplete(rest[0], int(rest[2]) if len(rest) == 3 else None), flush=True)
        return 0
    if cmd == 'realign' and len(rest) == 1:
        print(cmd_recomplete(rest[0], realign=True), flush=True)
        return 0
    if cmd == 'retry' and len(rest) == 1:
        return cmd_retry(rest[0])
    if cmd == 'rotate' and len(rest) == 4 and rest[2] == '--from-preview':
        import closeup_orientation
        return closeup_orientation.rotate(sys.modules[__name__], rest[0], int(rest[1]), rest[3])
    if cmd == 'resume-request' and rest and all(x in ('--no-submit','--hold-stage') for x in rest[1:]):
        return cmd_resume_request(rest[0],submit='--no-submit' not in rest,hold_stage='--hold-stage' in rest)
    if cmd == 'cancel' and len(rest) == 1:
        return cmd_cancel(rest[0])
    if cmd == 'improve-job' and len(rest) >= 1:           # improve-job <id> [hours]: the improve job for a close-up
        r_ = H.read(cdir(rest[0]) / 'request.json')
        set_state(rest[0], improve_job=submit_improve(rest[0], r_, float(rest[1]) if len(rest) > 1 else 2.0)['improve'])
        return 0
    if cmd == 'status':
        return cmd_status()
    if cmd == 'purge-removed':                           # purge-removed --plan|--apply <plan.json>: removed close-ups
        import closeup_purge
        return closeup_purge.main(sys.modules[__name__], rest)
    if cmd == 'audit':
        return cmd_audit(rest)
    if cmd == 'fix-ct':
        return cmd_fix_ct(rest)
    if cmd == 'reink-all':
        return cmd_reink_all()
    if cmd == 'keep-current':
        return cmd_keep_current(*rest[:1])
    if cmd == 'restore-pieces' and rest:
        return cmd_restore_pieces(rest[0], erase_stale='--erase-stale' in rest)
    if cmd == 'remap-ft' and len(rest) == 1:
        return cmd_remap_ft(rest[0])
    if cmd == 'regrow' and rest:
        return cmd_regrow(rest)
    if cmd == 'improve' and rest:                         # improve <id> [hours]
        return cmd_improve(rest[0], *rest[1:2])
    if cmd == 'improve-stop' and len(rest) == 1:          # the improve loop ends after its current round
        imp = dict(state(rest[0]).get('improve') or {}, stop=True)
        set_state(rest[0], improve=imp)
        return 0
    if cmd == 'basemap' and len(rest) == 1:              # basemap <id>: the base maps of the lines its accept rebuilt
        return cmd_basemap(rest[0])
    if cmd == 'carry-base' and len(rest) == 3 and rest[1] == '--from':   # carry-base <line> --from <region dir>
        return cmd_carry_base(rest[0], rest[2])
    if cmd == 'ctbase' and rest:                          # ctbase <id> [<id> ...]: the CT drafts' base maps
        return cmd_ctbase(*rest)
    if cmd == 'preview-maps' and len(rest) == 2:
        import closeup_preview_maps
        return closeup_preview_maps.run(sys.modules[__name__], *rest)
    if cmd == 'compare' and len(rest) == 2:
        import closeup_comparison
        return closeup_comparison.run(sys.modules[__name__], *rest)
    if cmd == 'map-wait' and len(rest) in (2,3):
        import closeup_preview_maps
        return closeup_preview_maps.wait(sys.modules[__name__], *rest)
    if cmd == 'accept' and '--labels-done' in rest:      # accept <id> --labels-done <line> ...: the annotator erased them
        i = rest.index('--labels-done')
        return cmd_accept(rest[0], labels_done=rest[i + 1:])
    fn = dict(closeup=cmd_closeup, render=cmd_render, preview=cmd_preview, ink=cmd_ink, stage=cmd_stage, accept=cmd_accept,
              override_audit=cmd_override_audit,
              discard=cmd_discard).get(cmd)
    if cmd in fibers.STAGES:
        fn = lambda cid: cmd_fiber(cid, cmd)
    if cmd == 'quadribbon':
        import closeup_repair
        fn = lambda cid: closeup_repair.run(sys.modules[__name__],cid)
    if cmd == 'snap':                                    # a snapped draft's first step (closeup_snap.py)
        import closeup_snap
        fn = lambda cid: closeup_snap.run(sys.modules[__name__], cid)
    if fn is None or len(rest) != 1:
        print(__doc__)
        return 2
    try:
        cid = rest[0]
        req = H.read(cdir(cid) / 'request.json')
        rect = req['rect']
        progress = Progress(cdir(cid) / 'progress.json', pixels=(rect[2]-rect[0])*(rect[3]-rect[1]))
        with progress.stage(cmd, {'quadribbon': 'Repairing flattening', 'snap': 'Snapping to the papyrus face'}.get(cmd)
                            or fibers.STAGE_LABELS.get(cmd)):
            rc = fn(cid)
        if rc == 0 and cmd in [s for s, _, _ in fibers.request_steps(req, STEPS)] and not discarded(cid):
            steps=[s for s,_,_ in fibers.request_steps(req,STEPS)]
            if steps[steps.index(cmd)+1:steps.index(cmd)+2]==['render']:
                refresh_render_resources(cid,req)
            write_json(cdir(cid) / (cmd + '.done.json'), dict(utc=H.now()))
            draft = cdir(cid) / 'ct_previews' / best_area(cid) / 'region.json'
            if cmd == 'ink' and draft.exists():
                _, sub, name, tag = closeup_outputs(cid)
                artifacts.add_ink(H.read(draft), sub / 'ink' / f'{name}_{tag}.tif')
        return rc
    except BaseException as e:
        # an offloaded step whose machine could not take it (exit 75; scripts/orchestrator/offload.py): the orchestrator
        # runs it again here under its id, so the close-up has not failed -- the annotator must not offer a retry
        requeued = isinstance(e, SystemExit) and e.code == 75 and bool(os.environ.get('ORCH_MACHINE'))
        if requeued:
            log(f'{rest[0]}: {cmd} could not run on {os.environ["ORCH_MACHINE"]} ({e}); the orchestrator runs it again here')
        elif cmd in ('closeup', 'quadribbon', 'snap', 'render', 'preview', 'ink', 'stage', *fibers.STAGES) and not discarded(rest[0]):
            set_state(rest[0], state='failed', failed_step=cmd, error=str(e)[:500], failed_utc=H.now())
        raise


if __name__ == '__main__':
    import orch_failfast                                  # an uncaught error ends the job at once (user 2026-10-13)
    orch_failfast.install()
    sys.exit(main(sys.argv[1:]))
