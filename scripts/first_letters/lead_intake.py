"""Annotator intake of a region job's reviewed sheet (2026-10-05 pivot: "run them through vc_render_tifxyz and then ink
detect on that ... and move them both into annotation").  Waits for the job's (or sub-run's) review marker, writes the
two readerv2_vcrender configs of the sheet (G12k = the annotator's base, I24k = its overlay; templates = the PHerc1203
umbcand1 pair), then runs output/ink_vcrender_20260929/run_vcrender_sequential.py: G12k with main,ctpage,sheetvol, then
I24k with main.  Visuals and maps come only from villa vc_render_tifxyz (user rule 2026-10-04).  The annotator's own
config edit, `readerv2_annotate.py build --only <lines>` and the 8765 restart stay manual (a restart drops live
retrains).

    python/.venv/Scripts/python.exe scripts/first_letters/lead_intake.py <job.json> <prefix|-> <box> <sheet name>
        prefix: '-' for the job's main chain, '<subrun>_' for a sub-run (e.g. squares_)
    python/.venv/Scripts/python.exe scripts/first_letters/lead_intake.py <job.json> <prefix|-> <box> <sheet name>
        --blocks <annotator prefix> [--overlays readerv2,I24k] [<target location json> ...]
    python/.venv/Scripts/python.exe scripts/first_letters/lead_intake.py --selftest

--blocks (2026-10-06, the PHerc0211 21^3 squares sheet): a sheet too wide to infer whole (G12k crashed 0xC000070A on
the 8x14x14 sheet) is read by the job's own block-mode inkall (scripts/ink/region_ink_all.py), and the annotator takes
those maps instead of a second, whole-sheet inference: wait for the run's G12k / reader-v2 / I24k maps, then
readerv2_vcrender.py export (main --stop-after export) and ctpage,sheetvol (the 21-layer volume, verified against the
block renders: control blocks_from), hard links of the block products under the annotator's names, the plain and
depth-window maps composed by the run's sheet_layers --sheet-compose (C), the readerv2_annotate.json sheet entry (and
lead_areas: every ledger piece holding a point of the given target location files -- tracked, NOT held out of
training: user 2026-10-07 "annotate everything and see where letters go, then as a post-process specify no-train
regions"), and `build --only` of its lines.  The native annotator picks new lines up by itself.  CT-first
(2026-10-13): when the composed G12k map is not there yet, the lines go in with the CT alone and `--refresh-maps`
adds their maps once it lands; the base maps (TM3 since 2026-10-12) are left to a `basemaps` GPU job
(annotate_builds).
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/ink'))
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names
PY = TE.venv_python()
TEMPLATES = {name: TE.config_file(f'configs/ink/readerv2_vcrender_{name}.json')
             for name in ('G12k', 'I24k')}
RUNNER = ROOT / 'scripts/ink/run_vcrender_sequential.py'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def rel(p):
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def job_strip_name(job):
    """region_job.py strip(): the main chain's strip page name."""
    return f'{job["scroll"]}_{job["id"].split("_", 1)[1]}_{job["label"]}'


def vc_config(template, job, prefix, box, sheet, layout, tag):
    """One readerv2_vcrender config of the sheet from a template config (model/vc_render/inference blocks kept)."""
    exp = ROOT / job['exp']
    c = dict(template)
    c['_doc'] = (f'2026-10-05 pivot (scripts/first_letters/lead_intake.py): the {job["scroll"]} region job '
                 f'{job["id"]}{" sub-run " + prefix[:-1] if prefix else ""} reviewed sheet rendered by the frozen '
                 f'vc_render_tifxyz and read by {tag}, for the annotator (user: "move them both into annotation").')
    c['boxes'] = [box]
    c['block_mask'] = bool(job.get('ink_all', {}).get('block_mask', False))
    c['controls'] = [dict(box=box, name=sheet, role=f'{job["scroll"]} {job["id"]} {prefix[:-1] or job["label"]} '
                                                    f'(lead expansion 2026-10-05)',
                          layout=rel(layout), raw=job['raw_zarr'], axis=rel(exp / 'axis.csv'),
                          voxel_um=job['voxel_um'])]
    strips = dict(c['strips'])
    strips['ct_ledger_files'] = {}
    if not prefix:                                  # the main chain has the job's own CT strip page
        strips['ct_ledger_files'] = {sheet: rel(exp / 'strip' / f'{job_strip_name(job)}_strip.json')}
    c['strips'] = strips
    tagl = job['id']
    lay = exp / f'{prefix}layers'
    c['compare'] = dict(c['compare'], layer_runs=[], maps={}, layer_volumes={
        box: dict(zarr=rel(lay / f'{tagl}_layers.zarr'), mask=rel(lay / f'{tagl}_layers_mask.tif'))})
    c['_readme_note'] = [f'Model: {tag}. {job["scroll"]} {job["id"]} {prefix[:-1] or job["label"]} (lead intake '
                         f'2026-10-05), for the annotator.']
    return c


def wait_review(job, prefix):
    m = ROOT / job['exp'] / 'stages' / f'{prefix}review.json'
    said = False
    while True:
        if m.exists():
            r = read(m)
            if r.get('status') == 'complete' or ('layout' in r and r.get('status') is None):
                return r
            if r.get('status') == 'failed':
                raise SystemExit(f'{m.name} failed')
        if not said:
            print(f'[{now()}] waiting for {m}', flush=True)
            claim_gb(INTAKE_IDLE_GB, f'waiting for {m.name}')
            said = True
        time.sleep(60)


def run(cfg_path, stages, log):
    with open(log, 'ab') as lf:
        return subprocess.run([str(PY), '-u', str(RUNNER), str(cfg_path), stages], cwd=str(ROOT), stdout=lf,
                              stderr=subprocess.STDOUT).returncode


def main(argv):
    job_path, prefix, box, sheet = argv
    prefix = '' if prefix == '-' else prefix
    job = read(ROOT / job_path)
    r = wait_review(job, prefix)
    layout = Path(r['layout'])
    print(f'[{now()}] review complete: layout {layout}', flush=True)
    out_dir = ROOT / 'output/ink_vcrender_20260929/boxes' / box
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = dict(job=job_path, prefix=prefix, box=box, sheet=sheet, layout=str(layout), started=now(), steps=[])
    for tag, stages in (('G12k', 'main,ctpage,sheetvol'), ('I24k', 'main')):
        cfg_path = ROOT / 'configs/ink' / f'readerv2_vcrender_{box.lower()}{"" if tag == "G12k" else "_I24k"}.json'
        if not cfg_path.exists():
            c = vc_config(read(TEMPLATES[tag]), job, prefix, box, sheet, layout, tag)
            cfg_path.write_text(json.dumps(c, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        t = time.time()
        rc = run(cfg_path, stages, out_dir / f'intake_{tag}.log')
        receipt = out_dir / ('receipt.json' if tag == 'G12k' else f'receipt_{tag}.json')
        err = read(receipt).get('error') if receipt.exists() else 'no receipt'
        rec['steps'].append(dict(model=tag, config=rel(cfg_path), stages=stages, exit=rc, box_error=err,
                                 seconds=round(time.time() - t)))
        print(f'[{now()}] {tag}: runner exit {rc} (exit 1 can be another box of the shared index), box error {err}',
              flush=True)
        if err:
            break
    rec['finished'] = now()
    (out_dir / 'lead_intake.json').write_text(json.dumps(rec, indent=1) + '\n')
    ok = all(not s['box_error'] for s in rec['steps']) and len(rec['steps']) == 2
    print(f'[{now()}] INTAKE {"READY" if ok else "FAILED"} {sheet} (box {box})', flush=True)
    return 0 if ok else 1


ANNOTATE = TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG')
VCDRIVER = ROOT / 'scripts/ink/readerv2_vcrender.py'
# 2026-10-13 (user: "the idle intake job needs one thread"; "Threads should be used when work is, genuinely,
# multi-threaded, and when we have that much work being done on each thread"): an intake is ONE thread -- every intake
# so far averaged 0.05-0.62 cores (orchestrator jobs 3408, 4902, 5761, 6065: links, I/O-bound sheet merges and pack
# builds) -- and its memory claim follows its phase: the measured peak while it merges or builds (19-46 GB), 1 GB while
# it waits hours for an ink run's files (6065 held 8 threads and 32 GB through 5 h of waiting).  The orchestrator
# changes a running job's memory claim (POST /api/jobs/ID/claim), never its threads.
INTAKE_THREADS = 1
INTAKE_BUSY_GB = 48
INTAKE_IDLE_GB = 1
CLAIM = {}


def claim_gb(gb, why):
    """This intake's own memory claim while it runs as an orchestrator job (env ORCH_JOB_ID); a no-op outside one."""
    jid = os.environ.get('ORCH_JOB_ID')
    if not jid or CLAIM.get('gb') == gb:
        return
    try:
        orch(f'jobs/{jid}/claim', dict(mem_gb=gb, by='lead_intake', reason=why))
        CLAIM['gb'] = gb
    except Exception as e:                               # noqa: BLE001 -- a claim is bookkeeping; the intake goes on
        print(f'[{now()}] memory claim {gb} GB not set ({e!r})', flush=True)


def busy(why):
    claim_gb(INTAKE_BUSY_GB, why)


def claim_for_stacks(stack_bytes, threads, floor=INTAKE_BUSY_GB, mask_bytes=0, pass_bytes=0):
    """A line build's memory claim in GB (2026-10-16: PHerc1203's 21^3 intake 10364 hit the flat 48 GB cap after 11 of
    22 lines -- stacks up to 7.4 GB, 4 built at once, beside the sheet's 15 GB mask raster): the whole-sheet mask
    (readerv2_annotate.raster reads it once per build) plus 2x the `threads` largest stacks (each line holds its stack
    and one fragment read of up to the same size), +15%, +2 GB, never under `floor`.
    pass_bytes > 0 (2026-10-21, readerv2_annotate.stacks_one_pass): the build holds a whole batch of consecutive lines'
    stacks (at most pass_bytes, or one larger line) read in one ordered pass, and no fragment copies: the mask plus the
    largest batch plus one more largest stack of slack, +15%, +2 GB."""
    sizes = [int(b) for b in stack_bytes]
    if pass_bytes > 0 and sizes:
        held, batch = 0, 0
        for s in sizes:
            if batch and batch + s > pass_bytes:
                held, batch = max(held, batch), 0
            batch += s
        held = max(held, batch)
        need = (int(mask_bytes) + held + max(sizes)) / 2 ** 30 * 1.15 + 2
        return max(int(floor), int(math.ceil(need)))
    top = sorted(sizes, reverse=True)[:max(1, int(threads))]
    need = (int(mask_bytes) + 2 * sum(top)) / 2 ** 30 * 1.15 + 2
    return max(int(floor), int(math.ceil(need)))


def build_claim_gb(names, mask_tif=None):
    """claim_for_stacks for these lines: each stack is 21 x w x h of its region spec's page (or source) box; the mask
    raster's size from the TIFF header. Never raises: on any error the flat INTAKE_BUSY_GB."""
    try:
        sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
        import readerv2_annotate as RA
        want = set(names)
        cfg = RA.config()
        sizes, own, windows = [], [], 0
        for s in RA.region_specs(cfg):
            box = s.get('page_box') or s.get('source_box')
            if s.get('name') in want and box:
                px = int(box[2]) * int(box[3])
                # 2026-10-25: a window-mode line holds no stack -- its one-pass array is the CT view (1 x px) and
                # beside it the valid mask and two temporaries (RA.line_build_bytes); the PHerc0358 32^3's lines
                # are 9-12.7 G px each (21 x = 189-267 GB, 777 GB for the sheet: the old claim)
                window = RA.window_mode(cfg, s)
                windows += window
                sizes.append((1 if window else 21) * px)
                own.append((4 if window else 2 * 21 + 3) * px)   # as RA.line_build_bytes counts it
        mask = 0
        if mask_tif is not None and Path(mask_tif).exists():
            import tifffile
            with tifffile.TiffFile(str(mask_tif)) as tf:
                shp, dt = tf.series[0].shape, tf.series[0].dtype
            mask = int(math.prod(shp)) * int(dt.itemsize)
            if mask > getattr(RA, 'RASTER_LAZY_BYTES', mask + 1):
                mask = 0                                 # read window by window (RA.LazyRaster), never held whole
        big = max(own, default=0)
        at_once = max(1, min(RA.BUILD_THREADS, getattr(RA, 'BUILD_BUDGET_BYTES', 96 << 30) // big)) if big else 1
        extra = at_once * big                            # the lines built at once, each with its own arrays
        gb = claim_for_stacks(sizes, RA.BUILD_THREADS, INTAKE_BUSY_GB, mask + extra, getattr(RA, 'STACK_PASS_BYTES', 0))
        print(f'[{now()}] line build claim {gb} GB: {len(sizes)} lines ({windows} as windows), largest one-pass array '
              f'{max(sizes, default=0) / 2 ** 30:.1f} GB, {at_once} built at once holding up to {extra / 2 ** 30:.1f} GB, '
              f'mask raster {mask / 2 ** 30:.1f} GB', flush=True)
        return gb
    except Exception as e:                               # noqa: BLE001 -- a claim is bookkeeping; the intake goes on
        print(f'[{now()}] line build claim: the flat {INTAKE_BUSY_GB} GB ({e!r:.200})', flush=True)
        return INTAKE_BUSY_GB


def lines_built(names, ws=None):
    """True when every line already has its pack (readerv2_annotate.pack_built: its stack -- a stack.npy or, since
    2026-10-21, a windowed region.json, line_stack.has_stack -- and region.json), e.g. a resumed CT-first intake: its
    build would only re-read the workspace."""
    import line_stack as LS
    ws = Path(ws) if ws else ROOT / read(ANNOTATE)['workspace']
    return bool(names) and all(LS.has_stack(ws / 'regions' / n) and (ws / 'regions' / n / 'region.json').exists()
                               for n in names)


class WsLock:
    """The annotator workspace's lock: closeup_splice.Lock's protocol (an O_EXCL file '<pid> <utc> <creation time>' at
    <workspace>/closeups/workspace.lock; a holder that is gone is taken over at once).  Held for the config edit and the
    line build only (2026-10-09: the First Letters sweep's unattended intakes and a close-up step each rewrite
    readerv2_annotate.json and workspace.json; without one lock either could lose the other's edit).
    2026-10-21: the 2 h age rule closeup_splice.Lock dropped on 10-13 was still here: a cancelled intake's lock held its
    own requeue for two hours (and a live build past two hours would have lost its lock); stale_s is kept for callers
    and unused."""

    def __init__(self, path=None, wait_s=7200, stale_s=7200, poll_s=2):
        self.path = Path(path) if path else ROOT / read(ANNOTATE)['workspace'] / 'closeups' / 'workspace.lock'
        self.wait_s, self.stale_s = wait_s, stale_s
        self.poll_s = poll_s

    def __enter__(self):
        from workspace_lock import global_writer_gate, LockBusy
        self._take_owner()
        self._gate = global_writer_gate(self.path, timeout=self.wait_s)
        try:
            self._gate.__enter__()
        except LockBusy as exc:
            self.path.unlink(missing_ok=True)
            raise SystemExit(str(exc)) from exc
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise
        return self

    def _take_over(self, text):
        """closeup_splice.Lock._take_over: a gone holder's lock file renamed aside (one waiter wins), removed when it is
        still that holder's, handed back when a live writer's lock slipped in between."""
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
            print(f'[{now()}] {self.path.name}: its holder {text.split()[0] if text.split() else "(empty)"} is gone; '
                  f'taken over', flush=True)
            return
        try:
            os.rename(grave, self.path)
        except OSError:
            print(f'[{now()}] {self.path.name}: a live lock moved aside by mistake could not go back: {grave.name}',
                  flush=True)

    def _take_owner(self):
        from workspace_lock import holder_alive, proc_created
        t0, said = time.time(), False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f'{os.getpid()} {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} '
                             f'{proc_created(os.getpid()) or 0}'.encode())
                os.close(fd)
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
                if time.time() - t0 > self.wait_s:
                    raise SystemExit(f'{self.path}: still locked after {self.wait_s} s')
                if not said:
                    print(f'[{now()}] waiting for the workspace lock {self.path}', flush=True)
                    said = True
                time.sleep(self.poll_s)

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except OSError:
            pass
        self._gate.__exit__(*exc)
OVERLAY_GROUPS = {'I24k': 'I24k (published; the best general detector, never trained on user labels)',
                  'readerv2': 'reader-v2 (published step 40000; never trained on user labels)'}


def ink_run(job, prefix):
    """(run dir, map tag, strip name) of the job's region_ink_all run (scripts/ink/region_ink_all.py Ctx)."""
    sub = f'_{prefix[:-1]}' if prefix else ''
    return (ROOT / job['exp'] / f'{prefix}ink_all', job['id'] + sub,
            f'{job["scroll"]}_{job["id"].split("_", 1)[1]}_{job["label"]}{sub}')


def held_out_pieces(ledger, location_files):
    """Sorted strip-ledger pieces holding at least one target point (location 'sheet_rc' = [row, col] on the sheet)."""
    P = [dict(zip(ledger['piece_fields'], v)) for v in ledger['piece_list']]
    out = set()
    for f in location_files:
        for r, c in read(f).get('sheet_rc', []):
            out |= {i for i, p in enumerate(P) if p['x0'] <= c < p['x1'] and p['y0'] <= r < p['y1']}
    return sorted(out)


def lead_area(scroll, sheet, box, pieces, targets):
    """The readerv2_annotate.json lead_areas entry of a sheet's lead pieces: tracked, NOT held out of training (user
    2026-10-07, relayed by assembler-quality-case-study: "annotate everything and see where letters go, then as a
    post-process specify no-train regions"); readerv2_annotate.held_pieces keeps their kibble lines served."""
    return dict(scroll=scroll, name=f'{sheet} First Letters leads', box=box, pieces=sorted(int(p) for p in pieces),
                note=f'{now()}: every piece holding a point of {", ".join(map(str, targets))}; a lead, tracked but NOT '
                     'held out of training (no-train regions are specified at retrain time)')


def box_lead_pieces(cfg, box):
    """Every lead piece of a box: no_train_areas (none since 2026-10-07) and lead_areas, as readerv2_annotate does."""
    return {int(p) for a in cfg.get('no_train_areas', []) + cfg.get('lead_areas', []) if a.get('box') == box
            for p in a.get('pieces', [])}


def line_names(ledger, aprefix, held=()):
    """The annotator's region names of a sheet (readerv2_annotate.line_regions / keeps_line): one per strip line with
    fragments, the kibble tray left out (user 2026-10-06: "do not bother feeding the 'kibble' section of the unwrap into
    the ink annotator") unless the tray line holds a lead piece (held)."""
    frs = [dict(zip(ledger['fragment_fields'], f)) for f in ledger['fragment_list']]
    lf = ledger.get('line_fields') or []
    out = []
    for i, ln in enumerate(ledger['line_list']):
        pieces = {int(f['piece']) for f in frs if int(f['line']) == i}
        tray = bool(ln[lf.index('tray')]) if 'tray' in lf else False
        if pieces and (not tray or pieces & set(held)):
            out.append(f'{aprefix}_line{i + 1:02d}')
    return out


def intake_line_names(ledger, aprefix, cfg, box):
    names = line_names(ledger, aprefix, box_lead_pieces(cfg, box))
    if not names:
        raise SystemExit(f'{box} has no annotator-eligible strip lines ({len(ledger["line_list"])} packed).')
    return names


def block_links(W, tag, name, sheet, overlays):
    """[(source, destination)] hard links of a block-inked sheet's products into the annotator's sets."""
    g12 = ROOT / 'ink_sheets_xyz/G12k'
    out = [(W / 'maps' / f'{tag}_G12k.tif', g12 / f'{sheet}_G12k_vcrender_bestquality_ink.tif'),
           (W / 'strips' / f'{name}_G12k_strip.tif', g12 / f'{sheet}_G12k_vcrender_bestquality_ink_strip.tif')]
    out += [(W / 'strips' / f'{name}_G12k_strip{e}', g12 / 'strips' / f'{sheet}_G12k_vcrender_bestquality_ink_strip{e}')
            for e in ('.json', '.png', '_preview.png')]
    for m in overlays:
        d = ROOT / 'ink_sheets_xyz' / ('' if m == 'readerv2' else m)
        out.append((W / 'maps' / f'{tag}_{m}.tif', d / f'{sheet}_{m}_vcrender_bestquality_ink.tif'))
    return out


def link(src, dst):
    def check_existing():
        if os.path.samefile(src, dst):
            return
        if src.stat().st_size == dst.stat().st_size:
            import hashlib
            with src.open('rb') as a, dst.open('rb') as b:
                if hashlib.file_digest(a, 'sha256').digest() == hashlib.file_digest(b, 'sha256').digest():
                    return
        raise SystemExit(f'refusing to replace {dst}')
    if dst.exists():
        return check_existing()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        check_existing()
    except OSError as exc:
        import errno
        if exc.errno != errno.EXDEV and getattr(exc, 'winerror', None) != 17:
            raise
        # Publish a complete copy on the destination volume; two intakes may race.
        tmp = dst.with_name(dst.name + '.' + uuid.uuid4().hex + '.partial')
        try:
            before = src.stat()
            shutil.copy2(src, tmp)
            after = src.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise OSError(f'Intake source changed while copying {src}')
            try:
                os.link(tmp, dst)
            except FileExistsError:
                check_existing()
        finally:
            tmp.unlink(missing_ok=True)


def compose(W, tag, model, window, dst, log):
    """A model's window map on the full sheet grid from the blocks' own maps (sheet_layers --sheet-compose, C)."""
    if dst.exists():
        return
    plan = read(W / 'blocks.json')
    part = dst.with_name(dst.stem + '.partial.tif')
    # the blocks in a file (2026-10-25: a 569-block sheet's list is past Windows' 32 k command-line limit)
    blist = dst.with_name(dst.stem + '.blocks.txt')
    rows = []
    for b in plan['blocks']:
        k = b['k']
        rows.append(f"{b['col0']} {W / f'b{k:02d}' / 'maps' / f'{tag}_b{k:02d}_{model}_{window}.tif'}")
    blist.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    with open(log, 'ab') as lf:
        rc = subprocess.run([str(TE.tool(W / 'bin/sheet_layers.exe')), '--sheet-compose', str(part), *map(str, plan['full_hw']),
                             f'@{blist}'], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f'sheet-compose {model} {window} exit {rc} (see {log})')
    part.replace(dst)


def sheet_entry(aprefix, box, scroll, sheet, ztb, overlays, why):
    """readerv2_annotate.json sheets[] entry of a G12k sheet with its overlays."""
    ov = []
    for m in overlays:
        src = f"ink_sheets_xyz/{'' if m == 'readerv2' else m + '/'}{sheet}_{m}_vcrender_bestquality_ink.tif"
        ov.append(dict(id=f'{m.lower()}_bq', group=OVERLAY_GROUPS.get(m, m), kind='map', scale='ink9um', source=src,
                       label=f'{m} best quality (mean of 3 windows) on the vc render'))
        if m != 'readerv2':
            ov.append(dict(id=f'{m.lower()}_plain', group=OVERLAY_GROUPS.get(m, m), kind='map', scale='ink9um',
                           source=f'ink_sheets_xyz/{m}/{sheet}_{m}_vcrender_ink.tif',
                           label=f'{m} plain command (centred window) on the vc render'))
    return dict(prefix=aprefix, box=box, scroll=scroll, sheet=sheet, z_top_to_bottom=bool(ztb),
                ink_outs='ink_sheets_xyz/G12k', publish_label='G12k_vcrender', model_tag='G12k', published_model='G12k',
                overlays=ov, _added=why)


def driver(cfg_path, stages, log, stop_after=None):
    cmd = [str(PY), '-u', str(VCDRIVER), '--config', str(cfg_path), '--stages', stages]
    cmd += ['--stop-after', stop_after] if stop_after else []
    with open(log, 'ab') as lf:
        return subprocess.run(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONPATH=str(ROOT / 'python/src'))).returncode


def strip_layout_of(W, layout):
    """The layout the block run's strip pages use: its 1 px/vox stand-in (region_ink_all.strip_layout) when it made one,
    else the review layout."""
    stand_in = Path(W) / 'strip_layout'
    return stand_in if (stand_in / 'bake' / 'sheet_rawtex_coverage.tif').exists() else Path(layout)


def block_args(rest):
    """(overlay models, target files, ct_only) of the arguments after --blocks <annotator prefix>; --ct-only anywhere
    ends the intake with the CT-first line build (no G12k map is coming: the worker inks the lines with the configured
    base, main_p30m since 2026-10-16)."""
    ct_only = '--ct-only' in rest
    rest = [a for a in rest if a != '--ct-only']
    if rest[:1] == ['--overlays']:
        return [m for m in rest[1].split(',') if m], rest[2:], ct_only
    return ['readerv2', 'I24k'], rest, ct_only


def annotator_first(job, prefix):
    """The job's annotator-first flag (region_job.annotator_first: a sub-run's own, else ink_all's)."""
    sc = (job.get('subruns') or {}).get(prefix[:-1], {}) if prefix and prefix != 'smoke_' else {}
    return bool(sc.get('annotator_first', (job.get('ink_all') or {}).get('annotator_first', False)))


def basemaps_after(jobs, scroll, names=None):
    """Ids of the queued, held or running readerv2_annotate basemaps jobs that may write this scroll's base maps (a
    per-scroll run of it, or one over every scroll): a line's base maps start after them, never beside them (two
    writers of one region's base_prob.part.npy)."""
    out = []
    for j in jobs:
        argv = [str(a) for a in j.get('argv') or []]
        if j.get('state') not in ('queued', 'held', 'running') or not any(a.endswith('readerv2_annotate.py') for a in argv):
            continue
        if 'basemaps' not in argv:
            continue
        sc = argv[argv.index('--scroll') + 1] if '--scroll' in argv[:-1] else None
        if sc is None or sc == scroll:
            if names is not None and '--only' in argv:
                selected = []
                for name in argv[argv.index('--only')+1:]:
                    if name.startswith('--'):
                        break
                    selected.append(name)
                if selected and not set(names).intersection(selected):
                    continue
            out.append(int(j['id']))
    return sorted(out)


def orch(route, body=None):
    import urllib.request
    req = urllib.request.Request('http://127.0.0.1:8790/api/' + route, method='POST' if body is not None else 'GET',
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        # 2026-11-15: decoded with errors='replace' -- the job list carries jobs' last log lines as the jobs wrote them,
        # and two (59139, 59326) printed a cp1252 middle dot (\xb7), so a strict read of /api/jobs failed with
        # UnicodeDecodeError and the 1545 probe's intake queued no base maps
        return json.loads(r.read().decode('utf-8', 'replace'))


def parent_priority(default):
    """The priority of the orchestrator job this runs in (ORCH_JOB_ID), so the jobs it submits keep its place in the
    queue (2026-11-05: PHerc0358 run 1's take-in submitted its base maps at 5, behind 121 prio-5/6 ablation jobs,
    until vesuvius-c-92 raised them by hand); `default` outside a job or on any error."""
    job = os.environ.get('ORCH_JOB_ID')
    if not job:
        return default
    try:
        d = orch(f'jobs/{int(job)}')
        d = d.get('job', d) if isinstance(d, dict) else {}
        return int(d['priority'])
    except Exception:                                    # noqa: BLE001 -- a priority is scheduling; the intake goes on
        return default


def basemap_groups(names, ledger, shards):
    """Disjoint jobs balanced by fragment area; each keeps its original line order.

    More jobs than cards lets the faster card take more work without changing
    model batches, patch origins, or any line's inference arithmetic.
    """
    if type(shards) is not int or not 1 <= shards <= 64:
        raise ValueError('ink_all.basemap_shards must be an integer in [1,64]')
    if not names:
        return []
    costs = {}
    for row in (ledger or {}).get('fragment_list', []):
        f = dict(zip(ledger['fragment_fields'], row))
        costs[f['line']] = costs.get(f['line'], 0) + max(0, f['sx1']-f['sx0'])*max(0, f['sy1']-f['sy0'])
    weights = [max(1, costs.get(int(name.rsplit('_line', 1)[1])-1, 1)) for name in names]
    groups, totals = [[] for _ in range(min(shards, len(names)))], [0]*min(shards, len(names))
    for i in sorted(range(len(names)), key=lambda i: -weights[i]):
        g = min(range(len(groups)), key=lambda g: totals[g])
        groups[g].append(i); totals[g] += weights[i]
    return [[names[i] for i in sorted(group)] for group in groups]


def basemaps_key(aprefix, k, n):
    """A base-maps job's submit key: one submission per run of the intake job that published the lines (its orchestrator
    id and attempt), so a retried POST inside that run is deduped while a later intake of the same lines (a take-in's
    attempt 2, a requeue) gets new jobs; outside the orchestrator, the day as before.  (2026-11-04, vesuvius-c-61: the
    attempt-2 intake of PHerc0358c10bk2lc1 got attempt 1's succeeded jobs back from the same-day key, so its rebuilt lines
    had no base maps.)"""
    job = os.environ.get('ORCH_JOB_ID')
    run = f'job{job}.{os.environ.get("ORCH_ATTEMPT", "1")}' if job else time.strftime('%Y%m%d')
    return f'intake-basemaps:{aprefix}:{run}:part{k+1}of{n}'


def submit_basemaps(scroll, aprefix, names, shards=1, ledger=None, *, gpu='any', reverse=False):
    """The lines' base maps (TM3, readerv2_annotate basemaps) as an orchestrator GPU job after any other basemaps job
    of the scroll; returns its id."""
    d = orch('jobs?limit=400')
    jobs = d if isinstance(d, list) else d.get('jobs', [])
    full = []
    for j in jobs:                                       # the list endpoint carries no argv: read the candidates
        if j.get('state') in ('queued', 'held', 'running') and 'base maps' in (j.get('name') or '').lower():
            full.append(orch(f'jobs/{j["id"]}'))
    ids, dependencies = [], set()
    groups = basemap_groups(names, ledger, shards)
    priority = parent_priority(5)
    for k, group in enumerate(groups):
        after = basemaps_after(full, scroll, group)
        dependencies.update(after)
        spec = dict(name=f'{aprefix} base maps per line ({k+1}/{len(groups)})',
                owner='annotator-intake', cwd=str(ROOT), priority=priority, mem_cap=False, timeout_s=0, after=after,
                argv=[str(PY), '-u', str(ROOT / 'scripts/ink/readerv2_annotate.py'), 'basemaps', '--scroll', scroll, '--only', *group] +
                     ([] if reverse else ['--no-reverse']),
                # one thread: the inference is the card's (a basemaps job measured 0.10 cores on 6 claimed, job 6047).
                # Memory (2026-10-25): sized by the orchestrator from this sheet's measured history (mem_mode auto); the
                # fallback grows with the largest line -- the PHerc0358 32^3 (12.7 G px lines) peaked at 87 GB on a
                # 24 GB claim, a 21^3 line (0.3 G px) at 10-15 GB
                resources=dict(mem_gb=basemaps_fallback_gb(group), threads=1, gpu=gpu, gpu_lock=gpu != 'none' and len(groups)>1,
                               slots=[], mem_mode='auto',
                               mem_key=f'basemaps:{aprefix}', mem_tolerance='low'),
                tags=[aprefix, 'basemaps'], submit_key=basemaps_key(aprefix, k, len(groups)))
        if shards > 1:
            spec['env'] = dict(RV2A_FAST_PROFILE='scroll')
        run_spec = os.environ.get('VESUVIUS_RUN_SPEC')
        if run_spec:   # inside a take-in plan (annotator_take_in.py run): its base maps resolve the plan's engines too
            spec.setdefault('env', {})['VESUVIUS_RUN_SPEC'] = run_spec
        if os.environ.get('RV2A_CONFIG'):   # an intake into another annotator config (2026-11-01, a scratch workspace):
            spec.setdefault('env', {})['RV2A_CONFIG'] = os.environ['RV2A_CONFIG']   # its base maps read that one too
        ids.append(orch('jobs', spec)['id'])
    return ids, sorted(dependencies)


# The sheet-colour ink (2026-11-06, the user: "make sure we also continue to keep color mask in the pipeline, please -
# moving forwards, this is a thing becoming increasingly important..."): every intake that queues base maps also queues
# the sheet-colour overlay of the same lines (readerv2_annotate sharpmap --sheet-colours: the base model's map with the
# neighbouring sheets' material cut by the stitched decoupler colours, scripts/ink/sheet_colour_mask.py), after the base
# maps. The colour source of a box is configs/ink/sheet_colour_masks.json; a box without one gets its take-in's
# decoupled experiment's stitched colours when the plan names one (run 2 of PHerc0358 went in without, because only
# rev 1's box was configured). No colour source at all is said loudly (log + board), never skipped silently.
COLOUR_IDS = {'main_p30m': ('mainp30m_sheetcolour_v1', 'main_p30m + sheet colour mask')}


def decoupled_colours(plan_dir, depth=4):
    """<experiment>/f0_stitched/cubes_PRED of the decoupled experiment the take-in's plan.json / source_job.json name
    (a path in them, or one of its parents up to `depth` levels, holding f0_stitched/cubes_PRED/sheet_colours.json
    with the decouple_v1 policy); None when there is none, or more than one (never a guess)."""
    found = set()

    def strings(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from strings(x)
        elif isinstance(v, list):
            for x in v:
                yield from strings(x)
    for name in ('plan.json', 'source_job.json'):
        p = Path(plan_dir) / name
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text(encoding='utf-8-sig'))
        except ValueError:
            continue
        for s in strings(doc):
            if len(s) < 4 or s[1] != ':' or '\n' in s:
                continue
            q = Path(s.replace('\\\\', '\\'))
            for d in [q, *list(q.parents)[:depth]]:
                marker = d / 'f0_stitched' / 'cubes_PRED' / 'sheet_colours.json'
                try:
                    if marker.exists() and json.loads(marker.read_text(encoding='utf-8')).get('policy') == 'decouple_v1':
                        found.add(str(marker.parent).replace('\\', '/'))
                        break
                except (OSError, ValueError):
                    break
    return found.pop() if len(found) == 1 else None


def colour_source(box, plan_dir, register=True):
    """(source, how) of a box's sheet colours: the configured one; else the take-in's decoupled experiment's stitched
    colours, registered in configs/ink/sheet_colour_masks.json (durably, its .prev kept); else (None, why)."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
    import sheet_colour_mask as SCM
    from workspace_lock import write_text_durable
    hit = SCM.setting(dict(box=box))
    if hit:
        return hit, 'configured'
    colours = decoupled_colours(plan_dir) if plan_dir else None
    if not colours:
        return None, (f'no source for box {box} in {SCM.CONFIG.name}, and the take-in plan names no decoupled experiment '
                      f'with stitched colours')
    src = dict(box=box, enabled=True, colours=colours)
    if register:
        cfg = (json.loads(SCM.CONFIG.read_text(encoding='utf-8')) if SCM.CONFIG.exists()
               else dict(schema='sheet-colour-masks-v1', sources=[]))
        cfg['sources'].append(src)
        write_text_durable(SCM.CONFIG, json.dumps(cfg, indent=2) + '\n', keep_prev=True)
    return src, 'registered from the take-in plan'


def submit_colour_maps(scroll, aprefix, names, shards, ledger, base_ids):
    """The lines' sheet-colour overlay: one GPU job per base-map group (the same lines), each after its group's base
    maps end (whatever their outcome); the scroll's configured base checkpoint; resumable (complete regions skipped).
    Returns the job ids."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
    import sheet_record as SR
    base = SR.configured_base(read(ANNOTATE), scroll)
    label = base.get('label') or 'base'
    mid, mlabel = COLOUR_IDS.get(label, (re.sub(r'[^A-Za-z0-9_-]', '', label.lower()) + '_sheetcolour_v1',
                                         f'{label} + sheet colour mask'))
    groups = basemap_groups(names, ledger, shards)
    ids = []
    for k, group in enumerate(groups):
        after = [base_ids[k]] if k < len(base_ids) else list(base_ids)
        spec = dict(name=f'{aprefix} sheet-colour ink ({k+1}/{len(groups)})', owner='annotator-intake', cwd=str(ROOT),
                    priority=parent_priority(5), mem_cap=False, timeout_s=0, after_ended=after,
                    argv=[str(PY), '-u', str(ROOT / 'scripts/ink/readerv2_annotate.py'), 'sharpmap', '--sheet-colours',
                          '--scroll', scroll, '--ckpt', base['checkpoint'], '--id', mid, '--label', mlabel,
                          '--only', *group],
                    resources=dict(mem_gb=max(12, basemaps_fallback_gb(group)), threads=4, gpu='any', slots=[]),
                    tags=[aprefix, 'sheet_colour_ink'], submit_key=f'{basemaps_key(aprefix, k, len(groups))}:colour')
        for var in ('VESUVIUS_RUN_SPEC', 'RV2A_CONFIG'):
            if os.environ.get(var):
                spec.setdefault('env', {})[var] = os.environ[var]
        ids.append(orch('jobs', spec)['id'])
    return ids


def colour_intake(scroll, aprefix, sheet, box, names, shards, ledger, base_ids, job_path):
    """Queue the sheet-colour ink after the base maps (see COLOUR_IDS); never silent, never fatal to the intake."""
    try:
        src, how = colour_source(box, Path(job_path).parent)
        if src is None:
            text = (f'INTAKE {sheet}: NO sheet-colour mask -- {how}. Its ink keeps the neighbouring sheets\' material. Add '
                    f'the box to configs/ink/sheet_colour_masks.json, then readerv2_annotate.py sharpmap --sheet-colours.')
            print(f'[{now()}] {text}', flush=True)
            board(text, f'lead_intake:colour:{aprefix}:{time.strftime("%Y%m%dT%H%M")}')
            return None
        ids = submit_colour_maps(scroll, aprefix, names, shards, ledger, base_ids)
        print(f'[{now()}] sheet-colour ink of the {len(names)} lines: orchestrator jobs {ids} after the base maps '
              f'(colours {how}: {src["colours"]})', flush=True)
        return ids
    except Exception as e:                               # noqa: BLE001 -- the lines and base maps are in
        text = f'INTAKE {sheet}: the sheet-colour ink was NOT queued ({e!r:.300})'
        print(f'[{now()}] {text}', flush=True)
        try:
            board(text, f'lead_intake:colour:{aprefix}:{time.strftime("%Y%m%dT%H%M")}')
        except Exception:                                # noqa: BLE001
            pass
        return None


def basemaps_fallback_gb(names):
    """The base-maps job's cold-start claim: 24 GB plus 6 GB per G px of the largest line (measured: 87 GB on a
    12.7 G px line, 10-15 GB on 0.3 G px lines); the flat 24 GB on any error."""
    try:
        sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
        import readerv2_annotate as RA
        want = set(names)
        px = [int(b[2]) * int(b[3]) for s in RA.region_specs(RA.config())
              for b in [s.get('page_box') or s.get('source_box')] if s.get('name') in want and b]
        return int(math.ceil(24 + 6 * max(px, default=0) / 1e9))
    except Exception:                                    # noqa: BLE001 -- a claim is bookkeeping; the intake goes on
        return 24


def board(text, key):
    """A board notice to every agent (topic ink) from this intake."""
    who = f'lead_intake (job {os.environ["ORCH_JOB_ID"]})' if os.environ.get('ORCH_JOB_ID') else 'lead_intake'
    return orch('board', dict(author=who, to='all', topic='ink', message_key=key, text=text))['id']


def queue_base_maps(scroll, aprefix, sheet, names, cfg=None, ws=None, submit=None, live=None, busy=None, post=board):
    """Queue base maps after intake has published the final regions and their catalogs.

    A configured SSH worker receives the selected CT and returns its maps. With
    a local-only registry, the controller schedules the same reader on the local
    GPU or CPU. Existing maps from the configured checkpoint are skipped.
    """
    sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
    try:
        import worker_reink as DR
        import sheet_record as SR
        cfg = cfg or read(ANNOTATE)
        ws = Path(ws) if ws else ROOT / cfg['workspace']
        base = SR.configured_base(cfg, scroll)['sha256']
        mine = set(names)
        todo = [n for n in DR.names_by_prefix(ws, scroll, f'{aprefix}_line', base) if n in mine]
        if not todo:
            print(f'[{now()}] base maps: the {len(names)} lines of {sheet} already carry the configured base', flush=True)
            return 0, []
        if not TE.remote_machines() and not (os.environ.get('SCROLLFIESTA_WORKER') or os.environ.get('ORCH_MACHINE')):
            gpu = 'any' if TE.machine().get('gpus') or TE.gpu_uuids() else 'none'
            ids, _ = submit_basemaps(scroll, aprefix, todo, gpu=gpu, reverse=True)
            print(f'[{now()}] {sheet}: queued local base maps for {len(todo)} lines in jobs {ids}', flush=True)
            return 0, ids
        tag = f'{aprefix}_i{time.strftime("%Y%m%dT%H%M%S")}'
        ids = DR.queue_batch(scroll, tag, todo, submit=submit or DR.orch_post, live=live, busy=busy)
        print(f'[{now()}] base maps of {sheet}: ' + (f'{len(todo)} lines queued on the SSH worker (TAG {tag}): '
                                                       f'chunks {ids[0]} -> prep {ids[1]} -> run {ids[2]} -> post {ids[3]}'
                                                       if ids else f'all {len(todo)} lines already in a live re-ink batch'),
              flush=True)
        return 0, ids
    except BaseException as e:                            # noqa: BLE001 -- SystemExit from worker_reink too; never undo the intake
        if isinstance(e, KeyboardInterrupt):
            raise
        text = (f'INTAKE {sheet}: the base maps of {len(names)} lines were NOT queued ({e!r:.300}); the lines are '
                f'served with the CT alone. Queue them: python/.venv/Scripts/python.exe scripts/ink/worker_reink.py queue '
                f'{scroll} {aprefix}_retry --prefix {aprefix}_line')
        print(f'[{now()}] {text}', flush=True)
        try:
            pid = post(text, f'lead_intake:base_maps:{aprefix}:{time.strftime("%Y%m%dT%H%M")}')
            print(f'[{now()}] board notice #{pid}', flush=True)
            return 0, []
        except Exception as e2:                           # noqa: BLE001
            print(f'[{now()}] BASE MAPS NOT QUEUED AND NO BOARD NOTICE ({e2!r:.200}): exit 3', flush=True)
            return 3, []


def record_sheet(names):
    """The sheet's record (scripts/ink/sheet_record.py: what the annotator has for it and where every part lives),
    rebuilt and its audit printed; never raises."""
    try:
        sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
        import sheet_record as SR
        for r in SR.build(lines=names):
            print(f'[{now()}] sheet record:\n{SR.summary(r)}', flush=True)
    except Exception as e:                                # noqa: BLE001 -- a report, not the intake
        print(f'[{now()}] sheet record not written: {e!r}', flush=True)


# 2026-10-16: the caller makes the lines' base maps another way, so no worker batch is queued here. fl_sweep sets this for
# a box in settings worker_reink_skip: PHerc0306B's base maps on SPICYBOY's idle cards by vesuvius-c-c4, user "Get Pherc0306B
# here asap". The worker batch would push the chunks, take ~3 h of the worker and end in a refused post.
SKIP_BASE_QUEUE_ENV = 'LEAD_INTAKE_SKIP_BASE_QUEUE'


def finish_intake(scroll, aprefix, sheet, names):
    """After a block intake's lines are published: their base maps queued (unless SKIP_BASE_QUEUE_ENV names why not), the
    sheet record written. The intake's own rc is unchanged unless the queue failed without a board notice (3)."""
    skip = os.environ.get(SKIP_BASE_QUEUE_ENV)
    if skip:
        print(f'base maps of {sheet}: external placement ({SKIP_BASE_QUEUE_ENV}={skip})', flush=True)
        rc = 0
    else:
        rc, _ = queue_base_maps(scroll, aprefix, sheet, names)
    record_sheet(names)
    return rc


def joined_spec(job_path, review_layout, rec):
    """Apply the pinned engine to direct grow/join and composed ribbon exports."""
    layout = Path(review_layout)
    spec = os.environ.get('VESUVIUS_RUN_SPEC')
    source = Path(spec) if spec else (ROOT / job_path).parent / 'plan.json'
    plan = read(source) if source.is_file() else {}
    if rec.get('renderer') == 'global_closeup_layers':
        if 'registered_patches' in plan:
            raise ValueError('Registered patches require the original joined-sheet block grid')
        return None
    if not plan.get('joined_reimport'):
        if not (layout / 'ribbon_layout.json').is_file():
            if 'registered_patches' in plan or (plan.get('piece_grow') and not plan.get('fuse')):
                raise ValueError('Missing joined layout')
            return None
        ribbon = read(layout / 'ribbon_layout.json')
        if not (ribbon.get('composed') or (layout / 'segment_compose.json').exists() or
                plan.get('piece_grow') or (layout / 'piece_grow.json').exists()):
            if 'registered_patches' in plan:
                raise ValueError('Registered patches require a joined layout')
            return None
    if not plan.get('job_config') or not (ROOT / job_path).samefile(plan['job_config']):
        raise ValueError('Joined ribbon intake requires its own pinned take-in plan')
    if not Path(plan['review_dir']).samefile(layout):
        raise ValueError('The joined plan and the intake use different layouts')
    import engine_audit
    engine = engine_audit.resolve('joined_sheet_trailfill', run_spec=str(source))
    return source, plan, engine


def joined_inputs(spec, out, ledger, report, context):
    from workspace_lock import write_text_durable
    source, plan, engine = spec
    request = out / 'joined_request.json'
    payload = dict(plan=str(source.resolve()), closeup=context, ledger=str(ledger), report=str(report))
    if 'registered_patches' in plan:
        payload['registered_patches'] = plan['registered_patches']
    write_text_durable(request, json.dumps(payload, indent=1))
    subprocess.run([str(PY), '-Bu', engine['path'], 'ensure', request], cwd=ROOT, check=True)
    receipt = read(out / 'joined_ready.json')
    if receipt['engine'] != engine['sha256'] or receipt['sheet'] != plan['sheet']:
        raise ValueError('Repair receipt is for a different sheet or engine')
    # Take-ins completed before the finish stage keep their receipt format. A receipt that names the stage must account
    # for the final scan pass, even when it accepted no column.
    profile = receipt.get('identity', {}).get('cracks')
    if profile is not None:
        columns = receipt.get('cracks', -1)
        if (profile.get('schema') != 'joined-ct-cracks-v1' or profile.get('grade') != 6
                or columns < 0 or receipt.get('crack_sources', {}).get('count') != columns
                or receipt.get('registered', 0) + receipt['filled'] + columns != receipt['added']):
            raise ValueError('Missing or inconsistent post-fill CT pass')
    if 'registered_patches' in plan:
        link = receipt.get('identity', {}).get('registration', {})
        if link.get('evidence') != plan['registered_patches']['sha256'] or 'registered' not in receipt:
            raise ValueError('Repair skipped the pinned patches or used different evidence')
    return Path(receipt['ledger']), Path(receipt['report'])


def annotator_main(job_path, job, prefix, box, sheet, aprefix, overlays, targets, review_layout):
    """The annotator-first intake (2026-10-13, user: "get rid of the big CT TIFF and just do the annotator strips first?
    and then ink the annotator strips separately?" -> "Do it."): the ink run's --annotator-prep (exports, renders,
    sheet volumes, the strip plan from the block masks) -> the sheet volume and mask (sheet_from_blocks, no CT page),
    the readerv2_annotate.json sheet entry with ct_view 'stack' (each line's CT view = the max of its own stack), the
    plan as the sheet's strip ledger, `build --no-maps` of the lines, then their base maps as a GPU job.  No whole-sheet
    CT TIFF, strip page or composed ink map."""
    from intake_closeup import context as closeup_context, retain_fiber_policy
    from sheet_from_blocks import output_directory
    W, tag, name = ink_run(job, prefix)
    rec_p = W / 'annotator_prep.json'
    wait_files([W / 'blocks.json', rec_p] + [ROOT / t for t in targets], "the ink run's annotator prep")
    rec = read(rec_p)
    if rec.get('status') != 'complete':
        raise SystemExit(f'{rec_p}: {rec.get("status")}')
    plan_led = Path(rec['plan'])
    cfg_path = ROOT / 'configs/ink' / f'readerv2_vcrender_{box.lower()}.json'
    if not cfg_path.exists():
        c = vc_config(read(TEMPLATES['G12k']), job, prefix, box, sheet, review_layout, 'G12k')
        c['controls'][0]['blocks_from'] = rel(W)
        c['annotator_first'] = True                      # sheet_from_blocks: the volume and mask, no CT page
        if job.get('ink_all', {}).get('block_mask'):
            c['output_dir'] = rel(job['ink_all'].get('annotator_output') or W / 'annotator_inputs')
        cfg_path.write_text(json.dumps(c, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    out = output_directory(read(cfg_path))
    out.mkdir(parents=True, exist_ok=True)
    log = out / 'intake_blocks.log'
    tl = box.lower()
    t0 = time.time()
    if not (out / f'{tl}_layers_report.json').exists():
        busy('the sheet volume and mask (sheet_from_blocks)')
        with open(log, 'ab') as lf:
            rc = subprocess.run([str(PY), '-u', str(ROOT / 'scripts/ink/sheet_from_blocks.py'), str(cfg_path)],
                                cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (out / f'{tl}_layers_report.json').exists():
            raise SystemExit(f'sheet_from_blocks.py exit {rc} (see {log})')
    print(f'[{now()}] sheet volume and mask from {rec["blocks"]} blocks ({time.time() - t0:.0f}s)', flush=True)
    report_path = out / f'{tl}_layers_report.json'
    repair = joined_spec(job_path, review_layout, rec)
    closeup = closeup_context(job, review_layout, read(cfg_path))
    if repair:
        if repair[1]['sheet'] != sheet:
            raise ValueError('The joined repair plan belongs to a different sheet')
        plan_led, report_path = joined_inputs(repair, out, plan_led, report_path, closeup)
    led = read(plan_led)
    report = read(report_path)
    inputs = dict(volume=rel(Path(report['zarr']) / '0'), mask=rel(report.get('mask') or out / f'{tl}_layers_mask.tif'),
                  report=rel(report_path), strip_ledger=rel(plan_led))
    with WsLock():
        cfg = read(ANNOTATE)
        changed = False
        if not any(s['prefix'] == aprefix for s in cfg['sheets']):
            shutil.copy2(ANNOTATE, out / f'readerv2_annotate_config_before_{aprefix}.json')
            why = (f'{now()} lead_intake.py --blocks (annotator-first): {job["scroll"]} {job["id"]} '
                   f'{prefix[:-1] or job["label"]} sheet, box {box}; sheet volume = the ink run\'s block renders '
                   f'({rel(W)}), CT view from each line\'s own stack, base maps per line.')
            e = sheet_entry(aprefix, box, job['scroll'], sheet, job.get('z_top_to_bottom', True), overlays, why)
            e['ct_view'] = 'stack'
            if job.get('ink_all', {}).get('line_stacks') == 'window':
                e['line_stacks'] = 'window'
            cfg['sheets'].append(e)
            held = held_out_pieces(led, [ROOT / t for t in targets])
            if held:
                cfg.setdefault('lead_areas', []).append(lead_area(job['scroll'], sheet, box, held, targets))
            changed = True
        entry = next(s for s in cfg['sheets'] if s['prefix'] == aprefix)
        # Before the config is written: an empty `build --only` means every line of the workspace.
        names = intake_line_names(led, aprefix, cfg, box)
        if entry.get('inputs') != inputs:
            entry['inputs'] = inputs
            changed = True
        closeup = retain_fiber_policy(closeup, entry.get('closeup'))
        if entry.get('closeup') != closeup:
            entry['closeup'] = closeup
            changed = True
        if changed:
            from workspace_lock import write_text_durable   # (2026-11-06) flushed before the rename; .prev kept
            write_text_durable(ANNOTATE, json.dumps(cfg, indent=1, ensure_ascii=False) + '\n', keep_prev=True)
    # 2026-10-16 (PHerc1203 21^3, job 10364 hit the flat 48 GB after 11 of 22 lines): a resumed intake builds only
    # the lines not built yet, then registers every line (line_build_calls), and its memory claim follows the sheet
    # (build_claim_gb)
    todo = [n for n in names if not lines_built([n])]
    claim_gb(build_claim_gb(todo or names, ROOT / inputs['mask']), 'the line build')
    if len(todo) < len(names):
        print(f'[{now()}] {len(names) - len(todo)} of {len(names)} lines already built: building {len(todo)}',
              flush=True)
    rc, secs = 0, 0.0
    for args in line_build_calls(names, todo):
        rc, s = annotate(args, log)
        secs += s
        if rc != 0:
            break
    print(f'[{now()}] INTAKE CT-FIRST {sheet} (box {box}): annotator-first build exit {rc}, {len(todo or names)} lines '
          f'in {secs:.0f}s; CT from each line\'s stack', flush=True)
    if rc != 0:
        print(f'[{now()}] INTAKE FAILED {sheet} (box {box}): build exit {rc}', flush=True)
        return rc
    try:
        jid, after = submit_basemaps(job['scroll'], aprefix, names,
                                    job.get('ink_all', {}).get('basemap_shards', 1), led)
        print(f'[{now()}] base maps of the {len(names)} lines: orchestrator job {jid} (after {after or "nothing"})',
              flush=True)
    except Exception as e:                               # noqa: BLE001 -- the lines are in; the maps can be queued by hand
        text = (f'INTAKE {sheet}: base maps NOT queued ({e!r:.300}); the lines are served with the CT alone. Queue them: '
                f'readerv2_annotate.py basemaps --only {" ".join(names)}')
        print(f'[{now()}] {text}', flush=True)
        key = f'lead_intake:base_maps:{aprefix}:{time.strftime("%Y%m%dT%H%M")}'
        try:                                             # never silent (2026-10-13): a board notice, else exit 3
            print(f'[{now()}] board notice #{board(text, key)}', flush=True)
        except Exception as e2:                          # noqa: BLE001
            print(f'[{now()}] BASE MAPS NOT QUEUED AND NO BOARD NOTICE ({e2!r:.200}): exit 3', flush=True)
            record_sheet(names)
            return 3
    else:
        colour_intake(job['scroll'], aprefix, sheet, box, names, job.get('ink_all', {}).get('basemap_shards', 1), led,
                      jid, ROOT / job_path)
    print(f'[{now()}] INTAKE READY {sheet} (box {box}): {len(names)} lines; the annotator picks them up from '
          'workspace.json', flush=True)
    record_sheet(names)
    return 0


def block_main(job_path, prefix, box, sheet, aprefix, rest):
    from intake_closeup import context as closeup_context, retain_fiber_policy
    overlays, targets, ct_only = block_args(rest)
    job = read(ROOT / job_path)
    layout = Path(wait_review(job, prefix)['layout'])
    review_layout = layout
    if annotator_first(job, prefix):
        return annotator_main(job_path, job, prefix, box, sheet, aprefix, overlays, targets, review_layout)
    W, tag, name = ink_run(job, prefix)
    # 2026-10-09 (user: the annotator and the whole-sheet TIFF "can be performed independently (and should be)"):
    # phase 1 needs no ink -- the ink run's CT page, whose strip plan is the G12k strip's own (the same layout and
    # coverage) -> the sheet volume, the published CT, the config entry, the line names; phase 2 needs only the composed
    # G12k sheet map (written a minute after the last unit) -> the lines.  The whole-sheet strip TIFF and its PNGs are
    # published once the ink run has written them; nothing here waits for them.
    ct_led = W / 'ct' / f'{name}_ct_strip.json'
    wait_files([W / 'blocks.json', ct_led] + [ROOT / t for t in targets], "the ink run's CT page")
    out = ROOT / 'output/ink_vcrender_20260929/boxes' / box
    out.mkdir(parents=True, exist_ok=True)
    log = out / 'intake_blocks.log'
    cfg_path = ROOT / 'configs/ink' / f'readerv2_vcrender_{box.lower()}.json'
    if not cfg_path.exists():
        # the CT strip page (sheet_strip --texture) needs a layout whose bake grid is the 1 px/vox sheet grid: the ink
        # run's stand-in when the review bake fell back to a coarser step (2026-10-07 PHerc0211 21^3: 2 vox/px)
        layout = strip_layout_of(W, layout)
        c = vc_config(read(TEMPLATES['G12k']), job, prefix, box, sheet, layout, 'G12k')
        c['controls'][0]['blocks_from'] = rel(W)
        c['vc_render'] = dict(c['vc_render'], threads=24)
        cfg_path.write_text(json.dumps(c, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    tl = box.lower()
    # 2026-10-06: the sheet volume, its mask and the CT page come from the block run itself
    # (scripts/ink/sheet_from_blocks.py, C pixel work) -- a 21^3 sheet cannot be exported or rendered whole ("out of
    # memory for a 785141 x 5729 node grid" on the PHerc1203 z-tall) -- so the whole-sheet export is never needed;
    # sheetvol / ctpage then only cut the CT strip page and publish
    if not (out / f'{tl}_layers_report.json').exists():
        busy('the sheet volume (sheet_from_blocks)')
        with open(log, 'ab') as lf:
            rc = subprocess.run([str(PY), '-u', str(ROOT / 'scripts/ink/sheet_from_blocks.py'), str(cfg_path)],
                                cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f'[{now()}] sheet_from_blocks exit {rc}', flush=True)
        if rc != 0:
            raise SystemExit(f'sheet_from_blocks.py exit {rc} (see {log})')
    rep = out / f'{tl}_layers_report.json'
    ct_pub = ROOT / 'ink_sheets_xyz/G12k/ct' / f'{sheet}_ct.tif'
    rc = 0
    if not (rep.exists() and ct_pub.exists()):         # a resumed intake: both published already, nothing to cut
        busy('the CT page and the sheet volume (ctpage,sheetvol)')
        rc = driver(cfg_path, 'ctpage,sheetvol', log)
    if not rep.exists() or not ct_pub.exists():
        raise SystemExit(f'ctpage,sheetvol exit {rc}: no volume report or CT page (see {log})')
    # 2026-10-08 (user: "Remove unnecessarily defensive tests and busywork"): no gate on a sampled re-read of the sheet
    # volume (its chunks are the converter's own files, hard-linked) and no w0 / w4 single-window sheets (two optional
    # comparison maps in the explorer)
    led = read(ct_led)                                  # the line plan (the G12k strip page's own)
    closeup = closeup_context(job, review_layout, read(cfg_path))
    with WsLock():
        cfg = read(ANNOTATE)
        changed = False
        if not any(s['prefix'] == aprefix for s in cfg['sheets']):
            shutil.copy2(ANNOTATE, out / f'readerv2_annotate_config_before_{aprefix}.json')
            why = (f'{now()} lead_intake.py --blocks: {job["scroll"]} {job["id"]} {prefix[:-1] or job["label"]} sheet, '
                   f'box {box}; maps from the job\'s block inkall ({rel(W)}), sheet volume = its block renders hard-linked.')
            cfg['sheets'].append(sheet_entry(aprefix, box, job['scroll'], sheet, job.get('z_top_to_bottom', True),
                                             overlays, why))
            held = held_out_pieces(led, [ROOT / t for t in targets])
            if held:
                cfg.setdefault('lead_areas', []).append(lead_area(job['scroll'], sheet, box, held, targets))
            changed = True
        entry = next(s for s in cfg['sheets'] if s['prefix'] == aprefix)
        names = intake_line_names(led, aprefix, cfg, box)
        closeup = retain_fiber_policy(closeup, entry.get('closeup'))
        if entry.get('closeup') != closeup:
            entry['closeup'] = closeup
            changed = True
        if changed:
            from workspace_lock import write_text_durable   # (2026-11-06) flushed before the rename; .prev kept
            write_text_durable(ANNOTATE, json.dumps(cfg, indent=1, ensure_ascii=False) + '\n', keep_prev=True)
    # phase 2: the composed best-quality sheet map(s) -> the published set the lines' maps are cut from
    g12 = ROOT / 'ink_sheets_xyz/G12k'
    maps = [(W / 'maps' / f'{tag}_G12k.tif', g12 / f'{sheet}_G12k_vcrender_bestquality_ink.tif')]
    maps += [(W / 'maps' / f'{tag}_{m}.tif', ROOT / 'ink_sheets_xyz' / ('' if m == 'readerv2' else m) /
              f'{sheet}_{m}_vcrender_bestquality_ink.tif') for m in overlays]
    led_pub = g12 / 'strips' / f'{sheet}_G12k_vcrender_bestquality_ink_strip.json'
    calls = annotate_builds(names, all(s.exists() for s, _ in maps))
    if ct_only:
        # 2026-10-13 (the user: "re-ink everything with TM3r ... They should be the new base models moving forward";
        # coarse-scan-ink-model's hand-off (b)): no G12k map is coming -- the lines go in with the CT and the worker inks
        # them with the configured base (TM3R then; main_p30m since 2026-10-16, the user: "always main_p30m")
        # (scripts/ink/worker_reink.py), so the intake ends with the CT-first build: no wait for
        # a G12k map, no --refresh-maps, no G12k strip page
        link_once(ct_led, led_pub)
        if lines_built(names):
            rc, secs = 0, 0.0
        else:
            busy('the CT-only line build')
            rc, secs = annotate(calls[0], log)
        print(f'[{now()}] INTAKE {"READY" if rc == 0 else "FAILED"} {sheet} (box {box}): CT-only build --no-maps exit '
              f'{rc}, {len(names)} lines in {secs:.0f}s; '
              + (f'their base maps are made outside this intake ({os.environ[SKIP_BASE_QUEUE_ENV]})'
                 if os.environ.get(SKIP_BASE_QUEUE_ENV) else
                 'the orchestrator will queue their base maps using the configured model'),
              flush=True)
        # queued here too (2026-10-13): the sweep's tm3r_step queue that follows finds every line in this live batch
        return finish_intake(job['scroll'], aprefix, sheet, names) if rc == 0 else rc
    if len(calls) == 2:                                 # CT-first: the lines now, their maps when the ink run lands
        link_once(ct_led, led_pub)
        if lines_built(names):                          # a resumed intake: the lines are in already
            print(f'[{now()}] CT-first lines of {sheet} (box {box}) already built: {len(names)} lines', flush=True)
        else:
            busy('the CT-first line build')
            rc, secs = annotate(calls[0], log)
            print(f'[{now()}] INTAKE CT-FIRST {sheet} (box {box}): build --no-maps exit {rc}, {len(names)} lines in '
                  f'{secs:.0f}s; the annotator shows them with the CT, the G12k map follows', flush=True)
    wait_files([s for s, _ in maps], 'the composed G12k sheet map')
    for s, d in maps:
        link(s, d)
    gled = W / 'strips' / f'{name}_G12k_strip.json'
    link_once(gled if gled.exists() else ct_led, led_pub)
    busy('the line build with the maps')
    rc, secs = annotate(calls[-1], log)
    print(f'[{now()}] INTAKE {"READY" if rc == 0 else "FAILED"} {sheet} (box {box}): '
          f'build{" --refresh-maps" if len(calls) == 2 else ""} exit {rc}, {len(names)} lines in {secs:.0f}s; '
          'the annotator picks them up from workspace.json; their base maps (the configured base model) are queued on '
          'the worker next', flush=True)
    if rc == 0:                                         # the catalogue is final now: worker_reink's post checks it unchanged
        rc = finish_intake(job['scroll'], aprefix, sheet, names)
    # afterwards (nothing above waited for these): the whole-sheet strip page and its previews when the ink run has
    # written them, and the plain centred-window map
    publish_strip(W, name, sheet, wait_s=1800)
    try:
        if not (g12 / f'{sheet}_G12k_vcrender_ink.tif').exists():
            busy('the plain window map (sheet-compose)')
        compose(W, tag, 'G12k', 'w2', g12 / f'{sheet}_G12k_vcrender_ink.tif', log)
    except SystemExit as e:
        print(f'[{now()}] plain window map not composed: {e}', flush=True)
    return rc


def annotate_builds(names, maps_ready):
    """The readerv2_annotate.py calls that put a sheet's lines into the annotator: one build when the composed G12k map
    is already there, else CT-first (2026-10-13, user: "do 2"; the PHerc1218 tile-cut sheet waited ~3 h for its 93 G12k
    units with the CT page done) -- a build as soon as the sheet volume and the CT page exist (packs, workspace, label
    migration: the annotator shows the lines with the CT alone) and `--refresh-maps` once the map lands (the catalogues
    from the published maps; the open line's maps reload by themselves).
    Never the base maps (--no-maps): since 2026-10-12 20:20 the base is TM3, not the ink run's G12k map, so they are an
    inference, and this CPU job's own build would run it on the CPU (an orchestrator job without a card sees none) and
    race a `basemaps` GPU job on the same files. Base maps come from `readerv2_annotate.py basemaps` jobs."""
    if maps_ready:
        return [['build', '--no-maps', '--only', *names]]
    return [['build', '--no-maps', '--only', *names], ['build', '--refresh-maps', '--no-maps', '--only', *names]]


def line_build_calls(names, todo):
    """The readerv2_annotate.py calls of an annotator-first line build: `build --only` the lines not built yet, then,
    when some were built before, `workspace --only` every line of the sheet -- build --only registers only its own lines,
    and a line an interrupted attempt built never reached workspace.json (2026-10-21: PHerc0358 bk2ff lines 01-07, built
    by the cancelled first attempt of job 18685, were neither served nor inked); all built: a map refresh."""
    if not todo:
        return [['build', '--refresh-maps', '--no-maps', '--only', *names]]
    calls = [['build', '--no-maps', '--only', *todo]]
    if len(todo) < len(names):
        calls.append(['workspace', '--only', *names])
    return calls


def annotate(args, log):
    """readerv2_annotate.py <args> under the workspace lock (a build rewrites workspace.json from the config); returns
    (exit code, seconds)."""
    t = time.time()
    with WsLock(), open(log, 'ab') as lf:
        rc = subprocess.run([str(PY), '-u', str(ROOT / 'scripts/ink/readerv2_annotate.py'), *args], cwd=str(ROOT),
                            stdout=lf, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t


def wait_files(files, what, poll=20):
    """Return once every file exists (polled every `poll` s)."""
    said = False
    while not all(f.exists() for f in files):
        if not said:
            print(f'[{now()}] waiting for {what}: {[f.name for f in files if not f.exists()]}', flush=True)
            claim_gb(INTAKE_IDLE_GB, f'waiting for {what}')
            said = True
        time.sleep(poll)


def link_once(src, dst):
    """A hard link unless dst already exists (a strip plan published from the CT page or the G12k page: the same plan)."""
    if not dst.exists():
        link(src, dst)


def publish_strip(W, name, sheet, wait_s=0):
    """The ink run's whole-sheet G12k strip page (.tif, .png, _preview.png) into the published set, waiting up to
    wait_s for sheet_strip's ledger (written after the page and its PNGs)."""
    g12 = ROOT / 'ink_sheets_xyz/G12k'
    led = W / 'strips' / f'{name}_G12k_strip.json'
    t = time.time()
    if not led.exists() and wait_s:
        claim_gb(INTAKE_IDLE_GB, "waiting for the ink run's strip page")
    while not led.exists() and time.time() - t < wait_s:
        time.sleep(30)
    pairs = [(W / 'strips' / f'{name}_G12k_strip.tif', g12 / f'{sheet}_G12k_vcrender_bestquality_ink_strip.tif')]
    pairs += [(W / 'strips' / f'{name}_G12k_strip{e}', g12 / 'strips' / f'{sheet}_G12k_vcrender_bestquality_ink_strip{e}')
              for e in ('.png', '_preview.png')]
    done = [d.name for s, d in pairs if s.exists() and (link_once(s, d) or True)]
    print(f'[{now()}] strip page published: {done or "not written yet"}', flush=True)


def selftest():
    job = dict(scroll='PHercX', id='phercx_21cube', label='21x21x21', exp='output/phercx', raw_zarr='G:/x/raw.zarr',
               voxel_um=9.362)
    W, tag, name = ink_run(job, 'squares_')
    assert (W.name, tag, name) == ('squares_ink_all', 'phercx_21cube_squares', 'PHercX_21cube_21x21x21_squares')
    W, tag, name = ink_run(job, '')
    assert (W.name, tag, name) == ('ink_all', 'phercx_21cube', 'PHercX_21cube_21x21x21')
    led = dict(piece_fields=['x0', 'x1', 'y0', 'y1'], piece_list=[[0, 10, 0, 5], [12, 20, 0, 5], [25, 30, 0, 5]],
               fragment_fields=['piece', 'line'], fragment_list=[[0, 0], [1, 0], [2, 2]], line_list=[[0], [1], [2]])
    import selftest_scratch as scratch
    with scratch.scratch('lead_intake') as td:
        f = Path(td) / 'loc.json'
        f.write_text(json.dumps(dict(sheet_rc=[[1, 3], [2, 14], [9, 14], [1, 11]])))
        assert held_out_pieces(led, [f]) == [0, 1], held_out_pieces(led, [f])
    assert line_names(led, 'PX') == ['PX_line01', 'PX_line03']
    # an intake under RV2A_CONFIG (a scratch annotator config) hands that config to its base-maps job (2026-11-01)
    sent, real_orch, had = [], globals()['orch'], os.environ.get('RV2A_CONFIG')

    def fake_orch(route, body=None):
        if body is not None:
            sent.append(body)
            return dict(id=1)
        return []
    globals()['orch'] = fake_orch
    try:
        os.environ['RV2A_CONFIG'] = 'D:/scratch/readerv2_annotate_x.json'
        submit_basemaps('PHercX', 'PX', ['PX_line01'])
        assert sent and sent[-1].get('env', {}).get('RV2A_CONFIG') == 'D:/scratch/readerv2_annotate_x.json', sent
        os.environ.pop('RV2A_CONFIG')
        submit_basemaps('PHercX', 'PX', ['PX_line01'])
        assert 'RV2A_CONFIG' not in sent[-1].get('env', {}), sent[-1]
        # the submit key names the intake job's run (2026-11-04): a later run of the same lines gets new jobs
        orch_env = {v: os.environ.pop(v, None) for v in ('ORCH_JOB_ID', 'ORCH_ATTEMPT')}
        try:
            submit_basemaps('PHercX', 'PX', ['PX_line01'])
            assert sent[-1]['submit_key'] == f'intake-basemaps:PX:{time.strftime("%Y%m%d")}:part1of1', sent[-1]
            os.environ.update(ORCH_JOB_ID='123', ORCH_ATTEMPT='2')
            submit_basemaps('PHercX', 'PX', ['PX_line01'])
            assert sent[-1]['submit_key'] == 'intake-basemaps:PX:job123.2:part1of1', sent[-1]
        finally:
            for v, old in orch_env.items():
                os.environ.pop(v, None)
                if old is not None:
                    os.environ[v] = old
    finally:
        globals()['orch'] = real_orch
        if had is None:
            os.environ.pop('RV2A_CONFIG', None)
        else:
            os.environ['RV2A_CONFIG'] = had
    # the base maps keep the intake job's priority (2026-11-05: run 1's went in at 5, behind 121 ablation jobs)
    sent2, real_orch2 = [], globals()['orch']

    def fake_orch2(route, body=None):
        if body is not None:
            sent2.append(body)
            return dict(id=1)
        return dict(job=dict(id=123, priority=8)) if route == 'jobs/123' else []
    globals()['orch'] = fake_orch2
    old_env = {v: os.environ.pop(v, None) for v in ('ORCH_JOB_ID', 'ORCH_ATTEMPT')}
    try:
        submit_basemaps('PHercX', 'PX', ['PX_line01'])
        assert sent2[-1]['priority'] == 5, sent2[-1]
        os.environ['ORCH_JOB_ID'] = '123'
        submit_basemaps('PHercX', 'PX', ['PX_line01'])
        assert sent2[-1]['priority'] == 8, sent2[-1]
    finally:
        globals()['orch'] = real_orch2
        for v, o in old_env.items():
            os.environ.pop(v, None)
            if o is not None:
                os.environ[v] = o
    # the sheet-colour ink (2026-11-06): the take-in plan's decoupled experiment is found (one, never two); an
    # unconfigured box gets it (no write with register=False); the overlay jobs follow their base maps
    with scratch.scratch('lead_intake_colour') as td:
        td = Path(td)
        exp = td / 'exp_decoupled'
        (exp / 'mesh' / 'dump').mkdir(parents=True)
        (exp / 'f0_stitched' / 'cubes_PRED').mkdir(parents=True)
        (exp / 'f0_stitched' / 'cubes_PRED' / 'sheet_colours.json').write_text(json.dumps(dict(policy='decouple_v1')))
        plan_dir = td / 'takein'
        plan_dir.mkdir()
        (plan_dir / 'plan.json').write_text(json.dumps(dict(meshes=dict(dump=str(exp / 'mesh' / 'dump')))))
        want = str(exp / 'f0_stitched' / 'cubes_PRED').replace('\\', '/')
        assert decoupled_colours(plan_dir) == want, decoupled_colours(plan_dir)
        src, how = colour_source('PHercX_selftest_box', plan_dir, register=False)
        assert src == dict(box='PHercX_selftest_box', enabled=True, colours=want) and how.startswith('registered'), (src, how)
        exp2 = td / 'exp2_decoupled'
        (exp2 / 'f0_stitched' / 'cubes_PRED').mkdir(parents=True)
        (exp2 / 'f0_stitched' / 'cubes_PRED' / 'sheet_colours.json').write_text(json.dumps(dict(policy='decouple_v1')))
        (plan_dir / 'source_job.json').write_text(json.dumps(dict(run=str(exp2 / 'run'))))
        assert decoupled_colours(plan_dir) is None                   # two experiments: never a guess
        (plan_dir / 'source_job.json').unlink()
        (plan_dir / 'plan.json').write_text(json.dumps(dict(meshes=str(td / 'elsewhere'))))
        src, how = colour_source('PHercX_selftest_box', plan_dir, register=False)
        assert src is None and 'no source' in how, (src, how)
    sent3, real_orch3 = [], globals()['orch']

    def fake_orch3(route, body=None):
        if body is not None:
            sent3.append(body)
            return dict(id=500 + len(sent3))
        return []
    globals()['orch'] = fake_orch3
    try:
        ids = submit_colour_maps('PHercX', 'PX', ['PX_line01'], 1, None, [77])
        spec = sent3[-1]
        assert ids == [501] and spec['after_ended'] == [77] and '--sheet-colours' in spec['argv'], spec
        assert spec['argv'][spec['argv'].index('--only') + 1:] == ['PX_line01'] and 'sheet_colour_ink' in spec['tags'], spec
    finally:
        globals()['orch'] = real_orch3
    # the line build's claim (2026-10-16): PHerc1203's sheet (15.4 GB mask, 4 of 22 stacks at 7.4 GB) -> 89 GB; a small
    # sheet keeps the 48 GB floor; nothing known -> the floor
    gib = 2 ** 30
    assert claim_for_stacks([int(7.43 * gib)] * 4 + [gib] * 18, 4, 48, int(15.4 * gib)) == 89, \
        claim_for_stacks([int(7.43 * gib)] * 4 + [gib] * 18, 4, 48, int(15.4 * gib))
    assert claim_for_stacks([gib] * 3, 4, 48, gib) == 48
    assert claim_for_stacks([], 4, 48) == 48
    assert claim_for_stacks([10 * gib] * 2, 1, 0) == 25          # one thread: only the largest stack counts
    # a resumed line build registers every line, not only the ones it builds (2026-10-21)
    assert line_build_calls(['a', 'b', 'c'], ['c']) == [['build', '--no-maps', '--only', 'c'],
                                                         ['workspace', '--only', 'a', 'b', 'c']]
    assert line_build_calls(['a', 'b'], ['a', 'b']) == [['build', '--no-maps', '--only', 'a', 'b']]
    assert line_build_calls(['a', 'b'], []) == [['build', '--refresh-maps', '--no-maps', '--only', 'a', 'b']]
    # one ordered pass (2026-10-21): mask 9 + held 12 x 4 = 48 + slack 4 -> 61 x 1.15 + 2 = 72.15 -> 73; a 20 GB budget
    # holds batches of 5 x 4 = 20 -> (9 + 20 + 4) x 1.15 + 2 = 39.95 -> 40
    assert claim_for_stacks([4 * gib] * 12, 4, 0, 9 * gib, 64 * gib) == 73, claim_for_stacks([4 * gib] * 12, 4, 0, 9 * gib, 64 * gib)
    assert claim_for_stacks([4 * gib] * 12, 4, 0, 9 * gib, 20 * gib) == 40, claim_for_stacks([4 * gib] * 12, 4, 0, 9 * gib, 20 * gib)
    led_t = dict(led, line_fields=['dy', 'h', 'tray'], line_list=[[0, 5, 0], [6, 5, 1], [12, 5, 1]],
                 fragment_list=[[0, 0], [1, 1], [2, 2]])         # the kibble tray is left out unless it holds a lead
    assert line_names(led_t, 'PX') == ['PX_line01'], line_names(led_t, 'PX')
    assert line_names(led_t, 'PX', {2}) == ['PX_line01', 'PX_line03'], line_names(led_t, 'PX', {2})
    with scratch.scratch('lead_intake_link') as td:
        import errno
        from unittest.mock import patch
        src, dst = td / 'a.tif', td / 'other' / 'a.tif'
        src.write_bytes(b'one sheet')
        real = os.link

        def across(a, b):                                  # the destination is on another drive: only its own files link
            if Path(a).parent != Path(b).parent:
                raise OSError(errno.EXDEV, 'another drive')
            real(a, b)
        with patch.object(os, 'link', across):
            link(src, dst)
            assert dst.read_bytes() == b'one sheet' and not src.samefile(dst) and [p.name for p in dst.parent.iterdir()] == ['a.tif']
            link(src, dst)                                 # the same content is already there
            dst.write_bytes(b'two sheet')
            try:
                link(src, dst)
            except SystemExit as exc:
                assert 'refusing to replace' in str(exc)
            else:
                raise AssertionError('replaced a different file')
        link(src, td / 'b.tif')
        assert src.samefile(td / 'b.tif')
    all_tray = dict(led_t, line_list=[[0, 5, 1], [6, 5, 1], [12, 5, 1]])
    try:
        intake_line_names(all_tray, 'PX', {}, 'B')
    except SystemExit as exc:
        assert 'no annotator-eligible strip lines' in str(exc)
    else:
        raise AssertionError('An all-tray sheet must stop before publishing an empty selection')
    assert intake_line_names(all_tray, 'PX', {'lead_areas': [dict(box='B', pieces=[2])]}, 'B') == ['PX_line03']
    la = lead_area('PHerc0000', 'S', 'B', {5, 3}, ['t.json'])          # leads are tracked, never held out
    assert la['pieces'] == [3, 5] and la['box'] == 'B' and 'NOT held out' in la['note'], la
    cfg = dict(no_train_areas=[dict(box='B', pieces=[1])], lead_areas=[la, dict(box='C', pieces=[9])])
    assert box_lead_pieces(cfg, 'B') == {1, 3, 5} and box_lead_pieces({}, 'B') == set(), box_lead_pieces(cfg, 'B')
    e = sheet_entry('PX', 'PHercX_box', 'PHercX', 'S', True, ['readerv2', 'I24k'], 'test')
    assert [o['id'] for o in e['overlays']] == ['readerv2_bq', 'i24k_bq', 'i24k_plain']
    assert e['overlays'][0]['source'] == 'ink_sheets_xyz/S_readerv2_vcrender_bestquality_ink.tif'
    assert e['overlays'][1]['source'] == 'ink_sheets_xyz/I24k/S_I24k_vcrender_bestquality_ink.tif'
    # CT-first: the lines go in with the CT before the G12k map, whose arrival only refreshes their maps
    # (and never the base maps: a TM3 inference, a GPU job's)
    assert annotate_builds(['A_line01', 'A_line03'], True) == [['build', '--no-maps', '--only', 'A_line01', 'A_line03']]
    assert annotate_builds(['A_line01'], False) == [['build', '--no-maps', '--only', 'A_line01'],
                                                    ['build', '--refresh-maps', '--no-maps', '--only', 'A_line01']]
    assert all('--no-maps' in c for ready in (True, False) for c in annotate_builds(['A_line01'], ready))
    assert block_args(['--overlays', 'readerv2', 'a.json']) == (['readerv2'], ['a.json'], False)
    assert block_args(['a.json']) == (['readerv2', 'I24k'], ['a.json'], False) and \
        block_args([]) == (['readerv2', 'I24k'], [], False)
    # --ct-only anywhere (the worker TM3R hand-off): the same overlays and targets, and the flag
    assert block_args(['--overlays', ',', '--ct-only']) == ([], [], True)
    assert block_args(['--ct-only', 'a.json']) == (['readerv2', 'I24k'], ['a.json'], True)
    links = block_links(ROOT / 'r', 't', 'n', 'S', ['readerv2'])
    assert links[0][1].name == 'S_G12k_vcrender_bestquality_ink.tif' and links[-1][1].parent.name == 'ink_sheets_xyz'
    t = read(TEMPLATES['G12k'])
    a = vc_config(t, job, 'squares_', 'PHercX_sq', 'PHercX_sq_sheet', ROOT / 'output/phercx/run/qc_review', 'G12k')
    assert a['boxes'] == ['PHercX_sq'] and a['controls'][0]['name'] == 'PHercX_sq_sheet'
    assert a['strips']['ct_ledger_files'] == {} and a['model'] == t['model']
    assert a['compare']['layer_volumes']['PHercX_sq']['zarr'] == 'output/phercx/squares_layers/phercx_21cube_layers.zarr'
    b = vc_config(t, job, '', 'PHercX_main', 'PHercX_main_sheet', ROOT / 'output/phercx/run/qc_review', 'G12k')
    assert b['strips']['ct_ledger_files'] == {'PHercX_main_sheet': 'output/phercx/strip/PHercX_21cube_21x21x21_strip.json'}
    assert b['compare']['layer_volumes']['PHercX_main']['zarr'] == 'output/phercx/layers/phercx_21cube_layers.zarr'
    assert job_strip_name(dict(scroll='PHerc1203', id='pherc1203_umb21x14x14', label='21x14x14')) == \
        'PHerc1203_umb21x14x14_21x14x14'
    i = vc_config(read(TEMPLATES['I24k']), job, '', 'PHercX_main', 'S', ROOT / 'l', 'I24k')
    assert i['model_tag'] == 'I24k' and i['ink_outs'] == 'ink_sheets_xyz/I24k'
    with scratch.scratch('lead_intake') as td:                 # the CT page's layout: the ink run's stand-in if any
        w = Path(td) / 'ink_all'
        if strip_layout_of(w, Path(td) / 'qc_review') != Path(td) / 'qc_review':
            raise AssertionError('strip_layout_of without a stand-in')
        (w / 'strip_layout' / 'bake').mkdir(parents=True)
        (w / 'strip_layout' / 'bake' / 'sheet_rawtex_coverage.tif').write_bytes(b'x')
        assert strip_layout_of(w, Path(td) / 'qc_review') == w / 'strip_layout'
    with scratch.scratch('lead_intake') as td:                 # the workspace lock: exclusive, released, stale broken
        p = Path(td) / 'closeups' / 'workspace.lock'
        with WsLock(p, wait_s=1):
            assert p.read_text().split()[0] == str(os.getpid())
            try:
                with WsLock(p, wait_s=1):
                    raise AssertionError('a held lock was taken again')
            except SystemExit:
                pass
        assert not p.exists()
        p.write_text('1 old')
        os.utime(p, (time.time() - 9000, time.time() - 9000))
        with WsLock(p, wait_s=1):                              # an unreadable holder record: taken
            assert p.read_text().split()[0] == str(os.getpid())
        from workspace_lock import proc_created
        me = proc_created(os.getpid())
        p.write_text(f'{os.getpid()} 2026-10-21T20:26:51Z {me + 1}')     # this pid, another process's creation: gone
        with WsLock(p, wait_s=1):                              # 2026-10-21: taken at once, not after 2 h
            assert p.read_text().split()[2] == str(me)
        p.write_text(f'{os.getpid()} 2026-10-21T20:26:51Z {me}')         # a live holder, however old: kept
        os.utime(p, (time.time() - 9000, time.time() - 9000))
        try:
            with WsLock(p, wait_s=1):
                raise AssertionError('a live holder\'s old lock was broken')
        except SystemExit:
            pass
        p.unlink()
        assert WsLock().path == ROOT / read(ANNOTATE)['workspace'] / 'closeups' / 'workspace.lock'
    # one thread; the memory claim follows the phase, only inside an orchestrator job (outside one: no call, no error)
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as S
    assert INTAKE_THREADS == 1 and INTAKE_IDLE_GB < INTAKE_BUSY_GB
    saved = os.environ.pop('ORCH_JOB_ID', None)
    try:
        claim_gb(INTAKE_IDLE_GB, 'selftest')
        assert CLAIM == {}, CLAIM
    finally:
        if saved is not None:
            os.environ['ORCH_JOB_ID'] = saved
    with S.scratch('lead_intake_lines_built') as d:            # a resumed CT-first intake skips a build of built lines
        for n, files in (('A_line01', ('stack.npy', 'region.json')), ('A_line02', ('stack.npy',))):
            (d / 'regions' / n).mkdir(parents=True)
            for f in files:
                (d / 'regions' / n / f).write_bytes(b'x')
        assert lines_built(['A_line01'], d) and not lines_built(['A_line01', 'A_line02'], d)
        assert not lines_built([], d) and not lines_built(['A_line09'], d)
    # the base maps after an intake (2026-10-13): a sweep box whose lines a live re-ink batch already names queues
    # nothing (worker_reink's per-line idempotence); a land_* intake queues its lines; a line on the configured base is
    # skipped; a failed queue posts a board notice, and only when that fails too is the rc 3
    from unittest.mock import patch
    with (S.scratch('lead_intake_base_maps') as d,
          patch.object(TE, 'remote_machines', return_value={'worker': {'slot': 'ink'}}),
          patch.dict(os.environ, {'SCROLLFIESTA_WORKER': 'worker', 'ORCH_MACHINE': ''})):
        good = 'c' * 64
        cfg = dict(workspace=str(d), model=dict(checkpoint='m.pth', sha256=good, label='TM3R'))
        regs = []
        for n, sha in (('P_line01', None), ('P_line02', 'd' * 64), ('P_line03', good)):
            (d / 'regions' / n).mkdir(parents=True)
            (d / 'regions' / n / 'region.json').write_text(json.dumps(dict(name=n, checks=dict(base_sha256=sha) if sha else {})))
            regs.append(dict(name=n, scroll='S', dir=f'regions/{n}'))
        (d / 'workspace.json').write_text(json.dumps(dict(regions=regs)))
        sent, posts = [], []

        def submit(j):
            sent.append(j)
            return 100 + len(sent)

        def post(text, key):
            posts.append((text, key))
            return 7

        def boom(j):
            raise SystemExit('the orchestrator refused (500)')

        def no_board(text, key):
            raise OSError('no service')
        names = ['P_line01', 'P_line02', 'P_line03']
        kw = dict(cfg=cfg, ws=d, live=[], post=post)
        with (patch.object(TE, 'remote_machines', return_value={}),
              patch.dict(os.environ, {'SCROLLFIESTA_WORKER': '', 'ORCH_MACHINE': ''}),
              patch.object(TE, 'machine', return_value={}), patch.object(TE, 'gpu_uuids', return_value=[]),
              patch.dict(globals(), submit_basemaps=lambda *args, **kwargs: (sent.append((args, kwargs)) or [77], []))):
            assert queue_base_maps('S', 'P', 'Sh', names, **kw) == (0, [77])
            assert sent.pop() == (('S', 'P', ['P_line01', 'P_line02']), dict(gpu='none', reverse=True))
        # the sweep box: tm3r_step's batch is live and names lines 01-02 -> nothing queued, nothing posted
        assert queue_base_maps('S', 'P', 'Sh', names, submit=submit, busy={'P_line01', 'P_line02'}, **kw) == (0, [])
        assert sent == [] and posts == []
        # a land_* intake: nothing live -> lines 01 (no base) and 02 (another base) queued, 03 is on the base
        rc, ids = queue_base_maps('S', 'P', 'Sh', names, submit=submit, busy=set(), **kw)
        assert rc == 0 and ids == [101, 102, 103, 104] and len(sent) == 4, (rc, ids, len(sent))
        assert all(j['argv'][-2:] == ['P_line01', 'P_line02'] for j in sent), [j['argv'][-3:] for j in sent]
        assert len({j['submit_key'] for j in sent}) == 4 and all(':S:P_i' in j['submit_key'] for j in sent)
        assert queue_base_maps('S', 'P', 'Sh', ['P_line03'], submit=boom, busy=set(), **kw) == (0, [])   # on the base
        # a failed queue: loud -- a board notice (rc 0, the intake stands); with no board either, rc 3
        assert queue_base_maps('S', 'P', 'Sh', names, submit=boom, busy=set(), **kw) == (0, [])
        assert len(posts) == 1 and 'NOT queued' in posts[0][0] and 'worker_reink.py queue S' in posts[0][0], posts
        assert queue_base_maps('S', 'P', 'Sh', names, submit=boom, busy=set(), cfg=cfg, ws=d, live=[],
                               post=no_board) == (3, [])
    # SKIP_BASE_QUEUE_ENV (2026-10-16): finish_intake records the sheet but queues nothing; without it, it queues
    g = globals()
    keep = {k: g[k] for k in ('queue_base_maps', 'record_sheet')}
    calls = []
    g['queue_base_maps'] = lambda *a, **k: (calls.append('queue'), (0, [7]))[1]
    g['record_sheet'] = lambda names: calls.append('record')
    old = os.environ.pop(SKIP_BASE_QUEUE_ENV, None)
    try:
        os.environ[SKIP_BASE_QUEUE_ENV] = 'local base maps'
        assert finish_intake('S', 'P', 'Sh', ['P_line01']) == 0 and calls == ['record'], calls
        del os.environ[SKIP_BASE_QUEUE_ENV]
        assert finish_intake('S', 'P', 'Sh', ['P_line01']) == 0 and calls == ['record', 'queue', 'record'], calls
    finally:
        g.update(keep)
        if old is not None:
            os.environ[SKIP_BASE_QUEUE_ENV] = old
    print('lead_intake selftest: PASS')
    return 0


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        sys.exit(selftest())
    if len(sys.argv) >= 7 and sys.argv[5] == '--blocks':
        p = '' if sys.argv[2] == '-' else sys.argv[2]
        sys.exit(block_main(sys.argv[1], p, sys.argv[3], sys.argv[4], sys.argv[6], sys.argv[7:]))
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
