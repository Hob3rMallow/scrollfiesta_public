"""Fiber geometry stages behind the normal close-up request and review workflow."""
from collections import deque
from itertools import count
import json
import math
from pathlib import Path
import subprocess

import explore_fibers as F
import closeup_final_recovery as R
import closeup_native_alignment as N

OPERATIONS = ('closeup', *F.OPERATIONS)
LABELS = {'closeup': 'Close-up', 'repair': 'Quadribbon repair', 'assembly': 'Assembly repair', 'depth-restore': 'Restore masked coverage', 'align': 'Align fibers', 'align-closeup': 'Align fibers + close-up', 'snap': 'Snapped close-up'}
FINAL_STAGES = ('fiber_final_seed', 'fiber_final_field', 'fiber_final_align', 'fiber_final_reframe')
STAGES = ('fiber_seed', 'fiber_field', 'fiber_align', 'fiber_reframe', 'fiber_complete', *FINAL_STAGES)
STAGE_LABELS = dict(zip(STAGES, ('Preparing selected surface', 'Inferring fibers', 'Aligning fibers',
                               'Rebuilding aligned surface', 'Merging close-up geometry',
                               'Preparing completed surface', 'Inferring fibers on completed surface',
                               'Realigning completed surface', 'Rebuilding final aligned surface')))


def completion_sources(config, root):
    """Required pools must exist; unavailable historical extras are recorded and omitted."""
    sources, skipped, seen = [], [], set()
    for key in ('pool', 'pool_extra'):
        for value in config.get(key, []):
            path = (Path(root) / value).resolve()
            if path in seen:
                continue
            seen.add(path)
            missing = [name for name in ('stage6_repaired.vmesh', 'stage6_repaired_chart.i32')
                       if not (path/name).is_file()]
            if missing:
                if key == 'pool':
                    raise FileNotFoundError(f'Required close-up pool {path} is missing {", ".join(missing)}')
                skipped.append(dict(layout=str(path), missing=missing, reason='optional pool unavailable'))
            else:
                sources.append(dict(layout=str(path)))
    return dict(sources=sources, skipped_optional=skipped)


STRIP_TURN_REFUSED = 3          # closeup_strip_turn's exit status for a geometric refusal (strip_turn.json says why)
STAGE_CAPABILITY = 'closeup_complete_stage_v1'   # ink_closeup --complete-chain runs the whole fiber_complete stage
GAIN_CAPABILITY = 'closeup_complete_until_gain_v1'
# The chain's strict-then-relaxed mode (2026-11-05, output/closeup_gate_ablation_20261105): "relax_after_converged" runs
# the record's passes to their gain stop, then admits charts with 3 contacts, a 20 vox layer gate and conflicting charts
# split, until the gain stops again.  Used when the frozen engine declares it, unless the close-up config sets
# relax_after_converged false.
RELAX_CAPABILITY = 'closeup_complete_relax_v1'
# The certificate gate (2026-11-06, output/closeup_all_10cube_junctions_20261106/REPORT.html): a completion pass keeps out
# a pool chart that the inventory's stacked-layer certificate places a layer from a chart the surface holds, so growth
# through a junction where two wraps touch cannot carry the close-up onto the next wrap (PHerc0358 dc close-up eaa8db:
# 697 crossing pairs -> 3).  The sheet's close-up config names the certificate ("layer_pairs": {"csv", "min_hits"}; the
# compact form of closeup_join --certificate-pairs reads with the same min_hits); used when the frozen engine declares it.
GATE_CAPABILITY = 'closeup_layer_gate_v1'
# Ownership among a sheet's close-ups (2026-11-09, output/closeup_dedup_20261109/REPORT.html; the user: "the same text is
# being attached in multiple places ... make sure we use the material on the *right* close-up").  The accepted
# close-ups of PHerc0211 showed 73% of their papyrus more than once: every completion adopted from the one pool, the
# other close-ups' own seed pieces included.  With it a completion pass adopts no pool chart that is another live
# close-up's seed or that a finished close-up of the sheet holds (the pass config's "ownership"), and the chain writes
# the close-up's holdings (the review charts it holds and the pass that adopted each: the job's "holdings"), which the
# stage's ownership check ranks by (closeup_splice.owners_native).  Used when the frozen engine declares it; the
# close-up config's "ownership": false turns it off.
OWN_CAPABILITY = 'closeup_ownership_v1'
# How far a completion may grow over a sheet laid out in windows (2026-12-26).  The large sheets of PHerc0139 are cut
# into windows for the display; a window's edge is no edge of the papyrus, so a completion went on into the next window
# and the one after it without end.  With it a pass adopts papyrus of the request's own piece within 256 vox of the box,
# none of any other window, and nothing that would lie more than 256 vox past the surface the completion started from
# (the engine's defaults).  Used when the frozen engine declares it and the sheet's review was cut into windows or put
# together from them (WINDOW_SIGNS), or the close-up config says "adopt_window": true; false turns it off.  A sheet in
# one piece needs only the table of its pieces.
WINDOW_CAPABILITY = 'closeup_adopt_window_v1'
WINDOW_PIECES = 'region_pack.csv'
WINDOW_SIGNS = ('sheet_windows_charts.csv', 'segment_compose.json')


def completion_in_engine(frozen):
    """Whether the request's frozen close-up engine runs the whole completion stage itself (ink_closeup
    --complete-chain), including continuation until measured gain. Both capabilities must be in the manifest for
    this exact binary. Older frozen engines use the compatible single-pass command until the same gain threshold."""
    try:
        entry = frozen['tools']['fiber_closeup']
        manifest = json.loads((Path(entry['path']).parent/'manifest.json').read_text(encoding='utf-8'))
    except (KeyError, TypeError, OSError, ValueError):
        return False
    if not isinstance(manifest, dict) or manifest.get('sha256') != entry.get('sha256'):
        return False
    return {STAGE_CAPABILITY, GAIN_CAPABILITY}.issubset(manifest.get('capabilities') or [])


def completion_relaxes(frozen, config):
    """Whether the completion chain continues past the strict passes' gain stop with the relaxed admission: the frozen
    engine's own manifest declares RELAX_CAPABILITY (as completion_in_engine checks its manifest) and the close-up config
    does not turn it off."""
    if config.get('relax_after_converged', True) is False:
        return False
    try:
        entry = frozen['tools']['fiber_closeup']
        manifest = json.loads((Path(entry['path']).parent/'manifest.json').read_text(encoding='utf-8'))
    except (KeyError, TypeError, OSError, ValueError):
        return False
    if not isinstance(manifest, dict) or manifest.get('sha256') != entry.get('sha256'):
        return False
    return RELAX_CAPABILITY in (manifest.get('capabilities') or [])


def completion_gate(frozen, config):
    """The pass config's "layer_pairs" (the certificate gate) when the close-up config names a certificate and the frozen
    engine's own manifest declares GATE_CAPABILITY (as completion_relaxes checks its manifest); else None."""
    gate = config.get('layer_pairs')
    if not isinstance(gate, dict) or not gate.get('csv'):
        return None
    try:
        entry = frozen['tools']['fiber_closeup']
        manifest = json.loads((Path(entry['path']).parent/'manifest.json').read_text(encoding='utf-8'))
    except (KeyError, TypeError, OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get('sha256') != entry.get('sha256'):
        return None
    if GATE_CAPABILITY not in (manifest.get('capabilities') or []):
        return None
    return dict(csv=str(gate['csv']), min_hits=int(gate.get('min_hits', 3)))


def completion_window(frozen, config, sources):
    """The pass config's "adopt_window" when the review of the sheet's own pool (beside the pool's mesh or one folder up)
    has the table of its pieces, its large sheets were cut into windows or put together from them (WINDOW_SIGNS; or the
    close-up config asks for the limit), and the frozen engine's own manifest declares WINDOW_CAPABILITY (as
    completion_relaxes checks its manifest); else None.  sources: sources.json."""
    asked = config.get('adopt_window')
    if asked is False:
        return None
    try:
        entry = frozen['tools']['fiber_closeup']
        manifest = json.loads((Path(entry['path']).parent/'manifest.json').read_text(encoding='utf-8'))
    except (KeyError, TypeError, OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get('sha256') != entry.get('sha256'):
        return None
    if WINDOW_CAPABILITY not in (manifest.get('capabilities') or []):
        return None
    layout = Path(config['layout']).resolve()
    for item in sources['sources']:
        pool = Path(item['layout']).resolve()
        if pool not in (layout, layout.parent):
            continue
        for review in (pool, pool.parent):
            if not (review/WINDOW_PIECES).is_file():
                continue
            if asked is True or any((review/name).is_file() for name in WINDOW_SIGNS):
                return dict(review=str(review), pool=str(item['layout']))
    return None


def completion_ownership(cu, frozen, config, req, cid, base, fiber):
    """(the pass config's "ownership", the job's "holdings") when the frozen engine's own manifest declares
    OWN_CAPABILITY (as completion_relaxes checks its manifest) and the close-up config does not turn it off; else
    (None, None).  The peers are the sheet's other live close-ups (closeup_splice.ownership_peers): a finished one
    reserves the charts in its holdings, another its seed's charts.  The pools carry the names the passes give them
    (sources.json); the seed's charts are the review charts of the request's own layout.  A re-evaluation that starts
    from a completed surface (completion_source) reads that surface's chart ids with its holdings; when its source has
    none it writes none of its own, and counts for the others by its seed alone."""
    if config.get('ownership', True) is False:
        return None, None
    try:
        entry = frozen['tools']['fiber_closeup']
        manifest = json.loads((Path(entry['path']).parent/'manifest.json').read_text(encoding='utf-8'))
    except (KeyError, TypeError, OSError, ValueError):
        return None, None
    if not isinstance(manifest, dict) or manifest.get('sha256') != entry.get('sha256'):
        return None, None
    if OWN_CAPABILITY not in (manifest.get('capabilities') or []):
        return None, None
    same = lambda a, b: str(a).replace('\\', '/').rstrip('/').lower() == str(b).replace('\\', '/').rstrip('/').lower()
    pools = [s.get('surface') or s.get('layout') for s in cu.H.read(fiber/'sources.json').get('sources', [])]
    layout = Path(config['layout'])
    seed_pool = next((p for p in pools if p and (same(p, layout) or same(p, layout.parent))), None)
    if seed_pool is None:
        raise ValueError('Ownership needs the pool of the request\'s own layout among the completion\'s sources.')
    peers = [dict(id=p['id'], holdings=p['holdings'], seed_chart=p['seed_chart'], seed_pool=seed_pool)
             for p in cu.ownership_peers(cid, req) if p['holdings'] or p['seed_chart']]
    holdings = dict(path=str(Path(base)/cu.HOLDINGS), seed_pool=seed_pool)
    if req.get('completion_source'):
        inherited = Path(req['completion_source']['stem']).parent.parent/cu.HOLDINGS
        holdings = dict(holdings, source=str(inherited)) if inherited.exists() else None
    return dict(self=cid, peers=peers), holdings


def completion_job(base, stem, source, limit, minimum, config, req, fiber, cid, relax=False, gate=None, own=None,
                   holdings=None, window=None):
    """The engine's completion job: where pass k goes (<base>/grow<k>, <stem>_grow<k>), what pass 1 starts from, the
    request's settings that every pass config carries (the per-pass loop's fields), and the close-up summary.  Only
    the final pass's mesh is written unless the close-up config sets keep_pass_meshes (the user, 2026-10-30).
    relax (completion_relaxes): the strict passes, then the relaxed ones (the job's "relax_after_converged").
    gate (completion_gate): every pass's certificate gate ("layer_pairs").
    own, holdings (completion_ownership): every pass's reserved charts ("ownership") and the chain's holdings file.
    window (completion_window): how far every pass may grow over a sheet laid out in windows ("adopt_window")."""
    extra = dict(relax_after_converged=True) if relax else {}
    if holdings:
        extra['holdings'] = dict(holdings)
    gated = dict(layer_pairs=dict(gate)) if gate else {}
    if own:
        gated['ownership'] = dict(own)
    if window:
        gated['adopt_window'] = dict(window)
    return dict(schema='ink-closeup-complete-chain-v2', base=str(base), stem=stem, source=str(source), passes=limit,
                min_gain=minimum, until_min_gain=True, **extra,
                keep_pass_meshes=bool(config.get('keep_pass_meshes', False)),
                pass_config=dict(layout=config['layout'], raw=config['raw'], axis=config['axis'],
                                 voxel_um=config['voxel_um'], z_top_to_bottom=config['z_top_to_bottom'],
                                 seed_box=req['seed_box'], grow_px=0, complete_gaps=True, seed_all_pieces=True,
                                 candidate_sources=str(fiber/'sources.json'), adopt_audit=True,
                                 search_margin_vox=max(256,float(config.get('grow_px',256))), adopt=dict(rounds=3),
                                 **gated),
                summary=dict(path=str(base/(cid+'_closeup_summary.json')), area=cid, operation=req['operation'],
                             seed_box=req['seed_box']))


PASS_MESH = ('_surface.vmesh', '_surface_attr.u8', '_surface_chart.i32', '_surface_nrm.f32')


def drop_pass_meshes(base, stem, last):
    """Only the final pass keeps its mesh (the user, 2026-10-30; and 2026-11-05: "we should make the close-up pipeline
    stop keeping intermediate growth passes").  The engine's completion chain already writes no other; an older frozen
    engine's per-pass loop (below) writes one in every pass, ~1-2 GB each.  Once that loop has finished, the meshes of
    passes 1 .. last-1 go; grow0 (the aligned seed), the final pass and every pass's config and report stay, so
    completion_resume still finds the final pass and a retry replays the ledger.  Returns the bytes removed."""
    removed = 0
    for number in range(1, last):
        for suffix in PASS_MESH:
            path = Path(base)/f'grow{number}'/f'{stem}_grow{number}{suffix}'
            if path.is_file() and not path.is_symlink():
                removed += path.stat().st_size
                path.unlink()
    return removed


def completion_resume(base, stem):
    """Last consecutive report with a retained mesh; later report-only passes must run again."""
    resume = 0
    for number in count(1):
        path = base/f'grow{number}'/f'{stem}_grow{number}'
        if not Path(str(path)+'_surface_report.json').is_file():
            return resume
        if Path(str(path)+'_surface.vmesh').is_file():
            resume = number


def fibre_framed(layout):
    """Was the close-up's sheet fibre-framed at import (sheet_assemble v22ff: every piece turned so its fibre cross lies
    along the axes)?  The ribbon_layout.json beside its close-up context, or above it, says so."""
    for folder in (layout, layout.parent):
        try:
            frame = json.loads((folder/'ribbon_layout.json').read_text(encoding='utf-8')).get('fibre_frame') or {}
        except (OSError, ValueError):
            continue
        return bool(frame.get('measured') or frame.get('state') == 'measured')
    return False


def realign_target(cu, req, config, final):
    """What either alignment aligns the close-up to: 'strip' on a fibre-framed sheet -- its strip piece's
    frame, a rigid turn (closeup_strip_turn; the user, 2026-10-21: "Do it") -- else 'fibres', its own fibre field
    (fiber_flatten). Decided once per alignment and kept in its target.json, so all its stages agree.

    The initial alignment must use the same measured frame as the final one. Running an unconstrained fibre warp
    first can fold/stretch the seed and prevent completion from ever reaching the final rigid alignment.
    """
    path = final/'target.json'
    if path.exists():
        return cu.H.read(path)['target']
    layout = Path(cu.ROOT)/config['layout']
    target = 'strip' if fibre_framed(layout) and not cu.whole_region_request(req) else 'fibres'
    cu.write_json(path, dict(target=target, layout=str(layout)))
    return target


def strip_tool(frozen):
    """The request's frozen strip turn, or the record's for a request frozen before the role existed (2026-10-21)."""
    if 'closeup_strip_turn' in frozen.get('tools', {}):
        return F.tool(frozen, 'closeup_strip_turn')
    return F.EA.resolve('closeup_strip_turn')['path']


def retry_start(cu, cid, req, step):
    """A legacy failed nonlinear reframe must rebuild the map when it now uses the measured strip frame."""
    config = cu.OUT/cid/'closeup_config.json'
    fiber = cu.OUT/cid/'fiber'
    if (step == 'fiber_reframe' and config.exists() and
            realign_target(cu, req, cu.H.read(config), fiber) == 'strip' and
            not (fiber/'aligned'/'strip_turn.json').exists()):
        return 'fiber_align'
    return step


def stage_resources(cu, cid, req, step, resources):
    """A measured-frame stage only reads metadata; it must not wait for or reserve an inference GPU."""
    resources = dict(resources)
    if step in FINAL_STAGES and N.policy(req) is not None:
        # Existing-field reuse is CPU-only even on a fibre-framed strip. The
        # final resource wrapper assigns the new operation its own memory key.
        resources.update(gpu='none')
        return resources
    if step not in ('fiber_field', 'fiber_final_field'):
        return resources
    if step == 'fiber_final_field' and (cu.OUT/cid/'fiber_final/recovery.json').exists():
        resources.update(mem_gb=1, threads=1, gpu='none')
        return resources
    path = cu.OUT/cid/'closeup_config.json'
    config = cu.H.read(path) if path.exists() else cu.sheet_entry(cu.A.config(), req['sheet'])['closeup']
    if config.get('layout'):
        folder = cu.OUT/cid/('fiber_final' if step == 'fiber_final_field' else 'fiber')
        if realign_target(cu, req, config, folder) == 'strip':
            resources.update(mem_gb=1, threads=1, gpu='none')
    return resources


def job_resources(cu, cid, req, step, resources):
    """Native size/engine/evidence key survives legacy measured_memory wrapping."""
    result = N.resource_plan(cu, cid, req, step, resources)
    if step == 'fiber_seed':
        # Optional native cache pages (at most 8 GiB), its index, and extraction
        # scratch must fit the admitted job even after small-crop history learns.
        result = dict(result, mem_min_gb=max(12, result.get('mem_min_gb', 0)))
    return result


def job_spec(cu, req, step, spec):
    import closeup_resource_policy as resources
    return resources.job_spec(req, step, N.job_spec(cu, req, step, spec))


def strip_turn(cu, cid, req, final, tool, log):
    """The completed close-up turned rigidly onto its strip piece's frame: the box's papyrus matched in 3-D between the
    strip and the close-up's canvas (closeup_splice.strip_matches, the stage's own matching), the turn fitted and
    written by the native closeup_strip_turn as the map ink_closeup --reuv reads.  Its geometric refusal (a mirrored
    piece, too little or inconsistent overlap) is kept in fiber_final/strip_turn_refused.json for the reframe's note;
    any other failure fails the step, to be retried."""
    import numpy as np
    import tifffile
    from pipeline_progress import run_logged
    seg = final/'input'/'seed_p000'
    X = np.stack([tifffile.imread(seg/f'{a}.tif').astype(np.float32) for a in 'xyz'], -1)
    ok = (X > -0.5).all(-1) & (tifffile.imread(seg/'mask.tif') > 0)
    reg = req.get('source_region') or cu.H.read(cu.ws()/'regions'/req['line']/'region.json')
    cu.report(text='Matching the box between the strip and the close-up')
    matches = cu.strip_matches(req, reg, X, ok)
    del X, ok
    path = final/'strip_matches.f64'
    np.ascontiguousarray(matches, dtype='<f8').tofile(path)
    job = final/'strip_turn_job.json'
    cu.write_json(job, dict(seg=str(seg), matches=str(path), count=int(len(matches)), out=str(final/'aligned')))
    refused = final/'strip_turn_refused.json'
    refused.unlink(missing_ok=True)
    try:
        run_logged([tool, job], log, cwd=cu.ROOT)
    except subprocess.CalledProcessError as exc:
        report = final/'aligned'/'strip_turn.json'
        if exc.returncode != STRIP_TURN_REFUSED or not report.exists():
            raise RuntimeError(f'Turning the close-up onto its strip: worker exited with status {exc.returncode}; '
                               f'see {log}') from exc
        reason = cu.H.read(report)['refused']
        cu.write_json(refused, dict(refused=reason, report=str(report)))
        cu.log(f'{cid}: turning the close-up onto its strip piece refused: {reason}')


def steps(operation, normal, post_alignment=False):
    if operation == 'repair':
        return (('quadribbon',dict(mem_gb=16,threads=1,gpu='none'),{}),)+normal[1:]
    if operation == 'snap':
        # a staged close-up's snapped sibling draft (closeup_snap.py; closeup_place v20's CH_SNAP): label_snap moves the
        # parent's rendered surface onto the papyrus face, then the parent's own render -> preview -> ink -> stage
        return (('snap',dict(mem_gb=24,threads=16,gpu='none'),{}),)+normal[1:]
    if operation == 'depth-restore':
        return normal[2:]  # native crop already contains the exact grid and normalized render
    if operation == 'assembly':
        return normal[1:]  # an independently qualified native mesh; render and publication still checked
    if operation not in OPERATIONS:
        raise ValueError(f'Unknown close-up operation: {operation}')
    final = tuple(zip(FINAL_STAGES, (dict(mem_gb=16, threads=2, gpu='none'),
                      dict(mem_gb=24, threads=4, gpu='any'), dict(mem_gb=32, threads=4, gpu='none'),
                      dict(mem_gb=16, threads=2, gpu='none')), ({}, {}, {}, {})))
    if operation == 'closeup':
        return normal[:1] + final + normal[1:] if post_alignment else normal
    # 2026-12-09: fiber_seed's cold-start claim 32 GB, not 76 -- the twin of closeup_place_chain.inc CH_GEOMETRY (see
    # its note: ~2,330 measured fiber_seeds, highest peak 31.1 GB; 32 = the orchestrator's backfill size).
    geometry = [('fiber_seed', dict(mem_gb=32, threads=16, gpu='none'), {}),
                ('fiber_field', dict(mem_gb=24, threads=4, gpu='any'), {}),
                ('fiber_align', dict(mem_gb=32, threads=4, gpu='none'), {}),
                ('fiber_reframe', dict(mem_gb=16, threads=2, gpu='none'), {})]
    if operation == 'align-closeup':
        # 2026-10-25: 40 GB, not 110 -- three fiber_complete jobs on the PHerc0358 32^3 lines (the largest lines yet)
        # peaked at 15.5 / 18.1 / 29.1 GB while claiming 110, and that claim blocked every close-up on the box.  This
        # is only the cold-start fallback: closeup_splice.submit_chain sizes every step from the orchestrator's
        # measured history (mem_mode auto, keyed by step and sheet).
        # 2026-10-30: 32 threads, not 16 (the user: "yes"; the C stage measured 155 s at 32 threads, writing only the
        # final pass's mesh, against 260 s at 16).
        geometry.append(('fiber_complete', dict(mem_gb=40, threads=32, gpu='none'), {}))
        geometry.extend(final)
    return tuple(geometry) + normal[1:]


def request_steps(req, normal):
    """Keep in-flight legacy requests' stage lists immutable."""
    chain = steps(req.get('operation', 'closeup'), normal, req.get('post_closeup_alignment', False))
    if N.complete_before_alignment(req) and req.get('operation') == 'align-closeup':
        chain = tuple(s for s in chain if s[0] not in ('fiber_field', 'fiber_align', 'fiber_reframe'))
    if req.get('merge_before_alignment'):
        if (req.get('operation') != 'align-closeup' or not req.get('original_region_source')
                or not req.get('additional_context') or req.get('completion_source')
                or req.get('post_alignment_source')):
            raise ValueError('Merge-before-alignment requires the original region and acquired geometry.')
        chain = tuple(s for s in chain if s[0] not in ('fiber_field', 'fiber_align', 'fiber_reframe'))
    return chain


def recovered_final(cu, cid, req, base, summary, recovery, step, command):
    """Keep qualified joint-SLIM UV byte-exact through the legacy stage chain.

The native candidate already measured and aligned the local CT cross. A new
continuous strip rotation could undo it, so these stages export and verify the
selected artifact, then expose it to the normal render/signal gates. No map or
geometry is regenerated. Original requests and sticky source.json stay intact.
"""
    final = R.directory(base/'fiber_final', recovery)
    final.mkdir(parents=True, exist_ok=True)
    source = Path(recovery['candidate']['stem'])
    reference = cu.H.read(str(source)+'_surface_report.json')['fiber_alignment']['reference_kind']
    target = final/'target.json'
    if step == 'fiber_final_seed':
        (final/'seed_receipt.json').unlink(missing_ok=True)
        (final/'alignment_receipt.json').unlink(missing_ok=True)
        command([F.tool(req['fiber'], 'tifxyz'), str(source)+'_surface.vmesh', final/'input',
                 '--prefix', 'seed', '--top', '1', '--min-area', '0', '--native-grid', '--canvas'], step)
        cu.write_json(target, dict(target='qualified_native_fiber_cross', policy='retain_native_uv',
                                   reference_kind=reference, recovery=recovery['manifest']))
        cu.write_json(final/'seed_receipt.json', R.receipt(recovery, R.seed_files(final)+[target]))
        return 0
    R.verify_receipt(final/'seed_receipt.json', recovery, 'final seed export')
    policy = cu.H.read(target)
    if (policy.get('policy') != 'retain_native_uv' or policy.get('target') != 'qualified_native_fiber_cross' or
            policy.get('reference_kind') != reference or policy.get('recovery') != recovery['manifest']):
        raise ValueError('Recovery final stages need their frozen measured-CT alignment policy')
    if step == 'fiber_final_field':
        cu.log(f'{cid}: native recovery already measured the physical fiber cross ({reference}); retaining its evidence')
        return 0
    if step == 'fiber_final_align':
        (final/'alignment_receipt.json').unlink(missing_ok=True)
        audit_path = final/'native_alignment.json'
        cu.write_json(audit_path, dict(policy='retain_native_uv', source=str(source),
                                      fiber_alignment=R.verify_fibers(source)))
        cu.write_json(final/'alignment_receipt.json', R.receipt(recovery, [audit_path]))
        return 0
    R.verify_receipt(final/'alignment_receipt.json', recovery, 'final alignment')
    measured = R.verify_final_fibers(source, source)
    if R.bundle(source) != recovery['candidate']:
        raise ValueError('Recovery candidate changed before retaining its qualified UV')
    fiber_proof_path = final/'final_fiber_alignment.json'
    cu.write_json(fiber_proof_path, measured)
    retained_path = final/'retained_native_uv.json'
    cu.write_json(retained_path, dict(schema='closeup-retained-native-uv-v1', policy='retain_native_uv',
                                      artifact=recovery['candidate'], geometry_transform='none',
                                      full_artifact_bytes_retained=True, passed=True,
                                      source_preservation=recovery['preservation']))
    alignment = dict(source=str(source), original_source=recovery['original']['stem'],
                     directory=str(final), target='qualified_native_fiber_cross', policy='retain_native_uv',
                     reference_kind=reference,
                     recovery=recovery['manifest'], source_preservation=recovery['preservation'],
                     native_uv_preservation=R.file_record(retained_path),
                     measured_fiber_alignment=R.file_record(fiber_proof_path))
    cu.write_json(base/(cid+'_closeup_summary.json'),
                  dict(summary, area=cid, final_dir=str(source.parent), final_stem=source.name,
                       post_completion_alignment=alignment))
    cu.set_state(cid, alignment_note=None)
    return 0


def run(cu, cid, step):
    """Only the final aligned/completed surface proceeds to ordinary render/ink/stage."""
    from pipeline_progress import run_logged
    req = cu.H.read(cu.cdir(cid)/'request.json')
    if req.get('merge_before_alignment') and step not in [s[0] for s in request_steps(req, cu.STEPS)]:
        raise ValueError('This repair aligns fibers only after merging the acquired geometry.')
    frozen = req['fiber']
    config = cu.H.read(cu.squares_config(cid))
    base = cu.OUT/cid
    fiber = base/'fiber'
    fiber.mkdir(parents=True, exist_ok=True)
    stem = f"{config['name']}_{cid}_closeup"

    def command(args, name):
        log = fiber/(name+'.log')
        offset = log.stat().st_size if log.exists() else 0
        try:
            run_logged(args, log, cwd=cu.ROOT)
        except subprocess.CalledProcessError as exc:
            try:
                with log.open('rb') as stream:
                    stream.seek(offset)
                    tail = [line.decode('utf-8', errors='replace') for line in deque(stream, maxlen=80)]
            except OSError:
                tail = []
            errors = [line.strip() for line in tail if line.lstrip().startswith('ERROR:')]
            detail = errors[0] if errors else f'worker exited with status {exc.returncode}'
            raise RuntimeError(f'{STAGE_LABELS.get(name, name)}: {detail}; see {log}') from exc

    if req['operation'] == 'align-closeup' and step in ('fiber_seed', 'fiber_complete'):
        sources = completion_sources(config, cu.ROOT)
        cu.write_json(fiber/'sources.json', sources)
        for item in sources['skipped_optional']:
            cu.log(f"{cid}: skipping unavailable optional completion pool {item['layout']}")

    def surface(folder, name, **extra):
        cfg = dict(id=name, out_dir=str(base/folder), layout=config['layout'], raw=config['raw'],
                   axis=config['axis'], voxel_um=config['voxel_um'], z_top_to_bottom=config['z_top_to_bottom'],
                   seed_box=req['seed_box'], grow_px=0, complete_gaps=False, seed_all_pieces=True, **extra)
        path = base/folder/(name+'.json')
        cu.write_json(path, cfg)
        return path

    def finish(folder, name, passes=(), stop_reason=None):
        cu.write_json(base/(cid+'_closeup_summary.json'),
                      dict(area=cid, operation=req['operation'], final_dir=str(base/folder), final_stem=name,
                           seed_box=req['seed_box'], passes=list(passes), stop_reason=stop_reason))

    # A recovery freezes its own native engine without rewriting this request's
    # original tool identity. Resolve it only after selecting the final source.
    engine = F.tool(frozen, 'fiber_closeup') if step not in FINAL_STAGES else None
    seed = base/'fiber_seed'/stem
    aligned = base/'grow0'/(stem+'_grow0')
    if step in FINAL_STAGES:
        if req['operation'] != 'align-closeup' and not req.get('post_closeup_alignment'):
            raise ValueError('This operation does not include post-completion alignment.')
        final = base/'fiber_final'
        source_record = final/'source.json'
        if not source_record.exists():
            if step != 'fiber_final_seed':
                raise ValueError('Post-completion alignment needs its preserved completed surface first.')
            parent = req.get('post_alignment_source')
            if parent:
                summary = parent['summary']
                for item in parent['files']:
                    st = Path(item['path']).stat()
                    if [st.st_size, st.st_mtime_ns] != item['stamp']:
                        raise ValueError('The preserved alignment source changed; start a new realignment.')
            else:
                summary = cu.H.read(base/(cid+'_closeup_summary.json'))
            cu.write_json(source_record, summary)
        summary = cu.H.read(source_record)
        source = Path(summary['final_dir'])/summary['final_stem']
        recovery = R.select(cu, cid, summary)
        if recovery:
            return recovered_final(cu, cid, req, base, summary, recovery, step, command)
        if N.policy(req) is not None:
            result = N.run(cu, cid, req, base, summary, step, command)
            if step == 'fiber_final_field' and result == 0:
                import closeup_resource_policy as resources
                resources.refresh_alignment(cu, cid, req)
            if step == 'fiber_final_align' and result == 0:
                import closeup_resource_policy as resources
                active = cu.H.read(final/'native_active.json')
                transaction = cu.H.read(active['path'])
                resources.refresh_export(cu, cid, req, 'fiber_final_reframe',
                                         Path(transaction['candidate']+'_surface.vmesh'))
            return result
        engine = F.tool(frozen, 'fiber_closeup')
        if step == 'fiber_final_seed':
            command([F.tool(frozen, 'tifxyz'), str(source)+'_surface.vmesh', final/'input',
                     '--prefix', 'seed', '--top', '1', '--min-area', '100', '--native-grid', '--canvas'], step)
            realign_target(cu, req, config, final)
        elif step == 'fiber_final_field':
            if realign_target(cu, req, config, final) == 'strip':
                cu.log(f"{cid}: a fibre-framed sheet: the close-up takes its strip piece's frame; no fibre field")
            else:
                if cu.H.sha256(Path(frozen['checkpoint'])) != frozen['checkpoint_sha256']:
                    raise ValueError('Fiber checkpoint changed after this request; start a new request.')
                # Reuse this request's immutable inferred chunks; add coverage for newly completed material.
                job = dict(frozen, near_tifxyz=str(final/'input/seed_p000'), near_vox=16, out=str(fiber/'field'))
                job.pop('tools')
                cu.write_json(final/'field.json', job)
                command([cu.PY, cu.ROOT/'scripts/first_letters/fiber_field_infer.py', final/'field.json'], step)
        elif step == 'fiber_final_align':
            target = realign_target(cu, req, config, final)
            if target == 'strip':
                strip_turn(cu, cid, req, final, strip_tool(frozen), fiber/(step+'.log'))
            else:
                cu.write_json(final/'flatten.json', dict(seg=str(final/'input/seed_p000'), fibers=str(fiber/'field'),
                                                       out=str(final/'aligned'), uuid='aligned'))
                command([F.tool(frozen, 'fiber_flatten'), final/'flatten.json'], step)
        else:
            # A plain close-up may stop at its seed. Do not parse a grow-number
            # from an arbitrary preserved source directory or reuse a growth pass.
            folder, name = 'fiber_final_surface', stem+'_aligned'
            target = realign_target(cu, req, config, final)
            alignment = dict(source=str(source), directory=str(final), target=target)
            turn_refused = final/'strip_turn_refused.json'
            try:
                if target == 'strip' and turn_refused.exists():
                    raise F.ReframeRefused(cu.H.read(turn_refused)['refused'])
                path = surface(folder, name, surface_source=str(source))
                command([engine, path, '--reuv', final/'aligned'], step)
                F.check_reframe(base/folder/name)
            except F.ReframeRefused as exc:
                # 2026-10-21 (the user: "let it fail gracefully with a note ... we should still try to realign fibers
                # post-closeup if we can do so! If we can't we can't!"): the gate's refusal keeps the completed surface,
                # not realigned, for render and ink, and the refused surface stays beside it as evidence. Any other
                # error (a crash, an unreadable report) still fails the step, to be retried.
                reason = str(exc).split('; preserved source retained')[0].split('. See ')[0]
                what, done = (("Turning the close-up onto its strip piece's frame", 'turned') if target == 'strip' else
                              ('Fibre realignment', 'realigned'))
                note = f'{what} refused, so the close-up is shown completed but not {done}: {reason}'
                refused_surface = None if turn_refused.exists() else str(base/folder/name)
                cu.write_json(base/(cid+'_closeup_summary.json'),
                              dict(summary, area=cid, post_completion_alignment=dict(
                                  alignment, refused=str(exc), refused_surface=refused_surface)))
                cu.set_state(cid, alignment_note=note)
                cu.log(f'{cid}: {note}')
                cu.report(text=note)
                return 0
            record = dict(summary, area=cid, final_dir=str(base/folder), final_stem=name,
                          post_completion_alignment=alignment)
            cu.write_json(base/(cid+'_closeup_summary.json'), record)
    elif step == 'fiber_seed':
        original = req.get('original_region_source')
        if original:
            if (Path(cu.ROOT)/config['layout']).resolve() != Path(original['layout']) or req['seed_box'] != original['seed_box']:
                raise ValueError('Original pre-closeup region changed; start a new repair request.')
            for item in original['files']:
                stat = Path(item['path']).stat()
                if [stat.st_size, stat.st_mtime_ns] != item['stamp']:
                    raise ValueError('Original pre-closeup mesh changed; start a new repair request.')
            import closeup_context
            closeup_context.verify(req['additional_context'])
        path = surface('fiber_seed', stem)
        if req['operation'] == 'align-closeup':
            cfg = cu.H.read(path)
            cfg['grow_px'] = config.get('grow_px', 256)
            cu.write_json(path, cfg)
        if config.get('seed_surface') and not original:
            import closeup_seed
            cfg = cu.H.read(path)
            cfg['layout'] = str(closeup_seed.prepare(config['seed_surface'], req['seed_box'],
                                                    cfg['grow_px'], base/'seed_layout'))
            cu.write_json(path, cfg)
        command([engine, path, '--stop-after', 'surface'], step)
        if not req.get('merge_before_alignment') and not N.complete_before_alignment(req):
            command([F.tool(frozen, 'tifxyz'), str(seed)+'_surface.vmesh', fiber/'input',
                     '--prefix', 'seed', '--top', '1', '--min-area', '100', '--native-grid', '--canvas'], 'export_seed')
    elif step == 'fiber_field':
        if realign_target(cu, req, config, fiber) == 'strip':
            cu.log(f"{cid}: a fibre-framed sheet: the seed takes its strip piece's measured frame; no new fibre field")
        else:
            if cu.H.sha256(Path(frozen['checkpoint'])) != frozen['checkpoint_sha256']:
                raise ValueError('Fiber checkpoint changed after this request; start a new request.')
            job = dict(frozen, near_tifxyz=str(fiber/'input/seed_p000'), near_vox=16, out=str(fiber/'field'))
            job.pop('tools')
            cu.write_json(fiber/'field.json', job)
            command([cu.PY, cu.ROOT/'scripts/first_letters/fiber_field_infer.py', fiber/'field.json'], step)
    elif step == 'fiber_align':
        if realign_target(cu, req, config, fiber) == 'strip':
            strip_turn(cu, cid, req, fiber, strip_tool(frozen), fiber/(step+'.log'))
        else:
            cu.write_json(fiber/'flatten.json', dict(seg=str(fiber/'input/seed_p000'), fibers=str(fiber/'field'),
                                                   out=str(fiber/'aligned'), uuid='aligned'))
            command([F.tool(frozen, 'fiber_flatten'), fiber/'flatten.json'], step)
    elif step == 'fiber_reframe':
        if realign_target(cu, req, config, fiber) == 'strip':
            refused = fiber/'strip_turn_refused.json'
            if refused.exists():
                raise F.ReframeRefused(cu.H.read(refused)['refused'])
            if not (fiber/'aligned'/'strip_turn.json').exists():
                raise ValueError('The seed needs its measured strip-frame alignment; retry from fiber_align.')
        path = surface('grow0', stem+'_grow0', surface_source=str(seed))
        command([engine, path, '--reuv', fiber/'aligned'], step)
        F.check_reframe(aligned)
        if req['operation'] == 'align':
            finish('grow0', stem+'_grow0')
    elif step == 'fiber_complete':
        if req['operation'] != 'align-closeup':
            raise ValueError('This request does not include close-up completion.')
        if req.get('additional_context'):
            import closeup_context
            closeup_context.verify(req['additional_context'])
        source = str(seed if req.get('merge_before_alignment') or N.complete_before_alignment(req) else aligned)
        if req.get('completion_source'):
            frozen_source = req['completion_source']
            for item in frozen_source['files']:
                stat = Path(item['path']).stat()
                if [stat.st_size, stat.st_mtime_ns] != item['stamp']:
                    raise ValueError('The preserved completion source changed; start a new reevaluation.')
            source = frozen_source['stem']
        report_path = Path(source+'_surface_report.json')
        previous = cu.H.read(report_path) if report_path.exists() else {}
        previous = previous.get('vertices') or previous.get('surface',{}).get('verts')
        limit = int(config.get('passes', 6))
        if not 1 <= limit <= 64:
            raise ValueError('Completion passes must be between 1 and 64.')
        minimum = float(config.get('min_gain', .01))
        if not math.isfinite(minimum) or minimum <= 0:
            raise ValueError('Completion min_gain must be finite and positive.')
        if completion_in_engine(frozen):
            # The whole stage in the engine: its pass configs, the passes, the minimum-gain stop, progress and the
            # close-up summary (a retry resumes after the passes whose reports exist).
            job = fiber/'complete_chain.json'
            own, holdings = completion_ownership(cu, frozen, config, req, cid, base, fiber)
            cu.write_json(job, completion_job(base, stem, source, limit, minimum, config, req, fiber, cid,
                                              relax=completion_relaxes(frozen, config),
                                              gate=completion_gate(frozen, config), own=own, holdings=holdings,
                                              window=completion_window(frozen, config, sources)))
            command([engine, job, '--complete-chain'], step)
        else:
            passes = []
            resume = completion_resume(base, stem)
            # Old frozen engines cannot run the adaptive native chain. Their single-pass
            # command still supports completion; a work budget is not convergence.
            for number in count(1):
                folder, name = f'grow{number}', f'{stem}_grow{number}'
                path = surface(folder, name, surface_source=source)
                cfg = cu.H.read(path)
                cfg.update(complete_gaps=True, candidate_sources=str(fiber/'sources.json'), adopt_audit=True,
                           search_margin_vox=max(256,float(config.get('grow_px',256))), adopt=dict(rounds=3))
                cu.write_json(path, cfg)
                cu.report(text=f'Close-up completion pass {number}')
                report_path = base/folder/(name+'_surface_report.json')
                if number > resume:
                    command([engine, path, '--stop-after', 'surface'], step)
                result = cu.H.read(report_path)
                vertices = int(result['surface']['verts'])
                if vertices <= 0:
                    raise ValueError(f'Completion pass {number} produced no surface.')
                gain = vertices/previous-1 if previous else None
                passes.append(dict(k=number, verts=vertices, gain=gain,
                                   adopted=result.get('adopt',{}).get('charts'), seconds=result.get('seconds')))
                cu.report(text=f'Close-up pass {number}: {vertices:,} vertices; '
                               + (f'{gain:+.1%} change' if gain is not None else 'initial completion'))
                stopped = gain is not None and gain < minimum
                if (base/folder/(name+'_surface.vmesh')).is_file():
                    finish(folder,name,passes,'min_gain' if stopped else 'continuing')
                if stopped:
                    if not (base/folder/(name+'_surface.vmesh')).is_file():
                        raise ValueError(f'Completion pass {number} ended without its surface.')
                    break
                previous, source = vertices, str(base/folder/name)
            if not config.get('keep_pass_meshes'):
                drop_pass_meshes(base, stem, number)
    else:
        raise ValueError(f'Unknown fiber stage: {step}')
    if step == 'fiber_complete':
        import closeup_resource_policy as resources
        summary = cu.H.read(base/(cid+'_closeup_summary.json'))
        if summary.get('stop_reason') != 'min_gain':
            raise ValueError('Close-up completion is unfinished; retry before final alignment.')
        resources.refresh_export(cu, cid, req, 'fiber_final_seed',
                                 Path(summary['final_dir'])/(summary['final_stem']+'_surface.vmesh'))
    return 0
