"""Snapped sibling drafts of close-ups (vesuvius-c-3d, 2026-11-04).

The user, 2026-11-04: "add this as an add-on to the close-up path, let the user preview it with ink both before and after
snap, and then make the decision"; then "C port first", "Every new close-up", and "yes, do the change and hook yourself".

After a close-up is staged (its checked preview ready: closeup_splice.cmd_stage), submit() asks for a SIBLING draft: the
same request with operation 'snap' and regenerated_from the close-up. Its first step (run) moves the close-up's rendered
surface onto the papyrus face with label_snap --closeup (role label_snap: the C port of scroll-label-snap @ 90de368e --
every 3rd node, the recto side from the scroll axis, the snap, the native one-voxel transfer) and puts the snapped tifxyz
where fl_submission's surface stage would export this draft's surface, beside the parent's surface.json. The ordinary
render -> preview -> ink -> stage then make its own inked, checked preview (closeup_fibers.steps). Review lists it as
'Snapped close-up'; Apply to line takes the one the user picks. A snapped draft applied after its parent replaces the
parent's patch (closeup_splice.replacement_closeups follows regenerated_from); a parent applied after its snapped draft
finds its destination taken and is refused.

Only while the closeup_place record declares 'closeup-snap' (its native chain knows the step); only for the close-ups
the user starts (closeup, align, align-closeup) -- never for a snapped draft, a repair, an assembly or a depth
restoration, nor while an improve loop runs. Nothing in the parent's folders is written: its rendered pass is read only
(fl_squares_submit skips the final-pass render and its stamp for a snapped draft).

    closeup_snap.py request <cid>    a snapped draft of a staged or applied close-up now (what the stage hook does)
    closeup_snap.py --selftest
"""
import datetime
import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = ('closeup', 'align', 'align-closeup')       # the close-ups the user starts
CAPABILITY = 'closeup-snap'                              # closeup_place v20: the chain's 'snap' step
LABEL = 'Snapped close-up'                               # closeup_fibers.LABELS, the C chain's label, the annotator's name
# request keys of the parent's own operation that a snapped draft does not run (closeup_repair.request drops the first
# five for the same reason); merge_before_alignment would also make both chains refuse a non-'align-closeup' request
DROP_KEYS = ('fiber', 'post_closeup_alignment', 'post_alignment_source', 'completion_source', 'reevaluation',
             'merge_before_alignment', 'additional_context', 'original_region_source', 'improve')
PLANES = ('x.tif', 'y.tif', 'z.tif', 'mask.tif', 'meta.json')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def stamps(segment):
    """The parent's rendered surface as files, (size, mtime_ns) of each: a later change of it refuses the snap step."""
    out = {}
    for name in PLANES:
        p = Path(segment) / name
        if p.is_file():
            st = p.stat()
            out[name] = [st.st_size, st.st_mtime_ns]
    return out


def engine():
    """label_snap's engine of record: {path, sha256, engine}."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import engine_audit
    e = engine_audit.resolve('label_snap')
    return dict(path=str(e['path']), sha256=e['sha256'], engine=e.get('engine'))


def ineligible(cu, cid, req, st, find_engine=engine):
    """Why this close-up gets no snapped draft, or None when it does."""
    op = req.get('operation', 'closeup')
    if op not in OPERATIONS:
        return f'operation {op}'
    if st.get('state') not in ('staged', 'accepted'):
        return f"state {st.get('state')}"
    if (st.get('improve') or {}).get('running'):
        return 'an improve loop is running'
    if cu.discarded(cid):
        return 'discarded'
    try:
        if cu.engine_capable('closeup_place', CAPABILITY) is None:
            return f'the closeup_place record does not declare {CAPABILITY}'
    except RuntimeError as e:
        return f'closeup_place: {e}'
    try:
        find_engine()
    except Exception as e:                                # noqa: BLE001 -- no engine is a reason, not a failure
        return f'no label_snap engine ({e})'
    return None


def child_paths(root, cid, cfg, summary):
    """(pass folder, tifxyz folder, name) of a draft's surface as fl_squares_submit and fl_submission make them:
    <out>/<cid>/submission_out/submission/<the final pass folder's name>/mesh/<name>_p000."""
    name = f"{cfg['volume']['scroll'].lower()}_{cfg['volume']['volume_id']}_{cid}"
    out = Path(cfg['out'])
    base = out if out.is_absolute() else Path(root) / out
    sub = base / cid / 'submission_out' / 'submission' / Path(summary['final_dir']).name
    return sub, sub / 'mesh' / (name + '_p000'), name


def child_request(parent, child, cid, frozen, identity, now):
    """The snapped draft's request: the parent's box, pieces, seeds and source pins with operation 'snap'."""
    req = dict(parent, id=child, created_utc=now, operation='snap', regenerated_from=cid, snap=frozen,
               request_identity=identity, grow_mm=0)
    for key in DROP_KEYS:
        req.pop(key, None)
    return req


def child_config(pcfg, out, child, cid, seed_box, frozen):
    """The snapped draft's fl_squares / fl_squares_submit config: the parent's, its only area this draft."""
    cfg = dict(pcfg)
    cfg.pop('repair', None)
    cfg.update(out=str(out), snap=frozen,
               areas=[dict(id=child, seed_box=seed_box, candidates=[], why=f'{LABEL} of {cid} (label_snap)')])
    return cfg


def surface_record(parent_surface, out, meta, native, frozen, work, now):
    """mesh/surface.json of the snapped draft: the parent's export record (the same node grid, so the same offset to the
    close-up image and the same pass) with this tifxyz and what the snap did."""
    srf = dict(parent_surface)
    srf.update(created_utc=now, tifxyz=str(out), meta=meta,
               label_snap=dict(parent_closeup=frozen['parent_closeup'], parent_tifxyz=frozen['segment'],
                               engine=frozen['label_snap'], work=str(work), native=native))
    return srf


def submit(cu, cid):
    """The stage hook (closeup_splice.cmd_stage): a snapped draft of this freshly staged close-up -- its id, or None when
    it gets none. The id or the error goes into the close-up's state (snap_draft / snap_error)."""
    req = cu.H.read(cu.cdir(cid) / 'request.json')
    why = ineligible(cu, cid, req, cu.state(cid))
    if why:
        cu.log(f'{cid}: no snapped draft ({why})')
        return None
    try:
        child = request(cu, cid)
    except Exception as e:
        cu.set_state(cid, snap_error=str(e)[:500])
        raise
    cu.set_state(cid, snap_draft=child, snap_error=None)
    return child


def request(cu, cid, submit=True):
    """A snapped draft of close-up cid (staged or applied): its id. The same parent surface with the same label_snap engine
    gets one draft, whatever became of it (a failed one is retried, not requested again)."""
    parent = cu.H.read(cu.cdir(cid) / 'request.json')
    why = ineligible(cu, cid, parent, cu.state(cid))
    if why:
        raise ValueError(f'No snapped draft for {cid}: {why}.')
    area = cu.best_area(cid)
    _, psub, pname, _ = cu.closeup_outputs(cid)
    segment = psub / 'mesh' / (pname + '_p000')
    surface_json, export_json = psub / 'mesh' / 'surface.json', psub / 'mesh' / 'export_engine.json'
    summary = cu.H.read(cu.OUT / area / (area + '_closeup_summary.json'))
    render_engine_json = Path(summary['final_dir']) / 'render_engine.json'
    for p in (segment / 'meta.json', segment / 'x.tif', surface_json, export_json, render_engine_json):
        if not p.is_file():
            raise ValueError(f'{cid}: its rendered surface is incomplete ({p} is missing).')
    pcfg = cu.H.read(cu.area_config(cid, area))
    eng = engine()
    frozen = dict(parent_closeup=cid, parent_area=area, segment=str(segment), segment_stamps=stamps(segment),
                  surface=str(surface_json), surface_sha256=sha256(surface_json), exporter=cu.H.read(export_json),
                  render_engine=cu.H.read(render_engine_json), label_snap=eng, axis=str(pcfg['axis']),
                  volume=str(pcfg['volume']['raw_local']))
    identity = dict(operation='snap', parent=cid, segment=str(segment), surface_sha256=frozen['surface_sha256'],
                    label_snap=eng['sha256'])
    with cu.locked(cu.ws() / 'closeups/request.lock', timeout=cu.REQUEST_LOCK_WAIT_S):
        for path in (cu.ws() / 'closeups').glob('cu*/request.json'):
            try:
                old = cu.H.read(path)
            except Exception:                             # noqa: BLE001 -- a half-written neighbour is not ours
                continue
            if old.get('request_identity') == identity and (path.parent / 'state.json').is_file():
                return old['id']
        child = 'cu' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
        frozen['requested_utc'] = cu.H.now()
        req = child_request(parent, child, cid, frozen, identity, cu.H.now())
        cu.write_json(cu.cdir(child) / 'request.json', req)
        for name in ('source_region.json', 'source_valid.png', 'source_valid.tif'):
            p = cu.cdir(cid) / name
            if p.is_file():
                shutil.copyfile(p, cu.cdir(child) / name)
        cu.write_json(cu.OUT / child / 'closeup_config.json',
                      child_config(pcfg, cu.OUT, child, cid, req['seed_box'], frozen))
        cu.write_json(cu.OUT / child / f'{child}_closeup_summary.json', dict(summary, area=child, operation='snap', snap_of=cid))
        cu.set_state(child, id=child, state='requested', line=req['line'], rect=req['rect'], drop_pieces=req['drop_pieces'],
                     piece_shares=req.get('piece_shares'), created_utc=req['created_utc'], operation='snap', snap_of=cid)
    rect = req['rect']
    cu.Progress(cu.cdir(child) / 'progress.json', pixels=(rect[2] - rect[0]) * (rect[3] - rect[1])).expect(
        [s for s, _, _ in cu.fibers.request_steps(req, cu.STEPS)], (cu.ws() / 'closeups').glob('cu*/progress.json'))
    if submit:
        try:
            cu.submit_chain(child, req)
        except BaseException as exc:
            cu.set_state(child, state='failed', failed_step='snap', error=str(exc)[:500])
            raise
    cu.log(f'{cid}: snapped draft {child} requested ({LABEL}; label_snap {eng["engine"]})')
    return child


def run(cu, cid):
    """The chain's 'snap' step: label_snap --closeup on the parent's rendered surface into this draft's mesh folder, then
    the surface record that makes fl_submission take it as this draft's export (written last)."""
    if cu.discarded(cid):
        return 0
    req = cu.H.read(cu.cdir(cid) / 'request.json')
    if req.get('operation') != 'snap':
        raise ValueError('This request is not a snapped draft.')
    frozen = req['snap']
    cu.set_state(cid, state='snap', step_started_utc=cu.H.now(), error=None, failed_step=None)
    cfg = cu.H.read(cu.squares_config(cid))
    summary = cu.H.read(cu.OUT / cid / f'{cid}_closeup_summary.json')
    _, out, _ = child_paths(cu.ROOT, cid, cfg, summary)
    md, done = out.parent, out.parent / 'surface.json'
    if done.is_file() and (out / 'meta.json').is_file():
        cu.log(f'{cid}: the snapped surface is in place already ({out})')
        return 0
    if stamps(frozen['segment']) != frozen['segment_stamps'] or sha256(frozen['surface']) != frozen['surface_sha256']:
        raise ValueError("The close-up's rendered surface changed after this snapped draft was requested; request a new one.")
    eng = frozen['label_snap']
    if sha256(eng['path']) != eng['sha256']:
        raise ValueError(f"The label_snap engine changed after this draft was requested ({eng['path']}); request a new one.")
    work = cu.OUT / cid / 'snap'
    work.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)
    if out.exists():                                     # an interrupted attempt's surface: kept aside, never deleted
        out.rename(out.with_name(out.name + '_incomplete_' + uuid.uuid4().hex[:8]))
    cu.run_logged([eng['path'], '--closeup', frozen['segment'], '--volume', frozen['volume'], '--axis', frozen['axis'],
                   '--out', str(out), '--work', str(work)], work / 'label_snap_run.log', cwd=cu.ROOT)
    native = cu.H.read(work / 'native.json')
    srf = surface_record(cu.H.read(frozen['surface']), out, cu.H.read(out / 'meta.json'), native, frozen, work, cu.H.now())
    cu.write_json(md / 'export_engine.json', frozen['exporter'])
    cu.write_json(done, srf)
    cu.set_state(cid, snap=dict(convention_offset=native.get('convention_offset'),
                                mean_abs_shift_vox=native.get('mean_abs_shift_vox'),
                                samples_without_value=native.get('samples_without_value'),
                                displacement_max_vox=native.get('displacement_max_vox')))
    cu.log(f"{cid}: snapped surface {out.name}: mean |shift| {native.get('mean_abs_shift_vox')} vox, face offset "
           f"{native.get('convention_offset')}")
    return 0


# ------------------------------------------------------------------------------------------------------------ selftest
def selftest():
    """The rules without a workspace: eligibility, the draft's request / config / paths / surface record."""
    import types
    fails = []

    def check(ok, msg):
        if not ok:
            fails.append(msg)
    caps = {'v': True}
    cu = types.SimpleNamespace(discarded=lambda cid: cid == 'cuGone',
                               engine_capable=lambda role, cap: {'path': 'x'} if caps['v'] else None)
    ok_engine = lambda: dict(path='label_snap.exe', sha256='0' * 64, engine='label_snap_test')

    def bad_engine():
        raise RuntimeError('no record')
    staged = dict(state='staged')
    check(ineligible(cu, 'cuA', dict(operation='closeup'), staged, ok_engine) is None, 'a staged close-up is eligible')
    check(ineligible(cu, 'cuA', {}, dict(state='accepted'), ok_engine) is None, 'an applied close-up (no operation key)')
    check(ineligible(cu, 'cuA', dict(operation='align-closeup'), staged, ok_engine) is None, 'align-closeup is eligible')
    for op in ('snap', 'repair', 'assembly', 'depth-restore'):
        check(ineligible(cu, 'cuA', dict(operation=op), staged, ok_engine) == f'operation {op}', f'{op} gets no snap')
    check(ineligible(cu, 'cuA', {}, dict(state='ink'), ok_engine) == 'state ink', 'an unfinished close-up waits')
    check(ineligible(cu, 'cuA', {}, dict(state='staged', improve=dict(running=True)), ok_engine) ==
          'an improve loop is running', 'improve loops are left alone')
    check(ineligible(cu, 'cuGone', {}, staged, ok_engine) == 'discarded', 'a discarded close-up')
    check(ineligible(cu, 'cuA', {}, staged, bad_engine).startswith('no label_snap engine'), 'no label_snap engine')
    caps['v'] = False
    check(ineligible(cu, 'cuA', {}, staged, ok_engine) == f'the closeup_place record does not declare {CAPABILITY}',
          'the capability gates it')
    parent = dict(id='cuA', operation='align-closeup', fiber=dict(x=1), merge_before_alignment=True, line='line01',
                  rect=[1, 2, 30, 40], seed_box=[0, 0, 5, 5], drop_pieces=[3], regenerated_from='cuOld', grow_mm=2.0,
                  post_closeup_alignment=True, improve=dict(running=False))
    frozen = dict(parent_closeup='cuA', segment='S', label_snap=ok_engine())
    req = child_request(parent, 'cuB', 'cuA', frozen, dict(operation='snap', parent='cuA'), 'T')
    check(req['operation'] == 'snap' and req['regenerated_from'] == 'cuA' and req['id'] == 'cuB' and req['grow_mm'] == 0,
          'the draft request names its parent')
    check(not any(k in req for k in DROP_KEYS), 'the parent operation keys are dropped')
    check(req['rect'] == parent['rect'] and req['drop_pieces'] == [3] and req['seed_box'] == [0, 0, 5, 5] and
          parent['operation'] == 'align-closeup' and 'fiber' in parent, 'the box, pieces and seeds kept; the parent untouched')
    cfg = child_config(dict(out='output/annotator_closeups', repair=1, volume=dict(scroll='PHerc1203', volume_id='v7'),
                            areas=[dict(id='cuA')], axis='a.csv'), Path('D:/o'), 'cuB', 'cuA', [0, 0, 5, 5], frozen)
    check('repair' not in cfg and cfg['areas'][0]['id'] == 'cuB' and cfg['snap'] is frozen and cfg['out'] == str(Path('D:/o')),
          'the draft config')
    sub, out, name = child_paths(Path('D:/r'), 'cuB', dict(cfg, out='output/x'), dict(final_dir='D:/r/output/x/cuA/grow3'))
    check(name == 'pherc1203_v7_cuB' and out == Path('D:/r/output/x/cuB/submission_out/submission/grow3/mesh/pherc1203_v7_cuB_p000')
          and out.parent.parent == sub, f'the draft paths ({out})')
    _, out2, _ = child_paths(Path('D:/r'), 'cuB', dict(cfg, out='D:/abs'), dict(final_dir='E:/q/fiber_final_surface'))
    check(out2 == Path('D:/abs/cuB/submission_out/submission/fiber_final_surface/mesh/pherc1203_v7_cuB_p000'),
          'an absolute out folder')
    srf = surface_record(dict(pass_dir='P', stem='s', offset_to_closeup_rc=[3, -2], tifxyz='old', combined_canvas=True),
                         out, dict(scale=[1.0, 1.0]), dict(mean_abs_shift_vox=1.6), frozen, Path('W'), 'T')
    check(srf['tifxyz'] == str(out) and srf['offset_to_closeup_rc'] == [3, -2] and srf['pass_dir'] == 'P' and
          srf['combined_canvas'] is True and srf['label_snap']['parent_closeup'] == 'cuA', 'the surface record')
    print('closeup_snap selftest:', 'PASS' if not fails else 'FAIL', *fails, sep='\n  ' if fails else ' ')
    return 1 if fails else 0


def main(argv):
    if argv[:1] == ['--selftest']:
        return selftest()
    if len(argv) == 2 and argv[0] == 'request':
        sys.path.insert(0, str(ROOT / 'scripts' / 'first_letters'))
        import closeup_splice as cu
        child = request(cu, argv[1])
        cu.set_state(argv[1], snap_draft=child, snap_error=None)   # as the stage hook records it
        print(child)
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
