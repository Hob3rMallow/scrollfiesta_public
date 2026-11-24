"""The exemplar square of one First Letters area, after scripts/first_letters/fl_squares.py made its close-up
(2026-10-09, user: "We need them as exemplar sheets/candidates, and they need to be proper, space-filling squares").

1. the close-up's final pass rendered by ink_closeup itself (its 21 layers, geometry volume and provenance map: what
   fl_submission aligns the tifxyz with and reads the claim's provenance from -- not a visual);
2. fl_submission.py on a config written here: the final pass as ONE VC3D tifxyz, villa vc_render_tifxyz (21 layers +
   CT), G12k best quality (+ the layer-reversed side test), the letter finder, a SQUARE claim of square_mm a side
   (claim.square: fully on papyrus first, then the most letters), the submission figure (CT + ink, 1 cm scale bar,
   baselines) and the record.

Phases, one orchestrator job each so only G12k holds a card: prep (final-pass render + surface, vc_render, orient; no
card), ink (G12k + the reversed control; the job holds the PRO 6000 a few minutes), finish (letters, the square
claim, figure, record; no card).  Inside an orchestrator job readerv2_annotate takes the card the orchestrator
assigned, so a job without one runs inference on the CPU: the ink phase must ask for gpu pro6000.

The ink phase may be OFFLOADED (2026-11-03; the user: "it now makes sense to use the worker for ink inference and
close-ups"): a job whose spec says resources.offload, placed on another machine by the orchestrator (ORCH_MACHINE),
runs fl_submission's ink stage there (offloaded_ink, scripts/orchestrator/offload.py): the submission config with its
paths as that machine sees them, the pass's render and surface, the models and the earlier maps pushed, the ink folder
brought back. Exit 75 when the machine cannot take it: the orchestrator runs the job again here.

    python/.venv/Scripts/python.exe -u scripts/first_letters/fl_squares_submit.py <squares config.json> <area id> [prep|ink|finish|all]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from closeup_render import render_closeup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from pipeline_progress import run_logged
from engine_audit import resolve
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names
PY = TE.venv_python()
PHASES = dict(prep=['surface', 'render', 'orient'], ink=['ink'], finish=['letters', 'claim', 'figure', 'report'])
PHASES['all'] = PHASES['prep'] + PHASES['ink'] + PHASES['finish']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def _offload():
    p = str(ROOT / 'scripts' / 'orchestrator')
    if p not in sys.path:
        sys.path.insert(0, p)
    import offload
    return offload


INK_GPU_FREE_GIB = 24       # the card memory an offloaded ink needs free there (an ink job's whole claim here is 24 GB)


def submission_pass_dir(sub):
    """fl_submission.base() of a submission config, without importing it (it reads its config at import): <out>/
    submission/<the final dir's name>, or grow<k> of FL_SUBMISSION_PASS / closeup.pass."""
    from pathlib import PureWindowsPath
    out = Path(_offload().unfold(sub['out']))
    cu = sub.get('closeup') or {}
    if cu.get('final_dir'):
        return out / 'submission' / PureWindowsPath(cu['final_dir']).name
    k = os.environ.get('FL_SUBMISSION_PASS') or cu.get('pass')
    if k is None:
        raise _offload().Unreachable('an offloaded ink needs an explicit pass (closeup.final_dir or closeup.pass)')
    return out / 'submission' / f'grow{int(k)}'


def offloaded_config(sub, m):
    """The submission config as machine `m` reads it: out, the close-up's folders, the models and the cell support as
    paths there (offload.portable: repo-relative POSIX, the H: tier undone); with the local files to push."""
    off = _offload()
    remote = json.loads(json.dumps(sub))
    push = []
    remote['out'] = off.portable(m, sub['out'])
    cu = remote.get('closeup') or {}
    for k in ('final_dir', 'passes_dir', 'job_dir'):
        if cu.get(k):
            cu[k] = off.portable(m, cu[k])
    for mdl in remote.get('models') or []:
        push.append(off.unfold(mdl['path']))
        mdl['path'] = off.portable(m, mdl['path'])
    if remote.get('cell_support'):
        push.append(off.unfold(remote['cell_support']))
        remote['cell_support'] = off.portable(m, remote['cell_support'])
    if remote.get('submission_sheet_ownership'):
        # Snapshot paths are already repo-relative, including paths embedded in
        # the checksum-bound manifest. Do not rewrite its signed contents.
        import submission_sheet_colour as ownership
        for p in ownership.input_paths(remote['submission_sheet_ownership']):
            try:
                p.resolve().relative_to(ROOT)
            except ValueError:
                raise off.Unreachable('Submission ownership must be inside the repo for offload') from None
            push.append(str(p))
    return remote, push


def owned_submission(sub):
    """Prepare native ownership before assigning a GPU child or transferring inputs."""
    sys.path.insert(0, str(ROOT/'scripts/ink'))
    import submission_sheet_colour as ownership
    declaration = ownership.prepare(sub, submission_pass_dir(sub))
    return ownership.attach(sub, declaration)


def offloaded_ink(cp, base, machine):
    """fl_submission.py's ink stage on `machine`, where the orchestrator placed this job (resources.offload): its exit
    code, the ink folder back here on success; offload.Unreachable (exit 75) when the machine cannot take it."""
    off = _offload()
    sys.path.insert(0, str(ROOT / 'scripts' / 'orchestrator'))
    import remote_job as RJ
    try:
        m = RJ.machine(machine)
    except SystemExit as e:
        raise off.Unreachable(f'{machine}: {e}') from None
    sub = owned_submission(json.loads(Path(cp).read_text(encoding='utf-8')))
    pass_dir = submission_pass_dir(sub)
    remote, push = offloaded_config(sub, m)
    rcp = Path(cp).with_name(Path(cp).stem + '.offload.json')
    rcp.write_text(json.dumps(remote, indent=1), encoding='utf-8')
    ink = pass_dir / 'ink'
    # Ownership is computed locally and frozen. The GPU reads cuts and their
    # verified render identity, without needing x/y/z grids or native tools.
    seg = pass_dir / 'mesh' / f'{sub["name"]}_p000'
    push = [str(rcp), str(pass_dir / 'render' / f'{sub["name"]}_layers.zarr'), str(pass_dir / 'render' / 'orient.json'),
            str(pass_dir/'render/render.json'), str(seg/'meta.json'),
            str(seg / ('mask.tif' if (seg / 'mask.tif').exists() else 'z.tif')), *push]
    log(f'ink on {machine} (offloaded): {pass_dir}')
    return off.run(machine, ['{python}', '-u', 'scripts/first_letters/fl_submission.py', 'ink'], push=push, exact=[str(ink)],
                   collect=[str(ink)], env=dict(FL_SUBMISSION_CONFIG=off.portable(m, rcp), PYTHONUNBUFFERED='1'),
                   name=f'ink {sub.get("name", "")}', min_gpu_free_gib=INK_GPU_FREE_GIB, log=Path(base) / 'fl_submission.log')


def portable_ink(cp):
    """The ink stage as a portable child (2026-11-03, vesuvius-c-70: scripts/orchestrator/compute.py with vesuvius-c-9b's
    `place` block and offload.py exec): (config, place).
    - config is a copy of the submission config whose paths -- out, the close-up's folders, the models, the cell
      support, as offloaded_config converts them -- are repo-relative POSIX (the H: tier undone), so the same file
      works on every machine, here included. The runner never rewrites file contents.
    - place holds what fl_submission.ink() reads (offloaded_ink's list: the config, the layers and their order, the
      surface's valid cells, the models, the cell support) and the ink folder it writes (outputs, mirrored exactly).
    None when one of those paths is outside the repo: then the child runs here. The close-up's job_dir (the dragon
    job's passes, read only by userrects / closeup_passes, never by the ink stage) is converted when it is in the repo
    and otherwise left as it is -- a take-in's job folder under D:/vesuvius must not keep the ink here."""
    off = _offload()
    sub = owned_submission(json.loads(Path(cp).read_text(encoding='utf-8')))

    def rel(p):
        try:
            return Path(off.unfold(p)).relative_to(ROOT).as_posix()
        except ValueError:
            return None
    port = json.loads(json.dumps(sub))
    got = [rel(sub['out'])]
    port['out'] = got[0]
    cu = port.get('closeup') or {}
    for k in ('final_dir', 'passes_dir'):
        if cu.get(k):
            cu[k] = rel(cu[k])
            got.append(cu[k])
    if cu.get('job_dir') and rel(cu['job_dir']):           # unread by the ink stage: converted when it can be
        cu['job_dir'] = rel(cu['job_dir'])
    models = []
    for mdl in port.get('models') or []:
        mdl['path'] = rel(mdl['path'])
        models.append(mdl['path'])
    got += models
    if port.get('cell_support'):
        port['cell_support'] = rel(port['cell_support'])
        got.append(port['cell_support'])
    if any(g is None for g in got):
        return None
    pcp = Path(cp).with_name(Path(cp).stem + '.portable.json')
    pcp.write_text(json.dumps(port, indent=1), encoding='utf-8')
    pass_dir = submission_pass_dir(sub)
    seg = pass_dir / 'mesh' / f'{sub["name"]}_p000'
    ink = pass_dir / 'ink'
    inputs = [str(pcp), str(pass_dir / 'render' / f'{sub["name"]}_layers.zarr'), str(pass_dir / 'render' / 'orient.json'),
              str(pass_dir/'render/render.json'), str(seg/'meta.json'),
              str(seg / ('mask.tif' if (seg / 'mask.tif').exists() else 'z.tif')), *[str(ROOT / m) for m in models]]
    if sub.get('submission_sheet_ownership'):
        import submission_sheet_colour as ownership
        paths = ownership.input_paths(sub['submission_sheet_ownership'])
        if any(rel(p) is None for p in paths):
            return None
        inputs.extend(map(str, paths))
    if port.get('cell_support'):
        inputs.append(str(ROOT / port['cell_support']))
    return pcp, dict(inputs=inputs, outputs=[str(ink)], exact=[str(ink)], python='ink', engines=[])


def run_submission(cp, base, stages, env, compute=None):
    """fl_submission.py's stages for this area: here, or the ink stage on the machine the orchestrator placed this job on
    (ORCH_MACHINE, resources.offload); any other stage there is refused (its tools and inputs are this box's).
    compute (2026-11-03, vesuvius-c-70; output/worker_capacity_review_20261103): in a controller that holds no card
    (scripts/orchestrator/compute.py controller()), the ink stage runs as a child job -- the orchestrator decides where --
    with these child settings (name, owner, tags, resources, priority, label, env, portable); its log is mirrored into
    fl_submission.log and its exit code returned, as a run here returns it."""
    machine = _offload().placed()
    if machine:
        if list(stages) != ['ink']:
            raise RuntimeError(f'{" ".join(stages)}: only the ink stage can run on another machine ({machine})')
        return offloaded_ink(cp, base, machine)
    argv = [PY, '-u', ROOT / 'scripts/first_letters/fl_submission.py', *stages]
    if compute is not None and _compute().controller():
        if list(stages) != ['ink']:
            raise RuntimeError(f'{" ".join(stages)}: only the ink stage runs as a child job')
        kw = dict(compute)
        kw['env'] = {**_compute().added_env(env), **(kw.get('env') or {})}
        if kw.get('portable'):                        # the orchestrator may place it anywhere: a machine-free config
            pi = portable_ink(cp)
            if pi is None:
                log(f'ink: a path of {cp} is outside the repo; the child runs here')
                kw['portable'] = False
            else:
                pcp, kw['place'] = pi
                kw['env']['FL_SUBMISSION_CONFIG'] = pcp.relative_to(ROOT).as_posix()
        return _compute().run(argv, cwd=ROOT, log=base / 'fl_submission.log', **kw)
    return run_logged(argv, base / 'fl_submission.log', cwd=ROOT, env=env, check=False)


def _compute():
    sys.path.insert(0, str(ROOT / 'scripts' / 'orchestrator'))
    import compute
    return compute


def main(cfg_file, area_id, phase='all', compute=None):
    C = json.loads(Path(cfg_file).read_text(encoding='utf-8'))
    base = ROOT / C['out'] / area_id
    S = json.loads((base / f'{area_id}_closeup_summary.json').read_text())
    if S.get('operation') == 'depth-restore':
        if phase != 'ink':
            raise ValueError('An exact depth restoration already has its native render; only ink is applicable')
        import depth_restoration
        depth_restoration.qualify(area_id)
        cp = base / f'{area_id}_submission.json'
        sub = json.loads(cp.read_text(encoding='utf-8'))
        sub['models'] = C['models']
        cp.write_text(json.dumps(sub, indent=2)+'\n', encoding='utf-8')
        env = dict(os.environ, FL_SUBMISSION_CONFIG=str(cp))
        return run_submission(cp, base, ['ink'], env, compute=compute)
    fd, fs = Path(S['final_dir']), S['final_stem']
    if C.get('snap'):
        # a snapped sibling draft (closeup_snap.py, 2026-11-04): its surface -- the parent's rendered surface moved by
        # label_snap -- is this area's export already (its mesh/surface.json); the parent's final pass is only read: it is
        # neither rendered again nor re-stamped below, and its engines are the parent's records
        render_engine = C['snap']['render_engine']
        exporter = C['snap']['exporter']['path']
    elif C.get('repair'):
        import explore_repair
        explore_repair.checked_receipt(base,C['repair'])
        render_engine=C['repair']['tools']['ink_closeup']
        exporter=C['repair']['tools']['tifxyz']['path']
    elif C.get('fiber'):
        from explore_fibers import tool
        tool(C['fiber'], 'fiber_closeup')
        exporter = tool(C['fiber'], 'tifxyz')
        render_engine = C['fiber']['tools']['fiber_closeup']
    else:
        render_engine = resolve('ink_closeup')
        exporter = resolve('tifxyz')['path']
    if phase in ('prep', 'all') and not C.get('snap'):
        t = time.time()
        (fd/'render_engine.json').write_text(json.dumps(render_engine,indent=1),encoding='utf-8')
        render_closeup(Path(render_engine['path']), fd / f'{fs}.json', fd / 'ink_closeup_render.log')
        log(f'{area_id}: final pass {fs} rendered ({time.time() - t:.0f}s)')
    side = float(C.get('square_mm', 20.0)) - 0.1          # a hair under 4 cm^2 (the 3-D area must stay <= the maximum)
    stem_pre = fs[:fs.rfind('_grow') + len('_grow')] if '_grow' in fs else fs
    submission_tools = dict(C['submission_tools'], vmesh_tifxyz=exporter, ink_closeup=render_engine['path'])
    sub = dict(
        _doc=f"First Letters exemplar square {area_id} of {C['name']} (written by fl_squares_submit.py): {C['_doc'][:400]}",
        out=str((base / 'submission_out').relative_to(ROOT)),
        name=f"{C['volume']['scroll'].lower()}_{C['volume']['volume_id']}_{area_id}",
        volume=C['volume'],
        closeup=dict(passes_dir=str(base.relative_to(ROOT)), dir_prefix='grow', stem=stem_pre, job_dir=C['job_dir'],
                     final_dir=str(fd), final_stem=fs,
                     selected_pass=int(fd.name[4:]) if fd.name.startswith('grow') and fd.name[4:].isdigit() else len(S.get('passes') or []),
                     _doc='exact final surface selected by the close-up summary, including post-completion alignment'),
        tools=submission_tools, render=C['render'], models=C['models'], reverse_controls=C['reverse_controls'],
        annotation_canvas=bool(C.get('annotation_canvas',False)),
        sheet_colour_box=C.get('sheet_colour_box'),
        claim=dict(max_cm2=4.0, target_cm2=round((side / 10.0) ** 2, 4), min_letters=10, height_mm=side, square=True,
                   min_cover=float(C.get('min_cover', 0.98)), variants=[dict(name='sq', height_mm=side)],
                   _doc=f'a {side:.1f} mm square (<= 4 cm^2 by the image and the 3-D surface), fully on papyrus '
                        f'(>= min_cover), then the most letters of the final model'))
    cp = base / f'{area_id}_submission.json'
    if C.get('repair'):
        sub['frozen_exporter']=C['repair']['tools']['tifxyz']
    cp.write_text(json.dumps(sub, indent=1), encoding='utf-8')
    env = dict(os.environ, FL_SUBMISSION_CONFIG=str(cp.relative_to(ROOT)))
    stages = PHASES[phase]
    t = time.time()
    rc = run_submission(cp, base, stages, env, compute=compute)
    log(f'{area_id}: fl_submission {" ".join(stages)} exit {rc} ({time.time() - t:.0f}s); see {base}/fl_submission.log')
    return rc


def selftest():
    """The offloaded ink's local half (2026-11-03): the submission's pass folder as fl_submission.base() finds it, the
    config as the machine reads it (POSIX repo-relative paths, the H: tier undone, the models and cell support pushed),
    and only the ink stage offloaded. No machine is contacted."""
    off = _offload()
    fails = []

    def check(ok, what):
        if not ok:
            fails.append(what)
            print(f'FAIL {what}', flush=True)

    root = str(ROOT).replace('\\', '/')
    tier = 'H:/' + root.replace(':', '', 1)
    sub = dict(out='output\\annotator_closeups\\cuX\\submission_out', name='px_cuX',
               closeup=dict(final_dir=str(ROOT / 'output' / 'annotator_closeups' / 'cuX' / 'fiber_final_surface'),
                            passes_dir='output\\annotator_closeups\\cuX', job_dir=None, final_stem='cuX_s'),
               models=[dict(tag='base', path='models/main_p30m/model.pth'),
                       dict(tag='ft', path=f'{tier}/output/ws/finetune/r1/S/fold_all/model.pth')],
               cell_support=str(ROOT / 'output' / 'annotator_closeups' / 'cuX' / 'support.tif'))
    pd = submission_pass_dir(sub)
    check(str(pd).replace('\\', '/') == f'{root}/output/annotator_closeups/cuX/submission_out/submission/fiber_final_surface',
          f'the pass folder of an explicit final dir ({pd})')
    check(submission_pass_dir(dict(sub, closeup=dict(passes_dir='x', **{'pass': 0}))).name == 'grow0', 'closeup.pass -> grow<k>')
    try:
        submission_pass_dir(dict(sub, closeup={}))
        check(False, 'no explicit pass is refused')
    except off.Unreachable:
        pass
    m = dict(name='t', ssh='t', root='vesuvius-c', python='python/.venv/bin/python', sync='x')
    remote, push = offloaded_config(sub, m)
    check(remote['out'] == 'output/annotator_closeups/cuX/submission_out', f"out as POSIX ({remote['out']})")
    check(remote['closeup']['final_dir'] == 'output/annotator_closeups/cuX/fiber_final_surface' and
          remote['closeup']['passes_dir'] == 'output/annotator_closeups/cuX', f"the close-up's folders ({remote['closeup']})")
    check([x['path'] for x in remote['models']] == ['models/main_p30m/model.pth',
                                                    'output/ws/finetune/r1/S/fold_all/model.pth'], f"models ({remote['models']})")
    check(remote['cell_support'] == 'output/annotator_closeups/cuX/support.tif', 'the cell support')
    check(push == [f'{root}/models/main_p30m/model.pth', f'{root}/output/ws/finetune/r1/S/fold_all/model.pth',
                   f'{root}/output/annotator_closeups/cuX/support.tif'], f'the files to push ({push})')
    check(sub['out'] == 'output\\annotator_closeups\\cuX\\submission_out', 'the original config is not changed')
    saved = os.environ.get('ORCH_MACHINE')
    os.environ['ORCH_MACHINE'] = 'worker'
    try:
        run_submission(Path('x.json'), Path('.'), ['letters'], {})
        check(False, 'a stage other than ink is never offloaded')
    except RuntimeError as e:
        check('only the ink stage' in str(e), str(e))
    finally:
        if saved is None:
            os.environ.pop('ORCH_MACHINE', None)
        else:
            os.environ['ORCH_MACHINE'] = saved
    # portable_ink (2026-11-03): a machine-free config (repo-relative POSIX, the H: tier undone) and the place block
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as SS
    td = SS.make('fl_squares_portable')
    try:
        cpx = td / 'cuX_submission.json'
        cpx.write_text(json.dumps(sub), encoding='utf-8')
        pcp, place = portable_ink(cpx)
        port = json.loads(pcp.read_text(encoding='utf-8'))
        check(port['out'] == 'output/annotator_closeups/cuX/submission_out' and
              port['closeup']['final_dir'] == 'output/annotator_closeups/cuX/fiber_final_surface' and
              port['closeup']['passes_dir'] == 'output/annotator_closeups/cuX' and
              [x['path'] for x in port['models']] == ['models/main_p30m/model.pth',
                                                      'output/ws/finetune/r1/S/fold_all/model.pth'] and
              port['cell_support'] == 'output/annotator_closeups/cuX/support.tif', f'the portable config ({port})')
        ink_dir = str(pd / 'ink')
        check(place['outputs'] == [ink_dir] and place['exact'] == [ink_dir] and place['python'] == 'ink' and
              place['inputs'][0] == str(pcp) and place['inputs'][1].endswith('px_cuX_layers.zarr') and
              place['inputs'][-1] == str(ROOT / 'output/annotator_closeups/cuX/support.tif') and
              str(ROOT / 'output/ws/finetune/r1/S/fold_all/model.pth') in place['inputs'], f'the place block ({place})')
        cpo = td / 'cuY_submission.json'
        cpo.write_text(json.dumps(dict(sub, models=[dict(tag='x', path='E:/elsewhere/model.pth')])), encoding='utf-8')
        check(portable_ink(cpo) is None, 'a path outside the repo -> not portable')
        cpj = td / 'cuZ_submission.json'
        cpj.write_text(json.dumps(dict(sub, closeup=dict(sub['closeup'], job_dir='D:/vesuvius/takein/x/e2e'))), encoding='utf-8')
        pj = portable_ink(cpj)
        check(pj is not None and json.loads(pj[0].read_text(encoding='utf-8'))['closeup']['job_dir'] == 'D:/vesuvius/takein/x/e2e',
              'a job_dir outside the repo (unread by ink) stays as it is and keeps the child portable')
    finally:
        if not fails:
            SS.remove(td)
    # compute (2026-11-03): a card-less controller hands the ink stage to compute.run with the stage's argv, what its
    # environment adds and the step's own variables; any other stage is refused as a child job
    import types
    calls = []
    fake = types.SimpleNamespace(controller=lambda: True,
                                 added_env=lambda e: {k: v for k, v in e.items() if k == 'FL_SUBMISSION_CONFIG'},
                                 run=lambda argv, **kw: calls.append((argv, kw)) or 0)
    saved_c = globals()['_compute']
    globals()['_compute'] = lambda: fake
    try:
        rc = run_submission(Path('x.json'), Path('base'), ['ink'], dict(FL_SUBMISSION_CONFIG='c.json'),
                            compute=dict(name='n', owner='annotator', tags=['closeup', 'cuX', 'ink-compute'],
                                         resources=dict(gpu='any'), label='ink:a', env=dict(RV2A_GPU_FRACTION='0'),
                                         portable=False))
        check(rc == 0 and len(calls) == 1, 'a controller hands the ink stage to compute.run')
        argv, kw = calls[0]
        check([str(a) for a in argv][-2:] == [str(ROOT / 'scripts/first_letters/fl_submission.py'), 'ink'] and
              kw['env'] == dict(FL_SUBMISSION_CONFIG='c.json', RV2A_GPU_FRACTION='0') and
              kw['log'] == Path('base') / 'fl_submission.log', f'the child: argv / env / log ({kw})')
        try:
            run_submission(Path('x.json'), Path('base'), ['letters'], {}, compute=dict(label='x'))
            check(False, 'a stage other than ink is never a child job')
        except RuntimeError as e:
            check('only the ink stage' in str(e), str(e))
    finally:
        globals()['_compute'] = saved_c
    if fails:
        raise AssertionError(f'fl_squares_submit selftest: {fails}')
    print('fl_squares_submit selftest: PASS (the pass folder, the offloaded config and pushes, only ink offloaded)', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(selftest() if sys.argv[1:2] == ['--selftest'] else main(*sys.argv[1:]))
