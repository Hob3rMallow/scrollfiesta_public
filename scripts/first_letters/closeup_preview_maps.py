"""GPU inference after CPU preview staging; preserve the normal review/acceptance lifecycle."""
import os
import uuid
from contextlib import ExitStack
from pathlib import Path
import closeup_writers as writers


def preview_spec(cu, cid, token, parent=None):
    return dict(name=f'[close-up {cid}] preview base maps', owner='annotator',
                argv=[str(cu.PY), '-u', str(cu.ME), 'preview-maps', cid, token],
                cwd=str(cu.ROOT), mem_cap=False, priority=9, after=[int(parent)] if parent else [],
                # Like accepted-line basemaps, this supplements a ready draft, not its acceptance state.
                tags=[cid, 'preview_maps'], env={'RV2A_GPU_FRACTION': '0'},
                resources=dict(mem_gb=32, threads=1, gpu='any', slots=[]),
                submit_key=f'annotator:closeup:{cid}:preview-maps:{token}:after:{parent or 0}')


def submit(cu, cid):
    token = uuid.uuid4().hex
    spec = preview_spec(cu, cid, token, os.environ.get('ORCH_JOB_ID'))
    cu.set_state(cid, preview_maps_token=token, preview_maps_job=None, preview_maps_error=None)
    try:
        jid = cu.post(spec)['id']
    except Exception as exc:
        cu.set_state(cid, preview_maps_error=str(exc))
        raise
    cu.set_state(cid, preview_maps_job=jid)
    return jid


def eligible(cu, mode, cid, token=None):
    if cu.discarded(cid):
        return False
    s = cu.state(cid)
    return mode != 'preview-maps' or (s.get('state') != 'accepted' and s.get('preview_maps_token') == token)


def with_writer(cu, mode, cid, action, token=None):
    """Try the writer once on a GPU worker; a CPU-only job does any waiting and resubmits afterward.

    The retry still acquires the same writer lock. If another writer wins the race after the CPU waiter releases
    it, defer again instead of holding a reserved GPU idle. No geometry or map-publication exclusions are weakened.
    """
    if not eligible(cu, mode, cid, token):
        return 0
    with ExitStack() as stack:
        try:
            stack.enter_context(writers.map_scope(cu, mode, cid, wait_s=0))
        except SystemExit:
            parent = os.environ.get('ORCH_JOB_ID')
            if not parent:
                raise
            args = ['map-wait', mode, cid] + ([token] if token else [])
            spec = dict(name=f'[close-up {cid}] wait for {mode} writer', owner='annotator',
                        argv=[str(cu.PY), '-u', str(cu.ME), *args], cwd=str(cu.ROOT),
                        mem_cap=False, priority=9, after=[int(parent)], tags=[cid, mode+'_wait'],
                        env={}, resources=dict(mem_gb=1, threads=1, gpu='none', slots=[]),
                        submit_key=f'annotator:closeup:{cid}:{mode}:wait-after:{parent}')
            jid = cu.post(spec)['id']
            cu.set_state(cid, **{('preview_maps' if mode == 'preview-maps' else 'basemap')+'_wait_job': jid})
            cu.log(f'{cid}: region busy; CPU waiter {jid} queued and GPU released')
            return 0
        if eligible(cu, mode, cid, token):
            return action()
    return 0


def wait(cu, mode, cid, token=None):
    if mode not in ('preview-maps', 'basemap'):
        raise ValueError(f'Unknown workspace map operation: {mode}')
    if not eligible(cu, mode, cid, token):
        return 0
    with writers.map_scope(cu, mode, cid):
        if not eligible(cu, mode, cid, token):
            return 0
    parent = os.environ.get('ORCH_JOB_ID')
    if mode == 'preview-maps':
        spec = preview_spec(cu, cid, token, parent)
        key = 'preview_maps_job'
    else:
        spec = cu.basemap_spec(cid, list(cu.state(cid).get('rebuilt') or []))
        spec.update(after=[int(parent)] if parent else [],
                    submit_key=spec['submit_key']+f':after:{parent or 0}')
        key = 'basemap_job'
    jid = cu.post(spec)['id']
    cu.set_state(cid, **{key: jid})
    cu.log(f'{cid}: writer available; {mode} queued as job {jid}')
    return 0


def run(cu, cid, token):
    def current():
        return eligible(cu, 'preview-maps', cid, token)

    if not current():
        return 0
    def infer():
        W = cu.ws()
        s = cu.state(cid)
        served = {r['name']: r for r in cu.H.read(W/'workspace.json').get('regions', [])}
        name = s.get('preview')
        if name in served:
            d = Path(served[name]['dir'])
            d = d if d.is_absolute() else W/d
            info = cu.H.read(d/'region.json')
            info.setdefault('dir', str(d))
            cu.A.base_maps(W, [info])
        if current():
            cu.ct_base(cid, W)
        if current():
            cu.set_state(cid, preview_maps_done_utc=cu.H.now(), preview_maps_error=None)
        cu.log(f'{cid}: preview base maps complete')
        return 0
    try:
        return with_writer(cu, 'preview-maps', cid, infer, token)
    except (Exception, SystemExit) as exc:
        if current():
            cu.set_state(cid, preview_maps_error=str(exc))
        raise
