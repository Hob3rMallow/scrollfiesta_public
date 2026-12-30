"""Optional checked-preview comparisons, outside the publication worker's lifetime."""
import os
import uuid


def eligible(cu, cid, token):
    s = cu.state(cid)
    return (s.get('state') == 'staged' and s.get('comparison_token') == token
            and not cu.discarded(cid))


def submit(cu, cid):
    token = uuid.uuid4().hex
    parent = os.environ.get('ORCH_JOB_ID')
    spec = dict(name=f'[close-up {cid}] optional checked-preview comparison', owner='annotator',
                argv=[str(cu.PY), '-u', str(cu.ME), 'compare', cid, token], cwd=str(cu.ROOT),
                env={}, mem_cap=False, priority=1, after=[int(parent)] if parent and parent.isdigit() else [],
                tags=[cid, 'optional_comparison'],
                resources=dict(mem_gb=32, threads=4, gpu='none', slots=['annotator_comparison']),
                submit_key=f'annotator:closeup:{cid}:comparison:{token}')
    with cu.Lock(cu.cdir(cid)/'comparison.lock'):
        cu.set_state(cid, comparison_token=token, comparison_job=None, comparison_error=None)
    try:
        jid = cu.post(spec)['id']
    except Exception as exc:
        with cu.Lock(cu.cdir(cid)/'comparison.lock'):
            if cu.state(cid).get('comparison_token') == token:
                cu.set_state(cid, comparison_error=str(exc))
        raise
    with cu.Lock(cu.cdir(cid)/'comparison.lock'):
        if cu.state(cid).get('comparison_token') == token:
            cu.set_state(cid, comparison_job=jid)
    return jid


def run(cu, cid, token):
    if not eligible(cu, cid, token):
        return 0
    from annotator_compare import build
    s = cu.state(cid)
    req = cu.H.read(cu.cdir(cid)/'request.json')
    before_path = cu.ws()/'regions'/req['line']
    after_path = cu.ws()/'regions'/s['preview']
    pending = cu.cdir(cid)/f'comparison_{token}.json'
    try:
        before = dict(cu.H.read(before_path/'region.json'), dir=str(before_path))
        if req.get('operation')=='repair':
            before=req['repair']['before_region']
        after = dict(cu.H.read(after_path/'region.json'), dir=str(after_path))
        # Fit the decoded source geometry of large close-ups in the 32 GiB comparison job.
        build(cu.ws(), before, after, pending, geometry_cache_bytes=8 << 30, expected_before_rect=
              req['repair']['selection_rect'] if req.get('operation')=='repair' else req['rect'])
        with cu.Lock(cu.cdir(cid)/'comparison.lock'):
            if eligible(cu, cid, token):
                target = cu.cdir(cid)/'comparison.json'
                os.replace(pending, target)
                cu.set_state(cid, comparison=str(target), comparison_error=None)
    except Exception as exc:
        with cu.Lock(cu.cdir(cid)/'comparison.lock'):
            if eligible(cu, cid, token):
                cu.set_state(cid, comparison_error=str(exc))
        raise
    return 0
