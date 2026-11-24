"""Scheduler-only amendment to the frozen native alignment release.

The 2026-10-26 user-authorized recovery replaces the blanket 96 GiB claim.
Scientific release, request, source and field verification remain unchanged.
Keep this outside the pinned verifier modules: a running solve must be able to
finish against exactly the verifier bytes with which it started.
"""
import json
import math
import urllib.request

ENGINE = '414b7dbf8c6d6d5bd209e44fa1b6d57751c1e3740924d8a4006241778eb5dc44'
RELEASE = '2e6231d27a79a90d4cca99e6ffb47522c3fd43a2d93a6726fe112d82d5f3b06b'
VERSION = 'native-sized-v2'
# Lightweight stages use measured scheduler history. The nonlinear solve gets
# an explicit bounded 24 GiB attempt, not a claimed production calibration.
STEPS = {'fiber_final_seed': (4, 2), 'fiber_final_field': (4, 4),
         'fiber_final_align': (24, 2), 'fiber_final_reframe': (8, 2)}


def applies(req, step):
    if step not in STEPS:
        return False
    selected = (req.get('fiber') or {}).get('native_completed_alignment') or {}
    if ((selected.get('engine') or {}).get('sha256') != ENGINE or
            (selected.get('release') or {}).get('sha256') != RELEASE):
        return False
    import closeup_native_alignment as native
    # A scheduler amendment never makes a changed release acceptable.
    return native.policy(req) is not None


def resources(req, step, original):
    if not applies(req, step):
        return dict(original)
    memory, threads = STEPS[step]
    key = original.get('mem_key', '')
    for old in ('native-physical-fixed-v1', 'native-physical-v1'):
        key = key.replace(old, VERSION)
    if VERSION not in key:
        key = f'closeup:{VERSION}:{step}:{ENGINE[:16]}'
    result = dict(original, mem_gb=memory, mem_mode='manual' if step == 'fiber_final_align' else 'auto',
                  mem_min_gb=memory,
                  mem_max_gb=128 if step == 'fiber_final_align' else 32,
                  mem_tolerance='low', mem_key=key, threads=threads, gpu='none')
    result.pop('mem_requested_gb', None)
    return result


def job_spec(req, step, spec):
    """Called after the frozen release has validated its original job spec."""
    if not applies(req, step):
        return spec
    return dict(spec, resources=resources(req, step, spec['resources']), mem_cap=True)


def refresh_alignment(cu, cid, req):
    """Replace the legacy refresh before the field job releases its dependency."""
    step = 'fiber_final_align'
    if not applies(req, step):
        return
    jid = cu.state(cid).get('jobs', {}).get(step)
    if not jid:
        return
    with urllib.request.urlopen(f'{cu.ORCH}/api/jobs/{jid}', timeout=30) as response:
        job = json.load(response)
    job = job.get('job', job)
    if job.get('state') not in ('queued', 'held'):
        return
    if job.get('owner') != 'annotator' or job.get('argv', [])[-2:] != [step, cid]:
        raise ValueError('Resource amendment names a different close-up worker')
    planned = resources(req, step, job['resources'])
    update = {k: planned[k] for k in ('mem_gb', 'mem_mode', 'mem_min_gb', 'mem_max_gb', 'mem_key', 'mem_tolerance')}
    request = urllib.request.Request(f'{cu.ORCH}/api/jobs/{jid}/memory', data=json.dumps(update).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=30) as response:
        changed = json.load(response)
    cu.write_json(cu.OUT/cid/'fiber_final/sized_memory_update.json',
                  dict(policy=VERSION, job=jid, before=job['resources'], requested=update, response=changed))


def export_claim(size, minimum):
    """Conservative storage estimate for exact-grid export, not solver calibration.

    Native export keeps whole-source and component mesh arrays plus dense XYZ,
    mask and TIFF scratch. The completed canvas matters more than crop history.
    """
    estimated = 1+(160*size['vertices']+64*size['faces']+32*size['raster_pixels'])/2**30
    return max(minimum, math.ceil(1.25*estimated))


def refresh_export(cu, cid, req, step, mesh):
    if not applies(req, step):
        return
    import closeup_render_memory as sizing
    size = sizing.surface_size(mesh)
    claim = export_claim(size, STEPS[step][0])
    jid = cu.state(cid).get('jobs', {}).get(step)
    if not jid:
        return
    with urllib.request.urlopen(f'{cu.ORCH}/api/jobs/{jid}', timeout=30) as response:
        job = json.load(response)
    if job.get('state') not in ('queued', 'held'):
        return
    if job.get('owner') != 'annotator' or job.get('argv', [])[-2:] != [step, cid]:
        raise ValueError('Canvas allocation names a different close-up')
    key = f'closeup:{VERSION}:{step}:{ENGINE[:16]}:pixels-{sizing.bucket(size["raster_pixels"])}:verts-{sizing.bucket(size["vertices"])}'
    update = dict(mem_gb=claim, mem_min_gb=claim, mem_max_gb=max(32, math.ceil(1.1*claim)),
                  mem_mode='auto', mem_key=key, mem_tolerance='low')
    request = urllib.request.Request(f'{cu.ORCH}/api/jobs/{jid}/memory', data=json.dumps(update).encode(),
                                     headers={'Content-Type':'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=30) as response:
        changed = json.load(response)
    cu.write_json(cu.OUT/cid/(step+'_canvas_memory.json'), dict(job=jid, source=str(mesh), size=size,
        floor_gib=claim, production_calibrated=False, before=job['resources'], requested=update, response=changed))
