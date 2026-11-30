"""Capability-pinned completed-mesh alignment orchestration (no geometry generation).

This first integration accepts a separately frozen, source-bound existing field.
Missing field coverage is an inference-needed refusal, not a legacy fallback.
Native output is a proposal until all existing recovery checks pass. This module
never installs a recovery manifest and does not relax a preservation schema.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import urllib.request
import uuid

import closeup_final_recovery as R
import closeup_native_field_evidence as E

CAPABILITY = 'closeup_physical_align_v1'
KEY = 'native_completed_alignment'
POLICY_SCHEMA = 'closeup-native-completed-alignment-v1'
RELEASE_SCHEMA = 'closeup-native-alignment-release-v1'
TRANSACTION_SCHEMA = 'closeup-native-alignment-transaction-v1'
FIELD_SCHEMA = 'closeup-native-field-selection-v1'
COVERAGE_SCHEMA = 'closeup-required-native-depth-chunks-v1'
COMMANDS = ('--reparameterize-cuts', '--reparameterize')
STAGES = ('fiber_final_seed', 'fiber_final_field', 'fiber_final_align', 'fiber_final_reframe')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(data)


def check_release(record):
    R.verify_file(record, 'Native alignment release')
    release = R.read(record['path'])
    if (release.get('schema') != RELEASE_SCHEMA or release.get('capability') != CAPABILITY or
            release.get('qualified') is not True or release.get('command') not in COMMANDS):
        raise ValueError('Native alignment needs an explicitly qualified capability and pinned command')
    tool = release.get('engine') or {}
    if (not tool.get('engine') or not tool.get('path') or not tool.get('sha256') or
            R.sha256(tool['path']) != tool['sha256']):
        raise ValueError('Native alignment engine is missing or changed')
    for key in ('qualifier', 'appended_auditor'):
        R.verify_file(release[key], 'Native alignment ' + key)
    # Pin the small Python orchestration/audit surface too. These files perform
    # no native geometry generation, but changing a verifier changes acceptance.
    import closeup_signal_geometry
    import fiber_field_identity
    import fiber_preservation
    modules = (sys.modules[__name__], E, R, closeup_signal_geometry, fiber_field_identity, fiber_preservation)
    for module in modules:
        record = (release.get('workflow') or {}).get(module.__name__)
        if not record or Path(record['path']).resolve() != Path(module.__file__).resolve():
            raise ValueError('Native alignment release is missing its workflow/audit pins')
        R.verify_file(record, 'Native alignment workflow/audit')
    memory = release.get('memory') or {}
    if memory.get('mode') == 'explicit_pilot':
        R.verify_file(memory['estimate'], 'Explicit native alignment pilot estimate')
        estimate = R.read(memory['estimate']['path'])
        if (estimate.get('schema') != 'closeup-native-alignment-pilot-estimate-v1' or
                estimate.get('production_calibrated') is not False or not estimate.get('reason') or
                estimate.get('engine_sha256') != tool['sha256'] or
                not isinstance(estimate.get('largest_component'), dict) or
                any(not isinstance(estimate.get(k), (float, int)) or not math.isfinite(estimate[k]) or estimate[k] <= 0
                    for k in ('mem_gb', 'mem_max_gb', 'threads')) or estimate['mem_gb'] > estimate['mem_max_gb']):
            raise ValueError('Native pilot needs an explicit bounded claim and documented component uncertainty')
    elif memory.get('mode') == 'bounded_fixed_budget':
        fixed_budget(release)
    elif memory.get('mode') == 'calibrated_model':
        if (any(not isinstance(memory.get(k), (float, int)) or not math.isfinite(memory[k]) or memory[k] <= 0
                for k in ('cold_start_gb', 'bytes_per_mesh_byte')) or not memory.get('calibration')):
            raise ValueError('Native alignment release needs a pinned conservative memory model')
        R.verify_file(memory['calibration'], 'Native alignment memory calibration')
        calibration = R.read(memory['calibration']['path'])
        if (calibration.get('schema') != 'closeup-native-alignment-memory-calibration-v1' or
                calibration.get('engine_sha256') != tool['sha256'] or calibration.get('passed') is not True or
                calibration.get('production_calibrated') is not True or
                any(type(calibration.get(k)) is not int or calibration[k] <= 0
                    for k in ('completed_samples', 'source_bytes_max', 'largest_component_faces_max'))):
            raise ValueError('Native alignment has no matching production memory calibration domain')
    else:
        raise ValueError('Native alignment needs explicit pilot admission or measured production calibration')
    return release



def fixed_budget(release):
    """An explicit capped admission policy, never a claim of solver calibration."""
    memory = release['memory']
    R.verify_file(memory['budget'], 'Native fixed-budget policy')
    value = R.read(memory['budget']['path'])
    if (value.get('schema') != 'closeup-native-alignment-fixed-budget-v1' or
            value.get('production_calibrated') is not False or not value.get('reason') or
            value.get('engine_sha256') != release['engine']['sha256'] or value.get('mem_cap') is not True or
            value.get('mem_mode') != 'manual' or value.get('scheduler_cap_semantics') != 'claim_times_one_plus_scheduler_margin' or
            any(type(value.get(k)) not in (int, float) or not math.isfinite(value[k]) or value[k] <= 0
                for k in ('mem_gb', 'mem_max_gb', 'threads')) or value['mem_gb'] > value['mem_max_gb'] or
            type(value['threads']) is not int or
            any(type(value.get('domain', {}).get(k)) is not int or value['domain'][k] <= 0
                for k in ('source_bytes_max', 'source_vertices_max', 'source_faces_max', 'largest_component_faces_max')) or
            not all(release.get('scope', {}).get(k) for k in ('sheet', 'layout', 'raw')) or
            release.get('completion_order') != 'complete_before_native_alignment'):
        raise ValueError('Native production needs an honest bounded fixed budget and explicit source scope')
    if value['domain']['largest_component_faces_max'] < value['domain']['source_faces_max']:
        raise ValueError('Fixed budget must cover the conservative whole-source component upper bound')
    # Supporting old-engine measurements are evidence, not transferable calibration.
    for item in value.get('supporting_evidence', []):
        R.verify_file(item, 'Fixed-budget supporting evidence')
    E.archive_metadata(release['field_archive'])
    return value


def budget_domain(release, source):
    from fiber_preservation import read_vmesh
    budget = fixed_budget(release)
    mesh = Path(str(source)+'_surface.vmesh')
    xyz, faces, _ = read_vmesh(mesh)
    actual = dict(source_bytes=mesh.stat().st_size, source_vertices=len(xyz), source_faces=len(faces),
                  largest_component_faces_upper=len(faces))
    fields = ('source_bytes', 'source_vertices', 'source_faces')
    if any(actual[k] > budget['domain'][k+'_max'] for k in fields) or len(faces) > budget['domain']['largest_component_faces_max']:
        raise ValueError('Native source exceeds the explicit fixed-budget domain; separate admission is needed: '+str(actual))
    return actual


def complete_before_alignment(req):
    if req.get('operation') != 'align-closeup':
        return False
    selected = policy(req)
    return selected is not None and check_release(selected['release']).get('completion_order') == 'complete_before_native_alignment'


def job_spec(cu, req, step, spec):
    """Only this new bounded operation enables the scheduler's hard allocation cap."""
    selected = policy(req)
    if selected is None or step not in STAGES:
        return spec
    release = check_release(selected['release'])
    if release['memory']['mode'] != 'bounded_fixed_budget':
        return spec
    budget = fixed_budget(release)
    if spec['resources'].get('mem_gb') != budget['mem_gb'] or spec['resources'].get('mem_mode') != 'manual':
        raise ValueError('Native fixed-budget job resources were not applied')
    scheduler_cap(cu, budget)
    return dict(spec, mem_cap=True)




def scheduler_cap(cu, budget):
    with urllib.request.urlopen(f'{cu.ORCH}/api/status', timeout=30) as response:
        memory = json.load(response)['memory']
    margin = memory.get('cap_margin')
    if (type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0 or
            memory.get('cap_kind') != 'hard' or budget['mem_gb']*(1+margin) > budget['mem_max_gb']):
        raise ValueError('Scheduler cannot enforce this native fixed-budget hard ceiling')
    return budget['mem_gb']*(1+margin)


def request_identity(frozen):
    """A new capability request cannot reuse an active historical stage chain."""
    selected = (frozen or {}).get(KEY)
    if selected is None:
        return None
    release = check_release(selected['release'])
    return dict(capability=selected['capability'], release_sha256=selected['release']['sha256'],
                engine_sha256=selected['engine']['sha256'], command=selected['command'],
                completion_order=release.get('completion_order'))


def capture(context, frozen):
    """Only explicit pinned context enables new requests; no mutable discovery."""
    selected = context.get(KEY)
    if selected is None:
        return None
    if not isinstance(selected, dict) or 'release' not in selected:
        raise ValueError('Native alignment context needs a SHA-pinned release record')
    release = check_release(selected['release'])
    if release.get('production_enabled') is not True or release['memory']['mode'] not in ('calibrated_model', 'bounded_fixed_budget'):
        raise ValueError('Pilot-only native capability cannot be captured by a new production request')
    if release['memory']['mode'] == 'bounded_fixed_budget':
        scope = release['scope']
        if (Path(context.get('layout', '')).resolve() != Path(scope['layout']).resolve() or
                Path(frozen.get('zarr', '')).resolve() != Path(scope['raw']).resolve()):
            raise ValueError('Native alignment release is outside this context/RAW scope')
        initial = (context.get('tools') or {}).get('ink_closeup')
        if not initial or Path(initial).resolve() != Path(release['engine']['path']).resolve():
            raise ValueError('Native initial completion engine differs from the pinned physical baseline')
    tool = frozen['tools']['fiber_closeup']
    if (tool['sha256'] != release['engine']['sha256'] or
            Path(tool['path']).resolve() != Path(release['engine']['path']).resolve()):
        raise ValueError('Native alignment release differs from the request frozen engine')
    return dict(schema=POLICY_SCHEMA, capability=CAPABILITY, command=release['command'],
                engine=deepcopy(tool), release=deepcopy(selected['release']))


def policy(req):
    record = (req.get('fiber') or {}).get(KEY)
    if record is None:
        return None
    if (record.get('schema') != POLICY_SCHEMA or record.get('capability') != CAPABILITY or
            record.get('command') not in COMMANDS):
        raise ValueError('Unknown frozen completed-alignment capability')
    release = check_release(record['release'])
    if release.get('production_enabled') is not True or release['memory']['mode'] not in ('calibrated_model', 'bounded_fixed_budget'):
        raise ValueError('Pilot-only native release cannot alter the frozen request stage path')
    if release['memory']['mode'] == 'bounded_fixed_budget' and req.get('sheet') != release['scope']['sheet']:
        raise ValueError('Native alignment request is outside its frozen sheet scope')
    frozen = req['fiber']['tools']['fiber_closeup']
    if (record['command'] != release['command'] or record['engine'] != frozen or
            record['engine']['sha256'] != release['engine']['sha256'] or
            Path(record['engine']['path']).resolve() != Path(release['engine']['path']).resolve()):
        raise ValueError('Frozen native alignment policy or command changed')
    return record


def prepare(cu, cid, req, summary, selected=None, *, field_selection=None, out=None):
    """Freeze a new attempt. Explicit `selected` also prepares an old-request candidate.

    Preparing an old request does not dispatch its old stage chain differently,
    install a recovery, modify its tools, or select a candidate for rendering.
    """
    selected = policy(req) if selected is None else deepcopy(selected)
    if selected is None:
        raise ValueError('Legacy request needs a separate explicit native candidate transaction')
    release = check_release(selected['release'])
    if (selected.get('schema') != POLICY_SCHEMA or selected.get('capability') != CAPABILITY or
            selected.get('command') != release['command'] or
            selected.get('engine', {}).get('sha256') != release['engine']['sha256'] or
            Path(selected.get('engine', {}).get('path', '')).resolve() != Path(release['engine']['path']).resolve()):
        raise ValueError('Candidate transaction command differs from its release')
    source = Path(summary['final_dir']) / summary['final_stem']
    original = R.bundle(source)
    final = cu.OUT / cid / 'fiber_final'
    folder = Path(out) if out is not None else final / 'native_alignment' / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    transaction = dict(schema=TRANSACTION_SCHEMA, id=cid, request=R.file_record(cu.cdir(cid)/'request.json'),
                       original=original, summary=deepcopy(summary), policy=deepcopy(selected),
                       source_record=R.file_record(final/'source.json'),
                       config=R.file_record(cu.squares_config(cid)),
                       candidate=str((folder/'candidate'/'aligned').resolve()))
    if field_selection is not None:
        R.verify_file(field_selection, 'Explicit candidate field selection')
        field = R.read(field_selection['path'])
        if field.get('source') != original or field.get('request_sha256') != transaction['request']['sha256']:
            raise ValueError('Explicit candidate field belongs to a different request or source')
        transaction['field_selection'] = deepcopy(field_selection)
    if release['memory']['mode'] == 'explicit_pilot':
        estimate = R.read(release['memory']['estimate']['path'])
        if (estimate.get('source') != original or
                estimate.get('field_selection') != transaction.get('field_selection')):
            raise ValueError('Explicit pilot estimate names a different source or field')
    path = folder/'transaction.json'
    write_new(path, transaction)
    return path, transaction


def verify_transaction(cu, cid, path):
    tx = R.read(path)
    if tx.get('schema') != TRANSACTION_SCHEMA or tx.get('id') != cid:
        raise ValueError('Native transaction belongs to a different close-up')
    R.verify_file(tx['request'], 'Immutable request')
    if Path(tx['request']['path']).resolve() != (cu.cdir(cid)/'request.json').resolve():
        raise ValueError('Native transaction names a different request file')
    R.verify_file(tx['source_record'], 'Preserved completed source selection')
    if (Path(tx['source_record']['path']).resolve() != (cu.OUT/cid/'fiber_final/source.json').resolve() or
            R.read(tx['source_record']['path']) != tx['summary'] or
            str((Path(tx['summary']['final_dir'])/tx['summary']['final_stem']).resolve()) != tx['original']['stem']):
        raise ValueError('Native transaction differs from the sticky completed source selection')
    R.verify_file(tx['config'], 'Frozen close-up configuration')
    release = check_release(tx['policy']['release'])
    if (tx['policy']['command'] != release['command'] or
            tx['policy']['engine']['sha256'] != release['engine']['sha256'] or
            Path(tx['policy']['engine']['path']).resolve() != Path(release['engine']['path']).resolve()):
        raise ValueError('Native transaction command changed')
    if release['memory']['mode'] == 'explicit_pilot':
        estimate = R.read(release['memory']['estimate']['path'])
        if estimate.get('source') != tx['original'] or estimate.get('field_selection') != tx.get('field_selection'):
            raise ValueError('Native pilot admission differs from the frozen transaction')
    if R.bundle(tx['original']['stem']) != tx['original']:
        raise ValueError('Preserved completed source changed')
    if (Path(tx['candidate']).resolve() == Path(tx['original']['stem']).resolve() or
            Path(tx['candidate']).resolve() != (Path(path).resolve().parent/'candidate/aligned')):
        raise ValueError('Native candidate must be a separate artifact')
    if release['memory']['mode'] == 'bounded_fixed_budget':
        scheduler_cap(cu, fixed_budget(release))
        budget_domain(release, tx['original']['stem'])
        cfg = R.read(tx['config']['path'])
        if Path(cfg.get('layout', '')).resolve() != Path(release['scope']['layout']).resolve():
            raise ValueError('Native completed source uses a different layout scope')
    return tx, release


def stage_receipt(path, transaction_path, files, **extra):
    write_new(path, dict(schema='closeup-native-alignment-stage-v1', transaction=R.file_record(transaction_path),
                         files=[R.file_record(p) for p in files], **extra))


def verify_receipt(path, transaction_path):
    item = R.read(path)
    if (item.get('schema') != 'closeup-native-alignment-stage-v1' or
            item.get('transaction') != R.file_record(transaction_path)):
        raise ValueError('Native stage receipt belongs to a different attempt')
    for record in item['files']:
        R.verify_file(record, 'Native stage artifact')
    return item


def verify_export(out, source):
    """Check the exporter accounted for every face, including tiny components."""
    from fiber_preservation import read_vmesh
    xyz, faces, _ = read_vmesh(source + '_surface.vmesh')
    index = R.read(out/'tifxyz_index.json')
    if (Path(index.get('source', '')).resolve() != Path(source + '_surface.vmesh').resolve() or
            index.get('combined_canvas') is not True or index.get('verts') != len(xyz) or
            index.get('faces') != len(faces) or not index.get('pieces') or
            sum(p.get('faces', -1) for p in index['pieces']) != len(faces)):
        raise ValueError('Native inference export did not account for every source face/component')
    return [out/'tifxyz_index.json', *[out/p['dir']/n for p in index['pieces']
                                     for n in ('meta.json', 'x.tif', 'y.tif', 'z.tif', 'mask.tif')]]


def verify_field(selection_record, tx, req, *, verifier=None):
    """Optional reuse belongs only to this process; all semantic checks rerun."""
    if verifier is None:
        return _verify_field(selection_record, tx, req)
    if not isinstance(verifier, E.StableReadVerifier):
        raise ValueError('Field verification reuse needs a process-local stable reader')
    with verifier.verification() as verify_file:
        return _verify_field(selection_record, tx, req, verify_file, verifier.observe)


def _verify_field(selection_record, tx, req, verify_file=R.verify_file, observe_path=None):
    """Verify full native-depth chunk availability, not measured fibre support.

    The coverage receipt is an explicit workflow envelope from a separately
    frozen full-face depth audit. It is NOT inference meta.json or a subsampled
    near_tifxyz selector. The producer proof is retained with the selection.
    """
    import fiber_field_identity as I
    from fiber_preservation import read_vmesh
    verify_file(selection_record, 'Frozen native field selection')
    selection = R.read(selection_record['path'])
    if (selection.get('schema') != FIELD_SCHEMA or selection.get('source') != tx['original'] or
            selection.get('request_sha256') != tx['request']['sha256']):
        raise ValueError('Native field selection belongs to a different request or completed source')
    root = Path(selection['field_root']).resolve()
    identity_record = selection['identity']
    verify_file(identity_record, 'Frozen inferred field identity')
    if Path(identity_record['path']).resolve() != root/I.IDENTITY_FILE:
        raise ValueError('Native field selection names a different identity')
    record = R.read(identity_record['path'])
    value = record.get('identity') or {}
    if (record.get('identity_sha256') != I.digest(value) or value.get('schema') != I.SCHEMA or
            value.get('checkpoint_sha256') != req['fiber']['checkpoint_sha256'] or
            (value.get('inference') or {}).get('encoding') != I.ENCODING):
        raise ValueError('Native field identity does not match the frozen model or encoding')
    if observe_path is not None:
        for relative in I.expected_metadata(value):
            observe_path(root/relative)
    mode, _ = I.inspect_field(root, value)
    if mode != 'resume' or not all((root/p).is_file() for p in I.expected_metadata(value)):
        raise ValueError('Inference needed: field metadata is incomplete')
    verify_file(selection['coverage'], 'Required native-depth coverage receipt')
    coverage = R.read(selection['coverage']['path'])
    xyz, faces, _ = read_vmesh(tx['original']['stem'] + '_surface.vmesh')
    keys = coverage.get('required_chunks') or []
    if (coverage.get('schema') != COVERAGE_SCHEMA or coverage.get('source') != tx['original'] or
            coverage.get('identity') != identity_record or coverage.get('complete') is not True or
            coverage.get('source_faces') != len(faces) or coverage.get('checked_faces') != len(faces) or
            coverage.get('depth_offsets') != list(range(-8, 9)) or not keys or
            len(set(keys)) != len(keys) or coverage.get('missing_chunks') != []):
        raise ValueError('Inference needed: required native-depth chunks are not fully verified')
    producer = E.domain(coverage['producer_proof'], tx, coverage, len(xyz), len(faces), verify_file)
    raw_binding = E.raw_equivalence(selection['raw_provenance'], tx, req, selection, coverage, producer, value,
                             verify_file, observe_path)
    expected = set()
    shape = value['raw']['shape']
    chunk = value['inference']['chunk']
    for key in keys:
        parts = key.split('/')
        if (len(parts) != 3 or not all(x.isdigit() for x in parts) or
                any(int(x) >= math.ceil(n/chunk) for x, n in zip(parts, shape))):
            raise ValueError('Required native-depth chunk key is invalid')
        expected.update(str((root/channel/'0'/key).resolve()) for channel in ('presence', 'nx', 'ny'))
    files = coverage.get('files') or []
    if {x['path'] for x in files} != expected or len(files) != len(expected):
        raise ValueError('Inference needed: required field channels are missing from the receipt')
    for item in files:
        if item.get('bytes') != chunk**3:
            raise ValueError('Inference needed: required field chunk has the wrong size')
        verify_file(item, 'Required inferred field chunk')
    return dict(field_root=str(root), identity=identity_record, identity_sha256=record['identity_sha256'],
                required_chunks=len(keys), chunks_verified=True,
                directional_support_measured=False, alignment_qualified=False,
                selection=selection_record, raw_provenance=raw_binding)


def verify_proposal(tx, candidate, field):
    """The alignment command may cut seams, but cannot add or reconstruct material."""
    proof = R.preservation(tx['original']['stem'], candidate)
    if (not proof['passed'] or proof['generated_vertices'] or proof['appended_faces'] or
            proof['candidate_faces'] != proof['source_faces']):
        raise ValueError('Native alignment proposal changed preserved source material')
    native = R.verify_native(candidate, R.PROOF_SCHEMA)
    if Path(native.get('surface_source', '')).resolve() != Path(tx['original']['stem']).resolve():
        raise ValueError('Native alignment report names a different completed source')
    measured = R.verify_fibers(candidate)
    if (measured['reference_kind'] != R.INFERRED_FIBER_REFERENCE or
            Path(measured['field_root']).resolve() != Path(field['field_root']).resolve() or
            R.file_record(str(candidate)+R.INFERENCE_IDENTITY_SUFFIX)['sha256'] != field['identity']['sha256']):
        raise ValueError('Native candidate used different physical evidence than its frozen transaction')
    return proof


def resource_plan(cu, cid, req, step, resources):
    """Called AFTER legacy auto-memory wrapping, leaving render untouched."""
    selected = policy(req)
    if selected is None or step not in STAGES:
        return resources
    release = check_release(selected['release'])
    base = cu.OUT/cid
    selection_path = base/'fiber_final/native_field_selection.json'
    summary_path = base/'fiber_final/source.json'
    if not summary_path.exists():
        summary_path = base/(cid+'_closeup_summary.json')
    size, faces, identity = 0, 0, 'pending'
    if summary_path.exists():
        summary = R.read(summary_path)
        mesh = Path(summary['final_dir'])/(summary['final_stem']+'_surface.vmesh')
        if mesh.is_file():
            size = mesh.stat().st_size
            from fiber_preservation import read_vmesh
            faces = len(read_vmesh(mesh)[1])
    if selection_path.exists():
        field = R.read(selection_path)
        identity = field['identity']['sha256'][:16]
    if identity == 'pending' and release.get('field_archive'):
        identity = 'archive-' + release['field_archive']['sha256'][:16]
    bucket = (1 << (size-1).bit_length()) if size else 'pending'
    key = (f'closeup:native-physical-v1:{step}:{selected["engine"]["sha256"][:16]}:mesh-{bucket}'
           f':component-upper-faces-{faces or "pending"}:field-{identity}')
    result = dict(resources, gpu='none', mem_mode='auto', mem_key=key)
    if release['memory']['mode'] == 'bounded_fixed_budget':
        budget = fixed_budget(release)
        if size:
            budget_domain(release, str(mesh)[:-len('_surface.vmesh')])
        result.update(mem_gb=budget['mem_gb'], mem_min_gb=budget['mem_gb'],
                      mem_max_gb=budget['mem_max_gb'], mem_mode='manual', threads=budget['threads'],
                      mem_key=key.replace('native-physical-v1:', 'native-physical-fixed-v1:', 1))
        return result
    if step == 'fiber_final_align':
        model = release['memory']
        calibration = R.read(model['calibration']['path'])
        # Until an exact component receipt is available, total faces are the
        # conservative largest-component upper bound; do not extrapolate a small
        # sparse-solver calibration to a much larger connected component.
        if size and (size > calibration['source_bytes_max'] or faces > calibration['largest_component_faces_max']):
            raise ValueError('Native source exceeds the measured memory domain; use a separate explicit pilot')
        claim = math.ceil(max(model['cold_start_gb'], size*model['bytes_per_mesh_byte']/2**30))
        ceiling = result.get('mem_max_gb', 0)
        if ceiling and claim > ceiling:
            raise ValueError('Native alignment memory model exceeds the configured cap; explicit rescheduling is needed')
        result['mem_gb'] = claim
    return result


def refresh_queued_alignment(cu, cid, req):
    jid = cu.state(cid).get('jobs', {}).get('fiber_final_align')
    if not jid:
        return
    with urllib.request.urlopen(f'{cu.ORCH}/api/jobs/{jid}', timeout=30) as response:
        job = json.load(response)
    job = job.get('job', job)
    if job.get('state') not in ('queued', 'held'):
        return
    if job.get('owner') != 'annotator' or job.get('argv', [])[-2:] != ['fiber_final_align', cid]:
        raise ValueError('Refusing to resize a native alignment owned by another request')
    plan = resource_plan(cu, cid, req, 'fiber_final_align', job['resources'])
    update = {k: plan[k] for k in ('mem_gb', 'mem_key')}
    request = urllib.request.Request(f'{cu.ORCH}/api/jobs/{jid}/memory', data=json.dumps(update).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=30) as response:
        changed = json.load(response)
    cu.write_json(cu.OUT/cid/'fiber_final/native_memory_update.json',
                  dict(job=jid, before=job['resources'], requested=update, response=changed))


def run(cu, cid, req, base, summary, step, command, *, transaction_path=None, field_verifier=None):
    import explore_fibers as F
    final = base/'fiber_final'
    active = final/'native_active.json'
    explicit = transaction_path is not None
    if explicit:
        path = Path(transaction_path)
        tx, _ = verify_transaction(cu, cid, path)
        if tx['summary'] != summary:
            raise ValueError('Explicit candidate transaction names a different completed source')
    elif step == 'fiber_final_seed':
        path, tx = prepare(cu, cid, req, summary)
        cu.write_json(active, R.file_record(path))
    else:
        pointer = R.read(active)
        R.verify_file(pointer, 'Active native transaction')
        path = Path(pointer['path'])
        tx, _ = verify_transaction(cu, cid, path)
        if tx['policy'] != policy(req):
            raise ValueError('Active native transaction has a different frozen policy')
    folder = path.parent
    try:
        tx, release = verify_transaction(cu, cid, path)
        if step == 'fiber_final_seed':
            out = folder/'input'
            command([F.tool(req['fiber'], 'tifxyz'), tx['original']['stem']+'_surface.vmesh', out,
                     '--prefix', 'seed', '--top', '0', '--min-area', '0', '--native-grid', '--canvas'], step)
            files = verify_export(out, tx['original']['stem'])
            verify_transaction(cu, cid, path)
            stage_receipt(folder/'seed.json', path, files)
            return 0
        verify_receipt(folder/'seed.json', path)
        if step == 'fiber_final_field':
            selection_path = Path(tx['field_selection']['path']) if explicit and tx.get('field_selection') else final/'native_field_selection.json'
            if not selection_path.is_file():
                if not explicit and release.get('field_archive'):
                    selection_path = E.select_archive(release['field_archive'], tx, req, folder/'field_selection')
                else:
                    raise ValueError('Inference needed: provide a frozen source-bound native field selection with complete depth chunks')
            field = verify_field(tx['field_selection'] if explicit and tx.get('field_selection') else R.file_record(selection_path),
                                 tx, req, verifier=field_verifier)
            write_new(folder/'field.json', field)
            if not explicit:
                refresh_queued_alignment(cu, cid, req)
            stage_receipt(folder/'field_receipt.json', path, [folder/'field.json'],
                          directional_support_measured=False, alignment_qualified=False)
            return 0
        verify_receipt(folder/'field_receipt.json', path)
        field = R.read(folder/'field.json')
        verify_field(field['selection'], tx, req, verifier=field_verifier)
        candidate = Path(tx['candidate'])
        if step == 'fiber_final_align':
            if candidate.parent.exists():
                raise ValueError('Native attempt already has candidate evidence; retry from fiber_final_seed to preserve it')
            cfg = R.read(tx['config']['path'])
            job = dict(id=candidate.name, out_dir=str(candidate.parent), surface_source=tx['original']['stem'],
                       raw=cfg['raw'], layout=cfg['layout'], axis=cfg['axis'], voxel_um=cfg['voxel_um'],
                       z_top_to_bottom=cfg['z_top_to_bottom'], seed_box=req['seed_box'], grow_px=0,
                       complete_gaps=False, seed_all_pieces=True, fiber_constraints=True,
                       fiber_volume=field['field_root'])
            write_new(folder/'native_job.json', job)
            command([tx['policy']['engine']['path'], folder/'native_job.json', tx['policy']['command']], step)
            verify_transaction(cu, cid, path)
            proof = verify_proposal(tx, candidate, field)
            write_new(folder/'preservation.json', proof)
            command([cu.PY, release['qualifier']['path'], '--cid', cid, '--source', tx['original']['stem'],
                     '--candidate', candidate, '--out', folder/'qualification',
                     '--appended-auditor', release['appended_auditor']['path'],
                     '--preservation-schema', R.PROOF_SCHEMA, '--config', cu.A.CONFIG], step)
            qualification = R.file_record(folder/'qualification/qualification.json')
            R.qualify(qualification, proof['original'], proof['candidate'], R.PROOF_SCHEMA)
            verify_proposal(tx, candidate, field)
            verify_transaction(cu, cid, path)
            stage_receipt(folder/'alignment.json', path, [folder/'preservation.json', Path(qualification['path'])],
                          candidate=proof['candidate'], preservation=R.file_record(folder/'preservation.json'),
                          qualification=qualification)
            return 0
        receipt = verify_receipt(folder/'alignment.json', path)
        if R.bundle(candidate) != receipt['candidate']:
            raise ValueError('Qualified native candidate changed before final selection')
        proof = verify_proposal(tx, candidate, field)
        if proof['candidate'] != receipt['candidate']:
            raise ValueError('Native final preservation proof failed')
        R.qualify(receipt['qualification'], proof['original'], proof['candidate'], R.PROOF_SCHEMA)
        measured = R.verify_final_fibers(candidate, candidate)
        write_new(folder/'final_fiber_alignment.json', measured)
        retained = dict(schema='closeup-retained-native-uv-v1', policy='retain_native_uv',
                        artifact=receipt['candidate'], geometry_transform='none', full_artifact_bytes_retained=True,
                        passed=True, source_preservation=receipt['preservation'])
        write_new(folder/'retained_native_uv.json', retained)
        verify_transaction(cu, cid, path)
        if explicit:
            stage_receipt(folder/'candidate_ready.json', path,
                          [folder/'retained_native_uv.json', folder/'final_fiber_alignment.json'],
                          candidate=receipt['candidate'], selected_for_render=False)
            return 0
        cu.set_state(cid, alignment_note=None)
        cu.write_json(base/(cid+'_closeup_summary.json'), dict(summary, final_dir=str(candidate.parent),
                      final_stem=candidate.name, post_completion_alignment=dict(
                          source=str(candidate), original_source=tx['original']['stem'], directory=str(folder),
                          target='qualified_native_fiber_cross', policy='retain_native_uv',
                          transaction=R.file_record(path), source_preservation=receipt['preservation'],
                          native_uv_preservation=R.file_record(folder/'retained_native_uv.json'),
                          measured_fiber_alignment=R.file_record(folder/'final_fiber_alignment.json'))))
        return 0
    except Exception as exc:
        failure = folder/(step + '_failure_' + uuid.uuid4().hex + '.json')
        write_new(failure, dict(stage=step, qualified=False, error=str(exc), transaction=R.file_record(path),
                                source_retained=tx['original'], candidate_evidence=tx['candidate'],
                                retry='fiber_final_seed creates a separate attempt; old evidence is retained'))
        raise


def retained_alignment(cu, cid, summary, *, field_verifier=None):
    """Read-only summary verification; a transaction or field file alone proves nothing."""
    alignment = summary.get('post_completion_alignment') or {}
    record = alignment.get('transaction')
    if not record:
        return None
    R.verify_file(record, 'Retained native transaction')
    path = Path(record['path'])
    tx, _ = verify_transaction(cu, cid, path)
    req = R.read(tx['request']['path'])
    if tx['policy'] != policy(req):
        raise ValueError('Retained native transaction differs from the request capability')
    for stage in ('seed.json', 'field_receipt.json', 'alignment.json'):
        receipt = verify_receipt(path.parent/stage, path)
    field = R.read(path.parent/'field.json')
    verify_field(field['selection'], tx, req, verifier=field_verifier)
    candidate = Path(tx['candidate'])
    proof = verify_proposal(tx, candidate, field)
    R.qualify(receipt['qualification'], proof['original'], proof['candidate'], R.PROOF_SCHEMA)
    if (R.bundle(candidate) != receipt['candidate'] or alignment.get('policy') != 'retain_native_uv' or
            alignment.get('target') != 'qualified_native_fiber_cross' or
            alignment.get('original_source') != tx['original']['stem'] or
            Path(alignment.get('directory', '')).resolve() != path.parent.resolve() or
            alignment.get('source_preservation') != receipt['preservation'] or
            (Path(summary.get('final_dir', ''))/summary.get('final_stem', '')).resolve() != candidate.resolve()):
        raise ValueError('Summary does not retain its qualified native candidate')
    for key in ('native_uv_preservation', 'measured_fiber_alignment'):
        R.verify_file(alignment[key], 'Retained native alignment evidence')
    retained = R.read(alignment['native_uv_preservation']['path'])
    expected = dict(schema='closeup-retained-native-uv-v1', policy='retain_native_uv',
                    artifact=receipt['candidate'], geometry_transform='none', full_artifact_bytes_retained=True,
                    passed=True, source_preservation=receipt['preservation'])
    if retained != expected:
        raise ValueError('Retained native UV receipt differs from the selected candidate')
    measured = R.verify_final_fibers(candidate, candidate)
    if R.read(alignment['measured_fiber_alignment']['path']) != measured:
        raise ValueError('Retained final physical-fiber audit changed')
    return dict(passed=True, policy='retain_native_uv', reference_kind=R.INFERRED_FIBER_REFERENCE,
                transaction=record, rms_degrees=measured['rms_degrees'],
                direction_faces=measured['direction_faces'], direction_area_fraction=measured['direction_area_fraction'])
