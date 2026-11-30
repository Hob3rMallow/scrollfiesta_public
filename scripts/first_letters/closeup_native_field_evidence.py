"""Read-only semantic verification of existing native-depth field evidence.

Only the already-used full-face coverage plan and private copied-RAW inference
provenance are supported. Unknown producer formats require explicit adapters.
Chunk availability is never directional support or an alignment certificate.
"""
from contextlib import contextmanager
import hashlib
import itertools
import math
import os
from pathlib import Path

import closeup_final_recovery as R
import fiber_field_identity as I

PLAN_SCHEMA = 'closeup-physical-field-coverage-plan-v1'
RAW_SCHEMA = 'closeup-copied-raw-field-binding-v1'
MANIFEST_SCHEMA = 'closeup-private-worker-inference-inputs-v1'
PREFLIGHT_SCHEMA = 'closeup-private-inference-input-preflight-v1'


class StableReadVerifier:
    """Optional process-local reuse of successful immutable-file reads.

    Every verification walk still validates all semantic metadata. Reuse is
    keyed by the expected byte hash and stable OS file identity/stat values;
    changed values force another full read. Nothing is loaded from a persisted
    cache. This detects ordinary concurrent edits, not an adversarial writer
    that changes a file in place and deliberately restores all timestamps.
    """
    def __init__(self):
        self._verified = {}
        self._walk = self._pending = None
        self.hashed_files = self.hashed_bytes = self.cache_hits = 0

    @staticmethod
    def _identity(stat):
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    @classmethod
    def _path_identity(cls, path):
        # This Windows Python exposes birth time in path.stat().st_ctime_ns
        # but actual change time in fstat().st_ctime_ns. Compare handle-derived
        # identities on both sides, including cache hits; no payload is read.
        with Path(path).open('rb') as stream:
            return cls._identity(os.fstat(stream.fileno()))

    def _hash_stream(self, stream):
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(data)
            self.hashed_bytes += len(data)
        return digest.hexdigest()

    def observe(self, path, *, exists=True):
        """Include derived metadata and explicitly absent halo inputs in the walk."""
        if self._walk is None:
            raise ValueError('Stable file observation requires a verification walk')
        path = Path(path).resolve()
        stat = self._path_identity(path) if path.exists() else None
        if (stat is not None) != exists:
            raise ValueError('Frozen field input presence changed: ' + str(path))
        if path in self._walk and self._walk[path] != stat:
            raise ValueError('Frozen field input changed during the verification walk: ' + str(path))
        self._walk[path] = stat

    def verify(self, record, label):
        if self._walk is None:
            raise ValueError('Stable file verification requires an explicit whole-read walk')
        path = Path(record['path']).resolve(strict=True)
        expected = (str(path), record['bytes'], record['sha256'])
        before = self._path_identity(path)
        if before[2] != record['bytes']:
            raise ValueError(label + ' size differs from its frozen record')
        previous = self._walk.get(path)
        if previous is not None and previous != before:
            raise ValueError(label + ' changed during the verification walk')
        # A missing OS file id cannot safely identify an unchanged file.
        cached = before[1] != 0 and self._verified.get(expected) == before
        if cached:
            self.cache_hits += 1
        else:
            with path.open('rb') as stream:
                opened = self._identity(os.fstat(stream.fileno()))
                if opened != before:
                    raise ValueError(label + ' changed before its frozen bytes were read')
                actual = self._hash_stream(stream)
                after = self._identity(os.fstat(stream.fileno()))
            if after != before or self._path_identity(path) != before:
                raise ValueError(label + ' changed while its frozen bytes were read')
            self.hashed_files += 1
            if actual != record['sha256']:
                raise ValueError(label + ' SHA256 differs from its frozen record')
        self._walk[path] = before
        self._pending[expected] = before

    @contextmanager
    def verification(self):
        if self._walk is not None:
            raise ValueError('Stable file verification walks cannot overlap')
        self._walk, self._pending = {}, {}
        try:
            yield self.verify
            for path, before in self._walk.items():
                after = self._path_identity(path) if path.exists() else None
                if after != before:
                    raise ValueError('Frozen field evidence changed during the whole verification walk: ' + str(path))
            self._verified.update(self._pending)
        except BaseException:
            self._verified.clear()
            raise
        finally:
            self._walk = self._pending = None


def keys(triplets):
    if (not isinstance(triplets, list) or not triplets or
            any(not isinstance(k, list) or len(k) != 3 or any(type(v) is not int or v < 0 for v in k) for k in triplets)):
        raise ValueError('Native-depth producer has invalid required chunk triplets')
    result = {'/'.join(map(str, k)) for k in triplets}
    if len(result) != len(triplets):
        raise ValueError('Native-depth producer has duplicate required chunk triplets')
    return result


def source_records(tx):
    wanted = {tx['original']['stem']+s for s in ('_surface.vmesh', '_surface_nrm.f32')}
    result = [x for x in tx['original']['files'] if x['path'] in wanted]
    if len(result) != 2:
        raise ValueError('Completed source has no exact mesh/normal identity')
    return sorted(result, key=lambda x:x['path'])


def domain(record, tx, coverage, nv, nf, verify_file=R.verify_file):
    verify_file(record, 'Full-face native-depth producer')
    plan = R.read(record['path'])
    if (plan.get('schema') != PLAN_SCHEMA or plan.get('id') != tx['id'] or
            plan.get('request') != tx['request'] or plan.get('source_record') != tx['source_record'] or
            plan.get('source') != tx['original']['stem'] or
            sorted(plan.get('source_files', []), key=lambda x:x['path']) != source_records(tx) or
            plan.get('vertices') != nv or plan.get('faces') != nf or
            plan.get('world_axes') != 'stored z,y,x; identical native sampler rounding' or
            plan.get('depth_offsets') != list(range(-8, 9)) or plan.get('out_of_scan_depth_samples') != 0):
        raise ValueError('Native-depth producer does not prove this exact complete source and sampling domain')
    if keys(plan.get('required_chunks')) != set(coverage['required_chunks']):
        raise ValueError('Required field keys differ from the full native-depth producer domain')
    return plan


def copied_raw(record, tx, req, selection, coverage, plan, identity, verify_file=R.verify_file, observe_path=None):
    """Bind original local RAW bytes to the distinct remote inference identity."""
    verify_file(record, 'Copied RAW field binding')
    binding = R.read(record['path'])
    if binding.get('schema') != RAW_SCHEMA:
        raise ValueError('Unsupported RAW equivalence proof schema')
    for name in ('manifest', 'config', 'preflight', 'field_metadata'):
        verify_file(binding[name], 'Copied RAW ' + name)
    manifest = R.read(binding['manifest']['path'])
    config = R.read(binding['config']['path'])
    preflight = R.read(binding['preflight']['path'])
    meta = R.read(binding['field_metadata']['path'])
    root = Path(selection['field_root']).resolve()
    if (Path(binding['preflight']['path']).resolve() != root/'input_run_verification.json' or
            Path(binding['field_metadata']['path']).resolve() != root/'meta.json'):
        raise ValueError('RAW proof belongs to a different inferred field output')
    required = set(coverage['required_chunks'])
    if (manifest.get('schema') != MANIFEST_SCHEMA or manifest.get('id') != tx['id'] or
            manifest.get('source_plan') != coverage['producer_proof'] or
            manifest.get('request') != tx['request'] or manifest.get('source_record') != tx['source_record'] or
            sorted(manifest.get('source_files', []), key=lambda x:x['path']) != source_records(tx) or
            keys(manifest.get('target_chunks')) != required or
            (manifest.get('coverage') or {}).get('physical_depth_chunks') != len(required) or
            manifest['coverage'].get('missing_physical_depth_chunks') != []):
        raise ValueError('Copied RAW manifest differs from the exact source/native-depth plan')
    if (preflight.get('schema') != PREFLIGHT_SCHEMA or preflight.get('passed') is not True or
            preflight.get('manifest_sha256') != binding['manifest']['sha256'] or
            preflight.get('config_sha256') != binding['config']['sha256'] or
            preflight.get('input_files') != len(manifest.get('files', [])) or
            preflight.get('selected_chunks') != len(required) or
            preflight.get('observed_depth_chunks') != len(required) or
            preflight.get('missing_observed_depth_chunks') != [] or
            identity['raw']['path'] != preflight.get('raw_path') or
            identity['raw']['path'] != config.get('zarr') or
            identity['raw']['directory_id'] != preflight.get('raw_directory_id') or
            identity['runtime'] != preflight.get('runtime') or
            config.get('runtime') != identity['runtime'].get('path') or
            config.get('dependencies') != identity['runtime'].get('dependencies') or
            config.get('checkpoint_sha256') != req['fiber']['checkpoint_sha256'] or
            config.get('checkpoint_sha256') != identity['checkpoint_sha256'] or
            meta.get('config') != config or meta.get('inference_identity_sha256') != I.digest(identity) or
            meta.get('scan_shape_zyx') != identity['raw']['shape'] or
            meta.get('chunks_selected') != len(required)):
        raise ValueError('Remote inference preflight/output does not bind the model, RAW and runtime identity')
    original = Path(req['fiber']['zarr']).resolve()
    if (Path((manifest.get('raw') or {}).get('original', '')).resolve() != original or
            Path((plan.get('raw') or {}).get('root', '')).resolve() != original or
            plan['raw'].get('shape') != identity['raw']['shape']):
        raise ValueError('Copied RAW proof is not from the request original volume')
    verify_file(plan['raw']['metadata'], 'Original source RAW metadata')
    if Path(plan['raw']['metadata']['path']).resolve() != original/'.zarray':
        raise ValueError('Native-depth plan RAW metadata names a different volume')
    payload = Path(binding['payload_root']).resolve()
    rows = manifest['files']
    if len({x['relative'] for x in rows}) != len(rows):
        raise ValueError('Copied RAW manifest has duplicate file identities')
    model = [x for x in rows if x['relative'] == 'model/checkpoint.pt']
    if len(model) != 1 or model[0]['sha256'] != identity['checkpoint_sha256']:
        raise ValueError('Copied inference model differs from the request checkpoint')
    present = set()
    for item in rows:
        relative = Path(item['relative'])
        if not item['relative'].startswith('raw.zarr/'):
            continue
        if '..' in relative.parts or relative.is_absolute():
            raise ValueError('Copied RAW manifest has an unsafe relative path')
        inside = relative.relative_to('raw.zarr')
        source = (original.parent/inside).resolve()
        if Path(item.get('original_source', '')).resolve() != source:
            raise ValueError('Copied RAW chunk names a different original source')
        copied = (payload/relative).resolve()
        for path in (source, copied):
            verify_file(dict(path=str(path), bytes=item['bytes'], sha256=item['sha256']), 'Copied original RAW bytes')
        if len(inside.parts) == 4 and inside.parts[0] == '0' and all(x.isdigit() for x in inside.parts[1:]):
            if item['bytes'] != identity['inference']['chunk']**3:
                raise ValueError('Copied RAW chunk has an unexpected size')
            present.add('/'.join(inside.parts[1:]))
        elif inside.as_posix() not in ('0/.zarray', '0/.zattrs', '.zattrs', '.zgroup'):
            raise ValueError('Copied RAW manifest contains an unexpected RAW payload')
    inference = identity['inference']
    chunk, margin, tile = (inference.get(k) for k in ('chunk', 'margin', 'tile'))
    if (type(chunk) is not int or chunk <= 0 or type(margin) is not int or not 0 <= margin < chunk or
            tile != chunk+2*margin):
        raise ValueError('Unsupported copied-RAW inference halo convention')
    radius = math.ceil(margin/chunk)
    grid = [math.ceil(n/chunk) for n in identity['raw']['shape']]
    halo = set()
    for key in required:
        center = list(map(int, key.split('/')))
        for p in itertools.product(*(range(max(0, v-radius), min(n, v+radius+1)) for v,n in zip(center,grid))):
            halo.add('/'.join(map(str,p)))
    absent_triplets = manifest['raw'].get('absent_halo_keys')
    absent = keys(absent_triplets) if absent_triplets else set()
    planned_absent = keys(plan['raw'].get('missing_halo')) if plan['raw'].get('missing_halo') else set()
    if (present & absent or present | absent != halo or absent != planned_absent or
            manifest['raw'].get('halo_chunks') != len(halo) or plan['raw'].get('halo_chunks') != len(halo)):
        raise ValueError('Copied RAW present/absent inputs do not account for the full inference halo')
    for key in absent:
        if observe_path is not None:
            observe_path(original/key, exists=False)
            observe_path(payload/'raw.zarr/0'/key, exists=False)
        if (original/key).exists() or (payload/'raw.zarr/0'/key).exists():
            raise ValueError('A RAW input recorded absent is now present')
    raw_copy = payload/'raw.zarr/0'
    metadata = {'.zarray': R.read(raw_copy/'.zarray')}
    for relative in ('.zattrs', '../.zattrs', '../.zgroup'):
        if (raw_copy/relative).is_file():
            metadata[relative] = R.read(raw_copy/relative)
    if (I.digest(metadata) != identity['raw']['metadata_sha256'] or
            metadata['.zarray'].get('shape') != identity['raw']['shape']):
        raise ValueError('Copied RAW metadata differs from the numerical inference identity')
    return dict(raw_equivalence_verified=True, original=str(original),
                inference_raw_path=identity['raw']['path'], inference_directory_id=identity['raw']['directory_id'],
                raw_chunks=len(present), absent_halo_chunks=len(absent), halo_chunks=len(halo))


ARCHIVE_SCHEMA = 'closeup-source-bound-field-archive-v1'
ARCHIVE_RAW_SCHEMA = 'closeup-archived-raw-subset-binding-v1'


def archive_metadata(record, verify_file=R.verify_file):
    """Verify the archived producer/identity closure without reading bulk chunks."""
    verify_file(record, 'Native field archive')
    archive = R.read(record['path'])
    if archive.get('schema') != ARCHIVE_SCHEMA or not archive.get('scope'):
        raise ValueError('Unsupported native field archive')
    verify_file(archive['selection'], 'Archived source-bound field selection')
    selection = R.read(archive['selection']['path'])
    if selection.get('schema') != 'closeup-native-field-selection-v1':
        raise ValueError('Invalid archived field selection')
    for key in ('identity', 'coverage', 'raw_provenance'):
        verify_file(selection[key], 'Archived field '+key)
    coverage = R.read(selection['coverage']['path'])
    verify_file(coverage['producer_proof'], 'Archived complete-source producer')
    producer = R.read(coverage['producer_proof']['path'])
    for key in ('request', 'source_record'):
        verify_file(producer[key], 'Archived '+key)
    request = R.read(producer['request']['path'])
    tx = dict(id=producer['id'], request=producer['request'], source_record=producer['source_record'],
              original=selection['source'])
    if (selection.get('request_sha256') != tx['request']['sha256'] or
            coverage.get('schema') != 'closeup-required-native-depth-chunks-v1' or
            coverage.get('source') != selection['source'] or coverage.get('identity') != selection['identity'] or
            coverage.get('complete') is not True or coverage.get('missing_chunks') != [] or
            coverage.get('source_faces') != producer['faces'] or coverage.get('checked_faces') != producer['faces'] or
            coverage.get('depth_offsets') != list(range(-8, 9)) or
            len(set(coverage.get('required_chunks', []))) != len(coverage.get('required_chunks', []))):
        raise ValueError('Archive has no exact complete-source coverage envelope')
    domain(coverage['producer_proof'], tx, coverage, producer['vertices'], producer['faces'], verify_file)
    root = Path(selection['field_root']).resolve()
    identity = R.read(selection['identity']['path'])
    value = identity.get('identity')
    if (Path(selection['identity']['path']).resolve() != root/I.IDENTITY_FILE or
            not isinstance(value, dict) or value.get('schema') != I.SCHEMA or
            identity.get('identity_sha256') != I.digest(value) or value.get('inference', {}).get('encoding') != I.ENCODING or
            value.get('checkpoint_sha256') != request['fiber']['checkpoint_sha256'] or
            Path(archive['scope']['raw']).resolve() != Path(request['fiber']['zarr']).resolve() or
            archive['scope']['sheet'] != request['sheet']):
        raise ValueError('Archived field identity/model/RAW scope differs')
    expected = {str((root/channel/'0'/key).resolve()) for channel in ('presence', 'nx', 'ny')
                for key in coverage['required_chunks']}
    files = coverage.get('files') or []
    if (len(files) != len(expected) or {x['path'] for x in files} != expected or
            any(x.get('bytes') != value['inference']['chunk']**3 for x in files)):
        raise ValueError('Archive lacks exact field-channel byte pins')
    return archive, selection, coverage, producer, tx, request, value


def digest(value):
    # Same canonical record digest as the orchestration envelope.
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def chunk_halo(required, identity):
    inf = identity['inference']
    chunk, margin = inf['chunk'], inf['margin']
    if (type(chunk) is not int or chunk <= 0 or type(margin) is not int or not 0 <= margin < chunk or
            inf['tile'] != chunk+2*margin):
        raise ValueError('Unsupported archived inference halo convention')
    grid = [math.ceil(n/chunk) for n in identity['raw']['shape']]
    radius = math.ceil(margin/chunk)
    return {'/'.join(map(str, p)) for key in required for p in itertools.product(*(
        range(max(0, v-radius), min(n, v+radius+1)) for v, n in zip(map(int, key.split('/')), grid)))}


def raw_equivalence(record, tx, req, selection, coverage, plan, identity,
                    verify_file=R.verify_file, observe_path=None):
    verify_file(record, 'Source RAW equivalence')
    binding = R.read(record['path'])
    if binding.get('schema') == RAW_SCHEMA:
        return copied_raw(record, tx, req, selection, coverage, plan, identity, verify_file, observe_path)
    if binding.get('schema') != ARCHIVE_RAW_SCHEMA or binding.get('archive') != selection.get('archive'):
        raise ValueError('Unsupported RAW equivalence proof schema')
    archive, old_selection, old_coverage, old_plan, old_tx, old_req, old_identity = archive_metadata(binding['archive'], verify_file)
    required = set(coverage['required_chunks'])
    if (not required <= set(old_coverage['required_chunks']) or identity != old_identity or
            selection['field_root'] != old_selection['field_root'] or selection['identity'] != old_selection['identity'] or
            req.get('sheet') != archive['scope']['sheet'] or
            Path(req['fiber']['zarr']).resolve() != Path(archive['scope']['raw']).resolve() or
            req['fiber']['checkpoint_sha256'] != old_req['fiber']['checkpoint_sha256'] or
            Path(plan['raw']['root']).resolve() != Path(req['fiber']['zarr']).resolve() or
            plan['raw']['metadata'] != old_plan['raw']['metadata'] or plan['raw']['shape'] != identity['raw']['shape']):
        raise ValueError('Inference needed: archive is outside this source/RAW/model/chunk domain')
    halo = chunk_halo(required, identity)
    absent = keys(old_plan['raw']['missing_halo']) if old_plan['raw']['missing_halo'] else set()
    current_absent = keys(plan['raw']['missing_halo']) if plan['raw']['missing_halo'] else set()
    if current_absent != absent & halo or plan['raw']['halo_chunks'] != len(halo):
        raise ValueError('Current native-depth RAW halo differs from the archived inference inputs')
    old_binding = R.read(old_selection['raw_provenance']['path'])
    original = Path(old_req['fiber']['zarr']).resolve()
    copied = Path(old_binding['payload_root']).resolve()/'raw.zarr/0'
    skipped = set()

    def selected_read(item, label):
        # Re-run the complete archive's semantic proof. Only unrelated RAW chunk
        # payloads are outside this invocation's byte readset; metadata and every
        # selected halo chunk (original AND copied) remain byte-verified.
        if label == 'Copied original RAW bytes':
            path = Path(item['path']).resolve()
            for base in (original, copied):
                try:
                    parts = path.relative_to(base).parts
                except ValueError:
                    continue
                if len(parts) == 3 and all(x.isdigit() for x in parts) and '/'.join(parts) not in halo:
                    skipped.add(str(path))
                    return
        return verify_file(item, label)

    result = copied_raw(old_selection['raw_provenance'], old_tx, old_req, old_selection, old_coverage,
                        old_plan, old_identity, selected_read, observe_path)
    result.update(verification_scope='selected_required_chunks_and_inference_RAW_halo',
                  archived_total_halo_chunks=result['halo_chunks'], halo_chunks=len(halo),
                  raw_chunks=len(halo-absent), absent_halo_chunks=len(halo & absent),
                  unrelated_raw_payload_paths_not_read=len(skipped), archive=binding['archive'])
    return result


def derive_depth_plan(tx, req, identity, prior=None):
    """Bounded read-only native-sampler inventory; this does not generate geometry."""
    import numpy as np
    from fiber_preservation import read_vmesh
    records = source_records(tx)
    for item in records:
        R.verify_file(item, 'Current source for field inventory')
    raw = Path(req['fiber']['zarr']).resolve()
    metadata = R.file_record(raw/'.zarray')
    shape = R.read(metadata['path'])['shape']
    if shape != identity['raw']['shape']:
        raise ValueError('Inference needed: request RAW shape differs from the archived field')
    xyz, faces, _ = read_vmesh(tx['original']['stem']+'_surface.vmesh')
    reused = (prior is not None and sorted(prior['source_files'], key=lambda x:x['path']) == records and
              prior['vertices'] == len(xyz) and prior['faces'] == len(faces) and
              prior['raw']['metadata'] == metadata and prior['depth_offsets'] == list(range(-8, 9)) and
              prior['world_axes'] == 'stored z,y,x; identical native sampler rounding' and
              prior['out_of_scan_depth_samples'] == 0)
    if reused:
        required = keys(prior['required_chunks'])
        outside = 0
    else:
        normals = np.memmap(tx['original']['stem']+'_surface_nrm.f32', '<f4', mode='r', shape=xyz.shape)
        required, outside = set(), 0
        chunk = identity['inference']['chunk']
        for first in range(0, len(faces), 65536):
            f = faces[first:first+65536]
            if np.any(f < 0) or np.any(f >= len(xyz)):
                raise ValueError('Invalid source face index in native-depth inventory')
            points = np.asarray(xyz[f], dtype='f8')
            center = points.mean(1)
            direction = np.asarray(normals[f], dtype='f8').sum(1)
            length = np.linalg.norm(direction, axis=1)
            bad = length <= 1e-12
            direction[bad] = np.cross(points[bad, 1]-points[bad, 0], points[bad, 2]-points[bad, 0])
            length = np.linalg.norm(direction, axis=1)
            if not np.all(np.isfinite(length) & (length > 1e-12)) or not np.isfinite(points).all():
                raise ValueError('Invalid source sampling geometry/normal')
            direction /= length[:, None]
            for offset in range(-8, 9):
                indices = np.floor(center+offset*direction+.5).astype('i8')
                inside = np.all((indices >= 0) & (indices < shape), axis=1)
                outside += int(np.count_nonzero(~inside))
                required.update('/'.join(map(str, k)) for k in np.unique(indices[inside]//chunk, axis=0))
            if first//65536 % 32 == 0:
                print(f'[native field inventory] {min(first+65536,len(faces))}/{len(faces)} faces', flush=True)
    halo = chunk_halo(required, identity)
    missing = sorted(k for k in halo if not (raw/k).is_file())
    for item in records:
        R.verify_file(item, 'Source unchanged after field inventory')
    return dict(schema=PLAN_SCHEMA, id=tx['id'], request=tx['request'], source_record=tx['source_record'],
                source=tx['original']['stem'], source_files=records, vertices=len(xyz), faces=len(faces),
                world_axes='stored z,y,x; identical native sampler rounding', depth_offsets=list(range(-8, 9)),
                out_of_scan_depth_samples=outside,
                required_chunks=[list(map(int, k.split('/'))) for k in sorted(required)],
                raw=dict(root=str(raw), metadata=metadata, shape=shape, halo_chunks=len(halo),
                         missing_halo=[list(map(int, k.split('/'))) for k in missing]),
                producer='exact-source-native-depth-inventory-v1', exact_prior_domain_reused=bool(reused),
                certification='Required-domain inventory only; no directional support or alignment qualification')


def select_archive(record, tx, req, folder):
    """Make a new source-bound selection; missing coverage is an explicit refusal."""
    import json
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        path = folder/name
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        return R.file_record(path)

    archive, selection, coverage, prior, _, old_req, identity = archive_metadata(record)
    if (req.get('sheet') != archive['scope']['sheet'] or
            Path(req['fiber']['zarr']).resolve() != Path(archive['scope']['raw']).resolve() or
            req['fiber']['checkpoint_sha256'] != old_req['fiber']['checkpoint_sha256']):
        write('inference_needed.json', dict(reason='archive RAW/model/sheet scope mismatch', source=tx['original']))
        raise ValueError('Inference needed: request is outside the frozen field archive scope')
    plan = derive_depth_plan(tx, req, identity, prior)
    plan_record = write('source_depth_plan.json', plan)
    required = keys(plan['required_chunks'])
    missing = sorted(required-set(coverage['required_chunks']))
    if missing or plan['out_of_scan_depth_samples']:
        write('inference_needed.json', dict(source=tx['original'], producer_proof=plan_record, missing=missing,
              out_of_scan_depth_samples=plan['out_of_scan_depth_samples']))
        raise ValueError('Inference needed: frozen archive does not cover this complete native-depth domain')
    root = Path(selection['field_root']).resolve()
    wanted = {str((root/channel/'0'/key).resolve()) for channel in ('presence', 'nx', 'ny') for key in required}
    proof = write('required_depth_chunks.json', dict(schema='closeup-required-native-depth-chunks-v1',
        source=tx['original'], identity=selection['identity'], source_faces=plan['faces'], checked_faces=plan['faces'],
        depth_offsets=list(range(-8, 9)), complete=True, missing_chunks=[], required_chunks=sorted(required),
        files=[x for x in coverage['files'] if x['path'] in wanted], producer_proof=plan_record))
    raw = write('archived_raw_binding.json', dict(schema=ARCHIVE_RAW_SCHEMA, archive=record))
    result = dict(selection, source=tx['original'], request_sha256=tx['request']['sha256'],
                  coverage=proof, raw_provenance=raw, archive=record)
    return Path(write('native_field_selection.json', result)['path'])
