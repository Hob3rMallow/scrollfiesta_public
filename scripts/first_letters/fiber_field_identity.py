"""Pin the numerical meaning of a fibre field before publishing/reusing chunks.

Coverage selectors deliberately do not participate: a completed field may grow
to a larger box or a new surface. The raw store is an immutable volume: its
canonical path, directory file ID and Zarr metadata identify it; this does not
claim to hash every raw voxel. Concurrent writers must hold ``field_lock``.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess

from fiber_field_io import atomic_bytes

SCHEMA = 'vesuvius-fibre-field-identity-v1'
IDENTITY_FILE = 'inference_identity.json'
ENCODING = dict(presence='u8 = round(255 p)',
                nx='u8 = round(127 d_x + 128), d folded to d_z >= 0',
                ny='u8 = round(127 d_y + 128)',
                d_z='sqrt(max(0, 1 - d_x^2 - d_y^2))')
DECODE_CPU = 'lasagna estimate_normal on the cpu (numpy)'
DECODE_GPU = 'estimate_normal_t (the same ops in torch, on the gpu)'


class FieldIdentityError(RuntimeError):
    pass


def canonical_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_stamp(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def checkpoint_hash(source):
    """Hash and later load the SAME open checkpoint, with mutation detection."""
    before = file_stamp(os.fstat(source.fileno()))
    sha = hashlib.sha256()
    source.seek(0)
    while block := source.read(8 * 1024 * 1024):
        sha.update(block)
    verify_checkpoint(source, before)
    source.seek(0)
    return sha.hexdigest(), before


def verify_checkpoint(source, stamp):
    if file_stamp(os.fstat(source.fileno())) != stamp:
        raise FieldIdentityError('Checkpoint changed while reading; field was not initialized')


def runtime_identity(runtime, dependencies, versions):
    runtime = Path(runtime).resolve()
    roots = ('vesuvius/src/vesuvius', 'lasagna')
    files, blobs = [], {}
    for directory in roots:
        source_files = sorted((runtime / directory).rglob('*.py'))
        if not source_files:
            raise FieldIdentityError(f'No runtime Python sources under {runtime / directory}')
        for path in source_files:
            before = file_stamp(path.stat())
            data = path.read_bytes()
            if file_stamp(path.stat()) != before:
                raise FieldIdentityError(f'Runtime source changed while reading: {path}')
            key = path.relative_to(runtime).as_posix()
            files.append([key, hashlib.sha256(data).hexdigest()])
            # Git's Windows checkout may convert LF to CRLF. Python parses both
            # identically (universal newlines); keep exact-byte SHA256 above,
            # and accept only this known conversion when proving the Git blob.
            normalized = data.replace(b'\r\n', b'\n')
            blobs[key] = {hashlib.sha1(b'blob ' + str(len(value)).encode() + b'\0' + value).hexdigest()
                          for value in (data, normalized)}
    # Only claim a Git revision when ALL Python files, including untracked or
    # ignored files which could shadow an import, exactly match that revision.
    revision = None
    try:
        options = dict(capture_output=True, check=True, timeout=20)
        rev = subprocess.run(['git', '--no-optional-locks', '-C', str(runtime), 'rev-parse', 'HEAD'], **options).stdout.decode().strip()
        tree = subprocess.run(['git', '--no-optional-locks', '-C', str(runtime), 'ls-tree', '-rz', rev, '--', *roots], **options).stdout
        expected = {}
        for item in tree.split(b'\0'):
            if not item:
                continue
            header, name = item.split(b'\t', 1)
            if name.endswith(b'.py'):
                expected[name.decode('utf-8')] = header.split()[2].decode('ascii')
        if expected.keys() == blobs.keys() and all(sha in blobs[key] for key, sha in expected.items()):
            revision = rev
    except (OSError, subprocess.SubprocessError) as error:
        if (runtime / '.git').exists():
            raise FieldIdentityError(f'Runtime Git proof unavailable; retry before initializing/reusing a field: {error}') from error
    return dict(path=canonical_path(runtime), python_sha256=digest(files), python_files=len(files),
                verified_git_revision=revision,
                dependencies=canonical_path(dependencies) if dependencies else None,
                versions=versions)


def make_identity(cfg, checkpoint_sha, runtime, *, chunk, tile, margin, precision, decode):
    source = Path(cfg['zarr'])
    meta = json.loads((source / '.zarray').read_text(encoding='utf-8'))
    if (meta.get('zarr_format') != 2 or meta.get('chunks') != [chunk] * 3
            or meta.get('dtype') not in ('|u1', 'uint8') or meta.get('compressor') is not None
            or meta.get('filters') not in (None, []) or meta.get('order') != 'C'
            or meta.get('dimension_separator', '.') != '/' or meta.get('fill_value') != 0
            or len(meta.get('shape', [])) != 3
            or any(type(n) is not int or n <= 0 for n in meta['shape'])):
        raise FieldIdentityError('Raw volume must be uncompressed C-order uint8 Zarr v2 with / keys and zero fill')
    source_stat = source.stat()
    metadata = {'.zarray': meta}
    for name in ('.zattrs', '../.zattrs', '../.zgroup'):
        path = source / name
        if path.is_file():
            metadata[name] = json.loads(path.read_text(encoding='utf-8'))
    return dict(schema=SCHEMA, checkpoint_sha256=checkpoint_sha,
                raw=dict(path=canonical_path(source), directory_id=[source_stat.st_dev, source_stat.st_ino],
                         metadata_sha256=digest(metadata), shape=meta['shape']),
                runtime=runtime,
                inference=dict(algorithm='sd2-tile-zscore-v1', chunk=chunk, tile=tile, margin=margin,
                               normalization='present-voxel mean/std, std floor 1e-6, absent=0',
                               precision=precision, decode=decode, encoding=ENCODING))


def expected_metadata(identity):
    chunk = identity['inference']['chunk']
    za = dict(zarr_format=2, shape=identity['raw']['shape'], chunks=[chunk] * 3,
              dtype='|u1', compressor=None, fill_value=0, order='C', filters=None, dimension_separator='/')
    result = {'.zgroup': {'zarr_format': 2}}
    for name in ('presence', 'nx', 'ny'):
        result[f'{name}/.zgroup'] = {'zarr_format': 2}
        result[f'{name}/0/.zarray'] = za
    return result


def _read_json(path):
    def invalid_constant(value):
        raise ValueError(f'Invalid JSON constant {value}')
    try:
        return json.loads(path.read_text(encoding='utf-8'), parse_constant=invalid_constant)
    except (OSError, ValueError) as error:
        raise FieldIdentityError(f'Unreadable fibre provenance/metadata: {path}: {error}') from error


def _payload_files(out):
    for channel in ('presence', 'nx', 'ny'):
        level = out / channel / '0'
        if level.exists():
            for path in level.rglob('*'):
                if path.is_file() and path.name not in ('.zarray', '.zattrs'):
                    yield channel, path.relative_to(level), path


def _legacy_proof(out, identity):
    """Old metadata proves a field only if it completed one fresh, unmixed run.

    A reused legacy field may already contain chunks from another model. Its
    final metadata cannot prove those chunks: preserve it and refuse adoption.
    """
    path = out / 'meta.json'
    meta = _read_json(path)
    if not isinstance(meta, dict) or not isinstance(meta.get('config'), dict):
        raise FieldIdentityError('Legacy field has malformed completed provenance')
    cfg = meta.get('config', {})
    inference = identity['inference']
    runtime = identity['runtime']
    checks = {
        'checkpoint_sha256': identity['checkpoint_sha256'],
        'scan_shape_zyx': identity['raw']['shape'],
        'chunk': inference['chunk'], 'tile': inference['tile'], 'margin': inference['margin'],
        'encoding': inference['encoding'], 'precision': inference['precision'], 'decode': inference['decode'],
        'villa_commit': runtime['verified_git_revision'],
    }
    if not runtime['verified_git_revision'] or any(meta.get(key) != value for key, value in checks.items()):
        raise FieldIdentityError('Legacy field does not prove matching checkpoint/runtime/encoding/inference settings')
    if ('zarr' not in cfg or canonical_path(cfg['zarr']) != identity['raw']['path']
            or 'runtime' not in cfg or canonical_path(cfg['runtime']) != runtime['path']
            or (canonical_path(cfg['dependencies']) if cfg.get('dependencies') else None) != runtime['dependencies']):
        raise FieldIdentityError('Legacy field does not prove matching raw volume/runtime paths')
    completed_ns = path.stat().st_mtime_ns
    raw = Path(cfg['zarr'])
    for source_meta in (raw / '.zarray', raw / '.zattrs', raw.parent / '.zattrs'):
        if source_meta.exists() and source_meta.stat().st_mtime_ns > completed_ns:
            raise FieldIdentityError('Legacy raw metadata changed after completion; volume identity is unproven')
    if os.name == 'nt' and raw.stat().st_ctime_ns > completed_ns:
        raise FieldIdentityError('Legacy raw directory was replaced after completion; volume identity is unproven')
    inventories = {name: set() for name in ('presence', 'nx', 'ny')}
    for channel, key, payload in _payload_files(out):
        st = payload.stat()
        if (len(key.parts) != 3 or not all(part.isdigit() for part in key.parts)
                or st.st_size != inference['chunk'] ** 3 or st.st_mtime_ns > completed_ns):
            raise FieldIdentityError('Legacy field has incomplete, unexpected, or post-completion chunk writes')
        inventories[channel].add(key.as_posix())
    counts = [meta.get(name) for name in ('chunks_inferred_now', 'chunks_selected', 'chunks_empty')]
    if (any(type(n) is not int or n < 0 for n in counts)
            or counts[1] != counts[0] + counts[2]
            or len(inventories['presence']) != counts[0]
            or any(keys != inventories['presence'] for keys in inventories.values())):
        raise FieldIdentityError('Legacy field does not prove one complete fresh run; existing chunks are unverified')
    for name in expected_metadata(identity):
        metadata = out / name
        if not metadata.is_file() or metadata.stat().st_mtime_ns > completed_ns:
            raise FieldIdentityError('Legacy field has missing or post-completion Zarr metadata')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_field(out, identity):
    """Read-only check; must precede metadata changes AND complete-chunk skips."""
    out = Path(out)
    if identity.get('schema') != SCHEMA:
        raise FieldIdentityError('Unsupported requested fibre identity schema')
    path = out / IDENTITY_FILE
    mode, legacy_sha = 'new', None
    if path.exists():
        record = _read_json(path)
        stored = record.get('identity') if isinstance(record, dict) else None
        if (not isinstance(stored, dict) or stored.get('schema') != SCHEMA
                or record.get('identity_sha256') != digest(stored)):
            raise FieldIdentityError('Corrupt fibre identity; preserving existing output unchanged')
        if stored != identity:
            changed = [key for key in identity if stored.get(key) != identity[key]]
            raise FieldIdentityError(f'Incompatible fibre resume ({", ".join(changed)}); use a new output directory')
        mode = 'resume'
    elif next(_payload_files(out), None) is not None or (out / 'meta.json').exists():
        if not (out / 'meta.json').is_file():
            raise FieldIdentityError('Existing fibre chunks have no identity or completed provenance; use a new output directory')
        legacy_sha = _legacy_proof(out, identity)
        mode = 'legacy'
    for name, expected in expected_metadata(identity).items():
        path = out / name
        if path.exists() and _read_json(path) != expected:
            raise FieldIdentityError(f'Incompatible fibre Zarr metadata: {path}; preserving existing output unchanged')
    return mode, legacy_sha


def prepare_field(out, identity):
    """Validate the entire old field first, then bind identity before any chunks."""
    out = Path(out)
    mode, legacy_sha = inspect_field(out, identity)
    record = dict(identity=identity, identity_sha256=digest(identity))
    if legacy_sha:
        record['adopted_legacy_meta_sha256'] = legacy_sha
    out.mkdir(parents=True, exist_ok=True)
    if mode != 'resume':
        atomic_bytes(out / IDENTITY_FILE, canonical_json(record))
    for name, value in expected_metadata(identity).items():
        path = out / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_bytes(path, canonical_json(value))
    return record['identity_sha256']


@contextmanager
def field_lock(out):
    """Nonblocking OS lease; a crashed writer releases it without stale locks."""
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    path = out.with_name('.' + out.name + '.fibre-writer.lock')
    with path.open('a+b') as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise FieldIdentityError(f'Another fibre writer owns {out}; retry after it finishes') from error
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == 'nt':
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
