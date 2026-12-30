"""Seed a close-up from the mesh that actually produced its displayed surface.

Growth exports render source + fill + growth, while the legacy layout/pool contains
only source charts. Keep the pool, but crop the rendered mesh into a request-local
native layout before fitting. XYZ, double UVs, faces and chart ownership stay exact.
No full-volume mesh is loaded, rewritten, or substituted during a resumed request.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HEADER = struct.Struct('<8sIIIIQQQQQ')
INDEX_HEADER = struct.Struct('<8sQQQQ')
INDEX_BLOCK = 256
CACHE_ROOT = ROOT / 'output/closeup_seed_indexes'


def engine():
    sys.path.insert(0, str(ROOT/'scripts'))
    import engine_audit
    return engine_audit.resolve('closeup_seed')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def stamp(path):
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


def header(path):
    with Path(path).open('rb') as stream:
        data = stream.read(HEADER.size)
    if len(data) != HEADER.size:
        raise ValueError(f'Truncated native mesh: {path}')
    magic, version, endian, flags, size, nv, nf, vo, uo, fo = HEADER.unpack(data)
    uvsize = 16 if flags & 2 else 8
    # VESMESH2, a render past 2^31 vertices: the same header with version 2, flag 4 and 64-bit faces (24 bytes a
    # face), nv up to 2^40 (mesh_bin.h of the closeup_seed recipe). Every VESMESH1 check is as before.
    wide = magic == b'VESMESH2'
    if (magic not in (b'VESMESH1', b'VESMESH2') or version != (2 if wide else 1) or endian != 0x01020304 or size != 64
            or (flags & ~4) not in (1, 3) or bool(flags & 4) != wide or vo != 64 or uo != vo + nv*12
            or fo != uo + nv*uvsize or Path(path).stat().st_size != fo + nf*(24 if wide else 12)
            or nv > (2**40 if wide else 2**31 - 1)):
        raise ValueError(f'Invalid UV mesh: {path}')
    return dict(nv=nv, nf=nf, vo=vo, uo=uo, fo=fo, flags=flags)


def ensure_index(mesh, *, mesh_stamp=None, builder=None):
    """Publish one native centroid index per frozen mesh generation, shared with older crops."""
    mesh_name = str(mesh)
    binding = stamp(mesh)
    if mesh_stamp is not None and binding != mesh_stamp:
        raise ValueError(f'Rendered close-up source changed: {mesh}')
    key = hashlib.sha256(json.dumps(['native-centroid-bounds-v1', mesh_name, binding]).encode()).hexdigest()
    cache = CACHE_ROOT / (key+'.idx')
    if cache.is_dir():  # Older simultaneous builds could leave a directory at the cache pathname.
        cache = cache / 'bounds.idx'
    h = header(mesh)
    expected = INDEX_HEADER.pack(b'VCSIDX01', h['nv'], h['nf'], binding[0], INDEX_BLOCK)
    length = INDEX_HEADER.size + 32*((h['nf']+INDEX_BLOCK-1)//INDEX_BLOCK)

    def complete(path):
        try:
            with path.open('rb') as stream:
                return stream.read(INDEX_HEADER.size) == expected and os.fstat(stream.fileno()).st_size == length
        except FileNotFoundError:
            return False

    if complete(cache):
        return cache
    sys.path.insert(0, str(ROOT/'scripts'))
    import engine_audit
    from ink.workspace_lock import locked
    print(f'[orch] status Waiting for shared close-up index for {mesh}', flush=True)
    with locked(cache.with_suffix('.lock'), timeout=None):
        if stamp(mesh) != binding:
            raise ValueError(f'Rendered close-up source changed: {mesh}')
        if complete(cache):
            return cache
        if builder is None:
            # Old take-in specs predate this machine cache. Its VCSIDX01 writer
            # can be supplied independently of all frozen geometry/seed engines.
            spec, pins = engine_audit.run_spec_engines()
            pinned_spec = spec if pins and 'closeup_seed_index' in pins else False
            builder = engine_audit.resolve('closeup_seed_index', run_spec=pinned_spec)
        executable = ROOT / builder['path']
        with executable.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != builder['sha256']:
                raise ValueError(f'Close-up index builder changed: {executable}')
        pending = cache.with_suffix('.pending.idx')
        try:
            print(f'[orch] status Building close-up index for {h["nf"]:,} faces', flush=True)
            subprocess.run([str(executable), mesh_name, str(pending)], check=True)
            if stamp(mesh) != binding or not complete(pending):
                raise ValueError(f'Incomplete close-up index or changed source: {mesh}')
            os.replace(pending, cache)
        finally:
            pending.unlink(missing_ok=True)
    return cache


def review_index(mesh, builder=None):
    """Only the filled mesh selected for rendering uses the rendered-seed index."""
    if mesh and Path(mesh).name == 'stage6_filled.vmesh':
        return ensure_index((ROOT / mesh).resolve(), builder=builder)
    return None


@contextmanager
def mapped(path, dtype, offset, shape):
    import numpy as np
    array = np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape)
    try:
        yield array
    finally:
        array._mmap.close()


def freeze(layout, region):
    """Use render receipts, not the presence of a newer sibling filled mesh.

    Old source-only sheets and explicit repair/import requests keep their original
    input. The caller stores this manifest in the new request's frozen config.
    """
    layout = (ROOT / layout).resolve()
    report_path = region.get('layers_report')
    if not report_path:
        return None
    report_path = (ROOT / report_path).resolve()
    report = read(report_path)
    ledgers = [b['ledger'] for b in source_blocks(report) if b.get('ledger')]
    if not ledgers and report.get('ledger'):
        ledgers = [report['ledger']]
    paths = [(ROOT / p).resolve() for p in dict.fromkeys(ledgers)]
    receipts = [read(p) for p in paths]
    meshes = {(ROOT / r['mesh']).resolve() for r in receipts if r.get('mesh')}
    if not meshes:
        return None
    if len(meshes) != 1:
        raise ValueError('Close-up render receipts name different source meshes')
    mesh = meshes.pop()
    # Only this native export appends fill and growth. Other input contracts stay
    # on their existing path; merely finding stage6_filled beside them is not proof.
    if mesh.name != 'stage6_filled.vmesh':
        return None
    index = layout / 'sheet_index.json'
    files = [mesh, index, report_path, *paths]
    h = header(mesh)
    selected = display_selection(mesh, h)
    if selected:
        parts = [selected['part']]
        files.extend(selected['files'])
    else:
        parts, at, faces = [], 0, 0
        for name in ('repaired', 'fill', 'grow'):
            part = mesh.parent / f'stage6_{name}.vmesh'
            chart = mesh.parent / f'stage6_{name}_chart.i32'
            if not part.exists():
                if name == 'repaired' or (chart.exists() and chart.stat().st_size):
                    raise ValueError(f'Missing rendered-mesh component: {part}')
                continue
            hp = header(part)
            if chart.stat().st_size != hp['nv']*4:
                raise ValueError(f'Chart ownership length disagrees with {part}')
            parts.append(dict(kind=name, chart=str(chart), start=at, stop=at+hp['nv'], faces=hp['nf']))
            at += hp['nv']; faces += hp['nf']
            files.extend((part, chart))
        if (at, faces) != (h['nv'], h['nf']):
            raise ValueError('Rendered source/fill/growth counts disagree; refusing a partial seed')
    ribbon = next((p/'ribbon_layout.json' for p in (layout, layout.parent)
                   if (p/'ribbon_layout.json').is_file()), None)
    if ribbon:
        files.append(ribbon)
    files = [p for p in files if p != report_path]
    return dict(schema='closeup-rendered-seed-v1', mesh=str(mesh), index=str(index), seed_engine=engine(),
                parts=parts, ribbon=str(ribbon) if ribbon else None,
                files={str(p): stamp(p) for p in files},
                report=dict(path=str(report_path), geometry_schema='source-blocks-v2',
                            geometry_sha256=report_geometry_sha256(report),
                            minimum_shape_hw=source_shape(receipts)))


def display_selection(mesh, h):
    """The final display selection of a grown review (sheet_assemble --display-select-case, 2026-10-26).

    The cut drops whole regions under the minimum and compacts what it keeps, so its render mesh is no longer
    source + fill + growth end to end; a lean cut review (the 250k take-ins, 2026-10-27) keeps only the uncut
    stage6_repaired.vmesh beside it. The cut's own stage6_filled_chart.i32 labels every kept vertex with its chart,
    so the whole render mesh is one part. Only that native case writes display_select.json, and its receipt must
    describe this exact mesh. 2026-10-28: both PHerc0358 c32bk2gjd2r1 close-ups died in fiber_seed without this.
    """
    receipt = mesh.parent / 'display_select.json'
    if not receipt.is_file():
        return None
    selection = read(receipt)
    if selection.get('schema') != 'native-display-select-v1' or selection.get('selection_applied') is not True:
        raise ValueError(f'Unknown display selection beside the rendered mesh: {receipt}')
    if (selection.get('vertices_out'), selection.get('faces_out')) != (h['nv'], h['nf']):
        raise ValueError('Display selection receipt disagrees with the rendered mesh; refusing a partial seed')
    chart = mesh.parent / 'stage6_filled_chart.i32'
    if not chart.is_file() or chart.stat().st_size != h['nv']*4:
        raise ValueError(f'Chart ownership length disagrees with {mesh}')
    return dict(part=dict(kind='display_selection', chart=str(chart), start=0, stop=h['nv'], faces=h['nf']),
                files=[chart, receipt])


# Staging a close-up rewrites this shared report, adds a block and enlarges its canvas. None of that changes the
# original source. Pin its grid frame, depth, volume and original block placement/receipts, not canvas allocation.
# The version also lets already-frozen requests prove their older hash without adopting a new source silently.
REPORT_GEOMETRY_KEYS = ('schema', 'renderer', 'grid', 'depth', 'step_vox', 'offset_vox', 'zarr', 'blocks_from', 'ledger')


def source_blocks(report):
    return [b for b in report.get('blocks', [])
            if not str(b.get('k', '')).startswith('cu:') and not b.get('closeup')]


def source_shape(receipts):
    shapes = [r.get('window', {}).get('full_sheet_shape_hw', [0, 0]) for r in receipts]
    return [max((int(s[k]) for s in shapes), default=0) for k in (0, 1)]


def report_geometry_sha256(report):
    """Original block geometry, independent of append-only canvas allocation.

    Both canvas dimensions can grow during another close-up's staging. The
    original ledgers pin their source dimensions; grid origin/step and original
    block placement remain part of this identity.
    """
    fixed = {k: report.get(k) for k in REPORT_GEOMETRY_KEYS}
    if isinstance(fixed.get('grid'), dict):
        fixed['grid'] = {k:v for k,v in fixed['grid'].items() if k != 'shape_hw'}
    fixed['source_blocks'] = [{k:b.get(k) for k in ('k','col0','col1','ledger')} for b in source_blocks(report)]
    return hashlib.sha256(json.dumps(fixed, sort_keys=True, default=str).encode()).hexdigest()


def legacy_report_matches(source, report, expected):
    """Prove an old hash from the pinned prefix, rather than refreshing it.

    The first hash included every ledger; the next excluded close-up ledgers but
    still included the mutable canvas shape. Reconstruct those exact inputs
    from unchanged pinned receipts. A changed grid, missing original block or
    new original source cannot acquire the old hash this way.
    """
    pinned = {str(Path(p).resolve()) for p in source['files']}
    blocks, receipts = [], []
    for block in report.get('blocks', []):
        ledger = block.get('ledger')
        if ledger and str((ROOT/ledger).resolve()) in pinned:
            receipt = read(ROOT/ledger)
            window = receipt.get('window', {})
            if any(k in window and block.get(k) != window[k] for k in ('col0','col1')):
                return False
            blocks.append(block); receipts.append(receipt)
        elif not str(block.get('k', '')).startswith('cu:') and not block.get('closeup'):
            return False
    fixed = {k:report.get(k) for k in REPORT_GEOMETRY_KEYS}

    def matches():
        for selected in (blocks, source_blocks(dict(blocks=blocks))):
            fixed['ledgers'] = sorted(dict.fromkeys(b['ledger'] for b in selected if b.get('ledger')))
            if hashlib.sha256(json.dumps(fixed,sort_keys=True,default=str).encode()).hexdigest() == expected:
                return True
        return False

    # An unchanged legacy report needs no reconstruction (some early receipts lack canvas dimensions).
    if matches():
        return True
    if isinstance(fixed.get('grid'), dict) and 'shape_hw' in fixed['grid']:
        shape = source_shape(receipts)
        shape[1] = max((int(b.get('col1',0)) for b in blocks), default=shape[1])
        if not all(shape):
            return False
        current_shape = fixed['grid']['shape_hw']
        if len(current_shape) != 2 or any(a < b for a,b in zip(current_shape,shape)):
            return False
        fixed['grid'] = dict(fixed['grid'],shape_hw=shape)
    return matches()


def verify(source):
    if source.get('schema') != 'closeup-rendered-seed-v1':
        raise ValueError('Unknown close-up seed contract')
    for path, expected in source['files'].items():
        if stamp(path) != expected:
            raise ValueError(f'Rendered close-up source changed; regenerate the request: {path}')
    rep = source.get('report')
    if rep:
        current = read(rep['path'])
        if rep.get('geometry_schema') == 'source-blocks-v2':
            same = report_geometry_sha256(current) == rep['geometry_sha256']
            minimum = rep.get('minimum_shape_hw', [0,0])
            shape = (current.get('grid') or {}).get('shape_hw', [0,0])
            same &= len(shape) == 2 and all(a >= b for a,b in zip(shape,minimum))
        else:
            same = legacy_report_matches(source,current,rep['geometry_sha256'])
        if not same:
            raise ValueError(f'Rendered close-up source changed; regenerate the request: {rep["path"]}')


def prepare(source, box, grow_px, destination, chunk_faces=None):
    """Control/provenance wrapper. All mesh selection and writing is native C."""
    import numpy as np
    verify(source)
    if len(box) != 4 or not np.isfinite([*box, grow_px]).all() or grow_px < 0 or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError('Invalid close-up seed box or growth margin')
    destination = Path(destination).resolve()
    if any(Path(p).resolve().parent == destination for p in source['files']):
        raise ValueError('A close-up seed must not overwrite its source directory')
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / 'seed.json'
    request = dict(source=source, box=list(box), grow_px=grow_px)
    if receipt.exists():
        saved = read(receipt)
        if saved['request'] != request or any(stamp(destination/p) != s for p, s in saved['outputs'].items()):
            raise ValueError('Close-up seed cache changed; use a new request directory')
        return destination
    tool = source.get('seed_engine') or engine()
    import closeup_seed_execution as execution
    tool, execution_policy = execution.select(source, destination, tool)
    executable = (ROOT/tool['path']).resolve()
    with executable.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != tool['sha256']:
        raise ValueError('Native rendered-seed engine changed; regenerate the request')
    cache = ensure_index(source['mesh'], mesh_stamp=source['files'][source['mesh']])
    job = dict(source, box=list(box), grow_px=grow_px, out=str(destination), cache=str(cache))
    manifest = destination/'native_seed.json'
    manifest.write_text(json.dumps(job, indent=1), encoding='utf-8')
    sys.path.insert(0, str(ROOT/'scripts'))
    from pipeline_progress import run_logged
    log = destination/'native_seed.log'
    with execution.warmed(tool, execution_policy, job, destination) as cache_state:
        returncode = run_logged([str(executable), '--seed-rendered', str(manifest)], log, check=False)
    if returncode:
        detail = '\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-8:])
        raise ValueError('Native rendered close-up seed refused: '+detail)
    native = read(destination/'seed_native.json')
    outputs = ['stage6_repaired.vmesh', 'stage6_repaired_chart.i32', 'sheet_index.json', 'seed_native.json']
    if source.get('ribbon'):
        outputs.append('ribbon_layout.json')
    verify(source)
    record = dict(request=request, engine=tool, vertices=native['vertices'], faces=native['faces'],
                  vertices_by_source={p['kind']:n for p,n in zip(source['parts'], native['vertices_by_part'])},
                  world_vertices_exact=True, uv_exact=True, source_face_order=True,
                  outputs={p:stamp(destination/p) for p in outputs})
    if execution_policy is not None:
        record['execution'] = dict(policy=execution_policy['policy'], cache=cache_state)
    tmp = receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=1), encoding='utf-8')
    os.replace(tmp, receipt)
    print(f"Rendered close-up seed: {native['vertices']:,} vertices, {native['faces']:,} faces; {record['vertices_by_source']}", flush=True)
    return destination
