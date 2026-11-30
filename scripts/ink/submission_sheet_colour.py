"""Bind standalone submission inference to the ordinary sheet-colour policy.

Native C computes cuts locally. A verified snapshot travels with an offloaded
ink job, so the GPU reader needs neither native Windows tools nor colour cubes.
Existing submission images are not modified by preparing this input.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import uuid
import numpy as np
import sheet_colour_mask as S

ROOT = S.ROOT
SCHEMA = 'submission-sheet-colour-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def portable(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if S.read(path) != value:
            raise ValueError('Immutable submission ownership descriptor changed: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def source_box(config, workspace=None):
    """Use explicit identity or the saved request; never guess by scroll name."""
    explicit = config.get('sheet_colour_box')
    if explicit:
        if not isinstance(explicit, str):
            raise ValueError('sheet_colour_box must be a source box identity')
        return explicit
    cid = PureWindowsPath(config.get('closeup', {}).get('passes_dir', '')).name
    if not config.get('annotation_canvas') or not cid.startswith('cu'):
        return None
    if workspace is None:
        import readerv2_annotate as A
        workspace = A.ws_dir()
    request = S.read(Path(workspace)/'closeups'/cid/'request.json')
    region = request.get('source_region') or {}
    if (request.get('id') != cid or request.get('scroll') != config['volume']['scroll'] or
            not request.get('box') or region.get('box', request['box']) != request['box']):
        raise ValueError('Submission and saved physical-sheet request disagree')
    return request['box']


def _description(config, base, box, spec):
    import tifffile
    base = Path(base)
    segment = base/'mesh'/(config['name']+'_p000')
    render_path = base/'render/render.json'
    orient_path = base/'render/orient.json'
    render, orient, meta = S.read(render_path), S.read(orient_path), S.read(segment/'meta.json')
    settings = render['settings']
    if (settings.get('num_slices') != 21 or settings.get('slice_step') != 1 or
            len(meta.get('scale', [])) != 2 or not np.allclose(meta['scale'], [1, 1], rtol=0, atol=1e-7)):
        raise ValueError('Submission ownership requires a native unit-grid 21-layer render')
    if S.TE.local_path(render['tifxyz']).resolve() != segment.resolve():
        raise ValueError('Saved render names another surface')
    if type(settings.get('flip_normals')) is not bool or type(orient.get('inward_is_reversed')) is not bool:
        raise ValueError('Submission depth orientation is missing')
    volume = base/'render'/(config['name']+'_layers.zarr')/'0'
    shape = S.read(volume/'.zarray')['shape']
    for axis in 'xyz':
        with tifffile.TiffFile(segment/(axis+'.tif')) as tif:
            if shape != [21, *tif.series[0].shape]:
                raise ValueError('Submission CT and native surface grids differ')
    # The shared policy uses the negative cell normal. Convert its cuts into
    # the model's oriented depth order once; reverse-control TTA happens later.
    reversed_layers = (not settings['flip_normals']) ^ orient['inward_is_reversed']
    description = dict(schema=SCHEMA, policy=S.POLICY, box=box, shape=shape,
        geometry=[S.stamp(segment/(a+'.tif')) for a in 'xyz'], meta_sha256=sha(segment/'meta.json'),
        render_sha256=sha(render_path), orient_sha256=sha(orient_path), ct_metadata_sha256=sha(volume/'.zarray'),
        colours=S.source_signature(spec), native_sha256=S.engine()['sha256'],
        layers_reversed=reversed_layers, implementation_sha256=sha(__file__))
    return description, segment, volume


def verify(declaration):
    if declaration.get('schema') != SCHEMA:
        raise ValueError('Unsupported submission ownership input')
    path = S.TE.local_path(declaration['manifest'])
    if sha(path) != declaration['manifest_sha256']:
        raise ValueError('Submission ownership manifest changed')
    manifest = S.read(path)
    if manifest['identity'] != declaration['identity'] or manifest['snapshot'] != declaration['snapshot']:
        raise ValueError('Submission ownership declaration differs from manifest')
    folder = S.TE.local_path(manifest['snapshot']['path']).resolve()
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if actual != set(manifest['files']):
        raise ValueError('Submission ownership snapshot file inventory changed')
    for relative, expected in manifest['files'].items():
        file = (folder/relative).resolve()
        file.relative_to(folder)
        if sha(file) != expected:
            raise ValueError('Submission ownership snapshot changed: '+relative)
    return manifest


def prepare(config, base, *, workspace=None, destination=None):
    """Return a portable, immutable input declaration, or None if unconfigured."""
    if config.get('submission_sheet_ownership'):
        declaration = config['submission_sheet_ownership']
        manifest = verify(declaration)
        base = Path(base)
        for key, path in (
                ('render_sha256', base/'render/render.json'),
                ('orient_sha256', base/'render/orient.json'),
                ('meta_sha256', base/'mesh'/(config['name']+'_p000')/'meta.json'),
                ('ct_metadata_sha256', base/'render'/(config['name']+'_layers.zarr')/'0/.zarray')):
            if sha(path) != manifest['description'][key]:
                raise ValueError('Portable submission ownership belongs to another render: '+key)
        return declaration
    box = source_box(config, workspace)
    spec = S.setting(dict(box=box))
    if spec is None:
        return None
    description, segment, volume = _description(config, base, box, spec)
    key = S.digest(description)
    # Keep chunk paths short enough for Windows Zarr's atomic-write suffixes.
    # Close-up submission directories themselves can already exceed 180 chars.
    folder = Path(destination) if destination else ROOT/'output/ink_submission_sheet_colour'
    folder = folder/key
    from workspace_lock import locked, write_json_rebuildable
    with locked(folder/'prepare.lock', timeout=None):
        final = folder/'input.json'
        if final.exists():
            declaration = S.read(final)
            manifest = verify(declaration)
            if manifest['description'] != description:
                raise ValueError('Submission input cache has another physical source')
            return declaration
        shape = description['shape']
        ledger_path, report_path = folder/'ledger.json', folder/'layers_report.json'
        write_once(ledger_path, dict(segment=str(segment.resolve()), node_grid=dict(shape_hw=shape[1:]),
            piece_fields=['col0', 'col1', 'reflected'], pieces=[], layers_reversed=description['layers_reversed']))
        write_once(report_path, dict(depth=21, step_vox=1, offset_vox=0,
            blocks=[dict(col0=0, col1=shape[2], ledger=str(ledger_path.resolve()))]))
        region = dict(box=box, zarr=str(volume.resolve()), layers_report=str(report_path.resolve()))
        snapshot = S.freeze(region, folder/('cuts_'+uuid.uuid4().hex), [[0, 0, shape[2], shape[1]]], 0, portable=portable)
        if _description(config, base, box, spec)[0] != description:
            raise ValueError('Submission physical source changed while preparing ownership')
        snap_root = S.TE.local_path(snapshot['path'])
        files = {p.relative_to(snap_root).as_posix():sha(p) for p in sorted(snap_root.rglob('*')) if p.is_file()}
        identity = dict(policy=S.POLICY, fingerprint=S.digest([description, snapshot['fingerprint'], files]), fill='coordinate-hash')
        manifest_path = folder/'manifest.json'
        write_once(manifest_path, dict(schema=SCHEMA, box=box, description=description, snapshot=snapshot, files=files, identity=identity))
        declaration = dict(schema=SCHEMA, box=box, snapshot=snapshot, identity=identity,
            manifest=portable(manifest_path), manifest_sha256=sha(manifest_path))
        verify(declaration)
        write_json_rebuildable(final, declaration)
        return declaration


def attach(config, declaration):
    """Copy a config for transport, without rewriting its original provenance."""
    result = dict(config)
    if declaration:
        result['sheet_colour_box'] = declaration['box']
        result['submission_sheet_ownership'] = declaration
    return result


def input_paths(declaration):
    if not declaration:
        return []
    return [S.TE.local_path(declaration['manifest']), S.TE.local_path(declaration['snapshot']['path'])]


def context(volume, declaration, box=None):
    """The submission's CT with its sheet ownership. With no declaration (the box has no enabled colour source), a
    known box still names itself, so sheet_colour_mask.for_model can apply its own rule: a sheet-aware checkpoint reads
    such a box unmasked unless the box is one its declaration requires (then it refuses). 2026-11-20: without the name,
    every close-up on the PHerc0358 slab box (no colour source) failed on the newest sheet-aware fine-tune, its
    agreement model ('sheet-aware checkpoint requires source surface provenance')."""
    if declaration is None:
        return S.Context(volume, dict(box=box)) if box else volume
    manifest = verify(declaration)
    if list(volume.shape) != manifest['description']['shape']:
        raise ValueError('Submission ownership and CT shapes differ')
    return S.Context(volume, dict(box=declaration['box'], sheet_colour_snapshot=declaration['snapshot']))


def check_existing_maps(folder, names, identity):
    """Never relabel an earlier unmasked map as newly sheet-aware."""
    folder = Path(folder)
    receipt = S.read(folder/'ink.json').get('maps', {}) if (folder/'ink.json').exists() else {}
    stale = [name for name in names if (folder/name).exists() and receipt.get(name, {}).get('sheet_colour_mask') != identity]
    if stale:
        raise ValueError('Saved ink uses different sheet ownership; preserve it and use a new revision or output folder: '+', '.join(stale))
