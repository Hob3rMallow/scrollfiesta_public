"""Carry the tifxyz inputs referenced by an annotation ZIP's layer reports.

The same file travels as restore_surface_paths.py. On the receiving machine it needs only Python's
standard library: `python restore_surface_paths.py [unpacked ZIP folder]` fixes the portable references.
No scan data is downloaded or rendered, and no surface coordinates are changed.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path, PurePosixPath
import re


def safe_name(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('._') or 'surface'


def depth_order(ledger):
    """Renderer settings for the carried grid, with its depth flag applied once.

    Close-up ledgers store layers_reversed against their exported grid, including
    any in-plane reflection. render_layers_reversed describes the original render
    before that grid transform and must not be applied a second time.
    """
    render = ledger.get('render')
    reference_flip = render.get('flip_normals', True) if isinstance(render, dict) else True
    reverse = ledger.get('layers_reversed', False)
    if not isinstance(reference_flip, bool) or not isinstance(reverse, bool):
        raise ValueError('Depth orientation flags must be JSON booleans')
    return dict(layers_reversed=reverse, reference_flip_normals=reference_flip,
                render_flip_normals=reference_flip != reverse,
                reverse_after_render=False,
                reference_render_index='depth - 1 - k' if reverse else 'k')


def inside(root, arc):
    q = PurePosixPath(arc)
    if not q.parts or q.is_absolute() or '..' in q.parts or ':' in arc or '\\' in arc:
        raise ValueError(f'Unsafe surface artifact path: {arc}')
    root = Path(root).resolve()
    path = (root / arc).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f'Surface artifact escapes the hand-off: {arc}')
    return path


def relocate(root, destination=None):
    """Resolve only the manifest's explicit references, within the verified installation directory."""
    root = Path(root).resolve()
    destination = Path(destination or root).resolve()
    manifest = json.loads((root / 'SURFACES.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'annotation-surfaces-v1':
        raise ValueError('Unsupported surface manifest')
    references = list(manifest['references'])
    # A plain unzip has not run annotation_zip.install's region-path repair.
    # HANDOFF records these references explicitly; repair them here as well so
    # tools such as label_port.Sheet can consume the unpacked workspace directly.
    handoff_path = root / 'HANDOFF.json'
    if handoff_path.is_file():
        handoff = json.loads(handoff_path.read_text(encoding='utf-8'))
        if handoff.get('schema') != 'annotation-handoff-v1':
            raise ValueError('Unsupported annotation hand-off')
        for row in handoff['lines']:
            for key, target in (row.get('paths') or {}).items():
                if key in ('zarr', 'ledger', 'layers_report'):
                    references.append(dict(json=f'workspace/regions/{row["name"]}/region.json',
                                           pointer=[key], path=target,
                                           kind='output' if key == 'zarr' else 'input'))
    documents = {}
    for ref in references:
        source = inside(root, ref['json'])
        if source.suffix != '.json':
            raise ValueError('A surface reference must name a JSON document')
        local = inside(root, ref['path'])
        if ref['kind'] == 'input' and not local.is_file():
            raise FileNotFoundError(local)
        if ref['kind'] == 'directory' and not local.is_dir():
            raise FileNotFoundError(local)
        if ref['json'] not in documents:
            documents[ref['json']] = json.loads(source.read_text(encoding='utf-8'))
        obj = documents[ref['json']]
        pointer = ref['pointer']
        if not pointer:
            raise ValueError('Empty surface reference pointer')
        for key in pointer[:-1]:
            obj = obj[key]
        obj[pointer[-1]] = str(inside(destination, ref['path']))
    # Validate every reference before writing anything.
    for arc, obj in documents.items():
        path = inside(root, arc)
        path.write_text(json.dumps(obj, indent=1) + '\n', encoding='utf-8')
    return sorted(documents)


class Bundle:
    def __init__(self, zip_module):
        self.Z = zip_module
        self.files = {}
        self.jsons = {}
        self.references = []
        self.surfaces = []
        self.reports = []
        self.seen_ledgers = {}
        self.stamps = {}

    def watch(self, path):
        path = Path(path)
        st = path.stat()
        self.stamps.setdefault(str(path), (st.st_size, st.st_mtime_ns))
        return path

    def read(self, path):
        # JSON is a snapshot. A later appended close-up may replace the source report
        # without invalidating this snapshot; the actual coordinate files stay watched.
        path = Path(path)
        before = path.stat()
        value = self.Z.R.H.read(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'{path} changed while reading the surface snapshot; retry')
        return value

    def add_file(self, path, arc):
        path = self.watch(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if arc in self.files and self.files[arc] != path:
            raise ValueError(f'Surface path collision: {arc}')
        self.files[arc] = path

    def reference(self, arc, obj, pointer, target, kind='input'):
        value = obj
        for key in pointer[:-1]:
            value = value[key]
        value[pointer[-1]] = target
        self.references.append(dict(json=arc, pointer=pointer, path=target, kind=kind))

    def ledger(self, source, directory, block):
        source = self.Z.TE.local_path(source)
        key = str(source.resolve()).casefold()
        if key in self.seen_ledgers:
            return self.seen_ledgers[key]
        ledger = self.read(source)
        if not ledger.get('segment'):
            raise ValueError(f'{source}: no tifxyz segment')
        segment = self.Z.TE.local_path(ledger['segment'])
        arc = directory + '/' + source.name
        segment_arc = directory + '/' + segment.name
        original = dict(ledger)
        files = {}
        for name in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
            path = segment / name
            self.add_file(path, segment_arc + '/' + name)
            files[name] = segment_arc + '/' + name
        if (segment / 'mask.tif').exists():
            self.add_file(segment / 'mask.tif', segment_arc + '/mask.tif')
            files['mask.tif'] = segment_arc + '/mask.tif'
        self.reference(arc, ledger, ['segment'], segment_arc, 'directory')
        for field in ('canvas_mask', 'sheet_mask', 'canvas_ct_mask'):
            if ledger.get(field):
                path = self.Z.TE.local_path(ledger[field])
                target = directory + '/' + path.name
                self.add_file(path, target)
                self.reference(arc, ledger, [field], target)
                files[field] = target
        self.jsons[arc] = ledger
        rec = dict(id=block.get('k'), ledger=arc, segment=segment_arc, files=files,
                   window=ledger.get('window'), render=ledger.get('render'),
                   depth_order=depth_order(ledger),
                   node_grid=ledger.get('node_grid'), original_ledger=str(source),
                   original_segment=str(segment), closeup=ledger.get('closeup'),
                   raw_source=original.get('raw'))
        self.surfaces.append(rec)
        self.seen_ledgers[key] = rec
        return rec

    def report(self, source, arc, volume_arc, lines, boxes, scrolls):
        report = copy.deepcopy(self.read(source))
        directory = 'geometry/' + safe_name(PurePosixPath(volume_arc).parent.name)
        blocks = report.get('blocks') or ([dict(k='whole', ledger=report['ledger'])] if report.get('ledger') else [])
        if not blocks:
            raise ValueError(f'{source}: no surface ledger or blocks; cannot reconstruct the depth layers')
        refs = []
        for index, block in enumerate(blocks):
            key = block.get('k', index)
            label = f'b{key:02d}' if isinstance(key, int) else safe_name(key)
            surface = self.ledger(block['ledger'], directory + '/' + label, block)
            pointer = ['blocks', index, 'ledger'] if report.get('blocks') else ['ledger']
            self.reference(arc, report, pointer, surface['ledger'])
            refs.append(dict(id=key, col0=block.get('col0'), col1=block.get('col1'),
                             ledger=surface['ledger'], segment=surface['segment']))
            if report.get('blocks'):
                for field in ('render', 'block_volume'):
                    if block.get(field):
                        target = f'rebuild/{safe_name(PurePosixPath(volume_arc).parent.name)}/{label}/{field}.zarr'
                        self.reference(arc, report, ['blocks', index, field], target, 'output')
        if report.get('blocks_from'):
            self.reference(arc, report, ['blocks_from'], directory, 'directory')
        if report.get('zarr'):
            self.reference(arc, report, ['zarr'], str(PurePosixPath(volume_arc).parent), 'output')
        self.jsons[arc] = report
        scans = []
        for box in sorted(boxes):
            job = self.Z.ROOT / 'configs/region_jobs/fl21' / (box.lower() + '.json')
            if job.is_file():
                cfg = self.Z.R.H.read(job)
                if cfg.get('scroll') in scrolls:
                    scans.append({k: cfg[k] for k in ('id', 'scroll', 'raw_url', 'voxel_um', 'volume_shape_l0',
                                                    'box_l0_zyx') if k in cfg})
        self.reports.append(dict(path=arc, volume=volume_arc, lines=lines, blocks=refs, scans=scans,
                                 depth=report.get('depth'), step_vox=report.get('step_vox'),
                                 offset_vox=report.get('offset_vox')))

    def write(self, writer):
        total = len(self.files)
        for i, (arc, path) in enumerate(sorted(self.files.items())):
            self.Z.PP.report('surfaces', f'{i + 1}/{total}: {arc}')
            writer.add_file(path, arc)
            self.Z.log(f'surface {i + 1}/{total}: {arc} ({path.stat().st_size / 2**20:.0f} MiB)')
        for arc, obj in self.jsons.items():
            writer.add_json(arc, obj)
        for path, stamp in self.stamps.items():
            st = Path(path).stat()
            if stamp != (st.st_size, st.st_mtime_ns):
                raise RuntimeError(f'{path} changed while packing surfaces; retry after the close-up finishes')
        manifest = dict(schema='annotation-surfaces-v1', coordinate_frame='absolute scan level-0 voxel XYZ',
                        reports=self.reports, surfaces=self.surfaces, references=self.references)
        writer.add_json('SURFACES.json', manifest)
        writer.add_file(Path(__file__), 'restore_surface_paths.py')
        writer.add_bytes('DEPTH_REBUILD.md', REBUILD.encode('utf-8'))
        return dict(manifest='SURFACES.json', surfaces=len(self.surfaces), files=total,
                    bytes=sum(p.stat().st_size for p in self.files.values()),
                    closeups=sorted({s['closeup'] for s in self.surfaces if s.get('closeup')}))


REBUILD = """# Reconstructing the annotator's depth layers

This archive carries x.tif, y.tif, z.tif, mask/meta files and the `_tifxyz_ledger.json` for every block in its
layer reports, including appended close-ups. SURFACES.json is the complete dependency list. Its `reports[].scans`
records the public raw scan URL, voxel size, full array shape (ZYX), and source box. No access to Spicyboy is needed.
The public scan and the derived voxel volumes are intentionally not in this ZIP.

Use the updated annotation_zip.py install / annotator Tools > Open ZIP to install it. For an older importer or a
plain unzip, run `python restore_surface_paths.py /path/to/unpacked/folder` after extraction. This standard-library
script rewrites only the manifest's explicit geometry paths. It also works after moving an installed folder.
The 2-D CT images, ink maps and saved annotations are already usable. Depth views need the rendering below.

For each report block, render its `segment` from a local copy of the public scan's level-0 array using
`vc_render_tifxyz --volume RAW/0 --segmentation SEGMENT --scale 1 --group-idx 0 --num-slices 21
--slice-step 1 --flip-normals --zarr-output BLOCK_RENDER --pyramid 0` (one command line). Honor a ledger's explicit
`render` values if they differ. The report records depth, step_vox and offset_vox; the ledger records the node grid,
window, reflected pieces and exact slice convention. `render` and `block_volume` in the report are local output
locations to create, not additional missing inputs.

Depth direction is a per-block setting. If `layers_reversed` is true, the command above needs its normal direction
inverted: OMIT `--flip-normals` when rendering that carried grid. Alternatively keep the reference command and
reverse its DEPTH axis exactly once before assembling the sheet: `sheet[k] = rendered[depth - 1 - k]` (20-k for
21 slices). Choose one method, never both. The flag is valid orientation metadata, not a corrupt or unlaunchable
surface. Do not clear it, reverse X/Y, reorder saved annotation depths, or reverse an already assembled stack.
New SURFACES.json records provide `depth_order.render_flip_normals` for the direct-render method and
`reverse_after_render: false`. A ledger's `render_layers_reversed` records the old render's history; use
`layers_reversed`, which already accounts for the carried grid's reflections, for reconstruction.

Coordinates in x/y/z are absolute level-0 scan voxels, not coordinates relative to the source box. A tifxyz is a
node grid: each layer pixel samples the bilinear cell center, using the four corner nodes and the local normal.
Use the ledger's canvas-to-sheet mapping and masks: reflected pieces reverse columns before placing a block at
its report's [col0, col1) window. The native `sheet_layers --canvas-to-sheet-zarr` path and
scripts/ink/sheet_from_blocks.py document this conversion. Close-up blocks use the SAME window/ledger convention;
do not concatenate all blocks as if their origins were zero, and do not omit the appended windows.
Honor any `layers_reversed` flag when assigning depth indices. The exact sampling formula is documented in
scripts/ink/label_port.py: P is the mean of the four corner nodes, n = -normalize(dP/dc cross dP/dr), and a layer
at signed offset d samples P + d*n. Invalid cells remain masked rather than becoming coordinates at zero.

The layer report may retain earlier draft windows for provenance. A surface's presence in SURFACES.json does not
make it an accepted line fragment. Each workspace/regions/<line>/region.json `fragments` is authoritative for the
material shown in that line; do not train on, publish, or duplicate an unreferenced draft as an extra fragment.

Finally use each workspace/regions/<line>/region.json `fragments` to copy the corresponding sheet-volume source
rectangles into that line's crop rectangles (zeros elsewhere). Preserve its view transforms and validity mask.
Write the volume at the location recorded by HANDOFF.json volumes[].arc, with that exact shape, chunks and dtype,
and rebuild its stack.npy. Original mesh/axis/raw paths inside provenance metadata are historical references;
the carried tifxyz coordinates, masks, ledgers and public scan are sufficient for rendering, without those meshes.
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(json.dumps(dict(rewritten=relocate(args.folder)), indent=2))
