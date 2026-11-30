"""Import an independently reviewed native assembly into the normal annotator splice.

Geometry is produced only by ink_closeup --import-surface. The existing render,
ink, physical carry checks, writer leases, label transfer and history apply.
Preparation stages a replacement; acceptance remains the existing explicit command.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import closeup_splice as CU
import assembly_components

ROOT = CU.ROOT


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def qualify(audit, preservation):
    """Subset provenance can name larger files; exact subset preservation must pass."""
    if not preservation.get('passed') or not audit.get('audit_complete') or not audit.get('contact_walk_complete'):
        raise ValueError('Assembly preservation and complete audits are required')
    if not audit.get('audited_faces') or audit['audited_faces'] != preservation.get('checked_original_faces'):
        raise ValueError('Audit and preservation do not cover the same original faces')
    for key in ('foreign_faces', 'altered_source_vertices', 'multiply_owned_source_faces',
                'invalid_faces', 'strict_bad_faces', 'bad_metric_charts', 'overlapping_triangle_pairs',
                'self_overlapping_pairs', 'unresolved_repair_seams'):
        if audit.get(key) != 0:
            raise ValueError(f'Assembly audit refused: {key}')
    for key in ('source_changed_charts', 'lost_charts', 'failed_metric_charts', 'new_cut_charts'):
        if preservation.get(key) != 0:
            raise ValueError(f'Assembly preservation refused: {key}')


def prepare(manifest):
    path = Path(manifest).resolve()
    plan = read(path)
    receipt = path.with_name(path.stem + '_publication.json')
    for field in ('mesh', 'charts', 'chart_map', 'qualification', 'preservation', 'engine'):
        source = ROOT / plan[field]
        if not source.is_file():
            raise FileNotFoundError(source)
    qualify(read(ROOT / plan['qualification']), read(ROOT / plan['preservation']))
    components = assembly_components.require_single_component(plan, ROOT)
    if receipt.exists():
        print(json.dumps(read(receipt)))
        return
    hashes = {key: digest(ROOT / plan[key]) for key in
              ('mesh', 'charts', 'chart_map', 'qualification', 'preservation', 'engine')}
    if components is not None:
        hashes['component_layout'] = digest(ROOT / plan['component_layout'])
    cid = CU.cmd_request(plan['line'], *plan['rect'], operation='assembly', submit=False, return_id=True,
                         assembly_pieces=plan.get('replace_pieces'), regenerated_from=plan.get('regenerated_from'),
                         force=bool(plan.get('regenerated_from')))
    req = read(CU.cdir(cid) / 'request.json')
    if req.get('assembly_replacement_sources') is not None:
        from assembly_sources import mesh_coverage
        coverage = mesh_coverage(CU, req, ROOT / plan['mesh'])
        CU.write_json(CU.cdir(cid) / 'assembly_source_preflight.json', coverage)
        if not coverage['passed']:
            CU.set_state(cid, state='failed', failed_step='assembly_source_identity',
                         error='Reviewed mesh does not carry the selected original world-space material')
            raise ValueError('Assembly source identity failed before import: ' + str(coverage['sources']))
    req['assembly_import'] = dict(manifest=str(path), sources=plan, sha256=hashes)
    CU.write_json(CU.cdir(cid) / 'request.json', req)
    config_path = CU.squares_config(cid)
    config = read(config_path)
    config['render'] = dict(config['render'], threads=4, cache_gb=4)
    CU.write_json(config_path, config)
    jobs, after = {}, []
    chain = [('assembly_import', dict(mem_gb=4, threads=2, gpu='none'), {})]
    chain += [(step, dict(res, threads=min(4, res['threads'])), env)
              for step, res, env in CU.fibers.request_steps(req, CU.STEPS)]
    for step, resources, env in chain:
        argv = ([sys.executable, '-u', str(Path(__file__).resolve()), 'import', cid]
                if step == 'assembly_import' else [str(CU.PY), '-u', str(CU.ME), step, cid])
        spec = dict(name=f'Assembly replacement {cid}: {step}', owner='annotator', cwd=str(ROOT),
                    argv=argv, resources=resources, env=env, priority=42, after=after,
                    tags=['closeup', cid, step, 'assembly-replacement'],
                    submit_key=f'assembly-publication:{cid}:{step}:v1')
        jobs[step] = CU.post(spec)['id']
        after = [jobs[step]]
        CU.set_state(cid, jobs=jobs)
        CU.write_json(receipt, dict(id=cid, jobs=jobs, manifest=str(path), sha256=hashes))
    print(json.dumps(read(receipt)), flush=True)


def import_surface(cid):
    import numpy as np
    import struct
    req = read(CU.cdir(cid) / 'request.json')
    source = req['assembly_import']
    plan = source['sources']
    for key, sha in source['sha256'].items():
        if digest(ROOT / plan[key]) != sha:
            raise ValueError(f'Reviewed {key} changed since request')
    qualify(read(ROOT / plan['qualification']), read(ROOT / plan['preservation']))
    components = assembly_components.require_single_component(plan, ROOT)
    CU.set_state(cid, state='assembly_import')
    folder = CU.OUT / cid / 'grow0'
    folder.mkdir(parents=True, exist_ok=True)
    stem = cid + '_grow0'
    executable = ROOT / plan['engine']  # engine-audit: ok; pinned and hashed reviewed import candidate
    subprocess.run([str(executable), '--import-surface', str(ROOT / plan['mesh']),
                    str(ROOT / plan['charts']), str(folder / stem), str(ROOT / plan['chart_map'])],
                   cwd=ROOT, check=True)

    def mesh_arrays(path):
        raw = Path(path).read_bytes()
        # Read the authoritative VESMESH1 offsets from the native header.
        magic, version, endian, flags, header, nv, nf, vo, uo, fo = struct.unpack_from('<8sIIIIQQQQQ', raw)
        if magic != b'VESMESH1' or version != 1 or endian != 0x01020304 or header != 64:
            raise ValueError('Unexpected native mesh format')
        xyz = np.frombuffer(raw, '<f4', 3*nv, vo).reshape(-1, 3)
        uv = np.frombuffer(raw, '<f8' if flags & 2 else '<f4', 2*nv, uo).reshape(-1, 2)
        faces = np.frombuffer(raw, '<i4', 3*nf, fo).reshape(-1, 3)
        return xyz, uv, faces

    xyz, uv, faces = mesh_arrays(ROOT / plan['mesh'])
    if components is not None:
        assembly_components.verify_mesh(components, uv, faces)
    got_xyz, got_uv, got_faces = mesh_arrays(folder / (stem + '_surface.vmesh'))
    if not np.array_equal(xyz, got_xyz) or not np.array_equal(faces, got_faces):
        raise ValueError('Import changed source geometry')
    native = read(folder / (stem + '_surface_report.json'))
    if not np.allclose(got_uv, uv + native['uv_translation'], rtol=0, atol=1e-10):
        raise ValueError('Import changed the reviewed UV beyond translation')
    mapping = {int(row['local']): int(row['source']) for row in csv.DictReader((ROOT / plan['chart_map']).open())}
    local = np.fromfile(ROOT / plan['charts'], '<i4')
    global_ids = np.fromfile(folder / (stem + '_surface_chart.i32'), '<i4')
    if any(np.any(global_ids[local == key] != value) for key, value in mapping.items()):
        raise ValueError('Source chart identity changed')
    CU.write_json(folder / 'preservation.json', dict(vertices=len(xyz), faces=len(faces),
                  world_vertices_exact=True, faces_exact=True, uv_translation_only=True,
                  source_charts=sorted(set(global_ids.tolist())), source=source))
    context = CU.sheet_entry(CU.A.config(), req['sheet'])['closeup']
    CU.write_json(folder / (stem + '.json'), dict(id=stem, out_dir=str(folder), layout=context['layout'],
                  raw=context['raw'], axis=context['axis'], voxel_um=context['voxel_um'],
                  seed_box=req['seed_box'], z_top_to_bottom=context['z_top_to_bottom']))
    CU.write_json(CU.OUT / cid / (cid + '_closeup_summary.json'),
                  dict(schema='reviewed-assembly-import-v1', area=cid, operation='assembly',
                       final_dir=str(folder), final_stem=stem, source=source,
                       preservation=CU.rel(folder / 'preservation.json')))
    CU.set_state(cid, imported_assembly=CU.rel(folder / 'preservation.json'))


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('prepare', 'import'):
        raise SystemExit('assembly_publication.py prepare <manifest.json> | import <closeup id>')
    (prepare if sys.argv[1] == 'prepare' else import_surface)(sys.argv[2])
