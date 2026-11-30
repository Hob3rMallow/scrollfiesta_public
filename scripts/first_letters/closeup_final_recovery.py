"""Read-only preservation proofs and explicit final-alignment recovery selection.

This module does not generate geometry, install a recovery, or change a request.
The native recovery runs separately. Its manifest selects an already produced
candidate and freezes the exact source, proof and native engine. Metric, hole,
coverage and signal qualification remain separate required campaign checks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


SCHEMA = 'closeup-final-recovery-v1'
PROOF_SCHEMA = 'closeup-source-preservation-v1'
REBUILD_PROOF_SCHEMA = 'closeup-data-preserving-rebuild-v1'
QUALIFICATION_SCHEMA = 'closeup-recovery-candidate-qualification-v1'
SUFFIXES = ('_surface.vmesh', '_surface_nrm.f32', '_surface_attr.u8',
            '_surface_chart.i32', '_surface_report.json')
MAP_SUFFIX = '_surface_source_vertex.i32'
MATERIAL_SUFFIX = '_surface_material_vertex.i32'
FACE_SOURCE_SUFFIX = '_surface_source_face.i32'
FRAME_SUFFIX = '_surface_frame_uv.f64'
FACE_PATCH_SUFFIX = '_surface_face_patch.i32'
PATCH_METRIC_SUFFIX = '_surface_patch_metric_pass.u8'
FIBER_ARMS_SUFFIX = '_surface_fiber_arms.f64'
INFERENCE_IDENTITY_SUFFIX = '_surface_inference_identity.json'
FIBER_REFERENCE = 'ct_physical_tangent_patches'
INFERRED_FIBER_REFERENCE = 'inferred_3d_fiber_cross'
FIBER_REFERENCES = (FIBER_REFERENCE, INFERRED_FIBER_REFERENCE)
FIBER_RMS_LIMIT_DEGREES = 5.0
FIBER_MINIMUM_AREA = .90
CHECKS = ('original_vertices_covered', 'world_vertices_exact', 'original_faces_exact',
          'normals_exact', 'attributes_exact', 'charts_exact', 'generated_vertices_are_fill')
REBUILD_CHECKS = ('source_attributes_known', 'observed_vertex_prefix_exact',
                  'observed_vertices_covered', 'source_map_observed_only',
                  'world_vertices_exact', 'observed_faces_exact', 'normals_exact',
                  'attributes_exact', 'charts_exact', 'original_frame_exact',
                  'generated_vertices_are_fill', 'source_face_lineage_exact')
PROOF_CHECKS = {PROOF_SCHEMA: CHECKS, REBUILD_PROOF_SCHEMA: REBUILD_CHECKS}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def file_record(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path))


def bundle(stem):
    stem = Path(stem).resolve()
    paths = [Path(str(stem) + suffix) for suffix in SUFFIXES]
    for suffix in (MAP_SUFFIX, MATERIAL_SUFFIX, FACE_SOURCE_SUFFIX, FRAME_SUFFIX, FACE_PATCH_SUFFIX, PATCH_METRIC_SUFFIX,
                   FIBER_ARMS_SUFFIX, INFERENCE_IDENTITY_SUFFIX):
        sidecar = Path(str(stem) + suffix)
        if sidecar.exists():
            paths.append(sidecar)
    return dict(stem=str(stem), files=[file_record(path) for path in paths])


def preservation(source, candidate):
    """Prove exact old geometry, allowing seam copies and appended native FILL.

The optional candidate map names the ORIGINAL source vertex, or -1 for a new
fill vertex. The complete original face list must be an exact mapped prefix.
Without a map, original vertices are an identity prefix followed by new fill.
UV is deliberately free: only the native metric solver changes flattening.
"""
    import numpy as np
    from fiber_preservation import read_vmesh

    original, recovered = bundle(source), bundle(candidate)
    xyz, faces, _ = read_vmesh(str(source) + '_surface.vmesh')
    other_xyz, other_faces, _ = read_vmesh(str(candidate) + '_surface.vmesh')
    nv, other_nv = len(xyz), len(other_xyz)
    checks = dict.fromkeys(CHECKS, False)
    report = dict(schema=PROOF_SCHEMA, original=original, candidate=recovered,
                  source_vertices=nv, candidate_vertices=other_nv,
                  source_faces=len(faces), candidate_faces=len(other_faces), checks=checks)
    path = Path(str(candidate) + MAP_SUFFIX)
    if path.exists():
        if path.stat().st_size != other_nv * 4:
            raise ValueError('Recovery source-vertex map has the wrong length')
        mapping = np.fromfile(path, dtype='<i4')
    else:
        mapping = np.full(other_nv, -1, dtype='<i4')
        mapping[:min(nv, other_nv)] = np.arange(min(nv, other_nv), dtype='<i4')
    if np.any((mapping < -1) | (mapping >= nv)):
        raise ValueError('Recovery source-vertex map has an invalid original index')
    old = mapping >= 0
    generated = ~old
    checks['original_vertices_covered'] = bool(len(np.unique(mapping[old])) == nv)
    checks['world_vertices_exact'] = bool(np.array_equal(other_xyz[old].view('<u4'),
                                                        xyz[mapping[old]].view('<u4')))
    checks['original_faces_exact'] = bool(len(other_faces) >= len(faces) and
        np.array_equal(mapping[other_faces[:len(faces)]], faces))
    arrays = {}
    for suffix, dtype, width, check in (('_surface_nrm.f32', '<f4', 3, 'normals_exact'),
                                       ('_surface_attr.u8', 'u1', 1, 'attributes_exact'),
                                       ('_surface_chart.i32', '<i4', 1, 'charts_exact')):
        a = np.fromfile(str(source) + suffix, dtype=dtype)
        b = np.fromfile(str(candidate) + suffix, dtype=dtype)
        if a.size != nv * width or b.size != other_nv * width:
            raise ValueError(f'Recovery sidecar has the wrong length: {suffix}')
        a, b = a.reshape(nv, width), b.reshape(other_nv, width)
        if dtype == '<f4':
            checks[check] = bool(np.array_equal(b[old].view('<u4'), a[mapping[old]].view('<u4')))
        else:
            checks[check] = bool(np.array_equal(b[old], a[mapping[old]]))
        arrays[check] = b
    normals = arrays['normals_exact'][generated]
    checks['generated_vertices_are_fill'] = bool(
        np.all(arrays['attributes_exact'][generated] == 2) and
        np.all(arrays['charts_exact'][generated] == -1) and
        np.isfinite(normals).all() and np.all(np.linalg.norm(normals, axis=1) > 0))
    report.update(generated_vertices=int(generated.sum()),
                  duplicated_original_vertices=int(old.sum()) - len(np.unique(mapping[old])),
                  appended_faces=max(0, len(other_faces) - len(faces)), passed=all(checks.values()))
    # A proof must not describe bytes that changed while the comparison ran.
    if original != bundle(source) or recovered != bundle(candidate):
        raise ValueError('Recovery source or candidate changed during preservation comparison')
    return report


def verify_file(record, label):
    if file_record(record['path']) != record:
        raise ValueError(f'{label} changed after recovery was frozen')


def rebuild_preservation(source, candidate):
    """Prove the distinct observed-material contract for a native FILL rebuild.

Source DATA (1) and adopted observations (3), including orphans, form the
candidate's exact mapped vertex prefix. Fully observed faces form its exact
mapped face prefix. Only source FILL (2) and faces touching it are replaceable.
New FILL has lineage -1; every mapped cut copy remains byte-exact. This is an
explicit different schema, never a fallback from the append-only proof.
"""
    import numpy as np
    from fiber_preservation import read_vmesh

    original, recovered = bundle(source), bundle(candidate)
    xyz, faces, uv = read_vmesh(str(source) + '_surface.vmesh')
    other_xyz, other_faces, _ = read_vmesh(str(candidate) + '_surface.vmesh')
    nv, other_nv = len(xyz), len(other_xyz)
    checks = dict.fromkeys(REBUILD_CHECKS, False)
    arrays = {}
    for suffix, dtype, width, check in (('_surface_nrm.f32', '<f4', 3, 'normals_exact'),
                                       ('_surface_attr.u8', 'u1', 1, 'attributes_exact'),
                                       ('_surface_chart.i32', '<i4', 1, 'charts_exact')):
        a = np.fromfile(str(source) + suffix, dtype=dtype)
        b = np.fromfile(str(candidate) + suffix, dtype=dtype)
        if a.size != nv * width or b.size != other_nv * width:
            raise ValueError(f'Rebuild sidecar has the wrong length: {suffix}')
        arrays[check] = (a.reshape(nv, width), b.reshape(other_nv, width))
    attrs, other_attrs = (value[:, 0] for value in arrays['attributes_exact'])
    observed = (attrs == 1) | (attrs == 3)
    observed_ids = np.flatnonzero(observed)
    protected_faces = faces[np.all(observed[faces], axis=1)]
    mapping = np.fromfile(str(candidate) + MAP_SUFFIX, dtype='<i4')
    if len(mapping) != other_nv or np.any((mapping < -1) | (mapping >= nv)):
        raise ValueError('Rebuild requires a valid explicit original source-vertex map')
    retained, generated = mapping >= 0, mapping < 0
    indices = mapping[retained]
    checks['source_attributes_known'] = bool(np.isin(attrs, (1, 2, 3)).all())
    checks['observed_vertex_prefix_exact'] = bool(
        np.array_equal(mapping[:len(observed_ids)], observed_ids))
    checks['observed_vertices_covered'] = bool(np.array_equal(np.unique(indices), observed_ids))
    checks['source_map_observed_only'] = bool(observed[indices].all())
    checks['world_vertices_exact'] = bool(np.array_equal(
        other_xyz[retained].view('<u4'), xyz[indices].view('<u4')))
    checks['observed_faces_exact'] = bool(len(other_faces) >= len(protected_faces) and
        np.array_equal(mapping[other_faces[:len(protected_faces)]], protected_faces))
    face_mapping = np.fromfile(str(candidate) + FACE_SOURCE_SUFFIX, dtype='<i4')
    observed_face_ids = np.flatnonzero(np.all(observed[faces], axis=1))
    checks['source_face_lineage_exact'] = bool(len(face_mapping) == len(other_faces) and
        np.array_equal(face_mapping[:len(protected_faces)], observed_face_ids) and
        np.all(face_mapping[len(protected_faces):] == -1))
    for check, (a, b) in arrays.items():
        if a.dtype.kind == 'f':
            checks[check] = bool(np.array_equal(b[retained].view('<u4'), a[indices].view('<u4')))
        else:
            checks[check] = bool(np.array_equal(b[retained], a[indices]))
    source_frame_path = Path(str(source) + FRAME_SUFFIX)
    source_frame = (np.fromfile(source_frame_path, '<f8').reshape(-1, 2)
                    if source_frame_path.exists() else np.asarray(uv, dtype='<f8'))
    frame = np.fromfile(str(candidate) + FRAME_SUFFIX, '<f8').reshape(-1, 2)
    if source_frame.shape != (nv, 2) or frame.shape != (other_nv, 2):
        raise ValueError('Rebuild requires complete original-frame UV provenance')
    checks['original_frame_exact'] = bool(np.isfinite(frame).all() and np.array_equal(
        frame[retained].view('<u8'), source_frame[indices].view('<u8')))
    normals = arrays['normals_exact'][1][generated]
    checks['generated_vertices_are_fill'] = bool(
        np.all(other_attrs[generated] == 2) and np.all(arrays['charts_exact'][1][generated] == -1) and
        np.isfinite(normals).all() and np.all(np.linalg.norm(normals, axis=1) > 0))
    active = np.zeros(nv, dtype=bool)
    active[faces.ravel()] = True
    report = dict(schema=REBUILD_PROOF_SCHEMA, original=original, candidate=recovered,
                  observed_attributes=[1, 3], replaceable_attribute=2,
                  source_vertices=nv, candidate_vertices=other_nv,
                  source_faces=len(faces), candidate_faces=len(other_faces),
                  observed_source_vertices=len(observed_ids),
                  retained_observed_orphans=int((observed & ~active).sum()),
                  immutable_observed_faces=len(protected_faces),
                  replaced_inferred_vertices=int((attrs == 2).sum()),
                  replaced_inferred_faces=len(faces)-len(protected_faces),
                  generated_vertices=int(generated.sum()),
                  duplicated_observed_vertices=int(retained.sum())-len(np.unique(indices)),
                  inferred_candidate_faces=max(0, len(other_faces)-len(protected_faces)),
                  checks=checks, passed=all(checks.values()))
    if original != bundle(source) or recovered != bundle(candidate):
        raise ValueError('Rebuild source or candidate changed during preservation comparison')
    return report


def preservation_for_schema(source, candidate, schema=PROOF_SCHEMA):
    if schema == PROOF_SCHEMA:
        return preservation(source, candidate)
    if schema == REBUILD_PROOF_SCHEMA:
        return rebuild_preservation(source, candidate)
    raise ValueError('Unsupported recovery source-preservation schema')


def qualify(record, original, candidate, preservation_schema=PROOF_SCHEMA):
    """Require measured holes and the unchanged absolute/paired cell gates."""
    import closeup_signal_geometry as geometry
    verify_file(record, 'Recovery candidate qualification')
    report = read(record['path'])
    if (report.get('schema') != QUALIFICATION_SCHEMA or report.get('original') != original or
            report.get('preservation_schema', PROOF_SCHEMA) != preservation_schema or
            report.get('candidate') != candidate):
        raise ValueError('Recovery qualification belongs to a different source or candidate')
    holes = report.get('holes') or {}
    if holes.get('measured') is not True or holes.get('interior_holes') != 0:
        raise ValueError('Recovery candidate still has interior holes or has not measured them')
    appended_record = report.get('appended_geometry')
    if not isinstance(appended_record, dict):
        raise ValueError('Recovery needs the appended-geometry topology/contact audit')
    verify_file(appended_record, 'Recovery appended-geometry audit')
    appended = read(appended_record['path'])
    expected_source = str(Path(original['stem'] + '_surface.vmesh').resolve())
    expected_candidate = str(Path(candidate['stem'] + '_surface.vmesh').resolve())
    audit_schema = {PROOF_SCHEMA: 'closeup-appended-patch-readonly-audit-v1',
                    REBUILD_PROOF_SCHEMA: 'closeup-rebuilt-fill-readonly-audit-v1'}.get(preservation_schema)
    if (audit_schema is None or appended.get('schema') != audit_schema or
            str(Path(appended.get('source', '')).resolve()) != expected_source or
            str(Path(appended.get('candidate', '')).resolve()) != expected_candidate):
        raise ValueError('Recovery appended-geometry audit names different source geometry')
    if (preservation_schema == REBUILD_PROOF_SCHEMA and
            appended.get('source_preservation', {}).get('schema') != REBUILD_PROOF_SCHEMA):
        raise ValueError('Rebuilt FILL requires its distinct observed-material preservation audit')
    if preservation_schema == REBUILD_PROOF_SCHEMA:
        domain = appended.get('domain') or {}
        if domain.get('policy') == 'supported-regrowth-domain-v2':
            import closeup_regrowth_domain as regrowth
            independent = regrowth.audit(original['stem'], candidate['stem'])
            expected_domain = independent['domain']
            domain_passed = (independent['mask_policy_passed'] is True and
                             all(domain.get(key) == value for key, value in expected_domain.items()))
        else:
            domain_passed = (domain.get('policy') == 'prior_incident_material_plus_enclosed_gaps' and
                             domain.get('grid_px') == 2 and domain.get('passed') is True and
                             domain.get('missing_nodes') == 0 and domain.get('new_nodes_outside_domain') == 0)
        if (not domain_passed or appended['source_preservation'].get('original_orphans_newly_incident') != 0):
            raise ValueError('Rebuilt FILL changed its required material footprint or activated original orphans')
        for key, suffix in (('provenance_face_patch', FACE_PATCH_SUFFIX),
                            ('provenance_patch_metric', PATCH_METRIC_SUFFIX)):
            evidence = appended.get(key) or {}
            path = str(Path(candidate['stem'] + suffix).resolve())
            frozen = next((item for item in candidate['files'] if item['path'] == path), None)
            if (frozen is None or str(Path(evidence.get('path', '')).resolve()) != path or
                    evidence.get('sha256') != frozen['sha256']):
                raise ValueError('Rebuilt FILL needs frozen whole-patch metric lineage')
        metric = appended['provenance_patch_metric']
        if (not isinstance(metric.get('patches'), int) or metric['patches'] < 0 or
                metric.get('qualified_patches') != metric['patches']):
            raise ValueError('Rebuilt FILL has refused or unmeasured whole-patch metrics')
    frame = appended.get('provenance_frame') or {}
    frame_path = Path(candidate['stem'] + FRAME_SUFFIX).resolve()
    frozen_frame = next((item for item in candidate['files'] if item['path'] == str(frame_path)), None)
    if (frozen_frame is None or str(Path(frame.get('path', '')).resolve()) != str(frame_path) or
            frame.get('sha256') != frozen_frame['sha256']):
        raise ValueError('Recovery needs frozen original-frame UV provenance for its appended geometry')
    topology, contact = appended.get('topology') or {}, appended.get('contact') or {}
    if (appended.get('provenance_source_map', {}).get('verified') is not True or
            appended.get('source_preservation', {}).get('passed') is not True or topology.get('passed') is not True or
            contact.get('passed') is not True or appended.get('reject_whole_patch_ids') != [] or
            topology.get('remaining_source_interior_loops') != 0 or topology.get('ambiguous_source_boundary_chains') != 0 or
            any(topology.get(key) != 0 for key in ('nonmanifold_new_edges', 'inconsistent_winding_new_edges', 'duplicate_new_faces')) or
            contact.get('node_pairs') != 0 or contact.get('policy') != 'CloseupSurface_dedup_fill' or
            contact.get('distance_vox') != 2 or contact.get('frame_separation_px') != 30 or
            contact.get('absolute_normal_dot_min') != .8):
        raise ValueError('Recovery appended geometry failed preservation, no-holes, topology or contact checks')
    coverage = report.get('coverage') or {}
    if coverage.get('measured') is not True or coverage.get('problems') != []:
        raise ValueError('Recovery candidate has not preserved its required source raster coverage')
    reports = report.get('local_geometry') or {}
    for key, paired in (('closeup', False), ('paired', True)):
        metric = reports.get(key) or {}
        expected = dict(limit=geometry.LIMIT, relative_tolerance=geometry.RELATIVE_TOL,
                        max_bad_share=geometry.MAX_BAD_SHARE, tile_px=geometry.TILE_PX,
                        min_samples=geometry.MIN_SAMPLES, paired=paired)
        if any(metric.get(name) != value for name, value in expected.items()):
            raise ValueError('Recovery qualification changed or omitted the existing cell geometry gates')
        n, bad = metric.get('samples', 0), metric.get('bad', -1)
        if (not isinstance(n, int) or not isinstance(bad, int) or not 0 <= bad <= n or n < geometry.MIN_SAMPLES or
                metric.get('invalid') != 0 or metric.get('failing_tiles') != 0 or metric.get('failed') is not False or
                metric.get('measured') is not True or bad / n > geometry.MAX_BAD_SHARE or
                not math.isclose(metric.get('bad_share', -1), bad / n, rel_tol=1e-9, abs_tol=1e-12)):
            raise ValueError(f'Recovery candidate failed its {key} cell geometry gate')
    problems, retained = geometry.gate(reports['closeup'], reports['paired'])
    if problems or retained:
        raise ValueError('Recovery candidate geometry qualification failed: ' + '; '.join(problems + retained))
    return report


def verify_material(stem, contact):
    """Require the full UV material audit and exact cut aliases, separately from 3-D node contact."""
    import numpy as np
    from fiber_preservation import read_vmesh

    contact = contact or {}
    area = contact.get('area')
    if (contact.get('policy') != 'original_boundary_overlap_width_v1' or contact.get('tolerance') != 4 or
            contact.get('complete') is not True or contact.get('qualified') is not True or
            type(contact.get('pairs')) is not int or contact['pairs'] != 0 or
            type(contact.get('unmeasured')) is not int or contact['unmeasured'] != 0 or
            type(area) not in (int, float) or not math.isfinite(area) or area != 0):
        raise ValueError('Recovery needs the complete qualified native material-overlap audit')
    xyz, _, _ = read_vmesh(str(stem) + '_surface.vmesh')
    nv = len(xyz)
    path = Path(str(stem) + MATERIAL_SUFFIX)
    if not path.is_file() or path.stat().st_size != nv * 4:
        raise ValueError('Recovery material aliases are absent or have the wrong length')
    aliases = np.fromfile(path, '<i4')
    if np.any((aliases < 0) | (aliases >= nv)) or not np.array_equal(aliases[aliases], aliases):
        raise ValueError('Recovery material aliases must be an idempotent candidate-index map')
    if not np.array_equal(xyz.view('<u4'), xyz[aliases].view('<u4')):
        raise ValueError('Recovery material aliases changed world geometry')
    for suffix, dtype, width, label in (('_surface_nrm.f32', '<f4', 3, 'normals'),
                                        ('_surface_attr.u8', 'u1', 1, 'attributes'),
                                        ('_surface_chart.i32', '<i4', 1, 'charts'),
                                        (FRAME_SUFFIX, '<f8', 2, 'original frame'),
                                        (MAP_SUFFIX, '<i4', 1, 'source lineage')):
        item = Path(str(stem) + suffix)
        if suffix in (FRAME_SUFFIX, MAP_SUFFIX) and not item.exists():
            continue
        values = np.fromfile(item, dtype=dtype)
        if values.size != nv * width:
            raise ValueError(f'Recovery material aliases need complete {label}')
        values = values.reshape(nv, width)
        bits = values.view('u1').reshape(nv, -1)
        if not np.array_equal(bits, bits[aliases]):
            raise ValueError(f'Recovery material aliases changed {label}')
        if suffix == MAP_SUFFIX:
            lineage = values[:, 0]
            retained = lineage >= 0
            # A cut may not regain the boundary exemption by giving two copies
            # of the same original vertex separate material identities.
            order = np.argsort(lineage[retained], kind='stable')
            ids, canonical = lineage[retained][order], aliases[retained][order]
            if np.any((ids[1:] == ids[:-1]) & (canonical[1:] != canonical[:-1])):
                raise ValueError('Recovery material aliases split one original source identity across cuts')
    return dict(verified=True, aliases=file_record(path), vertices=nv,
                material_vertices=int(len(np.unique(aliases))),
                cut_copies=nv-int(len(np.unique(aliases))))


def verify_native(stem, preservation_schema=None):
    native = read(str(stem) + '_surface_report.json')
    declared_schema = native.get('preservation_schema', PROOF_SCHEMA)
    if preservation_schema is not None and declared_schema != preservation_schema:
        raise ValueError('Recovery native report names a different source-preservation contract')
    if declared_schema == REBUILD_PROOF_SCHEMA and (
            native.get('schema') != 'ink-closeup-data-rebuild-v1' or
            native.get('observed_geometry_preserved') is not True or
            native.get('source_artifact_modified') is not False or
            native.get('world_geometry_reference') != 'staged_data_preserving_rebuild'):
        raise ValueError('Recovery native rebuild report must distinguish observed geometry from replaced FILL')
    before, after = native.get('energy_before'), native.get('energy_after')
    if (native.get('method') != 'slim_full_mesh' or native.get('world_geometry_preserved') is not True or
            native.get('flips_after') != 0 or native.get('boundary_intersections_after') != 0 or
            not isinstance(before, (int, float)) or not isinstance(after, (int, float)) or
            not math.isfinite(before) or not math.isfinite(after) or after > before + 1e-8):
        raise ValueError('Recovery needs a successful native full-mesh SLIM report')
    if native.get('completion_provisional') is True:
        proposals = native.get('proposal_metric') or {}
        if (native.get('proposal_metric_qualified') is not True or
                any(proposals.get(key) != 0 for key in ('metric_failures', 'orientation_failures', 'invalid_faces'))):
            raise ValueError('Recovery provisional hole proposals did not pass their native joint-SLIM metric checks')
    return dict(native, material_aliases=verify_material(stem, native.get('material_contact')))


def measure_fibers(stem, arms_path=None):
    """Measure physical face arms in saved UV; no CT or geometry generation."""
    import numpy as np
    from fiber_preservation import read_vmesh

    xyz, triangles, uv = read_vmesh(str(stem) + '_surface.vmesh')
    if uv is None:
        raise ValueError('Internal fiber audit needs saved UV coordinates')
    arms_path = Path(arms_path) if arms_path is not None else Path(str(stem) + FIBER_ARMS_SUFFIX)
    if not arms_path.exists() or arms_path.stat().st_size != len(triangles) * 7 * 8:
        raise ValueError('Internal face-fiber alignment needs complete frozen physical arms')
    arms = np.memmap(arms_path, '<f8', mode='r', shape=(len(triangles), 7))
    total_area = measured_area = evidence_area = angle_sum = energy_sum = 0.
    measured_faces = 0
    try:
        for first in range(0, len(triangles), 65536):
            face = triangles[first:first+65536]
            points = np.asarray(xyz[face], dtype='<f8')
            edge, diagonal = points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]
            length = np.linalg.norm(edge, axis=1)
            cross = np.cross(edge, diagonal)
            twice_area = np.linalg.norm(cross, axis=1)
            if np.any(length <= 0) or np.any(twice_area <= 0):
                raise ValueError('Internal fiber audit found degenerate physical faces')
            area = twice_area * .5
            values = np.asarray(arms[first:first+len(face)])
            weight = values[:, 6]
            if (not np.isfinite(values).all() or np.any((weight < 0) | (weight > 1)) or
                    np.any(values[weight == 0] != 0)):
                raise ValueError('Internal fiber evidence has invalid weights or unmeasured nonzero arms')
            measured = weight > 0
            total_area += float(area.sum())
            measured_area += float(area[measured].sum())
            measured_faces += int(measured.sum())
            if not measured.any():
                continue
            tangent_x = edge[measured] / length[measured, None]
            normal = cross[measured] / twice_area[measured, None]
            tangent_y = np.cross(normal, tangent_x)
            along = np.einsum('ij,ij->i', diagonal[measured], tangent_x)
            height = twice_area[measured] / length[measured]
            physical = values[measured, :6].reshape(-1, 2, 3)
            u = np.einsum('nak,nk->na', physical, tangent_x)
            v = np.einsum('nak,nk->na', physical, tangent_y)
            projected = np.hypot(u, v)
            physical_length = np.linalg.norm(physical, axis=2)
            if np.any(projected <= 1e-10 * physical_length):
                raise ValueError('Internal fiber arm has no physical tangent projection')
            u, v = u/projected, v/projected
            if np.any(np.abs(u[:, 0]*v[:, 1]-v[:, 0]*u[:, 1]) <= 1e-8):
                raise ValueError('Internal fiber arms are parallel in their physical tangent plane')
            coordinates = np.asarray(uv[face[measured]], dtype='<f8')
            first_edge, second_edge = coordinates[:, 1]-coordinates[:, 0], coordinates[:, 2]-coordinates[:, 0]
            d_u = first_edge / length[measured, None]
            d_v = (second_edge-along[:, None]*d_u) / height[:, None]
            flat = u[:, :, None]*d_u[:, None, :] + v[:, :, None]*d_v[:, None, :]
            h, vertical = np.abs(flat[:, 0]), np.abs(flat[:, 1])
            a = np.arctan2(h[:, 1], h[:, 0])**2 + np.arctan2(vertical[:, 0], vertical[:, 1])**2
            b = np.arctan2(h[:, 0], h[:, 1])**2 + np.arctan2(vertical[:, 1], vertical[:, 0])**2
            mass = area[measured]*weight[measured]
            evidence_area += float(mass.sum())
            angle_sum += float(np.sum(mass*np.minimum(a, b)))
            energy_sum += float(np.sum(mass*np.minimum(h[:, 1]**2+vertical[:, 0]**2,
                                                       h[:, 0]**2+vertical[:, 1]**2)))
    finally:
        arms._mmap.close()
    angle = angle_sum / (2*evidence_area) if evidence_area > 0 else None
    return dict(schema='closeup-physical-fiber-readonly-audit-v1', physical_arms=file_record(arms_path),
                faces=len(triangles), direction_faces=measured_faces, area=total_area,
                measured_area=measured_area, direction_area_fraction=measured_area/total_area,
                evidence_area=evidence_area, direction_angle=angle,
                rms_degrees=math.degrees(math.sqrt(angle)) if angle is not None else None,
                unscaled_direction_energy=energy_sum,
                rms_limit_degrees=FIBER_RMS_LIMIT_DEGREES, minimum_area_fraction=FIBER_MINIMUM_AREA)


def verify_inference_identity(stem, fiber):
    """Require the separately named inferred field's immutable numerical identity."""
    import fiber_field_identity as identity

    local = Path(str(stem) + INFERENCE_IDENTITY_SUFFIX)
    field = fiber.get('field_root')
    if not isinstance(field, str) or not field:
        raise ValueError('Inferred face-fiber evidence needs its exact field source')
    record = read(local)
    payload = record.get('identity') or {}
    inference = payload.get('inference') or {}
    raw, runtime = payload.get('raw') or {}, payload.get('runtime') or {}
    hashes = (payload.get('checkpoint_sha256'), raw.get('metadata_sha256'), runtime.get('python_sha256'))
    if (payload.get('schema') != identity.SCHEMA or record.get('identity_sha256') != identity.digest(payload) or
            inference.get('encoding') != identity.ENCODING or inference.get('algorithm') != 'sd2-tile-zscore-v1' or
            inference.get('decode') not in (identity.DECODE_CPU, identity.DECODE_GPU) or
            any(not isinstance(value, str) or len(value) != 64 or
                any(c not in '0123456789abcdef' for c in value) for value in hashes) or
            not isinstance(raw.get('path'), str) or not raw['path'] or
            not isinstance(runtime.get('path'), str) or not runtime['path'] or
            not isinstance(runtime.get('python_files'), int) or runtime['python_files'] <= 0):
        raise ValueError('Inferred face-fiber evidence has no valid frozen inference identity proof')
    source = Path(field)/identity.IDENTITY_FILE
    if (not isinstance(fiber.get('field_identity'), str) or
            Path(fiber['field_identity']).resolve() != source.resolve()):
        raise ValueError('Inferred face-fiber report names a different field identity')
    if source.read_bytes() != local.read_bytes():
        raise ValueError('Inferred face-fiber source identity differs from the frozen candidate proof')
    try:
        mode, _ = identity.inspect_field(field, payload)
        metadata = [Path(field)/name for name in identity.expected_metadata(payload)]
        if mode != 'resume' or not all(path.is_file() for path in metadata):
            raise ValueError('Inferred fiber field is not a complete identity-bound field')
    except (identity.FieldIdentityError, KeyError, TypeError) as exc:
        raise ValueError('Inferred face-fiber identity metadata is invalid: '+str(exc)) from exc
    return dict(candidate=file_record(local), source=file_record(source),
                identity_sha256=record['identity_sha256'], metadata=[file_record(path) for path in metadata])


def verify_fibers(stem):
    """Check measured CT provenance and independently remeasure saved face arms."""
    native = read(str(stem) + '_surface_report.json')
    fiber = native.get('fiber_alignment') or {}
    faces, fraction = fiber.get('direction_faces'), fiber.get('direction_area_fraction')
    keys = ('direction_energy_before', 'direction_energy_after', 'direction_angle_before',
            'direction_angle_after', 'objective_before', 'objective_after')
    if (fiber.get('qualified') is not True or fiber.get('reference_kind') not in FIBER_REFERENCES or
            not isinstance(faces, int) or faces <= 0 or
            not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not FIBER_MINIMUM_AREA <= fraction <= 1 or
            any(not isinstance(fiber.get(key), (int, float)) or not math.isfinite(fiber[key]) or fiber[key] < 0
                for key in keys) or fiber['objective_after'] > fiber['objective_before'] + 1e-8 or
            fiber.get('rms_limit_degrees') != FIBER_RMS_LIMIT_DEGREES or
            fiber.get('minimum_area_fraction') != FIBER_MINIMUM_AREA):
        raise ValueError('Recovery needs qualified internal face-fiber alignment with nonzero coverage; a rigid turn is insufficient')
    provenance = (verify_inference_identity(stem, fiber)
                  if fiber['reference_kind'] == INFERRED_FIBER_REFERENCE else None)
    measured = measure_fibers(stem)
    close = lambda a, b: (isinstance(a, (int, float)) and math.isfinite(a) and
                           math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10))
    evidence = fiber.get('measurement') or {}
    count_keys = ('patches', 'measured_patches', 'faces', 'samples', 'chunk_misses', 'chunk_missing')
    if (any(not isinstance(evidence.get(key), int) or evidence[key] < 0 for key in count_keys) or
            not 0 < evidence['measured_patches'] <= evidence['patches'] or evidence['samples'] <= 0 or
            evidence['faces'] != measured['direction_faces'] or faces != measured['direction_faces'] or
            not close(fraction, measured['direction_area_fraction']) or
            not close(evidence.get('area'), measured['area']) or
            not close(evidence.get('measured_area'), measured['measured_area']) or
            measured['rms_degrees'] is None or measured['rms_degrees'] > FIBER_RMS_LIMIT_DEGREES or
            measured['direction_area_fraction'] < FIBER_MINIMUM_AREA or
            not close(fiber.get('rms_degrees'), measured['rms_degrees']) or
            not close(fiber['direction_angle_after'], measured['direction_angle']) or
            not close(fiber['objective_after'], native.get('energy_after', 0)+fiber['direction_energy_after']) or
            not close(fiber['objective_before'], native.get('energy_before', 0)+fiber['direction_energy_before'])):
        raise ValueError('Recovery internal face-fiber certificate disagrees with its frozen physical evidence')
    if 'direction_weight' in fiber:
        strength = fiber['direction_weight']
        if (not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength <= 0 or
                not close(fiber['direction_energy_after'], measured['unscaled_direction_energy']*strength)):
            raise ValueError('Recovery internal face-fiber energy disagrees with its frozen physical evidence')
    result = dict(fiber, physical_evidence=measured)
    if provenance is not None:
        result['frozen_inference_identity'] = provenance
    return result


def verify_final_fibers(source, final):
    """A final rigid turn must still satisfy the measured cross-axis error bound."""
    measured = measure_fibers(final, str(source) + FIBER_ARMS_SUFFIX)
    if (measured['direction_faces'] <= 0 or measured['direction_area_fraction'] < FIBER_MINIMUM_AREA or
            measured['rms_degrees'] is None or measured['rms_degrees'] > FIBER_RMS_LIMIT_DEGREES):
        raise ValueError('Final rigid alignment failed the measured internal face-fiber bounds')
    return measured


def select(cu, cid, summary, path=None):
    """Validate an opt-in manifest; never silently repair stale provenance."""
    path = Path(path) if path is not None else cu.OUT / cid / 'fiber_final' / 'recovery.json'
    if not path.exists():
        return None
    digest = sha256(path)
    manifest = read(path)
    if manifest.get('schema') != SCHEMA or manifest.get('id') != cid:
        raise ValueError('Unsupported final recovery manifest or close-up identity')
    if manifest.get('request_sha256') != sha256(cu.cdir(cid) / 'request.json'):
        raise ValueError('The immutable request changed after recovery was frozen')
    source = Path(summary['final_dir']) / summary['final_stem']
    if manifest.get('original', {}).get('stem') != str(source.resolve()):
        raise ValueError('Recovery does not name the preserved original completed source')
    for key in ('original', 'candidate'):
        record = manifest[key]
        if bundle(record['stem']) != record:
            raise ValueError(f'Recovery {key} surface changed after it was frozen')
    if manifest['original']['stem'] == manifest['candidate']['stem']:
        raise ValueError('Recovery must preserve the original source in a separate artifact')
    verify_file(manifest['preservation'], 'Recovery preservation proof')
    proof = read(manifest['preservation']['path'])
    proof_schema = manifest.get('preservation_schema', PROOF_SCHEMA)
    if (proof_schema not in PROOF_CHECKS or proof.get('schema') != proof_schema or proof.get('passed') is not True or
            any(proof.get('checks', {}).get(key) is not True for key in PROOF_CHECKS.get(proof_schema, ())) or
            any(proof.get(key) != manifest[key] for key in ('original', 'candidate'))):
        raise ValueError('Recovery needs a passing exact source-preservation proof for these artifacts')
    qualify(manifest['qualification'], manifest['original'], manifest['candidate'], proof_schema)
    verify_native(manifest['candidate']['stem'], proof_schema)
    verify_fibers(manifest['candidate']['stem'])
    tools = manifest.get('tools', {})
    if set(tools) != {'fiber_closeup'}:
        raise ValueError('Recovery must freeze exactly its native fiber_closeup engine')
    engine = tools['fiber_closeup']
    if not engine.get('engine') or not engine.get('sha256') or sha256(engine['path']) != engine['sha256']:
        raise ValueError('Recovery native engine changed or has no frozen SHA256 identity')
    if sha256(path) != digest:
        raise ValueError('Recovery manifest changed while it was being checked')
    return dict(manifest, manifest=dict(path=str(path.resolve()), sha256=digest))


def directory(final, recovery):
    """A changed selection never reuses a prior canvas, map, or refusal report."""
    return final / 'recoveries' / recovery['manifest']['sha256']


def receipt(recovery, paths):
    return dict(schema='closeup-final-recovery-stage-v1', recovery=recovery['manifest'],
                candidate=recovery['candidate'], files=[file_record(path) for path in paths])


def verify_receipt(path, recovery, stage):
    if not path.exists():
        raise ValueError(f'Recovery needs its successful {stage} first')
    record = read(path)
    if (record.get('schema') != 'closeup-final-recovery-stage-v1' or
            record.get('recovery') != recovery['manifest'] or record.get('candidate') != recovery['candidate']):
        raise ValueError(f'Recovery {stage} belongs to a different source selection')
    for item in record['files']:
        verify_file(item, f'Recovery {stage} artifact')
    return record


def seed_files(final):
    seg = final / 'input' / 'seed_p000'
    return [final / 'input' / 'tifxyz_index.json', *[seg / name for name in
            ('meta.json', 'x.tif', 'y.tif', 'z.tif', 'mask.tif')]]


def alignment_files(final, target):
    paths = [final / 'aligned' / name for name in ('fiber_flatten.json', 'fiber_map_u.tif', 'fiber_map_v.tif')]
    if target == 'strip':
        paths += [final / 'aligned' / 'strip_turn.json', final / 'strip_matches.f64']
    return paths


def verify_alignment(final, target):
    """A map file existing is insufficient evidence that its native fit succeeded."""
    segment = str((final / 'input' / 'seed_p000').resolve())
    mapped = read(final / 'aligned' / 'fiber_flatten.json')
    if str(Path(mapped.get('seg', '')).resolve()) != segment:
        raise ValueError('Recovery alignment map belongs to a different exported source')
    if target == 'strip':
        fitted = read(final / 'aligned' / 'strip_turn.json')
        if (fitted.get('schema') != 'closeup-strip-turn-v1' or 'refused' not in fitted or
                fitted['refused'] is not None or str(Path(fitted.get('seg', '')).resolve()) != segment):
            raise ValueError('Recovery needs a successful native strip-turn report')
        constants = fitted.get('constants') or {}
        count, used = fitted.get('count', 0), fitted.get('used', 0)
        spread, rms = fitted.get('spread_px', 0), fitted.get('rms_px', float('inf'))
        if (count < constants.get('min_matches', float('inf')) or not 0 < used <= count or
                not math.isfinite(spread) or not spread > 0 or not math.isfinite(rms) or rms < 0 or
                rms > constants.get('max_residual', 0) * spread):
            raise ValueError('Recovery strip turn did not satisfy its native match/residual bounds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Original completed surface stem')
    parser.add_argument('--candidate', type=Path, required=True, help='Native recovery surface stem')
    parser.add_argument('--out', type=Path, required=True, help='Read-only preservation proof output')
    parser.add_argument('--preservation-schema', choices=tuple(PROOF_CHECKS), default=PROOF_SCHEMA)
    args = parser.parse_args()
    proof = preservation_for_schema(args.source, args.candidate, args.preservation_schema)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in proof.items() if key not in ('original', 'candidate')}))
    return 0 if proof['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
