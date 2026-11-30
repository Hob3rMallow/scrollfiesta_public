"""Independently verify a native hole-patch export against every parent byte.

Read-only geometry analysis. This proof is separate from CT, topology, material
contact, and distortion qualification.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np


def record(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def mesh(path):
    with Path(path).open('rb') as stream:
        magic, version, endian, flags, hs, nv, nf, vo, uo, fo = struct.unpack('<8s4I5Q', stream.read(64))
    assert magic == b'VESMESH1' and version == 1 and endian == 0x01020304 and hs == 64 and flags & 2
    return (np.memmap(path, mode='r', dtype='<f4', offset=vo, shape=(nv, 3)),
            np.memmap(path, mode='r', dtype='<f8', offset=uo, shape=(nv, 2)),
            np.memmap(path, mode='r', dtype='<i4', offset=fo, shape=(nf, 3)))


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    # Bit comparison also preserves signed zero and any historical NaN bits.
    for first in range(0, len(a), 500000):
        av = np.ascontiguousarray(a[first:first+500000]).view('u1')
        bv = np.ascontiguousarray(b[first:first+500000]).view('u1')
        assert np.array_equal(av, bv)


def array(path, dtype, count):
    assert Path(path).stat().st_size == np.dtype(dtype).itemsize*count
    return np.memmap(path, mode='r', dtype=dtype, shape=(count,))


def material_alias(surface, xyz):
    """Declared point identities only; absent means distinct identity vertices."""
    if 'material_alias' in surface:
        result = array(surface['material_alias'], '<i4', len(xyz))
    else:
        result = np.arange(len(xyz), dtype='<i4')
    assert np.all((result >= 0) & (result < len(xyz)))
    for first in range(0, len(xyz), 500000):
        end = min(first+500000, len(xyz))
        ids = np.asarray(result[first:end])
        assert np.array_equal(result[ids], ids)
        exact(xyz[first:end], xyz[ids])
        nonidentity = ids != np.arange(first, end)
        assert np.isfinite(xyz[first:end][nonidentity]).all()
    return result


def audit(manifest_path, prefix, destination):
    manifest = read(manifest_path)
    manifest_pin = record(manifest_path)
    native = read(prefix+'_export.json')
    assert native['passed'] and not native['geometry_qualified']
    assert native['schema'] in ('immutable-parent-hole-patch-composition-v1',
                                'immutable-parent-hole-patch-composition-v2',
                                'immutable-parent-hole-patch-composition-v3')
    aliases_written = native['schema'].endswith(('-v2', '-v3'))
    if not aliases_written:
        assert 'material_alias' not in manifest['parent']
        assert all('material_alias' not in p for p in manifest['patches'])
    base = manifest['parent']
    bx, bu, bf = mesh(base['mesh'])
    ox, ou, of = mesh(prefix+'_surface.vmesh')
    parent_material = material_alias(base, bx)
    output_material = material_alias(
        dict(material_alias=prefix+'_surface_material_vertex.i32') if aliases_written else {}, ox)
    exact(output_material[:len(bx)], parent_material)
    bn, ba, bc = (array(base[k], d, len(bx)*n).reshape(-1, n) if n > 1 else array(base[k], d, len(bx))
                  for k, d, n in (('normal', '<f4', 3), ('attr', 'u1', 1), ('chart', '<i4', 1)))
    on = array(prefix+'_surface_nrm.f32', '<f4', len(ox)*3).reshape(-1, 3)
    oa = array(prefix+'_surface_attr.u8', 'u1', len(ox))
    oc = array(prefix+'_surface_chart.i32', '<i4', len(ox))
    for parent, output in ((bx, ox), (bu, ou), (bn, on), (ba, oa), (bc, oc)):
        exact(parent, output[:len(parent)])
    vertex_alias = array(prefix+'_surface_source_vertex.i32', '<i4', len(ox))
    face_alias = array(prefix+'_surface_source_face.i32', '<i4', len(of))
    vertex_patch = array(prefix+'_surface_patch_vertex.i32', '<i4', len(ox))
    face_patch = array(prefix+'_surface_patch_face.i32', '<i4', len(of))
    local_vertex = array(prefix+'_surface_local_vertex.i32', '<i4', len(ox))
    local_face = array(prefix+'_surface_local_face.i32', '<i4', len(of))
    removed = array(prefix+'_removed_parent_face_patch.i32', '<i4', len(bf))
    protected = array(base['protected_face_source'], '<i4', len(bf))
    assert np.array_equal(vertex_alias[:len(bx)], np.arange(len(bx), dtype='<i4'))
    assert np.all(vertex_alias[len(bx):] == -1)
    assert np.all(vertex_patch[:len(bx)] == -1) and np.all(local_vertex[:len(bx)] == -1)
    kept_ids = np.flatnonzero(removed == -1).astype('<i4')
    assert len(of) >= len(kept_ids)
    assert np.array_equal(face_alias[:len(kept_ids)], kept_ids)
    exact(of[:len(kept_ids)], bf[kept_ids])
    assert np.all(face_alias[len(kept_ids):] == -1)
    assert np.all(face_patch[:len(kept_ids)] == -1) and np.all(local_face[:len(kept_ids)] == -1)
    assert np.all((removed >= -1) & (removed < len(manifest['patches'])))
    dropped = np.flatnonzero(removed >= 0)
    assert np.all(protected[dropped] == -1)
    dropped_all_fill = np.all(ba[bf[dropped]] == 2, axis=1)
    declared_inferred = np.zeros(len(bf), bool)
    results = []
    for i, patch in enumerate(manifest['patches']):
        px, pu, pf = mesh(patch['mesh'])
        pm = material_alias(patch, px)
        pv = array(patch['vertex_alias'], '<i4', len(px))
        pfa = array(patch['face_alias'], '<i4', len(pf))
        nn = array(patch['normal'], '<f4', len(px)*3).reshape(-1, 3)
        aa = array(patch['attr'], 'u1', len(px))
        cc = array(patch['chart'], '<i4', len(px))
        target_vertices = np.flatnonzero(vertex_patch == i)
        target_faces = np.flatnonzero(face_patch == i)
        source_vertices = np.flatnonzero(pv == -1).astype('<i4')
        source_faces = np.flatnonzero(pfa == -1).astype('<i4')
        assert np.array_equal(local_vertex[target_vertices], source_vertices)
        assert np.array_equal(local_face[target_faces], source_faces)
        for left, right in ((ox[target_vertices], px[source_vertices]), (ou[target_vertices], pu[source_vertices]),
                            (on[target_vertices], nn[source_vertices]), (oa[target_vertices], aa[source_vertices]),
                            (oc[target_vertices], cc[source_vertices])):
            exact(left, right)
        whole_map = np.array(pv, copy=True)
        whole_map[source_vertices] = target_vertices
        assert np.all((whole_map >= 0) & (whole_map < len(ox)))
        expected_material = whole_map[pm].copy()
        retained_roots = expected_material < len(bx)
        expected_material[retained_roots] = parent_material[expected_material[retained_roots]]
        exact(output_material[target_vertices], expected_material[source_vertices])
        exact(of[target_faces], whole_map[pf[source_faces]])
        old_vertices = np.flatnonzero(pv >= 0)
        exact(expected_material[old_vertices], parent_material[pv[old_vertices]])
        for local, parent in ((px, bx), (pu, bu), (nn, bn), (aa, ba), (cc, bc)):
            exact(local[old_vertices], parent[pv[old_vertices]])
        retained = np.flatnonzero(pfa >= 0)
        exact(pv[pf[retained]], bf[pfa[retained]])
        assert np.all(removed[pfa[retained]] == -1)
        count = patch.get('parent_face_count', 0)
        if count:
            parent_ids = array(patch['parent_faces'], '<i4', count)
            status = array(patch['parent_status'], 'u1', count)
            assert np.all((status >= 1) & (status <= 3))
            explicit = array(patch['inferred_parent_replacement'], 'u1', count) if 'inferred_parent_replacement' in patch else np.zeros(count, 'u1')
            assert np.all(explicit <= 1) and np.all(status[explicit == 1] == 3)
            flagged = parent_ids[explicit == 1]
            assert np.all(np.any(ba[bf[flagged]] != 2, axis=1))
            declared_inferred[flagged] = True
            undeclared = parent_ids[(status == 3) & (explicit == 0)]
            assert np.all(ba[bf[undeclared]] == 2)
            expected = np.sort(np.asarray(parent_ids[status == 3]))
        else:
            assert 'inferred_parent_replacement' not in patch
            expected = np.empty(0, dtype='<i4')
        assert np.array_equal(np.flatnonzero(removed == i), expected)
        used_new = np.unique(of[target_faces])
        assert np.all(np.isin(target_vertices, used_new))
        results.append(dict(patch=i, added_vertices=len(target_vertices), added_faces=len(target_faces),
                            removed_all_FILL_faces=int(np.sum(np.all(ba[bf[expected]] == 2, axis=1))),
                            explicitly_replaced_inferred_faces=int(declared_inferred[expected].sum()), exact_source_provenance=True,
                            material_alias_supplied='material_alias' in patch,
                            translated_material_aliases_exact=True))
    assert np.all((vertex_patch[len(bx):] >= 0) & (vertex_patch[len(bx):] < len(results)))
    assert np.all((face_patch[len(kept_ids):] >= 0) & (face_patch[len(kept_ids):] < len(results)))
    assert np.all(oa[len(bx):] == 2) and np.all(oc[len(bx):] == -1)
    assert np.array_equal(declared_inferred[dropped], ~dropped_all_fill)
    assert int(declared_inferred.sum()) == native.get('explicitly_removed_inferred_faces', 0)
    assert record(manifest_path) == manifest_pin
    nonidentity_material = int(np.sum(output_material != np.arange(len(ox))))
    if aliases_written:
        assert native['material_alias_parent_prefix_exact'] and native['material_alias_idempotent']
        assert native['material_alias_XYZ_byte_exact'] and not native['material_aliases_inferred_from_coordinates']
        assert native['nonidentity_material_vertices'] == nonidentity_material
        assert native['parent_material_alias_supplied'] == ('material_alias' in base)
    proof_version = 3 if native['schema'].endswith('-v3') else (2 if aliases_written else 1)
    report = dict(schema='independent-immutable-parent-patch-proof-v' + str(proof_version), passed=True, geometry_qualified=False,
        utc=datetime.now(timezone.utc).isoformat(), manifest=manifest_pin, native_export=record(prefix+'_export.json'),
        original_vertices=len(bx), original_faces=len(bf), vertices=len(ox), faces=len(of),
        parent_XYZ_UV_normals_attrs_charts_byte_exact=True, retained_faces_exact_in_original_order=True,
        protected_acquired_faces_preserved=int(np.sum(protected >= 0)), explicitly_removed_FILL_faces=int(dropped_all_fill.sum()),
        explicitly_replaced_inferred_faces=int(declared_inferred.sum()),
        patch_provenance_exact=True, no_new_orphan_vertices=True, no_coordinate_welding=True,
        material_alias_output=record(prefix+'_surface_material_vertex.i32') if aliases_written else None,
        parent_material_alias_prefix_exact=True, material_alias_idempotent=True,
        material_alias_physical_XYZ_byte_exact=True, material_aliases_inferred_from_coordinates=False,
        nonidentity_material_vertices=nonidentity_material,
        patches=results, source_modified=False,
        remaining='Independent topology, material/contact, CT and new-geometry distortion checks; whole-sheet visual review.')
    with Path(destination).open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    audit(sys.argv[1], sys.argv[2], sys.argv[3])
