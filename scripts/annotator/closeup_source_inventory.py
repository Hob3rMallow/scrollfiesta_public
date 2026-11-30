"""Extend a source inventory using witnessed cube neighbors and exact aliases.

Only existing original mesh payloads are copied. A cube lookup is never a join.
Source vertices must match their original cube-local vertex IDs bit for bit.
"""
import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np

from closeup_original_correspondence import pin, source_index, stamp
from refined_charts import source_chart


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def extend(old_path, frontier_path, output, names, mesh_root=None):
    started = time.monotonic()
    old = json.loads(old_path.read_text())
    if mesh_root is None:
        prior = next((row['canonical']['path'] for row in old.get('new_cubes', [])
                      if row.get('canonical', {}).get('path')), None)
        if prior is None:
            raise ValueError('Supply --mesh-root with the directory containing the original cube meshes.')
        mesh_root = Path(prior).parents[2]
    frontier = json.loads(frontier_path.read_text())
    requests = [row for row in frontier['requests'] if row['cube'] in names]
    assert {row['cube'] for row in requests} == set(names)
    assert all(row['exact_boundary_edges'] > 0 for row in requests)
    requested = {tuple(row['origin_zyx']) for row in requests}
    for row in old['charts']:
        for payload in row['payloads']:
            assert pin(payload['path']) == payload
    source = Path(old['source_stamps'][0]['path'])
    header, records = source_index(source)
    labels = {name: np.memmap(source.parent / ('stage6_repaired_' + name + '.i32'),
        '<i4', 'r', 0, (header['nv'],)) for name in ('cube', 'chart', 'source_vertex', 'parity')}
    for item in old['source_stamps'] + old['label_stamps']:
        assert stamp(Path(item['path'])) == item
    record_cubes = np.asarray(labels['cube'][records['v0'].astype(np.int64)])
    candidates = np.zeros(len(records), bool)
    for origin in requested:
        low = np.array(origin)
        candidates |= np.all(records['hi'] >= low, axis=1) & np.all(records['lo'] <= low + 128, axis=1)
    old_cubes = {row['cube'] for row in old['cubes']}
    old_charts = {row['chart'] for row in old['charts']}
    output.mkdir()
    inputs = output / 'inputs'
    inputs.mkdir()
    (output / 'result').mkdir()
    charts, cubes = list(old['charts']), list(old['cubes'])
    bindings, added = [], []
    with source.open('rb') as stream:
        for cube in sorted(np.unique(record_cubes[candidates])):
            indices = np.flatnonzero(record_cubes == cube)
            low = records[indices]['lo'].min(axis=0)
            high = records[indices]['hi'].max(axis=0)
            origin = (128 * np.floor((low + high) / 256)).astype(int)
            if tuple(origin) not in requested:
                continue
            assert int(cube) not in old_cubes
            name = 'z%05d_y%05d_x%05d' % tuple(origin)
            canonical = mesh_root / name / (name + '_all_obj') / (name + '_step12_final_all.vmesh')
            with canonical.open('rb') as source_stream:
                ch = struct.unpack('<8s4I5Q', source_stream.read(64))
            assert ch[0] == b'VESMESH1' and canonical.stat().st_size == ch[9] + 12 * ch[6]
            original = np.memmap(canonical, '<f4', 'r', ch[7], (ch[5], 3))
            count = 0
            for index in indices:
                record = records[index]
                v0, v1, f0, f1 = [int(record[key]) for key in ('v0', 'v1', 'f0', 'f1')]
                chart = int(record['chart'])
                assert chart not in old_charts
                assert np.all(labels['cube'][v0:v1] == cube) and np.all(labels['chart'][v0:v1] == chart)
                raw = []
                for offset, size in ((header['vo'] + 12*v0, 12*(v1-v0)),
                        (header['uo'] + 16*v0, 16*(v1-v0)), (header['fo'] + 12*f0, 12*(f1-f0))):
                    stream.seek(offset)
                    data = stream.read(size)
                    assert len(data) == size
                    raw.append(data)
                xyz = np.frombuffer(raw[0], '<f4').reshape(-1, 3)
                faces = np.frombuffer(raw[2], '<i4').reshape(-1, 3) - v0
                aliases = np.asarray(labels['source_vertex'][v0:v1])
                parity = np.asarray(labels['parity'][v0:v1])
                # (2026-11-16, engine lqa10) an exactly refined chart has vertices without a source id (-1): its source
                # payload is its own leading vertices and its recovered source faces (refined_charts.py); the
                # refinement's added vertices are no original payload and are not copied
                level = 0
                if np.any(aliases < 0):
                    level, nv0, faces = source_chart(xyz, faces, aliases)
                    raw = [raw[0][:12*nv0], raw[1][:16*nv0], None]
                    xyz, aliases, parity = xyz[:nv0], aliases[:nv0], parity[:nv0]
                assert np.all((aliases >= 0) & (aliases < len(original)))
                assert np.array_equal(xyz.view('<u4'), original[aliases].view('<u4')), (cube, chart)
                assert not len(faces) or np.all((faces >= 0) & (faces < len(xyz)))
                prefix = inputs / ('chart_' + str(chart))
                payloads = []
                for suffix, data in (('xyz.f32', raw[0]), ('uv.f64', raw[1]),
                        ('faces.i32', faces.astype('<i4').tobytes()), ('source_vertex.i32', aliases.tobytes()),
                        ('parity.i32', parity.tobytes())):
                    path = Path(str(prefix) + '.' + suffix)
                    with path.open('xb') as target:
                        target.write(data)
                    payloads.append(pin(path))
                charts.append(dict(local_id=len(charts), record_index=int(index), chart=chart,
                    cube=int(cube), origin=origin.tolist(), cube_id=name, nv=len(xyz), nf=len(faces),
                    v0=v0, f0=f0, refined_level=level, export_nv=v1-v0, export_nf=f1-f0, payloads=payloads))
                added.append(chart)
                count += len(xyz)
            cubes.append(dict(cube=int(cube), origin=origin.tolist()))
            bindings.append(dict(cube=int(cube), origin_zyx=origin.tolist(), canonical=pin(canonical),
                charts=len(indices), exact_alias_vertices=count))
    for item in old['source_stamps'] + old['label_stamps']:
        assert stamp(Path(item['path'])) == item
    lineage = dict(schema='adaptive-original-source-inventory-v1', label=old['label'],
        seed_chart=old['seed_chart'], seed_cube=old['seed_cube'],
        source_stamps=old['source_stamps'], label_stamps=old['label_stamps'], charts=charts, cubes=cubes,
        previous_inventory=pin(old_path), frontier=pin(frontier_path), requests=requests,
        new_cubes=bindings, new_charts=added, source_geometry_unchanged=True,
        requested_origins_without_source_records=[list(origin) for origin in sorted(requested -
            {tuple(row['origin_zyx']) for row in bindings})],
        material_membership_qualified=False, geometry_acquired=False, seconds=time.monotonic()-started)
    write(output / 'lineage.json', lineage)
    write(inputs / 'seam.json', dict(charts=charts, cubes=cubes, span_sampling_model=1,
        provenance=pin(output / 'lineage.json')))
    print(json.dumps(dict(charts=len(charts), cubes=len(cubes), new_charts=len(added),
        new_cubes=len(bindings), seconds=lineage['seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'frontier', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cube', action='append', required=True)
    parser.add_argument('--mesh-root', type=Path, help='Original mesh dump (defaults to the mesh location in the previous inventory)')
    args = parser.parse_args()
    extend(args.previous, args.frontier, args.output, args.cube, args.mesh_root)
