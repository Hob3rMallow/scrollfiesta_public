"""Find original-source candidates for measured close-up boundary vertices.

Read-only analysis: a nearby triangle is a candidate, not a material-identity
certificate. Every chart with a triangle inside the search radius is reported,
including competing layers. Retained chart labels are never used for lookup.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from scipy.spatial import cKDTree

from closeup_patch_compose_audit import mesh


RECORD = np.dtype([
    ('chart', '<i4'), ('pad', '<i4'), ('v0', '<u8'), ('v1', '<u8'),
    ('f0', '<u8'), ('f1', '<u8'), ('lo', '<f8', (3,)),
    ('hi', '<f8', (3,)), ('uvlo', '<f8', (2,)), ('uvhi', '<f8', (2,)),
])


def pin(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=digest)


def stamp(path):
    info = path.stat()
    return dict(path=str(path.resolve()), bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def source_index(path):
    with path.open('rb') as stream:
        h = struct.unpack('<8s4I5Q', stream.read(64))
    magic, version, endian, flags, size, nv, nf, vo, uo, fo = h
    assert (magic, version, endian, size) == (b'VESMESH1', 1, 0x01020304, 64)
    assert flags & 1 and vo == 64 and uo == vo + 12 * nv
    assert fo == uo + (16 if flags & 2 else 8) * nv
    assert path.stat().st_size == fo + 12 * nf
    index = Path(str(path) + '.chartidx')
    with index.open('rb') as stream:
        ih = struct.unpack('<8sIIQQQQqQ', stream.read(64))
    assert ih[:3] == (b'VMCHIDX1', 1, flags)
    assert ih[3:6] == (nv, nf, path.stat().st_size)
    assert ih[6] == 4 * nv and ih[7] == int(path.stat().st_mtime)
    assert index.stat().st_size == 64 + RECORD.itemsize * ih[8]
    records = np.memmap(index, RECORD, 'r', 64, (ih[8],))
    return dict(flags=flags, nv=nv, nf=nf, vo=vo, uo=uo, fo=fo), records


def closest(point, triangles):
    """Closest point on each complete triangle; deterministic face-order ties."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, point - a
    d00 = np.einsum('ij,ij->i', ab, ab)
    d01 = np.einsum('ij,ij->i', ab, ac)
    d11 = np.einsum('ij,ij->i', ac, ac)
    d20 = np.einsum('ij,ij->i', ap, ab)
    d21 = np.einsum('ij,ij->i', ap, ac)
    det = d00 * d11 - d01 * d01
    v = np.divide(d11 * d20 - d01 * d21, det, out=np.zeros_like(det), where=det > 0)
    w = np.divide(d00 * d21 - d01 * d20, det, out=np.zeros_like(det), where=det > 0)
    bary = np.column_stack((1 - v - w, v, w))
    valid = (det > 0) & (v >= 0) & (w >= 0) & (v + w <= 1)
    projected = a + v[:, None] * ab + w[:, None] * ac
    best = np.where(valid, np.sum((projected - point) ** 2, axis=1), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        edge = triangles[:, j] - triangles[:, i]
        den = np.einsum('ij,ij->i', edge, edge)
        t = np.clip(np.divide(np.einsum('ij,ij->i', point - triangles[:, i], edge),
                              den, out=np.zeros_like(den), where=den > 0), 0, 1)
        q = triangles[:, i] + t[:, None] * edge
        distance = np.sum((q - point) ** 2, axis=1)
        use = distance < best
        best[use], projected[use] = distance[use], q[use]
        eb = np.zeros_like(bary)
        eb[:, i], eb[:, j] = 1 - t, t
        bary[use] = eb[use]
    k = int(np.argmin(best))
    return k, float(best[k]), projected[k], bary[k]


def queries(prefix, boundary_path, face_path=None):
    xyz, _, faces = mesh(str(prefix) + '.vmesh')
    uv = np.fromfile(str(prefix) + '.frame_uv.f64', '<f8').reshape(-1, 2)
    attr = np.fromfile(str(prefix) + '.attr.u8', 'u1')
    tags = np.fromfile(str(prefix) + '.chart.i32', '<i4')
    normal = np.fromfile(str(prefix) + '.normal.f32', '<f4').reshape(-1, 3)
    vertex_ids = np.fromfile(str(prefix) + '.source_vertex.i32', '<i4')
    face_ids = np.fromfile(face_path or str(prefix) + '.source_face.i32', '<i4')
    boundary = np.fromfile(boundary_path, '<i4').reshape(-1, 3)
    assert np.all(vertex_ids[1:] > vertex_ids[:-1])
    assert np.all(face_ids[1:] > face_ids[:-1])
    assert len(face_ids) == len(faces)
    owners = np.searchsorted(face_ids, boundary[:, 2])
    assert np.all(owners < len(face_ids))
    assert np.array_equal(face_ids[owners], boundary[:, 2])
    observed = np.all(np.isin(attr[faces[owners]], (1, 3)), axis=1)
    local = np.unique(faces[owners[observed]])
    assert len(local) and len(uv) == len(xyz) == len(attr) == len(tags) == len(normal)
    return dict(xyz=np.asarray(xyz[local], dtype=float), uv=uv[local],
                normal=np.asarray(normal[local], dtype=float), attr=attr[local],
                tag=tags[local], parent_vertex=vertex_ids[local], local_vertex=local,
                boundary_edges=int(observed.sum()))


def run(args):
    started = time.monotonic()
    source, prefix, out = args.source.resolve(), args.patch.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_stamps = [stamp(source), stamp(Path(str(source) + '.chartidx'))]
    input_pins = [pin(__file__), pin(args.boundary)] + [pin(str(prefix) + ext) for ext in (
        '.vmesh', '.frame_uv.f64', '.attr.u8', '.chart.i32', '.normal.f32',
        '.source_vertex.i32', '.source_face.i32')]
    if args.face_ids:
        input_pins.append(pin(args.face_ids))
    q = queries(prefix, args.boundary, args.face_ids)
    h, records = source_index(source)
    tree = cKDTree(q['xyz'])
    radius = float(args.radius)
    low, high = q['xyz'].min(axis=0) - radius, q['xyz'].max(axis=0) + radius
    selected = np.flatnonzero(np.all(records['hi'] >= low, axis=1) &
                              np.all(records['lo'] <= high, axis=1) & (records['f1'] > records['f0']))
    assert np.isfinite(radius) and radius > 0
    fields = ['query', 'parent_vertex', 'local_vertex', 'retained_tag', 'attr', 'frame_u', 'frame_v',
              'world_z', 'world_y', 'world_x', 'original_chart', 'record', 'original_face',
              'b0', 'b1', 'b2', 'source_u', 'source_v', 'source_z', 'source_y', 'source_x',
              'distance', 'normal_displacement', 'tangent_displacement', 'abs_normal_dot']
    count = np.zeros(len(q['xyz']), dtype=np.int64)
    chart_stats, payload_pins = [], []
    bytes_read, rows, tested_records = 0, 0, 0
    with source.open('rb') as stream, (out / 'candidates.csv').open('x', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for index in selected:
            r = records[index]
            centre = (r['lo'] + r['hi']) * 0.5
            bound = np.linalg.norm(r['hi'] - centre) + radius
            proposed = np.array(sorted(tree.query_ball_point(centre, np.nextafter(bound, np.inf))), dtype=np.int64)
            if not len(proposed):
                continue
            delta = np.maximum(np.maximum(r['lo'] - q['xyz'][proposed], q['xyz'][proposed] - r['hi']), 0)
            proposed = proposed[np.sum(delta * delta, axis=1) <= np.nextafter(radius * radius, np.inf)]
            if not len(proposed):
                continue
            tested_records += 1
            v0, v1, f0, f1 = [int(r[name]) for name in ('v0', 'v1', 'f0', 'f1')]
            payload = []
            for offset, size in ((h['vo'] + 12 * v0, 12 * (v1 - v0)),
                                 (h['uo'] + (16 if h['flags'] & 2 else 8) * v0,
                                  (16 if h['flags'] & 2 else 8) * (v1 - v0)),
                                 (h['fo'] + 12 * f0, 12 * (f1 - f0))):
                stream.seek(offset)
                data = stream.read(size)
                assert len(data) == size
                payload.append(data)
                bytes_read += size
            xyz = np.frombuffer(payload[0], '<f4').reshape(-1, 3)
            uv = np.frombuffer(payload[1], '<f8' if h['flags'] & 2 else '<f4').reshape(-1, 2)
            faces = np.frombuffer(payload[2], '<i4').reshape(-1, 3).astype(np.int64) - v0
            assert faces.min() >= 0 and faces.max() < len(xyz)
            tri = np.asarray(xyz[faces], dtype=float)
            centres = tri.mean(axis=1)
            max_radius = np.linalg.norm(tri - centres[:, None, :], axis=2).max()
            tri_tree = cKDTree(centres)
            hits, distances, normals = [], [], []
            for qi in proposed:
                candidates = np.array(sorted(tri_tree.query_ball_point(q['xyz'][qi],
                    np.nextafter(radius + max_radius, np.inf))), dtype=np.int64)
                if not len(candidates):
                    continue
                k, squared, point, bary = closest(q['xyz'][qi], tri[candidates])
                if squared > radius * radius:
                    continue
                face = int(candidates[k])
                n = np.cross(tri[face, 1] - tri[face, 0], tri[face, 2] - tri[face, 0])
                norm = float(np.linalg.norm(n))
                if norm == 0:
                    raise ValueError('Degenerate original triangle cannot establish a source candidate')
                n /= norm
                displacement = q['xyz'][qi] - point
                nd = float(np.dot(displacement, n))
                tangent = math.sqrt(max(0, squared - nd * nd))
                qn = float(np.linalg.norm(q['normal'][qi]))
                dot = abs(float(np.dot(q['normal'][qi], n))) / qn if qn else float('nan')
                source_uv = bary @ uv[faces[face]]
                writer.writerow([int(qi), int(q['parent_vertex'][qi]), int(q['local_vertex'][qi]),
                    int(q['tag'][qi]), int(q['attr'][qi]), *q['uv'][qi], *q['xyz'][qi],
                    int(r['chart']), int(index), f0 + face, *bary, *source_uv, *point,
                    math.sqrt(squared), nd, tangent, dot])
                count[qi] += 1
                rows += 1
                hits.append(int(qi)); distances.append(math.sqrt(squared)); normals.append(dot)
            if hits:
                payload_pins.append(dict(record=int(index), chart=int(r['chart']),
                    vertex_first=v0, vertices=v1-v0, face_first=f0, faces=f1-f0,
                    sha256=[hashlib.sha256(value).hexdigest() for value in payload]))
                # Ranking summaries are diagnostics, never admission thresholds.
                chart_stats.append(dict(chart=int(r['chart']), record=int(index), queries=len(hits),
                    query_ids=hits, distance_quantiles=np.quantile(distances, [0, .5, .9, 1]).tolist(),
                    normal_dot_quantiles=np.quantile(normals, [0, .5, 1]).tolist(),
                    frame_bounds=[q['uv'][hits].min(axis=0).tolist(), q['uv'][hits].max(axis=0).tolist()]))
    assert source_stamps == [stamp(source), stamp(Path(str(source) + '.chartidx'))]
    assert all(pin(item['path']) == item for item in input_pins)
    report = dict(schema='original-source-boundary-candidates-v1', passed=True,
        geometry_modified=False, admitted_geometry=False, retained_chart_labels_used_for_lookup=False,
        search_radius_vox=radius, search_radius_is_not_admission_threshold=True,
        candidate_rule='Every original chart whose complete triangles approach a query within the radius; '
            'conservative bounding spheres only accelerate enumeration. Closest complete triangle per chart/query.',
        material_identity='Unresolved: distributed source correspondences, source topology and competing-layer '
            'evidence are required before acquiring any candidate.',
        queries=len(count), genuine_DATA_owner_edges=q['boundary_edges'],
        query_candidate_histogram={str(int(k)):int(v) for k,v in zip(*np.unique(count, return_counts=True))},
        queries_without_candidates=np.flatnonzero(count == 0).tolist(),
        candidate_rows=rows, source_records_read=tested_records, source_payload_bytes_read=bytes_read,
        charts=sorted(chart_stats, key=lambda row: (-row['queries'], row['chart'])),
        source_stamps=source_stamps, source_payloads=payload_pins, inputs=input_pins,
        candidates=pin(out / 'candidates.csv'), seconds=time.monotonic()-started)
    with (out / 'audit.json').open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({key:report[key] for key in ('queries', 'candidate_rows', 'source_records_read',
        'source_payload_bytes_read', 'query_candidate_histogram', 'seconds')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--patch', type=Path, required=True)
    parser.add_argument('--boundary', type=Path, required=True)
    parser.add_argument('--face-ids', type=Path,
                        help='Explicit parent-face IDs when the boundary belongs to a later face-number namespace')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--radius', type=float, default=8.0)
    run(parser.parse_args())
