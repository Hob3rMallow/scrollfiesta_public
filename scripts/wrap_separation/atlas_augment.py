"""Append well-supported, directly observed Atlas faces to fixed F0 meshes.

Run on a frozen atlas_mesh_first receipt and the exact input tiles. No winding
or ink labels enter the decision. Output is world-space geometry. The F0
prefix is unchanged, new components remain disjoint, and their local UVs are
never passed off as coordinates in the placed layout.
"""
import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from atlas_late_fit import _read_mesh, lattice
from atlas_mesh_first import _fingerprint, digest, load_tile, run_tiles
from atlas_mesh_sequence import Mesh


def _direct(c, faces):
    """A refit may change the diagonal or coarsen across a missing cell.

    Require an entirely observed rectangle beneath each exported triangle.
    This also covers either diagonal of a complete observation quad.
    """
    n = int(c['observed'])
    uv = c['uv']
    observed = c['faces'][(c['faces'] < n).all(1)]
    if (uv % 2).any() or not (np.ptp(uv[observed], axis=1) == 2).all():
        raise ValueError("invalid source lattice")
    cells = Counter(map(tuple, uv[observed].min(axis=1).astype(int)))
    keep = (faces < n).all(1)
    for i in np.flatnonzero(keep):
        q = uv[faces[i]].astype(int)
        a, b = q.min(0)
        x, y = q.max(0)
        keep[i] = (a < x and b < y and
                   all(cells[u, v] == 2 for u in range(a, x, 2) for v in range(b, y, 2)))
    return keep


def _connected(faces):
    if not len(faces):
        return np.zeros(0, bool)
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    order = np.lexsort(edges.T)
    pairs = np.flatnonzero((edges[order[1:]] == edges[order[:-1]]).all(1))
    n = len(faces)
    graph = coo_matrix((np.ones(len(pairs)), (order[pairs] % n, order[pairs+1] % n)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels == np.bincount(labels).argmax()


def _supported_front(uv, faces, starts):
    """Count consecutive retained rim edges after every trim and refit.

    A stepped rim can turn one lattice corner. Its two legs must still
    be edges of the *retained* surface. A nearby point is insufficient.
    """
    neighbors = {}
    for tri in faces:
        for a, b in zip(tri, (tri[1], tri[2], tri[0])):
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
    run = longest = 0
    for a, b in zip(starts, starts[1:]):
        first = neighbors.get(a, set())
        connected = b in first
        if not connected and np.all(abs(uv[a]-uv[b]) == 2):
            connected = any(np.abs(uv[a]-uv[j]).sum() == 2 and np.abs(uv[b]-uv[j]).sum() == 2
                            for j in first.intersection(neighbors.get(b, set())))
        run = run+1 if connected else 0
        longest = max(longest, run)
    return longest


def _profile_point(uv, xyz, normals, faces, at, index):
    """Recover the exact UV location when a fit coarsens a control ray."""
    j = index.get(tuple(at))
    if j is not None:
        return xyz[j], normals[j]
    # Interpolate only inside the actual output topology. A missing face
    # cannot be replaced with a nearest vertex on one side of a hole.
    a, b, d = uv[faces].astype(float).transpose(1, 0, 2)
    b, d, p = b-a, d-a, at-a
    det = b[:, 0]*d[:, 1]-b[:, 1]*d[:, 0]
    if (det <= 0).any():
        return None
    s = (p[:, 0]*d[:, 1]-p[:, 1]*d[:, 0])/det
    t = (b[:, 0]*p[:, 1]-b[:, 1]*p[:, 0])/det
    hit = np.flatnonzero((s >= 0) & (t >= 0) & (s+t <= 1))
    if not len(hit):
        return None
    weights = np.column_stack((1-s[hit]-t[hit], s[hit], t[hit]))
    x = np.einsum('ij,ijk->ik', weights, xyz[faces[hit]].astype(float))
    n = np.einsum('ij,ijk->ik', weights, normals[faces[hit]])
    length = np.linalg.norm(n[0])
    if length < 1.e-8 or np.ptp(x, axis=0).max() > 1.e-6 or np.ptp(n, axis=0).max() > 1.e-6:
        return None
    return x[0], n[0]/length


def profile_floor(layout, c, xyz, ref, normals, faces):
    """Lower decile of neighboring CT profile correlations at both shoulders.

    Use only even offsets along local normals. Leave odd depths for audit.
    A missing point, missing CT or constant profile gives no evidence.
    """
    uv = c['uv'][ref]
    index = {tuple(q): i for i, q in enumerate(uv)}
    samples = {}
    pairs = [[], []]
    for a, b in zip(c['starts'], c['terminal']):
        start, end = c['uv'][[a, b]]
        span = np.abs(end-start).sum()/2
        if span < 2 or np.count_nonzero(end-start) != 1:
            raise ValueError("invalid control ray")
        step = (end-start)/span
        for k, (p, q) in enumerate(((start, start+step), (end-step, end))):
            for point in (p, q):
                if tuple(point) not in samples:
                    sample = _profile_point(uv, xyz, normals, faces, point, index)
                    if sample is None:
                        return None
                    samples[tuple(point)] = sample
            pairs[k].append((tuple(p), tuple(q)))
    lookup = {pt: j for j, pt in enumerate(samples)}
    local = np.array([[[lookup[p], lookup[q]] for p, q in group] for group in pairs])
    positions, directions = np.asarray(list(samples.values())).transpose(1, 0, 2)
    coords = (positions[:, None, :]-layout.profile_origin
              + directions[:, None, :]*np.arange(-10, 11, 2)[None, :, None])
    v = map_coordinates(layout.profile_ct, coords.transpose(2, 0, 1), output='f8', order=1, cval=0.)
    if not (v > 0).all():
        return None
    v -= v.mean(axis=1, keepdims=True)
    length = np.linalg.norm(v, axis=1)
    if not np.all(length > 1.e-8):
        return None
    z = (v/length[:, None])[local]
    return np.quantile((z[:, :, 0]*z[:, :, 1]).sum(-1), .10, axis=1).tolist()


def _fitted(root, rec, rows):
    """Resolve the native reference map and normals before control removal."""
    folder = root/'joint/fit/level3'
    x, u, t = _read_mesh(folder/'fit_ribbon_world.vmesh')
    ref = np.fromfile(folder/'reference_vertex.i32', '<i4')
    ids = np.fromfile(folder/'fit_ribbon_material_identity.i32', '<i4')
    fit = Mesh(x, t, ids, u)
    normals = np.zeros_like(x, dtype=float)
    cross = np.cross(x[t[:, 1]]-x[t[:, 0]], x[t[:, 2]]-x[t[:, 0]])
    for i in range(3):
        np.add.at(normals, t[:, i], cross)
    norm = np.linalg.norm(normals, axis=1)
    if (norm < 1.e-8).any() or len(ref) != len(x):
        raise ValueError("invalid fitted normals or references")
    fitted = {}
    offset = 0
    for k in rec['selected']:
        path = root/f'controls_{k}.npz'
        if digest(path) != rows[k]['controls']:
            raise ValueError("control data changed")
        with np.load(path, allow_pickle=False) as source:
            c = dict(source)
        local = ids == k
        r = ref[local]-offset
        offset += len(c['xyz'])
        if ((r < 0).any() or (r >= len(c['xyz'])).any() or len(np.unique(r)) != len(r)
                or not np.array_equal(fit.uv[local], c['uv'][r])):
            raise ValueError("invalid source correspondence")
        if k in rec['emitted']:
            triangles = t[ids[t[:, 0]] == k]
            local_faces = np.searchsorted(np.flatnonzero(local), triangles)
            fitted[k] = (c, x[local], r, normals[local]/norm[local, None], local_faces)
    return fitted


def _appendable(layout, row, fitted, extra, ref, inferred, decision, verified):
    c, x, r, normals, triangles = fitted
    k, region = row['patch'], row['region']
    measured = layout.measured.mesh
    if int(c['region']) != region or len(c['starts']) != len(c['terminal']) or len(c['terminal']) != row['edges']+1:
        raise ValueError("invalid anchor identity")
    f = measured.faces[c['source_face']]
    anchors = np.einsum('ij,ijk->ik', c['weights'], measured.xyz[f]).astype('f4')
    address = np.full(len(c['xyz']), -1, int)
    address[r] = np.arange(len(r))
    pinned = address[c['terminal']]
    if ((pinned < 0).any() or (measured.owner[f] != region).any()
            or not np.array_equal(anchors, x[pinned]) or not np.array_equal(anchors, c['xyz'][c['terminal']])):
        raise ValueError("changed or unverified measured anchor")
    indices = np.flatnonzero(extra.owner[extra.faces[:, 0]] == k)
    used = np.unique(extra.faces[indices])
    src = ref[used]
    if ((src < 0).any() or (src >= len(address)).any() or (address[src] < 0).any()
            or not np.array_equal(extra.xyz[used], x[address[src]])
            or not np.array_equal(extra.uv[used], c['uv'][src]) or np.isin(src, c['terminal']).any()):
        raise ValueError("supplement does not match the fitted observations")
    faces = ref[extra.faces[indices]]
    if not np.array_equal(inferred[indices], (faces >= int(c['observed'])).any(1)):
        raise ValueError("invalid inferred-face flags")
    indices = indices[_direct(c, faces)]
    if verified is not None:
        selected = np.asarray(verified['faces'])
        if (selected.ndim != 1 or selected.dtype.kind not in 'iu' or not len(selected)
                or len(set(selected)) != len(selected) or not np.isin(selected, indices).all()
                or not verified['winding'] or not verified['queries']):
            raise ValueError("invalid independent review")
        indices = selected
        decision.update(winding=verified['winding'], queries=verified['queries'])
    indices = indices[_connected(extra.faces[indices])]
    decision.update(observed_faces=len(indices))
    if len(indices) < 8:
        return 'insufficient_direct_faces'
    decision['retained_edges'] = _supported_front(c['uv'], ref[extra.faces[indices]], c['starts'])
    if decision['retained_edges'] < 2:
        return 'disconnected_rim'
    if row['edges'] < (3 if verified is None else 2):
        return 'narrow_support'
    scores = profile_floor(layout, c, x, r, normals, triangles)
    decision['ct_p10'] = scores
    if scores is None or min(scores) < (.75 if verified is None else .60):
        return 'weak_shoulder'
    mesh = Mesh(extra.xyz, extra.faces[indices], extra.owner)
    samples = np.unique(lattice(mesh)[0], axis=0)
    # Spacing 1.5 gives a covering radius below .87. Leave a full extra
    # voxel above the review-stage one-voxel minimum for automatic export.
    clearance = 2.91 if verified is None else 1.91
    if (any(barrier.nearby(samples, clearance).any() for barrier in
            [layout.primary, layout.measured, *layout.prior]) or layout._touches_reserved(samples, clearance)):
        return 'thin_clearance'
    return indices, samples


def _write_tile(folder, base, extra, region, ref, indices):
    """Write a world-only VESMESH1 with a reversible F0 prefix."""
    folder.mkdir()
    ids, local = np.unique(extra.faces[indices].ravel(), return_inverse=True)
    n, f = len(base.xyz), len(base.faces)
    if base.xyz.dtype != np.float32 or n+len(ids) > np.iinfo('i4').max:
        raise ValueError("the base must be representable exactly")
    xyz = np.vstack((base.xyz, extra.xyz[ids])).astype('<f4')
    tri = np.vstack((base.faces, local.reshape(-1, 3)+n)).astype('<i4')
    if not np.array_equal(tri[:f], base.faces) or (tri[f:] < n).any():
        raise ValueError("F0 identity changed or the addition was welded")
    header = struct.pack('<8s4I5Q', b'VESMESH1', 1, 0x01020304, 0, 64, len(xyz), len(tri),
                         64, 0, 64+xyz.nbytes)
    path = folder/'augmented.vmesh'
    with path.open('wb') as stream:
        stream.write(header)
        xyz.tofile(stream)
        tri.tofile(stream)
    # Sidecar addresses are relative to the supplement, control archives and
    # original F0 mesh identified in the manifest. Only additions have UVs.
    side = dict(f0_component=base.owner, patch=extra.owner[ids], region=region[ids],
                observation=ref[ids], uv=extra.uv[ids], supplement_vertex=ids, supplement_face=indices)
    np.savez(folder/'provenance.npz', **side)
    with path.open('rb') as stream:
        if (stream.read(64) != header or not np.array_equal(np.fromfile(stream, '<f4', xyz.size), xyz.ravel())
                or not np.array_equal(np.fromfile(stream, '<i4'), tri.ravel())):
            raise ValueError("geometry failed readback")
    with np.load(folder/'provenance.npz') as saved:
        if any(not np.array_equal(a, saved[k]) for k, a in side.items()):
            raise ValueError("provenance failed readback")
    return dict(f0_vertices=n, f0_faces=f, added_vertices=len(ids), added_faces=len(indices),
                patches=np.unique(extra.owner[ids]).tolist(), hashes={p.name: digest(p) for p in folder.iterdir()})


def augment_tiles(tiles, load, receipt, destination, *, review=None):
    """Revalidate a frozen fit and materialize only changed F0 tiles.

    Optional independent review restricts the output to explicit, verified
    supplement faces. It also allows narrower supports with public backing.
    Both paths keep all original layout and ownership vetoes.
    """
    receipt, dest = Path(receipt), Path(destination)
    root = receipt.parent
    stamp = digest(receipt)
    rec = json.loads(receipt.read_bytes())
    tiles = list(tiles)
    if rec['stage'] != 'review_only' or len(tiles) != len(rec['sources']):
        raise ValueError("invalid fit receipt or tile count")
    manifest = dict(stage='augmented_world', receipt=stamp, source=str(receipt.resolve()),
                    policy='automatic', decisions={}, changed={}, unchanged=[])
    if review is not None:
        manifest.update(policy='reference_review', review=digest(review))
        review = json.loads(Path(review).read_bytes())
        if review['receipt'] != stamp or not set(map(int, review['approved'])).issubset(rec['emitted']):
            raise ValueError("review refers to another fit")
    dest.mkdir(parents=True, exist_ok=False)
    if rec['emitted']:
        folder = root/'supplement'
        expected = {'extra.vmesh', 'extra_material_identity.i32', 'extra_region.i32',
                    'extra_inferred_face.u8', 'extra_observation.i32'}
        if set(rec['hashes']) != expected or any(digest(folder/k) != v for k, v in rec['hashes'].items()):
            raise ValueError("missing or changed supplement")
        xyz, uv, faces = _read_mesh(folder/'extra.vmesh')
        extra = Mesh(xyz, faces, np.fromfile(folder/'extra_material_identity.i32', '<i4'), uv)
        region = np.fromfile(folder/'extra_region.i32', '<i4')
        ref = np.fromfile(folder/'extra_observation.i32', '<i4')
        inferred = np.fromfile(folder/'extra_inferred_face.u8', 'u1')
        rows = {r['patch']: r for r in rec['patches']}
        if (len(region) != len(xyz) or len(ref) != len(xyz) or len(inferred) != len(faces)
                or set(extra.owner) != set(rec['emitted']) or any(
                    rows[k]['decision'] != 'review' or not (region[extra.owner == k] == rows[k]['region']).all()
                    for k in rec['emitted'])):
            raise ValueError("invalid supplement identity")
        fitted = _fitted(root, rec, rows)

    accepted = []
    for i, tile in enumerate(tiles, 1):
        keys = [k for k in rec['emitted'] if rows[k]['tile'] == i]
        if not keys:
            manifest['unchanged'].append(i)
            continue
        layout, evidence = load(tile)
        source = rec['sources'][str(i)]
        if not np.array_equal(source['origin'], layout.origin) or source['digest'] != _fingerprint(layout, evidence):
            raise ValueError("the measured layout, CT or observations changed since fitting")
        layout.reserve(evidence)
        # Only admission uses CT beyond the fit tile. Record this separately
        # so a verified halo can be supplied to an existing frozen fit.
        if layout.profile_ct is not layout.ct:
            manifest.setdefault('profile_context', {})[i] = dict(
                origin=layout.profile_origin.tolist(), shape=layout.profile_ct.shape,
                sha256=hashlib.sha256(np.ascontiguousarray(layout.profile_ct)).hexdigest())
        parts = []
        for k in keys:
            log = manifest['decisions'][k] = dict(tile=i, region=rows[k]['region'])
            verified = None
            if review is not None:
                verified = review['approved'].get(str(k))
                if verified is None:
                    log.update(decision='withheld_by_review')
                    continue
            result = _appendable(layout, rows[k], fitted[k], extra, ref, inferred, log, verified)
            if isinstance(result, str):
                log.update(decision=result)
                continue
            indices, points = result
            limit = 2.81 if review else 3.81
            if any(np.isfinite(tree.query(points, distance_upper_bound=limit)[0]).any() for tree in accepted):
                log.update(decision='competing_patch')
                continue
            accepted.append(cKDTree(points))
            parts.append(indices)
            log.update(decision='added')
        if parts:
            manifest['changed'][i] = _write_tile(dest/f'tile_{i:04}', layout.primary.mesh,
                                                 extra, region, ref, np.concatenate(parts))
        else:
            manifest['unchanged'].append(i)
        del layout, evidence
    if set(manifest['decisions']) != set(rec['emitted']) or digest(receipt) != stamp:
        raise ValueError("incomplete or changed fit receipt")
    tmp = dest/'manifest.partial'
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    tmp.replace(dest/'manifest.json')
    return manifest


def fit_and_augment(tiles, load, engine, destination, threads=2):
    """Fixed F0, four sampling origins, one final fit, then automatic admission."""
    tiles, dest = list(tiles), Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    run_tiles(tiles, load, engine, dest/'fit', threads, phases=4)
    return augment_tiles(tiles, load, dest/'fit/receipt.json', dest/'automatic')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--receipt', type=Path)
    source.add_argument('--engine', type=Path)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('tiles', type=Path, nargs='+')
    args = parser.parse_args()
    if args.engine:
        if args.review:
            parser.error('independent review requires the matching --receipt')
        result = fit_and_augment(args.tiles, load_tile, args.engine, args.out, args.threads)
    else:
        result = augment_tiles(args.tiles, load_tile, args.receipt, args.out, review=args.review)
    print(sum(r['added_faces'] for r in result['changed'].values()), 'direct Atlas faces added')
