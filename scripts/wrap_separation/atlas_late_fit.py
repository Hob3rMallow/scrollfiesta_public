"""Screen new Atlas geometry against fixed meshes, then fit the supported set once.

The artifacts are additive. The original F0 and placed hybrid meshes never enter
the optimizer as free vertices. Terminal samples taken on the measured hybrid
stay pinned. The control strip is excluded from the importable supplement.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from atlas_extra_surface import extract, trace_candidates
from atlas_mesh_sequence import Mesh, PlacedSupport, Policy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def lattice(mesh):
    """At spacing 1.5 each point of a face is within 1.5/sqrt(3) of a sample."""
    tri = mesh.xyz[mesh.faces].astype(float)
    edges = np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2)
    divisions = np.ceil(edges.max(axis=1)/1.5).astype(int)
    if not len(tri) or (divisions < 1).any() or (divisions > 128).any():
        raise ValueError("invalid extent for a supplemental triangle")
    points, indices = [], []
    for n in np.unique(divisions):
        index = np.flatnonzero(divisions == n)
        weights = np.array([[i, j, n-i-j] for i in range(n+1) for j in range(n+1-i)])/n
        points.append((weights @ tri[index]).reshape(-1, 3))
        indices.append(np.repeat(index, len(weights)))
    return np.vstack(points), np.concatenate(indices)


def _distance2(p, tri):
    # Closed triangle distance, including a segment/point fallback for degeneracy.
    a, b, c = tri.transpose(1, 0, 2)
    dot = lambda u, v: np.einsum('ij,ij->i', u, v)
    normal = np.cross(b-a, c-a)
    nn = dot(normal, normal)
    inside = nn > 1.e-20
    best = np.full(len(p), np.inf)
    for i, j in ((a, b), (b, c), (c, a)):
        u, v = j-i, p-i
        inside &= dot(np.cross(u, v), normal) >= 0
        d = v - u*np.clip(dot(u, v)/np.maximum(dot(u, u), 1.e-25), 0, 1)[:, None]
        best = np.minimum(best, dot(d, d))
    best[inside] = dot(p-a, normal)[inside]**2 / nn[inside]
    return best


class Barrier:
    """Exact point-to-triangle narrow phase after a conservative radius search."""

    def __init__(self, mesh):
        self.mesh = mesh
        tri = mesh.xyz[mesh.faces].astype(float)
        centers = tri.mean(axis=1)
        radius = np.linalg.norm(tri - centers[:, None], axis=2).max(axis=1)
        # Keep one long triangle from expanding the broad phase for the entire mesh.
        sizes = np.exp2(np.ceil(np.log2(np.maximum(radius, 1.))))
        self.groups = []
        for size in np.unique(sizes):
            ids = np.flatnonzero(sizes == size)
            self.groups.append((size, ids, cKDTree(centers[ids])))

    def nearby(self, p, limit, exclude=None):
        result = np.zeros(len(p), bool)
        for size, ids, tree in self.groups:
            for first in range(0, len(p), 512):
                points = p[first:first+512]
                rows = tree.query_ball_point(points, size + limit + 1.e-8)
                count = np.fromiter(map(len, rows), dtype=int, count=len(rows))
                if not count.any():
                    continue
                src = np.repeat(np.arange(len(points)), count)
                faces = self.mesh.faces[ids[np.concatenate([r for r in rows if len(r)])]]
                if exclude is not None:
                    keep = self.mesh.owner[faces[:, 0]] != exclude
                    faces, src = faces[keep], src[keep]
                near = _distance2(points[src], self.mesh.xyz[faces].astype(float)) <= limit**2
                result[first+src[near]] = True
        return result


@dataclass
class Screen:
    reason: str
    keep: np.ndarray
    samples: np.ndarray


class FixedLayout:
    """Primary F0 first, measured hybrid second. Fill and growth are vetoes only."""

    def __init__(self, primary, measured, prior, ct, cuts, origin, *, profile_ct=None):
        if not len(primary.faces) or not len(measured.faces):
            raise ValueError("missing F0 or placed hybrid geometry")
        if ct.ndim != 3 or cuts.shape != ct.shape or cuts.dtype != np.bool_:
            raise ValueError("expected matching CT and cut volumes")
        self.primary = Barrier(primary)
        self.measured = Barrier(measured)
        self.prior = [Barrier(mesh) for mesh in prior]
        self.ct, self.cuts, self.origin = ct, cuts, np.asarray(origin)
        self.profile_ct = ct if profile_ct is None else profile_ct
        if self.profile_ct.ndim != 3 or self.profile_ct.dtype != ct.dtype:
            raise ValueError("invalid CT context")
        extra = np.subtract(self.profile_ct.shape, ct.shape)
        if (extra < 0).any() or (extra % 2).any():
            raise ValueError("expected symmetric CT context")
        pad = extra//2
        if profile_ct is not None and not np.array_equal(profile_ct[tuple(map(slice, pad, pad+ct.shape))], ct):
            raise ValueError("CT context changed the tile")
        self.profile_origin = self.origin-pad
        self.reserved = None

    def reserve(self, evidence):
        """Protect initial foreground even when a mesher discarded its component."""
        self.reserved = evidence['old'] | ((evidence['flags'] & 1) != 0)
        if self.reserved.dtype != np.bool_ or self.reserved.shape != self.ct.shape:
            raise ValueError("invalid primary mask")

    def _touches_reserved(self, points, radius=1.91):
        # Local bounding box includes all voxel centers within the sampling
        # margin. Keep evidence on the temporary control row out of this test.
        points = points - self.origin
        lo = np.maximum(0, np.floor(points.min(axis=0)-radius).astype(int))
        hi = np.ceil(points.max(axis=0)+radius).astype(int)+1
        occupied = np.argwhere(self.reserved[tuple(map(slice, lo, hi))])
        if not len(occupied):
            return False
        return bool((cKDTree(occupied+lo).query(points)[0] <= radius).any())

    def screen(self, plan, mesh=None, ref=None):
        # Use identical tests before solving and on the final float mesh.
        if mesh is None:
            mesh = plan.mesh
            ref = np.arange(len(mesh.xyz))
        if ref is None or len(ref) != len(mesh.xyz) or (ref < 0).any() or (ref >= len(plan.mesh.xyz)).any():
            raise ValueError("invalid fit correspondence")
        if not np.all(mesh.owner == plan.patch):
            raise ValueError("a fit changed the patch identity")
        points, face = lattice(mesh)
        p, rev = np.unique(points, axis=0, return_inverse=True)
        rev = rev.ravel()
        keep = np.ones(len(mesh.faces), bool)

        def reject(reason):
            return Screen(reason, np.zeros_like(keep), np.empty((0, 3)))

        indices = np.rint(p-self.origin).astype(int)
        if ((indices < 0) | (indices >= self.ct.shape)).any():
            return reject('outside_tile')
        vox = tuple(indices.T)
        if self.cuts[vox].any():
            return reject('explicit_cut')
        if (self.ct[vox] == 0).any():
            return reject('missing_ct')
        # A safety margin of .9 covers subdivision and roundoff. Reject an
        # incompatible route even when it lies on the unpublished control strip.
        if self.measured.nearby(p, 1.91, exclude=plan.region).any():
            return reject('other_region')
        if any(layer.nearby(p, 1.91, exclude=plan.region).any() for layer in self.prior):
            return reject('prior_fill_or_growth')
        placed = self.measured.nearby(p, 1.91)
        primary = self.primary.nearby(p, 1.91)
        if (primary & ~placed).any():
            return reject('unexplained_primary')
        # A control may touch a fill on the measured region. Never give
        # that fill an anchor vote or export the overlapping triangles.
        blocked = placed | primary
        for layer in self.prior:
            blocked |= layer.nearby(p, 1.91)
        # Trim back to a disjoint addition. Never export a second copy of
        # measured geometry, even when the evidence points agree exactly.
        keep[face[blocked[rev]]] = False
        keep[np.isin(ref[mesh.faces], plan.anchor).any(axis=1)] = False
        observed = (ref[mesh.faces] < plan.observed).all(axis=1)
        if not np.any(keep & observed):
            return reject('no_new_observation')
        # Trimming a strip can leave islands. Keep a single edge-connected
        # piece with direct observations and discard inferred-only slivers.
        live = np.flatnonzero(keep)
        f = mesh.faces[live]
        edges = np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
        order = np.lexsort(edges.T)
        pairs = np.flatnonzero(np.all(edges[order[1:]] == edges[order[:-1]], axis=1))
        adj = coo_matrix((np.ones(len(pairs)), (order[pairs] % len(f), order[pairs+1] % len(f))),
                         shape=(len(f), len(f)))
        _, labels = connected_components(adj, directed=False)
        winner = np.bincount(labels[observed[live]]).argmax()
        keep[live[labels != winner]] = False
        if keep.sum() < 8:
            return reject('sliver')
        if self.reserved is not None and self._touches_reserved(points[keep[face]]):
            return reject('reserved_foreground')
        return Screen('ok', keep, p)


def disjoint(plans, samples):
    """Reserve a one-voxel gap between different proposals including their controls."""
    accepted = []
    trees = []
    for plan in sorted(plans, key=lambda a: (a.phase, a.kind != 'straight', -a.edge_count, a.span, -a.observed, a.patch)):
        points = samples[plan.patch]
        if any(np.isfinite(tree.query(points, distance_upper_bound=2.81)[0]).any() for tree in trees):
            continue
        trees.append(cKDTree(points))
        accepted.append(plan)
    return accepted


def write_mesh(path, mesh):
    n = len(mesh.xyz)
    with Path(path).open('wb') as f:
        f.write(struct.pack('<8s4I5Q', b'VESMESH1', 1, 0x01020304, 1, 64, n, len(mesh.faces),
                            64, 64+12*n, 64+20*n))
        mesh.xyz.astype('<f4').tofile(f)
        mesh.uv.astype('<f4').tofile(f)
        mesh.faces.astype('<i4').tofile(f)


def combine(meshes):
    offsets = np.cumsum([0]+[len(m.xyz) for m in meshes[:-1]])
    return Mesh(np.vstack([m.xyz for m in meshes]), np.vstack([m.faces+n for m, n in zip(meshes, offsets)]),
                np.concatenate([m.owner for m in meshes]), np.vstack([m.uv for m in meshes]))


def _read_mesh(path):
    with path.open('rb') as f:
        sig, ver, endian, flags, header, nv, nf, x, u, t = struct.unpack('<8s4I5Q', f.read(64))
    if (sig, ver, endian, flags, header, x, u, t, path.stat().st_size) != (
            b'VESMESH1', 1, 0x01020304, 1, 64, 64, 64+12*nv, 64+20*nv, 64+20*nv+12*nf):
        raise ValueError("invalid fitting checkpoint")
    return (np.fromfile(path, '<f4', 3*nv, offset=x).reshape(-1, 3),
            np.fromfile(path, '<f4', 2*nv, offset=u).reshape(-1, 2),
            np.fromfile(path, '<i4', 3*nf, offset=t).reshape(-1, 3))


def _readback(directory, source, fixed):
    xyz, uv, faces = _read_mesh(directory/'fit_ribbon_world.vmesh')
    ref = np.fromfile(directory/'reference_vertex.i32', '<i4')
    owner = np.fromfile(directory/'fit_ribbon_material_identity.i32', '<i4')
    report = json.loads((directory/'report.json').read_bytes())
    if (len(ref) != len(xyz) or (ref < 0).any() or (ref >= len(source.xyz)).any()
            or len(np.unique(ref)) != len(ref) or not np.array_equal(owner, source.owner[ref])
            or not np.array_equal(uv, source.uv[ref]) or not np.isin(fixed, ref).all()):
        raise ValueError("lost a control, component or original vertex address")
    pin = np.isin(ref, fixed)
    if not np.array_equal(xyz[pin], source.xyz[ref[pin]]):
        raise ValueError("the fit moved a measured anchor")
    if (any(report[k] for k in ('unresolved', 'orientation_failures', 'clearance_failures',
                                'intersection_failures', 'source_intersections', 'output_intersections'))
            or not 0 <= report['emitted_error'] <= report['tolerance']):
        raise ValueError("native fitting checks failed")
    return Mesh(xyz, faces, owner, uv), ref


def fit_last(executable, directory, plans, threads=2):
    """Fit one assembled bank of supported patches, verifying every checkpoint."""
    if not plans or len({p.patch for p in plans}) != len(plans):
        raise ValueError("expected a nonempty bank with distinct patch IDs")
    directory = Path(directory)
    directory.mkdir(exist_ok=False, parents=True)
    source = combine([p.mesh for p in plans])
    offsets = np.cumsum([0]+[len(p.mesh.xyz) for p in plans[:-1]])
    fixed = np.concatenate([p.anchor+o for p, o in zip(plans, offsets)])
    path = directory/'observations.vmesh'
    write_mesh(path, source)
    source.owner.astype('<i4').tofile(directory/'observations_material_identity.i32')
    output = directory/'fit'
    with (directory/'fit.log').open('wb') as log:
        subprocess.run([str(executable), '--fit-global-ribbon', str(path), str(output)], check=True,
                       env=dict(os.environ, OMP_NUM_THREADS=str(threads)), timeout=600,
                       stdout=log, stderr=subprocess.STDOUT)
    for level in range(4):
        mesh, ref = _readback(output/f'level{level}', source, fixed)
    result = {}
    for plan, offset in zip(plans, offsets):
        selected = mesh.owner[mesh.faces[:, 0]] == plan.patch
        if not selected.any():
            raise ValueError("missing component in the last fit")
        ids, local = np.unique(mesh.faces[selected].ravel(), return_inverse=True)
        result[plan.patch] = (Mesh(mesh.xyz[ids], local.reshape(-1, 3), mesh.owner[ids], mesh.uv[ids]),
                              ref[ids]-offset)
    return result


def proposals(layout, evidence, first_id=0, policy=Policy(), phases=1):
    """Mesh new trace evidence only after the F0 and placed meshes are available."""
    mask = trace_candidates(evidence['old'], evidence['new'], evidence['flags'],
                            layout.ct, evidence['source'], layout.cuts)
    if phases not in (1, 4):
        raise ValueError("expected the original or all four lattice origins")
    support = PlacedSupport(layout.measured.mesh, policy)
    regions, conflict, pending = {}, set(), []
    key = first_id
    for phase in range(phases):
        raw = extract(mask, phase=phase)
        for trace, patch in _components(raw, key, layout.origin):
            plan, reason = support.propose(patch)
            if reason == 'competing_regions':
                conflict.add(trace)
            if plan:
                plan.phase, plan.trace = phase, trace
                regions.setdefault(trace, set()).add(plan.region)
            pending.append((key, trace, plan, reason))
            key += 1
    # A sampling origin must never be used to bypass an ownership veto.
    for key, trace, plan, reason in pending:
        if plan and phases > 1 and (trace in conflict or len(regions[trace]) > 1):
            yield key, None, 'conflicting_trace_owners'
        else:
            yield key, plan, reason


def _components(raw, first_id, origin):
    if not len(raw.faces):
        return
    graph = coo_matrix((np.ones(raw.faces.size, 'u1'),
                        (raw.faces.ravel(), raw.faces[:, [1, 2, 0]].ravel())),
                       shape=(len(raw.vertices),)*2)
    count, labels = connected_components(graph, directed=False)
    if first_id < 0 or first_id+count > np.iinfo('i4').max:
        raise ValueError("invalid patch ID range")
    face_ids = labels[raw.faces[:, 0]]
    for k in range(count):
        refs, local = np.unique(raw.faces[face_ids == k].ravel(), return_inverse=True)
        if len(np.unique(raw.trace[refs])) != 1:
            raise ValueError("candidate mixes traces")
        patch = Mesh(raw.vertices[refs]+origin.astype('f4'), local.reshape(-1, 3),
                     np.full(len(refs), first_id+k, 'i4'), raw.uv[refs])
        yield int(raw.trace[refs[0]]), patch


def compact(plan, fitted, reference, keep):
    """Only emit novel faces. Retain inferred-face and measured-owner provenance."""
    faces = fitted.faces[keep]
    if not len(faces) or np.isin(reference[faces], plan.anchor).any():
        raise ValueError("no addition or a control entered the addition")
    ids, local = np.unique(faces.ravel(), return_inverse=True)
    inferred = (reference[faces] >= plan.observed).any(axis=1)
    mesh = Mesh(fitted.xyz[ids], local.reshape(-1, 3), fitted.owner[ids], fitted.uv[ids])
    return mesh, inferred, reference[ids]
