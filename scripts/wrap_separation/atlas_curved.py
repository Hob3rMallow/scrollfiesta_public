"""Estimate continuation on curved traces and staircase-shaped Atlas rims.

Work in an oriented integer lattice (outward, transverse). One measured
terminal row can support rays of unequal length. If that row does not exist,
follow a measured rim that shifts by at most one cell per ray. A strip needs a
continuous band of observed quads behind it, including its recessed corners.
"""
from dataclasses import dataclass
import numpy as np
from atlas_mesh_sequence import Mesh, Plan


@dataclass(frozen=True)
class Ray:
    a: int
    b: int
    tip: int
    slope: float
    hits: dict


def _rays(support, xyz, axis, table, cells, basis, joint=False):
    p = support.policy
    dims = [(axis+1) % 3, (axis+2) % 3]
    direction = np.zeros(3)
    direction[dims] = basis[0]
    outer = {}
    for a, b in table:
        outer[b] = max(a, outer.get(b, a))
    for b, a in sorted(outer.items()):
        tip = table[a, b]
        # A series of lattice vertices with no supporting faces cannot
        # establish a tangent. Use at most eight voxels of measured history.
        track = []
        for i in range(1, 5):
            if (a-i, b) not in cells and (a-i, b-1) not in cells:
                break
            track.append(table[a-i, b])
        if len(track) < 2:
            continue
        delta = xyz[track, axis]-xyz[tip, axis]
        t = -2.*np.arange(1, 1+len(track))
        design = np.column_stack((t, .5*t*t))
        slope, curve = np.linalg.lstsq(design, delta, rcond=None)[0]
        if joint:
            if len(track) < 3:
                continue
            slope, curve = (t @ delta)/(t @ t), 0.
        if (abs(slope) > p.max_slope or abs(curve) > .125 or
                abs(design @ [slope, curve]-delta).max() > .5):
            continue
        # Estimate the second tangent at this very rim, never across a void.
        sides = [(xyz[table[a, b+j], axis]-xyz[tip, axis])/(2*j)
                 for j in (-1, 1) if (a-1, min(b, b+j)) in cells]
        if not sides:
            continue
        normal = np.zeros(3)
        normal[axis] = 1.
        normal[dims] = -np.array([slope, np.mean(sides)]) @ basis
        normal /= np.linalg.norm(normal)
        hits = support._hits(xyz[tip], axis, direction, slope, normal, curve, joint=joint)
        if hits:
            yield Ray(a, b, tip, slope, hits)


def _terminal_runs(support, rays, cells, owners):
    """Find continuous paths on a measured stair-step rim in transverse order.

    States are the possible end positions on the last ray. A path can only
    move to an incident measured triangle. Keep the longest, then shortest
    span and least residual path ending at each state.
    """
    previous = {}
    for ray in rays:
        current = {}
        for (region, span), hit in sorted(ray.hits.items()):
            if span < 2:
                continue
            end = ray.a+span
            best = ((-1, span, hit[0]), (ray,), (end,))
            for e in (end-1, end, end+1):
                prior = previous.get((region, e))
                if prior is None:
                    continue
                rank, run, ends = prior
                left = run[-1]
                if ray.b != left.b+1 or abs(ray.a-left.a) > 1:
                    continue
                lo = min(left.a, ray.a)
                depth = max(span, e-left.a)
                if any((lo-i, left.b) not in cells for i in range(1, depth+1)):
                    continue
                a = left.hits[region, e-left.a][1]
                faces = support.measured.faces
                if not np.isin(faces[a], faces[hit[1]]).any():
                    continue
                owners.add(region)
                new_rank = (rank[0]-1, max(rank[1], span), rank[2]+hit[0])
                if new_rank < best[0]:
                    best = new_rank, run+(ray,), ends+(end,)
            current[region, end] = best
            if -best[0][0] > support.policy.min_edges and min(best[2]) != max(best[2]):
                yield region, best
        previous = current


def continuation(support, patch, axis, owners, reason, *, joint=False):
    p = support.policy
    xyz = patch.xyz.astype(float)
    candidates, staggered = [], []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        basis = np.array([[dx, dy], [-dy, dx]])
        grid = patch.uv.astype(int)//2 @ basis.T
        table = {tuple(q): i for i, q in enumerate(grid)}
        lower, count = np.unique(grid[patch.faces].min(axis=1), axis=0, return_counts=True)
        cells = {tuple(q) for q in lower[count == 2]}
        if len(cells) < 2*p.min_edges:
            continue
        # Group by measured owner and common terminal row, allowing adjacent
        # starts to vary by one cell. Count ambiguous owners even on short runs.
        groups = {}
        rays = list(_rays(support, xyz, axis, table, cells, basis, joint))
        for r in rays:
            for region, span in r.hits:
                groups.setdefault((region, r.a+span), {})[r.b] = r
        for (region, end), row in sorted(groups.items()):
            run = []
            for b in sorted(row):
                left, right = row[b], row.get(b+1)
                if right is None or abs(left.a-right.a) > 1:
                    run = []
                    continue
                owners.add(region)
                if len(owners) > 1:
                    return None, 'competing_regions'
                lo = min(left.a, right.a)
                if joint:
                    lf = left.hits[region, end-left.a][1]
                    rf = right.hits[region, end-right.a][1]
                    faces = support.measured.faces
                    if not np.isin(faces[lf], faces[rf]).any():
                        run = []
                        continue
                if (end-max(left.a, right.a) < 2 or
                        any((lo-i, b) not in cells for i in range(1, end-lo+1))):
                    run = []
                    continue
                if not run:
                    run.append(left)
                run.append(right)
                if len(run) > p.min_edges:
                    longest = end-min(r.a for r in run)
                    rank = (-len(run), longest, dx, dy, end, run[0].b)
                    candidates.append((rank, tuple(run), region, basis, table, (end,)*len(run)))
        for region, (rank, run, ends) in _terminal_runs(support, rays, cells, owners):
            staggered.append(((*rank, dx, dy, ends, run[0].b), run, region, basis, table, ends))
        if len(owners) > 1:
            return None, 'competing_regions'
    if not candidates and not staggered:
        return None, reason
    _, run, region, basis, table, ends = min(candidates or staggered, key=lambda item: item[0])
    return _strip(support, patch, axis, run, region, ends, basis, table)


def inset(support, candidate, control):
    """Retry one row inward when trimming costs the measured support front.

    Rebuild the observed patch and fit a fresh contact on the same region and
    side. All ordinary clearance, CT and public checks apply to the new fit.
    """
    from atlas_mesh_sequence import _projection
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = int(control['observed'])
    uv = control['uv']
    start = uv[control['starts']]
    directions = np.sign(uv[control['terminal']]-start)
    d = directions[0]
    if not np.all(directions == d) or np.count_nonzero(d) != 1:
        raise ValueError('inconsistent control rays')
    t = control['faces']
    cutoff = (start @ d).min()-2
    keep = (t < n).all(1) & ((uv[t] @ d) <= cutoff).all(1)
    if not keep.any():
        return None, 'no_backing'
    vertices, local = np.unique(t[keep].ravel(), return_inverse=True)
    tri = local.reshape(-1, 3)
    adj = coo_matrix((np.ones(tri.size), (tri.ravel(), tri[:, [1, 2, 0]].ravel())),
                     shape=(len(vertices),)*2)
    if connected_components(adj, directed=False, return_labels=False) != 1:
        return None, 'split_backing'
    mesh = Mesh(control['xyz'][vertices], tri, np.full(len(vertices), candidate, 'i4'), uv[vertices])
    plan, reason = continuation(support, mesh, _projection(mesh), {int(control['region'])},
                                'no_inset_support', joint=True)
    if plan is not None:
        tips = plan.mesh.uv[plan.starts]
        shift = plan.mesh.uv[plan.anchor]-tips
        if not (np.sign(shift) == d).all() or not (tips @ d == cutoff).all():
            return None, 'changed_rim'
        plan.kind = 'curved_inset'
    return plan, reason


def _strip(support, patch, axis, run, region, ends, basis, table):
    spans = np.array([end-r.a for end, r in zip(ends, run)])
    hits = [r.hits[region, step] for r, step in zip(run, spans)]
    source = np.array([h[1] for h in hits])
    weights = np.stack([h[2] for h in hits])
    target = support.measured
    controls = np.einsum('ij,ijk->ik', weights, target.xyz[target.faces[source]])
    xyz = list(patch.xyz.astype(float))
    uv = list(patch.uv)
    anchors = []
    for r, span, hit, goal in zip(run, spans, hits, controls):
        start = xyz[r.tip]
        for step in range(1, span+1):
            t = step/span
            pt = (1-t)*start+t*goal
            pt[axis] = ((1-3*t*t+2*t**3)*start[axis]+(3*t*t-2*t**3)*goal[axis]
                        + 2*span*t*(1-t)*((1-t)*r.slope-t*hit[3]))
            key = (r.a+step, r.b)
            table[key] = len(xyz)
            xyz.append(pt)
            uv.append(2*np.asarray(key) @ basis)
        anchors.append(len(xyz)-1)
    xyz = np.asarray(xyz, 'f4')
    heights = xyz[:, axis]
    quads, caps = [], []
    for left, right, e0, e1 in zip(run, run[1:], ends, ends[1:]):
        b = left.b
        end = min(e0, e1)
        for a in range(min(left.a, right.a), end):
            quad = [table[a, b], table[a+1, b], table[a+1, b+1], table[a, b+1]]
            if abs(np.diff(heights[quad+[quad[0]]])).max() > 2*support.policy.max_slope:
                return None, 'excessive_bend'
            quads.append(quad)
        if e0 != e1:
            # One triangle reaches the farther control. It participates in
            # fitting and clearance checks and cannot enter the export.
            tip = table[end+1, b if e0 > e1 else b+1]
            cap = [table[end, b], tip, table[end, b+1]]
            if abs(heights[anchors[b-run[0].b]]-heights[anchors[b-run[0].b+1]]) > (
                    2*np.sqrt(2)*support.policy.max_slope):
                return None, 'excessive_bend'
            caps.append(cap)
    # Include the observed shoulder when checking second differences.
    for r, end in zip(run, ends):
        line = [table[a, r.b] for a in range(r.a-1, end+1)]
        if (abs(np.diff(heights[line], n=2)).max() > 1. or
                abs(np.diff(heights[line])).max() > 2*support.policy.max_slope):
            return None, 'excessive_bend'
    added = np.asarray(quads)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    faces = np.vstack((patch.faces, added, np.asarray(caps).reshape(-1, 3))).astype('i4')
    pid = int(patch.owner[0])
    mesh = Mesh(xyz, faces, np.full(len(xyz), pid, 'i4'), np.asarray(uv, 'f4'))
    return Plan(pid, region, mesh, len(patch.xyz), np.asarray(anchors), source, weights,
                int(spans.max()), len(run)-1, 'curved', np.array([r.tip for r in run])), 'supported'
