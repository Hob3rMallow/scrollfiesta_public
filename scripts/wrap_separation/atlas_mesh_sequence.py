"""Build a joint observation mesh from a placed sheet and secondary Atlas traces.

Coordinates are Z, Y, X in working voxels. A measured mesh can supply anchors.
A prior fill or grow mesh can only veto geometry. No human labels are inputs.
Keep the measured surfaces immutable. The last row of each proposed strip is
sampled on the placed triangles and serves only as a fixed fitting boundary.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Mesh:
    xyz: np.ndarray
    faces: np.ndarray
    owner: np.ndarray  # indexed by vertex, original protected region or independent patch
    uv: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.xyz)
        if (self.xyz.shape != (n, 3) or self.faces.ndim != 2 or self.faces.shape[1] != 3
                or self.owner.shape != (n,) or self.owner.dtype.kind not in 'iu'
                or self.faces.dtype.kind not in 'iu' or not np.isfinite(self.xyz).all()
                or (self.owner < 0).any() or (self.faces < 0).any() or (self.faces >= n).any()):
            raise ValueError("invalid mesh or ownership")
        if self.uv is not None and (self.uv.shape != (n, 2) or not np.isfinite(self.uv).all()):
            raise ValueError("invalid local coordinates")
        if not np.all(self.owner[self.faces] == self.owner[self.faces[:, :1]]):
            raise ValueError("a triangle mixes different owners")


@dataclass(frozen=True)
class Policy:
    # Spacing of the observations is 2 voxels. Limit extrapolation to five cells.
    steps: int = 5
    min_cosine: float = .8
    plane_error: float = 1.5
    max_radius: float = 10.0
    min_edges: int = 2
    max_slope: float = 1.25
    curved: bool = True

    def __post_init__(self):
        if not (2 <= self.steps <= 10 and 0 < self.min_cosine <= 1 and
                0 < self.plane_error <= 3 and 0 < self.max_radius <= 20 and
                self.min_edges >= 2 and 0 < self.max_slope <= 2):
            raise ValueError("invalid support policy")


@dataclass
class Plan:
    patch: int
    region: int
    mesh: Mesh
    observed: int
    anchor: np.ndarray       # vertex indices of terminal control row
    source_face: np.ndarray  # exact measured face for each control
    barycentric: np.ndarray  # weights on that face in its original order
    span: int                # number of lattice intervals to the control row
    edge_count: int
    kind: str = 'straight'
    starts: np.ndarray | None = None
    phase: int = 0
    trace: int = 0


def _boundary(faces):
    oriented = np.vstack((faces, faces[:, [1, 2, 0]], faces[:, [2, 0, 1]]))
    _, which, counts = np.unique(np.sort(oriented[:, :2], axis=1), axis=0,
                                 return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("nonmanifold Atlas patch")
    return oriented[which[counts == 1]]


def _projection(mesh):
    if mesh.uv is None or not len(mesh.faces):
        raise ValueError("expected a triangulated Atlas lattice")
    if (mesh.uv % 2).any() or len(np.unique(mesh.uv, axis=0)) != len(mesh.uv):
        raise ValueError("expected unique stride-two coordinates")
    for axis in range(3):
        indices = [(axis + 1) % 3, (axis + 2) % 3]
        if not np.ptp(mesh.xyz[:, indices] - mesh.uv, axis=0).any():
            return axis
    raise ValueError("Atlas observations do not project onto their lattice")


class PlacedSupport:
    """An index of the measured part of a placed hybrid layout, before completion."""

    def __init__(self, measured, policy=Policy()):
        self.policy = policy
        self.measured = measured
        tri = measured.xyz[measured.faces].astype(float)
        mid = tri.mean(axis=1)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        radius = np.linalg.norm(tri - mid[:, None], axis=2).max(axis=1)
        self.index = np.flatnonzero((norm > 1.e-8) & (radius <= policy.max_radius))
        self.tree = cKDTree(mid[self.index])
        self.normal = normals[self.index] / norm[self.index, None]

    def _hits(self, start, axis, direction, slope, normal, curvature=None, *, joint=False):
        """Intersect offset rays with actual placed faces. Require bidirectional tangent agreement."""
        p = self.policy
        # The search encloses each step, the allowed plane error, and the
        # bounding radius of each eligible triangle, even at maximum slope.
        bound = slope if curvature is None and not joint else p.max_slope
        reach = p.max_radius + p.plane_error + 2*p.steps*np.hypot(1, bound)
        near = self.tree.query_ball_point(start, reach)
        if not near:
            return {}
        idx = np.asarray(near)
        n = self.normal[idx]
        ok = (abs(n @ normal) >= p.min_cosine) & (abs(n[:, axis]) > .35)
        if not ok.any():
            return {}
        idx = idx[ok]
        n = n[ok]
        face = self.index[idx]
        vertices = self.measured.faces[face]
        tri = self.measured.xyz[vertices].astype(float)
        # Solve barycentric coordinates in the original projection, including
        # both sides of shared edges. The projected determinant is nonzero.
        xy = [(axis+1) % 3, (axis+2) % 3]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        u, v = (b-a)[:, xy], (c-a)[:, xy]
        det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
        back = np.abs(((start-a)*n).sum(axis=1))
        terminal = -(n @ direction)/n[:, axis]
        result = {}
        for step in range(1, p.steps+1):
            target = start + 2*step*direction
            d = (target-a)[:, xy]
            t = (d[:, 0]*v[:, 1] - d[:, 1]*v[:, 0])/det
            s = (u[:, 0]*d[:, 1] - u[:, 1]*d[:, 0])/det
            z = a[:, axis] + t*(b[:, axis]-a[:, axis]) + s*(c[:, axis]-a[:, axis])
            residual = abs(z - start[axis] - 2*step*slope)
            if joint:
                # A nearly linear backing band cannot estimate curvature in
                # the unseen gap. Bound the change in slope using both banks
                # and require agreement with the independent forward trend.
                back = abs(z-start[axis]-step*(slope+terminal))
                back[(abs(terminal-slope) > .125*(2*step)) |
                     (abs(terminal) > p.max_slope)] = np.inf
            elif curvature is not None:
                # Both ends predict the height change. Integrate the two
                # tangents as an independent check on the extrapolation.
                delta = z - start[axis]
                bend = 2*step*step*curvature
                residual = abs(delta - 2*step*slope - bend)
                back = np.maximum(abs(delta - 2*step*terminal + bend),
                                  abs(delta - step*(slope+terminal)))
                back[abs(terminal) > p.max_slope] = np.inf
            good = ((t >= -1.e-8) & (s >= -1.e-8) & (t+s <= 1+1.e-8)
                    & (residual <= p.plane_error) & (back <= p.plane_error))
            # Shared edges can have multiple incident faces. Different owners
            # on the same ray remain distinct, even at exactly coincident XYZ.
            for j in np.flatnonzero(good):
                key = int(self.measured.owner[vertices[j, 0]])
                weights = np.array([1-t[j]-s[j], t[j], s[j]]).clip(0, 1)
                weights /= weights.sum()
                found = (float(residual[j]+back[j]), int(face[j]), weights,
                         float(-(direction @ n[j])/n[j, axis]))
                old = result.get((key, step))
                if old is None or found[:2] < old[:2]:
                    result[key, step] = found
        return result

    def propose(self, patch):
        """Return one continuous anchored run or a reason to withhold the patch."""
        p = self.policy
        if len(np.unique(patch.owner)) != 1:
            raise ValueError("expected a single candidate component")
        axis = _projection(patch)
        xyz, uv = patch.xyz.astype(float), patch.uv.astype(int)
        table = {tuple(q): j for j, q in enumerate(uv)}
        lower, counts = np.unique(uv[patch.faces].min(axis=1), axis=0, return_counts=True)
        cells = {tuple(q) for q in lower[counts == 2]}
        dims = [(axis+1) % 3, (axis+2) % 3]
        groups = {}
        owners = set()
        short = False
        for i, j, k in _boundary(patch.faces):
            side = uv[j]-uv[i]
            if np.abs(side).sum() != 2:
                continue
            # Outward unit direction along the missing row.
            direction = np.array([side[1], -side[0]])//2
            if direction @ (uv[k]-uv[i]) >= 0:
                raise ValueError("reversed or degenerate observation")
            normal = np.cross(xyz[j]-xyz[i], xyz[k]-xyz[i])
            normal /= np.linalg.norm(normal)
            ray = np.zeros(3)
            ray[dims] = direction
            hits = []
            for tip in (i, j):
                inner = table.get(tuple(uv[tip]-2*direction))
                if inner is None:
                    break
                slope = (xyz[tip, axis]-xyz[inner, axis])/2
                if abs(slope) > p.max_slope:
                    break
                h = self._hits(xyz[tip], axis, ray, slope, normal)
                if not h:
                    break
                hits.append((h, slope))
            if len(hits) != 2:
                continue
            common = hits[0][0].keys() & hits[1][0].keys()
            for region, step in sorted(common):
                if any(tuple(uv[tip]+2*m*direction) in table for tip in (i, j) for m in range(1, step+1)):
                    continue
                owners.add(region)
                if step < 2:
                    continue
                # Each strip needs at least its own length of continuous
                # observed quads behind this edge. A distant vertex across
                # a hole or a narrow end of the patch cannot supply it.
                first = np.minimum(uv[i], uv[j]) - np.maximum(2*direction, 0)
                if any(tuple(first-2*m*direction) not in cells for m in range(step)):
                    short = True
                    continue
                key = (region, step, *direction, int(uv[i] @ direction))
                a, b = sorted([i, j], key=lambda tip: tuple(uv[tip]))
                evidence = {tip: (slope, h[region, step]) for tip, (h, slope) in zip((i, j), hits)}
                groups.setdefault(key, {})[a] = (b, evidence)
        if len(owners) > 1:
            return None, 'competing_regions'
        choices = []
        for key, edges in groups.items():
            for a in sorted(edges.keys() - {e[0] for e in edges.values()}):
                run, evidence = [a], {}
                while run[-1] in edges:
                    b, hit = edges[run[-1]]
                    run.append(b)
                    evidence.update(hit)
                if len(run) >= p.min_edges + 1:
                    # Prefer more independent matches and then the shortest gap.
                    choices.append(((-len(run), key[1], key, tuple(run)), run, evidence))
        if not choices:
            reason = 'short_observed_run' if short else 'insufficient_placed_support'
            if p.curved:
                from atlas_curved import continuation
                return continuation(self, patch, axis, owners, reason)
            return None, reason
        rank, run, evidence = min(choices, key=lambda row: row[0])
        region, step, dx, dy, _ = rank[2]
        return self._extend(patch, axis, region, step, np.array([dx, dy]), run, evidence)

    def _extend(self, patch, axis, region, steps, direction, run, evidence):
        """Hermite continuation between measured end positions and local tangents."""
        start = patch.xyz[run].astype(float)
        source = np.array([evidence[j][1][1] for j in run])
        weights = np.stack([evidence[j][1][2] for j in run])
        end = np.einsum('ij,ijk->ik', weights, self.measured.xyz[self.measured.faces[source]])
        s0 = np.array([evidence[j][0] for j in run])
        s1 = np.array([evidence[j][1][3] for j in run])
        rows, coords = [], []
        for i in range(1, steps+1):
            t = i/steps
            row = (1-t)*start + t*end
            row[:, axis] = ((1-3*t*t+2*t**3)*start[:, axis] + (3*t*t-2*t**3)*end[:, axis]
                            + 2*steps*t*(1-t)*((1-t)*s0-t*s1))
            rows.append(row)
            coords.append(patch.uv[run]+2*i*direction)
        heights = np.stack([start, *rows])[:, :, axis]
        if (max(abs(np.diff(heights, axis=d)).max() for d in (0, 1)) > 2*self.policy.max_slope
                or abs(np.diff(heights, n=2, axis=0)).max() > 1.):
            return None, 'excessive_bend'
        n = len(patch.xyz)
        uv = np.vstack([patch.uv, *coords]).astype('f4')
        xyz = np.vstack([patch.xyz, *rows]).astype('f4')
        lattice = np.vstack((run, np.arange(n, len(xyz)).reshape(steps, -1)))
        quads = np.stack((lattice[:-1, :-1], lattice[:-1, 1:], lattice[1:, 1:], lattice[1:, :-1]), -1).reshape(-1, 4)
        edges = uv[quads[0, [1, 3]]] - uv[quads[0, 0]]
        if np.linalg.det(edges) < 0:
            quads = quads[:, [0, 3, 2, 1]]
        tri = np.vstack((patch.faces, quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))).astype('i4')
        patch_id = int(patch.owner[0])
        mesh = Mesh(xyz, tri, np.full(len(xyz), patch_id, 'i4'), uv)
        return Plan(patch_id, region, mesh, n, lattice[-1], source, weights, steps, len(run)-1,
                    starts=np.asarray(run)), 'supported'
