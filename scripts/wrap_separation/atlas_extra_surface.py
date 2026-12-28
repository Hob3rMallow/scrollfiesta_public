"""Build additional *disconnected* observations from a recovered Atlas trace.

All coordinates are Z,Y,X. No reference coordinates, winding IDs or ink labels
are inputs. Geometry is returned separately and may never weld two owners.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd


@dataclass
class Surface:
    vertices: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    trace: np.ndarray  # one original observation-component ID per vertex


def trace_candidates(original, candidate, flags, ct, sources, cuts):
    """New Atlas evidence for testing against the placed mesh, including its rim.

    This mask is never unioned with the primary prediction. Retain rim evidence
    until a measured owner can be checked, including points too close to publish.
    """
    arrays = (candidate, flags, ct, sources, cuts)
    if original.ndim != 3 or any(a.shape != original.shape for a in arrays):
        raise ValueError("mismatched ZYX volumes")
    if any(a.dtype != np.bool_ for a in (original, candidate, cuts)):
        raise TypeError("expected boolean masks")
    if any(a.dtype != np.uint8 for a in (flags, ct, sources)):
        raise TypeError("expected byte votes, CT and source IDs")
    # Atlas CLEAN and CUT provenance. The latter can denote a restored vote.
    # Require an accepted cell and keep explicit cuts out in either case.
    mask = candidate & ~original & (flags == 12) & ((sources == 1) | (sources == 2))
    mask &= ~cuts & (ct > 0)
    for a in range(3):
        view = mask.swapaxes(0, a)
        view[:6] = False
        view[-6:] = False
    return mask


def observations(original, candidate, flags, ct, sources, cuts):
    """Conservative, detached observations for the independent-mesh control."""
    mask = trace_candidates(original, candidate, flags, ct, sources, cuts)
    mask &= ~nd.maximum_filter(original, size=5)
    mask &= ~nd.maximum_filter((flags & 1) != 0, size=7)
    return mask


def _height(points, axis):
    # Reject a projection ray if it meets separate intervals. Averaging
    # across a gap can create a plausible-looking surface between two wraps.
    u, v = (axis + 1) % 3, (axis + 2) % 3
    lo = points.min(0)
    x, y, z = (points[:, i] - lo[i] for i in (u, v, axis))
    shape = (y.max() + 1, x.max() + 1)
    index = (y, x)
    low = np.full(shape, z.max() + 1, dtype=int)
    high = np.full(shape, -1, dtype=int)
    count = np.zeros(shape, dtype=int)
    np.minimum.at(low, index, z)
    np.maximum.at(high, index, z)
    np.add.at(count, index, 1)
    valid = (count > 0) & (count <= 6) & (count == high - low + 1)
    h = np.where(valid, lo[axis] + 0.5 * (high + low), np.nan)
    return h, lo, u, v


def _patches(points, minimum, phase=0):
    # A single projection per connected trace avoids duplicate fitted skins.
    # A folded or thick section will fail the complete-observation checks.
    normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
    axis = int(abs(normal).argmax())
    h, lo, u, v = _height(points, axis)
    if min(h.shape) < 3:
        return
    valid = np.isfinite(h)
    # Every projected unit edge under a quadrilateral must have support.
    # Rank the four stride-two origins by number of fully backed cells.
    # Rank zero retains the original tie break and patch identities.
    windows = np.lib.stride_tricks.sliding_window_view(h, (3, 3))
    good = np.lib.stride_tricks.sliding_window_view(valid, (3, 3)).all((2, 3))
    good &= np.ptp(windows, axis=(2, 3)) <= 2
    good &= (abs(np.diff(windows, axis=2)) <= 1.5).all((2, 3))
    good &= (abs(np.diff(windows, axis=3)) <= 1.5).all((2, 3))
    dy, dx = sorted(np.ndindex(2, 2), key=lambda p: -int(good[p[0]::2, p[1]::2].sum()))[phase]
    grid = good[dy::2, dx::2]
    if np.count_nonzero(grid) < minimum:
        return
    labels, _ = nd.label(grid)
    for key, sl in enumerate(nd.find_objects(labels), 1):
        y, x = np.nonzero(labels[sl] == key)
        if len(y) < minimum:
            continue
        y = dy + 2 * (y + sl[0].start)
        x = dx + 2 * (x + sl[1].start)
        idx = ((y * h.shape[1] + x)[:, None] +
               np.array([0, 2, 2*h.shape[1]+2, 2*h.shape[1]]))
        vertices, inv = np.unique(idx.ravel(), return_inverse=True)
        y0, x0 = np.unravel_index(vertices, h.shape)
        xyz = np.empty((len(vertices), 3), dtype=np.float32)
        xyz[:, axis] = h[y0, x0]
        xyz[:, u] = lo[u] + x0
        xyz[:, v] = lo[v] + y0
        quads = inv.reshape(-1, 4)
        # Use the shorter diagonal. UV winding stays positive in both cases.
        z = xyz[quads, axis]
        flip = abs(z[:, 0]-z[:, 2]) > abs(z[:, 1]-z[:, 3])
        order = np.array([[0, 1, 2, 0, 2, 3], [0, 1, 3, 1, 2, 3]])
        tri = np.take_along_axis(quads, order[flip.astype(int)], axis=1).reshape(-1, 3)
        yield xyz, np.column_stack((x0-dx, y0-dy)), tri


def extract(mask, min_quads=4, *, phase=0):
    if phase not in range(4):
        raise ValueError("invalid stride-two phase rank")
    if mask.ndim != 3 or mask.dtype != np.bool_ or min_quads < 1:
        raise ValueError("expected a 3-D mask and a positive minimum")
    labels, _ = nd.label(mask)
    xy, uv, faces, trace = [], [], [], []
    offset = 0
    for key, sl in enumerate(nd.find_objects(labels), 1):
        points = np.argwhere(labels[sl] == key)
        if len(points) < 4 * min_quads:
            continue
        points += np.array([s.start for s in sl])
        for v, w, tri in _patches(points, min_quads, phase):
            xy.append(v)
            uv.append(w)
            faces.append(tri + offset)
            trace.append(np.full(len(v), key, dtype=np.int32))
            offset += len(v)
    if not xy:
        return Surface(np.empty((0, 3), 'f4'), np.empty((0, 2), 'f4'),
                       np.empty((0, 3), 'i4'), np.empty(0, 'i4'))
    return Surface(np.vstack(xy), np.vstack(uv).astype('f4'),
                   np.vstack(faces).astype('i4'), np.concatenate(trace))
