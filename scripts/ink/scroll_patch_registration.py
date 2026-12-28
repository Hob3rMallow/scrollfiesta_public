"""Place a measured crop in a reader gap, with a bounded correction to a rigid fit.

All coordinates use cell edges as integer coordinates. The inverse map samples a
single original cell for each displayed pixel. It cannot supply missing CT or ink.
These routines concern a comparison image only. They never join mesh faces.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def check_rigid(matrix):
    m = np.asarray(matrix, dtype=float)
    if (m.shape != (2, 3) or not np.isfinite(m).all()
            or not np.allclose(m[:, :2].T @ m[:, :2], np.eye(2), atol=1e-6)):
        raise ValueError("Expected an isometry before local registration")
    return m


def corner_bound(field, step):
    """Upper bound on the correction's Jacobian norm throughout all bilinear cells."""
    if (step <= 0 or field.ndim != 3 or field.shape[2] != 2 or min(field.shape[:2]) < 2
            or not np.isfinite(field).all()):
        raise ValueError("Invalid displacement grid")
    dx = np.sum(np.diff(field, axis=1)**2, axis=2)
    dy = np.sum(np.diff(field, axis=0)**2, axis=2)
    # Each partial derivative is a convex combination of two edge slopes.
    return float(np.sqrt((np.maximum(dx[:-1], dx[1:]) + np.maximum(dy[:, :-1], dy[:, 1:])).max()) / step)


def weights(xy, shape, step):
    """Four bilinear weights, extending the edge values beyond the correction grid."""
    h, w = shape
    z = np.clip(xy / step, 0, [w-1, h-1])
    cell = np.minimum(z.astype(np.int64), [w-2, h-2])
    dx, dy = (z - cell).T
    i = cell[:, 1] * w + cell[:, 0]
    return i[:, None] + [0, 1, w, w+1], np.column_stack(
        ((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy))


def grid_fit(points, residuals, shape, step=48, limit=.085):
    """Smooth an inverse displacement using only nearby contact pairs.

    Limit each occupied grid cell's influence so a very dense cut cannot
    dominate the fit. The final uniform slope bound also prevents foldovers.
    """
    if not 0 <= limit < 1 or step <= 0 or len(points) < 3:
        raise ValueError("Insufficient contacts or invalid limits")
    if (points.shape != residuals.shape or points.shape[1] != 2
            or not np.isfinite(points).all() or not np.isfinite(residuals).all()):
        raise ValueError("Invalid contact positions")
    h, w = (1 + (n+step-1)//step for n in shape)
    idx, wt = weights(points, (h, w), step)
    mat = sparse.csr_matrix((wt.ravel(), (np.repeat(np.arange(len(points)), 4), idx.ravel())),
                            shape=(len(points), w*h))
    ids = np.arange(w*h).reshape(h, w)
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    edge = sparse.csr_matrix((np.tile([1., -1.], len(a)),
                              (np.repeat(np.arange(len(a)), 2), np.column_stack([a, b]).ravel())),
                             shape=(len(a), w*h))
    regularizer = .12 * (edge.T @ edge) + .008 * sparse.eye(h*w)
    prior = 1. / np.maximum(4, np.bincount(idx[:, 0])[idx[:, 0]])
    rho = prior
    for _ in range(3):
        md = mat.T @ sparse.diags(rho)
        fitted = spsolve((md @ mat + regularizer).tocsc(), md @ residuals)
        error = np.linalg.norm(mat @ fitted - residuals, axis=1)
        rho = prior * (3. / np.maximum(3., error))
    field = fitted.reshape(h, w, 2)
    mean = field.mean(axis=(0, 1))
    field = mean + (field-mean) * min(1., limit/max(1e-12, corner_bound(field, step)))
    return field


def constrained_grid_fit(points, residuals, shape, step=48, limit=.085, iterations=350):
    """Fit larger cuts with a separate slope constraint per bilinear cell.

    Solve a robust, regularized least-squares problem by ADMM. The four
    combinations of a horizontal and a vertical edge of a cell are exactly
    the four Jacobians at its corners. Constrain each independently, so that
    one sharp bend cannot suppress the correction for a whole long seam.
    """
    from scipy.sparse.linalg import splu

    points = np.asarray(points, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    if (points.ndim != 2 or points.shape != residuals.shape or points.shape[1] != 2
            or len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(residuals).all()
            or not 0 <= limit < 1 or step <= 0 or iterations < 1 or min(shape) <= 0):
        raise ValueError("Invalid contact sample or grid")
    h, w = (1 + (n+step-1)//step for n in shape)
    idx, wt = weights(points, (h, w), step)
    mat = sparse.csr_matrix((wt.ravel(), (np.repeat(np.arange(len(points)), 4), idx.ravel())),
                            shape=(len(points), w*h))
    left = np.arange(h*w).reshape(h, w)[:-1, :-1].ravel()
    # For each corner take an x edge followed by a y edge.
    starts = (left[:, None] + [0, 0, 0, 1, w, 0, w, 1]).ravel()
    ends = starts + np.tile([1, w], len(starts)//2)
    edges = sparse.csr_matrix((np.tile([-1., 1.], len(starts)),
                               (np.repeat(np.arange(len(starts)), 2),
                                np.column_stack([starts, ends]).ravel())), shape=(len(starts), h*w))
    prior = 1. / np.maximum(4, np.bincount(idx[:, 0])[idx[:, 0]])
    rho, penalty, delta = .25, .18, 3.
    mt = (mat.T @ sparse.diags(prior*rho)).tocsr()
    et = edges.T.tocsr()
    solver = splu((mt @ mat + (penalty + .005) * (et @ edges) + .0002*sparse.eye(h*w)).tocsc())
    target = residuals.copy()
    dual = np.zeros_like(target)
    gradient = np.zeros((len(starts), 2))
    multiplier = np.zeros_like(gradient)
    for _ in range(iterations):
        f = solver.solve(mt @ (target - dual) + penalty * (et @ (gradient - multiplier)))
        # Proximal update for the vector Huber loss.
        v = mat @ f + dual - residuals
        length = np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))
        dual = v * np.minimum(1. / (1. + rho), delta/(rho*length))
        target = residuals + v - dual
        # Project each corner Jacobian onto its Frobenius norm ball.
        raw = (edges @ f + multiplier).reshape(-1, 4)
        norm = np.maximum(1e-12, np.linalg.norm(raw, axis=1, keepdims=True))
        gradient = (raw * np.minimum(1., step*limit/norm)).reshape(-1, 2)
        multiplier = raw.reshape(-1, 2) - gradient
    field = f.reshape(h, w, 2)
    # Enforce the bound even if the solver stopped short of convergence.
    mean = field.mean(axis=(0, 1))
    return mean + (field-mean) * min(1., limit/max(1e-12, corner_bound(field, step)))


def inverse(points, matrix, origin, field, step):
    """Read source positions for destination points local to the comparison crop."""
    m = check_rigid(matrix)
    idx, wt = weights(points, field.shape[:2], step)
    d = np.einsum('ij,ijk->ik', wt, field.reshape(-1, 2)[idx])
    return (points + (np.asarray(origin)-m[:, 2]) + d) @ m[:, :2]


def raster(shape, matrix, origin, field, step, source_shape):
    """Return original flat source indices, using -1 outside the source."""
    if corner_bound(field, step) > .0850001:
        raise ValueError('Excessive distortion')
    h, w = shape
    sh, sw = source_shape
    out = np.full((h, w), -1, np.int32)
    for j in range(0, h, 96):
        sub = out[j:j+96]
        y, x = np.indices(sub.shape)
        pts = np.column_stack([x.ravel()+.5, y.ravel()+j+.5])
        u, v = np.floor(inverse(pts, matrix, origin, field, step)).astype(np.int64).T
        good = (u >= 0) & (v >= 0) & (u < sw) & (v < sh)
        sub.ravel()[good] = v[good] * sw + u[good]
    return out


def compare_profiles(left, right):
    """Separate meaningful profile pairs from masked or constant samples."""
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 21:
        raise ValueError("Expected paired 21-layer stacks")
    a, b = (v.astype(float) - v.mean(axis=1, keepdims=True) for v in (left, right))
    keep = ((np.std(a, axis=1) >= 4.) & (np.std(b, axis=1) >= 4.)
            & np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1))
    a, b = a[keep], b[keep]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return keep, np.sum(a*b, axis=1)/denom, np.sum(a*b[:, ::-1], axis=1)/denom
