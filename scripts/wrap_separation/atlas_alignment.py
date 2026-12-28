"""Register an intrinsic chart to measured supports in packed reader coordinates.

This only estimates placement. Check ownership, visible contacts, triangle
distortion, and the complete reader occupancy separately before publishing.
"""
from dataclasses import dataclass

import numpy as np

from atlas_local_chart import rigid


@dataclass(frozen=True)
class Placement:
    uv: np.ndarray
    linear: np.ndarray
    translation: np.ndarray
    held: np.ndarray
    error: np.ndarray
    displacement: float
    instability: float


def _estimate(local, reader):
    # Penalize departure from the orthogonal map on a six-voxel radius.
    # Center the coordinates before solving even when the page is very large.
    rotation, _ = rigid(local, reader)
    a, b = local.mean(0), reader.mean(0)
    x, y = local-a, reader-b
    weight = len(x)*6.**2
    linear = np.linalg.solve(x.T @ x + weight*np.eye(2), x.T @ y + weight*rotation)
    if np.linalg.det(linear @ rotation.T) <= 0:
        raise ValueError('unstable orientation')
    return linear, b-a @ linear


def bounded_placement(uv, local, reader, xyz):
    """Retry a residual failure on a single owner, with an untouched spatial test set.

    local is each measured contact projected into the intrinsic chart. reader
    gives its fixed global UV. xyz holds the measured contacts in working voxels.
    Validate every contact, including those beyond the visible rim. Refuse
    extrapolations that change materially when a training block is omitted.
    """
    uv, local, reader, xyz = [np.asarray(a, float) for a in (uv, local, reader, xyz)]
    if (uv.ndim != 2 or not len(uv) or uv.shape[1] != 2 or local.ndim != 2
            or local.shape[1] != 2 or local.shape != reader.shape or xyz.shape != (len(local), 3)
            or not all(np.isfinite(a).all() for a in (uv, local, reader, xyz))):
        raise ValueError('invalid placement inputs')
    blocks = np.floor(xyz/6).astype(np.int64)
    held = (blocks @ np.array([1, 7, 13])) % 3 == 0
    train = ~held
    groups = np.unique(blocks[train], axis=0)
    if held.sum() < 3 or train.sum() < 6 or len(groups) < 3:
        raise ValueError('insufficient spatial support')
    rotation, shift = rigid(local[train], reader[train])
    m, d = _estimate(local[train], reader[train])
    if np.max(abs(np.linalg.svd(m, compute_uv=False)-1)) > .025:
        raise ValueError('excessive change in scale')
    placed = uv @ m + d
    displacement = float(np.linalg.norm(placed-(uv @ rotation+shift), axis=1).max())
    if displacement > 1.:
        raise ValueError('excessive change in position')
    worst = 0.
    for group in groups:
        keep = train & np.any(blocks != group, axis=1)
        alt, offset = _estimate(local[keep], reader[keep])
        delta = np.linalg.norm(uv @ alt+offset-placed, axis=1)
        worst = max(worst, float(delta.max()))
        if worst > 1.:
            raise ValueError('unstable across training blocks')
    error = np.linalg.norm(local @ m+d-reader, axis=1)
    if (error.max() > 1.5 or np.quantile(error[held], .9) > 1.
            or np.quantile(error[train], .9) > 1.):
        raise ValueError('excessive contact residual')
    return Placement(placed, m, d, held, error, displacement, worst)
