"""Offline competition and reassembly for native close-up proposals.

The output of propose_frame is a set of hypotheses. Score registrations, assign
one pose to each source, then arbitrate in 3-D before reading any ink values.
Owners are physical source identifiers. Use a separate ID space if two records
have different local coordinate systems. No reader or sheet state is mutated.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np


SITE = np.dtype([
    ('x', '<i4'), ('y', '<i4'), ('id', '<i4'),
    ('p', '<f4', 3), ('n', '<f4', 3),
    ('d', '<u2'), ('quality', '<u2'), ('support', '<i4'),
])
assert SITE.itemsize == 44


def seam_score(*, distortion_fit, tangent, held_share, ct, win, fibre,
               held, span, support, detected, witnesses, found, reached):
    """Score a rigid rim fit with held-out evidence. Values are not probabilities.

    The fibre direction has sign ambiguity. Its input is the agreement of
    undirected axes. Missing or sparse observations tend towards neutral.
    The scan witnesses measure a different signal from the fitted edge.
    """
    f = min(1., fibre['n'] / 6)
    orientation = f * (fibre['candidate'] or 0.) + (1 - f) * .5
    reliability = math.sqrt(min(1., held / 12) * min(1., span / 80) * min(1., support / 50))
    trace = min(1., math.log1p(detected) / 8) * min(1., witnesses / 4)
    return (.15 * distortion_fit + .14 * tangent + .12 * held_share +
            .11 * ct + .12 * win + .10 * orientation + .12 * reliability +
            .08 * trace + .06 * (found + 2) / (reached + 4))


def registration_score(bid, *, available, matched, source_size, agreement):
    """Rank free coverage, corroborating placements, and the original scan fit."""
    return (.62 * bid['score'] + .17 * math.sqrt(available) +
            .12 * math.sqrt(matched) +
            .09 * min(1., bid['footprint'] / max(300, source_size)) +
            .045 * min(2, agreement))


@dataclass(frozen=True)
class Transfer:
    incumbent: float
    challenger: float
    accept: bool


def transfer_score(bid, *, prior_agreement, best_prior_fit, area, displacement, contacts):
    """Compare a reassignment with the strongest supported original pose.

    Only score separable, integral connected fragments. Displacement is the
    final adjustment from the measured pose, not the distance on the page.
    """
    if area < 1:
        raise ValueError('No material to transfer')
    f = bid['fibre']
    old_direction = f['old'] if f['n'] >= 3 else .5
    old = .53 + .10 * prior_agreement + .11 * old_direction + .15 * best_prior_fit
    new = (bid['score'] - .005 * displacement + .028 * min(1, contacts / 10)
           - .06 * (1 - min(1., bid['footprint'] / area * 5)))
    valid = (bid['delta'] >= 12 and bid['witnesses'] >= 2 and bid['found'] >= 8
             and bid['held'] >= 5 and bid['ct'] > .5 and bid['win'] >= .68
             and bid['score'] > .76 and bid['tangent'] > .86 and bid['span'] >= 30)
    enough = contacts > 0 or (bid['witnesses'] >= 7 and bid['score'] >= .875 and displacement <= 4)
    accept = valid and enough and new - old >= .055 and (f['n'] < 8 or f['candidate'] >= .58)
    return Transfer(old, new, accept)


def resolve(library: Path, box, sites, rows, rank, *, frozen=0, threads=1):
    """Return a boolean grant mask after a joint, deterministic scan-space pass.

    Frozen sites are previously retained samples, including the source locations
    of intact transfers. Test all new sites against every frozen sample. Rank is
    lower for better registrations. Within a rank, sort input by evidence first.
    Local samples require a common row, owner, orientation and plausible spacing.
    The separate mesh and CT checks must be done before publication as well.
    """
    box = np.ascontiguousarray(box, dtype='i4')
    rows = np.asarray(rows)
    if rows.size and (rows.dtype.kind not in 'ui' or rows.min() < 0 or rows.max() > 255):
        raise ValueError('Row numbers must fit in one unsigned byte')
    rows = np.ascontiguousarray(rows, dtype='u1')
    rank = np.ascontiguousarray(rank, dtype='i4')
    if sites.ndim != 1 or sites.dtype != SITE or not sites.flags.c_contiguous:
        raise ValueError('Expected a contiguous native SITE array')
    if box.shape != (6,) or np.any(box[3:] <= 0) or rows.shape != sites.shape:
        raise ValueError('Expected ZYX origin, ZYX cube counts and one row per site')
    if not (0 <= frozen <= len(sites) < 2**31 and 1 <= threads <= 1024):
        raise ValueError('Invalid site or thread count')
    if not len(sites):
        return np.zeros(0, bool)
    if rank.ndim != 1 or sites['id'].min() < 0 or sites['id'].max() >= len(rank):
        raise ValueError('Every owner needs a rank')
    for lo in range(0, len(sites), 1_000_000):
        a = sites[lo:lo + 1_000_000]
        if not (np.isfinite(a['p']).all() and np.isfinite(a['n']).all()):
            raise ValueError('Missing scan observations')
    lib = ct.CDLL(str(library.resolve()))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.map_open.argtypes = [ptr, ptr, integer, ptr]
    lib.map_open.restype = ptr
    lib.map_close.argtypes = [ptr]
    lib.map_close.restype = None
    lib.resolve_claims.argtypes = [ptr, ptr, ptr, ptr, integer, integer]
    m = lib.map_open(box.ctypes.data, sites.ctypes.data, len(sites), rows.ctypes.data)
    if not m:
        raise ValueError('Invalid scan bounds or insufficient memory')
    try:
        empty = np.zeros(len(sites), 'u1')
        lost = np.zeros_like(empty)
        count = lib.resolve_claims(m, rank.ctypes.data, empty.ctypes.data,
                                   lost.ctypes.data, frozen, threads)
        if count != int(lost.sum()) or lost[:frozen].any():
            raise RuntimeError('Inconsistent placement decisions')
        if lib.resolve_claims(m, rank.ctypes.data, lost.ctypes.data,
                              empty.ctypes.data, frozen, threads) != 0:
            raise RuntimeError('Surviving sites still overlap')
        return lost == 0
    finally:
        lib.map_close(m)


def validate_transfer(cells, source, target):
    """Require bijective moves from existing material to free cells in X-major grids.

    source is a boolean map of existing sites. target marks available locations.
    Caller reserves both footprints before considering another move.
    """
    if cells.ndim != 2 or cells.shape[1] != 4 or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError('Expected integer old x, old y, new x, new y')
    if not len(cells):
        raise ValueError('Empty transfer')
    for grid, coords in ((source, cells[:, :2]), (target, cells[:, 2:])):
        x, y = coords.T
        if x.min() < 0 or y.min() < 0 or x.max() >= grid.shape[0] or y.max() >= grid.shape[1]:
            raise ValueError('Out of bounds')
        if not grid[x, y].all():
            raise ValueError('Missing source or occupied destination')
        if len(np.unique(x.astype('i8') * grid.shape[1] + y)) != len(cells):
            raise ValueError('Transfer would duplicate or drop a sample')
