"""Exact exclusion queries with no search beyond the exclusion radius.

The parent proximity cache also measures nearby retained-label distances. An
expanded-sheet certificate needs only the strict distance < radius decision.
Infinity here means located and at least radius away, not an unlocated label.
"""
import numpy as np

import proximity_cache as PC


class Proximity(PC.Proximity):
    def __init__(self, surface, vox, *, workers=8):
        super().__init__(surface, vox, workers=workers)
        self.bounds = ((self.surface.min(0).astype(np.float64) - self.vox,
                        self.surface.max(0).astype(np.float64) + self.vox)
                       if len(self.surface) else None)
        self.identity.update(query_radius_vox=self.vox, bounded_implementation=PC.sha(__file__))

    def distances(self, pts):
        from scipy.spatial import cKDTree
        out = np.full(len(pts), np.inf, np.float64)
        if self.bounds is None:
            return out
        lo, hi = self.bounds
        sel = np.flatnonzero((pts >= lo).all(1) & (pts <= hi).all(1))
        if len(sel):
            if self.tree is None:
                self.tree = cKDTree(self.surface)
            out[sel], _ = self.tree.query(pts[sel], k=1, workers=self.workers,
                                         distance_upper_bound=self.vox)
        return out
