"""Physical-sheet veto for annotation transfers between served region canvases.

Geometry/cuts are sampled by the native ownership reader. Preview ancestry only
selects the colour volume; each side always uses its own current surface frame.
"""
from pathlib import Path
import numpy as np

import fragment_turn as FT
import label_port as LP
import sheet_colour_mask as C


def setting(workspace, region):
    direct = C.setting(region)
    if direct is not None:
        return direct
    workspace = Path(workspace)
    pending, seen, found = [region], set(), {}
    catalogue = None
    while pending:
        reg = pending.pop()
        name = reg.get('name')
        if name in seen:
            continue
        seen.add(name)
        if reg.get('scroll') != region.get('scroll'):
            raise ValueError('annotation ownership ancestry crosses scrolls')
        spec = C.setting(reg)
        if spec is not None:
            found[C.digest(spec)] = spec
            continue
        source = reg.get('source_line') or (reg.get('pipeline_preview') or {}).get('source')
        if source:
            if catalogue is None:
                path = workspace / 'workspace.json'
                catalogue = {r['name']: r for r in C.read(path).get('regions', [])} if path.exists() else {}
            old = catalogue.get(source)
            path = workspace / old['dir'] / 'region.json' if old else workspace / 'regions' / source / 'region.json'
            if path.exists():
                pending.append(dict(C.read(path), **(old or {})))
        exploration = reg.get('exploration') or {}
        if exploration.get('id'):
            state = workspace / 'explorations' / exploration['id'] / 'state.json'
            if state.exists():
                saved = C.read(state).get('source_region')
                if saved:
                    pending.append(saved)
    if len(found) > 1:
        raise ValueError('annotation ownership ancestry names different colour volumes')
    return next(iter(found.values()), None)


class RegionCuts:
    def __init__(self, workspace, region):
        self.region = region
        self.spec = setting(workspace, region)
        self.source = None

    def ownership_cuts(self, rows, cols):
        rows, cols = np.asarray(rows), np.asarray(cols)
        unknown = np.full(rows.shape, np.nan, np.float32)
        if self.spec is None or not rows.size:
            return unknown, unknown.copy()
        if 'frozen' in self.spec:
            raise ValueError('annotation transfer needs native mesh-order ownership, not render-order snapshots')
        if self.source is None:
            self.source = C.Source(self.region, spec=self.spec)
        segment = (self.region.get('exploration') or {}).get('segment') or (self.region.get('pipeline_preview') or {}).get('segment')
        if segment:
            return self.source.point_cuts(rows, cols, mesh_order=True)
        u, v = np.full(rows.shape, -1, np.int64), np.full(rows.shape, -1, np.int64)
        for fragment in self.region['fragments']:
            x0, y0, x1, y1 = fragment['crop']
            use = (cols >= x0) & (cols < x1) & (rows >= y0) & (rows < y1) & (u < 0)
            u[use], v[use] = FT.crop_to_source(fragment, cols[use], rows[use])
        return self.source.point_cuts(v, u, mesh_order=True)


def allows(source, target, rows, cols, points, normals, target_rows, target_cols, target_frames):
    """False means a matched surface crosses a proven boundary on either side."""
    keep = target_rows >= 0
    if not keep.any() or (source.spec is None and target.spec is None):
        return keep
    selected = np.flatnonzero(keep)
    r, c = target_rows[selected], target_cols[selected]
    q, m = target_frames(r, c)
    keep[selected] &= LP.ownership_allows(source, target, rows[selected], cols[selected],
        points[selected], normals[selected], r, c, q, m)
    return keep
