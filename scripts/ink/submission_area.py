"""Read and validate native annotator polygon selections for beauty reports.

Coordinates are pixel edges. Rasterization tests pixel centres, with half-open
edge ownership matching ann_area.cpp. The physical cap uses continuous enclosed
area, never the bounding box or only the valid papyrus pixels.
"""
from __future__ import annotations

import math
import numpy as np


def polygon_area(points):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError('Invalid polygon coordinates')
    p = p - p[0]
    return abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))) / 2


def contains(points, point):
    x, y = point
    if not math.isfinite(x) or not math.isfinite(y):
        return False
    inside = False
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
        cross = (bx-ax)*(y-ay) - (by-ay)*(x-ax)
        if abs(cross) <= 1e-8 and min(ax,bx)-1e-8 <= x <= max(ax,bx)+1e-8 and min(ay,by)-1e-8 <= y <= max(ay,by)+1e-8:
            return True
        if (ay > y) != (by > y) and x < ax + (y-ay)*(bx-ax)/(by-ay):
            inside = not inside
    return inside


def validate(candidate, require_letters=True):
    """Fail closed on edited/stale geometry, scale or marker metadata."""
    points = candidate['display_polygon']
    px = polygon_area(points)
    if not 3 <= len(points) <= 256 or px < 1:
        raise ValueError('Invalid polygon perimeter')
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a, b, p):
        return abs(cross(a,b,p)) <= 1e-8 and all(min(a[k],b[k])-1e-8 <= p[k] <= max(a[k],b[k])+1e-8 for k in (0,1))
    for i, (a, b) in enumerate(zip(points, points[1:] + points[:1])):
        if math.dist(a,b) < 1e-6:
            raise ValueError('Duplicate polygon corners')
        c = points[(i+2) % len(points)]
        if abs(cross(a,b,c)) < 1e-8 and sum((a[k]-b[k])*(c[k]-b[k]) for k in (0,1)) > 0:
            raise ValueError('Polygon doubles back')
        for j in range(i+2, len(points)):
            if i == 0 and j == len(points)-1:
                continue
            c, d = points[j], points[(j+1) % len(points)]
            if (cross(a,b,c)*cross(a,b,d) < 0 and cross(c,d,a)*cross(c,d,b) < 0) or any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b))):
                raise ValueError('Polygon crosses or touches itself')
    um = float(candidate['voxel_um'])
    cm2 = px * um * um / 1e8
    if not math.isfinite(um) or um <= 0 or not 0 < cm2 <= 4:
        raise ValueError('Polygon exceeds 4 cm2 or has unknown physical scale')
    parts = candidate.get('crop_polygons', [])
    if not parts or not math.isclose(sum(polygon_area(p) for p in parts), px, abs_tol=1e-5, rel_tol=1e-10):
        raise ValueError('Polygon source mapping does not preserve its area')
    kept = []
    for p in candidate.get('letter_markers', []):
        if contains(points,p) and not any(math.dist(p,q) < 1 for q in kept):
            kept.append(p)
    if require_letters and (len(kept) < 10 or len(candidate.get('crop_letter_markers', [])) < 10):
        raise ValueError('Beauty polygon needs at least ten manual letter markers')
    return cm2


def crop_bounds(candidate):
    if not candidate.get('display_polygon'):
        return list(candidate['display_rect'])
    p = np.concatenate([np.asarray(part) for part in candidate['crop_polygons']])
    return [math.floor(p[:,0].min()), math.floor(p[:,1].min()),
            math.ceil(p[:,0].max()), math.ceil(p[:,1].max())]


def rasterize(polygons, shape):
    """Union of already transformed convex parts, exact at pixel centres."""
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    for points in polygons:
        p = np.asarray(points, dtype=np.float64)
        polygon_area(p)
        low, high = max(0,math.floor(p[:,1].min())), min(h,math.ceil(p[:,1].max()))
        for y in range(low,high):
            yy = y + .5
            a, b = p, np.roll(p,-1,axis=0)
            edges = (a[:,1] > yy) != (b[:,1] > yy)
            a, b = a[edges], b[edges]
            xs = np.sort(a[:,0] + (yy-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1]))
            for x, X in zip(xs[::2],xs[1::2]):
                lo, hi = max(0,math.ceil(x-.5)), min(w,math.ceil(X-.5))
                if hi > lo:
                    mask[y,lo:hi] = True
    return mask


def reading_mask(candidate, valid, require_letters=True):
    """Selection on the frozen source canvas; never fill a concave notch."""
    if candidate.get('selection_transfer'):
        from PIL import Image
        import ink_refresh as I
        if I.sha(candidate['selection_mask']) != candidate['selection_mask_sha256']:
            raise ValueError('Transferred selection mask changed')
        result = np.asarray(Image.open(candidate['selection_mask'])) > 0
        expected = rasterize([candidate['selection_transfer']['polygon']], valid.shape)
        if result.shape != valid.shape or not np.array_equal(result, expected):
            raise ValueError('Transferred mask differs from its saved material perimeter')
        return result
    if not candidate.get('display_polygon'):
        result = np.zeros(valid.shape, bool)
        x,y,X,Y = candidate['rect_canvas'];result[y:Y,x:X] = True
        return result
    validate(candidate, require_letters)
    result = rasterize(candidate['polygon_canvas'],valid.shape)
    if not (result & valid).any():
        raise ValueError('No valid papyrus inside polygon')
    markers = candidate.get('letter_markers_canvas', [])
    kept = []
    h, w = valid.shape
    for p in markers:
        if not all(math.isfinite(v) for v in p):
            continue
        x,y = map(math.floor,p)
        if 0 <= x < w and 0 <= y < h and valid[y,x] and result[y,x] and not any(math.dist(p,q)<1 for q in kept):
            kept.append(p)
    if require_letters and len(kept)<10:
        raise ValueError('Fewer than ten letter markers remain inside the valid selected papyrus')
    return result
