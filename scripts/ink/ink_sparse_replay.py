"""Bounded annotation replay and exact site components on a sparse crop grid."""
from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy import ndimage

TILE = 256


class _OffsetPrimitives:
    """Keep Pillow's original float-to-integer decisions before tile translation.

    Drawing shifted fractional points directly changes truncation on the left
    of a tile. ImageDraw still computes curved joints in the original frame;
    only its final native primitives move onto the tile's integer grid.
    """
    def __init__(self, draw, offset):
        self.draw, self.offset = draw, np.asarray(offset, np.int64)

    def __getattr__(self, name):
        original = getattr(self.draw, name)
        if name not in ('draw_lines', 'draw_ellipse', 'draw_pieslice'):
            return original
        def shifted(coords, *args):
            points = np.trunc(np.asarray(coords, np.float64).reshape(-1,2)).astype(np.int64)-self.offset
            return original([tuple(map(int,p)) for p in points], *args)
        return shifted


def footprint(A, event, shape):
    """The legacy brush/run footprint as sorted crop-frame pixel indices."""
    h, w = shape
    radius = event.get('radius', 0)
    if float(radius) <= 0:
        parts = [np.arange(x0, x1, dtype=np.int64) + y*w
                 for y, x0, x1 in A.pixel_runs(event['pts'], shape) if x1 > x0]
    else:
        pts = np.asarray(event['pts'], np.float64).reshape(-1, 2)
        rad = max(1, int(round(radius)))
        origin = np.maximum(0, np.floor(pts.min(0))-rad-1).astype(np.int64)
        original_points = [tuple(p) for p in pts-origin]
        candidates = set()
        # Subdivide long segments for tile discovery; draw the ORIGINAL path in
        # each tile so subdivision never changes the brush or its curved joints.
        segments = zip(pts[:-1], pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]
        for a, b in segments:
            n = max(1, int(math.ceil(np.max(np.abs(b-a))/(TILE/2))))
            for i in range(n):
                p, q = a+(b-a)*(i/n), a+(b-a)*((i+1)/n)
                lo = np.floor(np.minimum(p, q)-rad-2).astype(np.int64)
                hi = np.ceil(np.maximum(p, q)+rad+3).astype(np.int64)
                x0, y0 = max(0, int(lo[0])), max(0, int(lo[1]))
                x1, y1 = min(w, int(hi[0])), min(h, int(hi[1]))
                for ty in range(y0//TILE, (y1+TILE-1)//TILE):
                    for tx in range(x0//TILE, (x1+TILE-1)//TILE):
                        candidates.add((ty, tx))
        parts = []
        for ty, tx in sorted(candidates):
            y, x = ty*TILE, tx*TILE
            image = A.Image.new('L', (min(TILE,w-x), min(TILE,h-y)), 0)
            draw = A.ImageDraw.Draw(image)
            draw.draw = _OffsetPrimitives(draw.draw, np.asarray([x,y])-origin)
            if len(original_points) > 1:
                draw.line(original_points, fill=255, width=2*rad, joint='curve')
            for px, py in original_points:
                draw.ellipse((px-rad,py-rad,px+rad,py+rad),fill=255)
            local = np.asarray(image) > 0
            yy, xx = np.nonzero(local)
            parts.append((yy+y).astype(np.int64)*w+xx+x)
    original = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
    result = original
    oy, ox = np.divmod(original, w)
    # turn_img reads each box from the ORIGINAL image and writes boxes in order.
    # Keeping that rule also handles overlapping turn boxes exactly.
    for x0, y0, x1, y1, turn in event.get('turns') or []:
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f'turn box {(x0,y0,x1,y1)} is outside {shape}')
        ry, rx = np.divmod(result, w)
        result = result[~((rx >= x0) & (rx < x1) & (ry >= y0) & (ry < y1))]
        inside = (ox >= x0) & (ox < x1) & (oy >= y0) & (oy < y1)
        xx, yy = ox[inside], oy[inside]
        if turn in ('flip_lr', 'rot180'):
            xx = x0+x1-1-xx
        if turn in ('flip_ud', 'rot180'):
            yy = y0+y1-1-yy
        result = np.concatenate((result, yy*w+xx))
    return np.unique(result)


class Tiles:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.tiles = {}
        self.cols = (shape[1]+TILE-1)//TILE

    def paint(self, idx, cls, depth=0, stroke=-1):
        yy, xx = np.divmod(idx, self.shape[1])
        ids = (yy//TILE)*self.cols + xx//TILE
        order = np.argsort(ids, kind='stable')
        keys, starts = np.unique(ids[order], return_index=True)
        for key, lo, hi in zip(keys, starts, list(starts[1:])+[len(order)]):
            ty, tx = divmod(int(key), self.cols)
            tile = self.tiles.get((ty, tx))
            if tile is None:
                if cls == 0:
                    continue
                shape = min(TILE, self.shape[0]-ty*TILE), min(TILE, self.shape[1]-tx*TILE)
                tile = dict(cls=np.zeros(shape, np.uint8), depth=np.zeros(shape, np.int16),
                            stroke=np.full(shape, -1, np.int32))
                self.tiles[ty, tx] = tile
            select = order[lo:hi]
            y, x = yy[select] % TILE, xx[select] % TILE
            tile['cls'][y, x] = cls
            tile['stroke'][y, x] = stroke
            if cls:
                tile['depth'][y, x] = depth  # erase retains historical depth, as replay does

    def read(self, rect):
        y0, y1, x0, x1 = rect
        shape = y1-y0, x1-x0
        out = dict(cls=np.zeros(shape, np.uint8), depth=np.zeros(shape, np.int16),
                   stroke=np.full(shape, -1, np.int32))
        for ty in range(y0//TILE, (y1+TILE-1)//TILE):
            for tx in range(x0//TILE, (x1+TILE-1)//TILE):
                tile = self.tiles.get((ty, tx))
                if tile is None:
                    continue
                a, b = ty*TILE, tx*TILE
                y, z = max(y0, a), min(y1, a+tile['cls'].shape[0])
                x, v = max(x0, b), min(x1, b+tile['cls'].shape[1])
                for key in out:
                    out[key][y-y0:z-y0, x-x0:v-x0] = tile[key][y-a:z-a, x-b:v-b]
        return out

    def indices(self, classes):
        pieces = []
        for (ty, tx), tile in self.tiles.items():
            y, x = np.nonzero(np.isin(tile['cls'], classes))
            pieces.append((y+ty*TILE).astype(np.int64)*self.shape[1]+x+tx*TILE)
        return np.sort(np.concatenate(pieces)) if pieces else np.empty(0, np.int64)

    def work_tiles(self, margin):
        radius = (margin+TILE-1)//TILE
        result = set()
        rows = (self.shape[0]+TILE-1)//TILE
        for (ty, tx), tile in self.tiles.items():
            if not ((tile['cls'] == 1) | (tile['cls'] == 2) | (tile['cls'] == 4)).any():
                continue
            for y in range(max(0, ty-radius), min(rows, ty+radius+1)):
                for x in range(max(0, tx-radius), min(self.cols, tx+radius+1)):
                    result.add((y, x))
        return sorted(result)


def replay(A, lab_dir, name, shape):
    tiles = Tiles(shape)
    p = Path(lab_dir)/f'{name}_edits.jsonl'
    edits = [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s] if p.exists() else []
    for i, e in enumerate(edits):
        erase = bool(e['erase'])
        tiles.paint(footprint(A, e, shape), 0 if erase else A.CLASSES[e['cls']],
                    0 if erase else A.F.painted_depth(e.get('view', {})), -1 if erase else i)
    return tiles, replay_bad(A, lab_dir, name, shape), edits


def replay_bad(A, lab_dir, name, shape):
    """Replay only bad-pixel edits when inference does not need training labels."""
    bad = Tiles(shape)
    p = Path(lab_dir)/f'{name}_bad_edits.jsonl'
    if p.exists():
        for line in p.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            bad.paint(footprint(A, e, shape), 0 if e.get('erase', False) else 1)
    return bad


class Components:
    def __init__(self):
        self.parent, self.first = [0], [0]

    def add(self, first):
        i = len(self.parent)
        self.parent.append(i); self.first.append(int(first))
        return i

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        pairs = np.unique(np.column_stack((a, b)), axis=0)
        for x, y in pairs:
            if not x or not y:
                continue
            x, y = self.root(int(x)), self.root(int(y))
            if x != y:
                if x > y:
                    x, y = y, x
                self.parent[y] = x
                self.first[x] = min(self.first[x], self.first[y])


def in_rects(y, x, rects, default=False):
    if rects is None:
        return np.full(len(y), default, bool)
    on = np.zeros(len(y), bool)
    for x0, y0, x1, y1 in rects:
        on |= (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
    return on


def label_tiles(A, tiles, bad, read_valid, *, areas=None, held=()):
    """The dense label_region result at labelled pixels, including exact sites.

    read_valid(rect) returns validity for a bounded crop rectangle (y0,y1,x0,x1).
    Each tile has enough halo for both the background ring and site-link radius.
    Connected components are joined at shared core edges, including empty cores
    through which a site's expanded footprint passes.
    """
    h, w = tiles.shape
    margin = int(max(A.RING_PX[1], A.SITE_LINK_PX/2))+2
    dsu, edges, parts = Components(), {}, []
    for ty, tx in tiles.work_tiles(margin):
        y0, x0 = ty*TILE, tx*TILE
        y1, x1 = min(h, y0+TILE), min(w, x0+TILE)
        ya, yb, xa, xb = max(0,y0-margin), min(h,y1+margin), max(0,x0-margin), min(w,x1+margin)
        patch = tiles.read((ya,yb,xa,xb))
        cls, dep, stroke = (patch[k] for k in ('cls','depth','stroke'))
        valid = np.asarray(read_valid((ya,yb,xa,xb)), bool) & (bad.read((ya,yb,xa,xb))['cls'] == 0)
        ink, notink = ((cls == 1) | (cls == 4)) & valid, (cls == 2) & valid
        letter = (cls == 4) & valid
        if not (ink | notink).any():
            continue
        ring = np.zeros_like(ink)
        if letter.any():
            dist, (iy,ix) = ndimage.distance_transform_edt(~letter, return_indices=True)
            ring = (dist >= A.RING_PX[0]) & (dist <= A.RING_PX[1]) & (cls == 0) & valid
            dep = np.where(ring, dep[iy,ix], dep).astype(np.int16)
        # Site membership includes both positive types and deliberate negatives.
        near_dist = ndimage.distance_transform_edt(~(ink | notink))
        near = near_dist <= A.SITE_LINK_PX/2
        comp, n = ndimage.label(near)
        core = np.s_[y0-ya:y1-ya, x0-xa:x1-xa]
        core_comp = comp[core]
        ids, first = np.unique(core_comp, return_index=True)
        lut = np.zeros(n+1, np.int64)
        for local, at in zip(ids, first):
            if local:
                r, c = divmod(int(at), x1-x0)
                lut[local] = dsu.add((r+y0)*w+c+x0)
        cc = lut[core_comp]
        if (ty-1, tx) in edges:
            dsu.join(edges[ty-1,tx][0], cc[0])
        if (ty, tx-1) in edges:
            dsu.join(edges[ty,tx-1][1], cc[:,0])
        edges[ty,tx] = cc[-1].copy(), cc[:,-1].copy()
        pos, neg = ink[core], (notink | ring)[core]
        yy, xx = np.nonzero(pos | neg)
        if len(yy):
            y, x = yy+y0, xx+x0
            parts.append(dict(indices=y.astype(np.int64)*w+x, pos=pos[yy,xx], neg=neg[yy,xx],
                              depth=dep[core][yy,xx], stroke=stroke[core][yy,xx], node=cc[yy,xx],
                              aoi=in_rects(y,x,areas,default=True), held=in_rects(y,x,held),
                              painted=np.isin(cls[core][yy,xx], [1,2,4])))
    keys = ('indices','pos','neg','depth','stroke','node','aoi','held','painted')
    dtype = dict(indices=np.int64, pos=bool, neg=bool, depth=np.int16, stroke=np.int32,
                 node=np.int64, aoi=bool, held=bool, painted=bool)
    arrays = {k: np.concatenate([p[k] for p in parts]) if parts else np.empty(0,dtype[k]) for k in keys}
    order = np.argsort(arrays['indices'], kind='stable')
    arrays = {k: v[order] for k,v in arrays.items()}
    roots = np.asarray([dsu.root(i) for i in range(len(dsu.parent))], np.int64)
    nodes = roots[arrays.pop('node')]
    xs = arrays['indices'] % w
    # label_region sorts components by labelled-pixel column mean; its stable
    # tie order is the first near-mask pixel in the original scan frame.
    sites = sorted(np.unique(nodes), key=lambda n: (xs[nodes == n].mean(), dsu.first[n]))
    site = np.zeros(len(nodes), np.int32)
    for k, node in enumerate(sites, 1):
        site[nodes == node] = k
    arrays.update(shape=np.asarray(tiles.shape,np.int64), site=site)
    bad_idx = bad.indices([1])
    if len(bad_idx):
        arrays['bad_indices'] = bad_idx
    return arrays


def region_labels(A, reg, lab_dir, areas, hold):
    """Round labels in compact form; saved PNGs are diagnostic views, not inputs."""
    name, scroll = reg['name'], A.scroll_of(reg)
    if (A.no_label_inputs(lab_dir,name) and not reg.get('training_exclusions') and
            not reg.get('physical_no_train')):
        return A._region_labels(reg,lab_dir,areas,hold)  # the established no-raster empty result
    from ink_mask_view import open_validity, open_mask, exclusion_path, points
    shape = reg['height'], reg['width']
    tiles,bad,edits = replay(A,lab_dir,name,shape)
    rects = A.verify_rects(reg,areas)
    held = [c for _,c,_ in A.no_train_parts(reg,hold)]
    raw_ink, raw_notink = tiles.indices([1,4]), tiles.indices([2])
    raw_labels = np.union1d(raw_ink,raw_notink)
    bad_idx = bad.indices([1])
    with ExitStack() as stack:
        valid = stack.enter_context(open_validity(reg))
        exclusions = [stack.enter_context(open_mask(exclusion_path(e,reg),shape))
                      for e in reg.get('training_exclusions',[])]
        def read_valid(rect):
            y0,y1,x0,x1 = rect
            result = valid[y0:y1,x0:x1] > 0
            for mask in exclusions:
                result &= ~(mask[y0:y1,x0:x1] > 0)
            return result
        def valid_points(indices):
            result = points(valid,indices)
            for mask in exclusions:
                result &= ~points(mask,indices)
            return result
        arrays = label_tiles(A,tiles,bad,read_valid,areas=rects,held=held)
        physical = reg.get('physical_no_train')
        if physical:
            mask = stack.enter_context(open_mask(exclusion_path(physical,reg),shape))
            arrays['held'] |= points(mask,arrays['indices'])
        notink_valid = int(valid_points(raw_notink).sum())
        labels_on_bad = int(valid_points(np.intersect1d(raw_labels,bad_idx,assume_unique=True)).sum())
    painted, held_pixels = arrays.pop('painted'), arrays.pop('held')
    empty = not len(np.setdiff1d(raw_labels,bad_idx,assume_unique=True))
    pos,neg,site = arrays['pos'],arrays['neg'],arrays['site']
    sites=[]
    for sid in np.unique(site):
        m=site==sid
        y,x=np.divmod(arrays['indices'][m],shape[1])
        st=sorted(int(v) for v in np.unique(arrays['stroke'][m]) if v>=0)
        sites.append(dict(site=int(sid),region=name,scroll=scroll,
                          bbox_xywh=[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)],
                          strokes=st,ink=int((m & pos).sum()),background=int((m & neg).sum()),
                          painted_depths=sorted({A.F.painted_depth(edits[i].get('view',{})) for i in st}),
                          verify=bool((m & painted & arrays['aoi']).any()),
                          verify_ink=int((m & pos & arrays['aoi']).sum()),
                          verify_background=int((m & neg & arrays['aoi']).sum()),
                          no_train=bool((m & held_pixels).any())))
    # Reconciliation of full-size saved PNG label views is diagnostic only in
    # the legacy replay. Report its omission explicitly; it never chose samples.
    check={cls:dict(saved=None,replayed=len(tiles.indices([value])),mismatch=None) for cls,value in A.CLASSES.items()}
    ink_count,notink_count = int(pos.sum()),int(neg.sum())
    region=dict(scroll=scroll,strokes=len(edits),ink_px=ink_count,background_px=notink_count,
                replay_check=check,replay_check_status='not compared; stroke logs supply labels',
                painted_depths=sorted({A.F.painted_depth(e.get('view',{})) for e in edits if not e['erase']}),
                off_surface_px=len(raw_labels)-ink_count-notink_valid,
                verify_rects=rects,no_train_rects=held,empty=empty,label_storage='indexed-pixels-v1')
    if len(bad_idx):
        region.update(bad_px=len(bad_idx),labels_on_bad_px=labels_on_bad)
    return dict(name=name,scroll=scroll,sites=sites,region=region,arrays=None if empty else arrays,
                strokes=len(edits),ink_px=ink_count,background_px=notink_count,empty=empty,check=check)
