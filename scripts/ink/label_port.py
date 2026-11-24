"""Label port (2026-10-05): carry ink annotations from one assembled sheet of a scroll onto another -- the 10^3
sheet's strokes onto the 21^3 sheet that grew around it -- through 3-D, never through UV (user 2026-10-05: "if we
annotate and then generate a larger volume for a scroll, can we successfully port the annotations over?").

A label is a crop pixel of a line region with a class and the depth it was painted at: the replay of the region's
stroke log, which is what the trainers read (fl10_ink_finetune.replay). Its 3-D point is the old sheet's surface
point under the pixel plus the painted depth along the layers' inward normal. Both facts come from the sheet's
tifxyz and its ledger, exactly as vc_render_tifxyz rendered the stack (checked against the raw CT,
output/label_port_20261005/check_cell_centre.py: stack vs CT r 0.9999, mean |diff| 0.50 -- uint8 rounding -- at
depths -4, 0, +4 on the PHerc0211, PHerc0343 c and PHerc0343 upright sheets; at the bare node r 0.96-0.98, and
without the reflection or with the normal flipped r < 0.12, check_conventions.py):
  sheet pixel (v, u) is tifxyz CELL (v, c(u)) -- c(u) = col0 + col1 - 2 - u on the columns [col0 - 1, col1) of a
  reflected piece, u elsewhere -- rendered at the cell's bilinear centre P, the mean of its four corner nodes;
  layer d (k = centre + d) sits at P + d n, n = -normalize(dP/dc x dP/dr) of that bilinear patch.

The new sheet takes the labels pixel by pixel. Every new surface cell near a labelled area gets the label state of
the NEAREST old surface cell -- labelled or not, so label edges stay where they were -- when the two surfaces
agree there: normal offset <= 4 vox, tangential offset <= 1.5 vox, normals within ~45 deg. These proximity tests
alone cannot distinguish compressed sheets. Where stitched colours identify another sheet, the native ownership
cuts veto transfers crossing that boundary on either surface. Unknown colours retain the geometric tests.
Where the old surface ends, a label may
reach one pixel past its edge. The painted depth moves by the offset
between the surfaces, d' = round(<P_old + d n_old - P_new, n_new>), so a label stays on the papyrus voxel it was
painted on; one pushed past the stack's +-10 layers is dropped. A label from a held-out piece (no_train_areas)
only lands on a held-out piece of the target box. A pixel the target region labelled itself keeps its label.

Output, per target region: one exact-pixel-run record (radius 0; fl10_ink_finetune.runs_mask) per class and
painted depth, appended to <R>_edits.jsonl; the masks replayed from the whole log; the old files kept under
labels/ported/<run>/before/; and a report of every source label pixel's fate (port.json, in labels/ported/<run>/
and in --out). Without --write it is a dry run: the report, the ported rasters and previews only. --write needs a
trainer rasteriser that replays exact pixel runs (fl10_ink_finetune.raster with radius 0).

Usage:
  label_port.py port --from-ws WS --from-sheet SHEET [--from-labels DIR] [--to-ws WS2] --to-sheet SHEET2
                     [--to-labels DIR] [--out DIR] [--write]
  label_port.py --selftest
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
Image.MAX_IMAGE_PIXELS = None   # our own trusted rasters: a line of the PHerc0211 21^3 squares sheet is 5,628 x 34,274 = 193 Mpx (> PIL's 179 Mpx bomb guard)
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'first_letters'))
import fl10_ink_hunt as H  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toolchain_env as TE  # noqa: E402  -- stored paths written on another machine
import tif_view as TV  # noqa: E402  -- packed (deflate) block exports since 2026-10-21
import fl10_ink_finetune as F  # noqa: E402
import fragment_turn as FT  # noqa: E402  -- a fragment's turn (2026-10-24): crop px <-> sheet px through it
import line_stack as LS  # noqa: E402  -- a line's stack: stack.npy or a window into its sheet volume (2026-10-21)

NORMAL_TOL = 4.0          # geometric candidate tolerance; proximity alone does not establish sheet identity
TANGENT_TOL = 1.5         # vox: and this close along the surface (node pitch ~1 vox; stretched grids up to 1.5)
MIN_COS = 0.7             # normals within ~45 deg
REACH = float(np.hypot(NORMAL_TOL, TANGENT_TOL)) + 0.05
CELL = 8.0                # vox: the coarse grid gathering the surface nodes near the labels (> REACH)
DEPTH_LIMIT = 10          # the stacks hold layers -10..+10
CONTINUITY = 3.0          # vox: a neighbour node farther than this is across a seam (no derivative through it)
BLOCK_BYTES = 64 << 20    # tifxyz rows read per block: about this many bytes of x, y, z
CLASSES = dict(F.CLASSES)  # {'ink': 1, 'notink': 2, 'unsure': 3}
NAMES = {v: k for k, v in CLASSES.items()}
FATES = ('ported', 'outside_source_fragments', 'no_source_surface', 'no_target_surface', 'surfaces_disagree',
         'outside_target_regions', 'outside_target_valid', 'depth_out_of_range', 'held_out_at_source',
         'target_already_labelled', 'foreign_sheet')


# ------------------------------------------------------------------------------------------- pixel-run records
def runs_of(mask):
    """Exact pixel runs of a boolean mask, row-major: [[x0, y], [x1, y], ...] with x1 inclusive."""
    m = np.asarray(mask, bool)
    pad = np.zeros((m.shape[0], m.shape[1] + 2), np.int8)
    pad[:, 1:-1] = m
    d = np.diff(pad, axis=1)
    sy, sx = np.nonzero(d == 1)
    ey, ex = np.nonzero(d == -1)
    out = np.empty((2 * sy.size, 2), np.int64)
    out[0::2, 0], out[0::2, 1] = sx, sy
    out[1::2, 0], out[1::2, 1] = ex - 1, ey
    return out.tolist()


def run_slices(pts, shape):
    """Validated row slices with exactly the rasteriser's clipping semantics."""
    q = np.asarray(pts, np.int64).reshape(-1, 2)
    if len(q) % 2:
        raise ValueError(f'pixel runs need point pairs, got {len(q)} points')
    q = q.reshape(-1, 2, 2)
    if (q[:, 0, 1] != q[:, 1, 1]).any() or (q[:, 1, 0] < q[:, 0, 0]).any():
        raise ValueError('a pixel run must stay on one row and run left to right')
    for (x0, y), (x1, _) in q:
        if 0 <= y < shape[0]:
            yield y, slice(max(0, x0), min(shape[1], x1 + 1))


def runs_mask(pts, shape):
    """The pixels of a run list (fl10_ink_finetune.runs_mask's rule; a malformed list is an error)."""
    m = np.zeros(shape, bool)
    for y, span in run_slices(pts, shape):
        m[y, span] = True
    return m


def raster(pts, rad, shape, turns=None):
    """A log record's crop pixels: exact runs for radius 0, else the trainers' brush footprint."""
    if float(rad) <= 0:
        m = runs_mask(pts, shape)
        return H.turn_img(m, [tuple(t) for t in turns]) if turns else m
    return F.raster(pts, rad, shape, turns)


def trainer_replays_runs():
    """True when fl10_ink_finetune.raster (what every trainer replays logs with) paints radius-0 records as runs."""
    try:
        m = F.raster([[0, 0], [1, 0]], 0, (1, 4))
    except Exception:  # noqa: BLE001 -- an old rasteriser may refuse the record in any way
        return False
    return int(m.sum()) == 2 and bool(m[0, 0] and m[0, 1])


def replay(lab_dir, name, shape):
    """Class (0 none, 1 ink, 2 not ink, 3 unsure) and painted depth per crop pixel, and the log: the trainers'
    replay (fl10_ink_finetune.replay), with radius-0 records as exact runs."""
    cls = np.zeros(shape, np.uint8)
    dep = np.zeros(shape, np.int16)
    p = Path(lab_dir) / f'{name}_edits.jsonl'
    edits = [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s] if p.exists() else []
    for e in edits:
        # Annotator strokes already contain exact pixel runs. Painting those runs
        # directly avoids a full-line mask and scan for every individual stroke.
        # Erasing still leaves the old depth behind, as in the raster path.
        if float(e['radius']) <= 0 and not e.get('turns'):
            erase = bool(e.get('erase'))
            label = 0 if erase else CLASSES[e['cls']]
            depth = 0 if erase else F.painted_depth(e.get('view', {}))
            for y, span in run_slices(e['pts'], shape):
                cls[y, span] = label
                if not erase:
                    dep[y, span] = depth
            continue
        m = raster(e['pts'], e['radius'], shape, e.get('turns'))
        if e.get('erase'):
            cls[m] = 0
            continue
        cls[m] = CLASSES[e['cls']]
        dep[m] = F.painted_depth(e.get('view', {}))
    return cls, dep, edits


# ----------------------------------------------------------------------------------------------------- sheets
class Cells:
    """The CELL-vox cells holding some points, grown by `grow` cells on every side (a sparse set)."""

    def __init__(self, pts, grow):
        q = np.floor(np.asarray(pts, np.float64) / CELL).astype(np.int64)
        keys = np.unique(self._key(q))
        for _ in range(grow):
            d = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], np.int64)
            qq = self._unkey(keys)
            keys = np.unique(self._key((qq[:, None, :] + d[None]).reshape(-1, 3)))
        self.keys = keys

    @staticmethod
    def _key(q):
        q = q + (1 << 20)
        return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]

    @staticmethod
    def _unkey(k):
        return np.stack([(k >> 42) & 0x1FFFFF, (k >> 21) & 0x1FFFFF, k & 0x1FFFFF], -1) - (1 << 20)

    def __call__(self, pts):
        k = self._key(np.floor(np.asarray(pts, np.float64) / CELL).astype(np.int64))
        i = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        return self.keys[i] == k if len(self.keys) else np.zeros(len(k), bool)


def bilinear_frame(P00, P01, P10, P11):
    """A cell's render point and inward normal from its corner nodes (row, col offsets 00 01 10 11; nan = none):
    the bilinear centre (their mean) and n = -normalize(dP/dc x dP/dr) of the bilinear patch there. nan where a
    corner is missing or the cell spans a seam (an edge longer than CONTINUITY)."""
    with np.errstate(invalid='ignore'):
        e = [np.linalg.norm(a - b, axis=-1) for a, b in ((P00, P01), (P10, P11), (P00, P10), (P01, P11))]
        ok = np.all([x < CONTINUITY for x in e], axis=0)
    P = (P00 + P01 + P10 + P11) / 4
    n = -np.cross((P01 - P00 + P11 - P10) / 2, (P10 - P00 + P11 - P01) / 2)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        n = np.where(nn > 1e-6, n / nn, np.nan)
    P[~ok], n[~ok] = np.nan, np.nan
    return P, n


def cell_frames(Xb, rr, cc):
    """bilinear_frame of cells (rr, cc) of a block of tifxyz rows Xb (rows, cols, 3; nan = no surface)."""
    R, C = Xb.shape[:2]
    ok = (rr + 1 < R) & (cc + 1 < C)
    r1, c1 = np.where(ok, rr + 1, rr), np.where(ok, cc + 1, cc)
    P, n = bilinear_frame(*(Xb[a, b].astype(np.float64) for a, b in ((rr, cc), (rr, c1), (r1, cc), (r1, c1))))
    P[~ok], n[~ok] = np.nan, np.nan
    return P, n


class Sheet:
    """One assembled sheet as a workspace serves it: its line regions (crop <-> sheet pixels through their
    fragments), its tifxyz (node -> world xyz, -1 = no surface), the ledger's reflected pieces, its held-out pieces
    and its labels directory."""

    def __init__(self, ws, sheet, labels=None):
        self.ws = Path(ws).resolve()
        spec = H.read(self.ws / 'workspace.json')
        self.name = sheet
        self.regions = []                                 # region.json + the workspace's entry; 'path' = the pack
        for r in spec['regions']:
            if r.get('sheet') == sheet and not r.get('preview'):    # a close-up preview is no sheet region
                d = TE.local_path(r['dir'], base=self.ws).resolve()
                self.regions.append(dict(H.read(d / 'region.json'), **r, path=d))
        if not self.regions:
            # a sheet the workspace no longer serves (2026-10-08: the old PHerc0211 lines were retired for the rebuilt
            # fix2 sheet; their packs stay): its packs on disk -- region.json carries everything used here
            for rj in sorted((self.ws / 'regions').glob('*/region.json')):
                info = H.read(rj)
                if info.get('sheet') == sheet:
                    d = rj.parent.resolve()
                    self.regions.append(dict(info, dir=str(d.relative_to(self.ws)), path=d))
        if not self.regions:
            raise SystemExit(f'{self.ws}: no region of sheet {sheet!r}')
        boxes = {r['box'] for r in self.regions}
        reports = {str(r['layers_report']) for r in self.regions}
        if len(boxes) != 1 or len(reports) != 1:
            raise SystemExit(f'{sheet}: its regions disagree on the box {boxes} or the layers {reports}')
        self.box, self.scroll = boxes.pop(), self.regions[0].get('scroll')
        rep = H.read(TE.local_path(reports.pop()))
        self.blocks = []
        if rep.get('ledger'):
            led = H.read(TE.local_path(rep['ledger']))
            self.tifxyz = TE.local_path(led['segment'])
            self.xyz = [TV.open_view(self.tifxyz / f'{a}.tif') for a in 'xyz']
            self.shape = self.xyz[0].shape
            fields = led['piece_fields']
            self.pieces = [dict(zip(fields, p), id=i + 1) for i, p in enumerate(led['pieces'])]
        elif rep.get('blocks'):
            self._init_blocks(sheet, rep)
        else:
            raise SystemExit(f'{sheet}: its layers report names neither a ledger nor blocks')
        refl = sorted((p['col0'] - 1, p['col1']) for p in self.pieces if p['reflected'])
        self.refl = np.array(refl, np.int64).reshape(-1, 2)
        if len(self.refl) and ((self.refl[1:, 0] < self.refl[:-1, 1]).any() or (self.refl[:, 1] <= self.refl[:, 0]).any()):
            raise SystemExit(f'{sheet}: reflected pieces overlap in the ledger')
        self.labels = Path(labels) if labels else self.ws / 'labels'
        areas = spec['no_train_areas'] if 'no_train_areas' in spec else \
            (H.read(TE.local_path(spec['config'])).get('no_train_areas', []) if spec.get('config') and TE.local_path(spec['config']).exists() else [])
        self.held_areas = [a for a in areas if a['box'] == self.box]
        held = {p for a in self.held_areas for p in a['pieces']}
        self.frags = []                                   # (region index, fragment) over all regions
        for i, r in enumerate(self.regions):
            for fr in r['fragments']:
                try:
                    FT.check_fragment(fr)            # the crop is the (turned) size of the source
                except ValueError as e:
                    raise SystemExit(f"{r['name']}: fragment {fr.get('piece')}: {e}") from e
                self.frags.append((i, fr))
        self.held_rects = [fr['source'] for _, fr in self.frags if fr.get('piece') in held]
        self._ownership_ready = False
        self._ownership_source = None

    def ownership_cuts(self, rows, node_cols):
        """Native ownership intervals in the same normal frame as cells/gather."""
        if not self._ownership_ready:
            import sheet_colour_mask as SCM
            if SCM.setting(self.regions[0]) is not None:
                self._ownership_source = SCM.Source(self.regions[0])
            self._ownership_ready = True
        if self._ownership_source is None:
            unknown = np.full(np.asarray(rows).shape, np.nan, np.float32)
            return unknown, unknown
        return self._ownership_source.point_cuts(rows, self.sheet_col(node_cols), mesh_order=True)

    def _init_blocks(self, sheet, rep):
        """Block mode (2026-10-08: the PHerc0211 / PHerc1203 21^3 sheets are inked and rendered in column blocks, one
        tifxyz per block): block k serves the sheet columns [col0, col1) and its node column c is the sheet's column
        col0 + c (its export ledger's window rule); its tifxyz has the extra node row and column of a node grid, so a
        cell (r, c) of the block is whole inside it. The blocks tile the sheet, so the sheet's cell columns are one
        global grid: cell (r, col0 + c) of the sheet = cell (r, c) of block k. Ledger pieces are block columns,
        shifted by col0 here (a reflected range maps onto itself either way)."""
        self.tifxyz = TE.local_path(rep.get('blocks_from') or '')
        self.xyz = None
        pieces, end = [], 0
        for b in sorted(rep['blocks'], key=lambda q: int(q['col0'])):
            L = H.read(TE.local_path(b['ledger']))
            c0, c1 = int(b['col0']), int(b['col1'])
            w = L.get('window') or {}
            appended = str(b.get('k', '')).startswith('cu:')      # a close-up window appended past the sheet's columns
            if (int(w.get('col0', -1)), int(w.get('col1', -1))) != (c0, c1):
                if appended:         # 2026-10-09: a close-up staged AGAIN rewrites its ledger in place, and the report
                    continue         # keeps the stale entry of its first window beside the new one: skip the stale one
                raise SystemExit(f'{sheet}: block {b.get("k")} window {w} is not the report window [{c0}, {c1})')
            if c0 != end and not appended:          # the sheet's own blocks tile; appended windows may leave gaps
                raise SystemExit(f'{sheet}: block {b.get("k")} window {w} does not continue the tiling at {end}')
            seg = TE.local_path(L['segment'])
            shape = (L.get('node_grid') or {}).get('shape_hw')
            xyz = [TV.open_view(seg / f'{a}.tif', shape=shape) for a in 'xyz']
            if xyz[0].shape[1] < c1 - c0 + 1:
                raise SystemExit(f'{sheet}: block {b.get("k")} tifxyz {xyz[0].shape} is narrower than its window + 1')
            f = L['piece_fields']
            for p in L['pieces']:
                d = dict(zip(f, p))
                d['col0'], d['col1'] = d['col0'] + c0, d['col1'] + c0
                pieces.append(d)
            self.blocks.append(dict(c0=c0, c1=c1, xyz=xyz, shape=xyz[0].shape))
            end = max(end, c1)
        self.starts = np.array([b['c0'] for b in self.blocks], np.int64)
        self.shape = (max(b['shape'][0] for b in self.blocks), end + 1)
        self.pieces = [dict(p, id=i + 1) for i, p in enumerate(pieces)]

    def node_col(self, u):
        """Sheet pixel column -> tifxyz node column (and back: each reflected range maps onto itself)."""
        u = np.asarray(u, np.int64)
        c = u.copy()
        if len(self.refl):
            i = np.searchsorted(self.refl[:, 0], u, side='right') - 1
            ii = np.maximum(i, 0)
            m = (i >= 0) & (u < self.refl[ii, 1])
            c[m] = self.refl[ii[m], 0] + self.refl[ii[m], 1] - 1 - u[m]
        return c

    sheet_col = node_col

    def piece_at(self, u):
        """Ledger piece id (1-based) holding each sheet column, 0 for none."""
        a = np.array([p['col0'] - 1 for p in self.pieces], np.int64)
        b = np.array([p['col1'] for p in self.pieces], np.int64)
        order = np.argsort(a)
        i = np.searchsorted(a[order], np.asarray(u, np.int64), side='right') - 1
        ii = order[np.maximum(i, 0)]
        ok = (i >= 0) & (np.asarray(u) < b[ii])
        return np.where(ok, ii + 1, 0)

    def held(self, u, v):
        m = np.zeros(np.shape(u), bool)
        for u0, v0, u1, v1 in self.held_rects:
            m |= (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
        return m

    def place(self, u, v):
        """Sheet pixels -> region index (-1 where no region shows them), crop y, crop x, fragment piece."""
        u, v = np.asarray(u, np.int64), np.asarray(v, np.int64)
        ri = np.full(u.size, -1, np.int64)
        cy, cx, pc = (np.zeros(u.size, np.int64) for _ in range(3))
        order = np.argsort(u, kind='stable')
        us = u[order]
        for i, fr in self.frags:
            u0, v0, u1, v1 = fr['source']
            a, b = np.searchsorted(us, [u0, u1])
            idx = order[a:b]
            sel = idx[(v[idx] >= v0) & (v[idx] < v1) & (ri[idx] < 0)]
            xs, ys = FT.source_to_crop(fr, u[sel], v[sel])       # through the fragment's turn
            ri[sel], cy[sel], cx[sel], pc[sel] = i, ys, xs, fr.get('piece', 0)
        return ri, cy, cx, pc

    def gather(self, keep):
        """Every surface cell whose corner point keep() accepts (within a voxel of its centre; the cell sets carry
        a CELL margin), with its render point and inward normal: rows, cols, P (N, 3), n (N, 3). The tifxyz is read
        in row blocks with the next row as halo."""
        out = [[], [], [], []]
        parts = [(self.xyz, self.shape, 0)] if not self.blocks else [(b['xyz'], b['shape'], b['c0']) for b in self.blocks]
        for xyz, (R, C), col0 in parts:                   # block mode: each block's cells, at col0 + c
            step = max(1, int(BLOCK_BYTES // (12 * C)))
            for r0 in range(0, R - 1, step):
                r1 = min(R - 1, r0 + step)
                Xb = np.stack([np.asarray(x[r0:r1 + 1], np.float32) for x in xyz], -1)
                Xb[(Xb < -0.5).any(-1)] = np.nan
                rr, cc = np.nonzero(np.isfinite(Xb[:r1 - r0]).all(-1))
                k = keep(Xb[rr, cc])
                rr, cc = rr[k], cc[k]
                if rr.size:
                    P, n = cell_frames(Xb, rr, cc)
                    g = np.isfinite(n).all(-1)
                    for lst, val in zip(out, (rr[g] + r0, cc[g] + col0, P[g], n[g])):
                        lst.append(val)
        if not out[0]:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3))
        return tuple(np.concatenate(v) for v in out)

    def cells(self, r, c):
        """Render points and inward normals of cells (r, c) read straight from the tifxyz (nan without surface)."""
        r, c = np.asarray(r, np.int64), np.asarray(c, np.int64)
        if self.blocks:                                   # block mode: each cell from the block holding its column
            P = np.full(r.shape + (3,), np.nan)
            n = np.full(r.shape + (3,), np.nan)
            bi = np.searchsorted(self.starts, c, side='right') - 1
            for k in np.unique(bi):
                if k < 0:
                    continue
                b = self.blocks[k]
                m = (bi == k) & (c < b['c1'])
                if m.any():
                    P[m], n[m] = self._cells_of(b['xyz'], b['shape'], r[m], c[m] - b['c0'])
            return P, n
        return self._cells_of(self.xyz, self.shape, r, c)

    @staticmethod
    def _cells_of(xyz, shape, r, c):
        R, C = shape
        ok = (r >= 0) & (r + 1 < R) & (c >= 0) & (c + 1 < C)
        rr, cc = np.where(ok, r, 0), np.where(ok, c, 0)
        o = np.lexsort((cc, rr))                          # row-major reads of the memmapped tifxyz
        ro, co = rr[o], cc[o]

        def node(dr, dc):
            Q = np.empty((ro.size, 3), np.float64)
            for i, x in enumerate(xyz):
                Q[:, i] = np.asarray(x[ro + dr, co + dc], np.float64)
            Q[(Q < -0.5).any(-1)] = np.nan
            return Q
        Ps, ns = bilinear_frame(node(0, 0), node(0, 1), node(1, 0), node(1, 1))
        P, n = np.empty_like(Ps), np.empty_like(ns)
        P[o], n[o] = Ps, ns
        P[~ok], n[~ok] = np.nan, np.nan
        return P, n


# ------------------------------------------------------------------------------------------------------ port
def agree(Pa, na, Pb, nb):
    """Do surface points a and b sit on one papyrus? normal offset, tangential offset, cos of the normals."""
    d = Pb - Pa
    h = np.einsum('ij,ij->i', d, na)
    t = np.linalg.norm(d - h[:, None] * na, axis=-1)
    cs = np.einsum('ij,ij->i', na, nb)
    with np.errstate(invalid='ignore'):
        ok = (np.abs(h) <= NORMAL_TOL) & (t <= TANGENT_TOL) & (np.abs(cs) >= MIN_COS)
    return ok & np.isfinite(h) & np.isfinite(t) & np.isfinite(cs), h, t, cs


def stats(a):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return None
    q = np.percentile(a, (5, 50, 95))
    return dict(n=int(a.size), min=round(float(a.min()), 3), p5=round(float(q[0]), 3), p50=round(float(q[1]), 3),
                p95=round(float(q[2]), 3), max=round(float(a.max()), 3))


def ownership_allows(src, dst, sr, sc, Pa, na, tr, tc, Pb, nb):
    """Consume native cuts; never equate palette IDs between different surfaces."""
    ai, ao = src.ownership_cuts(sr, sc)
    bi, bo = dst.ownership_cuts(tr, tc)
    # Cuts are integer render samples. Use the same nearest-layer rounding as
    # transferred painted depth: a 3.5-voxel offset lands on excluded layer 4.
    ab = np.rint(np.einsum('ij,ij->i', Pb - Pa, na))
    ba = np.rint(np.einsum('ij,ij->i', Pa - Pb, nb))
    return ~((ab >= ai) | (ab <= ao) | (ba >= bi) | (ba <= bo))


def port(src: Sheet, dst: Sheet, keep_target=True, log=print):
    """Port src's labels onto dst. Returns the report and, per target region, the ported class and depth rasters
    (crop grids; ported pixels only, the target's own labels left out)."""
    t0 = time.time()
    # 1. every labelled source pixel: its sheet pixel, node and 3-D point
    su, sv, scls, sdep, sreg, sy_l, sx_l = [], [], [], [], [], [], []
    fate_by_region = {}
    for i, r in enumerate(src.regions):
        cls, dep, _ = replay(src.labels, r['name'], (r['height'], r['width']))
        ys, xs = np.nonzero(cls)
        hit = np.zeros(ys.size, bool)
        for fr in r['fragments']:
            c0, r0, c1, r1 = fr['crop']
            m = (xs >= c0) & (xs < c1) & (ys >= r0) & (ys < r1) & ~hit
            hit |= m
            us_, vs_ = FT.crop_to_source(fr, xs[m], ys[m])    # through the fragment's turn
            su.append(us_)
            sv.append(vs_)
            scls.append(cls[ys[m], xs[m]])
            sdep.append(dep[ys[m], xs[m]])
            sreg.append(np.full(int(m.sum()), i, np.int64))
            sy_l.append(ys[m])
            sx_l.append(xs[m])
        fate_by_region[r['name']] = dict(labelled=int(ys.size), outside_source_fragments=int((~hit).sum()))
    cat = (lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt))
    su, sv, scls, sdep, sreg = cat(su, np.int64), cat(sv, np.int64), cat(scls, np.uint8), cat(sdep, np.int64), cat(sreg, np.int64)
    sy_l, sx_l = cat(sy_l, np.int64), cat(sx_l, np.int64)
    n_lab = su.size
    fate = np.zeros(n_lab, np.int8)                       # index into FATES; 0 = ported until told otherwise
    sc = src.node_col(su)
    Ps0, ns0 = src.cells(sv, sc)
    has = np.isfinite(Ps0).all(-1) & np.isfinite(ns0).all(-1)
    log(f'[port] {src.name} -> {dst.name}: {n_lab} labelled px on {len(src.regions)} regions '
        f'({int((~has).sum())} without source surface)')
    report = dict(schema='label-port-v1', created_utc=H.now(),
                  tolerances=dict(normal_vox=NORMAL_TOL, tangent_vox=TANGENT_TOL, min_cos=MIN_COS,
                                  depth_limit=DEPTH_LIMIT, cell_vox=CELL, reach_vox=round(REACH, 3)),
                  source=dict(workspace=str(src.ws), sheet=src.name, box=src.box, scroll=src.scroll,
                              tifxyz=str(src.tifxyz), labels=str(src.labels), regions=[r['name'] for r in src.regions],
                              held_out=[a['name'] for a in src.held_areas]),
                  target=dict(workspace=str(dst.ws), sheet=dst.name, box=dst.box, scroll=dst.scroll,
                              tifxyz=str(dst.tifxyz), labels=str(dst.labels), regions=[r['name'] for r in dst.regions],
                              held_out=[a['name'] for a in dst.held_areas]))
    if src.scroll != dst.scroll:
        raise SystemExit(f'{src.name} is {src.scroll}, {dst.name} is {dst.scroll}: labels never cross scrolls')
    out_c = {r['name']: np.zeros((r['height'], r['width']), np.uint8) for r in dst.regions}
    out_d = {r['name']: np.zeros((r['height'], r['width']), np.int16) for r in dst.regions}
    if not has.any():
        report.update(source_labels=dict(pixels=int(n_lab)), seconds=round(time.time() - t0, 1))
        return report, out_c, out_d
    # 2. the source surface near the labels (all wraps: the nearest old node decides) and the target nodes there
    near = Ps0[has]
    q_r, q_c, q_P, q_n = src.gather(Cells(near, 2))
    t_r, t_c, t_P, t_n = dst.gather(Cells(near, 1))
    log(f'[port] gathered {q_r.size} source nodes and {t_r.size} target nodes near the labels '
        f'({time.time() - t0:.0f} s)')
    # the labelled pixels' own frames, from the gathered grid (same normals as every other node)
    qkey = q_r * src.shape[1] + q_c
    qo = np.argsort(qkey)
    skey = sv * src.shape[1] + sc
    j = np.minimum(np.searchsorted(qkey[qo], skey), max(len(qo) - 1, 0))
    found = has & (qkey[qo][j] == skey) if len(qo) else np.zeros(n_lab, bool)
    s_P = np.full((n_lab, 3), np.nan)
    s_n = np.full((n_lab, 3), np.nan)
    s_P[found], s_n[found] = q_P[qo[j[found]]], q_n[qo[j[found]]]
    fate[~(found & np.isfinite(s_n).all(-1))] = FATES.index('no_source_surface')
    # source label lookup by node: labelled state of any gathered source node
    lab_key_o = np.argsort(skey)
    held_src = src.held(su, sv)
    # 3. backward: each target node takes the state of its nearest source node, where the surfaces agree
    tgt_tree_ok = t_r.size > 0 and q_r.size > 0
    t_u = dst.sheet_col(t_c)
    t_ri, t_cy, t_cx, t_pc = dst.place(t_u, t_r)
    t_held = dst.held(t_u, t_r)
    depth_shift, offs_h, offs_t, offs_c, pair_lists = [], [], [], [], []
    if tgt_tree_ok:
        dist, jq = cKDTree(q_P).query(t_P, distance_upper_bound=REACH)
        reach = np.isfinite(dist)
        jq = np.where(reach, jq, 0)
        ok, h, t, cs = agree(q_P[jq], q_n[jq], t_P, t_n)
        ok &= reach
        candidates = np.flatnonzero(ok)
        ok[candidates] &= ownership_allows(src, dst,
            q_r[jq[candidates]], q_c[jq[candidates]], q_P[jq[candidates]], q_n[jq[candidates]],
            t_r[candidates], t_c[candidates], t_P[candidates], t_n[candidates])
        offs_h, offs_t, offs_c = h[ok], t[ok], cs[ok]
        # the source node's label (if labelled)
        nk = q_r[jq] * src.shape[1] + q_c[jq]
        li = np.minimum(np.searchsorted(skey[lab_key_o], nk), max(n_lab - 1, 0))
        is_lab = ok & (skey[lab_key_o][li] == nk) if n_lab else np.zeros(len(nk), bool)
        lab_idx = lab_key_o[li]
        is_lab &= fate[lab_idx] != FATES.index('no_source_surface')
        sel = np.nonzero(is_lab)[0]
        li_sel = lab_idx[sel]
        L = q_P[jq[sel]] + sdep[li_sel][:, None] * q_n[jq[sel]]
        dT = np.rint(np.einsum('ij,ij->i', L - t_P[sel], t_n[sel])).astype(np.int64)
        keep = (np.abs(dT) <= DEPTH_LIMIT) & (t_ri[sel] >= 0)
        keep &= ~held_src[li_sel] | t_held[sel]
        sel, li_sel, dT = sel[keep], li_sel[keep], dT[keep]
        for i, r in enumerate(dst.regions):
            m = t_ri[sel] == i
            if not m.any():
                continue
            valid = np.asarray(Image.open(r['path'] / 'valid.png')) > 0
            yy, xx = t_cy[sel[m]], t_cx[sel[m]]
            v_ok = valid[yy, xx]
            own = np.zeros(yy.size, bool)
            if keep_target:
                own_c, _, _ = replay(dst.labels, r['name'], (r['height'], r['width']))
                own = own_c[yy, xx] > 0
            w = v_ok & ~own
            out_c[r['name']][yy[w], xx[w]] = scls[li_sel[m][w]]
            out_d[r['name']][yy[w], xx[w]] = dT[m][w]
            depth_shift.append(dT[m][w] - sdep[li_sel[m][w]])
            pair_lists.append((np.full(int(w.sum()), i, np.int64), yy[w], xx[w], li_sel[m][w], dT[m][w]))
    # 4. forward: every labelled source pixel's fate (its nearest target node, the same tests)
    fwd = (fate == 0)
    if fwd.any() and t_r.size:
        fi = np.nonzero(fwd)[0]
        dist, jt = cKDTree(t_P).query(s_P[fi], distance_upper_bound=REACH)
        reach = np.isfinite(dist)
        fate[fi[~reach]] = FATES.index('no_target_surface')
        fi, jt = fi[reach], jt[reach]
        ok, _, _, _ = agree(s_P[fi], s_n[fi], t_P[jt], t_n[jt])
        fate[fi[~ok]] = FATES.index('surfaces_disagree')
        fi, jt = fi[ok], jt[ok]
        same = ownership_allows(src, dst, sv[fi], sc[fi], s_P[fi], s_n[fi],
                               t_r[jt], t_c[jt], t_P[jt], t_n[jt])
        fate[fi[~same]] = FATES.index('foreign_sheet')
        fi, jt = fi[same], jt[same]
        L = s_P[fi] + sdep[fi][:, None] * s_n[fi]
        dT = np.rint(np.einsum('ij,ij->i', L - t_P[jt], t_n[jt])).astype(np.int64)
        tri = t_ri[jt]
        bad = tri < 0
        fate[fi[bad]] = FATES.index('outside_target_regions')
        g = ~bad
        valid_ok = np.ones(fi.size, bool)
        own = np.zeros(fi.size, bool)
        for i, r in enumerate(dst.regions):
            m = g & (tri == i)
            if not m.any():
                continue
            valid = np.asarray(Image.open(r['path'] / 'valid.png')) > 0
            valid_ok[m] = valid[t_cy[jt[m]], t_cx[jt[m]]]
            if keep_target:
                own_c, _, _ = replay(dst.labels, r['name'], (r['height'], r['width']))
                own[m] = own_c[t_cy[jt[m]], t_cx[jt[m]]] > 0
        z = g & ~valid_ok
        fate[fi[z]] = FATES.index('outside_target_valid')
        g &= valid_ok
        z = g & (np.abs(dT) > DEPTH_LIMIT)
        fate[fi[z]] = FATES.index('depth_out_of_range')
        g &= ~z
        # every target piece the held-out labels reach, declared held there or not: what to declare before porting
        held_pieces = {}
        hp = g & held_src[fi]
        for pc, cnt in zip(*np.unique(t_pc[jt[hp]], return_counts=True)):
            held_pieces[int(pc)] = dict(px=int(cnt), held_on_target=bool(t_held[jt[hp]][t_pc[jt[hp]] == pc].all()))
        z = g & held_src[fi] & ~t_held[jt]
        fate[fi[z]] = FATES.index('held_out_at_source')
        g &= ~z
        fate[fi[g & own]] = FATES.index('target_already_labelled')
    elif fwd.any():
        fate[fwd] = FATES.index('no_target_surface')
        held_pieces = {}
    else:
        held_pieces = {}
    # fates outside source fragments were never in the arrays: add them per region
    fates = {f: int((fate == k).sum()) for k, f in enumerate(FATES)}
    fates['outside_source_fragments'] = sum(v['outside_source_fragments'] for v in fate_by_region.values())
    for i, r in enumerate(src.regions):
        m = sreg == i
        fate_by_region[r['name']].update({f: int((fate[m] == k).sum()) for k, f in enumerate(FATES)
                                          if f != 'outside_source_fragments'})
    by_class = {NAMES[c]: {f: int(((scls == c) & (fate == k)).sum()) for k, f in enumerate(FATES)
                           if f != 'outside_source_fragments'} for c in NAMES}
    written = {}
    for r in dst.regions:
        oc = out_c[r['name']]
        if oc.any():
            written[r['name']] = {NAMES[c]: int((oc == c).sum()) for c in NAMES}
    ds = np.concatenate(depth_shift) if depth_shift else np.zeros(0)
    report.update(
        source_labels=dict(pixels=int(n_lab + fates['outside_source_fragments']), fate=fates, fate_by_class=by_class,
                           by_region=fate_by_region),
        target_written=dict(pixels=int(sum(sum(v.values()) for v in written.values())), by_region=written,
                            depth_shift=stats(ds)),
        offsets=dict(normal_vox=stats(offs_h), tangent_vox=stats(offs_t), cos=stats(offs_c),
                     opposite_normals=int((np.asarray(offs_c) < 0).sum())),
        held_out=dict(source_labelled=int(held_src.sum()), target_pieces_reached=held_pieces,
                      target_held_out_areas=[a['name'] for a in dst.held_areas],
                      dropped_px=fates['held_out_at_source'],
                      to_declare=(f"held-out labels reach {dst.box} pieces that are not held out there: declare "
                                  + ', '.join(f'piece {k}' for k, v in sorted(held_pieces.items()) if not v['held_on_target'])
                                  + f" in no_train_areas (box {dst.box}) and port again, or those labels stay behind")
                      if any(not v['held_on_target'] for v in held_pieces.values()) else None),
        gathered=dict(source_nodes=int(q_r.size), target_nodes=int(t_r.size)),
        ct_agreement=ct_agreement(src, dst, sreg, sy_l, sx_l, sdep, pair_lists),
        seconds=round(time.time() - t0, 1))
    log(f"[port] fates: {fates}")
    log(f"[port] written onto {len(written)} target regions: {report['target_written']['pixels']} px; depth shift "
        f"{report['target_written']['depth_shift']}")
    if report['held_out']['to_declare']:
        log(f"[port] WARNING {report['held_out']['dropped_px']} px: {report['held_out']['to_declare']}")
    log(f"[port] CT agreement at the ported pixels: {report['ct_agreement']}")
    return report, out_c, out_d


def ct_agreement(src, dst, sreg, sy, sx, sdep, pair_lists, n_max=200000):
    """The CT each ported label sits on, as both sheets render it: the source stack at the painted depth against the
    target stack at the ported depth -- the same voxel when the port is right -- and, for scale, against the target
    at the painted depth (no depth shift) and against a shuffled pairing. Pearson r over <= n_max ported pixels."""
    if not pair_lists:
        return None
    ti, ty, tx, li, dT = (np.concatenate(v) for v in zip(*pair_lists))
    rng = np.random.default_rng(0)
    if ti.size > n_max:
        k = np.sort(rng.choice(ti.size, n_max, replace=False))
        ti, ty, tx, li, dT = ti[k], ty[k], tx[k], li[k], dT[k]
    a = np.zeros(ti.size, np.float32)
    b = np.zeros(ti.size, np.float32)
    b0 = np.zeros(ti.size, np.float32)
    opened = {}

    def stack_of(r):                                      # each pack opened once (a window keeps its chunk cache)
        key = str(r['path'])                              # by path: two workspaces may share line names
        if key not in opened:
            opened[key] = LS.open_line(r['path'])
        return opened[key]
    for i in np.unique(sreg[li]):
        r = src.regions[i]
        st = stack_of(r)
        m = sreg[li] == i
        a[m] = LS.gather(st, r['centre'] + sdep[li[m]], sy[li[m]], sx[li[m]])
    for i in np.unique(ti):
        r = dst.regions[i]
        st = stack_of(r)
        m = ti == i
        b[m] = LS.gather(st, r['centre'] + dT[m], ty[m], tx[m])
        b0[m] = LS.gather(st, r['centre'] + sdep[li[m]], ty[m], tx[m])

    def r_(x, y):
        return round(float(np.corrcoef(x, y)[0, 1]), 4) if x.size > 10 and x.std() > 0 and y.std() > 0 else None
    # registration: the same pairs with the target pixel moved by (dy, dx) crop px -- a port accurate to about a
    # pixel peaks at (0, 0), since the CT texture decorrelates within a few voxels
    by_shift = {}
    for dy, dx in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (0, 2), (0, -2), (2, 0), (-2, 0), (2, 2), (-2, -2), (4, -3)):
        bs = np.full(ti.size, np.nan, np.float32)
        for i in np.unique(ti):
            r = dst.regions[i]
            st = stack_of(r)
            idx = np.nonzero(ti == i)[0]
            yy, xx = ty[idx] + dy, tx[idx] + dx
            ok = (yy >= 0) & (yy < r['height']) & (xx >= 0) & (xx < r['width'])
            bs[idx[ok]] = LS.gather(st, r['centre'] + dT[idx[ok]], yy[ok], xx[ok])
        ok = np.isfinite(bs)
        by_shift[f'{dy},{dx}'] = r_(a[ok], bs[ok])
    best = max((k for k in by_shift if by_shift[k] is not None), key=lambda k: by_shift[k], default=None)
    return dict(pixels=int(ti.size), r_ported_depth=r_(a, b), r_painted_depth=r_(a, b0),
                r_shuffled=r_(a, rng.permutation(b)), mean_abs_diff=round(float(np.abs(a - b).mean()), 2),
                r_by_target_shift=by_shift, best_shift=best)


# ----------------------------------------------------------------------------------------------------- output
def records(cls_r, dep_r, region, prov, t_base):
    """One exact-run record per class and painted depth of a ported raster (none for an empty one)."""
    out, k = [], 0
    for c in sorted(NAMES):
        for d in np.unique(dep_r[cls_r == c]):
            m = (cls_r == c) & (dep_r == d)
            t = (t_base + datetime.timedelta(microseconds=k)).isoformat()
            k += 1
            out.append(dict(t=t, cls=NAMES[c], erase=False, radius=0, pts=runs_of(m),
                            view=dict(f='raw', k=int(d), region=region, ported=True), port=prov))
    return out


def masks_png(lab_dir, name, cls):
    from workspace_lock import write_bytes_durable
    for c, code in CLASSES.items():
        data = io.BytesIO()
        Image.fromarray(np.where(cls == code, 255, 0).astype(np.uint8)).save(data, format='PNG')
        write_bytes_durable(Path(lab_dir) / f'{name}_{c}.png', data.getvalue())


def preview(dst, name, cls_r, path):
    """The ported labels over the target region's surface layer (its stack's centre layer: a vc render)."""
    r = next(x for x in dst.regions if x['name'] == name)
    ys, xs = np.nonzero(cls_r)
    y0, y1 = max(0, ys.min() - 40), min(r['height'], ys.max() + 41)
    x0, x1 = max(0, xs.min() - 40), min(r['width'], xs.max() + 41)
    st = LS.open_line(r['path'])
    g = np.asarray(st[r['centre'], y0:y1, x0:x1], np.float32)
    rgb = np.repeat(g[..., None], 3, -1)
    col = {1: (255, 40, 60), 2: (40, 210, 255), 3: (255, 220, 40)}
    c = cls_r[y0:y1, x0:x1]
    for k, v in col.items():
        rgb[c == k] = 0.45 * rgb[c == k] + 0.55 * np.array(v, np.float32)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    f = max(1, int(np.ceil(max(im.size) / 4000)))
    if f > 1:
        im = im.resize((im.size[0] // f, im.size[1] // f), Image.NEAREST)
    im.save(path)


def write(report, out_c, out_d, dst, run, allow_local_runs=False):
    """Append the ported records to the target logs, replay the masks, keep the old files: labels/ported/<run>/."""
    if not allow_local_runs and not trainer_replays_runs():
        raise SystemExit('fl10_ink_finetune.raster does not replay exact pixel runs (radius 0) yet, so the trainers '
                         'would misread ported labels: update it first (nothing written)')
    lab = dst.labels
    back = lab / 'ported' / run / 'before'
    back.mkdir(parents=True, exist_ok=False)
    t_base = datetime.datetime.now(datetime.timezone.utc)
    prov = dict(tool='scripts/ink/label_port.py v1', run=run, from_sheet=report['source']['sheet'],
                from_workspace=report['source']['workspace'], to_sheet=dst.name)
    done = {}
    for r in dst.regions:
        name = r['name']
        if not out_c[name].any():
            continue
        for f in [f'{name}_edits.jsonl'] + [f'{name}_{c}.png' for c in CLASSES]:
            if (lab / f).exists():
                shutil.copy2(lab / f, back / f)
        recs = records(out_c[name], out_d[name], name, prov, t_base)
        with open(lab / f'{name}_edits.jsonl', 'a', encoding='utf-8') as fh:
            for e in recs:
                fh.write(json.dumps(e) + '\n')
        cls, dep, _ = replay(lab, name, (r['height'], r['width']))
        masks_png(lab, name, cls)
        if not allow_local_runs:                          # the trainers' own replay agrees
            fc = np.zeros_like(cls)
            for e in [json.loads(s) for s in (lab / f'{name}_edits.jsonl').read_text(encoding='utf-8').splitlines() if s]:
                m = F.raster(e['pts'], e['radius'], cls.shape, e.get('turns'))
                fc[m] = 0 if e.get('erase') else CLASSES[e['cls']]
            assert np.array_equal(fc, cls), f'{name}: trainer replay differs from the written masks'
        done[name] = dict(records=len(recs), pixels=int(out_c[name].astype(bool).sum()))
    H.write(lab / 'ported' / run / 'port.json', dict(report, run=run, written=done))
    return done


def cmd_port(a):
    src = Sheet(a.from_ws, a.from_sheet, a.from_labels)
    dst = Sheet(a.to_ws or a.from_ws, a.to_sheet, a.to_labels)
    run = 'port_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = Path(a.out) if a.out else H.ROOT / 'output' / f'label_port_{run[5:]}'
    out.mkdir(parents=True, exist_ok=True)
    mt0 = {r['name']: (dst.labels / f"{r['name']}_edits.jsonl").stat().st_mtime_ns
           if (dst.labels / f"{r['name']}_edits.jsonl").exists() else None for r in dst.regions}
    report, out_c, out_d = port(src, dst)
    report['run'] = run
    for name, oc in out_c.items():
        if oc.any():
            np.savez_compressed(out / f'{name}_ported.npz', cls=oc, depth=out_d[name])
            preview(dst, name, oc, out / f'{name}_ported.png')
    if a.write:
        now = {r['name']: (dst.labels / f"{r['name']}_edits.jsonl").stat().st_mtime_ns
               if (dst.labels / f"{r['name']}_edits.jsonl").exists() else None for r in dst.regions}
        if now != mt0:
            raise SystemExit('a target stroke log changed while porting (an annotator painting?): nothing written')
        report['written'] = write(report, out_c, out_d, dst, run)
        print(f"[port] wrote {len(report['written'])} target regions; old files in {dst.labels / 'ported' / run}")
    else:
        print('[port] dry run: nothing written (add --write)')
    H.write(out / 'port.json', report)
    print(f'[port] report: {out / "port.json"}')
    return 0


# --------------------------------------------------------------------------------------------------- selftest
def _cyl(R, th, z, X0=500.0, Y0=500.0):
    return np.stack([X0 + R * np.cos(th), Y0 + R * np.sin(th), z], -1)


def _make_sheet(root, name, box, nodes, pieces, regions, held, strokes):
    """A tiny workspace with one sheet: tifxyz from nodes (rows, cols, 3; nan = none), a ledger with pieces
    [(col0, col1, reflected)], regions [(name, h, w, [(piece, crop, source)], invalid crop pixels)], held pieces,
    strokes {region: [record]}."""
    ws = root / name
    td = ws / 'tifxyz'
    td.mkdir(parents=True)
    for i, a in enumerate('xyz'):
        tifffile.imwrite(td / f'{a}.tif', np.where(np.isnan(nodes[..., i]), -1.0, nodes[..., i]).astype(np.float32))
    led = dict(segment=str(td), piece_fields=['col0', 'col1', 'row0', 'row1', 'px_team', 'px_mirror', 'reflected'],
               pieces=[[c0, c1, 1, nodes.shape[0], 0, 0, int(rf)] for c0, c1, rf in pieces])
    H.write(ws / 'ledger.json', led)
    H.write(ws / 'layers_report.json', dict(ledger=str(ws / 'ledger.json')))
    regs = []
    for rn, h, w, frs, bad in regions:
        d = ws / 'regions' / rn
        d.mkdir(parents=True)
        v = np.full((h, w), 255, np.uint8)
        for y, x in bad:
            v[y, x] = 0
        Image.fromarray(v).save(d / 'valid.png')
        np.save(d / 'stack.npy', np.zeros((21, h, w), np.uint8))
        H.write(d / 'region.json', dict(name=rn, box=box, scroll='PHercT', sheet=name, width=w, height=h, depth=21,
                                        centre=10, layers_report=str(ws / 'layers_report.json'),
                                        fragments=[dict(piece=p, crop=c, source=s) for p, c, s in frs]))
        regs.append(dict(name=rn, dir=f'regions/{rn}', sheet=name, box=box, scroll='PHercT', width=w, height=h))
    H.write(ws / 'workspace.json', dict(regions=regs, no_train_areas=[dict(scroll='PHercT', name=f'{name} held',
                                                                           box=box, pieces=held)] if held else []))
    (ws / 'labels').mkdir()
    for rn, recs in strokes.items():
        (ws / 'labels' / f'{rn}_edits.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in recs), encoding='utf-8')
    return ws


def _to_blocks(ws, nodes, blocks):
    """Turn a _make_sheet workspace into its BLOCK-MODE twin (the 21^3 sheets' layout): blocks [(col0, col1,
    [(col0, col1, reflected)] pieces in block columns)]; block k's tifxyz holds node columns col0..col1 (its window
    plus the node grid's extra column, as the block exports do), its ledger a window and the pieces."""
    rep = dict(ledger=None, blocks=[], blocks_from=str(ws / 'blocks'))
    for k, (c0, c1, pcs) in enumerate(blocks):
        td = ws / 'blocks' / f'b{k:02d}'
        td.mkdir(parents=True)
        sub = nodes[:, c0:c1 + 1]
        for i, a in enumerate('xyz'):
            tifffile.imwrite(td / f'{a}.tif', np.where(np.isnan(sub[..., i]), -1.0, sub[..., i]).astype(np.float32))
        led = dict(segment=str(td), window=dict(col0=c0, col1=c1),
                   piece_fields=['col0', 'col1', 'row0', 'row1', 'px_team', 'px_mirror', 'reflected'],
                   pieces=[[a, b, 1, nodes.shape[0], 0, 0, int(rf)] for a, b, rf in pcs])
        H.write(td / 'ledger.json', led)
        rep['blocks'].append(dict(k=k, col0=c0, col1=c1, ledger=str(td / 'ledger.json')))
    H.write(ws / 'layers_report.json', rep)


def selftest():
    rng = np.random.default_rng(7)
    # runs: a mask round-trips exactly, and agrees with the trainers' runs_mask where it has one
    for _ in range(20):
        m = rng.random((17, 23)) < rng.random()
        assert np.array_equal(runs_mask(runs_of(m), m.shape), m)
        if hasattr(F, 'runs_mask'):
            assert np.array_equal(F.runs_mask(runs_of(m), m.shape), m)
    assert runs_of(np.zeros((3, 4), bool)) == []
    import selftest_scratch as S
    tmp = S.make('label_port')
    passed = False
    try:
        # source sheet A: wrap 1 (R 100) on node cols 0..159 (piece 1 team, piece 2 reflected), wrap 2 (R 107) on
        # 160..239 (piece 3); node columns run with the angle, rows with z; row 0 has no surface
        HA, RA1, RA2, Z0 = 30, 100.0, 107.0, 2000.0
        rows = np.arange(HA)[:, None]
        cA = np.arange(240)[None, :]
        thA = np.where(cA < 160, cA / RA1, (cA - 160) / RA2 + 0.2)
        nodesA = _cyl(np.where(cA < 160, RA1, RA2) + 0 * rows, thA + 0 * rows, Z0 + rows + 0 * cA)
        nodesA[0] = np.nan
        # held-out: A piece 1 (u 0..79); strokes: across pieces 1 -> 2, inside 2, held 1, row 0, the second wrap,
        # at piece 2's end, and one painted 9 deep (pushed past the stack on B)
        ink = dict(cls='ink', erase=False, radius=3, pts=[[60, 10], [100, 12]], view=dict(f='sheet', k=0))
        nti = dict(cls='notink', erase=False, radius=2, pts=[[110, 20], [140, 20]], view=dict(f='raw', k=3))
        uns = dict(cls='unsure', erase=False, radius=2, pts=[[20, 5], [30, 5]], view=dict(f='raw', k=4))
        top = dict(cls='ink', erase=False, radius=1, pts=[[40, 0], [44, 0]], view=dict(f='sheet', k=0))
        w2 = dict(cls='ink', erase=False, radius=2, pts=[[180, 15], [200, 15]], view=dict(f='raw', k=-2))
        edge = dict(cls='ink', erase=False, radius=1, pts=[[150, 25], [158, 25]], view=dict(f='raw', k=1))
        deep = dict(cls='unsure', erase=False, radius=1, pts=[[120, 26], [130, 26]], view=dict(f='raw', k=9))
        pad = dict(cls='ink', erase=False, radius=1, pts=[[243, 4], [247, 4]], view=dict(f='sheet', k=0))
        wsA = _make_sheet(tmp, 'SA', 'BA', nodesA, [(1, 80, 0), (81, 160, 1), (161, 240, 0)],
                          [('A_line01', HA, 250, [(1, [0, 0, 80, HA], [0, 0, 80, HA]), (2, [80, 0, 160, HA], [80, 0, 160, HA]),
                                                   (3, [160, 0, 240, HA], [160, 0, 240, HA])], [])],
                          [1], {'A_line01': [ink, nti, uns, top, w2, edge, deep, pad]})
        # target sheet B: wrap 1 at R 102 (2 vox out) on cols 0..199 (piece 1 = 0..49 reflected + held, piece 2 team),
        # wrap 2 at R 109 on 200..299 (piece 3); rows 5 vox lower in z; B_line02 has its own stroke where ported
        # not-ink lands, and an invalid pixel there; cols 140..149 sit 4.2 vox off A (past the bound, in reach),
        # walled off by empty cols 139 and 150; piece 3 shows only cols 200..239 and has no surface from col 248
        HB, RB1, RB2, OFF = 40, 102.0, 109.0, 0.3719
        rows = np.arange(HB)[:, None]
        cB = np.arange(300)[None, :]
        thB = np.where(cB < 200, (cB + OFF) / RB1 - 0.15, (cB - 200 + OFF) / RB2 + 0.1)
        radB = np.where(cB < 200, RB1, RB2) + np.where((cB >= 140) & (cB < 150), 2.2, 0.0)
        nodesB = _cyl(radB + 0 * rows, thB + 0 * rows, Z0 - 5 + rows + 0 * cB)
        nodesB[:, [139, 150]] = np.nan
        nodesB[:, 248:] = np.nan
        own = dict(cls='ink', erase=False, radius=2, pts=[[70, 25], [75, 25]], view=dict(f='sheet', k=0))
        wsB = _make_sheet(tmp, 'SB', 'BB', nodesB, [(1, 50, 1), (51, 200, 0), (201, 300, 0)],
                          [('B_line01', HB, 90, [(1, [0, 0, 50, HB], [0, 0, 50, HB]), (3, [50, 0, 90, HB], [200, 0, 240, HB])],
                            []),
                           ('B_line02', HB, 150, [(2, [0, 0, 150, HB], [50, 0, 200, HB])], [(25, 82)])],
                          [1], {'B_line02': [own]})
        A, B = Sheet(wsA, 'SA'), Sheet(wsB, 'SB')

        def cell_centres(nodes):
            """Each pixel's render point (the mean of its cell's four corners), nan without surface or across a
            seam; padded to the node grid (the last row and column have no cell)."""
            c4 = [nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, :-1], nodes[1:, 1:]]
            P = np.full(nodes.shape, np.nan)
            with np.errstate(invalid='ignore'):
                ok = np.all([np.linalg.norm(a - b, axis=-1) < CONTINUITY
                             for a, b in ((c4[0], c4[1]), (c4[2], c4[3]), (c4[0], c4[2]), (c4[1], c4[3]))], axis=0)
            P[:-1, :-1] = np.where(ok[..., None], sum(c4) / 4, np.nan)
            return P

        def inward(P):                                    # analytic: toward the cylinders' axis
            d = np.stack([P[..., 0] - 500, P[..., 1] - 500, 0 * P[..., 2]], -1)
            return -d / np.linalg.norm(d, axis=-1, keepdims=True)
        cA, cB = cell_centres(nodesA), cell_centres(nodesB)

        def fill(sheet, cP):                              # stacks rendering one 3-D field: r and z dependent
            for r in sheet.regions:
                st = np.zeros((21, r['height'], r['width']), np.uint8)
                for fr in r['fragments']:
                    c0, r0, c1, r1 = fr['crop']
                    yy, xx = np.mgrid[r0:r1, c0:c1]
                    uu, vv = FT.crop_to_source(fr, xx.ravel(), yy.ravel())
                    P = cP[vv.reshape(yy.shape), sheet.node_col(uu.reshape(xx.shape))]
                    for k in range(21):
                        Q = P + (k - 10) * inward(P)
                        val = 127 + 120 * np.sin(0.9 * np.hypot(Q[..., 0] - 500, Q[..., 1] - 500)) * np.cos(0.11 * Q[..., 2])
                        st[k, yy, xx] = np.where(np.isfinite(val), np.clip(val, 0, 255), 0).astype(np.uint8)
                np.save(r['path'] / 'stack.npy', st)
        fill(A, cA)
        fill(B, cB)
        u = np.arange(300)
        assert np.array_equal(B.sheet_col(B.node_col(u)), u) and B.node_col([0, 49, 50])[:2].tolist() == [49, 0]
        assert B.piece_at([0, 49, 50, 299, 300]).tolist() == [1, 1, 2, 3, 0]
        rep, oc, od = port(A, B, log=lambda *_: None)
        # the expectation, from the geometry alone: a B pixel takes the label of the nearest A pixel (brute force over
        # every A cell centre with surface; analytic radial normals) when the surfaces agree there -- which, where
        # A's surface ends, reaches one pixel past the edge
        a_cls, a_dep, _ = replay(A.labels, 'A_line01', (HA, 250))
        own_cls, _, _ = replay(B.labels, 'B_line02', (HB, 150))
        want = {n: np.zeros_like(oc[n]) for n in oc}
        wdep = {n: np.zeros_like(od[n]) for n in od}
        aR, aC = np.nonzero(np.isfinite(cA).all(-1))
        aP = cA[aR, aC]
        aN = inward(aP)
        for rn, frs in (('B_line01', [((0, 50), 0), ((200, 240), 50)]), ('B_line02', [((50, 200), 0)])):
            for (s0, s1), x0 in frs:
                for su_ in range(s0, s1):
                    c = int(B.node_col([su_])[0])
                    x = su_ - s0 + x0
                    for vb in range(HB):
                        bP = cB[vb, c]
                        if not np.isfinite(bP).all():
                            continue
                        bN = inward(bP)
                        j = int(np.argmin(((aP - bP) ** 2).sum(-1)))
                        dlt = bP - aP[j]
                        h_ = float(dlt @ aN[j])
                        t_ = float(np.linalg.norm(dlt - h_ * aN[j]))
                        if not (abs(h_) <= NORMAL_TOL and t_ <= TANGENT_TOL and abs(float(aN[j] @ bN)) >= MIN_COS):
                            continue
                        ua = int(A.sheet_col([aC[j]])[0])
                        k = a_cls[aR[j], ua]
                        if not k:
                            continue
                        dT = int(np.rint((aP[j] + a_dep[aR[j], ua] * aN[j] - bP) @ bN))
                        held_a, held_b = ua < 80, rn == 'B_line01' and x < 50
                        if abs(dT) > DEPTH_LIMIT or (held_a and not held_b) or (rn == 'B_line02' and (vb, x) == (25, 82)):
                            continue
                        if rn == 'B_line02' and own_cls[vb, x]:
                            continue
                        want[rn][vb, x], wdep[rn][vb, x] = k, dT
        for n in oc:
            assert np.array_equal(oc[n], want[n]), (n, int((oc[n] != want[n]).sum()))
            assert np.array_equal(od[n][oc[n] > 0], wdep[n][want[n] > 0]), n
        f = rep['source_labels']['fate']
        assert all(v > 0 for k,v in f.items() if k != 'foreign_sheet') and f['foreign_sheet'] == 0, f
        ca = rep['ct_agreement']                           # the same voxel at the ported depth, not at the painted one
        assert ca['r_ported_depth'] > 0.99 and ca['r_painted_depth'] < ca['r_ported_depth'] - 0.3, ca
        assert abs(ca['r_shuffled']) < 0.2 and ca['pixels'] == rep['target_written']['pixels'], ca
        assert ca['best_shift'] in ('0,0', '0,1', '0,-1'), ca     # the field varies with r and z, not along a row
        assert sum(f.values()) == rep['source_labels']['pixels'] == int((a_cls > 0).sum())
        assert rep['target_written']['depth_shift']['p50'] == 2 and rep['offsets']['normal_vox']['p50'] < -1.9
        assert {k: v['held_on_target'] for k, v in rep['held_out']['target_pieces_reached'].items()} == {1: True, 2: False}
        assert rep['held_out']['dropped_px'] == f['held_out_at_source'] and 'piece 2' in rep['held_out']['to_declare']
        assert (oc['B_line01'][:, 50:] > 0).any()         # the second wrap's label went to the second wrap only
        assert set(np.unique(oc['B_line01'][:, 50:])) == {0, CLASSES['ink']}
        assert set(np.unique(oc['B_line01'][:, :50])) == {0, CLASSES['unsure']}   # held -> held
        # block mode (2026-10-08): sheet A again as two column blocks cut at its piece boundary 80 (block 1 holds the
        # reflected piece 2 and piece 3): the same node columns, the same cells, the same port onto B and the same
        # identity as the single tifxyz
        shutil.copytree(wsA, tmp / 'SAb')
        _to_blocks(tmp / 'SAb', nodesA, [(0, 80, [(1, 80, 0)]), (80, 239, [(1, 80, 1), (81, 160, 0)])])
        for rf in (tmp / 'SAb' / 'regions').glob('*/region.json'):
            H.write(rf, dict(H.read(rf), layers_report=str(tmp / 'SAb' / 'layers_report.json')))
        Ab = Sheet(tmp / 'SAb', 'SA')
        uu = np.arange(250)
        assert Ab.blocks and np.array_equal(Ab.node_col(uu), A.node_col(uu)), 'block node columns'
        vv, ub = np.mgrid[0:HA, 0:250]
        Pa, na = A.cells(vv.ravel(), A.node_col(ub.ravel()))
        Pb, nb = Ab.cells(vv.ravel(), Ab.node_col(ub.ravel()))
        assert np.array_equal(np.isnan(Pa), np.isnan(Pb)) and np.allclose(Pa[np.isfinite(Pa)], Pb[np.isfinite(Pb)]), 'block cells'
        assert np.allclose(na[np.isfinite(na)], nb[np.isfinite(nb)]), 'block normals'
        _, ocb, odb = port(Ab, B, log=lambda *_: None)
        for n_ in oc:
            assert np.array_equal(ocb[n_], oc[n_]) and np.array_equal(odb[n_], od[n_]), ('block port', n_)
        _, icb, idb = port(Ab, Ab, keep_target=False, log=lambda *_: None)
        # identity: a sheet ported onto itself gives back its labels where it has surface
        _, ic, idp = port(A, A, keep_target=False, log=lambda *_: None)
        assert np.array_equal(icb['A_line01'], ic['A_line01']) and np.array_equal(idb['A_line01'], idp['A_line01']), 'block identity'
        m = a_cls.copy()
        m[:, 240:] = 0                                    # outside every fragment
        vv, uu = np.mgrid[0:HA, 0:240]
        m[:, :240][~np.isfinite(cA[vv, A.node_col(uu)]).all(-1)] = 0   # no surface under the pixel
        assert np.array_equal(ic['A_line01'], m) and np.array_equal(idp['A_line01'][m > 0], a_dep[m > 0])
        # write: records appended after the target's own, masks replayed from the whole log, old files kept
        done = write(rep, oc, od, B, 'port_test', allow_local_runs=not trainer_replays_runs())   # trainer replay checked
        assert set(done) == {n for n in oc if oc[n].any()}
        logs = [json.loads(s) for s in (B.labels / 'B_line02_edits.jsonl').read_text(encoding='utf-8').splitlines()]
        assert logs[0] == own and all(e['radius'] == 0 and e['view']['ported'] for e in logs[1:])
        cls2, dep2, _ = replay(B.labels, 'B_line02', (HB, 150))
        assert np.array_equal(cls2, np.where(oc['B_line02'] > 0, oc['B_line02'], own_cls))
        assert np.array_equal(dep2[oc['B_line02'] > 0], od['B_line02'][oc['B_line02'] > 0])
        png = np.asarray(Image.open(B.labels / 'B_line02_ink.png')) > 0
        assert np.array_equal(png, cls2 == CLASSES['ink'])
        assert (B.labels / 'ported' / 'port_test' / 'before' / 'B_line02_edits.jsonl').read_text(encoding='utf-8') \
            == json.dumps(own) + '\n'
        assert H.read(B.labels / 'ported' / 'port_test' / 'port.json')['written'] == done
        if not trainer_replays_runs():
            try:
                write(rep, oc, od, B, 'port_test2')
                raise AssertionError('wrote ported labels the trainers cannot replay')
            except SystemExit:
                pass
        print(f"label port selftest: OK (ported {rep['target_written']['pixels']} px == the geometry's answer; "
              f"fates {f}; identity exact; write + replay exact; trainer replays runs: {trainer_replays_runs()})")
        # A compressed parallel sheet 3.5 vox away passed the legacy 4-voxel
        # proximity test. Native cuts at +/-3 must veto it, while self-porting
        # remains exact. The fixture supplies cut results, not palette IDs.
        nodesC=nodesA.copy()
        radial=nodesC[...,:2]-500
        with np.errstate(invalid='ignore',divide='ignore'):
            nodesC[...,:2]+=3.5*radial/np.linalg.norm(radial,axis=-1,keepdims=True)
        wsC=_make_sheet(tmp,'SC','BC',nodesC,[(1,80,0),(81,160,1),(161,240,0)],
                       [('C_line01',HA,250,[(1,[0,0,80,HA],[0,0,80,HA]),
                         (2,[80,0,160,HA],[80,0,160,HA]),(3,[160,0,240,HA],[160,0,240,HA])],[])],[],{})
        C=Sheet(wsC,'SC');fill(C,cell_centres(nodesC))
        old,_,_=port(A,C,log=lambda *_:None)
        assert old['target_written']['pixels']>0
        A.ownership_cuts=lambda r,c:(np.full(len(r),3.),np.full(len(r),-3.))
        guarded,gc,_=port(A,C,log=lambda *_:None)
        assert guarded['source_labels']['fate']['foreign_sheet']>0
        assert guarded['target_written']['pixels']==0 and not any(v.any() for v in gc.values())
        _,same,_=port(A,A,keep_target=False,log=lambda *_:None)
        np.testing.assert_array_equal(same['A_line01'],ic['A_line01'])
        del A.ownership_cuts
        print('label port compressed-sheet regression: neighbour rejected; own sheet preserved')
        for sheet in (A, B, Ab, C):
            groups = [b['xyz'] for b in sheet.blocks] if sheet.blocks else [sheet.xyz]
            for group in groups:
                for plane in group:
                    TV.close_view(plane)
        passed = True
        return 0
    finally:
        if passed:
            S.remove(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', nargs='?', choices=['port'])
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--from-ws')
    ap.add_argument('--from-sheet')
    ap.add_argument('--from-labels')
    ap.add_argument('--to-ws')
    ap.add_argument('--to-sheet')
    ap.add_argument('--to-labels')
    ap.add_argument('--out')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == 'port':
        if not (a.from_ws and a.from_sheet and a.to_sheet):
            ap.error('port needs --from-ws, --from-sheet and --to-sheet')
        return cmd_port(a)
    ap.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
