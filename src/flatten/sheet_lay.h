#ifndef SHEET_LAY_INCLUDED
#define SHEET_LAY_INCLUDED
/* ============================================================================
 * sheet_lay.h -- a cut's surface laid into the empty cells of a canvas raster.
 *
 * The growth of closeup_ridgegrow places one cell at a time, and where two
 * fronts meet with a few cells' disagreement it leaves a crack, a step or a
 * hole (the user, 2026-11-10, on the bay of PHerc0358 line 135: "a giant
 * criss-cross jigsaw puzzle", "the cracks are EXTREMELY bad").  This lays the
 * whole target at once, so it has no fronts:
 *
 *   1. the cut's surface is a mesh (cut_surface.h): one vertex per patch;
 *   2. a patch that lies on the accepted sheet (its faces within on_vox of
 *      known cells) is pinned to those cells' canvas position;
 *   3. where the target opens onto the empty canvas (a bay's mouth), the
 *      shortest way over the surface between the known cells at the opening's
 *      two ends is pinned to the straight canvas line between them (each of
 *      its patches at its own distance beside the line); target cells beyond
 *      that line are left;
 *   4. every other patch takes the canvas position that makes the two canvas
 *      coordinates harmonic on the mesh (finite-element cotangent weights; one
 *      sparse solve, TAUCS through sparse_solve).  On a sheet that the canvas
 *      fits this is the canvas itself; where the canvas does not fit (the
 *      bay's two shores set 0.76 to 1.31 x the surface's own distances apart)
 *      the misfit is spread smoothly over the fill instead of opening a seam.
 *      (A conformal free border instead of step 3 is in the code, off: see
 *      SHEET_LAY_CONFORMAL.)
 *   5. each target cell takes the surface point its centre falls on, moved
 *      along the normal onto the measured geometry (the mesher's charts of
 *      the same layer) when there is one within reach; a cell with none is
 *      laid as a membrane (state 4), not as measured papyrus.
 *
 * The map is continuous by construction and does nothing to the known cells.
 * It is NOT a flattening: the fill is as stretched as the canvas misfits, and
 * the close-up engine's SLIM (ink_closeup --reflatten) follows it.
 * ==========================================================================*/
#include <stddef.h>
#include <stdint.h>

#include "closeup_ridgegrow.h"
#include "cut_surface.h"
#include "../common/raw_sample.h"

typedef struct SheetLayOpts {
    double on_vox;        /* a face of the cut this near a known cell lies on the accepted sheet */
    double on_share;      /* a patch is pinned when at least this share of its faces does */
    double spread_px;     /* ... and their canvas positions keep within this of their mean (else the sheet lies there twice) */
    int    mouth_cells;   /* an opening of the target onto the empty canvas at least this many cells long is closed along
                           * the straight line between its ends (0: none) */
    int    mouth_shore;   /* an opening ends where the target's border comes within this many cells of a known cell: two
                           * bays either side of a lobe's tip are two openings (0: the border's cells are one opening
                           * however often they touch the sheet) */
    double mouth_way_max; /* an opening whose way over the surface is over this many times its canvas line, or under 1 / it,
                           * is left open: no flattening brings such a line and its papyrus together (0: any way is taken) */
    double mouth_rim_px;  /* an opening's way starts and ends where the free surface meets the sheet: at the rim patches
                           * nearest its two end cells that border one piece of free surface, each within this many canvas
                           * px of its own end (0: no rim rule -- the known cell nearest each end, as before 2026-11-11) */
    double mouth_rim_reach; /* over 0, another choice of the two rims: together they lie no farther from the two ends than
                             * this many times the distance between the ends (and no less than twice mouth_rim_px), and
                             * apart from each other.  0 (the default: measured, SHEET_LAY_MOUTH_RIM_REACH): by radius */
    int    guided;        /* 1: the free patches are solved toward the sheet's direction field carried over the mesh (two
                           * neighbours as far apart on the canvas as in the scroll), and no opening's line is pinned
                           * (SHEET_LAY_GUIDED) */
    double guide_tear;    /* guided: a triangle keeps its weight while its patches' first places misfit the steps asked by less
                           * than about half this share of the papyrus between their rims, and loses it beyond (0: every
                           * triangle keeps its weight) (SHEET_LAY_GUIDE_TEAR) */
    int    guide_behind;  /* guided: 1: surface that lies under or over what is laid out already and faces the other way is not
                           * developed (SHEET_LAY_GUIDE_BEHIND, off: it also refuses papyrus folded flat on itself) */
    int    guide_under;   /* guided: 1: the free patches the harmonic lay would put under the sheet, turned over, are left out
                           * (the cut's closing behind the sheet; SHEET_LAY_GUIDE_UNDER) */
    int    mouth_depth;   /* 1: an opening's line follows the papyrus: a point of the way is pinned no farther from the sheet
                           * than its own distance over the free surface from the sheet's nearest patch (SHEET_LAY_MOUTH_DEPTH) */
    int    conformal;     /* 1: the mesh's free border takes the conformal energy's natural condition (the surface runs on past
                           * an opening); 0: the harmonic one (it piles up on the pinned shores' hull) */
    double thin;          /* a triangle whose canvas area is under this share of its own area lays no cell */
    double fat;           /* ... nor one whose canvas area is over this many times its own */
    int    turned;        /* 1: a cell that only a turned-over triangle reaches (the map folds there) is laid from it; 0: left */
    double reach_vox;     /* the measured geometry is looked for this far along the normal */
    double near_vox;      /* ... and, failing that, this far in any direction */
    double snap_vox;      /* SheetLay_snap: a membrane cell takes the cut's point within this of it (along its normal, else nearest) */
    int    continuity;    /* 1: a laid cell takes the measured face that CONTINUES the sheet (from the accepted sheet's rim,
                           * neighbour by neighbour within link_vox in 3-D, then from the offsets' field); a cell with no such
                           * face is a membrane at the field's offset.  0: the nearest face per cell (SHEET_LAY_CONTINUITY) */
    double link_vox;      /* continuity: a neighbour's face within this of a taken one (along the normal) is the sheet going on */
    double seed_vox;      /* continuity: a face this near the offsets' field starts a new stretch (growing to link_vox) */
    double cont_reach_vox;/* continuity: the measured faces are looked for this far along the cut's normal */
} SheetLayOpts;

/* the measured surface the laid cells take their positions from: a triangle soup, world (z, y, x) */
typedef struct SheetLayGeometry {
    const float *verts;
    size_t nv;
    const int32_t *faces;
    size_t nf;
} SheetLayGeometry;

typedef struct SheetLayStats {
    size_t known, target;                 /* cells */
    size_t faces_on;                      /* faces of the cut on the accepted sheet */
    size_t pinned, pinned_twice;          /* patches pinned to the sheet; left free because the sheet lies there twice */
    size_t mouths, mouths_closed;         /* openings found; closed along a way over the surface */
    size_t mouths_refused;                /* ... left open: their way over the surface out of mouth_way_max of their line */
    size_t mouths_no_rim;                 /* ... left open: no rim of the sheet in reach of an end, or none for both */
    size_t mouth_vertices;                /* patches pinned to an opening's line */
    size_t guide_rim, guide_free;         /* guided: the sheet's rim patches that give a direction; the free patches that took one */
    size_t guide_rim_refused;             /* ... rim patches whose map round them is not a sheet's (they give none) */
    size_t guide_dropped;                 /* ... free patches left out of the solve: their first place lies off the target */
    size_t guide_torn, guide_cut;         /* ... triangles the canvas cannot hold: with under half their weight; left out */
    size_t guide_behind;                  /* ... free patches not developed: they lie under or over what is laid out, facing the other way */
    size_t guide_under;                   /* ... free patches left out: the harmonic lay puts them under the sheet, turned over */
    double guide_turn_mean, guide_turn_max;   /* ... degrees the free patches' directions were turned to even the shores' frames */
    size_t mouth_moved;                   /* mouth_depth: points of the ways pinned nearer the sheet than their straight line */
    double mouth_moved_px;                /* ... the farthest of them from its place on the line */
    size_t solved, adrift;                /* patches placed by the solve; patches with no way to a pinned one (left out) */
    size_t triangles, thin, fat, flipped; /* triangles with a canvas position; laid too small; too large; turned over */
    size_t laid, laid_measured, laid_membrane, laid_flipped;   /* target cells laid; on measured geometry; as membrane; from a
                                                                 * turned-over triangle only */
    size_t left;                          /* target cells no triangle reached */
    size_t by_ray, by_near;               /* measured: found along the normal; found beside it */
    int    cont;                          /* 1: the faces were chosen by continuity (the counts below) */
    size_t cont_rim, cont_linked, cont_field;   /* measured cells that took the face continuing the accepted sheet beside
                                                 * them; a taken neighbour's face; a face started from the offsets' field */
    size_t cont_refused;                  /* laid cells with a face in reach that is not the sheet's: left to the membrane (the
                                           * nearest-face rule would have put them on it) */
    size_t cont_bare;                     /* laid cells with no face in reach at all */
    double cont_refused_gap;              /* mean distance of the refused cells' nearest face from the offsets' field, vox */
    double stretch_p01, stretch_p50, stretch_p99;   /* 3-D length of a cell step in the fill / the cell */
    double stretch_low, stretch_high;     /* share of the fill's steps under 0.5 and over 2 */
    double seconds;
} SheetLayStats;

void SheetLayOpts_default(SheetLayOpts *o);

/* Lays the cut's surface into g's target cells that are not known: state 2 (measured) or 4 (membrane), pos, ring 0 (1: the
 * cell came from a turned-over triangle).
 * geom NULL: the positions are the cut's own (every laid cell counts as measured).  0 ok, -1 no memory, -2 nothing to pin
 * to, -3 the solve failed. */
int SheetLay_run(const CutSurface *cs, CloseupRidgegrowGrid *g, const SheetLayGeometry *geom, const SheetLayOpts *o,
                 SheetLayStats *st);

/* A membrane onto the cut.  Where the map from the canvas to the cut folds or jumps, SheetLay_run leaves cells and the
 * closing spans them with the sheet's harmonic continuation: geometry only.  The papyrus is still there, a few voxels off
 * the membrane (measured 2026-11-10, PHerc0358 bc1467, the pinched spot at the bay's rim: 1.0 voxels at the median, 8.4 at
 * most).  Each cell k with mask[k] != 0 and a position takes the point where the line through it along the membrane's own
 * normal (from its positioned 4-neighbours) crosses the cut's surface within snap_vox -- failing that the cut's nearest
 * point within snap_vox -- moved onto the measured geometry as a laid cell is (reach_vox along the cut's normal, else
 * near_vox).  On measured geometry (or with geom NULL) it becomes state 2, ring 3; with the cut but no measured geometry
 * near, state 4 on the cut.  A cell with no normal or no cut within snap_vox stays as it is.  The projection is continuous
 * where the cut is a graph over the membrane, so the cells neither fold nor jump; they stay as far apart as the papyrus
 * between them is long, and the flattening that follows gives them the canvas.  0 ok, -1 no memory. */
typedef struct SheetLaySnapStats {
    size_t cells;                 /* asked for */
    size_t measured, on_cut;      /* moved onto measured geometry; onto the cut alone */
    size_t no_normal, no_cut;     /* left: no neighbours to take a normal from; no cut within snap_vox */
    double move_p50, move_p99, move_max;   /* how far the moved cells went, voxels */
} SheetLaySnapStats;
int SheetLay_snap(const CutSurface *cs, CloseupRidgegrowGrid *g, const SheetLayGeometry *geom, const uint8_t *mask, const SheetLayOpts *o,
                  SheetLaySnapStats *st);

/* The laid cells SEATED ON THE CT (2026-11-18; the goal "fix grown material in the close-up engine").  The lay takes its
 * cells' positions from the mesher's chart pool, and in a laid patch those charts are rougher than the accepted sheet's
 * (measured on PHerc0358 candidate 1's last round: the laid cells' faces 4.7 deg off the sheet's direction at the median
 * and over 20 deg on 5.7%, against 2.1 deg and 0.3% where the accepted sheet lies; 86% of their steps over 1 vox within
 * one chart) and stand about a vox outward of where the patch reads best (+1 vox with the held-out reader on both
 * candidates, where the charts read best at 0).  The CT's own face is read at the sheet's scale by tifxyz_sheet (the
 * --sheet snap the user called "the best V of the lot"): the canvas is its grid (node_vox = the cell), the accepted
 * cells (state 1 and 5, and 3) are FROZEN -- they do not move and set the seat: the laid cells (state 2 and 4) are moved
 * so that they stand from their face as the accepted sheet stands from its own (the median) -- the move rising
 * continuously over ramp_vox from the accepted cells (no step at the rim).  The FINE stage reads it, passes times (0: 2),
 * each pass on the grid the last one moved: a ray takes the face nearest the accepted sheet's seat within
 * TXS_FINE_REACH_VOX, and the field carries the rest.  late != 0 (the job's default since 2026-11-18 night: the seat
 * after the release rules and the closing): only the measured laid cells (state 2) move, every other cell is held and the
 * move fades over ramp_vox from all of them (membranes, bridges, holes' edges), while the seat itself is still the accepted
 * sheet's (state 1 and 5).  Seated BEFORE the rules (late 0) the seat's relief made them take out more cells round the
 * fill, cutting chart islands off the sheet (PHerc0358 line 135: 54 k px of source chart a stray piece).  inward:
 * +1 when the CT's inward direction is the canvas's dP/di x dP/dj in (z, y, x) order (tifxyz_sheet's convention), -1 when
 * it is the opposite (the columns are then read mirrored).  ct: prewarmed round every cell with a position (the sheet's
 * reach).  0, or -1 (memory or bad arguments). */
typedef struct SheetLaySeatStats {
    size_t frozen, moved;                 /* canvas cells held (the accepted sheet); laid cells seated */
    double inset;                         /* where the accepted sheet stands from its face (median; + inward), vox */
    double move_p01, move_p50, move_p99, move_abs_mean;   /* the sheet stage's move over the laid cells, vox (+ inward) */
    double fine_move_abs_mean;            /* the last pass's mean |move| (the first pass's: move_*) */
    size_t rays, rays_face;               /* rays read with a complete profile; with the sheet's own face */
    double seconds;
} SheetLaySeatStats;
int SheetLay_seat(CubeTable *ct, CloseupRidgegrowGrid *g, int inward, int passes, double ramp_vox, int late, SheetLaySeatStats *st);

int SheetLay_selftest(void);

#endif
