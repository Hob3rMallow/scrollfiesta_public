#ifndef TIFXYZ_SHEET_INCLUDED
#define TIFXYZ_SHEET_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "../common/pipeline_constants.h"
#include "../common/raw_sample.h"

/* ============================================================================
 * tifxyz_sheet.h -- move a tifxyz node grid onto the papyrus recto read at the
 * SHEET's scale (2026-11-18, the PHerc0358 First Letters candidates).
 *
 * Why.  A snapper that lets every node take its own nearest edge makes islands
 * on a scroll whose plies part: PHerc0358's sheet (8.5 vox thick at 9.36 um)
 * shows a seam between its two fibre layers on 68% of the rays, and ray by ray
 * a seam and a gap between wraps are confused 21% of the time (tifxyz_recto's
 * prior).  The label snap of candidate 2 holds 9,757 islands of 2 vox or more
 * (5.3% of the surface, 854 in the claim window): patches moved 3-4 vox onto
 * the other leaf, ringed by the dark of the pocket they cross.  Per ray the two
 * leaves cannot be told apart; ALONG the sheet they can: a pocket, a single
 * strand and a seam that opens and shuts are local, a gap between wraps is
 * continuous.
 *
 * What it does.
 *   1. The slab: the CT at node + t * n, t = -TXS_HALF_VOX .. +TXS_HALF_VOX,
 *      1 vox apart, on a lattice of every TXS_STRIDE-th node.  n = the inward
 *      direction (normalize(dP/dcol x dP/drow) in (z, y, x) order, as
 *      tifxyz_recto.h) of the lattice positions smoothed over
 *      TXS_NORMAL_SIGMA_PX, so neighbouring rays run parallel.
 *   2. Every depth of the slab is averaged ALONG the sheet (a Gaussian of
 *      TXS_SIGMA_PX over the nodes that have data), then lightly along the
 *      depth (1/4, 1/2, 1/4).
 *   3. Per lattice node the FACES of the averaged profile: a steepest descent
 *      going inward (bright -> dark, at least TXS_MIN_STEP grey per vox) whose
 *      band stands TXS_MIN_PROM grey above its inward trough (crest within
 *      TXS_CREST_REACH vox outward, trough within as many inward).
 *   4. One face per node, by CONTINUITY.  The start is the surface's typical
 *      distance to its face (one number for the grid).  The nodes whose nearest
 *      face lies within TXS_SEED_VOX of it are taken first; from the taken
 *      nodes, the nearest to the start first, a neighbour's face is taken when
 *      it lies within TXS_LINK_VOX of the taken one -- the same face going on.
 *      A bump of the surface off its sheet is reached step by step, however far
 *      it goes (the V of line 134: the face runs on from 3 to 7 vox inward);
 *      another band's face behind a rim with no face, or a jump away, is never
 *      reached (half of the far regions on candidate 2).  The field is the
 *      Gaussian mean of the taken faces at the sheet's scale, handing over
 *      continuously to a wider window (TXS_WIDE_SIGMA_PX) and then to the start
 *      where there are few or none.
 *   5. The move = field - inset, bounded continuously by TXS_CAP_VOX (the identity
 *      to 2% up to 3.5 vox: x / (1 + (|x| / cap)^6)^(1/6)).
 *      Steps 2-5 repeat on the SAME slab read at the moved surface (a profile
 *      shifted along its ray, linear between the samples) until the mean step
 *      falls under TXS_STEP_TOL or TXS_OUTER_ITERS passes ran: one pass corrects
 *      only what a Gaussian of TXS_SIGMA_PX passes of the surface's error (58%
 *      of a 96 px wave), the passes together 1 - (1 - G)^n of it.  The bound
 *      applies to the whole move.  A grid with no face at all does not move.
 *   6. The move is carried bilinearly from the lattice to every node and
 *      applied along the node's (interpolated) inward direction.
 * One smooth scalar field moves the grid: no node is moved by its own
 * measurement, so no island can form, and no threshold treats cells
 * differently (the 2026-09-03 rule).  Bumps the input already has at less than
 * the sheet scale stay: this corrects where the sheet lies, not its relief.
 * ==========================================================================*/

typedef struct TifxyzSheetOpts {
    double inset_vox;   /* the surface stops this far OUTWARD of the face, inside the papyrus (0: on the face) */
    int verbose;        /* stderr progress lines */
    int fine;           /* 1: the FINE stage, run on a grid the sheet stage has placed (TXS_FINE_*): profiles averaged
                         * over TXS_FINE_SIGMA_PX, on each ray the face nearest the start within TXS_FINE_REACH_VOX
                         * (no continuity search: the band is chosen already), the move their Gaussian mean at that
                         * scale, bounded by TXS_FINE_CAP_VOX.  It corrects the relief the sheet scale leaves */
    double node_vox;    /* the grid's node spacing in vox (0: 1, a tifxyz grid).  The sheet's scales (TXS_STRIDE and the
                         * TXS_*_SIGMA_PX) are those of a 1-vox grid: they are divided by it, so a close-up lay's canvas
                         * (2 vox cells) is read at the same scales in vox */
    const uint8_t *frozen;  /* nullable, W * H: nodes that stay where they are (SheetLay_seat: the accepted sheet).  The
                             * start and the inset are then THEIR median distance to their nearest face: the flood seeds on
                             * the frozen sheet and carries its face into the rest by continuity, and the rest is seated as
                             * far from its face as the frozen nodes stand from theirs (inset_vox is not used) */
    double ramp_vox;    /* with frozen: a node's move rises continuously (smoothstep) from none at a frozen node to all of
                         * it this far from the nearest one, along the grid; 0: all of it at once */
    const uint8_t *reference;   /* nullable, W * H: the nodes whose typical distance to their face is the start and the
                                 * inset, when they are not all the frozen nodes (SheetLay_seat after the closing: the
                                 * accepted sheet sets the seat, the closing's membranes are only held); NULL: frozen */
} TifxyzSheetOpts;

typedef struct TifxyzSheetPct {
    double p01, p05, p25, p50, p75, p95, p99;
} TifxyzSheetPct;

typedef struct TifxyzSheetStats {
    size_t n_nodes, n_valid, n_moved;           /* grid nodes; valid (not -1); moved (valid with a direction) */
    size_t lat_w, lat_h, n_lattice;             /* the lattice; its nodes with a complete profile */
    size_t faces_none, faces_one, faces_many;   /* lattice nodes by their number of faces (first pass) */
    double start_vox;                           /* the face's typical offset from the input surface (+ inward) */
    int    passes;                              /* measure-and-move passes run (at most TXS_OUTER_ITERS) */
    double pass_start[TXS_OUTER_ITERS];         /* the face's typical offset from the surface at each pass */
    double pass_step[TXS_OUTER_ITERS];          /* mean |step| of the bounded move at each pass, vox */
    size_t n_seed, n_chosen, n_unreached;       /* first pass: rays whose nearest face lies at the start; rays with
                                                 * the sheet's own face; rays with faces that continuity does not reach */
    size_t n_seams;                             /* first pass: neighbouring rays whose taken faces lie more than
                                                 * TXS_LINK_VOX apart (the surface changes bands between them) */
    TifxyzSheetPct field;                       /* the face offset field over lattice nodes with a profile, vox */
    TifxyzSheetPct move;                        /* the move over valid grid nodes, vox (+ inward) */
    double move_abs_mean, move_abs_max;
    double res_p50, res_p90, res_p99;           /* |taken face - final field| over the rays with one, vox */
    double res_share_over_1p5, res_share_over_3;
    double slope_p50, slope_p90, slope_p99, slope_max;   /* |move_i - move_j| over valid grid edges, vox per node */
    double mean_before[2 * TXS_HALF_VOX + 1];   /* mean CT at -HALF..+HALF along inward, over the lattice */
    double sec_slab, sec_average, sec_faces, sec_field, sec_total;
    size_t n_frozen;                            /* opts->frozen: valid nodes held where they are */
    double inset_used;                          /* the inset the move used: opts->inset_vox, or the frozen nodes' median face */
} TifxyzSheetStats;

/* pos_in: plane-major (z, y, x), W * H floats each, -1 on invalid nodes; pos_out receives the moved grid (may be
 * pos_in itself).  ct must be prewarmed with a reach of at least TXS_HALF_VOX + 2 vox round every node (concurrent
 * reads).  opts nullable (inset 0).  The rasters (nullable, W * H each, NaN where undefined) receive the face offset
 * field and the move.  Empty or all-invalid input is a clean no-op.  0 on success, -1 on bad arguments. */
int TifxyzSheet_run(Arena_T arena, CubeTable *ct, const float *pos_in, float *pos_out, size_t W, size_t H,
                    const TifxyzSheetOpts *opts, TifxyzSheetStats *st, float *field_out, float *move_out);

/* Turned-over quads (Ben, 2026-11-18, on the PHerc0358 candidates: "check for, and fix, flipped surface normals").
 * A renderer samples a node's layers along the node's own normal, dP/dcol x dP/drow.  Where the grid folds on itself
 * that normal turns against the sheet's and the layers are read in reverse: nothing there can be read.  The sheet's
 * orientation is the normal of its positions smoothed over TXS_TURN_SIGMA_PX (txs_directions); a quad either of whose
 * two triangles opposes it is turned over.  A fold of the papyrus itself is wider than the smoothing and turns the
 * smoothed normal with it: it is not counted.
 * take_out == 0 (the tool's default): the turned quads are COUNTED and the grid is left as it is.  They sit where a
 * crack's two shores overlap and the bridge between them folds; the 2026-11-02 crack rule keeps every such hole
 * bridged, and vc_render reads those nodes without a visible fault (the V of line 134 lies on one: taking the nodes
 * out drew a hairline slit down its edge, 2026-11-18).
 * take_out != 0 (tifxyz_snap --sheet --drop-turned): their four nodes are taken out (-1), outright, never moved (the
 * 2026-09-03 rule), and the pass repeats on what is left until it finds none (TXS_TURN_PASSES at most).  MEASURED on candidates 1 and 2: the orientation is one all round the wrap (read_side.py: the layer index
 * runs toward the inside of the wrap on every clear node, charts and laid patch alike); the turned quads are 0.11% and
 * 0.18% of the sheet, in the bridges and the close-up's other fill.
 * pos: plane-major (z, y, x), -1 invalid, changed in place.  st nullable.  Empty or all-invalid input is a clean
 * no-op.  0 on success, -1 on bad arguments. */
typedef struct TifxyzSheetTurnStats {
    size_t quads;             /* quads of four valid nodes with a sheet orientation under them (first pass) */
    size_t turned_quads;      /* ... either of whose triangles opposes it, over all passes */
    size_t dropped_nodes;     /* valid nodes taken out, over all passes (0 when only counting) */
    int    passes;            /* passes run (TXS_TURN_PASSES at most; the last one found last_pass_turned) */
    size_t last_pass_turned;  /* 0 when the grid holds no turned quad any more */
} TifxyzSheetTurnStats;

int TifxyzSheet_turned(Arena_T arena, float *pos, size_t W, size_t H, int take_out, TifxyzSheetTurnStats *st);

/* A synthetic two-ply sheet between two wraps, with pockets where its seam opens: the snap lands the surface on
 * the sheet's own inward face (minus the inset) through the pockets and over a patch where the wraps fuse, the move
 * is smooth (no island), a per-node nearest edge does jump there (the test's control), a hole stays invalid, and
 * empty and all-invalid grids are clean no-ops.  TifxyzSheet_turned: a plane and a steep bump hold no turned quad; a
 * patch laid mirrored is counted and left as it is, and with take_out loses its turned quads' nodes and nothing beyond
 * them.  The fine stage takes out over half of a terraced grid's relief.  Returns the number of failures (0 = pass). */
int TifxyzSheet_selftest(void);

#endif
