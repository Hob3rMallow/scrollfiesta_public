#ifndef CLOSEUP_RIDGEGROW_INCLUDED
#define CLOSEUP_RIDGEGROW_INCLUDED

/* ============================================================================
 * closeup_ridgegrow.h -- grow a close-up surface into a bay of its canvas along
 * sheet centres (pred_ridge's band), ring by ring (2026-11-06; the user: "I
 * want less bay and more bay removal").  The bay's papyrus lies past folds and
 * junctions where no mesh chart overlaps the close-up, so adoption never takes
 * it; the sheet centres run on (runs/ridge3d_probe.py, bayfill/rim_census.py).
 *
 * The canvas raster (cells of `cell` px): a known cell holds the surface's position at its centre (the barycentric
 * position in the data face containing it).  The target: the empty cells of a box joined to a seed (the bay), or
 * everything outside the surface (CloseupRidgegrow_target_exterior, on a raster with a margin: growing outward).
 * Each ring, every target cell 4-adjacent to known cells is predicted by a weighted quadratic fit P(du, dv) over the
 * known cells within `rho` cells: the prediction p = P(0, 0), the normal n = Pu x Pv, and for each known 4-neighbour
 * the expected step to the cell -- its DIRECTION the fit's own one-cell difference, its LENGTH the cell (the canvas is
 * isometric; lengths taken from the fit or from measured spacing drifted ring after ring).  The snap: of the band voxels within `sphere`
 * vox of p, the one that best keeps those steps (and stays near p) -- a layer that turned behind the prediction at a
 * fold is found, a straight extrapolation into air is not -- refined to the middle of its band run along n, then
 * moved sideways (at most SUBVOX, staying on band) toward the step-consistent spot.  Accepted when the fit's own
 * one-cell steps lie within [lo, hi] x the cell and every step lies within STEP_TOL of its expected vector, advancing at least
 * ADVANCE x max(its length, the cell) along it; and when no cell more than STACK_CELLS away on the canvas lies within
 * STACK_VOX in 3-D (the same papyrus laid twice).  No band, no cell: nothing is bridged.  After each ring the cells
 * of the last `relax_rings` rings move halfway to their step-consistent spot (neighbour + expected step, averaged)
 * and re-snap within `resnap` vox, under the same step test (kept where it fails), so errors do not compound.  The
 * rings run until none accepts a cell.
 *
 * The band is a callback (1 = a sheet-centre band voxel at integer (z, y, x)),
 * thread safe: frontier cells are evaluated in parallel, then committed in cell
 * order (the result does not depend on the thread count).
 * ==========================================================================*/

#include <stddef.h>
#include <stdint.h>

typedef int (*CloseupRidgegrowBand)(void *ctx, long z, long y, long x);

typedef struct CloseupRidgegrowOpts {
    double cell, sphere, resnap, lo, hi;
    int rho, relax_rings, max_rings, min_known;
    /* the rules a run can vary (2026-11-09: the controls are scored per rule without a rebuild; the defaults are the
     * CLOSEUP_RIDGEGROW_* constants, so a default run is the run of record) */
    double tilt_deg;             /* a new cell's fit normal within this of its layer's (the band's PCA); >= 90: no tilt rule */
    double snap_normal;          /* the snap: band voxels at most this far across the sheet from the prediction */
    double lateral;              /* commit: no known 4-neighbour more than this across the sheet */
    double ambig_vox, fused_vox; /* > 0: refuse two layers within ambig_vox of the prediction / a band run longer than fused_vox */
    /* the ordered growth (closeup_ridgegrow_ordered.inc; method 1): a cell is placed only where the band's profile across
     * the sheet says which sheet is its own, best first; the ring rules above other than `lateral` do not apply to it */
    int method;                  /* 0 the ring tracer (the run of record), 1 the ordered growth */
    double ord_scan, ord_disc;   /* the profile: +-ord_scan vox along the normal, a disc of radius ord_disc across it */
    double ord_occ, ord_valley;  /* a sheet: a profile maximum of at least ord_occ; two maxima whose valley stays above ord_valley x the lower are one */
    double ord_snap;             /* the cell's own sheet: the peak nearest the step-consistent point, at most this far */
    double ord_margin, ord_margin_in;   /* ..and nearer than the next peak by this much (ord_margin_in: with placed cells on opposite sides) */
    double ord_wide;             /* a peak wider than this at half height is fused layers: the cell waits */
    double ord_appear, ord_appear_near;   /* a sheet within ord_appear_near of the cell's own, ord_appear nearer than any placed
                                  * 4-neighbour had one: two wraps parting, the cell waits (ord_appear 0: no such rule) */
    int ord_band;                /* > 0: cells are placed in bands of this many cells of canvas distance from the surface, best
                                  * first within a band (0: best first over the whole target) */
    double ord_ramp, ord_ramp_keep;   /* the cell's summed motion across the stack (relative to the sheets on both sides; each
                                  * placed neighbour's sum kept x ord_ramp_keep) beyond ord_ramp: a ridge running from one
                                  * layer to the next, the cell waits (0: no such rule) */
} CloseupRidgegrowOpts;

typedef struct CloseupRidgegrowGrid {
    size_t W, H;                 /* cells: i along u, j along v */
    double u0, v0, cell;         /* cell (i, j) holds the canvas point (u0 + (i + 0.5) cell, v0 + (j + 0.5) cell) */
    uint8_t *state;              /* 0 empty, 1 known (the surface), 2 grown, 3 bridged (CloseupRidgegrow_bridge), 4 closed
                                  * (CloseupRidgegrow_close: a membrane, no measured papyrus), 5 a known cell at a membrane's
                                  * rim, meshed again by the patch (its position kept) */
    uint8_t *target;             /* 1: in the bay (may grow) */
    float *pos;                  /* [W*H*3] (z, y, x) of known and grown cells */
    int32_t *ring;               /* the ring a grown cell joined in; -1 otherwise */
    uint8_t *why;                /* optional (NULL: not recorded; the caller allocates W*H, zeroed): a target cell's last
                                  * refusal -- 1 no fit, 2 no band, 3 off the steps, 4 short steps, 5 long steps, 6 short
                                  * advance, 8 tilt, 9 ambiguous, 10 fused, 11 stacked, 12 lateral, 13 a sheet appeared
                                  * beside it, 14 a ramp across the stack (the ordered growth); 0 never evaluated / placed */
} CloseupRidgegrowGrid;

typedef struct CloseupRidgegrowStats {
    size_t target, grown, rings, evaluated;
    size_t nofit, short_steps, long_steps;   /* the fit failed; its steps under LO / over HI x the cell */
    size_t noband, metric, advance, stacked;  /* no band in the sphere; a step off its expected vector; short of the advance floor; a twin */
    size_t lateral;                           /* refused at commit: a known 4-neighbour more than LATERAL_LAYER off across the sheet */
    size_t tilt;                              /* refused: the fit's surface more than TILT_DEG off its layer (cutting across the stack) */
    size_t ambiguous;                         /* refused: two layers along the normal within AMBIG_VOX of the prediction */
    size_t fused;                             /* refused: the band run along the normal longer than FUSED_VOX (layers fused in F0) */
    size_t appeared;                          /* the ordered growth: cells left waiting where a sheet appeared beside them */
    size_t ramp;                              /* ..and where their sheet ran across the stack */
    size_t relaxed, relax_kept;
    size_t seams;                             /* of the grown: cells accepted as a seam between two fronts */
    size_t heal_cycles, grown_before_heal;    /* healing: global relaxations after a stall; the grown count at the first */
} CloseupRidgegrowStats;

void CloseupRidgegrowOpts_default(CloseupRidgegrowOpts *o);

/* the raster of a surface (verts [nv*3] zyx, uv [nv*2], faces [nf*3]; data[v] != 0 marks a data vertex): a cell whose
 * centre lies in a face of three data vertices is known, at the face's barycentric position there; every vertex marks
 * its cell covered (the bay's complement).  The grid reaches `margin` canvas px past the surface's uv box (beyond the
 * fit's own padding: room to grow outward).  malloc'd arrays in *g (CloseupRidgegrowGrid_free); 0 or -1 */
int CloseupRidgegrow_raster(const float *verts, const double *uv, size_t nv, const int32_t *faces, size_t nf,
                            const uint8_t *data, double cell, double margin, CloseupRidgegrowGrid *g);
/* the same, leaving out every face whose canvas area and 3-D area differ by more than max_stretch x (either way): such
 * a face is a membrane over a seam, not surface, and its interior would become known cells at interpolated positions.
 * A re-flattened close-up holds them (2026-11-09: turn 1 of grow-and-re-flatten had 12,809 faces of 10x or more, with
 * canvas edges up to 204 px, against bc1467's longest of 3 px).  max_stretch <= 0: every face, as above */
int CloseupRidgegrow_raster_guarded(const float *verts, const double *uv, size_t nv, const int32_t *faces, size_t nf,
                                    const uint8_t *data, double cell, double margin, double max_stretch, CloseupRidgegrowGrid *g);
/* growing outward: the empty cells 4-connected to the grid's corner inside the fit's padding (the exterior, with every
 * bay open to it), after closing the covered cells by `close_cells`; the box and seed used come back in box, seed.  Needs a
 * raster margin > 0 (else the corner may lie on the surface); returns the cell count */
size_t CloseupRidgegrow_target_exterior(CloseupRidgegrowGrid *g, int close_cells, double box[4], double seed[2]);
/* every hole of the box (empty after the closing, connected or not) and the covered-unknown cells beside them; the count */
size_t CloseupRidgegrow_target_holes(CloseupRidgegrowGrid *g, const double box[4], int close_cells);
/* bounded outward growth: only the target cells at most max_px (canvas) from the coverage cov stay (a chamfer distance);
 * returns the target cells kept off the coverage, (size_t)-1 on no memory */
size_t CloseupRidgegrow_target_within(CloseupRidgegrowGrid *g, const uint8_t *cov, double max_px);
/* the interior (the user, 11-09: "not the bay but the hollow region"; "other cracks ... on that piece"): every cell that is
 * not known but lies inside the surface once its known cells are closed by seal_cells (dilated, then eroded) -- the holes
 * it encloses, whatever their size, and its cracks narrower than 2 seal_cells, also where they reach its rim.  The outside
 * and every bay wider than that are left out.  footprint (W*H, may be NULL): cells that count as inside as well -- the
 * close-up as it was accepted, the engine's gap membranes included, when those were stripped from the known cells: what
 * they covered is then a target (measured papyrus may take their place) and what they enclosed is a hole of the
 * surface.  g->target is replaced.  Returns the target cells, (size_t)-1 on no memory.
 * The seal is a Euclidean disc and exact at any size (the raster is padded for it; 2026-11-11). */
size_t CloseupRidgegrow_target_interior(CloseupRidgegrowGrid *g, const uint8_t *footprint, int seal_cells);
/* The interior and the bays (the user, 2026-11-11, on the re-run's first pilot: "the bay fixer has lost the bay fix", "failed
 * to close any bays"): as above, and with facing_cells > 0 every cell that lies on a straight line between two cells of the
 * surface (known or footprint) no more than facing_cells apart counts as inside too, with whatever those cells enclose.  A
 * bay whose shores face each other that near is a target up to the straight line across its mouth -- the line SheetLay_run
 * closes an opening along -- and a wider one from where it narrows to that; nothing outside the surface's convex hull is
 * ever a target.  facing_cells 0: CloseupRidgegrow_target_interior.  Returns the target cells, (size_t)-1 on no memory or a
 * negative argument */
size_t CloseupRidgegrow_target_interior_facing(CloseupRidgegrowGrid *g, const uint8_t *footprint, int seal_cells, int facing_cells);
/* Union enclosed holes/cracks with an existing bay or exterior target; no geometry changes.
 * Returns the complete union's cell count, SIZE_MAX on failure (target unchanged). */
size_t CloseupRidgegrow_target_add_interior(CloseupRidgegrowGrid *g, const uint8_t *footprint, int seal_cells);
/* growing in turns: every empty cell (after the closing), connected to the outside or not, at most max_px (canvas) from
 * the coverage -- the rim of the exterior, of every bay and of every hole at once.  cov = the raster's coverage (g->target as
 * CloseupRidgegrow_raster left it; not modified).  Returns the target cells off the coverage, (size_t)-1 on no memory */
size_t CloseupRidgegrow_target_near(CloseupRidgegrowGrid *g, const uint8_t *cov, int close_cells, double max_px);
/* the exterior less a bay kept empty (the cells CloseupRidgegrow_target_bay(xbox, xseed) would take, its rim cells too):
 * the target cells off the coverage, 0 on none / no memory / a bad exclusion seed; *excluded = the cells removed */
size_t CloseupRidgegrow_target_exterior_except(CloseupRidgegrowGrid *g, int close_cells, double box[4], double seed[2],
                                               const double xbox[4], const double xseed[2], size_t *excluded);
/* the bay: the empty cells (after closing the covered cells by `close_cells`) inside the canvas box [u0, u1) x
 * [v0, v1) 4-connected to the seed's cell; returns its cell count (0: the seed is covered or outside) */
size_t CloseupRidgegrow_target_bay(CloseupRidgegrowGrid *g, const double box[4], const double seed[2], int close_cells);
int CloseupRidgegrow_run(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                         CloseupRidgegrowStats *st);
/* the grown patch: the grown cells and the known cells next to them, two triangles per 2x2 block of patch cells with a
 * grown corner; malloc'd verts [n*3], uv [n*2], faces [m*3] (local indices) */
int CloseupRidgegrow_patch(const CloseupRidgegrowGrid *g, float **verts, double **uv, size_t *nv, int32_t **faces,
                           size_t *nf);
void CloseupRidgegrowGrid_free(CloseupRidgegrowGrid *g);
/* the bay's cracks closed (the user, 11-06 evening: "the network of thin black cracks fixed"): where growth fronts met a
 * few vox apart along the sheet they left channels a few cells wide, open to the canvas outside.  The bridge of record
 * (TifXYZ_bridge: GrowPatch's standard -- enclosed holes, and gaps inside the closing by close_cells) runs on the
 * target's bounding box; each bridged target cell then snaps to the band within BRIDGE_SNAP vox along its normal (so
 * it is measured papyrus, state 3) or is reverted; a cell more than BRIDGE_LAYER vox off a neighbour along its normal
 * (another layer: a bridge never joins two) or on papyrus laid elsewhere (the stacking guard) is reverted.  0, -1 */
typedef struct CloseupRidgegrowBridgeStats {
    size_t candidates_enclosed, candidates_notch, components, components_unsolved;   /* the bridge of record's */
    size_t bridged_raw;      /* bay cells it bridged */
    size_t no_band, layer, stacked;   /* reverted: no band within SNAP; a layer step; papyrus laid elsewhere */
    size_t bridged;          /* kept (state 3) */
} CloseupRidgegrowBridgeStats;
/* clean holes where the fill crossed layers: grown cells more than CLEAN_TILT_DEG off their layer are removed, then grown
 * cells no longer joined to the surface's own cells through grown cells.  0, -1 */
typedef struct CloseupRidgegrowCleanStats { size_t tilted, cut_off, kept; } CloseupRidgegrowCleanStats;
int CloseupRidgegrow_clean(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, CloseupRidgegrowCleanStats *st);
int CloseupRidgegrow_bridge(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, double close_cells,
                            CloseupRidgegrowBridgeStats *st);
/* the closing (the user, 11-09 night: "Now get those cracks completely out.  Relax or reparameterize if you need to."):
 * every target cell still empty takes the surface's harmonic continuation -- the crack bridge of record (TifXYZ_bridge)
 * with the empty cells outside the target as walls, so a target cell is closed whatever the size of its gap and
 * whatever lies across it -- and state 4: a membrane, geometry only, no measured papyrus (the writer marks it FILL).
 * A layer step is spanned, not judged.
 * max_slope > 0 relaxes the steps: while a membrane cell lies more than max_slope x the cell off the tangent plane of
 * a positioned 4-neighbour (vox across the sheet per canvas px), that neighbour is released into the membrane -- removed
 * outright, grown and known alike; a speck on another layer inside a crack goes this way -- and the closing is solved
 * again. max_rounds == 0 runs to the measured stop; a positive limit bounds work and can return unfinished.
 * Two touching positioned cells in the target that far off each other's planes are released the
 * same way. Unrelated steps outside the target and membrane rim are kept. A planar step of h vox ends as a ramp
 * about h / max_slope canvas px wide; this boundary test is not a global distortion certificate. The
 * planes are those of the cells positioned before the closing; a cell with none (no neighbour along one canvas axis) is
 * judged by the pair's 3-D length, sqrt(1 + max_slope^2) cells.
 * The membrane's rim: every known cell next to a membrane cell (8-neighbourhood) ends as state 5, its position kept, so
 * that the patch meshes it too -- the surface's own faces reach past the last known cell's centre, where the patch's
 * first quad already leaves them (the record exporter called 11,555 such cells contested, two sheets on one pixel).
 * released (W*H, zeroed by the caller, may be NULL) is set at every KNOWN cell released into the membrane and at every
 * rim cell: the caller drops the surface's own faces there.
 * Returns 0 complete, 1 unfinished (candidate grid and diagnostics retained), or -1 on error (grid unchanged).
 * Completion describes the numerical closing only; a membrane does not establish material identity. */
typedef struct CloseupRidgegrowCloseStats {
    size_t empty;                             /* target cells empty before the closing */
    size_t closed;                            /* the membrane's cells (state 4) at the end */
    size_t components, components_unsolved;   /* of the last solve (unsolved: no positioned neighbour; left empty) */
    size_t released_grown, released_known;    /* cells the relaxation released */
    size_t rim;                               /* known cells at the membrane's rim, meshed again (state 5) */
    size_t steep_first, steep;                /* pairs over max_slope after the first solve and at the end */
    int rounds;                               /* solves */
    size_t remaining;                         /* target cells still empty */
    int complete, work_limit_reached, stalled;
    double stretch_p50, stretch_p99, stretch_max;   /* 3-D length per cell of the pairs with a membrane cell, at the end */
} CloseupRidgegrowCloseStats;
int CloseupRidgegrow_close(CloseupRidgegrowGrid *g, double max_slope, int max_rounds, uint8_t *released,
                           CloseupRidgegrowCloseStats *st);
int CloseupRidgegrow_selftest(void);

#endif
