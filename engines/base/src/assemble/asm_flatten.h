#ifndef ASM_FLATTEN_INCLUDED
#define ASM_FLATTEN_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"

/* ============================================================================
 * asm_flatten.h -- intrinsic flattening of ONE mesh chart.
 *
 * A feasible Tutte or conformal embedding initializes symmetric-Dirichlet
 * SLIM on the real triangles. The coupled global proxy is solved by TAUCS
 * through Sparse_solve_sym, whose shared library calls are serialized.
 * Only a successful SLIM result with the existing geometry certificate is
 * committed. Rejected solves retain the caller's prior map.
 *
 * The map is orientation-preserving with respect to the face winding: a face
 * whose 2-D orientation is negative counts as flipped.  The chart frame is
 * fixed from the normalized Tutte seed (mean at the origin, principal axis
 * along +u), so two flattenings of the same chart are bitwise comparable.
 * The gauge stays fixed during optimization and encoding. Every accepted step
 * preserves positive orientation throughout its interval and decreases the
 * SLIM objective. Every candidate also guards boundary crossings across all
 * loops at the strict intrinsic-chart tolerance (1e-7 voxels), independently
 * of the assembled material-contact allowance.
 * The final float32 cache coordinates are checked separately; a folded,
 * collapsed or boundary-crossing stored map is never reported as successful.
 * ==========================================================================*/

enum {
    ASM_FLAT_OK = 0,
    ASM_FLAT_EMPTY,          /* fewer than 3 vertices or no faces */
    ASM_FLAT_BAD_INDEX,      /* face index out of range */
    ASM_FLAT_NONMANIFOLD,    /* edge with >= 3 faces or a pinch vertex */
    ASM_FLAT_NO_BOUNDARY,    /* closed surface: nothing to pin the disk to */
    ASM_FLAT_DEGENERATE,     /* zero-area or sliver geometry (AsmFlatten_face_degenerate) */
    ASM_FLAT_SOLVE,          /* the linear solve did not converge */
    ASM_FLAT_FOLDED          /* no strictly oriented, representable map */
};

typedef struct AsmFlattenStats {
    size_t nv, nf;
    size_t n_boundary_loops;
    size_t n_holes_capped;
    size_t n_flipped;        /* faces with negative 2-D orientation */
    double area3d, area_uv;  /* vox^2 (uv area is unsigned) */
    double sigma_lo, sigma_hi; /* extreme singular values over faces */
    double stress_frac;      /* faces with a singular value outside [1-band, 1+band] */
    int    arap_iters; /* legacy ABI field, zero for the SLIM-only path */
    int    metric_refine_iters; /* native original-metric continuation, if needed */
    int    ok;               /* 1 = usable map in out_uv */
    int    fail_reason;      /* ASM_FLAT_* */
    int    seed_mode;        /* seed of the returned map: 0 Tutte with uniform hole caps (historical), 1 capped
                              * conformal, 2 Tutte with mean-value hole caps, 3 plain conformal,
                              * 4 source-projection initialization refined by SLIM */
    int    fail_stage;       /* diagnostics: 1 seed, 2 SLIM, 3 orientation, 4 float32 guard, 5 self-contact,
                              * 6 valid map without the chart-metric certificate (rescue only) */
    size_t fail_contacts;    /* diagnostics: self-contact pairs at stage 5 */
    int    routed;           /* AsmFlatten_route_hopeless: SLIM left more than the threshold outside the strict band,
                              * so the recovery steps were skipped (the caller cuts the chart instead) */
    double arap_bad;         /* with routing on: the area fraction SLIM left outside the strict band */
} AsmFlattenStats;

/* Flatten the chart (xyz [nv*3], faces [nf*3] chart-local).  Writes uv
 * [nv*2] and the stats.  Scratch is taken from `arena` and restored before
 * returning.  Returns 0 when a usable map was produced, -1 otherwise
 * (stats->fail_reason says why; out_uv is then unspecified). */
int AsmFlatten_chart(Arena_T arena,
                     const float *xyz, size_t nv,
                     const int32_t *faces, size_t nf,
                     double band, int max_iters,
                     float *out_uv, AsmFlattenStats *stats);

/* Cheap candidate for near-planar source charts. No iterative solve: project
 * in original units, then certify topology, every encoded face within the
 * requested stress band (at most 10%), and strict self-contact. On refusal
 * the caller must use its normal flattening/recovery path. Opt-in inventory
 * optimization; historical callers and their cached maps are unchanged. */
int AsmFlatten_chart_projected(Arena_T arena, const float *xyz, size_t nv,
                               const int32_t *faces, size_t nf, double band,
                               float *out_uv, AsmFlattenStats *stats);

/* A face is degenerate when its area is not positive and finite, or when its smallest height is
 * below ASM_FLAT_SLIVER_RATIO of its longest edge (2*area < ratio * longest^2).  The mesher closes
 * zero-width slits with collinear faces, and float32 vertex storage leaves some of them a sliver
 * of area (PHerc0211 cube z08960_y04352_x03456: height/longest edge 1.3e-7 and 2.3e-6).  No
 * float32 map can certify such a face, and it makes the leaf-recovery preconditioner singular in
 * double.  In 311 PHerc0211 cubes (45 M faces) the faces in (0, 1e-5) are 8 faces of 4 charts
 * (1.3e-7 to 4.8e-6), six of them such closures; closures with larger offsets (6e-5 and up) stay,
 * and a float32 map can represent them. */
#define ASM_FLAT_SLIVER_RATIO 1e-5

/* Copy the chart's faces without its degenerate ones (the test that fails a chart as
 * ASM_FLAT_DEGENERATE) and renumber the vertices they still reference, keeping their relative
 * order.  The mesher closes zero-width slits with pairs of collinear faces; dropping them loses no
 * area and leaves a hole whose coincident copies the recovery seeds open like any pinch point.
 * out_faces [nf*3], out_vmap [nv] (new index of each vertex, -1 = unreferenced).  Returns the kept
 * face count; *out_nv is the kept vertex count. */
size_t AsmFlatten_drop_degenerate(const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                                  int32_t *out_faces, int32_t *out_vmap, size_t *out_nv);

/* 1 when the face is degenerate: zero-area or a sliver (face = 3 chart-local indices). */
int AsmFlatten_face_degenerate(const float *xyz, const int32_t *face);

/* AsmFlatten_chart for a chart that is being rescued rather than kept: the historical map is taken
 * only when it carries the audit's chart-metric certificate (every face with singular values in
 * [0.75, 1.25], 95% of the area within [0.9, 1.1]); otherwise the recovery seeds run, and a map
 * without the certificate is a failure (fail_stage 6). */
int AsmFlatten_chart_certified(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                               double band, int max_iters, float *out_uv, AsmFlattenStats *st);

/* The recovery seeds (2, 3, 1: AsmFlatten_chart's recovery modes) refined WITHOUT the chart-metric certificate:
 * the first VALID map -- every face strictly oriented, float32-guarded, no self-contact.  For a chart that no
 * certified seed flattens (a crumpled sheet): the caller marks it SUSPECT and its distortion is deferred to the
 * layer assembly (the user, 2026-10-20: "glue if it makes sense and just fix the distortion afterwards").
 * Returns 0 with out_uv and the map's statistics, else -1 with the first mode's statistics. */
int AsmFlatten_chart_valid(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                           double band, int max_iters, float *out_uv, AsmFlattenStats *st);

/* Faces to excise from a crumpled chart so that the rest can flatten.  A cone vertex is an interior
 * vertex whose angle sum differs from 2 pi by more than cone_rad, a boundary vertex whose fan
 * exceeds 2 pi, or a pinch copy; the mesher leaves them where a fold or a fused layer ends inside a
 * sheet (PHerc0139 21x21x21: every unflattenable chart, sum |K| 20-600 rad in a few clusters).
 * Every face on a cone vertex is marked, grown by `ring` vertex rings; each marked cluster that does
 * not reach the boundary is joined to it by the faces along its shortest 3-D path (a hole around net
 * curvature cannot flatten), and a vertex left with a split fan has its fan cleared.  excise[nf]
 * (1 = excise).  seed[nf] (or NULL) marks further faces to excise like cone fans.  With cut_holes
 * every hole loop is first joined to the outer loop by a spanning tree
 * of such paths (a band cannot flatten), and clusters join that tree.  Returns the number of marked
 * faces (0: nothing to excise). */
size_t AsmFlatten_crumple_faces(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                                double cone_rad, int ring, int cut_holes, const uint8_t *seed, uint8_t *excise);

/* Wall-clock deadline for this thread's flattening calls (0 = none, the default): past it a
 * solve fails and a rescue returns the pieces it certified so far. */
void AsmFlatten_set_deadline(double deadline);
double AsmFlatten_get_deadline(void);

/* Last resort for a chart no seed flattens: excise its crumpled regions (ring 1; ring 1 with every
 * hole cut to the outer loop; ring 3 with the cuts; until 90% of the area is certified) and flatten
 * each remaining connected piece of at least min_piece_area with AsmFlatten_chart_certified.  The
 * excision certifying the most area wins.  piece[nf] = the face's piece (0 = the largest certified
 * piece) or -1 (excised, uncertified or small); uv[nv*2] holds each certified piece's map at its
 * vertices (pieces share no vertex); stats are the largest piece's.  Returns 0 when at least one
 * piece is certified, -1 otherwise.  A piece that fails is rescued once more from the faces its
 * conformal seed folds or puts in contact (excised like cone fans, within that piece only). */
int AsmFlatten_rescue_crumpled(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                               double band, int max_iters, double min_piece_area,
                               int32_t *piece, float *uv, size_t *n_pieces, AsmFlattenStats *st);

/* Diagnostic step profile (2026-10-12): this thread's seconds per flatten step since the last take
 * (then reset), plus its attempt counts. Timing only. Step indices are AF_PROF_*. */
enum { AF_PROF_TOPOLOGY, AF_PROF_SEED, AF_PROF_ARAP, AF_PROF_METRIC, AF_PROF_PROJECTION, AF_PROF_CONFORMAL,
       AF_PROF_BAND, AF_PROF_CERTIFY, AF_PROF_CONTACTS, AF_PROF_ATTEMPTS, AF_PROF_RESCUE, AF_PROF_RESCUES,
       /* with AsmFlatten_profile_detail(1): the last attempt's area fraction outside the strict band (or
        * folded) after each step, and its area fraction within 10% at the end -- values, not seconds */
       AF_PROF_BAD_ARAP, AF_PROF_BAD_METRIC, AF_PROF_BAD_PROJECTION, AF_PROF_BAD_CONFORMAL, AF_PROF_BAD_BAND,
       AF_PROF_WITHIN10,
       /* the cascade's recovery seeds (seeds 3, 2, 1 after seed 0 fails): seconds (including the steps of the
        * attempts they make, as the rescue's), passes, passes that certified, and the same inside the tile cut */
       AF_PROF_RECOVERY, AF_PROF_RECOVERIES, AF_PROF_RECOVERED, AF_PROF_TILE_RECOVERY, AF_PROF_TILE_RECOVERED,
       /* the tile cut's warm unions (pairwise and star): their faces summed, the faces outside each union's largest
        * group summed (what a union that kept its largest group fixed would solve), and their seconds */
       AF_PROF_UNION_FACES, AF_PROF_UNION_SMALL_FACES, AF_PROF_UNION_SECONDS,
       /* local warm unions (ASM_TILE_CUT_LOCAL_ARAP): unions certified by the local solve, and the faces it solved */
       AF_PROF_UNION_LOCAL, AF_PROF_UNION_LOCAL_FACES,
       /* the tile cut's tiles alone (2026-10-13): the seconds of the nine steps above (topology .. contacts) spent
        * certifying tiles, the tiles flattened, and their seconds -- the tiles' share of the steps is in the steps too */
       AF_PROF_TILE_TOPOLOGY, AF_PROF_TILE_SEED, AF_PROF_TILE_ARAP, AF_PROF_TILE_METRIC, AF_PROF_TILE_PROJECTION,
       AF_PROF_TILE_CONFORMAL, AF_PROF_TILE_BAND, AF_PROF_TILE_CERTIFY, AF_PROF_TILE_CONTACTS, AF_PROF_TILE_COUNT,
       AF_PROF_TILE_SECONDS,
       /* contact certificates per call site: seconds (tree build + walk) and walks (diagnostic) */
       AF_PROF_CW_BOUNDARY_S, AF_PROF_CW_BOUNDARY_N,
       AF_PROF_CW_METRIC_S, AF_PROF_CW_METRIC_N,
       AF_PROF_CW_RECOVERY_S, AF_PROF_CW_RECOVERY_N,
       AF_PROF_CW_PROJECTION_S, AF_PROF_CW_PROJECTION_N,
       AF_PROF_CW_BAND_S, AF_PROF_CW_BAND_N,
       AF_PROF_CW_CONFORMAL_S, AF_PROF_CW_CONFORMAL_N,
       AF_PROF_CW_PROJECTED_S, AF_PROF_CW_PROJECTED_N,
       AF_PROF_CW_CHART_S, AF_PROF_CW_CHART_N,
       AF_PROF_CW_OBSTRUCTION_S, AF_PROF_CW_OBSTRUCTION_N,
       AF_PROF_CW_LOCAL_S, AF_PROF_CW_LOCAL_N,
       AF_PROF_CW_WARM_S, AF_PROF_CW_WARM_N,
       AF_PROF_CW_WARM_LOCAL_S, AF_PROF_CW_WARM_LOCAL_N,
       AF_PROF_CW_ACCEPT_S, AF_PROF_CW_ACCEPT_N,
       AF_PROF_CW_PROBE_S, AF_PROF_CW_PROBE_N,
       /* the band recovery's restricted certificate (AfBandFast): verified steps, mismatches, recoveries no step could certify */
       AF_PROF_BAND_FAST_CHECKS, AF_PROF_BAND_FAST_MISMATCHES, AF_PROF_BAND_FAST_SKIPPED,
       /* af_local_direction's share of the boundary walks (diagnostic) */
       AF_PROF_CW_BLD_S, AF_PROF_CW_BLD_N, AF_PROF_CW_BLD_CALLS,
       ASM_FLATTEN_PROFILE_STEPS };
void AsmFlatten_profile_take(double out[ASM_FLATTEN_PROFILE_STEPS]);
const char *AsmFlatten_profile_name(int step);
void AsmFlatten_profile_detail(int on);   /* this thread: measure the per-step bad area (O(nf) a step) */

/* Tiling probe (2026-10-12, diagnostic; no production caller). Grows tiles over shared edges (at most
 * tile_faces faces; every face normal within cone_cos of its tile seed's), certifies each tile on its own
 * (AsmFlatten_chart_certified) and halves a failing tile (two BFS fronts from its two mutually far faces)
 * down to min_faces. Measures whether tiling certifies more of a crumpled chart per second than
 * AsmFlatten_rescue_crumpled; tiles share boundary vertices, so it returns no maps. */
typedef struct AsmTileProbe {
    size_t tiles, certified_tiles, failed_tiles, splits, certified_faces;
    double area, certified_area, seconds, tile_seconds;
    /* regrow (optional): adjacent certified groups merged while their union certifies */
    size_t pieces, union_attempts, union_refused, rounds;
    double largest_area, area_1k, area_10k, regrow_seconds;
    size_t warm_seeded, warm_averaged, warm_folded;   /* regrow 2 (warm unions): how each union was seeded */
    size_t local_unions;   /* unions certified from the averaged seed with only the local band recovery */
    size_t tiles_projected;   /* tiles certified as their own source projection (no solve) */
    size_t kept_as_is, kept_faces;   /* excise cut: remainders kept on the existing map, and their faces */
    size_t pinch_faces;              /* faces moved to the remainder so that no piece passes through a vertex twice */
    size_t stitch_accepted;          /* warm unions accepted on their stitched seed (SLIM-refined stitched initialization) */
    size_t average_accepted;         /* warm unions accepted on their averaged seed (no solve at all) */
    size_t polish_tried, polished;   /* tile cut polish: kept pieces relaxed, and those whose relaxed map certified */
    size_t star_attempts, star_accepted, star_members;   /* star unions (ASM_TILE_CUT_STAR): tried, certified, groups merged */
} AsmTileProbe;
/* Tile cut (2026-10-12): a chart no seed certifies, cut along tile boundaries into its largest certified
 * pieces. Normal-cone tiles (ASM_TILE_CUT_*) are certified alone (halved on failure), then adjacent
 * certified groups merge while their warm-stitched union certifies (Boruvka rounds). piece[nf] = the face's
 * piece (0 = the largest) or -1 (uncertified, or in a piece under min_piece_area); corner_uv[nf*6] = each
 * kept face's corners in its piece's certified map (pieces share boundary vertices, so a map is per corner).
 * Returns 0 when at least one piece is kept. st: the tiling and regrow statistics. */
int AsmFlatten_tile_cut(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                        double band, int max_iters, double min_piece_area,
                        int32_t *piece, float *corner_uv, size_t *n_pieces, AsmTileProbe *st);

/* Excise cut: a chart with a valid but uncertified map keeps that map wherever it certifies. Its strict-band
 * failures plus ASM_EXCISE_RINGS rings are excised; each remaining edge-connected region whose restricted map
 * certifies is a seed group on that map; the excised region and failed regions are tiled, and one regrow over
 * the whole chart merges tiles and seeds wherever their warm union certifies. Output as AsmFlatten_tile_cut
 * (piece, per-corner maps ranked by area). */
/* The tile cut's union options for this process (set once, before any cut runs): stitch-first and average-first
 * warm unions (defaults ASM_TILE_CUT_STITCH_FIRST / ASM_TILE_CUT_AVERAGE_FIRST). */
void AsmFlatten_tile_unions(int stitch_first, int average_first);
/* The local band recovery's step cap inside the tile cut for this process (0 = ASM_FLATTEN_BAND_RECOVER_MAX_STEPS);
 * default ASM_TILE_CUT_BAND_STEPS. */
void AsmFlatten_tile_band_steps(int steps);
/* band-first for this process (set once, before any flatten runs; default ASM_FLATTEN_BAND_FIRST). */
void AsmFlatten_band_first(int on);
/* the local band recovery's stall stop for this process (set once, before any flatten runs): a recovery whose loss
 * fell by less than ASM_FLATTEN_BAND_STALL_REL over the last `steps` steps stops, refused (0 = off; default
 * ASM_FLATTEN_BAND_STALL_STEPS). */
void AsmFlatten_band_stall(int steps);
/* the tile cut's polish of its kept pieces for this process (default ASM_TILE_CUT_POLISH). */
void AsmFlatten_tile_polish(int on);
/* star unions in the tile cut's regrow for this process (set once, before any cut runs; default ASM_TILE_CUT_STAR). */
void AsmFlatten_tile_star(int on);
/* the cascade's recovery seeds for this process (set once, before any flatten runs; default
 * ASM_FLATTEN_RECOVERY_SEEDS): off, AsmFlatten_chart and AsmFlatten_chart_certified are seed 0 alone. */
void AsmFlatten_recovery_seeds(int on);
/* local warm unions in the tile cut's regrow for this process (set once, before any cut runs; default
 * ASM_TILE_CUT_LOCAL_ARAP): a union first holds its largest group away from the junction and solves the rest, and falls
 * back to the global warm union when that does not certify. */
void AsmFlatten_tile_local_arap(int on);

int AsmFlatten_excise_cut(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                          const float *map, double band, int max_iters, double min_piece_area,
                          int32_t *piece, float *corner_uv, size_t *n_pieces, AsmTileProbe *st);

/* regrow: 0 none, 1 each union flattened from scratch (the full cascade), 2 warm (stitched from the two
 * certified maps, then pinned SLIM and the complete metric certificate). */
int AsmFlatten_tile_probe(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                          double band, int max_iters, size_t tile_faces, size_t min_faces, double cone_cos,
                          int regrow, AsmTileProbe *out);

/* Cut the chart's longest hole loop open to the nearest other boundary loop (the outer loop or
 * another hole) along the shortest interior edge path (3-D length; interior vertices only), so a
 * band or holed disk has one loop fewer.  Each path vertex is duplicated: the faces on the path's left
 * (by face winding) take the copy, appended after the originals.  out_faces [nf*3] and out_src
 * [2*nv] are caller-allocated; out_src[i] is the original vertex of new vertex i.  Scratch is
 * restored.  Returns 0, or -1 when the chart has no hole or no admissible path. */
int AsmFlatten_cut_hole(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                        size_t *out_nv, int32_t *out_faces, int32_t *out_src);

/* AsmFlatten_chart for a chart whose holes were cut open (a disk made of strips): the free-
 * boundary conformal map seeds it (Tutte on a circle crowds long strips), Tutte is the fallback. */
/* This thread's flattens stop after SLIM when its map leaves more than `fraction` of the chart's area outside
 * the strict band [0.75, 1.25] (0 = never): the recovery steps would not certify it (on the PHerc1218 rung
 * 92-97% of such charts ended uncertified) and the caller tile-cuts it instead. The stats say `routed`. */
void AsmFlatten_route_hopeless(double fraction);

/* 1 when the map carries the audit's chart-metric certificate (every face's singular values within
 * [0.75,1.25], positively oriented, and 95% of the area within [0.9,1.1]); the contact walk is separate. */
int AsmFlatten_map_certified(const float *xyz, const int32_t *faces, size_t nf, const float *uv);

int AsmFlatten_chart_opened(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                            double band, int max_iters, float *out_uv, AsmFlattenStats *stats);

/* Per-face singular values of an existing (uv) map against the 3-D metric.
 * sig_lo/sig_hi are [nf]; det_sign is [nf] (+1 / -1 / 0).  Any output may be
 * NULL. */
void AsmFlatten_face_singular(const float *xyz, const int32_t *faces, size_t nf,
                              const float *uv, double *sig_lo, double *sig_hi,
                              int8_t *det_sign);

/* In-process unit tests: planar grid, half cylinder, cone, holed rectangle,
 * spherical cap (must be flagged stressed), closed tetrahedron (must fail).
 * Returns 0 on success, else the failure count. */
int AsmFlatten_selftest(void);

/* Diagnostic replay of AsmFlatten_chart on one chart: topology, zero-area faces, a face-by-face
 * audit of the Tutte seed and the final outcome, printed to `log`.  Analysis only. */
#include <stdio.h>
int AsmFlatten_probe(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                     double band, int max_iters, FILE *log);

#endif
