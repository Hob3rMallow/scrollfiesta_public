#ifndef ASM_BOUNDARY_INCLUDED
#define ASM_BOUNDARY_INCLUDED
#include "asm_types.h"

typedef struct AsmBoundaryStats {
    size_t runs, supported_runs, ordered_samples, short_run_samples, duplicate_samples;
    double support_length;
} AsmBoundaryStats;

/* Reorder one relation's original correspondences by the actual mesh boundary
 * walks on BOTH charts. No UVs or chart IDs influence the walks. Scratch is
 * self-restoring and bounded by the two incident charts and the sample count.
 * Returns -1 on invalid/nonmanifold topology or conflicting vertex matches;
 * the correspondence array is then unchanged. Exact duplicate observations
 * are retained with run=-1 so they cannot supply additional votes.
 *
 * A complete run needs the declared minimum sample count and source arc length.
 * If one exists, every other unique valid observation remains in its own run,
 * including short runs and isolated points; ordering must not erase a difficult
 * residual. If no complete run exists, all runs remain unresolved (-1).
 * Only correspondence order and run labels change. Source geometry, UVs,
 * physical trim offsets and valid bits are preserved exactly. */
int AsmBoundary_order(Arena_T arena, const AsmChart *a, const AsmChart *b,
                      AsmCorr *samples, size_t count, AsmBoundaryStats *stats);
/* The same ordering with the run limits scaled to the two charts' mean
 * boundary edge e: links up to max(ASM_CONT_RUN_MAX_STEP,
 * ASM_CONT_RUN_STEP_EDGES e) of arc, arc agreement within
 * max(ASM_CONT_RUN_MAX_LENGTH_ERROR, ASM_CONT_RUN_ERROR_EDGES e). On fine
 * meshes (small e) it is exactly AsmBoundary_order. */
int AsmBoundary_order_scaled(Arena_T arena, const AsmChart *a, const AsmChart *b,
                             AsmCorr *samples, size_t count, AsmBoundaryStats *stats);
typedef struct AsmRecertStats { size_t tested, gained, unswitched; } AsmRecertStats;
/* Source re-certification (assembler quality review 2026-10-05). The
 * inventory's run test used absolute limits tuned on fine meshes; on coarse
 * chart stores consecutive witnesses differ by about one boundary edge, so a
 * relate-accepted join loses its source run, is never required, and the
 * bottom-up leaves it as a slit inside a piece. Re-test every relation that
 * has no source run, at least ASM_CONT_RUN_MIN_SAMPLES witnesses and no
 * DROPPED / CONTACT / WEAK / SHORT / CROSSWRAP / TORN flag, with the scaled
 * order. A supported run sets ASM_CONT_SOURCE and stores the reordered
 * witnesses. A SWITCHED flag is cleared when the robust pose solve did not
 * cause it (robust_w >= switch_off), so the seam becomes a required join.
 * Pose-solve outliers and witnesses without a run stay exactly as they were. */
int AsmBoundary_recertify_sources(Arena_T arena, AsmRun *run, double switch_off, AsmRecertStats *st);
/* Same transaction with chart-addressable geometry. A reader retains at
 * least its last two distinct charts until the next read; metadata/witnesses
 * still belong to run. This lets a large inventory keep geometry on disk. */
typedef int (*AsmBoundaryChartReader)(void *context,size_t chart,const AsmChart **out);
int AsmBoundary_recertify_sources_reader(Arena_T arena, AsmRun *run, double switch_off, AsmRecertStats *st,
                                         AsmBoundaryChartReader reader,void *context);
int AsmBoundary_selftest(void);
/* Physical quadrature on the same original boundary walks. Isolated unique
 * observations retain the mean of their two original boundary Voronoi cells.
 * No UV distances, uniform point counts, or doubled directional mass. Invalid
 * or non-unique observations return -1; they remain unresolved obligations. */
int AsmBoundary_weights(Arena_T arena, const AsmChart *a, const AsmChart *b,
                        const AsmCorr *samples, size_t count, double *weights);
/* A chart's original boundary loops, independent of any seam: built once per
 * chart (in `arena`, which must outlive its use) and shared by every seam of
 * that chart. Never NULL; an ill-formed chart gives loops that fail every
 * seam exactly as AsmBoundary_weights would. */
typedef struct AsmBoundaryLoops AsmBoundaryLoops;
AsmBoundaryLoops *AsmBoundary_loops(Arena_T arena, const AsmChart *c);
/* AsmBoundary_weights with both charts' loops already built: identical results. */
int AsmBoundary_weights_loops(Arena_T arena, const AsmChart *a, const AsmBoundaryLoops *la,
                              const AsmChart *b, const AsmBoundaryLoops *lb,
                              const AsmCorr *samples, size_t count, double *weights);
#endif
