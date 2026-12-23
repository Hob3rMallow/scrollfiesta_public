#ifndef ASM_LAYER_WINDING_H
#define ASM_LAYER_WINDING_H

/* asm_layer_winding -- the stacked-layer merge certificate (assembler quality review 2026-10-06, with vesuvius-c-02).
 *
 * Two charts that relate measured one layer apart along their normals (a LAYER PAIR, stage2_layer_hits.csv) lie a
 * TURN apart along the sheet: walking the sheet from one to the other, the surface normal turns by about 2 pi. A
 * union whose seam tree joins them while the normal turns about 0 holds two stacked layers in one piece: fused wraps
 * (a Y-junction), or a duplicated surface when the two are closer than the local wrap pitch. A hairpin fold reads
 * about pi and is kept. Opposite hairpins can cancel their net turn. A second
 * crossing may be certified as such a double fold only with an observed first
 * crossing on that same ray and source paths forced through its chart.
 *
 * The turning is the azimuth of the surface normal about the box's dominant axis direction (the smallest
 * eigenvector of sum a n n^T over every chart face; no centre, radius or pitch), lifted continuously inside each
 * chart (a simply connected chart lifts consistently even where it curls near the core) and carried across each
 * relation at an observed witness, wrapped to half a turn there so a mirrored chart cannot fake one. An axial
 * middle witness is replaced only when the seam has consistent directly observed support elsewhere. Inherited
 * values inside an axial patch are not seam observations. Existing serialized caches must be rebuilt to gain this
 * correction; loading an old cache does not recompute its measurements. Measured offline
 * on the dragon band and dragon21 production (output/asm_quality_20261005/winding): trimodal at 0 / 2 pi / 4 pi with
 * chart-mean normals, 98% confirmed by the flat layout; chart means failed only at the core, which these lifts fix. */

#include "asm_types.h"
#include "../common/arena.h"
#include <stddef.h>
#include <stdint.h>

typedef struct AsmWindingCross {    /* one relation, at its middle or recovered observed witness */
    float lift_a, lift_b;            /* each chart's lifted normal azimuth there (rad) */
    float cross;                     /* the normal's turn from a to b across the seam, wrapped to (-pi/2, pi/2] */
    uint8_t valid;
} AsmWindingCross;

/* Diagnostic bounds over every directly observed vertex and face normal of
 * a source chart. These are never serialized in an existing winding cache. */
typedef struct AsmWindingChartSpan {float lower,upper;uint8_t valid;} AsmWindingChartSpan;

typedef struct AsmWindingPair {     /* one relate layer pair, at its middle hit */
    int32_t a, b;
    float lift_a, lift_b;            /* lifted azimuths at the hit vertex on a and the hit face's nearest vertex on b */
    float d_median;                  /* relate's layer distance (vox) */
    uint8_t valid, wall;             /* wall: d_median >= ASM_WINDING_WALL_PITCH x the pair's local pitch */
    int32_t via;                     /* first crossing on this second crossing's exact source ray, or -1 */
    float lift_via;                  /* lifted normal at that intermediate hit */
    uint8_t via_valid;               /* measured witness; never inferred from spacing alone */
} AsmWindingPair;

typedef struct AsmWinding {
    double axis[3], e1[3], e2[3];
    size_t n_charts, n_rels, n_pairs;
    AsmWindingCross *cross;          /* [n_rels] */
    AsmWindingPair *pair;            /* [n_pairs] */
    size_t *pair_first, *pair_list;  /* per chart, the pairs touching it: [n_charts + 1], [2 n_pairs] */
} AsmWinding;

typedef struct AsmWindingStats {
    size_t hits, hits_bad, pairs, pairs_valid, pairs_wall, rels_valid, charts_lifted;
    size_t fold_witnesses;
    double seconds;
} AsmWindingStats;

typedef struct AsmWindingVerdict {
    size_t tested;                   /* layer pairs with one chart on each side, reached through valid relations */
    size_t fused;                    /* wall pairs at |turn| < ASM_WINDING_FUSED_RAD: the union stacks two wraps */
    size_t double_surface;           /* the same below the wall gate; a conflict when duplicate ejection is enabled */
    size_t folds, turns;             /* |turn| about pi (kept), about 2 pi k (kept) */
    size_t cancelled_folds;          /* low net turn resolved by an observed double fold and mandatory source path */
    size_t cycles;                   /* relations across the merge whose loop turns by more than pi (a wrap shortcut) */
    size_t unreached;                /* crossing pairs in different components of the valid-relation graph */
    int32_t fused_a, fused_b;        /* the first fused wall pair */
    double fused_turn;
} AsmWindingVerdict;

/* Precompute the axis, the relation crossings and the layer pairs of `hits_csv` (relate's stage2_layer_hits.csv;
 * the inventory store keeps no layer tables). Charts must have their meshes. Returns 0, 1 when the file is absent,
 * -1 on error (a malformed table included). */
int AsmWinding_build(Arena_T arena, const AsmRun *run, const char *hits_csv, AsmWinding *w, AsmWindingStats *st);
/* Same certificate with bounded geometry access. The callback returns chart
 * arrays in the supplied per-call arena and must be safe on concurrent calls. */
typedef int (*AsmWindingChartReader)(void *context,size_t chart,Arena_T arena,AsmChart *out);
int AsmWinding_build_reader(Arena_T arena,const AsmRun *run,const char *hits_csv,AsmWinding *w,AsmWindingStats *st,
                            AsmWindingChartReader reader,void *context);

/* (2026-11-05, vesuvius-c-4c; vesuvius-c-61's worker finding: a bottom-up resumed from its stopped checkpoint judged its
 * unions WITHOUT the stacked-layer certificate, the checkpoint's folder holding no stage2_layer_hits.csv.)
 * The layer hits of a case whose input is `input` (an inventory, a proposal, a hierarchy checkpoint, or any file of a
 * work folder): stage2_layer_hits.csv beside it, else the RECORD stage2_layer_hits.path beside it -- the hits' absolute
 * path and byte size, written by every case that judges unions into its output folder, so its pre-join and stopped
 * checkpoints and any chain of resumes find them. 0 = found (path filled; a recorded file must still have its size),
 * 1 = recorded as run without them, -1 = none. */
int AsmWinding_hits_resolve(const char *input, char *path, size_t cap);
/* <dir>/stage2_layer_hits.path: the absolute path and byte size of `hits`, or "off" when hits is NULL. 0 = written. */
int AsmWinding_hits_record(const char *dir, const char *hits);
/* Whether a case that judges unions may run without the hits: only under VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS=1 (the
 * layer assembly's experiment override since 2026-10-29). Prints the refusal, or the warning, naming `who`. */
int AsmWinding_hits_missing_allowed(const char *who, const char *where);

/* Re-measure all seam crossings in an existing certificate's exact global
 * frame. Layer-pair witnesses and wall classes are borrowed unchanged from
 * source; only crossings are allocated in arena. No serialized file changes.
 * Transactional: source and out stay unchanged on a failed source read. */
int AsmWinding_remeasure_crosses(Arena_T arena,const AsmRun *run,const AsmWinding *source,
                                AsmWindingChartReader reader,void *context,AsmWinding *out,
                                AsmWindingStats *stats);
int AsmWinding_measure_chart_spans(Arena_T arena,const AsmRun *run,const AsmWinding *source,
    const uint8_t *selected,AsmWindingChartReader reader,void *context,AsmWindingChartSpan **out);

/* Restrict a complete certificate to an unchanged chart subset. `global` maps
 * each local chart to its source chart; subset relations must retain source
 * order and correspondences. Preserve the global axis, lifts and wall classes
 * (the latter depend on neighbours outside the subset). No geometry is read. */
int AsmWinding_subset(Arena_T arena,const AsmWinding *source,const AsmRun *whole,
                      const AsmRun *part,const size_t *global,AsmWinding *out);

/* Judge the union of the charts owned by `side_a` or `side_b` (owner[] per chart; `chart` lists them), joined by the
 * relations of the CSR rel_first/rel_list (per chart, indices into run->rels): every layer pair with one chart on
 * each side. Reads w and run only, so surveys may call it in parallel. */
int AsmWinding_union(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                     const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                     AsmWindingVerdict *v);
/* As AsmWinding_union with the caller's chart-position scratch pos[run->n_charts]: SIZE_MAX at every chart on entry,
 * and again on return.  The same verdict, without the per-call O(charts) initialization (2026-10-27). */
int AsmWinding_union_pos(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                         const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                         size_t *pos, AsmWindingVerdict *v);
/* Experimental connected fold-band separator; read-only until the real-volume
 * geometry and shortcut controls qualify it. consensus selects the L1 frame. */
int AsmWinding_union_fold_band(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,AsmWindingVerdict *v,int consensus);
/* Experimental opposite-normal seam separator, including cases where the
 * retained negative ray has no intermediate crossing. Read-only diagnostic. */
int AsmWinding_union_barrier(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,AsmWindingVerdict *v,int consensus);
/* Stronger diagnostic: every source path must traverse a whole chart whose
 * directly measured vertex/face normal bounds point the other way. */
int AsmWinding_union_chart_barrier(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,
    const AsmWindingChartSpan *spans,AsmWindingVerdict *v);

/* Experimental winding-only audit: exact support-weighted integer consensus
 * over the complete supplied chart graph, independent of ownership partition.
 * Not used by the production admission policy. */
int AsmWinding_union_consensus(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,AsmWindingVerdict *v);

/* As AsmWinding_union, writing one row per judged layer pair to `trace` (pair,a,b,side_b,d_median,wall,turn,cancelled,via;
 * the rows AsmWinding_audit writes).  Diagnostics. */
#include <stdio.h>
int AsmWinding_union_trace(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                           const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                           AsmWindingVerdict *v, FILE *trace);

/* As AsmWinding_union, also writing up to `fused_cap` pairs (a, b) to fused_out[2 i], [2 i + 1]: the fused wall pairs,
 * and with `duplicates` the duplicated surfaces too; *n_out = the pairs written. */
int AsmWinding_union_fused(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                           const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                           AsmWindingVerdict *v, int32_t *fused_out, size_t fused_cap, int duplicates, size_t *n_out);

/* (2026-10-30) As AsmWinding_union_fused with the caller's chart-position scratch pos[run->n_charts] (as
 * AsmWinding_union_pos): judging every group of a run pays per group, not per run.  Fused wall pairs only. */
int AsmWinding_union_fused_pos(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                               const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                               size_t *pos, AsmWindingVerdict *v, int32_t *fused_out, size_t fused_cap, size_t *n_out);

/* Audit a finished run: every layer pair inside one final piece of `run_dir` (region_pack.csv), judged over the
 * piece's passing seams (stage7_seams.csv) with the inventory's relations; one row per pair to `out_csv`
 * (pair,a,b,piece,d_median,wall,turn,cancelled_fold,via) and a summary on stderr. Diagnostics only. */
int AsmWinding_audit(const char *inventory_asr, const char *run_dir, const char *out_csv);

int AsmWinding_selftest(void);

#endif
