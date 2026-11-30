#ifndef ASM_LAYER_WINDING_H
#define ASM_LAYER_WINDING_H

/* asm_layer_winding -- the stacked-layer merge certificate (assembler quality review 2026-10-06, with vesuvius-c-02).
 *
 * Two charts that relate measured one layer apart along their normals (a LAYER PAIR, stage2_layer_hits.csv) lie a
 * TURN apart along the sheet: walking the sheet from one to the other, the surface normal turns by about 2 pi. A
 * union whose seam tree joins them while the normal turns about 0 holds two stacked layers in one piece: fused wraps
 * (a Y-junction), or a duplicated surface when the two are closer than the local wrap pitch. A hairpin fold reads
 * about pi and is kept.
 *
 * The turning is the azimuth of the surface normal about the box's dominant axis direction (the smallest
 * eigenvector of sum a n n^T over every chart face; no centre, radius or pitch), lifted continuously inside each
 * chart (a simply connected chart lifts consistently even where it curls near the core) and carried across each
 * relation at its middle witness, wrapped to half a turn there so a mirrored chart cannot fake one. Measured offline
 * on the dragon band and dragon21 production (output/asm_quality_20261005/winding): trimodal at 0 / 2 pi / 4 pi with
 * chart-mean normals, 98% confirmed by the flat layout; chart means failed only at the core, which these lifts fix. */

#include "asm_types.h"
#include "../common/arena.h"
#include <stddef.h>
#include <stdint.h>

typedef struct AsmWindingCross {    /* one relation, at its middle witness */
    float lift_a, lift_b;            /* each chart's lifted normal azimuth there (rad) */
    float cross;                     /* the normal's turn from a to b across the seam, wrapped to (-pi/2, pi/2] */
    uint8_t valid;
} AsmWindingCross;

typedef struct AsmWindingPair {     /* one relate layer pair, at its middle hit */
    int32_t a, b;
    float lift_a, lift_b;            /* lifted azimuths at the hit vertex on a and the hit face's nearest vertex on b */
    float d_median;                  /* relate's layer distance (vox) */
    uint8_t valid, wall;             /* wall: d_median >= ASM_WINDING_WALL_PITCH x the pair's local pitch */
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
    double seconds;
} AsmWindingStats;

typedef struct AsmWindingVerdict {
    size_t tested;                   /* layer pairs with one chart on each side, reached through valid relations */
    size_t fused;                    /* wall pairs at |turn| < ASM_WINDING_FUSED_RAD: the union stacks two wraps */
    size_t double_surface;           /* the same below the wall gate: counted, never refused */
    size_t folds, turns;             /* |turn| about pi (kept), about 2 pi k (kept) */
    size_t cycles;                   /* relations across the merge whose loop turns by more than pi (a wrap shortcut) */
    size_t unreached;                /* crossing pairs in different components of the valid-relation graph */
    int32_t fused_a, fused_b;        /* the first fused wall pair */
    double fused_turn;
} AsmWindingVerdict;

/* Precompute the axis, the relation crossings and the layer pairs of `hits_csv` (relate's stage2_layer_hits.csv;
 * the inventory store keeps no layer tables). Charts must have their meshes. Returns 0, 1 when the file is absent,
 * -1 on error (a malformed table included). */
int AsmWinding_build(Arena_T arena, const AsmRun *run, const char *hits_csv, AsmWinding *w, AsmWindingStats *st);

/* Judge the union of the charts owned by `side_a` or `side_b` (owner[] per chart; `chart` lists them), joined by the
 * relations of the CSR rel_first/rel_list (per chart, indices into run->rels): every layer pair with one chart on
 * each side. Reads w and run only, so surveys may call it in parallel. */
int AsmWinding_union(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                     const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                     AsmWindingVerdict *v);

/* As AsmWinding_union, also writing up to `fused_cap` pairs (a, b) to fused_out[2 i], [2 i + 1]: the fused wall pairs,
 * and with `duplicates` the duplicated surfaces too; *n_out = the pairs written. */
int AsmWinding_union_fused(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                           const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                           AsmWindingVerdict *v, int32_t *fused_out, size_t fused_cap, int duplicates, size_t *n_out);

/* Audit a finished run: every layer pair inside one final piece of `run_dir` (region_pack.csv), judged over the
 * piece's passing seams (stage7_seams.csv) with the inventory's relations; one row per pair to `out_csv`
 * (pair,a,b,piece,d_median,wall,turn) and a summary on stderr. Diagnostics only. */
int AsmWinding_audit(const char *inventory_asr, const char *run_dir, const char *out_csv);

int AsmWinding_selftest(void);

#endif
