#ifndef ASM_RELATE_INCLUDED
#define ASM_RELATE_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "asm_types.h"

/* ============================================================================
 * asm_relate.h -- relations between charts.
 *
 * SEAM JOINS: boundary vertices of charts in adjacent cubes that are mutual
 * nearest neighbours across the trim gap (<= ASM_SEAM_MAX_VOX), with
 * agreeing normals (absolute value: per-cube orientation is independent, the
 * sign becomes the relation's PARITY), a tangential displacement (the
 * TANGENCY gate: a pair that meets along the normal is two wraps touching),
 * and enough matched length.  Each accepted chart pair gets one rigid 2-D
 * transform fitted on source-transported correspondences in both trim
 * directions. Pairwise gates compare physical midpoints, with one vote
 * per original observation. The fit is checked for isometry and
 * unimodality (a sheet switch inside a seam is bimodal), with information
 * weights from the residual.
 *
 * LAYER NEIGHBOURS: rays along +/- the vertex normal from a sample of each
 * chart's vertices; the first other-chart surface hit gives the local layer
 * distance and the layer-neighbour pair (negative evidence, and the ruler
 * used wherever a pitch constant would otherwise appear).
 * ==========================================================================*/

#define ASM_RELATE_HIST 16

enum { ASM_SPAN_LEGACY = 0, ASM_SPAN_SOURCE_CANONICAL_V1 = 1 };

typedef struct AsmRelateOpts {
    double cube_size;         /* pile cube edge, vox (128) */
    double seam_max_vox;      /* mutual-nearest pair gate */
    double seam_band_vox;     /* boundary vertices this close to the neighbour's box are candidates */
    double seam_min_len;      /* matched seam length gate, vox */
    double normal_dot_min;    /* |n_a . n_b| >= this */
    double tangency_max_vox;  /* per-pair median |d . n| <= this */
    double iso_tol;           /* isometry check tolerance (fraction) */
    double seam_noise_vox;    /* position noise budget of one correspondence (ASM_SEAM_NOISE_VOX) */
    double layer_probe_vox;   /* ray reach along the normal */
    int    layer_samples;     /* vertices sampled per chart for the probes */
    const char *diag_csv;     /* optional per-chart-pair gate dump */
    /* opt-in (2026-10-12): the pair gate per seam from that seam's own gaps -- candidates up to seam_cap_vox,
     * then each chart pair keeps its pairs within max(seam_max_vox, median + seam_adaptive_mad * 1.4826 * MAD);
     * the gate then follows the pile's boundary sampling (PHerc0139's coarse pile reaches 6 vox, 1218's
     * fine one stays under 3.5) instead of one constant */
    int    seam_adaptive;
    double seam_cap_vox;
    double seam_adaptive_mad;
    /* the bridge premium (2026-10-12 A/B keys; defaults are the constants): the unimodality the first join between
     * two otherwise disconnected blocks must reach (ASM_SEAM_BRIDGE_UNIMODAL; 0 = off), whether only a cut edge of
     * the whole accepted graph is load-bearing (ASM_SEAM_BRIDGE_CORROBORATED), and the block area below which a
     * seam attaches a leaf and keeps the ordinary bar (ASM_SEAM_BRIDGE_LEAF_AREA; 0 = off) */
    double bridge_unimodal;
    int    bridge_corroborated;
    double bridge_leaf_area;
    /* Opt-in model 1: complete unordered spans when n<=23, otherwise
     * canonical correspondence order and immutable source-pair seed. Model 0
     * preserves legacy samples. IDs index current charts, are unique and >=0;
     * they must bind immutable source identity, not current compact IDs.
     * The array is borrowed for the call. Vertex identities/order within each
     * source chart must remain unchanged. No relation thresholds are changed.
     * Callers must retain these options when re-gating the same relations;
     * AsmRelate_regate_reconstructed remains a legacy-default wrapper. */
    int span_sampling_model;
    const int64_t *span_source_ids;
    size_t span_source_count;
    /* (2026-11-25) crack seams across a cube face (ASM_REL_CRACK): pairs past seam_max_vox up to crack_max_vox (0 = off;
     * ASM_SEAM_CRACK_MAX_VOX, VESUVIUS_RELATE_CRACK=0 off) whose offset along the normal is at most crack_normal_frac of the
     * gap and at most tangency_max_vox */
    double crack_max_vox, crack_normal_frac;
} AsmRelateOpts;

typedef struct AsmRelateStats {
    size_t cube_pairs;
    size_t incube_candidates; /* ar_seam_self: mutual-nearest pairs between different charts of one cube */
    size_t incube_accepted;   /* accepted relations between two charts of one cube */
    size_t candidates;        /* mutual-nearest pairs passing distance + normal */
    size_t chart_pairs;       /* distinct chart pairs with >= 3 candidates */
    size_t rej_len, rej_tangency, rej_iso, rej_unimodal, rej_fit;
    size_t wrap_on_iso;       /* isometry-rejected pairs the unimodality gate ALSO rejects (ASM_WRAP_MEASURE_WEAK) */
    size_t wrap_anchors;      /* ASM_REL_CROSSWRAP relations still handed to placement as anchors (ASM_WRAP_VETO_ANCHOR 0) */
    size_t weak_kept, short_kept;            /* gate-rejected relations kept as placement evidence (WEAK / SHORT) */
    size_t bridge_demoted;                   /* load-bearing seams demoted by the bridge premium */
    size_t bridge_corroborated;              /* marginal bridges spared because another seam joins the same two blocks (ASM_SEAM_BRIDGE_CORROBORATED) */
    size_t bridge_leaves;                    /* marginal bridges spared because one block is below ASM_SEAM_BRIDGE_LEAF_AREA */
    size_t contact_ledgered;                 /* tangency rejections kept as ASM_REL_CONTACT ledger rows (ASM_RELATE_LEDGER_CONTACT) */
    size_t short_rej_corr, short_rej_rms;    /* short seams not kept: too few correspondences / rigid rms over the limit */
    size_t accepted;
    size_t corr_total;
    size_t parity_flipped;    /* accepted relations with opposite orientation */
    double rms_p50, rms_p95;
    double iso_disc_sum;       /* sum of per-pair median relative seam discrepancy */
    size_t iso_disc_n;
    size_t layer_hits;
    size_t layer_hist[ASM_RELATE_HIST];  /* hits per 2-vox bin of probe distance */
    size_t gap_hist[ASM_RELATE_HIST];    /* mutual-nearest seam pairs per 1-vox bin of 3-D distance (all, ungated) */
    size_t gap_pairs;
    size_t adaptive_beyond, adaptive_dropped;   /* seam_adaptive: pairs kept beyond seam_max_vox / dropped by a seam's gate */
    size_t layer_pairs;
    size_t charts_with_layer;
    double layer_d_global;
    double seam_sec, layer_sec;
    /* (2026-11-25) crack seams: candidate pairs, chart pairs with >= 3 of them, chart pairs skipped because they hold an
     * exact seam, relations kept (ASM_REL_CRACK | ASM_REL_WEAK) */
    size_t crack_candidates, crack_pairs, crack_skipped_exact, crack_kept;
} AsmRelateStats;

void AsmRelate_default_opts(AsmRelateOpts *o);

/* Fills run->rels / run->corr / run->layers / run->chart_layer_d.  Charts
 * must be loaded (stage 1).  Parallel over cube pairs with `threads`. */
int AsmRelate_run(AsmRun *run, const AsmRelateOpts *opts, int threads,
                  AsmRelateStats *stats);

/* 2-D rigid fit b -> a on paired points (qa, qb are [n*2]), weighted by w
 * (NULL = 1).  Returns theta, t and the rms; 0 on success. */
int AsmRelate_rigid_fit(const double *qa, const double *qb, const double *w, size_t n,
                        double *theta, double *tx, double *ty, double *rms);

int AsmRelate_selftest(void);

/* Relate's own seam gates re-applied to an existing relation's correspondences: ar_group_relation's sequence
 * (seam length with the SHORT exception, untransported rigid rms, isometry median, unimodality against the
 * raw boundary fit) with its constants, seed and arithmetic order.  verdict: 0 rejected, 1 accepted, 2 weak
 * (crosswrap says whether the unimodality gate fired), 3 short.  Returns -1 for a relation it cannot test
 * (bad indices, missing geometry, or stored with a >= b). */
typedef struct AsmRelateGate {
    int verdict, crosswrap, iso_weak, short_seam, transported;
    size_t n, iso_tried, uni_checked;
    double seam_len, raw_rms, iso_disc, unimodal;
} AsmRelateGate;
int AsmRelate_gate_relation(Arena_T scratch, const AsmRun *run, const AsmRelation *r, const AsmRelateOpts *o,
                            AsmRelateGate *g);

/* The chart pairs relate measured and rejected outright (its diagnostic table stage2_pairs.csv, rows with kept
 * 0): sorted unique keys (min << 32 | max).  These never reach run->rels.  Returns 0, 1 when the file is
 * absent, -1 when it is not relate's table. */
int AsmRelate_read_rejected(Arena_T arena, const char *path, int64_t **keys, size_t *n);

typedef struct AsmRegateStats {
    size_t reconstructed;       /* reconstructed source hypotheses judged */
    size_t relate_rejected;     /* withdrawn: relate measured the pair and rejected it */
    size_t gate_rejected;       /* withdrawn: relate's rigid / length gates fail on the relation's own samples */
    size_t crosswrap;           /* vetoed: the unimodality gate fired */
    size_t iso_weak, short_kept, accepted, untestable;   /* kept as they were */
    size_t required_cleared;    /* of the withdrawn and vetoed, those that carried ASM_CONT_REQUIRED */
} AsmRegateStats;
/* Every reconstructed source hypothesis (ASM_CONT_RECONSTRUCTED with ASM_CONT_SOURCE, not dropped, contact or
 * torn) gets relate's verdict: a pair in `rejected` (NULL = no ledger) or failing the rigid / length gates is
 * withdrawn (ASM_CONT_SOURCE and ASM_CONT_REQUIRED cleared, ASM_REL_RECON_GATED set); a unimodality failure
 * sets ASM_REL_CROSSWRAP | ASM_REL_RECON_GATED and clears ASM_CONT_REQUIRED.  One row per judged relation to
 * `csv` when it is not NULL. */
int AsmRelate_regate_reconstructed(Arena_T scratch, AsmRun *run, const int64_t *rejected, size_t n_rejected,
                                   FILE *csv, AsmRegateStats *st);

#endif
