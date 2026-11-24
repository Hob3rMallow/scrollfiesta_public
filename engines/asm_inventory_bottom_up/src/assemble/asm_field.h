#ifndef ASM_FIELD_INCLUDED
#define ASM_FIELD_INCLUDED
#include "asm_types.h"
#include "asm_metric.h"
#include "asm_contacts.h"

/* Immutable original faces, metric and measured physical seam rows surrounding
 * a mutable, float64 global field. An omitted/unplaced endpoint remains in the
 * obligation table and cannot become a passing seam by disappearing. */
typedef struct AsmWitness {
    int32_t vertex[2][4];
    double coefficient[2][4];
    double weight; /* one physical arc length; each directional row gets half */
    int valid, required;
} AsmWitness;
typedef struct AsmFieldSeam {
    size_t relation, first, count;
    int32_t a, b;
    int complete, parity, source_run, required, original_cut;
} AsmFieldSeam;
typedef struct AsmSeamMeasure {
    double mass, support, rms, energy;
    size_t observations, invalid;
    int pass;
} AsmSeamMeasure;
typedef struct AsmField {
    Arena_T arena;
    const AsmRun *run;
    size_t nv, nf, charts;
    size_t *vertex_offset, *face_offset;
    float *xyz;
    int32_t *faces, *face_chart, *vertex_chart;
    int32_t *material_vertex; /* validated source-cut aliases, NULL without cuts */
    double *uv, *mass;
    double connection_metric_ratio; /* current solve policy; committed as an explicit chart flag */
    AsmMetricFace *metric;
    AsmFieldSeam *seams;
    AsmWitness *witness;
    size_t n_seams, n_witness;
    AsmContacts *contacts;
} AsmField;

/* Workers every subsequently built field may use to measure its contacts.
 * <= 1 keeps the serial walk; the measured answer is identical either way.
 * Larger requests are capped by OpenMP and the valid VESUVIUS_THREADS admission.
 * Returns the previous effective setting so a case can restore it (subject to
 * the current admission, if that budget has since changed). */
int AsmField_threads(int threads);

/* Exact required-obligation predicate used by fields and their audit. A
 * selected requirement survives historical hypothesis flags; unselected
 * vetoed hypotheses do not become requirements merely by carrying source
 * observations. */
int AsmField_relation_required(const AsmRelation *relation);
/* 1 for a recorded tear (ASM_REL_TORN) of a relation that would otherwise be
 * required. A tear is no obligation; the audit ledgers it. */
int AsmField_relation_torn(const AsmRelation *relation);

AsmField *AsmField_new(Arena_T arena, const AsmRun *run);
/* A LOCAL field: only the run's registered charts marked in member[] (NULL =
 * every one of them, i.e. AsmField_new without its contact tree).  A relation
 * with both endpoints absent is dropped; one with a single absent endpoint
 * stays an incomplete obligation, so it can neither pass nor regress.  The
 * coordinates come from `parent` (a whole field over the same run) where it
 * holds the chart, else from the chart itself; the per-face metric is
 * recomputed, which is bit-identical because it is a function of xyz alone.
 * The contact tree is NOT built: an admission transports its candidate first
 * and then calls AsmField_build_contacts, because a tree built before the
 * transport has leaves that span it (2026-09-17: 2^34 leaf pairs). */
AsmField *AsmField_new_local(Arena_T arena, const AsmRun *run, const uint8_t *member, const AsmField *parent);
/* Local committed UVs and canonical seam witnesses only. The caller must include
 * both endpoints of every touching requirement it intends to measure; an absent
 * endpoint remains an incomplete obligation, never a passing seam. All returned
 * arrays belong to arena, while run and its source geometry remain borrowed. */
AsmField *AsmField_new_local_seams(Arena_T arena, const AsmRun *run, const uint8_t *member);
/* The region pack's field (2026-10-13): uv, vertex offsets, seams and witnesses only -- what anp_pack_* and AsmField_seam
 * read -- with no xyz, faces, chart labels, mass or metric (NULL), and the full build's validity checks per chart, so it is
 * refused exactly where AsmField_new_local(arena, run, NULL, NULL) is. */
AsmField *AsmField_new_pack(Arena_T arena, const AsmRun *run);
int AsmField_build_contacts(AsmField *field);
/* (2026-10-29) The original-material vertex map AsmField_build_contacts gives the contact query (NULL without cuts),
 * allocated in the field's arena: for exact replays of a field's contacts.  0, or -1 on invalid cut evidence. */
int AsmField_contact_material(AsmField *field, int32_t **material);
/* Original-material vertex map for a repacked subset. SIZE_MAX offsets omit
 * charts; invalid cut evidence fails instead of exposing artificial borders. */
int AsmField_material_map(Arena_T arena, const AsmRun *run, const size_t *offset,
                          size_t nv, int32_t **material);
/* (2026-10-27, join_fast_v1) The same map from the listed relations only -- every intrachart cut of the charts given an
 * offset (a per-chart index of the run's cuts), each listed once -- at the subset's cost instead of the run's.  Each class
 * is rooted at its least vertex whatever the merge order, so the map equals AsmField_material_map's. */
int AsmField_material_map_rels(Arena_T arena, const AsmRun *run, const size_t *offset, size_t nv,
                               const size_t *rels, size_t n_rels, int32_t **material);
/* Commits pointers to the arena-owned global field, preserving source arrays,
 * clean UVs, chart membership, correspondence data and pose parity. */
int AsmField_commit(AsmField *field, AsmRun *run);
/* Source-order full-field checkpoint and exact independent readback. Original
 * winding is retained on disk; source vertex IDs and parity are explicit. */
int AsmField_write(const AsmField *field, const char *out_dir);
/* Export committed chart coordinates directly, without a repair field, metric,
 * mass, seam witnesses or contact tree. Same source-order bytes and sidecars. */
int AsmField_write_run(const AsmRun *run, const char *out_dir);
int AsmField_verify(const AsmField *field, const char *out_dir);
void AsmField_face(const AsmField *field, size_t face, const double *uv,
                    double j[4], double *lo, double *hi, double *det);
void AsmField_seam(const AsmField *field, size_t seam, const double *uv, AsmSeamMeasure *out);
/* Read-only complete seam certificates, indexed by original relation.
 * Uses the same source quadrature, cut validation and residuals as the full
 * audit, without constructing face metrics or a material-contact tree.
 * out must hold run->n_rels entries; non-obligations remain unresolved. */
int AsmField_measure_source_seams(const AsmRun *run, AsmSeamMeasure *out);
/* The same certificate with at most two charts and their source boundary
 * loops resident. Geometry returned by reader belongs to the supplied arena.
 * present replaces pointer-based registration for a metadata-only run; NULL
 * uses AsmChart_registered. Intra-chart cuts (including torn cuts) reconstruct
 * the original material boundary before ordinary seam quadrature. */
typedef int (*AsmFieldChartReader)(void *context,size_t chart,Arena_T arena,AsmChart *out);
int AsmField_measure_source_seams_reader(const AsmRun *run,const uint8_t *present,
    AsmFieldChartReader reader,void *context,AsmSeamMeasure *out);
/* Measure only relations selected by measure[]. Unselected rows stay zero;
 * charts with no selected seam are not read. Callers must validate those
 * charts separately (the reference pack checks every kept original face).
 * All source cuts still participate in material-boundary reconstruction. */
int AsmField_measure_source_seams_subset(const AsmRun *run,const uint8_t *present,const uint8_t *measure,
    AsmFieldChartReader reader,void *context,AsmSeamMeasure *out);
void AsmField_residual(const AsmWitness *w, int direction, const double *uv, double r[2]);
int AsmField_selftest(void);
#endif
