#ifndef ASM_CONTACTS_INCLUDED
#define ASM_CONTACTS_INCLUDED
#include "../common/arena.h"
#include <stddef.h>
#include <stdint.h>

/* Complete triangle-domain query. No raster cells, chart-size filters,
 * same-chart exclusions or pair-count truncation. Refit retains the tree's
 * topology but recomputes every box from the actual trial coordinates. */
typedef struct AsmContacts AsmContacts;
/* Fixed material policy shared by fields, workers and audits. An overlap
 * is tolerated only while every point is within half this width of an
 * original material boundary. Internal triangulation edges do not count. */
double AsmContacts_material_tolerance(void);
const char *AsmContacts_material_policy(void);
/* leaf_pairs = leaf-leaf node pairs the walk visited; complete = 0 when the
 * walk stopped at its budget (then pairs/area are NOT an answer) or when a
 * pair's material-boundary test could not finish (unmeasured > 0: that pair's
 * overlap is UNMEASURED, not zero, and pairs/area are a lower bound). */
typedef struct AsmContactStats { size_t pairs; double area; size_t leaf_pairs; int complete; size_t unmeasured; } AsmContactStats;
typedef void (*AsmContactVisit)(void *context, size_t a, size_t b, double area);
/* The first unmeasured pairs of the last walk (faces a, b interleaved), at most cap pairs; returns the count copied. */
size_t AsmContacts_unmeasured_sample(const AsmContacts *query, size_t *ab, size_t cap);
AsmContacts *AsmContacts_new(Arena_T arena, size_t nv, const int32_t *faces,
                             size_t nf, const double *uv, double tolerance);
/* Repartition after a large placement change, reusing the allocated storage.
 * This changes search order only; all faces and query masks are retained. */
int AsmContacts_rebuild(AsmContacts *query, const double *uv);
/* As AsmContacts_new, with the worker count set BEFORE the first build so
 * that build runs in parallel (the tree is identical to the serial one). */
AsmContacts *AsmContacts_new_threads(Arena_T arena, size_t nv, const int32_t *faces,
                                     size_t nf, const double *uv, double tolerance, int threads);
/* UV aliases of validated source cuts retain their original material
 * adjacency. material_vertex is an idempotent map into [0,nv), or NULL.
 * Collision geometry still uses every actual UV vertex and original face. */
AsmContacts *AsmContacts_new_source(Arena_T arena, size_t nv, const int32_t *faces,
                                    size_t nf, const double *uv, double tolerance, int threads,
                                    const int32_t *material_vertex);
/* Complete, independently authenticated original-material topology for a
 * represented spatial partition. component[nf] uses dense labels [0,components).
 * boundary_halfedge[boundaries] lists every true boundary segment, strictly
 * increasing, as 3*face+corner. An artificial source cut contributes no boundary
 * on either bank, including when those banks have different subdivisions.
 * The caller must validate complete original boundaries, material components,
 * manifold incidences and source-cut evidence before constructing this input.
 * Shape checks here cannot authenticate those physical claims. Components
 * select boundary-distance sets only; they never exclude contact pairs.
 * The constructor copies this metadata; faces and UVs retain the usual borrowed
 * lifetime. A component without a physical boundary receives no band exemption.
 * This does not by itself qualify an approximate spatial field or admit a join. */
typedef struct AsmContactTopology {
    const int32_t *component;size_t components;
    const size_t *boundary_halfedge;size_t boundaries;
} AsmContactTopology;
AsmContacts *AsmContacts_new_explicit(Arena_T arena,size_t nv,const int32_t *faces,
    size_t nf,const double *uv,double tolerance,int threads,const AsmContactTopology *topology);
/* (2026-12-26) A part of a mesh, with what its faces are in the WHOLE mesh: each face's component (dense labels), which
 * components are strict (no boundary, or an edge of three faces or of two that run the same way), the whole mesh's boundary
 * edges among these faces (their vertices and face), and the whole mesh's face count (the walk's budget).  A part that holds
 * every face within half the tolerance of an overlap answers for it as the whole mesh does (asm_contacts_part.inc). */
typedef struct AsmContactPart {
    const int32_t *component;size_t components;const uint8_t *strict;
    const int32_t *edge_vertex;const size_t *edge_face;size_t edges,whole_faces;
} AsmContactPart;
AsmContacts *AsmContacts_new_part(Arena_T arena,size_t nv,const int32_t *faces,size_t nf,const double *uv,double tolerance,
    int threads,const AsmContactPart *part);
int AsmContacts_part_selftest(void);
/* (2026-12-26) VESUVIUS_BAND_BOX=1 (default off, the rule of record): a witness of a contact must also lie in the box of the
 * piece of overlap it came from.  The half-plane test alone, loosened by the rounding allowance, accepts points far beyond the
 * tip of a needle-thin piece, and which needles the subtraction leaves hangs on the order of the boundary edges: a rare false
 * contact.  Sets it (on 0 or 1) and returns what it was. */
int AsmContacts_band_box(int on);
/* Returns 0 with the complete answer, -1 on a non-finite input, or -2 when the
 * walk exceeded its leaf-pair budget (out->complete = 0, out->leaf_pairs = the
 * count at the stop): a field whose leaves overlap that much is a stack or a
 * tree built for other coordinates, and no caller may read pairs/area then. */
int AsmContacts_measure(AsmContacts *query, const double *uv, double *gradient,
                        AsmContactVisit visit, void *context, AsmContactStats *out);
/* Same material contacts/callbacks, plus a continuous full-intersection-area
 * objective and its gradient, accumulated in the same walk. Allowed boundary
 * pairs contribute to this soft objective, never to the contact certificate.
 * Dropping them from the derivative erases the force on fine-mesh boundaries.
 * Optimization uses this API; final acceptance still uses out->pairs. */
int AsmContacts_objective(AsmContacts *query,const double *uv,double *gradient,
    AsmContactVisit visit,void *context,AsmContactStats *out,double *raw_area);
/* Weight only the soft area/gradient; the complete material statistics and
 * visit callback remain unfiltered. Called in serial reduction order, even
 * for tolerated boundary overlap. A weight must be finite and nonnegative.
 * A collecting callback may return zero while observing every raw area. */
typedef double (*AsmContactWeight)(void *context,size_t a,size_t b,double raw_area);
int AsmContacts_weighted_objective(AsmContacts *query,const double *uv,double *gradient,
    AsmContactVisit visit,void *context,AsmContactWeight weight,void *weight_context,
    AsmContactStats *out,double *raw_area);
/* WALK BUDGET (ASM_CONTACT_MAX_LEAF_PAIRS_PER_LEAF x leaves, capped at
 * ASM_CONTACT_MAX_LEAF_PAIRS, set at every rebuild).  The serial walk, the
 * threaded enumeration and the touching walk count the same leaf-pair sequence,
 * so they stop at the same pair whatever the thread count.  An explicit budget
 * overrides the default until the query is destroyed; 0 = unbounded. */
void AsmContacts_leaf_pair_budget(AsmContacts *query, size_t budget);
/* Bring every box up to date for `uv` (the full refit, ignoring any active
 * mask).  0 on success, -1 on a non-finite coordinate. */
int AsmContacts_refit(AsmContacts *query, const double *uv);
/* Refit only leaves containing changed faces and their ancestors. Every face
 * incident to a changed vertex must be marked; all other coordinates must
 * match the last successful refit. The mask is not retained and does not
 * filter subsequent probes. NULL requests a full refit. */
int AsmContacts_refit_changed(AsmContacts *query,const double *uv,const uint8_t *changed_faces);
/* EXTERNAL TRIANGLES against this tree: `tri` holds n_ext triangles of 6
 * doubles (u,v per corner) in the tree's own frame, and every face not marked
 * in exclude_face[nf] (NULL = none) is tested against each of them with the
 * same positive-area predicate as a measure.  This is how a LOCAL field checks
 * its candidate against the placed material that its own field leaves out; the
 * active mask and the frame labels are not consulted, because an external
 * triangle belongs to no chart of this tree.  `visit` receives (context,
 * external index, tree face, area).  0, -1, or -2 over the walk budget. */
int AsmContacts_probe(AsmContacts *query, const double *uv, size_t n_ext, const double *tri,
                      const uint8_t *exclude_face, AsmContactVisit visit, void *context, AsmContactStats *out);
/* Reuse the boxes and borrowed UVs from the last successful refit/probe.
 * The caller must keep those UVs byte-unchanged between queries. This is for
 * repeated candidate checks against an immutable incumbent, not moved fields. */
/* Optional branch pruning for repeated prepared probes. The borrowed mask
 * must stay byte-identical until cleared with NULL or another refit. */
void AsmContacts_prepare_exclusion(AsmContacts *query,const uint8_t *exclude_face);
int AsmContacts_probe_prepared(AsmContacts *query, size_t n_ext, const double *tri,
                               const uint8_t *exclude_face, AsmContactVisit visit, void *context, AsmContactStats *out);
/* Mesh-aware external queries preserve the source patch's original boundary,
 * including edges outside the selected faces. source_face maps each external
 * index to a source face (NULL = identity). Callbacks retain external indices.
 * Only the source boundary index is refitted; a prepared incumbent's UVs and
 * triangle boxes stay unchanged. A query cannot probe itself at different UVs.
 * Raw triangle probes above treat each external triangle as isolated material;
 * use these mesh variants for repair, admission and material audits. */
int AsmContacts_probe_mesh(AsmContacts *query,const double *uv,AsmContacts *source,const double *source_uv,
    size_t n_ext,const size_t *source_face,const uint8_t *exclude_face,AsmContactVisit visit,void *context,AsmContactStats *out);
int AsmContacts_probe_mesh_prepared(AsmContacts *query,AsmContacts *source,const double *source_uv,
    size_t n_ext,const size_t *source_face,const uint8_t *exclude_face,AsmContactVisit visit,void *context,AsmContactStats *out);
size_t AsmContacts_budget(const AsmContacts *query);
size_t AsmContacts_leaves(const AsmContacts *query);
/* Initializer-only complete SAT query, including borders within 1e-10 voxels.
 * This supplies contact regions for temporary chart translations. It does
 * not change the positive-area predicate used by repair and final audits. */
int AsmContacts_touching(AsmContacts *query, const double *uv,
                         AsmContactVisit visit, void *context, AsmContactStats *out);
/* Only for an explicitly labelled collection of independent coordinate frames
 * (e.g. unregistered extras). Never use material IDs to filter a global sheet.
 * Each frame is queried completely; unrelated frame coordinates are not
 * comparable. The caller retains frame_per_face[nf] for the query lifetime. */
void AsmContacts_separate_frames(AsmContacts *query, const int32_t *frame_per_face);
/* Solver-only affected-pair query: retain every pair with at least one moving
 * face, including collisions against the entire fixed field. NULL restores
 * the complete query used by final audits. The caller owns the mask. */
void AsmContacts_active_faces(AsmContacts *query, const uint8_t *moving_faces);
/* Walk memo tallies since the query was built: masked walks measured afresh
 * and masked requests replayed from an identical stored walk (a replay is
 * the fresh walk's exact committed sequence; see asm_contacts.c). */
void AsmContacts_memo_counts(const AsmContacts *query, size_t *measured, size_t *replayed);

/* Measure the field's contacts on `threads` workers.  <= 1 keeps the exact
 * serial walk.  Enumeration and the reduction stay serial and in the walk's
 * own order, so the answer does not depend on the thread count. */
void AsmContacts_threads(AsmContacts *query, int threads);
/* (2026-10-27, join_fast_v1) A query whose requests never repeat -- a join transaction's baseline and trial walks -- keeps
 * no walk memo: no copy of the coordinates, mask and hits for a replay that cannot come.  The answers are unchanged. */
void AsmContacts_no_memo(AsmContacts *query);
/* Independent polygon clipping for audit; boundary integration for gradient.
 * Coordinates are recentered before area products. */
double AsmContacts_pair(const double a[6], const double b[6], double tolerance,
                        double ga[6], double gb[6]);
/* Whole-material predicate for one original face pair, ignoring query masks.
 * UVs matching the last refit use the boundary index and must be unchanged;
 * another array is scanned without mutating the index (before/trial guards).
 * Returns NAN on incomplete geometry/work. The low-level pair above retains
 * numerical triangle SAT semantics and cannot certify material width. */
double AsmContacts_pair_faces(const AsmContacts *query,const double *uv,size_t a,size_t b,double ga[6],double gb[6]);
int AsmContacts_selftest(void);
/* Diagnostic micro-benchmark of objective-mode walks (sheet_assemble --contact-bench). */
int AsmContacts_bench(int cells, int reps);
/* Diagnostic process-wide pair-test counters: tests, separated, shared-edge clears, sharing one vertex, sharing an edge, material tests, hits. */
void AsmContacts_pair_counts(long long out[7]);
/* Diagnostic: hits of pairs sharing one vertex (area, raw-only, derivative-only), sharing an edge, sharing nothing. */
void AsmContacts_hit_classes(long long out[5]);
/* Diagnostic: leaf pairs walked, cull evaluations, self leaf pairs. */
void AsmContacts_leaf_counts(long long out[3]);
/* Embedded-chart pruning: per-face chart ids (any ids below n_ids). Before
 * each walk every chart with an active face is certified embedded (positive
 * faces, simple disjoint boundary loops, one counterclockwise loop); the walk
 * then skips pairs inside a certified chart, which cannot overlap. 0 = ok. */
int AsmContacts_set_charts(AsmContacts *query,const int32_t *face_chart,size_t n_ids);
/* Diagnostic: walks certified, chart certificates granted, refused. */
void AsmContacts_chart_counts(const AsmContacts *query,size_t out[3]);
#endif
