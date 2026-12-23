#ifndef ASM_AUDIT_INCLUDED
#define ASM_AUDIT_INCLUDED
#include "asm_field.h"

typedef struct AsmAuditStats {
    size_t source_faces, accounted_faces, represented_faces, absent_faces, multiply_owned_faces, altered_vertices, foreign_faces;
    size_t placed_charts, unplaced_charts, excluded_charts, faces, invalid_faces, strict_bad_faces, bad_metric_charts;
    size_t accepted_metric_bad_faces, accepted_metric_bad_charts, connection_metric_charts;
    size_t obligations, passing_seams, unresolved_seams, continuity_components, overlapping_pairs, self_overlapping_pairs;
    size_t repair_obligations, passing_repair_seams, unresolved_repair_seams;
    size_t source_regions, represented_source_regions, fractured_source_regions;
    size_t unresolved_present_repair_seams, unresolved_missing_repair_seams;
    double source_area, represented_area, excluded_area, unplaced_area, missing_area;
    double within10_area, within25_area, sigma_min, sigma_max, overlap_area, largest_connected_area;
    double largest_possible_connected_area, source_region_connected_area;
    size_t torn_seams, torn_cuts, torn_between_pieces;   /* recorded tears (ASM_REL_TORN): no obligations */
    size_t untorn_source_regions, untorn_fractured_source_regions;
    double torn_length, untorn_source_region_connected_area;
    /* (2026-11-18, lqa22) of the torn seams: open seams of contact-split pairs that no relation required (the gates had
     * rejected the pair's seam), recorded by the audit itself -- the relation carries no ASM_REL_TORN */
    size_t torn_split_open; double torn_split_open_length;
    /* (2026-11-18, lqa23) the split seams on their own lines: the torn relations of contact-split pairs; the open seams of
     * pairs with no relation the field holds or tears (recorded by the audit, their length the 3-D cut); the contact-split
     * children; the trim children (ASM_CHART_TRIM_CHILD), counted and measured but never tears */
    size_t torn_split_required, torn_split_unrelated, split_children, trim_children, trim_placed;
    double torn_split_required_length, torn_split_unrelated_length, trim_area, trim_cut_length;
    /* Border of the flat sheet: every placed chart's UV boundary length, less
     * the arc length that passing seams stitch (both sides of a seam; both
     * sides of a closed cut). Holes, tears, failed joins and piece edges are
     * border; lower is better connected. */
    double boundary_length, stitched_length, border_length;
    int complete, source_preserved, geometry_qualified;
    int legacy_geometry_qualified; /* historical 90%-coverage / 99%-global-component contract */
    int contacts_complete;                               /* 0 = the contact walk stopped at its budget: overlaps UNMEASURED, never qualified */
    size_t contact_leaf_pairs, contact_leaf_pair_budget;
    size_t unmeasured_contact_pairs;                     /* pairs whose material-boundary test could not finish: overlaps UNMEASURED, never qualified */
    /* (2026-11-16, lqa10) charts whose faces are their source faces refined exactly (asm_refine.h), proved by regenerating
     * the refinement: their source faces are accounted as any chart's, and the faces the refinement added are no foreign
     * faces (the metric and the contacts are measured on them) */
    size_t refined_charts, refined_extra_faces;
    char source_digest[65], field_digest[65], obligations_digest[65];
} AsmAuditStats;

/* Recompute geometry from the original faces; enumerate ALL triangle pairs
 * through the complete BVH; account against original decoded pile meshes.
 * Zero = audit completed, not that the sheet passes its quality gates. */
int AsmAudit_run(const AsmRun *run, const char *out_dir, AsmAuditStats *out);
/* Audit an already exported field and its source labels without rewriting it.
 * Missing or mismatched saved geometry fails the mandatory readback. */
int AsmAudit_existing(const AsmRun *run, const char *out_dir, AsmAuditStats *out);
/* Saved-state diagnostic. Export authoritative double coordinates and their
 * provenance into this diagnostic directory before the normal readback audit.
 * This does not certify an earlier published file in a different directory. */
int AsmAudit_checkpoint(const AsmRun *run, const char *out_dir, AsmAuditStats *out);
/* After all outer workers have joined. Only field construction uses the team. */
int AsmAudit_checkpoint_team(const AsmRun *run, const char *out_dir, AsmAuditStats *out, int workers);
/* Independent readback of exact published mesh and provenance sidecars. This
 * is required before baking and measures contacts in the encoded coordinates. */
int AsmAudit_encoded(Arena_T arena, const char *out_dir, const char *stem,
                      const float *xyz, const double *uv, size_t nv,
                      const int32_t *faces, size_t nf, const int32_t *chart,
                      const int32_t *component, const int32_t *cube);
int AsmAudit_selftest(void);
#endif
