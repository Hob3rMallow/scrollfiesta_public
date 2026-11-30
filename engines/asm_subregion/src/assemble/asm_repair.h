#ifndef ASM_REPAIR_INCLUDED
#define ASM_REPAIR_INCLUDED
#include "asm_field.h"
#include "asm_place.h"
struct ApaFailureCache;
struct ApaFeedback;
struct ApaContinuation;
struct AprWorkspace;
typedef struct AsmRepairOpts {
    int iterations;
    int pose_iterations; /* optional bounded chart-pose phase before vertex deformation */
    double pose_seconds;
    int regional, admission, clearance_iterations, source_trials, admission_rounds;
    int closure_iterations;
    int context_hops;     /* required-seam hops; 0 = legacy whole core, compact scheduler default of 2 */
    int compact;          /* bounded compact transactions; 0 retains the historical scheduler */
    int connectivity_first; /* prioritize required seams by represented area they reconnect */
    size_t patch_faces, patch_field_faces, patch_coordinates;
    size_t patch_bytes; /* local workspace budget; counts above are representational ceilings */
    struct AprWorkspace *workspace; /* measured transaction-local process-memory growth */
    double budget_seconds, patch_seconds;
    double deadline;      /* internal absolute ves_clock_sec deadline, shared by nested solvers */
    double admission_solver_deadline; /* private-region wall cap; serialize legacy solver when positive */
    double admission_metric_margin; /* optional interior reserve before final rigid packing */
    int clearance_method; /* 0 normal; 1 local, 2 supporting translation, 3 material-area diagnostics */
    int clearance_first; /* internal admission classification: warm metric/seam pass, contact failure */
    int finish_clearance; /* stop fitting once original metric and represented seams pass; spend remaining work on contact */
    int stall_steps;      /* 0 off: a fitting or clearance phase ends after this many accepted steps without material progress */
    double stall_ratio;   /* material progress: a defect count falls, or a continuous defect falls by this fraction */
    int restoration_only; /* 0 normal; diagnostics: 1 level, 2 ladder, 3 stretch, 4 separation, 5 forest, 6 forest+ladder */
    double restoration_grid_step; /* diagnostic coordinate level; zero uses original vertices */
    double metric_weight, seam_weight, contact_weight, overlap_weight;
    double contact_length, proximal, proximal_length;
    const uint8_t *fixed_charts; /* optional immutable halo, indexed by run chart */
    const uint8_t *admission_targets; /* optional scheduling scope; exterior charts remain collision context */
    const uint8_t *admission_moving; /* registered neighbors freed with a new chart; replacement overlay keeps current UVs */
    int admission_incident_sources; /* diagnostic: also close eligible deferred source runs incident to the core */
    int admission_skip_contact_polish; /* controls only: no endpoint contact polish passes (core or neighbours) */
    const char *admission_trace_dir; /* optional original-face endpoint export for a bounded diagnostic */
    struct ApaFailureCache *admission_failure_cache; /* sequence-local completed local refusals only */
    struct ApaFeedback *admission_feedback; /* measured blockers for the automatic neighborhood scheduler */
    struct ApaContinuation *admission_continuation; /* private, uncommitted candidate between bounded attempts */
    int (*contact_merit)(const AsmField *field,const double *uv,double *blocking_area,void *context);
    void *contact_merit_context; /* internal original-material admission obligations */
    int (*contact_objective)(const AsmField *field,const double *uv,double *gradient,
        AsmContactVisit visit,void *visit_context,AsmContactStats *contacts,double *energy,void *context);
    int (*contact_copy_active)(const AsmField *field,size_t a,size_t b,void *context);
    int (*external_guard)(const AsmField *field,const double *uv,void *context);
    void *external_context; /* immutable incumbent for compact line-search guards */
    const AsmPlaceOpts *layer_place; /* post-repair retry with the original placement configuration */
    const AsmConflictOpts *layer_conflict;
    int (*checkpoint)(AsmField *field, void *context);
    void *checkpoint_context;
    int threads;                 /* contact-measurement workers; <= 1 is the serial walk */
} AsmRepairOpts;
typedef struct AsmRepairStats {
    size_t vertices, faces, charts, obligations;
    size_t accepted_rigid, accepted_deformation, accepted_contact, trials, iterations;
    size_t active_coordinates;
    double general_seconds,clearance_seconds,factor_seconds;
    size_t pose_phase_steps;
    double pose_phase_seconds;
    size_t pre_fit_clearance_steps;
    double pre_fit_clearance_seconds;
    size_t contact_merit_evaluations;
    double contact_merit_seconds;
    double energy_before, energy_after, overlap_before, overlap_after;
    size_t contacts_before, contacts_after;
    size_t regions, constrained_steps, clearance_steps, admissions, admitted_charts;
    size_t source_trials, recovered_connections;
    size_t closure_steps, post_closure_clearance_steps;
    size_t restoration_steps, restoration_trials, restoration_skipped_contacts;
    size_t restoration_levels, restoration_max_coordinates;
    size_t stretch_levels, stretch_steps, stretch_pressure_increases;
    size_t initialization_trials, initialization_steps, initialization_constraints, initialization_separated;
    size_t forest_trials, forest_initialized, forest_entry_restarts;
    size_t rejected_fixed, rejected_orientation, rejected_metric, rejected_chart;
    size_t rejected_seam, rejected_contacts, rejected_energy;
    int32_t first_metric_chart;
    size_t first_metric_face;
    int stalled;
    size_t stall_stops;   /* phases ended by stall_steps */
    /* the overlap pre-check (ASM_REPAIR_MAX_OVERLAP_FRACTION) and the contact walk budget */
    int repairable;                  /* 0 = a stack: source-repair trials and regions were skipped */
    size_t grid_cells, stacked_cells;
    double stacked_fraction, precheck_sec;
    size_t regions_refused_budget, trials_refused_budget;
    size_t patches, patches_kept, patches_deferred, patches_oversize;
    size_t source_candidates, source_unresolved, source_unattempted;
    int deadline_reached;
} AsmRepairStats;
void AsmRepair_defaults(AsmRepairOpts *opts);
/* Whole placed field, every original face and all frozen physical witnesses.
 * A bounded solve may stall; zero means a valid non-regressing field was
 * retained. The following independent audit decides geometric qualification. */
int AsmRepair_run(AsmRun *run, const AsmRepairOpts *opts, const char *out_dir, AsmRepairStats *stats);
int AsmRepair_selftest(void);
/* Rebuild independent local frames and reduce certified source clusters
 * bottom-up, then join, select, pack and audit one candidate. total_seconds
 * covers the whole case like the aligned regional case; workers must be 1.
 * Reusing hierarchy_state.asr as input resumes the tree and its refusals. */
int AsmRepair_bottom_up_case(const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
/* As above, but a fresh pass keeps each chart's certified per-chart shape
 * from a qualified checkpoint instead of starting from its intrinsic map. */
int AsmRepair_bottom_up_repair_case(const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
/* Re-run one merge attempt of a saved hierarchy without changing it; write
 * its best union state and conflict ledger for audit and CT inspection. */
int AsmRepair_bottom_up_attempt_case(const char *input,const char *out_dir,size_t left,size_t right);
/* A minimum piece area applied to a finished proposal, then one audit. */
int AsmRepair_min_piece_case(const char *input,const char *out_dir,double minimum,const char *base_input);
/* Subregions of a finished run (asm_repair_subregion.inc): every piece is
 * tested -- kibble, individual sheet, clean sheet, or a candidate to tighten
 * (dislocated edges, soft neighbours) or straighten (a sprawl) -- and the
 * candidates are tightened (the approved cross-wrap tightener, per group,
 * kept only when better) and straightened (asm_level, kept only when every
 * passing required seam still passes and no contact appears). Writes
 * proposal.asr, the audit, subregions.csv, subregion_groups.csv and
 * subregion.json. The inventory's stage2_layer_hits.csv supplies the
 * stacked-layer certificate; without it nothing is tightened. */
int AsmRepair_subregion_case(const char *input,const char *inventory,const char *axis_csv,const char *out_dir,double total_seconds,
                             double minimum_piece_area,int workers);
/* The test alone: subregions.csv and subregion_test.json; nothing moves. */
int AsmRepair_subregion_test_case(const char *input,const char *axis_csv,const char *out_dir,double minimum_piece_area);
int AsmRepair_split_leaf_case(const char *input,size_t chart,double seconds);
/* Read-only chart bounds and source boundary pins for the full-resolution viewer. */
int AsmRepair_sheet_review_case(const char *input,const char *out_dir);
/* Both read-only indices from one checkpoint load. */
int AsmRepair_reading_review_case(const char *input,const char *out_dir,const char *axis_path);
int AsmRepair_component_join_case(const char *input,const char *out_dir,int relation,int moving,double seconds,int fit_only,int repair);
int AsmRepair_component_pair_case(const char *input,const char *out_dir,int relation,int moving,double seconds);
int AsmRepair_component_frontier_case(const char *input,const char *out_dir,double total_seconds);
int AsmRepair_component_frontier_work_case(const char *input,const char *out_dir,double work_seconds);
int AsmRepair_loop_case(const char *input,const char *out_dir,double work_seconds,int diagnostic_chart);
/* Spend work on one required source component without hiding exterior material.
 * mode: 0 fixed-neighbor growth, 1 source-path loops, 2 measured neighborhoods. */
int AsmRepair_sheet_case(const char *input,const char *out_dir,double work_seconds,int mode,int diagnostic_chart);
/* Shared-input diagnostic: runs the normal repair kernel on an explicitly
 * serialized original field and writes original geometry plus repaired UVs. */
int AsmRepair_case(const char *input, const char *output, int iterations, int clearance_iterations, int clearance_method, int closure_iterations);
int AsmRepair_restoration_case(const char *input, const char *output, int iterations, double grid_step, int mode);
int AsmRepair_admission_case(const char *input, const char *out_dir, int chart, int iterations);
int AsmRepair_layer_admission_case(const char *input, const char *out_dir, int chart, int iterations,
                                 const AsmPlaceOpts *place, const AsmConflictOpts *conflict);
/* component_scope uses the normal regional scheduler's complete source component. */
int AsmRepair_region_case(const char *input, const char *out_dir, int chart, int iterations, int component_scope);
int AsmRepair_source_case(const char *input, const char *out_dir, int relation, int hops,
                          int compact, double seconds);
int AsmRepair_contact_case(const char *input,const char *out_dir,int chart,int hops,double seconds);
int AsmRepair_group_pose_case(const char *input,const char *out_dir,int relation,int moving_chart,double seconds);
int AsmRepair_bridge_case(const char *input,const char *out_dir,int bridge,int moving_chart,double seconds);
int AsmRepair_bridge_frontier_case(const char *input,const char *out_dir,double seconds);
/* A positive growth_gap delays output packing until the frontier finishes. */
int AsmRepair_seed_frontier_case(const char *input,const char *out_dir,double seconds,double minimum_region_area,double growth_gap);
/* Optional hypotheses do not reserve wholly unrepresented required frames. */
int AsmRepair_required_seed_frontier_case(const char *input,const char *out_dir,double seconds,double minimum_region_area,double growth_gap);
/* Rebuild placement from the saved source charts, without retaining old UVs. */
int AsmRepair_required_layout_case(const char *input,const char *out_dir,double seconds,double minimum_region_area,double growth_gap);
/* Concurrent rigid growth in private required frames; one final full audit. */
int AsmRepair_required_regions_case(const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
int AsmRepair_required_processes_case(const char *exe,const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
int AsmRepair_required_processes_refine_case(const char *exe,const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
int AsmRepair_required_processes_aligned_case(const char *exe,const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
int AsmRepair_orient_case(const char *input,const char *out_dir);
int AsmRepair_winding_ribbon_case(const char *input,const char *axis_path,const char *out_dir);
int AsmRepair_region_worker(const char *input,const char *out_dir,double deadline,double minimum_region_area,int workers,int worker);
int AsmRepair_region_refine_worker(const char *input,const char *out_dir,double deadline,double minimum_region_area,int workers,int worker);
int AsmRepair_joint_frontier_case(const char *input,const char *out_dir,int chart,const char *moving_charts,double seconds,int iterations,int clearance_method);
int AsmRepair_joint_source_case(const char *input,const char *out_dir,int chart,const char *moving_charts,double seconds,int iterations,int clearance_method);
/* One load and final audit for an explicit sequence of existing diagnostics. */
int AsmRepair_sequence_case(const char *input,const char *out_dir,const char *plan,double total_seconds,int failure_cache);
int AsmRepair_metric_seed_case(const char *input,const char *out_dir,double seconds,int refine);
int AsmRepair_metric_feasibility_case(const char *input,const char *out_dir);
int AsmRepair_metric_cut_case(const char *input,const char *out_dir,int chart,int vertex,double seconds,int clearance,int outer,int torn);
int AsmRepair_preservation(const char *before,const char *after,const char *report);
/* Diagnostic only: certify one complete original chart at a time against
 * all represented source partners and the immutable complete sheet. */
int AsmRepair_frontier_case(const char *input,const char *out_dir,double seconds,int iterations,int selected_chart,int policy,int clearance_method);
int AsmRepair_overlay_case(const char *input,const char *ledger,const char *report,int batched);
#endif
