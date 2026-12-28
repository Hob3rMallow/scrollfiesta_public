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
    int work_budget;      /* numerical steps/progress bound a started solve; wall limits belong to its scheduler */
    int give_up_unseparated; /* (2026-11-03) end after a failed contact separation with contacts left (join restorations) */
    int give_up_stalled_clearance; /* (2026-11-04, the overlap fix) end when the clearance before source closure ended by its
                                    * stall rule with contacts left: source closure and what follows are skipped */
    int closure_stall;    /* (2026-11-03) end the seam closure when it stalls above the seam tolerance (apr_closure_stalled) */
    double admission_solver_deadline; /* private-region wall cap; serialize legacy solver when positive */
    double admission_metric_margin; /* optional interior reserve before final rigid packing */
    double connection_metric_ratio; /* diagnostic recovery: >1 permits [1/r,r] singular values; 0 keeps the old regimen. Original distortion statistics stay unchanged. */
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
    /* (2026-11-02) a complete-component join restoration (ahb_restore_join): its measured closure pace may end the
     * ladder early (ASM_RESTORATION_PROGRESS_*); 0 for every other caller */
    int restore_progress, restore_progress_window, restore_progress_min_steps;
    double restore_progress_vox;
    /* (2026-11-05) the same bottom-up restorations: a closure QP stopped by its step-work cap ends the ladder
     * (ASM_RESTORATION_WORK_CAP_STOP, ars_work_cap_ends); 0 for every other caller */
    int restore_work_stop;
    /* (2026-11-02) deterministic work allowance (VES_ASSEMBLY_WORK_ALLOWANCE): the solve counts the faces of every
     * objective and restoration-energy evaluation into *work_used and is expired once it reaches work_limit
     * (0 = no limit); the counter may span several solves of one correction */
    double work_limit, *work_used;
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
    size_t restoration_gave_up;   /* (2026-11-03) solves ended by give_up_unseparated */
    size_t closure_stall_stops;   /* (2026-11-03) closures ended by closure_stall */
    size_t restoration_levels, restoration_max_coordinates;
    size_t stretch_levels, stretch_steps, stretch_pressure_increases;
    size_t restoration_progress_stops; /* (2026-11-02) closure ladders ended by their measured pace */
    size_t restoration_work_stops; /* (2026-11-05) closure ladders ended by a step-work-capped QP (restore_work_stop) */
    size_t initialization_trials, initialization_steps, initialization_constraints, initialization_separated;
    size_t forest_trials, forest_initialized, forest_entry_restarts;
    size_t rejected_fixed, rejected_orientation, rejected_metric, rejected_chart;
    size_t rejected_seam, rejected_contacts, rejected_energy;
    int32_t first_metric_chart;
    size_t first_metric_face;
    int stalled;
    size_t stall_stops;   /* phases ended by stall_steps */
    size_t clearance_stuck_stops; /* (2026-11-04) clearance phases ended with contacts left and no step accepted */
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
int AsmRepair_sparse_hash_selftest(void);
int AsmRepair_connection_metric_selftest(void);
int AsmRepair_connection_case(const char *input,const char *dir,double ratio);
int AsmRepair_sparse_hash_bench(const char *path);
/* Experimental metadata-only reducer. Immutable indexed leaf geometry and
 * per-chart correction records are loaded only by local certification fields. */
int AsmRepair_reference_step_case(const char *dir,const char *chain,const char *delta,double seconds,
                                 int plans,int waves,int workers,int phase);
int AsmRepair_reference_export_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_check_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_remeasure_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_frame_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_fold_band_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_barrier_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_connections_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_gate_review_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_regate_case(const char *dir,const char *chain,const char *output);
int AsmRepair_reference_regate_roots_case(const char *dir,const char *chain,const char *roots,const char *output);
int AsmRepair_reference_rigid_case(const char *dir,const char *chain,const char *pairs,const char *output);
int AsmRepair_reference_rigid_ledger_case(const char *dir,const char *chain,const char *pairs,const char *output);
int AsmRepair_reference_partition_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads);
int AsmRepair_reference_partition_slim_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads);
int AsmRepair_reference_join_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads);
int AsmRepair_reference_hypothesis_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads);
int AsmRepair_reference_recover_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads);
int AsmRepair_reference_normal_check_case(const char *dir,const char *chain,const char *roots,const char *output);
int AsmRepair_reference_normal_export_case(const char *dir,const char *chain,const char *roots,const char *output);
int AsmRepair_reference_unfold_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads);
int AsmRepair_reference_retained_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads,int rigid);
int AsmRepair_reference_before_export_case(const char *dir,const char *chain,size_t a,size_t b,const char *output);
/* Read-only cached winding and historical merge ownership; no chart geometry. */
int AsmRepair_reference_winding_case(const char *dir,const char *chain,size_t root,const char *output);
/* Finishing and presenting a reducer chain. A chain is finished only when its
 * last slice exhausted the final phase's frontier (ASM_REPAIR_FINISH_REFUSED
 * otherwise, writing nothing). allow_partial makes a preview of an unfinished
 * chain instead; its receipts say "partial": true and "converged": false. */
#define ASM_REPAIR_FINISH_REFUSED 2
int AsmRepair_reference_finish_case(const char *dir,const char *chain,const char *out,double minimum,int allow_partial);
int AsmRepair_reference_proposal_case(const char *dir,const char *chain,const char *layout,const char *output,int allow_partial);
/* Presentation handoff: only charts kept by the sealed layout, compacted
 * deterministically. Parent layout/checkpoints retain the complete evidence. */
int AsmRepair_reference_selected_proposal_case(const char *dir,const char *chain,const char *layout,const char *output,int allow_partial);
int AsmRepair_reference_import_case(const char *input,const char *out);
int AsmRepair_reference_adopt_case(const char *input,const char *pack,const char *out);
int AsmRepair_leaf_reference_reduce_case(const char *input,const char *maps,const char *output);
/* Split an unmerged certified leaf base into eight spatial children. Geometry
 * and map UVs stay referenced; the original parent retains external witnesses.
 * This does not compose independently assembled children into a parent yet. */
int AsmRepair_reference_partition_case(const char *base,const char *output,const double split[3]);
/* Compose a complete, disjoint set of spatial child reduction checkpoints.
 * Interior certificates/poses survive; parent boundary evidence is retained.
 * children.tsv lists child-directory<TAB>chain-file in ascending child order. */
int AsmRepair_reference_compose_case(const char *base,const char *children,const char *output);
/* Rebuild independent local frames and reduce certified source clusters
 * bottom-up, then join, select, pack and audit one candidate. total_seconds
 * covers the whole case like the aligned regional case; workers must be 1.
 * Reusing hierarchy_state.asr as input resumes the tree and its refusals. */
int AsmRepair_bottom_up_case(const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
/* Pipeline handoff: save the proposal without exporting/auditing a mesh which
 * the reading ribbon will replace. Resume mode budgets only reduction/joins,
 * excluding checkpoint load and the pre-join checkpoint write. */
int AsmRepair_bottom_up_checkpoint_case(const char *input,const char *out_dir,double seconds,double minimum_region_area,int workers,int resume_work);
/* Independently scheduled, durable assembly stages. */
int AsmRepair_bottom_up_plan_case(const char *input,const char *out_dir);
int AsmRepair_leaf_map_case(const char *input,const char *out_dir,const char *batch,int workers);
int AsmRepair_leaf_reduce_case(const char *input,const char *out_dir);
int AsmRepair_batch_step_case(const char *dir,const char *chain,const char *delta,double seconds,
                             int plans,int waves,int workers,int phase);
int AsmRepair_batch_finish_case(const char *dir,const char *chain,const char *out,double minimum,int allow_partial);
int AsmRepair_batches_selftest(const char *dir);
/* As above, but a fresh pass keeps each chart's certified per-chart shape
 * from a qualified checkpoint instead of starting from its intrinsic map. */
int AsmRepair_bottom_up_repair_case(const char *input,const char *out_dir,double total_seconds,double minimum_region_area,int workers);
/* Re-run one merge attempt of a saved hierarchy without changing it; write
 * its best union state and conflict ledger for audit and CT inspection. */
int AsmRepair_bottom_up_attempt_case(const char *input,const char *out_dir,size_t left,size_t right);
int AsmRepair_pair_bench_case(const char *input,const char *index_path,const char *pairs,const char *output,double seconds);
int AsmRepair_window_case(const char *input,const char *index_path,const char *output,const double bounds[6]);
/* A minimum piece area applied to a finished proposal, then one audit. */
int AsmRepair_min_piece_case(const char *input,const char *out_dir,double minimum,const char *base_input);
/* The layer assembly (asm_repair_layers.inc): the bottom-up's preparation and
 * certified leaves, then groups decided first -- original cuts, relate's joins,
 * SHORT and WEAK evidence, never a stacked pair or a parity contradiction --
 * each flattened jointly by one SLIM whose seam term is the audit's witness
 * rows, verified by the audit's own tests and split where they fail; then the
 * tear policy, the pack, proposal.asr and the independent audit. */
int AsmRepair_layer_assembly_case(const char *input,const char *out_dir,int workers);
/* (2026-11-18, lqa22) The split ledger (layer_split_children.csv, layer_split_ledger.json) of a stored layer assembly's
 * proposal.asr; trim_children = its layer_assembly.json's trim_children.children.  Reads the run only. */
int AsmRepair_layer_split_ledger_case(const char *input,const char *out_dir,long trim_children);
/* The same full proposal/audit, without the optional selection export and fill. */
int AsmRepair_layer_assembly_proposal_case(const char *input,const char *out_dir,int workers);
/* Explicit fixed-world evidence. Old entry points remain geometry diagnostics. */
int AsmRepair_layer_assembly_evidence_case(const char *input,const char *out_dir,int workers,int proposal_only,
                                           const char *raw,const char *fibre,const char *axis);
/* Holes inside the pieces of a packed proposal (asm_repair_layer_fill.inc): each enclosed hole up to
 * ASM_FILL_MAX_AREA is closed by the harmonic continuation of its rim's 3-D surface points; writes
 * stage6_fill.vmesh (+ _chart.i32) and the render mesh stage6_filled.vmesh beside -- never into -- the export. */
int AsmRepair_layer_fill_case(const char *input,const char *out_dir);
int AsmRepair_layer_stack_audit_case(const char *inventory,const char *run_dir,const char *out_prefix);
/* (2026-11-02) The final fused-wall cut over a stored proposal (a bottom-up's): <proposal.asr> <the inventory's
 * stage2_layer_hits.csv> <out dir> -> proposal.asr, the audit, region_pack.*, fused_cut.csv / .json. */
int AsmRepair_fused_cut_case(const char *input,const char *hits,const char *dir);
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
/* Diagnostic: one chart of an indexed checkpoint through the split rescue and/or the tiling probe
 * (mode 0 both, 1 rescue, 2 tiles); one JSON line on stdout. */
int AsmRepair_split_leaf_indexed_case(const char *source,const char *index_path,size_t chart,double seconds,
                                      size_t tile_faces,double cone_deg,int mode);
/* Read-only chart bounds and source boundary pins for the full-resolution viewer. */
int AsmRepair_sheet_review_case(const char *input,const char *out_dir);
/* Retaining contact progress never qualifies an unresolved source attachment. */
int AsmRepair_contact_progress_selftest(void);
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
/* raw (nullable): the scan's uncompressed uint8 zarr; with it each piece's papyrus fibre cross is laid along the axes,
 * the main lengthwise family along +u (asm_fibre_frame.h, 2026-10-21).
 * prob (nullable, 2026-10-21): the F0 probability as an uncompressed uint8 zarr (f0_prob_zarr); with it every laid-out
 * piece grows into the material the prediction missed (asm_piece_grow.inc), the scan and fibre (nullable: the fibre
 * field root holding presence/, nx/, ny/) as further evidence. */
/* target_json (nullable, 2026-10-24): the candidate fill mode's target (asm_grow_target.inc): one user-tagged rectangle of a
 * sheet, grown first with every other group frozen as guards; needs raw and prob. */
int AsmRepair_winding_ribbon_case(const char *input,const char *axis_path,const char *out_dir,double minimum_piece_area,const char *raw,
                                  const char *prob,const char *fibre,const char *target_json);
/* Mesh, provenance and ribbon metadata for bake/strip/ink; omit the unused
 * duplicate checkpoint and detailed sheet-review index. */
int AsmRepair_winding_ribbon_export_case(const char *input,const char *axis_path,const char *out_dir,double minimum_piece_area,const char *raw,
                                         const char *prob,const char *fibre,const char *target_json);
/* Initial material pass: physical ordering with translation only, no growth or
 * hole fill. Preserves an already measured assembly frame; does not certify it.
 * minimum_piece_area > 0 is the final display selection (2026-10-26): pieces
 * under it are not delivered (min_piece.json); 0 delivers every piece. */
int AsmRepair_winding_source_export_case(const char *input,const char *axis_path,const char *out_dir,double minimum_piece_area);
/* The final display selection of a grown ribbon (asm_display_select.inc, 2026-10-26): review_dir's render mesh
 * stage6_filled.vmesh without the regions whose delivered 3-D area is under minimum_piece_area, written with its chart
 * labels and display_select.json into out_dir; the layout records stay complete. Unlabelled vertices are refused. */
int AsmRepair_display_select_case(const char *review_dir,double minimum_piece_area,const char *out_dir);
/* (2026-12-25, experiment) One numbering for all boxes of a scroll (asm_layer_names.inc): the questions of n_asks boxes
 * (layer_place_ask.bin, VESUVIUS_LAYER_PLACE_ONLY=1) solved together; the table goes to VESUVIUS_LAYER_PLACE_TABLE. */
int AsmRepair_layer_number_case(const char *table_csv,int n_asks,const char *const *asks);
int AsmRepair_windows_selftest(void);
/* The same export with a wrap index (wrap_index.exe's output dir: wrap_index.csv + wrap_charts.csv) as the layout
 * keys: the main island's regions are ordered by their solved winding, with the measured arc between regions on one
 * wrap and a break at a wrap boundary; the other regions keep the radius / pitch gauge.  Read-only keys: no
 * placement, join or certificate changes. */
int AsmRepair_winding_ribbon_export_wrap_case(const char *input,const char *axis_path,const char *out_dir,double minimum_piece_area,const char *wrap_index_dir);
/* The review variant (proposal checkpoint + sheet index, what the close-up reads) with the same wrap-index keys. */
int AsmRepair_winding_ribbon_wrap_case(const char *input,const char *axis_path,const char *out_dir,double minimum_piece_area,const char *wrap_index_dir);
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
int AsmRepair_growjoin_speed_bench(const char *report);
int AsmRepair_growjoin_multigrid_bench(const char *report);
#endif
