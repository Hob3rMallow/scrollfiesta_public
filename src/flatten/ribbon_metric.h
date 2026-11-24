#ifndef RIBBON_METRIC_INCLUDED
#define RIBBON_METRIC_INCLUDED

#include "../common/mesh_bin.h"

#define RIBBON_METRIC_SCHEMA "vesuvius-ribbon-metric-v5"

/* Final physical-metric flattening. XYZ, faces and vertex identities stay fixed;
 * only UV changes. Run AFTER lattice refitting, in world coordinates. A shared
 * TAUCS proxy solve couples the whole sheet, including low-frequency shear
 * that local vertex sweeps cannot remove efficiently. */
typedef struct RibbonMetricReport {
    int iterations, converged, row_initialized;
    double energy_after_initialization;
    double energy_before, energy_after, step_scale;
    size_t flips, boundary_intersections;
    double stretch_mean_before, stretch_mean_after;
    size_t controls;
    double control_step;
    double physical_area, uv_area_before, uv_area_after;
    double outside_before, outside_after; /* physical-area fraction outside [0.8,1.25] */
} RibbonMetricReport;

int RibbonMetric_run(Arena_T arena, const MeshBinData *mesh, int iterations,
                     float *uv, RibbonMetricReport *report);

typedef struct RibbonMetricSeedReport {
    size_t components, isolated_vertices, degenerate_faces;
    size_t unsupported_components, opposed_faces, rounded_faces;
    double minimum_normal_cosine;
} RibbonMetricSeedReport;

/* Optional initialization from ORIGINAL WORLD XYZ when the carried UV is
 * folded or collapsed. Each connected component uses its area-weighted
 * oriented normal, with an isometric plane basis aligned to the old UV by
 * rotation/translation only. Every face must remain positive after float
 * encoding; otherwise no output is committed. XYZ/faces stay untouched.
 * This certifies local orientation only. The caller must still check simple
 * boundaries, global contacts and the physical metric (RibbonMetric_run
 * checks each component's boundary before optimizing). Never a silent
 * substitute for attachment constraints or a qualified surface repair. */
int RibbonMetric_project_seed(Arena_T arena, const MeshBinData *mesh,
                              float *uv, RibbonMetricSeedReport *report);
/* Precise input/output counterpart. Both source encodings are supported;
 * no intermediate float32 UV encoding is introduced. */
int RibbonMetric_project_seed_uv64(Arena_T arena, const MeshBinData *mesh,
                                   double *uv, RibbonMetricSeedReport *report);

typedef struct RibbonAttachOpts {
    const uint8_t *fixed_vertices; /* [nv], exact original UV; NULL = no outside pins */
    const uint8_t *core_faces;     /* [nf], nominal metric; NULL = every face is core */
    const float *initial_uv;       /* optional [nv*2] seed; pins use the exact source UV */
    const double *initial_uv64;    /* optional precise seed; mutually exclusive with initial_uv */
    float *diagnostic_uv;          /* explicit opt-in [nv*2] last finite iterate, unqualified */
    double *diagnostic_uv64;       /* optional precise diagnostic, never a success certificate */
    uint8_t *failure_faces;        /* optional [nf] in-memory obstruction mask, see below */
    int fixed_polar;              /* optional convex search subset; physical acceptance unchanged */
    int lattice_encoding;         /* optional adjacent-float descent; exact pins and hard bounds unchanged */
    int iterations;
    double seconds;
} RibbonAttachOpts;

/* Diagnostic face bits for choosing moving context, never relaxed acceptance. */
enum { RIBBON_ATTACH_METRIC=1, RIBBON_ATTACH_ORIENTATION=2,
       RIBBON_ATTACH_FIXED_EDGE=4, RIBBON_ATTACH_BOUNDARY=8 };

typedef struct RibbonAttachReport {
    size_t fixed_vertices, gauge_pins, free_vertices, degenerate_faces;
    size_t infeasible_fixed_face_edges, metric_failures, nonpositive_faces;
    size_t boundary_intersections;
    size_t double_metric_failures, double_nonpositive_faces;
    size_t geometry_frame_faces;
    size_t encoding_vertex_updates, encoding_sweeps;
    int iterations, converged;
    double maximum_violation, primal_rms, linear_relative_residual_max, seconds;
    double double_maximum_violation, maximum_rounding_reserve;
    double encoding_max_displacement;
} RibbonAttachReport;

/* Optional P1 source-coordinate repair with exact outside pins. Original-world
 * XYZ/faces never change. Core faces must reach the nominal physical interval;
 * context faces may keep but not worsen their original singular-value bounds.
 * A shared TAUCS solve couples signed-SVD face projections. The original UV
 * may be folded/collapsed. No geometry or diagnostic files are written here.
 * Return 0 only after all STORED float faces and component boundaries pass;
 * 1 = work budget exhausted, 2 = an impossible fixed edge, -1 = invalid/error.
 * uv is transactional. diagnostic_uv, when supplied, receives unqualified
 * iterates explicitly for analysis. Global contacts, CT and a continuous path
 * from a previously folded map are NOT certified by this local API. */
int RibbonMetric_attach(Arena_T arena, const MeshBinData *mesh,
                        const RibbonAttachOpts *opts, float *uv,
                        RibbonAttachReport *report);
/* Either source UV encoding and exact outside pins, with transactional
 * float64 output for the existing precise VMESH/render path. All saved
 * coordinates, physical bounds and component boundaries are checked at the
 * output precision; no float quantization or geometric tolerance relaxation.
 * The float-output API rejects float64 source/seed inputs to avoid silently
 * quantizing their outside pins or orphan coordinates. */
int RibbonMetric_attach_uv64(Arena_T arena, const MeshBinData *mesh,
                             const RibbonAttachOpts *opts, double *uv,
                             RibbonAttachReport *report);
int RibbonMetric_write(const char *input, const char *output, int iterations);
int RibbonMetric_selftest(void);

#endif
