#include "pipeline_cube.h"

#include "../common/ves_platform.h"
#include "../common/cycle_timer.h"
#include "../remesh/cvt_remesh.h"
#include "../common/kdtree.h"
#include "../common/attene_predicates_wrap.h"
#include "../split/multicut_wrap.h"
#include "../common/mesh_trim.h"
#include "../common/dump_obj.h"
#include "../common/pipeline_constants.h"
#include "../extract/mesh_extract.h"
#include "../extract/mesh_resplit.h"
#include "../split/depth_peel.h"
#include "../split/dev_cut.h"
#include "../split/bridge_cut.h"
#include "../split/overlap_sep.h"
#include "../holefill/hole_fill.h"
#include "../remesh/orient_mesh.h"
#include "../remesh/pinhole_fill.h"
#include "../remesh/ball_pivot.h"
#include "../remesh/manifold_guard.h"
#include "../remesh/isotropic_remesh.h"
#include "../common/surface_index.h"
#include "../remesh/component_cull.h"
#include "../remesh/dev_gate.h"
#include "../common/mesh_manifold.h"
#include "../common/mls_project.h"
#include "../common/vert_weld.h"
#include "../remesh/normal_orient.h"
#include "../common/halo_loader.h"
#include "../common/tiff_io.h"
#include "../flatten/seam_cut.h"
#include "../flatten/topology_invariants.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../common/pitch_table.h"

static double now_sec(void) { return ves_clock_sec(); }
static double elapsed_since(double t0) { return now_sec() - t0; }

/* The halo-mode trims (2026-10-20).  Clip mode (halo mode with TRIM_CLIP_AT_BOX):
 * the step-0 cloud reaches at least TRIM_CLIP_CLOUD_REACH_VOX into the halo, so
 * BPA's eroded boundary lands past the face, and the final trim cuts at the
 * EXACT cube box.  Otherwise both use the owned box inset by trim_inset (the
 * BPA_OWNED_TRIM_INSET default when <= -999), cut at its planes when the inset
 * is positive and drop-only otherwise. */
static int pipeline_clip_mode(const PipelineInput *in)
{
    return in->halo_voxels > 0 && TRIM_CLIP_AT_BOX;
}

static float pipeline_trim_inset(float trim_inset)
{
    return trim_inset > -999.0f ? trim_inset : (float)BPA_OWNED_TRIM_INSET;
}

/* The step-0 cloud trim's inset (cube-local vox; negative = into the halo). */
static float pipeline_cloud_inset(float trim_inset, int clip)
{
    float ins = pipeline_trim_inset(trim_inset);
    float reach = (float)TRIM_CLIP_CLOUD_REACH_VOX;
    return (clip && ins > -reach) ? -reach : ins;
}

/* The final trim's box (cube-local, cubic cubes) and whether it cuts. */
static void pipeline_final_trim_box(float trim_inset, int clip, int cube_D,
                                    float *owned_lo, float *owned_hi, int *use_cut)
{
    float ins = clip ? 0.0f : pipeline_trim_inset(trim_inset);
    *owned_lo = ins;
    *owned_hi = (float)cube_D - ins;
    *use_cut = clip || ins > 0.0f;
}

/* CVT_TIMING=1 adds one CVT-phase line per remesh attempt (diagnostic only). */
static int pipeline_cvt_timing_verbose(void)
{
    const char *e = getenv("CVT_TIMING");
    return e && e[0] == '1';
}

/* One line of CVT phase instrumentation; ticks are converted with `spt`
 * (seconds per tick, measured over the span the stats cover). */
static void pipeline_print_cvt_phases(const char *prefix, const CvtPhaseStats *s,
                                      double spt, double cert_s, double topo_s)
{
    const RvdStats *r = &s->rvd;
    double nonfast = (double)(r->n_faces - r->n_fast);
    fprintf(stderr,
        "%s setup=%.2f bext=%.2f seed=%.2f rvd=%.2f[near=%.2f cand=%.2f clip=%.2f] "
        "bnd=%.2f proj=%.2f dual=%.2f cert=%.2f topo_in=%.2f s | calls=%llu "
        "sites=%llu segs=%llu seed_tries=%llu bnd_calls=%llu seg_scans=%.3g "
        "proj_calls=%llu cand/proj=%.1f proj_cap=%llu | rvd faces=%.3g fast=%.1f%% "
        "cand/face=%.1f sat=%llu wide=%llu cells=%.3g planes=%.3g preds=%.3g\n",
        prefix,
        (double)s->tk_setup * spt, (double)s->tk_bext * spt,
        (double)s->tk_seed * spt, (double)s->tk_rvd * spt,
        (double)r->tk_near * spt, (double)r->tk_cand * spt,
        (double)r->tk_clip * spt, (double)s->tk_bnd * spt,
        (double)s->tk_proj * spt, (double)s->tk_dual * spt, cert_s, topo_s,
        (unsigned long long)s->n_calls, (unsigned long long)s->n_sites,
        (unsigned long long)s->n_bnd_segs, (unsigned long long)s->n_seed_tries,
        (unsigned long long)s->n_bnd_calls, (double)s->n_seg_scans,
        (unsigned long long)s->n_proj_calls,
        s->n_proj_calls ? (double)s->n_proj_cand / (double)s->n_proj_calls : 0.0,
        (unsigned long long)s->n_proj_cap, (double)r->n_faces,
        r->n_faces ? 100.0 * (double)r->n_fast / (double)r->n_faces : 0.0,
        nonfast > 0.0 ? (double)r->n_cand / nonfast : 0.0,
        (unsigned long long)r->n_sat, (unsigned long long)r->n_wide, (double)r->n_cells,
        (double)r->n_planes, (double)r->n_preds);
}

/* Physical support is a better ownership signal than tessellation density.
 * OverlapSep can put hundreds of tiny triangles on a ten-voxel duplicate crumb
 * while a genuine, coarsely sampled scroll fragment has fewer faces over a
 * long span.  Measure both surface area and the world-space bbox diagonal so
 * the overlap-ownership gate below remains insensitive to remeshing density. */
static void pipeline_component_support(const ComponentMesh *m,
                                       double *out_area,
                                       double *out_diag)
{
    double mn[3] = { HUGE_VAL, HUGE_VAL, HUGE_VAL };
    double mx[3] = { -HUGE_VAL, -HUGE_VAL, -HUGE_VAL };
    double area = 0.0, diag2 = 0.0;
    for (size_t v = 0; v < m->nv; v++) {
        for (int d = 0; d < 3; d++) {
            double q = (double)m->verts[v*3 + (size_t)d];
            if (q < mn[d]) mn[d] = q;
            if (q > mx[d]) mx[d] = q;
        }
    }
    for (size_t f = 0; f < m->nf; f++) {
        int32_t ia = m->faces[f*3 + 0];
        int32_t ib = m->faces[f*3 + 1];
        int32_t ic = m->faces[f*3 + 2];
        const float *a = &m->verts[(size_t)ia*3];
        const float *b = &m->verts[(size_t)ib*3];
        const float *c = &m->verts[(size_t)ic*3];
        double ab[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
        double ac[3] = { c[0]-a[0], c[1]-a[1], c[2]-a[2] };
        double n[3] = {
            ab[1]*ac[2] - ab[2]*ac[1],
            ab[2]*ac[0] - ab[0]*ac[2],
            ab[0]*ac[1] - ab[1]*ac[0]
        };
        area += 0.5*sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
    }
    for (int d = 0; d < 3; d++) {
        double q = mx[d] - mn[d];
        diag2 += q*q;
    }
    if (out_area) *out_area = area;
    if (out_diag) *out_diag = sqrt(diag2);
}

/*
 * CVT is geometric, not scroll-topological.  At a coarse site density it can
 * replace a long walk around one wrap with a short radial edge into the next
 * wrap.  BPA's accumulated phase gate prevents that during reconstruction, so
 * use the same branch-cut-free coordinate to validate every CVT candidate:
 *
 *     dw = dr / pitch - shortest(dtheta) / (2*pi)
 *
 * The source BPA charts in the PHerc0139 audit remain below |dw|=0.142, while
 * visually wrong coarse CVT chords reach 0.49--0.69.  Reject at 0.30 turns:
 * this leaves a measured factor-of-two margin over the source while catching
 * a remesher-created jump well before it spans a full wrap.  See wind_cut.c
 * for the diagnostic form.
 */
static double pipeline_wrap_angle(double a)
{
    const double two_pi = 6.28318530717958647692;
    while (a >  0.5 * two_pi) a -= two_pi;
    while (a <= -0.5 * two_pi) a += two_pi;
    return a;
}

static double pipeline_winding_edge_delta(const float *verts,
                                          size_t a, size_t b,
                                          const BpaReconGate *gate)
{
    const double two_pi = 6.28318530717958647692;
    double auy, aux, buy, bux;
    BpaReconGate_axis_at(gate,
        gate->origin_z + (double)verts[a*3+0], &auy, &aux);
    BpaReconGate_axis_at(gate,
        gate->origin_z + (double)verts[b*3+0], &buy, &bux);
    double ay = (double)verts[a*3+1] + gate->origin_y - auy;
    double ax = (double)verts[a*3+2] + gate->origin_x - aux;
    double by = (double)verts[b*3+1] + gate->origin_y - buy;
    double bx = (double)verts[b*3+2] + gate->origin_x - bux;
    double dtheta = pipeline_wrap_angle(atan2(by, bx) - atan2(ay, ax));
    return PitchTable_dturns(PitchTable_from_env(), hypot(ay, ax),
                             hypot(by, bx), gate->pitch) - dtheta / two_pi;
}

/* With on_surface (CVT_WIND_GEOMETRIC, 2026-10-21) a face over the tolerance
 * counts only when one of its edges over the tolerance has its midpoint more
 * than CVT_WIND_OFF_SURFACE_VOX from that surface (the remeshed component's
 * source): a chord that jumps a wrap crosses the gap between wraps, while an
 * edge along a sheet that runs radially stays on it.  NULL: the |dw| rule. */
static size_t pipeline_count_winding_shortcut_faces(const float *verts,
                                                    const int32_t *faces,
                                                    size_t nf,
                                                    const BpaReconGate *gate,
                                                    double tol,
                                                    SurfIndex_T on_surface,
                                                    double *out_max_abs_dw)
{
    size_t bad = 0;
    double max_abs_dw = 0.0;
    if (!verts || !faces || !gate || !(gate->pitch > 0.0)) {
        if (out_max_abs_dw) *out_max_abs_dw = 0.0;
        return 0;
    }
    for (size_t i = 0; i < nf; i++) {
        const int32_t *f = &faces[i*3];
        double d[3];
        d[0] = fabs(pipeline_winding_edge_delta(
            verts, (size_t)f[0], (size_t)f[1], gate));
        d[1] = fabs(pipeline_winding_edge_delta(
            verts, (size_t)f[1], (size_t)f[2], gate));
        d[2] = fabs(pipeline_winding_edge_delta(
            verts, (size_t)f[2], (size_t)f[0], gate));
        double md = d[0] > d[1] ? d[0] : d[1];
        if (d[2] > md) md = d[2];
        if (md > max_abs_dw) max_abs_dw = md;
        if (!(md > tol)) continue;
        int off = !on_surface;
        for (int e = 0; e < 3 && !off; e++) {
            if (!(d[e] > tol)) continue;
            size_t a = (size_t)f[e], b = (size_t)f[(e + 1) % 3];
            const double mid[3] = { 0.5 * ((double)verts[a*3+0] + verts[b*3+0]),
                                    0.5 * ((double)verts[a*3+1] + verts[b*3+1]),
                                    0.5 * ((double)verts[a*3+2] + verts[b*3+2]) };
            if (SurfIndex_closest(on_surface, mid, CVT_WIND_OFF_SURFACE_VOX, NULL, 0.0, NULL) < 0.0)
                off = 1;
        }
        if (off) bad++;
    }
    if (out_max_abs_dw) *out_max_abs_dw = max_abs_dw;
    return bad;
}

typedef struct {
    size_t face_components;
    size_t disk_components;
    size_t nondisk_components;
    size_t invalid_surface_components;
    size_t nonorientable_components;
    int64_t beta_1;
    int64_t beta_2;
    size_t minimal_generator_rank;
    int complete;
} PipelineTopologySignature;

/* Simplification is allowed to change sampling, never chart topology.  Keep a
 * compact signature from the full native invariant suite so CVT cannot
 * silently turn a disk into a pinched annulus (or merge/split face components).
 * Isolated vertices are deliberately excluded: a simplifier may discard unused
 * storage, but the triangle complex and its minimum generator rank must match. */
static int pipeline_topology_signature(const float *verts, size_t nv,
                                       const int32_t *faces, size_t nf,
                                       PipelineTopologySignature *out)
{
    TopologyAuditOptions options;
    TopologyAuditReport report;
    int rc;
    if (!faces || nf == 0 || !out) return -1;
    memset(out, 0, sizeof(*out));
    memset(&report, 0, sizeof(report));
    TopologyAudit_options_default(&options);
    rc = TopologyAudit_analyze(verts, nv, faces, nf, &options, &report);
    if (rc == 0) {
        out->face_components = report.face_components;
        out->disk_components = report.disk_components;
        out->nondisk_components = report.nondisk_components;
        out->invalid_surface_components = report.invalid_surface_components;
        out->nonorientable_components = report.nonorientable_components;
        out->beta_1 = report.beta_1;
        out->beta_2 = report.beta_2;
        out->minimal_generator_rank = report.minimal_generator_rank;
        out->complete = report.betti_complete &&
                        report.generator_basis_complete;
    }
    TopologyAudit_dispose(&report);
    return rc;
}

static int pipeline_topology_signature_equal(
    const PipelineTopologySignature *a,
    const PipelineTopologySignature *b)
{
    return a && b && a->complete && b->complete &&
           a->face_components == b->face_components &&
           a->disk_components == b->disk_components &&
           a->nondisk_components == b->nondisk_components &&
           a->invalid_surface_components == b->invalid_surface_components &&
           a->nonorientable_components == b->nonorientable_components &&
           a->beta_1 == b->beta_1 && a->beta_2 == b->beta_2 &&
           a->minimal_generator_rank == b->minimal_generator_rank;
}

/* Mid-Lloyd CVT probe (pipeline_constants.h CVT_PROBE_*; A/B scaffolding):
 * scores the dual of the current sites with the ladder's own certificates.
 * With CVT_PROBE_TRACE the scores are kept for the per-attempt "CVT-probe:"
 * line; with CVT_PROBE_ITER/CVT_PROBE_ABORT_BAD it may abandon the attempt. */
#define PIPELINE_CVT_PROBE_MAX 64
typedef struct {
    const BpaReconGate *gate;
    const PipelineTopologySignature *input_topology;
    SurfIndex_T on_surface;  /* the component's source (CVT_WIND_GEOMETRIC; NULL = |dw| alone) */
    int    trace;            /* CVT_PROBE_TRACE                               */
    int    abort_iter;       /* CVT_PROBE_ITER (0 = never abort)              */
    long long abort_above;   /* CVT_PROBE_ABORT_BAD (< 0 = never abort)       */
    int    abort_topo;       /* CVT_PROBE_ABORT_TOPO (0 off, 1 any, 2 safe)   */
    size_t attempt;          /* ladder attempt index of this CVT run          */
    size_t n;
    int    iter[PIPELINE_CVT_PROBE_MAX];
    size_t wind[PIPELINE_CVT_PROBE_MAX];
    int    topo[PIPELINE_CVT_PROBE_MAX];
    int    aborted;          /* 1 winding, 2 topology                         */
    size_t abort_bad;
} PipelineCvtProbe;

static int pipeline_cvt_probe(void *ctx, int iter, const float *verts,
                              size_t nv, const int32_t *faces, size_t nf)
{
    PipelineCvtProbe *c = (PipelineCvtProbe *)ctx;
    double max_abs_dw = 0.0;
    size_t bad = 0;
    int topo_changed = 1;
    if (!c || !c->gate) return 0;
    if (nf > 0)
        bad = pipeline_count_winding_shortcut_faces(verts, faces, nf, c->gate,
                                                    c->gate->tol, c->on_surface, &max_abs_dw);
    int at_abort = (c->abort_iter > 0 && iter == c->abort_iter);
    if (c->trace || (at_abort && c->abort_topo)) {
        PipelineTopologySignature sig;
        memset(&sig, 0, sizeof(sig));
        if (nf > 0 && c->input_topology &&
            pipeline_topology_signature(verts, nv, faces, nf, &sig) == 0 &&
            pipeline_topology_signature_equal(c->input_topology, &sig))
            topo_changed = 0;
    }
    if (c->trace) {
        if (c->n < PIPELINE_CVT_PROBE_MAX) {
            c->iter[c->n] = iter;
            c->wind[c->n] = bad;
            c->topo[c->n] = topo_changed;
            c->n++;
        }
    }
    if (!at_abort) return 0;
    int wind_abort = (c->abort_above >= 0 && bad > (size_t)c->abort_above);
    int topo_abort = (c->abort_topo != 0 && topo_changed);
    if (c->abort_topo == 2 && c->attempt >= (size_t)CVT_TOPOLOGY_MAX_RETRIES) {
        /* no topology retry left: an early topology change may still
         * recover, so only a winding failure on an intact topology aborts */
        topo_abort = 0;
        if (topo_changed) wind_abort = 0;
    }
    if (topo_abort) {
        c->aborted = 2;
        c->abort_bad = bad;
        return 1;
    }
    if (wind_abort) {
        c->aborted = 1;
        c->abort_bad = bad;
        return 1;
    }
    return 0;
}

static int pipeline_env_double_strict(const char *name,double *out)
{
    const char *text=getenv(name);
    char *end=NULL;
    double value;
    if(!text||!*text) return 0;
    value=strtod(text,&end);
    if(!end||end==text||*end!='\0'||!isfinite(value)) return 0;
    *out=value;
    return 1;
}

/* CVT validation needs the scroll geometry even when the experimental BPA
 * growth anchor is deliberately disabled.  Historically both gates shared
 * BpaReconGate_from_env(), so --grow-wind-tol 0 accidentally disabled the CVT
 * transaction certificate as well and let winding-blind restricted Delaunay
 * reconnect neighbouring plies.  Parse the common axis/pitch independently;
 * VES_CVT_WIND_TOL controls only this atomic simplifier gate (default 0.30,
 * zero disables it). */
static int pipeline_wind_gate_from_env(
    BpaReconGate *out,const float origin_zyx[3],
    const char *tol_env,double default_tol)
{
    double tol=default_tol;
    const char *tol_text=tol_env?getenv(tol_env):NULL;
    memset(out,0,sizeof(*out));
    if(tol_text&&*tol_text){
        char *end=NULL;
        tol=strtod(tol_text,&end);
        if(!end||end==tol_text||*end!='\0'||!isfinite(tol)) return 0;
    }
    if(!(tol>0.0)||!pipeline_env_double_strict(
            "BPA_GROW_UMBILICUS_Y",&out->umb_y)||
       !pipeline_env_double_strict(
            "BPA_GROW_UMBILICUS_X",&out->umb_x)||
       !pipeline_env_double_strict(
            "BPA_GROW_WRAP_PITCH",&out->pitch)||
       !(out->pitch>0.0)) {
        memset(out,0,sizeof(*out));
        return 0;
    }
    out->tol=tol;
    if(origin_zyx){
        out->origin_z=(double)origin_zyx[0];
        out->origin_y=(double)origin_zyx[1];
        out->origin_x=(double)origin_zyx[2];
    }
    BpaReconGate_attach_axis(out);
    return 1;
}

static int pipeline_simplify_wind_gate_from_env(
    BpaReconGate *out,const float origin_zyx[3])
{
    return pipeline_wind_gate_from_env(
        out,origin_zyx,"VES_CVT_WIND_TOL",CVT_WIND_TOL_DEFAULT);
}

/* CVT's own uniform-spacing estimate is sqrt(2*area/nsites).  Invert that
 * relation so the default density is tied to the one physical scale that
 * matters here -- inter-wrap pitch -- instead of to whatever triangulation
 * density happened to arrive from BPA.  The winding certificate below remains
 * authoritative and increases the density if this first estimate is not safe. */
static size_t pipeline_cvt_pitch_sites(const ComponentMesh *m,double pitch)
{
    double area=0.0;
    double spacing;
    double nsites;
    size_t target;
    pipeline_component_support(m,&area,NULL);
    spacing=CVT_TARGET_SPACING_PITCH*pitch;
    if(!(area>0.0)||!(spacing>0.0)||!isfinite(area)||!isfinite(spacing))
        return CVT_MIN_SITES;
    nsites=ceil(2.0*area/(spacing*spacing));
    if(nsites>(double)m->nf) target=m->nf;
    else target=(size_t)nsites;
    if(target<CVT_MIN_SITES) target=CVT_MIN_SITES;
    if(target>m->nf) target=m->nf;
    return target;
}

/* CVT_FALLBACK_ISOTROPIC: the Botsch-Kobbelt coarsening of a component whose CVT ladder was rejected.  The first
 * level's edge gives the CVT target density: 2 * area / spacing^2 sites make about 4 * area / spacing^2 faces, the
 * equilateral count of an edge spacing / 3^(1/4); the next levels halve it.  The first result with the input's
 * topology signature and no winding-shortcut face is returned (0); -1 keeps the source. */
static int pipeline_cvt_fallback(Arena_T arena, const ComponentMesh *cm,
                                 const PipelineTopologySignature *input_topology,
                                 const BpaReconGate *gate, SurfIndex_T on_surface,
                                 size_t target_ns, size_t comp,
                                 float **out_v, size_t *out_nv, int32_t **out_f, size_t *out_nf)
{
    double area = 0.0, edge = 0.0;
    pipeline_component_support(cm, &area, NULL);
    if (gate && gate->pitch > 0.0)
        edge = CVT_TARGET_SPACING_PITCH * gate->pitch / pow(3.0, 0.25);
    else if (target_ns > 0 && area > 0.0)
        edge = sqrt(area / (0.4330127018922193 * 2.0 * (double)target_ns));
    if (!(edge > 0.0) || !isfinite(edge)) return -1;
    for (int lev = 0; lev < CVT_FALLBACK_LEVELS; lev++) {
        Arena_Mark mark = Arena_save(arena);
        RemeshOpts ro;
        Remesh_default_opts(&ro);
        ro.target_edge_len = (float)(edge / (double)(1 << lev));
        ro.coarsen = 1;
        ro.boundary_collapse = 1;
        ro.split_ratio = 4.0f / 3.0f;
        ro.collapse_ratio = 0.8f;
        ro.n_iters = CVT_FALLBACK_ITERS;
        ro.relax_lambda = CVT_FALLBACK_RELAX;
        ro.reproject = REMESH_REPROJECT_SOURCE;
        float *bv = NULL;
        int32_t *bf = NULL;
        size_t bnv = 0, bnf = 0, bad = 0;
        double dw = 0.0, t0 = now_sec();
        int rc = Remesh_isotropic(arena, cm->verts, cm->nv, cm->faces, cm->nf, NULL, &ro,
                                  &bv, &bnv, &bf, &bnf);
        PipelineTopologySignature sig;
        memset(&sig, 0, sizeof(sig));
        int topo_ok = rc == 0 && bnf > 0 &&
                      pipeline_topology_signature(bv, bnv, bf, bnf, &sig) == 0 &&
                      pipeline_topology_signature_equal(input_topology, &sig);
        if (topo_ok && gate)
            bad = pipeline_count_winding_shortcut_faces(bv, bf, bnf, gate, gate->tol, on_surface, &dw);
        int ok = topo_ok && bad == 0;
        fprintf(stderr,
                "    CVT-fallback: comp %zu isotropic edge %.2f vox: %zu f -> %zu f, %s, "
                "%zu cross-winding face(s), %.3fs%s\n",
                comp, (double)ro.target_edge_len, cm->nf, bnf,
                rc != 0 ? "returned the input" : (topo_ok ? "topology same" : "topology changed"),
                bad, elapsed_since(t0), ok ? " ACCEPTED" : "");
        if (ok) {
            *out_v = bv; *out_nv = bnv; *out_f = bf; *out_nf = bnf;
            return 0;
        }
        Arena_restore(arena, mark);
    }
    return -1;
}

/* Hole triangulation is geometric in exactly the same way CVT is: a long
 * chart boundary can be locally valid while a Euclidean CDT diagonal jumps
 * straight into another winding. Keep its switch independent from CVT so an
 * ablation can disable either transaction certificate without silently
 * disabling the other. */
static int pipeline_holefill_wind_gate_from_env(
    BpaReconGate *out,const float origin_zyx[3])
{
    return pipeline_wind_gate_from_env(
        out,origin_zyx,"VES_HOLEFILL_WIND_TOL",0.70);
}

static int pipeline_delamination_merge_experiment_enabled(void)
{
    return 0;
}

/* Read an env var as a double, falling back to `dflt` when unset/unparsable.
 * Lets the Step 1c developability-cut knobs be swept without a rebuild. */
static double env_d(const char *name, double dflt)
{
    const char *s = getenv(name);
    if (!s || !*s) return dflt;
    char *end = NULL;
    double v = strtod(s, &end);
    return (end && end != s) ? v : dflt;
}

static int pipeline_parse_cube_origin(const PipelineInput *in,
                                      float out_zyx[3])
{
    int z = 0, y = 0, x = 0;
    if (in->cube_id &&
        sscanf(in->cube_id, "z%d_y%d_x%d", &z, &y, &x) == 3) {
        out_zyx[0] = (float)z;
        out_zyx[1] = (float)y;
        out_zyx[2] = (float)x;
        return 0;
    }
    if (in->vol_in) {
        out_zyx[0] = (float)in->cube_origin_zyx[0];
        out_zyx[1] = (float)in->cube_origin_zyx[1];
        out_zyx[2] = (float)in->cube_origin_zyx[2];
        return 0;
    }
    return -1;
}

static int pipeline_file_exists(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

/* Resolve the ORIGINAL texture source independently of the nnU-Net input.
 * VES_RAW_DIR is authoritative.  For the on-disk cube layout, the ordinary
 * input path is .../cubes_PRED/<cube>.tif and the raw sibling is
 * .../cubes_RAW/<cube>.tif. */
static int pipeline_resolve_raw_dir(const PipelineInput *in,
                                    char *out, size_t cap)
{
    const char *override = getenv("VES_RAW_DIR");
    const char *source = NULL;
    if (override && *override) {
        snprintf(out, cap, "%s", override);
    } else {
        source = in->pred_dir;
        if (!source || !*source) source = in->tiff_path;
        if (!source || !*source) return -1;
        snprintf(out, cap, "%s", source);
        if (source == in->tiff_path) {
            char *slash = NULL;
            for (char *p = out; *p; p++)
                if (*p == '/' || *p == '\\') slash = p;
            if (slash) *slash = '\0';
            else snprintf(out, cap, ".");
        }
        char *leaf = out;
        for (char *p = out; *p; p++)
            if (*p == '/' || *p == '\\') leaf = p + 1;
        if (strcmp(leaf, "cubes_PRED") != 0) return -1;
        snprintf(leaf, cap - (size_t)(leaf - out), "cubes_RAW");
    }

    if (!in->cube_id || !*in->cube_id) return -1;
    char probe[2304];
    snprintf(probe, sizeof(probe), "%s/%s.tif", out, in->cube_id);
    return pipeline_file_exists(probe) ? 0 : -1;
}

/* write_obj: the text OBJs beside the VMESH (DumpObj_write_meshes); the user,
 * 2026-10-25: VMESH only unless --full-dumps asks for the debug set. */
static int dump_stage_mesh(Arena_T arena,
                           const char *dump_dir, const char *cube_id,
                           const char *stage,
                           ComponentMesh *meshes, size_t n_meshes,
                           int write_obj)
{
    if (!dump_dir || !cube_id || n_meshes == 0) return 0;
    char cube_dir[512];
    char stage_dir[1024];
    snprintf(cube_dir, sizeof(cube_dir), "%s/%s", dump_dir, cube_id);
    snprintf(stage_dir, sizeof(stage_dir), "%s/%s_%s",
             cube_dir, cube_id, stage);
    DumpObj_ensure_dir(dump_dir);
    DumpObj_ensure_dir(cube_dir);
    DumpObj_ensure_dir(stage_dir);
    DumpObj_write_meshes(arena, stage_dir, cube_id, stage,
                         meshes, n_meshes, write_obj);
    return 0;
}

/* An intermediate stage: dump_dir is non-NULL only under --full-dumps, the
 * explicit debug opt-in, which keeps its OBJs. */
static int dump_stage(Arena_T arena,
                      const char *dump_dir, const char *cube_id,
                      const char *stage,
                      ComponentMesh *meshes, size_t n_meshes)
{
    return dump_stage_mesh(arena, dump_dir, cube_id, stage, meshes, n_meshes, 1);
}

/* Dump the per-component point clouds (the LOP/MLS images) of a stage as point
 * OBJs, one per component, into <dump_dir>/<cube_id>/<cube_id>_<stage>/. World-
 * shifted via cube_id (same convention as dump_stage). */
static void dump_cloud_stage(Arena_T arena,
                             const char *dump_dir, const char *cube_id,
                             const char *stage,
                             const MeshResplitCloud *clouds, size_t n)
{
    if (!dump_dir || !cube_id || !clouds || n == 0) return;
    char cube_dir[512], stage_dir[1024];
    snprintf(cube_dir, sizeof cube_dir, "%s/%s", dump_dir, cube_id);
    snprintf(stage_dir, sizeof stage_dir, "%s/%s_%s", cube_dir, cube_id, stage);
    DumpObj_ensure_dir(dump_dir);
    DumpObj_ensure_dir(cube_dir);
    DumpObj_ensure_dir(stage_dir);
    for (size_t i = 0; i < n; i++) {
        if (clouds[i].n == 0) continue;
        char path[1280];
        /* post-MLS: the LOP/MLS image that feeds BPA. */
        if (clouds[i].lop_pts) {
            snprintf(path, sizeof path, "%s/%s_%s_%03zu.obj",
                     stage_dir, cube_id, stage, i);
            DumpObj_write_points_world(arena, path, cube_id,
                                       clouds[i].lop_pts, NULL, clouds[i].n);
        }
        /* pre-MLS: the raw voxel-center cloud before LOP (sibling _pre file). */
        if (clouds[i].orig_pts) {
            snprintf(path, sizeof path, "%s/%s_%s_pre%03zu.obj",
                     stage_dir, cube_id, stage, i);
            DumpObj_write_points_world(arena, path, cube_id,
                                       clouds[i].orig_pts, NULL, clouds[i].n);
        }
    }
}

typedef struct PipelineCdtFillContext {
    BpaReconGate wind_gate;
    int wind_armed;
    size_t rejected_components;
    size_t rejected_bad_faces;
    double rejected_max_abs_dw;
} PipelineCdtFillContext;

/* CDT/Liepa fill for the 4+ closed loops HoleFill_meshes leaves after the 3-loop
 * pass.  A ComponentMesh can contain several disconnected face-components
 * after re-surfacing, so chart mode preserves one perimeter for EACH connected
 * chart and fills only its secondary cycles.  The former global-largest-loop
 * rule capped the perimeters of smaller sibling charts into closed spheres.
 *
 * The whole component transaction is snapshotted when calibrated winding is
 * available. HoleFill_process_ex may fill several secondary loops in one call;
 * accepting any one cross-wrap CDT diagonal would poison the chart, so reject
 * that atomic candidate and retain the exact pre-CDT component. The earlier
 * exact 3-loop pass is unaffected: it adds no edge and therefore cannot create
 * a new edge winding delta. */
static int pipeline_cdt_fill(Arena_T arena, ComponentMesh *cm, void *user)
{
    PipelineCdtFillContext *ctx=(PipelineCdtFillContext *)user;
    ComponentMesh before;
    size_t bad_before=0,bad_after=0;
    double max_before=0.0,max_after=0.0;
    int rc;
    if (cm->nf < 100) return -1;
    before=*cm;
    if(ctx&&ctx->wind_armed){
        size_t vb=cm->nv*3*sizeof(float);
        size_t fb=cm->nf*3*sizeof(int32_t);
        float *saved_v=(float *)ARENA_ALLOC(arena,(size_t)(vb?vb:1));
        int32_t *saved_f=(int32_t *)ARENA_ALLOC(arena,(size_t)(fb?fb:1));
        memcpy(saved_v,cm->verts,vb);
        memcpy(saved_f,cm->faces,fb);
        before.verts=saved_v;
        before.faces=saved_f;
        bad_before=pipeline_count_winding_shortcut_faces(
            saved_v,saved_f,before.nf,&ctx->wind_gate,
            ctx->wind_gate.tol,NULL,&max_before);
    }
    size_t n_loops = 0, n_interior = 0, n_filled = 0;
    rc=HoleFill_process_ex(arena, &cm->verts, &cm->faces,
                           &cm->nv, &cm->nf, NULL,
                           2 /* one preserved perimeter per chart */,
                           &n_loops, &n_interior, &n_filled);
    if(rc==0&&ctx&&ctx->wind_armed){
        bad_after=pipeline_count_winding_shortcut_faces(
            cm->verts,cm->faces,cm->nf,&ctx->wind_gate,
            ctx->wind_gate.tol,NULL,&max_after);
        if(bad_after>bad_before){
            size_t introduced=bad_after-bad_before;
            *cm=before;
            cm->self=cm;
            ctx->rejected_components++;
            ctx->rejected_bad_faces+=introduced;
            if(max_after>ctx->rejected_max_abs_dw)
                ctx->rejected_max_abs_dw=max_after;
            fprintf(stderr,
                "  [hole_fill] winding certificate rejected comp %d CDT "
                "transaction: bad faces %zu -> %zu (+%zu), "
                "max|dw| %.3f (tol %.3f); retained pre-CDT chart\n",
                cm->comp_id,bad_before,bad_after,introduced,max_after,
                ctx->wind_gate.tol);
            return -1;
        }
    }
    return rc;
}

int pipeline_process_cube(Arena_T arena,
                          const PipelineInput *in,
                          PipelineOutput *out)
{
    assert(arena && in && out);

    memset(out, 0, sizeof(*out));

    /* Meshing is stable: only finals are exported unless --full-dumps explicitly
     * enables debug stages. Apply the same gate to extraction and overlap
     * diagnostics, including inherited environment-variable destinations. */
    const char *stage_dump_dir = in->full_dumps ? in->dump_dir : NULL;
    PredRectoField recto_field = {0};
    PredRectoField *recto = NULL;
    if (in->surface_f0_inner) {
        float origin[3] = {0.0f, 0.0f, 0.0f};
        if (pipeline_parse_cube_origin(in, origin) != 0 ||
            !pipeline_wind_gate_from_env(&recto_field.axis, origin, NULL, CVT_WIND_TOL_DEFAULT)) {
            fprintf(stderr, "F0-inner requires a source origin, umbilicus and wrap pitch\n");
            return -1;
        }
        recto = &recto_field;
    }

    /* Opt-in calibration path for a small two-label delamination merge.  The
     * healed topology is fitted to ORIGINAL cubes_RAW material.  The padded
     * nnU-Net prediction is loaded only as a loose post-fit safety prior.  The
     * ordinary multicut split remains the fallback on every load or gate
     * failure. */
    /* Keep the failed merge oracle in-tree, but make production activation
     * impossible even when a stale caller exports VES_OVERLAP_MERGE. */
    OverlapSepOptions overlap_options;
    const OverlapSepOptions *overlap_options_ptr = NULL;
    char merge_raw_dir[2048] = {0};
    const char *merge_request = getenv("VES_OVERLAP_MERGE");
    memset(&overlap_options, 0, sizeof(overlap_options));
    if (pipeline_delamination_merge_experiment_enabled() &&
        merge_request && *merge_request) {
        float merge_world_offset[3] = {0.0f, 0.0f, 0.0f};
        int have_raw = pipeline_resolve_raw_dir(
            in, merge_raw_dir, sizeof(merge_raw_dir)) == 0 &&
            pipeline_parse_cube_origin(in, merge_world_offset) == 0;
        const uint8_t *merge_pred = NULL;
        size_t merge_D = 0, merge_H = 0, merge_W = 0;
        float merge_pred_offset[3] = {0.0f, 0.0f, 0.0f};
        if (in->vol_in && in->p_size_in > 0) {
            merge_pred = in->vol_in;
            merge_D = merge_H = merge_W = (size_t)in->p_size_in;
            merge_pred_offset[0] = (float)in->halo_voxels;
            merge_pred_offset[1] = (float)in->halo_voxels;
            merge_pred_offset[2] = (float)in->halo_voxels;
        } else if (in->halo_voxels > 0 && in->pred_dir && in->cube_id &&
                   in->cube_D == in->cube_H && in->cube_D == in->cube_W) {
            uint8_t *loaded = NULL;
            int p_size = 0;
            int64_t padded_origin[3] = {0, 0, 0};
            if (HaloLoader_load(arena, in->pred_dir, in->cube_id,
                                in->cube_D, in->halo_voxels,
                                &loaded, &p_size, padded_origin) == 0) {
                merge_pred = loaded;
                merge_D = merge_H = merge_W = (size_t)p_size;
                merge_pred_offset[0] = (float)in->halo_voxels;
                merge_pred_offset[1] = (float)in->halo_voxels;
                merge_pred_offset[2] = (float)in->halo_voxels;
            }
        } else if (in->tiff_path) {
            uint8_t *loaded = NULL;
            int d = 0, h = 0, w = 0;
            if (TiffIO_load(arena, in->tiff_path,
                            &loaded, &d, &h, &w) == 0) {
                merge_pred = loaded;
                merge_D = (size_t)d;
                merge_H = (size_t)h;
                merge_W = (size_t)w;
            }
        }

        if (have_raw) {
            overlap_options.enable_delamination_merge = 1;
            overlap_options.pred_vol = merge_pred;
            overlap_options.pred_D = merge_D;
            overlap_options.pred_H = merge_H;
            overlap_options.pred_W = merge_W;
            memcpy(overlap_options.pred_offset, merge_pred_offset,
                   sizeof(merge_pred_offset));
            overlap_options.pred_safety_distance =
                (float)env_d("VES_OVERLAP_MERGE_PRED_SAFETY", 8.0);
            overlap_options.raw_dir = merge_raw_dir;
            overlap_options.raw_chunk = (long)env_d(
                "VES_OVERLAP_MERGE_RAW_CHUNK", 128.0);
            memcpy(overlap_options.world_offset, merge_world_offset,
                   sizeof(merge_world_offset));
            overlap_options.raw_snap_reach =
                (float)env_d("VES_OVERLAP_MERGE_RAW_REACH", 8.0);
            overlap_options.raw_snap_alpha =
                (float)env_d("VES_OVERLAP_MERGE_RAW_ALPHA", 0.10);
            overlap_options.raw_quilt_weight =
                (float)env_d("VES_OVERLAP_MERGE_RAW_QUILT", 250.0);
            overlap_options_ptr = &overlap_options;
            fprintf(stderr,
                    "  Delamination merge calibration enabled "
                    "(raw=%s origin=%.0f,%.0f,%.0f; "
                    "prediction-safety=%s%zux%zux%zu)\n",
                    merge_raw_dir,
                    merge_world_offset[0], merge_world_offset[1],
                    merge_world_offset[2], merge_pred ? "" : "unavailable ",
                    merge_D, merge_H, merge_W);
        } else {
            fprintf(stderr,
                    "  Delamination merge requested but original cubes_RAW "
                    "source/origin is unavailable; retaining split-only "
                    "behavior\n");
        }
    } else if (merge_request && *merge_request) {
        fprintf(stderr,
                "  Delamination merge experiment is hard-disabled; "
                "retaining multicut split behavior\n");
    }
    {
        const char *overlap_debug = getenv("VES_OVERLAP_DEBUG_DIR");
        if (in->full_dumps && overlap_debug && *overlap_debug) {
            DumpObj_ensure_dir(overlap_debug);
            OverlapSep_set_debug_dir(overlap_debug);
        } else {
            OverlapSep_set_debug_dir(NULL);
        }
    }

    /* MeshExtract_run takes the cube-scoped dump dir (<dump_dir>/<cube_id>),
     * not the top-level dump dir. Materialize that path here and ensure
     * the directory exists. */
    char cube_dump_dir[1024] = {0};
    const char *mesh_dump_dir = NULL;
    if (stage_dump_dir && in->cube_id) {
        snprintf(cube_dump_dir, sizeof(cube_dump_dir), "%s/%s",
                 stage_dump_dir, in->cube_id);
        DumpObj_ensure_dir(stage_dump_dir);
        DumpObj_ensure_dir(cube_dump_dir);
        mesh_dump_dir = cube_dump_dir;
    }

    /* ---- Step 0: MC + LOP + per-vert backface cull. ---- */
    double t0 = now_sec();
    MeshResplitCloud *clouds = NULL;
    int rc = MeshExtract_run(arena, in->tiff_path,
                             in->pred_dir,
                             in->halo_voxels,
                             (size_t)in->cube_D, (size_t)in->cube_H,
                             (size_t)in->cube_W, in->n_threads,
                             mesh_dump_dir,
                             (in->halo_voxels > 0 || in->dump_dir)
                                 ? in->cube_id : NULL,
                             pipeline_cloud_inset(in->trim_inset, pipeline_clip_mode(in)),
                             in->vol_in, in->p_size_in,
                             in->vol_in ? in->cube_origin_zyx : NULL,
                             recto,
                             &out->meshes, &out->n_meshes, &clouds);
    out->t_extract = elapsed_since(t0);
    if (rc != 0 || out->n_meshes == 0) {
        /* A clean extraction that finds nothing meshable (sparse grid-edge
         * cube) is a VALID EMPTY RESULT, not a failure: return 0 with no
         * outputs, so the weld sees a missing cube (already legal).  Only a
         * real extraction error propagates nonzero. */
        fprintf(stderr, "  pipeline_cube: Step 0 produced no meshes%s\n",
                rc == 0 ? " (sparse input; clean empty result)" : "");
        return rc;
    }
    fprintf(stderr, "  Extract: %zu components (%.3fs)\n",
            out->n_meshes, out->t_extract);
    dump_cloud_stage(arena, stage_dump_dir, in->cube_id, "step0_mls",
                     clouds, out->n_meshes);
    dump_stage(arena, stage_dump_dir, in->cube_id, "step1_bpa",
               out->meshes, out->n_meshes);

    /* ---- Step 1b: connectivity re-split. A voxel-CC can hold several
     * disconnected surface sheets surfaced together; the merged LOP leaves
     * cross-sheet artifacts that make Step 2 over-split. Separate each into its
     * real connectivity-components and re-LOP/re-BPA each from the ORIGINAL
     * voxel-center points so Step 2 sees clean single sheets. The per-output
     * labelled point clouds (rclouds, index-aligned with out->meshes) flow into
     * Step 2 so the bridge-cut/overlap output can be re-LOP'd from originals too
     * (Step 4). ---- */
    MeshResplitCloud *rclouds = NULL;
    {
        double tr = now_sec();
        char resplit_dump_dir[1024] = {0};
        MeshResplitDump rdump = {0};
        if (stage_dump_dir && in->cube_id) {
            snprintf(resplit_dump_dir, sizeof resplit_dump_dir, "%s/%s",
                     stage_dump_dir, in->cube_id);
            rdump.dir = resplit_dump_dir; rdump.cube_id = in->cube_id;
            rdump.cc_stage = "step2_cc"; rdump.mls_stage = "step3_mls";
        }
        ComponentMesh *rs = NULL; size_t n_rs = 0;
        if (MeshResplit_run(arena, out->meshes, out->n_meshes, clouds,
                            in->n_threads, stage_dump_dir ? &rdump : NULL,
                            &rs, &n_rs, &rclouds) == 0 && n_rs > 0) {
            if (n_rs != out->n_meshes)
                fprintf(stderr, "  Resplit: %zu -> %zu components (%.3fs)\n",
                        out->n_meshes, n_rs, elapsed_since(tr));
            out->meshes = rs;
            out->n_meshes = n_rs;
        } else {
            rclouds = NULL;   /* keep rclouds aligned with out->meshes */
        }
        dump_stage(arena, stage_dump_dir, in->cube_id, "step4_bpa",
                   out->meshes, out->n_meshes);
    }

    /* ---- Step 1b-peel: stacked-wrap separator (src/split/depth_peel.c) ----
     * BPA (rho=1.2, no inter-wrap clearance) can fuse papyrus wraps ~2-3 vox apart
     * into ONE component -- a stack of near-parallel sheets the connectivity
     * re-split above cannot break (it is one component) and developability cannot
     * see (each wrap is locally flat, lambda ~ 0). The cheap separable signal is
     * DEPTH along the surface normal: only an inter-wrap bridge edge jumps across
     * the gap. DepthPeel_process cuts those edges and returns the connected layers;
     * a single sheet (however folded) has no such jump and passes through (the
     * self-gate). Each peeled layer is re-LOP'd from its OWN verts (resurface_own --
     * NOT re-labelling the parent cloud, whose 1.5-vox margin would re-merge the
     * 2-3 vox layers). Whatever DepthPeel can't cleanly bin (a strongly curved
     * stack) falls through to Step 2's overlap-sep unchanged. The wall-guard in BPA
     * prevents many fusions upstream; this catches the compacted ones it can't.
     * Env-overridable; VES_DEPTHPEEL_OFF disables the stage. ---- */
    if (!getenv("VES_DEPTHPEEL_OFF")) {
        double tdp = now_sec();
        double dp_gap = env_d("DEPTH_PEEL_MIN_GAP_VOX", DEPTH_PEEL_MIN_GAP_VOX);
        double dp_dil = env_d("DEPTH_PEEL_GAP_DEPTH",   DEPTH_PEEL_GAP_DEPTH);

        size_t n_in = out->n_meshes;
        size_t cap  = n_in * 4 + 16, cnt = 0;
        ComponentMesh    *acc  = (ComponentMesh *)ARENA_ALLOC(
            arena, (size_t)(cap * sizeof(ComponentMesh)));
        MeshResplitCloud *accc = (MeshResplitCloud *)ARENA_ALLOC(
            arena, (size_t)(cap * sizeof(MeshResplitCloud)));
        MeshResplitCloud zerocl; memset(&zerocl, 0, sizeof zerocl);
        size_t n_peeled = 0, n_layers = 0;

        #define DP_ENSURE() do { if (cnt >= cap) { size_t nc = cap * 2;          \
            ComponentMesh *na = (ComponentMesh *)ARENA_ALLOC(arena,              \
                (size_t)(nc * sizeof(ComponentMesh)));                            \
            memcpy(na, acc, cnt * sizeof(ComponentMesh));                        \
            for (size_t _i = 0; _i < cnt; _i++) na[_i].self = &na[_i]; acc = na; \
            MeshResplitCloud *nq = (MeshResplitCloud *)ARENA_ALLOC(arena,        \
                (size_t)(nc * sizeof(MeshResplitCloud)));                         \
            memcpy(nq, accc, cnt * sizeof(MeshResplitCloud)); accc = nq;         \
            cap = nc; } } while (0)
        #define DP_EMIT(MSH, CLD) do { DP_ENSURE();                             \
            acc[cnt] = (MSH); acc[cnt].self = &acc[cnt];                        \
            acc[cnt].comp_id = (int)(cnt + 1);                                  \
            accc[cnt] = (CLD); cnt++; } while (0)

        for (size_t i = 0; i < n_in; i++) {
            ComponentMesh    *cm = &out->meshes[i];
            MeshResplitCloud *cl = rclouds ? &rclouds[i] : NULL;

            ComponentMesh *pieces = NULL; size_t n_pc = 0;
            int split = 0;
            if (DepthPeel_process(arena, cm, dp_gap, dp_dil,
                                  DEPTH_PEEL_MIN_COMP_VERTS, &pieces, &n_pc) == 0
                && n_pc > 1) {
                /* re-LOP each peeled layer from its OWN verts (clean the ragged cut
                 * boundary); the layers are already separate ComponentMeshes, so
                 * hole-fill cannot re-bridge them. Emit with an empty cloud (n=0) so
                 * Step 4's re-LOP -- which would relabel a parent cloud and re-merge
                 * the close layers -- skips them, exactly as DevCut does for its own
                 * pieces. */
                for (size_t k = 0; k < n_pc; k++) {
                    MeshResplit_resurface_own(arena, &pieces[k],
                        (cl && cl->n > 0) ? cl->cell_origin : NULL,
                        MLS_RESPLIT_ITERS);
                    DP_EMIT(pieces[k], zerocl);
                }
                n_peeled++; n_layers += n_pc; split = 1;
                fprintf(stderr, "    DepthPeel: comp %zu -> %zu layers\n", i, n_pc);
            }
            if (!split)
                DP_EMIT(*cm, cl ? *cl : zerocl);
        }
        #undef DP_EMIT
        #undef DP_ENSURE

        out->meshes = acc; out->n_meshes = cnt;
        rclouds = accc;
        fprintf(stderr,
            "  DepthPeel: %zu -> %zu components (%zu stack(s) peeled into %zu "
            "layers, %.3fs)\n", n_in, cnt, n_peeled, n_layers, elapsed_since(tdp));
        dump_stage(arena, stage_dump_dir, in->cube_id, "step1b_peel",
                   out->meshes, out->n_meshes);
    }

    /* ---- Step 1c: developability cut (Stein/Grinspun/Crane 2018, sec 4.4) ----
     * The FIRST splitter, ahead of bridge-cut/overlap. Per component, threshold
     * the per-vertex Crane energy lambda_v on the raw mesh and cut THROUGH the
     * non-developable seam (DevCut_process). A clean wrap is developable
     * (lambda ~ 0, like a rolled cylinder) so it has no spanning seam and passes
     * through untouched -- the "NO intra-sheet split" self-gate. When a component
     * does split, re-LOP each new piece from its OWN labelled points (re-MLS +
     * re-BPA via MeshResplit_remesh_pieces) and KEEP the split only if every
     * re-LOP'd piece is measurably more developable than the parent (the
     * lambda-energy gate). Components left un-split (or gate-rejected) fall
     * through to Step 2's bridge-cut/overlap unchanged -- which also run on the
     * accepted pieces (they self-gate to no-ops on clean sheets). Knobs are
     * env-overridable for calibration; VES_DEVCUT_OFF disables the stage. */
    if (!getenv("VES_DEVCUT_OFF")) {
        double tdc = now_sec();
        double dc_eps    = env_d("DEV_CUT_EPS",           DEV_CUT_EPS);
        double dc_gap    = env_d("DEV_CUT_GAP_DEPTH",     DEV_CUT_GAP_DEPTH);
        double dc_margin = env_d("DEV_CUT_GATE_MARGIN",   DEV_CUT_GATE_MARGIN);
        double dc_ceil   = env_d("DEV_CUT_GATE_ABS_CEIL", DEV_CUT_GATE_ABS_CEIL);

        size_t n_in = out->n_meshes;
        size_t cap  = n_in * 4 + 16, cnt = 0;
        ComponentMesh    *acc  = (ComponentMesh *)ARENA_ALLOC(
            arena, (size_t)(cap * sizeof(ComponentMesh)));
        MeshResplitCloud *accc = (MeshResplitCloud *)ARENA_ALLOC(
            arena, (size_t)(cap * sizeof(MeshResplitCloud)));
        MeshResplitCloud zerocl; memset(&zerocl, 0, sizeof zerocl);
        size_t n_cut = 0, n_gate_rej = 0;

        /* Opt-in calibration: log the per-cube developability distribution over
         * ALL input components (not just those that form a cuttable seam), so a
         * sweep shows whether a region is genuinely non-developable and how many
         * components clear the gate margin. Env DEV_CUT_CAL=1. */
        if (getenv("DEV_CUT_CAL")) {
            double mx = 0.0, sm = 0.0; size_t nge = 0;
            for (size_t i = 0; i < n_in; i++) {
                double pf = DevCut_nondev_fraction(arena, &out->meshes[i], dc_eps, NULL);
                if (pf > mx) mx = pf;
                sm += pf;
                if (pf >= dc_margin) nge++;
            }
            fprintf(stderr,
                "  DevCut-cal %s: ncomp=%zu max_nondev=%.4f mean_nondev=%.4f "
                "n_ge_margin=%zu (eps=%.3f margin=%.3f)\n",
                in->cube_id ? in->cube_id : "?", n_in, mx,
                n_in ? sm / (double)n_in : 0.0, nge, dc_eps, dc_margin);
        }

        #define DC_ENSURE() do { if (cnt >= cap) { size_t nc = cap * 2;          \
            ComponentMesh *na = (ComponentMesh *)ARENA_ALLOC(arena,              \
                (size_t)(nc * sizeof(ComponentMesh)));                            \
            memcpy(na, acc, cnt * sizeof(ComponentMesh));                        \
            for (size_t _i = 0; _i < cnt; _i++) na[_i].self = &na[_i]; acc = na; \
            MeshResplitCloud *nq = (MeshResplitCloud *)ARENA_ALLOC(arena,        \
                (size_t)(nc * sizeof(MeshResplitCloud)));                         \
            memcpy(nq, accc, cnt * sizeof(MeshResplitCloud)); accc = nq;         \
            cap = nc; } } while (0)
        #define DC_EMIT(MSH, CLD) do { DC_ENSURE();                             \
            acc[cnt] = (MSH); acc[cnt].self = &acc[cnt];                        \
            acc[cnt].comp_id = (int)(cnt + 1);                                  \
            accc[cnt] = (CLD); cnt++; } while (0)

        for (size_t i = 0; i < n_in; i++) {
            ComponentMesh    *cm = &out->meshes[i];
            MeshResplitCloud *cl = rclouds ? &rclouds[i] : NULL;

            ComponentMesh *pieces = NULL; size_t n_pc = 0;
            int accepted = 0;
            if (DevCut_process(arena, cm, dc_eps, dc_gap, DEV_CUT_MIN_COMP_VERTS,
                               &pieces, &n_pc) == 0 && n_pc > 1) {
                /* The accept test is worst_piece <= parent_nondev - margin, and a
                 * piece fraction is always >= 0, so a parent that is ALREADY more
                 * developable than the margin can never clear it. Measure the
                 * parent first (cheap -- no re-LOP) and skip the expensive
                 * speculative re-LOP+re-BPA whenever no cut could be accepted. On a
                 * clean scroll this is the common case (calibration 2026-06-05:
                 * all 15/100 4x5x5 candidates had parent_nondev < margin), and it
                 * is the lever that keeps DevCut near-free there while preserving
                 * the full gate on genuinely non-developable parents. */
                double pf = DevCut_nondev_fraction(arena, cm, dc_eps, NULL);
                if (pf < dc_margin) {
                    n_gate_rej++;
                    fprintf(stderr,
                        "    DevCut gate: comp %zu -> %zu pieces, parent_nondev="
                        "%.4f < margin %.3f -> reject (already developable; "
                        "re-LOP skipped)\n", i, n_pc, pf, dc_margin);
                } else {
                    /* re-LOP each piece from the parent's labelled ORIGINAL points
                     * (the margin-drop prevents vacuuming an adjacent close-wrap),
                     * which also yields aligned per-piece sub-clouds for Step 2/4. */
                    ComponentMesh    *rmesh = NULL; size_t n_rm = 0;
                    MeshResplitCloud *rcl   = NULL;
                    if (cl && cl->n > 0)
                        MeshResplit_remesh_pieces(arena, cl, pieces, n_pc, NULL, NULL,
                                                  &rmesh, &n_rm, &rcl);
                    if (!rmesh || n_rm < 2) { rmesh = pieces; n_rm = n_pc; rcl = NULL; }

                    /* lambda-energy gate: keep the split only if every re-LOP'd
                     * piece is more developable than the parent (and developable
                     * enough in absolute terms). */
                    double worst = 0.0;
                    for (size_t k = 0; k < n_rm; k++) {
                        double cf = DevCut_nondev_fraction(arena, &rmesh[k], dc_eps, NULL);
                        if (cf > worst) worst = cf;
                    }
                    if (worst + dc_margin <= pf && worst < dc_ceil) {
                        for (size_t k = 0; k < n_rm; k++)
                            DC_EMIT(rmesh[k], rcl ? rcl[k] : zerocl);
                        n_cut++;
                        accepted = 1;
                    } else {
                        n_gate_rej++;
                    }
                    fprintf(stderr,
                        "    DevCut gate: comp %zu -> %zu pieces, parent_nondev=%.4f "
                        "worst_piece=%.4f (margin %.3f ceil %.3f) -> %s\n",
                        i, n_rm, pf, worst, dc_margin, dc_ceil,
                        accepted ? "ACCEPT" : "reject");
                }
            }
            if (!accepted)
                DC_EMIT(*cm, cl ? *cl : zerocl);
        }
        #undef DC_EMIT
        #undef DC_ENSURE

        out->meshes = acc; out->n_meshes = cnt;
        rclouds = accc;
        fprintf(stderr,
            "  DevCut: %zu -> %zu components (%zu cut, %zu gate-rejected, "
            "%.3fs)\n", n_in, cnt, n_cut, n_gate_rej, elapsed_since(tdc));
        dump_stage(arena, stage_dump_dir, in->cube_id, "step1c_devcut",
                   out->meshes, out->n_meshes);
    }

    /* ---- Step 2: Bridge cut (oracle-gated; recursive Edmonds-Karp) ----
     * MC + per-vert-cull can leave two physically distinct sheets joined
     * by a thin bridge (nnUNet predicts a few stray voxels connecting two
     * wraps; MC then produces them as one connected component). The
     * Oracle's UV-grid raycast counts sheets per component; for any
     * multi-sheet component, BridgeCut runs vertex-split max-flow to find
     * the thinnest neck and severs it (with a CUT_GAP_DEPTH exclusion zone
     * so no ragged edges remain). Recursive up to BRIDGE_MAX_DEPTH levels.
     * Single-sheet components pass through unchanged (Oracle early-exit). */
    {
        double tb = now_sec();
        size_t total_in = out->n_meshes;
        size_t cap = total_in * 8 + 16;
        ComponentMesh *split_meshes = (ComponentMesh *)ARENA_ALLOC(
            arena, (size_t)(cap * sizeof(ComponentMesh)));
        size_t *range = (size_t *)ARENA_ALLOC(
            arena, (size_t)((total_in + 1) * sizeof(size_t)));
        size_t total_out = 0;
        size_t n_bridge = 0, n_ovl = 0, n_resurf = 0;
        size_t n_ovl_owned_micro = 0, f_ovl_owned_micro = 0;

        /* Per-component split deadlines. The hardcoded 30s discards the lifted
         * multicut's RESULT on huge fused-wrap clumps: the deadline is only
         * checked AFTER the solve, so on an ~888k-face stacked-wrap blob the
         * multicut runs to completion (~71s, a valid 46-cluster cut) and then
         * gets thrown away by return_unchanged -- the whole stack flows on
         * UNCUT. Env-overridable so a monster cube can be re-run without a
         * rebuild; default behaviour unchanged. */
        double bridge_timeout  = env_d("BRIDGE_TIMEOUT_SEC",  30.0);
        double overlap_timeout = env_d("OVERLAP_TIMEOUT_SEC", 30.0);

        /* Phase A: topological split (oracle-gated bridge-cut + overlap) into
         * pieces; remember each input component's piece range for the step-4
         * re-LOP below. */
        for (size_t i = 0; i < total_in; i++) {
            ComponentMesh *cm = &out->meshes[i];
            range[i] = total_out;
            ComponentMesh *subs = NULL;
            size_t n_subs = 0;
            int brc = BridgeCut_process(arena, cm,
                                         ORACLE_UV_GRID_SIZE,
                                         bridge_timeout,
                                         &subs, &n_subs);
            if (brc != 0 || n_subs == 0) {
                subs = cm;
                n_subs = 1;
            }
            if (n_subs > 1) n_bridge++;
            for (size_t j = 0; j < n_subs; j++) {
                /* Overlap separator (Limper lifted multicut): split the broad
                 * close-wrap overlaps that BridgeCut's thin-neck flow and the
                 * oracle's 10-vox gap both miss -- two wraps ~2-3 vox apart
                 * that BPA welded with many small triangles. Self-gates:
                 * returns the piece unchanged when it finds no projected
                 * triangle overlaps (a single sheet doesn't self-overlap along
                 * its own PCA normal). */
                ComponentMesh *osub = NULL;
                size_t n_osub = 0;
                int orc = OverlapSep_process_ex(
                    arena, &subs[j], 0, in->n_threads, overlap_timeout,
                    overlap_options_ptr, &osub, &n_osub);
                if (orc != 0 || n_osub == 0) { osub = &subs[j]; n_osub = 1; }
                if (n_osub > 1) n_ovl++;
                /* A completed overlap multicut can leave a dominant source
                 * surface plus tiny overlap-trapped labels.  Phase 5 has
                 * already merged every small label that can be joined without
                 * recreating an exact overlap; the remaining micro-labels are
                 * duplicate ownership crumbs, not independent sheets.  Give
                 * their region to the largest sibling by dropping each whole
                 * chart atomically.  Keep the largest sibling unconditionally,
                 * and require substantial source support before applying the
                 * ordinary MIN_FRAGMENT_FACES floor, so a genuinely small
                 * input can never be erased wholesale.  A physically tiny but
                 * densely triangulated sibling is handled by the same bounded
                 * support test used at grid ownership: <=24 vox diagonal and
                 * at most one quarter of the owner's area and span. */
                size_t overlap_owner = 0;
                int have_overlap_owner = 0;
                double overlap_owner_area = 0.0, overlap_owner_diag = 0.0;
                if (orc == 0 && n_osub > 1) {
                    for (size_t k = 1; k < n_osub; k++)
                        if (osub[k].nf > osub[overlap_owner].nf)
                            overlap_owner = k;
                    have_overlap_owner =
                        osub[overlap_owner].nf >= MIN_FRAGMENT_FACES;
                    if (have_overlap_owner)
                        pipeline_component_support(&osub[overlap_owner],
                                                   &overlap_owner_area,
                                                   &overlap_owner_diag);
                }
                for (size_t k = 0; k < n_osub; k++) {
                    if (have_overlap_owner && k != overlap_owner) {
                        double sibling_area = 0.0, sibling_diag = 0.0;
                        int physically_micro;
                        pipeline_component_support(&osub[k], &sibling_area,
                                                   &sibling_diag);
                        physically_micro =
                            sibling_diag <= 24.0 &&
                            sibling_diag*4.0 <= overlap_owner_diag &&
                            sibling_area*4.0 <= overlap_owner_area;
                        if (osub[k].nf < MIN_FRAGMENT_FACES ||
                            physically_micro) {
                            fprintf(stderr,
                                    "    overlap ownership chart: %zu faces, "
                                    "area %.1f, diag %.1f -> owner %zu faces, "
                                    "area %.1f, diag %.1f\n",
                                    osub[k].nf, sibling_area, sibling_diag,
                                    osub[overlap_owner].nf,
                                    overlap_owner_area, overlap_owner_diag);
                            n_ovl_owned_micro++;
                            f_ovl_owned_micro += osub[k].nf;
                            continue;
                        }
                    }
                    if (osub[k].nf < 16) continue;   /* drop cut-zone slivers */
                    if (total_out >= cap) {
                        size_t new_cap = cap * 2;
                        ComponentMesh *grown = (ComponentMesh *)ARENA_ALLOC(
                            arena, (size_t)(new_cap * sizeof(ComponentMesh)));
                        memcpy(grown, split_meshes,
                               total_out * sizeof(ComponentMesh));
                        split_meshes = grown;
                        cap = new_cap;
                    }
                    split_meshes[total_out] = osub[k];
                    split_meshes[total_out].comp_id = (int)(total_out + 1);
                    split_meshes[total_out].pin_mask = NULL;
                    split_meshes[total_out].self = &split_meshes[total_out];
                    total_out++;
                }
            }
        }
        range[total_in] = total_out;
        dump_stage(arena, stage_dump_dir, in->cube_id, "step5_cc",
                   split_meshes, total_out);

        /* ---- Step 4: re-LOP + re-BPA each split piece from its OWN verts.
         * Each multicut/bridge-cut piece carries residual through-thickness
         * "lumps". Earlier this re-LOP'd from the parent's ORIGINAL cloud and
         * re-BPA'd -- but re-labelling the cloud onto a piece vacuums in the
         * ADJACENT close-wrap (~2-3 vox) and the re-BPA folds the now-thin sheet
         * (the step7_cc_bpa_003 self-intersection). Re-surfacing from the piece's
         * OWN verts instead (the split already assigned them correctly) cannot
         * vacuum/fold, and -- unlike topology-preserving in-place smoothing,
         * which squishes the kept faces into slivers no remesher can recover -- it
         * re-triangulates cleanly. Only components that actually split. ---- */
        for (size_t i = 0; i < total_in; i++) {
            size_t start = range[i], n_cp = range[i + 1] - range[i];
            if (n_cp <= 1 || !rclouds || rclouds[i].n == 0) continue;
            for (size_t k = 0; k < n_cp; k++) {
                if (MeshResplit_resurface_own(arena, &split_meshes[start + k],
                                              rclouds[i].cell_origin,
                                              MLS_RESPLIT_ITERS) == 0)
                    n_resurf++;
            }
        }

        /* The bridge-cut / overlap vertex-splits can momentarily leave a bowtie
         * at a severed neck (a cut vertex left shared by both pieces). step0 is
         * already pinch-free, so split those here -- the split stage then emits a
         * vertex-manifold mesh by itself, keeping EVERY stage manifold rather
         * than relying on hole-fill's downstream pinch-split. Input is
         * edge-manifold (cuts only remove faces; re-BPA carries the Case-2
         * guard), so PinholeFill_split_pinches' precondition holds. */
        size_t split_pinch = 0;
        PinholeFill_split_pinches(arena, split_meshes, total_out, &split_pinch);
        out->meshes = split_meshes;
        out->n_meshes = total_out;
        double t_b = elapsed_since(tb);
        fprintf(stderr,
            "  Split: %zu -> %zu components (%zu bridge-cut, %zu overlap, "
            "%zu re-surfaced, %zu pinch-split, %.3fs)\n",
            total_in, total_out, n_bridge, n_ovl, n_resurf, split_pinch, t_b);
        if (n_ovl_owned_micro > 0)
            fprintf(stderr,
                    "    overlap ownership: subsumed %zu whole micro-chart(s), "
                    "%zu faces, into larger source siblings\n",
                    n_ovl_owned_micro, f_ovl_owned_micro);

        dump_stage(arena, stage_dump_dir, in->cube_id, "step7_cc_bpa",
                   out->meshes, out->n_meshes);
    }

    /* ---- Unified hole fill ----
     * Pinch repair + exact 3-loop fills run first.  The CDT/Liepa pass then uses
     * connected-chart topology: preserve one perimeter per face component and
     * fill every other cleanly-fillable cycle.  This remains independent of
     * cube-face location while preventing a sibling chart from being capped. */
    {
        double tf = now_sec();
        PipelineCdtFillContext cdt_ctx;
        float holefill_cube_origin[3]={0.0f,0.0f,0.0f};
        memset(&cdt_ctx,0,sizeof(cdt_ctx));
        if(pipeline_parse_cube_origin(in,holefill_cube_origin)==0&&
           pipeline_holefill_wind_gate_from_env(
               &cdt_ctx.wind_gate,holefill_cube_origin))
            cdt_ctx.wind_armed=1;
        /* Color the verts the fill adds (split copies + CDT Steiner) bright blue
         * in per-cube dumps (see dump_obj.c FILL_BLUE); cleared below for any
         * mesh that gained nothing. */
        for (size_t i = 0; i < out->n_meshes; i++) {
            out->meshes[i].nv_pre_fill = out->meshes[i].nv;
        }
        size_t pinch = 0, tri_filled = 0, tri_added = 0, skipped = 0,
               cdt_filled = 0;
        HoleFill_meshes(arena, out->meshes, out->n_meshes,
                        0 /* respect_pins: pins removed */,
                        pipeline_cdt_fill, &cdt_ctx,
                        &pinch, &tri_filled, &tri_added, &skipped, &cdt_filled);
        for (size_t i = 0; i < out->n_meshes; i++) {
            ComponentMesh *cm = &out->meshes[i];
            if (cm->nv == cm->nv_pre_fill) { cm->nv_pre_fill = 0; }
        }
        double t_f = elapsed_since(tf);
        fprintf(stderr,
            "  HoleFill: %zu pinch splits, %zu 3-loop fills (+%zu tris), "
            "%zu loops skipped, %zu comps CDT-filled (%.3fs)\n",
            pinch, tri_filled, tri_added, skipped, cdt_filled, t_f);
        if(cdt_ctx.rejected_components>0)
            fprintf(stderr,
                "  HoleFill winding certificate: rejected %zu component "
                "transaction(s), %zu introduced shortcut face(s), "
                "max|dw| %.3f\n",
                cdt_ctx.rejected_components,cdt_ctx.rejected_bad_faces,
                cdt_ctx.rejected_max_abs_dw);
        dump_stage(arena, stage_dump_dir, in->cube_id, "step8_holefill",
                   out->meshes, out->n_meshes);
    }

    /* ---- Sever short handles (thin BPA self-bridges) ----
     * BPA can roll the ball into a thin self-connection, fusing a sheet into a
     * genus>0 tangle (~4/100 4x5x5 cubes, up to genus 10, all loops < 35 vox).
     * For each component, open every non-separating loop shorter than
     * SEVER_MAX_LOOP_VOX (manifold-preserving cut surgery via seam_cut); leave
     * longer loops. Runs AFTER hole fill so the opened slits are NOT re-closed,
     * and BEFORE CVT (genus is well defined on the clean filled mesh). These
     * handles are non-separating, so the Step-2 split (which severs SEPARATING
     * necks) cannot touch them -- this is the complementary cut. */
    if (!getenv("VES_SEVER_OFF")) {
        double ts = now_sec();
        size_t n_sev_comps = 0;
        long   total_sev = 0;
        for (size_t i = 0; i < out->n_meshes; i++) {
            ComponentMesh *cm = &out->meshes[i];
            if (cm->nf < 100) continue;
            float   *sv = NULL; int32_t *sf = NULL;
            size_t   snv = 0, snf = 0; long cut = 0;
            int srv_rc = SeamCut_sever_short_handles(arena, cm->verts, cm->nv,
                                                     cm->faces, cm->nf,
                                                     SEVER_MAX_LOOP_VOX,
                                                     &sv, &snv, &sf, &snf, &cut);
            if (srv_rc == 0 && cut > 0) {
                cm->verts = sv; cm->nv = snv;
                cm->faces = sf; cm->nf = snf;
                cm->vert_normals = NULL;   /* cut duplicated verts; normals stale */
                cm->nv_pre_fill = 0;
                cm->self = cm;
                n_sev_comps++;
                total_sev += cut;
            }
        }
        fprintf(stderr,
            "  Sever: %ld short handle(s) cut across %zu/%zu comp(s) (%.3fs)\n",
            total_sev, n_sev_comps, out->n_meshes, elapsed_since(ts));
        if (total_sev > 0)
            dump_stage(arena, stage_dump_dir, in->cube_id, "step9_sever",
                       out->meshes, out->n_meshes);
    }

    /* ---- Chart normalization before simplification ----
     * A semantic ComponentMesh may still contain several disconnected face
     * charts. Passing those charts to one restricted-Voronoi solve lets sites
     * on nearby-but-disconnected sheets compete for the same cells; the usual
     * symptom is that one tiny sibling loses a boundary cycle, causing the
     * topology certificate to reject the WHOLE semantic component and retain
     * it at source resolution. Split and compact the existing connectivity
     * charts first, using the same parent-relative kibble policy as the final
     * cleanup. No faces are cut and no vertices are split: every retained
     * output is an exact face subset of its source chart. CVT can then be
     * certified and accepted (or rejected) one physical chart at a time.
     *
     * Keep the post-simplification cull below as well: a simplifier may expose
     * a new disconnected crumb even though the pre-simplification input did
     * not contain one. */
    {
        double tc = now_sec();
        size_t n_before = out->n_meshes, n_culled = 0;
        ComponentMesh *charts = NULL;
        size_t n_charts = 0;
        if (ComponentCull_by_area(arena, out->meshes, out->n_meshes,
                                  KIBBLE_AREA_FRAC, &charts, &n_charts,
                                  &n_culled) == 0 && n_charts > 0) {
            out->meshes = charts;
            out->n_meshes = n_charts;
            fprintf(stderr,
                    "  Chart normalize: %zu semantic -> %zu connected chart(s), "
                    "%zu kibble chart(s) culled (no cuts, %.3fs)\n",
                    n_before, n_charts, n_culled, elapsed_since(tc));
            dump_stage(arena, stage_dump_dir, in->cube_id,
                       "step9_chart_cc", out->meshes, out->n_meshes);
        } else {
            fprintf(stderr,
                    "  Chart normalize: unavailable; retaining %zu semantic "
                    "component(s) (%.3fs)\n",
                    n_before, elapsed_since(tc));
        }
    }

    if (recto) PredRecto_meshes(arena, recto, out->meshes, out->n_meshes, "pre-CVT");

    /* ---- CVT/RVD chart remeshing ---- */
    if (!in->skip_simplify) {
        double tcvt_stage = now_sec();
        uint64_t tk_cvt_stage = cycle_now();
        CvtPhaseStats cvt_cube_stats;
        double cvt_cert_s = 0.0, cvt_topo_in_s = 0.0;
        int cvt_timing_verbose = pipeline_cvt_timing_verbose();
        memset(&cvt_cube_stats, 0, sizeof(cvt_cube_stats));
        /* Explicit ratios are retained for controlled density ablations.  The
         * scroll default is derived per chart from physical area and pitch. */
        float cvt_ratio = CVT_TARGET_RATIO;
        int cvt_ratio_override = 0;
        if (in->cvt_target_ratio > 0.0f) {
            cvt_ratio = in->cvt_target_ratio;
            cvt_ratio_override = 1;
        }
        { const char *e = getenv("VES_CVT_RATIO");
          if (e) { float r = (float)atof(e); if (r > 0.0f) {
              cvt_ratio = r;
              cvt_ratio_override = 1;
          } } }
        size_t total_in_nv = 0, total_in_nf = 0;
        size_t total_out_nv = 0, total_out_nf = 0;
        size_t n_simplified = 0;
        BpaReconGate simplify_wind_gate;
        const BpaReconGate *simplify_wind_gate_p = NULL;
        float simplify_cube_origin[3] = {0.0f, 0.0f, 0.0f};
        if (pipeline_parse_cube_origin(in, simplify_cube_origin) == 0 &&
            pipeline_simplify_wind_gate_from_env(
                &simplify_wind_gate,simplify_cube_origin))
            simplify_wind_gate_p = &simplify_wind_gate;
        size_t total_cvt_wind_retries = 0;
        size_t total_cvt_topology_retries = 0;
        size_t total_cvt_source_retains = 0;
        size_t total_cvt_fallbacks = 0;
        size_t total_wind_rejects = 0;
        size_t total_topology_rejects = 0;
        for (size_t i = 0; i < out->n_meshes; i++) {
            ComponentMesh *cm = &out->meshes[i];
            if (cm->nf <= CVT_MIN_FACES_FOR_REMESH) continue;
            PipelineTopologySignature input_topology;
            double t_topo_in = now_sec();
            int input_topology_rc =
                pipeline_topology_signature(cm->verts, cm->nv,
                                            cm->faces, cm->nf,
                                            &input_topology);
            cvt_topo_in_s += elapsed_since(t_topo_in);
            if (input_topology_rc != 0 || !input_topology.complete) {
                fprintf(stderr,
                        "    CVT: comp %zu input topology audit failed; "
                        "keeping unsimplified chart\n", i);
                total_topology_rejects++;
                continue;
            }
            float *new_v = NULL;
            int32_t *new_f = NULL;
            size_t new_nv = 0, new_nf = 0;
            int cvt_rc = -1;
            /* the component's own surface for the winding certificate's
             * off-surface test (CVT_WIND_GEOMETRIC); built before the ladder's
             * marks so the fallback can use it after a rejection */
            SurfIndex_T cm_surface = (CVT_WIND_GEOMETRIC && simplify_wind_gate_p)
                ? SurfIndex_new(arena, cm->verts, cm->nv, cm->faces, cm->nf) : NULL;
            {
                /* CVT/RVD remesher, at a uniform physical density derived from
                 * wrap pitch (or an explicit ratio for an ablation). Coarse
                 * seams are made weldable at WELD TIME:
                 * grid_weld refines the seam band to ~SEAM_REFINE_TARGET_VOX
                 * before bridging and recoarsens it after (seam_refine.h), so
                 * per-cube meshes no longer carry a dense rim. The graded
                 * sizing field (fine rim, coarse interior -- the pre-refine
                 * approach) is kept behind VES_CVT_GRADED=1 for A/B runs.
                 * On any error, empty output, or certificate failure the
                 * component goes to the isotropic coarsening fallback
                 * (CVT_FALLBACK_ISOTROPIC, 2026-10-21), which answers to the
                 * same two certificates; only if it also fails is this exact
                 * connected source chart retained. */
                double tcvt = now_sec();
                CvtOpts co; CVT_default_opts(&co);
                co.n_iters = CVT_PIPELINE_ITERS;
                size_t target_ns = (!cvt_ratio_override && simplify_wind_gate_p)
                    ? pipeline_cvt_pitch_sites(cm,simplify_wind_gate_p->pitch)
                    : (size_t)((float)cm->nf*cvt_ratio);
                if (target_ns < CVT_MIN_SITES) target_ns = CVT_MIN_SITES;
                if (!cvt_ratio_override && simplify_wind_gate_p) {
                    double chart_area=0.0;
                    pipeline_component_support(cm,&chart_area,NULL);
                    fprintf(stderr,
                        "    CVT: comp %zu pitch-aware start %zu sites "
                        "(area %.1f vox^2, target spacing %.3f vox = %.2f pitch)\n",
                        i,target_ns,chart_area,
                        CVT_TARGET_SPACING_PITCH*simplify_wind_gate_p->pitch,
                        (double)CVT_TARGET_SPACING_PITCH);
                }
                /* Graded field (opt-in), aligned to the SAME owned box the trim
                 * cuts at so the dense band lands on the surviving rim. */
                CvtField fld; const CvtField *fldp = NULL;
                { const char *ge = getenv("VES_CVT_GRADED");
                  if (ge && *ge == '1' && in->halo_voxels > 0) {
                    float olo = 0.0f, ohi = 0.0f;
                    int ocut = 0;
                    pipeline_final_trim_box(in->trim_inset, pipeline_clip_mode(in), in->cube_D,
                                            &olo, &ohi, &ocut);
                    fld.lo = (double)olo;
                    fld.hi = (double)ohi;
                    fld.h_seam     = CVT_SEAM_EDGE;
                    fld.h_interior = CVT_INTERIOR_EDGE;
                    fld.band_lo    = CVT_SEAM_BAND;
                    fld.band_hi    = CVT_SEAM_BAND + CVT_SEAM_RAMP;
                    fld.energy_exp = 4;
                    fldp = &fld;
                  } }
                int cvt_candidate_reject = 0;
                size_t cvt_attempt = 0;
                /* Site-count-independent setup, built once per chart and
                 * reused by every rung of the ladder (2026-10-04).  It sits
                 * below the per-attempt marks; a rejected chart releases it. */
                Arena_Mark cvt_chart_mark = Arena_save(arena);
                int cvt_prep_rc = 0;
                CvtPrep_T cvt_prep = CVT_prepare(arena, cm->verts, cm->nv,
                                                 cm->faces, cm->nf, fldp,
                                                 &cvt_cube_stats, &cvt_prep_rc);
                for (;;) {
                    Arena_Mark cvt_attempt_mark = Arena_save(arena);
                    double ta = now_sec();
                    uint64_t tka = cycle_now();
                    CvtPhaseStats att_stats;
                    memset(&att_stats, 0, sizeof(att_stats));
                    co.stats = &att_stats;
                    new_v = NULL; new_f = NULL; new_nv = 0; new_nf = 0;
                    PipelineCvtProbe cvt_probe;
                    memset(&cvt_probe, 0, sizeof(cvt_probe));
                    cvt_probe.gate = simplify_wind_gate_p;
                    cvt_probe.input_topology = &input_topology;
                    cvt_probe.on_surface = cm_surface;
                    cvt_probe.trace = CVT_PROBE_TRACE;
                    cvt_probe.abort_iter = CVT_PROBE_ITER;
                    cvt_probe.abort_above = CVT_PROBE_ABORT_BAD;
                    cvt_probe.abort_topo = CVT_PROBE_ABORT_TOPO;
                    cvt_probe.attempt = cvt_attempt;
                    co.probe = NULL; co.probe_ctx = NULL; co.probe_mask = 0;
                    if ((cvt_probe.trace || cvt_probe.abort_iter > 0) &&
                        simplify_wind_gate_p && !fldp) {
                        uint64_t mask = 0;
                        if (cvt_probe.trace)
                            for (int k = 0; k + 1 < co.n_iters && k < 64; k++)
                                mask |= (uint64_t)1 << k;
                        if (cvt_probe.abort_iter > 0 &&
                            cvt_probe.abort_iter < co.n_iters &&
                            cvt_probe.abort_iter <= 64)
                            mask |= (uint64_t)1 << (unsigned)(cvt_probe.abort_iter - 1);
                        co.probe = pipeline_cvt_probe;
                        co.probe_ctx = &cvt_probe;
                        co.probe_mask = mask;
                    }
                    cvt_rc = cvt_prep
                        ? CVT_remesh_prepared(arena, cvt_prep, target_ns, &co,
                                              &new_v, &new_nv, &new_f, &new_nf)
                        : cvt_prep_rc;
                    /* a probe abort is this rung's winding failure, no output */
                    int probe_aborted = (cvt_rc == CVT_RC_PROBE_ABORT);
                    if (probe_aborted) {
                        cvt_rc = 0;
                        new_v = NULL; new_f = NULL; new_nv = 0; new_nf = 0;
                    }
                    double tcert = now_sec();
                    size_t bad_faces = 0;
                    double max_abs_dw = 0.0;
                    PipelineTopologySignature candidate_topology;
                    memset(&candidate_topology, 0, sizeof(candidate_topology));
                    int topology_bad = 0;
                    if (cvt_rc == 0 && new_nf > 0 && simplify_wind_gate_p) {
                        bad_faces = pipeline_count_winding_shortcut_faces(
                            new_v, new_f, new_nf, simplify_wind_gate_p,
                            simplify_wind_gate_p->tol, cm_surface, &max_abs_dw);
                    }
                    if (cvt_rc == 0 && new_nf > 0 &&
                        (pipeline_topology_signature(new_v, new_nv,
                                                     new_f, new_nf,
                                                     &candidate_topology) != 0 ||
                         !pipeline_topology_signature_equal(
                             &input_topology, &candidate_topology)))
                        topology_bad = 1;
                    if (probe_aborted) {
                        bad_faces = cvt_probe.abort_bad;
                        if (cvt_probe.aborted == 2) topology_bad = 1;
                    }
                    int manifold_guard_on = CVT_MANIFOLD_GUARD;
                    if (manifold_guard_on && cvt_rc == 0 && new_nf > 0 &&
                        topology_bad &&
                        candidate_topology.invalid_surface_components > 0) {
                        ComponentMesh gc;
                        ManifoldGuardStats mgs;
                        memset(&gc, 0, sizeof(gc));
                        memset(&mgs, 0, sizeof(mgs));
                        gc.verts = new_v; gc.faces = new_f;
                        gc.nv = new_nv; gc.nf = new_nf;
                        gc.comp_id = cm->comp_id;
                        gc.self = &gc;
                        if (ManifoldGuard_process(arena, &gc, 1, 0, &mgs) == 0 &&
                            gc.nf > 0) {
                            PipelineTopologySignature gsig;
                            double gdw = 0.0;
                            size_t gbad = 0;
                            int gtopo_ok;
                            memset(&gsig, 0, sizeof(gsig));
                            if (simplify_wind_gate_p)
                                gbad = pipeline_count_winding_shortcut_faces(
                                    gc.verts, gc.faces, gc.nf, simplify_wind_gate_p,
                                    simplify_wind_gate_p->tol, cm_surface, &gdw);
                            gtopo_ok =
                                pipeline_topology_signature(gc.verts, gc.nv, gc.faces,
                                                            gc.nf, &gsig) == 0 &&
                                pipeline_topology_signature_equal(&input_topology,
                                                                  &gsig);
                            fprintf(stderr,
                                    "    CVT-guard: comp %zu att %zu N=%zu: %zu NM-edge(s) "
                                    "(-%zu faces), %zu pinch split(s) -> topology %s, "
                                    "%zu winding fault(s)\n",
                                    i, cvt_attempt + 1, target_ns,
                                    mgs.nm_edges_resolved, mgs.faces_deleted,
                                    mgs.pinch_splits,
                                    gtopo_ok ? "preserved" : "still changed", gbad);
                            if (gtopo_ok) {
                                new_v = gc.verts; new_f = gc.faces;
                                new_nv = gc.nv; new_nf = gc.nf;
                                topology_bad = 0;
                                bad_faces = gbad;
                                max_abs_dw = gdw;
                                candidate_topology = gsig;
                            }
                        }
                    }
                    if (topology_bad && !probe_aborted) {
                        /* which invariant changed (diagnostic only) */
                        const PipelineTopologySignature *s0 = &input_topology;
                        const PipelineTopologySignature *s1 = &candidate_topology;
                        fprintf(stderr,
                                "    CVT-topo: comp %zu att %zu N=%zu in{fc %zu disk %zu "
                                "nondisk %zu inv %zu nonor %zu b1 %lld b2 %lld rank %zu} "
                                "out{fc %zu disk %zu nondisk %zu inv %zu nonor %zu b1 %lld "
                                "b2 %lld rank %zu complete %d}\n",
                                i, cvt_attempt + 1, target_ns,
                                s0->face_components, s0->disk_components,
                                s0->nondisk_components, s0->invalid_surface_components,
                                s0->nonorientable_components, (long long)s0->beta_1,
                                (long long)s0->beta_2, s0->minimal_generator_rank,
                                s1->face_components, s1->disk_components,
                                s1->nondisk_components, s1->invalid_surface_components,
                                s1->nonorientable_components, (long long)s1->beta_1,
                                (long long)s1->beta_2, s1->minimal_generator_rank,
                                s1->complete);
                    }
                    if (co.probe && (cvt_probe.trace || probe_aborted)) {
                        char pbuf[1024];
                        size_t pl = 0;
                        pbuf[0] = '\0';
                        for (size_t k = 0; k < cvt_probe.n; k++) {
                            int w = snprintf(pbuf + pl, sizeof(pbuf) - pl,
                                             " %d:%zu/%d", cvt_probe.iter[k],
                                             cvt_probe.wind[k], cvt_probe.topo[k]);
                            if (w < 0 || (size_t)w >= sizeof(pbuf) - pl) break;
                            pl += (size_t)w;
                        }
                        fprintf(stderr,
                                "    CVT-probe: comp %zu att %zu N=%zu nf=%zu "
                                "final wind %zu topo %d%s |%s\n",
                                i, cvt_attempt + 1, target_ns, cm->nf,
                                bad_faces, topology_bad,
                                probe_aborted ? " ABORTED" : "", pbuf);
                    }
                    {
                        double cert_s = elapsed_since(tcert);
                        cvt_cert_s += cert_s;
                        CVT_phase_stats_add(&cvt_cube_stats, &att_stats);
                        co.stats = NULL;
                        if (cvt_timing_verbose) {
                            uint64_t dtk = cycle_now() - tka;
                            double spt = dtk ? elapsed_since(ta) / (double)dtk : 0.0;
                            char prefix[128];
                            snprintf(prefix, sizeof(prefix),
                                     "    CVT-phase: comp %zu att %zu N=%zu nf=%zu |",
                                     i, cvt_attempt + 1, target_ns, cm->nf);
                            pipeline_print_cvt_phases(prefix, &att_stats, spt,
                                                      cert_s, 0.0);
                        }
                    }
                    {
                        int can_retry = !fldp &&
                            ((topology_bad &&
                              cvt_attempt < CVT_TOPOLOGY_MAX_RETRIES) ||
                             (!topology_bad && bad_faces > 0 &&
                              cvt_attempt < CVT_WIND_MAX_RETRIES));
                    if (can_retry) {
                        size_t next_ns = target_ns <= cm->nf / 2
                                           ? target_ns * 2 : cm->nf;
                        if (next_ns > target_ns) {
                            fprintf(stderr,
                                "    CVT: comp %zu attempt %zu (%zu sites, "
                                "%zu v, %.3fs) failed%s%s certificate; "
                                "bad winding faces=%zu (max|dw|=%.3f); "
                                "retrying at %zu sites\n",
                                i, cvt_attempt + 1, target_ns, new_nv,
                                elapsed_since(ta),
                                topology_bad ? " topology" : "",
                                bad_faces > 0 ? " winding" : "",
                                bad_faces, max_abs_dw,
                                next_ns);
                            target_ns = next_ns;
                            cvt_attempt++;
                            if (bad_faces > 0) total_cvt_wind_retries++;
                            if (topology_bad) total_cvt_topology_retries++;
                            Arena_restore(arena, cvt_attempt_mark);
                            continue;
                        }
                    }
                    }
                    if (bad_faces > 0 || topology_bad) {
                        fprintf(stderr,
                            "    CVT: comp %zu rejected after %zu attempt(s): "
                            "topology=%s, %zu cross-winding face(s), "
                            "max|dw|=%.3f; "
                            "keeping unsimplified topology\n",
                            i, cvt_attempt + 1,
                            topology_bad ? "changed" : "preserved",
                            bad_faces, max_abs_dw);
                        cvt_candidate_reject = 1;
                        if (bad_faces > 0) total_wind_rejects++;
                        if (topology_bad) total_topology_rejects++;
                        Arena_restore(arena, cvt_attempt_mark);
                    } else if (cvt_rc != 0 || new_nf == 0) {
                        Arena_restore(arena, cvt_attempt_mark);
                        new_v = NULL; new_f = NULL; new_nv = 0; new_nf = 0;
                    }
                    fprintf(stderr,
                            "    CVT: comp %zu %zu f -> %zu v%s "
                            "(%zu sites, %zu attempt%s, %.3fs)%s\n",
                            i, cm->nf, new_nv,
                            fldp ? " graded" : " uniform", target_ns,
                            cvt_attempt + 1, cvt_attempt ? "s" : "",
                            elapsed_since(tcvt),
                            cvt_candidate_reject
                                ? " CERTIFICATE REJECT -> SOURCE"
                                : ((cvt_rc != 0 || new_nf == 0)
                                    ? " FAILED -> SOURCE" : ""));
                    break;
                }
                if (cvt_candidate_reject || cvt_rc != 0 || new_nf == 0) {
                    new_v = NULL; new_f = NULL; new_nv = 0; new_nf = 0;
                    cvt_rc = -1;
                    Arena_restore(arena, cvt_chart_mark);
                    /* CVT_FALLBACK_ISOTROPIC: a rejected ladder is not a reason to keep the source */
                    if (CVT_FALLBACK_ISOTROPIC && !fldp &&
                        pipeline_cvt_fallback(arena, cm, &input_topology, simplify_wind_gate_p, cm_surface,
                                              target_ns, i, &new_v, &new_nv, &new_f, &new_nf) == 0) {
                        cvt_rc = 0;
                        total_cvt_fallbacks++;
                    } else {
                        total_cvt_source_retains++;
                    }
                }
            }
            /* An accepted candidate already passed the topology certificate
             * inside the ladder on these very arrays; the second audit that
             * used to run here could never reject (removed 2026-10-04). */
            if (cvt_rc == 0 && new_nf > 0) {
                total_in_nv += cm->nv;
                total_in_nf += cm->nf;
                total_out_nv += new_nv;
                total_out_nf += new_nf;
                cm->verts = new_v;
                cm->faces = new_f;
                cm->nv = new_nv;
                cm->nf = new_nf;
                n_simplified++;
            }
        }
        /* Re-assert consistent orientation per accepted CVT chart. CVT emits
         * no carried vertex normals, so each chart is anchored to the majority
         * of its own faces; cross-cube sign is repaired again at assembly. */
        size_t total_cvt_oflips = 0;
        for (size_t i = 0; i < out->n_meshes; i++) {
            ComponentMesh *cm = &out->meshes[i];
            size_t of = 0, oc = 0, orsd = 0;
            OrientMesh_consistent(arena, cm->verts, cm->nv, NULL,
                                  cm->faces, cm->nf, &of, &oc, &orsd);
            total_cvt_oflips += of;
        }
        out->t_cvt = elapsed_since(tcvt_stage);
        fprintf(stderr,
            "  CVT: %zu/%zu comps remeshed, %zu/%zu -> %zu/%zu v/f "
            "(orient %zu flips) (%.3fs)\n",
            n_simplified, out->n_meshes,
            total_in_nv, total_in_nf,
            total_out_nv, total_out_nf, total_cvt_oflips, out->t_cvt);
        fprintf(stderr,
                "  Simplify certificates: winding %zu retr%s/%zu reject%s; "
                "topology %zu retr%s/%zu reject%s; source retention %zu chart%s\n",
                total_cvt_wind_retries,
                total_cvt_wind_retries == 1 ? "y" : "ies",
                total_wind_rejects, total_wind_rejects == 1 ? "" : "s",
                total_cvt_topology_retries,
                total_cvt_topology_retries == 1 ? "y" : "ies",
                total_topology_rejects,
                total_topology_rejects == 1 ? "" : "s",
                total_cvt_source_retains,
                total_cvt_source_retains == 1 ? "" : "s");
        fprintf(stderr,
                "  CVT fallback (isotropic coarsening): %zu chart%s remeshed after a rejected ladder\n",
                total_cvt_fallbacks, total_cvt_fallbacks == 1 ? "" : "s");
        {
            uint64_t dtk = cycle_now() - tk_cvt_stage;
            double spt = dtk ? out->t_cvt / (double)dtk : 0.0;
            pipeline_print_cvt_phases("  CVT phases:", &cvt_cube_stats, spt,
                                      cvt_cert_s, cvt_topo_in_s);
            if (cvt_cube_stats.n_probe)
                fprintf(stderr, "  CVT probes: %llu, %.2f s\n",
                        (unsigned long long)cvt_cube_stats.n_probe,
                        (double)cvt_cube_stats.tk_probe * spt);
        }
        dump_stage(arena, stage_dump_dir, in->cube_id, "step10_cvt",
                   out->meshes, out->n_meshes);
    }

    if (recto) PredRecto_meshes(arena, recto, out->meshes, out->n_meshes, "post-CVT");

    /* ---- Kibble removal: connectivity pass + surface-area filter ----
     * After hole-fill/CVT, split into connectivity-components and drop any whose
     * area is < KIBBLE_AREA_FRAC of its upstream sheet's area (stray BPA
     * islands, cut-zone crumbs). Parent-relative scoring preserves the many
     * legitimate wraps in a densely wound cube. ---- */
    {
        double tk = now_sec();
        ComponentMesh *kept = NULL; size_t n_kept = 0, n_cull = 0;
        if (ComponentCull_by_area(arena, out->meshes, out->n_meshes,
                                  KIBBLE_AREA_FRAC, &kept, &n_kept, &n_cull) == 0
            && n_kept > 0) {
            out->meshes = kept;
            out->n_meshes = n_kept;
        }
        fprintf(stderr, "  Kibble: %zu culled, %zu kept (%.3fs)\n",
                n_cull, out->n_meshes, elapsed_since(tk));
        dump_stage(arena, stage_dump_dir, in->cube_id, "step11_kibble",
                   out->meshes, out->n_meshes);
    }

    /* ---- Trim to owned region (halo mode only) ---- */
    if (in->halo_voxels > 0) {
        double tt = now_sec();
        /* Inset the owned box so the FINAL per-cube mesh (step12_final = the
         * weld input) never reaches a cube face — regardless of which path
         * produced it (extract, or a re-LOP'd split piece, which re-BPAs
         * WITHOUT the step0 cloud inset). This is the catch-all that
         * guarantees adjacent cubes' charts don't touch: a grazing wrap
         * otherwise lands in both cubes at the shared plane and z-fight-
         * doubles. The 2*INSET gap is spanned by grid_weld's seam bridge.
         * trim_inset 0 (whole-grid unwrap path) lets charts reach the faces:
         * the mutual-nearest weld merges the boundary rows instead, and the
         * grazing doubles become SeamOwn's seam double-paint (handled).
         * Clip mode (TRIM_CLIP_AT_BOX, the halo default since 2026-10-20) cuts
         * at the EXACT cube box instead: the cloud was meshed past the faces,
         * so every chart ends ON the plane its neighbour's chart ends on. */
        int clip = pipeline_clip_mode(in);
        float owned_lo = 0.0f, owned_hi = 0.0f;  /* cubic cubes */
        int use_cut = 0;
        pipeline_final_trim_box(in->trim_inset, clip, in->cube_D,
                                &owned_lo, &owned_hi, &use_cut);
        /* Cut-at-plane trim (default when inset > 0): clip crossing triangles
         * at the owned-box planes instead of dropping them, so the boundary
         * lands EXACTLY on the inset planes and the inter-cube gap is a
         * uniform 2*inset regardless of mesh density. The drop-only rule lost
         * up to a full edge length per side -- fatal at coarse CVT (~10-15 vox
         * edges): one jittered boundary vert gouged an edge-deep notch into
         * the seam rim. inset==0 (whole-grid unwrap path) keeps drop-only:
         * charts there are MEANT to reach the faces and be row-merged.
         * Env kill switch: VES_TRIM_CUT=0. */
        { const char *e = getenv("VES_TRIM_CUT");
          if (e && *e == '0') use_cut = 0; }
        size_t total_cut_faces = 0;
        ComponentMesh *trimmed = (ComponentMesh *)ARENA_CALLOC(
            arena, (size_t)out->n_meshes, sizeof(ComponentMesh));
        size_t n_trim_kept = 0;
        size_t total_in_nv = 0, total_in_nf = 0;
        size_t total_out_nv = 0, total_out_nf = 0;
        for (size_t i = 0; i < out->n_meshes; i++) {
            ComponentMesh *src = &out->meshes[i];
            if (src->nf == 0) continue;
            ComponentMesh *dst = &trimmed[n_trim_kept];
            float *t_v = NULL;
            int32_t *t_f = NULL;
            size_t t_nv = 0, t_nf = 0;
            int trc = 0;
            if (use_cut) {
                size_t n_cut = 0;
                trc = Mesh_trim_cut_to_owned_box(arena,
                    src->verts, src->nv, src->faces, src->nf,
                    owned_lo, owned_hi,
                    (float)TRIM_CUT_SNAP_EPS_VOX,
                    &t_v, &t_nv, &t_f, &t_nf,
                    &n_cut);
                total_cut_faces += n_cut;
            } else {
                trc = Mesh_trim_to_owned_box(arena,
                    src->verts, src->nv, src->faces, src->nf,
                    NULL,
                    owned_lo, owned_hi,
                    &t_v, &t_nv, &t_f, &t_nf,
                    NULL);
            }
            if (trc != 0 || t_nf == 0) continue;
            dst->verts = t_v;
            dst->faces = t_f;
            dst->pin_mask = NULL;
            dst->vert_normals = NULL;
            dst->nv = t_nv;
            dst->nf = t_nf;
            dst->comp_id = src->comp_id;
            dst->pca_normal[0] = src->pca_normal[0];
            dst->pca_normal[1] = src->pca_normal[1];
            dst->pca_normal[2] = src->pca_normal[2];
            dst->centroid[0] = src->centroid[0];
            dst->centroid[1] = src->centroid[1];
            dst->centroid[2] = src->centroid[2];
            dst->nv_pre_fill = 0;
            dst->self = dst;
            total_in_nv += src->nv;
            total_in_nf += src->nf;
            total_out_nv += t_nv;
            total_out_nf += t_nf;
            n_trim_kept++;
        }
        out->trimmed = trimmed;
        out->n_trimmed = n_trim_kept;
        out->t_trim = elapsed_since(tt);
        fprintf(stderr,
            "  Trim: %zu/%zu comps kept, %zu/%zu -> %zu/%zu v/f "
            "(%s, %zu faces cut) (%.3fs)\n",
            n_trim_kept, out->n_meshes,
            total_in_nv, total_in_nf,
            total_out_nv, total_out_nf,
            use_cut ? (clip ? "clip-at-box" : "cut-at-plane") : "drop-only", total_cut_faces,
            out->t_trim);

    } else {
        /* No halo: trimmed == meshes by reference. */
        out->trimmed = out->meshes;
        out->n_trimmed = out->n_meshes;
        out->t_trim = 0.0;
    }

    /* ---- Final manifold guard (both paths): guarantee 2-manifold per-cube
     * output. The BPA Case-2 vertex guard prevents almost all pinches at the
     * source; this mops up trim-orphaned bowties and any residue -- resolve
     * >2-face edges, split pinch vertices, re-assert consistent winding. ---- */
    {
        double tg = now_sec();
        ManifoldGuardStats mg;
        ManifoldGuard_process(arena, out->trimmed, out->n_trimmed, 1 /*reorient*/, &mg);
        fprintf(stderr,
            "  Guard: %zu NM-edge(s) (-%zu faces), %zu pinch split(s), "
            "%zu reorient flip(s) (%.3fs)\n",
            mg.nm_edges_resolved, mg.faces_deleted, mg.pinch_splits,
            mg.orient_flips, elapsed_since(tg));
    }

    /* ---- Developability gate: flag "bad sheets" in the final output ----
     * A finished sheet is bad if it has significant non-developable INTERIOR
     * vertices, or if the oracle still reports >1 sheet (a tangle the splitters
     * could not cut after one round). By default this remains report-only.
     * The explicit cull option drops only oracle-confirmed multi-sheet tangles;
     * it does not discard components for the curvature warning alone. Run the
     * gate before the authoritative VMESH + companion OBJ dump so both formats
     * describe the exact same retained component set. */
    {
        DevGateParams gp; DevGate_default_params(&gp);
        size_t n_bad = 0;
        size_t n_culled = 0;
        size_t n_before = out->n_trimmed;
        size_t n_keep = 0;
        for (size_t i = 0; i < n_before; i++) {
            ComponentMesh *gcm = &out->trimmed[i];
            if (gcm->nf == 0) continue;
            DevGateVerdict gv;
            DevGate_classify(arena, gcm, &gp, &gv);
            if (gv.bad) {
                n_bad++;
                fprintf(stderr,
                    "  DevGate: comp %zu BAD [%s%s] int_bad=%zu/%zu (%.2f%%) "
                    "maxK=%.2f oracle=%d  (nv=%zu nf=%zu)\n",
                    i + 1,
                    (gv.reason & DEVGATE_NONDEV) ? "nondev " : "",
                    (gv.reason & DEVGATE_ORACLE) ? "oracle" : "",
                    gv.n_interior_bad, gv.n_interior,
                    100.0 * gv.frac_interior_bad, gv.max_abs_k,
                    gv.oracle_sheets, gcm->nv, gcm->nf);
            }
            if (in->cull_oracle_tangles &&
                (gv.reason & DEVGATE_ORACLE)) {
                n_culled++;
                fprintf(stderr,
                    "  DevGate: comp %zu CULLED (oracle=%d multi-sheet "
                    "tangle, nv=%zu nf=%zu)\n",
                    i + 1, gv.oracle_sheets, gcm->nv, gcm->nf);
                continue;
            }
            if (n_keep != i) out->trimmed[n_keep] = *gcm;
            out->trimmed[n_keep].self = &out->trimmed[n_keep];
            n_keep++;
        }
        out->n_trimmed = n_keep;
        out->n_bad_sheets = n_bad;
        if (n_bad)
            fprintf(stderr, "  DevGate: %zu/%zu sheets flagged bad\n",
                    n_bad, n_before);
        if (n_culled)
            fprintf(stderr,
                    "  DevGate: %zu oracle tangle(s) culled; %zu/%zu "
                    "components retained\n",
                    n_culled, out->n_trimmed, n_before);
    }

    /* Always export the final mesh, including a direct run without a halo.
     * Without a halo trimmed aliases meshes; dump_stage no-ops on a NULL dir. */
    {
        double td = now_sec();
        dump_stage_mesh(arena, in->dump_dir, in->cube_id, "step12_final",
                        out->trimmed, out->n_trimmed, in->full_dumps);
        out->t_dump = elapsed_since(td);
    }

#ifdef VESUVIUS_DEBUG
    /* Invariant (CLAUDE.md §17): every emitted component is a 2-manifold. */
    for (size_t gi = 0; gi < out->n_trimmed; gi++) {
        ComponentMesh *gcm = &out->trimmed[gi];
        if (gcm->nf == 0) continue;
        MeshManifoldStats gms = MeshManifold_audit(arena, gcm->nv,
                                                   gcm->faces, gcm->nf);
        assert(MeshManifold_ok(&gms));
    }
#endif

    return 0;
}

/* The halo-mode trims: the clip mode's exact box and cloud reach, the inset
 * modes it replaces, and a strip meshed 6 vox past the x = 128 face cut ON it. */
/* CVT_WIND_GEOMETRIC: umbilicus at y = x = 0, pitch 13, tolerance 0.30.  A face on the radial half-plane y = 0
 * (x 20..40) with a 6-vox radial edge (|dw| 0.46) counts under the |dw| rule alone and not against that plane; a
 * face joining the cylinders r 20 and r 33 (one pitch apart) at the same angle (|dw| 1.0) counts against them. */
static int pipeline_wind_geometric_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    BpaReconGate g;
    memset(&g, 0, sizeof(g));
    g.pitch = 13.0;
    g.tol = 0.30;
    enum { NG = 21 };
    float *plane = (float *)ARENA_ALLOC(arena, NG * NG * 3 * sizeof(float));
    float *cyl = (float *)ARENA_ALLOC(arena, 2 * NG * NG * 3 * sizeof(float));
    int32_t *pf = (int32_t *)ARENA_ALLOC(arena, (NG - 1) * (NG - 1) * 2 * 3 * sizeof(int32_t));
    int32_t *cf = (int32_t *)ARENA_ALLOC(arena, 2 * (NG - 1) * (NG - 1) * 2 * 3 * sizeof(int32_t));
    size_t npf = 0, ncf = 0;
    for (int j = 0; j < NG; j++) for (int i = 0; i < NG; i++) {
        size_t v = (size_t)(j * NG + i);
        plane[v*3] = (float)j; plane[v*3+1] = 0.0f; plane[v*3+2] = 20.0f + (float)i;   /* (z, y, x) */
        for (int s = 0; s < 2; s++) {
            double r = s ? 33.0 : 20.0, th = 0.2 + 0.6 * i / (NG - 1);
            size_t w = (size_t)s * NG * NG + v;
            cyl[w*3] = (float)j; cyl[w*3+1] = (float)(r * sin(th)); cyl[w*3+2] = (float)(r * cos(th));
        }
    }
    for (int j = 0; j + 1 < NG; j++) for (int i = 0; i + 1 < NG; i++) {
        int32_t a = j * NG + i, b = a + 1, c = a + NG, d = c + 1;
        pf[npf*3] = a; pf[npf*3+1] = b; pf[npf*3+2] = d; npf++;
        pf[npf*3] = a; pf[npf*3+1] = d; pf[npf*3+2] = c; npf++;
        for (int s = 0; s < 2; s++) {
            int32_t o = s * NG * NG;
            cf[ncf*3] = o + a; cf[ncf*3+1] = o + b; cf[ncf*3+2] = o + d; ncf++;
            cf[ncf*3] = o + a; cf[ncf*3+1] = o + d; cf[ncf*3+2] = o + c; ncf++;
        }
    }
    SurfIndex_T on_plane = SurfIndex_new(arena, plane, NG * NG, pf, npf);
    SurfIndex_T on_cyl = SurfIndex_new(arena, cyl, 2 * NG * NG, cf, ncf);
    const float radial[9] = { 5.0f, 0.0f, 22.0f,   5.0f, 0.0f, 28.0f,   10.0f, 0.0f, 25.0f };
    const double th = 0.5;
    const float jump[9] = { 5.0f, (float)(20.0 * sin(th)), (float)(20.0 * cos(th)),
                            10.0f, (float)(20.0 * sin(th)), (float)(20.0 * cos(th)),
                            7.0f, (float)(33.0 * sin(th)), (float)(33.0 * cos(th)) };
    const int32_t tri[3] = { 0, 1, 2 };
    double dw = 0.0;
    size_t radial_old = pipeline_count_winding_shortcut_faces(radial, tri, 1, &g, g.tol, NULL, &dw);
    size_t radial_new = pipeline_count_winding_shortcut_faces(radial, tri, 1, &g, g.tol, on_plane, &dw);
    size_t jump_new = pipeline_count_winding_shortcut_faces(jump, tri, 1, &g, g.tol, on_cyl, &dw);
    if (!on_plane || !on_cyl || radial_old != 1 || radial_new != 0 || jump_new != 1) {
        fprintf(stderr, "  wind-geometric selftest FAIL: radial face %zu (|dw| rule) / %zu (on its plane), "
                "wrap jump %zu (want 1/0/1)\n", radial_old, radial_new, jump_new);
        fails++;
    }
    Arena_dispose(&arena);
    return fails;
}

static int pipeline_clip_selftest(void)
{
    int fails = 0;
    float lo = 0.0f, hi = 0.0f;
    int cut = 0;
    pipeline_final_trim_box(-1000.0f, 0, 128, &lo, &hi, &cut);   /* inset default 1: cut */
    if (!(fabsf(lo - 1.0f) < 1e-6f && fabsf(hi - 127.0f) < 1e-6f && cut)) fails++;
    pipeline_final_trim_box(0.0f, 0, 128, &lo, &hi, &cut);       /* inset 0: drop-only at the box */
    if (!(fabsf(lo) < 1e-6f && fabsf(hi - 128.0f) < 1e-6f && !cut)) fails++;
    pipeline_final_trim_box(3.0f, 1, 128, &lo, &hi, &cut);       /* clip: the exact box whatever the inset */
    if (!(fabsf(lo) < 1e-6f && fabsf(hi - 128.0f) < 1e-6f && cut)) fails++;
    pipeline_final_trim_box(0.0f, 1, 128, &lo, &hi, &cut);
    if (!(fabsf(lo) < 1e-6f && fabsf(hi - 128.0f) < 1e-6f && cut)) fails++;
    {   /* the cloud: clip reaches at least TRIM_CLIP_CLOUD_REACH_VOX into the halo; a deeper inset stays */
        float reach = (float)TRIM_CLIP_CLOUD_REACH_VOX;
        if (fabsf(pipeline_cloud_inset(0.0f, 1) + reach) > 1e-6f) fails++;
        if (fabsf(pipeline_cloud_inset(-1000.0f, 1) + reach) > 1e-6f) fails++;
        if (fabsf(pipeline_cloud_inset(-12.0f, 1) + 12.0f) > 1e-6f) fails++;
        if (fabsf(pipeline_cloud_inset(0.0f, 0)) > 1e-6f) fails++;
        if (fabsf(pipeline_cloud_inset(-1000.0f, 0) - 1.0f) > 1e-6f) fails++;
    }
    {   /* halo mode is the clip mode */
        PipelineInput in;
        memset(&in, 0, sizeof in);
        in.halo_voxels = 13;
        if (pipeline_clip_mode(&in) != (TRIM_CLIP_AT_BOX ? 1 : 0)) fails++;
        in.halo_voxels = 0;
        if (pipeline_clip_mode(&in) != 0) fails++;
    }
    {   /* a 15 x 3 vertex strip, z 64, y 60..64, x 120..134 (cube-local, (z, y, x)), cut at the clip box */
        Arena_T arena = Arena_new();
        enum { NX = 15, NY = 3 };
        float v[NX * NY * 3];
        int32_t f[(NX - 1) * (NY - 1) * 6];
        size_t nf = 0;
        for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) {
            float *q = v + 3 * (size_t)(j * NX + i);
            q[0] = 64.0f; q[1] = 60.0f + 2.0f * (float)j; q[2] = 120.0f + (float)i;
        }
        for (int j = 0; j + 1 < NY; j++) for (int i = 0; i + 1 < NX; i++) {
            int32_t a = j * NX + i, b = a + 1, c = a + NX, d = c + 1;
            f[3 * nf] = a; f[3 * nf + 1] = b; f[3 * nf + 2] = d; nf++;
            f[3 * nf] = a; f[3 * nf + 1] = d; f[3 * nf + 2] = c; nf++;
        }
        pipeline_final_trim_box(0.0f, 1, 128, &lo, &hi, &cut);
        float *ov = NULL; int32_t *of = NULL; size_t onv = 0, onf = 0, ncut = 0;
        int rc = Mesh_trim_cut_to_owned_box(arena, v, (size_t)(NX * NY), f, nf, lo, hi, (float)TRIM_CUT_SNAP_EPS_VOX,
                                            &ov, &onv, &of, &onf, &ncut);
        float xmax = -1e30f;
        for (size_t k = 0; k < onv; k++) if (ov[3 * k + 2] > xmax) xmax = ov[3 * k + 2];
        /* x = 128 is a grid line here: the faces past it go, those before it stay whole, the face carries the edge */
        if (rc != 0 || onf != 32 || !(fabsf(xmax - 128.0f) < 1e-6f)) fails++;
        Arena_dispose(&arena);
    }
    fprintf(stderr, "  clip-at-box: trim box modes, cloud reach, halo = clip and the halo strip cut on the face: %s\n",
            fails ? "FAIL" : "ok");
    return fails;
}

int pipeline_selftest(void)
{
    int fails = 0;
    if (PredRecto_selftest() != 0) fails++;
    if (KDTree_selftest() != 0) fails++;
    if (MLS_selftest() != 0) fails++;
    if (Weld_selftest() != 0) fails++;
    if (NormalOrient_selftest() != 0) fails++;
    if (CVT_boundary_bvh_selftest() != 0) fails++;
    if (CVT_projection_selftest() != 0) fails++;
    if (CVT_probe_selftest() != 0) fails++;
    if (AttenePred_selftest() != 0) fails++;
    if (Rvd_selftest() != 0) fails++;
    if (Remesh_selftest() != 0) fails++;
    if (SurfIndex_selftest() != 0) fails++;
    if (pipeline_wind_geometric_selftest() != 0) fails++;
    if (LiftedMulticut_kl_selftest() != 0) fails++;
    if (LiftedMulticut_gaec_selftest() != 0) fails++;
    if (MeshResplit_assign_selftest() != 0) fails++;
    if (BallPivot_query_selftest() != 0) fails++;
    if (HoleFill_triangle_selftest() != 0) fails++;
    if (pipeline_clip_selftest() != 0) fails++;
    if (MeshExtract_colour_selftest() != 0) fails++;
    if (ves_platform_selftest() != 0) fails++;
    fprintf(stderr, "=== cube_mesh selftest %s (%d failure%s) ===\n",
            fails ? "FAILED" : "PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
