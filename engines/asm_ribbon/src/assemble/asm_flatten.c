/* asm_flatten.c -- intrinsic flattening of one mesh chart (Tutte + ARAP). */
#include "asm_flatten.h"

#include <math.h>
#include <limits.h>   /* INT_MAX (asm_slim_primary.inc) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../common/csr.h"
#include "../common/eig3.h"
#include "../common/pipeline_constants.h"
#include "../common/uv_guard.h"
#include "../common/ves_platform.h"
#include "../flatten/slim_refine.h"
#include "../flatten/sparse_solve.h"
#include "asm_contacts.h"
#include "asm_metric.h"

#define AF_PI 3.14159265358979323846

/* Wall-clock deadline of this thread's flattening (0 = none): a solve that
 * meets it fails, and a rescue keeps what it certified so far. */
static VES_THREAD_LOCAL double af_deadline_at = 0;
void AsmFlatten_set_deadline(double deadline) { af_deadline_at = deadline; }
double AsmFlatten_get_deadline(void) { return af_deadline_at; }
static int af_expired(void) { return af_deadline_at > 0 && ves_clock_sec() >= af_deadline_at; }

/* Linear solves factor once with TAUCS (af_solver_*; ASM_FLATTEN_DIRECT): a factored solution is
 * accepted only when its residual meets the PCG tolerance, else PCG continues from it.  Until
 * 2026-10-05 only the crumpled rescue did this and the clean stage kept the historical Jacobi PCG
 * so its maps stayed bit for bit -- a fragile guarantee (chart stores are keyed by build anyway)
 * that cost the clean stage most of its time: Jacobi PCG re-solving ARAP's fixed Laplacian every
 * iteration was 84% of a one-layer clean's busy samples. */
static VES_THREAD_LOCAL int af_direct = ASM_FLATTEN_DIRECT;

/* Diagnostic step profile (2026-10-12): this thread's seconds in each flatten step and its attempt
 * counts since the last AsmFlatten_profile_take. Timing only: no map or verdict depends on it. The
 * rescue's time includes the steps of the attempts it makes. */
static VES_THREAD_LOCAL double af_prof[ASM_FLATTEN_PROFILE_STEPS];
static VES_THREAD_LOCAL int af_prof_detail = 0;
/* Tile cut (diagnostic): this thread's tile flattens skip the global SLIM metric continuation (a small,
 * near-flat tile rarely needs it; a failing tile is halved instead). 0 everywhere else. */
static VES_THREAD_LOCAL int af_skip_metric = 0;
/* AsmFlatten_route_hopeless: this thread's threshold (0 = off) */
static VES_THREAD_LOCAL double af_route_bad = 0.0;
void AsmFlatten_route_hopeless(double fraction) { af_route_bad = fraction > 0 && fraction < 1 ? fraction : 0.0; }
static const char *const af_prof_names[ASM_FLATTEN_PROFILE_STEPS] = {
    "topology", "seed", "arap", "metric", "projection", "conformal", "band", "certify", "contacts",
    "attempts", "rescue", "rescues", "bad_arap", "bad_metric", "bad_projection", "bad_conformal", "bad_band",
    "within10", "recovery", "recoveries", "recovered", "tile_recovery", "tile_recovered",
    "union_faces", "union_small_faces", "union_seconds", "union_local", "union_local_faces",
    "tile_topology", "tile_seed", "tile_arap", "tile_metric", "tile_projection", "tile_conformal", "tile_band",
    "tile_certify", "tile_contacts", "tile_count", "tile_seconds", "cw_boundary_s", "cw_boundary_n", "cw_metric_s", "cw_metric_n", "cw_recovery_s", "cw_recovery_n", "cw_projection_s", "cw_projection_n", "cw_band_s", "cw_band_n", "cw_conformal_s", "cw_conformal_n", "cw_projected_s", "cw_projected_n", "cw_chart_s", "cw_chart_n", "cw_obstruction_s", "cw_obstruction_n", "cw_local_s", "cw_local_n", "cw_warm_s", "cw_warm_n", "cw_warm_local_s", "cw_warm_local_n", "cw_accept_s", "cw_accept_n", "cw_probe_s", "cw_probe_n", "band_fast_checks", "band_fast_mismatches", "band_fast_skipped", "cw_bld_s", "cw_bld_n", "cw_bld_calls"};
static int af_recovery_seeds = ASM_FLATTEN_RECOVERY_SEEDS;   /* process-wide, set once before any flatten */
static VES_THREAD_LOCAL int af_in_tile = 0;                  /* this thread is certifying a tile-cut tile */
void AsmFlatten_profile_detail(int on) { af_prof_detail = on != 0; }
void AsmFlatten_profile_take(double out[ASM_FLATTEN_PROFILE_STEPS])
{
    memcpy(out, af_prof, sizeof af_prof); memset(af_prof, 0, sizeof af_prof);
}
const char *AsmFlatten_profile_name(int step)
{
    return step >= 0 && step < ASM_FLATTEN_PROFILE_STEPS ? af_prof_names[step] : "unknown";
}
static inline double af_lap(int step, double since)
{
    double now = ves_clock_sec(), dt = now - since;
    af_prof[step] += dt;
    if (af_in_tile && step >= AF_PROF_TOPOLOGY && step <= AF_PROF_CONTACTS) af_prof[AF_PROF_TILE_TOPOLOGY + step] += dt;
    return now;
}

/* Diagnostic (2026-10-13): a contact certificate's seconds -- its tree build and its walk -- and its walks, per call site
 * (the cw_* steps). Timing only: no map or verdict depends on it. */
static inline AsmContacts *af_cw_new(int step, Arena_T arena, size_t nv, const int32_t *faces, size_t nf, const double *uv,
                                     double tolerance)
{
    double t = ves_clock_sec();
    AsmContacts *q = AsmContacts_new(arena, nv, faces, nf, uv, tolerance);
    af_prof[step] += ves_clock_sec() - t;
    return q;
}
static inline int af_cw_measure(int step, AsmContacts *q, const double *uv, double *gradient, AsmContactVisit visit,
                                void *context, AsmContactStats *out)
{
    double t = ves_clock_sec();
    int rc = AsmContacts_measure(q, uv, gradient, visit, context, out);
    af_prof[step] += ves_clock_sec() - t;
    af_prof[step + 1] += 1;
    return rc;
}

/* ---- small dense helpers ------------------------------------------------ */

static double af_dot3(const double *a, const double *b)
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static double af_len3(const double *a) { return sqrt(af_dot3(a, a)); }

static void af_sub3(const double *a, const double *b, double *o)
{
    o[0] = a[0]-b[0]; o[1] = a[1]-b[1]; o[2] = a[2]-b[2];
}

static void af_get3(const float *xyz, int32_t i, double *o)
{
    o[0] = (double)xyz[(size_t)i*3+0];
    o[1] = (double)xyz[(size_t)i*3+1];
    o[2] = (double)xyz[(size_t)i*3+2];
}

/* Angle at vertex a of triangle (a,b,c), radians, clamped to (0, pi). */
static double af_angle(const double *pa, const double *pb, const double *pc)
{
    double u[3], v[3];
    af_sub3(pb, pa, u);
    af_sub3(pc, pa, v);
    double lu = af_len3(u), lv = af_len3(v);
    if (lu <= 0.0 || lv <= 0.0) return AF_PI / 3.0;
    double c = af_dot3(u, v) / (lu * lv);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    return acos(c);
}

/* ---- sparse symmetric matrix on the CSR_from_faces structure ------------- */

typedef struct AfMat {
    size_t         n;
    const int32_t *off;   /* [n+1] */
    const int32_t *col;   /* [nnz] */
    double        *val;   /* [nnz] off-diagonal values */
    double        *diag;  /* [n] */
} AfMat;

static int32_t af_slot(const AfMat *m, int32_t i, int32_t j)
{
    for (int32_t k = m->off[i]; k < m->off[i+1]; k++)
        if (m->col[k] == j) return k;
    return -1;
}

static void af_matvec(const AfMat *m, const double *x, double *y)
{
    for (size_t i = 0; i < m->n; i++) {
        double s = m->diag[i] * x[i];
        for (int32_t k = m->off[i]; k < m->off[i+1]; k++)
            s += m->val[k] * x[(size_t)m->col[k]];
        y[i] = s;
    }
}

/* Jacobi-preconditioned CG.  x holds the initial guess on entry.  Returns 0
 * on convergence, -1 otherwise. */
static int af_pcg(const AfMat *m, const double *b, double *x,
                  double *r, double *z, double *p, double *q,
                  double tol, int maxit)
{
    size_t n = m->n;
    af_matvec(m, x, q);
    double bnorm = 0.0, rz = 0.0;
    for (size_t i = 0; i < n; i++) {
        r[i] = b[i] - q[i];
        bnorm += b[i]*b[i];
        double d = m->diag[i];
        z[i] = (fabs(d) > 1e-300) ? r[i] / d : r[i];
        p[i] = z[i];
        rz += r[i]*z[i];
    }
    bnorm = sqrt(bnorm);
    if (bnorm <= 0.0) bnorm = 1.0;
    double rnorm = 0.0;
    for (size_t i = 0; i < n; i++) rnorm += r[i]*r[i];
    if (sqrt(rnorm) <= tol * bnorm) return 0;
    for (int it = 0; it < maxit; it++) {
        if (!(it & 63) && af_expired()) return -1;
        af_matvec(m, p, q);
        double pq = 0.0;
        for (size_t i = 0; i < n; i++) pq += p[i]*q[i];
        if (!(pq > 1e-300)) return -1;
        double alpha = rz / pq;
        rnorm = 0.0;
        for (size_t i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * q[i];
            rnorm += r[i]*r[i];
        }
        if (sqrt(rnorm) <= tol * bnorm) return 0;
        double rz_new = 0.0;
        for (size_t i = 0; i < n; i++) {
            double d = m->diag[i];
            z[i] = (fabs(d) > 1e-300) ? r[i] / d : r[i];
            rz_new += r[i]*z[i];
        }
        double beta = rz_new / rz;
        rz = rz_new;
        for (size_t i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
    }
    return -1;
}

/* Linear solves of one matrix against one or more right-hand sides (2026-09-28). Profiling the
 * PHerc0826 10^3 bottom-up put 30 of 45 sampled split-leaf thread stacks in af_pcg/af_matvec: the
 * Tutte, ARAP and LSCM solves of large rescue pieces, ARAP re-solving its fixed Laplacian every
 * iteration. Under af_direct a symmetric matrix is factored once (supernodal Cholesky, the
 * sparse_solve TAUCS path) and each solve is two triangular sweeps; the solution is accepted only
 * when its residual meets the PCG tolerance, else PCG continues from it. A non-symmetric matrix
 * (mean-value Tutte weights), a failed factorization and every solve outside af_direct use the
 * historical Jacobi PCG. */
typedef struct AfSolver { const AfMat *m; SparseFactor_T f; } AfSolver;

static void af_solver_init(Arena_T arena, AfSolver *s, const AfMat *m)
{
    s->m = m; s->f = NULL;
    size_t n = m->n;
    if (!af_direct || n < 2 || n > (size_t)INT32_MAX / 4) return;
    Arena_Mark mark = Arena_save(arena);
    size_t cap = n + (size_t)m->off[n], nt = 0;
    int *rows = ARENA_ALLOC(arena, cap * sizeof *rows), *cols = ARENA_ALLOC(arena, cap * sizeof *cols);
    double *vals = ARENA_ALLOC(arena, cap * sizeof *vals);
    int symmetric = 1;
    for (size_t i = 0; i < n && symmetric; i++) {
        rows[nt] = (int)i; cols[nt] = (int)i; vals[nt] = m->diag[i]; nt++;
        for (int32_t k = m->off[i]; k < m->off[i+1]; k++) {
            int32_t j = m->col[k];
            if (j >= (int32_t)i) continue;                 /* lower triangle, row > col */
            double v = m->val[k];
            int32_t kt = af_slot(m, j, (int32_t)i);
            double t = kt >= 0 ? m->val[kt] : 0.0;
            if (fabs(v - t) > 1e-12 * fmax(fabs(v), fabs(t))) { symmetric = 0; break; }
            if (fabs(v) > 0.0) { rows[nt] = (int)i; cols[nt] = (int)j; vals[nt] = v; nt++; }
        }
    }
    if (symmetric && Sparse_factor_spd((int)n, (int)nt, rows, cols, vals, &s->f) != 0) s->f = NULL;
    Arena_restore(arena, mark);
}

static int af_solver_solve(AfSolver *s, const double *b, double *x,
                           double *r, double *z, double *p, double *q, double tol, int maxit)
{
    if (s->f && Sparse_factor_solve(s->f, b, x) == 0) {
        af_matvec(s->m, x, q);
        double rn = 0.0, bn = 0.0;
        for (size_t i = 0; i < s->m->n; i++) { double d = b[i] - q[i]; rn += d*d; bn += b[i]*b[i]; }
        if (isfinite(rn) && sqrt(rn) <= tol * (bn > 0.0 ? sqrt(bn) : 1.0)) return 0;
    }
    return af_pcg(s->m, b, x, r, z, p, q, tol, maxit);
}

static void af_solver_free(AfSolver *s)
{
    if (s->f) Sparse_factor_free(&s->f);
}

/* ---- boundary structure -------------------------------------------------- */

typedef struct AfTopo {
    size_t   nv, nf;
    CSR_T    adj;
    int32_t *edge_count;   /* [nnz] faces incident to the slot's edge */
    int32_t *bnext;        /* [nv] next boundary vertex, -1 = none */
    uint8_t *on_boundary;  /* [nv] */
    int32_t *loop_id;      /* [nv] boundary loop id or -1 */
    size_t   n_loops;
    int32_t *loop_start;   /* [n_loops] a vertex of each loop */
    size_t  *loop_len;     /* [n_loops] vertex count */
    double  *loop_len3d;   /* [n_loops] 3-D length */
    int32_t  outer;        /* longest loop */
} AfTopo;

/* Returns 0 or an ASM_FLAT_* failure. */
static int af_topology(Arena_T arena, const float *xyz, size_t nv,
                       const int32_t *faces, size_t nf, AfTopo *t)
{
    memset(t, 0, sizeof *t);
    t->nv = nv; t->nf = nf;
    t->adj = CSR_from_faces(arena, faces, nf, nv);
    const int32_t *off = CSR_offset(t->adj);
    const int32_t *col = CSR_target(t->adj);
    size_t nnz = (size_t)CSR_nnz(t->adj);
    t->edge_count = ARENA_CALLOC(arena, nnz, sizeof(int32_t));
    AfMat probe = { nv, off, col, NULL, NULL };
    for (size_t f = 0; f < nf; f++) {
        for (int e = 0; e < 3; e++) {
            int32_t a = faces[f*3 + (size_t)e];
            int32_t b = faces[f*3 + (size_t)((e+1)%3)];
            int32_t ka = af_slot(&probe, a, b);
            int32_t kb = af_slot(&probe, b, a);
            if (ka < 0 || kb < 0) return ASM_FLAT_BAD_INDEX;
            t->edge_count[ka]++;
            t->edge_count[kb]++;
        }
    }
    for (size_t k = 0; k < nnz; k++)
        if (t->edge_count[k] >= 3) return ASM_FLAT_NONMANIFOLD;

    t->bnext = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    t->on_boundary = ARENA_CALLOC(arena, nv, sizeof(uint8_t));
    t->loop_id = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    for (size_t i = 0; i < nv; i++) { t->bnext[i] = -1; t->loop_id[i] = -1; }
    size_t n_bedges = 0;
    for (size_t f = 0; f < nf; f++) {
        for (int e = 0; e < 3; e++) {
            int32_t a = faces[f*3 + (size_t)e];
            int32_t b = faces[f*3 + (size_t)((e+1)%3)];
            int32_t ka = af_slot(&probe, a, b);
            if (t->edge_count[ka] == 1) {
                if (t->bnext[a] != -1) return ASM_FLAT_NONMANIFOLD; /* pinch */
                t->bnext[a] = b;
                t->on_boundary[a] = 1;
                t->on_boundary[b] = 1;
                n_bedges++;
            }
        }
    }
    if (n_bedges == 0) return ASM_FLAT_NO_BOUNDARY;
    /* every boundary vertex must have an outgoing halfedge */
    for (size_t i = 0; i < nv; i++)
        if (t->on_boundary[i] && t->bnext[i] < 0) return ASM_FLAT_NONMANIFOLD;

    /* walk loops */
    size_t cap = 16;
    t->loop_start = ARENA_ALLOC(arena, cap * sizeof(int32_t));
    t->loop_len = ARENA_ALLOC(arena, cap * sizeof(size_t));
    t->loop_len3d = ARENA_ALLOC(arena, cap * sizeof(double));
    for (size_t i = 0; i < nv; i++) {
        if (!t->on_boundary[i] || t->loop_id[i] >= 0) continue;
        if (t->n_loops == cap) {
            size_t ncap = cap * 2;
            int32_t *ls = ARENA_ALLOC(arena, ncap * sizeof(int32_t));
            size_t *ll = ARENA_ALLOC(arena, ncap * sizeof(size_t));
            double *l3 = ARENA_ALLOC(arena, ncap * sizeof(double));
            memcpy(ls, t->loop_start, cap * sizeof(int32_t));
            memcpy(ll, t->loop_len, cap * sizeof(size_t));
            memcpy(l3, t->loop_len3d, cap * sizeof(double));
            t->loop_start = ls; t->loop_len = ll; t->loop_len3d = l3;
            cap = ncap;
        }
        int32_t id = (int32_t)t->n_loops;
        int32_t v = (int32_t)i;
        size_t len = 0;
        double len3 = 0.0;
        while (t->loop_id[v] < 0) {
            t->loop_id[v] = id;
            int32_t w = t->bnext[v];
            double pv[3], pw[3], d[3];
            af_get3(xyz, v, pv);
            af_get3(xyz, w, pw);
            af_sub3(pw, pv, d);
            len3 += af_len3(d);
            len++;
            v = w;
            if (len > nv) return ASM_FLAT_NONMANIFOLD;
        }
        if (v != (int32_t)i) return ASM_FLAT_NONMANIFOLD; /* did not close on its start */
        t->loop_start[t->n_loops] = (int32_t)i;
        t->loop_len[t->n_loops] = len;
        t->loop_len3d[t->n_loops] = len3;
        t->n_loops++;
    }
    t->outer = 0;
    for (size_t l = 1; l < t->n_loops; l++)
        if (t->loop_len3d[l] > t->loop_len3d[(size_t)t->outer]) t->outer = (int32_t)l;
    return ASM_FLAT_OK;
}

/* ---- Tutte embedding ------------------------------------------------------ */

/* Builds the capped Laplacian (real vertices + one virtual vertex per hole),
 * pins the outer loop on a circle, solves u and v.  uv is [nv*2]. */
static int af_tutte(Arena_T arena, const float *xyz, size_t nv,
                    const int32_t *faces, size_t nf, const AfTopo *t,
                    double area3d, double *uv, size_t *out_capped, int cap_mvc)
{
    const int32_t *off = CSR_offset(t->adj);
    const int32_t *col = CSR_target(t->adj);
    size_t nnz = (size_t)CSR_nnz(t->adj);
    size_t n_holes = t->n_loops - 1;
    size_t n = nv + n_holes;

    /* symmetric mean-value weights on the real edges */
    double *w = ARENA_CALLOC(arena, nnz, sizeof(double));
    AfMat probe = { nv, off, col, NULL, NULL };
    double mean_edge = 0.0;
    size_t n_edge = 0;
    for (size_t f = 0; f < nf; f++) {
        int32_t a = faces[f*3], b = faces[f*3+1], c = faces[f*3+2];
        double pa[3], pb[3], pc[3];
        af_get3(xyz, a, pa); af_get3(xyz, b, pb); af_get3(xyz, c, pc);
        double ang_a = af_angle(pa, pb, pc);
        double ang_b = af_angle(pb, pc, pa);
        double ang_c = af_angle(pc, pa, pb);
        double d[3];
        af_sub3(pb, pa, d); double lab = af_len3(d);
        af_sub3(pc, pb, d); double lbc = af_len3(d);
        af_sub3(pa, pc, d); double lca = af_len3(d);
        if (lab <= 0.0 || lbc <= 0.0 || lca <= 0.0) continue;
        mean_edge += lab + lbc + lca; n_edge += 3;
        /* tan(angle/2) at each corner contributes to both edges at that corner */
        double ta = tan(0.5 * ang_a), tb = tan(0.5 * ang_b), tc = tan(0.5 * ang_c);
        if (ta > 50.0) ta = 50.0; if (tb > 50.0) tb = 50.0; if (tc > 50.0) tc = 50.0;
        w[af_slot(&probe, a, b)] += ta / lab;  /* corner a, edge a-b */
        w[af_slot(&probe, a, c)] += ta / lca;  /* corner a, edge a-c */
        w[af_slot(&probe, b, a)] += tb / lab;
        w[af_slot(&probe, b, c)] += tb / lbc;
        w[af_slot(&probe, c, b)] += tc / lbc;
        w[af_slot(&probe, c, a)] += tc / lca;
    }
    if (n_edge == 0) return ASM_FLAT_DEGENERATE;
    /* Mean-value hole caps (cap_mvc): each hole is filled for the embedding only by a fan from a
     * virtual vertex at the loop's 3-D centroid, and the fan triangles are weighted by the same
     * mean-value formula as the real faces, including their share of the loop edges.  The uniform
     * cap weight below pulls every loop vertex to the hub with the strength of a real edge, so a
     * loop of hundreds of vertices collapses toward a point and its faces fold (PHerc0343: 1e-5
     * vox faces, thousands of flipped seeds); geometric weights keep a big hole big. */
    double *capw = NULL;
    if (cap_mvc) {
        capw = ARENA_CALLOC(arena, nv, sizeof(double));
        double *capc = ARENA_CALLOC(arena, nv, sizeof(double));   /* hub-side weight per loop vertex */
        for (size_t l = 0; l < t->n_loops; l++) {
            if ((int32_t)l == t->outer) continue;
            double c[3] = {0, 0, 0};
            int32_t v = t->loop_start[l];
            for (size_t k = 0; k < t->loop_len[l]; k++) {
                double pv[3]; af_get3(xyz, v, pv);
                for (int d = 0; d < 3; d++) c[d] += pv[d] / (double)t->loop_len[l];
                v = t->bnext[v];
            }
            v = t->loop_start[l];
            for (size_t k = 0; k < t->loop_len[l]; k++) {
                int32_t nx = t->bnext[v];
                double pv[3], pn[3], d[3];
                af_get3(xyz, v, pv); af_get3(xyz, nx, pn);
                af_sub3(pn, pv, d); double lvn = af_len3(d);
                af_sub3(c, pv, d); double lvc = af_len3(d);
                af_sub3(c, pn, d); double lnc = af_len3(d);
                if (lvn > 0.0 && lvc > 0.0 && lnc > 0.0) {
                    double tv = tan(0.5 * af_angle(pv, pn, c)), tn = tan(0.5 * af_angle(pn, pv, c));
                    double tc = tan(0.5 * af_angle(c, pv, pn));
                    if (tv > 50.0) tv = 50.0; if (tn > 50.0) tn = 50.0; if (tc > 50.0) tc = 50.0;
                    w[af_slot(&probe, v, nx)] += tv / lvn;
                    w[af_slot(&probe, nx, v)] += tn / lvn;
                    capw[v] += tv / lvc; capw[nx] += tn / lnc;
                    capc[v] += tc / lvc; capc[nx] += tc / lnc;
                }
                v = nx;
            }
        }
        for (size_t i = 0; i < nv; i++) {
            capw[i] = 0.5 * (capw[i] + capc[i]);
            if (t->on_boundary[i] && t->loop_id[i] != t->outer && capw[i] < 1e-9) capw[i] = 1e-9;
        }
    }
    mean_edge /= (double)n_edge;
    /* symmetrize */
    for (int32_t i = 0; i < (int32_t)nv; i++) {
        for (int32_t k = off[i]; k < off[i+1]; k++) {
            int32_t j = col[k];
            if (j < i) continue;
            int32_t kj = af_slot(&probe, j, i);
            double s = 0.5 * (w[k] + w[kj]);
            if (s < 1e-9) s = 1e-9;
            w[k] = s; w[kj] = s;
        }
    }

    /* extended CSR: real rows get their slots plus (maybe) one cap slot;
     * cap rows get the hole loop. */
    int32_t *eoff = ARENA_ALLOC(arena, (n + 1) * sizeof(int32_t));
    size_t enz = nnz;
    for (size_t i = 0; i < nv; i++)
        if (t->on_boundary[i] && t->loop_id[i] != t->outer) enz++;
    for (size_t l = 0; l < t->n_loops; l++)
        if ((int32_t)l != t->outer) enz += t->loop_len[l];
    int32_t *ecol = ARENA_ALLOC(arena, enz * sizeof(int32_t));
    double *eval = ARENA_ALLOC(arena, enz * sizeof(double));
    double *ediag = ARENA_CALLOC(arena, n, sizeof(double));
    double wcap = 1.0 / mean_edge;
    /* cap index for hole loop l: nv + rank among holes */
    int32_t *cap_of_loop = ARENA_ALLOC(arena, t->n_loops * sizeof(int32_t));
    {
        int32_t r = 0;
        for (size_t l = 0; l < t->n_loops; l++)
            cap_of_loop[l] = ((int32_t)l == t->outer) ? -1 : (int32_t)nv + r++;
    }
    size_t pos = 0;
    for (size_t i = 0; i < nv; i++) {
        eoff[i] = (int32_t)pos;
        for (int32_t k = off[i]; k < off[i+1]; k++) {
            ecol[pos] = col[k]; eval[pos] = -w[k]; ediag[i] += w[k]; pos++;
        }
        if (t->on_boundary[i] && t->loop_id[i] != t->outer) {
            double wc = capw ? capw[i] : wcap;
            ecol[pos] = cap_of_loop[t->loop_id[i]]; eval[pos] = -wc; ediag[i] += wc; pos++;
        }
    }
    for (size_t l = 0; l < t->n_loops; l++) {
        if ((int32_t)l == t->outer) continue;
        size_t row = (size_t)cap_of_loop[l];
        eoff[row] = (int32_t)pos;
        int32_t v = t->loop_start[l];
        for (size_t s = 0; s < t->loop_len[l]; s++) {
            double wc = capw ? capw[v] : wcap;
            ecol[pos] = v; eval[pos] = -wc; ediag[row] += wc; pos++;
            v = t->bnext[v];
        }
    }
    eoff[n] = (int32_t)pos;
    AfMat M = { n, eoff, ecol, eval, ediag };

    /* Dirichlet on the outer loop: circle of radius sqrt(area/pi), arc-length
     * parameterized, counter-clockwise in the loop's own order. */
    double *bu = ARENA_CALLOC(arena, n, sizeof(double));
    double *bv = ARENA_CALLOC(arena, n, sizeof(double));
    double *xu = ARENA_CALLOC(arena, n, sizeof(double));
    double *xv = ARENA_CALLOC(arena, n, sizeof(double));
    uint8_t *fixed = ARENA_CALLOC(arena, n, sizeof(uint8_t));
    double R = sqrt(area3d / AF_PI);
    if (!(R > 0.0)) return ASM_FLAT_DEGENERATE;
    {
        int32_t v = t->loop_start[(size_t)t->outer];
        double L = t->loop_len3d[(size_t)t->outer];
        double s = 0.0;
        for (size_t k = 0; k < t->loop_len[(size_t)t->outer]; k++) {
            double ang = 2.0 * AF_PI * s / L;
            xu[v] = R * cos(ang);
            xv[v] = R * sin(ang);
            fixed[v] = 1;
            int32_t wv = t->bnext[v];
            double pv[3], pw[3], d[3];
            af_get3(xyz, v, pv); af_get3(xyz, wv, pw); af_sub3(pw, pv, d);
            s += af_len3(d);
            v = wv;
        }
    }
    /* move fixed columns to the RHS, make fixed rows identity */
    for (size_t i = 0; i < n; i++) {
        if (fixed[i]) {
            ediag[i] = 1.0;
            for (int32_t k = eoff[i]; k < eoff[i+1]; k++) eval[k] = 0.0;
            bu[i] = xu[i]; bv[i] = xv[i];
            continue;
        }
        for (int32_t k = eoff[i]; k < eoff[i+1]; k++) {
            int32_t j = ecol[k];
            if (fixed[j]) {
                bu[i] -= eval[k] * xu[j];
                bv[i] -= eval[k] * xv[j];
                eval[k] = 0.0;
            }
        }
    }
    double *r = ARENA_ALLOC(arena, n * sizeof(double));
    double *z = ARENA_ALLOC(arena, n * sizeof(double));
    double *p = ARENA_ALLOC(arena, n * sizeof(double));
    double *q = ARENA_ALLOC(arena, n * sizeof(double));
    int maxit = (int)(4 * n + 200);
    if (maxit > 20000) maxit = 20000;
    AfSolver solver; af_solver_init(arena, &solver, &M);
    int solved = af_solver_solve(&solver, bu, xu, r, z, p, q, 1e-10, maxit) == 0 &&
                 af_solver_solve(&solver, bv, xv, r, z, p, q, 1e-10, maxit) == 0;
    af_solver_free(&solver);
    if (!solved) return ASM_FLAT_SOLVE;
    for (size_t i = 0; i < nv; i++) { uv[i*2] = xu[i]; uv[i*2+1] = xv[i]; }
    *out_capped = n_holes;
    return ASM_FLAT_OK;
}

/* ---- ARAP local/global -------------------------------------------------- */

typedef struct AfRef {
    double x1, y2, x2;   /* reference frame: p0=(0,0) p1=(x1,0) p2=(x2,y2) */
    double area;
    double cot[3];       /* cot of the angle opposite edge e (e = (v_e, v_{e+1})) */
} AfRef;

static void af_reference(const float *xyz, const int32_t *faces, size_t nf, AfRef *ref)
{
    for (size_t f = 0; f < nf; f++) {
        double p0[3], p1[3], p2[3], e1[3], e2[3];
        af_get3(xyz, faces[f*3], p0);
        af_get3(xyz, faces[f*3+1], p1);
        af_get3(xyz, faces[f*3+2], p2);
        af_sub3(p1, p0, e1);
        af_sub3(p2, p0, e2);
        double l1 = af_len3(e1);
        double d = (l1 > 0.0) ? af_dot3(e2, e1) / l1 : 0.0;
        double cross[3] = {e1[1]*e2[2]-e1[2]*e2[1],e1[2]*e2[0]-e1[0]*e2[2],e1[0]*e2[1]-e1[1]*e2[0]};
        double twice_area = af_len3(cross);
        double h = l1 > 0 ? twice_area/l1 : 0;
        ref[f].x1 = l1; ref[f].x2 = d; ref[f].y2 = h;
        ref[f].area = 0.5 * l1 * h;
        /* All three cotangents have one area denominator. Cap them with
         * one positive triangle weight: clipping each edge independently
         * can turn an obtuse face's positive energy into a negative one.
         * Dot/cross products also retain thin faces whose acos or squared
         * height subtraction rounds away their nonzero area. */
        double e12[3]; af_sub3(p2,p1,e12);
        double c0 = af_dot3(e2,e12), c1 = af_dot3(e1,e2), c2 = -af_dot3(e1,e12);
        double largest = fmax(fabs(c0),fmax(fabs(c1),fabs(c2)));
        double weight = twice_area > 0 && largest > 0 ? fmin(1/twice_area,20/largest) : 0;
        ref[f].cot[0] = weight*c0; ref[f].cot[1] = weight*c1; ref[f].cot[2] = weight*c2;
    }
}

/* AsmFlatten_face_degenerate for a face whose reference area is known: not positive and finite, or
 * a sliver whose smallest height is below ASM_FLAT_SLIVER_RATIO of its longest edge. */
static int af_degenerate(const float *xyz, const int32_t *face, double area)
{
    if (!(area > 0) || !isfinite(area)) return 1;
    double p[3][3], longest2 = 0.0;
    for (int c = 0; c < 3; c++) af_get3(xyz, face[c], p[c]);
    for (int e = 0; e < 3; e++) {
        double d[3] = {0.0, 0.0, 0.0};
        af_sub3(p[(e + 1) % 3], p[e], d);
        longest2 = fmax(longest2, af_dot3(d, d));
    }
    return 2.0 * area < ASM_FLAT_SLIVER_RATIO * longest2;
}

/* 2x2 Jacobian of the map reference->uv for face f. */
static void af_jacobian(const AfRef *rf, const double *uv, const int32_t *fv, double J[4])
{
    double u0 = uv[(size_t)fv[0]*2], v0 = uv[(size_t)fv[0]*2+1];
    double u1 = uv[(size_t)fv[1]*2], v1 = uv[(size_t)fv[1]*2+1];
    double u2 = uv[(size_t)fv[2]*2], v2 = uv[(size_t)fv[2]*2+1];
    /* D = [uv1-uv0, uv2-uv0], X = [x1-x0, x2-x0] = [[x1, x2],[0, y2]]; J = D X^-1 */
    double du1 = u1-u0, dv1 = v1-v0, du2 = u2-u0, dv2 = v2-v0;
    double x1 = rf->x1, x2 = rf->x2, y2 = rf->y2;
    double det = x1 * y2;
    if (!(x1 > 0) || !(y2 > 0) || !isfinite(det)) {
        J[0] = J[1] = J[2] = J[3] = NAN; return;
    }
    /* X^-1 = 1/det * [[y2, -x2],[0, x1]] */
    J[0] = du1/x1;                          /* dU/dx */
    J[1] = (du2-J[0]*x2)/y2;               /* dU/dy */
    J[2] = dv1/x1;                          /* dV/dx */
    J[3] = (dv2-J[2]*x2)/y2;               /* dV/dy */
}

static void af_singular(const double J[4], double *lo, double *hi, double *det)
{
    double a = J[0], b = J[1], c = J[2], d = J[3];
    double s1 = sqrt((a+d)*(a+d) + (b-c)*(b-c));
    double s2 = sqrt((a-d)*(a-d) + (b+c)*(b+c));
    *hi = 0.5 * (s1 + s2);
    *det = a*d - b*c;
    *lo = *hi > 0 ? fabs(*det)/(*hi) : 0;
}

/* closest rotation to J (polar factor), always det +1 */
static void af_polar(const double J[4], double R[4])
{
    double p = J[0] + J[3], q = J[2] - J[1];
    double n = sqrt(p*p + q*q);
    if (n < 1e-12) { R[0] = 1; R[1] = 0; R[2] = 0; R[3] = 1; return; }
    p /= n; q /= n;
    R[0] = p; R[1] = -q; R[2] = q; R[3] = p;
}

static double af_arap_energy(const AfRef *ref, const int32_t *faces, size_t nf,
                              const double *uv)
{
    double energy = 0;
    for (size_t f = 0; f < nf; f++) {
        double J[4], R[4]; af_jacobian(ref+f,uv,faces+3*f,J); af_polar(J,R);
        double px[3] = {0,ref[f].x1,ref[f].x2}, py[3] = {0,0,ref[f].y2};
        for (size_t k = 0; k < 3; k++) {
            size_t j = (k+1)%3, a = (size_t)faces[3*f+k], b = (size_t)faces[3*f+j];
            double x = px[k]-px[j], y = py[k]-py[j];
            double du = uv[2*a]-uv[2*b]-R[0]*x-R[1]*y;
            double dv = uv[2*a+1]-uv[2*b+1]-R[2]*x-R[3]*y;
            energy += ref[f].cot[k]*(du*du+dv*dv);
        }
    }
    return energy;
}

static void af_normalize_frame(double *uv, size_t nv, const int32_t *faces, size_t nf, int mirror);

/* The float-rounded copy of uv that the shipped chart carries. */
static void af_encode(const double *uv, double *scratch, size_t nv)
{
    memcpy(scratch,uv,2*nv*sizeof(double));
    for (size_t k = 0; k < 2*nv; k++) scratch[k] = (float)scratch[k];
}

static int af_encoded_feasible(const double *uv, double *scratch, size_t nv, const int32_t *faces, size_t nf)
{
    af_encode(uv,scratch,nv);
    return UvGuard_mesh(scratch,faces,nf);
}

typedef struct AfBoundaryQuery {
    AsmContacts *query;
    const int32_t *faces;
    uint8_t *blocked;
} AfBoundaryQuery;

/* Query actual triangles incident to every boundary loop. This distinguishes
 * touching edges from material overlapping on the same side of an edge,
 * including collinear boundaries and intersections exactly at a vertex. The
 * numerical tolerance is identical to the complete field audit. */
static AfBoundaryQuery af_boundary_query(Arena_T arena, const AfTopo *topo,
                                         const int32_t *faces, size_t nf, const double *uv)
{
    size_t count = 0;
    for (size_t f = 0; f < nf; f++) for (int k = 0; k < 3; k++)
        if (topo->on_boundary[faces[3*f+k]]) { count++; break; }
    int32_t *boundary = ARENA_ALLOC(arena,3*count*sizeof(*boundary)); count = 0;
    for (size_t f = 0; f < nf; f++) for (int k = 0; k < 3; k++)
        if (topo->on_boundary[faces[3*f+k]]) { memcpy(boundary+3*count++,faces+3*f,3*sizeof(*faces)); break; }
    AfBoundaryQuery result = {af_cw_new(AF_PROF_CW_BOUNDARY_S, arena,topo->nv,boundary,count,uv,1e-7),boundary,NULL};
    return result;
}
static void af_boundary_block(void *context, size_t a, size_t b, double area)
{
    AfBoundaryQuery *q = context; (void)area;
    if (q->blocked) for (int k = 0; k < 3; k++)
        q->blocked[q->faces[3*a+k]] = q->blocked[q->faces[3*b+k]] = 1;
}
static int af_boundary_clear(const AfTopo *topo, const double *uv, AfBoundaryQuery *query, uint8_t *blocked)
{
    AsmContactStats stats; (void)topo; query->blocked = blocked;
    return query->query && !af_cw_measure(AF_PROF_CW_BOUNDARY_S, query->query,uv,NULL,af_boundary_block,query,&stats) && !stats.pairs;
}

/* A single limiting triangle must not freeze the unconstrained solve of an
 * entire chart. Damp its incident vertices, propagate through every affected
 * face, then send the resulting direction through the same objective and
 * continuous-orientation line search. This does not edit or remove faces. */
static int af_local_direction(const double *uv, const double *raw, double *target, double *encoded,
                               double *alpha, uint8_t *blocked, size_t nv, const int32_t *faces, size_t nf, int encoded_ready,
                               const AfTopo *topo, AfBoundaryQuery *boxes)
{
    for (size_t v = 0; v < nv; v++) alpha[v] = 1;
    af_prof[AF_PROF_CW_BLD_CALLS] += 1;
    for (int pass = 0; pass < 48; pass++) {
        for (size_t v = 0; v < nv; v++) for (int d = 0; d < 2; d++) target[2*v+d] = uv[2*v+d]+alpha[v]*(raw[2*v+d]-uv[2*v+d]);
        /* the face loop below guards every encoded face itself; the whole-mesh
         * verdict af_encoded_feasible would add was discarded here */
        if (encoded_ready) af_encode(target,encoded,nv);
        memset(blocked,0,nv); size_t bad = 0;
        for (size_t f = 0; f < nf; f++) if (!UvGuard_interval(uv,target,faces+3*f,1) ||
            (encoded_ready && !UvGuard_positive(encoded,faces+3*f))) {
            bad++; for (int k = 0; k < 3; k++) blocked[faces[3*f+k]] = 1;
        }
        double bld0 = ves_clock_sec();
        if (!af_boundary_clear(topo,target,boxes,blocked)) bad++;
        if (encoded_ready && !af_boundary_clear(topo,encoded,boxes,blocked)) bad++;
        af_prof[AF_PROF_CW_BLD_S] += ves_clock_sec() - bld0; af_prof[AF_PROF_CW_BLD_N] += encoded_ready ? 2 : 1;
        if (!bad) return 1;
        for (size_t v = 0; v < nv; v++) if (blocked[v]) alpha[v] *= .5;
    }
    return 0;
}

#include "asm_slim_primary.inc"

static int af_slim(Arena_T arena, const float *xyz, size_t nv,
                   const int32_t *faces, size_t nf, const AfTopo *t,
                   double *uv, int max_iters, int *out_iters)
{
(void)t;
    return af_slim_primary(arena, xyz, nv, faces, nf, uv, NULL, max_iters, out_iters);
}

/* af_arap with a SET of pinned vertices (pinned[v] != 0) held at their uv in place of the one gauge pin: the pinned rows
 * are the identity and their columns move to the right-hand side once (the pinned values never change); the local step,
 * the injective line search and the encoded and boundary guards are af_arap's. At least one vertex must be pinned (the
 * pins fix the gauge). The local warm union (af_flatten_warm_local) solves its free region with it. */
static int af_slim_pinned(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf, const AfTopo *t,
                          double *uv, const uint8_t *pinned, int max_iters, int *out_iters)
{
(void)t;
    return af_slim_primary(arena, xyz, nv, faces, nf, uv, pinned, max_iters, out_iters);
}

/* ---- frame normalization ---------------------------------------------------- */

static double af_sd_energy(const AfRef *ref, const int32_t *faces, size_t nf, const double *uv, double *bad_area)
{
    double energy = 0; if (bad_area) *bad_area = 0;
    for (size_t f = 0; f < nf; f++) {
        double j[4], lo, hi, det; af_jacobian(ref+f,uv,faces+3*f,j); af_singular(j,&lo,&hi,&det);
        if (!(det > 0) || !(lo > 0) || !isfinite(hi)) return INFINITY;
        double norm = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
        energy += ref[f].area*fmax(0,norm*(1+1/(det*det))-4);
        if (bad_area && (lo < .75 || hi > 1.25)) *bad_area += ref[f].area;
    } return energy;
}

/* Guarded ARAP can reach a limiting face before the rest metric is recovered.
 * Use the maintained native SLIM solver for that metric continuation, keeping
 * the same original triangles, boundary, gauge and actual float32 certificate.
 * Its candidate is a proposal; this routine independently checks the committed
 * path and stored metric. No metric substitution, cuts, guides or repacking. */
static void af_metric_continue(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                                double *uv, double area, int max_iters, AsmFlattenStats *st)
{
    if (max_iters <= 0 || af_expired()) return;
    Arena_Mark mark = Arena_save(arena); AfRef *ref = ARENA_ALLOC(arena,nf*sizeof(AfRef)); af_reference(xyz,faces,nf,ref);
    double bad = 0, baseline = af_sd_energy(ref,faces,nf,uv,&bad);
    /* A small damaged patch still fails the individual-face certificate.
     * Its source area must not decide whether it receives any repair. */
    if (!(bad > 0) || !isfinite(baseline)) { Arena_restore(arena,mark); return; }
    double *target = ARENA_ALLOC(arena,2*nv*sizeof(double)), *trial = ARENA_ALLOC(arena,2*nv*sizeof(double)), *encoded = ARENA_ALLOC(arena,2*nv*sizeof(double));
    SlimRefineOpts opts; SlimRefine_defaults(&opts); opts.iterations = max_iters < 60 ? 60 : max_iters;
    opts.pcg_iterations = 240; opts.threads = 1; opts.local_steps = 1; opts.local_step_min_faces = 1;
    opts.pcg_tolerance = ASM_FLATTEN_SLIM_PCG_TOLERANCE;
    opts.guard_boundary = 1; opts.strip_pack = 0; opts.verbose = 0;
    uint8_t *fixed = ARENA_CALLOC(arena,nv,1); fixed[0] = 1; opts.fixed_vertices = fixed;
    /* zeroed here: SLIM's argument checks return before it clears its stats */
    SlimRefineStats result; memset(&result,0,sizeof result);
    int rc = SlimRefine_run_double(arena,xyz,nv,faces,nf,uv,&opts,target,&result);
    /* Diagnostics only: what the continuation costs, split by outcome (the
     * accepted case adds its own line below). Calls under 0.25 s are not logged. */
    if (result.total_seconds >= .25)
        fprintf(stderr,"[assemble flatten] metric continuation SLIM: %zu faces, rc %d, %zu iterations (%d converged), "
                "pcg %zu (max %d, residual max %.2g), energy %.6g -> %.6g, flips %zu, boundary %zu; amg %.2f s, pcg %.2f s, "
                "line search %.2f s, total %.2f s\n",nf,rc,result.iterations_run,result.converged,result.pcg_iterations_total,
                result.pcg_iterations_max,result.pcg_relative_residual_max,result.energy_before,result.energy_after,
                result.flips_after,result.boundary_intersections_after,result.amg_seconds,result.pcg_seconds,
                result.line_search_seconds,result.total_seconds);
    if (!rc && !result.flips_after && !result.boundary_intersections_after) {
        for (int ls = 0; ls < 32; ls++) {
            double alpha = ldexp(1.,-ls); int valid = 1;
            /* The complete SLIM result already followed its guarded curved
             * sequence of steps. A straight shortcut between its endpoints
             * need not be feasible. Only interpolated fallback proposals
             * introduce a new path requiring this additional interval guard. */
            if (ls) for (size_t f = 0; f < nf; f++) if (!UvGuard_interval(uv,target,faces+3*f,alpha)) { valid = 0; break; }
            if (!valid) continue;
            for (size_t k = 0; k < 2*nv; k++) trial[k] = uv[k]+alpha*(target[k]-uv[k]);
            if (!af_encoded_feasible(trial,encoded,nv,faces,nf)) continue;
            double after_bad = 0, energy = af_sd_energy(ref,faces,nf,encoded,&after_bad);
            if (!isfinite(energy) || !(energy < baseline) || after_bad > bad+32*DBL_EPSILON*area) continue;
            Arena_Mark query_mark = Arena_save(arena);
            AsmContacts *query = af_cw_new(AF_PROF_CW_METRIC_S, arena,nv,faces,nf,encoded,1e-7); AsmContactStats contacts;
            int clear = query && !af_cw_measure(AF_PROF_CW_METRIC_S, query,encoded,NULL,NULL,NULL,&contacts) && !contacts.pairs;
            Arena_restore(arena,query_mark);
            if (!clear) continue;
            memcpy(uv,trial,2*nv*sizeof(double)); st->metric_refine_iters = (int)result.iterations_run;
            fprintf(stderr,"[assemble flatten] metric continuation: %zu faces, bad source area %.4g%% -> %.4g%%, alpha %.4g\n",nf,100*bad/area,100*after_bad/area,alpha); break;
        }
    }
    Arena_restore(arena,mark);
}

/* Diagnostic (profile detail): the area fraction of faces outside the strict band or folded, and the
 * fraction within 10%. */
static double af_prof_bad(const AfRef *ref, const int32_t *faces, size_t nf, const double *uv, double area,
                          double *within10)
{
    double bad = 0.0, w10 = 0.0;
    for (size_t f = 0; f < nf; f++) {
        double j[4], lo, hi, det; af_jacobian(ref+f,uv,faces+3*f,j); af_singular(j,&lo,&hi,&det);
        if (!(det > 0) || !(lo >= .75) || !(hi <= 1.25)) bad += ref[f].area;
        else if (lo >= .9 && hi <= 1.1) w10 += ref[f].area;
    }
    if (within10) *within10 = area > 0 ? w10 / area : 0.0;
    return area > 0 ? bad / area : 0.0;
}

static void af_normalize_frame(double *uv, size_t nv, const int32_t *faces, size_t nf,
                               int mirror)
{
    (void)faces; (void)nf;
    if (mirror) for (size_t i = 0; i < nv; i++) uv[i*2] = -uv[i*2];
    double cu = 0.0, cv = 0.0;
    for (size_t i = 0; i < nv; i++) { cu += uv[i*2]; cv += uv[i*2+1]; }
    cu /= (double)nv; cv /= (double)nv;
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (size_t i = 0; i < nv; i++) {
        double x = uv[i*2] - cu, y = uv[i*2+1] - cv;
        sxx += x*x; sxy += x*y; syy += y*y;
    }
    double ang = 0.5 * atan2(2.0 * sxy, sxx - syy); /* principal axis angle */
    double c = cos(-ang), s = sin(-ang);
    double m3 = 0.0;
    for (size_t i = 0; i < nv; i++) {
        double x = uv[i*2] - cu, y = uv[i*2+1] - cv;
        double xr = c*x - s*y, yr = s*x + c*y;
        uv[i*2] = xr; uv[i*2+1] = yr;
        m3 += xr*xr*xr;
    }
    if (m3 < 0.0) for (size_t i = 0; i < nv; i++) { uv[i*2] = -uv[i*2]; uv[i*2+1] = -uv[i*2+1]; }
}

/* A stalled circular embedding need not be the only feasible initializer.
 * A projection of the ORIGINAL source geometry is another candidate. Keep
 * its original units, align only its rigid gauge, and certify every encoded
 * triangle before it can replace a map. */
static int af_recovery_candidate(Arena_T arena, const AfRef *ref,
                                  const int32_t *faces, size_t nf, size_t nv,
                                  const double *candidate, double *encoded,
                                  double *current, double *energy, double *bad)
{
    if (!af_encoded_feasible(candidate,encoded,nv,faces,nf)) return 0;
    double after_bad = 0, after = af_sd_energy(ref,faces,nf,encoded,&after_bad);
    if (!isfinite(after) || !(after < *energy) || after_bad > *bad) return 0;
    double total_area = 0, before10 = 0, after10 = 0;
    for (size_t f = 0; f < nf; f++) {
        double before_uv[6], before_j[4], after_j[4], blo,bhi,bdet,alo,ahi,adet;
        int32_t local[3] = {0,1,2};
        for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++)
            before_uv[2*k+d] = (float)current[2*(size_t)faces[3*f+k]+d];
        af_jacobian(ref+f,before_uv,local,before_j); af_singular(before_j,&blo,&bhi,&bdet);
        af_jacobian(ref+f,encoded,faces+3*f,after_j); af_singular(after_j,&alo,&ahi,&adet);
        total_area += ref[f].area;
        if (blo >= .9 && bhi <= 1.1) before10 += ref[f].area;
        if (alo >= .9 && ahi <= 1.1) after10 += ref[f].area;
        if (blo >= .75 && bhi <= 1.25) {
            if (alo < .75 || ahi > 1.25) return 0;
        } else {
            double old_violation = fmax(.75/blo,bhi/1.25), violation = fmax(.75/alo,ahi/1.25);
            if (violation > old_violation) return 0;
        }
    }
    /* Preserve the independent chart-area quality gate as well as every
     * strict original-face certificate. Lower SD energy alone is not enough. */
    if (after10 < fmin(ASM_CHART_WITHIN10_MIN_FRACTION*total_area,before10)) return 0;
    Arena_Mark mark = Arena_save(arena);
    AsmContacts *query = af_cw_new(AF_PROF_CW_RECOVERY_S, arena,nv,faces,nf,encoded,1e-7); AsmContactStats contacts;
    int clear = query && !af_cw_measure(AF_PROF_CW_RECOVERY_S, query,encoded,NULL,NULL,NULL,&contacts) && !contacts.pairs;
    Arena_restore(arena,mark);
    if (!clear) return 0;
    memcpy(current,candidate,2*nv*sizeof(double)); *energy = after; *bad = after_bad;
    return 1;
}

static void af_projection_recover(Arena_T arena, const float *xyz, size_t nv,
                                   const int32_t *faces, size_t nf, const AfTopo *topo,
                                   double *uv, int max_iters, AsmFlattenStats *st)
{
    if (max_iters <= 0) return;
    Arena_Mark mark = Arena_save(arena);
    AfRef *ref = ARENA_ALLOC(arena,nf*sizeof(AfRef)); af_reference(xyz,faces,nf,ref);
    double *encoded = ARENA_ALLOC(arena,2*nv*sizeof(double));
    for (size_t i = 0; i < 2*nv; i++) encoded[i] = (float)uv[i];
    double bad = 0, energy = af_sd_energy(ref,faces,nf,encoded,&bad), original_bad = bad;
    /* All faces may pass the broad band while too much original area still
     * fails the normal chart-quality gate. That map also needs recovery. */
    double total_area = 0, within10 = 0;
    for (size_t f = 0; f < nf; f++) {
        double j[4],lo,hi,det; af_jacobian(ref+f,encoded,faces+3*f,j); af_singular(j,&lo,&hi,&det);
        total_area += ref[f].area;
        if (lo >= .9 && hi <= 1.1) within10 += ref[f].area;
    }
    if (!(bad > 0 || within10 < ASM_CHART_WITHIN10_MIN_FRACTION*total_area) || !isfinite(energy)) { Arena_restore(arena,mark); return; }
    double center[3] = {0}, covariance[3][3] = {{0}}, eigen[3], basis[3][3];
    for (size_t i = 0; i < nv; i++) for (int d = 0; d < 3; d++) center[d] += xyz[3*i+d]/(double)nv;
    for (size_t i = 0; i < nv; i++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++)
        covariance[a][b] += ((double)xyz[3*i+a]-center[a])*((double)xyz[3*i+b]-center[b]);
    Eig3_sym(covariance,eigen,basis);
    double *candidate = ARENA_CALLOC(arena,2*nv,sizeof(double));
    for (size_t i = 0; i < nv; i++) for (int d = 0; d < 2; d++) for (int k = 0; k < 3; k++)
        candidate[2*i+d] += ((double)xyz[3*i+k]-center[k])*basis[k][d+1];
    if (!UvGuard_positive(candidate,faces)) for (size_t i = 0; i < nv; i++) candidate[2*i] = -candidate[2*i];
    if (!UvGuard_mesh(candidate,faces,nf)) { Arena_restore(arena,mark); return; }
    double cu = 0,cv = 0,tu = 0,tv = 0, dot = 0,cross = 0;
    for (size_t i = 0; i < nv; i++) {
        cu += candidate[2*i]/(double)nv; cv += candidate[2*i+1]/(double)nv;
        tu += uv[2*i]/(double)nv; tv += uv[2*i+1]/(double)nv;
    }
    for (size_t i = 0; i < nv; i++) {
        double u = candidate[2*i]-cu, v = candidate[2*i+1]-cv, a = uv[2*i]-tu, b = uv[2*i+1]-tv;
        dot += u*a+v*b; cross += u*b-v*a;
    }
    double theta = atan2(cross,dot), ct = cos(theta), sn = sin(theta);
    for (size_t i = 0; i < nv; i++) {
        double u = candidate[2*i]-cu, v = candidate[2*i+1]-cv;
        candidate[2*i] = ct*u-sn*v+tu; candidate[2*i+1] = sn*u+ct*v+tv;
    }
    if (!af_encoded_feasible(candidate,encoded,nv,faces,nf)) { Arena_restore(arena,mark); return; }
    Arena_Mark query_mark = Arena_save(arena);
    AsmContacts *query = af_cw_new(AF_PROF_CW_PROJECTION_S, arena,nv,faces,nf,encoded,1e-7); AsmContactStats contacts;
    int clear = query && !af_cw_measure(AF_PROF_CW_PROJECTION_S, query,encoded,NULL,NULL,NULL,&contacts) && !contacts.pairs;
    Arena_restore(arena,query_mark);
    if (!clear) { Arena_restore(arena,mark); return; }
    int accepted = af_recovery_candidate(arena,ref,faces,nf,nv,candidate,encoded,uv,&energy,&bad);
    int iters = 0;
    if (af_slim(arena,xyz,nv,faces,nf,topo,candidate,max_iters,&iters) == ASM_FLAT_OK) {
        AsmFlattenStats refinement = {0};
        af_metric_continue(arena,xyz,nv,faces,nf,candidate,st->area3d,max_iters,&refinement);
        if (af_recovery_candidate(arena,ref,faces,nf,nv,candidate,encoded,uv,&energy,&bad)) accepted = 1;
        st->arap_iters += iters; st->metric_refine_iters += refinement.metric_refine_iters;
    }
    if (accepted) fprintf(stderr,"[assemble flatten] source projection recovery: %zu faces, bad source area %.17g -> %.17g; original metric and encoded contact guards pass\n",nf,original_bad,bad);
    Arena_restore(arena,mark);
}

/* Find a local original-metric certificate when aggregate SD minimization
 * leaves a few faces outside the strict band. The caller keeps its old map
 * unless EVERY encoded original face passes, with no chart self-contact. */
typedef struct AfBand {
    const AfRef *ref; const int32_t *faces;
    const size_t *active, *vertices; const int32_t *index;
    size_t na, n;
    const double *seed, *scale;
    double *trial;
} AfBand;

static void af_band_basis(const AfRef *r, double g[6])
{
    g[2] = 1/r->x1; g[3] = -r->x2/(r->x1*r->y2);
    g[4] = 0; g[5] = 1/r->y2;
    g[0] = -g[2]; g[1] = -g[3]-g[5];
}

static double af_band_loss(AfBand *s, const double *x, double *gradient)
{
    double loss = 0;
    memset(gradient,0,2*s->n*sizeof *gradient);
    for (size_t i = 0; i < s->n; i++) for (size_t d = 0; d < 2; d++)
        s->trial[2*s->vertices[i]+d] = s->seed[2*s->vertices[i]+d]+x[2*i+d]/s->scale[i];
    for (size_t k = 0; k < s->na; k++) {
        size_t f = s->active[k]; const int32_t *fv = s->faces+3*f;
        double j[4],lo,hi,det; af_jacobian(s->ref+f,s->trial,fv,j); af_singular(j,&lo,&hi,&det);
        if (!(det > 0) || !(lo > 0) || !isfinite(hi)) return INFINITY;
        double dhi = hi-fmin(1.2498,fmax(.7502,hi));
        double dlo = lo-fmin(1.2498,fmax(.7502,lo));
        loss += dhi*dhi+dlo*dlo;
        if (!dhi && !dlo) continue;
        /* J V diag((sigma-clamp(sigma))/sigma) V^T is J-P(J).
         * The original source frame supplies every gradient column. */
        double a = j[0]*j[0]+j[2]*j[2], b = j[0]*j[1]+j[2]*j[3], c = j[1]*j[1]+j[3]*j[3];
        double theta = .5*atan2(2*b,a-c), ct = cos(theta), sn = sin(theta);
        double h = dhi/hi, l = dlo/lo;
        double q00 = h*ct*ct+l*sn*sn, q01 = (h-l)*ct*sn, q11 = h*sn*sn+l*ct*ct;
        double dj[4] = {2*(j[0]*q00+j[1]*q01),2*(j[0]*q01+j[1]*q11),
                        2*(j[2]*q00+j[3]*q01),2*(j[2]*q01+j[3]*q11)}, g[6];
        af_band_basis(s->ref+f,g);
        for (int v = 0; v < 3; v++) {
            int32_t i = s->index[fv[v]]; if (i < 0) continue;
            gradient[2*(size_t)i] += (dj[0]*g[2*v]+dj[1]*g[2*v+1])/s->scale[i];
            gradient[2*(size_t)i+1] += (dj[2]*g[2*v]+dj[3]*g[2*v+1])/s->scale[i];
        }
    }
    for (size_t i = 0; i < s->n; i++) for (size_t d = 0; d < 2; d++) {
        double move = x[2*i+d]/s->scale[i];
        loss += 1e-8*move*move;
        gradient[2*i+d] += 2e-8*move/s->scale[i];
    }
    return isfinite(loss) ? loss : INFINITY;
}

static double af_band_dot(const double *a, const double *b, size_t n)
{
    double result = 0; for (size_t i = 0; i < n; i++) result += a[i]*b[i]; return result;
}

static int af_band_certificate(Arena_T arena, const AfRef *ref,
                                const int32_t *faces, size_t nf, size_t nv,
                                const double *trial, double *encoded)
{
    if (!af_encoded_feasible(trial,encoded,nv,faces,nf)) return 0;
    for (size_t f = 0; f < nf; f++) {
        double j[4],lo,hi,det; af_jacobian(ref+f,encoded,faces+3*f,j); af_singular(j,&lo,&hi,&det);
        if (!(det > 0) || !(lo >= .75) || !(hi <= 1.25)) return 0;
    }
    Arena_Mark mark = Arena_save(arena);
    AsmContacts *query = af_cw_new(AF_PROF_CW_BAND_S, arena,nv,faces,nf,encoded,1e-7); AsmContactStats contacts;
    int clear = query && !af_cw_measure(AF_PROF_CW_BAND_S, query,encoded,NULL,NULL,NULL,&contacts) && !contacts.pairs;
    Arena_restore(arena,mark); return clear;
}

/* The band certificate restricted to what a step can change (ASM_FLATTEN_BAND_FAST, 2026-10-13). A step moves only the
 * recovery's free vertices; every face without one keeps the seed's encoded coordinates bit for bit, so its share of
 * af_band_certificate -- orientation (UvGuard_mesh is per face), the strict band, contacts between two such faces -- is
 * the same at every step and is measured once, on the seed:
 *   mode 2: one of them fails orientation or the band, or two of them touch: no step certifies (exactly 0, at no cost);
 *   mode 1: otherwise, after af_band_active_ok has checked the moved faces, a step certifies exactly when no pair with a
 *           moved face touches: the seed's contact tree refitted to the step over the moved faces, walking those pairs;
 *   mode 0: the full certificate every step -- off, or a seed whose full walk nears the leaf-pair budget (the budget
 *           stop decides there). Verify (VES_ASSEMBLY_BAND_FAST=2) computes both, returns the full one, counts mismatches. */
typedef struct AfBandFast {
    int mode;
    AsmContacts *query;
    uint8_t *active;          /* nf: the faces with a free vertex */
} AfBandFast;
static int af_band_fast_force = -1;   /* selftests: this mode for the process; -1 = the configured one */
static int af_band_fast_mode(void)
{
    if (af_band_fast_force >= 0) return af_band_fast_force;
    const char *e = getenv("VES_ASSEMBLY_BAND_FAST");
    return e && *e ? (int)strtol(e, NULL, 10) : ASM_FLATTEN_BAND_FAST;
}
static void af_band_fast_init(Arena_T arena, AfBandFast *bf, const AfRef *ref, const int32_t *faces, size_t nf, size_t nv,
                              const size_t *active, size_t na, const double *encoded)
{
    memset(bf, 0, sizeof *bf);
    if (af_band_fast_mode() <= 0) return;
    bf->active = ARENA_CALLOC(arena, nf ? nf : 1, 1);
    for (size_t k = 0; k < na; k++) bf->active[active[k]] = 1;
    for (size_t f = 0; f < nf; f++) if (!bf->active[f]) {
        const int32_t *tri = faces + 3*f;
        double j[4],lo,hi,det;
        if (!UvGuard_positive(encoded, tri)) { bf->mode = 2; return; }
        af_jacobian(ref+f,encoded,tri,j); af_singular(j,&lo,&hi,&det);
        if (!(det > 0) || !(lo >= .75) || !(hi <= 1.25)) { bf->mode = 2; return; }
    }
    AsmContacts *q = af_cw_new(AF_PROF_CW_BAND_S, arena, nv, faces, nf, encoded, 1e-7);
    AsmContactStats all, moving; memset(&all, 0, sizeof all); memset(&moving, 0, sizeof moving);
    if (!q || af_cw_measure(AF_PROF_CW_BAND_S, q, encoded, NULL, NULL, NULL, &all)) return;
    size_t budget = AsmContacts_budget(q);
    if (budget && 2*all.leaf_pairs >= budget) return;
    AsmContacts_active_faces(q, bf->active);
    if (af_cw_measure(AF_PROF_CW_BAND_S, q, encoded, NULL, NULL, NULL, &moving)) return;
    if (all.pairs > moving.pairs) { bf->mode = 2; return; }    /* two faces no step moves touch */
    bf->query = q; bf->mode = 1;
}
static int af_band_fast_certificate(Arena_T arena, AfBandFast *bf, const AfRef *ref, const int32_t *faces, size_t nf,
                                    size_t nv, const double *trial, double *encoded)
{
    int verify = af_band_fast_mode() == 2;
    if (bf->mode == 0) return af_band_certificate(arena, ref, faces, nf, nv, trial, encoded);
    int fast = 0;
    if (bf->mode == 1) {
        AsmContactStats moving; memset(&moving, 0, sizeof moving);
        double t = ves_clock_sec();
        int refit = AsmContacts_refit_changed(bf->query, encoded, bf->active);
        af_prof[AF_PROF_CW_BAND_S] += ves_clock_sec() - t;
        fast = !refit && !af_cw_measure(AF_PROF_CW_BAND_S, bf->query, encoded, NULL, NULL, NULL, &moving) && !moving.pairs;
    }
    if (!verify) return fast;
    int full = af_band_certificate(arena, ref, faces, nf, nv, trial, encoded);
    af_prof[AF_PROF_BAND_FAST_CHECKS] += 1;
    if (full != fast) af_prof[AF_PROF_BAND_FAST_MISMATCHES] += 1;
    return full;
}

/* The certificate restricted to what a band step moves: the free vertices' float32 coordinates and
 * the active faces' orientation and strict band. Every other face keeps the encoded seed's verdict,
 * so a failure here is a failure of the full certificate; a pass still runs the full one
 * (af_band_certificate, with the contact walk). Before 2026-10-12 every step paid the full O(nf)
 * pass, 21% of a 1218-density clean (30-48 s on 50-120k-face charts). */
static int af_band_active_ok(const AfRef *ref, const int32_t *faces, const size_t *active, size_t na,
                             const size_t *vertices, size_t n, const double *trial, double *encoded)
{
    for (size_t i = 0; i < n; i++) {
        size_t v = vertices[i];
        encoded[2*v] = (float)trial[2*v]; encoded[2*v+1] = (float)trial[2*v+1];
    }
    for (size_t k = 0; k < na; k++) {
        const int32_t *tri = faces + 3*active[k];
        if (!UvGuard_positive(encoded, tri)) return 0;
        double j[4],lo,hi,det; af_jacobian(ref+active[k],encoded,tri,j); af_singular(j,&lo,&hi,&det);
        if (!(det > 0) || !(lo >= .75) || !(hi <= 1.25)) return 0;
    }
    return 1;
}

/* the band recovery's step cap of the work in progress on this thread (the tile cut sets it; 0 = none) */
static VES_THREAD_LOCAL int af_band_cap = 0;
static int af_band_first = ASM_FLATTEN_BAND_FIRST;   /* process-wide, set once before any flatten */
static int af_band_stall = ASM_FLATTEN_BAND_STALL_STEPS;   /* process-wide, set once before any flatten */

/* The band recovery's stall stop: after `steps` accepted steps (1-based), with window[] holding the band loss after
 * each of the last `stall` steps, the recovery stops when the loss fell by less than ASM_FLATTEN_BAND_STALL_REL over
 * the last `stall` steps. A refused recovery leaves its map unchanged, so stopping one that would have been refused
 * anyway changes nothing; on the PHerc1218 21^3 inventory every refused recovery ran the full step limit (46,729 of
 * them, 90% of all band steps) while accepted ones needed 5 steps at the median and 116 at p99. Records `value`. */
static int af_band_stalled(double *window, int stall, int steps, double value)
{
    if (stall <= 0 || steps <= 0) return 0;
    size_t slot = (size_t)steps % (size_t)stall;
    int stalled = steps > stall && !(value < (1.0 - ASM_FLATTEN_BAND_STALL_REL) * window[slot]);
    window[slot] = value;
    return stalled;
}

/* pinned (NULL = none): vertices the recovery never moves, though they stay in the active faces' loss (a local warm
 * union's held part, whose faces are certified and must keep their map exactly) */
static void af_band_recover_pinned(Arena_T arena, const float *xyz, size_t nv,
                                   const int32_t *faces, size_t nf, double *uv,
                                   int max_iters, AsmFlattenStats *st, const uint8_t *pinned)
{
    if (max_iters <= 0 || af_expired()) return;
    Arena_Mark mark = Arena_save(arena);
    AfRef *ref = ARENA_ALLOC(arena,nf*sizeof *ref); af_reference(xyz,faces,nf,ref);
    double *seed = ARENA_ALLOC(arena,2*nv*sizeof *seed), *encoded = ARENA_ALLOC(arena,2*nv*sizeof *encoded);
    if (!af_encoded_feasible(uv,seed,nv,faces,nf)) { Arena_restore(arena,mark); return; }
    uint8_t *free_vertex = ARENA_CALLOC(arena,nv,1), *next = ARENA_ALLOC(arena,nv);
    size_t bad = 0;
    for (size_t f = 0; f < nf; f++) {
        double j[4],lo,hi,det; af_jacobian(ref+f,seed,faces+3*f,j); af_singular(j,&lo,&hi,&det);
        if (lo < .75 || hi > 1.25) { bad++; for (int k = 0; k < 3; k++) free_vertex[faces[3*f+k]] = 1; }
    }
    if (!bad) { Arena_restore(arena,mark); return; }
    if (bad > ASM_FLATTEN_BAND_RECOVER_MAX_BAD) {
        /* measured hopeless (pipeline_constants.h): keep the map, the caller's
         * certificate decides, and the next seed or excision tier gets the time */
        fprintf(stderr,"[assemble flatten] local original-metric recovery: %zu faces, %zu strict failures -> skipped (over %d)\n",
                nf,bad,ASM_FLATTEN_BAND_RECOVER_MAX_BAD);
        Arena_restore(arena,mark); return;
    }
    for (int ring = 0; ring < 8; ring++) {
        memcpy(next,free_vertex,nv);
        for (size_t f = 0; f < nf; f++) if (free_vertex[faces[3*f]] || free_vertex[faces[3*f+1]] || free_vertex[faces[3*f+2]])
            for (int k = 0; k < 3; k++) next[faces[3*f+k]] = 1;
        uint8_t *swap = next; next = free_vertex; free_vertex = swap;
    }
    if (pinned) for (size_t i = 0; i < nv; i++) if (pinned[i]) free_vertex[i] = 0;
    size_t n = 0, na = 0;
    for (size_t i = 0; i < nv; i++) n += free_vertex[i] != 0;
    for (size_t f = 0; f < nf; f++) na += free_vertex[faces[3*f]] || free_vertex[faces[3*f+1]] || free_vertex[faces[3*f+2]];
    /* This local proposal has bounded work. An oversized region retains its
     * original map and all failures remain in the normal complete audit. */
    if (!n || n > 8192 || na > 32768) { Arena_restore(arena,mark); return; }
    size_t *vertices = ARENA_ALLOC(arena,n*sizeof *vertices), *active = ARENA_ALLOC(arena,na*sizeof *active);
    int32_t *index = ARENA_ALLOC(arena,nv*sizeof *index);
    double *scale = ARENA_CALLOC(arena,n,sizeof *scale);
    size_t p = 0;
    for (size_t i = 0; i < nv; i++) { index[i] = -1; if (free_vertex[i]) { vertices[p] = i; index[i] = (int32_t)p++; } }
    p = 0;
    for (size_t f = 0; f < nf; f++) if (free_vertex[faces[3*f]] || free_vertex[faces[3*f+1]] || free_vertex[faces[3*f+2]]) {
        active[p++] = f; double g[6]; af_band_basis(ref+f,g);
        for (int k = 0; k < 3; k++) if (index[faces[3*f+k]] >= 0)
            scale[index[faces[3*f+k]]] += g[2*k]*g[2*k]+g[2*k+1]*g[2*k+1];
    }
    for (size_t i = 0; i < n; i++) scale[i] = sqrt(fmax(scale[i],1e-12));
    size_t count = 2*n; enum { HISTORY = 15 };
    double *x = ARENA_CALLOC(arena,count,sizeof *x), *g = ARENA_ALLOC(arena,count*sizeof *g);
    double *tx = ARENA_ALLOC(arena,count*sizeof *tx), *tg = ARENA_ALLOC(arena,count*sizeof *tg);
    double *direction = ARENA_ALLOC(arena,count*sizeof *direction);
    double *ss = ARENA_ALLOC(arena,HISTORY*count*sizeof *ss), *yy = ARENA_ALLOC(arena,HISTORY*count*sizeof *yy);
    double rho[HISTORY], coefficients[HISTORY]; int history = 0;
    double *trial = ARENA_ALLOC(arena,2*nv*sizeof *trial), *current = ARENA_ALLOC(arena,2*nv*sizeof *current);
    memcpy(trial,seed,2*nv*sizeof *trial); memcpy(current,seed,2*nv*sizeof *current);
    memcpy(encoded,seed,2*nv*sizeof *encoded);   /* the seed is encoded already: fixed vertices keep it */
    AfBandFast bfast; af_band_fast_init(arena,&bfast,ref,faces,nf,nv,active,na,encoded);
    if (bfast.mode == 2) af_prof[AF_PROF_BAND_FAST_SKIPPED] += 1;
    AfBand ctx = {ref,faces,active,vertices,index,na,n,seed,scale,trial};
    double value = af_band_loss(&ctx,x,g); int steps = 0, accepted = 0, stalled = 0;
    double *window = af_band_stall > 0 ? ARENA_ALLOC(arena,(size_t)af_band_stall*sizeof *window) : NULL;
    int limit = max_iters > 100 ? 4000 : 40*max_iters;
    if (limit > ASM_FLATTEN_BAND_RECOVER_MAX_STEPS) limit = ASM_FLATTEN_BAND_RECOVER_MAX_STEPS;
    if (af_band_cap > 0 && limit > af_band_cap) limit = af_band_cap;
    for (int step = 0; step < limit && isfinite(value); step++) {
        if (af_expired()) break;
        memcpy(direction,g,count*sizeof *direction);
        for (int h = history-1; h >= 0; h--) {
            coefficients[h] = rho[h]*af_band_dot(ss+(size_t)h*count,direction,count);
            for (size_t i = 0; i < count; i++) direction[i] -= coefficients[h]*yy[(size_t)h*count+i];
        }
        if (history) {
            double norm = af_band_dot(yy+(size_t)(history-1)*count,yy+(size_t)(history-1)*count,count);
            double factor = 1/(rho[history-1]*norm);
            for (size_t i = 0; i < count; i++) direction[i] *= factor;
        }
        for (int h = 0; h < history; h++) {
            double beta = rho[h]*af_band_dot(yy+(size_t)h*count,direction,count);
            for (size_t i = 0; i < count; i++) direction[i] += ss[(size_t)h*count+i]*(coefficients[h]-beta);
        }
        for (size_t i = 0; i < count; i++) direction[i] = -direction[i];
        double slope = af_band_dot(direction,g,count);
        if (!(slope < 0) || !isfinite(slope)) {
            history = 0; for (size_t i = 0; i < count; i++) direction[i] = -g[i];
            slope = -af_band_dot(g,g,count);
        }
        if (!(slope < 0) || !isfinite(slope)) break;
        double after = INFINITY; int found = 0;
        for (int line = 0; line < 40; line++) {
            double alpha = ldexp(1.,-line);
            for (size_t i = 0; i < count; i++) tx[i] = x[i]+alpha*direction[i];
            after = af_band_loss(&ctx,tx,tg);
            if (!(after < value) || after > value+1e-4*alpha*slope) continue;
            int path = 1;
            for (size_t k = 0; k < na; k++) if (!UvGuard_interval(current,trial,faces+3*active[k],1)) { path = 0; break; }
            if (path) { found = 1; break; }
        }
        if (!found) break;
        steps++;
        if (af_band_active_ok(ref,faces,active,na,vertices,n,trial,encoded) &&
            af_band_fast_certificate(arena,&bfast,ref,faces,nf,nv,trial,encoded)) {
            memcpy(uv,encoded,2*nv*sizeof *uv); accepted = 1; break;
        }
        double sy = 0, snorm = 0, ynorm = 0;
        for (size_t i = 0; i < count; i++) {
            double a = tx[i]-x[i], b = tg[i]-g[i]; sy += a*b; snorm += a*a; ynorm += b*b;
        }
        if (isfinite(sy) && sy > 1e-12*sqrt(snorm*ynorm)) {
            if (history == HISTORY) {
                memmove(ss,ss+count,(HISTORY-1)*count*sizeof *ss); memmove(yy,yy+count,(HISTORY-1)*count*sizeof *yy);
                memmove(rho,rho+1,(HISTORY-1)*sizeof *rho); history--;
            }
            for (size_t i = 0; i < count; i++) { ss[(size_t)history*count+i] = tx[i]-x[i]; yy[(size_t)history*count+i] = tg[i]-g[i]; }
            rho[history++] = 1/sy;
        }
        memcpy(x,tx,count*sizeof *x); memcpy(g,tg,count*sizeof *g);
        memcpy(current,trial,2*nv*sizeof *current); value = after;
        if (window && af_band_stalled(window,af_band_stall,steps,value)) { stalled = 1; break; }
    }
    st->metric_refine_iters += steps;
    fprintf(stderr,"[assemble flatten] local original-metric recovery: %zu faces, %zu free vertices / %zu active faces, %d steps; %zu strict failures -> %s\n",
            nf,n,na,steps,bad,accepted ? "0 (complete encoded certificate)" :
            stalled ? "unchanged (proposal refused, stalled)" : "unchanged (proposal refused)");
    Arena_restore(arena,mark);
}

static void af_band_recover(Arena_T arena, const float *xyz, size_t nv,
                             const int32_t *faces, size_t nf, double *uv,
                             int max_iters, AsmFlattenStats *st)
{
    af_band_recover_pinned(arena, xyz, nv, faces, nf, uv, max_iters, st, NULL);
}

/* ---- public ---------------------------------------------------------------- */

void AsmFlatten_face_singular(const float *xyz, const int32_t *faces, size_t nf,
                              const float *uv, double *sig_lo, double *sig_hi,
                              int8_t *det_sign)
{
    for (size_t f = 0; f < nf; f++) {
        AfRef rf;
        af_reference(xyz, &faces[f*3], 1, &rf);
        double uvd[6];
        for (int k = 0; k < 3; k++) {
            uvd[k*2] = (double)uv[(size_t)faces[f*3+(size_t)k]*2];
            uvd[k*2+1] = (double)uv[(size_t)faces[f*3+(size_t)k]*2+1];
        }
        int32_t loc[3] = { 0, 1, 2 };
        double J[4], lo, hi, det;
        af_jacobian(&rf, uvd, loc, J);
        af_singular(J, &lo, &hi, &det);
        if (sig_lo) sig_lo[f] = lo;
        if (sig_hi) sig_hi[f] = hi;
        if (det_sign) det_sign[f] = (int8_t)(det > 0.0 ? 1 : (det < 0.0 ? -1 : 0));
    }
}

/* ---- free-boundary conformal seed ----------------------------------------- */

static int32_t af_row_slot(const int32_t *off, const int32_t *col, int32_t row, int32_t c)
{
    for (int32_t k = off[row]; k < off[row+1]; k++) if (col[k] == c) return k;
    return -1;
}

/* Least-squares conformal map (Levy, Petitjean, Ray & Maillot 2002) of the
 * ORIGINAL chart geometry, with no fixed boundary. The Cauchy-Riemann
 * residuals of each face in its own reference frame give a symmetric 2nv
 * system: the u-u and v-v blocks are the cotangent Dirichlet form and the u-v
 * block the (boundary-supported) area term. Two pinned vertices remove the
 * similarity gauge; the map is then scaled to the 3-D area. A developable
 * chart comes out as a similar copy of its isometric flattening whatever its
 * bending, which a circular Tutte seed cannot give a chart that turns back on
 * itself. The same Jacobi-preconditioned CG as the rest of this file solves
 * it (no TAUCS inside the per-cube OpenMP loop). Returns ASM_FLAT_*. */
static int af_lscm(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                   const AfTopo *t, const AfRef *ref, double area3d, double *uv)
{
    const int32_t *off = CSR_offset(t->adj);
    const int32_t *col = CSR_target(t->adj);
    size_t nnz = (size_t)CSR_nnz(t->adj), n = 2*nv;
    if (nv < 3 || nnz == 0) return ASM_FLAT_DEGENERATE;
    /* row i (u_i) and row nv+i (v_i) each hold the vertex's neighbours in the
     * same coordinate, then in the other coordinate; diagonals are separate */
    int32_t *moff = ARENA_ALLOC(arena, (n+1)*sizeof(int32_t));
    int32_t *mcol = ARENA_ALLOC(arena, 4*nnz*sizeof(int32_t));
    double *mval = ARENA_CALLOC(arena, 4*nnz, sizeof(double));
    double *mdiag = ARENA_CALLOC(arena, n, sizeof(double));
    for (size_t i = 0; i < nv; i++) {
        int32_t deg = off[i+1]-off[i];
        moff[i] = 2*off[i];
        moff[nv+i] = (int32_t)(2*nnz) + 2*off[i];
        for (int32_t k = 0; k < deg; k++) {
            int32_t j = col[off[i]+k];
            mcol[moff[i]+k] = j;             mcol[moff[i]+deg+k] = (int32_t)nv+j;
            mcol[moff[nv+i]+k] = (int32_t)nv+j; mcol[moff[nv+i]+deg+k] = j;
        }
    }
    moff[n] = (int32_t)(4*nnz);
    for (size_t f = 0; f < nf; f++) {
        double g[6], area = ref[f].area;
        af_band_basis(ref+f, g);
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            int32_t i = faces[3*f+(size_t)a], j = faces[3*f+(size_t)b];
            double same = area*(g[2*a]*g[2*b]+g[2*a+1]*g[2*b+1]);
            double cross = area*(g[2*a+1]*g[2*b]-g[2*a]*g[2*b+1]);   /* d2E / du_i dv_j */
            if (i == j) { mdiag[i] += same; mdiag[nv+(size_t)i] += same; continue; }
            int32_t s1 = af_row_slot(moff,mcol,i,j), s2 = af_row_slot(moff,mcol,(int32_t)nv+i,(int32_t)nv+j);
            int32_t s3 = af_row_slot(moff,mcol,i,(int32_t)nv+j), s4 = af_row_slot(moff,mcol,(int32_t)nv+j,i);
            if (s1 < 0 || s2 < 0 || s3 < 0 || s4 < 0) return ASM_FLAT_BAD_INDEX;
            mval[s1] += same; mval[s2] += same; mval[s3] += cross; mval[s4] += cross;
        }
    }
    /* gauge: the vertex farthest from the centroid, and the one farthest from it */
    double c[3] = {0,0,0};
    for (size_t i = 0; i < nv; i++) for (int d = 0; d < 3; d++) c[d] += xyz[3*i+(size_t)d]/(double)nv;
    size_t i0 = 0, i1 = 0; double best = -1;
    for (size_t i = 0; i < nv; i++) {
        double p[3]; af_get3(xyz,(int32_t)i,p); af_sub3(p,c,p);
        double d = af_dot3(p,p); if (d > best) { best = d; i0 = i; }
    }
    double p0[3]; af_get3(xyz,(int32_t)i0,p0); best = -1;
    for (size_t i = 0; i < nv; i++) {
        double p[3]; af_get3(xyz,(int32_t)i,p); af_sub3(p,p0,p);
        double d = af_dot3(p,p); if (d > best) { best = d; i1 = i; }
    }
    if (i0 == i1 || !(best > 0)) return ASM_FLAT_DEGENERATE;
    double *x = ARENA_CALLOC(arena, n, sizeof(double)), *b = ARENA_CALLOC(arena, n, sizeof(double));
    uint8_t *fixed = ARENA_CALLOC(arena, n, 1);
    size_t pins[4] = {i0, nv+i0, i1, nv+i1};
    x[i1] = sqrt(best);
    for (int k = 0; k < 4; k++) fixed[pins[k]] = 1;
    for (size_t i = 0; i < n; i++) {
        if (fixed[i]) {
            mdiag[i] = 1.0; b[i] = x[i];
            for (int32_t k = moff[i]; k < moff[i+1]; k++) mval[k] = 0.0;
            continue;
        }
        for (int32_t k = moff[i]; k < moff[i+1]; k++) if (fixed[mcol[k]]) {
            b[i] -= mval[k]*x[(size_t)mcol[k]]; mval[k] = 0.0;
        }
    }
    AfMat M = { n, moff, mcol, mval, mdiag };
    double *r = ARENA_ALLOC(arena, n*sizeof(double)), *z = ARENA_ALLOC(arena, n*sizeof(double));
    double *p = ARENA_ALLOC(arena, n*sizeof(double)), *q = ARENA_ALLOC(arena, n*sizeof(double));
    int maxit = (int)(4*n + 200);
    if (maxit > 20000) maxit = 20000;
    AfSolver solver; af_solver_init(arena, &solver, &M);
    int solved = af_solver_solve(&solver, b, x, r, z, p, q, 1e-10, maxit) == 0;
    af_solver_free(&solver);
    if (!solved) return ASM_FLAT_SOLVE;
    double area_uv = 0.0;
    for (size_t i = 0; i < nv; i++) { uv[2*i] = x[i]; uv[2*i+1] = x[nv+i]; }
    for (size_t f = 0; f < nf; f++) {
        double J[4], lo, hi, det; af_jacobian(ref+f,uv,faces+3*f,J); af_singular(J,&lo,&hi,&det);
        area_uv += det*ref[f].area;
    }
    if (area_uv < 0) { for (size_t i = 0; i < nv; i++) uv[2*i] = -uv[2*i]; area_uv = -area_uv; }
    if (!(area_uv > 0) || !isfinite(area_uv)) return ASM_FLAT_DEGENERATE;
    double s = sqrt(area3d/area_uv);
    for (size_t i = 0; i < 2*nv; i++) uv[i] *= s;
    return ASM_FLAT_OK;
}

/* Offer the conformal seed to a chart whose map still leaves the stress band.
 * The candidate keeps the chart's own original triangles and units, takes the
 * current rigid gauge, is refined by the same guarded ARAP and metric
 * continuation, and replaces the map only through af_recovery_candidate
 * (lower symmetric-Dirichlet energy, no new strict-band failure, the chart
 * area gate, a clean float32 encoding and no self-contact). A chart inside
 * the band is never touched. */
static void af_conformal_recover(Arena_T arena, const float *xyz, size_t nv,
                                  const int32_t *faces, size_t nf, const AfTopo *topo,
                                  double *uv, double band, int max_iters, AsmFlattenStats *st)
{
    if (max_iters <= 0) return;
    Arena_Mark mark = Arena_save(arena);
    AfRef *ref = ARENA_ALLOC(arena,nf*sizeof(AfRef)); af_reference(xyz,faces,nf,ref);
    double *encoded = ARENA_ALLOC(arena,2*nv*sizeof(double));
    for (size_t i = 0; i < 2*nv; i++) encoded[i] = (float)uv[i];
    size_t stressed = 0;
    for (size_t f = 0; f < nf; f++) {
        double J[4],lo,hi,det; af_jacobian(ref+f,encoded,faces+3*f,J); af_singular(J,&lo,&hi,&det);
        if (lo < 1.0-band || hi > 1.0+band || det <= 0.0) stressed++;
    }
    double bad = 0, energy = af_sd_energy(ref,faces,nf,encoded,&bad), original_bad = bad;
    if (!stressed || !isfinite(energy)) { Arena_restore(arena,mark); return; }
    double *candidate = ARENA_ALLOC(arena,2*nv*sizeof(double));
    if (af_lscm(arena,xyz,nv,faces,nf,topo,ref,st->area3d,candidate) != ASM_FLAT_OK ||
        !UvGuard_mesh(candidate,faces,nf)) { Arena_restore(arena,mark); return; }
    double cu = 0,cv = 0,tu = 0,tv = 0, dot = 0,cross = 0;
    for (size_t i = 0; i < nv; i++) {
        cu += candidate[2*i]/(double)nv; cv += candidate[2*i+1]/(double)nv;
        tu += uv[2*i]/(double)nv; tv += uv[2*i+1]/(double)nv;
    }
    for (size_t i = 0; i < nv; i++) {
        double u = candidate[2*i]-cu, v = candidate[2*i+1]-cv, a = uv[2*i]-tu, w = uv[2*i+1]-tv;
        dot += u*a+v*w; cross += u*w-v*a;
    }
    double theta = atan2(cross,dot), ct = cos(theta), sn = sin(theta);
    for (size_t i = 0; i < nv; i++) {
        double u = candidate[2*i]-cu, v = candidate[2*i+1]-cv;
        candidate[2*i] = ct*u-sn*v+tu; candidate[2*i+1] = sn*u+ct*v+tv;
    }
    if (!af_encoded_feasible(candidate,encoded,nv,faces,nf)) { Arena_restore(arena,mark); return; }
    Arena_Mark query_mark = Arena_save(arena);
    AsmContacts *query = af_cw_new(AF_PROF_CW_CONFORMAL_S, arena,nv,faces,nf,encoded,1e-7); AsmContactStats contacts;
    int clear = query && !af_cw_measure(AF_PROF_CW_CONFORMAL_S, query,encoded,NULL,NULL,NULL,&contacts) && !contacts.pairs;
    Arena_restore(arena,query_mark);
    if (!clear) { Arena_restore(arena,mark); return; }
    int accepted = af_recovery_candidate(arena,ref,faces,nf,nv,candidate,encoded,uv,&energy,&bad);
    int iters = 0;
    if (af_slim(arena,xyz,nv,faces,nf,topo,candidate,max_iters,&iters) == ASM_FLAT_OK) {
        AsmFlattenStats refinement = {0};
        af_metric_continue(arena,xyz,nv,faces,nf,candidate,st->area3d,max_iters,&refinement);
        if (af_recovery_candidate(arena,ref,faces,nf,nv,candidate,encoded,uv,&energy,&bad)) accepted = 1;
        st->arap_iters += iters; st->metric_refine_iters += refinement.metric_refine_iters;
    }
    if (accepted) {
        size_t after = 0;
        for (size_t i = 0; i < 2*nv; i++) encoded[i] = (float)uv[i];
        for (size_t f = 0; f < nf; f++) {
            double J[4],lo,hi,det; af_jacobian(ref+f,encoded,faces+3*f,J); af_singular(J,&lo,&hi,&det);
            if (lo < 1.0-band || hi > 1.0+band || det <= 0.0) after++;
        }
        fprintf(stderr,"[assemble flatten] conformal recovery: %zu faces, stressed faces %zu -> %zu, bad source area %.6g -> %.6g; original metric and encoded contact guards pass\n",
                nf,stressed,after,original_bad,bad);
    }
    Arena_restore(arena,mark);
}

/* Conformal map of the chart with every hole filled, for the embedding only, by a fan from a virtual
 * vertex at the loop's 3-D centroid (wound opposite to the real faces along the loop).  The free
 * outer boundary avoids the circle's distortion of large or elongated charts, and the fans keep
 * holes open (the plain conformal map lets slit-like and tiny holes pinch shut: PHerc0343 seeds had
 * touching hole boundaries on 9 of 10 multi-loop charts).  Writes the real vertices' uv. */
static int af_lscm_capped(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                          const AfTopo *t, double area3d, double *uv)
{
    size_t holes = t->n_loops > 0 ? t->n_loops - 1 : 0, extra_f = 0;
    for (size_t l = 0; l < t->n_loops; l++) if ((int32_t)l != t->outer) extra_f += t->loop_len[l];
    size_t anv = nv + holes, anf = nf + extra_f;
    float *ax = ARENA_ALLOC(arena, anv * 3 * sizeof(float));
    int32_t *af = ARENA_ALLOC(arena, anf * 3 * sizeof(int32_t));
    memcpy(ax, xyz, nv * 3 * sizeof(float));
    memcpy(af, faces, nf * 3 * sizeof(int32_t));
    /* directed boundary edge a->b of a real face: the fan face is (b, a, hub) */
    size_t f = nf, h = nv;
    for (size_t l = 0; l < t->n_loops; l++) {
        if ((int32_t)l == t->outer) continue;
        double c[3] = {0, 0, 0};
        int32_t v = t->loop_start[l];
        for (size_t k = 0; k < t->loop_len[l]; k++) {
            for (int d = 0; d < 3; d++) c[d] += (double)xyz[3*(size_t)v + (size_t)d] / (double)t->loop_len[l];
            v = t->bnext[v];
        }
        for (int d = 0; d < 3; d++) ax[3*h + (size_t)d] = (float)c[d];
        v = t->loop_start[l];
        for (size_t k = 0; k < t->loop_len[l]; k++) {
            int32_t nx = t->bnext[v];
            /* the real face holding boundary edge {v,nx} fixes the direction */
            int dir_vn = 0;
            for (size_t g = 0; g < nf && !dir_vn; g++)
                for (int e = 0; e < 3; e++)
                    if (faces[3*g + (size_t)e] == v && faces[3*g + (size_t)((e + 1) % 3)] == nx) { dir_vn = 1; break; }
            af[3*f] = dir_vn ? nx : v; af[3*f + 1] = dir_vn ? v : nx; af[3*f + 2] = (int32_t)h;
            f++;
            v = nx;
        }
        h++;
    }
    AfTopo at;
    if (af_topology(arena, ax, anv, af, anf, &at) != ASM_FLAT_OK) return ASM_FLAT_NONMANIFOLD;
    AfRef *ref = ARENA_ALLOC(arena, anf * sizeof(AfRef));
    af_reference(ax, af, anf, ref);
    /* The real faces already passed af_degenerate (af_flatten_chart); only the virtual fan faces
     * are new, and a slit-like hole (what a dropped slit closure leaves) makes them slivers by
     * construction.  They only seed the embedding and their cotangent weights are capped
     * (af_reference), so only a zero area refuses this seed. */
    for (size_t g = 0; g < anf; g++) if (!(ref[g].area > 0) || !isfinite(ref[g].area)) return ASM_FLAT_DEGENERATE;
    double *auv = ARENA_ALLOC(arena, anv * 2 * sizeof(double));
    int rc = af_lscm(arena, ax, anv, af, anf, &at, ref, area3d, auv);
    if (rc != ASM_FLAT_OK) return rc;
    memcpy(uv, auv, nv * 2 * sizeof(double));
    return ASM_FLAT_OK;
}

/* ---- pinch points ------------------------------------------------------------- */

typedef struct AfPos { float x, y, z; int32_t v; } AfPos;

static int af_pos_cmp(const void *pa, const void *pb)
{
    const AfPos *a = pa, *b = pb;
    if (a->x != b->x) return a->x < b->x ? -1 : 1;
    if (a->y != b->y) return a->y < b->y ? -1 : 1;
    if (a->z != b->z) return a->z < b->z ? -1 : 1;
    return a->v < b->v ? -1 : (a->v > b->v);
}

/* Boundary vertices that share a 3-D position with another boundary vertex: the mesher splits a
 * bowtie (pinch) vertex into copies at one position, and a slit closed by two zero-area faces
 * leaves the same kind of copies once those faces are dropped.  group[v] = 1 + the group of copies
 * at v's position, 0 elsewhere.  Returns the number of copies. */
static size_t af_pinch_copies(Arena_T arena, const float *xyz, size_t nv, const AfTopo *t, int32_t *group)
{
    for (size_t i = 0; i < nv; i++) group[i] = 0;
    size_t nb = 0;
    for (size_t i = 0; i < nv; i++) nb += t->on_boundary[i] != 0;
    if (nb < 2) return 0;
    Arena_Mark mark = Arena_save(arena);
    AfPos *p = ARENA_ALLOC(arena, nb * sizeof(AfPos));
    nb = 0;
    for (size_t i = 0; i < nv; i++) if (t->on_boundary[i]) {
        p[nb].x = xyz[3*i]; p[nb].y = xyz[3*i+1]; p[nb].z = xyz[3*i+2]; p[nb].v = (int32_t)i; nb++;
    }
    qsort(p, nb, sizeof(AfPos), af_pos_cmp);
    size_t n = 0;
    int32_t groups = 0;
    for (size_t i = 0; i < nb; ) {
        size_t j = i + 1;
        while (j < nb && p[j].x == p[i].x && p[j].y == p[i].y && p[j].z == p[i].z) j++;
        if (j - i > 1) {
            groups++;
            for (size_t k = i; k < j; k++) group[p[k].v] = groups;
            n += j - i;
        }
        i = j;
    }
    Arena_restore(arena, mark);
    return n;
}

/* uv corners of face f, as the contact predicates take them */
static void af_face_uv(const double *uv, const int32_t *faces, int32_t f, double out[6])
{
    for (int c = 0; c < 3; c++) {
        out[2*c] = uv[2*(size_t)faces[3*(size_t)f + (size_t)c]];
        out[2*c+1] = uv[2*(size_t)faces[3*(size_t)f + (size_t)c]+1];
    }
}

/* A near-isometric seed keeps pinch copies together, so their fans touch or overlap and the chart
 * can never pass the contact certificate (PHerc0343: 10 of 13 unflattenable charts; the circular
 * Tutte seed separates copies only by crushing the region between them).  Each group of copies is
 * first gathered at its mean uv (a conformal solve leaves copies a few thousandths of a voxel apart
 * in arbitrary directions, which can put one copy inside another's fan), then every copy moves into
 * its own fan along the mean direction to its incident face centroids.  The step starts at 1e-3 of
 * the group's shortest incident uv edge (inside the stress band, outside the 1e-7 contact tolerance
 * and the float32 lattice) and grows while faces of different copies still overlap, up to a quarter
 * edge.  No move may take an incident face out of strict orientation.  Returns the number of copies
 * moved. */
static size_t af_open_pinches(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                              const AfTopo *t, double *uv)
{
    Arena_Mark mark = Arena_save(arena);
    int32_t *group = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    if (!af_pinch_copies(arena, xyz, nv, t, group)) { Arena_restore(arena, mark); return 0; }
    int32_t *foff = ARENA_CALLOC(arena, nv + 1, sizeof(int32_t));
    for (size_t k = 0; k < nf * 3; k++) foff[faces[k] + 1]++;
    for (size_t i = 0; i < nv; i++) foff[i + 1] += foff[i];
    int32_t *fill = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    memcpy(fill, foff, nv * sizeof(int32_t));
    int32_t *fidx = ARENA_ALLOC(arena, nf * 3 * sizeof(int32_t));
    for (size_t f = 0; f < nf; f++) for (int c = 0; c < 3; c++) fidx[fill[faces[3*f + (size_t)c]]++] = (int32_t)f;
    int32_t ngroups = 0;
    for (size_t i = 0; i < nv; i++) if (group[i] > ngroups) ngroups = group[i];
    /* the copies of each group, contiguous */
    int32_t *goff = ARENA_CALLOC(arena, (size_t)ngroups + 2, sizeof(int32_t));
    for (size_t i = 0; i < nv; i++) if (group[i]) goff[group[i] + 1]++;
    for (int32_t g = 0; g <= ngroups; g++) goff[g + 1] += goff[g];
    int32_t *gfill = ARENA_ALLOC(arena, ((size_t)ngroups + 1) * sizeof(int32_t));
    memcpy(gfill, goff, ((size_t)ngroups + 1) * sizeof(int32_t));
    int32_t *gv = ARENA_ALLOC(arena, ((size_t)goff[ngroups + 1] + 1) * sizeof(int32_t));
    for (size_t i = 0; i < nv; i++) if (group[i]) gv[gfill[group[i]]++] = (int32_t)i;
    double *home = ARENA_ALLOC(arena, 2 * nv * sizeof(double));
    memcpy(home, uv, 2 * nv * sizeof(double));
    size_t moved = 0;
    for (int32_t g = 1; g <= ngroups; g++) {
        int32_t b = goff[g], e = goff[g + 1];
        if (e - b < 2) continue;
        double mu = 0.0, mv = 0.0, shortest = INFINITY;
        for (int32_t k = b; k < e; k++) { mu += home[2*(size_t)gv[k]] / (double)(e - b); mv += home[2*(size_t)gv[k]+1] / (double)(e - b); }
        /* each copy's opening direction, and the group's shortest incident edge */
        double dir[2*8];
        int ncopy = 0;
        for (int32_t k = b; k < e && ncopy < 8; k++, ncopy++) {
            int32_t v = gv[k];
            double du = 0.0, dv = 0.0;
            for (int32_t q = foff[v]; q < foff[v + 1]; q++) {
                const int32_t *fv = faces + 3*(size_t)fidx[q];
                double cu = 0.0, cv = 0.0;
                for (int c = 0; c < 3; c++) {
                    cu += home[2*(size_t)fv[c]] / 3.0; cv += home[2*(size_t)fv[c]+1] / 3.0;
                    if (fv[c] == v) continue;
                    double eu = home[2*(size_t)fv[c]] - mu, ev = home[2*(size_t)fv[c]+1] - mv;
                    double el = sqrt(eu*eu + ev*ev);
                    if (el < shortest) shortest = el;
                }
                cu -= mu; cv -= mv;
                double cl = sqrt(cu*cu + cv*cv);
                if (cl > 0.0) { du += cu / cl; dv += cv / cl; }
            }
            double dl = sqrt(du*du + dv*dv);
            dir[2*ncopy] = dl > 0.0 ? du / dl : 0.0;
            dir[2*ncopy+1] = dl > 0.0 ? dv / dl : 0.0;
        }
        if (!(shortest > 0.0) || !isfinite(shortest)) continue;
        for (double frac = 1e-3; frac <= 0.25 + 1e-12; frac *= 4.0) {
            /* every copy at mean + step * direction, halving a step that would fold a face */
            for (int c = 0; c < ncopy; c++) {
                int32_t v = gv[b + c];
                int placed = 0;
                for (double step = frac * shortest; step > 1e-9 * shortest; step *= 0.5) {
                    uv[2*(size_t)v] = mu + step * dir[2*c]; uv[2*(size_t)v+1] = mv + step * dir[2*c+1];
                    int ok = 1;
                    for (int32_t q = foff[v]; q < foff[v + 1] && ok; q++) ok = UvGuard_positive(uv, faces + 3*(size_t)fidx[q]);
                    if (ok) { placed = 1; break; }
                }
                if (!placed) { uv[2*(size_t)v] = home[2*(size_t)v]; uv[2*(size_t)v+1] = home[2*(size_t)v+1]; }
            }
            /* faces of different copies must not overlap */
            int clear = 1;
            for (int c = 0; c < ncopy && clear; c++)
                for (int d = c + 1; d < ncopy && clear; d++) {
                    int32_t v = gv[b + c], w = gv[b + d];
                    for (int32_t q = foff[v]; q < foff[v + 1] && clear; q++)
                        for (int32_t r = foff[w]; r < foff[w + 1] && clear; r++) {
                            if (fidx[q] == fidx[r]) continue;
                            double fa[6], fb[6];
                            af_face_uv(uv, faces, fidx[q], fa); af_face_uv(uv, faces, fidx[r], fb);
                            if (AsmContacts_pair(fa, fb, 1e-7, NULL, NULL) > 0) clear = 0;
                        }
                }
            if (clear) break;
        }
        for (int c = 0; c < ncopy; c++) {
            int32_t v = gv[b + c];
            if (uv[2*(size_t)v] != home[2*(size_t)v] || uv[2*(size_t)v+1] != home[2*(size_t)v+1]) moved++;
        }
    }
    Arena_restore(arena, mark);
    return moved;
}

/* Seed modes: 0 Tutte with uniform hole caps (the historical seed), 1 capped conformal, 2 Tutte with
 * mean-value hole caps, 3 plain conformal.  The recovery modes (1-3) open pinch points.  Returns 1
 * when the seed is strictly oriented. */
static int af_seed(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                   const AfTopo *topo, double area3d, int mode, double *uv, size_t *capped, int *out_rc)
{
    int rc = ASM_FLAT_OK;
    if (mode == 0 || mode == 2) {
        rc = af_tutte(arena, xyz, nv, faces, nf, topo, area3d, uv, capped, mode == 2);
        if (rc == ASM_FLAT_OK && !UvGuard_positive(uv,faces)) for (size_t i = 0; i < nv; i++) uv[2*i] = -uv[2*i];
    } else if (mode == 1) {
        rc = topo->n_loops > 1 ? af_lscm_capped(arena, xyz, nv, faces, nf, topo, area3d, uv) : ASM_FLAT_OK;
        if (topo->n_loops <= 1) mode = 3;
    }
    if (mode == 3) {
        AfRef *ref = ARENA_ALLOC(arena, nf * sizeof(AfRef));
        af_reference(xyz, faces, nf, ref);
        rc = af_lscm(arena, xyz, nv, faces, nf, topo, ref, area3d, uv);
    }
    *out_rc = rc;
    if (rc != ASM_FLAT_OK || !UvGuard_mesh(uv,faces,nf)) return 0;
    if (mode != 0) af_open_pinches(arena, xyz, nv, faces, nf, topo, uv);
    return 1;
}

static int af_flatten_chart(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                            double band, int max_iters, int conformal, int seed_mode, int certify, float *out_uv,
                            AsmFlattenStats *st);

/* The audit's chart-metric certificate on the stored float32 map (asm_audit: strict_bad_faces and
 * bad_metric_charts): every face strictly oriented with singular values in [0.75, 1.25], and at least
 * 90% of the original area within [0.9, 1.1].  A map that fails it cannot be part of a qualified
 * assembly. */
static int af_chart_certified(const float *xyz, const int32_t *faces, size_t nf, const float *uv)
{
    double total = 0.0, within10 = 0.0;
    for (size_t f = 0; f < nf; f++) {
        AfRef r;
        af_reference(xyz, faces + 3*f, 1, &r);
        double corner[6];
        for (int c = 0; c < 3; c++) {
            corner[2*c] = uv[2*(size_t)faces[3*f + (size_t)c]];
            corner[2*c+1] = uv[2*(size_t)faces[3*f + (size_t)c]+1];
        }
        const int32_t local[3] = {0, 1, 2};
        double J[4], lo, hi, det;
        af_jacobian(&r, corner, local, J);
        af_singular(J, &lo, &hi, &det);
        if (!UvGuard_positive(corner, local) || !(det > 0.0) || !AsmMetric_within25(lo, hi)) return 0;
        total += r.area;
        if (AsmMetric_within10(lo, hi)) within10 += r.area;
    }
    return within10 + 32.0 * DBL_EPSILON * total >= ASM_CHART_WITHIN10_MIN_FRACTION * total;
}

/* Run the given seed modes, in order, through the full refinement and return the first map that
 * carries the audit's chart-metric certificate.  A valid map outside it (a guarded ARAP stalled on
 * a crushed circular seed leaves faces at 1e-3 of their length) would enter the layout as a bad
 * chart, so it is not a recovery.  On total failure the first mode's statistics are reported. */
/* The seed a requested mode actually builds (af_seed): the capped conformal seed (1) of a chart with a
 * single boundary loop has no hole to cap and IS the conformal seed (3). */
static int af_seed_effective_mode(int mode, size_t n_loops)
{
    return mode == 1 && n_loops <= 1 ? 3 : mode;
}

static int af_flatten_best(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                           double band, int max_iters, const int *modes, int n_modes, float *out_uv,
                           AsmFlattenStats *st)
{
    Arena_Mark mark = Arena_save(arena);
    float *trial = ARENA_ALLOC(arena, nv * 2 * sizeof(float));
    AsmFlattenStats first, ts;
    memset(&first, 0, sizeof first);
    int have = 0, tried[4] = {0, 0, 0, 0};
    /* a mode that builds a seed already refined here is skipped: the refinement is deterministic, so
     * it would only repeat a failure (a disk's capped conformal seed doubled the rescue's work) */
    size_t n_loops = 2;
    {
        Arena_Mark tm = Arena_save(arena);
        AfTopo topo;
        if (af_topology(arena, xyz, nv, faces, nf, &topo) == ASM_FLAT_OK) n_loops = topo.n_loops;
        Arena_restore(arena, tm);
    }
    for (int k = 0; k < n_modes && !have; k++) {
        int eff = af_seed_effective_mode(modes[k], n_loops);
        if (eff >= 0 && eff < 4) {
            if (tried[eff]) continue;
            tried[eff] = 1;
        }
        int rc = af_flatten_chart(arena,xyz,nv,faces,nf,band,max_iters,ASM_FLATTEN_CONFORMAL_RECOVERY,modes[k],1,trial,&ts);
        if (k == 0) first = ts;
        if (rc != 0) continue;   /* certify = 1: the audit's chart-metric certificate holds */
        memcpy(out_uv, trial, nv * 2 * sizeof(float));
        *st = ts;
        have = 1;
    }
    if (!have) *st = first;
    Arena_restore(arena, mark);
    return have ? 0 : -1;
}

/* The cascade's recovery seeds after seed 0 failed: af_flatten_best over them, timed and counted for the step
 * profile (inside the tile cut separately). Never called when they are switched off (AsmFlatten_recovery_seeds). */
static int af_flatten_recovery(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                               double band, int max_iters, float *out_uv, AsmFlattenStats *st)
{
    static const int recovery[] = {3, 2, 1};
    double t = ves_clock_sec();
    int rc = af_flatten_best(arena, xyz, nv, faces, nf, band, max_iters, recovery, 3, out_uv, st);
    double dt = ves_clock_sec() - t;
    af_prof[AF_PROF_RECOVERY] += dt; af_prof[AF_PROF_RECOVERIES] += 1; af_prof[AF_PROF_RECOVERED] += rc == 0;
    if (af_in_tile) { af_prof[AF_PROF_TILE_RECOVERY] += dt; af_prof[AF_PROF_TILE_RECOVERED] += rc == 0; }
    return rc;
}

void AsmFlatten_recovery_seeds(int on)
{
    af_recovery_seeds = on != 0;
}

int AsmFlatten_chart_projected(Arena_T arena, const float *xyz, size_t nv,
                               const int32_t *faces, size_t nf, double band,
                               float *out_uv, AsmFlattenStats *st)
{
    memset(st,0,sizeof *st);st->nv=nv;st->nf=nf;
    st->seed_mode=4;st->fail_reason=ASM_FLAT_FOLDED;
    if (nv<3 || !nf || !(band>0) || !isfinite(band) || af_expired()) return -1;
    for (size_t k=0;k<nf*3;k++) if (faces[k]<0 || (size_t)faces[k]>=nv) {
        st->fail_reason=ASM_FLAT_BAD_INDEX;return -1;
    }
    for (size_t k=0;k<nv*3;k++) if (!isfinite(xyz[k])) return -1;
    Arena_Mark mark=Arena_save(arena);int status=-1;
    float *candidate_uv=ARENA_ALLOC(arena,2*nv*sizeof *candidate_uv);
    AfTopo topo;int rc=af_topology(arena,xyz,nv,faces,nf,&topo);
    if (rc!=ASM_FLAT_OK) {st->fail_reason=rc;goto done;}
    st->n_boundary_loops=topo.n_loops;
    AfRef *ref=ARENA_ALLOC(arena,nf*sizeof(AfRef));af_reference(xyz,faces,nf,ref);
    for (size_t f=0;f<nf;f++) {
        if (af_degenerate(xyz,faces+3*f,ref[f].area)) {st->fail_reason=ASM_FLAT_DEGENERATE;goto done;}
        st->area3d+=ref[f].area;
    }
    if (!(st->area3d>0) || !isfinite(st->area3d)) goto done;
    double center[3]={0},cov[3][3]={{0}},eigen[3],basis[3][3];
    for (size_t v=0;v<nv;v++) for (int d=0;d<3;d++) center[d]+=xyz[3*v+d]/(double)nv;
    for (size_t v=0;v<nv;v++) for (int a=0;a<3;a++) for (int b=0;b<3;b++)
        cov[a][b]+=((double)xyz[3*v+a]-center[a])*((double)xyz[3*v+b]-center[b]);
    Eig3_sym(cov,eigen,basis);
    double *uv=ARENA_CALLOC(arena,2*nv,sizeof(double));
    for (size_t v=0;v<nv;v++) for (int d=0;d<2;d++) for (int k=0;k<3;k++)
        uv[2*v+d]+=((double)xyz[3*v+k]-center[k])*basis[k][d+1];
    if (!UvGuard_positive(uv,faces)) for (size_t v=0;v<nv;v++) uv[2*v]=-uv[2*v];
    af_normalize_frame(uv,nv,faces,nf,0);
    int slim_iters=0;
    if (af_slim_primary(arena,xyz,nv,faces,nf,uv,NULL,ASM_FLATTEN_SLIM_PRIMARY_ITERS,&slim_iters)!=ASM_FLAT_OK) {st->fail_stage=2;goto done;}
    st->metric_refine_iters=slim_iters;
    /* Certify the exact float32 coordinates the cache will store. The fast
     * candidate must pass a tighter gate than the general chart certificate. */
    for (size_t k=0;k<2*nv;k++) uv[k]=candidate_uv[k]=(float)uv[k];
    if (!UvGuard_mesh(uv,faces,nf)) {st->fail_stage=4;goto done;}
    double limit=fmin(band,0.1);st->sigma_lo=1e300;
    for (size_t f=0;f<nf;f++) {
        double j[4],lo,hi,det;af_jacobian(ref+f,uv,faces+3*f,j);af_singular(j,&lo,&hi,&det);
        if (!(det>0) || !(lo>=1-limit && hi<=1+limit)) {st->fail_stage=6;goto done;}
        if (lo<st->sigma_lo) st->sigma_lo=lo;
        if (hi>st->sigma_hi) st->sigma_hi=hi;
        st->area_uv+=det*ref[f].area;
    }
    if (!af_chart_certified(xyz,faces,nf,candidate_uv) || af_expired()) {st->fail_stage=6;goto done;}
    AsmContacts *query=af_cw_new(AF_PROF_CW_PROJECTED_S, arena,nv,faces,nf,uv,1e-7);
    AsmContactStats contacts;memset(&contacts,0,sizeof contacts);
    if (!query || af_cw_measure(AF_PROF_CW_PROJECTED_S, query,uv,NULL,NULL,NULL,&contacts) || contacts.pairs) {
        st->fail_stage=5;st->fail_contacts=contacts.pairs;goto done;
    }
    memcpy(out_uv,candidate_uv,2*nv*sizeof *out_uv);
    st->ok=1;st->fail_reason=ASM_FLAT_OK;status=0;
done:
    Arena_restore(arena,mark);return status;
}

int AsmFlatten_chart(Arena_T arena,
                     const float *xyz, size_t nv,
                     const int32_t *faces, size_t nf,
                     double band, int max_iters,
                     float *out_uv, AsmFlattenStats *st)
{
    /* the historical seed first: every chart it flattens stays bitwise unchanged */
    if (af_flatten_chart(arena,xyz,nv,faces,nf,band,max_iters,ASM_FLATTEN_CONFORMAL_RECOVERY,0,0,out_uv,st) == 0)
        return 0;
    AsmFlattenStats failed = *st;
    if (af_recovery_seeds && af_flatten_recovery(arena,xyz,nv,faces,nf,band,max_iters,out_uv,st) == 0) return 0;
    *st = failed;
    return -1;
}

int AsmFlatten_chart_certified(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                               double band, int max_iters, float *out_uv, AsmFlattenStats *st)
{
    if (af_flatten_chart(arena,xyz,nv,faces,nf,band,max_iters,ASM_FLATTEN_CONFORMAL_RECOVERY,0,1,out_uv,st) == 0)
        return 0;
    AsmFlattenStats failed = *st;
    if (af_recovery_seeds && af_flatten_recovery(arena,xyz,nv,faces,nf,band,max_iters,out_uv,st) == 0) return 0;
    *st = failed;
    if (st->ok) { st->ok = 0; st->fail_reason = ASM_FLAT_FOLDED; st->fail_stage = 6; }
    return -1;
}

int AsmFlatten_chart_opened(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                            double band, int max_iters, float *out_uv, AsmFlattenStats *st)
{
    static const int opened[] = {3, 2, 1};
    return af_flatten_best(arena,xyz,nv,faces,nf,band,max_iters,opened,3,out_uv,st);
}

int AsmFlatten_chart_valid(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                           double band, int max_iters, float *out_uv, AsmFlattenStats *st)
{
    /* mean-value caps first: on PHerc0358 4x5x5 the crumpled charts' conformal seeds cross their own boundary */
    static const int modes[] = {2, 3, 1};
    size_t n_loops = 2;
    {
        Arena_Mark tm = Arena_save(arena);
        AfTopo topo;
        if (af_topology(arena, xyz, nv, faces, nf, &topo) == ASM_FLAT_OK) n_loops = topo.n_loops;
        Arena_restore(arena, tm);
    }
    AsmFlattenStats first;
    memset(&first, 0, sizeof first);
    int tried[4] = {0, 0, 0, 0}, have_first = 0;
    for (int k = 0; k < 3; k++) {
        int eff = af_seed_effective_mode(modes[k], n_loops);
        if (eff >= 0 && eff < 4) {
            if (tried[eff]) continue;
            tried[eff] = 1;
        }
        if (af_flatten_chart(arena,xyz,nv,faces,nf,band,max_iters,ASM_FLATTEN_CONFORMAL_RECOVERY,modes[k],0,out_uv,st) == 0)
            return 0;
        if (!have_first) { first = *st; have_first = 1; }
    }
    *st = first;
    return -1;
}

static int af_flatten_chart(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                            double band, int max_iters, int conformal, int seed_mode, int certify, float *out_uv,
                            AsmFlattenStats *st)
{
    memset(st, 0, sizeof *st);
    st->nv = nv; st->nf = nf;
    af_prof[AF_PROF_ATTEMPTS] += 1;
    double tp = ves_clock_sec();
    if (nv < 3 || nf < 1) { st->fail_reason = ASM_FLAT_EMPTY; return -1; }
    for (size_t k = 0; k < nf*3; k++)
        if (faces[k] < 0 || (size_t)faces[k] >= nv) { st->fail_reason = ASM_FLAT_BAD_INDEX; return -1; }

    Arena_Mark mark = Arena_save(arena);
    float *candidate_uv = ARENA_ALLOC(arena, 2 * nv * sizeof *candidate_uv);
    int rc = ASM_FLAT_OK;
    AfTopo topo;
    rc = af_topology(arena, xyz, nv, faces, nf, &topo);
    if (rc != ASM_FLAT_OK) { st->fail_reason = rc; Arena_restore(arena, mark); return -1; }
    st->n_boundary_loops = topo.n_loops;

    double area3d = 0.0;
    {
        AfRef *ref = ARENA_ALLOC(arena, nf * sizeof(AfRef));
        af_reference(xyz, faces, nf, ref);
        for (size_t f = 0; f < nf; f++) {
            if (af_degenerate(xyz, faces + 3*f, ref[f].area)) {
                st->fail_reason = ASM_FLAT_DEGENERATE; Arena_restore(arena,mark); return -1;
            }
            area3d += ref[f].area;
        }
    }
    st->area3d = area3d;
    tp = af_lap(AF_PROF_TOPOLOGY, tp);
    if (!(area3d > 0.0)) { st->fail_reason = ASM_FLAT_DEGENERATE; Arena_restore(arena, mark); return -1; }

    double *uv = ARENA_ALLOC(arena, nv * 2 * sizeof(double));
    size_t capped = 0;
    int seeded = af_seed(arena, xyz, nv, faces, nf, &topo, area3d, seed_mode, uv, &capped, &rc);
    tp = af_lap(AF_PROF_SEED, tp);
    st->n_holes_capped = capped;
    st->seed_mode = seed_mode;
    if (!seeded) {
        st->fail_reason = rc != ASM_FLAT_OK ? rc : ASM_FLAT_FOLDED; st->fail_stage = 1;
        Arena_restore(arena,mark);
        return -1;
    }
    /* Freeze the deterministic seed gauge before optimization. Recomputing a
     * PCA rotation after each trial changes the float32 rounding of untouched
     * limiting faces and defeats incident-vertex damping across the chart. */
    af_normalize_frame(uv,nv,faces,nf,0);

    int iters = 0;
    rc = af_slim(arena, xyz, nv, faces, nf, &topo, uv, max_iters, &iters);
    tp = af_lap(AF_PROF_ARAP, tp);
    if (rc != ASM_FLAT_OK) { st->fail_reason = rc; st->fail_stage = 2; Arena_restore(arena, mark); return -1; }
    st->arap_iters = 0; /* legacy counter; this path uses SLIM */
    (void)conformal;
    st->metric_refine_iters = iters;
    if (af_prof_detail || af_route_bad > 0) {
        AfRef *ref = ARENA_ALLOC(arena, nf * sizeof *ref);
        af_reference(xyz, faces, nf, ref);
        double within = 0;
        st->arap_bad = af_prof_bad(ref, faces, nf, uv, area3d, &within);
        st->routed = af_route_bad > 0 && st->arap_bad > af_route_bad;
        if (af_prof_detail) {
            af_prof[AF_PROF_BAD_ARAP] = af_prof[AF_PROF_BAD_METRIC] =
                af_prof[AF_PROF_BAD_PROJECTION] = af_prof[AF_PROF_BAD_CONFORMAL] =
                af_prof[AF_PROF_BAD_BAND] = st->arap_bad;
            af_prof[AF_PROF_WITHIN10] = within;
        }
    }

    /* orientation: the majority of faces decides; mirror if negative */
    {
        AfRef *ref = ARENA_ALLOC(arena, nf * sizeof(AfRef));
        af_reference(xyz, faces, nf, ref);
        double pos_area = 0.0, neg_area = 0.0;
        for (size_t f = 0; f < nf; f++) {
            double J[4], lo, hi, det;
            af_jacobian(&ref[f], uv, &faces[f*3], J);
            af_singular(J, &lo, &hi, &det);
            if (det >= 0.0) pos_area += ref[f].area; else neg_area += ref[f].area;
        }
        if (neg_area > pos_area) { af_lap(AF_PROF_CERTIFY, tp); st->fail_reason = ASM_FLAT_FOLDED; st->fail_stage = 3; Arena_restore(arena,mark); return -1; }
        /* The cache is float32. Audit exactly those values after the final
         * frame change rather than declaring the unencoded double map safe. */
        for (size_t i = 0; i < nv*2; i++) uv[i] = candidate_uv[i] = (float)uv[i];
        /* final statistics */
        st->sigma_lo = 1e300; st->sigma_hi = 0.0;
        size_t n_stress = 0;
        double area_uv = 0.0;
        for (size_t f = 0; f < nf; f++) {
            double J[4], lo, hi, det;
            af_jacobian(&ref[f], uv, &faces[f*3], J);
            af_singular(J, &lo, &hi, &det);
            if (det < 0.0) st->n_flipped++;
            if (lo < st->sigma_lo) st->sigma_lo = lo;
            if (hi > st->sigma_hi) st->sigma_hi = hi;
            if (lo < 1.0 - band || hi > 1.0 + band || det <= 0.0) n_stress++;
            area_uv += fabs(det) * ref[f].area;
        }
        st->area_uv = area_uv;
        st->stress_frac = nf ? (double)n_stress / (double)nf : 0.0;
    }
    if (!UvGuard_mesh(uv,faces,nf)) {
        af_lap(AF_PROF_CERTIFY, tp);
        st->fail_reason = ASM_FLAT_FOLDED; st->fail_stage = 4; Arena_restore(arena,mark); return -1;
    }
    /* A certified caller (certify) needs the audit's chart-metric certificate as well: an O(nf)
     * test, checked before the self-contact walk, which was a third of the crumpled rescue's time
     * (2026-10-05 profile) and only confirmed maps the certificate then refused. */
    if (certify && !af_chart_certified(xyz, faces, nf, candidate_uv)) {
        af_lap(AF_PROF_CERTIFY, tp);
        st->fail_reason = ASM_FLAT_FOLDED; st->fail_stage = 6; Arena_restore(arena,mark); return -1;
    }
    tp = af_lap(AF_PROF_CERTIFY, tp);
    AsmContacts *query = af_cw_new(AF_PROF_CW_CHART_S, arena,nv,faces,nf,uv,1e-7); AsmContactStats contacts; memset(&contacts, 0, sizeof contacts);
    if (!query || af_cw_measure(AF_PROF_CW_CHART_S, query,uv,NULL,NULL,NULL,&contacts) || contacts.pairs) {
        af_lap(AF_PROF_CONTACTS, tp);
        st->fail_reason = ASM_FLAT_FOLDED; st->fail_stage = 5; st->fail_contacts = query ? contacts.pairs : 0;
        Arena_restore(arena,mark); return -1;
    }
    af_lap(AF_PROF_CONTACTS, tp);
    memcpy(out_uv, candidate_uv, 2 * nv * sizeof *out_uv);
    st->ok = 1;
    Arena_restore(arena, mark);
    return 0;
}

int AsmFlatten_map_certified(const float *xyz, const int32_t *faces, size_t nf, const float *uv)
{
    return nf && af_chart_certified(xyz, faces, nf, uv);
}

int AsmFlatten_face_degenerate(const float *xyz, const int32_t *face)
{
    AfRef r;
    af_reference(xyz, face, 1, &r);
    return af_degenerate(xyz, face, r.area);
}

size_t AsmFlatten_drop_degenerate(const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                                  int32_t *out_faces, int32_t *out_vmap, size_t *out_nv)
{
    for (size_t i = 0; i < nv; i++) out_vmap[i] = -1;
    size_t kept = 0;
    for (size_t f = 0; f < nf; f++) {
        if (AsmFlatten_face_degenerate(xyz, faces + 3*f)) continue;
        memcpy(out_faces + 3*kept, faces + 3*f, 3 * sizeof(int32_t));
        kept++;
    }
    /* referenced vertices keep their relative order */
    for (size_t k = 0; k < kept * 3; k++) out_vmap[out_faces[k]] = 0;
    size_t n = 0;
    for (size_t i = 0; i < nv; i++) if (out_vmap[i] >= 0) out_vmap[i] = (int32_t)n++;
    for (size_t k = 0; k < kept * 3; k++) out_faces[k] = out_vmap[out_faces[k]];
    *out_nv = n;
    return kept;
}

/* ---- hole cutting ------------------------------------------------------------ */

/* binary min-heap of (key, vertex) for Dijkstra */
typedef struct { double *key; int32_t *v; size_t n; } AfHeap;

static void af_heap_push(AfHeap *h, double k, int32_t v)
{
    size_t i = h->n++;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h->key[p] <= k) break;
        h->key[i] = h->key[p]; h->v[i] = h->v[p]; i = p;
    }
    h->key[i] = k; h->v[i] = v;
}

static int32_t af_heap_pop(AfHeap *h, double *k)
{
    int32_t top = h->v[0];
    *k = h->key[0];
    double lk = h->key[--h->n];
    int32_t lv = h->v[h->n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= h->n) break;
        if (c + 1 < h->n && h->key[c + 1] < h->key[c]) c++;
        if (h->key[c] >= lk) break;
        h->key[i] = h->key[c]; h->v[i] = h->v[c]; i = c;
    }
    h->key[i] = lk; h->v[i] = lv;
    return top;
}

/* position of vertex v in face f (0..2), or -1 */
static int af_corner(const int32_t *faces, int32_t f, int32_t v)
{
    for (int c = 0; c < 3; c++) if (faces[3*(size_t)f + (size_t)c] == v) return c;
    return -1;
}

/* the face other than `f` that holds edge {a,b}, from the incidence list of a; -1 if none */
static int32_t af_across(const int32_t *foff, const int32_t *fidx, const int32_t *faces, int32_t f, int32_t a, int32_t b)
{
    for (int32_t k = foff[a]; k < foff[a + 1]; k++) {
        int32_t g = fidx[k];
        if (g != f && af_corner(faces, g, b) >= 0) return g;
    }
    return -1;
}

/* the face in which the directed edge a->b appears in winding order (the "left" face), or -1 */
static int32_t af_left_face(const int32_t *foff, const int32_t *fidx, const int32_t *faces, int32_t a, int32_t b)
{
    for (int32_t k = foff[a]; k < foff[a + 1]; k++) {
        int32_t g = fidx[k];
        int ca = af_corner(faces, g, a);
        if (faces[3*(size_t)g + (size_t)((ca + 1) % 3)] == b) return g;
    }
    return -1;
}

/* Walk the fan around v starting at face f0, leaving f0 through its edge {v, x} with x != avoid,
 * collecting faces until `stop` is collected (stop >= 0) or a boundary edge is reached (stop < 0).
 * Returns the number collected, or -1 if the walk did not end as required. */
static long af_fan(const int32_t *foff, const int32_t *fidx, const int32_t *faces, int32_t v, int32_t f0,
                   int32_t avoid, int32_t stop, int32_t *out, long cap)
{
    long n = 0;
    int32_t f = f0, from = avoid;
    for (;;) {
        if (n >= cap) return -1;
        out[n++] = f;
        if (f == stop) return n;
        int c = af_corner(faces, f, v);
        int32_t x = faces[3*(size_t)f + (size_t)((c + 1) % 3)], y = faces[3*(size_t)f + (size_t)((c + 2) % 3)];
        int32_t next = (x == from) ? y : x;       /* leave through the edge we did not enter by */
        int32_t g = af_across(foff, fidx, faces, f, v, next);
        if (g < 0) return stop < 0 ? n : -1;      /* boundary edge */
        from = next;
        f = g;
        if (f == f0) return -1;                    /* went all the way round */
    }
}

int AsmFlatten_cut_hole(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                        size_t *out_nv, int32_t *out_faces, int32_t *out_src)
{
    Arena_Mark mark = Arena_save(arena);
    AfTopo t;
    if (af_topology(arena, xyz, nv, faces, nf, &t) != ASM_FLAT_OK || t.n_loops < 2) {
        Arena_restore(arena, mark);
        return -1;
    }
    int32_t hole = -1;
    for (size_t l = 0; l < t.n_loops; l++)
        if ((int32_t)l != t.outer && (hole < 0 || t.loop_len3d[l] > t.loop_len3d[(size_t)hole])) hole = (int32_t)l;
    /* vertex -> incident faces */
    int32_t *foff = ARENA_CALLOC(arena, nv + 1, sizeof(int32_t));
    for (size_t k = 0; k < nf * 3; k++) foff[faces[k] + 1]++;
    for (size_t i = 0; i < nv; i++) foff[i + 1] += foff[i];
    int32_t *fill = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    memcpy(fill, foff, nv * sizeof(int32_t));
    int32_t *fidx = ARENA_ALLOC(arena, nf * 3 * sizeof(int32_t));
    for (size_t f = 0; f < nf; f++) for (int c = 0; c < 3; c++) fidx[fill[faces[3*f + (size_t)c]]++] = (int32_t)f;
    /* Dijkstra from the hole loop through interior vertices to the nearest other loop, over interior edges */
    const int32_t *off = CSR_offset(t.adj), *col = CSR_target(t.adj);
    double *dist = ARENA_ALLOC(arena, nv * sizeof(double));
    int32_t *pred = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    uint8_t *done = ARENA_CALLOC(arena, nv, 1);
    AfHeap h = { ARENA_ALLOC(arena, (size_t)CSR_nnz(t.adj) * sizeof(double) + nv * sizeof(double)),
                 ARENA_ALLOC(arena, (size_t)CSR_nnz(t.adj) * sizeof(int32_t) + nv * sizeof(int32_t)), 0 };
    for (size_t i = 0; i < nv; i++) { dist[i] = INFINITY; pred[i] = -1; }
    for (size_t i = 0; i < nv; i++)
        if (t.on_boundary[i] && t.loop_id[i] == hole) { dist[i] = 0.0; af_heap_push(&h, 0.0, (int32_t)i); }
    int32_t target = -1;
    while (h.n) {
        double d;
        int32_t a = af_heap_pop(&h, &d);
        if (done[a] || d > dist[a]) continue;
        done[a] = 1;
        if (t.on_boundary[a] && t.loop_id[a] != hole) { target = a; break; }         /* nearest other loop */
        for (int32_t k = off[a]; k < off[a + 1]; k++) {
            int32_t b = col[k];
            if (t.edge_count[k] != 2 || done[b]) continue;                        /* interior edges only */
            if (t.on_boundary[b] && t.loop_id[b] == hole) continue;               /* other loops end the path */
            double pa[3], pb[3], e[3];
            af_get3(xyz, a, pa); af_get3(xyz, b, pb); af_sub3(pb, pa, e);
            double nd = d + af_len3(e);
            if (nd < dist[b]) { dist[b] = nd; pred[b] = a; af_heap_push(&h, nd, b); }
        }
    }
    if (target < 0) { Arena_restore(arena, mark); return -1; }
    size_t plen = 1;
    for (int32_t v = target; pred[v] >= 0; v = pred[v]) plen++;
    int32_t *path = ARENA_ALLOC(arena, plen * sizeof(int32_t));
    {
        size_t i = plen;
        for (int32_t v = target; v >= 0; v = pred[v]) path[--i] = v;
    }
    if (plen < 2) { Arena_restore(arena, mark); return -1; }
    memcpy(out_faces, faces, nf * 3 * sizeof(int32_t));
    for (size_t i = 0; i < nv; i++) out_src[i] = (int32_t)i;
    int32_t *fan = ARENA_ALLOC(arena, nf * sizeof(int32_t));
    for (size_t i = 0; i < plen; i++) {
        int32_t v = path[i];
        long n;
        if (i == 0) {                  /* hole-loop end: from the path edge's left face to its loop */
            int32_t lf = af_left_face(foff, fidx, faces, v, path[1]);
            n = lf < 0 ? -1 : af_fan(foff, fidx, faces, v, lf, path[1], -1, fan, (long)nf);
        } else if (i + 1 == plen) {    /* far end (another loop): from the incoming edge's left face to it */
            int32_t lf = af_left_face(foff, fidx, faces, path[i - 1], v);
            n = lf < 0 ? -1 : af_fan(foff, fidx, faces, v, lf, path[i - 1], -1, fan, (long)nf);
        } else {                       /* interior: the left fan between the incoming and outgoing edges */
            int32_t lin = af_left_face(foff, fidx, faces, path[i - 1], v);
            int32_t lout = af_left_face(foff, fidx, faces, v, path[i + 1]);
            n = (lin < 0 || lout < 0) ? -1 : af_fan(foff, fidx, faces, v, lin, path[i - 1], lout, fan, (long)nf);
        }
        if (n <= 0) { Arena_restore(arena, mark); return -1; }
        int32_t copy = (int32_t)(nv + i);
        out_src[copy] = v;
        for (long k = 0; k < n; k++) {
            int c = af_corner(faces, fan[k], v);
            out_faces[3*(size_t)fan[k] + (size_t)c] = copy;
        }
    }
    *out_nv = nv + plen;
    Arena_restore(arena, mark);
    return 0;
}

/* ---- crumpled charts ---------------------------------------------------------- */

/* the root of a with path halving */
static int32_t af_find(int32_t *parent, int32_t a)
{
    while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; }
    return a;
}

static void af_union(int32_t *parent, int32_t a, int32_t b)
{
    a = af_find(parent, a); b = af_find(parent, b);
    if (a != b) parent[a < b ? b : a] = a < b ? a : b;
}

/* Multi-source Dijkstra over the chart's edges (3-D length) from the vertices marked in src to the
 * nearest vertex marked in dst.  The faces on the path's vertices are marked in excise and the path's
 * vertices in onpath.  Returns the target vertex, or -1 when none is reachable. */
static int32_t af_join(const AfTopo *t, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                       const uint8_t *src, const uint8_t *dst, double *dist, int32_t *pred, uint8_t *done,
                       AfHeap *h, uint8_t *onpath, uint8_t *excise)
{
    const int32_t *off = CSR_offset(t->adj), *col = CSR_target(t->adj);
    memset(onpath, 0, nv);
    for (size_t v = 0; v < nv; v++) { dist[v] = INFINITY; pred[v] = -1; done[v] = 0; }
    h->n = 0;
    for (size_t v = 0; v < nv; v++) if (src[v]) { dist[v] = 0.0; af_heap_push(h, 0.0, (int32_t)v); }
    int32_t target = -1;
    while (h->n) {
        double d;
        int32_t a = af_heap_pop(h, &d);
        if (done[a] || d > dist[a]) continue;
        done[a] = 1;
        if (dst[a]) { target = a; break; }
        for (int32_t k = off[a]; k < off[a + 1]; k++) {
            int32_t b = col[k];
            if (done[b]) continue;
            double pa[3], pb[3], e[3];
            af_get3(xyz, a, pa); af_get3(xyz, b, pb); af_sub3(pb, pa, e);
            double nd = d + af_len3(e);
            if (nd < dist[b]) { dist[b] = nd; pred[b] = a; af_heap_push(h, nd, b); }
        }
    }
    if (target < 0) return -1;
    for (int32_t v = target; v >= 0; v = pred[v]) onpath[v] = 1;
    for (size_t f = 0; f < nf; f++)
        if (onpath[faces[3*f]] || onpath[faces[3*f+1]] || onpath[faces[3*f+2]]) excise[f] = 1;
    return target;
}

size_t AsmFlatten_crumple_faces(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                                double cone_rad, int ring, int cut_holes, const uint8_t *seed, uint8_t *excise)
{
    memset(excise, 0, nf);
    Arena_Mark mark = Arena_save(arena);
    AfTopo t;
    if (af_topology(arena, xyz, nv, faces, nf, &t) != ASM_FLAT_OK) { Arena_restore(arena, mark); return 0; }
    /* angle sums, and the cone and pinch vertices */
    double *angle = ARENA_CALLOC(arena, nv, sizeof(double));
    for (size_t f = 0; f < nf; f++) {
        double p[3][3];
        for (int c = 0; c < 3; c++) af_get3(xyz, faces[3*f + (size_t)c], p[c]);
        for (int c = 0; c < 3; c++) angle[faces[3*f + (size_t)c]] += af_angle(p[c], p[(c+1)%3], p[(c+2)%3]);
    }
    int32_t *group = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    af_pinch_copies(arena, xyz, nv, &t, group);
    uint8_t *vmark = ARENA_CALLOC(arena, nv, 1);
    size_t cones = 0;
    for (size_t v = 0; v < nv; v++) {
        int cone = t.on_boundary[v] ? (angle[v] > 2.0*AF_PI + 0.05 || group[v] != 0)
                                    : fabs(2.0*AF_PI - angle[v]) > cone_rad;
        if (cone) { vmark[v] = 1; cones++; }
    }
    size_t seeds = 0;
    for (size_t f = 0; seed && f < nf; f++) seeds += seed[f] != 0;
    if (!cones && !seeds && !(cut_holes && t.n_loops > 1)) { Arena_restore(arena, mark); return 0; }
    for (size_t f = 0; f < nf; f++)
        excise[f] = (uint8_t)(vmark[faces[3*f]] || vmark[faces[3*f+1]] || vmark[faces[3*f+2]] || (seed && seed[f]));
    for (int r = 0; r < ring; r++) {
        for (size_t f = 0; f < nf; f++) if (excise[f]) for (int c = 0; c < 3; c++) vmark[faces[3*f + (size_t)c]] = 1;
        for (size_t f = 0; f < nf; f++)
            if (vmark[faces[3*f]] || vmark[faces[3*f+1]] || vmark[faces[3*f+2]]) excise[f] = 1;
    }
    /* With cut_holes every hole loop is first joined to the outer loop along a spanning tree of
     * shortest paths (a band or holed chart whose hole carries holonomy cannot flatten; the joined
     * region is a disk).  Each excised cluster that does not reach the joined boundary is then joined
     * to it, so no hole is left around net curvature. */
    int32_t *parent = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    for (size_t v = 0; v < nv; v++) parent[v] = (int32_t)v;
    memset(vmark, 0, nv);
    for (size_t f = 0; f < nf; f++) if (excise[f]) {
        af_union(parent, faces[3*f], faces[3*f+1]);
        af_union(parent, faces[3*f], faces[3*f+2]);
        for (int c = 0; c < 3; c++) vmark[faces[3*f + (size_t)c]] = 1;
    }
    double *dist = ARENA_ALLOC(arena, nv * sizeof(double));
    int32_t *pred = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    uint8_t *done = ARENA_ALLOC(arena, nv), *onpath = ARENA_ALLOC(arena, nv), *src = ARENA_ALLOC(arena, nv);
    size_t heap_cap = (size_t)CSR_nnz(t.adj) + nv;
    AfHeap h = { ARENA_ALLOC(arena, heap_cap * sizeof(double)), ARENA_ALLOC(arena, heap_cap * sizeof(int32_t)), 0 };
    uint8_t *joined = ARENA_CALLOC(arena, nv, 1);             /* the boundary a cut may end on */
    for (size_t v = 0; v < nv; v++)
        if (t.on_boundary[v] && (!cut_holes || t.loop_id[v] == t.outer)) joined[v] = 1;
    if (cut_holes) {
        uint8_t *loop_joined = ARENA_CALLOC(arena, t.n_loops, 1);
        loop_joined[t.outer] = 1;
        for (size_t round = 0; round < t.n_loops; round++) {
            memset(src, 0, nv);
            size_t pending = 0;
            for (size_t v = 0; v < nv; v++)
                if (t.on_boundary[v] && !loop_joined[t.loop_id[v]]) { src[v] = 1; pending++; }
            if (!pending) break;
            int32_t target = af_join(&t, xyz, nv, faces, nf, src, joined, dist, pred, done, &h, onpath, excise);
            if (target < 0) break;
            int32_t start = target;
            while (pred[start] >= 0) start = pred[start];
            loop_joined[t.loop_id[start]] = 1;
            for (size_t v = 0; v < nv; v++)
                if (onpath[v] || (t.on_boundary[v] && t.loop_id[v] == t.loop_id[start])) joined[v] = 1;
        }
    }
    uint8_t *touches = ARENA_CALLOC(arena, nv, 1);            /* per cluster root: reaches the joined boundary */
    for (size_t v = 0; v < nv; v++) if (vmark[v] && joined[v]) touches[af_find(parent, (int32_t)v)] = 1;
    for (size_t v0 = 0; v0 < nv; v0++) {
        if (!vmark[v0] || af_find(parent, (int32_t)v0) != (int32_t)v0 || touches[v0]) continue;
        for (size_t v = 0; v < nv; v++) src[v] = (uint8_t)(vmark[v] && af_find(parent, (int32_t)v) == (int32_t)v0);
        af_join(&t, xyz, nv, faces, nf, src, joined, dist, pred, done, &h, onpath, excise);
    }
    /* a vertex left with a split fan (two boundary gaps) is a pinch: clear its fan */
    int32_t *outgoing = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    for (int pass = 0; pass < 64; pass++) {
        Arena_Mark pass_mark = Arena_save(arena);
        size_t kept = 0;
        for (size_t f = 0; f < nf; f++) kept += !excise[f];
        if (!kept) break;
        int32_t *kf = ARENA_ALLOC(arena, kept * 3 * sizeof(int32_t));
        kept = 0;
        for (size_t f = 0; f < nf; f++) if (!excise[f]) memcpy(kf + 3*kept++, faces + 3*f, 3 * sizeof(int32_t));
        CSR_T adj = CSR_from_faces(arena, kf, kept, nv);
        const int32_t *ko = CSR_offset(adj), *kc = CSR_target(adj);
        int32_t *cnt = ARENA_CALLOC(arena, (size_t)CSR_nnz(adj), sizeof(int32_t));
        for (size_t f = 0; f < kept; f++) for (int e = 0; e < 3; e++) {
            int32_t a = kf[3*f + (size_t)e], b = kf[3*f + (size_t)((e+1)%3)];
            for (int32_t k = ko[a]; k < ko[a+1]; k++) if (kc[k] == b) { cnt[k]++; break; }
            for (int32_t k = ko[b]; k < ko[b+1]; k++) if (kc[k] == a) { cnt[k]++; break; }
        }
        for (size_t v = 0; v < nv; v++) outgoing[v] = 0;
        for (size_t f = 0; f < kept; f++) for (int e = 0; e < 3; e++) {
            int32_t a = kf[3*f + (size_t)e], b = kf[3*f + (size_t)((e+1)%3)];
            for (int32_t k = ko[a]; k < ko[a+1]; k++) if (kc[k] == b) { if (cnt[k] == 1) outgoing[a]++; break; }
        }
        int changed = 0;
        for (size_t f = 0; f < nf; f++) if (!excise[f])
            for (int c = 0; c < 3; c++) if (outgoing[faces[3*f + (size_t)c]] > 1) { excise[f] = 1; changed = 1; break; }
        Arena_restore(arena, pass_mark);
        if (!changed) break;
    }
    size_t n = 0;
    for (size_t f = 0; f < nf; f++) n += excise[f];
    Arena_restore(arena, mark);
    return n;
}

typedef struct AfMarkPairs { uint8_t *mark; size_t n; } AfMarkPairs;

static void af_mark_pair(void *context, size_t a, size_t b, double area)
{
    AfMarkPairs *m = context; (void)area;
    if (!m->mark[a]) { m->mark[a] = 1; m->n++; }
    if (!m->mark[b]) { m->mark[b] = 1; m->n++; }
}

/* The faces that stop the chart's conformal seed (pinch copies opened) from being an embedding: the
 * faces it folds, or else the faces it puts in contact.  mark[nf]; returns their number (0 when the
 * seed cannot be solved or is already clean). */
static size_t af_seed_obstruction(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf, uint8_t *mark)
{
    memset(mark, 0, nf);
    Arena_Mark m = Arena_save(arena);
    AfTopo t;
    size_t n = 0;
    if (af_topology(arena, xyz, nv, faces, nf, &t) == ASM_FLAT_OK) {
        AfRef *ref = ARENA_ALLOC(arena, nf * sizeof(AfRef));
        af_reference(xyz, faces, nf, ref);
        double area = 0.0;
        for (size_t f = 0; f < nf; f++) area += ref[f].area;
        double *uv = ARENA_ALLOC(arena, 2 * nv * sizeof(double));
        if (area > 0.0 && af_lscm(arena, xyz, nv, faces, nf, &t, ref, area, uv) == ASM_FLAT_OK) {
            if (!UvGuard_mesh(uv, faces, nf)) {
                for (size_t f = 0; f < nf; f++) if (!UvGuard_positive(uv, faces + 3*f)) { mark[f] = 1; n++; }
            } else {
                af_open_pinches(arena, xyz, nv, faces, nf, &t, uv);
                AsmContacts *q = af_cw_new(AF_PROF_CW_OBSTRUCTION_S, arena, nv, faces, nf, uv, 1e-7);
                AfMarkPairs mp = { mark, 0 };
                AsmContactStats cs; memset(&cs, 0, sizeof cs);
                if (q) af_cw_measure(AF_PROF_CW_OBSTRUCTION_S, q, uv, NULL, af_mark_pair, &mp, &cs);
                n = mp.n;
            }
        }
    }
    Arena_restore(arena, m);
    return n;
}

/* One rescue: excise (tiers of rings and hole cuts around the cones and the seed faces), flatten each
 * piece certified; at depth 0 a piece that fails is rescued again from the faces its conformal seed
 * folds or puts in contact.  Writes piece[nf] (-1 = not in a certified piece, else first_piece + k)
 * and the pieces' uv; returns the number of certified pieces. */
static size_t af_rescue(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                        double band, int max_iters, double min_piece_area, int depth, const uint8_t *seed,
                        int32_t first_piece, int32_t *piece, float *uv, AsmFlattenStats *st)
{
    /* rings of excision around the cones, and whether every hole is also cut to the outer loop */
    static const struct { int ring, cut_holes; } tiers[] = { {1, 0}, {1, 1}, {3, 1} };
    Arena_Mark mark = Arena_save(arena);
    double total = 0.0;
    for (size_t f = 0; f < nf; f++) { AfRef r; af_reference(xyz, faces + 3*f, 1, &r); if (r.area > 0) total += r.area; }
    int32_t *trial_piece = ARENA_ALLOC(arena, nf * sizeof(int32_t));
    float *trial_uv = ARENA_ALLOC(arena, nv * 2 * sizeof(float));
    uint8_t *excise = ARENA_ALLOC(arena, nf);
    double best_area = 0.0;
    size_t best_pieces = 0;
    for (size_t f = 0; f < nf; f++) piece[f] = -1;
    for (size_t k = 0; k < sizeof tiers / sizeof tiers[0]; k++) {
        if (af_expired()) break;
        Arena_Mark m2 = Arena_save(arena);
        if (!AsmFlatten_crumple_faces(arena, xyz, nv, faces, nf, 0.3, tiers[k].ring, tiers[k].cut_holes, seed, excise)) {
            Arena_restore(arena, m2);
            continue;
        }
        /* pieces: connected components of the kept faces, largest area first */
        int32_t *parent = ARENA_ALLOC(arena, nv * sizeof(int32_t));
        for (size_t v = 0; v < nv; v++) parent[v] = (int32_t)v;
        for (size_t f = 0; f < nf; f++) if (!excise[f]) {
            af_union(parent, faces[3*f], faces[3*f+1]);
            af_union(parent, faces[3*f], faces[3*f+2]);
        }
        double *carea = ARENA_CALLOC(arena, nv, sizeof(double));
        for (size_t f = 0; f < nf; f++) if (!excise[f]) {
            AfRef r; af_reference(xyz, faces + 3*f, 1, &r);
            carea[af_find(parent, faces[3*f])] += r.area > 0 ? r.area : 0.0;
        }
        for (size_t f = 0; f < nf; f++) trial_piece[f] = -1;
        int32_t *vmap = ARENA_ALLOC(arena, nv * sizeof(int32_t));
        uint8_t *tried = ARENA_CALLOC(arena, nv, 1);
        double certified = 0.0;
        size_t pieces = 0;
        AsmFlattenStats first; memset(&first, 0, sizeof first);
        for (;;) {
            /* the largest untried piece */
            int32_t root = -1;
            for (size_t v = 0; v < nv; v++)
                if (!tried[v] && parent[v] == (int32_t)v && carea[v] >= min_piece_area && (root < 0 || carea[v] > carea[root])) root = (int32_t)v;
            if (root < 0 || af_expired()) break;
            tried[root] = 1;
            Arena_Mark m3 = Arena_save(arena);
            for (size_t v = 0; v < nv; v++) vmap[v] = -1;
            size_t pf = 0, pv = 0;
            for (size_t f = 0; f < nf; f++) if (!excise[f] && af_find(parent, faces[3*f]) == root) {
                pf++;
                for (int c = 0; c < 3; c++) vmap[faces[3*f + (size_t)c]] = 0;
            }
            for (size_t v = 0; v < nv; v++) if (vmap[v] >= 0) vmap[v] = (int32_t)pv++;
            int32_t *lf = ARENA_ALLOC(arena, pf * 3 * sizeof(int32_t)), *lidx = ARENA_ALLOC(arena, pf * sizeof(int32_t));
            float *lx = ARENA_ALLOC(arena, pv * 3 * sizeof(float)), *luv = ARENA_ALLOC(arena, pv * 2 * sizeof(float));
            pf = 0;
            for (size_t f = 0; f < nf; f++) if (!excise[f] && af_find(parent, faces[3*f]) == root) {
                for (int c = 0; c < 3; c++) lf[3*pf + (size_t)c] = vmap[faces[3*f + (size_t)c]];
                lidx[pf++] = (int32_t)f;
            }
            for (size_t v = 0; v < nv; v++) if (vmap[v] >= 0) memcpy(lx + 3*(size_t)vmap[v], xyz + 3*v, 3 * sizeof(float));
            AsmFlattenStats ps;
            if (AsmFlatten_chart_certified(arena, lx, pv, lf, pf, band, max_iters, luv, &ps) == 0) {
                for (size_t q = 0; q < pf; q++) trial_piece[lidx[q]] = first_piece + (int32_t)pieces;
                for (size_t v = 0; v < nv; v++) if (vmap[v] >= 0) memcpy(trial_uv + 2*v, luv + 2*(size_t)vmap[v], 2 * sizeof(float));
                if (!pieces) first = ps;
                pieces++;
                certified += carea[root];
            } else if (depth == 0) {
                /* the piece's own obstruction: what its conformal seed folds or puts in contact */
                uint8_t *obst = ARENA_ALLOC(arena, pf);
                if (af_seed_obstruction(arena, lx, pv, lf, pf, obst)) {
                    int32_t *sub = ARENA_ALLOC(arena, pf * sizeof(int32_t));
                    float *suv = ARENA_ALLOC(arena, pv * 2 * sizeof(float));
                    AsmFlattenStats ss;
                    size_t n = af_rescue(arena, lx, pv, lf, pf, band, max_iters, min_piece_area, 1, obst,
                                         first_piece + (int32_t)pieces, sub, suv, &ss);
                    if (n) {
                        uint8_t *vin = ARENA_CALLOC(arena, pv, 1);
                        for (size_t q = 0; q < pf; q++) if (sub[q] >= 0) {
                            trial_piece[lidx[q]] = sub[q];
                            for (int c = 0; c < 3; c++) vin[lf[3*q + (size_t)c]] = 1;
                            AfRef r; af_reference(lx, lf + 3*q, 1, &r);
                            certified += r.area > 0 ? r.area : 0.0;
                        }
                        for (size_t v = 0; v < nv; v++) if (vmap[v] >= 0 && vin[vmap[v]])
                            memcpy(trial_uv + 2*v, suv + 2*(size_t)vmap[v], 2 * sizeof(float));
                        if (!pieces) first = ss;
                        pieces += n;
                    }
                }
            }
            Arena_restore(arena, m3);
        }
        if (certified > best_area) {
            best_area = certified; best_pieces = pieces; *st = first;
            memcpy(piece, trial_piece, nf * sizeof(int32_t));
            memcpy(uv, trial_uv, nv * 2 * sizeof(float));
        }
        Arena_restore(arena, m2);
        if (best_area >= 0.9 * total) break;
    }
    Arena_restore(arena, mark);
    return best_pieces;
}

/* ---- tiling probe (diagnostic) ------------------------------------------------------------------ */

typedef struct AfEdgeFace { int64_t key; int32_t face; } AfEdgeFace;

static int af_edge_face_cmp(const void *a, const void *b)
{
    const AfEdgeFace *x = a, *y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return (x->face > y->face) - (x->face < y->face);
}

/* Faces sharing an edge: adj_first[nf+1], adj[...]. */
static void af_face_adjacency(Arena_T arena, const int32_t *faces, size_t nf, int32_t **adj_first, int32_t **adj)
{
    size_t n = 3 * nf;
    AfEdgeFace *e = ARENA_ALLOC(arena, (n ? n : 1) * sizeof *e);
    for (size_t f = 0; f < nf; f++) for (int k = 0; k < 3; k++) {
        int64_t a = faces[3*f + (size_t)k], b = faces[3*f + (size_t)((k + 1) % 3)];
        e[3*f + (size_t)k].key = a < b ? (a << 32 | b) : (b << 32 | a);
        e[3*f + (size_t)k].face = (int32_t)f;
    }
    qsort(e, n, sizeof *e, af_edge_face_cmp);
    int32_t *first = ARENA_CALLOC(arena, nf + 1, sizeof *first);
    for (size_t i = 0; i < n;) {
        size_t j = i; while (j < n && e[j].key == e[i].key) j++;
        for (size_t p = i; p < j; p++) first[e[p].face + 1] += (int32_t)(j - i - 1);
        i = j;
    }
    for (size_t f = 0; f < nf; f++) first[f + 1] += first[f];
    int32_t *list = ARENA_ALLOC(arena, ((size_t)first[nf] ? (size_t)first[nf] : 1) * sizeof *list);
    int32_t *at = ARENA_ALLOC(arena, (nf ? nf : 1) * sizeof *at);
    for (size_t f = 0; f < nf; f++) at[f] = first[f];
    for (size_t i = 0; i < n;) {
        size_t j = i; while (j < n && e[j].key == e[i].key) j++;
        for (size_t p = i; p < j; p++) for (size_t q = i; q < j; q++) if (p != q) list[at[e[p].face]++] = e[q].face;
        i = j;
    }
    *adj_first = first; *adj = list;
}

typedef struct AfTiles {
    const float *xyz; const int32_t *faces; size_t nv;
    const int32_t *first, *adj;
    int32_t *vmap, *dist_a, *dist_b, *queue;
    uint8_t *in_tile;
    int32_t *group;        /* [nf] certified tile (regrow group) of each face, -1 = none */
    int32_t groups;
    float *cuv;            /* [nf*6] each face's corners in its group's certified map (warm regrow), or NULL */
    int light;             /* tiles skip the global SLIM continuation */
    int projected_first;   /* a tile first tries its certified source projection (O(n), no solve) */
    size_t tiles_projected;   /* tiles certified that way */
    int warm_iters;        /* ARAP iterations of a warm union */
    int local_first;       /* a union first tries its averaged seed with the local band recovery only */
    size_t local_unions;   /* unions certified that way (no global solve) */
    int stitch_first;      /* a union whose stitched seed certifies is accepted as it stands */
    size_t stitch_accepted;   /* unions accepted that way */
    int average_first;     /* a union whose averaged seed certifies is accepted before any solve */
    size_t average_accepted;  /* unions accepted that way */
    size_t warm_seeded, warm_averaged, warm_folded;   /* union seeds: stitched, averaged fallback, both folded */
    int star;              /* the regrow forms star unions (ASM_TILE_CUT_STAR) */
    size_t star_attempts, star_accepted, star_members;   /* stars tried, certified, member groups merged by them */
    int local_arap;        /* a warm union first tries the local solve (ASM_TILE_CUT_LOCAL_ARAP): 0 no, 1 v1, 2 v2 */
    double band; int max_iters; size_t min_faces;
} AfTiles;

static int af_tile_star = ASM_TILE_CUT_STAR;   /* process-wide, set once before any cut (AsmFlatten_tile_star) */
static int af_tile_local_arap = ASM_TILE_CUT_LOCAL_ARAP;   /* process-wide (AsmFlatten_tile_local_arap) */
static int af_tile_local_rings = ASM_TILE_CUT_LOCAL_RINGS;  /* the free band's rings (the selftest narrows it) */

/* BFS over the tile's faces from `from`; dist[] (-1 = unreached); returns the last face reached. */
static int32_t af_tile_bfs(const AfTiles *t, const int32_t *list, size_t count, int32_t from, int32_t *dist)
{
    for (size_t i = 0; i < count; i++) dist[list[i]] = -1;
    size_t head = 0, tail = 0; int32_t last = from;
    dist[from] = 0; t->queue[tail++] = from;
    while (head < tail) {
        int32_t f = t->queue[head++]; last = f;
        for (int32_t k = t->first[f]; k < t->first[f + 1]; k++) {
            int32_t g = t->adj[k];
            if (!t->in_tile[g] || dist[g] >= 0) continue;
            dist[g] = dist[f] + 1; t->queue[tail++] = g;
        }
    }
    return last;
}

static double af_face_area3(const float *xyz, const int32_t *tri)
{
    const float *a = xyz + 3*(size_t)tri[0], *b = xyz + 3*(size_t)tri[1], *c = xyz + 3*(size_t)tri[2];
    double u[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] }, v[3] = { c[0]-a[0], c[1]-a[1], c[2]-a[2] };
    double n[3] = { u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0] };
    return 0.5 * sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
}

/* Warm union seed (regrow mode 2): one ARAP global step over the union, each face's rotation taken from
 * its own certified group map (corner[6*f], the second group already aligned), the pinned cotangent
 * Laplacian solved once. A fold-free stitch of two certified maps in the usual case; the caller checks. */
static int af_union_stitch(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                           const double *corner, const double *pin_seed, double *out)
{
(void)corner;
    Arena_Mark mark = Arena_save(arena);
    double *candidate = ARENA_ALLOC(arena, 2 * nv * sizeof *candidate);
    memcpy(candidate, pin_seed, 2 * nv * sizeof *candidate);
    int iters = 0;
    int rc = af_slim_primary(arena, xyz, nv, faces, nf, candidate, NULL,
                              ASM_FLATTEN_SLIM_PRIMARY_ITERS, &iters);
    if (rc == ASM_FLAT_OK) memcpy(out, candidate, 2 * nv * sizeof *out);
    Arena_restore(arena, mark);
    return rc == ASM_FLAT_OK ? 0 : -1;
}

/* Local union (regrow mode 3, tried before the warm one): the averaged seed as it is, only the local band
 * recovery (its bad faces sit at the junction), the chart certificate and the contact walk; no global
 * solve. 0 with out_uv on success. */
static int af_slim_warm_output(Arena_T arena, const float *xyz, size_t nv,
                               const int32_t *faces, size_t nf, const double *seed,
                               const uint8_t *fixed, int max_iters, float *out_uv)
{
    if (nv < 3 || !nf || af_expired()) return -1;
    Arena_Mark mark = Arena_save(arena);
    double *uv = ARENA_ALLOC(arena, 2 * nv * sizeof *uv);
    float *candidate = ARENA_ALLOC(arena, 2 * nv * sizeof *candidate);
    memcpy(uv, seed, 2 * nv * sizeof *uv);
    int iters = 0;
    int rc = af_slim_primary(arena, xyz, nv, faces, nf, uv, fixed, max_iters, &iters);
    if (rc == ASM_FLAT_OK) {
        for (size_t k = 0; k < 2 * nv; k++) candidate[k] = (float)uv[k];
        if (!af_chart_certified(xyz, faces, nf, candidate)) rc = ASM_FLAT_FOLDED;
    }
    if (rc == ASM_FLAT_OK) memcpy(out_uv, candidate, 2 * nv * sizeof *out_uv);
    Arena_restore(arena, mark);
    return rc == ASM_FLAT_OK ? 0 : -1;
}

static int af_flatten_local(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                            const double *seed, int max_iters, float *out_uv)
{
return af_slim_warm_output(arena, xyz, nv, faces, nf, seed, NULL, max_iters, out_uv);
}

/* Warm union flatten (regrow mode 2): the seed map, ARAP from it and the local band recovery only (no
 * global metric continuation, projection or conformal recovery), under the chart certificate and the
 * contact walk. 0 with out_uv on success. */
static int af_flatten_warm(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                           const double *seed, int max_iters, float *out_uv)
{
return af_slim_warm_output(arena, xyz, nv, faces, nf, seed, NULL, max_iters, out_uv);
}

/* Local warm union (ASM_TILE_CUT_LOCAL_ARAP): the seed map with the fixed[v] vertices held -- the union's largest group
 * away from the junction -- and af_arap_pinned over only the faces that touch a free vertex (that sub-mesh's fixed
 * vertices are its pins), then the local band recovery, the chart certificate over the whole union and the contact walk,
 * exactly af_flatten_warm's acceptance. Its solve scales with the free region, not the union: on the 1218 rung the warm
 * unions solved 640M faces for 50M outside each union's largest group. *solved_faces = the faces solved (0 when the
 * attempt did not reach the solve). 0 with out_uv on success. */
/* level 1 (v1): the local ARAP, then the band recovery, the chart certificate and the contact walk over the whole union.
 * level 2 (v2): the band recovery on the solved faces too, with the held vertices pinned, and the contact walk over the
 * pairs with a face that moved -- exact, since the held faces keep the large group's certified, contact-free map (at most
 * rigidly moved, ARAP and the recovery both pinning them); the certificate stays over the whole union. */
static int af_flatten_warm_local(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                                 const double *seed, const uint8_t *fixed, int max_iters, int level, float *out_uv,
                                 size_t *solved_faces)
{
    *solved_faces = 0;
    if (nv < 3 || !nf || af_expired() || !UvGuard_mesh(seed, faces, nf)) return -1;
    Arena_Mark mark = Arena_save(arena);
    float *candidate_uv = ARENA_ALLOC(arena, 2 * nv * sizeof *candidate_uv);
    int status = -1;
    double tp = ves_clock_sec();
    int32_t *vmap = ARENA_ALLOC(arena, nv * sizeof *vmap);
    for (size_t v = 0; v < nv; v++) vmap[v] = -1;
    size_t snf = 0, snv = 0;
    for (size_t f = 0; f < nf; f++) {
        const int32_t *tri = faces + 3*f;
        if (fixed[tri[0]] && fixed[tri[1]] && fixed[tri[2]]) continue;
        snf++;
        for (int c = 0; c < 3; c++) if (vmap[tri[c]] < 0) vmap[tri[c]] = (int32_t)snv++;
    }
    if (!snf || snf == nf) goto done;   /* nothing free, or nothing held: the global union is the same work */
    {
        int32_t *sf = ARENA_ALLOC(arena, 3 * snf * sizeof *sf);
        float *sx = ARENA_ALLOC(arena, 3 * snv * sizeof *sx);
        double *su = ARENA_ALLOC(arena, 2 * snv * sizeof *su);
        uint8_t *spin = ARENA_CALLOC(arena, snv, 1);
        size_t k = 0;
        for (size_t f = 0; f < nf; f++) {
            const int32_t *tri = faces + 3*f;
            if (fixed[tri[0]] && fixed[tri[1]] && fixed[tri[2]]) continue;
            for (int c = 0; c < 3; c++) sf[3*k + (size_t)c] = vmap[tri[c]];
            k++;
        }
        for (size_t v = 0; v < nv; v++) {
            if (vmap[v] < 0) continue;
            size_t s = (size_t)vmap[v];
            memcpy(sx + 3*s, xyz + 3*v, 3 * sizeof(float));
            su[2*s] = seed[2*v]; su[2*s+1] = seed[2*v+1];
            spin[s] = fixed[v] != 0;
        }
        AfTopo topo;
        int topo_rc = af_topology(arena, sx, snv, sf, snf, &topo);
        tp = af_lap(AF_PROF_TOPOLOGY, tp);
        if (topo_rc != ASM_FLAT_OK) goto done;
        int iters = 0;
        int rc = af_slim_pinned(arena, sx, snv, sf, snf, &topo, su, spin, max_iters, &iters);
        tp = af_lap(AF_PROF_ARAP, tp);
        if (rc != ASM_FLAT_OK) goto done;
        *solved_faces = snf;
        AsmFlattenStats st; memset(&st, 0, sizeof st);
        if (level >= 2) {
            /* The pinned SLIM result above is the complete metric solve. */
            tp = af_lap(AF_PROF_BAND, tp);
        }
        double *uv = ARENA_ALLOC(arena, 2 * nv * sizeof *uv);
        memcpy(uv, seed, 2 * nv * sizeof *uv);
        for (size_t v = 0; v < nv; v++) if (vmap[v] >= 0) { uv[2*v] = su[2*(size_t)vmap[v]]; uv[2*v+1] = su[2*(size_t)vmap[v]+1]; }
        if (level < 2) {
            /* Preserve the already certified fixed faces and the SLIM submesh. */
            tp = af_lap(AF_PROF_BAND, tp);
        }
        for (size_t i = 0; i < 2 * nv; i++) uv[i] = candidate_uv[i] = (float)uv[i];
        int certified = UvGuard_mesh(uv, faces, nf) && af_chart_certified(xyz, faces, nf, candidate_uv);
        tp = af_lap(AF_PROF_CERTIFY, tp);
        if (!certified) goto done;
        AsmContacts *query = af_cw_new(AF_PROF_CW_WARM_LOCAL_S, arena, nv, faces, nf, uv, 1e-7); AsmContactStats contacts;
        if (level >= 2 && query) {
            uint8_t *moving = ARENA_ALLOC(arena, nf);
            for (size_t f = 0; f < nf; f++) {
                const int32_t *tri = faces + 3*f;
                moving[f] = (uint8_t)!(fixed[tri[0]] && fixed[tri[1]] && fixed[tri[2]]);
            }
            AsmContacts_active_faces(query, moving);
        }
        int clear = query && !af_cw_measure(AF_PROF_CW_WARM_LOCAL_S, query, uv, NULL, NULL, NULL, &contacts) && !contacts.pairs;
        af_lap(AF_PROF_CONTACTS, tp);
        if (clear) { memcpy(out_uv, candidate_uv, 2 * nv * sizeof *out_uv); status = 0; }
    }
done:
    Arena_restore(arena, mark);
    return status;
}

/* The local union's held vertices: every vertex of the union's largest group (in_large[v]) more than `rings` rings
 * (through the union's faces) from a vertex shared with another group (shared[v]). fixed[nv] receives 1 for held. */
static void af_local_fixed(const int32_t *faces, size_t nf, size_t nv, const uint8_t *in_large, const uint8_t *shared,
                           int rings, uint8_t *fixed, uint8_t *scratch)
{
    for (size_t v = 0; v < nv; v++) scratch[v] = shared[v];
    for (int ring = 0; ring < rings; ring++) {
        memcpy(fixed, scratch, nv);
        for (size_t f = 0; f < nf; f++) {
            const int32_t *tri = faces + 3*f;
            if (fixed[tri[0]] || fixed[tri[1]] || fixed[tri[2]]) scratch[tri[0]] = scratch[tri[1]] = scratch[tri[2]] = 1;
        }
    }
    for (size_t v = 0; v < nv; v++) fixed[v] = in_large[v] && !scratch[v];
}

/* A warm union's local attempt: hold the union's largest group (in_large) beyond ASM_TILE_CUT_LOCAL_RINGS rings of the
 * vertices it shares with the rest (shared), solve the rest from the averaged seed (af_flatten_warm_local). 1 when it
 * certified (luv holds the map); counted in the step profile. */
static int af_tile_local_union(Arena_T arena, const AfTiles *t, const float *lx, size_t pv, const int32_t *lf, size_t count,
                               const double *avg, const uint8_t *in_large, const uint8_t *shared, float *luv)
{
    Arena_Mark mark = Arena_save(arena);
    uint8_t *fixed = ARENA_ALLOC(arena, pv ? pv : 1), *scratch = ARENA_ALLOC(arena, pv ? pv : 1);
    af_local_fixed(lf, count, pv, in_large, shared, af_tile_local_rings, fixed, scratch);
    size_t solved = 0;
    int ok = af_flatten_warm_local(arena, lx, pv, lf, count, avg, fixed, t->warm_iters, t->local_arap, luv, &solved) == 0;
    af_prof[AF_PROF_UNION_LOCAL_FACES] += (double)solved;
    if (ok) af_prof[AF_PROF_UNION_LOCAL] += 1;
    Arena_restore(arena, mark);
    return ok;
}

/* The pairwise warm union's local attempt: has[v] bit 1 = the first group's vertex, bit 2 = the second's; large_bit
 * names the larger group. */
static int af_tile_local_pair(Arena_T arena, const AfTiles *t, const float *lx, size_t pv, const int32_t *lf, size_t count,
                              const double *avg, const uint8_t *has, uint8_t large_bit, float *luv)
{
    Arena_Mark mark = Arena_save(arena);
    uint8_t *in_large = ARENA_ALLOC(arena, pv ? pv : 1), *shared = ARENA_ALLOC(arena, pv ? pv : 1);
    for (size_t v = 0; v < pv; v++) { in_large[v] = (uint8_t)((has[v] & large_bit) != 0); shared[v] = (uint8_t)(has[v] == 3); }
    int ok = af_tile_local_union(arena, t, lx, pv, lf, count, avg, in_large, shared, luv);
    Arena_restore(arena, mark);
    return ok;
}

/* The star union's local attempt: the faces list[start[g] .. start[g+1]) of ngroups groups, cnt[v] the groups holding
 * vertex v; the largest group is held away from every vertex two groups share. */
static int af_tile_local_star(Arena_T arena, const AfTiles *t, const float *lx, size_t pv, const int32_t *lf, size_t count,
                              const double *avg, const size_t *start, size_t ngroups, const size_t *cnt, float *luv)
{
    Arena_Mark mark = Arena_save(arena);
    uint8_t *in_large = ARENA_CALLOC(arena, pv ? pv : 1, 1), *shared = ARENA_ALLOC(arena, pv ? pv : 1);
    size_t big = 0;
    for (size_t g = 1; g < ngroups; g++) if (start[g+1] - start[g] > start[big+1] - start[big]) big = g;
    for (size_t i = start[big]; i < start[big+1]; i++) for (int c = 0; c < 3; c++) in_large[lf[3*i + (size_t)c]] = 1;
    for (size_t v = 0; v < pv; v++) shared[v] = (uint8_t)(cnt[v] >= 2);
    int ok = af_tile_local_union(arena, t, lx, pv, lf, count, avg, in_large, shared, luv);
    Arena_restore(arena, mark);
    return ok;
}

/* A candidate map accepted as it stands: oriented, under the chart certificate and contact-free -- the final
 * checks of af_flatten_warm without its ARAP and band recovery. out_uv receives the map (float). */
static int af_map_accept(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                         const double *uv, float *out_uv)
{
return af_slim_warm_output(arena, xyz, nv, faces, nf, uv, NULL,
                               ASM_FLATTEN_SLIM_PRIMARY_ITERS, out_uv) == 0;
}

/* Flatten the faces list[count] alone under the chart certificate; their 3-D area in *area_out. With
 * warm (0 < warm < count, t->cuv set) the faces are two certified groups, list[0..warm) and the rest:
 * the second is rigidly aligned onto the first over their shared vertices (2-D Kabsch), stitched
 * (af_union_stitch; the averaged map as the fallback) and refined (af_flatten_warm). A certified map
 * is written to t->cuv for the faces. */
static int af_tile_flatten(Arena_T arena, AfTiles *t, const int32_t *list, size_t count, size_t warm, double *area_out)
{
    Arena_Mark mark = Arena_save(arena);
    size_t pv = 0;
    for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        int32_t v = t->faces[3*(size_t)list[i] + (size_t)c];
        if (t->vmap[v] < 0) t->vmap[v] = (int32_t)pv++;
    }
    int32_t *lf = ARENA_ALLOC(arena, count * 3 * sizeof *lf);
    float *lx = ARENA_ALLOC(arena, (pv ? pv : 1) * 3 * sizeof *lx), *luv = ARENA_ALLOC(arena, (pv ? pv : 1) * 2 * sizeof *luv);
    double area = 0.0;
    for (size_t i = 0; i < count; i++) {
        const int32_t *tri = t->faces + 3*(size_t)list[i];
        for (int c = 0; c < 3; c++) {
            int32_t v = tri[c]; lf[3*i + (size_t)c] = t->vmap[v];
            memcpy(lx + 3*(size_t)t->vmap[v], t->xyz + 3*(size_t)v, 3 * sizeof(float));
        }
        area += af_face_area3(t->xyz, tri);
    }
    for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) t->vmap[t->faces[3*(size_t)list[i] + (size_t)c]] = -1;
    int ok = 0;
    if (warm > 0 && warm < count && t->cuv) {
        const double union_started = ves_clock_sec();   /* step profile: the union's size, its smaller side, its time */
        af_prof[AF_PROF_UNION_FACES] += (double)count;
        af_prof[AF_PROF_UNION_SMALL_FACES] += (double)(warm < count - warm ? warm : count - warm);
        /* each local vertex's position in either group's map (the first corner seen) */
        double *ua = ARENA_ALLOC(arena, 2 * pv * sizeof *ua), *ub = ARENA_ALLOC(arena, 2 * pv * sizeof *ub);
        uint8_t *has = ARENA_CALLOC(arena, pv, 1);   /* bit 1: the first group, bit 2: the second */
        for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
            size_t v = (size_t)lf[3*i + (size_t)c]; uint8_t bit = (uint8_t)(i < warm ? 1 : 2); double *dst = i < warm ? ua : ub;
            if (has[v] & bit) continue;
            has[v] = (uint8_t)(has[v] | bit);
            dst[2*v] = t->cuv[6*(size_t)list[i] + 2*(size_t)c]; dst[2*v+1] = t->cuv[6*(size_t)list[i] + 2*(size_t)c + 1];
        }
        double ca[2] = {0, 0}, cb[2] = {0, 0}; size_t shared = 0;
        for (size_t v = 0; v < pv; v++) if (has[v] == 3) {
            ca[0] += ua[2*v]; ca[1] += ua[2*v+1]; cb[0] += ub[2*v]; cb[1] += ub[2*v+1]; shared++;
        }
        if (shared >= 2) {
            ca[0] /= (double)shared; ca[1] /= (double)shared; cb[0] /= (double)shared; cb[1] /= (double)shared;
            double sxx = 0, sxy = 0;
            for (size_t v = 0; v < pv; v++) if (has[v] == 3) {
                double px = ub[2*v] - cb[0], py = ub[2*v+1] - cb[1], qx = ua[2*v] - ca[0], qy = ua[2*v+1] - ca[1];
                sxx += px*qx + py*qy; sxy += px*qy - py*qx;
            }
            double theta = atan2(sxy, sxx), co = cos(theta), si = sin(theta);
            for (size_t v = 0; v < pv; v++) if (has[v] & 2) {
                double px = ub[2*v] - cb[0], py = ub[2*v+1] - cb[1];
                ub[2*v] = ca[0] + co*px - si*py; ub[2*v+1] = ca[1] + si*px + co*py;
            }
            double *avg = ARENA_ALLOC(arena, 2 * pv * sizeof *avg), *corner = ARENA_ALLOC(arena, 6 * count * sizeof *corner);
            for (size_t v = 0; v < pv; v++) for (int d = 0; d < 2; d++)
                avg[2*v+(size_t)d] = has[v] == 3 ? .5 * (ua[2*v+(size_t)d] + ub[2*v+(size_t)d]) : (has[v] & 1 ? ua : ub)[2*v+(size_t)d];
            for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
                const float *src = t->cuv + 6*(size_t)list[i] + 2*(size_t)c;
                double x = src[0], y = src[1];
                if (i >= warm) { double px = x - cb[0], py = y - cb[1]; x = ca[0] + co*px - si*py; y = ca[1] + si*px + co*py; }
                corner[6*i + 2*(size_t)c] = x; corner[6*i + 2*(size_t)c + 1] = y;
            }
            if (t->average_first && UvGuard_mesh(avg, lf, count) && af_map_accept(arena, lx, pv, lf, count, avg, luv)) {
                t->average_accepted++; ok = 1;
            } else if (t->local_first && af_flatten_local(arena, lx, pv, lf, count, avg, t->warm_iters, luv) == 0) {
                t->local_unions++; ok = 1;
            } else if (t->local_arap && af_tile_local_pair(arena, t, lx, pv, lf, count, avg, has,
                                                           (uint8_t)(warm >= count - warm ? 1 : 2), luv)) {
                ok = 1;
            } else {
                double *seed = ARENA_ALLOC(arena, 2 * pv * sizeof *seed);
                int stitched = af_union_stitch(arena, lx, pv, lf, count, corner, avg, seed) == 0 && UvGuard_mesh(seed, lf, count);
                if (stitched) t->warm_seeded++;
                else if (UvGuard_mesh(avg, lf, count)) { memcpy(seed, avg, 2 * pv * sizeof *seed); t->warm_averaged++; stitched = 1; }
                else t->warm_folded++;
                if (stitched && t->stitch_first && af_map_accept(arena, lx, pv, lf, count, seed, luv)) { ok = 1; t->stitch_accepted++; }
                else ok = stitched && af_flatten_warm(arena, lx, pv, lf, count, seed, t->warm_iters, luv) == 0;
            }
        }
        af_prof[AF_PROF_UNION_SECONDS] += ves_clock_sec() - union_started;
    } else {
        AsmFlattenStats ps;
        double tile_started = ves_clock_sec();
        /* a near-flat tile (the normal cone) often certifies as its own projection, under the tighter
         * band the projected flatten demands, the chart certificate and the contact walk */
        if (t->projected_first && !af_expired() &&
            AsmFlatten_chart_projected(arena, lx, pv, lf, count, t->band, luv, &ps) == 0) { ok = 1; t->tiles_projected++; }
        else {
            int skip = af_skip_metric, in_tile = af_in_tile; af_skip_metric = t->light; af_in_tile = 1;
            ok = !af_expired() && AsmFlatten_chart_certified(arena, lx, pv, lf, count, t->band, t->max_iters, luv, &ps) == 0;
            af_skip_metric = skip; af_in_tile = in_tile;
        }
        af_prof[AF_PROF_TILE_COUNT] += 1;
        af_prof[AF_PROF_TILE_SECONDS] += ves_clock_sec() - tile_started;
    }
    if (ok && t->cuv) for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        size_t v = (size_t)lf[3*i + (size_t)c];
        t->cuv[6*(size_t)list[i] + 2*(size_t)c] = luv[2*v]; t->cuv[6*(size_t)list[i] + 2*(size_t)c + 1] = luv[2*v+1];
    }
    Arena_restore(arena, mark);
    *area_out = area;
    return ok;
}

/* A star union (ASM_TILE_CUT_STAR): the faces list[start[g] .. start[g+1]) of ngroups >= 2 certified groups, group 0
 * the anchor. Each member is rigidly aligned onto the anchor's map over their shared vertices (2-D Kabsch, as the
 * pairwise warm union aligns its second group), every shared vertex averaged over the groups that hold it, and the
 * union is seeded, stitched and refined exactly as af_tile_flatten's warm branch. A member sharing fewer than two
 * vertices with the anchor fails the attempt. A certified map is written to t->cuv for the faces. */
static int af_tile_flatten_star(Arena_T arena, AfTiles *t, const int32_t *list, const size_t *start, size_t ngroups,
                                double *area_out)
{
    size_t count = start[ngroups];
    Arena_Mark mark = Arena_save(arena);
    size_t pv = 0;
    for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        int32_t v = t->faces[3*(size_t)list[i] + (size_t)c];
        if (t->vmap[v] < 0) t->vmap[v] = (int32_t)pv++;
    }
    int32_t *lf = ARENA_ALLOC(arena, (count ? count : 1) * 3 * sizeof *lf);
    float *lx = ARENA_ALLOC(arena, (pv ? pv : 1) * 3 * sizeof *lx), *luv = ARENA_ALLOC(arena, (pv ? pv : 1) * 2 * sizeof *luv);
    double area = 0.0;
    for (size_t i = 0; i < count; i++) {
        const int32_t *tri = t->faces + 3*(size_t)list[i];
        for (int c = 0; c < 3; c++) {
            int32_t v = tri[c]; lf[3*i + (size_t)c] = t->vmap[v];
            memcpy(lx + 3*(size_t)t->vmap[v], t->xyz + 3*(size_t)v, 3 * sizeof(float));
        }
        area += af_face_area3(t->xyz, tri);
    }
    for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) t->vmap[t->faces[3*(size_t)list[i] + (size_t)c]] = -1;
    int ok = 0;
    double union_started = 0.0;   /* step profile: set once the union is attempted */
    if (ngroups < 2 || !t->cuv || !pv) goto done;
    {
        size_t largest = 0;
        for (size_t g = 0; g < ngroups; g++) if (start[g+1] - start[g] > largest) largest = start[g+1] - start[g];
        union_started = ves_clock_sec();
        af_prof[AF_PROF_UNION_FACES] += (double)count; af_prof[AF_PROF_UNION_SMALL_FACES] += (double)(count - largest);
    }
    {
        double *ua = ARENA_ALLOC(arena, 2 * pv * sizeof *ua), *ub = ARENA_ALLOC(arena, 2 * pv * sizeof *ub);
        double *sum = ARENA_CALLOC(arena, 2 * pv, sizeof *sum), *corner = ARENA_ALLOC(arena, 6 * count * sizeof *corner);
        uint8_t *ha = ARENA_CALLOC(arena, pv, 1), *hb = ARENA_ALLOC(arena, pv);
        size_t *cnt = ARENA_CALLOC(arena, pv, sizeof *cnt);
        for (size_t i = start[0]; i < start[1]; i++) for (int c = 0; c < 3; c++) {
            size_t v = (size_t)lf[3*i + (size_t)c];
            const float *src = t->cuv + 6*(size_t)list[i] + 2*(size_t)c;
            corner[6*i + 2*(size_t)c] = src[0]; corner[6*i + 2*(size_t)c + 1] = src[1];
            if (ha[v]) continue;
            ha[v] = 1; ua[2*v] = src[0]; ua[2*v+1] = src[1];
            sum[2*v] += src[0]; sum[2*v+1] += src[1]; cnt[v]++;
        }
        for (size_t g = 1; g < ngroups; g++) {
            memset(hb, 0, pv);
            for (size_t i = start[g]; i < start[g+1]; i++) for (int c = 0; c < 3; c++) {
                size_t v = (size_t)lf[3*i + (size_t)c];
                if (hb[v]) continue;
                hb[v] = 1;
                ub[2*v] = t->cuv[6*(size_t)list[i] + 2*(size_t)c]; ub[2*v+1] = t->cuv[6*(size_t)list[i] + 2*(size_t)c + 1];
            }
            double ca[2] = {0, 0}, cb[2] = {0, 0}; size_t shared = 0;
            for (size_t v = 0; v < pv; v++) if (ha[v] && hb[v]) {
                ca[0] += ua[2*v]; ca[1] += ua[2*v+1]; cb[0] += ub[2*v]; cb[1] += ub[2*v+1]; shared++;
            }
            if (shared < 2) goto done;
            ca[0] /= (double)shared; ca[1] /= (double)shared; cb[0] /= (double)shared; cb[1] /= (double)shared;
            double sxx = 0, sxy = 0;
            for (size_t v = 0; v < pv; v++) if (ha[v] && hb[v]) {
                double px = ub[2*v] - cb[0], py = ub[2*v+1] - cb[1], qx = ua[2*v] - ca[0], qy = ua[2*v+1] - ca[1];
                sxx += px*qx + py*qy; sxy += px*qy - py*qx;
            }
            double theta = atan2(sxy, sxx), co = cos(theta), si = sin(theta);
            for (size_t i = start[g]; i < start[g+1]; i++) for (int c = 0; c < 3; c++) {
                const float *src = t->cuv + 6*(size_t)list[i] + 2*(size_t)c;
                double px = src[0] - cb[0], py = src[1] - cb[1];
                corner[6*i + 2*(size_t)c] = ca[0] + co*px - si*py; corner[6*i + 2*(size_t)c + 1] = ca[1] + si*px + co*py;
            }
            for (size_t v = 0; v < pv; v++) if (hb[v]) {
                double px = ub[2*v] - cb[0], py = ub[2*v+1] - cb[1];
                sum[2*v] += ca[0] + co*px - si*py; sum[2*v+1] += ca[1] + si*px + co*py; cnt[v]++;
            }
        }
        double *avg = ARENA_ALLOC(arena, 2 * pv * sizeof *avg);
        for (size_t v = 0; v < pv; v++) {
            if (!cnt[v]) goto done;
            avg[2*v] = sum[2*v] / (double)cnt[v]; avg[2*v+1] = sum[2*v+1] / (double)cnt[v];
        }
        if (t->average_first && UvGuard_mesh(avg, lf, count) && af_map_accept(arena, lx, pv, lf, count, avg, luv)) {
            t->average_accepted++; ok = 1;
        } else if (t->local_first && af_flatten_local(arena, lx, pv, lf, count, avg, t->warm_iters, luv) == 0) {
            t->local_unions++; ok = 1;
        } else if (t->local_arap && af_tile_local_star(arena, t, lx, pv, lf, count, avg, start, ngroups, cnt, luv)) {
            ok = 1;
        } else {
            double *seed = ARENA_ALLOC(arena, 2 * pv * sizeof *seed);
            int stitched = af_union_stitch(arena, lx, pv, lf, count, corner, avg, seed) == 0 && UvGuard_mesh(seed, lf, count);
            if (stitched) t->warm_seeded++;
            else if (UvGuard_mesh(avg, lf, count)) { memcpy(seed, avg, 2 * pv * sizeof *seed); t->warm_averaged++; stitched = 1; }
            else t->warm_folded++;
            if (stitched && t->stitch_first && af_map_accept(arena, lx, pv, lf, count, seed, luv)) { ok = 1; t->stitch_accepted++; }
            else ok = stitched && af_flatten_warm(arena, lx, pv, lf, count, seed, t->warm_iters, luv) == 0;
        }
    }
    if (ok) for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        size_t v = (size_t)lf[3*i + (size_t)c];
        t->cuv[6*(size_t)list[i] + 2*(size_t)c] = luv[2*v]; t->cuv[6*(size_t)list[i] + 2*(size_t)c + 1] = luv[2*v+1];
    }
done:
    if (union_started > 0.0) af_prof[AF_PROF_UNION_SECONDS] += ves_clock_sec() - union_started;
    Arena_restore(arena, mark);
    *area_out = area;
    return ok;
}

/* Certify one tile (its faces in list[count]); halve and recurse when it fails. A certified tile
 * becomes a regrow group. */
static void af_tile_certify(Arena_T arena, AfTiles *t, int32_t *list, size_t count, AsmTileProbe *out)
{
    if (!count) return;
    double area = 0.0;
    if (af_tile_flatten(arena, t, list, count, 0, &area)) {
        out->certified_tiles++; out->certified_faces += count; out->certified_area += area;
        for (size_t i = 0; i < count; i++) t->group[list[i]] = t->groups;
        t->groups++;
        return;
    }
    if (count <= t->min_faces || af_expired()) { out->failed_tiles++; return; }
    /* halve: two BFS fronts from two mutually far faces of the tile */
    for (size_t i = 0; i < count; i++) t->in_tile[list[i]] = 1;
    int32_t a = af_tile_bfs(t, list, count, list[0], t->dist_a);
    int32_t b = af_tile_bfs(t, list, count, a, t->dist_a);
    af_tile_bfs(t, list, count, b, t->dist_b);
    size_t na = 0;
    for (size_t i = 0; i < count; i++) {
        int32_t f = list[i];
        int near_a = t->dist_a[f] >= 0 && (t->dist_b[f] < 0 || t->dist_a[f] <= t->dist_b[f]);
        if (near_a) { int32_t tmp = list[na]; list[na] = f; list[i] = tmp; na++; }
    }
    for (size_t i = 0; i < count; i++) t->in_tile[list[i]] = 0;
    if (!na || na == count) { out->failed_tiles++; return; }   /* disconnected or degenerate: give up */
    out->splits++;
    af_tile_certify(arena, t, list, na, out);
    af_tile_certify(arena, t, list + na, count - na, out);
}

static int32_t af_group_find(int32_t *parent, int32_t g)
{
    while (parent[g] != g) { parent[g] = parent[parent[g]]; g = parent[g]; }
    return g;
}

static int af_key_order(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y);
}

typedef struct AfGroupPair { int32_t a, b; size_t shared; } AfGroupPair;

static int af_pair_order(const void *a, const void *b)
{
    const AfGroupPair *x = a, *y = b;
    if (x->shared != y->shared) return x->shared < y->shared ? 1 : -1;
    if (x->a != y->a) return x->a < y->a ? -1 : 1;
    return (x->b > y->b) - (x->b < y->b);
}

/* open-addressing set of refused group pairs (capacity a power of two, empty slots UINT64_MAX) */
static int af_refused_has(const uint64_t *set, size_t cap, uint64_t key)
{
    for (size_t i = (size_t)(key * 0x9E3779B97F4A7C15ull) & (cap - 1);; i = (i + 1) & (cap - 1)) {
        if (set[i] == key) return 1;
        if (set[i] == UINT64_MAX) return 0;
    }
}

static void af_refused_add(uint64_t *set, size_t cap, uint64_t key)
{
    size_t i = (size_t)(key * 0x9E3779B97F4A7C15ull) & (cap - 1);
    while (set[i] != UINT64_MAX && set[i] != key) i = (i + 1) & (cap - 1);
    set[i] = key;
}

/* Regrow (diagnostic): Boruvka rounds over the certified tiles. Each round pairs the groups by their
 * longest shared boundary as a matching (one attempt per group), so a round flattens every face at
 * most once; a pair whose union fails the chart certificate is not tried again. Summarizes the
 * pieces left: count, largest area, area in pieces of at least 1,000 and 10,000 vox^2. */
static void af_tile_regrow(Arena_T arena, AfTiles *t, size_t nf, AsmTileProbe *out)
{
    double started = ves_clock_sec();
    Arena_Mark mark = Arena_save(arena);
    size_t ng = (size_t)t->groups;
    int32_t *parent = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *parent);
    for (size_t g = 0; g < ng; g++) parent[g] = (int32_t)g;
    size_t cap = 64;
    while (cap < 8 * ng + 64) cap <<= 1;
    uint64_t *refused = ARENA_ALLOC(arena, cap * sizeof *refused);
    for (size_t i = 0; i < cap; i++) refused[i] = UINT64_MAX;
    size_t n_refused = 0;
    uint64_t *key = ARENA_ALLOC(arena, (3 * nf + 1) * sizeof *key);
    AfGroupPair *pair = ARENA_ALLOC(arena, (3 * nf + 1) * sizeof *pair);
    int32_t *gfirst = ARENA_ALLOC(arena, (ng + 1) * sizeof *gfirst), *gat = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *gat);
    int32_t *gface = ARENA_ALLOC(arena, (nf ? nf : 1) * sizeof *gface), *ulist = ARENA_ALLOC(arena, (nf ? nf : 1) * sizeof *ulist);
    uint8_t *matched = ARENA_ALLOC(arena, ng ? ng : 1);
    /* star unions (t->star): each group's role (-1 unused, -2 anchor, else its anchor), member count and list */
    int32_t *role = NULL, *head = NULL, *tail = NULL, *link = NULL; size_t *nmem = NULL, start[ASM_TILE_CUT_STAR_MAX + 2];
    if (t->star && t->cuv) {
        role = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *role); head = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *head);
        tail = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *tail); link = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *link);
        nmem = ARENA_ALLOC(arena, (ng ? ng : 1) * sizeof *nmem);
    }
    for (int round = 0; ng > 1 && round < 256 && !af_expired(); round++) {
        for (size_t f = 0; f < nf; f++) if (t->group[f] >= 0) t->group[f] = af_group_find(parent, t->group[f]);
        memset(gfirst, 0, (ng + 1) * sizeof *gfirst);
        for (size_t f = 0; f < nf; f++) if (t->group[f] >= 0) gfirst[t->group[f] + 1]++;
        for (size_t g = 0; g < ng; g++) gfirst[g + 1] += gfirst[g];
        for (size_t g = 0; g < ng; g++) gat[g] = gfirst[g];
        for (size_t f = 0; f < nf; f++) if (t->group[f] >= 0) gface[gat[t->group[f]]++] = (int32_t)f;
        size_t nk = 0;
        for (size_t f = 0; f < nf; f++) {
            int32_t g = t->group[f];
            if (g < 0) continue;
            for (int32_t k = t->first[f]; k < t->first[f + 1]; k++) {
                int32_t h = t->adj[k];
                if ((size_t)h <= f) continue;
                int32_t gh = t->group[h];
                if (gh < 0 || gh == g) continue;
                int32_t a = g < gh ? g : gh, b = g < gh ? gh : g;
                key[nk++] = (uint64_t)(uint32_t)a << 32 | (uint64_t)(uint32_t)b;
            }
        }
        qsort(key, nk, sizeof *key, af_key_order);
        size_t np = 0;
        for (size_t i = 0; i < nk;) {
            size_t j = i;
            while (j < nk && key[j] == key[i]) j++;
            if (!af_refused_has(refused, cap, key[i])) {
                pair[np].a = (int32_t)(key[i] >> 32); pair[np].b = (int32_t)(key[i] & 0xffffffffu); pair[np].shared = j - i; np++;
            }
            i = j;
        }
        if (!np) break;
        qsort(pair, np, sizeof *pair, af_pair_order);
        memset(matched, 0, ng);
        size_t attempts = 0;
        if (role) {
            /* stars: in pair order an unused pair starts a star on its larger group, and a pair meeting an anchor adds
             * its other, unused group as a member (members never anchor), in the order they joined */
            for (size_t g = 0; g < ng; g++) { role[g] = -1; head[g] = tail[g] = link[g] = -1; nmem[g] = 0; }
            for (size_t i = 0; i < np; i++) {
                int32_t a = pair[i].a, b = pair[i].b, anchor = -1, member = -1;
                if (role[a] == -1 && role[b] == -1) {
                    size_t na = (size_t)(gfirst[a + 1] - gfirst[a]), nb = (size_t)(gfirst[b + 1] - gfirst[b]);
                    anchor = na >= nb ? a : b; member = anchor == a ? b : a; role[anchor] = -2;
                } else if (role[a] == -2 && role[b] == -1) { anchor = a; member = b; }
                else if (role[b] == -2 && role[a] == -1) { anchor = b; member = a; }
                if (anchor < 0 || nmem[anchor] >= ASM_TILE_CUT_STAR_MAX) continue;
                role[member] = anchor; nmem[anchor]++;
                if (tail[anchor] < 0) head[anchor] = member; else link[tail[anchor]] = member;
                tail[anchor] = member;
            }
            for (size_t g = 0; g < ng && !af_expired(); g++) {
                if (role[g] != -2) continue;
                int32_t anchor = (int32_t)g, strongest = head[g];
                size_t na = (size_t)(gfirst[anchor + 1] - gfirst[anchor]), at = na, k = 1;
                memcpy(ulist, gface + gfirst[anchor], na * sizeof *ulist);
                start[0] = 0; start[1] = na;
                for (int32_t m = head[g]; m >= 0; m = link[m]) {
                    size_t nm = (size_t)(gfirst[m + 1] - gfirst[m]);
                    memcpy(ulist + at, gface + gfirst[m], nm * sizeof *ulist); at += nm; start[++k] = at;
                }
                attempts++;
                double area = 0.0;
                if (k > 2) {   /* two members or more: one star union */
                    out->union_attempts++; t->star_attempts++;
                    if (af_tile_flatten_star(arena, t, ulist, start, k, &area)) {
                        t->star_accepted++;
                        for (int32_t m = head[g]; m >= 0; m = link[m]) { parent[m] = anchor; t->star_members++; }
                        continue;
                    }
                    out->union_refused++;
                }
                /* one member, or a refused star: the anchor with its strongest member, pairwise */
                size_t n1 = (size_t)(gfirst[strongest + 1] - gfirst[strongest]);
                memcpy(ulist + na, gface + gfirst[strongest], n1 * sizeof *ulist);
                out->union_attempts++;
                if (af_tile_flatten(arena, t, ulist, na + n1, na, &area)) parent[strongest] = anchor;
                else {
                    out->union_refused++;
                    int32_t lo = anchor < strongest ? anchor : strongest, hi = anchor < strongest ? strongest : anchor;
                    if (2 * (n_refused + 1) < cap) {
                        af_refused_add(refused, cap, (uint64_t)(uint32_t)lo << 32 | (uint64_t)(uint32_t)hi); n_refused++;
                    }
                }
            }
        }
        for (size_t i = 0; !role && i < np && !af_expired(); i++) {
            int32_t a = pair[i].a, b = pair[i].b;
            if (matched[a] || matched[b]) continue;
            matched[a] = matched[b] = 1; attempts++;
            size_t na = (size_t)(gfirst[a + 1] - gfirst[a]), nb = (size_t)(gfirst[b + 1] - gfirst[b]);
            memcpy(ulist, gface + gfirst[a], na * sizeof *ulist);
            memcpy(ulist + na, gface + gfirst[b], nb * sizeof *ulist);
            double area = 0.0;
            out->union_attempts++;
            if (af_tile_flatten(arena, t, ulist, na + nb, t->cuv ? na : 0, &area)) parent[b] = a;
            else {
                out->union_refused++;
                if (2 * (n_refused + 1) < cap) {
                    af_refused_add(refused, cap, (uint64_t)(uint32_t)a << 32 | (uint64_t)(uint32_t)b); n_refused++;
                }
            }
        }
        out->rounds++;
        if (!attempts) break;
    }
    for (size_t f = 0; f < nf; f++) if (t->group[f] >= 0) t->group[f] = af_group_find(parent, t->group[f]);
    double *garea = ARENA_CALLOC(arena, ng ? ng : 1, sizeof *garea);
    for (size_t f = 0; f < nf; f++) if (t->group[f] >= 0) garea[t->group[f]] += af_face_area3(t->xyz, t->faces + 3*f);
    for (size_t g = 0; g < ng; g++) {
        if (!(garea[g] > 0.0)) continue;
        out->pieces++;
        if (garea[g] > out->largest_area) out->largest_area = garea[g];
        if (garea[g] >= 1000.0) out->area_1k += garea[g];
        if (garea[g] >= 10000.0) out->area_10k += garea[g];
    }
    out->regrow_seconds = ves_clock_sec() - started;
    Arena_restore(arena, mark);
}

/* The tile cut's core, shared by the probe and AsmFlatten_tile_cut: tiles, their certification and the
 * optional regrow. The state (t->group, t->cuv) stays in the arena for the caller, which restores it. */
/* seed (optional): seed_group[nf] >= 0 marks a face of a group certified beforehand (ids 0..seed_groups-1, its
 * map per corner in seed_cuv), which is not tiled; regrow then merges the tiles with these groups as with any
 * other (the excise cut's remainders, so its excised region can rejoin them). */
static int af_tile_run(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                       double band, int max_iters, size_t tile_faces, size_t min_faces, double cone_cos,
                       int regrow, int light, int warm_iters, int local_first, int projected_first, int stitch_first,
                       int average_first, int band_steps, const int32_t *seed_group, const float *seed_cuv, size_t seed_groups,
                       AfTiles *tt, AsmTileProbe *out)
{
    memset(out, 0, sizeof *out);
    if (!nf || !nv || !tile_faces) return -1;
    double started = ves_clock_sec();
    int band_cap_before = af_band_cap;
    af_band_cap = band_steps > 0 ? band_steps : 0;
    AfTiles t; memset(&t, 0, sizeof t);
    t.xyz = xyz; t.faces = faces; t.nv = nv; t.band = band; t.max_iters = max_iters; t.min_faces = min_faces ? min_faces : 1;
    t.light = light; t.warm_iters = warm_iters > 0 ? warm_iters : max_iters; t.local_first = local_first;
    t.projected_first = projected_first; t.stitch_first = stitch_first; t.average_first = average_first;
    t.star = af_tile_star;
    t.local_arap = af_tile_local_arap;
    int32_t *first = NULL, *adj = NULL; af_face_adjacency(arena, faces, nf, &first, &adj); t.first = first; t.adj = adj;
    t.vmap = ARENA_ALLOC(arena, nv * sizeof *t.vmap); for (size_t v = 0; v < nv; v++) t.vmap[v] = -1;
    t.dist_a = ARENA_ALLOC(arena, nf * sizeof *t.dist_a); t.dist_b = ARENA_ALLOC(arena, nf * sizeof *t.dist_b);
    t.queue = ARENA_ALLOC(arena, nf * sizeof *t.queue); t.in_tile = ARENA_CALLOC(arena, nf, 1);
    t.group = ARENA_ALLOC(arena, nf * sizeof *t.group);
    for (size_t f = 0; f < nf; f++) t.group[f] = -1;
    if (regrow == 2) t.cuv = ARENA_CALLOC(arena, 6 * nf, sizeof *t.cuv);   /* warm unions keep every group's map */
    if (seed_group && seed_groups && t.cuv) {
        for (size_t f = 0; f < nf; f++) if (seed_group[f] >= 0) {
            t.group[f] = seed_group[f]; memcpy(t.cuv + 6*f, seed_cuv + 6*f, 6 * sizeof *t.cuv);
        }
        t.groups = (int32_t)seed_groups;
    }
    /* unit face normals (zero for degenerate faces, which join any tile) */
    float *normal = ARENA_ALLOC(arena, 3 * nf * sizeof *normal);
    for (size_t f = 0; f < nf; f++) {
        const float *a = xyz + 3*(size_t)faces[3*f], *b = xyz + 3*(size_t)faces[3*f+1], *c = xyz + 3*(size_t)faces[3*f+2];
        double u[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] }, v[3] = { c[0]-a[0], c[1]-a[1], c[2]-a[2] };
        double n[3] = { u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0] };
        double len = sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        for (int k = 0; k < 3; k++) normal[3*f + (size_t)k] = len > 0 ? (float)(n[k] / len) : 0.0f;
        out->area += 0.5 * len;
    }
    /* greedy region growing in face order */
    int32_t *tile = ARENA_ALLOC(arena, nf * sizeof *tile);
    for (size_t f = 0; f < nf; f++) tile[f] = t.group[f] >= 0 ? -2 : -1;   /* -2: a seeded face, never tiled */
    int32_t *queue = ARENA_ALLOC(arena, nf * sizeof *queue);
    size_t tiles = 0;
    for (size_t s = 0; s < nf; s++) {
        if (tile[s] != -1) continue;
        int32_t id = (int32_t)tiles++;
        size_t head = 0, tail = 0, count = 1;
        tile[s] = id; queue[tail++] = (int32_t)s;
        const float *ns = normal + 3*s;
        while (head < tail && count < tile_faces) {
            int32_t f = queue[head++];
            for (int32_t k = first[f]; k < first[f + 1] && count < tile_faces; k++) {
                int32_t g = adj[k];
                if (tile[g] != -1) continue;
                const float *ng = normal + 3*(size_t)g;
                double dot = (double)ns[0]*ng[0] + (double)ns[1]*ng[1] + (double)ns[2]*ng[2];
                int degenerate = ng[0] == 0.0f && ng[1] == 0.0f && ng[2] == 0.0f;
                if (!degenerate && (ns[0] != 0.0f || ns[1] != 0.0f || ns[2] != 0.0f) && dot < cone_cos) continue;
                tile[g] = id; queue[tail++] = g; count++;
            }
        }
    }
    out->tiles = tiles;
    /* faces grouped by tile (counting sort), then each tile certified */
    int32_t *tfirst = ARENA_CALLOC(arena, tiles + 1, sizeof *tfirst);
    for (size_t f = 0; f < nf; f++) if (tile[f] >= 0) tfirst[tile[f] + 1]++;
    for (size_t k = 0; k < tiles; k++) tfirst[k + 1] += tfirst[k];
    int32_t *order = ARENA_ALLOC(arena, nf * sizeof *order), *at = ARENA_ALLOC(arena, (tiles ? tiles : 1) * sizeof *at);
    for (size_t k = 0; k < tiles; k++) at[k] = tfirst[k];
    for (size_t f = 0; f < nf; f++) if (tile[f] >= 0) order[at[tile[f]]++] = (int32_t)f;
    for (size_t k = 0; k < tiles && !af_expired(); k++)
        af_tile_certify(arena, &t, order + tfirst[k], (size_t)(tfirst[k + 1] - tfirst[k]), out);
    out->tile_seconds = ves_clock_sec() - started;
    if (regrow) af_tile_regrow(arena, &t, nf, out);
    out->warm_seeded = t.warm_seeded; out->warm_averaged = t.warm_averaged; out->warm_folded = t.warm_folded;
    out->local_unions = t.local_unions;
    out->tiles_projected = t.tiles_projected;
    out->stitch_accepted = t.stitch_accepted;
    out->average_accepted = t.average_accepted;
    out->star_attempts = t.star_attempts; out->star_accepted = t.star_accepted; out->star_members = t.star_members;
    out->seconds = ves_clock_sec() - started;
    af_band_cap = band_cap_before;
    *tt = t;
    return t.groups > 0 ? 0 : -1;
}

int AsmFlatten_tile_probe(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                          double band, int max_iters, size_t tile_faces, size_t min_faces, double cone_cos,
                          int regrow, AsmTileProbe *out)
{
    /* diagnostic sweep switches: VES_TILE_LIGHT=1, VES_TILE_WARM_ITERS=<n> (default the chart's max_iters) */
    const char *e = getenv("VES_TILE_LIGHT"); int light = e && *e == '1';
    e = getenv("VES_TILE_WARM_ITERS"); long w = e && *e ? strtol(e, NULL, 10) : 0;
    e = getenv("VES_TILE_LOCAL_FIRST"); int local_first = e && *e == '1';
    e = getenv("VES_TILE_PROJECTED_FIRST"); int projected_first = e && *e ? *e == '1' : ASM_TILE_CUT_PROJECTED_FIRST;
    e = getenv("VES_TILE_STITCH_FIRST"); int stitch_first = e && *e ? *e == '1' : ASM_TILE_CUT_STITCH_FIRST;
    e = getenv("VES_TILE_AVERAGE_FIRST"); int average_first = e && *e ? *e == '1' : ASM_TILE_CUT_AVERAGE_FIRST;
    e = getenv("VES_TILE_BAND_STEPS"); long bs = e && *e ? strtol(e, NULL, 10) : ASM_TILE_CUT_BAND_STEPS;
    Arena_Mark mark = Arena_save(arena);
    AfTiles t;
    int rc = af_tile_run(arena, xyz, nv, faces, nf, band, max_iters, tile_faces, min_faces, cone_cos, regrow, light,
                         w > 0 && w < 1000 ? (int)w : max_iters, local_first, projected_first, stitch_first, average_first,
                         bs > 0 && bs < 100000 ? (int)bs : 0, NULL, NULL, 0, &t, out);
    Arena_restore(arena, mark);
    return rc;
}

static int af_piece_order(const void *a, const void *b)
{
    const double *x = a, *y = b;   /* (area, group) pairs: the largest first, then the lowest group */
    if (x[0] != y[0]) return x[0] < y[0] ? 1 : -1;
    return (x[1] > y[1]) - (x[1] < y[1]);
}

typedef struct AfIncidence { int32_t piece, vertex, face; } AfIncidence;

static int af_incidence_order(const void *a, const void *b)
{
    const AfIncidence *x = a, *y = b;
    if (x->piece != y->piece) return x->piece < y->piece ? -1 : 1;
    if (x->vertex != y->vertex) return x->vertex < y->vertex ? -1 : 1;
    return (x->face > y->face) - (x->face < y->face);
}

static int32_t af_fan_find(int32_t *parent, int32_t i)
{
    while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
    return i;
}

/* A piece must have clean boundary loops (the continuity stage refuses a boundary through one vertex twice):
 * at every vertex where a piece's faces form more than one edge-connected fan, the largest fan stays and the
 * others' faces leave the piece (piece -1, the remainder), until no piece is pinched. Returns faces removed. */
static size_t af_split_pinches(Arena_T arena, const int32_t *faces, size_t nf, int32_t *piece)
{
    size_t removed = 0;
    for (int pass = 0; pass < 8; pass++) {
        Arena_Mark mark = Arena_save(arena);
        size_t n = 0;
        for (size_t f = 0; f < nf; f++) n += piece[f] >= 0 ? 3 : 0;
        AfIncidence *inc = ARENA_ALLOC(arena, (n ? n : 1) * sizeof *inc);
        n = 0;
        for (size_t f = 0; f < nf; f++) if (piece[f] >= 0)
            for (int c = 0; c < 3; c++) inc[n++] = (AfIncidence){ piece[f], faces[3*f + (size_t)c], (int32_t)f };
        qsort(inc, n, sizeof *inc, af_incidence_order);
        int32_t *parent = ARENA_ALLOC(arena, 64 * sizeof *parent), *count = ARENA_ALLOC(arena, 64 * sizeof *count);
        size_t changed = 0;
        for (size_t i = 0; i < n;) {
            size_t j = i;
            while (j < n && inc[j].piece == inc[i].piece && inc[j].vertex == inc[i].vertex) j++;
            size_t m = j - i;
            if (m >= 2 && m <= 64) {
                for (size_t a = 0; a < m; a++) { parent[a] = (int32_t)a; count[a] = 0; }
                int32_t v = inc[i].vertex;
                for (size_t a = 0; a < m; a++) for (size_t b = a + 1; b < m; b++) {
                    /* two faces round v share an edge through v when they share another vertex */
                    const int32_t *fa = faces + 3*(size_t)inc[i + a].face, *fb = faces + 3*(size_t)inc[i + b].face;
                    int shared = 0;
                    for (int x = 0; x < 3 && !shared; x++) if (fa[x] != v) for (int y = 0; y < 3; y++) if (fb[y] == fa[x]) { shared = 1; break; }
                    if (shared) parent[af_fan_find(parent, (int32_t)a)] = af_fan_find(parent, (int32_t)b);
                }
                size_t fans = 0; int32_t best = -1;
                for (size_t a = 0; a < m; a++) count[af_fan_find(parent, (int32_t)a)]++;
                for (size_t a = 0; a < m; a++) if (parent[a] == (int32_t)a) { fans++; if (best < 0 || count[a] > count[best]) best = (int32_t)a; }
                if (fans > 1)
                    for (size_t a = 0; a < m; a++) if (af_fan_find(parent, (int32_t)a) != best && piece[inc[i + a].face] >= 0) {
                        piece[inc[i + a].face] = -1; changed++;
                    }
            }
            i = j;
        }
        Arena_restore(arena, mark);
        removed += changed;
        if (!changed) break;
    }
    return removed;
}


static int af_tile_stitch_first = ASM_TILE_CUT_STITCH_FIRST, af_tile_average_first = ASM_TILE_CUT_AVERAGE_FIRST;
static int af_tile_band = ASM_TILE_CUT_BAND_STEPS;
static int af_tile_polish_on = ASM_TILE_CUT_POLISH;

void AsmFlatten_tile_polish(int on)
{
    af_tile_polish_on = on != 0;
}

/* One kept tile-cut piece relaxed from its own certified map (per corner; one value per vertex inside the piece):
 * af_flatten_warm, the result kept only when it certifies (orientation, chart certificate, contacts). */
static int af_tile_polish(Arena_T arena, AfTiles *t, const int32_t *list, size_t count)
{
    Arena_Mark mark = Arena_save(arena);
    size_t pv = 0;
    for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        int32_t v = t->faces[3*(size_t)list[i] + (size_t)c];
        if (t->vmap[v] < 0) t->vmap[v] = (int32_t)pv++;
    }
    int32_t *lf = ARENA_ALLOC(arena, count * 3 * sizeof *lf);
    float *lx = ARENA_ALLOC(arena, (pv ? pv : 1) * 3 * sizeof *lx), *luv = ARENA_ALLOC(arena, (pv ? pv : 1) * 2 * sizeof *luv);
    double *seed = ARENA_ALLOC(arena, (pv ? pv : 1) * 2 * sizeof *seed);
    for (size_t i = 0; i < count; i++) {
        const int32_t *tri = t->faces + 3*(size_t)list[i];
        for (int c = 0; c < 3; c++) {
            size_t l = (size_t)t->vmap[tri[c]]; lf[3*i + (size_t)c] = (int32_t)l;
            memcpy(lx + 3*l, t->xyz + 3*(size_t)tri[c], 3 * sizeof(float));
            seed[2*l] = t->cuv[6*(size_t)list[i] + 2*(size_t)c]; seed[2*l+1] = t->cuv[6*(size_t)list[i] + 2*(size_t)c + 1];
        }
    }
    for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) t->vmap[t->faces[3*(size_t)list[i] + (size_t)c]] = -1;
    int ok = UvGuard_mesh(seed, lf, count) && af_flatten_warm(arena, lx, pv, lf, count, seed, t->warm_iters, luv) == 0;
    if (ok) for (size_t i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        size_t l = (size_t)lf[3*i + (size_t)c];
        t->cuv[6*(size_t)list[i] + 2*(size_t)c] = luv[2*l]; t->cuv[6*(size_t)list[i] + 2*(size_t)c + 1] = luv[2*l+1];
    }
    Arena_restore(arena, mark);
    return ok;
}

void AsmFlatten_tile_unions(int stitch_first, int average_first)
{
    af_tile_stitch_first = stitch_first != 0; af_tile_average_first = average_first != 0;
}

void AsmFlatten_tile_band_steps(int steps)
{
    af_tile_band = steps > 0 ? steps : 0;
}

void AsmFlatten_band_first(int on)
{
    af_band_first = on != 0;
}

void AsmFlatten_band_stall(int steps)
{
    af_band_stall = steps > 0 ? steps : 0;
}

void AsmFlatten_tile_star(int on)
{
    af_tile_star = on != 0;
}

void AsmFlatten_tile_local_arap(int on)
{
    af_tile_local_arap = on > 0 ? on : 0;          /* a level: 1 = v1, 2 = v2 (af_flatten_warm_local) */
}

int AsmFlatten_tile_cut(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                        double band, int max_iters, double min_piece_area,
                        int32_t *piece, float *corner_uv, size_t *n_pieces, AsmTileProbe *st)
{
    *n_pieces = 0;
    for (size_t f = 0; f < nf; f++) piece[f] = -1;
    Arena_Mark mark = Arena_save(arena);
    AfTiles t;
    int rc = af_tile_run(arena, xyz, nv, faces, nf, band, max_iters, ASM_TILE_CUT_TILE_FACES, ASM_TILE_CUT_MIN_FACES,
                         cos(ASM_TILE_CUT_CONE_DEG * AF_PI / 180.0), 2, ASM_TILE_CUT_LIGHT, ASM_TILE_CUT_WARM_ITERS,
                         ASM_TILE_CUT_LOCAL_FIRST, ASM_TILE_CUT_PROJECTED_FIRST, af_tile_stitch_first,
                         af_tile_average_first, af_tile_band, NULL, NULL, 0, &t, st);
    if (rc == 0 && t.groups > 0) {
        size_t ng = (size_t)t.groups;
        st->pinch_faces = af_split_pinches(arena, faces, nf, t.group);
        if (af_tile_polish_on && t.cuv) {   /* each piece's map relaxed once (under the cut's band cap) */
            int32_t *gfirst = ARENA_CALLOC(arena, ng + 1, sizeof *gfirst), *gat = ARENA_ALLOC(arena, ng * sizeof *gat);
            int32_t *gface = ARENA_ALLOC(arena, nf * sizeof *gface);
            for (size_t f = 0; f < nf; f++) if (t.group[f] >= 0) gfirst[t.group[f] + 1]++;
            for (size_t g = 0; g < ng; g++) gfirst[g + 1] += gfirst[g];
            for (size_t g = 0; g < ng; g++) gat[g] = gfirst[g];
            for (size_t f = 0; f < nf; f++) if (t.group[f] >= 0) gface[gat[t.group[f]]++] = (int32_t)f;
            int cap = af_band_cap; af_band_cap = af_tile_band > 0 ? af_tile_band : 0;
            for (size_t g = 0; g < ng && !af_expired(); g++) {
                size_t count = (size_t)(gfirst[g + 1] - gfirst[g]);
                if (!count) continue;
                st->polish_tried++;
                st->polished += (size_t)af_tile_polish(arena, &t, gface + gfirst[g], count);
            }
            af_band_cap = cap;
        }
        double *order = ARENA_CALLOC(arena, 2 * ng, sizeof *order);
        for (size_t g = 0; g < ng; g++) order[2*g + 1] = (double)g;
        for (size_t f = 0; f < nf; f++) if (t.group[f] >= 0) order[2*(size_t)t.group[f]] += af_face_area3(xyz, faces + 3*f);
        qsort(order, ng, 2 * sizeof *order, af_piece_order);
        int32_t *rank = ARENA_ALLOC(arena, ng * sizeof *rank);
        for (size_t g = 0; g < ng; g++) rank[g] = -1;
        size_t kept = 0;
        for (size_t k = 0; k < ng; k++) {
            if (!(order[2*k] > 0.0) || order[2*k] < min_piece_area) break;
            rank[(size_t)order[2*k + 1]] = (int32_t)kept++;
        }
        for (size_t f = 0; f < nf; f++) {
            int32_t g = t.group[f];
            if (g < 0 || rank[g] < 0) continue;
            piece[f] = rank[g];
            memcpy(corner_uv + 6*f, t.cuv + 6*f, 6 * sizeof *corner_uv);
        }
        *n_pieces = kept;
    }
    Arena_restore(arena, mark);
    return *n_pieces ? 0 : -1;
}

/* Excise cut (2026-10-12): a chart whose valid map fails the chart certificate keeps that map wherever it
 * already certifies. Its strict-band failures (and ASM_EXCISE_RINGS vertex rings around them) are excised;
 * each edge-connected remainder whose restricted map carries the chart certificate is a seed group on that
 * map (no new flatten; a subset of a contact-free map is contact-free); the excised region and any remainder
 * that fails are tiled, and one regrow over the whole chart merges tiles and seeds wherever their warm union
 * certifies (v2: v1 regrew the excised tiles among themselves only, so they stayed cut off from the seeds).
 * Pieces are ranked by area as the tile cut ranks them. */
int AsmFlatten_excise_cut(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                          const float *map, double band, int max_iters, double min_piece_area,
                          int32_t *piece, float *corner_uv, size_t *n_pieces, AsmTileProbe *st)
{
    *n_pieces = 0;
    memset(st, 0, sizeof *st);
    for (size_t f = 0; f < nf; f++) piece[f] = -1;
    if (!nf || !nv || !map) return -1;
    double started = ves_clock_sec();
    Arena_Mark mark = Arena_save(arena);
    /* 1. the strict-band failures of the map, grown by vertex rings */
    uint8_t *excised = ARENA_CALLOC(arena, nf, 1), *vmark = ARENA_CALLOC(arena, nv, 1);
    size_t bad = 0;
    for (size_t f = 0; f < nf; f++) {
        AfRef r; af_reference(xyz, faces + 3*f, 1, &r);
        double corner[6];
        for (int c = 0; c < 3; c++) {
            corner[2*c] = map[2*(size_t)faces[3*f + (size_t)c]]; corner[2*c+1] = map[2*(size_t)faces[3*f + (size_t)c]+1];
        }
        const int32_t local[3] = {0, 1, 2};
        double J[4], lo, hi, det; af_jacobian(&r, corner, local, J); af_singular(J, &lo, &hi, &det);
        if (!UvGuard_positive(corner, local) || !(det > 0.0) || !AsmMetric_within25(lo, hi)) {
            excised[f] = 1; bad++;
            for (int c = 0; c < 3; c++) vmark[faces[3*f + (size_t)c]] = 1;
        }
    }
    size_t certified_faces = 0, pieces_kept = 0;
    double *area_of = NULL; int32_t *group = ARENA_ALLOC(arena, nf * sizeof *group);
    for (size_t f = 0; f < nf; f++) group[f] = -1;
    size_t groups = 0;
    if (bad && bad < nf) {
        for (int ring = 0; ring < ASM_EXCISE_RINGS; ring++) {
            for (size_t f = 0; f < nf; f++) if (!excised[f])
                for (int c = 0; c < 3; c++) if (vmark[faces[3*f + (size_t)c]]) { excised[f] = 2; break; }
            for (size_t f = 0; f < nf; f++) if (excised[f] == 2) { excised[f] = 1; for (int c = 0; c < 3; c++) vmark[faces[3*f + (size_t)c]] = 1; }
        }
        /* 2. edge-connected remainders, each certified on the map as it stands */
        int32_t *first = NULL, *adj = NULL; af_face_adjacency(arena, faces, nf, &first, &adj);
        int32_t *queue = ARENA_ALLOC(arena, nf * sizeof *queue), *list = ARENA_ALLOC(arena, 3 * nf * sizeof *list);
        int32_t *comp = ARENA_ALLOC(arena, nf * sizeof *comp);
        for (size_t f = 0; f < nf; f++) comp[f] = -1;
        for (size_t s = 0; s < nf; s++) {
            if (excised[s] || comp[s] >= 0) continue;
            size_t head = 0, tail = 0; queue[tail++] = (int32_t)s; comp[s] = (int32_t)s;
            while (head < tail) {
                int32_t f = queue[head++];
                for (int32_t k = first[f]; k < first[f + 1]; k++) {
                    int32_t g = adj[k];
                    if (excised[g] || comp[g] >= 0) continue;
                    comp[g] = (int32_t)s; queue[tail++] = g;
                }
            }
            for (size_t i = 0; i < tail; i++) memcpy(list + 3*i, faces + 3*(size_t)queue[i], 3 * sizeof *list);
            if (af_chart_certified(xyz, list, tail, map)) {
                for (size_t i = 0; i < tail; i++) {
                    size_t f = (size_t)queue[i]; group[f] = (int32_t)groups;
                    for (int c = 0; c < 3; c++) {
                        corner_uv[6*f + 2*(size_t)c] = map[2*(size_t)faces[3*f + (size_t)c]];
                        corner_uv[6*f + 2*(size_t)c + 1] = map[2*(size_t)faces[3*f + (size_t)c] + 1];
                    }
                }
                groups++; certified_faces += tail;
            } else for (size_t i = 0; i < tail; i++) excised[(size_t)queue[i]] = 1;   /* the tile cut takes it */
        }
    } else for (size_t f = 0; f < nf; f++) excised[f] = 1;   /* nothing to keep as it stands: all of it is cut */
    st->kept_as_is = groups; st->kept_faces = certified_faces;
    /* 3. the excised region (and failed remainders) tiled, and one regrow over the whole chart in which the
     *    remainders are groups already: an excised tile rejoins a remainder wherever their warm union certifies */
    size_t ne = 0;
    for (size_t f = 0; f < nf; f++) ne += excised[f] != 0;
    if (ne) {
        AfTiles t; AsmTileProbe tp;
        int rc = af_tile_run(arena, xyz, nv, faces, nf, band, max_iters, ASM_TILE_CUT_TILE_FACES, ASM_TILE_CUT_MIN_FACES,
                             cos(ASM_TILE_CUT_CONE_DEG * AF_PI / 180.0), 2, ASM_TILE_CUT_LIGHT, ASM_TILE_CUT_WARM_ITERS,
                             ASM_TILE_CUT_LOCAL_FIRST, ASM_TILE_CUT_PROJECTED_FIRST, af_tile_stitch_first,
                             af_tile_average_first, af_tile_band, group, corner_uv, groups, &t, &tp);
        if (rc == 0) {
            for (size_t f = 0; f < nf; f++) {
                group[f] = t.group[f];
                if (t.group[f] >= 0) memcpy(corner_uv + 6*f, t.cuv + 6*f, 6 * sizeof *corner_uv);
            }
            groups = (size_t)t.groups;
        }
        st->tiles = tp.tiles; st->certified_tiles = tp.certified_tiles; st->failed_tiles = tp.failed_tiles;
        st->union_attempts = tp.union_attempts; st->union_refused = tp.union_refused;
        st->tile_seconds = tp.tile_seconds; st->regrow_seconds = tp.regrow_seconds;
    }
    /* 4. no piece may pass through a vertex twice; then rank every group by area (the minimum applies to all) */
    st->pinch_faces = af_split_pinches(arena, faces, nf, group);
    if (groups) {
        area_of = ARENA_CALLOC(arena, 2 * groups, sizeof *area_of);
        for (size_t g = 0; g < groups; g++) area_of[2*g + 1] = (double)g;
        for (size_t f = 0; f < nf; f++) {
            double a = af_face_area3(xyz, faces + 3*f); st->area += a;
            if (group[f] >= 0) { area_of[2*(size_t)group[f]] += a; st->certified_area += a; st->certified_faces++; }
        }
        qsort(area_of, groups, 2 * sizeof *area_of, af_piece_order);
        int32_t *rank = ARENA_ALLOC(arena, groups * sizeof *rank);
        for (size_t g = 0; g < groups; g++) rank[g] = -1;
        for (size_t k = 0; k < groups; k++) {
            if (!(area_of[2*k] > 0.0) || area_of[2*k] < min_piece_area) break;
            rank[(size_t)area_of[2*k + 1]] = (int32_t)pieces_kept++;
        }
        for (size_t f = 0; f < nf; f++) if (group[f] >= 0) piece[f] = rank[group[f]];
        st->pieces = pieces_kept; st->largest_area = pieces_kept ? area_of[0] : 0.0;
    }
    *n_pieces = pieces_kept;
    st->seconds = ves_clock_sec() - started;
    Arena_restore(arena, mark);
    return pieces_kept ? 0 : -1;
}

int AsmFlatten_rescue_crumpled(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                               double band, int max_iters, double min_piece_area,
                               int32_t *piece, float *uv, size_t *n_pieces, AsmFlattenStats *st)
{
    AsmFlattenStats first; memset(&first, 0, sizeof first);
    int direct = af_direct;
    af_direct = 1;
    double tp = ves_clock_sec();
    size_t n = af_rescue(arena, xyz, nv, faces, nf, band, max_iters, min_piece_area, 0, NULL, 0, piece, uv, &first);
    af_lap(AF_PROF_RESCUE, tp); af_prof[AF_PROF_RESCUES] += 1;
    af_direct = direct;
    *n_pieces = n;
    if (!n) return -1;
    *st = first;
    return 0;
}

/* ---- diagnostic replay ------------------------------------------------------- */

typedef struct AfProbePairs { size_t n, a[8], b[8]; double area[8]; } AfProbePairs;

static void af_probe_pair(void *context, size_t a, size_t b, double area)
{
    AfProbePairs *pp = context;
    if (pp->n < 8) { pp->a[pp->n] = a; pp->b[pp->n] = b; pp->area[pp->n] = area; pp->n++; }
}

/* Replays AsmFlatten_chart's steps on one chart, printing the topology, the zero-area faces, a
 * face-by-face audit of the Tutte seed (sign classes, where the failing faces sit) and the final
 * outcome.  Analysis only: never used by the pipeline. */
static int af_probe_in_piece = 0;   /* diagnostic replay only */

int AsmFlatten_probe(Arena_T arena, const float *xyz, size_t nv, const int32_t *faces, size_t nf,
                     double band, int max_iters, FILE *log)
{
    Arena_Mark mark = Arena_save(arena);
    {
        /* the clean stage drops degenerate faces before flattening: probe what it flattens */
        size_t zero = 0;
        for (size_t f = 0; f < nf; f++) if (AsmFlatten_face_degenerate(xyz, faces + 3*f)) zero++;
        if (zero) {
            int32_t *rf = ARENA_ALLOC(arena, nf * 3 * sizeof(int32_t));
            int32_t *vm = ARENA_ALLOC(arena, nv * sizeof(int32_t));
            size_t rnv = 0, rnf = AsmFlatten_drop_degenerate(xyz, nv, faces, nf, rf, vm, &rnv);
            float *rx = ARENA_ALLOC(arena, (rnv ? rnv : 1) * 3 * sizeof(float));
            for (size_t i = 0; i < nv; i++) if (vm[i] >= 0) memcpy(rx + 3*(size_t)vm[i], xyz + 3*i, 3 * sizeof(float));
            fprintf(log, "probe: %zu degenerate faces dropped: nv %zu -> %zu, nf %zu -> %zu\n", zero, nv, rnv, nf, rnf);
            int r = AsmFlatten_probe(arena, rx, rnv, rf, rnf, band, max_iters, log);
            Arena_restore(arena, mark);
            return r;
        }
    }
    AfTopo topo;
    int rc = af_topology(arena, xyz, nv, faces, nf, &topo);
    fprintf(log, "probe: nv %zu nf %zu topology rc %d loops %zu outer %d\n", nv, nf, rc, topo.n_loops, topo.outer);
    if (rc != ASM_FLAT_OK) { Arena_restore(arena, mark); return rc; }
    for (size_t l = 0; l < topo.n_loops && l < 12; l++)
        fprintf(log, "  loop %zu: %zu vertices, 3-D length %.1f%s\n", l, topo.loop_len[l], topo.loop_len3d[l],
                (int32_t)l == topo.outer ? " (outer)" : "");
    {
        int32_t *pinch = ARENA_ALLOC(arena, nv * sizeof(int32_t));
        fprintf(log, "  pinch copies %zu\n", af_pinch_copies(arena, xyz, nv, &topo, pinch));
    }
    AfRef *ref = ARENA_ALLOC(arena, nf * sizeof(AfRef));
    af_reference(xyz, faces, nf, ref);
    size_t zero = 0;
    double area3d = 0.0;
    for (size_t f = 0; f < nf; f++) {
        if (af_degenerate(xyz, faces + 3*f, ref[f].area)) {
            if (zero < 6) {
                fprintf(log, "  degenerate face %zu:", f);
                for (int c = 0; c < 3; c++) {
                    int32_t v = faces[f*3 + (size_t)c];
                    fprintf(log, " v%d(%.4f,%.4f,%.4f)", v, xyz[(size_t)v*3], xyz[(size_t)v*3+1], xyz[(size_t)v*3+2]);
                }
                fprintf(log, "\n");
            }
            zero++;
        } else {
            area3d += ref[f].area;
        }
    }
    fprintf(log, "  degenerate faces %zu, area %.1f\n", zero, area3d);
    double *uv = ARENA_ALLOC(arena, nv * 2 * sizeof(double));
    size_t capped = 0;
    rc = af_tutte(arena, xyz, nv, faces, nf, &topo, area3d > 0 ? area3d : 1.0, uv, &capped, 0);
    fprintf(log, "  tutte rc %d, holes capped %zu\n", rc, capped);
    if (rc == ASM_FLAT_OK) {
        size_t pos = 0, neg = 0, flat = 0, on_bnd = 0, on_outer = 0, on_hole = 0;
        int f0_positive = UvGuard_positive(uv, faces);
        for (size_t f = 0; f < nf; f++) {
            const int32_t *t = faces + 3*f;
            double ax = uv[2*(size_t)t[1]]-uv[2*(size_t)t[0]], ay = uv[2*(size_t)t[1]+1]-uv[2*(size_t)t[0]+1];
            double bx = uv[2*(size_t)t[2]]-uv[2*(size_t)t[0]], by = uv[2*(size_t)t[2]+1]-uv[2*(size_t)t[0]+1];
            double det = ax*by - ay*bx;
            double scale = fabs(ax*by) + fabs(ay*bx);
            int ok = f0_positive ? UvGuard_positive(uv, t) : 0;
            if (!f0_positive) {           /* mirrored frame, as af_flatten_chart would apply */
                det = -det;
                ok = det > 32*DBL_EPSILON*scale;
            }
            if (ok) { pos++; continue; }
            if (det < 0) neg++; else flat++;
            int b = 0, o = 0, h = 0;
            for (int c = 0; c < 3; c++) {
                int32_t v = t[c];
                if (topo.on_boundary[v]) { b = 1; if (topo.loop_id[v] == topo.outer) o = 1; else h = 1; }
            }
            on_bnd += (size_t)b; on_outer += (size_t)o; on_hole += (size_t)h;
            if (neg + flat <= 8)
                fprintf(log, "  seed bad face %zu: det %.3e scale %.3e area3d %.3e boundary %d (outer %d hole %d)\n",
                        f, det, scale, ref[f].area, b, o, h);
        }
        fprintf(log, "  seed: face0 positive %d; positive %zu, negative %zu, flat %zu; bad faces touching boundary %zu "
                     "(outer %zu, hole %zu)\n", f0_positive, pos, neg, flat, on_bnd, on_outer, on_hole);
    }
    /* the conformal seed and where its boundary faces touch */
    {
        double *lu = ARENA_ALLOC(arena, nv * 2 * sizeof(double));
        int lrc = af_lscm(arena, xyz, nv, faces, nf, &topo, ref, area3d > 0 ? area3d : 1.0, lu);
        int guard = lrc == ASM_FLAT_OK && UvGuard_mesh(lu, faces, nf);
        size_t touching = 0, per_loop[12] = {0};
        if (guard) {
            uint8_t *blocked = ARENA_CALLOC(arena, nv, 1);
            AfBoundaryQuery q = af_boundary_query(arena, &topo, faces, nf, lu);
            af_boundary_clear(&topo, lu, &q, blocked);
            for (size_t i = 0; i < nv; i++) if (blocked[i]) {
                touching++;
                if (topo.on_boundary[i] && topo.loop_id[i] >= 0 && topo.loop_id[i] < 12) per_loop[topo.loop_id[i]]++;
            }
        }
        fprintf(log, "  conformal seed: rc %d guard %d; vertices on touching boundary faces %zu; by loop:", lrc, guard, touching);
        for (size_t l = 0; l < topo.n_loops && l < 12; l++) fprintf(log, " %zu", per_loop[l]);
        fprintf(log, "\n");
        if (guard) {
            /* the overlapping pairs themselves */
            AsmContacts *all = af_cw_new(AF_PROF_CW_PROBE_S, arena, nv, faces, nf, lu, 1e-7);
            AfProbePairs pp; memset(&pp, 0, sizeof pp);
            AsmContactStats cs; memset(&cs, 0, sizeof cs);
            if (all) af_cw_measure(AF_PROF_CW_PROBE_S, all, lu, NULL, af_probe_pair, &pp, &cs);
            fprintf(log, "  conformal seed full contact pairs %zu area %.3e\n", cs.pairs, cs.area);
            for (size_t k = 0; k < pp.n; k++) {
                const int32_t *fa = faces + 3*pp.a[k], *fb = faces + 3*pp.b[k];
                double dmin = INFINITY;
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    double pa[3], pb[3], dd[3]; af_get3(xyz, fa[i], pa); af_get3(xyz, fb[j], pb); af_sub3(pa, pb, dd);
                    if (af_len3(dd) < dmin) dmin = af_len3(dd);
                }
                fprintf(log, "    pair faces %zu %zu area %.3e; loops (%d %d %d) (%d %d %d); 3-D vertex gap %.3f; uv a (%.4f,%.4f)\n",
                        pp.a[k], pp.b[k], pp.area[k], topo.loop_id[fa[0]], topo.loop_id[fa[1]], topo.loop_id[fa[2]],
                        topo.loop_id[fb[0]], topo.loop_id[fb[1]], topo.loop_id[fb[2]], dmin, lu[2*(size_t)fa[0]], lu[2*(size_t)fa[0]+1]);
            }
            const char *dump = getenv("AF_PROBE_DUMP");
            if (dump) {
                FILE *df = fopen(dump, "wb");
                if (df) { fwrite(lu, sizeof(double), 2*nv, df); fclose(df); fprintf(log, "  conformal seed written to %s\n", dump); }
            }
            size_t opened = af_open_pinches(arena, xyz, nv, faces, nf, &topo, lu);
            AsmContacts *again = af_cw_new(AF_PROF_CW_PROBE_S, arena, nv, faces, nf, lu, 1e-7);
            AfProbePairs qq; memset(&qq, 0, sizeof qq);
            AsmContactStats cs2; memset(&cs2, 0, sizeof cs2);
            if (again) af_cw_measure(AF_PROF_CW_PROBE_S, again, lu, NULL, af_probe_pair, &qq, &cs2);
            fprintf(log, "  conformal seed after opening %zu pinch copies: guard %d, contact pairs %zu area %.3e\n",
                    opened, UvGuard_mesh(lu, faces, nf), cs2.pairs, cs2.area);
            for (size_t k = 0; k < qq.n; k++) {
                const int32_t *fa = faces + 3*qq.a[k], *fb = faces + 3*qq.b[k];
                fprintf(log, "    pair faces %zu %zu area %.3e; vertices (%d %d %d) (%d %d %d)\n", qq.a[k], qq.b[k], qq.area[k],
                        fa[0], fa[1], fa[2], fb[0], fb[1], fb[2]);
            }
        }
    }
    Arena_restore(arena, mark);
    if (getenv("AF_PROBE_SEEDS_ONLY")) { fflush(log); return 0; }
    if (getenv("AF_PROBE_PIECE") && !af_probe_in_piece) {
        /* replay the flattener on the largest piece left by the first excision tier */
        uint8_t *ex = ARENA_ALLOC(arena, nf);
        size_t n = AsmFlatten_crumple_faces(arena, xyz, nv, faces, nf, 0.3, 1, getenv("AF_PROBE_PIECE")[0] == '2', NULL, ex);
        int32_t *parent = ARENA_ALLOC(arena, nv * sizeof(int32_t));
        for (size_t v = 0; v < nv; v++) parent[v] = (int32_t)v;
        for (size_t f = 0; f < nf; f++) if (!ex[f]) { af_union(parent, faces[3*f], faces[3*f+1]); af_union(parent, faces[3*f], faces[3*f+2]); }
        double *carea = ARENA_CALLOC(arena, nv, sizeof(double));
        for (size_t f = 0; f < nf; f++) if (!ex[f]) { AfRef r; af_reference(xyz, faces + 3*f, 1, &r); carea[af_find(parent, faces[3*f])] += r.area; }
        int32_t root = -1;
        for (size_t v = 0; v < nv; v++) if (parent[v] == (int32_t)v && (root < 0 || carea[v] > carea[root])) root = (int32_t)v;
        int32_t *vm = ARENA_ALLOC(arena, nv * sizeof(int32_t));
        for (size_t v = 0; v < nv; v++) vm[v] = -1;
        size_t pf = 0, pv = 0;
        for (size_t f = 0; f < nf; f++) if (!ex[f] && af_find(parent, faces[3*f]) == root) { pf++; for (int c = 0; c < 3; c++) vm[faces[3*f + (size_t)c]] = 0; }
        for (size_t v = 0; v < nv; v++) if (vm[v] >= 0) vm[v] = (int32_t)pv++;
        int32_t *lf = ARENA_ALLOC(arena, pf * 3 * sizeof(int32_t));
        float *lx = ARENA_ALLOC(arena, pv * 3 * sizeof(float));
        pf = 0;
        for (size_t f = 0; f < nf; f++) if (!ex[f] && af_find(parent, faces[3*f]) == root) { for (int c = 0; c < 3; c++) lf[3*pf + (size_t)c] = vm[faces[3*f + (size_t)c]]; pf++; }
        for (size_t v = 0; v < nv; v++) if (vm[v] >= 0) memcpy(lx + 3*(size_t)vm[v], xyz + 3*v, 3 * sizeof(float));
        fprintf(log, "  largest piece after excision (%zu faces excised): nv %zu nf %zu area %.1f\n", n, pv, pf, root >= 0 ? carea[root] : 0.0);
        fflush(log);
        af_probe_in_piece = 1;                    /* the piece is probed once, with its arrays still live */
        int r = AsmFlatten_probe(arena, lx, pv, lf, pf, band, max_iters, log);
        af_probe_in_piece = 0;
        Arena_restore(arena, mark);
        return r;
    }
    if (getenv("AF_PROBE_RESCUE_ONLY")) {
        static const struct { int ring, cut; } tiers[] = { {1, 0}, {1, 1}, {3, 1} };
        for (size_t k = 0; k < 3; k++) {
            uint8_t *ex = ARENA_ALLOC(arena, nf);
            size_t n = AsmFlatten_crumple_faces(arena, xyz, nv, faces, nf, 0.3, tiers[k].ring, tiers[k].cut, NULL, ex);
            double ea = 0.0, ta = 0.0;
            for (size_t f = 0; f < nf; f++) { AfRef r; af_reference(xyz, faces + 3*f, 1, &r); ta += r.area; if (ex[f]) ea += r.area; }
            fprintf(log, "  crumple ring %d cut %d: %zu faces excised, %.2f%% of the area\n", tiers[k].ring, tiers[k].cut, n,
                    100.0 * ea / (ta > 0 ? ta : 1));
        }
        int32_t *piece = ARENA_ALLOC(arena, nf * sizeof(int32_t));
        float *puv = ARENA_ALLOC(arena, nv * 2 * sizeof(float));
        size_t np = 0;
        AsmFlattenStats ps;
        clock_t c0 = clock();
        int prc = AsmFlatten_rescue_crumpled(arena, xyz, nv, faces, nf, band, max_iters, 100.0, piece, puv, &np, &ps);
        double ta = 0.0, pa[8] = {0};
        for (size_t f = 0; f < nf; f++) {
            AfRef r; af_reference(xyz, faces + 3*f, 1, &r); ta += r.area;
            if (prc == 0 && piece[f] >= 0 && piece[f] < 8) pa[piece[f]] += r.area;
        }
        double sum = 0.0;
        for (size_t k = 0; k < np && k < 8; k++) sum += pa[k];
        fprintf(log, "  crumpled rescue rc %d pieces %zu certified %.2f%% (largest %.2f%%, stress %.4f sigma [%.3f, %.3f]) %.1f s\n", prc, np,
                100.0 * sum / ta, 100.0 * pa[0] / ta, ps.stress_frac, ps.sigma_lo, ps.sigma_hi, (double)(clock() - c0) / CLOCKS_PER_SEC);
        fflush(log);
        Arena_restore(arena, mark);
        return prc;
    }
    float *out = ARENA_ALLOC(arena, nv * 2 * sizeof(float));
    AsmFlattenStats st;
    clock_t t0 = clock();
    int frc = AsmFlatten_chart(arena, xyz, nv, faces, nf, band, max_iters, out, &st);
    fprintf(log, "  AsmFlatten_chart rc %d certified %d reason %d stage %d contacts %zu iters %d flipped %zu stress %.4f sigma [%.3f, %.3f] seed %d %.1f s\n",
            frc, frc == 0 && af_chart_certified(xyz, faces, nf, out), st.fail_reason, st.fail_stage, st.fail_contacts,
            st.arap_iters, st.n_flipped, st.stress_frac, st.sigma_lo, st.sigma_hi, st.seed_mode, (double)(clock() - t0) / CLOCKS_PER_SEC);
    if (frc == 0 && !af_chart_certified(xyz, faces, nf, out)) {
        AsmFlattenStats cs;
        clock_t t1 = clock();
        int crc = AsmFlatten_chart_certified(arena, xyz, nv, faces, nf, band, max_iters, out, &cs);
        fprintf(log, "  AsmFlatten_chart_certified rc %d stage %d stress %.4f sigma [%.3f, %.3f] seed %d %.1f s\n",
                crc, cs.fail_stage, cs.stress_frac, cs.sigma_lo, cs.sigma_hi, cs.seed_mode, (double)(clock() - t1) / CLOCKS_PER_SEC);
    }
    fflush(log);
    if (getenv("AF_PROBE_CHART_ONLY")) { Arena_restore(arena, mark); return frc; }
    /* each seed mode through the full refinement */
    for (int mode = 0; mode <= 3; mode++) {
        AsmFlattenStats ms;
        clock_t c0 = clock();
        int mrc = af_flatten_chart(arena, xyz, nv, faces, nf, band, max_iters, ASM_FLATTEN_CONFORMAL_RECOVERY, mode, 0, out, &ms);
        fprintf(log, "  mode %d: rc %d certified %d reason %d stage %d contacts %zu iters %d metric %d stress %.4f sigma [%.3f, %.3f] %.1f s\n",
                mode, mrc, mrc == 0 && af_chart_certified(xyz, faces, nf, out), ms.fail_reason, ms.fail_stage,
                ms.fail_contacts, ms.arap_iters, ms.metric_refine_iters,
                ms.stress_frac, ms.sigma_lo, ms.sigma_hi, (double)(clock() - c0) / CLOCKS_PER_SEC);
        fflush(log);
    }
    if (getenv("AF_PROBE_CRUMPLE")) {
        for (int ring = 1; ring <= 3; ring += 2) {
            uint8_t *ex = ARENA_ALLOC(arena, nf);
            size_t n = AsmFlatten_crumple_faces(arena, xyz, nv, faces, nf, 0.3, ring, 0, NULL, ex);
            double ea = 0.0, ta = 0.0;
            for (size_t f = 0; f < nf; f++) { AfRef r; af_reference(xyz, faces + 3*f, 1, &r); ta += r.area; if (ex[f]) ea += r.area; }
            fprintf(log, "  crumple ring %d: %zu faces excised, %.2f%% of the area\n", ring, n, 100.0 * ea / (ta > 0 ? ta : 1));
        }
        int32_t *piece = ARENA_ALLOC(arena, nf * sizeof(int32_t));
        float *puv = ARENA_ALLOC(arena, nv * 2 * sizeof(float));
        size_t np = 0;
        AsmFlattenStats ps;
        clock_t c0 = clock();
        int prc = AsmFlatten_rescue_crumpled(arena, xyz, nv, faces, nf, band, max_iters, 100.0, piece, puv, &np, &ps);
        double ta = 0.0, pa[8] = {0}, other = 0.0;
        for (size_t f = 0; f < nf; f++) {
            AfRef r; af_reference(xyz, faces + 3*f, 1, &r); ta += r.area;
            if (piece[f] >= 0 && piece[f] < 8) pa[piece[f]] += r.area; else if (piece[f] >= 8) other += r.area;
        }
        fprintf(log, "  crumpled rescue rc %d pieces %zu (largest stress %.4f sigma [%.3f, %.3f]) %.1f s; certified area %%:", prc, np,
                ps.stress_frac, ps.sigma_lo, ps.sigma_hi, (double)(clock() - c0) / CLOCKS_PER_SEC);
        for (size_t k = 0; k < np && k < 8; k++) fprintf(log, " %.2f", 100.0 * pa[k] / ta);
        fprintf(log, "%s\n", other > 0 ? " +more" : "");
        fflush(log);
    }
    if (getenv("AF_PROBE_NO_CUTS")) { Arena_restore(arena, mark); return frc; }
    /* cut ladder: open the longest remaining hole and retry, as the clean stage would */
    size_t cnv = nv;
    const int32_t *cf = faces;
    const float *cx = xyz;
    for (int cut = 1; cut <= 16; cut++) {
        int32_t *nfc = ARENA_ALLOC(arena, nf * 3 * sizeof(int32_t));
        int32_t *src = ARENA_ALLOC(arena, 2 * cnv * sizeof(int32_t));
        size_t nnv = 0;
        if (AsmFlatten_cut_hole(arena, cx, cnv, cf, nf, &nnv, nfc, src) != 0) {
            fprintf(log, "  cut %d: no hole or no path\n", cut);
            break;
        }
        float *nx = ARENA_ALLOC(arena, nnv * 3 * sizeof(float));
        for (size_t i = 0; i < nnv; i++) memcpy(nx + 3*i, cx + 3*(size_t)src[i], 3 * sizeof(float));
        float *nuv = ARENA_ALLOC(arena, nnv * 2 * sizeof(float));
        AsmFlattenStats cs;
        int crc = AsmFlatten_chart_opened(arena, nx, nnv, nfc, nf, band, max_iters, nuv, &cs);
        fprintf(log, "  cut %d: nv %zu -> %zu, loops %zu; rc %d reason %d stage %d contacts %zu iters %d stress %.4f sigma [%.3f, %.3f] conformal seed %d\n",
                cut, cnv, nnv, cs.n_boundary_loops, crc, cs.fail_reason, cs.fail_stage, cs.fail_contacts, cs.arap_iters,
                cs.stress_frac, cs.sigma_lo, cs.sigma_hi, cs.seed_mode);
        cnv = nnv; cf = nfc; cx = nx;
        if (crc == 0) break;
    }
    Arena_restore(arena, mark);
    return frc;
}

/* ---- selftest ---------------------------------------------------------------- */

typedef struct AfFix {
    float   *xyz; int32_t *faces; size_t nv, nf;
} AfFix;

/* grid of (nx+1)*(ny+1) vertices mapped by fn; optional hole removes faces
 * whose centre lies within hole_r of (hole_cx, hole_cy) in grid units */
static void af_fix_grid(Arena_T arena, int nx, int ny, double sx, double sy,
                        void (*fn)(double, double, float *), int hole,
                        double hole_cx, double hole_cy, double hole_r, AfFix *out)
{
    size_t nv = (size_t)(nx+1) * (size_t)(ny+1);
    out->xyz = ARENA_ALLOC(arena, nv * 3 * sizeof(float));
    out->faces = ARENA_ALLOC(arena, (size_t)nx * (size_t)ny * 2 * 3 * sizeof(int32_t));
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++)
            fn(sx * i / nx, sy * j / ny, &out->xyz[((size_t)j*(size_t)(nx+1)+(size_t)i)*3]);
    size_t nf = 0;
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            if (hole) {
                double cx = i + 0.5, cy = j + 0.5;
                if ((cx-hole_cx)*(cx-hole_cx) + (cy-hole_cy)*(cy-hole_cy) < hole_r*hole_r) continue;
            }
            int32_t a = (int32_t)(j*(nx+1)+i), b = a+1, c = a+(nx+1), d = c+1;
            /* consistent CCW in (x,y) parameter space */
            out->faces[nf*3] = a; out->faces[nf*3+1] = b; out->faces[nf*3+2] = d; nf++;
            out->faces[nf*3] = a; out->faces[nf*3+1] = d; out->faces[nf*3+2] = c; nf++;
        }
    }
    /* compact vertices: drop unreferenced */
    int32_t *remap = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    for (size_t i = 0; i < nv; i++) remap[i] = -1;
    size_t kept = 0;
    for (size_t k = 0; k < nf*3; k++) if (remap[out->faces[k]] < 0) remap[out->faces[k]] = (int32_t)kept++;
    float *xyz2 = ARENA_ALLOC(arena, kept * 3 * sizeof(float));
    for (size_t i = 0; i < nv; i++) if (remap[i] >= 0) memcpy(&xyz2[(size_t)remap[i]*3], &out->xyz[i*3], 3*sizeof(float));
    for (size_t k = 0; k < nf*3; k++) out->faces[k] = remap[out->faces[k]];
    out->xyz = xyz2; out->nv = kept; out->nf = nf;
}

static void af_fn_plane(double x, double y, float *o) { o[0] = 0.0f; o[1] = (float)y; o[2] = (float)x; }
static void af_fn_cyl(double x, double y, float *o)
{   /* x = arc length around a radius-40 cylinder, y = axis */
    double r = 40.0, ang = x / r;
    o[0] = (float)y; o[1] = (float)(r * sin(ang)); o[2] = (float)(r * cos(ang));
}
static void af_fn_cone(double x, double y, float *o)
{   /* developable cone: (s, phi) with s in [20,100], phi = x/100 * 2pi*0.6 */
    double s = 20.0 + y, phi = x / 100.0 * 2.0 * AF_PI * 0.6, k = 0.6;
    o[0] = (float)(s * sqrt(1.0 - k*k)); o[1] = (float)(s * k * sin(phi/k)); o[2] = (float)(s * k * cos(phi/k));
}
static void af_fn_sphere(double x, double y, float *o)
{   /* spherical cap: lon/lat patch on a radius-60 sphere, +/-35 degrees */
    double R = 60.0, lon = (x/100.0 - 0.5) * 1.2, lat = (y/100.0 - 0.5) * 1.2;
    o[0] = (float)(R * sin(lat)); o[1] = (float)(R * cos(lat) * sin(lon)); o[2] = (float)(R * cos(lat) * cos(lon));
}

static void af_fn_dome(double x, double y, float *o)
{   /* a steeper cap: lon/lat patch on a radius-60 sphere, +/-57 degrees */
    double R = 60.0, lon = (x/100.0 - 0.5) * 2.0, lat = (y/100.0 - 0.5) * 2.0;
    o[0] = (float)(R * sin(lat)); o[1] = (float)(R * cos(lat) * sin(lon)); o[2] = (float)(R * cos(lat) * cos(lon));
}

static void af_fn_bulge(double x, double y, float *o)
{   /* a near-hemisphere: lon/lat patch on a radius-60 sphere, +/-80 degrees (strict-band failures after ARAP) */
    double R = 60.0, lon = (x/100.0 - 0.5) * 2.8, lat = (y/100.0 - 0.5) * 2.8;
    o[0] = (float)(R * sin(lat)); o[1] = (float)(R * cos(lat) * sin(lon)); o[2] = (float)(R * cos(lat) * cos(lon));
}

static void af_fn_uturn(double x, double y, float *o)
{   /* a crushed-scroll layer turning back inside one cube: two 60-vox arms
     * joined by a radius-6 half turn, 40 vox along the turn axis */
    double r = 6.0, arm = 60.0, bend = AF_PI * r, p, q;
    if (x < arm) { p = x - arm; q = r; }
    else if (x < arm + bend) { double a = (x - arm) / r; p = r * sin(a); q = r * cos(a); }
    else { p = -(x - arm - bend); q = -r; }
    o[0] = (float)y; o[1] = (float)q; o[2] = (float)p;
}

static int af_check(const char *name, int cond, int *fails)
{
    if (!cond) { fprintf(stderr, "  asm_flatten selftest FAIL: %s\n", name); (*fails)++; }
    return cond;
}

/* A unit planar grid of nx x ny cells cut along the grid line x = xs for y in [y0, y1]: every
 * vertex strictly inside the cut, and an end on the grid boundary, is split into a left and a right
 * copy at the SAME position (as the mesher leaves a zero-width slit or a split bowtie).  With
 * `close` the cut must be one grid edge pair (y1 = y0 + 2) and is closed again by the two
 * zero-area triangles the mesher uses, so the chart also carries two collinear faces. */
static void af_fix_slit(Arena_T arena, int nx, int ny, int xs, int y0, int y1, int close, AfFix *out)
{
    /* row-major grid (af_fix_grid renumbers vertices by first appearance) */
    size_t row = (size_t)nx + 1, nv = row * (size_t)(ny + 1);
    out->nv = nv; out->nf = (size_t)nx * (size_t)ny * 2;
    out->xyz = ARENA_ALLOC(arena, nv * 3 * sizeof(float));
    out->faces = ARENA_ALLOC(arena, out->nf * 3 * sizeof(int32_t));
    for (int j = 0; j <= ny; j++) for (int i = 0; i <= nx; i++) af_fn_plane((double)i, (double)j, out->xyz + 3*((size_t)j * row + (size_t)i));
    {
        size_t f = 0;
        for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
            int32_t a = (int32_t)((size_t)j * row + (size_t)i), b = a + 1, c = a + (int32_t)row, d = c + 1;
            int32_t tri[6] = { a, b, d, a, d, c };
            memcpy(out->faces + 3*f, tri, sizeof tri);
            f += 2;
        }
    }
    int32_t *copy = ARENA_ALLOC(arena, nv * sizeof(int32_t));
    for (size_t i = 0; i < nv; i++) copy[i] = -1;
    size_t extra = 0;
    for (int j = y0; j <= y1; j++) {
        int end = (j == y0 || j == y1);
        if (end && j != 0 && j != ny) continue;            /* an interior end is the slit's tip */
        copy[(size_t)j * row + (size_t)xs] = (int32_t)(nv + extra++);
    }
    size_t nf = out->nf + (close ? 2 : 0);
    float *xyz = ARENA_ALLOC(arena, (nv + extra) * 3 * sizeof(float));
    int32_t *faces = ARENA_ALLOC(arena, nf * 3 * sizeof(int32_t));
    memcpy(xyz, out->xyz, nv * 3 * sizeof(float));
    for (size_t i = 0; i < nv; i++) if (copy[i] >= 0) memcpy(xyz + 3*(size_t)copy[i], out->xyz + 3*i, 3 * sizeof(float));
    memcpy(faces, out->faces, out->nf * 3 * sizeof(int32_t));
    for (size_t f = 0; f < out->nf; f++) {
        double cx = 0.0, cy = 0.0;
        for (int c = 0; c < 3; c++) { cx += out->xyz[3*(size_t)faces[3*f + (size_t)c] + 2] / 3.0; cy += out->xyz[3*(size_t)faces[3*f + (size_t)c] + 1] / 3.0; }
        if (cx < (double)xs || cy < (double)y0 || cy > (double)y1) continue;   /* the left side keeps the originals */
        for (int c = 0; c < 3; c++) if (copy[faces[3*f + (size_t)c]] >= 0) faces[3*f + (size_t)c] = copy[faces[3*f + (size_t)c]];
    }
    if (close) {
        /* the slit a - m(left) - b - m'(right): two collinear triangles fill it, wound against the
         * half-edges already present */
        int32_t a = (int32_t)((size_t)y0 * row + (size_t)xs), b = (int32_t)((size_t)y1 * row + (size_t)xs);
        int32_t m = (int32_t)((size_t)(y0 + 1) * row + (size_t)xs), mc = copy[m];
        int am = 0;                                        /* does a real face hold a->m? */
        for (size_t f = 0; f < out->nf && !am; f++)
            for (int e = 0; e < 3; e++)
                if (faces[3*f + (size_t)e] == a && faces[3*f + (size_t)((e + 1) % 3)] == m) am = 1;
        int32_t fill[6] = { a, m, b, a, b, mc };
        if (am) { fill[1] = b; fill[2] = m; fill[4] = mc; fill[5] = b; }
        memcpy(faces + 3*out->nf, fill, sizeof fill);
    }
    out->xyz = xyz; out->faces = faces; out->nv = nv + extra; out->nf = nf;
}

/* A developable cone disk around its apex: angle defect `defect`, `rings` rings of unit spacing,
 * `sectors` vertices per ring, apex at vertex 0. */
static void af_fix_cone_disk(Arena_T arena, int rings, int sectors, double defect, AfFix *out)
{
    size_t ns = (size_t)sectors;
    out->nv = 1 + (size_t)rings * ns;
    out->nf = ns + 2 * (size_t)(rings - 1) * ns;
    out->xyz = ARENA_ALLOC(arena, out->nv * 3 * sizeof(float));
    out->faces = ARENA_ALLOC(arena, out->nf * 3 * sizeof(int32_t));
    double k = (2.0 * AF_PI - defect) / (2.0 * AF_PI);
    out->xyz[0] = out->xyz[1] = out->xyz[2] = 0.0f;
    for (int i = 1; i <= rings; i++) for (int j = 0; j < sectors; j++) {
        double phi = 2.0 * AF_PI * j / sectors, rho = k * i, h = i * sqrt(1.0 - k * k);
        float *p = out->xyz + 3 * (1 + (size_t)(i - 1) * ns + (size_t)j);
        p[0] = (float)h; p[1] = (float)(rho * sin(phi)); p[2] = (float)(rho * cos(phi));
    }
    size_t f = 0;
    for (int j = 0; j < sectors; j++) {
        int32_t a = 1 + j, b = 1 + (j + 1) % sectors;
        out->faces[3*f] = 0; out->faces[3*f+1] = a; out->faces[3*f+2] = b; f++;
    }
    for (int i = 1; i < rings; i++) for (int j = 0; j < sectors; j++) {
        int32_t p = (int32_t)(1 + (size_t)(i - 1) * ns + (size_t)j), q = (int32_t)(1 + (size_t)(i - 1) * ns + (size_t)((j + 1) % sectors));
        int32_t r = p + sectors, s = q + sectors;
        int32_t tri[6] = { p, r, s, p, s, q };
        memcpy(out->faces + 3*f, tri, sizeof tri);
        f += 2;
    }
}

/* Crumpled charts: the excision marks a cone's fan and joins it to the boundary; the rest flattens. */
static int af_crumple_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    AfFix fx;
    af_fix_cone_disk(arena, 12, 48, 1.5, &fx);
    uint8_t *ex = ARENA_ALLOC(arena, fx.nf);
    size_t n = AsmFlatten_crumple_faces(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.3, 1, 0, NULL, ex);
    int apex = 1, reaches = 0;
    for (size_t f = 0; f < fx.nf; f++) {
        for (int c = 0; c < 3; c++) {
            if (fx.faces[3*f + (size_t)c] == 0 && !ex[f]) apex = 0;
            if (ex[f] && fx.faces[3*f + (size_t)c] >= (int32_t)(1 + 11 * 48)) reaches = 1;
        }
    }
    af_check("cone fan excised", n > 48 && n < fx.nf / 4 && apex, &fails);
    af_check("cone excision joined to the boundary", reaches, &fails);
    int32_t *piece = ARENA_ALLOC(arena, fx.nf * sizeof(int32_t));
    float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    size_t np = 0;
    AsmFlattenStats st;
    int rc = AsmFlatten_rescue_crumpled(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 10.0, piece, uv, &np, &st);
    double total = 0.0, kept = 0.0;
    for (size_t f = 0; f < fx.nf; f++) {
        AfRef r; af_reference(fx.xyz, fx.faces + 3*f, 1, &r);
        total += r.area;
        if (piece[f] == 0) kept += r.area;
        if (piece[f] >= 0 && ex[f]) apex = 0;                 /* an excised face never joins a piece */
    }
    fprintf(stderr, "  asm_flatten selftest: cone rescue rc %d pieces %zu, certified %.1f%% of the area, sigma [%.3f, %.3f]\n",
            rc, np, 100.0 * kept / total, st.sigma_lo, st.sigma_hi);
    af_check("cone rescued", rc == 0 && np == 1 && kept >= 0.8 * total && apex, &fails);
    /* the rescued piece's map carries the certificate */
    if (rc == 0) {
        int32_t *vm = ARENA_ALLOC(arena, fx.nv * sizeof(int32_t)), *pf = ARENA_ALLOC(arena, fx.nf * 3 * sizeof(int32_t));
        size_t m = 0, pv = 0;
        for (size_t v = 0; v < fx.nv; v++) vm[v] = -1;
        for (size_t f = 0; f < fx.nf; f++) if (piece[f] == 0) for (int c = 0; c < 3; c++) vm[fx.faces[3*f + (size_t)c]] = 0;
        for (size_t v = 0; v < fx.nv; v++) if (vm[v] >= 0) vm[v] = (int32_t)pv++;
        float *px = ARENA_ALLOC(arena, pv * 3 * sizeof(float)), *pu = ARENA_ALLOC(arena, pv * 2 * sizeof(float));
        for (size_t v = 0; v < fx.nv; v++) if (vm[v] >= 0) {
            memcpy(px + 3*(size_t)vm[v], fx.xyz + 3*v, 3 * sizeof(float));
            memcpy(pu + 2*(size_t)vm[v], uv + 2*v, 2 * sizeof(float));
        }
        for (size_t f = 0; f < fx.nf; f++) if (piece[f] == 0) { for (int c = 0; c < 3; c++) pf[3*m + (size_t)c] = vm[fx.faces[3*f + (size_t)c]]; m++; }
        af_check("cone piece certified", af_chart_certified(px, pf, m, pu), &fails);
    }
    /* a closed band (a full turn of a radius-12 cylinder, 16 high) has no cone and cannot flatten;
     * cutting its hole to the outer loop leaves a certifiable strip */
    {
        const int around = 64, up = 16;
        AfFix band;
        band.nv = (size_t)around * (size_t)(up + 1);
        band.nf = (size_t)around * (size_t)up * 2;
        band.xyz = ARENA_ALLOC(arena, band.nv * 3 * sizeof(float));
        band.faces = ARENA_ALLOC(arena, band.nf * 3 * sizeof(int32_t));
        for (int j = 0; j <= up; j++) for (int i = 0; i < around; i++) {
            double phi = 2.0 * AF_PI * i / around;
            float *p = band.xyz + 3 * ((size_t)j * (size_t)around + (size_t)i);
            p[0] = (float)j; p[1] = (float)(12.0 * sin(phi)); p[2] = (float)(12.0 * cos(phi));
        }
        size_t f = 0;
        for (int j = 0; j < up; j++) for (int i = 0; i < around; i++) {
            int32_t a = j * around + i, b = j * around + (i + 1) % around, c = a + around, d = b + around;
            int32_t tri[6] = { a, b, d, a, d, c };
            memcpy(band.faces + 3*f, tri, sizeof tri);
            f += 2;
        }
        uint8_t *bx = ARENA_ALLOC(arena, band.nf);
        af_check("band has no cone to excise", AsmFlatten_crumple_faces(arena, band.xyz, band.nv, band.faces, band.nf, 0.3, 1, 0, NULL, bx) == 0, &fails);
        size_t cut = AsmFlatten_crumple_faces(arena, band.xyz, band.nv, band.faces, band.nf, 0.3, 1, 1, NULL, bx);
        af_check("band cut from hole to outer loop", cut > 0 && cut < band.nf / 8, &fails);
        int32_t *bp = ARENA_ALLOC(arena, band.nf * sizeof(int32_t));
        float *buv = ARENA_ALLOC(arena, band.nv * 2 * sizeof(float));
        size_t bn = 0;
        AsmFlattenStats bs;
        int brc = AsmFlatten_rescue_crumpled(arena, band.xyz, band.nv, band.faces, band.nf, 0.05, 30, 10.0, bp, buv, &bn, &bs);
        double btotal = 0.0, bkept = 0.0;
        for (size_t g = 0; g < band.nf; g++) {
            AfRef r; af_reference(band.xyz, band.faces + 3*g, 1, &r);
            btotal += r.area;
            if (brc == 0 && bp[g] == 0) bkept += r.area;
        }
        fprintf(stderr, "  asm_flatten selftest: band rescue rc %d pieces %zu, certified %.1f%% of the area\n", brc, bn, 100.0 * bkept / btotal);
        af_check("band rescued by its hole cut", brc == 0 && bn == 1 && bkept >= 0.8 * btotal, &fails);
    }
    /* the conformal seed of a clean sheet has no obstruction to excise */
    af_fix_grid(arena, 8, 6, 8.0, 6.0, af_fn_plane, 0, 0, 0, 0, &fx);
    {
        uint8_t *ob = ARENA_ALLOC(arena, fx.nf);
        af_check("clean sheet seed unobstructed", af_seed_obstruction(arena, fx.xyz, fx.nv, fx.faces, fx.nf, ob) == 0, &fails);
    }
    /* a chart with no cone or pinch is left alone; a pinch copy counts as a cone */
    af_fix_grid(arena, 8, 6, 8.0, 6.0, af_fn_plane, 0, 0, 0, 0, &fx);
    ex = ARENA_ALLOC(arena, fx.nf);
    af_check("flat chart has nothing to excise", AsmFlatten_crumple_faces(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.3, 1, 0, NULL, ex) == 0, &fails);
    af_fix_slit(arena, 8, 6, 4, 2, 4, 0, &fx);
    ex = ARENA_ALLOC(arena, fx.nf);
    af_check("pinched chart excises its copies' fans", AsmFlatten_crumple_faces(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.3, 1, 0, NULL, ex) > 0, &fails);
    Arena_dispose(&arena);
    return fails;
}

/* Pinch copies and the zero-area slit closure (PHerc0343: 10 of 13 unflattenable charts). */
static int af_pinch_selftest(void)
{
    int fails = 0;
    for (int interior = 0; interior < 2; interior++) {
        Arena_T arena = Arena_new(); AfFix fx; AfTopo topo;
        af_fix_slit(arena, 16, 10, 8, interior ? 2 : 0, interior ? 8 : 5, 0, &fx);
        af_check("slit chart topology", af_topology(arena, fx.xyz, fx.nv, fx.faces, fx.nf, &topo) == ASM_FLAT_OK &&
                 topo.n_loops == (size_t)(interior ? 2 : 1), &fails);
        int32_t *group = ARENA_ALLOC(arena, fx.nv * sizeof(int32_t));
        af_check("slit copies found", af_pinch_copies(arena, fx.xyz, fx.nv, &topo, group) == 10, &fails);
        /* the near-isometric seed keeps the copies together and cannot be certified */
        double *seed = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(double));
        AfRef *ref = ARENA_ALLOC(arena, fx.nf * sizeof(AfRef));
        af_reference(fx.xyz, fx.faces, fx.nf, ref);
        af_check("slit conformal seed", af_lscm(arena, fx.xyz, fx.nv, fx.faces, fx.nf, &topo, ref, 160.0, seed) == ASM_FLAT_OK &&
                 UvGuard_mesh(seed, fx.faces, fx.nf), &fails);
        AsmContacts *q = AsmContacts_new(arena, fx.nv, fx.faces, fx.nf, seed, 1e-7);
        AsmContactStats cs; memset(&cs, 0, sizeof cs);
        AsmContacts_measure(q, seed, NULL, NULL, NULL, &cs);
        size_t before = cs.pairs;
        af_check("slit copies opened", af_open_pinches(arena, fx.xyz, fx.nv, fx.faces, fx.nf, &topo, seed) == 10 &&
                 UvGuard_mesh(seed, fx.faces, fx.nf), &fails);
        AsmContacts *q2 = AsmContacts_new(arena, fx.nv, fx.faces, fx.nf, seed, 1e-7);
        memset(&cs, 0, sizeof cs);
        AsmContacts_measure(q2, seed, NULL, NULL, NULL, &cs);
        fprintf(stderr, "  asm_flatten selftest: %s slit seed contacts %zu -> %zu after opening\n", interior ? "interior" : "boundary", before, cs.pairs);
        af_check("opened slit has no contacts", cs.pairs == 0, &fails);
        float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlattenStats st;
        static const int recovery[] = {3, 2, 1};
        af_check("slit recovery flattens and certifies",
                 af_flatten_best(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, recovery, 3, uv, &st) == 0 &&
                 st.seed_mode == 3 && af_chart_certified(fx.xyz, fx.faces, fx.nf, uv) && st.stress_frac < 0.05, &fails);
        af_check("slit chart flattens", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) == 0, &fails);
        {   /* the recovery seeds (AsmFlatten_recovery_seeds): they run only after seed 0 fails, are counted in the
             * step profile, and are skipped when off (AsmFlatten_chart is then seed 0 alone) */
            double p[ASM_FLATTEN_PROFILE_STEPS];
            AsmFlattenStats s0;
            AsmFlatten_profile_take(p);
            int seed0 = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, ASM_FLATTEN_CONFORMAL_RECOVERY, 0, 0,
                                         uv, &s0) == 0;
            AsmFlatten_profile_take(p);
            int on = AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) == 0;
            AsmFlatten_profile_take(p);
            double runs = p[AF_PROF_RECOVERIES], won = p[AF_PROF_RECOVERED], timed = p[AF_PROF_RECOVERY];
            double tile = p[AF_PROF_TILE_RECOVERY] + p[AF_PROF_TILE_RECOVERED];   /* not inside a tile cut */
            AsmFlatten_recovery_seeds(0);
            int off = AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) == 0;
            AsmFlatten_profile_take(p);
            AsmFlatten_recovery_seeds(ASM_FLATTEN_RECOVERY_SEEDS);
            fprintf(stderr, "  asm_flatten selftest: slit seed 0 %s; recovery passes %g (certified %g, %.3f s); without them %s\n",
                    seed0 ? "maps" : "fails", runs, won, timed, off ? "maps" : "fails");
            af_check("recovery seeds: run after seed 0 fails only, counted, skipped when off",
                     runs == (seed0 ? 0.0 : 1.0) && won <= runs && (runs == 0.0 || timed > 0.0) &&
                     p[AF_PROF_RECOVERIES] == 0.0 && tile == 0.0 && off == seed0 && on >= seed0,
                     &fails);
            /* under the chart certificate seed 0 leaves the slit stressed and seed 3 certifies it (the slit recovery
             * check above): the recovery pass is counted as run and certified, and without it the chart fails */
            int c0 = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, ASM_FLATTEN_CONFORMAL_RECOVERY, 0, 1,
                                      uv, &s0) == 0;
            AsmFlatten_profile_take(p);
            int con = AsmFlatten_chart_certified(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) == 0;
            AsmFlatten_profile_take(p);
            double cruns = p[AF_PROF_RECOVERIES], cwon = p[AF_PROF_RECOVERED];
            AsmFlatten_recovery_seeds(0);
            int coff = AsmFlatten_chart_certified(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) == 0;
            AsmFlatten_profile_take(p);
            AsmFlatten_recovery_seeds(ASM_FLATTEN_RECOVERY_SEEDS);
            fprintf(stderr, "  asm_flatten selftest: certified slit seed 0 %s; recovery passes %g (certified %g); "
                    "with them %s, without them %s\n", c0 ? "certifies" : "fails", cruns, cwon, con ? "certifies" : "fails",
                    coff ? "certifies" : "fails");
            af_check("recovery seeds under the certificate: counted when seed 0 fails, the chart fails without them",
                     c0 ? (cruns == 0.0 && con && coff) : (cruns == 1.0 && cwon == (double)con && coff == 0 &&
                     p[AF_PROF_RECOVERIES] == 0.0), &fails);
        }
        /* The conformal solve on PHerc0343 left copies 0.005 vox apart with one inside the other's
         * fan: overlapping material that a fixed step from the copies' own positions did not clear.
         * The exact map with the right-hand copies pushed into the left fan must open cleanly. */
        double *field = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(double));
        for (size_t v = 0; v < fx.nv; v++) { field[2*v] = fx.xyz[3*v+2]; field[2*v+1] = fx.xyz[3*v+1]; }
        size_t first_copy = (size_t)17 * 11;                     /* af_fix_slit appends copies after the grid */
        for (size_t v = first_copy; v < fx.nv; v++) field[2*v] -= 0.003;
        AsmContacts *q3 = AsmContacts_new(arena, fx.nv, fx.faces, fx.nf, field, 1e-7);
        memset(&cs, 0, sizeof cs);
        AsmContacts_measure(q3, field, NULL, NULL, NULL, &cs);
        size_t pushed = cs.pairs;
        af_open_pinches(arena, fx.xyz, fx.nv, fx.faces, fx.nf, &topo, field);
        AsmContacts *q4 = AsmContacts_new(arena, fx.nv, fx.faces, fx.nf, field, 1e-7);
        memset(&cs, 0, sizeof cs);
        AsmContacts_measure(q4, field, NULL, NULL, NULL, &cs);
        af_check("misplaced copies overlap before opening", pushed > 0, &fails);
        af_check("misplaced copies gathered and opened", cs.pairs == 0 && UvGuard_mesh(field, fx.faces, fx.nf), &fails);
        Arena_dispose(&arena);
    }
    {
        /* the mesher's closed slit: DEGENERATE as it is; without its two zero-area faces it is a
         * pinched slit and flattens */
        Arena_T arena = Arena_new(); AfFix fx;
        af_fix_slit(arena, 16, 10, 8, 4, 6, 1, &fx);
        float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlattenStats st;
        af_check("closed slit is degenerate", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) != 0 &&
                 st.fail_reason == ASM_FLAT_DEGENERATE, &fails);
        int32_t *kf = ARENA_ALLOC(arena, fx.nf * 3 * sizeof(int32_t)), *vm = ARENA_ALLOC(arena, fx.nv * sizeof(int32_t));
        size_t knv = 0, knf = AsmFlatten_drop_degenerate(fx.xyz, fx.nv, fx.faces, fx.nf, kf, vm, &knv);
        af_check("two zero-area faces dropped", knf + 2 == fx.nf && knv == fx.nv &&
                 AsmFlatten_face_degenerate(fx.xyz, fx.faces + 3*(fx.nf - 1)) && !AsmFlatten_face_degenerate(fx.xyz, fx.faces), &fails);
        float *kx = ARENA_ALLOC(arena, knv * 3 * sizeof(float));
        for (size_t i = 0; i < fx.nv; i++) if (vm[i] >= 0) memcpy(kx + 3*(size_t)vm[i], fx.xyz + 3*i, 3 * sizeof(float));
        af_check("chart without zero-area faces flattens", AsmFlatten_chart(arena, kx, knv, kf, knf, 0.05, 30, uv, &st) == 0 &&
                 af_chart_certified(kx, kf, knf, uv), &fails);
        {   /* the recovery seeds on a pinched chart: seed 0 (Tutte, no pinch opening) and the recovery pass after it */
            double p[ASM_FLATTEN_PROFILE_STEPS];
            AsmFlattenStats s0;
            AsmFlatten_profile_take(p);
            int seed0 = af_flatten_chart(arena, kx, knv, kf, knf, 0.05, 30, ASM_FLATTEN_CONFORMAL_RECOVERY, 0, 0, uv, &s0) == 0;
            AsmFlatten_profile_take(p);
            int on = AsmFlatten_chart(arena, kx, knv, kf, knf, 0.05, 30, uv, &st) == 0;
            AsmFlatten_profile_take(p);
            double runs = p[AF_PROF_RECOVERIES], won = p[AF_PROF_RECOVERED];
            AsmFlatten_recovery_seeds(0);
            int off = AsmFlatten_chart(arena, kx, knv, kf, knf, 0.05, 30, uv, &st) == 0;
            AsmFlatten_profile_take(p);
            AsmFlatten_recovery_seeds(ASM_FLATTEN_RECOVERY_SEEDS);
            fprintf(stderr, "  asm_flatten selftest: pinched slit seed 0 %s; recovery passes %g (certified %g); with them %s, "
                    "without them %s\n", seed0 ? "maps" : "fails", runs, won, on ? "maps" : "fails", off ? "maps" : "fails");
            af_check("pinched slit: the recovery pass runs only after seed 0 fails, and without it the chart is seed 0's",
                     runs == (seed0 ? 0.0 : 1.0) && won == (seed0 ? 0.0 : (double)on) && off == seed0 &&
                     p[AF_PROF_RECOVERIES] == 0.0, &fails);
        }
        Arena_dispose(&arena);
    }
    {
        /* the same closure as float32 storage leaves it: the split vertex and its copy one ulp off
         * the slit line, so both closure faces keep a sliver of area (height/longest edge 5e-7;
         * PHerc0211 chart 27879 had 1.3e-7) that the zero-area test let through */
        Arena_T arena = Arena_new(); AfFix fx;
        af_fix_slit(arena, 16, 10, 8, 4, 6, 1, &fx);
        const int32_t a = 4 * 17 + 8, b = 6 * 17 + 8;          /* the slit's ends (row 17) */
        for (size_t g = fx.nf - 2; g < fx.nf; g++)
            for (int c = 0; c < 3; c++) {
                int32_t v = fx.faces[3*g + (size_t)c];
                if (v != a && v != b) fx.xyz[3*(size_t)v + 2] = nextafterf(fx.xyz[3*(size_t)v + 2], INFINITY);
            }
        int slivers = 1;
        for (size_t g = fx.nf - 2; g < fx.nf; g++) {
            AfRef r; af_reference(fx.xyz, fx.faces + 3*g, 1, &r);
            slivers = slivers && r.area > 0 && AsmFlatten_face_degenerate(fx.xyz, fx.faces + 3*g);
        }
        af_check("quantized slit closure has area yet is degenerate", slivers && !AsmFlatten_face_degenerate(fx.xyz, fx.faces), &fails);
        float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlattenStats st;
        af_check("quantized closed slit is degenerate", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st) != 0 &&
                 st.fail_reason == ASM_FLAT_DEGENERATE, &fails);
        int32_t *kf = ARENA_ALLOC(arena, fx.nf * 3 * sizeof(int32_t)), *vm = ARENA_ALLOC(arena, fx.nv * sizeof(int32_t));
        size_t knv = 0, knf = AsmFlatten_drop_degenerate(fx.xyz, fx.nv, fx.faces, fx.nf, kf, vm, &knv);
        af_check("two sliver faces dropped", knf + 2 == fx.nf && knv == fx.nv, &fails);
        float *kx = ARENA_ALLOC(arena, knv * 3 * sizeof(float));
        for (size_t i = 0; i < fx.nv; i++) if (vm[i] >= 0) memcpy(kx + 3*(size_t)vm[i], fx.xyz + 3*i, 3 * sizeof(float));
        af_check("chart without sliver faces flattens", AsmFlatten_chart(arena, kx, knv, kf, knf, 0.05, 30, uv, &st) == 0 &&
                 af_chart_certified(kx, kf, knf, uv), &fails);
        Arena_dispose(&arena);
    }
    {
        /* a thin but representable face (height/longest edge 1e-4) is not degenerate; 1e-6 is */
        const float thin[] = {0,0,0, 0,0,1, 0,1e-4f,.5f}, sliver[] = {0,0,0, 0,0,1, 0,1e-6f,.5f};
        const int32_t face[] = {0,1,2};
        af_check("thin face (h/L 1e-4) is not degenerate", !AsmFlatten_face_degenerate(thin, face), &fails);
        af_check("sliver face (h/L 1e-6) is degenerate", AsmFlatten_face_degenerate(sliver, face), &fails);
    }
    {
        /* the certificate refuses a valid map with a face outside the strict band */
        const float xyz[] = {0,0,0, 0,0,1, 0,1,0};
        const int32_t face[] = {0,1,2};
        const float good[] = {0,0, 1,0, 0,1}, squeezed[] = {0,0, 1,0, 0,.7f};
        af_check("certificate accepts isometry", af_chart_certified(xyz, face, 1, good), &fails);
        af_check("certificate refuses a 0.7 face", !af_chart_certified(xyz, face, 1, squeezed), &fails);
    }
    return fails;
}

static int af_projection_recovery_selftest(void)
{
    int fails = 0;
    for (int mild = 0; mild < 2; mild++) for (int rotated = 0; rotated < 2; rotated++) for (int hole = 0; hole < 2; hole++) {
        Arena_T arena = Arena_new(); AfFix patch; AfTopo topo;
        af_fix_grid(arena,12,8,12,8,af_fn_plane,hole,6,4,1.5,&patch);
        double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof(double));
        for (size_t v = 0; v < patch.nv; v++) {
            double x = patch.xyz[3*v+2], y = patch.xyz[3*v+1];
            /* One half already has the right metric; the other is a
             * feasible, compressed map left by a stalled initializer. */
            field[2*v] = x <= 6 ? x : 6+(mild ? .85 : .4)*(x-6); field[2*v+1] = y;
            if (rotated) { patch.xyz[3*v] = (float)(100+x*.6); patch.xyz[3*v+1] = (float)(-200+y); patch.xyz[3*v+2] = (float)(300+x*.8); }
        }
        float *original = ARENA_ALLOC(arena,3*patch.nv*sizeof(float)); memcpy(original,patch.xyz,3*patch.nv*sizeof(float));
        int32_t *original_faces = ARENA_ALLOC(arena,3*patch.nf*sizeof(int32_t)); memcpy(original_faces,patch.faces,3*patch.nf*sizeof(int32_t));
        AfRef *ref = ARENA_ALLOC(arena,patch.nf*sizeof(AfRef)); af_reference(patch.xyz,patch.faces,patch.nf,ref);
        AsmFlattenStats st = {0}; for (size_t f = 0; f < patch.nf; f++) st.area3d += ref[f].area;
        int rc = af_topology(arena,patch.xyz,patch.nv,patch.faces,patch.nf,&topo);
        af_check("projection recovery topology",rc == 0,&fails);
        double before_bad = 0, after_bad = 0; af_sd_energy(ref,patch.faces,patch.nf,field,&before_bad);
        af_check("projection recovery begins outside its applicable metric gate",mild ? before_bad == 0 : before_bad > 0,&fails);
        if (!rc) af_projection_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,&topo,field,30,&st);
        for (size_t k = 0; k < 2*patch.nv; k++) field[k] = (float)field[k];
        double energy = af_sd_energy(ref,patch.faces,patch.nf,field,&after_bad);
        af_check("source projection repairs all original faces",after_bad == 0 && isfinite(energy) && energy < 1e-6*st.area3d,&fails);
        af_check("source projection preserves original geometry",!memcmp(original,patch.xyz,3*patch.nv*sizeof(float)) && !memcmp(original_faces,patch.faces,3*patch.nf*sizeof(int32_t)),&fails);
        AsmContacts *query = AsmContacts_new(arena,patch.nv,patch.faces,patch.nf,field,1e-7); AsmContactStats contacts;
        af_check("projection cache has no contacts",query && !AsmContacts_measure(query,field,NULL,NULL,NULL,&contacts) && !contacts.pairs,&fails);
        double *healthy = ARENA_ALLOC(arena,2*patch.nv*sizeof(double)); memcpy(healthy,field,2*patch.nv*sizeof(double));
        if (!rc) af_projection_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,&topo,field,30,&st);
        af_check("healthy map is unchanged",!memcmp(healthy,field,2*patch.nv*sizeof(double)),&fails);
        Arena_dispose(&arena);
    }
    {
        /* Projecting a nearly complete cylinder folds its far side. That
         * candidate must not replace a valid, imperfect intrinsic map. */
        Arena_T arena = Arena_new(); AfFix patch; AfTopo topo;
        af_fix_grid(arena,24,8,240,100,af_fn_cyl,0,0,0,0,&patch);
        double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof(double));
        for (int j = 0; j <= 8; j++) for (int i = 0; i <= 24; i++) { size_t v = (size_t)j*25+i; field[2*v] = i*5.; field[2*v+1] = j*12.5; }
        double *saved = ARENA_ALLOC(arena,2*patch.nv*sizeof(double)); memcpy(saved,field,2*patch.nv*sizeof(double));
        AsmFlattenStats st = {0}; int rc = af_topology(arena,patch.xyz,patch.nv,patch.faces,patch.nf,&topo);
        af_check("folded projection control topology",rc == 0,&fails);
        if (!rc) af_projection_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,&topo,field,30,&st);
        af_check("folded source projection refused",!memcmp(saved,field,2*patch.nv*sizeof(double)),&fails);
        Arena_dispose(&arena);
    }
    return fails;
}

static int af_band_selftest(void)
{
    int fails = 0;
    {
        Arena_T arena = Arena_new();
        const float xyz[9] = {0,0,0, 1,0,0, 0,1,0}; const int32_t faces[3] = {0,1,2};
        AfRef ref; af_reference(xyz,faces,1,&ref);
        size_t active[1] = {0}, vertices[3] = {0,1,2}; int32_t index[3] = {0,1,2};
        double seed[6] = {0,0, 1.4,.25, .2,.6}, scale[3] = {1,2,3}, trial[6];
        double x[6] = {0}, gradient[6], temporary[6];
        AfBand band = {&ref,faces,active,vertices,index,1,3,seed,scale,trial};
        double value = af_band_loss(&band,x,gradient); int ok = value > 0 && isfinite(value);
        for (int i = 0; i < 6; i++) {
            x[i] = 1e-6; double plus = af_band_loss(&band,x,temporary);
            x[i] = -1e-6; double minus = af_band_loss(&band,x,temporary); x[i] = 0;
            double numerical = (plus-minus)/2e-6;
            if (fabs(numerical-gradient[i]) > 1e-6*(1+fabs(numerical))) ok = 0;
        }
        af_check("local original-metric gradient",ok,&fails);
        Arena_dispose(&arena);
    }
    for (int shifted = 0; shifted < 2; shifted++) for (int hole = 0; hole < 2; hole++) {
        Arena_T arena = Arena_new(); AfFix patch;
        af_fix_grid(arena,12,8,12,8,af_fn_plane,hole,6,4,1.5,&patch);
        double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof *field);
        for (size_t v = 0; v < patch.nv; v++) {
            double x = patch.xyz[3*v+2], y = patch.xyz[3*v+1];
            field[2*v] = (shifted ? 1e6 : 0)+(x <= 6 ? x : 6+.4*(x-6));
            field[2*v+1] = (shifted ? -2e6 : 0)+y;
        }
        float *original = ARENA_ALLOC(arena,3*patch.nv*sizeof *original); memcpy(original,patch.xyz,3*patch.nv*sizeof *original);
        int32_t *original_faces = ARENA_ALLOC(arena,3*patch.nf*sizeof *original_faces); memcpy(original_faces,patch.faces,3*patch.nf*sizeof *original_faces);
        AfRef *ref = ARENA_ALLOC(arena,patch.nf*sizeof *ref); af_reference(patch.xyz,patch.faces,patch.nf,ref);
        double bad = 0; af_sd_energy(ref,patch.faces,patch.nf,field,&bad);
        af_check("local metric control starts damaged",bad > 0,&fails);
        double *prior = ARENA_ALLOC(arena,2*patch.nv*sizeof *prior); memcpy(prior,field,2*patch.nv*sizeof *prior);
        AsmFlattenStats st = {0}; af_band_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,field,30,&st);
        double *encoded = ARENA_ALLOC(arena,2*patch.nv*sizeof *encoded);
        int certified = af_band_certificate(arena,ref,patch.faces,patch.nf,patch.nv,field,encoded);
        /* At a million-voxel gauge the float lattice is too coarse for the
         * nominal proposal margin to guarantee recovery. Refusal must keep
         * the full old map; it must not leak a partially repaired iterate. */
        af_check("local recovery certifies the map or preserves coarse-gauge input",certified || (shifted && !memcmp(prior,field,2*patch.nv*sizeof *prior)),&fails);
        af_check("local recovery preserves original geometry",!memcmp(original,patch.xyz,3*patch.nv*sizeof *original) && !memcmp(original_faces,patch.faces,3*patch.nf*sizeof *original_faces),&fails);
        memcpy(encoded,field,2*patch.nv*sizeof *encoded);
        if (certified) af_band_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,field,30,&st);
        af_check("healthy local map remains exact",!memcmp(encoded,field,2*patch.nv*sizeof *encoded),&fails);
        Arena_dispose(&arena);
    }
    {
        /* A very sharp cone fan cannot put its apex inside this short rim
         * while keeping every source triangle in the band. Refuse the whole
         * proposal, including every intermediate local optimizer step. */
        Arena_T arena = Arena_new(); AsmFlattenStats st = {0};
        const float xyz[12] = {0,0,10, 1,0,0, -.5f,.8660254f,0, -.5f,-.8660254f,0};
        const int32_t faces[9] = {0,1,2, 0,2,3, 0,3,1};
        double field[8] = {0,0, 1,0, -.5,.8660254, -.5,-.8660254}, before[8]; memcpy(before,field,sizeof before);
        af_band_recover(arena,xyz,4,faces,3,field,1,&st);
        af_check("infeasible local certificate preserves prior map",!memcmp(before,field,sizeof before),&fails);
        Arena_dispose(&arena);
    }
    {
        /* A map outside the band on all 768 faces is past the measured recovery budget
         * (ASM_FLATTEN_BAND_RECOVER_MAX_BAD): no step is taken and the map stays exact. */
        Arena_T arena = Arena_new(); AfFix patch;
        af_fix_grid(arena,24,16,24,16,af_fn_plane,0,0,0,0,&patch);
        double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof *field), *before = ARENA_ALLOC(arena,2*patch.nv*sizeof *before);
        for (size_t v = 0; v < patch.nv; v++) { field[2*v] = .4*patch.xyz[3*v+2]; field[2*v+1] = .4*patch.xyz[3*v+1]; }
        memcpy(before,field,2*patch.nv*sizeof *before);
        AsmFlattenStats st = {0}; af_band_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,field,30,&st);
        af_check("hopeless local recovery is not attempted",patch.nf > ASM_FLATTEN_BAND_RECOVER_MAX_BAD &&
                 st.metric_refine_iters == 0 && !memcmp(before,field,2*patch.nv*sizeof *before),&fails);
        Arena_dispose(&arena);
    }
    af_check("capped conformal seed of a disk is the conformal seed",
             af_seed_effective_mode(1,1) == 3 && af_seed_effective_mode(1,2) == 1 && af_seed_effective_mode(2,1) == 2 &&
             af_seed_effective_mode(3,1) == 3 && af_seed_effective_mode(0,1) == 0,&fails);
    /* the stall stop: a loss falling geometrically never stalls; a flat or crawling one stalls right after its window;
     * an accepted recovery is the same with the stop on */
    {
        double w0[4], w1[4], w2[4]; int first[3] = {0,0,0};
        for (int s = 1; s <= 40; s++) {
            if (af_band_stalled(w0,4,s,ldexp(1.0,-s)) && !first[0]) first[0] = s;
            if (af_band_stalled(w1,4,s,1.0) && !first[1]) first[1] = s;
            if (af_band_stalled(w2,4,s,1.0-1e-6*s) && !first[2]) first[2] = s;
        }
        /* the restricted certificate (AfBandFast): the damaged-grid controls recover to the same bits in every mode, and
         * verify counts no mismatch */
        int same = 1; double mism = 0, checks = 0;
        for (int shifted = 0; shifted < 2; shifted++) for (int hole = 0; hole < 2; hole++) {
            double *got[3] = {NULL, NULL, NULL}; size_t nv = 0;
            Arena_T keep = Arena_new();
            for (int mode = 0; mode < 3; mode++) {
                Arena_T arena = Arena_new(); AfFix patch;
                af_fix_grid(arena,12,8,12,8,af_fn_plane,hole,6,4,1.5,&patch);
                double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof *field);
                for (size_t v = 0; v < patch.nv; v++) {
                    double x = patch.xyz[3*v+2], y = patch.xyz[3*v+1];
                    field[2*v] = (shifted ? 1e6 : 0)+(x <= 6 ? x : 6+.4*(x-6));
                    field[2*v+1] = (shifted ? -2e6 : 0)+y;
                }
                double before[ASM_FLATTEN_PROFILE_STEPS]; AsmFlatten_profile_take(before);
                af_band_fast_force = mode;
                AsmFlattenStats st = {0}; af_band_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,field,30,&st);
                af_band_fast_force = -1;
                double after[ASM_FLATTEN_PROFILE_STEPS]; AsmFlatten_profile_take(after);
                mism += after[AF_PROF_BAND_FAST_MISMATCHES]; checks += after[AF_PROF_BAND_FAST_CHECKS];
                nv = patch.nv;
                got[mode] = ARENA_ALLOC(keep,2*nv*sizeof *got[mode]); memcpy(got[mode],field,2*nv*sizeof *got[mode]);
                Arena_dispose(&arena);
            }
            for (int mode = 1; mode < 3; mode++) if (memcmp(got[0],got[mode],2*nv*sizeof *got[0])) same = 0;
            Arena_dispose(&keep);
        }
        af_check("band certificate restricted to the moved faces: the same maps in every mode, verify finds no mismatch",
                 same && mism == 0 && checks > 0,&fails);
        af_check("band stall: a falling loss never stalls, a flat or crawling one after its window",
                 first[0] == 0 && first[1] == 5 && first[2] == 5 && !af_band_stalled(w0,0,9,1.0),&fails);
    }
    for (int hole = 0; hole < 2; hole++) {
        Arena_T arena = Arena_new(); double *out[2] = {NULL,NULL}; size_t nv = 0; int iters[2] = {0,0};
        for (int on = 0; on < 2; on++) {
            AfFix patch; af_fix_grid(arena,12,8,12,8,af_fn_plane,hole,6,4,1.5,&patch);
            double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof *field);
            for (size_t v = 0; v < patch.nv; v++) {
                double x = patch.xyz[3*v+2], y = patch.xyz[3*v+1];
                field[2*v] = x <= 6 ? x : 6+.4*(x-6); field[2*v+1] = y;
            }
            int saved = af_band_stall; af_band_stall = on ? 16 : 0;
            AsmFlattenStats st = {0}; af_band_recover(arena,patch.xyz,patch.nv,patch.faces,patch.nf,field,30,&st);
            af_band_stall = saved;
            out[on] = field; nv = patch.nv; iters[on] = st.metric_refine_iters;
        }
        af_check("band stall: an accepted recovery is the same with the stop on",
                 nv && !memcmp(out[0],out[1],2*nv*sizeof *out[0]) && iters[0] == iters[1],&fails);
        Arena_dispose(&arena);
    }
    return fails;
}

static int af_solver_selftest(void)
{
    /* The rescue's direct solves factor a symmetric matrix once and agree with the historical PCG;
     * a non-symmetric matrix, and every solve outside the rescue, stays on PCG. */
    enum { N = 60 };
    int fails = 0;
    Arena_T arena = Arena_new();
    int32_t *off = ARENA_ALLOC(arena, (N+1)*sizeof *off), *col = ARENA_ALLOC(arena, 2*N*sizeof *col);
    double *val = ARENA_ALLOC(arena, 2*N*sizeof *val), *diag = ARENA_ALLOC(arena, N*sizeof *diag);
    int32_t k = 0;
    for (int i = 0; i < N; i++) {
        off[i] = k; diag[i] = 2.0 + 1e-3*i;
        if (i > 0) { col[k] = i-1; val[k] = -1.0; k++; }
        if (i < N-1) { col[k] = i+1; val[k] = -1.0; k++; }
    }
    off[N] = k;
    AfMat m = { N, off, col, val, diag };
    double b[N], x0[N], x1[N], r[N], z[N], p[N], q[N];
    for (int i = 0; i < N; i++) { b[i] = sin(.3*i) + .1*i; x0[i] = 0.0; x1[i] = 0.0; }
    int pcg = af_pcg(&m, b, x0, r, z, p, q, 1e-13, 10000);
    int prev = af_direct;
    af_direct = 1;
    AfSolver s; af_solver_init(arena, &s, &m);
    int factored = s.f != NULL;
    int direct = af_solver_solve(&s, b, x1, r, z, p, q, 1e-10, 10000);
    af_solver_free(&s);
    double err = 0.0;
    for (int i = 0; i < N; i++) err = fmax(err, fabs(x0[i] - x1[i]));
    af_check("rescue direct solve factors the SPD matrix and matches PCG",
             pcg == 0 && factored && direct == 0 && err < 1e-8, &fails);
    val[0] = -.5;                                  /* (0,1) no longer equals (1,0) */
    af_solver_init(arena, &s, &m);
    af_check("non-symmetric matrix stays on PCG", s.f == NULL, &fails);
    af_solver_free(&s);
    af_direct = 0;
    val[0] = -1.0;
    af_solver_init(arena, &s, &m);
    af_check("with the direct path off nothing is factored (historical PCG)", s.f == NULL, &fails);
    af_solver_free(&s);
    af_direct = prev;
    af_check("the clean stage's default is the configured direct path", prev == ASM_FLATTEN_DIRECT, &fails);
    Arena_dispose(&arena);
    return fails;
}

static int af_projection_area_selftest(void)
{
    /* Removing a four-percent severe failure cannot create a new chart
     * quality failure by damaging eight percent of previously good area. */
    const float xyz[]={0,0,0,176,0,0,0,1,0, 200,0,0,216,0,0,200,1,0, 220,0,0,228,0,0,220,1,0};
    const int32_t faces[]={0,1,2,3,4,5,6,7,8};
    double uv[]={0,0,176,0,0,1, 200,0,216,0,200,1, 220,0,231.2,0,220,1};
    double candidate[]={0,0,176,0,0,1, 200,0,217.76,0,200,1, 220,0,228.88,0,220,1};
    double before[18],encoded[18];memcpy(before,uv,sizeof uv);
    Arena_T arena=Arena_new();AfRef ref[3];af_reference(xyz,faces,3,ref);
    double bad=0,energy=af_sd_energy(ref,faces,3,uv,&bad);int fails=0;
    af_check("area-quality control begins with four percent strict failures",bad==4,&fails);
    int accepted=af_recovery_candidate(arena,ref,faces,3,9,candidate,encoded,uv,&energy,&bad);
    af_check("projection preserves the narrower chart-area budget",!accepted && !memcmp(before,uv,sizeof uv),&fails);
    Arena_dispose(&arena);return fails;
}
static int af_projected_chart_selftest(void)
{
    int fails=0;Arena_T arena=Arena_new();AfFix fx;AsmFlattenStats st;
    for (int hole=0;hole<2;hole++) {
        af_fix_grid(arena,12,8,120,80,af_fn_plane,hole,6,4,1.5,&fx);
        for (size_t v=0;v<fx.nv;v++) {
            double y=fx.xyz[3*v+1],x=fx.xyz[3*v+2];
            fx.xyz[3*v]=9000+(float)(0.6*x);fx.xyz[3*v+1]=4000+(float)y;fx.xyz[3*v+2]=3000+(float)(0.8*x);
        }
        float *uv=ARENA_ALLOC(arena,2*fx.nv*sizeof(float)),*again=ARENA_ALLOC(arena,2*fx.nv*sizeof(float));
        af_check("translated tilted planar projection certifies",!AsmFlatten_chart_projected(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,uv,&st) &&
                 st.ok && st.seed_mode==4 && !st.arap_iters && st.metric_refine_iters>0 && st.stress_frac==0 &&
                 af_chart_certified(fx.xyz,fx.faces,fx.nf,uv),&fails);
        af_check("source projection is deterministic",!AsmFlatten_chart_projected(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,again,&st) &&
                 !memcmp(uv,again,2*fx.nv*sizeof(float)),&fails);
        for (size_t f=0;f<fx.nf;f++) {int32_t swap=fx.faces[3*f];fx.faces[3*f]=fx.faces[3*f+1];fx.faces[3*f+1]=swap;}
        af_check("source projection respects reversed face winding",!AsmFlatten_chart_projected(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,again,&st) &&
                 af_chart_certified(fx.xyz,fx.faces,fx.nf,again),&fails);
    }
    af_fix_grid(arena,12,8,10,80,af_fn_cyl,0,0,0,0,&fx);
    float *uv=ARENA_ALLOC(arena,2*fx.nv*sizeof(float));
    af_check("gentle source curvature passes the encoded band",!AsmFlatten_chart_projected(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,uv,&st) &&
             st.sigma_lo>=.95 && st.sigma_hi<=1.05,&fails);
    af_fix_grid(arena,24,10,125,100,af_fn_cyl,0,0,0,0,&fx);uv=ARENA_ALLOC(arena,2*fx.nv*sizeof(float));
    {
        int projected_rc=AsmFlatten_chart_projected(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,uv,&st);
        af_check("curved projection is refined by SLIM or refused",
                 projected_rc ? !st.ok : st.ok && st.metric_refine_iters>0 &&
                 af_chart_certified(fx.xyz,fx.faces,fx.nf,uv),&fails);
    }
    af_check("refused projection leaves normal recovery available",!AsmFlatten_chart(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,80,uv,&st),&fails);
    af_fix_grid(arena,30,8,120+6*AF_PI,40,af_fn_uturn,0,0,0,0,&fx);uv=ARENA_ALLOC(arena,2*fx.nv*sizeof(float));
    af_check("folded-back material cannot use source projection",AsmFlatten_chart_projected(arena,fx.xyz,fx.nv,fx.faces,fx.nf,.05,uv,&st)!=0,&fails);
    {
        float xyz[]={0,0,0,1,0,0,0,1,0},out[6];int32_t f[]={0,1,2};
        f[2]=3;af_check("projection rejects invalid source indices",AsmFlatten_chart_projected(arena,xyz,3,f,1,.05,out,&st)!=0,&fails);f[2]=2;
        xyz[8]=NAN;af_check("projection rejects nonfinite geometry",AsmFlatten_chart_projected(arena,xyz,3,f,1,.05,out,&st)!=0,&fails);xyz[8]=0;
        xyz[7]=1e-7f;af_check("projection rejects source slivers",AsmFlatten_chart_projected(arena,xyz,3,f,1,.05,out,&st)!=0,&fails);xyz[7]=1;
        AsmFlatten_set_deadline(ves_clock_sec()-1);
        af_check("projection respects the flattening deadline",AsmFlatten_chart_projected(arena,xyz,3,f,1,.05,out,&st)!=0,&fails);
        AsmFlatten_set_deadline(0);
    }
    Arena_dispose(&arena);return fails;
}

/* The recovery seeds (AsmFlatten_recovery_seeds) over a set of fixtures, through both entry points: the recovery pass
 * runs exactly when seed 0 fails, is counted (and its certified passes), and with the seeds off the entry point is seed 0
 * alone. Under the chart certificate the non-developable fixtures fail seed 0, so the counted path is exercised. */
static int af_recovery_seeds_selftest(void)
{
    int fails = 0, exercised = 0;
    Arena_T arena = Arena_new();
    static const struct { const char *name; int nx, ny; double sx, sy; void (*fn)(double, double, float *); int hole; double hx, hy, hr; } fix[] = {
        {"plane with a hole", 12, 8, 120.0, 80.0, af_fn_plane, 1, 6.0, 4.0, 1.5},
        {"u-turn strip", 72, 16, 120.0 + 6.0 * AF_PI, 40.0, af_fn_uturn, 0, 0, 0, 0},
        {"cone", 24, 12, 100.0, 80.0, af_fn_cone, 0, 0, 0, 0},
        {"dome", 20, 20, 100.0, 100.0, af_fn_dome, 0, 0, 0, 0},
        {"sphere cap", 20, 20, 100.0, 100.0, af_fn_sphere, 0, 0, 0, 0},
    };
    for (size_t k = 0; k < sizeof fix / sizeof fix[0]; k++) {
        for (int certify = 0; certify < 2; certify++) {
            Arena_Mark mark = Arena_save(arena);
            AfFix fx;
            af_fix_grid(arena, fix[k].nx, fix[k].ny, fix[k].sx, fix[k].sy, fix[k].fn, fix[k].hole, fix[k].hx, fix[k].hy, fix[k].hr, &fx);
            float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
            AsmFlattenStats st;
            double p[ASM_FLATTEN_PROFILE_STEPS];
            AsmFlatten_profile_take(p);
            int seed0 = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, ASM_FLATTEN_CONFORMAL_RECOVERY, 0, certify,
                                         uv, &st) == 0;
            AsmFlatten_profile_take(p);
            int on = (certify ? AsmFlatten_chart_certified(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st)
                              : AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st)) == 0;
            AsmFlatten_profile_take(p);
            double runs = p[AF_PROF_RECOVERIES], won = p[AF_PROF_RECOVERED], timed = p[AF_PROF_RECOVERY];
            double tile = p[AF_PROF_TILE_RECOVERY] + p[AF_PROF_TILE_RECOVERED];
            AsmFlatten_recovery_seeds(0);
            int off = (certify ? AsmFlatten_chart_certified(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st)
                               : AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &st)) == 0;
            AsmFlatten_profile_take(p);
            AsmFlatten_recovery_seeds(ASM_FLATTEN_RECOVERY_SEEDS);
            exercised += !seed0;
            fprintf(stderr, "  asm_flatten selftest: recovery seeds, %s%s: seed 0 %s, recovery passes %g (certified %g), with them %s, "
                    "without them %s\n", fix[k].name, certify ? " (certified)" : "", seed0 ? "maps" : "fails", runs, won,
                    on ? "maps" : "fails", off ? "maps" : "fails");
            af_check("recovery seeds: one counted pass exactly when seed 0 fails, seed 0 alone when off",
                     runs == (seed0 ? 0.0 : 1.0) && won == (seed0 ? 0.0 : (double)on) && (seed0 ? on : 1) && off == seed0 &&
                     (runs == 0.0 || timed > 0.0) && tile == 0.0 && p[AF_PROF_RECOVERIES] == 0.0, &fails);
            Arena_restore(arena, mark);
        }
    }
    af_check("recovery seeds: some fixture fails seed 0 (the counted path ran)", exercised > 0, &fails);
    Arena_dispose(&arena);
    return fails;
}

int AsmFlatten_selftest(void)
{
    int fails = SlimRefine_selftest()+af_slim_primary_selftest()+af_projection_recovery_selftest()+af_band_selftest()+af_solver_selftest()+af_projection_area_selftest()+af_pinch_selftest()+
                af_crumple_selftest()+af_projected_chart_selftest()+af_recovery_seeds_selftest();
    Arena_T arena = Arena_new();
    AfFix fx;
    AsmFlattenStats st;
    float *uv;

    {
        /* Two damaged corner faces occupy less than one percent of this
         * otherwise isometric sheet. The area gate used to skip them. */
        AfFix patch; af_fix_grid(arena,20,20,20,20,af_fn_plane,0,0,0,0,&patch);
        AfRef *ref = ARENA_ALLOC(arena,patch.nf*sizeof(AfRef));
        af_reference(patch.xyz,patch.faces,patch.nf,ref);
        double *field = ARENA_ALLOC(arena,2*patch.nv*sizeof(double));
        double area = 0;
        for (size_t f = 0; f < patch.nf; f++) area += ref[f].area;
        for (size_t v = 0; v < patch.nv; v++) { field[2*v] = patch.xyz[3*v+2]; field[2*v+1] = patch.xyz[3*v+1]; }
        field[2*(patch.nv-1)] += .5;
        double before_bad = 0, after_bad = 0;
        double before = af_sd_energy(ref,patch.faces,patch.nf,field,&before_bad);
        af_check("small damaged patch is below old area gate",before_bad > 0 && before_bad < .01*area,&fails);
        AsmFlattenStats refined = {0};
        af_metric_continue(arena,patch.xyz,patch.nv,patch.faces,patch.nf,field,area,30,&refined);
        for (size_t k = 0; k < 2*patch.nv; k++) field[k] = (float)field[k];
        double after = af_sd_energy(ref,patch.faces,patch.nf,field,&after_bad);
        af_check("small damaged patch repaired",refined.metric_refine_iters > 0 && after < before && after_bad == 0,&fails);
        af_check("small patch stored field remains oriented",UvGuard_mesh(field,patch.faces,patch.nf),&fails);
    }

    /* A strip wrapped through more than a full turn has positive faces but
     * overlaps itself. Boundary feasibility must be an independent guard. */
    {
        AfFix strip; AfTopo topo;
        af_fix_grid(arena,20,1,1,1,af_fn_plane,0,0,0,0,&strip);
        af_check("boundary control topology",af_topology(arena,strip.xyz,strip.nv,strip.faces,strip.nf,&topo) == 0,&fails);
        double *field = ARENA_ALLOC(arena,2*strip.nv*sizeof(double));
        for (size_t v = 0; v < strip.nv; v++) { field[2*v] = strip.xyz[3*v+2]; field[2*v+1] = strip.xyz[3*v+1]; }
        AfBoundaryQuery boundary = af_boundary_query(arena,&topo,strip.faces,strip.nf,field), *boxes = &boundary;
        uint8_t *blocked = ARENA_CALLOC(arena,strip.nv,1);
        for (int wrap = 0; wrap < 2; wrap++) {
            for (size_t v = 0; v < strip.nv; v++) {
                double angle = -(wrap ? 2.5 : .75)*AF_PI*strip.xyz[3*v+2], radius = 1+strip.xyz[3*v+1];
                field[2*v] = radius*cos(angle); field[2*v+1] = radius*sin(angle);
            }
            af_check("wrapped strip faces positive",UvGuard_mesh(field,strip.faces,strip.nf),&fails);
            af_check("wrapped boundary independently checked",af_boundary_clear(&topo,field,boxes,blocked) == !wrap,&fails);
        }
        size_t count = 0; for (size_t v = 0; v < strip.nv; v++) count += blocked[v] != 0;
        af_check("boundary contacts mark incident vertices",count >= 4 && count < strip.nv,&fails);
    }
    {
        /* Two boundary banks can touch without overlapping material. A
         * segment-intersection guard used to freeze such valid proposals. */
        int32_t faces[] = {0,1,2,0,2,3,4,5,6,4,6,7};
        double field[] = {0,0,1,0,1,1,0,1,1,0,2,0,2,1,1,1};
        uint8_t flags[] = {1,1,1,1,1,1,1,1}; AfTopo topo = {0};
        topo.nv = 8; topo.on_boundary = flags;
        AfBoundaryQuery q = af_boundary_query(arena,&topo,faces,4,field);
        af_check("touching boundary banks allowed",af_boundary_clear(&topo,field,&q,NULL),&fails);
        for (size_t v = 4; v < 8; v++) field[2*v] -= .25;
        af_check("overlapping boundary banks refused",!af_boundary_clear(&topo,field,&q,NULL),&fails);
    }

    /* Positive endpoints alone miss an inversion and re-inversion along
     * the proposed step. Also exercise reflection, collapse and translation. */
    {
        int32_t face[] = {0,1,2};
        double a[] = {0,0, 1,0, 0,1}, b[] = {0,0, -1,0, 0,-1};
        af_check("two-root endpoint is oriented",UvGuard_mesh(b,face,1),&fails);
        af_check("two-root step refused",!UvGuard_interval(a,b,face,1),&fails);
        af_check("bounded step before fold accepted",UvGuard_interval(a,b,face,.25),&fails);
        b[5] = 1;
        af_check("reflected endpoint refused",!UvGuard_interval(a,b,face,1),&fails);
        b[2] = 0;
        af_check("collapsed endpoint refused",!UvGuard_interval(a,b,face,1),&fails);
        for (size_t i = 0; i < 6; i++) b[i] = a[i]+1024;
        af_check("rigid translation accepted",UvGuard_interval(a,b,face,1),&fails);
    }

    /* Thin obtuse faces still define a positive metric. Independent cot
     * clipping can make the local energy negative; subtracting squared
     * lengths can also erase the height of a nondegenerate thin face. */
    for (int mirror = 0; mirror < 2; mirror++) for (int thin = 0; thin < 2; thin++) {
        float height = thin ? 1e-8f : .01f;
        float xyz[] = {0,0,0, 1,0,0, -1,height,0}; int32_t face[] = {0,1,2};
        if (mirror) xyz[7] = -xyz[7];
        AfRef reference; af_reference(xyz,face,1,&reference);
        double energy = reference.cot[0]+4*reference.cot[1]+reference.cot[2];
        int ok = energy >= -1e-12 && fabs(reference.area-.5*height) <= 1e-6*height;
        if (!ok) { fprintf(stderr,"  asm_flatten selftest FAIL: obtuse thin face mirror %d thin %d, energy %.9g area %.9g expected %.9g\n",mirror,thin,energy,reference.area,.5*height); fails++; }
    }
    {
        /* CG must reject a negative-curvature direction even when solving
         * the resulting indefinite linear equation is numerically easy. */
        int32_t off[] = {0,0}, col[] = {0}; double diag[] = {-1}, val[] = {0};
        AfMat matrix = {1,off,col,val,diag}; double b[] = {1}, x[] = {0}, r[1], z[1], p[1], q[1];
        af_check("negative curvature refused",af_pcg(&matrix,b,x,r,z,p,q,1e-9,4) != 0,&fails);
    }

    /* 1. planar grid: exact isometry */
    af_fix_grid(arena, 12, 8, 120.0, 80.0, af_fn_plane, 0, 0, 0, 0, &fx);
    uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    af_check("plane flattens", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 50, uv, &st) == 0, &fails);
    af_check("plane sigma ~1", st.ok && st.sigma_lo > 0.999 && st.sigma_hi < 1.001, &fails);
    af_check("plane no flips", st.n_flipped == 0, &fails);
    af_check("plane area", fabs(st.area_uv - st.area3d) < 1e-3 * st.area3d, &fails);
    af_check("plane one loop", st.n_boundary_loops == 1, &fails);

    /* 2. half cylinder: developable */
    af_fix_grid(arena, 24, 10, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);
    uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    af_check("cylinder flattens", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, uv, &st) == 0, &fails);
    af_check("cylinder sigma", st.ok && st.sigma_lo > 0.99 && st.sigma_hi < 1.01, &fails);
    af_check("cylinder no flips", st.n_flipped == 0, &fails);
    af_check("cylinder stress 0", st.stress_frac == 0.0, &fails);

    /* 3. cone patch: developable */
    af_fix_grid(arena, 24, 12, 100.0, 80.0, af_fn_cone, 0, 0, 0, 0, &fx);
    uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    af_check("cone flattens", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, uv, &st) == 0, &fails);
    af_check("cone sigma", st.ok && st.sigma_lo > 0.98 && st.sigma_hi < 1.02, &fails);
    af_check("cone no flips", st.n_flipped == 0, &fails);

    /* 4. holed rectangle on a cylinder: two loops, one capped */
    af_fix_grid(arena, 24, 12, 125.0, 120.0, af_fn_cyl, 1, 12.0, 6.0, 2.6, &fx);
    uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    af_check("holed flattens", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, uv, &st) == 0, &fails);
    af_check("holed two loops", st.n_boundary_loops == 2 && st.n_holes_capped == 1, &fails);
    af_check("holed sigma", st.ok && st.sigma_lo > 0.98 && st.sigma_hi < 1.02, &fails);
    af_check("holed no flips", st.n_flipped == 0, &fails);

    /* 5. spherical cap: not developable, must be stressed at band 0.02 */
    af_fix_grid(arena, 20, 20, 100.0, 100.0, af_fn_sphere, 0, 0, 0, 0, &fx);
    uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    af_check("sphere flattens", AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.02, 80, uv, &st) == 0, &fails);
    af_check("sphere is stressed", st.ok && st.stress_frac > 0.2, &fails);
    af_check("sphere no flips", st.n_flipped == 0, &fails);
    /* a rescue returns only certified maps */
    af_check("certified rescue is certified or refused",
             AsmFlatten_chart_certified(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.02, 80, uv, &st) == 0 ?
             af_chart_certified(fx.xyz, fx.faces, fx.nf, uv) : st.fail_reason != ASM_FLAT_OK, &fails);
    /* 5b. a cap too curved for the audit's chart metric: the uncertified refinement keeps its map,
     * a certified caller refuses it before the self-contact walk (stage 6, no contact count) */
    af_fix_grid(arena, 20, 20, 100.0, 100.0, af_fn_dome, 0, 0, 0, 0, &fx);
    uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
    {
        AsmFlattenStats su, sc;
        int ru = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, ASM_FLATTEN_CONFORMAL_RECOVERY, 0, 0, uv, &su);
        int uncertified = ru == 0 && !af_chart_certified(fx.xyz, fx.faces, fx.nf, uv);
        int rc = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, ASM_FLATTEN_CONFORMAL_RECOVERY, 0, 1, uv, &sc);
        af_check("certify refuses an over-curved cap before the contact walk",
                 uncertified && rc != 0 && sc.fail_stage == 6 && sc.fail_contacts == 0, &fails);
    }

    /* 6. closed tetrahedron: no boundary -> refused */
    {
        float tet[12] = { 0,0,0,  0,0,10,  0,10,0,  10,0,0 };
        int32_t tf[12] = { 0,2,1,  0,1,3,  0,3,2,  1,2,3 };
        float tuv[8];
        af_check("tetra refused", AsmFlatten_chart(arena, tet, 4, tf, 4, 0.05, 10, tuv, &st) != 0
                 && st.fail_reason == ASM_FLAT_NO_BOUNDARY, &fails);
    }
    /* 7. determinism: same input twice gives identical uv */
    {
        af_fix_grid(arena, 10, 6, 60.0, 40.0, af_fn_cyl, 0, 0, 0, 0, &fx);
        float *a = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        float *b = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlattenStats s2;
        AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 50, a, &st);
        AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 50, b, &s2);
        af_check("deterministic", memcmp(a, b, fx.nv * 2 * sizeof(float)) == 0, &fails);
    }
    /* 8. a crushed-scroll turn: the conformal seed recovers the isometric
     * flattening at the production iteration cap; the Tutte-only path is
     * reported for the record */
    {
        af_fix_grid(arena, 72, 16, 120.0 + 6.0 * AF_PI, 40.0, af_fn_uturn, 0, 0, 0, 0, &fx);
        float *a = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        float *b = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlattenStats base;
        int rb = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 0, 0, 0, a, &base);
        int rc = af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 1, 0, 0, b, &st);
        fprintf(stderr, "  asm_flatten selftest: U-turn Tutte-only rc %d stress %.4f sigma [%.4f, %.4f]; "
                        "with conformal seed rc %d stress %.4f sigma [%.4f, %.4f]\n",
                rb, base.stress_frac, base.sigma_lo, base.sigma_hi, rc, st.stress_frac, st.sigma_lo, st.sigma_hi);
        af_check("U-turn flattens", rc == 0 && st.ok, &fails);
        af_check("U-turn isometric", st.stress_frac == 0.0 && st.sigma_lo > 0.99 && st.sigma_hi < 1.01, &fails);
        af_check("U-turn no flips", st.n_flipped == 0, &fails);
    }
    /* 9. a chart already inside the band is bitwise unchanged by the seed */
    {
        af_fix_grid(arena, 24, 10, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);
        float *a = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        float *b = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlattenStats s2;
        af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, 0, 0, 0, a, &s2);
        af_flatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 80, 1, 0, 0, b, &st);
        af_check("conformal seed inert inside the band",
                 s2.stress_frac == 0.0 && memcmp(a, b, fx.nv * 2 * sizeof(float)) == 0, &fails);
    }
    /* 10. the tiling probe: a developable sheet (a cylinder piece) in small tiles certifies every tile
     * and its whole area; a tile size above the chart is one tile. */
    {
        af_fix_grid(arena, 24, 10, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);
        AsmTileProbe tp;
        int rc = AsmFlatten_tile_probe(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 1, &tp);
        af_check("tiling probe certifies a developable sheet", rc == 0 && tp.tiles > 1 && tp.failed_tiles == 0 &&
                 tp.certified_faces == fx.nf && fabs(tp.certified_area - tp.area) <= 1e-6 * tp.area, &fails);
        af_check("regrow rejoins a developable sheet's tiles into one piece", tp.pieces == 1 && tp.union_refused == 0 &&
                 tp.union_attempts == tp.certified_tiles - 1 && fabs(tp.largest_area - tp.area) <= 1e-6 * tp.area, &fails);
        rc = AsmFlatten_tile_probe(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 2, &tp);
        af_check("warm regrow rejoins it too, every union seeded by the stitch", rc == 0 && tp.pieces == 1 &&
                 tp.union_refused == 0 && tp.warm_seeded == tp.union_attempts && !tp.warm_folded &&
                 fabs(tp.largest_area - tp.area) <= 1e-6 * tp.area, &fails);
        rc = AsmFlatten_tile_probe(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, fx.nf + 1, 16, -1.0, 0, &tp);
        af_check("tiling probe: one tile when the size allows", rc == 0 && tp.tiles == 1 && tp.certified_tiles == 1, &fails);
        /* stitch-first: on a developable sheet the stitched union certifies as it stands, so every union is
         * accepted without ARAP and the sheet is one piece again */
        AfTiles st10;
        rc = af_tile_run(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 2, 1, 10, 0, 0, 1, 0, 0, NULL, NULL, 0, &st10, &tp);
        af_check("stitch-first regrow: one piece, unions accepted on the stitch", rc == 0 && tp.pieces == 1 && tp.union_refused == 0 &&
                 tp.stitch_accepted >= 1 && tp.stitch_accepted <= tp.union_attempts &&
                 fabs(tp.largest_area - tp.area) <= 1e-6 * tp.area, &fails);
        if (!(rc == 0 && tp.pieces == 1 && tp.stitch_accepted >= 1))
            fprintf(stderr, "  stitch-first control: rc %d pieces %zu unions %zu refused %zu stitch-accepted %zu\n",
                    rc, tp.pieces, tp.union_attempts, tp.union_refused, tp.stitch_accepted);
        /* average-first: the developable sheet's tiles are isometric copies of the sheet, so their rigidly
         * aligned average certifies before any solve, and the regrow still ends in one piece */
        rc = af_tile_run(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 2, 1, 10, 0, 0, 1, 1, 0, NULL, NULL, 0, &st10, &tp);
        af_check("average-first regrow: one piece, unions accepted on the averaged seed", rc == 0 && tp.pieces == 1 && tp.union_refused == 0 &&
                 tp.average_accepted >= 1 && tp.average_accepted + tp.stitch_accepted <= tp.union_attempts &&
                 fabs(tp.largest_area - tp.area) <= 1e-6 * tp.area, &fails);
        if (!(rc == 0 && tp.pieces == 1 && tp.average_accepted >= 1))
            fprintf(stderr, "  average-first control: rc %d pieces %zu unions %zu refused %zu average-accepted %zu\n",
                    rc, tp.pieces, tp.union_attempts, tp.union_refused, tp.average_accepted);
        /* star unions: the sheet's tiles rejoin into one piece through star unions, in fewer unions and no more
         * rounds than the pairwise matching */
        {
            AsmTileProbe pw; int saved = af_tile_star, rs = 0;
            double prof[ASM_FLATTEN_PROFILE_STEPS], sprof[ASM_FLATTEN_PROFILE_STEPS];
            af_tile_star = 0;
            AsmFlatten_profile_take(prof);
            rc = af_tile_run(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 2, 1, 10, 0, 0, 0, 0, 0, NULL, NULL, 0, &st10, &pw);
            AsmFlatten_profile_take(prof);
            af_tile_star = 1;
            rs = af_tile_run(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 2, 1, 10, 0, 0, 0, 0, 0, NULL, NULL, 0, &st10, &tp);
            AsmFlatten_profile_take(sprof);
            af_tile_star = saved;
            /* the union profile: every warm union counted, its smaller side at most half of it (pairwise) and never all of
             * it (star), and its time taken */
            fprintf(stderr, "  regrow union profile: pairwise %g faces (%g outside the larger group, %.3f s), star %g (%g, %.3f s)\n",
                    prof[AF_PROF_UNION_FACES], prof[AF_PROF_UNION_SMALL_FACES], prof[AF_PROF_UNION_SECONDS],
                    sprof[AF_PROF_UNION_FACES], sprof[AF_PROF_UNION_SMALL_FACES], sprof[AF_PROF_UNION_SECONDS]);
            af_check("regrow union profile: unions counted with their smaller sides and time",
                     prof[AF_PROF_UNION_FACES] > 0 && prof[AF_PROF_UNION_SMALL_FACES] > 0 &&
                     2.0 * prof[AF_PROF_UNION_SMALL_FACES] <= prof[AF_PROF_UNION_FACES] && prof[AF_PROF_UNION_SECONDS] > 0 &&
                     sprof[AF_PROF_UNION_FACES] > 0 && sprof[AF_PROF_UNION_SMALL_FACES] < sprof[AF_PROF_UNION_FACES], &fails);
            af_check("star regrow: one piece, star unions accepted, fewer unions and no more rounds than pairwise",
                     rc == 0 && rs == 0 && pw.pieces == 1 && tp.pieces == 1 && tp.star_accepted >= 1 &&
                     tp.union_attempts < pw.union_attempts && tp.rounds <= pw.rounds &&
                     fabs(tp.largest_area - tp.area) <= 1e-6 * tp.area, &fails);
            if (!(rc == 0 && rs == 0 && tp.pieces == 1 && tp.star_accepted >= 1 && tp.union_attempts < pw.union_attempts))
                fprintf(stderr, "  star regrow: rc %d/%d pieces %zu/%zu unions %zu (pairwise %zu) rounds %zu (pairwise %zu) stars %zu of %zu\n",
                        rs, rc, tp.pieces, pw.pieces, tp.union_attempts, pw.union_attempts, tp.rounds, pw.rounds,
                        tp.star_accepted, tp.star_attempts);
        }
        /* local warm unions (narrowed to a 2-ring band on this small sheet): the tiles still rejoin into one piece,
         * unions are certified by the local solve, and the local solves cover fewer faces than the unions hold; with star
         * unions as well */
        for (int run = 0; run < 4; run++) {               /* v1 and v2, pairwise and star */
            int level = 1 + run / 2, star = run % 2;
            double lp[ASM_FLATTEN_PROFILE_STEPS];
            int saved_local = af_tile_local_arap, saved_rings = af_tile_local_rings, saved_star = af_tile_star, rl = 0;
            AsmTileProbe lt;
            AsmFlatten_profile_take(lp);
            af_tile_local_arap = level; af_tile_local_rings = 2; af_tile_star = star;
            rl = af_tile_run(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 64, 16, 0.5, 2, 1, 10, 0, 0, 0, 0, 0, NULL, NULL, 0, &st10, &lt);
            AsmFlatten_profile_take(lp);
            af_tile_local_arap = saved_local; af_tile_local_rings = saved_rings; af_tile_star = saved_star;
            fprintf(stderr, "  local unions v%d%s: rc %d pieces %zu unions %zu refused %zu; %g certified locally, solving %g faces of %g\n",
                    level, star ? " (star)" : "", rl, lt.pieces, lt.union_attempts, lt.union_refused, lp[AF_PROF_UNION_LOCAL],
                    lp[AF_PROF_UNION_LOCAL_FACES], lp[AF_PROF_UNION_FACES]);
            af_check("local unions: one piece, unions certified locally, fewer faces solved than the unions hold",
                     rl == 0 && lt.pieces == 1 && lp[AF_PROF_UNION_LOCAL] >= 1 &&
                     lp[AF_PROF_UNION_LOCAL_FACES] < lp[AF_PROF_UNION_FACES] &&
                     fabs(lt.largest_area - lt.area) <= 1e-6 * lt.area, &fails);
            af_check("the tile profile: tiles counted and timed, their steps a share of the steps",
                     lp[AF_PROF_TILE_COUNT] >= 1 && lp[AF_PROF_TILE_SECONDS] > 0 &&
                     lp[AF_PROF_TILE_ARAP] <= lp[AF_PROF_ARAP] + 1e-12 && lp[AF_PROF_TILE_SEED] <= lp[AF_PROF_SEED] + 1e-12, &fails);
        }
    }
    /* 12. the tile cut: a developable sheet is one piece whose per-corner map certifies; the dome (a cap too
     * curved for the chart certificate, test 5b) is cut into certified pieces that cover it, each piece's
     * corners agreeing at its shared vertices; the same with the polish (each kept piece relaxed once). */
    for (int run12 = 0; run12 < 4; run12++) {
        int folded = run12 & 1, polish = run12 >> 1;
        AsmFlatten_tile_polish(polish);
        if (folded) af_fix_grid(arena, 20, 20, 100.0, 100.0, af_fn_dome, 0, 0, 0, 0, &fx);
        else af_fix_grid(arena, 24, 10, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);
        int32_t *piece = ARENA_ALLOC(arena, fx.nf * sizeof *piece);
        float *corner = ARENA_ALLOC(arena, 6 * fx.nf * sizeof *corner);
        size_t np = 0; AsmTileProbe tp;
        int rc = AsmFlatten_tile_cut(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, 1.0, piece, corner, &np, &tp);
        size_t covered = 0; int consistent = 1, certified = 1;
        for (size_t f = 0; f < fx.nf; f++) covered += piece[f] >= 0;
        for (size_t k = 0; k < np && certified; k++) {
            /* gather piece k as its own chart (local vertices) and certify the corners' map */
            int32_t *vm = ARENA_ALLOC(arena, fx.nv * sizeof *vm); for (size_t v = 0; v < fx.nv; v++) vm[v] = -1;
            size_t pv = 0, pf = 0;
            for (size_t f = 0; f < fx.nf; f++) if (piece[f] == (int32_t)k) { pf++; for (int c = 0; c < 3; c++) if (vm[fx.faces[3*f+c]] < 0) vm[fx.faces[3*f+c]] = (int32_t)pv++; }
            float *lx = ARENA_ALLOC(arena, 3 * pv * sizeof *lx), *luv = ARENA_ALLOC(arena, 2 * pv * sizeof *luv);
            int32_t *lf = ARENA_ALLOC(arena, 3 * pf * sizeof *lf); uint8_t *set = ARENA_CALLOC(arena, pv, 1);
            size_t at = 0;
            for (size_t f = 0; f < fx.nf; f++) if (piece[f] == (int32_t)k) {
                for (int c = 0; c < 3; c++) {
                    size_t l = (size_t)vm[fx.faces[3*f+c]]; lf[3*at + (size_t)c] = (int32_t)l;
                    memcpy(lx + 3*l, fx.xyz + 3*(size_t)fx.faces[3*f+c], 3 * sizeof *lx);
                    if (set[l] && (luv[2*l] != corner[6*f + 2*(size_t)c] || luv[2*l+1] != corner[6*f + 2*(size_t)c + 1])) consistent = 0;
                    luv[2*l] = corner[6*f + 2*(size_t)c]; luv[2*l+1] = corner[6*f + 2*(size_t)c + 1]; set[l] = 1;
                }
                at++;
            }
            if (!af_chart_certified(lx, lf, pf, luv)) certified = 0;
        }
        if (!folded)
            af_check(polish ? "tile cut + polish: a developable sheet is one certified piece, polished" :
                              "tile cut: a developable sheet is one certified piece",
                     rc == 0 && np == 1 && covered == fx.nf && consistent && certified && (!polish || tp.polished >= 1), &fails);
        else
            af_check(polish ? "tile cut + polish: the over-curved dome is cut into certified pieces covering it" :
                              "tile cut: the over-curved dome is cut into certified pieces covering it",
                     rc == 0 && np >= 2 && covered == fx.nf && consistent && certified && (!polish || tp.polish_tried >= 2), &fails);
    }
    AsmFlatten_tile_polish(ASM_TILE_CUT_POLISH);
    /* 15. pinches: two fans meeting at one vertex in one piece -- the smaller fan leaves the piece */
    {
        /* vertex 0 in the middle; fan A = faces 0,1 (around 0 via 1,2,3), fan B = face 2 (around 0 via 4,5) */
        const int32_t f[9] = {0,1,2, 0,2,3, 0,4,5};
        int32_t piece[3] = {0, 0, 0};
        size_t removed = af_split_pinches(arena, f, 3, piece);
        af_check("pinches: the smaller fan at a pinch vertex leaves the piece", removed == 1 && piece[0] == 0 && piece[1] == 0 &&
                 piece[2] == -1, &fails);
        int32_t whole[2] = {0, 0}; const int32_t g[6] = {0,1,2, 0,2,3};
        af_check("pinches: a single fan is untouched", af_split_pinches(arena, g, 2, whole) == 0 && whole[0] == 0 && whole[1] == 0, &fails);
    }
    /* 14. routing reads the strict band after ARAP: a near-hemisphere (strict failures) is routed at a near-zero
     * threshold, a developable sheet is not, and with routing off nothing is routed. (The dome of test 5b fails
     * the 10% area rule, not the strict band, so it is no routing fixture.) */
    {
        AsmFlattenStats sr; int routed[3] = {0, 0, 0};
        af_fix_grid(arena, 20, 20, 100.0, 100.0, af_fn_bulge, 0, 0, 0, 0, &fx);
        float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlatten_route_hopeless(1e-6); AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &sr); routed[0] = sr.routed;
        AsmFlatten_route_hopeless(0.0); AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &sr); routed[1] = sr.routed;
        af_fix_grid(arena, 24, 10, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);
        uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        AsmFlatten_route_hopeless(1e-6); AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &sr); routed[2] = sr.routed;
        AsmFlatten_route_hopeless(0.0);
        af_check("routing: a near-hemisphere is routed, a developable sheet is not, off routes nothing",
                 routed[0] && !routed[1] && !routed[2], &fails);
        if (!(routed[0] && !routed[1] && !routed[2]))
            fprintf(stderr, "  routing control: hemisphere %d (off %d), cylinder %d\n", routed[0], routed[1], routed[2]);
    }
    /* 15. the valid recovery (AsmFlatten_chart_valid): the near-hemisphere carries no chart certificate, yet a
     * recovery seed refines to a VALID map -- every face oriented, float32-guarded, no self-contact -- that the
     * layer assembly glues with its distortion deferred */
    {
        AsmFlattenStats sv;
        af_fix_grid(arena, 20, 20, 100.0, 100.0, af_fn_bulge, 0, 0, 0, 0, &fx);
        float *vuv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        double *duv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(double));
        int rv = AsmFlatten_chart_valid(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, vuv, &sv);
        for (size_t k = 0; k < 2 * fx.nv; k++) duv[k] = vuv[k];
        af_check("valid recovery: a near-hemisphere gets an oriented, uncertified map",
                 rv == 0 && sv.ok && UvGuard_mesh(duv, fx.faces, fx.nf) && !af_chart_certified(fx.xyz, fx.faces, fx.nf, vuv) &&
                 sv.stress_frac > 0.0, &fails);
        if (rv != 0) fprintf(stderr, "  valid recovery control: rc %d reason %d stage %d\n", rv, sv.fail_reason, sv.fail_stage);
    }
    /* 13. the excise cut: a developable sheet whose map is damaged in one small patch (a few vertices pushed
     * in uv) keeps the rest of its map as a seed group (no new flatten), and the damaged patch is tile-cut and
     * regrown into it: one piece covering every face, on a certified map. */
    {
        af_fix_grid(arena, 48, 40, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);   /* fine enough that 4 rings stay inside */
        float *uv = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float)); AsmFlattenStats s3;
        int rf = AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, uv, &s3);
        float *damaged = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float)); memcpy(damaged, uv, fx.nv * 2 * sizeof(float));
        size_t mid = (size_t)(20 * 49 + 24);   /* a grid vertex in the middle: row 20, column 24 */
        damaged[2*mid] += 3.0f; damaged[2*mid+1] += 2.0f;
        int32_t *piece = ARENA_ALLOC(arena, fx.nf * sizeof *piece);
        float *corner = ARENA_ALLOC(arena, 6 * fx.nf * sizeof *corner);
        size_t np = 0; AsmTileProbe tp;
        int rc = AsmFlatten_excise_cut(arena, fx.xyz, fx.nv, fx.faces, fx.nf, damaged, 0.05, 30, 1.0, piece, corner, &np, &tp);
        size_t covered = 0, piece0 = 0;
        float *pu = ARENA_CALLOC(arena, fx.nv * 2, sizeof(float));   /* one piece: its corners agree at every vertex */
        for (size_t f = 0; f < fx.nf; f++) {
            covered += piece[f] >= 0;
            if (piece[f] == 0) {
                piece0++;
                for (int c = 0; c < 3; c++) {
                    size_t v = (size_t)fx.faces[3*f + (size_t)c];
                    pu[2*v] = corner[6*f + 2*(size_t)c]; pu[2*v+1] = corner[6*f + 2*(size_t)c + 1];
                }
            }
        }
        int certified = piece0 == fx.nf && AsmFlatten_map_certified(fx.xyz, fx.faces, fx.nf, pu);
        int ok13 = rf == 0 && rc == 0 && np == 1 && covered == fx.nf && certified && tp.kept_as_is >= 1 && tp.union_attempts >= 1;
        af_check("excise cut: the damaged patch rejoins the remainder kept on its map (one certified piece)", ok13, &fails);
        if (!ok13)
            fprintf(stderr, "  excise control: pieces %zu covered %zu/%zu piece0 %zu certified %d kept %zu unions %zu refused %zu\n",
                    np, covered, fx.nf, piece0, certified, tp.kept_as_is, tp.union_attempts, tp.union_refused);
    }
    /* 11. the step profile: one flatten is one attempt with ARAP time, a take resets it, and the map is
     * the same with the profile read as without (timing only). */
    {
        af_fix_grid(arena, 24, 10, 125.0, 100.0, af_fn_cyl, 0, 0, 0, 0, &fx);
        float *a = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float)), *b = ARENA_ALLOC(arena, fx.nv * 2 * sizeof(float));
        double prof[ASM_FLATTEN_PROFILE_STEPS], again[ASM_FLATTEN_PROFILE_STEPS];
        AsmFlattenStats s2;
        AsmFlatten_profile_take(prof);
        int ra = AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, a, &s2);
        AsmFlatten_profile_take(prof);
        AsmFlatten_profile_take(again);
        int rb = AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, b, &s2);
        double total = 0.0;
        for (int k = 0; k < AF_PROF_ATTEMPTS; k++) total += prof[k];
        af_check("step profile: one attempt, its steps timed, reset by a take",
                 ra == 0 && rb == 0 && prof[AF_PROF_ATTEMPTS] == 1.0 && prof[AF_PROF_ARAP] > 0.0 && total > 0.0 &&
                 again[AF_PROF_ATTEMPTS] == 0.0 && memcmp(a, b, fx.nv * 2 * sizeof(float)) == 0, &fails);
        af_check("step profile names", !strcmp(AsmFlatten_profile_name(AF_PROF_METRIC), "metric") &&
                 !strcmp(AsmFlatten_profile_name(AF_PROF_WITHIN10), "within10") &&
                 !strcmp(AsmFlatten_profile_name(ASM_FLATTEN_PROFILE_STEPS), "unknown"), &fails);
        af_check("step profile: no detail unless asked", prof[AF_PROF_BAD_ARAP] == 0.0 && prof[AF_PROF_WITHIN10] == 0.0, &fails);
        AsmFlatten_profile_detail(1);
        AsmFlatten_profile_take(prof);
        int rd = AsmFlatten_chart(arena, fx.xyz, fx.nv, fx.faces, fx.nf, 0.05, 30, b, &s2);
        AsmFlatten_profile_take(prof);
        AsmFlatten_profile_detail(0);
        af_check("step profile detail: a developable sheet ends in band and within 10%, with the same map",
                 rd == 0 && prof[AF_PROF_BAD_BAND] == 0.0 && prof[AF_PROF_WITHIN10] > 0.999 &&
                 memcmp(a, b, fx.nv * 2 * sizeof(float)) == 0, &fails);
        AsmFlatten_profile_take(prof);
    }
    Arena_dispose(&arena);
    if (fails == 0) fprintf(stderr, "  asm_flatten selftest: all passed\n");
    return fails;
}
