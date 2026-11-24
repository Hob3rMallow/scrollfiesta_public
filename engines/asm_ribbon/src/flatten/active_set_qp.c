/* active_set_qp.c -- Goldfarb-Idnani dual active set on one TAUCS factor. */
#include "active_set_qp.h"
#include "sparse_solve.h"
#include "convex_qp.h"
#include "../common/ves_platform.h"
#include "../common/pipeline_constants.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* (2026-11-02, vesuvius-c-4c) This file's blocks come from the calling thread's counted TAUCS heap (taucs_malloc.c),
 * so a bottom-up correction's workspace (apr_workspace_check, taucs_thread_live_bytes) includes its QP's working set,
 * up to 1 GB at ASQP_MAX_ACTIVE. Every block allocated here is freed here. */
void *taucs_malloc_stub(size_t size);
void *taucs_calloc_stub(size_t nmemb, size_t size);
void *taucs_realloc_stub(void *ptr, size_t size);
void  taucs_free_stub(void *ptr);
#define malloc(n) taucs_malloc_stub(n)
#define calloc(n, s) taucs_calloc_stub((n), (s))
#define realloc(p, n) taucs_realloc_stub((p), (n))
#define free(p) taucs_free_stub(p)

/* Working set: the dense Schur factor M and its Cholesky are cap^2 doubles
 * each.  It starts at ASQP_INITIAL_ACTIVE and doubles on demand up to
 * ASQP_MAX_ACTIVE (1 GB for both at the limit): a 211k-coordinate closure
 * level legitimately binds more than 2,048 witness half-planes. */
#define ASQP_MAX_ACTIVE 8192
/* A WALL-CLOCK BUDGET, because the step guard is on the wrong axis.  It allows
 * 8*rows + 1024 steps -- 856,808 on the 21x5x5's restoration -- so a solve whose working
 * set is heading past ASQP_MAX_ACTIVE never trips it: it grinds to the SIZE cap and is
 * then refused outright, discarding everything.  Measured 2026-09-18 on that pile: five
 * solves of 10,391 to 15,013 steps, the worst 4,773 s (9.5 s of factorisation and 2,800 s
 * of triangular solves) ending REFUSED, together about six hours of a fifteen-hour repair
 * that produced nothing.  The 4x5x5's worst is 415 steps, so this never fires there.
 * Refusing on time reaches the caller's existing fallback sooner and loses nothing that
 * the size cap was not about to throw away.  0 disables it.
 *
 * CALIBRATED 2026-09-18 by replaying the saved cases (sheet_assemble --qp-case), because 600
 * was too tight and refused solves that converge.  A refused level's own case, n 120,564 /
 * 144,064 rows: the active set SOLVES it in 1,281 s with 5,118 rows binding, to a maximum
 * violation of 2.1e-10 -- under the size cap, so nothing about it is pathological.  OSQP on
 * the same case takes 346 s but lands 1.9e-6 infeasible and 3,090 vox away with a LOWER
 * objective: it cuts the corner rather than converging further, so a refusal is not a free
 * substitution.  At 1,800 the exact solve is kept and the genuinely hopeless level -- the one
 * that ran 4,773 s to 15,013 steps and was refused on SIZE -- is still cut off 2.6x sooner. */
/* (2026-11-02, vesuvius-c-4c) The same budget in solver work, so a solve's outcome no longer depends on the machine's
 * load (the full PHerc0358 bottom-up refused 14 QPs on wall time): steps x coordinates. 2e9 matches 1,800 s on the
 * 2026-09-18 machine -- the hopeless 211k-coordinate level would stop near its 9,500th step instead of running to
 * 15,013, and the 120,564-coordinate case that converged in 1,281 s fits within it. */
#define ASQP_MAX_STEP_WORK 2e9
static double asqp_max_step_work = ASQP_MAX_STEP_WORK;   /* the selftest shrinks it to force the budget */
/* Per thread: concurrent solves (the bottom-up hierarchy's parallel corrections) each keep their own. */
static VES_THREAD_LOCAL double asqp_deadline = 0;
void ActiveSetQp_deadline(double deadline) { asqp_deadline = deadline > 0 && isfinite(deadline) ? deadline : 0; }
static int asqp_expired(void) { return asqp_deadline > 0 && ves_clock_sec() >= asqp_deadline; }
/* (2026-11-02) The caller's step-work budget (steps x n), per thread; 0 = none. A solve stops at the smaller of it and
 * ASQP_MAX_STEP_WORK. The restoration passes what remains of its work allowance (VES_ASSEMBLY_WORK_ALLOWANCE). Without
 * it, one PHerc1203 crop QP (n 157,666) ran 12,735 steps and 2,555 s inside a 43.2M-face restoration allowance. */
static VES_THREAD_LOCAL double asqp_step_work_cap = 0;
void ActiveSetQp_step_work(double limit) { asqp_step_work_cap = limit > 0 && isfinite(limit) ? limit : 0; }
#define ASQP_INITIAL_ACTIVE 256
static int asqp_initial_cap = ASQP_INITIAL_ACTIVE;   /* the selftest shrinks it to force growth */
/* A constraint whose projected normal is this small relative to its own
 * H-norm is linearly dependent on the working set: dual step only. */
#define ASQP_DEPENDENT 1e-12
/* Rows violated by less than this (relative to 1+|u|) are satisfied. */
#define ASQP_FEASIBLE 1e-9
/* Ridge used only when the exact factorisation fails, relative to each
 * coordinate's own diagonal; a coordinate with no curvature takes this
 * share of the largest entry instead.  A well-posed H is factored exactly. */
#define ASQP_RIDGE 1e-8

typedef struct AsqpRow { int first, count; } AsqpRow;   /* CSR row into ids/vals */

typedef struct Asqp {
    int n, m;
    /* constraint rows, CSR */
    AsqpRow *row; int *ids; double *vals; const double *upper;
    /* factor */
    SparseFactor_T factor;
    /* iterate */
    double *x, *lambda;            /* x[n]; lambda[cap] aligned with W */
    int *W, *inW, nW, cap, max_cap; /* working set, membership flags, current and final capacity */
    double *M, *L;                 /* dense cap x cap: M = N'H^-1N (its lower triangle) and L, its Cholesky factor
                                    * (row-major, lower).  M's STRICTLY UPPER triangle holds L transposed, M[t][i] =
                                    * L[i][t] for t < i, so that the backward substitution and the Givens delete, which
                                    * walk a COLUMN of L, read contiguous memory (2026-11-05: a column of L is one cache
                                    * miss per entry at stride lda, 64 KB at the cap; it was ~75% of a capped 8,000-row
                                    * solve).  Every function that writes L keeps the mirror exact, bit for bit. */
    double *yp, *z, *rhs, *s, *r;  /* n, n, n, cap, cap */
    int hn; const int *hr, *hc; const double *half, *g;   /* H (true, lower) and g for the running objective */
    double value_limit;
    int *warm, nwarm, warm_cap;    /* warm-start rows in; final working set out */
    ActiveSetQpStats st;
    int *need, need_cap;           /* (2026-11-02) the columns of the rows a partial solve must return (asqp_need) */
    int yp_full;                   /* yp holds every entry, not only its rows' (asqp_solve_rows) */
    int trace; long trace_id; double trace_t0;   /* (2026-11-02) VESUVIUS_QP_TRACE (asqp_trace_on) */
} Asqp;
/* (2026-11-02, vesuvius-c-4c) VESUVIUS_QP_TRACE=<min unknowns>: solves of that many unknowns or more log their
 * trajectory ([asqp trace] lines: the unconstrained step and value, then every 256 added constraints the steps, working
 * set, violated rows, worst and total violation and value, then the outcome). Read-only: it changes no result. The data
 * for a progress-based stop that ends hopeless solves early and never one that converges. */
static int asqp_trace_min = -1;
static volatile long asqp_trace_count = 0;
static int asqp_trace_on(int n)
{
    if (asqp_trace_min < 0) { const char *e = getenv("VESUVIUS_QP_TRACE"); long v = e && *e ? strtol(e, NULL, 10) : 0; asqp_trace_min = v > 0 ? (int)v : 0; }
    return asqp_trace_min > 0 && n >= asqp_trace_min;
}
static long asqp_trace_next(void)
{
#ifdef _WIN32
    return _InterlockedIncrement(&asqp_trace_count);
#else
    return __sync_add_and_fetch(&asqp_trace_count, 1);
#endif
}
static double asqp_maxabs(const double *x, int n) { double v = 0.0; for (int i = 0; i < n; i++) if (fabs(x[i]) > v) v = fabs(x[i]); return v; }

/* (2026-11-02, bottom-up speed lane) 1: solves skip the work their wanted entries cannot depend on
 * (Sparse_factor_solve_need: zero right-hand-side supernodes forward; y_p's backward sweep only under the working
 * set's and p's columns), bitwise identical on every entry read; 0: the full Sparse_factor_solve, for the A/B. */
static int asqp_need_solves = 1;
void ActiveSetQp_need_solves(int on) { asqp_need_solves = on != 0; }

static double asqp_row_dot(const Asqp *q, int i, const double *v)
{
    double d = 0.0;
    for (int k = q->row[i].first; k < q->row[i].first + q->row[i].count; k++) d += q->vals[k] * v[q->ids[k]];
    return d;
}

static void asqp_row_scatter(const Asqp *q, int i, double w, double *v)
{
    for (int k = q->row[i].first; k < q->row[i].first + q->row[i].count; k++) v[q->ids[k]] += w * q->vals[k];
}

static int asqp_solve(Asqp *q, const double *b, double *x)
{
    double t0 = ves_clock_sec();
    int rc = asqp_need_solves ? Sparse_factor_solve_need(q->factor, b, x, NULL, 0) : Sparse_factor_solve(q->factor, b, x);
    q->st.solve_seconds += ves_clock_sec() - t0;
    if (rc) return 0;
    for (int i = 0; i < q->n; i++) if (!isfinite(x[i])) return 0;
    return 1;
}

/* (2026-11-02) The columns of rows W[0..k) and, when p >= 0, of row p, as a need list (duplicates kept). */
static int asqp_need(Asqp *q, int k, int p)
{
    int count = 0;
    for (int j = 0; j < k; j++) count += q->row[q->W[j]].count;
    if (p >= 0) count += q->row[p].count;
    if (count > q->need_cap) {
        int cap = count > 2 * q->need_cap ? count : 2 * q->need_cap;
        int *next = realloc(q->need, (size_t)cap * sizeof *next);
        if (!next) return -1;
        q->need = next; q->need_cap = cap;
    }
    int at = 0;
    for (int j = 0; j <= k; j++) {
        int i = j < k ? q->W[j] : p;
        if (i < 0) continue;
        memcpy(q->need + at, q->ids + q->row[i].first, (size_t)q->row[i].count * sizeof *q->need); at += q->row[i].count;
    }
    return at;
}

/* x = H^-1 b on the columns of rows W[0..k) and row p only; every other entry of x is undefined. Only those
 * entries are read through rows (asqp_row_dot), and each equals the full solve's bit for bit. */
static int asqp_solve_rows(Asqp *q, const double *b, double *x, int k, int p)
{
    int count = asqp_need_solves ? asqp_need(q, k, p) : -1;
    if (count <= 0) return asqp_solve(q, b, x);
    double t0 = ves_clock_sec();
    int rc = Sparse_factor_solve_need(q->factor, b, x, q->need, count);
    q->st.solve_seconds += ves_clock_sec() - t0;
    if (rc) return 0;
    for (int i = 0; i < count; i++) if (!isfinite(x[q->need[i]])) return 0;
    return 1;
}

/* The mirror: M[t][i] = L[i][t] for t < i (strictly upper = strictly lower transposed), copied in tiles so both
 * sides stay in cache.  asqp_mirror writes it from L for columns [c0, k); asqp_unmirror writes L back from it for
 * columns [c0, k) (after a delete's rotations, which are done on the mirror); asqp_mirror_ok checks it bit for bit. */
#define ASQP_TILE 32
static void asqp_mirror(Asqp *q, int c0, int k)
{
    const int lda = q->cap;
    for (int t0 = c0; t0 < k; t0 += ASQP_TILE) for (int i0 = t0; i0 < k; i0 += ASQP_TILE) {
        const int t1 = t0 + ASQP_TILE < k ? t0 + ASQP_TILE : k, i1 = i0 + ASQP_TILE < k ? i0 + ASQP_TILE : k;
        for (int t = t0; t < t1; t++) for (int i = i0 > t + 1 ? i0 : t + 1; i < i1; i++) q->M[(size_t)t*lda + i] = q->L[(size_t)i*lda + t];
    }
}
static void asqp_unmirror(Asqp *q, int c0, int k)
{
    const int lda = q->cap;
    for (int t0 = c0; t0 < k; t0 += ASQP_TILE) for (int i0 = t0; i0 < k; i0 += ASQP_TILE) {
        const int t1 = t0 + ASQP_TILE < k ? t0 + ASQP_TILE : k, i1 = i0 + ASQP_TILE < k ? i0 + ASQP_TILE : k;
        for (int t = t0; t < t1; t++) for (int i = i0 > t + 1 ? i0 : t + 1; i < i1; i++) q->L[(size_t)i*lda + t] = q->M[(size_t)t*lda + i];
    }
}
static int asqp_mirror_ok(const Asqp *q, int k)
{
    const int lda = q->cap;
    for (int t = 0; t < k; t++) for (int i = t + 1; i < k; i++)
        if (memcmp(&q->M[(size_t)t*lda + i], &q->L[(size_t)i*lda + t], sizeof(double))) return 0;
    return 1;
}

/* Dense lower Cholesky of the leading k x k block of M into L (row-major, lda=cap), and its mirror. */
static int asqp_chol_full(Asqp *q, int k)
{
    const int lda = q->cap;
    for (int i = 0; i < k; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = q->M[(size_t)i*lda + j];
            for (int t = 0; t < j; t++) sum -= q->L[(size_t)i*lda + t] * q->L[(size_t)j*lda + t];
            if (i == j) { if (!(sum > 0.0) || !isfinite(sum)) return 0; q->L[(size_t)i*lda + i] = sqrt(sum); }
            else q->L[(size_t)i*lda + j] = sum / q->L[(size_t)j*lda + j];
        }
    }
    asqp_mirror(q, 0, k);
    return 1;
}

/* Append row k (M[k][0..k] already filled) to an existing k x k Cholesky; the new row's entries under the diagonal
 * go into the mirror as column k. */
static int asqp_chol_append(Asqp *q, int k)
{
    const int lda = q->cap;
    for (int j = 0; j <= k; j++) {
        double sum = q->M[(size_t)k*lda + j];
        for (int t = 0; t < j; t++) sum -= q->L[(size_t)k*lda + t] * q->L[(size_t)j*lda + t];
        if (j == k) { if (!(sum > 0.0) || !isfinite(sum)) return 0; q->L[(size_t)k*lda + k] = sqrt(sum); }
        else q->L[(size_t)k*lda + j] = sum / q->L[(size_t)j*lda + j];
    }
    for (int t = 0; t < k; t++) q->M[(size_t)t*lda + k] = q->L[(size_t)k*lda + t];
    return 1;
}

/* Solve M r = s through L for the leading k block. */
static void asqp_chol_solve(const Asqp *q, int k, const double *s, double *r)
{
    const int lda = q->cap;
    for (int i = 0; i < k; i++) {
        double sum = s[i];
        for (int t = 0; t < i; t++) sum -= q->L[(size_t)i*lda + t] * r[t];
        r[i] = sum / q->L[(size_t)i*lda + i];
    }
    for (int i = k - 1; i >= 0; i--) {   /* column i of L, read as row i of the mirror: the same values, contiguous */
        double sum = r[i]; const double *mi = q->M + (size_t)i*lda;
        for (int t = i + 1; t < k; t++) sum -= mi[t] * r[t];
        r[i] = sum / q->L[(size_t)i*lda + i];
    }
}

/* Delete slot j from the k x k Cholesky factor L of M in place: the rows
 * below j move up, which leaves one super-diagonal entry per moved row, and
 * Givens rotations applied from the right chase it off the end.  Column j
 * is never physically removed; the rotations carry its weight rightwards.
 * O((k-j)^2) against O(k^3) for a refactorisation -- at a working set of a
 * thousand rows the refactorisation was the whole cost of a drop (840 s of
 * one 938-s solve, 2026-09-15). */
static int asqp_chol_delete(Asqp *q, int j, int k)
{
    const int lda = q->cap; double *L = q->L, *M = q->M;
    /* rows below j move up; each moved row brings its old diagonal along as a super-diagonal entry */
    for (int i = j; i + 1 < k; i++) memmove(&L[(size_t)i*lda], &L[(size_t)(i+1)*lda], (size_t)(i + 2) * sizeof *L);
    const int kk = k - 1;
    /* the same move in the mirror: inside every mirror row t, the entries at columns >= max(j, t+1) shift left */
    for (int t = 0; t < kk; t++) {
        const int i0 = j > t + 1 ? j : t + 1;
        if (i0 < kk) memmove(&M[(size_t)t*lda + i0], &M[(size_t)t*lda + i0 + 1], (size_t)(kk - i0) * sizeof *M);
    }
    /* The rotation of columns c and c+1, row by row from c as before, on the same values in the same order: row c
     * (diagonal and super-diagonal) lives in L, row c+1's entry under column c in the mirror and its diagonal in L,
     * every lower row in the two mirror rows c and c+1, contiguous. */
    for (int c = j; c < kk; c++) {
        double a = L[(size_t)c*lda + c], b = L[(size_t)c*lda + c + 1];
        double r = hypot(a, b);
        if (!(r > 0.0) || !isfinite(r)) return 0;
        double cs = a / r, sn = b / r;
        L[(size_t)c*lda + c] = cs * a + sn * b;
        L[(size_t)c*lda + c + 1] = cs * b - sn * a;
        if (c + 1 < kk) {
            double x = M[(size_t)c*lda + c + 1], y = L[(size_t)(c+1)*lda + c + 1];
            M[(size_t)c*lda + c + 1] = cs * x + sn * y;
            L[(size_t)(c+1)*lda + c + 1] = cs * y - sn * x;
        }
        double *mc = M + (size_t)c*lda, *mc1 = M + (size_t)(c+1)*lda;
        for (int i = c + 2; i < kk; i++) {
            double x = mc[i], y = mc1[i];
            mc[i] = cs * x + sn * y;
            mc1[i] = cs * y - sn * x;
        }
    }
    asqp_unmirror(q, j, kk);   /* the rotated columns back into L */
    return 1;
}

/* Remove working-set slot j: compact W, lambda and M; update the factor. */
static int asqp_drop(Asqp *q, int j)
{
    const int lda = q->cap, k = q->nW;
    q->inW[q->W[j]] = 0;
    for (int i = j; i + 1 < k; i++) { q->W[i] = q->W[i+1]; q->lambda[i] = q->lambda[i+1]; }
    for (int i = 0; i < k; i++) if (i != j) {   /* M's lower triangle; its upper is the mirror, which the delete moves */
        int ii = i < j ? i : i - 1;
        for (int c = 0; c <= i; c++) if (c != j) {
            int cc = c < j ? c : c - 1;
            q->M[(size_t)ii*lda + cc] = q->M[(size_t)i*lda + c];
        }
    }
    q->nW = k - 1; q->st.dropped++;
    return asqp_chol_delete(q, j, k) || asqp_chol_full(q, q->nW);
}

/* Double the working-set capacity, re-striding the dense blocks. */
static int asqp_grow(Asqp *q)
{
    const int old = q->cap; int cap = old * 2; if (cap > q->max_cap) cap = q->max_cap; if (cap <= old) return 0;
    double *M = calloc((size_t)cap * (size_t)cap, sizeof *M), *L = calloc((size_t)cap * (size_t)cap, sizeof *L);
    double *lambda = realloc(q->lambda, (size_t)cap * sizeof *lambda);
    if (lambda) q->lambda = lambda;
    double *s = realloc(q->s, (size_t)cap * sizeof *s); if (s) q->s = s;
    double *r = realloc(q->r, (size_t)cap * sizeof *r); if (r) q->r = r;
    int *W = realloc(q->W, (size_t)cap * sizeof *W); if (W) q->W = W;
    if (!M || !L || !lambda || !s || !r || !W) { free(M); free(L); return 0; }
    for (int i = 0; i < q->nW; i++) {
        memcpy(M + (size_t)i * cap, q->M + (size_t)i * old, (size_t)q->nW * sizeof *M);
        memcpy(L + (size_t)i * cap, q->L + (size_t)i * old, (size_t)(i + 1) * sizeof *L);
    }
    free(q->M); free(q->L); q->M = M; q->L = L; q->cap = cap;
    return 1;
}

/* 1/2 x'Hx + g'x at the current iterate. */
static double asqp_value(const Asqp *q)
{
    double xhx = 0.0, gx = 0.0;
    for (int k = 0; k < q->hn; k++) { int i = q->hr[k], j = q->hc[k]; xhx += q->half[k] * (i == j ? q->x[i] * q->x[i] : 2.0 * q->x[i] * q->x[j]); }
    for (int i = 0; i < q->n; i++) gx += q->g[i] * q->x[i];
    return 0.5 * xhx + gx;
}

/* Seed the working set with rows that were binding last time.  M = N'H^-1 N
 * costs one solve per row, lambda = M^-1 (N'x0 - u), rows with a negative
 * multiplier are dropped until the set is dual feasible, and the primal
 * iterate is then ONE more solve, x = H^-1(-g - N lambda).  On the global
 * closure levels consecutive iterations bind nearly the same 500-900 rows,
 * and a cold start paid two solves per step to rediscover them.  A seed
 * that is wrong only costs its solve: the main loop corrects it. */
static int asqp_warm_start(Asqp *q, const double *g)
{
    const int n = q->n;
    int k = 0;
    for (int t = 0; t < q->nwarm; t++) {
        int i = q->warm[t];
        if (i < 0 || i >= q->m || q->inW[i] || q->row[i].count == 0) continue;
        if (k >= q->cap && !asqp_grow(q)) break;
        q->W[k] = i; q->inW[i] = 1; k++;
    }
    if (!k) return 1;
    const int lda = q->cap;
    for (int j = 0; j < k; j++) {
        if (asqp_expired()) { q->st.reason = ASQP_REASON_TIME; return 0; }
        memset(q->rhs, 0, (size_t)n * sizeof *q->rhs);
        asqp_row_scatter(q, q->W[j], 1.0, q->rhs);
        if (!asqp_solve_rows(q, q->rhs, q->yp, k, -1)) return 0;
        for (int i = 0; i < k; i++) q->M[(size_t)i*lda + j] = asqp_row_dot(q, q->W[i], q->yp);
    }
    for (int i = 0; i < k; i++) for (int j = 0; j < i; j++) {   /* exact symmetry for the Cholesky */
        double v = 0.5 * (q->M[(size_t)i*lda + j] + q->M[(size_t)j*lda + i]);
        q->M[(size_t)i*lda + j] = v; q->M[(size_t)j*lda + i] = v;
    }
    q->nW = k;
    if (!asqp_chol_full(q, k)) {                           /* dependent seed: start cold */
        for (int j = 0; j < k; j++) q->inW[q->W[j]] = 0;
        q->nW = 0; return 1;
    }
    for (;;) {
        k = q->nW;
        for (int j = 0; j < k; j++) q->s[j] = asqp_row_dot(q, q->W[j], q->x) - q->upper[q->W[j]];
        asqp_chol_solve(q, k, q->s, q->lambda);
        int worst = -1; double wv = 0.0;
        for (int j = 0; j < k; j++) if (q->lambda[j] < wv) { wv = q->lambda[j]; worst = j; }
        if (worst < 0) break;
        if (!asqp_drop(q, worst)) { for (int j = 0; j < q->nW; j++) q->inW[q->W[j]] = 0; q->nW = 0; return 1; }
        if (!q->nW) return 1;
    }
    k = q->nW; q->st.warm = k;
    for (int i = 0; i < n; i++) q->rhs[i] = -g[i];
    for (int j = 0; j < k; j++) asqp_row_scatter(q, q->W[j], -q->lambda[j], q->rhs);
    if (!asqp_solve(q, q->rhs, q->x)) return 0;
    return 1;
}

static int asqp_run_body(Asqp *q, const double *g);
static int asqp_run(Asqp *q, const double *g)
{
    q->trace = asqp_trace_on(q->n);
    if (q->trace) { q->trace_id = asqp_trace_next(); q->trace_t0 = ves_clock_sec(); }
    int ok = asqp_run_body(q, g);
    if (q->trace) fprintf(stderr, "[asqp trace] #%ld end n %d m %d: %s%s after %d steps, active %d, value %.9g, %.1f s\n", q->trace_id, q->n, q->m,
                          ok ? "solved" : "REFUSED: ", ok ? "" : ActiveSetQp_reason(q->st.reason), q->st.iterations, q->nW, asqp_value(q), ves_clock_sec() - q->trace_t0);
    return ok;
}
static int asqp_run_body(Asqp *q, const double *g)
{
    if (asqp_expired()) { q->st.reason = ASQP_REASON_TIME; return 0; }
    const int n = q->n, m = q->m;
    /* unconstrained minimiser */
    for (int i = 0; i < n; i++) q->rhs[i] = -g[i];
    if (!asqp_solve(q, q->rhs, q->x)) { q->st.reason = ASQP_REASON_SOLVE; return 0; }
    if (q->trace) fprintf(stderr, "[asqp trace] #%ld start n %d m %d: unconstrained max|x| %.6g value %.9g, warm seeds %d\n",
                          q->trace_id, n, m, asqp_maxabs(q->x, n), asqp_value(q), q->nwarm);
    if (q->nwarm > 0 && !asqp_warm_start(q, g)) { q->st.reason = asqp_expired() ? ASQP_REASON_TIME : ASQP_REASON_SOLVE; return 0; }
    int guard = 0, max_steps = 8 * (m > 16 ? m : 16) + 1024, outer = 0;
    double step_cap = asqp_max_step_work;
    if (asqp_step_work_cap > 0.0 && (step_cap <= 0.0 || asqp_step_work_cap < step_cap)) step_cap = asqp_step_work_cap;
    for (;;) {
        /* most violated inactive constraint */
        if (asqp_expired()) { q->st.reason = ASQP_REASON_TIME; return 0; }
        int p = -1, violated = 0; double worst = 0.0, total = 0.0;
        for (int i = 0; i < m; i++) {
            if (q->inW[i]) continue;
            double v = asqp_row_dot(q, i, q->x) - q->upper[i];
            if (!isfinite(v)) { q->st.reason = ASQP_REASON_SOLVE; return 0; }
            double tol = ASQP_FEASIBLE * (1.0 + fabs(q->upper[i]));
            if (v > tol) {
                if (q->trace) { violated++; total += v; }
                if (v > worst) { worst = v; p = i; }
            }
        }
        if (q->trace && (outer++ & 255) == 0)
            fprintf(stderr, "[asqp trace] #%ld outer %d steps %d working %d violated %d worst %.6g total %.6g value %.9g t %.1f\n",
                    q->trace_id, outer - 1, q->st.iterations, q->nW, violated, worst, total, asqp_value(q), ves_clock_sec() - q->trace_t0);
        if (p < 0) break;                                    /* primal feasible + dual feasible = optimal */
        if (q->value_limit < INFINITY && (q->st.iterations & 15) == 0 && asqp_value(q) > q->value_limit) { q->st.reason = ASQP_REASON_ILLPOSED; return 0; }
        if (q->row[p].count == 0) { q->st.reason = ASQP_REASON_INFEASIBLE; return 0; }   /* 0 <= u_p < 0: infeasible row */
        /* y_p = H^-1 a_p */
        memset(q->rhs, 0, (size_t)n * sizeof *q->rhs);
        asqp_row_scatter(q, p, 1.0, q->rhs);
        /* y_p is read only through the working set's rows and p's until the working set empties (z = y_p) */
        q->yp_full = q->nW == 0;
        if (!(q->yp_full ? asqp_solve(q, q->rhs, q->yp) : asqp_solve_rows(q, q->rhs, q->yp, q->nW, p))) { q->st.reason = ASQP_REASON_SOLVE; return 0; }
        double app = asqp_row_dot(q, p, q->yp);              /* a_p' H^-1 a_p */
        if (!(app > 0.0) || !isfinite(app)) { q->st.reason = ASQP_REASON_DENSE; return 0; }
        double lambda_p = 0.0;
        for (;;) {
            if (++guard > max_steps) { q->st.reason = ASQP_REASON_STEPS; return 0; }
            if (asqp_expired()) { q->st.reason = ASQP_REASON_TIME; return 0; }
            if (step_cap > 0.0 && (guard & 63) == 0 &&
                (double)guard * (double)n > step_cap) { q->st.reason = ASQP_REASON_TIME; return 0; }
            q->st.iterations++;
            int k = q->nW;
            /* s = N' y_p ; r = M^-1 s ; z = H^-1 (a_p - N r) */
            for (int j = 0; j < k; j++) q->s[j] = asqp_row_dot(q, q->W[j], q->yp);
            if (k) asqp_chol_solve(q, k, q->s, q->r);
            double apz;
            if (k) {
                memset(q->rhs, 0, (size_t)n * sizeof *q->rhs);
                asqp_row_scatter(q, p, 1.0, q->rhs);
                for (int j = 0; j < k; j++) asqp_row_scatter(q, q->W[j], -q->r[j], q->rhs);
                if (!asqp_solve(q, q->rhs, q->z)) { q->st.reason = ASQP_REASON_SOLVE; return 0; }
                apz = asqp_row_dot(q, p, q->z);
            } else {
                if (!q->yp_full) {                           /* every entry now: the same solve, so the same bits */
                    memset(q->rhs, 0, (size_t)n * sizeof *q->rhs);
                    asqp_row_scatter(q, p, 1.0, q->rhs);
                    if (!asqp_solve(q, q->rhs, q->yp)) { q->st.reason = ASQP_REASON_SOLVE; return 0; }
                    q->yp_full = 1;
                }
                memcpy(q->z, q->yp, (size_t)n * sizeof *q->z); apz = app;
            }
            /* dual step length: first multiplier to reach zero along -r */
            double t1 = INFINITY; int drop = -1;
            for (int j = 0; j < k; j++) if (q->r[j] > 0.0) {
                double t = q->lambda[j] / q->r[j];
                if (t < t1) { t1 = t; drop = j; }
            }
            int dependent = !(apz > ASQP_DEPENDENT * app);
            double vp = asqp_row_dot(q, p, q->x) - q->upper[p];
            double t2 = dependent ? INFINITY : vp / apz;
            if (dependent && drop < 0) { q->st.reason = ASQP_REASON_INFEASIBLE; return 0; }   /* no primal step and nothing to drop */
            double t = t1 < t2 ? t1 : t2;
            if (!isfinite(t) || t < 0.0) { q->st.reason = ASQP_REASON_DENSE; return 0; }
            if (!dependent) for (int i = 0; i < n; i++) q->x[i] -= t * q->z[i];
            for (int j = 0; j < k; j++) q->lambda[j] -= t * q->r[j];
            lambda_p += t;
            if (t1 < t2 || dependent) {
                if (!asqp_drop(q, drop)) { q->st.reason = ASQP_REASON_DENSE; return 0; }
                continue;                                    /* same p, smaller working set */
            }
            /* p becomes active */
            if (k >= q->cap && !asqp_grow(q)) { q->st.reason = ASQP_REASON_CAP; return 0; }
            { const int lda = q->cap;
              for (int j = 0; j < k; j++) q->M[(size_t)k*lda + j] = q->s[j];   /* the lower triangle; the upper is the mirror */
              q->M[(size_t)k*lda + k] = app; }
            if (!asqp_chol_append(q, k)) { q->st.reason = ASQP_REASON_DENSE; return 0; }
            q->W[k] = p; q->lambda[k] = lambda_p; q->inW[p] = 1; q->nW = k + 1;
            break;
        }
    }
    if (q->value_limit < INFINITY && asqp_value(q) > q->value_limit) { q->st.reason = ASQP_REASON_ILLPOSED; return 0; }
    q->st.active = q->nW;
    if (q->warm && q->warm_cap > 0) { int c = q->nW < q->warm_cap ? q->nW : q->warm_cap; memcpy(q->warm, q->W, (size_t)c * sizeof *q->warm); q->nwarm = c; }
    return 1;
}

/* (2026-11-05, vesuvius-c-61) ASM_ASQP_EQUILIBRATE: H is equilibrated symmetrically before factoring, H' = D H D with
 * D = diag(H)^-1/2 (unit diagonal), so the deficiency rule below cannot fire and the factorisation is exact; the solve
 * scales g and the rows by D and unscales the answer.  VES_ASQP_EQUILIBRATE=0 is the control (1 forces it on). */
static int asqp_equilibrate(void)
{
    static volatile int cached = -1;
    if (cached < 0) { const char *e = getenv("VES_ASQP_EQUILIBRATE"); cached = e && *e ? (*e != '0') : (ASM_ASQP_EQUILIBRATE != 0); }
    return cached;
}

struct ActiveSetQpFactor {
    int n, hn;
    SparseFactor_T factor;
    double *scale;                /* D, when equilibrated; NULL otherwise */
    double factor_seconds;
    int ridge_retries;
    int *hr, *hc; double *half;   /* H kept for the running objective */
    double value_limit;
};

void ActiveSetQp_limit(ActiveSetQpFactor_T factor, double limit) { if (factor) factor->value_limit = limit; }

int ActiveSetQp_factor(int n, int hn, const int *hr, const int *hc, const double *hv,
                       ActiveSetQpFactor_T *out, ActiveSetQpStats *stats)
{
    if (stats) { memset(stats, 0, sizeof *stats); stats->reason = ASQP_REASON_INPUT; }
    if (out) *out = NULL;
    if (asqp_expired()) { if (stats) stats->reason = ASQP_REASON_TIME; return 0; }
    if (n <= 0 || hn < 0 || !hr || !hc || !hv || !out) return 0;
    for (int k = 0; k < hn; k++) if (hr[k] < 0 || hr[k] >= n || hc[k] < 0 || hc[k] > hr[k] || !isfinite(hv[k])) return 0;
    double *half = malloc((size_t)(hn ? hn : 1) * sizeof *half);
    double *diag = calloc((size_t)n, sizeof *diag);
    ActiveSetQpFactor_T f = calloc(1, sizeof *f);
    int factored = 0;
    if (!half || !diag || !f) { if (stats) stats->reason = ASQP_REASON_MEMORY; goto done; }
    f->n = n; f->hn = hn; f->value_limit = INFINITY;
    /* true Hessian from the doubled convention */
    for (int k = 0; k < hn; k++) { half[k] = 0.5 * hv[k]; if (hr[k] == hc[k]) diag[hr[k]] += half[k]; }
    if (asqp_equilibrate()) {
        f->scale = malloc((size_t)n * sizeof *f->scale);
        if (!f->scale) { if (stats) stats->reason = ASQP_REASON_MEMORY; goto done; }
        for (int i = 0; i < n; i++) f->scale[i] = diag[i] > 0.0 && isfinite(diag[i]) ? 1.0 / sqrt(diag[i]) : 1.0;
        for (int k = 0; k < hn; k++) half[k] *= f->scale[hr[k]] * f->scale[hc[k]];
        for (int i = 0; i < n; i++) diag[i] = 0.0;
        for (int k = 0; k < hn; k++) if (hr[k] == hc[k]) diag[hr[k]] += half[k];
    }
    f->hr = malloc((size_t)(hn ? hn : 1) * sizeof *f->hr); f->hc = malloc((size_t)(hn ? hn : 1) * sizeof *f->hc); f->half = malloc((size_t)(hn ? hn : 1) * sizeof *f->half);
    if (!f->hr || !f->hc || !f->half) { if (stats) stats->reason = ASQP_REASON_MEMORY; goto done; }
    memcpy(f->hr, hr, (size_t)hn * sizeof *f->hr); memcpy(f->hc, hc, (size_t)hn * sizeof *f->hc); memcpy(f->half, half, (size_t)hn * sizeof *f->half);
    /* Factor: exact first, ridged only when that fails. */
    {
        double t0 = ves_clock_sec(), dmax = 0.0;
        for (int i = 0; i < n; i++) if (diag[i] > dmax) dmax = diag[i];
        /* Attempt 0 factors a well-posed H EXACTLY, ridging only coordinates
         * with no curvature at all: the C/Python parity check holds the step
         * to 1e-6, and on an ill-conditioned closure step even a 1e-8
         * relative ridge moved it by 4e-6.  A merely semidefinite H, which
         * TAUCS now refuses cleanly (its multifrontal unwind's double free is
         * fixed), is retried with a ridge RELATIVE to each coordinate's own
         * curvature, as OSQP's sigma is after equilibration -- a ridge
         * measured against the largest entry biased the weakest coordinates
         * by 1e-3 of their stiffness.  A dead coordinate takes the largest
         * entry's share so its step stays finite. */
        double floor_ridge = (dmax > 0.0 ? dmax : 1.0) * ASQP_RIDGE;
        int deficient = 0;
        for (int i = 0; i < n; i++) if (!(diag[i] > 1e-12 * dmax)) deficient++;
        const double levels[3] = { 0.0, ASQP_RIDGE, 100.0 * ASQP_RIDGE };
        for (int level = 0; level < 3 && !factored; level++) {
            if (asqp_expired()) break;
            if (level > 0 || deficient) f->ridge_retries++;
            if (level == 0 && !deficient) { factored = Sparse_factor_spd(n, hn, hr, hc, half, &f->factor) == 0; continue; }
            int hn2 = hn + n; int *rr = malloc((size_t)hn2 * sizeof *rr), *cc = malloc((size_t)hn2 * sizeof *cc); double *vv = malloc((size_t)hn2 * sizeof *vv);
            if (rr && cc && vv) {
                memcpy(rr, hr, (size_t)hn * sizeof *rr); memcpy(cc, hc, (size_t)hn * sizeof *cc); memcpy(vv, half, (size_t)hn * sizeof *vv);
                for (int i = 0; i < n; i++) { rr[hn + i] = i; cc[hn + i] = i; vv[hn + i] = diag[i] > 1e-12 * dmax ? levels[level] * diag[i] : floor_ridge; }
                factored = Sparse_factor_spd(n, hn2, rr, cc, vv, &f->factor) == 0;
            }
            free(rr); free(cc); free(vv);
        }
        f->factor_seconds = ves_clock_sec() - t0;
        if (stats) { stats->factor_seconds = f->factor_seconds; stats->ridge_retries = f->ridge_retries; stats->reason = factored ? ASQP_REASON_OK : ASQP_REASON_FACTOR; }
    }
done:
    free(half); free(diag);
    if (!factored) { ActiveSetQp_free(&f); return 0; }
    *out = f;
    return 1;
}

void ActiveSetQp_free(ActiveSetQpFactor_T *factor)
{
    if (!factor || !*factor) return;
    if ((*factor)->factor) Sparse_factor_free(&(*factor)->factor);
    free((*factor)->hr); free((*factor)->hc); free((*factor)->half); free((*factor)->scale);
    free(*factor); *factor = NULL;
}

int ActiveSetQp_model(ActiveSetQpFactor_T f, const double *target, double *model)
{
    if (!f || !f->factor || !target || !model) return 0;
    const int n = f->n;
    double *g = malloc((size_t)n * sizeof *g), *x = malloc((size_t)n * sizeof *x);
    int ok = g && x;
    if (ok) {
        for (int i = 0; i < n; i++) { g[i] = 0.5 * target[i] * (f->scale ? f->scale[i] : 1.0); if (!isfinite(g[i])) ok = 0; }   /* rhs = -g, in the equilibrated units when the factor is */
        ok = ok && Sparse_factor_solve(f->factor, g, x) == 0;
        double value = 0.0;
        for (int i = 0; ok && i < n; i++) { if (!isfinite(x[i])) ok = 0; value += -0.5 * target[i] * (f->scale ? f->scale[i] : 1.0) * x[i]; }
        if (ok) *model = 0.5 * value;   /* 1/2 g'x at Hx = -g */
    }
    free(g); free(x);
    return ok;
}

int ActiveSetQp_solve_factored(ActiveSetQpFactor_T f, const double *target, int m, int an,
                               const int *ar, const int *ac, const double *av, const double *upper,
                               double *result, ActiveSetQpStats *stats)
{ return ActiveSetQp_solve_warm(f, target, m, an, ar, ac, av, upper, result, stats, NULL, NULL, 0); }

int ActiveSetQp_solve_warm(ActiveSetQpFactor_T f, const double *target, int m, int an,
                           const int *ar, const int *ac, const double *av, const double *upper,
                           double *result, ActiveSetQpStats *stats, int *rows, int *count, int capacity)
{
    ActiveSetQpStats local; memset(&local, 0, sizeof local);
    if (stats) { memset(stats, 0, sizeof *stats); stats->reason = ASQP_REASON_INPUT; }
    if (!f || !f->factor || m < 0 || an < 0 || !target || !result || (m && !upper) || (an && (!ar || !ac || !av))) return 0;
    const int n = f->n;
    for (int k = 0; k < an; k++) if (ar[k] < 0 || ar[k] >= m || ac[k] < 0 || ac[k] >= n || !isfinite(av[k])) return 0;
    for (int i = 0; i < n; i++) if (!isfinite(target[i])) return 0;
    for (int i = 0; i < m; i++) if (!isfinite(upper[i])) return 0;
    local.factor_seconds = f->factor_seconds; local.ridge_retries = f->ridge_retries;
    int ok = 0, most = m < n ? m : n; if (most > ASQP_MAX_ACTIVE) most = ASQP_MAX_ACTIVE; if (most < 1) most = 1;
    int cap = most < asqp_initial_cap ? most : asqp_initial_cap; if (cap < 1) cap = 1;
    Asqp q; memset(&q, 0, sizeof q); q.n = n; q.m = m; q.cap = cap; q.max_cap = most; q.upper = upper; q.factor = f->factor;
    q.hn = f->hn; q.hr = f->hr; q.hc = f->hc; q.half = f->half; q.value_limit = f->value_limit;
    if (rows && count && capacity > 0) { q.warm = rows; q.nwarm = *count > 0 ? *count : 0; q.warm_cap = capacity; }
    double *scaled_target = NULL, *scaled_av = NULL;
    if (f->scale) {   /* the equilibrated problem: g' = D g, a_i' = D a_i (u unchanged), x = D x' */
        scaled_target = malloc((size_t)n * sizeof *scaled_target); scaled_av = malloc((size_t)(an ? an : 1) * sizeof *scaled_av);
        if (!scaled_target || !scaled_av) { free(scaled_target); free(scaled_av); if (stats) stats->reason = ASQP_REASON_MEMORY; return 0; }
        for (int i = 0; i < n; i++) scaled_target[i] = target[i] * f->scale[i];
        for (int k = 0; k < an; k++) scaled_av[k] = av[k] * f->scale[ac[k]];
        target = scaled_target; av = scaled_av;
    }
    double *g = malloc((size_t)n * sizeof *g);
    int *counts = calloc((size_t)(m ? m : 1), sizeof *counts);
    q.row = malloc((size_t)(m ? m : 1) * sizeof *q.row); q.ids = malloc((size_t)(an ? an : 1) * sizeof *q.ids); q.vals = malloc((size_t)(an ? an : 1) * sizeof *q.vals);
    q.x = malloc((size_t)n * sizeof *q.x); q.yp = malloc((size_t)n * sizeof *q.yp); q.z = malloc((size_t)n * sizeof *q.z); q.rhs = malloc((size_t)n * sizeof *q.rhs);
    q.lambda = calloc((size_t)cap, sizeof *q.lambda); q.s = malloc((size_t)cap * sizeof *q.s); q.r = malloc((size_t)cap * sizeof *q.r);
    q.W = malloc((size_t)cap * sizeof *q.W); q.inW = calloc((size_t)(m ? m : 1), sizeof *q.inW);
    q.M = calloc((size_t)cap * (size_t)cap, sizeof *q.M); q.L = calloc((size_t)cap * (size_t)cap, sizeof *q.L);
    if (!g || !counts || !q.row || !q.ids || !q.vals || !q.x || !q.yp || !q.z || !q.rhs ||
        !q.lambda || !q.s || !q.r || !q.W || !q.inW || !q.M || !q.L) { local.reason = ASQP_REASON_MEMORY; goto done; }
    /* gradient from the doubled convention */
    for (int i = 0; i < n; i++) g[i] = -0.5 * target[i];
    q.g = g;
    /* constraint rows to CSR (entries kept in input order within a row) */
    for (int k = 0; k < an; k++) counts[ar[k]]++;
    { int at = 0; for (int i = 0; i < m; i++) { q.row[i].first = at; q.row[i].count = 0; at += counts[i]; } }
    for (int k = 0; k < an; k++) { AsqpRow *rw = &q.row[ar[k]]; q.ids[rw->first + rw->count] = ac[k]; q.vals[rw->first + rw->count] = av[k]; rw->count++; }
    q.st = local;
    ok = asqp_run(&q, g);
    local = q.st;
    if (ok) { memcpy(result, q.x, (size_t)n * sizeof *result); if (f->scale) for (int i = 0; i < n; i++) result[i] *= f->scale[i]; }
    if (count && q.warm) *count = ok ? q.nwarm : 0;
done:
    free(scaled_target); free(scaled_av);
    free(q.need);
    free(g); free(counts); free(q.row); free(q.ids); free(q.vals);
    free(q.x); free(q.yp); free(q.z); free(q.rhs); free(q.lambda); free(q.s); free(q.r); free(q.W); free(q.inW); free(q.M); free(q.L);
    if (stats) *stats = local;
    return ok;
}

int ActiveSetQp_solve_stats(int n, int hn, const int *hr, const int *hc, const double *hv,
                            const double *target, int m, int an, const int *ar, const int *ac,
                            const double *av, const double *upper, double *result,
                            ActiveSetQpStats *stats)
{
    ActiveSetQpFactor_T f = NULL; ActiveSetQpStats fs;
    if (!ActiveSetQp_factor(n, hn, hr, hc, hv, &f, &fs)) { if (stats) *stats = fs; return 0; }
    int ok = ActiveSetQp_solve_factored(f, target, m, an, ar, ac, av, upper, result, stats);
    ActiveSetQp_free(&f);
    return ok;
}

int ActiveSetQp_solve(int n, int hn, const int *hr, const int *hc, const double *hv,
                      const double *target, int m, int an, const int *ar, const int *ac,
                      const double *av, const double *upper, double *result)
{ return ActiveSetQp_solve_stats(n, hn, hr, hc, hv, target, m, an, ar, ac, av, upper, result, NULL); }

const char *ActiveSetQp_reason(int reason)
{
    switch (reason) {
    case ASQP_REASON_OK: return "solved";
    case ASQP_REASON_INPUT: return "invalid input";
    case ASQP_REASON_MEMORY: return "out of memory";
    case ASQP_REASON_FACTOR: return "H would not factor";
    case ASQP_REASON_SOLVE: return "triangular solve failed";
    case ASQP_REASON_INFEASIBLE: return "infeasible rows";
    case ASQP_REASON_STEPS: return "step guard exhausted";
    case ASQP_REASON_CAP: return "working set outgrew its cap";
    case ASQP_REASON_DENSE: return "working-set Cholesky lost definiteness";
    case ASQP_REASON_ILLPOSED: return "objective beyond the caller's limit";
    case ASQP_REASON_TIME: return "outran its work budget (or its caller's deadline)";
    default: return "?";
    }
}

/* ---- case files ------------------------------------------------------------------ */

#define ASQP_CASE_MAGIC 0x31505153u

int ActiveSetQp_write_case(const char *path, int n, int hn, const int *hr, const int *hc, const double *hv,
                           const double *target, int m, int an, const int *ar, const int *ac,
                           const double *av, const double *upper)
{
    if (!path || n <= 0 || hn < 0 || m < 0 || an < 0) return -1;
    FILE *fp = fopen(path, "wb"); if (!fp) return -1;
    unsigned magic = ASQP_CASE_MAGIC; int dims[4] = { n, hn, m, an }; int ok = 1;
    ok = ok && fwrite(&magic, sizeof magic, 1, fp) == 1 && fwrite(dims, sizeof dims, 1, fp) == 1;
    ok = ok && (hn == 0 || (fwrite(hr, sizeof *hr, (size_t)hn, fp) == (size_t)hn && fwrite(hc, sizeof *hc, (size_t)hn, fp) == (size_t)hn
                            && fwrite(hv, sizeof *hv, (size_t)hn, fp) == (size_t)hn));
    ok = ok && fwrite(target, sizeof *target, (size_t)n, fp) == (size_t)n;
    ok = ok && (an == 0 || (fwrite(ar, sizeof *ar, (size_t)an, fp) == (size_t)an && fwrite(ac, sizeof *ac, (size_t)an, fp) == (size_t)an
                            && fwrite(av, sizeof *av, (size_t)an, fp) == (size_t)an));
    ok = ok && (m == 0 || fwrite(upper, sizeof *upper, (size_t)m, fp) == (size_t)m);
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

/* 1/2 x'Hx + g'x in the doubled convention, and the largest row violation. */
static void asqp_report(int n, int hn, const int *hr, const int *hc, const double *hv, const double *target,
                        int m, int an, const int *ar, const int *ac, const double *av, const double *upper,
                        const double *x, double *objective, double *violation)
{
    double xhx = 0.0, gx = 0.0, worst = 0.0;
    for (int k = 0; k < hn; k++) xhx += 0.5 * hv[k] * (hr[k] == hc[k] ? x[hr[k]] * x[hr[k]] : 2.0 * x[hr[k]] * x[hc[k]]);
    for (int i = 0; i < n; i++) gx += -0.5 * target[i] * x[i];
    double *ax = calloc((size_t)(m ? m : 1), sizeof *ax);
    if (ax) {
        for (int k = 0; k < an; k++) ax[ar[k]] += av[k] * x[ac[k]];
        for (int i = 0; i < m; i++) if (ax[i] - upper[i] > worst) worst = ax[i] - upper[i];
    }
    free(ax);
    *objective = 0.5 * xhx + gx; *violation = worst;
}

int ActiveSetQp_replay_case(const char *path, double value_limit)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "qp-case: cannot open %s\n", path); return -1; }
    unsigned magic = 0; int d[4] = { 0, 0, 0, 0 };
    if (fread(&magic, sizeof magic, 1, fp) != 1 || magic != ASQP_CASE_MAGIC || fread(d, sizeof d, 1, fp) != 1
        || d[0] <= 0 || d[1] < 0 || d[2] < 0 || d[3] < 0) { fclose(fp); fprintf(stderr, "qp-case: %s is not a case file\n", path); return -1; }
    const int n = d[0], hn = d[1], m = d[2], an = d[3];
    int *hr = malloc((size_t)(hn ? hn : 1) * sizeof *hr), *hc = malloc((size_t)(hn ? hn : 1) * sizeof *hc);
    double *hv = malloc((size_t)(hn ? hn : 1) * sizeof *hv), *target = malloc((size_t)n * sizeof *target);
    int *ar = malloc((size_t)(an ? an : 1) * sizeof *ar), *ac = malloc((size_t)(an ? an : 1) * sizeof *ac);
    double *av = malloc((size_t)(an ? an : 1) * sizeof *av), *upper = malloc((size_t)(m ? m : 1) * sizeof *upper);
    double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
    int ok = hr && hc && hv && target && ar && ac && av && upper && x && y, rc = -1;
    ok = ok && (hn == 0 || (fread(hr, sizeof *hr, (size_t)hn, fp) == (size_t)hn && fread(hc, sizeof *hc, (size_t)hn, fp) == (size_t)hn
                            && fread(hv, sizeof *hv, (size_t)hn, fp) == (size_t)hn));
    ok = ok && fread(target, sizeof *target, (size_t)n, fp) == (size_t)n;
    ok = ok && (an == 0 || (fread(ar, sizeof *ar, (size_t)an, fp) == (size_t)an && fread(ac, sizeof *ac, (size_t)an, fp) == (size_t)an
                            && fread(av, sizeof *av, (size_t)an, fp) == (size_t)an));
    ok = ok && (m == 0 || fread(upper, sizeof *upper, (size_t)m, fp) == (size_t)m);
    fclose(fp);
    if (!ok) { fprintf(stderr, "qp-case: %s is truncated\n", path); goto done; }
    {
        ActiveSetQpStats st; double t0 = ves_clock_sec(); int solved = 0;
        { ActiveSetQpFactor_T f = NULL; ActiveSetQpStats fs;
          if (ActiveSetQp_factor(n, hn, hr, hc, hv, &f, &fs)) { ActiveSetQp_limit(f, value_limit); solved = ActiveSetQp_solve_factored(f, target, m, an, ar, ac, av, upper, x, &st); ActiveSetQp_free(&f); }
          else st = fs; }
        double t1 = ves_clock_sec(), f = 0.0, viol = 0.0;
        if (solved) asqp_report(n, hn, hr, hc, hv, target, m, an, ar, ac, av, upper, x, &f, &viol);
        fprintf(stderr, "qp-case %s: n %d, nnz %d, rows %d, row entries %d\n", path, n, hn, m, an);
        fprintf(stderr, "  active set: %s (%s); active %d, steps %d, dropped %d, ridge %d, factor %.2f s, solves %.2f s, total %.2f s",
                solved ? "solved" : "REFUSED", ActiveSetQp_reason(st.reason), st.active, st.iterations, st.dropped, st.ridge_retries,
                st.factor_seconds, st.solve_seconds, t1 - t0);
        if (solved) fprintf(stderr, "; objective %.9g, max violation %.3g", f, viol);
        fprintf(stderr, "\n");
        t0 = ves_clock_sec();
        int osqp = ConvexQp_solve(n, hn, hr, hc, hv, target, m, an, ar, ac, av, upper, y);
        t1 = ves_clock_sec();
        double f2 = 0.0, viol2 = 0.0;
        if (osqp) asqp_report(n, hn, hr, hc, hv, target, m, an, ar, ac, av, upper, y, &f2, &viol2);
        fprintf(stderr, "  OSQP: %s in %.2f s", osqp ? "solved" : "REFUSED", t1 - t0);
        if (osqp) fprintf(stderr, "; objective %.9g, max violation %.3g", f2, viol2);
        if (solved && osqp) { double dmax = 0.0; for (int i = 0; i < n; i++) if (fabs(x[i] - y[i]) > dmax) dmax = fabs(x[i] - y[i]); fprintf(stderr, "; max |x_as - x_osqp| %.3g", dmax); }
        fprintf(stderr, "\n");
        rc = solved ? 0 : 1;
    }
done:
    free(hr); free(hc); free(hv); free(target); free(ar); free(ac); free(av); free(upper); free(x); free(y);
    return rc;
}

/* (2026-11-02, bottom-up speed lane) A/B of ActiveSetQp_need_solves on one case: the same factor solved with full
 * solves (0) and with need solves (1), warm-started from the case's ".warm" sidecar when one exists (the binding rows
 * the restoration seeded it with). Prints both timings; 0 when the two results and their statistics are identical
 * bit for bit, 1 when they differ, -1 when the case is unreadable. */
static int asqp_read_case(const char *path, int *d, int **hr, int **hc, double **hv, double **target, int **ar, int **ac,
                          double **av, double **upper)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    unsigned magic = 0;
    if (fread(&magic, sizeof magic, 1, fp) != 1 || magic != ASQP_CASE_MAGIC || fread(d, sizeof(int), 4, fp) != 4
        || d[0] <= 0 || d[1] < 0 || d[2] < 0 || d[3] < 0) { fclose(fp); return -1; }
    const int n = d[0], hn = d[1], m = d[2], an = d[3];
    *hr = malloc((size_t)(hn ? hn : 1) * sizeof **hr); *hc = malloc((size_t)(hn ? hn : 1) * sizeof **hc);
    *hv = malloc((size_t)(hn ? hn : 1) * sizeof **hv); *target = malloc((size_t)n * sizeof **target);
    *ar = malloc((size_t)(an ? an : 1) * sizeof **ar); *ac = malloc((size_t)(an ? an : 1) * sizeof **ac);
    *av = malloc((size_t)(an ? an : 1) * sizeof **av); *upper = malloc((size_t)(m ? m : 1) * sizeof **upper);
    int ok = *hr && *hc && *hv && *target && *ar && *ac && *av && *upper;
    ok = ok && (hn == 0 || (fread(*hr, sizeof **hr, (size_t)hn, fp) == (size_t)hn && fread(*hc, sizeof **hc, (size_t)hn, fp) == (size_t)hn
                            && fread(*hv, sizeof **hv, (size_t)hn, fp) == (size_t)hn));
    ok = ok && fread(*target, sizeof **target, (size_t)n, fp) == (size_t)n;
    ok = ok && (an == 0 || (fread(*ar, sizeof **ar, (size_t)an, fp) == (size_t)an && fread(*ac, sizeof **ac, (size_t)an, fp) == (size_t)an
                            && fread(*av, sizeof **av, (size_t)an, fp) == (size_t)an));
    ok = ok && (m == 0 || fread(*upper, sizeof **upper, (size_t)m, fp) == (size_t)m);
    fclose(fp);
    return ok ? 0 : -1;
}

int ActiveSetQp_bench_case(const char *path, int repeats)
{
    int d[4] = { 0, 0, 0, 0 }, *hr = NULL, *hc = NULL, *ar = NULL, *ac = NULL;
    double *hv = NULL, *target = NULL, *av = NULL, *upper = NULL;
    if (asqp_read_case(path, d, &hr, &hc, &hv, &target, &ar, &ac, &av, &upper)) {
        fprintf(stderr, "qp-bench: %s is not a readable case\n", path);
        free(hr); free(hc); free(hv); free(target); free(ar); free(ac); free(av); free(upper); return -1;
    }
    const int n = d[0], hn = d[1], m = d[2], an = d[3];
    int seeds = 0, *seed = NULL;
    {   char wpath[1100]; snprintf(wpath, sizeof wpath, "%s.warm", path);
        FILE *fp = fopen(wpath, "rb");
        if (fp) {
            if (fread(&seeds, sizeof seeds, 1, fp) == 1 && seeds > 0 && seeds <= 1 << 20) {
                seed = malloc((size_t)seeds * sizeof *seed);
                if (!seed || fread(seed, sizeof *seed, (size_t)seeds, fp) != (size_t)seeds) { free(seed); seed = NULL; seeds = 0; }
            } else seeds = 0;
            fclose(fp);
        }
    }
    double *x[2] = { malloc((size_t)n * sizeof(double)), malloc((size_t)n * sizeof(double)) };
    int cap = seeds > 8192 ? seeds : 8192, *rows[2] = { malloc((size_t)cap * sizeof(int)), malloc((size_t)cap * sizeof(int)) }, count[2] = { 0, 0 };
    ActiveSetQpStats st[2]; memset(st, 0, sizeof st);
    double best[2] = { INFINITY, INFINITY }, sweep[2] = { 0, 0 };
    int solved[2] = { 0, 0 }, rc = -1;
    ActiveSetQpFactor_T f = NULL; ActiveSetQpStats fs;
    if (!x[0] || !x[1] || !rows[0] || !rows[1] || !ActiveSetQp_factor(n, hn, hr, hc, hv, &f, &fs)) {
        fprintf(stderr, "qp-bench: %s: no factor (%s)\n", path, ActiveSetQp_reason(fs.reason)); goto done;
    }
    for (int rep = 0; rep < (repeats > 0 ? repeats : 1); rep++)
        for (int mode = 0; mode < 2; mode++) {
            ActiveSetQp_need_solves(mode);
            Sparse_need_times(NULL, NULL);
            count[mode] = seeds; if (seeds) memcpy(rows[mode], seed, (size_t)seeds * sizeof(int));
            double t0 = ves_clock_sec();
            solved[mode] = ActiveSetQp_solve_warm(f, target, m, an, ar, ac, av, upper, x[mode], &st[mode], seeds ? rows[mode] : NULL, seeds ? &count[mode] : NULL, cap);
            double t = ves_clock_sec() - t0; if (t < best[mode]) best[mode] = t;
            if (mode) Sparse_need_times(&sweep[0], &sweep[1]);
        }
    ActiveSetQp_need_solves(1);
    {
        int same = solved[0] == solved[1] && st[0].iterations == st[1].iterations && st[0].active == st[1].active &&
                   st[0].dropped == st[1].dropped && st[0].warm == st[1].warm && count[0] == count[1] &&
                   (!solved[0] || memcmp(x[0], x[1], (size_t)n * sizeof(double)) == 0) &&
                   (!count[0] || memcmp(rows[0], rows[1], (size_t)count[0] * sizeof(int)) == 0);
        fprintf(stderr, "qp-bench %s: n %d, nnz %d, rows %d, seeds %d; full: %s %.3f s (solves %.3f s), steps %d, active %d; "
                "need: %s %.3f s (solves %.3f s); %s; speedup %.2fx\n",
                path, n, hn, m, seeds, solved[0] ? "solved" : ActiveSetQp_reason(st[0].reason), best[0], st[0].solve_seconds,
                st[0].iterations, st[0].active, solved[1] ? "solved" : ActiveSetQp_reason(st[1].reason), best[1], st[1].solve_seconds,
                same ? "IDENTICAL bits" : "DIFFERENT", best[1] > 0 ? best[0] / best[1] : 0.0);
        fprintf(stderr, "qp-bench %s: need solves: forward sweeps %.3f s, backward sweeps %.3f s\n", path, sweep[0], sweep[1]);
        rc = same ? 0 : 1;
    }
done:
    ActiveSetQp_free(&f);
    free(x[0]); free(x[1]); free(rows[0]); free(rows[1]); free(seed);
    free(hr); free(hc); free(hv); free(target); free(ar); free(ac); free(av); free(upper);
    return rc;
}

/* ---- selftest -------------------------------------------------------------------- */

static unsigned asqp_rng(unsigned *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
static double asqp_unit(unsigned *s) { return (double)(asqp_rng(s) % 1000000) / 1000000.0 - 0.5; }

/* KKT residual of x for min 1/2 x'Hx + g'x, a_i'x <= u_i; multipliers by
 * nonnegative least squares are not needed: check primal feasibility, and
 * stationarity restricted to the binding set through a tiny dense solve. */
static int asqp_kkt_ok(int n, int hn, const int *hr, const int *hc, const double *hv, const double *target,
                       int m, int an, const int *ar, const int *ac, const double *av, const double *upper,
                       const double *x, double tol)
{
    double *Hx = calloc((size_t)n, sizeof *Hx), *g = malloc((size_t)n * sizeof *g), *resid = malloc((size_t)n * sizeof *resid);
    int ok = Hx && g && resid;
    if (ok) {
        double dmax = 0.0, *dg = calloc((size_t)n, sizeof *dg);
        if (!dg) { free(Hx); free(g); free(resid); return 0; }
        for (int k = 0; k < hn; k++) { double v = 0.5 * hv[k]; Hx[hr[k]] += v * x[hc[k]]; if (hr[k] != hc[k]) Hx[hc[k]] += v * x[hr[k]]; else dg[hr[k]] += v; }
        for (int i = 0; i < n; i++) if (dg[i] > dmax) dmax = dg[i];
        /* the solver minimises the RIDGED objective: stationarity holds for H + diag(ridge_i) */
        for (int i = 0; i < n; i++) {
            double ridge = dg[i] > 1e-12 * dmax ? 0.0 : (dmax > 0.0 ? dmax : 1.0) * ASQP_RIDGE;   /* attempt 0: exact on live coordinates */
            g[i] = -0.5 * target[i]; resid[i] = Hx[i] + ridge * x[i] + g[i];
        }
        free(dg);
        /* feasibility */
        for (int i = 0; i < m && ok; i++) {
            double ax = 0; for (int k = 0; k < an; k++) if (ar[k] == i) ax += av[k] * x[ac[k]];
            if (ax > upper[i] + tol * (1 + fabs(upper[i]))) ok = 0;
        }
        /* stationarity: resid must be a nonnegative combination of binding rows.
         * With at most a handful binding, solve the small least squares and
         * check the fit and the sign of every coefficient. */
        int bind[64], nb = 0;
        for (int i = 0; i < m && nb < 64; i++) {
            double ax = 0; for (int k = 0; k < an; k++) if (ar[k] == i) ax += av[k] * x[ac[k]];
            if (fabs(ax - upper[i]) <= 1e-6 * (1 + fabs(upper[i]))) bind[nb++] = i;
        }
        double A[64][64] = {{0}}, b[64] = {0}, lam[64] = {0};
        for (int i = 0; i < nb; i++) for (int j = 0; j < nb; j++) {
            double d = 0; for (int p = 0; p < an; p++) if (ar[p] == bind[i]) for (int qq = 0; qq < an; qq++) if (ar[qq] == bind[j] && ac[qq] == ac[p]) d += av[p] * av[qq];
            A[i][j] = d + (i == j ? 1e-14 : 0);
        }
        for (int i = 0; i < nb; i++) { double d = 0; for (int p = 0; p < an; p++) if (ar[p] == bind[i]) d += av[p] * (-resid[ac[p]]); b[i] = d; }
        /* Gaussian elimination */
        for (int i = 0; i < nb && ok; i++) {
            int piv = i; for (int r = i + 1; r < nb; r++) if (fabs(A[r][i]) > fabs(A[piv][i])) piv = r;
            if (fabs(A[piv][i]) < 1e-18) { ok = 0; break; }
            if (piv != i) { for (int c = 0; c < nb; c++) { double t = A[i][c]; A[i][c] = A[piv][c]; A[piv][c] = t; } double t = b[i]; b[i] = b[piv]; b[piv] = t; }
            for (int r = i + 1; r < nb; r++) { double f = A[r][i] / A[i][i]; for (int c = i; c < nb; c++) A[r][c] -= f * A[i][c]; b[r] -= f * b[i]; }
        }
        for (int i = nb - 1; i >= 0 && ok; i--) { double sum = b[i]; for (int c = i + 1; c < nb; c++) sum -= A[i][c] * lam[c]; lam[i] = sum / A[i][i]; }
        for (int i = 0; i < nb && ok; i++) if (lam[i] < -tol) ok = 0;
        if (ok) {
            double worst = 0;
            for (int v = 0; v < n; v++) {
                double r = resid[v]; for (int i = 0; i < nb; i++) for (int p = 0; p < an; p++) if (ar[p] == bind[i] && ac[p] == v) r += lam[i] * av[p];
                if (fabs(r) > worst) worst = fabs(r);
            }
            if (worst > tol * (1 + fabs(x[0]))) ok = 0;
        }
    }
    free(Hx); free(g); free(resid);
    return ok;
}

int ActiveSetQp_selftest(void)
{
    int fails = 0, seen = 0;
#define ASQP_CASE(name) do { if (fails != seen) { fprintf(stderr, "  active_set_qp: case %s failed (%d)\n", name, fails - seen); seen = fails; } } while (0)
    /* Hand cases are checked to 1e-7: a well-posed H is factored exactly, but
     * a case with a dead coordinate carries that coordinate's ASQP_RIDGE floor. */
    /* 1. one variable, unconstrained: min 1/2*4x^2 - 8x -> x = 2 (stored H = 8, target = 16) */
    { int hr[1] = {0}, hc[1] = {0}; double hv[1] = {8.0}, target[1] = {16.0}, x = 0;
      if (!ActiveSetQp_solve(1, 1, hr, hc, hv, target, 0, 0, NULL, NULL, NULL, NULL, &x) || fabs(x - 2.0) > 1e-7) fails++; }
    ASQP_CASE("1 unconstrained");
    /* 2. same with x <= 1 binding -> x = 1; and with x <= 5 slack -> x = 2 */
    { int hr[1] = {0}, hc[1] = {0}, ar[1] = {0}, ac[1] = {0}; double hv[1] = {8.0}, target[1] = {16.0}, av[1] = {1.0}, up[1] = {1.0}, x = 0;
      if (!ActiveSetQp_solve(1, 1, hr, hc, hv, target, 1, 1, ar, ac, av, up, &x) || fabs(x - 1.0) > 1e-7) fails++;
      up[0] = 5.0; if (!ActiveSetQp_solve(1, 1, hr, hc, hv, target, 1, 1, ar, ac, av, up, &x) || fabs(x - 2.0) > 1e-7) fails++; }
    ASQP_CASE("2 binding/slack bound");
    /* 3. negative upper bound forces a nonzero correction: min 1/2 x^2, -x <= -3 -> x = 3 */
    { int hr[1] = {0}, hc[1] = {0}, ar[1] = {0}, ac[1] = {0}; double hv[1] = {2.0}, target[1] = {0.0}, av[1] = {-1.0}, up[1] = {-3.0}, x = 0;
      if (!ActiveSetQp_solve(1, 1, hr, hc, hv, target, 1, 1, ar, ac, av, up, &x) || fabs(x - 3.0) > 1e-7) fails++; }
    ASQP_CASE("3 negative upper bound");
    /* 4. infeasible pair: x <= 0 and -x <= -1 -> refused */
    { int hr[1] = {0}, hc[1] = {0}, ar[2] = {0, 1}, ac[2] = {0, 0}; double hv[1] = {2.0}, target[1] = {0.0}, av[2] = {1.0, -1.0}, up[2] = {0.0, -1.0}, x = 0;
      if (ActiveSetQp_solve(1, 1, hr, hc, hv, target, 2, 2, ar, ac, av, up, &x)) fails++; }
    ASQP_CASE("4 infeasible pair");
    /* 5. two variables, a dependent duplicate row must not break the working set */
    { int hr[2] = {0, 1}, hc[2] = {0, 1}, ar[4] = {0, 0, 1, 1}, ac[4] = {0, 1, 0, 1};
      double hv[2] = {2.0, 2.0}, target[2] = {4.0, 4.0}, av[4] = {1.0, 1.0, 1.0, 1.0}, up[2] = {1.0, 1.0}, x[2] = {0, 0};
      if (!ActiveSetQp_solve(2, 2, hr, hc, hv, target, 2, 4, ar, ac, av, up, x) || fabs(x[0] - 0.5) > 1e-7 || fabs(x[1] - 0.5) > 1e-7) fails++; }
    ASQP_CASE("5 dependent duplicate row");
    /* 5b. a SINGULAR H (a coordinate with no curvature) must neither crash the
     * factorisation nor return a non-finite step: the ridge retry handles it. */
    { int hr[3] = {0, 1, 2}, hc[3] = {0, 1, 2}; double hv[3] = {4.0, 0.0, 4.0}, target[3] = {8.0, 0.0, -8.0}, x[3] = {0, 0, 0};
      ActiveSetQpStats st;
      int ok = ActiveSetQp_solve_stats(3, 3, hr, hc, hv, target, 0, 0, NULL, NULL, NULL, NULL, x, &st);
      if (!ok || !isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) || fabs(x[0] - 2.0) > 1e-7 || fabs(x[2] + 2.0) > 1e-7 || st.ridge_retries < 1) fails++;
      /* and the same coordinate absent from H altogether (no explicit zero) */
      int hr2[2] = {0, 2}, hc2[2] = {0, 2}; double hv2[2] = {4.0, 4.0};
      ok = ActiveSetQp_solve_stats(3, 2, hr2, hc2, hv2, target, 0, 0, NULL, NULL, NULL, NULL, x, &st);
      if (!ok || !isfinite(x[1]) || fabs(x[0] - 2.0) > 1e-7) fails++; }
    ASQP_CASE("5b singular H");
    /* 5c. the same deficiency inside a real supernodal tree: a 24x24 grid
     * Laplacian (+I) with three coordinates stripped of every entry, so the
     * multifrontal factorisation meets zero pivots deep in its recursion. */
    {
        enum { G = 24, N = G * G };
        int *hr = malloc((size_t)(5 * N) * sizeof *hr), *hc = malloc((size_t)(5 * N) * sizeof *hc); double *hv = malloc((size_t)(5 * N) * sizeof *hv);
        double *target = malloc((size_t)N * sizeof *target), *x = malloc((size_t)N * sizeof *x);
        int hn = 0, dead[3] = {5, 300, 570};
        for (int i = 0; i < N; i++) {
            int isdead = i == dead[0] || i == dead[1] || i == dead[2];
            if (!isdead) { hr[hn] = i; hc[hn] = i; hv[hn] = 2.0 * 5.0; hn++; }
            int r = i / G, c = i % G;
            int nb[2] = { c > 0 ? i - 1 : -1, r > 0 ? i - G : -1 };
            for (int k = 0; k < 2; k++) if (nb[k] >= 0) {
                int j = nb[k], jdead = j == dead[0] || j == dead[1] || j == dead[2];
                if (isdead || jdead) continue;
                hr[hn] = i; hc[hn] = j; hv[hn] = 2.0 * -1.0; hn++;
            }
            target[i] = 2.0 * ((i * 7919) % 13 - 6);
        }
        ActiveSetQpStats st; int ok = ActiveSetQp_solve_stats(N, hn, hr, hc, hv, target, 0, 0, NULL, NULL, NULL, NULL, x, &st);
        int finite = 1; for (int i = 0; i < N; i++) if (!isfinite(x[i])) finite = 0;
        if (!ok || !finite || st.ridge_retries < 1) fails++;
        free(hr); free(hc); free(hv); free(target); free(x);
    }
    ASQP_CASE("5c supernodal dead coordinates");
    /* 5d. indefinite H with a real supernodal tree: the factorisation must
     * FAIL CLEANLY, twice in a row, and a well-posed factorisation must still
     * succeed afterwards.  TAUCS's multifrontal unwind used to free the
     * parent's frontal matrix twice (ASAN heap-use-after-free, 2026-09-15). */
    {
        enum { G = 24, N = G * G };
        int *hr = malloc((size_t)(3 * N) * sizeof *hr), *hc = malloc((size_t)(3 * N) * sizeof *hc); double *hv = malloc((size_t)(3 * N) * sizeof *hv);
        int hn = 0;
        for (int i = 0; i < N; i++) {
            hr[hn] = i; hc[hn] = i; hv[hn] = (i == 300) ? -10.0 : 5.0; hn++;
            int r = i / G, c = i % G;
            if (c > 0) { hr[hn] = i; hc[hn] = i - 1; hv[hn] = -1.0; hn++; }
            if (r > 0) { hr[hn] = i; hc[hn] = i - G; hv[hn] = -1.0; hn++; }
        }
        SparseFactor_T f = NULL; int clean = 0;
        for (int rep = 0; rep < 2; rep++) { f = NULL; if (Sparse_factor_spd(N, hn, hr, hc, hv, &f) != 0 && f == NULL) clean++; else if (f) Sparse_factor_free(&f); }
        hv[0] = 5.0; for (int k = 0; k < hn; k++) if (hr[k] == 300 && hc[k] == 300) hv[k] = 5.0;
        double *b = malloc((size_t)N * sizeof *b), *x = malloc((size_t)N * sizeof *x);
        for (int i = 0; i < N; i++) b[i] = 1.0;
        int good = Sparse_factor_spd(N, hn, hr, hc, hv, &f) == 0 && Sparse_factor_solve(f, b, x) == 0 && isfinite(x[0]);
        if (f) Sparse_factor_free(&f);
        if (clean != 2 || !good) fails++;
        free(hr); free(hc); free(hv); free(b); free(x);
    }
    ASQP_CASE("5d indefinite clean failure");
    /* 6. random SPD problems: KKT conditions, and agreement with the OSQP path.
     * The working set starts at capacity 2 here so that every growth step
     * (re-striding M and L) is exercised and checked by the KKT residual. */
    asqp_initial_cap = 2;
    unsigned seed = 0x9E3779B9u; int agree_checked = 0, kkt_bad = 0, agree_bad = 0, refused_bad = 0;
    for (int trial = 0; trial < 24; trial++) {
        int n = 6 + (int)(asqp_rng(&seed) % 25), m = (int)(asqp_rng(&seed) % 20);
        int hn = 0, an = 0; int *hr = malloc((size_t)(n*n) * sizeof *hr), *hc = malloc((size_t)(n*n) * sizeof *hc); double *hv = malloc((size_t)(n*n) * sizeof *hv);
        int *ar = malloc((size_t)(m*n + 1) * sizeof *ar), *ac = malloc((size_t)(m*n + 1) * sizeof *ac); double *av = malloc((size_t)(m*n + 1) * sizeof *av);
        double *target = malloc((size_t)n * sizeof *target), *up = malloc((size_t)(m + 1) * sizeof *up), *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
        /* H = B'B + n*I built from random B, stored doubled and lower */
        double *B = malloc((size_t)n*n * sizeof *B);
        for (int i = 0; i < n*n; i++) B[i] = asqp_unit(&seed);
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double d = (i == j) ? (double)n : 0.0; for (int k = 0; k < n; k++) d += B[k*n + i] * B[k*n + j];
            if (fabs(d) > 1e-12 || i == j) { hr[hn] = i; hc[hn] = j; hv[hn] = 2.0 * d; hn++; }
        }
        for (int i = 0; i < n; i++) target[i] = -2.0 * asqp_unit(&seed) * 10.0;
        for (int i = 0; i < m; i++) {
            int nz = 1 + (int)(asqp_rng(&seed) % 3);
            for (int k = 0; k < nz; k++) { ar[an] = i; ac[an] = (int)(asqp_rng(&seed) % n); av[an] = asqp_unit(&seed) * 2.0; an++; }
            up[i] = asqp_unit(&seed) * 2.0 - 0.3;   /* some negative: forced corrections */
        }
        ActiveSetQpStats st; int ok = ActiveSetQp_solve_stats(n, hn, hr, hc, hv, target, m, an, ar, ac, av, up, x, &st);
        int osqp_ok = ConvexQp_solve(n, hn, hr, hc, hv, target, m, an, ar, ac, av, up, y);
        if (ok) {
            if (!asqp_kkt_ok(n, hn, hr, hc, hv, target, m, an, ar, ac, av, up, x, 1e-7)) { fails++; kkt_bad++; }
            if (osqp_ok) {
                double diff = 0, scale = 1; for (int i = 0; i < n; i++) { diff = fmax(diff, fabs(x[i] - y[i])); scale = fmax(scale, fabs(x[i])); }
                if (diff > 1e-4 * scale) { fails++; agree_bad++; }
                agree_checked++;
            }
        } else if (osqp_ok) {
            /* the active set refused what OSQP solved: only acceptable if OSQP's answer is itself infeasible */
            int feasible = 1;
            for (int i = 0; i < m; i++) { double ax = 0; for (int k = 0; k < an; k++) if (ar[k] == i) ax += av[k] * y[ac[k]]; if (ax > up[i] + 1e-5 * (1 + fabs(up[i]))) feasible = 0; }
            if (feasible) { fails++; refused_bad++; }
        }
        free(hr); free(hc); free(hv); free(ar); free(ac); free(av); free(target); free(up); free(x); free(y); free(B);
    }
    asqp_initial_cap = ASQP_INITIAL_ACTIVE;
    ASQP_CASE("6 random");
    /* 6b. THE WALL-CLOCK BUDGET.  The step guard is 8*rows + 1024, which on the 21x5x5's
     * restoration is 856,808 and never fires; the solve grinds to the working-set SIZE cap
     * instead and is refused after 4,773 s.  With the budget shrunk to nothing, a solve that
     * needs any add/drop steps must be refused ON TIME and say so, and the same solve must
     * succeed once the budget is restored -- so the budget is the only thing that changed. */
    {
        enum { N = 160 };   /* over the 64-step check interval, so the budget is really exercised */
        int hr[N], hc[N], ar[N], ac[N];
        double hv[N], target[N], av[N], up[N], x[N];
        int i = 0;
        for (i = 0; i < N; i++) {
            hr[i] = hc[i] = i; hv[i] = 2.0; target[i] = 20.0;   /* min sum (x_i - 10)^2 */
            ar[i] = i; ac[i] = i; av[i] = 1.0; up[i] = -1.0 - (double)i;   /* every row binds */
            x[i] = 0.0;
        }
        ActiveSetQpStats st;
        ActiveSetQp_deadline(ves_clock_sec()-1);
        if(ActiveSetQp_solve_stats(N,N,hr,hc,hv,target,N,N,ar,ac,av,up,x,&st) || st.reason!=ASQP_REASON_TIME)fails++;
        for(i=0;i<N;i++)if(x[i]!=0)fails++;
        ActiveSetQp_deadline(0);
        int solved = ActiveSetQp_solve_stats(N, N, hr, hc, hv, target, N, N, ar, ac, av, up, x, &st);
        int steps = st.iterations;
        if (!solved || steps < 64) { fprintf(stderr, "  active_set_qp: the budget fixture must solve in 64+ steps (solved %d in %d)\n", solved, steps); fails++; }
        asqp_max_step_work = 1.0;
        for (i = 0; i < N; i++) x[i] = 0.0;
        int refused = !ActiveSetQp_solve_stats(N, N, hr, hc, hv, target, N, N, ar, ac, av, up, x, &st);
        asqp_max_step_work = ASQP_MAX_STEP_WORK;
        if (!(refused && st.reason == ASQP_REASON_TIME)) {
            fprintf(stderr, "  active_set_qp: a zero budget gave refused %d reason %s\n", refused, ActiveSetQp_reason(st.reason));
            fails++;
        }
        for (i = 0; i < N; i++) x[i] = 0.0;
        if (!ActiveSetQp_solve_stats(N, N, hr, hc, hv, target, N, N, ar, ac, av, up, x, &st)) {
            fprintf(stderr, "  active_set_qp: the restored budget must solve it again (%s)\n", ActiveSetQp_reason(st.reason));
            fails++;
        }
        /* (2026-11-02) the caller's step-work budget (ActiveSetQp_step_work) stops it too, and only while it is set */
        ActiveSetQp_step_work(1.0);
        for (i = 0; i < N; i++) x[i] = 0.0;
        refused = !ActiveSetQp_solve_stats(N, N, hr, hc, hv, target, N, N, ar, ac, av, up, x, &st);
        ActiveSetQp_step_work(0);
        if (!(refused && st.reason == ASQP_REASON_TIME)) {
            fprintf(stderr, "  active_set_qp: a caller's step-work budget gave refused %d reason %s\n", refused, ActiveSetQp_reason(st.reason));
            fails++;
        }
        for (i = 0; i < N; i++) x[i] = 0.0;
        if (!ActiveSetQp_solve_stats(N, N, hr, hc, hv, target, N, N, ar, ac, av, up, x, &st)) {
            fprintf(stderr, "  active_set_qp: a cleared caller budget must solve it again (%s)\n", ActiveSetQp_reason(st.reason));
            fails++;
        }
    }
    ASQP_CASE("6b work budgets (built-in and the caller's)");
    /* 7. deleting working-set slots by Givens rotations must reproduce a fresh
     * factorisation of the compacted M (the SPD Cholesky factor is unique),
     * across three successive deletes carried on the same factor -- and the
     * mirror of L in M's upper triangle must stay exact, bit for bit, through
     * the factorisation, every delete, and appends on top of them. */
    { unsigned seed7 = 7u; const int kd = 14; Asqp q; memset(&q, 0, sizeof q); q.cap = kd;
      /* (2026-11-05) B holds kd + 2 rows: the appends below read row k + a, up to (kd - 1) + 2. With kd rows the third
       * append read row 15 past the block's end, and the case passed or failed on the heap's leftover bytes there.
       * Rows 0..kd-1 keep their values (the seeded sequence continues into the two extra rows). */
      const int brows = kd + 2;
      q.M = calloc((size_t)kd * kd, sizeof *q.M); q.L = calloc((size_t)kd * kd, sizeof *q.L);
      double *B = malloc((size_t)brows * kd * sizeof *B), *Lref = calloc((size_t)kd * kd, sizeof *Lref), *Mref = calloc((size_t)kd * kd, sizeof *Mref);
      if (q.M && q.L && B && Lref && Mref) {
        for (int i = 0; i < brows * kd; i++) B[i] = asqp_unit(&seed7);
        for (int i = 0; i < kd; i++) for (int j = 0; j <= i; j++) { double s = i == j ? (double)kd : 0.0; for (int t = 0; t < kd; t++) s += B[i*kd + t] * B[j*kd + t]; q.M[(size_t)i*kd + j] = s; }
        const int drops[3] = { 3, 0, kd - 3 };
        int kk = kd, bad = 0;
        if (!asqp_chol_full(&q, kk) || !asqp_mirror_ok(&q, kk)) bad++;
        for (int d = 0; d < 3 && !bad; d++) {
          int j = drops[d];
          for (int i = 0; i < kk; i++) if (i != j) { int ii = i < j ? i : i - 1; for (int c = 0; c <= i; c++) if (c != j) { int cc = c < j ? c : c - 1; q.M[(size_t)ii*kd + cc] = q.M[(size_t)i*kd + c]; } }
          if (!asqp_chol_delete(&q, j, kk)) { bad++; break; }
          kk--;
          if (!asqp_mirror_ok(&q, kk)) bad++;
          Asqp r = q; r.L = Lref; r.M = Mref; memcpy(Mref, q.M, (size_t)kd * kd * sizeof *Mref);
          if (!asqp_chol_full(&r, kk)) { bad++; break; }
          for (int i = 0; i < kk; i++) for (int c = 0; c <= i; c++)
            if (fabs(q.L[(size_t)i*kd + c] - Lref[(size_t)i*kd + c]) > 1e-9 * (1.0 + fabs(Lref[(size_t)i*kd + c]))) bad++;
        }
        /* appends on the reduced factor: rows of a fresh SPD block, then every delete slot once more */
        for (int a = 0; a < 3 && !bad; a++) {
          const int k = kk;
          if (k + a >= brows) { bad++; break; }   /* never read past B */
          for (int j = 0; j < k; j++) { double s = 0.0; for (int t = 0; t < kd; t++) s += B[(k + a)*kd + t] * B[j*kd + t]; q.M[(size_t)k*kd + j] = s; }
          { double s = (double)kd; for (int t = 0; t < kd; t++) s += B[(k + a)*kd + t] * B[(k + a)*kd + t]; q.M[(size_t)k*kd + k] = s; }
          if (!asqp_chol_append(&q, k)) { bad++; break; }
          kk++;
          if (!asqp_mirror_ok(&q, kk)) bad++;
          Asqp r = q; r.L = Lref; r.M = Mref; memcpy(Mref, q.M, (size_t)kd * kd * sizeof *Mref);
          if (!asqp_chol_full(&r, kk)) { bad++; break; }
          for (int i = 0; i < kk; i++) for (int c = 0; c <= i; c++)
            if (fabs(q.L[(size_t)i*kd + c] - Lref[(size_t)i*kd + c]) > 1e-9 * (1.0 + fabs(Lref[(size_t)i*kd + c]))) bad++;
        }
        if (bad) fails++;
      } else fails++;
      free(q.M); free(q.L); free(B); free(Lref); free(Mref); }
    ASQP_CASE("7 chol delete");
    /* 8. one factor, two row sets: must match the one-shot solves exactly */
    { int hr[3] = {0, 1, 1}, hc[3] = {0, 0, 1}; double hv[3] = {8.0, 2.0, 8.0}, target[2] = {16.0, 4.0};
      int ar[2] = {0, 0}, ac[2] = {0, 1}; double av[2] = {1.0, 1.0}, up1[1] = {1.0}, up2[1] = {0.25};
      double a[2], b[2], c[2], d[2]; ActiveSetQpFactor_T f = NULL; ActiveSetQpStats st;
      int good = ActiveSetQp_factor(2, 3, hr, hc, hv, &f, &st) && f;
      good = good && ActiveSetQp_solve_factored(f, target, 1, 2, ar, ac, av, up1, a, &st) && ActiveSetQp_solve_stats(2, 3, hr, hc, hv, target, 1, 2, ar, ac, av, up1, b, &st);
      good = good && ActiveSetQp_solve_factored(f, target, 1, 2, ar, ac, av, up2, c, &st) && ActiveSetQp_solve_stats(2, 3, hr, hc, hv, target, 1, 2, ar, ac, av, up2, d, &st);
      good = good && ActiveSetQp_solve_factored(f, target, 0, 0, NULL, NULL, NULL, NULL, a, &st);
      ActiveSetQp_free(&f);
      if (!good || f || fabs(a[0] - 2.0) > 1e-9 || fabs(a[1] - 0.0) > 1e-9 || fabs(b[0] + b[1] - 1.0) > 1e-7 || fabs(c[0] + c[1] - 0.25) > 1e-7 || fabs(c[0] - d[0]) > 1e-12 || fabs(c[1] - d[1]) > 1e-12) fails++; }
    /* 9. the unconstrained model value: min 1/2*4x^2 - 8x has value -8 at x = 2 */
    { int hr[1] = {0}, hc[1] = {0}; double hv[1] = {8.0}, target[1] = {16.0}, model = 0; ActiveSetQpFactor_T f = NULL; ActiveSetQpStats st;
      if (!ActiveSetQp_factor(1, 1, hr, hc, hv, &f, &st) || !ActiveSetQp_model(f, target, &model) || fabs(model + 8.0) > 1e-9) fails++;
      ActiveSetQp_free(&f); }
    /* 10. the running-objective limit: the optimum of case 1 has value -8; a limit
     * below it must refuse as ill-posed, a limit above it must not interfere */
    { int hr[1] = {0}, hc[1] = {0}; double hv[1] = {8.0}, target[1] = {16.0}, x = 0; ActiveSetQpFactor_T f = NULL; ActiveSetQpStats st;
      int good = ActiveSetQp_factor(1, 1, hr, hc, hv, &f, &st);
      ActiveSetQp_limit(f, -100.0);
      good = good && !ActiveSetQp_solve_factored(f, target, 0, 0, NULL, NULL, NULL, NULL, &x, &st) && st.reason == ASQP_REASON_ILLPOSED;
      ActiveSetQp_limit(f, 0.0);
      good = good && ActiveSetQp_solve_factored(f, target, 0, 0, NULL, NULL, NULL, NULL, &x, &st) && fabs(x - 2.0) < 1e-9;
      ActiveSetQp_free(&f); if (!good) fails++; }
    /* 11. warm start: min 1/2|x|^2 - 3.1'x with x0 <= 1, x1 <= 1, x2 <= 5 binds rows 0 and 1
     * (optimum (1,1,3)).  A cold solve reports that set; seeded with it the main
     * loop has nothing to do; seeded with a wrong row the answer is unchanged. */
    { int hr[3] = {0, 1, 2}, hc[3] = {0, 1, 2}; double hv[3] = {2.0, 2.0, 2.0}, target[3] = {6.0, 6.0, 6.0};
      int ar[3] = {0, 1, 2}, ac[3] = {0, 1, 2}; double av[3] = {1.0, 1.0, 1.0}, up[3] = {1.0, 1.0, 5.0};
      double x[3]; int rows[4] = {0, 0, 0, 0}, cnt = 0; ActiveSetQpFactor_T f = NULL; ActiveSetQpStats st;
      int good = ActiveSetQp_factor(3, 3, hr, hc, hv, &f, &st);
      good = good && ActiveSetQp_solve_warm(f, target, 3, 3, ar, ac, av, up, x, &st, rows, &cnt, 4) && cnt == 2
             && fabs(x[0] - 1.0) < 1e-9 && fabs(x[1] - 1.0) < 1e-9 && fabs(x[2] - 3.0) < 1e-9 && st.warm == 0;
      good = good && ActiveSetQp_solve_warm(f, target, 3, 3, ar, ac, av, up, x, &st, rows, &cnt, 4) && cnt == 2
             && fabs(x[0] - 1.0) < 1e-9 && fabs(x[1] - 1.0) < 1e-9 && fabs(x[2] - 3.0) < 1e-9 && st.warm == 2 && st.iterations == 0;
      rows[0] = 2; rows[1] = 0; cnt = 2;   /* row 2 does not bind: its multiplier is negative and it is dropped */
      good = good && ActiveSetQp_solve_warm(f, target, 3, 3, ar, ac, av, up, x, &st, rows, &cnt, 4) && cnt == 2
             && fabs(x[0] - 1.0) < 1e-9 && fabs(x[1] - 1.0) < 1e-9 && fabs(x[2] - 3.0) < 1e-9 && st.dropped >= 1;
      ActiveSetQp_free(&f); if (!good) fails++; }
    ASQP_CASE("11 warm start");
    fprintf(stderr, "  active_set_qp selftest: %s (%d failures; OSQP agreement checked on %d random problems; random: kkt %d, agreement %d, refused-but-feasible %d)\n",
            fails ? "FAIL" : "ok", fails, agree_checked, kkt_bad, agree_bad, refused_bad);
#undef ASQP_CASE
    return fails;
}
