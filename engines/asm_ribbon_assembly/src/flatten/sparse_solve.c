#include "sparse_solve.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "taucs.h"
#include "ves_blas_simd.h"   /* (gw4) two FP64 lanes, separate multiply and subtract: sp_dense_spd */

/* (2026-10-28, vesuvius-c-22) Every allocation of this file from the calling thread's private heap, as TAUCS's own blocks
 * (taucs_malloc.c under SPARSE_TAUCS_THREAD_SAFE; the C library's functions elsewhere).  On the process heap, PHerc0211
 * 32^3's growth workers spent 57% of their samples queued on its lock in these temporaries (the CCS build, the dense
 * path, the repeat build and free, AMD's workspace: SuiteSparse_config.c).  Allocation only: no value changes.  taucs.h
 * prototypes the stubs only for TAUCS's own sources (TAUCS_CORE): without these an implicit int return truncates them. */
void *taucs_malloc_stub(size_t size);
void *taucs_calloc_stub(size_t nmemb, size_t size);
void *taucs_realloc_stub(void *ptr, size_t size);
void  taucs_free_stub(void *ptr);
#undef malloc
#undef calloc
#undef realloc
#undef free
#define malloc(n) taucs_malloc_stub(n)
#define calloc(n, s) taucs_calloc_stub((n), (s))
#define realloc(p, n) taucs_realloc_stub((p), (n))
#define free(p) taucs_free_stub(p)

/* taucs.h does not prototype these high-level entry points; declare them. */
extern taucs_ccs_matrix *taucs_ccs_create(int m, int n, int nnz, int flags);
extern void              taucs_ccs_free(taucs_ccs_matrix *m);
extern int  taucs_linsolve(taucs_ccs_matrix *A, void **F, int nrhs,
                           void *X, void *B, char *options[], void *opt_arg[]);
/* Low-level entry points of the factor-once path (taucs_private.h). */
extern void  taucs_ccs_order(taucs_ccs_matrix *A, int **perm, int **invperm, char *which);
extern taucs_ccs_matrix *taucs_ccs_permute_symmetrically(taucs_ccs_matrix *A, int *perm, int *invperm);
extern void *taucs_ccs_factor_llt_symbolic(taucs_ccs_matrix *A);
extern int   taucs_ccs_factor_llt_numeric(taucs_ccs_matrix *A, void *L);
extern int   taucs_supernodal_solve_llt(void *L, void *x, void *b);
extern void  taucs_supernodal_factor_free(void *L);
extern void  taucs_supernodal_factor_free_numeric(void *L);
extern void  taucs_vec_permute(int n, int flags, void *v, void *pv, int p[]);
extern void  taucs_vec_ipermute(int n, int flags, void *v, void *pv, int p[]);
extern void *taucs_ccs_factor_llt_mf(taucs_ccs_matrix *A);
/* (2026-11-02) taucs_sn_llt.c: the solve that skips work its wanted entries cannot depend on, and the layout it needs. */
extern int   taucs_dsupernodal_forward_need(void *L, double *y, double *xb, double *t);
extern int   taucs_dsupernodal_backward_need(void *L, const unsigned char *need_sn, double *x, double *y, double *t);
extern int   taucs_dsupernodal_backward_one(void *L, int sn, double *x, double *y, double *t);
extern int   taucs_dsupernodal_backward_subtree(void *L, int sn, const unsigned char *need_sn, double *x, double *y, double *t);
extern int   taucs_dsupernodal_layout(void *L, int *col_sn, int *parent, int *sn_size, int *up_size);

/* 1 = the fill-reducing ordering past 64 unknowns is AMD (2026-10-22: the
 * grow-join's stack samples put GENMMD's mmdupd_/mmdelm_ at ~5% of the
 * running threads, on band systems solved once each); 0 = TAUCS's GENMMD.
 * A build choice (2026-10-25): 1 only where the build compiles the vendored AMD
 * (sheet_assemble.vcxproj defines it); every other tool orders with GENMMD,
 * as it did before, and links no AMD. */
#ifndef SPARSE_ORDER_AMD
#define SPARSE_ORDER_AMD 0
#endif

/* SuiteSparse AMD, vendored with OSQP (deps/osqp/amd) and compiled into the
 * tools that link OSQP.  Declared here rather than through amd.h, which pulls
 * in osqp.h: int indices and double controls, as this build configures OSQP
 * (neither OSQP_USE_LONG nor OSQP_USE_FLOAT). */
#if defined(OSQP_USE_LONG) || defined(OSQP_USE_FLOAT)
#error "sparse_solve.c declares the vendored AMD with int indices and double controls"
#endif
#if SPARSE_ORDER_AMD
extern int  amd_order(int n, const int Ap[], const int Ai[], int P[], double Control[], double Info[]);
extern void amd_defaults(double Control[]);
#endif
/* (2026-11-19, vesuvius-c-16, lqa24) 1 = systems of SPARSE_ORDER_ND_MIN unknowns and more are ordered by nested dissection
 * (METIS 5.2.1's METIS_NodeND, vendored unmodified in deps/src with GKlib, deps/material_metis_vendor.json; the user
 * authorized METIS on 2026-10-29 and chose this ordering on 2026-11-19).  Profiled on PHerc0211's layer assembly: 91% of
 * its slowest group solves was the numeric refactorization of ~2.3M-unknown SLIM systems under AMD, ~39 s each, 200 a
 * solve.  Nested dissection is the fill-reducing ordering for 2-D meshes; smaller systems keep AMD (their factors and
 * results are unchanged).  A build choice like SPARSE_ORDER_AMD: sheet_assemble.vcxproj defines it (Release) and links
 * metis.lib / gklib.lib; every other tool is unchanged.  VESUVIUS_SPARSE_ORDER_ND=0 orders with AMD for an A/B.
 * (lqa25) Measured on real systems (slab a's second pass and PHerc0211's first, AMD against ND, rounds 0-1 on SPICYBOY):
 * the refactorizations gain 1.02-1.17x on slab a's ribbons and 1.05-2.3x on 0211's (1.5-2.3x at 2.6M-3.3M unknowns), but
 * lqa24's one lock around METIS queued the largest groups, which a round starts together: their first factor took ~16 s
 * (slab a) and ~37 s (0211) more each, and both rounds came out slower or barely faster.  lqa25 runs METIS without a lock:
 * GKlib's generator state is per thread (src/flatten/metis_random_tls.c replaces the vendored random.c in ves_gklib) and
 * METIS seeds it on every call, so an ordering depends on its graph only.  From 200,000 unknowns the ordering's own cost
 * (~2.7 s per 1M unknowns) is below what the refactorizations save on both boxes. */
#ifndef SPARSE_ORDER_ND
#define SPARSE_ORDER_ND 0
#endif
#ifndef SPARSE_ORDER_ND_MIN
#define SPARSE_ORDER_ND_MIN 200000
#endif
#if SPARSE_ORDER_ND
#if !SPARSE_ORDER_AMD
#error "SPARSE_ORDER_ND orders the block graph AMD's path builds: define SPARSE_ORDER_AMD as well"
#endif
/* METIS's index and real widths are the library's build choice and must agree here: 64 and 64, as cmake/VesMetis.cmake
 * builds ves_metis (metis.lib), which also hands them to its users. */
#ifndef IDXTYPEWIDTH
#define IDXTYPEWIDTH 64
#endif
#ifndef REALTYPEWIDTH
#define REALTYPEWIDTH 64
#endif
#if IDXTYPEWIDTH != 64 || REALTYPEWIDTH != 64
#error "sparse_solve.c expects METIS built with IDXTYPEWIDTH=64 and REALTYPEWIDTH=64 (cmake/VesMetis.cmake)"
#endif
#include "metis.h"
#include <signal.h>
#endif

#define SP_AMD_CONTROL 5
#define SP_AMD_INFO 20
#define SP_AMD_STATUS 0
#define SP_AMD_LNZ 9
#define SP_AMD_OK 0
#define SP_AMD_OK_BUT_JUMBLED 1

/* Orderings come from TAUCS's allocator and return to it (taucs_malloc.c may
 * give each thread its own heap). */
extern void *taucs_malloc_stub(size_t size);
extern void  taucs_free_stub(void *ptr);

/* GENMMD and other legacy TAUCS helpers keep mutable static state (see
 * quad_ribbon_fit.c), and CLAPACK's f2c BLAS keeps every local static, so by
 * default every TAUCS call runs under one lock. Callers that hold
 * qrf_taucs_transaction nest this lock inside theirs; nothing takes that lock
 * or the pattern cache's lock while holding this one. A build that defines
 * SPARSE_TAUCS_THREAD_SAFE (sheet_assemble) links deps/clapack/TS, the BLAS and
 * LAPACK routines TAUCS reaches with their locals automatic, and TAUCS's own
 * per-thread statics (taucs_sn_llt.c, genmmd.c), and calls TAUCS unlocked: the
 * PHerc0139 21^3 bottom-up corrections spent two thirds of their thread time
 * waiting on this lock (2026-09-26). */
static taucs_ccs_matrix *sp_ccs_create(int n, int nnz)
{
    taucs_ccs_matrix *A = NULL;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    A = taucs_ccs_create(n, n, nnz, TAUCS_DOUBLE | TAUCS_SYMMETRIC | TAUCS_LOWER);
    return A;
}

static void sp_ccs_free(taucs_ccs_matrix *A)
{
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    taucs_ccs_free(A);
}

static void sp_factor_free(void *L, int numeric_only)
{
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    {
        if (numeric_only) taucs_supernodal_factor_free_numeric(L);
        else taucs_supernodal_factor_free(L);
    }
}

/* qsort comparator for (row,val) pairs packed as parallel arrays is awkward;
 * sort an index permutation of a column segment by row instead. */
typedef struct { int row; double val; } RV;
static int cmp_rv(const void *a, const void *b)
{
    int ra = ((const RV *)a)->row, rb = ((const RV *)b)->row;
    return (ra < rb) ? -1 : (ra > rb ? 1 : 0);
}

/* Build a TAUCS lower-symmetric CCS matrix from COO triplets (row >= col,
 * duplicates summed).  Returns NULL on invalid input or allocation failure.
 * (The per-column qsort build: the selftest's reference since 2026-10-22.) */
static taucs_ccs_matrix *sp_build_ccs_qsort(int n, int nt,
                                            const int *rows, const int *cols,
                                            const double *vals)
{
    /* --- Bucket triplets by column. --- */
    int *colcnt = (int *)calloc((size_t)n + 1, sizeof(int));
    if (!colcnt) return NULL;
    for (int t = 0; t < nt; t++) {
        int c = cols[t];
        if (c < 0 || c >= n || rows[t] < c || rows[t] >= n) { free(colcnt); return NULL; }
        colcnt[c]++;
    }
    int *cstart = (int *)malloc(((size_t)n + 1) * sizeof(int));
    if (!cstart) { free(colcnt); return NULL; }
    cstart[0] = 0;
    for (int c = 0; c < n; c++) cstart[c + 1] = cstart[c] + colcnt[c];

    RV *buf = (RV *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(RV));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    if (!buf || !cur) { free(colcnt); free(cstart); free(buf); free(cur); return NULL; }
    for (int c = 0; c < n; c++) cur[c] = cstart[c];
    for (int t = 0; t < nt; t++) {
        int c = cols[t];
        buf[cur[c]].row = rows[t];
        buf[cur[c]].val = vals[t];
        cur[c]++;
    }

    /* --- Per column: sort by row, merge duplicates -> CCS. --- */
    taucs_ccs_matrix *A = sp_ccs_create(n, (nt > 0 ? nt : 1));
    if (!A) { free(colcnt); free(cstart); free(buf); free(cur); return NULL; }

    int k = 0;
    for (int c = 0; c < n; c++) {
        A->colptr[c] = k;
        int s = cstart[c], e = cstart[c + 1];
        if (e > s) {
            qsort(buf + s, (size_t)(e - s), sizeof(RV), cmp_rv);
            int i = s;
            while (i < e) {
                int r = buf[i].row;
                double acc = 0.0;
                while (i < e && buf[i].row == r) { acc += buf[i].val; i++; }
                A->rowind[k] = r;
                A->values.d[k] = acc;
                k++;
            }
        }
    }
    A->colptr[n] = k;

    free(colcnt); free(cstart); free(buf); free(cur);
    return A;
}

/* Build a TAUCS lower-symmetric CCS matrix from COO triplets (row >= col,
 * duplicates summed in their input order).  Two counting sorts -- by row, then
 * a stable pass by column, so each column's entries arrive in row order -- and
 * one linear merge of equal rows: O(nt + n), no comparisons (2026-10-22: the
 * per-column qsort was 14% of the grow-join's running threads, on the band
 * systems' duplicate-heavy columns).  Returns NULL on invalid input or
 * allocation failure. */
static taucs_ccs_matrix *sp_build_ccs(int n, int nt,
                                      const int *rows, const int *cols,
                                      const double *vals)
{
    int *rcnt = (int *)calloc((size_t)n + 1, sizeof(int));
    int *ccnt = (int *)calloc((size_t)n + 1, sizeof(int));
    int *by_row = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    RV *buf = (RV *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(RV));
    taucs_ccs_matrix *A = NULL;
    if (!rcnt || !ccnt || !by_row || !buf) goto out;
    for (int t = 0; t < nt; t++) {
        int c = cols[t], r = rows[t];
        if (c < 0 || c >= n || r < c || r >= n) goto out;
        rcnt[r + 1]++; ccnt[c + 1]++;
    }
    for (int i = 0; i < n; i++) { rcnt[i + 1] += rcnt[i]; ccnt[i + 1] += ccnt[i]; }
    for (int t = 0; t < nt; t++) by_row[rcnt[rows[t]]++] = t;             /* rcnt[r] ends at row r's end */
    for (int q = 0; q < nt; q++) {                                          /* ccnt[c] ends at column c's end */
        int t = by_row[q], c = cols[t];
        buf[ccnt[c]].row = rows[t]; buf[ccnt[c]].val = vals[t]; ccnt[c]++;
    }
    A = sp_ccs_create(n, (nt > 0 ? nt : 1));
    if (!A) goto out;
    int k = 0, s0 = 0;
    for (int c = 0; c < n; c++) {
        int e = ccnt[c];                                                    /* column c: buf[s0, e) */
        A->colptr[c] = k;
        for (int i = s0; i < e;) {
            int r = buf[i].row; double acc = 0.0;
            while (i < e && buf[i].row == r) { acc += buf[i].val; i++; }
            A->rowind[k] = r; A->values.d[k] = acc; k++;
        }
        s0 = e;
    }
    A->colptr[n] = k;
out:
    free(rcnt); free(ccnt); free(by_row); free(buf);
    return A;
}

#if SPARSE_ORDER_AMD
/* (2026-10-22) The block graph of A for AMD: when n = b m and, for every
 * block k, its b columns reach the same row blocks outside block k (a vector
 * field's systems: the growth's band equations have 3 x 3 blocks), the m-node
 * lower-triangle graph of those blocks in (*colptr, *rowind) (malloc'd);
 * else 0 and nothing allocated.  Within-block entries are dropped (AMD ignores
 * the diagonal).  1 = built, -1 = allocation failure. */
static int sp_block_graph(const taucs_ccs_matrix *A, int b, int **colptr, int **rowind)
{
    const int n = A->n, m = n / b;
    *colptr = NULL; *rowind = NULL;
    if (b < 2 || n % b || m < 2) return 0;
    int *cp = (int *)malloc(((size_t)m + 1) * sizeof(int));
    int *ri = (int *)malloc((size_t)(A->colptr[n] > 0 ? A->colptr[n] : 1) * sizeof(int));
    if (!cp || !ri) { free(cp); free(ri); return -1; }
    int k_out = 0;
    for (int k = 0; k < m; k++) {
        cp[k] = k_out;
        int first = 1, s0 = k_out, e0 = k_out;  /* block k's first column's distinct row blocks: ri[s0, e0) */
        for (int c = b * k; c < b * k + b; c++) {
            int last = -1, cnt = 0, pos = s0;
            for (int p = A->colptr[c]; p < A->colptr[c + 1]; p++) {
                int rb = A->rowind[p] / b;
                if (rb == k || rb == last) continue;          /* rows sorted: the row blocks arrive sorted */
                last = rb;
                if (first) ri[k_out++] = rb;
                else if (pos >= e0 || ri[pos++] != rb) { free(cp); free(ri); return 0; }
                cnt++;
            }
            if (first) { e0 = k_out; first = 0; }
            else if (cnt != e0 - s0) { free(cp); free(ri); return 0; }
        }
    }
    cp[m] = k_out;
    *colptr = cp; *rowind = ri;
    return 1;
}
#endif

#if SPARSE_ORDER_ND
static int sp_nd_min = SPARSE_ORDER_ND_MIN;   /* the smallest system nested dissection orders (the selftest lowers it) */
static unsigned long sp_nd_orders;            /* systems METIS ordered (read by the selftest) */

static int sp_nd_on(void)
{
    static int on = -1;   /* a benign race: every thread reads the same environment */
    if (on < 0) { const char *e = getenv("VESUVIUS_SPARSE_ORDER_ND"); on = !(e && e[0] == '0' && !e[1]); }
    return on;
}

/* (lqa25) Every METIS call swaps the process's SIGABRT and SIGTERM handlers for GKlib's (gk_sigtrap) and back
 * (gk_siguntrap); calls that overlap can put each other's back, leaving GKlib's installed.  The handlers the process had
 * before the first of a set of overlapping calls are put back when the last of them returns.  (A TERM that reaches a
 * thread inside METIS makes that call fail and the system is ordered by AMD; the worker's stop sends KILL 30 s after TERM.) */
static int sp_metis_active;                               /* METIS calls in flight (under sparse_metis_signals) */
static void (*sp_metis_abrt)(int), (*sp_metis_term)(int); /* the process's handlers before the first of them */

static void sp_metis_enter(void)
{
#ifdef _OPENMP
#pragma omp critical(sparse_metis_signals)
#endif
    {
        if (sp_metis_active++ == 0) {
            sp_metis_abrt = signal(SIGABRT, SIG_DFL); signal(SIGABRT, sp_metis_abrt);
            sp_metis_term = signal(SIGTERM, SIG_DFL); signal(SIGTERM, sp_metis_term);
        }
    }
}

static void sp_metis_leave(void)
{
#ifdef _OPENMP
#pragma omp critical(sparse_metis_signals)
#endif
    {
        if (--sp_metis_active == 0) { signal(SIGABRT, sp_metis_abrt); signal(SIGTERM, sp_metis_term); }
    }
}

/* METIS_NodeND's ordering of the m-node graph in columns cp/ri (a symmetric pattern's lower triangle, as A or
 * sp_block_graph's block graph holds it; the diagonal and any upper entry are skipped, so each edge enters once):
 * perm[k] = the old index of the k-th pivot -- METIS's perm, whose row k of the permuted matrix is row perm[k].  With a
 * fixed seed a graph always gets the same ordering.  (lqa25) Calls run concurrently: GKlib's generator is per thread
 * (metis_random_tls.c) and METIS seeds it on every call; lqa24 held one lock here, and the largest groups of a round,
 * which start together, queued on it.  0 ok, -1 failure (the caller orders with AMD instead). */
static int sp_nd_graph(int m, const int *cp, const int *ri, int *perm)
{
    if (m < 2) return -1;
    idx_t nv = (idx_t)m, *xadj = (idx_t *)calloc((size_t)m + 1, sizeof(idx_t)), *adj = NULL, *fill = NULL, *mp = NULL, *mip = NULL;
    int rc = -1, *seen = (int *)malloc((size_t)m * sizeof(int));   /* seen[i] = the last column that took row i */
    if (!xadj || !seen) { free(xadj); free(seen); return -1; }
    for (int i = 0; i < m; i++) seen[i] = -1;
    for (int j = 0; j < m; j++)
        for (int p = cp[j]; p < cp[j + 1]; p++) {
            int i = ri[p];
            if (i <= j || i >= m || seen[i] == j) continue;   /* the diagonal, an upper or a repeated entry */
            seen[i] = j; xadj[i + 1]++; xadj[j + 1]++;
        }
    for (int j = 0; j < m; j++) xadj[j + 1] += xadj[j];
    adj = (idx_t *)malloc((size_t)(xadj[m] > 0 ? xadj[m] : 1) * sizeof(idx_t));
    fill = (idx_t *)malloc((size_t)m * sizeof(idx_t));
    mp = (idx_t *)malloc((size_t)m * sizeof(idx_t)); mip = (idx_t *)malloc((size_t)m * sizeof(idx_t));
    if (adj && fill && mp && mip) {
        for (int j = 0; j < m; j++) fill[j] = xadj[j];
        for (int i = 0; i < m; i++) seen[i] = -1;
        for (int j = 0; j < m; j++)
            for (int p = cp[j]; p < cp[j + 1]; p++) {
                int i = ri[p];
                if (i <= j || i >= m || seen[i] == j) continue;
                seen[i] = j;
                adj[fill[i]++] = (idx_t)j; adj[fill[j]++] = (idx_t)i;
            }
        idx_t opt[METIS_NOPTIONS];
        METIS_SetDefaultOptions(opt);
        opt[METIS_OPTION_NUMBERING] = 0; opt[METIS_OPTION_SEED] = 7;
        sp_metis_enter();
        int st = METIS_NodeND(&nv, xadj, adj, NULL, opt, mp, mip);
        sp_metis_leave();
        if (st == METIS_OK) {
            rc = 0;
            for (int k = 0; k < m && !rc; k++) {
                if (mp[k] < 0 || mp[k] >= (idx_t)m) rc = -1;
                else perm[k] = (int)mp[k];
            }
        }
    }
    free(xadj); free(adj); free(fill); free(mp); free(mip); free(seen);
    return rc;
}

/* Nested dissection of A (n >= sp_nd_min): the block graph's ordering expanded block by block where A has one (the
 * (u, v) pairs of a SLIM system, as AMD's path below orders them), else A's own graph.  invperm filled and the
 * permutation checked.  0 ok. */
static int sp_order_nd(const taucs_ccs_matrix *A, int *perm, int *invperm)
{
    const int n = A->n;
    int done = 0;
    for (int b = 3; b >= 2 && !done; b--) {
        int *bcp = NULL, *bri = NULL, got = sp_block_graph(A, b, &bcp, &bri), m = n / b;
        if (got < 0) return -1;
        if (!got) continue;
        int *bperm = (int *)malloc((size_t)m * sizeof(int));
        if (bperm && !sp_nd_graph(m, bcp, bri, bperm)) {
            for (int k = 0; k < m; k++) for (int a = 0; a < b; a++) perm[b * k + a] = b * bperm[k] + a;
            done = 1;
        }
        free(bperm); free(bcp); free(bri);
    }
    if (!done && sp_nd_graph(n, A->colptr, A->rowind, perm)) return -1;
    for (int k = 0; k < n; k++) invperm[k] = -1;
    for (int k = 0; k < n; k++) {
        if (perm[k] < 0 || perm[k] >= n || invperm[perm[k]] >= 0) return -1;
        invperm[perm[k]] = k;
    }
#ifdef _OPENMP
#pragma omp atomic
#endif
    sp_nd_orders++;
    return 0;
}

static int sp_nd_selftest(void);
#endif

/* The symmetric ordering of A (lower triangle, its diagonal included) as
 * TAUCS takes it: perm[k] = the old index of the k-th pivot, invperm its
 * inverse, both from TAUCS's allocator.  n <= 64: the identity (TAUCS's f2c
 * GENMMD could fault on tiny graphs, and no ordering reduces fill materially at
 * that scale).  Else AMD (SPARSE_ORDER_AMD), falling back to GENMMD where AMD
 * fails.  *lnz (nullable): AMD's count of L's off-diagonal nonzeros, -1 when
 * AMD did not order.  0 ok. */
static int sp_order(taucs_ccs_matrix *A, int use_amd, int **perm, int **invperm, double *lnz)
{
    const int n = A->n;
    *perm = NULL; *invperm = NULL;
    if (lnz) *lnz = -1;
    if (n <= 64 || use_amd) {
        *perm = (int *)taucs_malloc_stub((size_t)n * sizeof(int)); *invperm = (int *)taucs_malloc_stub((size_t)n * sizeof(int));
        if (!*perm || !*invperm) { taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL; return -1; }
        if (n <= 64) {
            for (int i = 0; i < n; i++) { (*perm)[i] = i; (*invperm)[i] = i; }
            return 0;
        }
#if SPARSE_ORDER_ND
        if (n >= sp_nd_min && sp_nd_on() && !sp_order_nd(A, *perm, *invperm)) {   /* (lqa24) else AMD below */
            if (lnz) *lnz = -3;   /* (nested dissection keeps no count) */
            return 0;
        }
#endif
#if SPARSE_ORDER_AMD
        double control[SP_AMD_CONTROL], info[SP_AMD_INFO];
        amd_defaults(control);
        int st = -1;
        for (int b = 3; b >= 2 && st < 0; b--) {      /* (2026-10-22) the block graph where A has one */
            int *bcp = NULL, *bri = NULL, got = sp_block_graph(A, b, &bcp, &bri), m = n / b;
            if (got < 0) break;
            if (!got) continue;
            int *bperm = (int *)malloc((size_t)m * sizeof(int));
            if (bperm) {
                int bst = amd_order(m, bcp, bri, bperm, control, info);
                if (bst == SP_AMD_OK || bst == SP_AMD_OK_BUT_JUMBLED) {
                    for (int k = 0; k < m; k++) for (int a = 0; a < b; a++) (*perm)[b * k + a] = b * bperm[k] + a;
                    st = SP_AMD_OK;
                    if (lnz) *lnz = -2;                 /* (the block graph's count is not L's) */
                }
            }
            free(bperm); free(bcp); free(bri);
        }
        if (st < 0) st = amd_order(n, A->colptr, A->rowind, *perm, control, info);
        if (st == SP_AMD_OK || st == SP_AMD_OK_BUT_JUMBLED) {
            for (int k = 0; k < n; k++) (*invperm)[(*perm)[k]] = k;
            if (lnz && *lnz != -2) *lnz = info[SP_AMD_LNZ];
            return 0;
        }
#endif
        taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL;   /* AMD failed (or not built): GENMMD */
    }
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    taucs_ccs_order(A, perm, invperm, "genmmd");
    if (!*perm || !*invperm) { taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL; return -1; }
    return 0;
}

/* One SPD solve without taucs_linsolve: the ordering, ONE symmetric
 * permutation, the multifrontal supernodal factor, the triangular solves (the
 * path taucs_linsolve takes for LLT + mf, without its per-call option parsing
 * and handle).  0 ok. */
static int sp_solve_spd_once(taucs_ccs_matrix *A, int use_amd, const double *b, double *x)
{
    const int n = A->n;
    int *perm = NULL, *invperm = NULL, rc = -1;
    if (sp_order(A, use_amd, &perm, &invperm, NULL)) return -1;
    double *pb = (double *)malloc((size_t)n * sizeof(double)), *px = (double *)malloc((size_t)n * sizeof(double));
    if (pb && px) {
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
        {
            taucs_ccs_matrix *PAPT = taucs_ccs_permute_symmetrically(A, perm, invperm);
            void *L = PAPT ? taucs_ccs_factor_llt_mf(PAPT) : NULL;
            if (L) {
                taucs_vec_permute(n, TAUCS_DOUBLE, (void *)b, pb, perm);
                if (taucs_supernodal_solve_llt(L, px, pb) == 0) {
                    taucs_vec_ipermute(n, TAUCS_DOUBLE, px, x, perm);
                    rc = 0;
                }
                taucs_supernodal_factor_free(L);
            }
            if (PAPT) taucs_ccs_free(PAPT);
        }
    }
    free(pb); free(px);
    taucs_free_stub(perm); taucs_free_stub(invperm);
    return rc;
}

/* (2026-10-22) SPD systems of at most SPARSE_DENSE_MAX unknowns by a dense LL^T in double (the growth's band systems split
 * into ~10^7 blocks a round on the PHerc0358 10^3, most of a few nodes, where TAUCS's per-call ordering, symbolic analysis
 * and allocations cost ~1 ms each).  Duplicates summed; -1 when not positive definite (TAUCS's path then decides). */
#ifndef SPARSE_DENSE_MAX
#define SPARSE_DENSE_MAX 96
#endif
int Sparse_spd_dense_limit(void)
{ return SPARSE_DENSE_MAX > 0 ? SPARSE_DENSE_MAX : 0; }

static int sp_dense_spd_ref(int n, int nt, const int *rows, const int *cols, const double *vals, const double *b, double *x)
{
    double *L = (double *)calloc((size_t)n * (size_t)n, sizeof(double)), *y = (double *)malloc((size_t)n * sizeof(double));
    int rc = -1;
    if (!L || !y) goto out;
    for (int t = 0; t < nt; t++) {
        int r = rows[t], c = cols[t];
        if (c < 0 || r < c || r >= n) goto out;
        L[(size_t)r * (size_t)n + (size_t)c] += vals[t];          /* the lower triangle, row-major */
    }
    for (int j = 0; j < n; j++) {
        double *lj = L + (size_t)j * (size_t)n, d = lj[j];
        for (int k = 0; k < j; k++) d -= lj[k] * lj[k];
        if (!(d > 0.0)) goto out;
        lj[j] = sqrt(d);
        for (int i = j + 1; i < n; i++) {
            double *li = L + (size_t)i * (size_t)n, v = li[j];
            for (int k = 0; k < j; k++) v -= li[k] * lj[k];
            li[j] = v / lj[j];
        }
    }
    for (int i = 0; i < n; i++) {                                   /* L y = b */
        const double *li = L + (size_t)i * (size_t)n; double v = b[i];
        for (int k = 0; k < i; k++) v -= li[k] * y[k];
        y[i] = v / li[i];
    }
    for (int i = n - 1; i >= 0; i--) {                              /* L^T x = y */
        double v = y[i];
        for (int k = i + 1; k < n; k++) v -= L[(size_t)k * (size_t)n + (size_t)i] * x[k];
        x[i] = v / L[(size_t)i * (size_t)n + (size_t)i];
    }
    rc = 0;
out:
    free(L); free(y);
    return rc;
}

/* (gw4, 2026-11-29) sp_dense_spd_ref's arithmetic, bit for bit, without its serial dependency chains.  The reference keeps
 * L row-major and makes each entry by one dot product (v -= L[i][k] L[j][k], k ascending): every term waits for the one
 * before, ~8 cycles each (a multiply and a subtract in sequence).  Here L is column-major, so column j's rows below the
 * diagonal take each k's term as one axpy over contiguous memory -- two lanes a SIMD register (ves_blas_simd.h), the rows
 * independent of one another -- k ascending: every entry receives the reference's terms in the reference's order, each a
 * separate multiply and subtract (the builds contract nothing: /fp:precise, -ffp-contract=off), no zero skipped (a skip
 * would flip a signed zero).  The diagonal, the forward substitution (column by column: y[i] receives L[i][k] y[k] for
 * k = 0 .. i-1 in order, then its division) and the backward one (its dot product a contiguous column here) are the
 * reference's operations too.  The same refusals, at the same column; x is written only on success.  The selftest
 * compares the two bitwise over every n <= SPARSE_DENSE_MAX. */
static void sp_axmy(int m, double t, const double *a, double *c)     /* c[i] -= a[i] * t, i < m */
{
    int i = 0;
#if VES_BLAS_SIMD2
    const VbDouble2 tv = vb_splat2(t);
    for (; i + 4 <= m; i += 4) {
        VbDouble2 c0 = vb_load2(c + i), c1 = vb_load2(c + i + 2);
        vb_store2(c + i, vb_sub2(c0, vb_mul2(vb_load2(a + i), tv)));
        vb_store2(c + i + 2, vb_sub2(c1, vb_mul2(vb_load2(a + i + 2), tv)));
    }
#endif
    for (; i < m; i++) c[i] -= a[i] * t;
}

static int sp_dense_spd(int n, int nt, const int *rows, const int *cols, const double *vals, const double *b, double *x)
{
    const size_t N = (size_t)n;
    double *L = (double *)calloc(N * N, sizeof(double)), *y = (double *)malloc(N * sizeof(double));
    int rc = -1;
    if (!L || !y) goto out;
    for (int t = 0; t < nt; t++) {
        int r = rows[t], c = cols[t];
        if (c < 0 || r < c || r >= n) goto out;
        L[(size_t)c * N + (size_t)r] += vals[t];                  /* the lower triangle, column-major: L[r][c] at c n + r */
    }
    for (int j = 0; j < n; j++) {
        double *cj = L + (size_t)j * N, d = cj[j];
        for (int k = 0; k < j; k++) { const double l = L[(size_t)k * N + (size_t)j]; d -= l * l; }
        if (!(d > 0.0)) goto out;
        const double djj = sqrt(d);
        cj[j] = djj;
        const int m = n - j - 1;                                     /* the rows below the diagonal: j+1 .. n-1 */
        double *below = cj + j + 1;
        for (int k = 0; k < j; k++) {
            const double *ck = L + (size_t)k * N;
            sp_axmy(m, ck[j], ck + j + 1, below);                    /* L[i][j] -= L[i][k] L[j][k] */
        }
        for (int i = 0; i < m; i++) below[i] = below[i] / djj;
    }
    for (int i = 0; i < n; i++) y[i] = b[i];                       /* L y = b, a column at a time */
    for (int k = 0; k < n; k++) {
        const double *ck = L + (size_t)k * N;
        y[k] = y[k] / ck[k];
        sp_axmy(n - k - 1, y[k], ck + k + 1, y + k + 1);             /* y[i] -= L[i][k] y[k] */
    }
    for (int i = n - 1; i >= 0; i--) {                              /* L^T x = y */
        const double *ci = L + (size_t)i * N; double v = y[i];
        for (int k = i + 1; k < n; k++) v -= ci[k] * x[k];
        x[i] = v / ci[i];
    }
    rc = 0;
out:
    free(L); free(y);
    return rc;
}

int Sparse_solve_sym(int n, int nt,
                     const int *rows, const int *cols, const double *vals,
                     const double *b, double *x, SparseMode mode)
{
    if (n <= 0 || nt < 0) return -1;
    if (!rows || !cols || !vals || !b || !x) return -1;

    /* Small active sets legitimately reduce to one column.  The exact scalar
     * solve is simpler and avoids sending a degenerate tree through the
     * multifrontal machinery. */
    if (n == 1) {
        double a = 0.0;
        for (int t = 0; t < nt; t++) {
            if (rows[t] != 0 || cols[t] != 0) return -1;
            a += vals[t];
        }
        if (a == 0.0 || (mode == SPARSE_SPD && a < 0.0)) return -1;
        x[0] = b[0] / a;
        return 0;
    }

    if (mode == SPARSE_SPD && n <= SPARSE_DENSE_MAX) {       /* (2026-10-22) small: dense; else (not SPD) TAUCS decides */
        if (sp_dense_spd(n, nt, rows, cols, vals, b, x) == 0) return 0;
    }
    taucs_ccs_matrix *A = sp_build_ccs(n, nt, rows, cols, vals);
    if (!A) return -1;
    if (mode == SPARSE_SPD) {                 /* (2026-10-22) AMD, one permutation, no option parsing */
        int rc_spd = sp_solve_spd_once(A, SPARSE_ORDER_AMD, b, x);
        sp_ccs_free(A);
        return rc_spd;
    }

    /* --- Solve (the indefinite path: MINRES through taucs_linsolve). --- */
    char *opt_spd[]   = { "taucs.factor.LLT=true", "taucs.factor.mf=true", NULL };
    /* TAUCS's legacy f2c GENMMD path is not reliable on very small graphs
     * (the 13-vertex welded-scroll disk reaches it with only a handful of
     * interior unknowns and can fault under /O2).  Ordering cannot materially
     * reduce fill at this scale, so use the exact identity permutation. */
    char *opt_spd_small[] = { "taucs.factor.LLT=true", "taucs.factor.mf=true",
                              "taucs.factor.ordering=identity", NULL };
    char *opt_indef[] = { "taucs.solve.minres=true",
                          "taucs.solve.maxits=10000",
                          "taucs.solve.convergetol=1e-11", NULL };
    void *F = NULL;
    char **solve_opts = (mode == SPARSE_SPD)
                      ? ((n <= 64) ? opt_spd_small : opt_spd)
                      : opt_indef;
    int rc = -1;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    {
        rc = taucs_linsolve(A, &F, 1, x, (void *)b, solve_opts, NULL);
        if (F) { void *Fp = F; taucs_linsolve(NULL, &Fp, 0, NULL, NULL, NULL, NULL); }
    }
    sp_ccs_free(A);
    return (rc == TAUCS_SUCCESS) ? 0 : -1;
}

/* ---- factor-once / solve-many ------------------------------------------- */

/* Factorising in TAUCS is an ordering, a symbolic elimination with supernode
 * amalgamation, and the numeric factorisation.  On the repair's 1-2M-unknown
 * fields the first two were a quarter of the stage's stack samples
 * (2026-09-15), and they depend only on the sparsity pattern, which the
 * repair reuses across every solve of a trial and across trials.  A small
 * pattern cache keeps the permutation and the symbolic supernodal structure;
 * a hit pays the numeric factorisation only.  A slot lent to a live factor is
 * not shared: a second caller with the same pattern gets a fresh symbolic
 * factor of its own.  Cache access is guarded for OpenMP callers. */
#define SP_CACHE_SLOTS 4
typedef struct SpPattern {
    int n, nnz;
    int *colptr, *rowind;          /* the pattern this slot serves */
    int *perm, *invperm;           /* its ordering */
    void *L;                       /* symbolic supernodal factor; numeric parts freed between uses */
    int busy;                      /* lent to a live SparseFactor */
    unsigned long long stamp;      /* last use, for eviction */
} SpPattern;
static SpPattern sp_cache[SP_CACHE_SLOTS];
static unsigned long long sp_stamp = 0, sp_hits = 0, sp_misses = 0;

static void sp_pattern_clear(SpPattern *p)
{
    if (p->L) sp_factor_free(p->L, 0);
    free(p->colptr); free(p->rowind); taucs_free_stub(p->perm); taucs_free_stub(p->invperm);
    memset(p, 0, sizeof *p);
}

static int sp_pattern_matches(const SpPattern *p, const taucs_ccs_matrix *A)
{
    return p->L && p->n == A->n && p->nnz == A->colptr[A->n] &&
           memcmp(p->colptr, A->colptr, (size_t)(A->n + 1) * sizeof(int)) == 0 &&
           memcmp(p->rowind, A->rowind, (size_t)p->nnz * sizeof(int)) == 0;
}

struct SpBackPlan;
struct SparseFactor {
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    int layer_group, layer_declined;
    void *layer_direct;
    int direct_hits, direct_skip;
    void *layer_plan, *layer_layout;
#endif
    int n;
    void *L;                /* supernodal LLT: borrowed from `slot`, or owned */
    int *perm, *invperm;    /* ordering: borrowed from `slot`, or owned */
    SpPattern *slot;        /* the cache slot lent to this factor, or NULL */
    double *pb, *px;        /* permuted right-hand side and solution */
    double scalar;          /* n==1 exact path: L==NULL */
    taucs_ccs_matrix *A;    /* the owned pattern refactored in place (unused since 2026-10-28: PAPT below), else NULL */
    taucs_ccs_matrix *PAPT; /* (2026-10-28) Sparse_factor_spd_ccs: the permuted pattern refactored in place, else NULL */
    int *dst;               /* its map: the caller's k-th value goes to PAPT's dst[k] */
    /* (2026-11-02) Sparse_factor_solve_need, made on its first call: the supernode of each permuted column, each
     * supernode's parent (n_sn = the virtual root), a flag per supernode, and the solve's two workspaces */
    int n_sn, *col_sn, *sn_parent;
    unsigned char *need_sn;
    double *wy, *wt;
    struct SpBackPlan *back;   /* the backward sweep's split for idle cores (sp_back_plan), or NULL */
    int back_tried;
};

/* Ordering + symbolic factor for a pattern nobody has cached. */
static int sp_symbolic(taucs_ccs_matrix *A, int **perm, int **invperm, void **L)
{
    *perm = NULL; *invperm = NULL; *L = NULL;
    if (sp_order(A, SPARSE_ORDER_AMD, perm, invperm, NULL)) return -1;   /* identity <= 64, else AMD (2026-10-22) */
    taucs_ccs_matrix *PAPT = NULL;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    {
        PAPT = taucs_ccs_permute_symmetrically(A, *perm, *invperm);
        if (PAPT) { *L = taucs_ccs_factor_llt_symbolic(PAPT); taucs_ccs_free(PAPT); }
    }
    if (!PAPT) { taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL; return -1; }
    if (!*L) { taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL; return -1; }
    return 0;
}

/* (2026-10-28, vesuvius-c-22) A permuted once for a pattern factored many times: PAPT (taucs_ccs_permute_symmetrically,
 * the very matrix sp_numeric makes) and dst[k], the place A's k-th value takes in it (that routine's placement, replayed).
 * A refactor then writes its values straight into PAPT -- the permutation moves values and never combines them, so the
 * values and their places are those a fresh permutation makes (sp_permuted_selftest) -- where sp_numeric allocated and
 * filled a new PAPT for every numeric factorisation (4.5% of the C4 growth workers' stack samples, 2026-10-28).  NULL on
 * failure. */
static taucs_ccs_matrix *sp_permute_keep(taucs_ccs_matrix *A, int *perm, int *invperm, int *dst)
{
    taucs_ccs_matrix *PAPT = NULL;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    PAPT = taucs_ccs_permute_symmetrically(A, perm, invperm);
    if (!PAPT) return NULL;
    const int n = A->n;
    int *next = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!next) { sp_ccs_free(PAPT); return NULL; }
    for (int j = 0; j < n; j++) next[j] = PAPT->colptr[j];
    for (int j = 0; j < n; j++)
        for (int ip = A->colptr[j]; ip < A->colptr[j + 1]; ip++) {
            int I = invperm[A->rowind[ip]], J = invperm[j];
            dst[ip] = next[I < J ? I : J]++;                /* the lower triangle: the column is the smaller index */
        }
    free(next);
    return PAPT;
}

/* Ordering, the kept permutation (dst: A's map into it) and the symbolic factor for a pattern of the caller's own. */
static int sp_symbolic_keep(taucs_ccs_matrix *A, int **perm, int **invperm, void **L, taucs_ccs_matrix **PAPT, int *dst)
{
    *perm = NULL; *invperm = NULL; *L = NULL; *PAPT = NULL;
    if (sp_order(A, SPARSE_ORDER_AMD, perm, invperm, NULL)) return -1;   /* identity <= 64, else AMD (2026-10-22) */
    *PAPT = sp_permute_keep(A, *perm, *invperm, dst);
    if (*PAPT) {
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
        *L = taucs_ccs_factor_llt_symbolic(*PAPT);
    }
    if (!*PAPT || !*L) {
        if (*PAPT) sp_ccs_free(*PAPT);
        taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL; *PAPT = NULL;
        return -1;
    }
    return 0;
}

#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)

static taucs_ccs_matrix *ala_sym_keep(const taucs_ccs_matrix *A,const int *invperm,int *dst)
{
    const int n=A->n;
    const int nnz=A->colptr[n];
    if (A->flags!=(TAUCS_DOUBLE|TAUCS_SYMMETRIC|TAUCS_LOWER) || n!=A->m ||
        !invperm || !dst || n<=0 || nnz<n) return NULL;
    taucs_ccs_matrix *P=sp_ccs_create(n,nnz);
    if (!P) return NULL;
    int *cursor=(int*)calloc((size_t)n,sizeof(int));
    if (!cursor) { sp_ccs_free(P); return NULL; }
    for (int j=0;j<n;++j) {
        int col=invperm[j];
        for (int k=A->colptr[j];k<A->colptr[j+1];++k) {
            int row=invperm[A->rowind[k]];
            ++cursor[row<col?row:col];
        }
    }
    int at=0;
    for (int j=0;j<n;++j) {
        int len=cursor[j];
        P->colptr[j]=cursor[j]=at;
        at+=len;
    }
    P->colptr[n]=at;
    /* Same column scan as TAUCS. The smaller new index selects the
     * output column, the larger selects its row. The cursor before
     * the increment is also this entry's unique refill address. */
    for (int j=0;j<n;++j) {
        int col=invperm[j];
        for (int k=A->colptr[j];k<A->colptr[j+1];++k) {
            int row=invperm[A->rowind[k]];
            int index=cursor[row<col?row:col]++;
            P->rowind[index]=row<col?col:row;
            P->values.d[index]=A->values.d[k];
            dst[k]=index;
        }
    }
    free(cursor);
    return P;
}
static int ala_symbolic_keep(taucs_ccs_matrix *A, int **perm, int **invperm, void **L, taucs_ccs_matrix **PAPT, int *dst)
{
    *perm = NULL; *invperm = NULL; *L = NULL; *PAPT = NULL;
    double t=A->n>=1000000?omp_get_wtime():0.;
    if (sp_order(A, SPARSE_ORDER_AMD, perm, invperm, NULL)) return -1;   /* identity <= 64, else AMD (2026-10-22) */
    if (A->n>=1000000) {
        double now=omp_get_wtime();
        fprintf(stderr,"[layer factor] n=%d part=order seconds=%.6f\n",A->n,now-t);
        t=now;
    }
    *PAPT = ala_sym_keep(A, *invperm, dst);
    if (A->n>=1000000) {
        double now=omp_get_wtime();
        fprintf(stderr,"[layer factor] n=%d part=permute seconds=%.6f\n",A->n,now-t);
        t=now;
    }
    if (*PAPT) {
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
        *L = taucs_ccs_factor_llt_symbolic(*PAPT);
    }
    if (A->n>=1000000) {
        double now=omp_get_wtime();
        fprintf(stderr,"[layer factor] n=%d part=symbolic seconds=%.6f\n",A->n,now-t);
        t=now;
    }
    if (!*PAPT || !*L) {
        if (*PAPT) sp_ccs_free(*PAPT);
        taucs_free_stub(*perm); taucs_free_stub(*invperm); *perm = *invperm = NULL; *PAPT = NULL;
        return -1;
    }
    return 0;
}
#endif

/* Numeric factorisation of a kept PAPT's values into L, its symbolic structure (sp_numeric without the permutation). */
static int sp_numeric_kept(taucs_ccs_matrix *PAPT, void *L)
{
    int rc = -1;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    rc = taucs_ccs_factor_llt_numeric(PAPT, L);
    if (rc) { sp_factor_free(L, 1); return -1; }   /* idempotent: TAUCS nulls what it frees */
    return 0;
}

/* Numeric factorisation of A's values into the symbolic structure L, which
 * was built for A's pattern under (perm, invperm). */
static int sp_numeric(taucs_ccs_matrix *A, int *perm, int *invperm, void *L)
{
    taucs_ccs_matrix *PAPT = NULL;int rc = -1;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    {
        PAPT = taucs_ccs_permute_symmetrically(A, perm, invperm);
        if (PAPT) { rc = taucs_ccs_factor_llt_numeric(PAPT, L); taucs_ccs_free(PAPT); }
    }
    if (!PAPT) return -1;
    if (rc) { sp_factor_free(L, 1); return -1; }   /* idempotent: TAUCS nulls what it frees */
    return 0;
}

int Sparse_factor_spd(int n, int nt,
                      const int *rows, const int *cols, const double *vals,
                      SparseFactor_T *out)
{
    if (out == NULL) return -1;
    *out = NULL;
    if (n <= 0 || nt < 0 || !rows || !cols || !vals) return -1;

    struct SparseFactor *f = (struct SparseFactor *)calloc(1, sizeof *f);
    if (!f) return -1;
    f->n = n;

    if (n == 1) {
        double a = 0.0;
        for (int t = 0; t < nt; t++) {
            if (rows[t] != 0 || cols[t] != 0) { free(f); return -1; }
            a += vals[t];
        }
        if (a <= 0.0) { free(f); return -1; }
        f->scalar = a;
        *out = f;
        return 0;
    }

    taucs_ccs_matrix *A = sp_build_ccs(n, nt, rows, cols, vals);
    if (!A) {
        fprintf(stderr, "Sparse_factor_spd: CCS build failed (n=%d nt=%d; likely allocation)\n", n, nt);
        free(f);
        return -1;
    }
    f->pb = (double *)malloc((size_t)n * sizeof(double));
    f->px = (double *)malloc((size_t)n * sizeof(double));
    if (!f->pb || !f->px) { free(f->pb); free(f->px); sp_ccs_free(A); free(f); return -1; }

    /* a cached pattern? */
    SpPattern *slot = NULL;
#pragma omp critical(sparse_pattern_cache)
    {
        for (int i = 0; i < SP_CACHE_SLOTS; i++)
            if (!sp_cache[i].busy && sp_pattern_matches(&sp_cache[i], A)) { slot = &sp_cache[i]; break; }
        if (slot) { slot->busy = 1; slot->stamp = ++sp_stamp; sp_hits++; } else sp_misses++;
    }
    int rc = -1;
    if (slot) {
        rc = sp_numeric(A, slot->perm, slot->invperm, slot->L);
        if (rc) {
#pragma omp critical(sparse_pattern_cache)
            slot->busy = 0;
        } else { f->L = slot->L; f->perm = slot->perm; f->invperm = slot->invperm; f->slot = slot; }
    } else {
        int *perm = NULL, *invperm = NULL; void *L = NULL;
        rc = sp_symbolic(A, &perm, &invperm, &L);
        if (!rc) rc = sp_numeric(A, perm, invperm, L);
        if (rc) { if (L) sp_factor_free(L, 0); taucs_free_stub(perm); taucs_free_stub(invperm); }
        else {
            f->L = L; f->perm = perm; f->invperm = invperm;
            /* offer the pattern to the cache: an empty slot, else the oldest idle one */
            int *colptr = (int *)malloc((size_t)(n + 1) * sizeof(int));
            int *rowind = (int *)malloc((size_t)(A->colptr[n] > 0 ? A->colptr[n] : 1) * sizeof(int));
            if (colptr && rowind) {
                memcpy(colptr, A->colptr, (size_t)(n + 1) * sizeof(int));
                memcpy(rowind, A->rowind, (size_t)A->colptr[n] * sizeof(int));
#pragma omp critical(sparse_pattern_cache)
                {
                    SpPattern *victim = NULL;
                    for (int i = 0; i < SP_CACHE_SLOTS; i++) {
                        if (sp_cache[i].busy) continue;
                        if (!sp_cache[i].L) { victim = &sp_cache[i]; break; }
                        if (!victim || sp_cache[i].stamp < victim->stamp) victim = &sp_cache[i];
                    }
                    if (victim) {
                        sp_pattern_clear(victim);
                        victim->n = n; victim->nnz = A->colptr[n]; victim->colptr = colptr; victim->rowind = rowind;
                        victim->perm = perm; victim->invperm = invperm; victim->L = L;
                        victim->busy = 1; victim->stamp = ++sp_stamp;
                        f->slot = victim; colptr = rowind = NULL;
                    }
                }
            }
            free(colptr); free(rowind);   /* not installed: the factor owns L and the ordering */
        }
    }
    sp_ccs_free(A);
    if (rc) {
        fprintf(stderr, "Sparse_factor_spd: factorization failed (n=%d nt=%d)\n", n, nt);
        free(f->pb); free(f->px); free(f);
        return -1;
    }
    *out = f;
    return 0;
}

int Sparse_factor_solve_multi(SparseFactor_T f, const double *B, double *X,
                              int nrhs)
{
    if (!f || !B || !X || nrhs <= 0) return -1;
    if (f->L == NULL) {           /* scalar path */
        for (int j = 0; j < nrhs; j++) X[j] = B[j] / f->scalar;
        return 0;
    }
    const int n = f->n;
    int rc = 0;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    for (int j = 0; j < nrhs && !rc; j++) {
        taucs_vec_permute(n, TAUCS_DOUBLE, (void *)(B + (size_t)j * n), f->pb, f->perm);
        if (taucs_supernodal_solve_llt(f->L, f->px, f->pb) != 0) rc = -1;
        else taucs_vec_ipermute(n, TAUCS_DOUBLE, f->px, X + (size_t)j * n, f->perm);
    }
    return rc;
}

#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#include "../common/ves_pool.h"
extern int taucs_datlas_plan_solve(void *,void **);
extern void taucs_datlas_free_solve(void *);
extern int taucs_datlas_solve_four(void *,void *,double *,double *);
extern int taucs_datlas_refill(taucs_ccs_matrix *,void *);
extern void taucs_datlas_direct_free(void **);
extern int taucs_datlas_direct(void **,void *,taucs_ccs_matrix *,const int *,const double *);
#include <stdint.h>
extern void taucs_datlas_drop_layout(void **);
extern int taucs_datlas_layout_refill(taucs_ccs_matrix *,void *,void **);

typedef struct {
    const int *index;
    const double *source;
    double *target;
} AtlasScatter;

/* The kept symmetric permutation fills disjoint column spans with a
 * private, incrementing next[column] cursor. Every index is written once.
 * No group owns any other factor's PAPT or dst. */
static void atlas_scatter_values(void *ctx,size_t begin,size_t end,int id)
{
    const AtlasScatter *p=(const AtlasScatter*)ctx;
    (void)id;
    for (size_t i=begin;i<end;++i) p->target[p->index[i]]=p->source[i];
}
static int atlas_scatter(const int *dst,const double *source,double *target,int nnz)
{
    if (nnz<524288 || VesPool_share()<1) return 0;
    uintptr_t a=(uintptr_t)source,b=(uintptr_t)target;
    if ((a<b?b-a:a-b)<(size_t)nnz*sizeof(double)) return 0;
    AtlasScatter v={dst,source,target};
    VesPool_run((size_t)nnz,65536,atlas_scatter_values,&v,11);
    return 1;
}


void Sparse_factor_layer_group(SparseFactor_T f)
{
    if (f && f->L && f->PAPT && !f->slot && f->n>=8192)
        f->layer_group=1;
}

/* Called only by the group that owns f. The symbolic pattern survives
 * numeric replacement. If any plan is unavailable, fall back to the
 * standard single-RHS path, which always permutes b again from scratch. */
static void atlas_gather_rhs(void *ctx,size_t begin,size_t end,int id)
{
    const AtlasScatter *p=ctx;
    (void)id;
    for(size_t i=begin;i<end;i++)p->target[i]=p->source[p->index[i]];
}
static int atlas_gather(const int *perm,const double *source,double *target,int n)
{
    if(n<1000000 || VesPool_share()<1)return 0;
    uintptr_t a=(uintptr_t)source,b=(uintptr_t)target;
    if((a<b?b-a:a-b)<(size_t)n*sizeof(double))return 0;
    AtlasScatter v={perm,source,target};
    VesPool_run((size_t)n,16384,atlas_gather_rhs,&v,11);
    return 1;
}

static int sp_layer_solve(SparseFactor_T f,const double *b,double *x)
{
    if (!f->layer_plan) {
        if (f->layer_declined>0 || f->n<65536 || VesPool_share()<=0) return 1;
        int trial=-f->layer_declined;
        /* Probe on calls 1,2,4,8,... for a temporary refusal only. */
        if(trial && ((trial+1)&trial)){
            f->layer_declined=-(trial+1);
            return 1;
        }
        int plan=taucs_datlas_plan_solve(f->L,&f->layer_plan);
        if(plan){
            f->layer_declined=(plan==-2 && f->n>=1000000 && trial<255)?-(trial+1):1;
            if(f->n>=4000000)
                fprintf(stderr,"[layer substitution] n=%d plan=%d trial=%d\n",f->n,plan,trial+1);
            return 1;
        }
        f->layer_declined=0;
    }
    if(!atlas_gather(f->perm,b,f->pb,f->n))
        taucs_vec_permute(f->n,TAUCS_DOUBLE,(void *)b,f->pb,f->perm);
    if (taucs_datlas_solve_four(f->L,f->layer_plan,f->px,f->pb)) {
        taucs_datlas_free_solve(f->layer_plan);
        f->layer_plan=NULL;
        f->layer_declined=1;
        return 1;
    }
    if(f->n<1000000 || !atlas_scatter(f->perm,f->px,x,f->n))
        taucs_vec_ipermute(f->n,TAUCS_DOUBLE,f->px,x,f->perm);
    return 0;
}
#endif

int Sparse_factor_solve(SparseFactor_T f, const double *b, double *x)
{
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if (f && b && x && f->layer_group && !sp_layer_solve(f,b,x)) return 0;
#endif
    return Sparse_factor_solve_multi(f, b, x, 1);
}

/* (2026-11-02, bottom-up speed lane) Sparse_factor_solve_need: the forward sweep skips zero right-hand-side
 * supernodes, the backward sweep computes only the supernodes the wanted entries depend on, and, when a runner is
 * registered (Sparse_set_runner) and cores are idle, the backward sweep's independent subtrees run concurrently.
 * Every supernode is computed by the same code from the same inputs, so every returned entry equals the serial
 * full solve's bit for bit, whichever thread computed it. */
static SparseRunFn sp_runner = NULL;
static int (*sp_runner_share)(void) = NULL;
static int sp_runner_cores = 1;

void Sparse_set_runner(SparseRunFn run, int (*share)(void), int cores)
{
    sp_runner = run; sp_runner_share = share; sp_runner_cores = cores > 1 ? cores : 1;
}

#ifdef _MSC_VER
static __declspec(thread) double sp_need_forward_s = 0, sp_need_backward_s = 0;
__declspec(dllimport) int __stdcall QueryPerformanceCounter(void *count);
__declspec(dllimport) int __stdcall QueryPerformanceFrequency(void *frequency);
static double sp_need_clock(void) { long long c = 0, q = 1; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&q); return (double)c / (double)q; }
#else
static __thread double sp_need_forward_s = 0, sp_need_backward_s = 0;
static double sp_need_clock(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec; }
#endif

void Sparse_need_times(double *forward, double *backward)
{
    if (forward) *forward = sp_need_forward_s;
    if (backward) *backward = sp_need_backward_s;
    sp_need_forward_s = sp_need_backward_s = 0;
}

/* The backward sweep's split: `top` (each after its parent) runs on the caller, then the subtrees rooted at `sub` run
 * on the caller and idle helpers; `front` is the largest workspace a subtree supernode needs. */
struct SpBackPlan {
    int n_top, *top, n_sub, *sub, front, slots;
    double **work;
};

static void sp_back_plan_free(struct SpBackPlan *b)
{
    if (!b) return;
    if (b->work) for (int s = 0; s < b->slots; s++) free(b->work[s]);
    free(b->work); free(b->top); free(b->sub); free(b);
}

/* NULL when the tree does not split into at least two subtrees worth running apart. */
static struct SpBackPlan *sp_back_plan(SparseFactor_T f)
{
    const int n_sn = f->n_sn, slots = sp_runner_cores;
    if (n_sn < 2 || slots < 2) return NULL;
    int *size = (int *)malloc((size_t)n_sn * sizeof(int)), *up = (int *)malloc((size_t)n_sn * sizeof(int));
    int *first = (int *)malloc((size_t)(n_sn + 2) * sizeof(int)), *kids = (int *)malloc((size_t)(n_sn > 0 ? n_sn : 1) * sizeof(int));
    int *stack = (int *)malloc((size_t)(n_sn + 1) * sizeof(int)), *order = (int *)malloc((size_t)(n_sn + 1) * sizeof(int));
    double *sub = (double *)malloc((size_t)(n_sn + 1) * sizeof(double));
    int *heap = (int *)malloc((size_t)(n_sn + 1) * sizeof(int));
    struct SpBackPlan *b = (struct SpBackPlan *)calloc(1, sizeof *b);
    int ok = size && up && first && kids && stack && order && sub && heap && b;
    if (ok) {
        b->top = (int *)malloc((size_t)n_sn * sizeof(int)); b->sub = (int *)malloc((size_t)(n_sn + 1) * sizeof(int));
        ok = b->top && b->sub;
    }
    if (ok) {
        taucs_dsupernodal_layout(f->L, NULL, NULL, size, up);
        /* parent -1: a supernode the relaxed amalgamation merged away (no columns, in no child list) */
        for (int s = 0; s < n_sn && ok; s++)
            if (f->sn_parent[s] >= 0 && (f->sn_parent[s] <= s || f->sn_parent[s] > n_sn)) {
                fprintf(stderr, "sp_back_plan: supernode %d of %d has parent %d; serial backward sweeps\n", s, n_sn, f->sn_parent[s]);
                ok = 0;
            }
    }
    if (ok) {
        /* children lists, the virtual root n_sn included */
        memset(first, 0, (size_t)(n_sn + 2) * sizeof(int));
        for (int s = 0; s < n_sn; s++) if (f->sn_parent[s] >= 0) first[f->sn_parent[s] + 1]++;
        for (int s = 0; s <= n_sn; s++) first[s + 1] += first[s];
        int *at = stack;
        for (int s = 0; s <= n_sn; s++) at[s] = first[s];
        for (int s = 0; s < n_sn; s++) if (f->sn_parent[s] >= 0) kids[at[f->sn_parent[s]]++] = s;
        /* subtree work in a postorder from the root (iterative) */
        int top = 0, count = 0; stack[top++] = n_sn;
        while (top) { int s = stack[--top]; order[count++] = s; for (int k = first[s]; k < first[s + 1]; k++) stack[top++] = kids[k]; }
        for (int k = count - 1; k >= 0; k--) {
            int s = order[k];
            double w = s < n_sn ? (double)size[s] * ((double)size[s] + (double)up[s]) : 0.0;
            for (int j = first[s]; j < first[s + 1]; j++) w += sub[kids[j]];
            sub[s] = w;
        }
        /* split the largest subtree until each is under a quarter of a core's share */
        double total = sub[n_sn], limit = total / (4.0 * (double)slots);
        int n_heap = 0;
        for (int k = first[n_sn]; k < first[n_sn + 1]; k++) {      /* max-heap on subtree work */
            int c = kids[k], i = n_heap++;
            while (i > 0 && sub[heap[(i - 1) / 2]] < sub[c]) { heap[i] = heap[(i - 1) / 2]; i = (i - 1) / 2; }
            heap[i] = c;
        }
        while (n_heap > 0 && sub[heap[0]] > limit && n_heap < 64 * slots) {
            int s = heap[0], last = heap[--n_heap], i = 0;
            for (;;) {                                               /* pop */
                int l = 2 * i + 1, r = l + 1, m = i;
                double wl = l < n_heap ? sub[heap[l]] : -1.0, wr = r < n_heap ? sub[heap[r]] : -1.0, wm = sub[last];
                if (wl > wm && wl >= wr) m = l; else if (wr > wm) m = r;
                if (m == i) break;
                heap[i] = heap[m]; i = m;
            }
            if (n_heap > 0) heap[i] = last;
            b->top[b->n_top++] = s;
            for (int k = first[s]; k < first[s + 1]; k++) {
                int c = kids[k], j = n_heap++;
                while (j > 0 && sub[heap[(j - 1) / 2]] < sub[c]) { heap[j] = heap[(j - 1) / 2]; j = (j - 1) / 2; }
                heap[j] = c;
            }
        }
        for (int k = 0; k < n_heap; k++) b->sub[b->n_sub++] = heap[k];
        /* the largest workspace below the top: mark the top, then scan */
        unsigned char *mark = (unsigned char *)calloc((size_t)n_sn, 1);
        ok = mark != NULL;
        if (ok) {
            for (int k = 0; k < b->n_top; k++) mark[b->top[k]] = 1;
            for (int s = 0; s < n_sn; s++) if (!mark[s] && size[s] + up[s] > b->front) b->front = size[s] + up[s];
            free(mark);
        }
        /* biggest subtrees first, so the last ones to start are short */
        for (int i = 1; i < b->n_sub; i++) { int c = b->sub[i], j = i; while (j > 0 && sub[b->sub[j - 1]] < sub[c]) { b->sub[j] = b->sub[j - 1]; j--; } b->sub[j] = c; }
        /* every slot's workspace from this (the owning) thread: this file allocates from the calling thread's
         * private heap, so a helper must not allocate what the owner frees */
        b->slots = slots;
        b->work = (double **)calloc((size_t)slots, sizeof(double *));
        ok = ok && b->work && b->n_sub >= 2;
        for (int s = 0; ok && s < slots; s++) {
            b->work[s] = (double *)malloc((size_t)(b->front > 0 ? b->front : 1) * sizeof(double));
            ok = b->work[s] != NULL;
        }
    }
    free(size); free(up); free(first); free(kids); free(stack); free(order); free(sub); free(heap);
    if (!ok) { sp_back_plan_free(b); return NULL; }
    return b;
}

typedef struct SpBackRun {
    SparseFactor_T f;
    const unsigned char *need;
    int failed;
} SpBackRun;

static void sp_back_chunk(void *ctx, size_t begin, size_t end, int slot)
{
    SpBackRun *r = (SpBackRun *)ctx;
    struct SpBackPlan *b = r->f->back;
    if (slot < 0 || slot >= b->slots || !b->work[slot]) { r->failed = 1; return; }
    for (size_t i = begin; i < end; i++) {
        int c = b->sub[i];
        if (!r->need || r->need[c]) taucs_dsupernodal_backward_subtree(r->f->L, c, r->need, r->f->px, r->f->wy, b->work[slot]);
    }
}

int Sparse_factor_solve_need(SparseFactor_T f, const double *b, double *x, const int *need, int need_n)
{
    if (!f || !b || !x || need_n < 0 || (need_n > 0 && !need)) return -1;
    if (f->L == NULL) return Sparse_factor_solve_multi(f, b, x, 1);
    const int n = f->n;
    if (!f->wy) {
        f->col_sn = (int *)malloc((size_t)n * sizeof(int));
        f->wy = (double *)malloc((size_t)n * sizeof(double)); f->wt = (double *)malloc((size_t)n * sizeof(double));
        if (!f->col_sn || !f->wy || !f->wt) { free(f->col_sn); free(f->wy); free(f->wt); f->col_sn = NULL; f->wy = f->wt = NULL; return -1; }
        f->n_sn = taucs_dsupernodal_layout(f->L, f->col_sn, NULL, NULL, NULL);
        f->sn_parent = (int *)malloc((size_t)(f->n_sn > 0 ? f->n_sn : 1) * sizeof(int));
        f->need_sn = (unsigned char *)malloc((size_t)(f->n_sn > 0 ? f->n_sn : 1));
        if (!f->sn_parent || !f->need_sn) {
            free(f->col_sn); free(f->wy); free(f->wt); free(f->sn_parent); free(f->need_sn);
            f->col_sn = f->sn_parent = NULL; f->wy = f->wt = NULL; f->need_sn = NULL; return -1;
        }
        taucs_dsupernodal_layout(f->L, NULL, f->sn_parent, NULL, NULL);
        f->back_tried = 0; f->back = NULL;
    }
    const unsigned char *flags = NULL;
    if (need) {
        memset(f->need_sn, 0, (size_t)(f->n_sn > 0 ? f->n_sn : 1));
        for (int k = 0; k < need_n; k++) {
            int c = need[k];
            if (c < 0 || c >= n) return -1;
            for (int sn = f->col_sn[f->invperm[c]]; sn >= 0 && sn < f->n_sn && !f->need_sn[sn]; sn = f->sn_parent[sn])
                f->need_sn[sn] = 1;
        }
        flags = f->need_sn;
    }
    taucs_vec_permute(n, TAUCS_DOUBLE, (void *)b, f->pb, f->perm);
    memcpy(f->px, f->pb, (size_t)n * sizeof(double));      /* the reference copies b into x, then sweeps */
    double t0 = sp_need_clock();
    taucs_dsupernodal_forward_need(f->L, f->wy, f->px, f->wt);
    double t1 = sp_need_clock();
    int parallel = sp_runner && sp_runner_share && sp_runner_share() > 0;
    if (parallel && !f->back_tried) { f->back_tried = 1; f->back = sp_back_plan(f); }
    if (parallel && f->back) {
        struct SpBackPlan *p = f->back;
        for (int k = 0; k < p->n_top; k++) {
            int sn = p->top[k];
            if (!flags || flags[sn]) taucs_dsupernodal_backward_one(f->L, sn, f->px, f->wy, f->wt);
        }
        SpBackRun run = { f, flags, 0 };
        sp_runner((size_t)p->n_sub, 1, sp_back_chunk, &run, p->slots - 1);
        if (run.failed) return -1;
    } else taucs_dsupernodal_backward_need(f->L, flags, f->px, f->wy, f->wt);
    sp_need_forward_s += t1 - t0; sp_need_backward_s += sp_need_clock() - t1;
    taucs_vec_ipermute(n, TAUCS_DOUBLE, f->px, x, f->perm);
    return 0;
}

void Sparse_factor_free(SparseFactor_T *pf)
{
    if (!pf || !*pf) return;
    struct SparseFactor *f = *pf;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if (f->layer_plan) taucs_datlas_free_solve(f->layer_plan);
    if (f->layer_layout) taucs_datlas_drop_layout(&f->layer_layout);
    if (f->layer_direct) taucs_datlas_direct_free(&f->layer_direct);
#endif
    if (f->slot) {
        sp_factor_free(f->L, 1);   /* the slot keeps the symbolic structure */
#pragma omp critical(sparse_pattern_cache)
        f->slot->busy = 0;
    } else if (f->L) {
        sp_factor_free(f->L, 0);
        taucs_free_stub(f->perm); taucs_free_stub(f->invperm);
    }
    if (f->A) sp_ccs_free(f->A);
    if (f->PAPT) sp_ccs_free(f->PAPT);
    free(f->dst);
    free(f->pb); free(f->px);
    free(f->col_sn); free(f->sn_parent); free(f->need_sn); free(f->wy); free(f->wt);
    sp_back_plan_free(f->back);
    free(f);
    *pf = NULL;
}

/* A caller-assembled pattern, factored once symbolically and owned by the
 * factor (never lent to or borrowed from the pattern cache: a SLIM global
 * step refactors the same pattern every iteration, and several groups do so
 * at once). */
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
extern int taucs_datlas_first_group(taucs_ccs_matrix *,void *,int);
extern int ala_front_share(int);
extern void ala_front_report(int,const char *);

static int ala_numeric_kept(SparseFactor_T f,int group)
{
    if (group && f->n>=65536) {
        int old=ala_front_share(1);
        int rc=sp_numeric_kept(f->PAPT,f->L);
        ala_front_share(old);
        ala_front_report(f->n,"original");
        return rc;
    }
    return sp_numeric_kept(f->PAPT,f->L);
}

#else
#define ala_numeric_kept(f,group) sp_numeric_kept((f)->PAPT,(f)->L)
#endif
static int sp_begin_ccs(int n, const int *colptr, const int *rowind,
                          const double *values, SparseFactor_T *out, int group)
{
    if (!out) return -1;
    *out = NULL;
    if (n <= 1 || !colptr || !rowind || !values || colptr[0] != 0) return -1;
    const int nnz = colptr[n];
    if (nnz < n) return -1;
    for (int c = 0; c < n; c++) {
        if (colptr[c + 1] <= colptr[c] || rowind[colptr[c]] != c) return -1;   /* diagonal first */
        for (int k = colptr[c] + 1; k < colptr[c + 1]; k++)
            if (rowind[k] <= rowind[k - 1] || rowind[k] >= n) return -1;
    }
    struct SparseFactor *f = (struct SparseFactor *)calloc(1, sizeof *f);
    if (!f) return -1;
    f->n = n;
    taucs_ccs_matrix *A; int borrowed=0;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    taucs_ccs_matrix view={0};
    if (group && n>=8192) {
        view.n=view.m=n;
        view.flags=TAUCS_DOUBLE|TAUCS_SYMMETRIC|TAUCS_LOWER;
        /* TAUCS's ordering interface has a mutable signature. These
         * orderers do not write to the caller's input. */
        view.colptr=(int*)colptr; view.rowind=(int*)rowind;
        view.values.d=(double*)values;
        A=&view; borrowed=1;
    } else
#endif
    A=sp_ccs_create(n,nnz);
    f->dst = (int *)malloc((size_t)nnz * sizeof(int));
    f->pb = (double *)malloc((size_t)n * sizeof(double));
    f->px = (double *)malloc((size_t)n * sizeof(double));
    if (!A || !f->dst || !f->pb || !f->px) { if (A && !borrowed) sp_ccs_free(A); Sparse_factor_free(&f); return -1; }
    if (!borrowed) {
        memcpy(A->colptr, colptr, (size_t)(n + 1) * sizeof(int));
        memcpy(A->rowind, rowind, (size_t)nnz * sizeof(int));
        memcpy(A->values.d, values, (size_t)nnz * sizeof(double));
        /* (2026-10-28) the permuted pattern is kept and A dropped: a refactor maps its values straight into PAPT */
    }
    int rc;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if (group && n>=8192)
        rc=ala_symbolic_keep(A,&f->perm,&f->invperm,&f->L,&f->PAPT,f->dst);
    else
#endif
        rc = sp_symbolic_keep(A, &f->perm, &f->invperm, &f->L, &f->PAPT, f->dst);
    if (!borrowed) sp_ccs_free(A);
    if (rc) { f->L = NULL; Sparse_factor_free(&f); return -1; }
    int initialized=0;
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    if (group && !f->slot && n>=65536) {
        int helpers=VesPool_share();
        if (helpers>=3)
            initialized=!taucs_datlas_first_group(f->PAPT,f->L,helpers>=11?12:helpers+1);
    }
#else
    (void)group;
#endif
    /* The trial owns no numeric blocks on a decline or a bad pivot.
     * In either case the normal entry point starts with clean storage. */
    if (!initialized && ala_numeric_kept(f,group)) { Sparse_factor_free(&f); return -1; }
    *out = f;
    return 0;
}

int Sparse_factor_spd_ccs(int n, const int *colptr, const int *rowind,
                          const double *values, SparseFactor_T *out)
{
    return sp_begin_ccs(n,colptr,rowind,values,out,0);
}
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
int Sparse_layer_spd_ccs(int n, const int *colptr, const int *rowind,
                          const double *values, SparseFactor_T *out)
{
    return sp_begin_ccs(n,colptr,rowind,values,out,1);
}
#endif


int Sparse_factor_refactor_ccs(SparseFactor_T f, const double *values)
{
    if (!f || !f->PAPT || !f->L || !values) return -1;
    double *v = f->PAPT->values.d; const int *dst = f->dst; const int nnz = f->PAPT->colptr[f->n];
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
    int bad=0;
    if (f->layer_group && !f->direct_skip &&
        f->n>=8192 && f->n<=524288 && !f->slot) {
        /* Let the original pool lend cores when it can. Only invest in
         * a serial plan after seeing two successful refactors. Always
         * repopulate PAPT before any standard or failed-pivot recovery. */
        if (f->n>=65536 && VesPool_share()>0) {
            if (f->layer_direct) taucs_datlas_direct_free(&f->layer_direct);
        } else {
            if (f->layer_layout) taucs_datlas_drop_layout(&f->layer_layout);
            if (f->direct_hits<2) ++f->direct_hits;
            else {
                int r=taucs_datlas_direct(&f->layer_direct,f->L,f->PAPT,dst,values);
                if (!r) return 0;
                taucs_datlas_direct_free(&f->layer_direct);
                f->direct_skip=1;
                bad=(r<0);
            }
        }
    }
    if (!bad && f->layer_group) {
        if (!(atlas_scatter(dst,values,v,nnz))) {
            for (int k = 0; k < nnz; k++) v[dst[k]] = values[k];
        }
        if (!taucs_datlas_layout_refill(f->PAPT,f->L,&f->layer_layout)) return 0;
        taucs_datlas_drop_layout(&f->layer_layout);
    } else
#endif
    {
        for (int k = 0; k < nnz; k++) v[dst[k]] = values[k];
    }
    sp_factor_free(f->L, 1);   /* numeric parts only; the symbolic structure stays */
    return ala_numeric_kept(f,f->layer_group);
}

/* ---- repeated solves of one pattern (2026-10-27) ----------------------------- */

struct SparseRepeat {
    int n, nt;
    int *rows, *cols;              /* the triplet pattern, in the caller's order */
    int *slot;                     /* [nt] each triplet's position in PAPT's values (2026-10-28: the permuted matrix) */
    taucs_ccs_matrix *PAPT;        /* the permuted CCS of the latest values */
    int *perm, *invperm; void *L;  /* the ordering and the supernodal factor (numeric part replaced per solve) */
    double *pb, *px;
    int numeric;                   /* L holds a numeric factor */
};

void Sparse_repeat_free(SparseRepeat_T *cache)
{
    if (!cache || !*cache) return;
    struct SparseRepeat *r = *cache;
    if (r->L) sp_factor_free(r->L, 0);
    taucs_free_stub(r->perm); taucs_free_stub(r->invperm);
    if (r->PAPT) sp_ccs_free(r->PAPT);
    free(r->rows); free(r->cols); free(r->slot); free(r->pb); free(r->px); free(r);
    *cache = NULL;
}

/* Build the repeated solver's CCS and its slot map together. Visiting rows
 * in ascending order assigns sorted slots without searching a column for
 * every duplicate. The final traversal retains the original addition order. */
static taucs_ccs_matrix *sp_repeat_ccs(int n, int nt, const int *rows, const int *cols,
                                       const double *vals, int *slot)
{
    int *head = calloc((size_t)n, sizeof *head);
    int *seen = calloc((size_t)n, sizeof *seen);
    int *count = calloc((size_t)n, sizeof *count);
    taucs_ccs_matrix *A = NULL;
    if (!head || !seen || !count || !slot) goto done;
    for (int t = 0; t < nt; t++) {
        int r = rows[t], c = cols[t];
        if (c < 0 || r < c || r >= n) goto done;
        slot[t] = head[r];
        head[r] = t + 1;
    }
    int nnz = 0;
    for (int r = 0; r < n; r++) {
        for (int link = head[r]; link;) {
            int t = link - 1, c = cols[t];
            link = slot[t];
            if (seen[c] != r + 1) {
                seen[c] = r + 1;
                count[c]++;
                nnz++;
            }
            slot[t] = count[c] - 1;
        }
    }
    A = sp_ccs_create(n, nnz ? nnz : 1);
    if (!A) goto done;
    A->colptr[0] = 0;
    for (int c = 0; c < n; c++) A->colptr[c+1] = A->colptr[c] + count[c];
    memset(A->values.d, 0, (size_t)nnz * sizeof *A->values.d);
    for (int t = 0; t < nt; t++) {
        int k = (slot[t] += A->colptr[cols[t]]);
        A->rowind[k] = rows[t];
        A->values.d[k] += vals[t];
    }
done:
    free(head); free(seen); free(count);
    return A;
}

/* the pattern's CCS (sp_build_ccs: the same sums), each triplet's slot, the ordering, the kept permutation of the CCS
 * (2026-10-28: each slot moved to its place there) and the symbolic factor */
static int sp_repeat_build(struct SparseRepeat *r, int n, int nt, const int *rows, const int *cols, const double *vals)
{
    r->n = n; r->nt = nt;
    r->slot = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    taucs_ccs_matrix *A = sp_repeat_ccs(n, nt, rows, cols, vals, r->slot);
    int *dst = A ? (int *)malloc((size_t)(A->colptr[n] > 0 ? A->colptr[n] : 1) * sizeof(int)) : NULL;
    r->rows = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int)); r->cols = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    r->pb = (double *)malloc((size_t)n * sizeof(double)); r->px = (double *)malloc((size_t)n * sizeof(double));
    int rc = -1;
    if (!A || !dst || !r->rows || !r->cols || !r->slot || !r->pb || !r->px) goto out;
    if (nt) { memcpy(r->rows, rows, (size_t)nt * sizeof(int)); memcpy(r->cols, cols, (size_t)nt * sizeof(int)); }
    if (sp_symbolic_keep(A, &r->perm, &r->invperm, &r->L, &r->PAPT, dst)) goto out;
    for (int t = 0; t < nt; t++) r->slot[t] = dst[r->slot[t]];
    rc = 0;
out:
    if (A) sp_ccs_free(A);
    free(dst);
    return rc;
}

int Sparse_repeat_solve(SparseRepeat_T *cache, int n, int nt, const int *rows, const int *cols, const double *vals,
                        const double *b, double *x)
{
    if (!cache) return -1;
    if (n <= SPARSE_DENSE_MAX) return Sparse_solve_sym(n, nt, rows, cols, vals, b, x, SPARSE_SPD);   /* as ever: dense, scalar */
    if (nt < 0 || !rows || !cols || !vals || !b || !x) return -1;
    struct SparseRepeat *r = *cache;
    int same = r && r->n == n && r->nt == nt && (!nt || (!memcmp(r->rows, rows, (size_t)nt * sizeof(int)) &&
                                                      !memcmp(r->cols, cols, (size_t)nt * sizeof(int))));
    if (!same) {
        Sparse_repeat_free(cache);
        for (int t = 0; t < nt; t++) if (cols[t] < 0 || cols[t] >= n || rows[t] < cols[t] || rows[t] >= n) return -1;
        r = (struct SparseRepeat *)calloc(1, sizeof *r); if (!r) return -1;
        *cache = r;
        if (sp_repeat_build(r, n, nt, rows, cols, vals)) { Sparse_repeat_free(cache); return -1; }
    } else {   /* sp_build_ccs's sums: each slot's triplets in their order, from +0 (in place in the permuted matrix) */
        double *v = r->PAPT->values.d; int nnz = r->PAPT->colptr[n];
        for (int k = 0; k < nnz; k++) v[k] = 0.0;
        for (int t = 0; t < nt; t++) v[r->slot[t]] += vals[t];
        if (r->numeric) { sp_factor_free(r->L, 1); r->numeric = 0; }   /* numeric parts only; the symbolic structure stays */
    }
    if (sp_numeric_kept(r->PAPT, r->L)) { Sparse_repeat_free(cache); return -1; }
    r->numeric = 1;
    int rc = 0;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    {
        taucs_vec_permute(n, TAUCS_DOUBLE, (void *)b, r->pb, r->perm);
        if (taucs_supernodal_solve_llt(r->L, r->px, r->pb) != 0) rc = -1;
        else taucs_vec_ipermute(n, TAUCS_DOUBLE, r->px, x, r->perm);
    }
    /* the numeric factor is made again by every solve: only the ordering, the symbolic structure and the CCS slots are
     * kept between solves (a growth ring holds one such cache per large block of its band) */
    sp_factor_free(r->L, 1); r->numeric = 0;
    return rc;
}

/* (2026-10-28, vesuvius-c-22) Sparse_factor_spd + Sparse_factor_solve_multi for a pattern solved again with new values (the
 * surface continuation's two systems a hole): the CCS slots, the ordering, the kept permutation and the symbolic factor
 * made at the first call and kept while the pattern is the same, the numeric factor made per call and freed after its
 * nrhs solves (B, X: column j at j*n).  Sparse_factor_spd's arithmetic: its scalar for n == 1, else TAUCS with the AMD
 * ordering of the same pattern (a cache hit or miss alike) -- no dense path (Sparse_factor_spd has none), and the
 * process-wide pattern cache is neither read nor filled.  0 ok, -1 invalid or not positive definite (the cache freed). */
int Sparse_repeat_solve_multi(SparseRepeat_T *cache, int n, int nt, const int *rows, const int *cols, const double *vals,
                              const double *B, double *X, int nrhs)
{
    if (!cache || n <= 0 || nt < 0 || !rows || !cols || !vals || !B || !X || nrhs <= 0) return -1;
    if (n == 1) {                                                   /* Sparse_factor_spd's scalar path */
        double a = 0.0;
        for (int t = 0; t < nt; t++) {
            if (rows[t] != 0 || cols[t] != 0) return -1;
            a += vals[t];
        }
        if (a <= 0.0) return -1;
        for (int j = 0; j < nrhs; j++) X[j] = B[j] / a;
        return 0;
    }
    struct SparseRepeat *r = *cache;
    int same = r && r->n == n && r->nt == nt && (!nt || (!memcmp(r->rows, rows, (size_t)nt * sizeof(int)) &&
                                                      !memcmp(r->cols, cols, (size_t)nt * sizeof(int))));
    if (!same) {
        Sparse_repeat_free(cache);
        for (int t = 0; t < nt; t++) if (cols[t] < 0 || cols[t] >= n || rows[t] < cols[t] || rows[t] >= n) return -1;
        r = (struct SparseRepeat *)calloc(1, sizeof *r); if (!r) return -1;
        *cache = r;
        if (sp_repeat_build(r, n, nt, rows, cols, vals)) { Sparse_repeat_free(cache); return -1; }
    } else {   /* sp_build_ccs's sums: each slot's triplets in their order, from +0 (in place in the permuted matrix) */
        double *v = r->PAPT->values.d; int nnz = r->PAPT->colptr[n];
        for (int k = 0; k < nnz; k++) v[k] = 0.0;
        for (int t = 0; t < nt; t++) v[r->slot[t]] += vals[t];
        if (r->numeric) { sp_factor_free(r->L, 1); r->numeric = 0; }
    }
    if (sp_numeric_kept(r->PAPT, r->L)) { Sparse_repeat_free(cache); return -1; }
    r->numeric = 1;
    int rc = 0;
#ifndef SPARSE_TAUCS_THREAD_SAFE
#pragma omp critical(sparse_taucs_call)
#endif
    for (int j = 0; j < nrhs && !rc; j++) {
        taucs_vec_permute(n, TAUCS_DOUBLE, (void *)(B + (size_t)j * (size_t)n), r->pb, r->perm);
        if (taucs_supernodal_solve_llt(r->L, r->px, r->pb) != 0) rc = -1;
        else taucs_vec_ipermute(n, TAUCS_DOUBLE, r->px, X + (size_t)j * (size_t)n, r->perm);
    }
    sp_factor_free(r->L, 1); r->numeric = 0;
    return rc;
}

/* (2026-10-28) Sparse_repeat_solve_multi against Sparse_factor_spd + Sparse_factor_solve_multi, bit for bit: random SPD
 * patterns (n 1..~600, either side of the dense cut, duplicate triplets) solved twice with new values and 3 or 6 right-hand
 * sides, a changed pattern, and a system that is not positive definite (both refuse). */
static int sp_repeat_multi_selftest(void)
{
    unsigned long long st = 0x632BE59BD9B4E019ull;
    int bad = 0, solves = 0;
    for (int n = 1; n <= 601 && !bad; n += (n < 4 ? 1 : 75)) {
        int cap = n * 12, nt = 0;
        int *r = (int *)malloc((size_t)cap * sizeof(int)), *c = (int *)malloc((size_t)cap * sizeof(int));
        double *v = (double *)malloc((size_t)cap * sizeof(double)), *b = (double *)malloc((size_t)(6 * n) * sizeof(double));
        double *x1 = (double *)malloc((size_t)(6 * n) * sizeof(double)), *x2 = (double *)malloc((size_t)(6 * n) * sizeof(double));
        if (!r || !c || !v || !b || !x1 || !x2) bad = 1;
        for (int i = 0; i < n && !bad; i++) {
            for (int k = 1; k <= 4 && i - k >= 0; k++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                if (st % 3 == 0) continue;
                int j = i - k - (int)(st % 3); if (j < 0) j = 0;
                r[nt] = i; c[nt] = j; nt++;
            }
            r[nt] = i; c[nt] = i; nt++;
            if (i % 5 == 0) { r[nt] = i; c[nt] = i; nt++; }              /* a duplicate */
        }
        SparseRepeat_T cache = NULL;
        for (int round = 0; round < 3 && !bad; round++) {
            int nrhs = round % 2 ? 3 : 6;
            for (int t = 0; t < nt; t++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                double u = (double)(st >> 11) / 9007199254740992.0;
                v[t] = r[t] == c[t] ? 4.0 + u : -(0.2 + 0.3 * u);
            }
            for (int i = 0; i < nrhs * n; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; b[i] = (double)(st >> 11) / 9007199254740992.0 - .5; }
            SparseFactor_T f = NULL;
            int e1 = Sparse_factor_spd(n, nt, r, c, v, &f);
            if (!e1) e1 = Sparse_factor_solve_multi(f, b, x1, nrhs);
            Sparse_factor_free(&f);
            int e2 = Sparse_repeat_solve_multi(&cache, n, nt, r, c, v, b, x2, nrhs);
            if (e1 || e2 || memcmp(x1, x2, (size_t)(nrhs * n) * sizeof *x1)) bad = 1;   /* these values are SPD: both solve */
            solves++;
        }
        if (!bad && nt > n + 1) {                                          /* a changed pattern: a fresh start, still exact */
            SparseFactor_T f = NULL;
            int e1 = Sparse_factor_spd(n, nt - 1, r, c, v, &f);
            if (!e1) e1 = Sparse_factor_solve_multi(f, b, x1, 3);
            Sparse_factor_free(&f);
            int e2 = Sparse_repeat_solve_multi(&cache, n, nt - 1, r, c, v, b, x2, 3);   /* the same outcome: both refuse a */
            if ((e1 != 0) != (e2 != 0) || (!e1 && memcmp(x1, x2, (size_t)(3 * n) * sizeof *x1))) bad = 1;   /* row left without its diagonal */
            solves++;
        }
        if (!bad) {                                                        /* not positive definite: both refuse */
            for (int t = 0; t < nt; t++) if (r[t] == c[t] && r[t] == n / 2) v[t] = -50.0;
            SparseFactor_T f = NULL;
            int e1 = Sparse_factor_spd(n, nt, r, c, v, &f);
            if (!e1) { Sparse_factor_free(&f); bad = 1; }
            if (!Sparse_repeat_solve_multi(&cache, n, nt, r, c, v, b, x2, 3)) bad = 1;
        }
        Sparse_repeat_free(&cache);
        free(r); free(c); free(v); free(b); free(x1); free(x2);
    }
    fprintf(stderr, "sparse selftest: repeated multi-rhs solves == Sparse_factor_spd + solve_multi bit for bit (%d solves): %s\n",
            solves, bad ? "FAIL" : "ok");
    return bad;
}

/* (2026-10-27) Sparse_repeat_solve against Sparse_solve_sym, bit for bit: random SPD patterns with duplicate triplets
 * either side of the dense cut, several value sets each, then a changed pattern (a fresh start) and a value set that is
 * not positive definite (both refuse). */
static int sp_repeat_selftest(void)
{
    unsigned long long st = 0xD1B54A32D192ED03ull;
    int bad = 0, solves = 0;
    for (int n = 40; n <= 460 && !bad; n += 60) {
        int cap = n * 16, nt = 0;
        int *r = (int *)malloc((size_t)cap * sizeof(int)), *c = (int *)malloc((size_t)cap * sizeof(int));
        double *v = (double *)malloc((size_t)cap * sizeof(double)), *b = (double *)malloc((size_t)n * sizeof(double));
        double *x1 = (double *)malloc((size_t)n * sizeof(double)), *x2 = (double *)malloc((size_t)n * sizeof(double));
        if (!r || !c || !v || !b || !x1 || !x2) bad = 1;
        for (int i = 0; i < n && !bad; i++) {
            r[nt] = i; c[nt] = i; nt++;
            r[nt] = i; c[nt] = i; nt++;                                   /* a duplicate */
            for (int k = 1; k <= 6 && i - k >= 0; k++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                if (st % 3 == 0) continue;
                int j = (int)(st % (unsigned long long)(k * 5)); if (j > i) j = i - k;   /* near and far below the diagonal */
                if (j == i) continue;
                r[nt] = i; c[nt] = j; nt++;
            }
        }
        SparseRepeat_T cache = NULL;
        for (int round = 0; round < 4 && !bad; round++) {
            for (int t = 0; t < nt; t++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                double u = (double)(st >> 11) / 9007199254740992.0;
                v[t] = r[t] == c[t] ? 3.5 + 2.0 * u : (u - 0.5) * 0.4;
            }
            for (int i = 0; i < n; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; b[i] = (double)(st >> 11) / 9007199254740992.0 - .5; }
            int e1 = Sparse_solve_sym(n, nt, r, c, v, b, x1, SPARSE_SPD), e2 = Sparse_repeat_solve(&cache, n, nt, r, c, v, b, x2);
            if (e1 || e2 || memcmp(x1, x2, (size_t)n * sizeof *x1)) bad = 1;
            solves++;
        }
        if (!bad && nt > n + 2) {                                         /* a changed pattern: a fresh start, still exact */
            int keep = nt - 1;
            if (Sparse_solve_sym(n, keep, r, c, v, b, x1, SPARSE_SPD) || Sparse_repeat_solve(&cache, n, keep, r, c, v, b, x2) ||
                memcmp(x1, x2, (size_t)n * sizeof *x1)) bad = 1;
            solves++;
        }
        if (!bad) {                                                       /* not positive definite: both refuse */
            for (int t = 0; t < nt; t++) if (r[t] == c[t] && r[t] == n / 2) v[t] = -50.0;
            int e1 = Sparse_solve_sym(n, nt, r, c, v, b, x1, SPARSE_SPD), e2 = Sparse_repeat_solve(&cache, n, nt, r, c, v, b, x2);
            if (!e1 || !e2) bad = 1;
        }
        Sparse_repeat_free(&cache);
        free(r); free(c); free(v); free(b); free(x1); free(x2);
    }
    fprintf(stderr, "sparse selftest: repeated solves of one pattern == the one-shot solver bit for bit (%d solves): %s\n", solves, bad ? "FAIL" : "ok");
    return bad;
}

/* (2026-10-28) The kept permutation: on random lower-triangle patterns (duplicate-free CCS with sorted rows, AMD- and
 * identity-ordered), the map puts every value of A where taucs_ccs_permute_symmetrically puts it, refilling a kept PAPT
 * from new values gives a fresh permutation of them bit for bit, and the symbolic analysis leaves PAPT unchanged; then
 * Sparse_factor_spd_ccs + Sparse_factor_refactor_ccs against fresh factors of the same values (via the triplet solver),
 * bit for bit. */
static int sp_permuted_selftest(void)
{
    unsigned long long st = 0x2545F4914F6CDD1Dull;
    int bad = 0, cases = 0;
    for (int n = 5; n <= 905 && !bad; n += 100) {
        int cap = n * 8, nt = 0;
        int *r = (int *)malloc((size_t)cap * sizeof(int)), *c = (int *)malloc((size_t)cap * sizeof(int));
        double *v = (double *)malloc((size_t)cap * sizeof(double));
        if (!r || !c || !v) { bad = 1; free(r); free(c); free(v); break; }
        for (int i = 0; i < n; i++) {
            r[nt] = i; c[nt] = i; v[nt] = 4.0 + (double)(i % 3); nt++;
            for (int k = 1; k <= 5 && i - k >= 0; k++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                if (st % 2) continue;
                int j = i - 1 - (int)(st % (unsigned long long)(i < 40 ? i : 40));
                if (j < 0 || j >= i) continue;
                r[nt] = i; c[nt] = j; v[nt] = ((double)(st >> 11) / 9007199254740992.0 - 0.5) * 0.6; nt++;
            }
        }
        taucs_ccs_matrix *A = sp_build_ccs(n, nt, r, c, v);         /* duplicates summed: one entry a (row, column) */
        int nnz = A ? A->colptr[n] : 0, *perm = NULL, *invperm = NULL;
        int *dst = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
        if (!A || !dst || sp_order(A, SPARSE_ORDER_AMD, &perm, &invperm, NULL)) bad = 1;
        taucs_ccs_matrix *K = bad ? NULL : sp_permute_keep(A, perm, invperm, dst), *F = NULL;
        if (!K) bad = 1;
        for (int round = 0; round < 3 && !bad; round++) {
            if (round) {                                              /* new values: refill K by the map, permute afresh */
                for (int k = 0; k < nnz; k++) {
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    A->values.d[k] = (double)(st >> 11) / 9007199254740992.0 - 0.5;
                }
                for (int k = 0; k < nnz; k++) K->values.d[dst[k]] = A->values.d[k];
            }
            F = taucs_ccs_permute_symmetrically(A, perm, invperm);
            if (!F || memcmp(F->colptr, K->colptr, (size_t)(n + 1) * sizeof(int)) || memcmp(F->rowind, K->rowind, (size_t)nnz * sizeof(int)) ||
                memcmp(F->values.d, K->values.d, (size_t)nnz * sizeof(double))) bad = 1;
            if (F) { sp_ccs_free(F); F = NULL; }
            cases++;
        }
        if (!bad) {                                                    /* the symbolic analysis leaves PAPT as it was */
            int *rw = (int *)malloc((size_t)nnz * sizeof(int)); double *vw = (double *)malloc((size_t)nnz * sizeof(double));
            if (!rw || !vw) bad = 1;
            else {
                memcpy(rw, K->rowind, (size_t)nnz * sizeof(int)); memcpy(vw, K->values.d, (size_t)nnz * sizeof(double));
                void *L = taucs_ccs_factor_llt_symbolic(K);
                if (!L || memcmp(rw, K->rowind, (size_t)nnz * sizeof(int)) || memcmp(vw, K->values.d, (size_t)nnz * sizeof(double))) bad = 1;
                if (L) sp_factor_free(L, 0);
            }
            free(rw); free(vw);
        }
        if (!bad) {                                                    /* the CCS factor's refactors against fresh solves */
            SparseFactor_T f = NULL;
            double *b = (double *)malloc((size_t)n * sizeof(double)), *x1 = (double *)malloc((size_t)n * sizeof(double));
            double *x2 = (double *)malloc((size_t)n * sizeof(double)), *vals = (double *)malloc((size_t)nnz * sizeof(double));
            int *tr = (int *)malloc((size_t)nnz * sizeof(int)), *tc = (int *)malloc((size_t)nnz * sizeof(int));
            if (!b || !x1 || !x2 || !vals || !tr || !tc) bad = 1;
            for (int j = 0; j < n && !bad; j++) for (int k = A->colptr[j]; k < A->colptr[j + 1]; k++) { tr[k] = A->rowind[k]; tc[k] = j; }
            for (int round = 0; round < 3 && !bad; round++) {
                for (int j = 0; j < n; j++) for (int k = A->colptr[j]; k < A->colptr[j + 1]; k++) {
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    double u = (double)(st >> 11) / 9007199254740992.0;
                    vals[k] = A->rowind[k] == j ? 6.0 + u : (u - 0.5) * 0.5;
                }
                for (int i = 0; i < n; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; b[i] = (double)(st >> 11) / 9007199254740992.0 - .5; }
                int e1 = round ? Sparse_factor_refactor_ccs(f, vals) : Sparse_factor_spd_ccs(n, A->colptr, A->rowind, vals, &f);
                if (!e1) e1 = Sparse_factor_solve(f, b, x1);
                int e2 = Sparse_solve_sym(n, nnz, tr, tc, vals, b, x2, SPARSE_SPD);
                if (n > SPARSE_DENSE_MAX && (e1 || e2 || memcmp(x1, x2, (size_t)n * sizeof *x1))) bad = 1;
                if (n <= SPARSE_DENSE_MAX && (e1 || e2)) bad = 1;
                cases++;
            }
            Sparse_factor_free(&f);
            free(b); free(x1); free(x2); free(vals); free(tr); free(tc);
        }
        if (K) sp_ccs_free(K);
        if (A) sp_ccs_free(A);
        taucs_free_stub(perm); taucs_free_stub(invperm);
        free(dst); free(r); free(c); free(v);
    }
    fprintf(stderr, "sparse selftest: kept permutations (repeat and CCS refactors) == fresh ones bit for bit (%d cases): %s\n",
            cases, bad ? "FAIL" : "ok");
    return bad;
}

/* Cache statistics for the selftest and the logs. */
void Sparse_factor_cache_stats(unsigned long long *hits, unsigned long long *misses)
{
    if (hits) *hits = sp_hits;
    if (misses) *misses = sp_misses;
}

/* ---- selftest ------------------------------------------------------------ */

/* Owned nonlinear-solve contexts use this adapter's exact TAUCS assembly and
 * factor ownership. Keep the public implementation in the canonical library. */
#include "sparse_context.inc"
#include "sparse_context_test.inc"

/* Dense Schur complements reach the largest degree bucket. Dirty scratch
 * beyond that bucket must neither be read nor affect the permutation. */
static int sp_ordering_selftest(void)
{
    enum { N=65 };
    const int limits[]={-1,0,1,N};
    for(int test=0;test<4;test++){
        int n=N,delta=limits[test],maxint=2147483647,nofsub=0,at=0;
        int xadj[N+1],adj[N*(N-1)],invp[N],perm[N],head[N+1],size[N],list[N],mark[N];
        for(int i=0;i<N;i++){
            xadj[i]=at+1;
            for(int j=0;j<N;j++)if(j!=i)adj[at++]=j+1;
        }
        xadj[N]=at+1;head[N]=0x01010101;
        genmmd_(&n,xadj,adj,invp,perm,&delta,head,size,list,mark,&maxint,&nofsub);
        if(head[N]!=0x01010101)return -1;
        for(int i=0;i<N;i++)if(perm[i]<1 || perm[i]>N || invp[perm[i]-1]!=i+1)return -1;
    }
    return 0;
}

#if defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP)
/* Unlocked TAUCS must give every thread its serial answer bit for bit. Grid
 * Laplacians of 24 sizes (past the n <= 64 identity ordering, so GENMMD and
 * the supernodal BLAS run), one-shot and factored, are solved serially and
 * then all at once on 16 threads, each system twice at the same time so the
 * pattern cache hands out a busy slot, three times over. */
static int sp_concurrency_selftest(void)
{
    enum { K = 24, REPEAT = 3 };
    int n[K], nt[K], *rows[K], *cols[K], bad = 0, mismatches = 0;
    double *vals[K], *b[K], *one[K], *fac[K];
    for (int k = 0; k < K; k++) {
        int g = 9+3*k; n[k] = g*g; nt[k] = 0;
        rows[k] = malloc(3*(size_t)n[k]*sizeof(int)); cols[k] = malloc(3*(size_t)n[k]*sizeof(int));
        vals[k] = malloc(3*(size_t)n[k]*sizeof(double)); b[k] = malloc((size_t)n[k]*sizeof(double));
        one[k] = malloc((size_t)n[k]*sizeof(double)); fac[k] = malloc((size_t)n[k]*sizeof(double));
        if (!rows[k] || !cols[k] || !vals[k] || !b[k] || !one[k] || !fac[k]) { bad = 1; continue; }
        for (int i = 0; i < n[k]; i++) {
            int x = i%g, y = i/g;
            rows[k][nt[k]] = i; cols[k][nt[k]] = i; vals[k][nt[k]++] = 4.01+.001*(double)((i*7+k)%13);
            if (x > 0) { rows[k][nt[k]] = i; cols[k][nt[k]] = i-1; vals[k][nt[k]++] = -1; }
            if (y > 0) { rows[k][nt[k]] = i; cols[k][nt[k]] = i-g; vals[k][nt[k]++] = -1; }
            b[k][i] = (double)((i*31+k)%17)-8;
        }
        SparseFactor_T f = NULL;
        if (Sparse_solve_sym(n[k],nt[k],rows[k],cols[k],vals[k],b[k],one[k],SPARSE_SPD) ||
            Sparse_factor_spd(n[k],nt[k],rows[k],cols[k],vals[k],&f) || Sparse_factor_solve(f,b[k],fac[k])) bad = 1;
        Sparse_factor_free(&f);
    }
    for (int r = 0; r < REPEAT && !bad; r++) {
        int t = 0;
#pragma omp parallel for schedule(dynamic,1) num_threads(16) reduction(+:mismatches)
        for (t = 0; t < 2*K; t++) {
            int k = t%K; size_t bytes = (size_t)n[k]*sizeof(double);
            double *x = malloc(bytes), *y = malloc(bytes); SparseFactor_T f = NULL;
            if (!x || !y || Sparse_solve_sym(n[k],nt[k],rows[k],cols[k],vals[k],b[k],x,SPARSE_SPD) ||
                Sparse_factor_spd(n[k],nt[k],rows[k],cols[k],vals[k],&f) || Sparse_factor_solve(f,b[k],y) ||
                memcmp(x,one[k],bytes) || memcmp(y,fac[k],bytes)) mismatches++;
            Sparse_factor_free(&f); free(x); free(y);
        }
    }
    for (int k = 0; k < K; k++) { free(rows[k]); free(cols[k]); free(vals[k]); free(b[k]); free(one[k]); free(fac[k]); }
    fprintf(stderr, "sparse selftest: unlocked TAUCS on 16 threads, %d systems x %d rounds: %s (%d mismatches)\n",
            2*K, REPEAT, bad || mismatches ? "FAIL" : "bit-identical", mismatches);
    return bad || mismatches ? -1 : 0;
}
#endif

/* (2026-10-28) this file's blocks come from the calling thread's private heap (Windows, SPARSE_TAUCS_THREAD_SAFE): two
 * threads' blocks name two different heaps and each is freed by the other thread; elsewhere they are the C library's */
static int sp_heap_selftest(void)
{
    void *blk[2] = {NULL, NULL}; int team = 0, bad = 0;
#pragma omp parallel num_threads(2)
    {
#ifdef _OPENMP
        int t = omp_get_thread_num();
        if (t == 0) team = omp_get_num_threads();
#else
        int t = 0; team = 1;   /* (2026-11-03) built without OpenMP: one thread, the cross-thread check is skipped */
#endif
        if (t < 2) { blk[t] = malloc(4096); if (blk[t]) memset(blk[t], t+1, 4096); }
    }
    if (!blk[0] || (team > 1 && !blk[1])) bad = 1;
#if defined(_WIN32) && defined(SPARSE_TAUCS_THREAD_SAFE) && !defined(TAUCS_PROCESS_HEAP)
    if (!bad && team > 1) {
        void *h0 = *(void **)((char *)blk[0]-16), *h1 = *(void **)((char *)blk[1]-16);
        if (!h0 || !h1 || h0 == h1) bad = 1;
    }
#endif
#pragma omp parallel num_threads(2)
    {
#ifdef _OPENMP
        int t = omp_get_thread_num(), n = omp_get_num_threads();
#else
        int t = 0, n = 1;
#endif
        if (n > 1) { if (t < 2 && blk[1-t]) free(blk[1-t]); }   /* each thread frees the other's block */
        else { free(blk[0]); free(blk[1]); }
    }
    fprintf(stderr, "sparse selftest: blocks from per-thread private heaps, freed across threads (%d threads): %s\n", team,
            bad ? "FAIL" : "ok");
    return bad;
}

int Sparse_selftest(void)
{
    if (sp_heap_selftest()) return -1;   /* (2026-10-28) */
    if(sp_ordering_selftest()){
        fprintf(stderr,"sparse selftest: dense degree ordering failed\n");return -1;
    }
    if (sp_repeat_selftest()) return -1;
    if (sp_permuted_selftest()) return -1;   /* (2026-10-28) */
#if SPARSE_ORDER_ND
    if (sp_nd_selftest()) return -1;   /* (2026-11-19, lqa24) */
#endif
    if (sp_repeat_multi_selftest()) return -1;   /* (2026-10-28) */
    /* (2026-10-22) the dense path against TAUCS: random SPD systems (a banded random part + a dominant diagonal, with
     * duplicate triplets) of 2..SPARSE_DENSE_MAX unknowns agree to 1e-10 relative; a negative-definite one is refused
     * by both */
    {
        unsigned long long st = 0x9E3779B97F4A7C15ull;
        int bad = 0; double worst = 0;
        for (int n = 2; n <= SPARSE_DENSE_MAX && !bad; n += 7) {
            int cap = n * 12, nt = 0;
            int *r = (int *)malloc((size_t)cap * sizeof(int)), *c = (int *)malloc((size_t)cap * sizeof(int));
            double *v = (double *)malloc((size_t)cap * sizeof(double)), *b = (double *)malloc((size_t)n * sizeof(double));
            double *xd = (double *)calloc((size_t)n, sizeof(double)), *xt = (double *)calloc((size_t)n, sizeof(double));
            taucs_ccs_matrix *A = NULL;
            if (!r || !c || !v || !b || !xd || !xt) bad = 1;
            for (int i = 0; i < n && !bad; i++) {
                r[nt] = i; c[nt] = i; v[nt] = 3.0 + (double)(i % 5); nt++;
                r[nt] = i; c[nt] = i; v[nt] = 1.5; nt++;                  /* a duplicate */
                for (int k = 1; k <= 4 && i - k >= 0; k++) {
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    r[nt] = i; c[nt] = i - k; v[nt] = ((double)(st >> 11) / 9007199254740992.0 - 0.5) * 0.9; nt++;
                }
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                b[i] = (double)(st >> 11) / 9007199254740992.0 - 0.5;
            }
            if (!bad && sp_dense_spd(n, nt, r, c, v, b, xd)) bad = 1;
            if (!bad && !(A = sp_build_ccs(n, nt, r, c, v))) bad = 1;
            if (!bad && sp_solve_spd_once(A, SPARSE_ORDER_AMD, b, xt)) bad = 1;
            double scale = 0, d = 0;
            for (int i = 0; i < n && !bad; i++) { d = fmax(d, fabs(xd[i] - xt[i])); scale = fmax(scale, fabs(xt[i])); }
            if (!bad && !(d <= 1e-10 * (scale > 1 ? scale : 1))) bad = 1;
            worst = fmax(worst, d);
            if (A) sp_ccs_free(A);
            free(r); free(c); free(v); free(b); free(xd); free(xt);
        }
        {   /* not positive definite: refused */
            int rr[2] = {0, 1}, cc[2] = {0, 1}; double vv[2] = {-1.0, 2.0}, bb[2] = {1, 1}, xx[2] = {0, 0};
            if (sp_dense_spd(2, 2, rr, cc, vv, bb, xx) != -1) bad = 1;
        }
        if (bad) { fprintf(stderr, "sparse selftest: dense small-system path disagrees with TAUCS\n"); return -1; }
        fprintf(stderr, "sparse selftest: dense path for n <= %d agrees with TAUCS (worst %.1e)\n", SPARSE_DENSE_MAX, worst);
    }
    /* (gw4) the column-major dense LL^T against the row-major reference, BITWISE: every n 1..SPARSE_DENSE_MAX, three value
     * sets each (a banded random part, duplicates, exact zeros and negative zeros among the entries and the right-hand
     * side), then refusals (not positive definite at the first, a middle and the last column) at the same point, x untouched */
    {
        unsigned long long st = 0xD1B54A32D192ED03ull;
        int bad = 0, cases = 0;
        for (int n = 1; n <= SPARSE_DENSE_MAX && !bad; n++) {
            for (int rep = 0; rep < 3 && !bad; rep++) {
                int cap = n * 16 + 4, nt = 0;
                int *r = (int *)malloc((size_t)cap * sizeof(int)), *c = (int *)malloc((size_t)cap * sizeof(int));
                double *v = (double *)malloc((size_t)cap * sizeof(double)), *b = (double *)malloc((size_t)n * sizeof(double));
                double *x1 = (double *)malloc((size_t)n * sizeof(double)), *x2 = (double *)malloc((size_t)n * sizeof(double));
                if (!r || !c || !v || !b || !x1 || !x2) bad = 1;
                for (int i = 0; i < n && !bad; i++) {
                    r[nt] = i; c[nt] = i; v[nt] = 2.0 + (double)(i % 7) * 0.37; nt++;
                    if (rep == 1) { r[nt] = i; c[nt] = i; v[nt] = 0.75; nt++; }               /* a duplicate */
                    for (int k = 1; k <= 6 && i - k >= 0; k++) {
                        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                        double w = ((double)(st >> 11) / 9007199254740992.0 - 0.5) * (rep == 2 ? 0.5 : 0.3);
                        if ((st & 15u) == 3u) w = 0.0;                                    /* exact zeros */
                        if ((st & 15u) == 7u) w = -0.0;                                   /* and negative ones */
                        r[nt] = i; c[nt] = i - k; v[nt] = w; nt++;
                    }
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    b[i] = (st & 31u) == 5u ? -0.0 : (double)(st >> 11) / 9007199254740992.0 - 0.5;
                }
                for (int i = 0; i < n && !bad; i++) { x1[i] = 1234.5; x2[i] = 1234.5; }
                int e1 = bad ? -1 : sp_dense_spd_ref(n, nt, r, c, v, b, x1), e2 = bad ? -1 : sp_dense_spd(n, nt, r, c, v, b, x2);
                if (!bad && (e1 != e2 || memcmp(x1, x2, (size_t)n * sizeof *x1))) bad = 1;
                cases++;
                if (!bad && n >= 3) {                                     /* refused at the same column, x untouched */
                    int at = rep == 0 ? 0 : rep == 1 ? n / 2 : n - 1;
                    for (int q = 0; q < nt; q++) if (r[q] == at && c[q] == at) v[q] = -50.0;
                    for (int i = 0; i < n; i++) { x1[i] = 1234.5; x2[i] = 1234.5; }
                    e1 = sp_dense_spd_ref(n, nt, r, c, v, b, x1); e2 = sp_dense_spd(n, nt, r, c, v, b, x2);
                    if (e1 != -1 || e2 != -1 || memcmp(x1, x2, (size_t)n * sizeof *x1) || x2[0] != 1234.5) bad = 1;
                    cases++;
                }
                free(r); free(c); free(v); free(b); free(x1); free(x2);
            }
        }
        if (bad) { fprintf(stderr, "sparse selftest: (gw4) the column-major dense LL^T differs from the reference\n"); return -1; }
        fprintf(stderr, "sparse selftest: (gw4) column-major dense LL^T bitwise the reference over n 1..%d (%d cases, refusals at the same column): ok\n",
                SPARSE_DENSE_MAX, cases);
    }
#if SPARSE_ORDER_AMD
    /* (2026-10-22) AMD against GENMMD: 2-D grid systems with 3 unknowns a
     * node (the growth's band systems' shape), sides 12..90; the AMD path and
     * the GENMMD path solve to the same answer, AMD's ordering is a
     * permutation, and the ordering times print */
    {
        int bad = 0; double t_amd = 0, t_mmd = 0, lnz_sum = 0; const char *why = ""; int why_side = 0;
        for (int side = 12; side <= 90 && !bad; side += 26) {
            int nn = side * side, n3 = 3 * nn, cap = n3 * 9, nt3 = 0;
            int *r3 = (int *)malloc((size_t)cap * sizeof(int)), *c3 = (int *)malloc((size_t)cap * sizeof(int));
            double *v3 = (double *)malloc((size_t)cap * sizeof(double)), *b3 = (double *)malloc((size_t)n3 * sizeof(double));
            double *xa = (double *)calloc((size_t)n3, sizeof(double)), *xg = (double *)calloc((size_t)n3, sizeof(double));
            if (!r3 || !c3 || !v3 || !b3 || !xa || !xg) bad = 1;
            for (int j = 0; j < side && !bad; j++) for (int i = 0; i < side; i++) {
                int p = j * side + i;
                for (int d = 0; d < 3; d++) {
                    int q = 3 * p + d;
                    r3[nt3] = q; c3[nt3] = q; v3[nt3] = 4.6 + 0.1 * d; nt3++;   /* SPD: grid part > 0.6, the node block >= -0.34 */
                    if (d > 0) { r3[nt3] = q; c3[nt3] = q - 1; v3[nt3] = -0.3; nt3++; }      /* within the node */
                    if (i > 0) { r3[nt3] = q; c3[nt3] = q - 3; v3[nt3] = -1.0; nt3++; }      /* the grid's edges */
                    if (j > 0) { r3[nt3] = q; c3[nt3] = q - 3 * side; v3[nt3] = -1.0; nt3++; }
                    b3[q] = sin(0.37 * q) + 0.5;
                }
            }
            taucs_ccs_matrix *A = bad ? NULL : sp_build_ccs(n3, nt3, r3, c3, v3);
            if (!A) { bad = 1; why = "build"; }
            int *pa = NULL, *ia = NULL, *pg = NULL, *ig = NULL; double lnz = -1;
            if (!bad) {
                double t0 = (double)clock() / CLOCKS_PER_SEC;
                if (sp_order(A, 1, &pa, &ia, &lnz)) { bad = 1; why = "AMD order"; }
                double t1 = (double)clock() / CLOCKS_PER_SEC;
                if (!bad && sp_order(A, 0, &pg, &ig, NULL)) { bad = 1; why = "GENMMD order"; }
                double t2 = (double)clock() / CLOCKS_PER_SEC;
                t_amd += t1 - t0; t_mmd += t2 - t1; lnz_sum += lnz > 0 ? lnz : 0;
            }
            if (!bad) {                               /* a permutation, and invperm its inverse */
                char *seen = (char *)calloc((size_t)n3, 1);
                if (!seen) bad = 1;
                for (int k = 0; k < n3 && !bad; k++) {
                    if (pa[k] < 0 || pa[k] >= n3 || seen[pa[k]] || ia[pa[k]] != k) { bad = 1; why = "not a permutation"; }
                    else seen[pa[k]] = 1;
                }
                free(seen);
            }
            if (!bad && sp_solve_spd_once(A, 1, b3, xa)) { bad = 1; why = "AMD solve"; }
            if (!bad && sp_solve_spd_once(A, 0, b3, xg)) { bad = 1; why = "GENMMD solve"; }
            double worst = 0, scale = 0;
            for (int q = 0; q < n3 && !bad; q++) { worst = fmax(worst, fabs(xa[q] - xg[q])); scale = fmax(scale, fabs(xg[q])); }
            if (!bad && !(worst <= 1e-10 * (scale > 1 ? scale : 1))) { bad = 1; why = "answers differ"; }
            if (bad && !why_side) why_side = side;
            taucs_free_stub(pa); taucs_free_stub(ia); taucs_free_stub(pg); taucs_free_stub(ig);
            if (A) sp_ccs_free(A);
            free(r3); free(c3); free(v3); free(b3); free(xa); free(xg);
        }
        if (!bad) {                                   /* the block graph: found on a 3-block system, refused without one */
            int rr[6] = {0, 1, 2, 3, 4, 5}, cc[6] = {0, 1, 2, 3, 4, 5}; double vv[6] = {2, 2, 2, 2, 2, 2};
            int r2[9], c2[9]; double v2[9]; int k2 = 0;
            for (int q = 0; q < 6; q++) { r2[k2] = q; c2[k2] = q; v2[k2] = 4; k2++; }
            r2[k2] = 3; c2[k2] = 0; v2[k2] = -1; k2++;   /* row block 1 from column 0 only: not a block pattern */
            taucs_ccs_matrix *D = sp_build_ccs(6, 6, rr, cc, vv), *E = sp_build_ccs(6, k2, r2, c2, v2);
            int *bc = NULL, *bri = NULL, gd = D ? sp_block_graph(D, 3, &bc, &bri) : -1;
            free(bc); free(bri); bc = NULL; bri = NULL;
            int ge = E ? sp_block_graph(E, 3, &bc, &bri) : -1;
            free(bc); free(bri);
            if (D) sp_ccs_free(D);
            if (E) sp_ccs_free(E);
            if (gd != 1 || ge != 0) { bad = 1; why = "block graph detection"; }
        }
        if (bad) { fprintf(stderr, "sparse selftest: AMD ordering / solve against GENMMD failed (%s, side %d)\n", why, why_side); return -1; }
        fprintf(stderr, "sparse selftest: AMD ordering agrees with GENMMD on 3 grid systems (orderings %.3f s AMD, %.3f s GENMMD; "
                        "AMD's L %.0f off-diagonal nonzeros)\n", t_amd, t_mmd, lnz_sum);
    }
#endif
    /* (2026-10-22) the counting-sort CCS build against the qsort one: random
     * lower-triangle triplets with many duplicates and integer values (sums are
     * exact in any order), so the two matrices must match exactly */
    {
        enum { TN = 57, TT = 4000 };
        int *tr = (int *)malloc(TT * sizeof(int)), *tc = (int *)malloc(TT * sizeof(int));
        double *tv = (double *)malloc(TT * sizeof(double));
        unsigned long long st = 0x2545F4914F6CDD1Dull;
        int bad = !tr || !tc || !tv;
        for (int t = 0; !bad && t < TT; t++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            int a = (int)((st >> 8) % TN), b = (int)((st >> 24) % TN);
            tr[t] = a > b ? a : b; tc[t] = a > b ? b : a; tv[t] = (double)((int)((st >> 40) % 199) - 99);
        }
        taucs_ccs_matrix *A1 = bad ? NULL : sp_build_ccs(TN, TT, tr, tc, tv);
        taucs_ccs_matrix *A2 = bad ? NULL : sp_build_ccs_qsort(TN, TT, tr, tc, tv);
        bad = !A1 || !A2;
        for (int c = 0; !bad && c <= TN; c++) bad |= A1->colptr[c] != A2->colptr[c];
        for (int k = 0; !bad && k < A1->colptr[TN]; k++) bad |= A1->rowind[k] != A2->rowind[k] || A1->values.d[k] != A2->values.d[k];
        int bad_input = 0;                                   /* an upper-triangle triplet is refused */
        if (!bad) { int r0 = 0, c0 = 1; double v0 = 1.0; taucs_ccs_matrix *A3 = sp_build_ccs(2, 1, &r0, &c0, &v0); bad_input = A3 != NULL; if (A3) sp_ccs_free(A3); }
        if (A1) sp_ccs_free(A1);
        if (A2) sp_ccs_free(A2);
        free(tr); free(tc); free(tv);
        if (bad || bad_input) { fprintf(stderr, "sparse selftest: counting-sort CCS build differs from the qsort build\n"); return -1; }
    }
    /* 6-node SPD: path-graph Laplacian + 0.5 I, two right-hand sides.  The
     * factored solves must agree with the one-shot solver to solver noise. */
    enum { N = 6 };
    int rows[2 * N], cols[2 * N];
    double vals[2 * N];
    int nt = 0;
    for (int i = 0; i < N; i++) {
        double d = 0.5 + (i > 0 ? 1.0 : 0.0) + (i + 1 < N ? 1.0 : 0.0);
        rows[nt] = i; cols[nt] = i; vals[nt] = d; nt++;
        if (i > 0) { rows[nt] = i; cols[nt] = i - 1; vals[nt] = -1.0; nt++; }
    }
    double b1[N], b2[N], x_ref[N], x_fac[N];
    for (int i = 0; i < N; i++) {
        b1[i] = 1.0 + (double)i;
        b2[i] = ((i % 2) == 0) ? 3.0 : -2.0;
    }

    SparseFactor_T f = NULL;
    if (Sparse_factor_spd(N, nt, rows, cols, vals, &f) != 0) {
        fprintf(stderr, "sparse selftest: factor failed\n");
        return -1;
    }
    const double *bs[2] = { b1, b2 };
    for (int k = 0; k < 2; k++) {
        memset(x_ref, 0, sizeof x_ref);
        memset(x_fac, 0, sizeof x_fac);
        if (Sparse_solve_sym(N, nt, rows, cols, vals, bs[k], x_ref,
                             SPARSE_SPD) != 0 ||
            Sparse_factor_solve(f, bs[k], x_fac) != 0) {
            fprintf(stderr, "sparse selftest: solve %d failed\n", k);
            Sparse_factor_free(&f);
            return -1;
        }
        for (int i = 0; i < N; i++) {
            if (fabs(x_ref[i] - x_fac[i]) > 1e-9) {
                fprintf(stderr,
                        "sparse selftest: rhs %d mismatch at %d: %g vs %g\n",
                        k, i, x_ref[i], x_fac[i]);
                Sparse_factor_free(&f);
                return -1;
            }
        }
    }
    Sparse_factor_free(&f);

    /* The same pattern again is a cache hit (numeric only): identical answers.
     * An indefinite matrix on that pattern must fail cleanly and leave the
     * slot usable, and a live factor must not share its slot. */
    {
        unsigned long long h0, m0, h1, m1;
        Sparse_factor_cache_stats(&h0, &m0);
        SparseFactor_T g = NULL, g2 = NULL;
        double x_hit[N], vbad[2 * N];
        memcpy(vbad, vals, sizeof vbad); vbad[0] = -5.0;   /* negative pivot */
        SparseFactor_T bad = NULL;
        int good = Sparse_solve_sym(N, nt, rows, cols, vals, b1, x_ref, SPARSE_SPD) == 0;   /* x_ref: the b1 reference */
        good = good && Sparse_factor_spd(N, nt, rows, cols, vals, &g) == 0 && Sparse_factor_solve(g, b1, x_hit) == 0;
        for (int i = 0; good && i < N; i++) if (fabs(x_hit[i] - x_ref[i]) > 1e-9) good = 0;
        good = good && Sparse_factor_spd(N, nt, rows, cols, vals, &g2) == 0 && g2;   /* slot busy: a second, owned factor */
        Sparse_factor_free(&g); Sparse_factor_free(&g2);
        good = good && Sparse_factor_spd(N, nt, rows, cols, vbad, &bad) != 0 && bad == NULL;
        good = good && Sparse_factor_spd(N, nt, rows, cols, vals, &g) == 0 && Sparse_factor_solve(g, b1, x_hit) == 0;
        for (int i = 0; good && i < N; i++) if (fabs(x_hit[i] - x_ref[i]) > 1e-9) good = 0;
        Sparse_factor_free(&g);
        Sparse_factor_cache_stats(&h1, &m1);
        if (!good || h1 - h0 < 2) {
            fprintf(stderr, "sparse selftest: pattern cache failed (good %d, hits +%llu, misses +%llu)\n", good, h1 - h0, m1 - m0);
            return -1;
        }
    }

    /* n==1 scalar path */
    {
        int r0 = 0, c0 = 0;
        double v0 = 4.0, b0 = 10.0, x0 = 0.0;
        SparseFactor_T s = NULL;
        if (Sparse_factor_spd(1, 1, &r0, &c0, &v0, &s) != 0 ||
            Sparse_factor_solve(s, &b0, &x0) != 0 ||
            fabs(x0 - 2.5) > 1e-12) {
            fprintf(stderr, "sparse selftest: scalar path failed\n");
            Sparse_factor_free(&s);
            return -1;
        }
        Sparse_factor_free(&s);
    }
    { unsigned long long h, m; Sparse_factor_cache_stats(&h, &m);
      fprintf(stderr, "sparse selftest: factor reuse OK (2 rhs + scalar); pattern cache hits %llu misses %llu\n", h, m); }
#if defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP)
    if (sp_concurrency_selftest()) return -1;
#endif
    return 0;
}

/* ---- benchmark ------------------------------------------------------------ */

static double sp_now(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock()/CLOCKS_PER_SEC;
#endif
}

/* Concurrent factorizations of grid Laplacians, one pattern per system (the
 * sides differ), so every system runs its ordering and symbolic phase as a
 * correction's first factorization does. Prints the mean time of one system
 * factored and solved alone, then the wall time of all of them on `threads`
 * threads, and returns 0 when every answer is finite. */
int Sparse_benchmark(int side, int systems, int threads)
{
    if (side < 8 || systems < 1 || threads < 1) return -1;
    double serial = 0, parallel = 0; int bad = 0, s = 0;
    for (int pass = 0; pass < 2 && !bad; pass++) {
        double started = sp_now();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(pass ? threads : 1) reduction(|:bad)
#endif
        for (s = 0; s < (pass ? systems : (systems < threads ? systems : threads)); s++) {
            int g = side+s%13, n = g*g, nt = 0;
            int *rows = malloc(3*(size_t)n*sizeof(int)), *cols = malloc(3*(size_t)n*sizeof(int));
            double *vals = malloc(3*(size_t)n*sizeof(double)), *b = malloc((size_t)n*sizeof(double)), *x = malloc((size_t)n*sizeof(double));
            SparseFactor_T f = NULL;
            if (!rows || !cols || !vals || !b || !x) bad = 1;
            else {
                for (int i = 0; i < n; i++) {
                    int u = i%g, v = i/g;
                    rows[nt] = i; cols[nt] = i; vals[nt++] = 4.01+.001*(double)(i%11);
                    if (u > 0) { rows[nt] = i; cols[nt] = i-1; vals[nt++] = -1; }
                    if (v > 0) { rows[nt] = i; cols[nt] = i-g; vals[nt++] = -1; }
                    b[i] = (double)(i%17)-8;
                }
                if (Sparse_factor_spd(n,nt,rows,cols,vals,&f) || Sparse_factor_solve(f,b,x)) bad = 1;
                else for (int i = 0; i < n; i++) if (!isfinite(x[i])) bad = 1;
            }
            Sparse_factor_free(&f); free(rows); free(cols); free(vals); free(b); free(x);
        }
        double took = sp_now()-started;
        if (pass) parallel = took; else serial = took/(double)(systems < threads ? systems : threads);
    }
    fprintf(stderr, "sparse benchmark: side %d (+0..12), one system alone %.3f s; %d systems on %d threads %.3f s wall "
            "(%.1f systems' worth of serial time per wall second)%s\n", side, serial, systems, threads, parallel,
            parallel > 0 ? serial*(double)systems/parallel : 0.0, bad ? "; FAILED" : "");
    return bad ? -1 : 0;
}

/* (2026-11-19, lqa24) A SLIM-like system for the ordering tests: side x side vertices of a triangulated grid, (u, v) per
 * vertex, the two coupled and each coupled with every neighbour's two (right, up, up-right: the 2 x 2 blocks of a 2-D
 * map's normal equations), SPD by diagonal dominance.  CCS lower triangle, the diagonal first in each column (malloc'd).
 * Returns n, or -1. */
static int sp_grid2_ccs(int side, int **cp_out, int **ri_out, double **va_out)
{
    const long long nvert = (long long)side * side, n = 2 * nvert;
    if (side < 2 || n > 200000000LL) return -1;   /* (8 n nonzeros at most, int column pointers) */
    int *cp = (int *)malloc(((size_t)n + 1) * sizeof(int)), *ri = (int *)malloc((size_t)n * 8 * sizeof(int));
    double *va = (double *)malloc((size_t)n * 8 * sizeof(double));
    if (!cp || !ri || !va) { free(cp); free(ri); free(va); return -1; }
    long long nz = 0;
    for (long long v = 0; v < nvert; v++) {
        int x = (int)(v % side), y = (int)(v / side);
        long long nb[3]; int k = 0;
        if (x + 1 < side) nb[k++] = v + 1;
        if (y + 1 < side) nb[k++] = v + side;
        if (x + 1 < side && y + 1 < side) nb[k++] = v + side + 1;
        for (int a = 0; a < 2; a++) {
            long long c = 2 * v + a;
            cp[c] = (int)nz;
            ri[nz] = (int)c; va[nz++] = 12.0 + 0.001 * (double)(c % 7);
            if (a == 0) { ri[nz] = (int)(c + 1); va[nz++] = 0.3; }
            for (int q = 0; q < k; q++)
                for (int bb = 0; bb < 2; bb++) { ri[nz] = (int)(2 * nb[q] + bb); va[nz++] = bb == a ? -1.0 : -0.25; }
        }
    }
    cp[n] = (int)nz;
    *cp_out = cp; *ri_out = ri; *va_out = va;
    return (int)n;
}

static double sp_ccs_residual(int n, const int *cp, const int *ri, const double *va, const double *x, const double *b)
{
    double *r = (double *)calloc((size_t)n, sizeof(double)), worst = 0, bmax = 0;
    if (!r) return INFINITY;
    for (int j = 0; j < n; j++)
        for (int p = cp[j]; p < cp[j + 1]; p++) {
            int i = ri[p];
            r[i] += va[p] * x[j];
            if (i != j) r[j] += va[p] * x[i];
        }
    for (int i = 0; i < n; i++) { worst = fmax(worst, fabs(r[i] - b[i])); bmax = fmax(bmax, fabs(b[i])); }
    free(r);
    return bmax > 0 ? worst / bmax : worst;
}

#if SPARSE_ORDER_ND
/* (lqa25) Eight grid systems ordered one by one, then twice all at once on eight threads: every concurrent ordering is
 * the serial one bit for bit (GKlib's generator per thread), and afterwards the process's SIGABRT / SIGTERM handlers are
 * the ones it had.  Writes the line's tail into msg. */
static int sp_nd_concurrent_selftest(char *msg, size_t cap)
{
    enum { K = 8 };
    static const int sides[K] = {64, 80, 72, 96, 64, 88, 76, 70};
    taucs_ccs_matrix *A[K] = {0};
    int *ref[K] = {0}, *got[K] = {0}, *inv[K] = {0}, nk[K] = {0}, bad = 0, fail = 0, same_handlers = 0;
    for (int k = 0; k < K && !bad; k++) {
        int *cp = NULL, *ri = NULL; double *va = NULL;
        int n = sp_grid2_ccs(sides[k], &cp, &ri, &va);
        if (n < 0) { bad = 1; break; }
        nk[k] = n;
        A[k] = sp_ccs_create(n, cp[n]);
        ref[k] = (int *)malloc((size_t)n * sizeof(int)); got[k] = (int *)malloc((size_t)n * sizeof(int));
        inv[k] = (int *)malloc((size_t)n * sizeof(int));
        if (!A[k] || !ref[k] || !got[k] || !inv[k]) bad = 1;
        else {
            memcpy(A[k]->colptr, cp, ((size_t)n + 1) * sizeof(int)); memcpy(A[k]->rowind, ri, (size_t)cp[n] * sizeof(int));
            memcpy(A[k]->values.d, va, (size_t)cp[n] * sizeof(double));
            bad = sp_order_nd(A[k], ref[k], inv[k]) != 0;
        }
        free(cp); free(ri); free(va);
    }
    void (*abrt0)(int) = signal(SIGABRT, SIG_DFL); signal(SIGABRT, abrt0);
    void (*term0)(int) = signal(SIGTERM, SIG_DFL); signal(SIGTERM, term0);
    for (int rep = 0; rep < 2 && !bad; rep++) {
        int t;   /* (OpenMP 2.0: the loop variable declared outside the loop) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(K) reduction(|:fail)
#endif
        for (t = 0; t < K; t++) {
            int *iv = (int *)malloc((size_t)nk[t] * sizeof(int));
            fail |= !iv || sp_order_nd(A[t], got[t], iv) != 0 || memcmp(got[t], ref[t], (size_t)nk[t] * sizeof(int)) != 0;
            free(iv);
        }
    }
    void (*abrt1)(int) = signal(SIGABRT, SIG_DFL); signal(SIGABRT, abrt1);
    void (*term1)(int) = signal(SIGTERM, SIG_DFL); signal(SIGTERM, term1);
    same_handlers = abrt1 == abrt0 && term1 == term0 && sp_metis_active == 0;
    bad |= fail || !same_handlers;
    snprintf(msg, cap, "(lqa25) eight systems ordered at once on eight threads, twice, give the serial orderings bit for bit %s, "
             "the process's SIGABRT / SIGTERM handlers its own afterwards %s", fail ? "FAIL" : "ok", same_handlers ? "ok" : "FAIL");
    for (int k = 0; k < K; k++) { if (A[k]) sp_ccs_free(A[k]); free(ref[k]); free(got[k]); free(inv[k]); }
    return bad ? -1 : 0;
}

/* (lqa24) nested dissection on a 1,800-unknown grid system (the threshold lowered): METIS orders it (through the block
 * graph), the solution satisfies the system and agrees with AMD's, and a second ordering gives the same bits. */
static int sp_nd_selftest(void)
{
    int *cp = NULL, *ri = NULL; double *va = NULL;
    int n = sp_grid2_ccs(30, &cp, &ri, &va), bad = n < 0;
    double *b = NULL, *x1 = NULL, *x2 = NULL, *xa = NULL, res = INFINITY, diff = INFINITY;
    int keep = sp_nd_min; unsigned long before = sp_nd_orders, orders = 0;
    if (!bad) {
        b = (double *)malloc((size_t)n * sizeof(double)); x1 = (double *)malloc((size_t)n * sizeof(double));
        x2 = (double *)malloc((size_t)n * sizeof(double)); xa = (double *)malloc((size_t)n * sizeof(double));
        bad = !b || !x1 || !x2 || !xa;
    }
    if (!bad) {
        for (int i = 0; i < n; i++) b[i] = (double)(i % 17) - 8.0;
        SparseFactor_T f = NULL;
        sp_nd_min = 100;
        bad |= Sparse_factor_spd_ccs(n, cp, ri, va, &f) || Sparse_factor_solve(f, b, x1); Sparse_factor_free(&f);
        bad |= Sparse_factor_spd_ccs(n, cp, ri, va, &f) || Sparse_factor_solve(f, b, x2); Sparse_factor_free(&f);
        orders = sp_nd_orders - before;
        sp_nd_min = 2000000000;
        bad |= Sparse_factor_spd_ccs(n, cp, ri, va, &f) || Sparse_factor_solve(f, b, xa); Sparse_factor_free(&f);
        sp_nd_min = keep;
        if (!bad) {
            res = sp_ccs_residual(n, cp, ri, va, x1, b);
            double xm = 0; diff = 0;
            for (int i = 0; i < n; i++) { diff = fmax(diff, fabs(x1[i] - xa[i])); xm = fmax(xm, fabs(xa[i])); }
            diff = xm > 0 ? diff / xm : diff;
            bad = orders != 2 || !(res < 1e-12) || !(diff < 1e-12) || memcmp(x1, x2, (size_t)n * sizeof(double)) != 0;
        }
    }
    sp_nd_min = keep;
    char conc[512];
    bad |= sp_nd_concurrent_selftest(conc, sizeof conc) != 0;
    fprintf(stderr, "  sparse nested-dissection ordering (2026-11-19, lqa24): METIS ordered a %d-unknown grid system %lu time(s), the "
            "solution's residual %.1e, within %.1e of AMD's, the same bits twice; %s: %s\n", n, orders, res, diff, conc, bad ? "FAIL" : "ok");
    free(cp); free(ri); free(va); free(b); free(x1); free(x2); free(xa);
    return bad ? -1 : 0;
}
#endif

/* (lqa24) The orderings on one SLIM-like system of 2 side^2 unknowns: per ordering, the ordering alone, the first
 * factorization (ordering, symbolic and numeric), the mean of two refactorizations, a solve; and the two solutions'
 * agreement.  Single-threaded, as a group solve runs.  0 ok. */
int Sparse_order_benchmark(int side)
{
    int *cp = NULL, *ri = NULL; double *va = NULL;
    int n = sp_grid2_ccs(side, &cp, &ri, &va);
    if (n < 0) return -1;
    double *b = (double *)malloc((size_t)n * sizeof(double)), *x[2] = {NULL, NULL}, t[2][4] = {{0}};
    int bad = !b, modes = 1;
#if SPARSE_ORDER_ND
    int keep = sp_nd_min; modes = 2;
#endif
    for (int i = 0; i < n && b; i++) b[i] = sin(0.001 * (double)i) + (double)(i % 5) - 2.0;
    for (int mode = 0; mode < modes && !bad; mode++) {
#if SPARSE_ORDER_ND
        sp_nd_min = mode ? 1 : 2000000000;
#endif
        x[mode] = (double *)malloc((size_t)n * sizeof(double));
        if (!x[mode]) { bad = 1; break; }
        taucs_ccs_matrix *A = sp_ccs_create(n, cp[n]);
        int *perm = NULL, *invperm = NULL;
        if (!A) { bad = 1; break; }
        memcpy(A->colptr, cp, ((size_t)n + 1) * sizeof(int)); memcpy(A->rowind, ri, (size_t)cp[n] * sizeof(int));
        memcpy(A->values.d, va, (size_t)cp[n] * sizeof(double));
        double t0 = sp_now();
        if (sp_order(A, SPARSE_ORDER_AMD, &perm, &invperm, NULL)) bad = 1;
        t[mode][0] = sp_now() - t0;
        taucs_free_stub(perm); taucs_free_stub(invperm); sp_ccs_free(A);
        SparseFactor_T f = NULL;
        t0 = sp_now();
        if (!bad && Sparse_factor_spd_ccs(n, cp, ri, va, &f)) bad = 1;
        t[mode][1] = sp_now() - t0;
        t0 = sp_now();
        for (int r = 0; r < 2 && !bad; r++) if (Sparse_factor_refactor_ccs(f, va)) bad = 1;
        t[mode][2] = (sp_now() - t0) / 2;
        t0 = sp_now();
        if (!bad && Sparse_factor_solve(f, b, x[mode])) bad = 1;
        t[mode][3] = sp_now() - t0;
        Sparse_factor_free(&f);
    }
#if SPARSE_ORDER_ND
    sp_nd_min = keep;
#endif
    double diff = 0, xm = 0, res = INFINITY;
    if (!bad && modes == 2) {
        for (int i = 0; i < n; i++) { diff = fmax(diff, fabs(x[0][i] - x[1][i])); xm = fmax(xm, fabs(x[0][i])); }
        diff = xm > 0 ? diff / xm : diff;
        res = sp_ccs_residual(n, cp, ri, va, x[1], b);
    }
    fprintf(stderr, "sparse ordering benchmark: side %d, %d unknowns, %d nonzeros\n", side, n, cp[n]);
    fprintf(stderr, "  AMD:                order %.2f s, first factor %.2f s, refactor %.2f s, solve %.3f s\n", t[0][0], t[0][1], t[0][2], t[0][3]);
    if (modes == 2)
        fprintf(stderr, "  nested dissection:  order %.2f s, first factor %.2f s, refactor %.2f s, solve %.3f s; refactor %.2fx faster; "
                "solutions agree to %.1e, residual %.1e\n", t[1][0], t[1][1], t[1][2], t[1][3], t[1][2] > 0 ? t[0][2] / t[1][2] : 0.0, diff, res);
    else
        fprintf(stderr, "  nested dissection: not built (SPARSE_ORDER_ND 0)\n");
    fprintf(stderr, "%s\n", bad ? "sparse ordering benchmark: FAILED" : "sparse ordering benchmark: ok");
    free(cp); free(ri); free(va); free(b); free(x[0]); free(x[1]);
    return bad ? -1 : 0;
}
