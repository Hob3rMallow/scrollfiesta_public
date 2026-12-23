/*
 * ves_blas.c -- dgemm_ and dtrsm_ for TAUCS in sheet_assemble, bit-identical to
 * the thread-safe f2c reference BLAS in deps/clapack/TS (which they replace in
 * the link; that reference is compiled in below under ves_ref_* names).
 *
 * Why: in the bottom-up's leaf phases (chart flattening factors and solves its
 * systems with TAUCS), dgemm_ + dtrsm_ were 27-45% of the busy samples of a
 * dragon run (2026-10-05 profile, VES_PROF_OUT).  The f2c reference does one
 * multiply and one add per element in a fixed order with Fortran index
 * arithmetic, re-parses its character flags with lsame_ on every call (TAUCS
 * calls the solves one right-hand side at a time), and never uses more than one
 * double per instruction.
 *
 * Exactness: every output element receives the same floating-point operations,
 * in the same order, as in the reference (separate multiply and add/subtract,
 * no FMA: the project compiles for SSE2 with /fp:precise), including the
 * reference's skips of zero multipliers and its alpha/beta special cases.  Only
 * the order in which INDEPENDENT elements are processed changes (two per SSE2
 * register, several columns or dot products interleaved).  Anything not in a
 * fast path -- invalid arguments (xerbla), alpha == 0, the flag combinations
 * TAUCS does not use -- goes to the reference itself.  VesBlas_selftest compares
 * both bitwise on random and edge-case inputs.
 */
/* system headers before f2c.h: it defines abs/min/max as macros */
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define VES_SSE2 1
#include <emmintrin.h>
#else
#define VES_SSE2 0   /* aarch64 etc.: the scalar paths below, bitwise the SSE2 ones */
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ves_blas.h"

/* MSVC <stdlib.h> defines min/max in C; f2c.h defines its own */
#undef min
#undef max
#ifndef NO_BLAS_WRAP
#define NO_BLAS_WRAP
#endif
#include "f2c.h"

/* ---- the reference, renamed ---- */
#define dgemm_ ves_ref_dgemm_
#include "../../deps/clapack/TS/dgemm.c"
#undef dgemm_
#define dtrsm_ ves_ref_dtrsm_
#include "../../deps/clapack/TS/dtrsm.c"
#undef dtrsm_
#define dsyrk_ ves_ref_dsyrk_
#include "../../deps/clapack/TS/dsyrk.c"
#undef dsyrk_

/* f2c.h defines min/max/abs macros; the code below does not use them. */

static int vb_is_n(char c) { return c == 'N' || c == 'n'; }
static int vb_is_t(char c) { return c == 'T' || c == 't' || c == 'C' || c == 'c'; }

/* c[i] = c[i] + t * a[i], i < m (the reference's  c += temp * a) */
static void vb_axpy(integer m, double t, const double *a, double *c)
{
    integer i = 0;
#if VES_SSE2
    const __m128d tv = _mm_set1_pd(t);
    for (; i + 4 <= m; i += 4) {
        __m128d c0 = _mm_loadu_pd(c + i), c1 = _mm_loadu_pd(c + i + 2);
        __m128d a0 = _mm_loadu_pd(a + i), a1 = _mm_loadu_pd(a + i + 2);
        _mm_storeu_pd(c + i, _mm_add_pd(c0, _mm_mul_pd(tv, a0)));
        _mm_storeu_pd(c + i + 2, _mm_add_pd(c1, _mm_mul_pd(tv, a1)));
    }
#endif
    for (; i < m; i++) c[i] += t * a[i];
}

/* c[i] = c[i] - t * a[i] (the reference's  b -= b(k) * a  and  b -= temp * b) */
static void vb_axmy(integer m, double t, const double *a, double *c)
{
    integer i = 0;
#if VES_SSE2
    const __m128d tv = _mm_set1_pd(t);
    for (; i + 4 <= m; i += 4) {
        __m128d c0 = _mm_loadu_pd(c + i), c1 = _mm_loadu_pd(c + i + 2);
        __m128d a0 = _mm_loadu_pd(a + i), a1 = _mm_loadu_pd(a + i + 2);
        _mm_storeu_pd(c + i, _mm_sub_pd(c0, _mm_mul_pd(tv, a0)));
        _mm_storeu_pd(c + i + 2, _mm_sub_pd(c1, _mm_mul_pd(tv, a1)));
    }
#endif
    for (; i < m; i++) c[i] -= t * a[i];
}

/* c[i] = t * c[i] */
static void vb_scal(integer m, double t, double *c)
{
    integer i = 0;
#if VES_SSE2
    const __m128d tv = _mm_set1_pd(t);
    for (; i + 2 <= m; i += 2) _mm_storeu_pd(c + i, _mm_mul_pd(tv, _mm_loadu_pd(c + i)));
#endif
    for (; i < m; i++) c[i] = t * c[i];
}

static void vb_zero(integer m, double *c)
{
    for (integer i = 0; i < m; i++) c[i] = 0.;
}

/* ---- dgemm_ ---- */
int dgemm_(char *transa, char *transb, integer *m, integer *n, integer *k, doublereal *alpha, doublereal *a,
           integer *lda, doublereal *b, integer *ldb, doublereal *beta, doublereal *c__, integer *ldc)
{
    const int nota = vb_is_n(*transa), notb = vb_is_n(*transb);
    const integer M = *m, N = *n, K = *k, LDA = *lda, LDB = *ldb, LDC = *ldc;
    const integer nrowa = nota ? M : K, nrowb = notb ? K : N;
    /* argument errors, alpha == 0 and TT go to the reference (it reports through xerbla) */
    if ((!nota && !vb_is_t(*transa)) || (!notb && !vb_is_t(*transb)) || M < 0 || N < 0 || K < 0 ||
        LDA < (nrowa > 1 ? nrowa : 1) || LDB < (nrowb > 1 ? nrowb : 1) || LDC < (M > 1 ? M : 1) ||
        *alpha == 0. || (!nota && !notb))
        return ves_ref_dgemm_(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c__, ldc);
    if (M == 0 || N == 0 || (K == 0 && *beta == 1.))
        return 0;
    const double al = *alpha, be = *beta;
    if (nota) {
        /* NN and NT: per column j, beta, then for l in order the reference's skip-if-zero axpy */
        for (integer j = 0; j < N; j++) {
            double *cj = c__ + (size_t)j * (size_t)LDC;
            if (be == 0.) vb_zero(M, cj);
            else if (be != 1.) vb_scal(M, be, cj);
            for (integer l = 0; l < K; l++) {
                const double blj = notb ? b[(size_t)l + (size_t)j * (size_t)LDB] : b[(size_t)j + (size_t)l * (size_t)LDB];
                if (blj != 0.) vb_axpy(M, al * blj, a + (size_t)l * (size_t)LDA, cj);
            }
        }
        return 0;
    }
    /* TN: C(i,j) = alpha * (sum over l, in order, of A(l,i) * B(l,j)) [+ beta * C(i,j)] -- four
     * independent dot products at a time, each accumulated exactly as the reference's temp */
    for (integer j = 0; j < N; j++) {
        const double *bj = b + (size_t)j * (size_t)LDB;
        double *cj = c__ + (size_t)j * (size_t)LDC;
        integer i = 0;
#if VES_SSE2
        for (; i + 4 <= M; i += 4) {
            const double *a0 = a + (size_t)i * (size_t)LDA, *a1 = a0 + LDA, *a2 = a1 + LDA, *a3 = a2 + LDA;
            __m128d t01 = _mm_setzero_pd(), t23 = _mm_setzero_pd();
            for (integer l = 0; l < K; l++) {
                const __m128d bl = _mm_set1_pd(bj[l]);
                t01 = _mm_add_pd(t01, _mm_mul_pd(_mm_set_pd(a1[l], a0[l]), bl));
                t23 = _mm_add_pd(t23, _mm_mul_pd(_mm_set_pd(a3[l], a2[l]), bl));
            }
            double t[4];
            _mm_storeu_pd(t, t01);
            _mm_storeu_pd(t + 2, t23);
            for (int q = 0; q < 4; q++) {
                if (be == 0.) cj[i + q] = al * t[q];
                else cj[i + q] = al * t[q] + be * cj[i + q];
            }
        }
#endif
        for (; i < M; i++) {
            const double *ai = a + (size_t)i * (size_t)LDA;
            double temp = 0.;
            for (integer l = 0; l < K; l++) temp += ai[l] * bj[l];
            if (be == 0.) cj[i] = al * temp;
            else cj[i] = al * temp + be * cj[i];
        }
    }
    return 0;
}

/* ---- dtrsm_ ---- */
int dtrsm_(char *side, char *uplo, char *transa, char *diag, integer *m, integer *n, doublereal *alpha,
           doublereal *a, integer *lda, doublereal *b, integer *ldb)
{
    const int lside = (*side == 'L' || *side == 'l'), rside = (*side == 'R' || *side == 'r');
    const int lower = (*uplo == 'L' || *uplo == 'l');
    const int notr = vb_is_n(*transa), tr = vb_is_t(*transa);
    const int nounit = (*diag == 'N' || *diag == 'n'), unit = (*diag == 'U' || *diag == 'u');
    const integer M = *m, N = *n, LDA = *lda, LDB = *ldb;
    const integer nrowa = lside ? M : N;
    /* the three TAUCS cases with a valid argument list and alpha != 0; the rest -> reference */
    const int fast = (lside || rside) && lower && (notr || tr) && (nounit || unit) && M >= 0 && N >= 0 &&
                     LDA >= (nrowa > 1 ? nrowa : 1) && LDB >= (M > 1 ? M : 1) && *alpha != 0. &&
                     ((lside && notr) || (lside && tr) || (rside && tr));
    if (!fast)
        return ves_ref_dtrsm_(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
    if (M == 0 || N == 0)
        return 0;
    const double al = *alpha;
    if (lside && notr) {
        /* B := alpha * inv(L) * B, column by column: the reference's forward substitution */
        for (integer j = 0; j < N; j++) {
            double *bj = b + (size_t)j * (size_t)LDB;
            if (al != 1.) vb_scal(M, al, bj);
            for (integer k = 0; k < M; k++) {
                if (bj[k] != 0.) {
                    const double *ak = a + (size_t)k * (size_t)LDA;
                    if (nounit) bj[k] /= ak[k];
                    vb_axmy(M - k - 1, bj[k], ak + k + 1, bj + k + 1);
                }
            }
        }
        return 0;
    }
    if (lside && tr) {
        /* B := alpha * inv(L') * B: the reference's backward dot products (inherently sequential) */
        for (integer j = 0; j < N; j++) {
            double *bj = b + (size_t)j * (size_t)LDB;
            for (integer i = M - 1; i >= 0; i--) {
                const double *ai = a + (size_t)i * (size_t)LDA;
                double temp = al * bj[i];
                for (integer k = i + 1; k < M; k++) temp -= ai[k] * bj[k];
                if (nounit) temp /= ai[i];
                bj[i] = temp;
            }
        }
        return 0;
    }
    /* rside && tr: B := alpha * B * inv(L'), the reference's column sweep */
    for (integer k = 0; k < N; k++) {
        double *bk = b + (size_t)k * (size_t)LDB;
        const double *ak = a + (size_t)k * (size_t)LDA;
        if (nounit) vb_scal(M, 1. / ak[k], bk);
        for (integer j = k + 1; j < N; j++) {
            if (ak[j] != 0.) vb_axmy(M, ak[j], bk, b + (size_t)j * (size_t)LDB);
        }
        if (al != 1.) vb_scal(M, al, bk);
    }
    return 0;
}

/* ---- dsyrk_ (TAUCS: herk "Lower","No Conjugate" in the supernodal update) ---- */
int dsyrk_(char *uplo, char *trans, integer *n, integer *k, doublereal *alpha, doublereal *a, integer *lda,
           doublereal *beta, doublereal *c__, integer *ldc)
{
    const int up = (*uplo == 'U' || *uplo == 'u'), lo = (*uplo == 'L' || *uplo == 'l');
    const integer N = *n, K = *k, LDA = *lda, LDC = *ldc;
    /* trans 'N' with valid arguments and alpha != 0; everything else -> reference */
    if (!(up || lo) || !vb_is_n(*trans) || N < 0 || K < 0 || LDA < (N > 1 ? N : 1) || LDC < (N > 1 ? N : 1) ||
        *alpha == 0.)
        return ves_ref_dsyrk_(uplo, trans, n, k, alpha, a, lda, beta, c__, ldc);
    if (N == 0 || (K == 0 && *beta == 1.))
        return 0;
    const double al = *alpha, be = *beta;
    for (integer j = 0; j < N; j++) {
        double *cj = c__ + (size_t)j * (size_t)LDC;
        const integer i0 = up ? 0 : j, cnt = up ? j + 1 : N - j;     /* rows the reference touches */
        if (be == 0.) vb_zero(cnt, cj + i0);
        else if (be != 1.) vb_scal(cnt, be, cj + i0);
        for (integer l = 0; l < K; l++) {
            const double *al_col = a + (size_t)l * (size_t)LDA;
            if (al_col[j] != 0.) vb_axpy(cnt, al * al_col[j], al_col + i0, cj + i0);
        }
    }
    return 0;
}

/* ---- selftest: bitwise against the reference ---- */
static unsigned long long vb_st_s = 0x9E3779B97F4A7C15ull;
static double vb_st_rnd(void)
{
    vb_st_s ^= vb_st_s << 13; vb_st_s ^= vb_st_s >> 7; vb_st_s ^= vb_st_s << 17;
    const unsigned r = (unsigned)(vb_st_s >> 32) & 63u;
    if (r == 0) return 0.0;                  /* exact zeros: the skip branches */
    if (r == 1) return -0.0;
    return (double)(vb_st_s >> 11) / 9007199254740992.0 * 2.0 - 1.0;
}

int VesBlas_selftest(void)
{
    int fails = 0, cases = 0;
    static char *tr[3] = { "N", "T", "C" };
    static const double alphas[5] = { 1.0, -1.0, 0.5, 0.0, 3.0 }, betas[5] = { 0.0, 1.0, -0.25, 2.0, -0.0 };
    for (int it = 0; it < 3000 && fails < 5; it++) {
        integer m = (integer)(vb_st_s % 41), n = (it % 3 == 0) ? 1 : (integer)((vb_st_s >> 7) % 23);
        integer k = (integer)((vb_st_s >> 15) % 37);
        vb_st_rnd();
        char *ta = tr[it % 3], *tb = tr[(it / 3) % 3];
        integer lda = (vb_is_n(*ta) ? m : k) + (integer)(it % 3), ldb = (vb_is_n(*tb) ? k : n) + 1, ldc = m + 2;
        if (lda < 1) lda = 1;
        if (ldb < 1) ldb = 1;
        double al = alphas[it % 5], be = betas[(it / 5) % 5];
        size_t na = (size_t)lda * (size_t)((vb_is_n(*ta) ? k : m) + 1), nb = (size_t)ldb * (size_t)((vb_is_n(*tb) ? n : k) + 1);
        size_t nc = (size_t)ldc * (size_t)(n + 1);
        double *A = malloc(na * sizeof(double)), *B = malloc(nb * sizeof(double));
        double *C1 = malloc(nc * sizeof(double)), *C2 = malloc(nc * sizeof(double));
        if (!A || !B || !C1 || !C2) { free(A); free(B); free(C1); free(C2); return 1; }
        for (size_t i = 0; i < na; i++) A[i] = vb_st_rnd();
        for (size_t i = 0; i < nb; i++) B[i] = vb_st_rnd();
        if (it % 97 == 5 && na > 3) { A[1] = NAN; A[2] = INFINITY; }
        for (size_t i = 0; i < nc; i++) C1[i] = C2[i] = vb_st_rnd();
        dgemm_(ta, tb, &m, &n, &k, &al, A, &lda, B, &ldb, &be, C1, &ldc);
        ves_ref_dgemm_(ta, tb, &m, &n, &k, &al, A, &lda, B, &ldb, &be, C2, &ldc);
        cases++;
        if (memcmp(C1, C2, nc * sizeof(double)) != 0) {
            fprintf(stderr, "VesBlas_selftest FAIL: dgemm %s%s m%d n%d k%d alpha %g beta %g\n", ta, tb, (int)m,
                    (int)n, (int)k, al, be);
            fails++;
        }
        free(A); free(B); free(C1); free(C2);
    }
    static char *sides[2] = { "L", "R" }, *uplos[2] = { "L", "U" };
    for (int it = 0; it < 3000 && fails < 5; it++) {
        vb_st_rnd();
        char *sd = sides[it % 2], *ul = uplos[(it / 2) % 2], *ta = tr[(it / 4) % 3], *dg = ((it / 12) % 2) ? "U" : "N";
        integer m = (integer)(vb_st_s % 33), n = (it % 4 == 0) ? 1 : (integer)((vb_st_s >> 9) % 19);
        integer ka = (*sd == 'L') ? m : n, lda = ka + 1, ldb = m + 1;
        double al = alphas[it % 5];
        double *A = malloc((size_t)lda * (size_t)(ka + 1) * sizeof(double));
        double *B1 = malloc((size_t)ldb * (size_t)(n + 1) * sizeof(double)), *B2 = malloc((size_t)ldb * (size_t)(n + 1) * sizeof(double));
        if (!A || !B1 || !B2) { free(A); free(B1); free(B2); return 1; }
        for (integer i = 0; i < lda * (ka + 1); i++) A[i] = vb_st_rnd();
        for (integer i = 0; i < ka; i++) A[i + i * lda] = 2.0 + vb_st_rnd();
        for (integer i = 0; i < ldb * (n + 1); i++) B1[i] = B2[i] = vb_st_rnd();
        dtrsm_(sd, ul, ta, dg, &m, &n, &al, A, &lda, B1, &ldb);
        ves_ref_dtrsm_(sd, ul, ta, dg, &m, &n, &al, A, &lda, B2, &ldb);
        cases++;
        if (memcmp(B1, B2, (size_t)ldb * (size_t)(n + 1) * sizeof(double)) != 0) {
            fprintf(stderr, "VesBlas_selftest FAIL: dtrsm %s%s%s%s m%d n%d alpha %g\n", sd, ul, ta, dg, (int)m, (int)n, al);
            fails++;
        }
        free(A); free(B1); free(B2);
    }
    static char *uplos2[2] = { "L", "U" };
    for (int it = 0; it < 2000 && fails < 5; it++) {
        vb_st_rnd();
        char *ul = uplos2[it % 2], *ta = tr[(it / 2) % 3];
        integer n = (integer)(vb_st_s % 37), k = (integer)((vb_st_s >> 11) % 29);
        integer lda = (vb_is_n(*ta) ? n : k) + (integer)(it % 2), ldc = n + 1;
        if (lda < 1) lda = 1;
        double al = alphas[it % 5], be = betas[(it / 5) % 5];
        size_t na = (size_t)lda * (size_t)((vb_is_n(*ta) ? k : n) + 1), nc = (size_t)ldc * (size_t)(n + 1);
        double *A = malloc(na * sizeof(double)), *C1 = malloc(nc * sizeof(double)), *C2 = malloc(nc * sizeof(double));
        if (!A || !C1 || !C2) { free(A); free(C1); free(C2); return 1; }
        for (size_t i = 0; i < na; i++) A[i] = vb_st_rnd();
        for (size_t i = 0; i < nc; i++) C1[i] = C2[i] = vb_st_rnd();
        dsyrk_(ul, ta, &n, &k, &al, A, &lda, &be, C1, &ldc);
        ves_ref_dsyrk_(ul, ta, &n, &k, &al, A, &lda, &be, C2, &ldc);
        cases++;
        if (memcmp(C1, C2, nc * sizeof(double)) != 0) {
            fprintf(stderr, "VesBlas_selftest FAIL: dsyrk %s%s n%d k%d alpha %g beta %g\n", ul, ta, (int)n, (int)k, al, be);
            fails++;
        }
        free(A); free(C1); free(C2);
    }
    fprintf(stderr, "VesBlas_selftest: %s (%d dgemm/dtrsm/dsyrk cases bitwise == the f2c reference, incl. zero "
            "skips, signed zeros, NaN/Inf, all flag combinations)\n", fails ? "FAIL" : "OK", cases);
    return fails ? 1 : 0;
}
