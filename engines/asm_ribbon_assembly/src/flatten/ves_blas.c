/*
 * ves_blas.c -- dgemm_, dtrsm_, dsyrk_ and (2026-10-28) dgemv_ for TAUCS in
 * sheet_assemble, bit-identical to the thread-safe f2c reference BLAS in
 * deps/clapack/TS (which they replace in the link; that reference is compiled in
 * below under ves_ref_* names).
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
 * no FMA: the project compiles with /fp:precise or -ffp-contract=off), including the
 * reference's skips of zero multipliers and its alpha/beta special cases.  Only
 * the order in which INDEPENDENT elements are processed changes (two per SIMD
 * register, several columns or dot products interleaved).  Anything not in a
 * fast path -- invalid arguments (xerbla), alpha == 0, the flag combinations
 * TAUCS does not use -- goes to the reference itself.  VesBlas_selftest compares
 * both bitwise on random and edge-case inputs.
 */
/* system headers before f2c.h: it defines abs/min/max as macros */
#include "ves_blas_simd.h"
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
#define dgemv_ ves_ref_dgemv_
#include "../../deps/clapack/TS/dgemv.c"
#undef dgemv_

/* f2c.h defines min/max/abs macros; the code below does not use them. */

static int vb_is_n(char c) { return c == 'N' || c == 'n'; }
static int vb_is_t(char c) { return c == 'T' || c == 't' || c == 'C' || c == 'c'; }

/* c[i] = c[i] + t * a[i], i < m (the reference's  c += temp * a) */
static void vb_axpy(integer m, double t, const double *a, double *c)
{
    integer i = 0;
#if VES_BLAS_SIMD2
    const VbDouble2 tv = vb_splat2(t);
    for (; i + 4 <= m; i += 4) {
        VbDouble2 c0 = vb_load2(c + i), c1 = vb_load2(c + i + 2);
        VbDouble2 a0 = vb_load2(a + i), a1 = vb_load2(a + i + 2);
        vb_store2(c + i, vb_add2(c0, vb_mul2(tv, a0)));
        vb_store2(c + i + 2, vb_add2(c1, vb_mul2(tv, a1)));
    }
#endif
    for (; i < m; i++) c[i] += t * a[i];
}

/* c[i] = c[i] - t * a[i] (the reference's  b -= b(k) * a  and  b -= temp * b) */
static void vb_axmy(integer m, double t, const double *a, double *c)
{
    integer i = 0;
#if VES_BLAS_SIMD2
    const VbDouble2 tv = vb_splat2(t);
    for (; i + 4 <= m; i += 4) {
        VbDouble2 c0 = vb_load2(c + i), c1 = vb_load2(c + i + 2);
        VbDouble2 a0 = vb_load2(a + i), a1 = vb_load2(a + i + 2);
        vb_store2(c + i, vb_sub2(c0, vb_mul2(tv, a0)));
        vb_store2(c + i + 2, vb_sub2(c1, vb_mul2(tv, a1)));
    }
#endif
    for (; i < m; i++) c[i] -= t * a[i];
}

/* c[i] = t * c[i] */
static void vb_scal(integer m, double t, double *c)
{
    integer i = 0;
#if VES_BLAS_SIMD2
    const VbDouble2 tv = vb_splat2(t);
    for (; i + 2 <= m; i += 2) vb_store2(c + i, vb_mul2(tv, vb_load2(c + i)));
#endif
    for (; i < m; i++) c[i] = t * c[i];
}

static void vb_zero(integer m, double *c)
{
    for (integer i = 0; i < m; i++) c[i] = 0.;
}

#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
/* Double precision, exact k order. Read the existing output once for
 * four consecutive nonzero terms. A zero multiplier does not read its
 * input vector, even when a later term in the same block is nonzero.
 * Only used for long columns under the private group solver tests. */
#if VES_BLAS_SIMD2
static void atlas_add_four(integer m, double *out, const double *p0, double t0,
                            const double *p1, double t1, const double *p2, double t2,
                            const double *p3, double t3)
{
    const VbDouble2 w0=vb_splat2(t0), w1=vb_splat2(t1), w2=vb_splat2(t2), w3=vb_splat2(t3);
    integer row=0;
    for (;row+8<=m;row+=8) {
        VbDouble2 r0=vb_load2(out+row), r1=vb_load2(out+row+2);
        VbDouble2 r2=vb_load2(out+row+4), r3=vb_load2(out+row+6);
#define ATLAS_APPLY_COLUMN(a,w) do { \
        r0=vb_add2(r0,vb_mul2((w),vb_load2((a)+row))); \
        r1=vb_add2(r1,vb_mul2((w),vb_load2((a)+row+2))); \
        r2=vb_add2(r2,vb_mul2((w),vb_load2((a)+row+4))); \
        r3=vb_add2(r3,vb_mul2((w),vb_load2((a)+row+6))); \
    } while(0)
        ATLAS_APPLY_COLUMN(p0,w0);
        ATLAS_APPLY_COLUMN(p1,w1);
        ATLAS_APPLY_COLUMN(p2,w2);
        ATLAS_APPLY_COLUMN(p3,w3);
#undef ATLAS_APPLY_COLUMN
        vb_store2(out+row,r0);
        vb_store2(out+row+2,r1);
        vb_store2(out+row+4,r2);
        vb_store2(out+row+6,r3);
    }
    for (;row<m;row++) {
        double s=out[row];
        s+=t0*p0[row]; s+=t1*p1[row];
        s+=t2*p2[row]; s+=t3*p3[row];
        out[row]=s;
    }
}

static void atlas_col_stream(integer m, integer k, const double *a, integer lda,
                             const double *coef, integer stride, double al, double *out)
{
    const double *v[4];
    double t[4];
    unsigned n=0;
    for (integer j=0;j<k;j++) {
        double s=coef[(size_t)j*stride];
        if (s==0.) continue;
        t[n]=al*s;
        v[n++]=a+(size_t)j*lda;
        if (n==4) {
            atlas_add_four(m,out,v[0],t[0],v[1],t[1],v[2],t[2],v[3],t[3]);
            n=0;
        }
    }
    for (unsigned j=0;j<n;j++)
        vb_axpy(m,t[j],v[j],out);
}
#endif

#if VES_BLAS_SIMD2
static void atlas_sub_four(integer m, double *out, const double *p0, double t0,
                            const double *p1, double t1, const double *p2, double t2,
                            const double *p3, double t3)
{
    const VbDouble2 w0=vb_splat2(t0), w1=vb_splat2(t1), w2=vb_splat2(t2), w3=vb_splat2(t3);
    integer row=0;
    for (;row+8<=m;row+=8) {
        VbDouble2 r0=vb_load2(out+row), r1=vb_load2(out+row+2);
        VbDouble2 r2=vb_load2(out+row+4), r3=vb_load2(out+row+6);
#define ATLAS_APPLY_COLUMN(a,w) do { \
        r0=vb_sub2(r0,vb_mul2((w),vb_load2((a)+row))); \
        r1=vb_sub2(r1,vb_mul2((w),vb_load2((a)+row+2))); \
        r2=vb_sub2(r2,vb_mul2((w),vb_load2((a)+row+4))); \
        r3=vb_sub2(r3,vb_mul2((w),vb_load2((a)+row+6))); \
    } while(0)
        ATLAS_APPLY_COLUMN(p0,w0);
        ATLAS_APPLY_COLUMN(p1,w1);
        ATLAS_APPLY_COLUMN(p2,w2);
        ATLAS_APPLY_COLUMN(p3,w3);
#undef ATLAS_APPLY_COLUMN
        vb_store2(out+row,r0);
        vb_store2(out+row+2,r1);
        vb_store2(out+row+4,r2);
        vb_store2(out+row+6,r3);
    }
    for (;row<m;row++) {
        double s=out[row];
        s-=t0*p0[row]; s-=t1*p1[row];
        s-=t2*p2[row]; s-=t3*p3[row];
        out[row]=s;
    }
}

#endif
/* Solve B L^T = R. The k-th solved column may change R[:,j] only after
 * every lower-numbered column has contributed. All columns j at or beyond
 * the end of the current tile use the same four predecessors. */
#if VES_BLAS_SIMD2
static void atlas_right_tile(integer m, integer n, const double *a, integer lda,
                             int nounit, double *b, integer ldb)
{
    integer start=0;
    while (start<n) {
        integer end=n-start<4?n:start+4;
        for (integer k=start;k<end;k++) {
            const double *ak=a+(size_t)k*lda;
            double *bk=b+(size_t)k*ldb;
            if (nounit) vb_scal(m,1./ak[k],bk);
            for (integer j=k+1;j<end;j++)
                if (ak[j]!=0.) vb_axmy(m,ak[j],bk,b+(size_t)j*ldb);
        }
        if (end==n) break;
        const double *ak=a+(size_t)start*lda, *bk=b+(size_t)start*ldb;
        for (integer j=end;j<n;j++) {
            double *dst=b+(size_t)j*ldb;
            const double *c=ak+j;
            if (c[0]!=0. && c[lda]!=0. && c[2*(size_t)lda]!=0. && c[3*(size_t)lda]!=0.) {
                atlas_sub_four(m,dst,bk,c[0],bk+ldb,c[lda],bk+2*(size_t)ldb,
                               c[2*(size_t)lda],bk+3*(size_t)ldb,c[3*(size_t)lda]);
            } else {
                for (integer l=0;l<4;l++) {
                    double t=c[(size_t)l*lda];
                    if (t!=0.) vb_axmy(m,t,bk+(size_t)l*ldb,dst);
                }
            }
        }
        start=end;
    }
}

#endif
#endif

/* (2026-10-28, vesuvius-c-22) c[r] (r < m) += the sum over l < K, in order, of (al * s_l) * A[l lda + r], s_l = coef[l cs],
 * a zero s_l skipped: the reference's column update  if (s != 0) { temp = al * s; c += temp * a }  for every term, with
 * c kept in registers over all the terms, 8 rows at a time (the reference and vb_axpy reload and store c for each term:
 * dsyrk_'s vb_axpy was 19% of the PHerc0211 32^3 round-1 SOLID pass's thread samples, 2026-10-28).  Each c[r] receives
 * the same multiplies and adds in the same order. */
static void vb_col_axpys(integer m, integer K, const double *A, integer lda, const double *coef, integer cs, double al, double *c)
{
    integer r = 0;
    if (!(m <= 96 || (m <= 768 && m * K <= 12288))) {
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#if VES_BLAS_SIMD2
        if (K>=4) {
            atlas_col_stream(m,K,A,lda,coef,cs,al,c);
            return;
        }
#endif
#endif
   /* long columns, many terms: main's stream of each term's column wins (m1/blas_bench) */
        for (integer l = 0; l < K; l++) {
            const double s = coef[(size_t)l * (size_t)cs];
            if (s != 0.) vb_axpy(m, al * s, A + (size_t)l * (size_t)lda, c);
        }
        return;
    }
#if VES_BLAS_SIMD2
    for (; r + 8 <= m; r += 8) {
        VbDouble2 c0 = vb_load2(c + r), c1 = vb_load2(c + r + 2), c2 = vb_load2(c + r + 4), c3 = vb_load2(c + r + 6);
        const double *ap = A + r;
        for (integer l = 0; l < K; l++, ap += lda) {
            const double s = coef[(size_t)l * (size_t)cs];
            if (s != 0.) {
                const VbDouble2 tv = vb_splat2(al * s);
                c0 = vb_add2(c0, vb_mul2(tv, vb_load2(ap)));
                c1 = vb_add2(c1, vb_mul2(tv, vb_load2(ap + 2)));
                c2 = vb_add2(c2, vb_mul2(tv, vb_load2(ap + 4)));
                c3 = vb_add2(c3, vb_mul2(tv, vb_load2(ap + 6)));
            }
        }
        vb_store2(c + r, c0); vb_store2(c + r + 2, c1); vb_store2(c + r + 4, c2); vb_store2(c + r + 6, c3);
    }
    for (; r + 2 <= m; r += 2) {
        VbDouble2 c0 = vb_load2(c + r);
        const double *ap = A + r;
        for (integer l = 0; l < K; l++, ap += lda) {
            const double s = coef[(size_t)l * (size_t)cs];
            if (s != 0.) c0 = vb_add2(c0, vb_mul2(vb_splat2(al * s), vb_load2(ap)));
        }
        vb_store2(c + r, c0);
    }
#endif
    for (; r < m; r++) {
        double v = c[r];
        const double *ap = A + r;
        for (integer l = 0; l < K; l++, ap += lda) {
            const double s = coef[(size_t)l * (size_t)cs];
            if (s != 0.) v += (al * s) * *ap;
        }
        c[r] = v;
    }
}

/* (2026-10-28) B := B * inv(L'), L lower N x N (diagonal unit or not), B M x N: rows in blocks kept in registers, each column
 * j of a block taking  b -= L(j,k) * b_k  for k < j in order (b_k final: its own column already solved), skipped where
 * L(j,k) is zero, then  b = (1 / L(j,j)) * b  -- the reference's column sweep (alpha 1) element by element */
static void vb_trsm_rlt1(integer M, integer N, const double *a, integer LDA, int nounit, double *b, integer LDB)
{
    integer r = 0;
#if VES_BLAS_SIMD2
    for (; r + 8 <= M; r += 8) {
        for (integer j = 0; j < N; j++) {
            double *bj = b + (size_t)j * (size_t)LDB + r;
            VbDouble2 c0 = vb_load2(bj), c1 = vb_load2(bj + 2), c2 = vb_load2(bj + 4), c3 = vb_load2(bj + 6);
            for (integer k = 0; k < j; k++) {
                const double ajk = a[(size_t)j + (size_t)k * (size_t)LDA];
                if (ajk != 0.) {
                    const VbDouble2 tv = vb_splat2(ajk); const double *bk = b + (size_t)k * (size_t)LDB + r;
                    c0 = vb_sub2(c0, vb_mul2(tv, vb_load2(bk)));
                    c1 = vb_sub2(c1, vb_mul2(tv, vb_load2(bk + 2)));
                    c2 = vb_sub2(c2, vb_mul2(tv, vb_load2(bk + 4)));
                    c3 = vb_sub2(c3, vb_mul2(tv, vb_load2(bk + 6)));
                }
            }
            if (nounit) {
                const VbDouble2 tv = vb_splat2(1. / a[(size_t)j + (size_t)j * (size_t)LDA]);
                c0 = vb_mul2(tv, c0); c1 = vb_mul2(tv, c1); c2 = vb_mul2(tv, c2); c3 = vb_mul2(tv, c3);
            }
            vb_store2(bj, c0); vb_store2(bj + 2, c1); vb_store2(bj + 4, c2); vb_store2(bj + 6, c3);
        }
    }
    for (; r + 2 <= M; r += 2) {
        for (integer j = 0; j < N; j++) {
            double *bj = b + (size_t)j * (size_t)LDB + r;
            VbDouble2 c0 = vb_load2(bj);
            for (integer k = 0; k < j; k++) {
                const double ajk = a[(size_t)j + (size_t)k * (size_t)LDA];
                if (ajk != 0.) c0 = vb_sub2(c0, vb_mul2(vb_splat2(ajk), vb_load2(b + (size_t)k * (size_t)LDB + r)));
            }
            if (nounit) c0 = vb_mul2(vb_splat2(1. / a[(size_t)j + (size_t)j * (size_t)LDA]), c0);
            vb_store2(bj, c0);
        }
    }
#endif
    for (; r < M; r++) {
        for (integer j = 0; j < N; j++) {
            double v = b[(size_t)j * (size_t)LDB + r];
            for (integer k = 0; k < j; k++) {
                const double ajk = a[(size_t)j + (size_t)k * (size_t)LDA];
                if (ajk != 0.) v -= ajk * b[(size_t)k * (size_t)LDB + r];
            }
            if (nounit) v = (1. / a[(size_t)j + (size_t)j * (size_t)LDA]) * v;
            b[(size_t)j * (size_t)LDB + r] = v;
        }
    }
}

#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
/* Split only independent outputs at the top of an assembly factor.
 * No generic BLAS caller or helper on an active branch owns this scope.
 * Each dot product keeps the original order, zero skips and rounding.
 * Reuse the old kernels even if the pool has no spare worker. */
#include "../common/ves_pool.h"
#if defined(_MSC_VER)
static __declspec(thread) int ala_top;
#else
static __thread int ala_top;
#endif

#if defined(_MSC_VER)
static __declspec(thread) int ala_front_count[4];
#else
static __thread int ala_front_count[4];
#endif
static void ala_front_note(int op,int team)
{
    if (ala_top==2) return; /* helper threads do not own the root report */
    if (team>1) ++ala_front_count[op];
    if (team>ala_front_count[3]) ala_front_count[3]=team;
}
void ala_front_report(int n,const char *mode)
{
    if (n>=1000000)
        fprintf(stderr,"[layer fronts] n=%d mode=%s gemm=%d trsm=%d syrk=%d team=%d\n",
                n,mode,ala_front_count[0],ala_front_count[1],ala_front_count[2],ala_front_count[3]);
    memset(ala_front_count,0,sizeof(ala_front_count));
}
int ala_front_share(int value)
{
    int before=ala_top;
    ala_top=value;
    return before;
}

#if VES_BLAS_SIMD2
typedef struct {
    const double *a, *b;
    double *c;
    integer m, n, k, lda, ldb, ldc;
    int nounit;
} AlaTopRows;


/* Four independent columns sharing one stream of source rows. Preserve
 * the reference's reduction order and its skip on each zero coefficient.
 * A tile borrows only prior columns of B in the right solve. */
typedef struct {
    const double *row;
    double w[4];
} AtlasRectTerm;

#define ATLAS_RECT_DO(X,OP,L) do { \
    const VbDouble2 v=vb_splat2(X); \
    L##0=OP(L##0,vb_mul2(v,q0)); L##1=OP(L##1,vb_mul2(v,q1)); \
    L##2=OP(L##2,vb_mul2(v,q2)); L##3=OP(L##3,vb_mul2(v,q3)); \
} while (0)
#define ATLAS_RECT_IN(L,P) \
    VbDouble2 L##0=vb_load2(P+i),L##1=vb_load2(P+i+2); \
    VbDouble2 L##2=vb_load2(P+i+4),L##3=vb_load2(P+i+6)
#define ATLAS_RECT_OUT(L,P) do { \
    vb_store2(P+i,L##0); vb_store2(P+i+2,L##1); \
    vb_store2(P+i+4,L##2); vb_store2(P+i+6,L##3); \
} while(0)
#define ATLAS_RECT_LOOP(OP,MIX) do { \
    for (integer it=0;it<n;++it) { \
        const double *row=terms[it].row+i,*u=terms[it].w; \
        VbDouble2 q0=vb_load2(row),q1=vb_load2(row+2); \
        VbDouble2 q2=vb_load2(row+4),q3=vb_load2(row+6); \
        if (!(MIX) || u[0]!=0.) ATLAS_RECT_DO(u[0],OP,s); \
        if (!(MIX) || u[1]!=0.) ATLAS_RECT_DO(u[1],OP,t); \
        if (!(MIX) || u[2]!=0.) ATLAS_RECT_DO(u[2],OP,y); \
        if (!(MIX) || u[3]!=0.) ATLAS_RECT_DO(u[3],OP,z); \
    } \
} while(0)

static void atlas_rectangle(integer m,integer k,const double *a,integer lda,
                            const double *b,integer ldb,double *c,integer ldc,
                            int subtract,int triangular)
{
    AtlasRectTerm terms[48];
    double *d=c+ldc,*e=d+ldc,*f=e+ldc;
    for (integer at=0;at<k;) {
        int n=0,mixed=0;
        integer end=k-at>48?at+48:k;
        for(;at<end;++at){
            const double *p=b+(size_t)at*ldb;
            int empty=(p[0]==0.)+(p[1]==0.)+(p[2]==0.)+(p[3]==0.);
            if(empty==4)continue;
            mixed|=empty;
            terms[n].row=a+(size_t)at*lda;
            for(int j=0;j!=4;j++)terms[n].w[j]=subtract?p[j]:-p[j];
            n++;
        }
        if(!n)continue;
        integer i=0;
        if(triangular) {
            for(int t=0;t<n;t++) {
                const double *r=terms[t].row,*w=terms[t].w;
                if(w[0]!=0.){c[0]+=w[0]*r[0]; c[1]+=w[0]*r[1]; c[2]+=w[0]*r[2];}
                if(w[1]!=0.){d[1]+=w[1]*r[1]; d[2]+=w[1]*r[2];}
                if(w[2]!=0.)e[2]+=w[2]*r[2];
            }
            i=3;
        }
        for(;i<=m-8;i+=8){
            ATLAS_RECT_IN(s,c); ATLAS_RECT_IN(t,d);
            ATLAS_RECT_IN(y,e); ATLAS_RECT_IN(z,f);
            if(subtract){
                if(mixed)ATLAS_RECT_LOOP(vb_sub2,1); else ATLAS_RECT_LOOP(vb_sub2,0);
            }else{
                if(mixed)ATLAS_RECT_LOOP(vb_add2,1); else ATLAS_RECT_LOOP(vb_add2,0);
            }
            ATLAS_RECT_OUT(s,c); ATLAS_RECT_OUT(t,d);
            ATLAS_RECT_OUT(y,e); ATLAS_RECT_OUT(z,f);
        }
        if(i<m) {
            for(int t=0;t<n;t++) {
                const double *w=terms[t].w,*r=terms[t].row+i;
                for(int j=0;j!=4;j++) if(w[j]!=0.) {
                    double *out=c+(size_t)j*ldc+i;
                    if(subtract)vb_axmy(m-i,w[j],r,out);else vb_axpy(m-i,w[j],r,out);
                }
            }
        }
    }
}
#undef ATLAS_RECT_DO
#undef ATLAS_RECT_IN
#undef ATLAS_RECT_OUT
#undef ATLAS_RECT_LOOP

static void atlas_rect_solve(integer m,integer n,const double *a,integer lda,
                             int nounit,double *b,integer ldb)
{
    for(integer j=0;j<n;) {
        integer w=n-j>=4?4:n-j;
        double *bj=b+(size_t)j*ldb;
        if(j) {
            if(w==4)atlas_rectangle(m,j,b,ldb,a+j,lda,bj,ldb,1,0);
            else for(integer k=0;k<j;k++)for(integer l=0;l<w;l++){
                double s=a[(size_t)k*lda+j+l];
                if(s!=0.)vb_axmy(m,s,b+(size_t)k*ldb,bj+(size_t)l*ldb);
            }
        }
        /* Local four-column triangle, in exactly the same order. */
        for(integer k=0;k<w;k++){
            double *bk=bj+(size_t)k*ldb;
            const double *ak=a+(size_t)(j+k)*lda+j;
            if(nounit)vb_scal(m,1./ak[k],bk);
            for(integer l=k+1;l<w;l++)if(ak[l]!=0.)vb_axmy(m,ak[l],bk,bj+(size_t)l*ldb);
        }
        j+=w;
    }
}

static void ala_front_columns(void *data,size_t first,size_t last,int slot)
{
    const AlaTopRows *v=(const AlaTopRows*)data;
    (void)slot;
    size_t j=first;
    for(;j+4<=last;j+=4)
        atlas_rectangle(v->m,v->k,v->a,v->lda,v->b+j,v->ldb,v->c+j*v->ldc,v->ldc,0,0);
    for (;j<last;++j)
        vb_col_axpys(v->m,v->k,v->a,v->lda,v->b+j,v->ldb,-1.,v->c+j*v->ldc);
}

static void ala_front_rhs(void *data,size_t first,size_t last,int slot)
{
    const AlaTopRows *v=(const AlaTopRows*)data;
    (void)slot;
    atlas_rect_solve((integer)(last-first),v->n,v->a,v->lda,v->nounit,v->c+first,v->ldc);
}
#endif

#endif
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
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#if VES_BLAS_SIMD2
    if (nota && !notb && al==-1. && be==1. && N>=8 && M>=64 && K>=8 &&
        (size_t)M*N*K>=1048576 && ala_top && VesPool_share()>0) {
        AlaTopRows v={a,b,c__,M,N,K,LDA,LDB,LDC,0};
        ala_front_note(0,VesPool_run((size_t)N,4,ala_front_columns,&v,11));
        return 0;
    }
    if (nota && !notb && be==1. && al==-1. && M>=32 && K>=8 && N>=4) {
        AlaTopRows v={a,b,c__,M,N,K,LDA,LDB,LDC,0};
        ala_front_columns(&v,0,(size_t)N,0);
        return 0;
    }
#endif
#endif
    if (nota) {
        /* NN and NT: per column j, beta, then for l in order the reference's skip-if-zero axpy (2026-10-28: row-blocked) */
        for (integer j = 0; j < N; j++) {
            double *cj = c__ + (size_t)j * (size_t)LDC;
            if (be == 0.) vb_zero(M, cj);
            else if (be != 1.) vb_scal(M, be, cj);
            if (notb) vb_col_axpys(M, K, a, LDA, b + (size_t)j * (size_t)LDB, 1, al, cj);
            else vb_col_axpys(M, K, a, LDA, b + j, LDB, al, cj);
        }
        return 0;
    }
    /* TN: C(i,j) = alpha * (sum over l, in order, of A(l,i) * B(l,j)) [+ beta * C(i,j)] -- four
     * independent dot products at a time, each accumulated exactly as the reference's temp */
    for (integer j = 0; j < N; j++) {
        const double *bj = b + (size_t)j * (size_t)LDB;
        double *cj = c__ + (size_t)j * (size_t)LDC;
        integer i = 0;
#if VES_BLAS_SIMD2
        for (; i + 4 <= M; i += 4) {
            const double *a0 = a + (size_t)i * (size_t)LDA, *a1 = a0 + LDA, *a2 = a1 + LDA, *a3 = a2 + LDA;
            VbDouble2 t01 = vb_zero2(), t23 = vb_zero2();
            for (integer l = 0; l < K; l++) {
                const VbDouble2 bl = vb_splat2(bj[l]);
                t01 = vb_add2(t01, vb_mul2(vb_hilo2(a1[l], a0[l]), bl));
                t23 = vb_add2(t23, vb_mul2(vb_hilo2(a3[l], a2[l]), bl));
            }
            double t[4];
            vb_store2(t, t01);
            vb_store2(t + 2, t23);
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
    /* rside && tr: B := alpha * B * inv(L'), the reference's column sweep (2026-10-28: alpha 1 row-blocked) */
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#if VES_BLAS_SIMD2
    if (al==1. && M>=32 && N>=12) {
        if (M>=128 && (size_t)M*N*N>=2097152 && ala_top && VesPool_share()>0) {
            AlaTopRows v={a,NULL,b,M,N,0,LDA,0,LDB,nounit};
            ala_front_note(1,VesPool_run((size_t)M,64,ala_front_rhs,&v,11));
            return 0;
        }
        atlas_rect_solve(M,N,a,LDA,nounit,b,LDB);
        return 0;
    }
    if (al==1. && M>=64 && N>=8 && M>384) {
        atlas_right_tile(M,N,a,LDA,nounit,b,LDB);
        return 0;
    }
#endif
#endif
    if (al == 1. && N <= 96 && M <= 384) {   /* row blocks win up to there (m1/blas_bench); past it main's column sweep */
        vb_trsm_rlt1(M, N, a, LDA, nounit, b, LDB);
        return 0;
    }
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

#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
/* Isolated lower-triangle DSYRK test. The first diagonal entry lives
 * outside the rectangle. Each coefficient list is visited in rank order.
 * Both columns are disjoint. Do not evaluate a zero multiplier. */
#if VES_BLAS_SIMD2
typedef struct AtlasPairTerm {
    const double *p;
    double x,y;
} AtlasPairTerm;

#define PAIR_APPLY(X, L, A, B) do { \
    const VbDouble2 v=vb_splat2(X); \
    L##0=vb_add2(L##0,vb_mul2(v,A##0)); \
    L##1=vb_add2(L##1,vb_mul2(v,A##1)); \
    L##2=vb_add2(L##2,vb_mul2(v,B##0)); \
    L##3=vb_add2(L##3,vb_mul2(v,B##1)); \
} while (0)

static void atlas_pair2(integer m, integer k, const double *a, integer stride,
                         double *left,double *right)
{
    AtlasPairTerm terms[256];
    int n=0,mixed=0;
    /* Column zero also includes a[0]. Column one starts one row below. */
    for (integer l=0;l<k;l++) {
        const double *p=a+(size_t)l*stride;
        double x=p[0],y=p[1];
        if (x==0. && y==0.) continue;
        mixed|=(x==0. || y==0.);
        terms[n].p=p+1;
        terms[n].x=-x;
        terms[n].y=-y;
        ++n;
    }
    if (!n) return;
    double diag=left[0];
    for (int t=0;t<n;t++) {
        double x=terms[t].x;
        if (x!=0.) diag+=x*terms[t].p[-1];
    }
    left[0]=diag;
    ++left;--m;
    integer i=0;
    for (;i+8<=m;i+=8) {
        VbDouble2 x0=vb_load2(left+i),x1=vb_load2(left+i+2);
        VbDouble2 x2=vb_load2(left+i+4),x3=vb_load2(left+i+6);
        VbDouble2 y0=vb_load2(right+i),y1=vb_load2(right+i+2);
        VbDouble2 y2=vb_load2(right+i+4),y3=vb_load2(right+i+6);
        if (!mixed) {
            for (int t=0;t<n;t++) {
                const double *p=terms[t].p+i;
                const VbDouble2 a0=vb_load2(p),a1=vb_load2(p+2);
                const VbDouble2 b0=vb_load2(p+4),b1=vb_load2(p+6);
                PAIR_APPLY(terms[t].x,x,a,b);
                PAIR_APPLY(terms[t].y,y,a,b);
            }
        } else {
            for (int t=0;t<n;t++) {
                const double *p=terms[t].p+i;
                const VbDouble2 a0=vb_load2(p),a1=vb_load2(p+2);
                const VbDouble2 b0=vb_load2(p+4),b1=vb_load2(p+6);
                if (terms[t].x!=0.) PAIR_APPLY(terms[t].x,x,a,b);
                if (terms[t].y!=0.) PAIR_APPLY(terms[t].y,y,a,b);
            }
        }
        vb_store2(left+i,x0);vb_store2(left+i+2,x1);
        vb_store2(left+i+4,x2);vb_store2(left+i+6,x3);
        vb_store2(right+i,y0);vb_store2(right+i+2,y1);
        vb_store2(right+i+4,y2);vb_store2(right+i+6,y3);
    }
    if (i<m) {
        for (int t=0;t<n;t++) {
            const double *p=terms[t].p;
            const double x=terms[t].x, y=terms[t].y;
            integer j=i;
            for (;j+2<=m;j+=2) {
                VbDouble2 v=vb_load2(p+j);
                if (x!=0.) vb_store2(left+j,vb_add2(vb_load2(left+j),vb_mul2(vb_splat2(x),v)));
                if (y!=0.) vb_store2(right+j,vb_add2(vb_load2(right+j),vb_mul2(vb_splat2(y),v)));
            }
            if (j<m) {
                if (x!=0.) left[j]+=x*p[j];
                if (y!=0.) right[j]+=y*p[j];
            }
        }
    }
}
#undef PAIR_APPLY
#endif
#endif
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#if VES_BLAS_SIMD2
/* Every update stays within the columns owned by this task. */
static void ala_front_update(void *data,size_t first,size_t last,int slot)
{
    const AlaTopRows *v=(const AlaTopRows*)data;
    (void)slot;
    for (integer j=(integer)first;j<(integer)last;j++) {
        integer n=v->m-j;
        double *dst=v->c+(size_t)j*v->ldc+j;
        if (n>=32 && v->k>=8 && (size_t)j+4<=last) {
            atlas_rectangle(n,v->k,v->a+j,v->lda,v->a+j,v->lda,dst,v->ldc,0,1);
            j+=3;
        } else if (n>=24 && v->k>=8 && v->k<=256 && (size_t)j+2<=last) {
            atlas_pair2(n,v->k,v->a+j,v->lda,dst,dst+(size_t)v->ldc+1);
            ++j;
        } else {
            vb_col_axpys(n,v->k,v->a+j,v->lda,v->a+j,v->lda,-1.,dst);
        }
    }
}
#endif
#endif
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
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
#if VES_BLAS_SIMD2
    if (lo && al==-1. && be==1. && N>=96 && K>=8 &&
        (size_t)N*N*K>=2097152 && ala_top && VesPool_share()>0) {
        AlaTopRows v={a,NULL,c__,N,N,K,LDA,0,LDC,0};
        ala_front_note(2,VesPool_run((size_t)N,8,ala_front_update,&v,11));
        return 0;
    }
#endif
#endif
    for (integer j = 0; j < N; j++) {
        double *cj = c__ + (size_t)j * (size_t)LDC;
        const integer i0 = up ? 0 : j, cnt = up ? j + 1 : N - j;     /* rows the reference touches */
        if (be == 0.) vb_zero(cnt, cj + i0);
        else if (be != 1.) vb_scal(cnt, be, cj + i0);
#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)

#if VES_BLAS_SIMD2
        if (lo && al==-1. && be==1. && cnt>=32 && K>=8) {
            atlas_rectangle(cnt,K,a+j,LDA,a+j,LDA,cj+j,LDC,0,1);
            j+=3;
            continue;
        }
        if (lo && al==-1. && be==1. && cnt>=24 && K>=8 && K<=256) {
            atlas_pair2(cnt,K,a+j,LDA,cj+j,cj+(size_t)LDC+j+1);
            j++;
            continue;
        }
#endif
#endif
        vb_col_axpys(cnt, K, a + i0, LDA, a + j, LDA, al, cj + i0);   /* (2026-10-28) row-blocked; the terms as before */
    }
    return 0;
}

/* ---- dgemv_ (2026-10-28; dpotf2: "No transpose", x strided, y contiguous) ---- */
int dgemv_(char *trans, integer *m, integer *n, doublereal *alpha, doublereal *a, integer *lda, doublereal *x, integer *incx,
           doublereal *beta, doublereal *y, integer *incy)
{
    const integer M = *m, N = *n, LDA = *lda, INCX = *incx, INCY = *incy;
    /* trans 'N', valid arguments, x forward, y contiguous and alpha != 0; everything else -> reference */
    if (!vb_is_n(*trans) || M < 0 || N < 0 || LDA < (M > 1 ? M : 1) || INCX <= 0 || INCY != 1 || *alpha == 0.)
        return ves_ref_dgemv_(trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    if (M == 0 || N == 0)
        return 0;                                        /* the reference's quick return: y untouched, beta or not */
    const double be = *beta;
    if (be == 0.) vb_zero(M, y);
    else if (be != 1.) vb_scal(M, be, y);
    vb_col_axpys(M, N, a, LDA, x, INCX, *alpha, y);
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

/* (2026-10-28) bit for bit, except that any two NaNs are the same: a NaN's sign and payload follow the operand order the
 * compiler picks for a commutative add or multiply (link-time code generation made the TN path's NaN positive where the
 * reference's was negative); C does not specify them, and no result is read past a NaN */
static int vb_same(const double *x, const double *y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (memcmp(x + i, y + i, sizeof *x) && !(x[i] != x[i] && y[i] != y[i])) return 0;
    return 1;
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
        if (!vb_same(C1, C2, nc)) {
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
        if (!vb_same(B1, B2, (size_t)ldb * (size_t)(n + 1))) {
            fprintf(stderr, "VesBlas_selftest FAIL: dtrsm %s%s%s%s m%d n%d alpha %g\n", sd, ul, ta, dg, (int)m, (int)n, al);
            fails++;
        }
        free(A); free(B1); free(B2);
    }
    /* (2026-10-28) the row-blocked sizes: m and n past several 8-row blocks, k to 90 */
    for (int it = 0; it < 1500 && fails < 5; it++) {
        vb_st_rnd();
        char *ta = tr[it % 3], *tb = tr[(it / 3) % 3];
        integer m = (integer)(vb_st_s % 75), n = 1 + (integer)((vb_st_s >> 7) % 9), k = (integer)((vb_st_s >> 15) % 91);
        integer lda = (vb_is_n(*ta) ? m : k) + 1 + (integer)(it % 2), ldb = (vb_is_n(*tb) ? k : n) + 1, ldc = m + 3;
        double al = alphas[it % 5], be = betas[(it / 5) % 5];
        size_t na = (size_t)lda * (size_t)((vb_is_n(*ta) ? k : m) + 1), nb = (size_t)ldb * (size_t)((vb_is_n(*tb) ? n : k) + 1);
        size_t nc = (size_t)ldc * (size_t)(n + 1);
        double *A = malloc(na * sizeof(double)), *B = malloc(nb * sizeof(double));
        double *C1 = malloc(nc * sizeof(double)), *C2 = malloc(nc * sizeof(double));
        if (!A || !B || !C1 || !C2) { free(A); free(B); free(C1); free(C2); return 1; }
        for (size_t i = 0; i < na; i++) A[i] = vb_st_rnd();
        for (size_t i = 0; i < nb; i++) B[i] = vb_st_rnd();
        if (it % 61 == 7 && na > 9) { A[3] = NAN; A[8] = -INFINITY; }
        for (size_t i = 0; i < nc; i++) C1[i] = C2[i] = vb_st_rnd();
        dgemm_(ta, tb, &m, &n, &k, &al, A, &lda, B, &ldb, &be, C1, &ldc);
        ves_ref_dgemm_(ta, tb, &m, &n, &k, &al, A, &lda, B, &ldb, &be, C2, &ldc);
        cases++;
        if (!vb_same(C1, C2, nc)) {
            fprintf(stderr, "VesBlas_selftest FAIL: blocked dgemm %s%s m%d n%d k%d alpha %g beta %g\n", ta, tb, (int)m, (int)n, (int)k, al, be);
            fails++;
        }
        free(A); free(B); free(C1); free(C2);
    }
    for (int it = 0; it < 1500 && fails < 5; it++) {             /* dtrsm: the blocked Right/Lower/Transpose path and its kin */
        vb_st_rnd();
        char *sd = it % 3 ? "R" : "L", *ul = (it / 3) % 4 ? "L" : "U", *ta = tr[(it / 12) % 3], *dg = ((it / 36) % 3) ? "N" : "U";
        integer m = (integer)(vb_st_s % 70), n = 1 + (integer)((vb_st_s >> 9) % 40);
        integer ka = (*sd == 'L') ? m : n, lda = ka + 2, ldb = m + 1;
        double al = (it % 4) ? 1.0 : alphas[it % 5];
        double *A = malloc((size_t)lda * (size_t)(ka + 1) * sizeof(double));
        double *B1 = malloc((size_t)ldb * (size_t)(n + 1) * sizeof(double)), *B2 = malloc((size_t)ldb * (size_t)(n + 1) * sizeof(double));
        if (!A || !B1 || !B2) { free(A); free(B1); free(B2); return 1; }
        for (integer i = 0; i < lda * (ka + 1); i++) A[i] = vb_st_rnd();
        for (integer i = 0; i < ka; i++) A[i + i * lda] = 2.0 + vb_st_rnd();
        for (integer i = 0; i < ldb * (n + 1); i++) B1[i] = B2[i] = vb_st_rnd();
        if (it % 53 == 11 && ldb * n > 6) { B1[5] = B2[5] = NAN; }
        dtrsm_(sd, ul, ta, dg, &m, &n, &al, A, &lda, B1, &ldb);
        ves_ref_dtrsm_(sd, ul, ta, dg, &m, &n, &al, A, &lda, B2, &ldb);
        cases++;
        if (!vb_same(B1, B2, (size_t)ldb * (size_t)(n + 1))) {
            fprintf(stderr, "VesBlas_selftest FAIL: blocked dtrsm %s%s%s%s m%d n%d alpha %g\n", sd, ul, ta, dg, (int)m, (int)n, al);
            fails++;
        }
        free(A); free(B1); free(B2);
    }
    for (int it = 0; it < 2000 && fails < 5; it++) {             /* dgemv: N and T, x and y strides, alpha/beta cases */
        vb_st_rnd();
        char *ta = tr[it % 3];
        integer m = (integer)(vb_st_s % 75), n = (integer)((vb_st_s >> 9) % 70), lda = m + 1 + (integer)(it % 3);
        integer incx = (it / 3) % 4 == 3 ? -2 : 1 + (integer)((it / 3) % 3) * 4, incy = (it / 12) % 3 == 2 ? 2 : 1;
        integer lx = vb_is_n(*ta) ? n : m, ly = vb_is_n(*ta) ? m : n;
        double al = alphas[it % 5], be = betas[(it / 5) % 5];
        size_t na = (size_t)lda * (size_t)(n + 1), nx = (size_t)(lx + 1) * (size_t)(incx < 0 ? -incx : incx) + 1;
        size_t ny = (size_t)(ly + 1) * (size_t)incy + 1;
        double *A = malloc(na * sizeof(double)), *X = malloc(nx * sizeof(double));
        double *Y1 = malloc(ny * sizeof(double)), *Y2 = malloc(ny * sizeof(double));
        if (!A || !X || !Y1 || !Y2) { free(A); free(X); free(Y1); free(Y2); return 1; }
        for (size_t i = 0; i < na; i++) A[i] = vb_st_rnd();
        for (size_t i = 0; i < nx; i++) X[i] = vb_st_rnd();
        for (size_t i = 0; i < ny; i++) Y1[i] = Y2[i] = vb_st_rnd();
        if (it % 71 == 3 && na > 4) A[2] = INFINITY;
        dgemv_(ta, &m, &n, &al, A, &lda, X, &incx, &be, Y1, &incy);
        ves_ref_dgemv_(ta, &m, &n, &al, A, &lda, X, &incx, &be, Y2, &incy);
        cases++;
        if (!vb_same(Y1, Y2, ny)) {
            fprintf(stderr, "VesBlas_selftest FAIL: dgemv %s m%d n%d incx %d incy %d alpha %g beta %g\n", ta, (int)m, (int)n, (int)incx,
                    (int)incy, al, be);
            fails++;
        }
        free(A); free(X); free(Y1); free(Y2);
    }
    static char *uplos2[2] = { "L", "U" };
    for (int it = 0; it < 2000 && fails < 5; it++) {
        vb_st_rnd();
        char *ul = uplos2[it % 2], *ta = tr[(it / 2) % 3];
        integer n = (integer)(vb_st_s % (it % 2 ? 37 : 83)), k = (integer)((vb_st_s >> 11) % (it % 3 ? 29 : 97));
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
        if (!vb_same(C1, C2, nc)) {
            fprintf(stderr, "VesBlas_selftest FAIL: dsyrk %s%s n%d k%d alpha %g beta %g\n", ul, ta, (int)n, (int)k, al, be);
            fails++;
        }
        free(A); free(C1); free(C2);
    }
    fprintf(stderr, "VesBlas_selftest: %s (%d dgemm/dtrsm/dsyrk/dgemv cases bitwise == the f2c reference, incl. zero "
            "skips, signed zeros, Inf, NaN as NaN, all flag combinations, row-blocked sizes)\n", fails ? "FAIL" : "OK", cases);
    return fails ? 1 : 0;
}

int agv_lower64(double *a,int n)
{
    for(int j=0;j<n;j++) {
        const double *row=a+j;
        double *col=a+j*(size_t)n+j;
        double norm=0.;
        for(int k=0;k<j;k++){
            double x=row[k*(size_t)n]; norm+=x*x;
        }
        double d=*col-norm;
        if(d<=0.){*col=d;return j+1;}
        d=sqrt(d); *col=d;
        if(j+1<n) {
            int m=n-j-1;
            if(j) vb_col_axpys(m,j,row+1,n,row,n,-1.,col+1);
            vb_scal(m,1./d,col+1);
        }
    }
    return 0;
}
