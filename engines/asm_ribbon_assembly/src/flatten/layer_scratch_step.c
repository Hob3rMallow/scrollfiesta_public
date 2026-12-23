#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
/* Progressive Embedding (Shen, Jiang, Zorin, Panozzo 2019) as a local injectivity repair; see progressive_embedding.h. */
#include "progressive_embedding.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/uv_guard.h"
#include "../common/ves_platform.h"
#include "tlc_untangle.h"

/* the lifted content of a face and (nullable) its gradient in each corner: with E = [x1 - x0, x2 - x0] and G = E^T E +
 * alpha R^T R, c = 1/2 sqrt(det G) and dc/dE = 1/2 sqrt(det G) E G^-1 */
static double tlc_face(const double *pos, const int32_t *f, const double *r, double alpha, double grad[6])
{
    double e1x = pos[2*(size_t)f[1]]-pos[2*(size_t)f[0]], e1y = pos[2*(size_t)f[1]+1]-pos[2*(size_t)f[0]+1];
    double e2x = pos[2*(size_t)f[2]]-pos[2*(size_t)f[0]], e2y = pos[2*(size_t)f[2]+1]-pos[2*(size_t)f[0]+1];
    double r1x = r[0], r1y = 0, r2x = r[1], r2y = r[2];
    double g11 = e1x*e1x+e1y*e1y+alpha*(r1x*r1x+r1y*r1y);
    double g12 = e1x*e2x+e1y*e2y+alpha*(r1x*r2x+r1y*r2y);
    double g22 = e2x*e2x+e2y*e2y+alpha*(r2x*r2x+r2y*r2y);
    double det = g11*g22-g12*g12;
    if (!(det > 0) || !isfinite(det)) return INFINITY;
    double c = .5*sqrt(det);
    if (grad) {
        double i11 = g22/det, i12 = -g12/det, i22 = g11/det;    /* G^-1 */
        /* (E G^-1): column 1 = e1 i11 + e2 i12, column 2 = e1 i12 + e2 i22 */
        double a1x = c*(e1x*i11+e2x*i12), a1y = c*(e1y*i11+e2y*i12), a2x = c*(e1x*i12+e2x*i22), a2y = c*(e1y*i12+e2y*i22);
        grad[2] = a1x; grad[3] = a1y; grad[4] = a2x; grad[5] = a2y;
        grad[0] = -a1x-a2x; grad[1] = -a1y-a2y;
    }
    return c;
}

typedef struct TlcPatch {
    size_t nv, nf; const int32_t *faces; const double *const *rest; double *pos, alpha;
    size_t *first; int32_t *list;   /* vertex -> faces */
} TlcPatch;

static double tlc_vertex(const TlcPatch *P, size_t v, double g[2])
{
    double e = 0; if (g) g[0] = g[1] = 0;
    for (size_t i = P->first[v]; i < P->first[v+1]; i++) {
        size_t t = (size_t)P->list[i]; const int32_t *f = P->faces+3*t; double gr[6];
        double c = tlc_face(P->pos, f, P->rest[t], P->alpha, g ? gr : NULL);
        if (!isfinite(c)) return INFINITY;
        e += c;
        if (g) { int k = (size_t)f[0] == v ? 0 : (size_t)f[1] == v ? 1 : 2; g[0] += gr[2*k]; g[1] += gr[2*k+1]; }
    }
    return e;
}

/* one Newton step on v alone (a finite-difference Hessian of the analytic gradient, shifted positive definite) with a
 * backtracking line search on the lifted content; returns 1 when it moved */
/* Two perturbations of one coordinate share an incident-face traversal.
   Lanes hold +h and -h. No reassociation across faces, no reciprocal
   estimate. The original scalar step remains available on other targets. */
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
typedef __m128d TlcPair;
#define TP_ADD _mm_add_pd
#define TP_SUB _mm_sub_pd
#define TP_MUL _mm_mul_pd
#define TP_DIV _mm_div_pd
#define TP_SQRT _mm_sqrt_pd
#define TP_BCAST _mm_set1_pd
#define TP_PAIR _mm_setr_pd
#define TP_STORE _mm_storeu_pd
static inline int tlc_pair_ok(TlcPair a)
{
    return _mm_movemask_pd(_mm_and_pd(_mm_cmpgt_pd(a,TP_BCAST(0.0)),_mm_cmple_pd(a,TP_BCAST(DBL_MAX))))==3;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
typedef float64x2_t TlcPair;
#define TP_ADD vaddq_f64
#define TP_SUB vsubq_f64
#define TP_MUL vmulq_f64
#define TP_DIV vdivq_f64
#define TP_SQRT vsqrtq_f64
#define TP_BCAST vdupq_n_f64
#define TP_PAIR(a,b) ((float64x2_t){(a),(b)})
#define TP_STORE vst1q_f64
static inline int tlc_pair_ok(TlcPair a)
{
    uint64x2_t ok=vandq_u64(vcgtq_f64(a,TP_BCAST(0.0)),vcleq_f64(a,TP_BCAST(DBL_MAX)));
    return (vgetq_lane_u64(ok,0)&vgetq_lane_u64(ok,1))!=0;
}
#endif

#ifdef TP_ADD
static inline int tlc_face_pair(TlcPair x1,TlcPair x2,TlcPair y1,TlcPair y2,
                                double r11,double r12,double r22,int k,TlcPair acc[2])
{
    TlcPair a=TP_ADD(TP_ADD(TP_MUL(x1,x1),TP_MUL(y1,y1)),TP_BCAST(r11));
    TlcPair b=TP_ADD(TP_ADD(TP_MUL(x1,x2),TP_MUL(y1,y2)),TP_BCAST(r12));
    TlcPair c=TP_ADD(TP_ADD(TP_MUL(x2,x2),TP_MUL(y2,y2)),TP_BCAST(r22));
    TlcPair det=TP_SUB(TP_MUL(a,c),TP_MUL(b,b));
    if (!tlc_pair_ok(det)) return 0;
    TlcPair area=TP_MUL(TP_BCAST(.5),TP_SQRT(det)), ib=TP_DIV(TP_SUB(TP_BCAST(-0.0),b),det);
    TlcPair gx,gy;
    if (k!=2) {
        TlcPair ia=TP_DIV(c,det);
        gx=TP_MUL(area,TP_ADD(TP_MUL(x1,ia),TP_MUL(x2,ib)));
        gy=TP_MUL(area,TP_ADD(TP_MUL(y1,ia),TP_MUL(y2,ib)));
    }
    if (k!=1) {
        TlcPair ic=TP_DIV(a,det);
        TlcPair hx=TP_MUL(area,TP_ADD(TP_MUL(x1,ib),TP_MUL(x2,ic)));
        TlcPair hy=TP_MUL(area,TP_ADD(TP_MUL(y1,ib),TP_MUL(y2,ic)));
        if (!k) {
            gx=TP_SUB(TP_SUB(TP_BCAST(-0.0),gx),hx);
            gy=TP_SUB(TP_SUB(TP_BCAST(-0.0),gy),hy);
        } else {gx=hx;gy=hy;}
    }
    acc[0]=TP_ADD(acc[0],gx);
    acc[1]=TP_ADD(acc[1],gy);
    return 1;
}

static int tlc_difference_pairs(const TlcPatch *P,size_t v,double h,double H[2][2])
{
    TlcPair ox=TP_PAIR(P->pos[2*v]+h,P->pos[2*v]-h);
    TlcPair oy=TP_PAIR(P->pos[2*v+1]+h,P->pos[2*v+1]-h);
    TlcPair sx[2]={TP_BCAST(0.0),TP_BCAST(0.0)},sy[2]={TP_BCAST(0.0),TP_BCAST(0.0)};
    for (size_t i=P->first[v];i<P->first[v+1];++i) {
        size_t t=(size_t)P->list[i];
        const int32_t *f=P->faces+3*t;
        const double *p=P->pos+2*(size_t)f[0],*q=P->pos+2*(size_t)f[1],*w=P->pos+2*(size_t)f[2];
        int u0=(size_t)f[0]==v,u1=(size_t)f[1]==v,u2=(size_t)f[2]==v;
        int k=u0?0:u1?1:2;
        const double *r=P->rest[t];
        double r11=P->alpha*(r[0]*r[0]+0.0),r12=P->alpha*(r[0]*r[1]+0.0*r[2]),r22=P->alpha*(r[1]*r[1]+r[2]*r[2]);
        TlcPair x0=u0?ox:TP_BCAST(*p),x1=u1?ox:TP_BCAST(*q),x2=u2?ox:TP_BCAST(*w);
        if (!tlc_face_pair(TP_SUB(x1,x0),TP_SUB(x2,x0),TP_BCAST(q[1]-p[1]),TP_BCAST(w[1]-p[1]),
                           r11,r12,r22,k,sx)) return 0;
        TlcPair y0=u0?oy:TP_BCAST(p[1]),y1=u1?oy:TP_BCAST(q[1]),y2=u2?oy:TP_BCAST(w[1]);
        if (!tlc_face_pair(TP_BCAST(*q-*p),TP_BCAST(*w-*p),TP_SUB(y1,y0),TP_SUB(y2,y0),
                           r11,r12,r22,k,sy)) return 0;
    }
    for (int k=0;k<2;++k) {
        double x[2],y[2];
        TP_STORE(x,sx[k]); TP_STORE(y,sy[k]);
        H[k][0]=(x[0]-x[1])/(2*h); H[k][1]=(y[0]-y[1])/(2*h);
    }
    return 1;
}
#endif

static int tlc_step(TlcPatch *P, size_t v)
{
    double *x = P->pos+2*v, g[2], e = tlc_vertex(P, v, g), x0[2] = {x[0], x[1]}, H[2][2];
    if (!isfinite(e)) return 0;
    double scale = 0; size_t n = 0;
    for (size_t i = P->first[v]; i < P->first[v+1]; i++) { const double *r = P->rest[P->list[i]]; scale += sqrt(r[0]*r[2]); n++; }
    if (!n) return 0;
    scale /= (double)n;
    double h = 1e-6*scale;
#ifdef TP_ADD
    if (!tlc_difference_pairs(P,v,h,H)) return 0;
#else
    for (int d = 0; d < 2; d++) {
        double gp[2], gm[2];
        x[d] = x0[d]+h; double ep = tlc_vertex(P, v, gp);
        x[d] = x0[d]-h; double em = tlc_vertex(P, v, gm);
        x[d] = x0[d];
        if (!isfinite(ep) || !isfinite(em)) return 0;
        H[0][d] = (gp[0]-gm[0])/(2*h); H[1][d] = (gp[1]-gm[1])/(2*h);
    }
#endif
    double s = .5*(H[0][1]+H[1][0]); H[0][1] = H[1][0] = s;
    double tr = H[0][0]+H[1][1], dt = H[0][0]*H[1][1]-s*s, disc = sqrt(fmax(0, .25*tr*tr-dt));
    double lmin = .5*tr-disc, lmax = .5*tr+disc;
    if (!(lmin > 1e-9*fmax(fabs(lmax), 1e-300))) { double shift = fabs(lmin)+1e-6*fmax(fabs(lmax), 1e-12); H[0][0] += shift; H[1][1] += shift; }
    dt = H[0][0]*H[1][1]-H[0][1]*H[1][0];
    if (!(dt > 0)) return 0;
    double p[2] = {-(H[1][1]*g[0]-H[0][1]*g[1])/dt, -(-H[1][0]*g[0]+H[0][0]*g[1])/dt};
    if (!(p[0]*g[0]+p[1]*g[1] < 0)) return 0;
    for (int halving = 0; halving < 30; halving++) {
        double a = ldexp(1.0, -halving);
        x[0] = x0[0]+a*p[0]; x[1] = x0[1]+a*p[1];
        if (tlc_vertex(P, v, NULL) < e) return 1;
    }
    x[0] = x0[0]; x[1] = x0[1];
    return 0;
}

static size_t tlc_inverted(const TlcPatch *P)
{
    size_t n = 0;
    for (size_t t = 0; t < P->nf; t++) n += !UvGuard_positive(P->pos, P->faces+3*t);
    return n;
}

static double tlc_total(const TlcPatch *P)
{
    double e = 0;
    for (size_t t = 0; t < P->nf; t++) e += tlc_face(P->pos, P->faces+3*t, P->rest[t], P->alpha, NULL);
    return e;
}

static int tlc_private_patch(size_t nv, size_t nf, const int32_t *faces, const double *const *rest, double *pos,
                      const uint8_t *movable, double alpha, int max_sweeps, TlcStats *st)
{
    memset(st, 0, sizeof *st);
    if (!nf) { st->injective = 1; return 0; }
    if (!faces || !rest || !pos || !movable || !(alpha > 0)) return -1;
    TlcPatch P = {nv, nf, faces, rest, pos, alpha, NULL, NULL};
    P.first = calloc(nv+1, sizeof *P.first); P.list = malloc(3*nf*sizeof *P.list);
    size_t *fill = calloc(nv ? nv : 1, sizeof *fill);
    if (!P.first || !P.list || !fill) { free(P.first); free(P.list); free(fill); return -1; }
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) P.first[(size_t)faces[3*t+(size_t)k]+1]++;
    for (size_t v = 0; v < nv; v++) P.first[v+1] += P.first[v];
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) {
        size_t v = (size_t)faces[3*t+(size_t)k]; P.list[P.first[v]+fill[v]++] = (int32_t)t;
    }
    free(fill);
    st->inverted_before = tlc_inverted(&P); st->energy_before = tlc_total(&P);
    int rc = 1;
    if (!st->inverted_before) rc = 0;
    for (int sweep = 0; sweep < max_sweeps && rc; sweep++) {
        int moved = 0;
        for (size_t v = 0; v < nv; v++) if (movable[v]) moved |= tlc_step(&P, v);
        st->sweeps = sweep+1;
        if (!tlc_inverted(&P)) rc = 0;
        else if (!moved) break;
    }
    st->inverted_after = tlc_inverted(&P); st->energy_after = tlc_total(&P); st->injective = rc == 0;
    free(P.first); free(P.list);
    return rc;
}


struct ProgEmbedMesh {
    size_t nv, nf;
    const int32_t *faces;
    size_t *vf_first;      /* [nv+1] vertex -> incident faces */
    int32_t *vf;           /* [3 nf] */
    uint8_t *boundary;     /* [nv] on an edge of one face */
    uint32_t *face_mark;   /* [nf] patch stamps */
    int32_t *local;        /* [nv] global -> patch-local vertex, -1 outside */
    uint8_t *invalid;      /* [nf] scratch: invalid at the repair's start */
    uint32_t stamp;
};

/* ---- per-face geometry ------------------------------------------------------------------------------------------- */

static void pe_jacobian(const double *uv, const int32_t *f, const double *r, double j[4])
{
    double x = uv[2*(size_t)f[0]], y = uv[2*(size_t)f[0]+1];
    double a = (uv[2*(size_t)f[1]]-x)/r[0], c = (uv[2*(size_t)f[1]+1]-y)/r[0];
    double b = (uv[2*(size_t)f[2]]-x-r[1]*a)/r[2], d = (uv[2*(size_t)f[2]+1]-y-r[1]*c)/r[2];
    j[0] = a; j[1] = b; j[2] = c; j[3] = d;
}

static int pe_valid(const double *uv, const int32_t *f, const double *r, double floor)
{
    if (!UvGuard_positive(uv, f)) return 0;
    double j[4]; pe_jacobian(uv, f, r, j);
    double det = j[0]*j[3]-j[1]*j[2];
    return isfinite(det) && det >= floor;
}

/* symmetric Dirichlet A (|J|^2 + |J^-1|^2) = A |J|^2 (1 + 1/det^2) and its gradient in the corner k vertex */
static double pe_face_energy(const double *uv, const int32_t *f, const double *r, int k, double grad[2])
{
    double j[4]; pe_jacobian(uv, f, r, j);
    double det = j[0]*j[3]-j[1]*j[2];
    if (!(det > 0) || !isfinite(det)) return INFINITY;
    double area = .5*r[0]*r[2], fro = j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3], id2 = 1/(det*det);
    if (grad && k >= 0) {
        double gx[3] = {-1/r[0], 1/r[0], 0}, gy[3] = {(r[1]/r[0]-1)/r[2], -r[1]/(r[0]*r[2]), 1/r[2]};
        double s = 2*(1+id2), t = 2*fro*id2/det;
        /* dE/dJ = s J - t cof(J), cof(J) = [[d, -c], [-b, a]] for J = [[a, b], [c, d]] */
        double g00 = s*j[0]-t*j[3], g01 = s*j[1]+t*j[2], g10 = s*j[2]+t*j[1], g11 = s*j[3]-t*j[0];
        grad[0] += area*(g00*gx[k]+g01*gy[k]);
        grad[1] += area*(g10*gx[k]+g11*gy[k]);
    }
    return area*fro*(1+id2);
}

/* ---- the patch -------------------------------------------------------------------------------------------------- */

typedef struct PePatch {
    size_t nv, nf;
    double *pos, *target;      /* [2 nv] */
    uint8_t *free, *present;   /* [nv] */
    int32_t *orig;             /* [3 nf] the original local triples */
    int32_t *cur;              /* [3 nf] the current triples (collapsed vertices substituted) */
    uint8_t *alive;            /* [nf] */
    const double **rest;       /* [nf] the face's rest triangle */
    /* the collapse history: u -> v, then its removed faces and its substituted (face, corner) slots */
    int32_t *hu, *hv; size_t *hfirst; int32_t *hlist; size_t nh, nlist, caplist;
    int32_t *nbr; size_t capnbr;   /* scratch */
    size_t *first, *incident; /* current patch adjacency */
    uint8_t *link_u, *link_v;
} PePatch;

/* Visit each alive face once per distinct incident vertex. The output for
 * each vertex must be in patch order, including on retry and after undo.
 * Build counts in first[v], prefix to ends, then fill backwards to leave
 * first[v] as the beginning and first[nv] as the final sentinel. */
static void pe_reindex(PePatch *P)
{
    size_t *first = P->first;
    memset(first, 0, (P->nv+1)*sizeof *first);
    for (size_t t = 0; t < P->nf; ++t) if (P->alive[t]) {
        const int32_t *f = P->cur+3*t;
        ++first[f[0]];
        if (f[1] != f[0]) ++first[f[1]];
        if (f[2] != f[0] && f[2] != f[1]) ++first[f[2]];
    }
    for (size_t v = 1; v <= P->nv; ++v) first[v] += first[v-1];
    for (size_t t = P->nf; t-- > 0;) if (P->alive[t]) {
        const int32_t *f = P->cur+3*t;
        P->incident[--first[f[0]]] = t;
        if (f[1] != f[0]) P->incident[--first[f[1]]] = t;
        if (f[2] != f[0] && f[2] != f[1]) P->incident[--first[f[2]]] = t;
    }
}


static int pe_has(const int32_t *f, int32_t v) { return f[0] == v || f[1] == v || f[2] == v; }

static int pe_face_ok(const PePatch *P, size_t t, double floor)
{
    return pe_valid(P->pos, P->cur+3*t, P->rest[t], floor);
}

/* the distinct neighbours of u over the alive faces into P->nbr; returns their number */
static size_t pe_neighbours(PePatch *P, int32_t u, int32_t *out, size_t cap)
{
    size_t n = 0;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        for (int k = 0; k < 3; k++) {
            int32_t w = P->cur[3*t+(size_t)k]; if (w == u) continue;
            size_t q = 0; while (q < n && out[q] != w) q++;
            if (q == n && n < cap) out[n++] = w;
        }
    }
    return n;
}

/* Gather unique neighbours in incident-face order. count[w] distinguishes
 * one live incident face from two or more, ignoring repeated corners in
 * the same face. The caller clears only the entries in the returned list.
 * A length of 64 always vetoes a collapse, even for the last candidate. */
static size_t pe_mark_link(const PePatch *P,int32_t u,int32_t *list,uint8_t *count)
{
    size_t n=0;
    for (size_t e=P->first[u]; e<P->first[(size_t)u+1]; ++e) {
        const int32_t *f=P->cur+3*P->incident[e];
        for (int k=0;k<3;++k) {
            int32_t w=f[k];
            if (u==w || (k && w==f[0]) || (k==2 && w==f[1])) continue;
            if (count[w]) count[w]=2;
            else {
                count[w]=1;
                list[n++]=w;
                if (n==64) return n;
            }
        }
    }
    return n;
}

static int pe_link_open(const int32_t *list,size_t n,const uint8_t *count)
{
    for (size_t i=0;i<n;++i) if (count[list[i]]==1) return 1;
    return 0;
}

static void pe_link_clear(const int32_t *list,size_t n,uint8_t *count)
{
    for (size_t i=0;i<n;++i) count[list[i]]=0;
}

/* The source ring stays fixed while comparing its target candidates.
 * Opposite vertices retain multiplicity, as in the original link test. */
static int pe_test_link(PePatch *P,int32_t u,int32_t v,int open)
{
    int32_t opp[4],other[64];
    size_t no=0;
    for (size_t e=P->first[u];e<P->first[(size_t)u+1];++e) {
        const int32_t *f=P->cur+3*P->incident[e];
        if (!pe_has(f,v)) continue;
        if (no==4) return 0;
        opp[no++] = f[0]!=u && f[0]!=v ? f[0] : f[1]!=u && f[1]!=v ? f[1] : f[2];
    }
    if (!no) return 0;
    size_t n=pe_mark_link(P,v,other,P->link_v),common=0;
    int ok=n<64;
    if (open && no>1 && pe_link_open(other,n,P->link_v)) ok=0;
    for (size_t i=0;i<n && ok;++i) {
        int32_t w=other[i];
        if (!P->link_u[w]) continue;
        size_t q=0;
        while (q<no && opp[q]!=w) ++q;
        if (q==no || ++common>no) ok=0;
    }
    pe_link_clear(other,n,P->link_v);
    return ok && common==no;
}


/* the invalid faces among u's faces if u moved onto v's position (faces holding both die) */
static size_t pe_collapse_cost(PePatch *P, int32_t u, int32_t v, double floor, size_t limit)
{
    size_t bad = 0;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        const int32_t *f = P->cur+3*t;
        if (pe_has(f, v)) continue;
        int32_t g[3] = {f[0] == u ? v : f[0], f[1] == u ? v : f[1], f[2] == u ? v : f[2]};
        bad += !pe_valid(P->pos, g, P->rest[t], floor);
        if (bad>limit) break;
    }
    return bad;
}

static int pe_push(PePatch *P, int32_t value)
{
    if (P->nlist == P->caplist) {
        size_t cap = P->caplist ? 2*P->caplist : 256; int32_t *g = realloc(P->hlist, cap*sizeof *g);
        if (!g) return -1;
        P->hlist = g; P->caplist = cap;
    }
    P->hlist[P->nlist++] = value; return 0;
}

static int pe_collapse(PePatch *P, int32_t u, int32_t v)
{
    P->hu[P->nh] = u; P->hv[P->nh] = v; P->hfirst[P->nh] = P->nlist;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        int32_t *f = P->cur+3*t;
        if (pe_has(f, v)) { P->alive[t] = 0; if (pe_push(P, -1-(int32_t)t)) return -1; continue; }   /* removed */
        for (int k = 0; k < 3; k++) if (f[k] == u) { f[k] = v; if (pe_push(P, (int32_t)(3*t+(size_t)k))) return -1; }
    }
    P->present[u] = 0; P->nh++;
    return 0;
}

/* Sutherland-Hodgman clip of a convex polygon by g(x) = c + n . x >= 0 */
static size_t pe_clip(const double *in, size_t n, double c, double nx, double ny, double *out)
{
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        const double *p = in+2*i, *q = in+2*((i+1)%n);
        double gp = c+nx*p[0]+ny*p[1], gq = c+nx*q[0]+ny*q[1];
        if (gp >= 0) { out[2*m] = p[0]; out[2*m+1] = p[1]; m++; }
        if ((gp >= 0) != (gq >= 0)) {
            double s = gp/(gp-gq);
            out[2*m] = p[0]+s*(q[0]-p[0]); out[2*m+1] = p[1]+s*(q[1]-p[1]); m++;
        }
    }
    return m;
}

/* the point of the kernel of u's ring (each alive face (u, a, b) of u: orientation >= margin * 2 * rest area) nearest
 * target, pulled 1% toward the kernel's centre; returns 0 when the kernel is empty */
static int pe_kernel_point(PePatch *P, int32_t u, double margin, const double *target, double *x)
{
    double box[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY}; size_t nr = 0;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        const int32_t *f = P->cur+3*t;
        for (int k = 0; k < 3; k++) {
            const double *p = P->pos+2*(size_t)f[k]; if (f[k] == u) continue;
            box[0] = fmin(box[0], p[0]); box[1] = fmin(box[1], p[1]); box[2] = fmax(box[2], p[0]); box[3] = fmax(box[3], p[1]);
        }
        nr++;
    }
    if (!nr) return 0;
    double span = fmax(box[2]-box[0], box[3]-box[1]); if (!(span > 0)) return 0;
    double bufa[2*(64+8)], bufb[2*(64+8)], *poly = bufa, *next = bufb;
    poly[0] = box[0]-span; poly[1] = box[1]-span; poly[2] = box[2]+span; poly[3] = box[1]-span;
    poly[4] = box[2]+span; poly[5] = box[3]+span; poly[6] = box[0]-span; poly[7] = box[3]+span;
    size_t n = 4;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1] && n; ++edge) {
        size_t t = P->incident[edge];
        const int32_t *f = P->cur+3*t;
        int k = f[0] == u ? 0 : f[1] == u ? 1 : 2;
        const double *a = P->pos+2*(size_t)f[(k+1)%3], *b = P->pos+2*(size_t)f[(k+2)%3];
        /* orient(x, a, b) = a x b + x.(a_y - b_y, b_x - a_x) */
        double m2 = 2*margin*.5*P->rest[t][0]*P->rest[t][2];
        if (n+1 > 64) return 0;
        n = pe_clip(poly, n, a[0]*b[1]-a[1]*b[0]-m2, a[1]-b[1], b[0]-a[0], next);
        double *s = poly; poly = next; next = s;
    }
    if (n < 3) return 0;
    double cx = 0, cy = 0; for (size_t i = 0; i < n; i++) { cx += poly[2*i]; cy += poly[2*i+1]; }
    cx /= (double)n; cy /= (double)n;
    /* inside: the target itself; else the nearest boundary point */
    int inside = 1;
    for (size_t i = 0; i < n && inside; i++) {
        const double *p = poly+2*i, *q = poly+2*((i+1)%n);
        inside = (q[0]-p[0])*(target[1]-p[1])-(q[1]-p[1])*(target[0]-p[0]) >= 0;
    }
    double bx = target[0], by = target[1];
    if (!inside) {
        double best = INFINITY;
        for (size_t i = 0; i < n; i++) {
            const double *p = poly+2*i, *q = poly+2*((i+1)%n);
            double ex = q[0]-p[0], ey = q[1]-p[1], l2 = ex*ex+ey*ey;
            double s = l2 > 0 ? ((target[0]-p[0])*ex+(target[1]-p[1])*ey)/l2 : 0; s = fmin(1, fmax(0, s));
            double px = p[0]+s*ex, py = p[1]+s*ey, d = hypot(px-target[0], py-target[1]);
            if (d < best) { best = d; bx = px; by = py; }
        }
    }
    x[0] = bx+.01*(cx-bx); x[1] = by+.01*(cy-by);
    return isfinite(x[0]) && isfinite(x[1]);
}

/* u's alive faces all strictly oriented with u at x */
static int pe_ring_oriented(PePatch *P, int32_t u, const double *x)
{
    double keep[2] = {P->pos[2*(size_t)u], P->pos[2*(size_t)u+1]};
    P->pos[2*(size_t)u] = x[0]; P->pos[2*(size_t)u+1] = x[1];
    int ok = 1;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1] && ok; ++edge) {
        size_t t = P->incident[edge];
        ok = UvGuard_positive(P->pos, P->cur+3*t);
    }
    P->pos[2*(size_t)u] = keep[0]; P->pos[2*(size_t)u+1] = keep[1];
    return ok;
}

/* the energy of u's faces in their original form (the ones with a meaningful rest triangle), with its gradient; INFINITY
 * when any alive face of u is not strictly oriented */
static double pe_vertex_energy(PePatch *P, int32_t u, double grad[2])
{
    double e = 0; if (grad) grad[0] = grad[1] = 0;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        const int32_t *f = P->cur+3*t;
        if (!UvGuard_positive(P->pos, f)) return INFINITY;
        const int32_t *o = P->orig+3*t;
        if (o[0] != f[0] || o[1] != f[1] || o[2] != f[2]) continue;
        int k = f[0] == u ? 0 : f[1] == u ? 1 : 2;
        e += pe_face_energy(P->pos, f, P->rest[t], k, grad);
    }
    return e;
}

/* one Newton step (finite-difference Hessian of the analytic gradient) on u alone, with a line search that keeps every
 * face of u oriented and decreases its energy; returns 1 when it moved */
static int pe_smooth_vertex(PePatch *P, int32_t u)
{
    double *x = P->pos+2*(size_t)u, g[2], e = pe_vertex_energy(P, u, g);
    if (!isfinite(e) || e <= 0) return 0;
    double scale = 0; size_t nr = 0;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        scale += sqrt(P->rest[t][0]*P->rest[t][2]); nr++;
    }
    if (!nr) return 0;
    scale /= (double)nr;
    double h = 1e-6*scale, H[2][2], x0[2] = {x[0], x[1]};
    for (int d = 0; d < 2; d++) {
        double gp[2], gm[2];
        x[d] = x0[d]+h; double ep = pe_vertex_energy(P, u, gp);
        x[d] = x0[d]-h; double em = pe_vertex_energy(P, u, gm);
        x[d] = x0[d];
        if (!isfinite(ep) || !isfinite(em)) { H[0][0] = H[1][1] = 1; H[0][1] = H[1][0] = 0; goto step; }
        H[0][d] = (gp[0]-gm[0])/(2*h); H[1][d] = (gp[1]-gm[1])/(2*h);
    }
    {
        double s = .5*(H[0][1]+H[1][0]); H[0][1] = H[1][0] = s;
        double tr = H[0][0]+H[1][1], det = H[0][0]*H[1][1]-s*s, disc = sqrt(fmax(0, .25*tr*tr-det));
        double lmin = .5*tr-disc, lmax = .5*tr+disc;
        if (!(lmin > 1e-12*fmax(lmax, 1e-300))) { double shift = fabs(lmin)+1e-6*fmax(fabs(lmax), 1); H[0][0] += shift; H[1][1] += shift; }
    }
step:;
    double det = H[0][0]*H[1][1]-H[0][1]*H[1][0];
    if (!(fabs(det) > 0)) return 0;
    double p[2] = {-(H[1][1]*g[0]-H[0][1]*g[1])/det, -(-H[1][0]*g[0]+H[0][0]*g[1])/det};
    if (!(p[0]*g[0]+p[1]*g[1] < 0)) {   /* not a descent direction: the gradient, scaled to a tenth of the ring */
        double gn = hypot(g[0], g[1]); if (!(gn > 0)) return 0;
        p[0] = -g[0]/gn*.1*scale; p[1] = -g[1]/gn*.1*scale;
    }
    for (int halving = 0; halving < 30; halving++) {
        double a = ldexp(1.0, -halving);
        x[0] = x0[0]+a*p[0]; x[1] = x0[1]+a*p[1];
        double en = pe_vertex_energy(P, u, NULL);
        if (en < e) return 1;
    }
    x[0] = x0[0]; x[1] = x0[1];
    return 0;
}

/* re-insert u (the split of the collapse u -> v): its ring kernel, nearest its target, with the shrinking margins and,
 * as the paper's guarantee, a point near v in the sector of u's ring; returns 0 on success */
static int pe_place(PePatch *P, int32_t u, int32_t v, double floor, size_t *fallbacks)
{
    double x[2];
    for (double margin = 2*floor; margin >= floor*1e-6; margin *= .125)
        if (pe_kernel_point(P, u, margin, P->target+2*(size_t)u, x) && pe_ring_oriented(P, u, x)) {
            P->pos[2*(size_t)u] = x[0]; P->pos[2*(size_t)u+1] = x[1]; return 0;
        }
    if (pe_kernel_point(P, u, 0, P->target+2*(size_t)u, x) && pe_ring_oriented(P, u, x)) {
        P->pos[2*(size_t)u] = x[0]; P->pos[2*(size_t)u+1] = x[1]; return 0;
    }
    (*fallbacks)++;
    double len = 0; size_t nl = 0; const double *pv = P->pos+2*(size_t)v;
    for (size_t edge = P->first[u]; edge < P->first[(size_t)u+1]; ++edge) {
        size_t t = P->incident[edge];
        const int32_t *f = P->cur+3*t;
        for (int k = 0; k < 3; k++) if (f[k] != u && f[k] != v) { len += hypot(P->pos[2*(size_t)f[k]]-pv[0], P->pos[2*(size_t)f[k]+1]-pv[1]); nl++; }
    }
    len = nl ? len/(double)nl : 1;
    for (double eps = .25; eps > 1e-9; eps *= .1)
        for (int a = 0; a < 32; a++) {
            double ang = 2*3.14159265358979323846*a/32;
            x[0] = pv[0]+eps*len*cos(ang); x[1] = pv[1]+eps*len*sin(ang);
            if (pe_ring_oriented(P, u, x)) { P->pos[2*(size_t)u] = x[0]; P->pos[2*(size_t)u+1] = x[1]; return 0; }
        }
    return -1;
}

/* Progressive embedding of one patch; returns 0 when every face ends strictly oriented */
static int pe_patch_embed(PePatch *P, double floor, int sweeps, ProgEmbedStats *st)
{
    /* collapse */
    for (;;) {
        size_t bad = SIZE_MAX;
        for (size_t t = 0; t < P->nf && bad == SIZE_MAX; t++) if (P->alive[t] && !pe_face_ok(P, t, floor)) bad = t;
        if (bad == SIZE_MAX) break;
        int32_t bu = -1, bv = -1; size_t best = SIZE_MAX; double blen = INFINITY;
        int32_t nb[64];
        for (int k = 0; k < 3; k++) {
            int32_t u = P->cur[3*bad+(size_t)k];
            if (!P->free[u] || !P->present[u]) continue;
            size_t n = pe_mark_link(P,u,nb,P->link_u);
            int open = pe_link_open(nb,n,P->link_u);
            for (size_t q = 0; n<64 && q < n; q++) {
                int32_t v = nb[q];
                int legal=pe_test_link(P,u,v,open);
                if (!legal) continue;
                size_t cost = pe_collapse_cost(P, u, v, floor, best);
                if (cost>best) continue;
                double len = hypot(P->pos[2*(size_t)u]-P->pos[2*(size_t)v], P->pos[2*(size_t)u+1]-P->pos[2*(size_t)v+1]);
                if (cost < best || (cost == best && len < blen)) { best = cost; blen = len; bu = u; bv = v; }
            }
            pe_link_clear(nb,n,P->link_u);
        }
        if (bu < 0) return 1;   /* every vertex of an invalid face fixed, or no legal collapse: grow the patch */
        if (pe_collapse(P, bu, bv)) return -1;
        pe_reindex(P);
        st->collapses++;
    }
    /* re-insert in the reverse order; smooth each new vertex and its free ring */
    int32_t nb[64];
    for (size_t h = P->nh; h-- > 0;) {
        int32_t u = P->hu[h], v = P->hv[h];
        size_t end = h+1 < P->nh ? P->hfirst[h+1] : P->nlist;
        for (size_t i = P->hfirst[h]; i < end; i++) {
            int32_t e = P->hlist[i];
            if (e < 0) P->alive[(size_t)(-1-e)] = 1;
            else P->cur[e] = u;
        }
        P->present[u] = 1;
        pe_reindex(P);
        if (pe_place(P, u, v, floor, &st->kernel_fallbacks)) return 1;
        st->splits++;
        pe_smooth_vertex(P, u);
        size_t n = pe_neighbours(P, u, nb, 64);
        for (size_t q = 0; q < n; q++) if (P->free[nb[q]] && P->present[nb[q]]) pe_smooth_vertex(P, nb[q]);
        pe_smooth_vertex(P, u);
    }
    P->nh = 0; P->nlist = 0;
    for (int s = 0; s < sweeps; s++) {
        int moved = 0;
        for (size_t v = 0; v < P->nv; v++) if (P->free[v]) moved |= pe_smooth_vertex(P, (int32_t)v);
        if (!moved) break;
    }
    for (size_t t = 0; t < P->nf; t++) if (!UvGuard_positive(P->pos, P->cur+3*t)) return 1;
    return 0;
}

/* ---- the repair ------------------------------------------------------------------------------------------------- */

/* the faces within `rings` vertex rings of the cluster seeded at face `seed` (the cluster grows by every invalid face
 * the rings reach), stamped with m->stamp; returns their number, or SIZE_MAX past cap */
static size_t pe_gather(ProgEmbedMesh m, size_t seed, int rings, size_t cap, int32_t *list)
{
    uint32_t s = ++m->stamp;
    size_t n = 0, done = 0; list[n++] = (int32_t)seed; m->face_mark[seed] = s;
    /* level by level from the invalid faces; an invalid face reached later restarts its own rings */
    int32_t *depth = list+cap;   /* [cap] the ring of each listed face */
    depth[0] = 0;
    while (done < n) {
        size_t t = (size_t)list[done]; int d = depth[done]; done++;
        if (d >= rings) continue;
        const int32_t *f = m->faces+3*t;
        for (int k = 0; k < 3; k++) {
            size_t v = (size_t)f[k];
            for (size_t i = m->vf_first[v]; i < m->vf_first[v+1]; i++) {
                size_t g = (size_t)m->vf[i];
                if (m->face_mark[g] == s) continue;
                if (n == cap) return SIZE_MAX;
                m->face_mark[g] = s; list[n] = (int32_t)g; depth[n] = m->invalid[g] ? 0 : d+1; n++;
            }
        }
    }
    return n;
}

/* Discardable SLIM endpoint only. A failed patch is not enough to reject
 * a step. Another seed can grow through it and repair the inverted face.
 *
 * Bound an inverted face's vertex-connected component by an interval of
 * face indices. ProgEmbed_mesh_new appends each vertex's incident faces
 * in increasing order. Close the interval under the first and last
 * incident faces of every vertex it contains. All vertices in a closed
 * interval are absent outside it. A patch grows from its seed by vertex
 * adjacency only. After the interval ends no further seed can move a
 * vertex of the witness. Recheck orientation there, including any
 * intervening repairs. If closing the interval is expensive, use the
 * ordinary walk to its end. No change to the acceptance predicate.
 */
/* A future patch can move one of this inverted face's vertices only if
 * the patch contains the face. Trace that face back to a possible seed.
 * In pe_gather every discovery, in either direction on the undirected
 * face incidence graph, lies at most max_ring edges from an initially
 * invalid face. An invalid face resets the depth even after it is done.
 * We therefore take the closure of ALL invalid faces in those balls.
 * If none is still a seed, the witness cannot be repaired in this step.
 *
 * This is a conservative superset. pe_gather stamps on first discovery
 * and can stop short of this closure. Do not reuse pe_gather as if it
 * were symmetric. Excessive work, or an unprocessed invalid face, gives
 * no proof. All temporary bits are restored and the stamp is untouched.
 * The caller is single-threaded within this ProgEmbedMesh, as for gather. */
static int pe_sealed_failure(ProgEmbedMesh m, size_t w, int radius, const uint8_t *done)
{
    enum { BALL = 2048, ROOTS = 64, WORK = 16384, BAD = 1, SEEN = 2, ROOT = 4 };
    if (radius < 0 || radius > 16 || !done[w] || !m->invalid[w] ||
        w > INT32_MAX || m->nf > INT32_MAX) return 0;
    int32_t queue[BALL], source[ROOTS];
    size_t count = 1, cost = 0;
    source[0] = (int32_t)w;
    m->invalid[w] |= ROOT;
    int sealed = 1;
    for (size_t r = 0; r < count && sealed; ++r) {
        size_t n = 1, head = 0;
        queue[0] = source[r];
        m->invalid[queue[0]] |= SEEN;
        for (int d = 0; d < radius && head < n; ++d) {
            size_t end = n;
            while (head < end) {
                size_t t = (size_t)queue[head++];
                for (size_t k = 0; k < 3; ++k) {
                    size_t v = (size_t)m->faces[3*t+k];
                    for (size_t i = m->vf_first[v]; i < m->vf_first[v+1]; ++i) {
                        size_t f = (size_t)m->vf[i];
                        if (m->invalid[f] & SEEN) continue;
                        if (n == BALL || ++cost > WORK) { sealed = 0; goto clean_ball; }
                        queue[n++] = (int32_t)f;
                        m->invalid[f] |= SEEN;
                        if (!(m->invalid[f] & BAD) || (m->invalid[f] & ROOT)) continue;
                        if (!done[f] || count == ROOTS) { sealed = 0; goto clean_ball; }
                        source[count++] = (int32_t)f;
                        m->invalid[f] |= ROOT;
                    }
                }
            }
        }
clean_ball:
        for (size_t j = 0; j < n; ++j) m->invalid[queue[j]] &= (uint8_t)~SEEN;
    }
    for (size_t j = 0; j < count; ++j) m->invalid[source[j]] &= (uint8_t)~ROOT;
    return sealed;
}

static size_t pe_interval_end(ProgEmbedMesh m, size_t witness)
{
    size_t lo = witness, hi = witness+1, left = lo, right = lo;
    while (lo < left || right < hi) {
        size_t t = lo < left ? --left : right++;
        for (size_t k = 0; k < 3; ++k) {
            size_t v = (size_t)m->faces[3*t+k];
            size_t a = (size_t)m->vf[m->vf_first[v]];
            size_t b = (size_t)m->vf[m->vf_first[v+1]-1]+1;
            if (a < lo) lo = a;
            if (b > hi) hi = b;
        }
        if (hi-lo > 65536 || hi == m->nf) return m->nf;
    }
    return hi;
}

static int pe_repair_impl(Arena_T arena, ProgEmbedMesh m, const double *rest, double *uv, const double *target,
                     const uint8_t *fixed, const ProgEmbedParams *p, ProgEmbedStats *st, int discardable, size_t b0, size_t e0, uint8_t *shared)
{
    double started = ves_clock_sec();
    memset(st, 0, sizeof *st);
    if (!m || !rest || !uv || !p) return -1;
    if (!m->nf) return 0;
    size_t n_bad = 0;
    for (size_t t=b0; t<e0; ++t) { m->invalid[t] = !pe_valid(uv, m->faces+3*t, rest+3*t, p->det_floor); n_bad += m->invalid[t]; }
    st->invalid_in = n_bad;
    if (!n_bad) { st->seconds = ves_clock_sec()-started; return 0; }
    Arena_Mark mark = Arena_save(arena);
    size_t cap = p->max_patch_faces ? p->max_patch_faces : 1;
    int32_t *list = ARENA_ALLOC(arena, 2*cap*sizeof *list);
    uint8_t *done = shared ? shared : ARENA_CALLOC(arena, m->nf, 1);
    int rc = 0;

    size_t witness = SIZE_MAX, end = SIZE_MAX;
    for (size_t seed=b0; seed<e0; seed++) {
        if (seed == end) {
            if (!UvGuard_positive(uv, m->faces+3*witness)) {
                Arena_restore(arena,mark);
                st->seconds = ves_clock_sec()-started;
                st->invalid_out = SIZE_MAX;
                return 1;
            }
            end = witness = SIZE_MAX;
        }
        if (!m->invalid[seed] || done[seed]) continue;
        int repaired = 0; size_t last_nf = 0;
        for (int rings = p->first_ring; rings <= p->max_ring && !repaired; rings += 2) {
            size_t nf = pe_gather(m, seed, rings, cap, list);
            if (nf == SIZE_MAX) { last_nf = cap; break; }
            last_nf = nf;
            uint32_t s = m->stamp;
            Arena_Mark pm = Arena_save(arena);
            /* the patch's vertices: free when every face of theirs is in the patch and nothing fixes them */
            size_t nv = 0; int32_t *glob = ARENA_ALLOC(arena, 3*nf*sizeof *glob);
            for (size_t i = 0; i < nf; i++) {
                const int32_t *f = m->faces+3*(size_t)list[i];
                for (int k = 0; k < 3; k++) if (m->local[f[k]] < 0) { m->local[f[k]] = (int32_t)nv; glob[nv++] = f[k]; }
            }
            PePatch P; memset(&P, 0, sizeof P);
            P.nv = nv; P.nf = nf;
            P.first = ARENA_ALLOC(arena, (nv+1)*sizeof *P.first);
            P.incident = ARENA_ALLOC(arena, 3*nf*sizeof *P.incident);
            P.link_u = ARENA_CALLOC(arena,nv ? nv : 1,1);
            P.link_v = ARENA_CALLOC(arena,nv ? nv : 1,1);
            P.pos = ARENA_ALLOC(arena, 2*nv*sizeof *P.pos); P.target = ARENA_ALLOC(arena, 2*nv*sizeof *P.target);
            P.free = ARENA_CALLOC(arena, nv, 1); P.present = ARENA_ALLOC(arena, nv);
            P.orig = ARENA_ALLOC(arena, 3*nf*sizeof *P.orig); P.cur = ARENA_ALLOC(arena, 3*nf*sizeof *P.cur);
            P.alive = ARENA_ALLOC(arena, nf); P.rest = ARENA_ALLOC(arena, nf*sizeof *P.rest);
            P.hu = ARENA_ALLOC(arena, (nv ? nv : 1)*sizeof *P.hu); P.hv = ARENA_ALLOC(arena, (nv ? nv : 1)*sizeof *P.hv);
            P.hfirst = ARENA_ALLOC(arena, (nv ? nv : 1)*sizeof *P.hfirst);
            int any_free = 0;
            for (size_t i = 0; i < nv; i++) {
                size_t g = (size_t)glob[i];
                P.pos[2*i] = uv[2*g]; P.pos[2*i+1] = uv[2*g+1];
                P.target[2*i] = target ? target[2*g] : uv[2*g]; P.target[2*i+1] = target ? target[2*g+1] : uv[2*g+1];
                P.present[i] = 1;
                int all_in = !(fixed && fixed[g]);
                for (size_t q = m->vf_first[g]; q < m->vf_first[g+1] && all_in; q++) all_in = m->face_mark[m->vf[q]] == s;
                P.free[i] = (uint8_t)all_in; any_free |= all_in;
            }
            for (size_t i = 0; i < nf; i++) {
                size_t t = (size_t)list[i];
                for (int k = 0; k < 3; k++) P.orig[3*i+(size_t)k] = P.cur[3*i+(size_t)k] = m->local[m->faces[3*t+(size_t)k]];
                P.alive[i] = 1; P.rest[i] = rest+3*t;
            }
            /* the strategies in order, each from the patch as gathered: progressive embedding and Total Lifted Content
             * (tlc_first swaps them) */
            double *pos0 = ARENA_ALLOC(arena, 2*nv*sizeof *pos0); memcpy(pos0, P.pos, 2*nv*sizeof *pos0);
            int r = 1;
            for (int strategy = 0; strategy < 2 && r == 1 && any_free; strategy++) {
                int use_tlc = (strategy == 0) == (p->tlc_first != 0);
                if (use_tlc && !p->tlc) continue;
                memcpy(P.pos, pos0, 2*nv*sizeof *pos0); memcpy(P.cur, P.orig, 3*nf*sizeof *P.cur);
                memset(P.alive, 1, nf); memset(P.present, 1, nv); P.nh = 0; P.nlist = 0;
                pe_reindex(&P);
                if (!use_tlc) { r = pe_patch_embed(&P, p->det_floor, p->smooth_sweeps, st); continue; }
                TlcStats ts; st->tlc_tries++;
                int tr = tlc_private_patch(nv, nf, P.orig, P.rest, P.pos, P.free, p->tlc_alpha, p->tlc_sweeps, &ts);
                if (tr < 0) { r = -1; break; }
                if (tr) continue;
                for (int sweep = 0; sweep < p->smooth_sweeps; sweep++) {   /* the untangled map's quality, never inverting */
                    int moved = 0;
                    for (size_t v = 0; v < nv; v++) if (P.free[v]) moved |= pe_smooth_vertex(&P, (int32_t)v);
                    if (!moved) break;
                }
                r = 0;
                for (size_t t = 0; t < nf && !r; t++) r = !UvGuard_positive(P.pos, P.cur+3*t);
                st->tlc_repaired += r == 0;
            }
            if (r == 0) {
                for (size_t i = 0; i < nv; i++) if (P.free[i]) { uv[2*(size_t)glob[i]] = P.pos[2*i]; uv[2*(size_t)glob[i]+1] = P.pos[2*i+1]; }
                for (size_t i = 0; i < nf; i++) done[list[i]] = 1;
                repaired = 1; st->patches++;
                if (nf > st->patch_faces_max) st->patch_faces_max = nf;
            } else if (rings+2 <= p->max_ring) st->grown++;
            free(P.hlist);
            for (size_t i = 0; i < nv; i++) m->local[glob[i]] = -1;
            Arena_restore(arena, pm);
            if (r < 0) { rc = -1; break; }
        }
        if (rc < 0) break;
        if (!repaired) {   /* the invalid faces of the last attempted patch are this failure's: not seeds again */
            st->patches_failed++; done[seed] = 1;
            for (size_t i = 0; i < last_nf; i++) if (m->invalid[list[i]]) done[list[i]] = 1;
            if (discardable) {
                /* A low determinant can fail the patch filter but pass the
                 * final orientation test. Only a nonpositive face counts. */
                for (size_t i = 0; i < last_nf; ++i) {
                    size_t f = (size_t)list[i];
                    if (!UvGuard_positive(uv,m->faces+3*f)) {
                        if (pe_sealed_failure(m,f,p->max_ring,done)) {
                            Arena_restore(arena,mark);
                            st->seconds = ves_clock_sec()-started;
                            st->invalid_out = SIZE_MAX;
                            return 1;
                        }
                        if (witness != SIZE_MAX) break;
                        size_t stop = pe_interval_end(m,f);
                        if (stop <= seed) stop = seed+1;
                        witness = f;
                        end = stop;
                        break;
                    }
                }
            }
        }
    }
    Arena_restore(arena, mark);
    if (rc < 0) return -1;
    st->invalid_out = 0;
    for (size_t t=b0; t<e0; ++t) st->invalid_out += !UvGuard_positive(uv, m->faces+3*t);
    st->seconds = ves_clock_sec()-started;
    return st->invalid_out ? 1 : 0;
}

int ProgEmbed_no_seeds(const int32_t *faces,const double *rest,const double *uv,
                       double floor,size_t begin,size_t end)
{
    for (size_t t=begin;t<end;++t) if (!pe_valid(uv,faces+3*t,rest+3*t,floor)) return 0;
    return 1;
}

int ProgEmbed_try_step(Arena_T arena, ProgEmbedMesh m, const double *rest, double *uv,
                       const ProgEmbedParams *p, ProgEmbedStats *st)
{
    return pe_repair_impl(arena,m,rest,uv,NULL,NULL,p,st,1,0,m?m->nf:0,NULL);
}
/* Internal to the trial solver. The caller has verified that each span is a
 * closed interval of the vertex incidence graph and that the ordered spans
 * cover the whole mesh. All patches stay inside their own span. Preserve
 * seed order there, including invalid faces which have already been visited.
 * Separate workers can share the adjacency arrays. The writable partitions
 * (uv, local, invalid, done and face_mark) are disjoint.
 *
 * A worker uses a private copy of the stamp. Equal stamps in disconnected
 * regions are safe. After the join the global stamp exceeds or equals every
 * stamp a worker issued, so a subsequent serial gather also starts fresh.
 * As before, the caller discards every byte of a failed endpoint.
 */
#include "../common/ves_pool.h"

typedef struct {
    ProgEmbedMesh mesh;
    const ProgEmbedSpan *span;
    const double *rest;
    double *uv;
    const ProgEmbedParams *p;
    uint8_t *done;
    ProgEmbedStats sums[12];
    uint32_t last[12];
    int status;
} PeClosed;

static void pe_closed_merge(ProgEmbedStats *d,const ProgEmbedStats *s)
{
    d->invalid_in+=s->invalid_in;
    d->patches+=s->patches;
    d->patches_failed+=s->patches_failed;
    d->grown+=s->grown;
    d->collapses+=s->collapses;
    d->splits+=s->splits;
    d->kernel_fallbacks+=s->kernel_fallbacks;
    d->tlc_tries+=s->tlc_tries;
    d->tlc_repaired+=s->tlc_repaired;
    if (s->patch_faces_max>d->patch_faces_max) d->patch_faces_max=s->patch_faces_max;
}

static void pe_closed_batch(void *ctx,size_t b,size_t e,int slot)
{
    PeClosed *x=ctx;
    int stop;
#pragma omp critical(pe_closed_result)
    { stop=x->status; }
    if (stop) return;
    struct ProgEmbedMesh view=*x->mesh;
    ProgEmbedStats batch;
    Arena_T volatile hold=NULL;
    volatile int rc=-2;
    TRY
        hold=Arena_new_sized(262144);
        rc=pe_repair_impl(hold,&view,x->rest,x->uv,NULL,NULL,x->p,&batch,1,
                          x->span[b].first,x->span[e-1].end,x->done);
    EXCEPT(Arena_Failed)
        rc=-2;
    END_TRY;
    Arena_T tmp=hold;
    if (tmp) Arena_dispose(&tmp);
    if (rc!=-2) {
        if (view.stamp>x->last[slot]) x->last[slot]=view.stamp;
        pe_closed_merge(x->sums+slot,&batch);
    }
    if (rc) {
#pragma omp critical(pe_closed_result)
        { if (!x->status || rc<x->status) x->status=rc; }
    }
}

static int pe_closed_same(const ProgEmbedStats *a,const ProgEmbedStats *b)
{
    return a->invalid_in==b->invalid_in && a->invalid_out==b->invalid_out &&
           a->patches==b->patches && a->patches_failed==b->patches_failed &&
           a->grown==b->grown && a->collapses==b->collapses && a->splits==b->splits &&
           a->kernel_fallbacks==b->kernel_fallbacks && a->tlc_tries==b->tlc_tries &&
           a->tlc_repaired==b->tlc_repaired && a->patch_faces_max==b->patch_faces_max;
}

int ProgEmbed_closed_step(Arena_T arena,ProgEmbedMesh m,const double *rest,double *uv,
                          const ProgEmbedParams *p,ProgEmbedStats *st,
                          const ProgEmbedSpan *span,size_t count,int helpers,int audit,int *used)
{
    *used=0;
    if (!m || !rest || !uv || !p || !span || count<2 || helpers<1 ||
        m->nf>INT32_MAX || !m->nf || span[0].first || span[count-1].end!=m->nf ||
        p->max_ring>12 || p->first_ring<0 || p->first_ring>p->max_ring ||
        p->max_patch_faces>1024 || m->nf>(UINT32_MAX/7))
        return ProgEmbed_try_step(arena,m,rest,uv,p,st);
    double start=ves_clock_sec();
    PeClosed x={0};
    x.mesh=m;x.span=span;x.rest=rest;x.uv=uv;x.p=p;
    x.done=calloc(m->nf,1);
    if (!x.done) return ProgEmbed_try_step(arena,m,rest,uv,p,st);
    double *before=NULL;
    if (audit) {
        before=malloc(2*m->nv*sizeof *before);
        if (!before) { free(x.done); RAISE(Arena_Failed); }
        memcpy(before,uv,2*m->nv*sizeof *before);
    }
    if (m->stamp>UINT32_MAX-7*m->nf) {
        memset(m->face_mark,0,m->nf*sizeof *m->face_mark);
        m->stamp=0;
    }
    if (helpers>11) helpers=11;
    size_t chunk=1+count/(size_t)(64*(1+helpers));
    if (chunk>24) chunk=24;
    int slots=VesPool_run(count,chunk,pe_closed_batch,&x,helpers);
    free(x.done);
    if (x.status==-2) { free(before); RAISE(Arena_Failed); }
    memset(st,0,sizeof *st);
    for (int i=0;i<slots;++i) {
        pe_closed_merge(st,x.sums+i);
        if (m->stamp<x.last[i]) m->stamp=x.last[i];
    }
    *used=slots;
    if (x.status) st->invalid_out=SIZE_MAX;
    st->seconds=ves_clock_sec()-start;
    if (before) {
        /* Compare the disposition of unusable trials. Successful ones
           must also have identical coordinates and patch counters. */
        TRY
            ProgEmbedStats baseline;
            if (m->stamp>UINT32_MAX-7*m->nf) {
                memset(m->face_mark,0,m->nf*sizeof *m->face_mark);
                m->stamp=0;
            }
            int rc=ProgEmbed_try_step(arena,m,rest,before,p,&baseline);
            if (rc!=x.status || (!rc && (!pe_closed_same(st,&baseline) ||
                                       memcmp(before,uv,2*m->nv*sizeof *before)))) {
                fprintf(stderr,"[layer audit FAILED] independent patch ranges differ\n");
                abort();
            }
        FINALLY
            free(before);
        END_TRY;
    }
    return x.status;
}

#endif
