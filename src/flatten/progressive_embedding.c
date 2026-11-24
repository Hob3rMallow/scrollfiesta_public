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

void ProgEmbed_default_params(ProgEmbedParams *p)
{
    p->det_floor = 1e-3;
    p->first_ring = 2;
    p->max_ring = 8;
    p->max_patch_faces = 1024;   /* the patch queries scan the patch: bounded work per repair */
    p->smooth_sweeps = 4;
    p->tlc = 1; p->tlc_first = 0; p->tlc_sweeps = 200; p->tlc_alpha = 1e-4;
}

ProgEmbedMesh ProgEmbed_mesh_new(Arena_T arena, const int32_t *faces, size_t nf, size_t nv)
{
    ProgEmbedMesh m = ARENA_CALLOC(arena, 1, sizeof *m);
    m->nv = nv; m->nf = nf; m->faces = faces;
    m->vf_first = ARENA_CALLOC(arena, nv+1, sizeof *m->vf_first);
    m->vf = ARENA_ALLOC(arena, (nf ? 3*nf : 1)*sizeof *m->vf);
    m->boundary = ARENA_CALLOC(arena, nv ? nv : 1, 1);
    m->face_mark = ARENA_CALLOC(arena, nf ? nf : 1, sizeof *m->face_mark);
    m->local = ARENA_ALLOC(arena, (nv ? nv : 1)*sizeof *m->local);
    m->invalid = ARENA_CALLOC(arena, nf ? nf : 1, 1);
    for (size_t v = 0; v < nv; v++) m->local[v] = -1;
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) {
        int32_t v = faces[3*t+(size_t)k];
        if (v < 0 || (size_t)v >= nv) return NULL;
        m->vf_first[(size_t)v+1]++;
    }
    for (size_t v = 0; v < nv; v++) m->vf_first[v+1] += m->vf_first[v];
    size_t *fill = ARENA_CALLOC(arena, nv ? nv : 1, sizeof *fill);
    for (size_t t = 0; t < nf; t++) for (int k = 0; k < 3; k++) {
        size_t v = (size_t)faces[3*t+(size_t)k];
        m->vf[m->vf_first[v]+fill[v]++] = (int32_t)t;
    }
    /* a vertex is on the boundary when one of its edges has a single face */
    for (size_t v = 0; v < nv && !m->boundary[v]; v++) {
        for (size_t i = m->vf_first[v]; i < m->vf_first[v+1] && !m->boundary[v]; i++) {
            const int32_t *f = faces+3*(size_t)m->vf[i];
            for (int k = 0; k < 3 && !m->boundary[v]; k++) {
                int32_t w = f[k]; if ((size_t)w == v) continue;
                size_t count = 0;
                for (size_t q = m->vf_first[v]; q < m->vf_first[v+1]; q++) {
                    const int32_t *g = faces+3*(size_t)m->vf[q];
                    count += g[0] == w || g[1] == w || g[2] == w;
                }
                if (count == 1) m->boundary[v] = 1;
            }
        }
    }
    return m;
}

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

size_t ProgEmbed_count_invalid(ProgEmbedMesh m, const double *rest, const double *uv, double det_floor)
{
    size_t n = 0;
    for (size_t t = 0; t < m->nf; t++) n += !pe_valid(uv, m->faces+3*t, rest+3*t, det_floor);
    return n;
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
} PePatch;

static int pe_has(const int32_t *f, int32_t v) { return f[0] == v || f[1] == v || f[2] == v; }

static int pe_face_ok(const PePatch *P, size_t t, double floor)
{
    return pe_valid(P->pos, P->cur+3*t, P->rest[t], floor);
}

/* the distinct neighbours of u over the alive faces into P->nbr; returns their number */
static size_t pe_neighbours(PePatch *P, int32_t u, int32_t *out, size_t cap)
{
    size_t n = 0;
    for (size_t t = 0; t < P->nf; t++) {
        if (!P->alive[t] || !pe_has(P->cur+3*t, u)) continue;
        for (int k = 0; k < 3; k++) {
            int32_t w = P->cur[3*t+(size_t)k]; if (w == u) continue;
            size_t q = 0; while (q < n && out[q] != w) q++;
            if (q == n && n < cap) out[n++] = w;
        }
    }
    return n;
}

/* an edge (a, b) on the current boundary: one alive face holds it */
static int pe_boundary_edge(const PePatch *P, int32_t a, int32_t b)
{
    size_t n = 0;
    for (size_t t = 0; t < P->nf; t++) n += P->alive[t] && pe_has(P->cur+3*t, a) && pe_has(P->cur+3*t, b);
    return n == 1;
}

static int pe_on_boundary(PePatch *P, int32_t u, int32_t *scratch, size_t cap)
{
    size_t n = pe_neighbours(P, u, scratch, cap);
    for (size_t q = 0; q < n; q++) if (pe_boundary_edge(P, u, scratch[q])) return 1;
    return 0;
}

/* the link condition of the half-edge collapse u -> v, and no pinch of two boundary vertices across the interior */
static int pe_collapse_legal(PePatch *P, int32_t u, int32_t v)
{
    int32_t nu[64], nv_[64], opp[4]; size_t no = 0;
    size_t a = pe_neighbours(P, u, nu, 64), b = pe_neighbours(P, v, nv_, 64);
    if (a >= 64 || b >= 64) return 0;
    for (size_t t = 0; t < P->nf; t++) {
        const int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u) || !pe_has(f, v)) continue;
        if (no == 4) return 0;
        opp[no++] = f[0] != u && f[0] != v ? f[0] : f[1] != u && f[1] != v ? f[1] : f[2];
    }
    if (!no) return 0;
    size_t common = 0;
    for (size_t i = 0; i < a; i++) for (size_t j = 0; j < b; j++) if (nu[i] == nv_[j]) {
        int in = 0; for (size_t q = 0; q < no; q++) in |= opp[q] == nu[i];
        if (!in) return 0;
        common++;
    }
    if (common != no) return 0;
    if (pe_on_boundary(P, u, nu, 64) && pe_on_boundary(P, v, nv_, 64) && !pe_boundary_edge(P, u, v)) return 0;
    return 1;
}

/* the invalid faces among u's faces if u moved onto v's position (faces holding both die) */
static size_t pe_collapse_cost(PePatch *P, int32_t u, int32_t v, double floor)
{
    size_t bad = 0;
    for (size_t t = 0; t < P->nf; t++) {
        const int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u) || pe_has(f, v)) continue;
        int32_t g[3] = {f[0] == u ? v : f[0], f[1] == u ? v : f[1], f[2] == u ? v : f[2]};
        bad += !pe_valid(P->pos, g, P->rest[t], floor);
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
    for (size_t t = 0; t < P->nf; t++) {
        int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u)) continue;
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
    for (size_t t = 0; t < P->nf; t++) {
        const int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u)) continue;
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
    for (size_t t = 0; t < P->nf && n; t++) {
        const int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u)) continue;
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
    for (size_t t = 0; t < P->nf && ok; t++) if (P->alive[t] && pe_has(P->cur+3*t, u)) ok = UvGuard_positive(P->pos, P->cur+3*t);
    P->pos[2*(size_t)u] = keep[0]; P->pos[2*(size_t)u+1] = keep[1];
    return ok;
}

/* the energy of u's faces in their original form (the ones with a meaningful rest triangle), with its gradient; INFINITY
 * when any alive face of u is not strictly oriented */
static double pe_vertex_energy(PePatch *P, int32_t u, double grad[2])
{
    double e = 0; if (grad) grad[0] = grad[1] = 0;
    for (size_t t = 0; t < P->nf; t++) {
        const int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u)) continue;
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
    for (size_t t = 0; t < P->nf; t++) if (P->alive[t] && pe_has(P->cur+3*t, u)) { scale += sqrt(P->rest[t][0]*P->rest[t][2]); nr++; }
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
    for (size_t t = 0; t < P->nf; t++) {
        const int32_t *f = P->cur+3*t;
        if (!P->alive[t] || !pe_has(f, u)) continue;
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
            size_t n = pe_neighbours(P, u, nb, 64);
            for (size_t q = 0; q < n; q++) {
                int32_t v = nb[q];
                if (!pe_collapse_legal(P, u, v)) continue;
                size_t cost = pe_collapse_cost(P, u, v, floor);
                double len = hypot(P->pos[2*(size_t)u]-P->pos[2*(size_t)v], P->pos[2*(size_t)u+1]-P->pos[2*(size_t)v+1]);
                if (cost < best || (cost == best && len < blen)) { best = cost; blen = len; bu = u; bv = v; }
            }
        }
        if (bu < 0) return 1;   /* every vertex of an invalid face fixed, or no legal collapse: grow the patch */
        if (pe_collapse(P, bu, bv)) return -1;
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

int ProgEmbed_repair(Arena_T arena, ProgEmbedMesh m, const double *rest, double *uv, const double *target,
                     const uint8_t *fixed, const ProgEmbedParams *p, ProgEmbedStats *st)
{
    double started = ves_clock_sec();
    memset(st, 0, sizeof *st);
    if (!m || !rest || !uv || !p) return -1;
    if (!m->nf) return 0;
    size_t n_bad = 0;
    for (size_t t = 0; t < m->nf; t++) { m->invalid[t] = !pe_valid(uv, m->faces+3*t, rest+3*t, p->det_floor); n_bad += m->invalid[t]; }
    st->invalid_in = n_bad;
    if (!n_bad) { st->seconds = ves_clock_sec()-started; return 0; }
    Arena_Mark mark = Arena_save(arena);
    size_t cap = p->max_patch_faces ? p->max_patch_faces : 1;
    int32_t *list = ARENA_ALLOC(arena, 2*cap*sizeof *list);
    uint8_t *done = ARENA_CALLOC(arena, m->nf, 1);
    int rc = 0;
    for (size_t seed = 0; seed < m->nf; seed++) {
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
                if (!use_tlc) { r = pe_patch_embed(&P, p->det_floor, p->smooth_sweeps, st); continue; }
                TlcStats ts; st->tlc_tries++;
                int tr = TlcUntangle_patch(nv, nf, P.orig, P.rest, P.pos, P.free, p->tlc_alpha, p->tlc_sweeps, &ts);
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
        }
    }
    Arena_restore(arena, mark);
    if (rc < 0) return -1;
    st->invalid_out = 0;
    for (size_t t = 0; t < m->nf; t++) st->invalid_out += !UvGuard_positive(uv, m->faces+3*t);
    st->seconds = ves_clock_sec()-started;
    return st->invalid_out ? 1 : 0;
}

/* ---- selftest --------------------------------------------------------------------------------------------------- */

static void pe_rest_from(const double *xy, const int32_t *faces, size_t nf, double *rest)
{
    for (size_t t = 0; t < nf; t++) {
        const double *a = xy+2*(size_t)faces[3*t], *b = xy+2*(size_t)faces[3*t+1], *c = xy+2*(size_t)faces[3*t+2];
        double ex = b[0]-a[0], ey = b[1]-a[1], l = hypot(ex, ey), fx = c[0]-a[0], fy = c[1]-a[1];
        rest[3*t] = l; rest[3*t+1] = (fx*ex+fy*ey)/l; rest[3*t+2] = (ex*fy-ey*fx)/l;
    }
}

static size_t pe_grid(size_t W, double *xy, int32_t *faces)
{
    size_t f = 0;
    for (size_t j = 0; j < W; j++) for (size_t i = 0; i < W; i++) { xy[2*(j*W+i)] = (double)i; xy[2*(j*W+i)+1] = (double)j; }
    for (size_t j = 0; j+1 < W; j++) for (size_t i = 0; i+1 < W; i++) {
        int32_t a = (int32_t)(j*W+i), b = a+1, c = a+(int32_t)W+1, d = a+(int32_t)W;
        faces[3*f] = a; faces[3*f+1] = b; faces[3*f+2] = c; f++;
        faces[3*f] = a; faces[3*f+1] = c; faces[3*f+2] = d; f++;
    }
    return f;
}

int ProgEmbed_selftest(void)
{
    int fails = 0;
    ProgEmbedParams p; ProgEmbed_default_params(&p);
    fails += TlcUntangle_selftest();
    for (int test = 0; test < 6; test++) {
        p.tlc_first = test == 5;                                             /* 5: test 1's tangle, TLC first */
        Arena_T a = Arena_new();
        size_t W = test == 1 || test == 5 ? 9 : test == 0 ? 15 : 7, nv = W*W, nf = 2*(W-1)*(W-1);
        double *xy = ARENA_ALLOC(a, 2*nv*sizeof *xy), *uv = ARENA_ALLOC(a, 2*nv*sizeof *uv), *rest = ARENA_ALLOC(a, 3*nf*sizeof *rest);
        int32_t *faces = ARENA_ALLOC(a, 3*nf*sizeof *faces);
        uint8_t *fixed = ARENA_CALLOC(a, nv, 1);
        pe_grid(W, xy, faces); pe_rest_from(xy, faces, nf, rest); memcpy(uv, xy, 2*nv*sizeof *uv);
        ProgEmbedMesh m = ProgEmbed_mesh_new(a, faces, nf, nv);
        if (!m) { fails++; Arena_dispose(&a); continue; }
        const uint8_t *fx = NULL;
        if (test == 0) { uv[2*(7*W+7)] = 9.5; uv[2*(7*W+7)+1] = 7.2; }        /* one interior vertex dragged past two rings */
        if (test == 1 || test == 5) {                                        /* a random tangle inside a fixed square */
            uint32_t r = 12345u;
            for (size_t v = 0; v < nv; v++) {
                size_t i = v%W, j = v/W;
                if (i == 0 || j == 0 || i+1 == W || j+1 == W) { fixed[v] = 1; continue; }
                for (int d = 0; d < 2; d++) { r = r*1664525u+1013904223u; uv[2*v+(size_t)d] += 1.7*((double)(r >> 8)/16777216.0-.5); }
            }
            fx = fixed;
        }
        if (test == 2) { uv[2*(0*W+3)] = 3.0; uv[2*(0*W+3)+1] = 1.6; }       /* a boundary vertex folded over its fan */
        if (test == 4) {                                                     /* unrepairable: an inverted face of fixed vertices */
            uv[2*(2*W+2)] = 2.0; uv[2*(2*W+2)+1] = 3.6;
            for (size_t v = 0; v < nv; v++) fixed[v] = 1;
            fx = fixed;
        }
        double *before = ARENA_ALLOC(a, 2*nv*sizeof *before); memcpy(before, uv, 2*nv*sizeof *before);
        size_t bad = ProgEmbed_count_invalid(m, rest, uv, p.det_floor);
        ProgEmbedStats st;
        int r = ProgEmbed_repair(a, m, rest, uv, NULL, fx, &p, &st);
        size_t after = 0; for (size_t t = 0; t < nf; t++) after += !UvGuard_positive(uv, faces+3*t);
        double far_moved = 0;
        for (size_t v = 0; v < nv; v++) {
            size_t i = v%W, j = v/W; double d = hypot(uv[2*v]-before[2*v], uv[2*v+1]-before[2*v+1]);
            size_t di = i > 7 ? i-7 : 7-i, dj = j > 7 ? j-7 : 7-j;
            if (test == 0 && (di >= 6 || dj >= 6)) far_moved = fmax(far_moved, d);   /* six rings out: never in the patch */
            if (test == 4) far_moved = fmax(far_moved, d);
        }
        int ok;
        if (test == 3) ok = r == 0 && bad == 0 && st.invalid_in == 0 && far_moved == 0;   /* a valid map is left alone */
        else if (test == 4) ok = r == 1 && after > 0 && far_moved == 0 && st.patches_failed > 0;
        else if (test == 5) ok = r == 0 && bad > 0 && after == 0 && st.tlc_repaired > 0;
        else ok = r == 0 && bad > 0 && after == 0 && st.collapses > 0 && st.splits == st.collapses && far_moved < 1e-9;
        if (!ok) {
            fprintf(stderr, "  progressive embedding selftest %d FAILED: rc %d, invalid %zu -> %zu, collapses %zu, splits %zu, patches %zu "
                            "(failed %zu), far vertices moved %.3g\n", test, r, bad, after, st.collapses, st.splits, st.patches, st.patches_failed, far_moved);
            fails++;
        }
        Arena_dispose(&a);
    }
    {   /* trivial input */
        Arena_T a = Arena_new(); ProgEmbedStats st; double uv0[2] = {0, 0};
        ProgEmbedMesh m = ProgEmbed_mesh_new(a, NULL, 0, 1);
        if (!m || ProgEmbed_repair(a, m, uv0, uv0, NULL, NULL, &p, &st) != 0) fails++;
        Arena_dispose(&a);
    }
    fprintf(stderr, "  progressive embedding selftests (drag, tangle, boundary fold, valid, unrepairable, TLC first, empty; TLC): %d failures\n", fails);
    return fails;
}
