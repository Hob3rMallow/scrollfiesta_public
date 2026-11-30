/* Total Lifted Content untangling (Du et al. 2020); see tlc_untangle.h. */
#include "tlc_untangle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/uv_guard.h"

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
static int tlc_step(TlcPatch *P, size_t v)
{
    double *x = P->pos+2*v, g[2], e = tlc_vertex(P, v, g), x0[2] = {x[0], x[1]}, H[2][2];
    if (!isfinite(e)) return 0;
    double scale = 0; size_t n = 0;
    for (size_t i = P->first[v]; i < P->first[v+1]; i++) { const double *r = P->rest[P->list[i]]; scale += sqrt(r[0]*r[2]); n++; }
    if (!n) return 0;
    scale /= (double)n;
    double h = 1e-6*scale;
    for (int d = 0; d < 2; d++) {
        double gp[2], gm[2];
        x[d] = x0[d]+h; double ep = tlc_vertex(P, v, gp);
        x[d] = x0[d]-h; double em = tlc_vertex(P, v, gm);
        x[d] = x0[d];
        if (!isfinite(ep) || !isfinite(em)) return 0;
        H[0][d] = (gp[0]-gm[0])/(2*h); H[1][d] = (gp[1]-gm[1])/(2*h);
    }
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

int TlcUntangle_patch(size_t nv, size_t nf, const int32_t *faces, const double *const *rest, double *pos,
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

int TlcUntangle_selftest(void)
{
    int fails = 0;
    /* a 9 x 9 unit grid inside a fixed square rim, its interior tangled: TLC must untangle it with the rim in place */
    enum { W = 9 };
    size_t nv = W*W, nf = 2*(W-1)*(W-1), t = 0;
    double pos[2*W*W], restv[3*2*(W-1)*(W-1)]; const double *rest[2*(W-1)*(W-1)];
    int32_t faces[3*2*(W-1)*(W-1)]; uint8_t free_[W*W];
    for (int y = 0; y+1 < W; y++) for (int x = 0; x+1 < W; x++) {
        int32_t a = y*W+x, b = a+1, c = a+W, d = c+1, tri[2][3] = {{a, b, d}, {a, d, c}};
        for (int q = 0; q < 2; q++, t++) {
            for (int k = 0; k < 3; k++) faces[3*t+(size_t)k] = tri[q][k];
            /* the rest triangles of the unit grid: (1, 0, 1) and (sqrt 2, sqrt 2 / 2, sqrt 2 / 2) */
            if (q == 0) { restv[3*t] = 1; restv[3*t+1] = 1; restv[3*t+2] = 1; }
            else { restv[3*t] = sqrt(2.0); restv[3*t+1] = sqrt(.5); restv[3*t+2] = sqrt(.5); }
            rest[t] = restv+3*t;
        }
    }
    uint32_t r = 2463534242u;
    for (int arm = 0; arm < 2; arm++) {
        for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) {
            size_t v = (size_t)(y*W+x); pos[2*v] = x; pos[2*v+1] = y;
            free_[v] = !(x == 0 || y == 0 || x == W-1 || y == W-1);
            if (free_[v]) for (int d = 0; d < 2; d++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; pos[2*v+(size_t)d] += (arm ? 2.4 : 1.6)*((double)(r >> 8)/16777216.0-.5); }
        }
        TlcStats st;
        int rc = TlcUntangle_patch(nv, nf, faces, rest, pos, free_, 1e-4, 500, &st);
        int rim_kept = 1;
        for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) {
            size_t v = (size_t)(y*W+x);
            if (!free_[v]) rim_kept &= pos[2*v] == x && pos[2*v+1] == y;
        }
        int ok = rc == 0 && st.inverted_before > 0 && st.inverted_after == 0 && rim_kept && st.energy_after < st.energy_before;
        if (!ok) fails++;
        fprintf(stderr, "  TLC untangle (tangle %.1f): inverted %zu -> %zu in %d sweeps, lifted content %.4f -> %.4f, rim kept %d: %s\n",
                arm ? 2.4 : 1.6, st.inverted_before, st.inverted_after, st.sweeps, st.energy_before, st.energy_after, rim_kept, ok ? "ok" : "FAIL");
    }
    {   /* trivial: no faces */
        TlcStats st; double p0[2] = {0, 0}; uint8_t f0[1] = {1};
        if (TlcUntangle_patch(1, 0, NULL, NULL, p0, f0, 1e-4, 10, &st) != 0 || !st.injective) fails++;
    }
    return fails;
}
