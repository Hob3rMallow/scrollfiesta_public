/* uv_untangle.c -- a foldover-free 2-D layout of a triangle mesh with pinned vertices (see uv_untangle.h). */
#include "uv_untangle.h"
#include "sparse_solve.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct UtFace {
    int32_t v[3];             /* vertex ids */
    int32_t f[3];             /* free index of each vertex, -1 pinned */
    double  s00, s01, s11;    /* the inverse of the reference edge matrix [[L1, x2], [0, y2]] (s10 = 0) */
    double  area;             /* reference area */
} UtFace;

typedef struct UtProblem {
    const double *uv;         /* the full layout (pinned vertices read from it) */
    UtFace  *face;
    size_t   nf;
    int32_t *vert_of;         /* free index -> vertex */
    size_t   nfree;
    double   theta;
    double   area_sum;
} UtProblem;

/* The regularised determinant and its first two derivatives (Garanzha et al. 2021), stable for both signs. */
static double ut_chi(double eps, double d)
{
    const double r = sqrt(eps * eps + d * d);
    return d > 0.0 ? 0.5 * (d + r) : 0.5 * eps * eps / (r - d);
}
static double ut_chi1(double eps, double d)
{
    const double r = sqrt(eps * eps + d * d);
    return d > 0.0 ? 0.5 + 0.5 * d / r : 0.5 * eps * eps / (r * (r - d));
}
static double ut_chi2(double eps, double d)
{
    const double r = sqrt(eps * eps + d * d);
    return 0.5 * eps * eps / (r * r * r);
}

/* The face's Jacobian j = (J00, J01, J10, J11) from the layout x (u0..u2 then v0..v2). */
static void ut_jacobian(const UtFace *t, const double x[6], double j[4])
{
    const double e00 = x[1] - x[0], e01 = x[2] - x[0], e10 = x[4] - x[3], e11 = x[5] - x[3];
    j[0] = e00 * t->s00;
    j[1] = e00 * t->s01 + e01 * t->s11;
    j[2] = e10 * t->s00;
    j[3] = e10 * t->s01 + e11 * t->s11;
}

static void ut_local(const UtProblem *P, const double *uv, const UtFace *t, double x[6])
{
    int q = 0;
    for (q = 0; q < 3; q++) {
        x[q] = uv[2 * (size_t)t->v[q]];
        x[3 + q] = uv[2 * (size_t)t->v[q] + 1];
    }
    (void)P;
}

/* The face's energy density F(J) (per unit reference area), and when grad != NULL its gradient and (hess != NULL) its
 * Hessian in j, both exact (the Hessian is projected by the caller). */
static double ut_density(double eps, double theta, const double j[4], double grad[4], double hess[16])
{
    const double det = j[0] * j[3] - j[1] * j[2];
    const double a = j[0] * j[0] + j[1] * j[1] + j[2] * j[2] + j[3] * j[3];
    const double b = 1.0 + det * det;
    const double c = ut_chi(eps, det), c1 = ut_chi1(eps, det), c2 = ut_chi2(eps, det);
    const double K[4] = {j[3], -j[2], -j[1], j[0]};
    const double F = (1.0 - theta) * a / c + theta * b / c;
    int i = 0, k = 0;
    if (grad != NULL) {
        const double s = 2.0 * det / c - b * c1 / (c * c);
        for (i = 0; i < 4; i++) grad[i] = (1.0 - theta) * (2.0 * j[i] / c - a * c1 / (c * c) * K[i]) + theta * s * K[i];
        if (hess != NULL) {
            static const double Hd[16] = {0, 0, 0, 1, 0, 0, -1, 0, 0, -1, 0, 0, 1, 0, 0, 0};   /* d2 det / dj2 */
            const double ds = 2.0 / c - 4.0 * det * c1 / (c * c) - b * c2 / (c * c) + 2.0 * b * c1 * c1 / (c * c * c);
            for (i = 0; i < 4; i++)
                for (k = 0; k < 4; k++) {
                    const double hf = (i == k ? 2.0 / c : 0.0) - 2.0 * c1 / (c * c) * (j[i] * K[k] + K[i] * j[k]) -
                                      a / (c * c) * (c1 * Hd[4 * i + k] + c2 * K[i] * K[k]) +
                                      2.0 * a * c1 * c1 / (c * c * c) * K[i] * K[k];
                    const double hg = s * Hd[4 * i + k] + ds * K[i] * K[k];
                    hess[4 * i + k] = (1.0 - theta) * hf + theta * hg;
                }
        }
    }
    return F;
}

/* A symmetric 4x4 made positive semi-definite: its eigenvalues (cyclic Jacobi) clamped at zero. */
static void ut_psd4(double H[16])
{
    double a[16], v[16], lam[4];
    int p = 0, q = 0, k = 0, sweep = 0;
    memcpy(a, H, sizeof a);
    memset(v, 0, sizeof v);
    for (k = 0; k < 4; k++) v[5 * k] = 1.0;
    for (sweep = 0; sweep < 50; sweep++) {
        double off = 0.0, diag = 0.0;
        for (p = 0; p < 4; p++)
            for (q = 0; q < 4; q++) {
                if (p == q) diag += a[4 * p + q] * a[4 * p + q];
                else off += a[4 * p + q] * a[4 * p + q];
            }
        if (!(off > 1e-30 * (diag + 1e-300))) break;
        for (p = 0; p < 3; p++)
            for (q = p + 1; q < 4; q++) {
                const double apq = a[4 * p + q];
                double th = 0.0, t = 0.0, c = 0.0, s = 0.0;
                if (fabs(apq) < 1e-300) continue;
                th = (a[4 * q + q] - a[4 * p + p]) / (2.0 * apq);
                t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0));
                c = 1.0 / sqrt(t * t + 1.0);
                s = t * c;
                for (k = 0; k < 4; k++) {   /* a <- a R (columns p, q) */
                    const double akp = a[4 * k + p], akq = a[4 * k + q];
                    a[4 * k + p] = c * akp - s * akq;
                    a[4 * k + q] = s * akp + c * akq;
                }
                for (k = 0; k < 4; k++) {   /* a <- R^T a (rows p, q) */
                    const double apk = a[4 * p + k], aqk = a[4 * q + k];
                    a[4 * p + k] = c * apk - s * aqk;
                    a[4 * q + k] = s * apk + c * aqk;
                }
                for (k = 0; k < 4; k++) {   /* v <- v R */
                    const double vkp = v[4 * k + p], vkq = v[4 * k + q];
                    v[4 * k + p] = c * vkp - s * vkq;
                    v[4 * k + q] = s * vkp + c * vkq;
                }
            }
    }
    for (k = 0; k < 4; k++) lam[k] = a[5 * k] > 0.0 ? a[5 * k] : 0.0;
    for (p = 0; p < 4; p++)
        for (q = 0; q < 4; q++) {
            double sum = 0.0;
            for (k = 0; k < 4; k++) sum += v[4 * p + k] * lam[k] * v[4 * q + k];
            H[4 * p + q] = sum;
        }
}

/* The total energy (per unit reference area) of layout uv; the smallest det J into *mindet and the turned faces. */
static double ut_energy(const UtProblem *P, const double *uv, double eps, double *mindet, size_t *turned)
{
    double E = 0.0, md = HUGE_VAL;
    size_t f = 0, nt = 0;
    for (f = 0; f < P->nf; f++) {
        const UtFace *t = &P->face[f];
        double x[6], j[4], det = 0.0;
        ut_local(P, uv, t, x);
        ut_jacobian(t, x, j);
        det = j[0] * j[3] - j[1] * j[2];
        if (det < md) md = det;
        if (!(det > 0.0)) nt++;
        E += t->area * ut_density(eps, P->theta, j, NULL, NULL);
    }
    if (mindet) *mindet = P->nf ? md : 0.0;
    if (turned) *turned = nt;
    return P->area_sum > 0.0 ? E / P->area_sum : E;
}

/* The gradient (per unit reference area) over the free DOFs (2 per free vertex: u then v) and the projected Hessian's
 * values in the fixed triplet order of ut_pattern (the last 2 * nfree triplets: the diagonal regularisation delta). */
static void ut_assemble(const UtProblem *P, const double *uv, double eps, double delta, double *grad, double *vals)
{
    const double w = P->area_sum > 0.0 ? 1.0 / P->area_sum : 1.0;
    size_t f = 0, nt = 0;
    memset(grad, 0, 2 * P->nfree * sizeof *grad);
    for (f = 0; f < P->nf; f++) {
        const UtFace *t = &P->face[f];
        const double G[2][3] = {{-t->s00, t->s00, 0.0}, {-(t->s01 + t->s11), t->s01, t->s11}};
        double x[6], j[4], gj[4], Hj[16];
        int a = 0, b = 0;
        ut_local(P, uv, t, x);
        ut_jacobian(t, x, j);
        ut_density(eps, P->theta, j, gj, Hj);
        ut_psd4(Hj);
        for (a = 0; a < 6; a++) {   /* local DOF a: coordinate pa (0 u, 1 v) of corner ma */
            const int pa = a / 3, ma = a % 3;
            if (t->f[ma] < 0) continue;
            grad[2 * (size_t)t->f[ma] + (size_t)pa] += w * t->area * (gj[2 * pa] * G[0][ma] + gj[2 * pa + 1] * G[1][ma]);
        }
        for (a = 0; a < 6; a++) {
            const int pa = a / 3, ma = a % 3;
            if (t->f[ma] < 0) continue;
            for (b = 0; b < 6; b++) {
                const int pb = b / 3, mb = b % 3;
                size_t ra = 0, cb = 0;
                double h = 0.0;
                int r = 0, s = 0;
                if (t->f[mb] < 0) continue;
                ra = 2 * (size_t)t->f[ma] + (size_t)pa;
                cb = 2 * (size_t)t->f[mb] + (size_t)pb;
                if (ra < cb) continue;   /* the lower triangle, each pair once */
                for (r = 0; r < 2; r++)
                    for (s = 0; s < 2; s++) h += G[r][ma] * Hj[4 * (2 * pa + r) + (2 * pb + s)] * G[s][mb];
                vals[nt++] = w * t->area * h;
            }
        }
    }
    for (f = 0; f < 2 * P->nfree; f++) vals[nt++] = delta;
}

/* The triplet pattern ut_assemble fills (same order).  Returns the triplet count. */
static size_t ut_pattern(const UtProblem *P, int *rows, int *cols)
{
    size_t f = 0, nt = 0;
    for (f = 0; f < P->nf; f++) {
        const UtFace *t = &P->face[f];
        int a = 0, b = 0;
        for (a = 0; a < 6; a++) {
            const int pa = a / 3, ma = a % 3;
            if (t->f[ma] < 0) continue;
            for (b = 0; b < 6; b++) {
                const int pb = b / 3, mb = b % 3;
                size_t ra = 0, cb = 0;
                if (t->f[mb] < 0) continue;
                ra = 2 * (size_t)t->f[ma] + (size_t)pa;
                cb = 2 * (size_t)t->f[mb] + (size_t)pb;
                if (ra < cb) continue;
                if (rows) { rows[nt] = (int)ra; cols[nt] = (int)cb; }
                nt++;
            }
        }
    }
    for (f = 0; f < 2 * P->nfree; f++) {
        if (rows) { rows[nt] = (int)f; cols[nt] = (int)f; }
        nt++;
    }
    return nt;
}

void UvUntangle_default_opts(UvUntangleOpts *o)
{
    o->max_outer = 60;
    o->max_newton = 12;
    o->theta = 1.0 / 128.0;
    o->rel_tol = 1e-5;
}

int UvUntangle_solve(Arena_T arena, const float *ref, double *uv, size_t nv, const int32_t *faces, size_t nf,
                     const uint8_t *fixed, const UvUntangleOpts *o, UvUntangleStats *st)
{
    UvUntangleStats s;
    UvUntangleOpts def;
    UtProblem P;
    Arena_Mark mark;
    int32_t *fidx = NULL;
    double *x = NULL, *grad = NULL, *vals = NULL, *step = NULL, *trial = NULL, *rhs = NULL;
    int *rows = NULL, *cols = NULL;
    SparseRepeat_T cache = NULL;
    size_t f = 0, v = 0, ntrip = 0, ndof = 0;
    double eps = 0.0, E_prev = 0.0, E = 0.0, mindet = 0.0;
    int rc = -1, outer = 0, newton = 0;
    memset(&s, 0, sizeof s);
    memset(&P, 0, sizeof P);
    if (st) *st = s;
    if (o == NULL) { UvUntangle_default_opts(&def); o = &def; }
    if (nv == 0 || nf == 0) return 0;
    if (arena == NULL || ref == NULL || uv == NULL || faces == NULL || fixed == NULL || nv > (size_t)INT32_MAX / 2) return -1;
    mark = Arena_save(arena);
    fidx = (int32_t *)ARENA_ALLOC(arena, nv * sizeof *fidx);
    for (v = 0; v < nv; v++) fidx[v] = -1;
    P.face = (UtFace *)ARENA_ALLOC(arena, nf * sizeof *P.face);
    P.vert_of = (int32_t *)ARENA_ALLOC(arena, nv * sizeof *P.vert_of);
    P.theta = o->theta;
    for (f = 0; f < nf; f++) {   /* the faces with a free vertex, their free vertices numbered in face order */
        const int32_t *t = &faces[3 * f];
        UtFace *u = &P.face[P.nf];
        int q = 0, any = 0;
        double e1[3], e2[3], cr[3], L1 = 0.0, x2 = 0.0, y2 = 0.0, ar = 0.0;
        for (q = 0; q < 3; q++) {
            if (t[q] < 0 || (size_t)t[q] >= nv) { Arena_restore(arena, mark); return -1; }
            any |= !fixed[t[q]];
        }
        if (!any) continue;
        for (q = 0; q < 3; q++) {
            const int32_t w = t[q];
            u->v[q] = w;
            if (fixed[w]) { u->f[q] = -1; continue; }
            if (!isfinite(uv[2 * (size_t)w]) || !isfinite(uv[2 * (size_t)w + 1])) { Arena_restore(arena, mark); return -1; }
            if (fidx[w] < 0) { fidx[w] = (int32_t)P.nfree; P.vert_of[P.nfree++] = w; }
            u->f[q] = fidx[w];
        }
        for (q = 0; q < 3; q++) {
            e1[q] = (double)ref[3 * (size_t)t[1] + (size_t)q] - (double)ref[3 * (size_t)t[0] + (size_t)q];
            e2[q] = (double)ref[3 * (size_t)t[2] + (size_t)q] - (double)ref[3 * (size_t)t[0] + (size_t)q];
        }
        cr[0] = e1[1] * e2[2] - e1[2] * e2[1];
        cr[1] = e1[2] * e2[0] - e1[0] * e2[2];
        cr[2] = e1[0] * e2[1] - e1[1] * e2[0];
        L1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
        ar = sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        {
            const double L2 = sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
            const double e3[3] = {e2[0] - e1[0], e2[1] - e1[1], e2[2] - e1[2]};
            const double L3 = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
            const double mean = (L1 + L2 + L3) / 3.0;
            if (!(L1 > 1e-9 * (mean + 1e-30)) || !(ar > 1e-6 * mean * mean) || !isfinite(ar)) {
                /* a 3-D sliver: an equilateral reference of its mean edge (1 if it has none) -- it still keeps its side */
                const double side = mean > 1e-12 && isfinite(mean) ? mean : 1.0;
                L1 = side; x2 = 0.5 * side; y2 = 0.5 * sqrt(3.0) * side;
            } else {
                x2 = (e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / L1;
                y2 = ar / L1;
            }
        }
        u->s00 = 1.0 / L1;
        u->s01 = -x2 / (L1 * y2);
        u->s11 = 1.0 / y2;
        u->area = 0.5 * L1 * y2;
        P.area_sum += u->area;
        P.nf++;
    }
    s.faces = P.nf;
    s.free_verts = P.nfree;
    if (P.nf == 0 || P.nfree == 0) { Arena_restore(arena, mark); if (st) *st = s; return 0; }
    ndof = 2 * P.nfree;
    if (ndof > (size_t)INT32_MAX) { Arena_restore(arena, mark); return -1; }
    x = (double *)ARENA_ALLOC(arena, 2 * nv * sizeof *x);   /* the working layout (a full copy: pinned read here) */
    memcpy(x, uv, 2 * nv * sizeof *x);
    P.uv = x;
    ntrip = ut_pattern(&P, NULL, NULL);
    if (ntrip > (size_t)INT32_MAX) { Arena_restore(arena, mark); return -1; }
    rows = (int *)ARENA_ALLOC(arena, ntrip * sizeof *rows);
    cols = (int *)ARENA_ALLOC(arena, ntrip * sizeof *cols);
    vals = (double *)ARENA_ALLOC(arena, ntrip * sizeof *vals);
    grad = (double *)ARENA_ALLOC(arena, ndof * sizeof *grad);
    rhs = (double *)ARENA_ALLOC(arena, ndof * sizeof *rhs);
    step = (double *)ARENA_ALLOC(arena, ndof * sizeof *step);
    trial = (double *)ARENA_ALLOC(arena, 2 * nv * sizeof *trial);
    ut_pattern(&P, rows, cols);

    (void)ut_energy(&P, x, 1e-10, &mindet, &s.turned_before);
    s.min_det_before = mindet;
    /* the paper's start: a small eps when nothing is turned, else one that softens the worst fold */
    eps = mindet > 0.0 ? 1e-10 : sqrt(1e-12 + 0.04 * mindet * mindet);
    E_prev = ut_energy(&P, x, eps, &mindet, NULL);
    for (outer = 0; outer < o->max_outer; outer++) {
        int it = 0;
        for (it = 0; it < o->max_newton; it++) {
            double E0 = 0.0, slope = 0.0, alpha = 1.0, E1 = 0.0, diag = 0.0, delta = 0.0;
            size_t i = 0;
            int solved = -1, tries = 0, accepted = 0;
            E0 = ut_energy(&P, x, eps, NULL, NULL);
            ut_assemble(&P, x, eps, 0.0, grad, vals);
            for (i = 0; i + ndof < ntrip; i++)
                if (rows[i] == cols[i] && vals[i] > diag) diag = vals[i];
            delta = 1e-9 * (diag > 0.0 ? diag : 1.0);
            for (i = 0; i < ndof; i++) rhs[i] = -grad[i];
            for (tries = 0; tries < 6 && solved != 0; tries++) {   /* Levenberg: a larger delta when the factor fails */
                for (i = ntrip - ndof; i < ntrip; i++) vals[i] = delta;
                solved = Sparse_repeat_solve(&cache, (int)ndof, (int)ntrip, rows, cols, vals, rhs, step);
                for (i = 0; solved == 0 && i < ndof; i++) if (!isfinite(step[i])) solved = -1;
                delta *= 100.0;
            }
            if (solved != 0) for (i = 0; i < ndof; i++) step[i] = -grad[i];   /* steepest descent */
            for (i = 0; i < ndof; i++) slope += grad[i] * step[i];
            if (!(slope < 0.0)) {
                slope = 0.0;
                for (i = 0; i < ndof; i++) { step[i] = -grad[i]; slope -= grad[i] * grad[i]; }
                if (!(slope < 0.0)) break;   /* a stationary point at this eps */
            }
            for (int ls = 0; ls < 60; ls++) {   /* Armijo back-tracking on the energy */
                memcpy(trial, x, 2 * nv * sizeof *trial);
                for (i = 0; i < P.nfree; i++) {
                    const size_t w = (size_t)P.vert_of[i];
                    trial[2 * w] = x[2 * w] + alpha * step[2 * i];
                    trial[2 * w + 1] = x[2 * w + 1] + alpha * step[2 * i + 1];
                }
                P.uv = trial;
                E1 = ut_energy(&P, trial, eps, NULL, NULL);
                P.uv = x;
                if (isfinite(E1) && E1 <= E0 + 1e-4 * alpha * slope) { accepted = 1; break; }
                alpha *= 0.5;
            }
            newton++;
            if (!accepted) break;
            for (i = 0; i < P.nfree; i++) {
                const size_t w = (size_t)P.vert_of[i];
                x[2 * w] = trial[2 * w];
                x[2 * w + 1] = trial[2 * w + 1];
            }
            if (E0 - E1 <= 1e-12 * fabs(E0)) break;   /* no measurable progress at this eps */
        }
        E = ut_energy(&P, x, eps, &mindet, NULL);
        {
            double sigma = E_prev > 0.0 ? 1.0 - E / E_prev : 0.1;
            double mu = 0.0;
            if (sigma < 0.1) sigma = 0.1;
            mu = (1.0 - sigma) * ut_chi(eps, mindet);
            if (mindet > 0.0 && fabs(E_prev - E) <= o->rel_tol * fabs(E)) { s.converged = 1; outer++; break; }
            eps = mindet < mu ? 2.0 * sqrt(mu * (mu - mindet)) : 1e-10;
            E_prev = ut_energy(&P, x, eps, NULL, NULL);
        }
    }
    s.outer = outer;
    s.newton = newton;
    s.energy_after = ut_energy(&P, x, 1e-10, &mindet, &s.turned_after);
    s.min_det_after = mindet;
    for (v = 0; v < P.nfree; v++) {   /* the result into the caller's layout: free vertices only */
        const size_t w = (size_t)P.vert_of[v];
        uv[2 * w] = x[2 * w];
        uv[2 * w + 1] = x[2 * w + 1];
    }
    rc = s.turned_after == 0 ? 0 : 1;
    Sparse_repeat_free(&cache);
    Arena_restore(arena, mark);
    if (st) *st = s;
    return rc;
}

/* ------------------------------------------------------------------------------------------------- self-test */

static uint32_t ut_lcg(uint32_t *z) { *z = *z * 1664525u + 1013904223u; return *z >> 8; }

/* An n x n vertex grid over [0, 1]^2: faces (two per cell, counter-clockwise), boundary flags. */
static void ut_grid(int n, int32_t *faces, uint8_t *rim)
{
    int i = 0, j = 0;
    size_t f = 0;
    for (j = 0; j < n; j++)
        for (i = 0; i < n; i++) rim[j * n + i] = (uint8_t)(i == 0 || j == 0 || i == n - 1 || j == n - 1);
    for (j = 0; j + 1 < n; j++)
        for (i = 0; i + 1 < n; i++) {
            const int32_t a = j * n + i, b = a + 1, c = a + n, d = c + 1;
            faces[3 * f] = a; faces[3 * f + 1] = b; faces[3 * f + 2] = d; f++;
            faces[3 * f] = a; faces[3 * f + 1] = d; faces[3 * f + 2] = c; f++;
        }
}

static size_t ut_turned(const double *uv, const int32_t *faces, size_t nf)
{
    size_t f = 0, n = 0;
    for (f = 0; f < nf; f++) {
        const double *a = &uv[2 * (size_t)faces[3 * f]], *b = &uv[2 * (size_t)faces[3 * f + 1]], *c = &uv[2 * (size_t)faces[3 * f + 2]];
        if (!((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0)) n++;
    }
    return n;
}

/* The uniform-weight harmonic fill of the free vertices (the Tutte layout the bridges start from). */
static int ut_harmonic(int n, const int32_t *faces, size_t nf, const uint8_t *rim, double *uv)
{
    const size_t nv = (size_t)n * (size_t)n;
    int *rows = (int *)malloc(nv * 8 * sizeof *rows), *cols = (int *)malloc(nv * 8 * sizeof *cols);
    double *vals = (double *)malloc(nv * 8 * sizeof *vals), *b = (double *)calloc(2 * nv, sizeof *b);
    double *xs = (double *)calloc(2 * nv, sizeof *xs);
    int32_t *id = (int32_t *)malloc(nv * sizeof *id);
    int nt = 0, m = 0, rc = -1;
    size_t v = 0;
    (void)faces; (void)nf;
    if (!rows || !cols || !vals || !b || !xs || !id) goto out;
    for (v = 0; v < nv; v++) id[v] = rim[v] ? -1 : m++;
    for (v = 0; v < nv; v++) {   /* the 4-neighbour Laplacian over the grid */
        const int i = (int)(v % (size_t)n), j = (int)(v / (size_t)n);
        const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
        int t = 0;
        if (id[v] < 0) continue;
        for (t = 0; t < 4; t++) {
            const size_t w = (size_t)nb[t][1] * (size_t)n + (size_t)nb[t][0];
            if (id[w] < 0) { b[id[v]] += uv[2 * w]; b[(size_t)m + (size_t)id[v]] += uv[2 * w + 1]; }
            else if (id[w] < id[v]) { rows[nt] = id[v]; cols[nt] = id[w]; vals[nt] = -1.0; nt++; }
        }
        rows[nt] = id[v]; cols[nt] = id[v]; vals[nt] = 4.0; nt++;
    }
    if (Sparse_solve_sym(m, nt, rows, cols, vals, b, xs, SPARSE_SPD) != 0 ||
        Sparse_solve_sym(m, nt, rows, cols, vals, b + m, xs + m, SPARSE_SPD) != 0) goto out;
    for (v = 0; v < nv; v++)
        if (id[v] >= 0) { uv[2 * v] = xs[id[v]]; uv[2 * v + 1] = xs[(size_t)m + (size_t)id[v]]; }
    rc = 0;
out:
    free(rows); free(cols); free(vals); free(b); free(xs); free(id);
    return rc;
}

int UvUntangle_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    UvUntangleOpts o;
    UvUntangleStats s;
    UvUntangle_default_opts(&o);
    if (arena == NULL) return 1;
    {   /* empty input */
        int rc = UvUntangle_solve(arena, NULL, NULL, 0, NULL, 0, NULL, &o, &s);
        fprintf(stderr, "  uv_untangle empty: rc %d\n", rc);
        if (rc != 0) fails++;
    }
    {   /* a 12 x 12 plane grid, the interior scrambled inside the square, the rim pinned: back to (near) the identity */
        const int n = 12;
        const size_t nv = (size_t)n * n, nf = 2 * (size_t)(n - 1) * (n - 1);
        float *ref = (float *)malloc(nv * 3 * sizeof *ref);
        double *uv = (double *)malloc(nv * 2 * sizeof *uv);
        int32_t *faces = (int32_t *)malloc(nf * 3 * sizeof *faces);
        uint8_t *rim = (uint8_t *)malloc(nv);
        uint32_t z = 12345u;
        size_t v = 0, before = 0;
        double worst = 0.0;
        int rc = -1;
        if (!ref || !uv || !faces || !rim) { fails++; goto t1; }
        ut_grid(n, faces, rim);
        for (v = 0; v < nv; v++) {
            const double x = (double)(v % (size_t)n) / (n - 1), y = (double)(v / (size_t)n) / (n - 1);
            ref[3 * v] = (float)x; ref[3 * v + 1] = (float)y; ref[3 * v + 2] = 0.0f;
            uv[2 * v] = rim[v] ? x : 0.05 + 0.9 * (double)(ut_lcg(&z) % 10000u) / 10000.0;
            uv[2 * v + 1] = rim[v] ? y : 0.05 + 0.9 * (double)(ut_lcg(&z) % 10000u) / 10000.0;
        }
        before = ut_turned(uv, faces, nf);
        rc = UvUntangle_solve(arena, ref, uv, nv, faces, nf, rim, &o, &s);
        for (v = 0; v < nv; v++) {
            const double dx = uv[2 * v] - ref[3 * v], dy = uv[2 * v + 1] - ref[3 * v + 1];
            const double d = sqrt(dx * dx + dy * dy) * (n - 1);   /* in cells */
            if (d > worst) worst = d;
        }
        fprintf(stderr, "  uv_untangle scrambled grid: rc %d, turned %zu -> %zu (own count %zu), min det %.3g -> %.3g, "
                        "%d outer / %d Newton, worst %.4f cell from the identity\n", rc, s.turned_before, s.turned_after,
                ut_turned(uv, faces, nf), s.min_det_before, s.min_det_after, s.outer, s.newton, worst);
        if (rc != 0 || before == 0 || ut_turned(uv, faces, nf) != 0 || worst > 0.02) fails++;
    t1:
        free(ref); free(uv); free(faces); free(rim);
    }
    {   /* a star-shaped rim (5 lobes): its harmonic fill folds; untangled fold-free with the rim pinned */
        const int n = 25;
        const size_t nv = (size_t)n * n, nf = 2 * (size_t)(n - 1) * (n - 1);
        float *ref = (float *)malloc(nv * 3 * sizeof *ref);
        double *uv = (double *)malloc(nv * 2 * sizeof *uv);
        int32_t *faces = (int32_t *)malloc(nf * 3 * sizeof *faces);
        uint8_t *rim = (uint8_t *)malloc(nv);
        size_t v = 0, before = 0;
        int rc = -1;
        if (!ref || !uv || !faces || !rim) { fails++; goto t2; }
        ut_grid(n, faces, rim);
        for (v = 0; v < nv; v++) {
            const double x = (double)(v % (size_t)n) / (n - 1), y = (double)(v / (size_t)n) / (n - 1);
            ref[3 * v] = (float)x; ref[3 * v + 1] = (float)y; ref[3 * v + 2] = 0.0f;
            uv[2 * v] = x; uv[2 * v + 1] = y;
            if (rim[v]) {   /* the rim pushed onto r(phi) = 0.5 (1 + 0.55 cos 5 phi) about the centre */
                const double phi = atan2(y - 0.5, x - 0.5), r = 0.5 * (1.0 + 0.55 * cos(5.0 * phi));
                uv[2 * v] = 0.5 + r * cos(phi); uv[2 * v + 1] = 0.5 + r * sin(phi);
            }
        }
        if (ut_harmonic(n, faces, nf, rim, uv) != 0) { fails++; goto t2; }
        before = ut_turned(uv, faces, nf);
        rc = UvUntangle_solve(arena, ref, uv, nv, faces, nf, rim, &o, &s);
        fprintf(stderr, "  uv_untangle star rim: harmonic fill turns %zu faces; rc %d, turned %zu -> %zu (own count %zu), "
                        "min det %.3g -> %.3g, %d outer / %d Newton\n", before, rc, s.turned_before, s.turned_after,
                ut_turned(uv, faces, nf), s.min_det_before, s.min_det_after, s.outer, s.newton);
        if (before == 0 || rc != 0 || ut_turned(uv, faces, nf) != 0) fails++;
    t2:
        free(ref); free(uv); free(faces); free(rim);
    }
    {   /* a rim that turns over (a bow tie around one free vertex): impossible -- must say so, finite */
        float ref[15] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5f, 0.5f, 0};
        double uv[10] = {0, 0, 1, 0, 0, 1, 1, 1, 0.5, 0.5};   /* corners 2 and 3 swapped: the rim crosses itself */
        const int32_t faces[12] = {4, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0};
        const uint8_t fixed[5] = {1, 1, 1, 1, 0};
        int rc = UvUntangle_solve(arena, ref, uv, 5, faces, 4, fixed, &o, &s);
        fprintf(stderr, "  uv_untangle bow-tie rim: rc %d, turned %zu -> %zu, centre (%.3f, %.3f)\n", rc, s.turned_before,
                s.turned_after, uv[8], uv[9]);
        if (rc != 1 || s.turned_after == 0 || !isfinite(uv[8]) || !isfinite(uv[9])) fails++;
    }
    {   /* a cylinder patch (R 10, 1.5 rad x 10) as the reference, the rim pinned at its exact unrolling, the interior
         * folded (mirrored about the middle row): laid flat again onto the unrolling (developable: an isometry exists) */
        const int n = 16;
        const size_t nv = (size_t)n * n, nf = 2 * (size_t)(n - 1) * (n - 1);
        float *ref = (float *)malloc(nv * 3 * sizeof *ref);
        double *uv = (double *)malloc(nv * 2 * sizeof *uv), *flat = (double *)malloc(nv * 2 * sizeof *flat);
        int32_t *faces = (int32_t *)malloc(nf * 3 * sizeof *faces);
        uint8_t *rim = (uint8_t *)malloc(nv);
        size_t v = 0, before = 0;
        double worst = 0.0;
        int rc = -1;
        if (!ref || !uv || !flat || !faces || !rim) { fails++; goto t3; }
        ut_grid(n, faces, rim);
        for (v = 0; v < nv; v++) {
            const double a = 1.5 * (double)(v % (size_t)n) / (n - 1), h = 10.0 * (double)(v / (size_t)n) / (n - 1);
            ref[3 * v] = (float)(10.0 * cos(a)); ref[3 * v + 1] = (float)(10.0 * sin(a)); ref[3 * v + 2] = (float)h;
            flat[2 * v] = 10.0 * a; flat[2 * v + 1] = h;
            uv[2 * v] = flat[2 * v];
            uv[2 * v + 1] = rim[v] ? h : 10.0 - h;   /* the interior upside down */
        }
        before = ut_turned(uv, faces, nf);
        rc = UvUntangle_solve(arena, ref, uv, nv, faces, nf, rim, &o, &s);
        for (v = 0; v < nv; v++) {
            const double dx = uv[2 * v] - flat[2 * v], dy = uv[2 * v + 1] - flat[2 * v + 1];
            const double d = sqrt(dx * dx + dy * dy);
            if (d > worst) worst = d;
        }
        fprintf(stderr, "  uv_untangle cylinder unrolled: turned %zu; rc %d, turned %zu -> %zu, %d outer / %d Newton, "
                        "worst %.4f vox from the unrolling (cell %.3f)\n", before, rc, s.turned_before, s.turned_after,
                s.outer, s.newton, worst, 15.0 / (n - 1));
        if (before == 0 || rc != 0 || ut_turned(uv, faces, nf) != 0 || worst > 0.05) fails++;
    t3:
        free(ref); free(uv); free(flat); free(faces); free(rim);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "  uv_untangle selftest: %d failure(s)\n", fails);
    return fails;
}
