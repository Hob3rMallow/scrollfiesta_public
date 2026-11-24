/* pred_ridge.c -- the F0 probability's sheet centres as a thin-band binary prediction.  See pred_ridge.h. */
#include "../common/ves_platform.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/arena.h"
#include "../common/pipeline_constants.h"
#include "pred_ridge.h"

void PredRidgeOpts_default(PredRidgeOpts *o)
{
    o->sigma = PRED_RIDGE_SIGMA;
    o->p_lo = PRED_RIDGE_P_LO;
    o->ratio = PRED_RIDGE_RATIO;
    o->prominence = PRED_RIDGE_PROMINENCE;
    o->tangent = PRED_RIDGE_TANGENT;
    o->half_thick = PRED_RIDGE_HALF_THICK;
}

int PredRidge_radius(const PredRidgeOpts *o)
{
    int r = (int)(4.0 * o->sigma + 0.5);
    return r < 1 ? 1 : r;
}

int PredRidge_halo(const PredRidgeOpts *o)
{
    return PredRidge_radius(o) + 3 + (o->half_thick > 0 ? o->half_thick : 0);
}

float PredRidge_half(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31, ex = (uint32_t)(h >> 10) & 0x1fu, man = (uint32_t)h & 0x3ffu, bits = 0;
    float f = 0.0f;
    if (ex == 0) {
        if (man == 0) bits = sign;
        else {
            int e = -1;
            do { e++; man <<= 1; } while ((man & 0x400u) == 0);
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (ex == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((ex + 127u - 15u) << 23) | (man << 13);
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* one separable pass of the normalised kernel k[-r..r] along axis (0 z, 1 y, 2 x), indices clamped to the brick */
static void pr_blur(const float *src, float *dst, int D, int H, int W, const double *k, int r, int axis)
{
    long z = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (D >= 64)
#endif
    for (z = 0; z < (long)D; z++) {
        int y = 0, x = 0, t = 0;
        for (y = 0; y < H; y++) {
            for (x = 0; x < W; x++) {
                double s = 0.0;
                for (t = -r; t <= r; t++) {
                    int zz = (int)z, yy = y, xx = x;
                    if (axis == 0) zz += t; else if (axis == 1) yy += t; else xx += t;
                    if (zz < 0) zz = 0; if (zz >= D) zz = D - 1;
                    if (yy < 0) yy = 0; if (yy >= H) yy = H - 1;
                    if (xx < 0) xx = 0; if (xx >= W) xx = W - 1;
                    s += k[t + r] * (double)src[((size_t)zz * (size_t)H + (size_t)yy) * (size_t)W + (size_t)xx];
                }
                dst[((size_t)z * (size_t)H + (size_t)y) * (size_t)W + (size_t)x] = (float)s;
            }
        }
    }
}

/* g at a real position, trilinear, indices clamped */
/* g at voxel (z, y, x) + (dz, dy, dx), trilinear, indices clamped.  The weights come from the offset alone, never from
 * the absolute position: z + dz rounds differently at different magnitudes, which made the decisions depend on where a
 * brick starts (the selftest's brick-versus-whole-box check, 2026-11-06) */
static double pr_tri(const float *g, int D, int H, int W, long z, long y, long x, double dz, double dy, double dx)
{
    const double bz = floor(dz), by = floor(dy), bx = floor(dx);
    const long z0 = z + (long)bz, y0 = y + (long)by, x0 = x + (long)bx;
    const double fz = dz - bz, fy = dy - by, fx = dx - bx;
    double s = 0.0;
    int a = 0, b = 0, c = 0;
    for (a = 0; a < 2; a++)
        for (b = 0; b < 2; b++)
            for (c = 0; c < 2; c++) {
                long zz = z0 + a, yy = y0 + b, xx = x0 + c;
                double w = (a ? fz : 1.0 - fz) * (b ? fy : 1.0 - fy) * (c ? fx : 1.0 - fx);
                if (w == 0.0) continue;
                if (zz < 0) zz = 0; if (zz >= D) zz = D - 1;
                if (yy < 0) yy = 0; if (yy >= H) yy = H - 1;
                if (xx < 0) xx = 0; if (xx >= W) xx = W - 1;
                s += w * (double)g[((size_t)zz * (size_t)H + (size_t)yy) * (size_t)W + (size_t)xx];
            }
    return s;
}

/* eigenvalues of a symmetric 3x3 (a00 a01 a02 / a11 a12 / a22), ascending, and the unit eigenvector of the smallest;
 * 0, or -1 when that eigenvector is undefined (a repeated smallest eigenvalue) */
static int pr_eig(const double a[6], double lam[3], double n[3])
{
    double a00 = a[0], a01 = a[1], a02 = a[2], a11 = a[3], a12 = a[4], a22 = a[5];
    double p1 = a01 * a01 + a02 * a02 + a12 * a12, q = (a00 + a11 + a22) / 3.0;
    double l_lo = 0.0, l_mid = 0.0, l_hi = 0.0;
    if (p1 <= 1e-30 * (a00 * a00 + a11 * a11 + a22 * a22 + 1e-300)) {
        double d[3] = { a00, a11, a22 }, t = 0.0;
        int i = 0, j = 0, imin = 0;
        for (i = 0; i < 3; i++) for (j = i + 1; j < 3; j++) if (d[j] < d[i]) { t = d[i]; d[i] = d[j]; d[j] = t; }
        lam[0] = d[0]; lam[1] = d[1]; lam[2] = d[2];
        if (lam[1] - lam[0] <= 1e-12 * (fabs(lam[0]) + 1e-300)) return -1;
        imin = a00 <= a11 && a00 <= a22 ? 0 : a11 <= a22 ? 1 : 2;
        n[0] = imin == 0; n[1] = imin == 1; n[2] = imin == 2;
        return 0;
    } else {
        double p2 = (a00 - q) * (a00 - q) + (a11 - q) * (a11 - q) + (a22 - q) * (a22 - q) + 2.0 * p1;
        double p = sqrt(p2 / 6.0), b00 = (a00 - q) / p, b11 = (a11 - q) / p, b22 = (a22 - q) / p;
        double b01 = a01 / p, b02 = a02 / p, b12 = a12 / p;
        double r = (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)) / 2.0, phi = 0.0;
        double r0[3], r1[3], r2[3], c[3][3], best = 0.0, nn = 0.0;
        int i = 0, k = 0;
        if (r <= -1.0) phi = 3.14159265358979323846 / 3.0;
        else if (r >= 1.0) phi = 0.0;
        else phi = acos(r) / 3.0;
        l_hi = q + 2.0 * p * cos(phi);
        l_lo = q + 2.0 * p * cos(phi + 2.0 * 3.14159265358979323846 / 3.0);
        l_mid = 3.0 * q - l_hi - l_lo;
        lam[0] = l_lo; lam[1] = l_mid; lam[2] = l_hi;
        r0[0] = a00 - l_lo; r0[1] = a01; r0[2] = a02;
        r1[0] = a01; r1[1] = a11 - l_lo; r1[2] = a12;
        r2[0] = a02; r2[1] = a12; r2[2] = a22 - l_lo;
        c[0][0] = r0[1] * r1[2] - r0[2] * r1[1]; c[0][1] = r0[2] * r1[0] - r0[0] * r1[2]; c[0][2] = r0[0] * r1[1] - r0[1] * r1[0];
        c[1][0] = r0[1] * r2[2] - r0[2] * r2[1]; c[1][1] = r0[2] * r2[0] - r0[0] * r2[2]; c[1][2] = r0[0] * r2[1] - r0[1] * r2[0];
        c[2][0] = r1[1] * r2[2] - r1[2] * r2[1]; c[2][1] = r1[2] * r2[0] - r1[0] * r2[2]; c[2][2] = r1[0] * r2[1] - r1[1] * r2[0];
        for (i = 0; i < 3; i++) {
            double m = c[i][0] * c[i][0] + c[i][1] * c[i][1] + c[i][2] * c[i][2];
            if (m > best) { best = m; k = i; }
        }
        if (!(best > 1e-30 * p2 * p2)) return -1;
        nn = sqrt(best);
        n[0] = c[k][0] / nn; n[1] = c[k][1] / nn; n[2] = c[k][2] / nn;
        return 0;
    }
}

int PredRidge_smooth(Arena_T arena, const float *P, int D, int H, int W, const PredRidgeOpts *o, float *g)
{
    const int r = PredRidge_radius(o);
    double *k = NULL, ks = 0.0;
    float *B = NULL;
    Arena_Mark mark;
    int t = 0;
    if (P == NULL || g == NULL || D <= 0 || H <= 0 || W <= 0 || !(o->sigma > 0.0)) return -1;
    mark = Arena_save(arena);
    k = (double *)ARENA_ALLOC(arena, (size_t)(2 * r + 1) * sizeof *k);
    B = (float *)ARENA_ALLOC(arena, (size_t)D * (size_t)H * (size_t)W * sizeof *B);
    for (t = -r; t <= r; t++) { k[t + r] = exp(-0.5 * (double)(t * t) / (o->sigma * o->sigma)); ks += k[t + r]; }
    for (t = 0; t <= 2 * r; t++) k[t] /= ks;
    pr_blur(P, g, D, H, W, k, r, 2);
    pr_blur(g, B, D, H, W, k, r, 1);
    pr_blur(B, g, D, H, W, k, r, 0);
    Arena_restore(arena, mark);
    return 0;
}

int PredRidge_brick(Arena_T arena, const float *P, int D, int H, int W, const PredRidgeOpts *o,
                    uint8_t *out, PredRidgeStats *st)
{
    const int r = PredRidge_radius(o), h = PredRidge_halo(o), ht = o->half_thick > 0 ? o->half_thick : 0;
    const int cd = D - 2 * h, ch = H - 2 * h, cw = W - 2 * h, e = ht;          /* core; the test region is core +- e */
    size_t nvox = 0, centres = 0, band = 0;
    double *k = NULL, ks = 0.0;
    float *A = NULL, *B = NULL;
    Arena_Mark mark;
    long z = 0;
    int t = 0;
    if (P == NULL || out == NULL || o == NULL || cd <= 0 || ch <= 0 || cw <= 0 || !(o->sigma > 0.0)) return -1;
    nvox = (size_t)D * (size_t)H * (size_t)W;
    memset(out, 0, (size_t)cd * (size_t)ch * (size_t)cw);
    mark = Arena_save(arena);
    k = (double *)ARENA_ALLOC(arena, (size_t)(2 * r + 1) * sizeof *k);
    A = (float *)ARENA_ALLOC(arena, nvox * sizeof *A);
    B = (float *)ARENA_ALLOC(arena, nvox * sizeof *B);
    for (t = -r; t <= r; t++) { k[t + r] = exp(-0.5 * (double)(t * t) / (o->sigma * o->sigma)); ks += k[t + r]; }
    for (t = 0; t <= 2 * r; t++) k[t] /= ks;
    pr_blur(P, A, D, H, W, k, r, 2);
    pr_blur(A, B, D, H, W, k, r, 1);
    pr_blur(B, A, D, H, W, k, r, 0);                                           /* g = A */
    /* serial: a band reaches +-half_thick voxels along n, so neighbouring planes write the same voxels (the tool runs
     * bricks in parallel instead) */
    for (z = h - e; z < (long)(h + cd + e); z++) {
        int y = 0, x = 0;
        const size_t sz = (size_t)H * (size_t)W, sy = (size_t)W;
        for (y = h - e; y < h + ch + e; y++) {
            for (x = h - e; x < h + cw + e; x++) {
                const size_t i = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                const double g0 = A[i];
                double a[6], lam[3], n[3], gp = 0.0, gm = 0.0, prom = 0.0;
                int tt = 0;
                if (g0 < o->p_lo) continue;
                a[0] = (A[i + 2 * sz] - 2.0 * g0 + A[i - 2 * sz]) / 4.0;                                    /* zz */
                a[3] = (A[i + 2 * sy] - 2.0 * g0 + A[i - 2 * sy]) / 4.0;                                    /* yy */
                a[5] = (A[i + 2] - 2.0 * g0 + A[i - 2]) / 4.0;                                              /* xx */
                a[1] = (A[i + sz + sy] - A[i + sz - sy] - A[i - sz + sy] + A[i - sz - sy]) / 4.0;          /* zy */
                a[2] = (A[i + sz + 1] - A[i + sz - 1] - A[i - sz + 1] + A[i - sz - 1]) / 4.0;              /* zx */
                a[4] = (A[i + sy + 1] - A[i + sy - 1] - A[i - sy + 1] + A[i - sy - 1]) / 4.0;              /* yx */
                if (pr_eig(a, lam, n) != 0) continue;
                if (!(lam[0] < -PRED_RIDGE_MIN_CURV) || fabs(lam[1]) > o->ratio * fabs(lam[0])) continue;
                {   /* flat along the sheet: the gradient's in-plane part against the across-sheet curvature */
                    const double d0 = (A[i + sz] - A[i - sz]) / 2.0, d1 = (A[i + sy] - A[i - sy]) / 2.0, d2 = (A[i + 1] - A[i - 1]) / 2.0;
                    const double dn = d0 * n[0] + d1 * n[1] + d2 * n[2], t2 = d0 * d0 + d1 * d1 + d2 * d2 - dn * dn;
                    if (t2 > 0.0 && sqrt(t2) > o->tangent * fabs(lam[0])) continue;
                }
                gp = pr_tri(A, D, H, W, z, y, x, n[0], n[1], n[2]);
                gm = pr_tri(A, D, H, W, z, y, x, -n[0], -n[1], -n[2]);
                if (g0 < gp || g0 < gm) continue;
                if (o->prominence > 0.0) {
                    prom = g0 - 0.5 * (pr_tri(A, D, H, W, z, y, x, 2.0 * n[0], 2.0 * n[1], 2.0 * n[2]) +
                                       pr_tri(A, D, H, W, z, y, x, -2.0 * n[0], -2.0 * n[1], -2.0 * n[2]));
                    if (prom < o->prominence) continue;
                }
                if (z >= h && z < h + cd && y >= h && y < h + ch && x >= h && x < h + cw) centres++;
                for (tt = -ht; tt <= ht; tt++) {         /* the offset rounded on its own: translation invariant */
                    long bz = z + lround(tt * n[0]) - h, by = y + lround(tt * n[1]) - h, bx = x + lround(tt * n[2]) - h;
                    if (bz < 0 || by < 0 || bx < 0 || bz >= cd || by >= ch || bx >= cw) continue;
                    out[((size_t)bz * (size_t)ch + (size_t)by) * (size_t)cw + (size_t)bx] = 255;
                }
            }
        }
    }
    for (z = 0; z < (long)((size_t)cd * (size_t)ch * (size_t)cw); z++) band += out[z] != 0;
    Arena_restore(arena, mark);
    if (st) { st->centres += centres; st->band += band; }
    return 0;
}

/* ---------------------------------------------------------------- selftest */

#define PRT_N 72

static int pr_count_z(const uint8_t *out, int c, int y, int x, int z)
{
    return out[((size_t)z * (size_t)c + (size_t)y) * (size_t)c + (size_t)x] != 0;
}

int PredRidge_selftest(void)
{
    PredRidgeOpts o;
    Arena_T arena = Arena_new();
    const int N = PRT_N;
    int h = 0, c = 0, fails = 0, z = 0, y = 0, x = 0;
    float *P = (float *)malloc((size_t)N * N * N * sizeof *P);
    uint8_t *out = NULL;
    PredRidgeStats st;
    PredRidgeOpts_default(&o);
    h = PredRidge_halo(&o); c = N - 2 * h;
    out = (uint8_t *)malloc((size_t)c * c * c);
    if (!P || !out || c <= 16) { fprintf(stderr, "[pred_ridge] selftest: setup\n"); free(P); free(out); Arena_dispose(&arena); return 1; }

    /* half-floats: 0.25, 1.0, -2, the smallest subnormal */
    if (fabsf(PredRidge_half(0x3400) - 0.25f) > 1e-7f || PredRidge_half(0x3c00) != 1.0f || PredRidge_half(0xc000) != -2.0f ||
        !(PredRidge_half(0x0001) > 0.0f && PredRidge_half(0x0001) < 1e-7f)) { fprintf(stderr, "[pred_ridge] selftest: half\n"); fails++; }

    /* 1. three packed sheets 4 voxels apart, every peak under 0.35, on a 0.2 haze: three separate bands at their planes */
    {
        const double zc = N / 2.0, amp = 0.12;
        int ok = 1;
        for (z = 0; z < N; z++) {
            double v = 0.2;
            int s = 0;
            for (s = -1; s <= 1; s++) { double d = z - (zc + 4.0 * s); v += amp * exp(-0.5 * d * d); }
            for (y = 0; y < N; y++) for (x = 0; x < N; x++) P[((size_t)z * N + y) * N + x] = (float)v;
        }
        memset(&st, 0, sizeof st);
        if (PredRidge_brick(arena, P, N, N, N, &o, out, &st) != 0) ok = 0;
        for (y = 4; ok && y < c - 4; y += 7)
            for (x = 4; ok && x < c - 4; x += 5)
                for (z = 0; z < c; z++) {
                    int zw = z + h, s = 0, want = 0;
                    for (s = -1; s <= 1; s++) if (abs(zw - (int)(zc + 4.0 * s)) <= o.half_thick) want = 1;
                    if (pr_count_z(out, c, y, x, z) != want) { ok = 0; fprintf(stderr, "[pred_ridge] selftest: packed sheets, column (%d, %d) z %d: got %d want %d\n", y, x, zw, !want, want); break; }
                }
        if (!ok) fails++;
    }
    /* 2. a flat haze: nothing */
    {
        size_t k = 0, any = 0;
        for (k = 0; k < (size_t)N * N * N; k++) P[k] = 0.25f;
        if (PredRidge_brick(arena, P, N, N, N, &o, out, NULL) != 0) any = 1;
        for (k = 0; k < (size_t)c * c * c; k++) any += out[k] != 0;
        if (any) { fprintf(stderr, "[pred_ridge] selftest: flat haze gave %zu band voxels\n", any); fails++; }
    }
    /* 3. a blob (Gaussian in z, y and x): not a sheet (|l2| = |l1|), nothing; and a tube along x: its flanks pass the
     *    sheet test at one scale, the in-plane gradient test refuses them with tangent 1 (the default 2 keeps 3 points
     *    more of the real layers and leaves a tube a thin shell; pipeline_constants.h) */
    {
        size_t k = 0, any = 0;
        PredRidgeOpts o1 = o;
        for (z = 0; z < N; z++) for (y = 0; y < N; y++) for (x = 0; x < N; x++) {
            double dz = z - N / 2.0, dy = y - N / 2.0, dx = x - N / 2.0;
            P[((size_t)z * N + y) * N + x] = (float)(0.1 + 0.8 * exp(-0.5 * (dz * dz + dy * dy + dx * dx) / 2.0));
        }
        if (PredRidge_brick(arena, P, N, N, N, &o, out, NULL) != 0) any = 1;
        for (k = 0; k < (size_t)c * c * c; k++) any += out[k] != 0;
        if (any) { fprintf(stderr, "[pred_ridge] selftest: a blob gave %zu band voxels\n", any); fails++; }
        for (z = 0; z < N; z++) for (y = 0; y < N; y++) {
            double dz = z - N / 2.0, dy = y - N / 2.0, v = 0.1 + 0.8 * exp(-0.5 * (dz * dz + dy * dy) / 1.5);
            for (x = 0; x < N; x++) P[((size_t)z * N + y) * N + x] = (float)v;
        }
        o1.tangent = 1.0;
        any = 0;
        if (PredRidge_brick(arena, P, N, N, N, &o1, out, NULL) != 0) any = 1;
        for (k = 0; k < (size_t)c * c * c; k++) any += out[k] != 0;
        if (any) { fprintf(stderr, "[pred_ridge] selftest: a tube gave %zu band voxels with tangent 1\n", any); fails++; }
    }
    /* 4. a strong tilted sheet (normal (1, 1, 0) / sqrt 2): every band voxel within 1.75 vox of the plane, every column
     *    across it holds band voxels */
    {
        int ok = 1;
        const double s2 = sqrt(2.0);
        for (z = 0; z < N; z++) for (y = 0; y < N; y++) {
            double d = (z + y - N) / s2, v = 0.05 + 0.85 * exp(-0.5 * d * d / 1.2);
            for (x = 0; x < N; x++) P[((size_t)z * N + y) * N + x] = (float)v;
        }
        if (PredRidge_brick(arena, P, N, N, N, &o, out, NULL) != 0) ok = 0;
        for (z = 0; ok && z < c; z++) for (y = 0; ok && y < c; y++) for (x = 0; x < c; x++)
            if (out[((size_t)z * c + y) * c + x] && fabs(((z + h) + (y + h) - N) / s2) > 1.75) {
                ok = 0; fprintf(stderr, "[pred_ridge] selftest: tilted sheet, band voxel (%d, %d, %d) off the plane\n", z + h, y + h, x + h); break;
            }
        for (y = 2; ok && y < c - 2; y++) {          /* the column (y, x = c/2): the plane crosses it at z = N - y */
            int zc = N - (y + h) - h, hit = 0, dz = 0;
            if (zc < 1 || zc >= c - 1) continue;
            for (dz = -2; dz <= 2; dz++) if (zc + dz >= 0 && zc + dz < c) hit |= pr_count_z(out, c, y, c / 2, zc + dz);
            if (!hit) { ok = 0; fprintf(stderr, "[pred_ridge] selftest: tilted sheet has a hole at column y %d\n", y + h); }
        }
        if (!ok) fails++;
    }
    free(P); free(out); Arena_dispose(&arena);
    if (fails) { fprintf(stderr, "[pred_ridge] selftest: %d FAILED\n", fails); return 1; }
    fprintf(stderr, "[pred_ridge] selftest: ok (half floats, packed sub-threshold sheets 4 vox apart kept apart, haze and a blob "
                    "refused, a tube refused at tangent 1, a tilted sheet banded without holes)\n");
    return 0;
}
