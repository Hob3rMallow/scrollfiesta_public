/* edt3d.c -- see edt3d.h. The 1-D transform is the parabola lower envelope of
 * Felzenszwalb & Huttenlocher (2012), as cs_edt1d in src/flatten/closeup_surface.c,
 * here without the argmin and with the three passes gathered from the uint16
 * volume through a stride. Intersections are computed in double. */
#include "edt3d.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define EDT_INF 1.0e30
#define EDT_CAP 65535.0

/* f[0..n) in, out[0..n) = min_q (p - q)^2 + f[q]. v/z: scratch of n + 2. */
static void edt1d(const double *f, size_t n, int32_t *v, double *z, double *out)
{
    long k = -1;
    for (size_t q = 0; q < n; q++) {
        double fq = f[q];
        if (fq >= EDT_INF) continue;
        if (k < 0) { k = 0; v[0] = (int32_t)q; z[0] = -EDT_INF; z[1] = EDT_INF; continue; }
        for (;;) {
            double vk = (double)v[k], qd = (double)q;
            double s = ((fq + qd * qd) - (f[v[k]] + vk * vk)) / (2.0 * qd - 2.0 * vk);
            if (s <= z[k]) { k--; if (k < 0) break; continue; }
            k++;
            v[k] = (int32_t)q; z[k] = s; z[k + 1] = EDT_INF;
            break;
        }
        if (k < 0) { k = 0; v[0] = (int32_t)q; z[0] = -EDT_INF; z[1] = EDT_INF; }
    }
    if (k < 0) {
        for (size_t q = 0; q < n; q++) out[q] = EDT_INF;
        return;
    }
    k = 0;
    for (size_t q = 0; q < n; q++) {
        while (z[k + 1] < (double)q) k++;
        double dq = (double)q - (double)v[k];
        out[q] = dq * dq + f[v[k]];
    }
}

/* One pass over every line of length n with stride st; lines enumerated by (a, b) over
 * na x nb with base offset a*sa + b*sb. */
static void edt_pass(uint16_t *d2, size_t n, size_t st, size_t na, size_t sa, size_t nb, size_t sb)
{
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        double *f = (double *)malloc(n * sizeof *f);
        double *o = (double *)malloc(n * sizeof *o);
        double *z = (double *)malloc((n + 2) * sizeof *z);
        int32_t *v = (int32_t *)malloc((n + 2) * sizeof *v);
        int ok = f && o && z && v;
        long nl = (long)(na * nb), li = 0;
        if (ok) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (li = 0; li < nl; li++) {
                size_t a = (size_t)li / nb, b = (size_t)li % nb;
                size_t base = a * sa + b * sb;
                for (size_t q = 0; q < n; q++) {
                    uint16_t x = d2[base + q * st];
                    f[q] = (x == 65535u) ? EDT_INF : (double)x;
                }
                edt1d(f, n, v, z, o);
                for (size_t q = 0; q < n; q++) {
                    double y = o[q];
                    d2[base + q * st] = (uint16_t)(y >= EDT_CAP ? 65535.0 : (y + 0.5));
                }
            }
        }
        free(f); free(o); free(z); free(v);
    }
}

int Edt3D_sq_u16(Arena_T scratch, const uint8_t *fg, int D, int H, int W, uint16_t *out_d2)
{
    assert(fg && out_d2 && D > 0 && H > 0 && W > 0);
    (void)scratch;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    for (size_t i = 0; i < N; i++) out_d2[i] = fg[i] ? 65535u : 0u;
    size_t HW = (size_t)H * (size_t)W;
    edt_pass(out_d2, (size_t)W, 1, (size_t)D, HW, (size_t)H, (size_t)W);     /* along x */
    edt_pass(out_d2, (size_t)H, (size_t)W, (size_t)D, HW, (size_t)W, 1);     /* along y */
    edt_pass(out_d2, (size_t)D, HW, (size_t)H, (size_t)W, (size_t)W, 1);     /* along z */
    return 0;
}

/* ---------------------------------------------------------------- selftest */

static uint32_t edt_rng(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

int Edt3D_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int D = 19, H = 23, W = 17;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    uint8_t *fg = (uint8_t *)ARENA_ALLOC(arena, N);
    uint16_t *d2 = (uint16_t *)ARENA_ALLOC(arena, N * sizeof *d2);
    uint32_t s = 0x1234567u;
    /* sparse background in a mostly-foreground volume: distances up to ~10 */
    for (size_t i = 0; i < N; i++) fg[i] = (edt_rng(&s) % 97u) ? 1 : 0;
    Edt3D_sq_u16(arena, fg, D, H, W, d2);
    long bad = 0;
    for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        size_t i = (size_t)z * (size_t)H * (size_t)W + (size_t)y * (size_t)W + (size_t)x;
        long best = -1;
        if (!fg[i]) best = 0;
        else {
            for (int zz = 0; zz < D; zz++) for (int yy = 0; yy < H; yy++) for (int xx = 0; xx < W; xx++) {
                size_t j = (size_t)zz * (size_t)H * (size_t)W + (size_t)yy * (size_t)W + (size_t)xx;
                if (fg[j]) continue;
                long dd = (long)(zz - z) * (zz - z) + (long)(yy - y) * (yy - y) + (long)(xx - x) * (xx - x);
                if (best < 0 || dd < best) best = dd;
            }
            if (best < 0) best = 65535;
        }
        if ((long)d2[i] != best) bad++;
    }
    if (bad) { fails++; fprintf(stderr, "[selftest] edt3d: %ld voxels differ from brute force\n", bad); }
    /* all foreground: every voxel reads the cap; all background: zeros */
    memset(fg, 1, N); Edt3D_sq_u16(arena, fg, D, H, W, d2);
    for (size_t i = 0; i < N; i++) if (d2[i] != 65535u) { fails++; fprintf(stderr, "[selftest] edt3d: cap failed\n"); break; }
    memset(fg, 0, N); Edt3D_sq_u16(arena, fg, D, H, W, d2);
    for (size_t i = 0; i < N; i++) if (d2[i] != 0u) { fails++; fprintf(stderr, "[selftest] edt3d: background failed\n"); break; }
    /* a single background voxel at the centre of a 1x1xW line: d2 = (x - c)^2 */
    {
        uint8_t line[31]; uint16_t out[31];
        memset(line, 1, sizeof line); line[15] = 0;
        Edt3D_sq_u16(arena, line, 1, 1, 31, out);
        for (int x = 0; x < 31; x++) if (out[x] != (uint16_t)((x - 15) * (x - 15))) { fails++; fprintf(stderr, "[selftest] edt3d: line failed at %d\n", x); break; }
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[selftest] edt3d (%dx%dx%d vs brute force, cap, line) -> %s\n", D, H, W, fails ? "FAIL" : "ok");
    return fails;
}
