/* label_snap.c -- one tile of scroll-label-snap's mesh snapper (see label_snap.h). The functions mirror
 * vendor/scroll-label-snap/scroll_label_snap/core.py and mesh.py by name; the numpy / scipy semantics they need were
 * measured against numpy 2.5.4 and scipy 1.18.1 in the vendored venv (2026-11-04):
 *   - float32 add.reduce is numpy's pairwise sum; a mean divides in float32; axis-0 reductions run row after row;
 *   - np.median of float32 = the middle value or (x + y) / 2 in float32; np.percentile(float32, int q) = a float64
 *     index, its fraction rounded to float32, a float32 lerp (b - d (1 - g) from g >= 0.5);
 *   - a float32 array against a Python float compares in float32 (NEP 50: the float is rounded to float32 first);
 *   - np.arange with numpy float32 endpoints takes its length from float32 arithmetic, with Python floats from float64;
 *   - edge_strength's interpolation runs in float64 (a float32 x minus an int64 index); the cost table D is float64
 *     once the inside penalty (a Python float times bools) is added;
 *   - scipy's map_coordinates(order 1, 'nearest') clamps the coordinate into the array, weights 1 - t and
 *     1 - (1 - t), corners in odometer order summed in double; gaussian_filter runs z, y, x passes in double with
 *     its symmetric tap order, float32 between passes.
 * Arithmetic that a compiler could fuse (a * b + c) is written as separate statements: the C standard allows
 * contraction only within one expression, so the products round as numpy's do. */

#include "label_snap.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/bkflow.h"
#include "../common/pipeline_constants.h"

#define MAXN 64                  /* bound for the small fixed grids below (17 candidates, 33 offsets, ...) */
#define GMAX 256                 /* bound for a ray grid */
#define BSH  LSNAP_SMOOTH_BLOCK_SHIFT
#define BS   (1 << BSH)
#define BMASK (BS - 1)

/* ------------------------------------------------------------------ numpy reductions */

/* numpy's float32 pairwise sum (@TYPE@_pairwise_sum): < 8 sequential from 0, <= 128 eight accumulators, else split */
static float psum_f32(const float *a, size_t n, size_t stride)
{
    if (n < 8) {
        float res = 0.f;
        for (size_t i = 0; i < n; i++) res += a[i * stride];
        return res;
    }
    if (n <= 128) {
        float r[8];
        size_t i;
        for (int j = 0; j < 8; j++) r[j] = a[(size_t)j * stride];
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + (size_t)j) * stride];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return psum_f32(a, n2, stride) + psum_f32(a + n2 * stride, n - n2, stride);
}

static double psum_f64(const double *a, size_t n)
{
    if (n < 8) {
        double res = 0.0;
        for (size_t i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        size_t i;
        for (int j = 0; j < 8; j++) r[j] = a[j];
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + (size_t)j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return psum_f64(a, n2) + psum_f64(a + n2, n - n2);
}

static int cmp_f32(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int cmp_i32(const void *a, const void *b)
{
    const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

/* np.median of a float32 array (buf is sorted in place) */
static float median_f32(float *buf, size_t n)
{
    qsort(buf, n, sizeof *buf, cmp_f32);
    if (n % 2) return buf[n / 2];
    return (buf[n / 2 - 1] + buf[n / 2]) / 2.0f;
}

/* np.percentile(float32 array, q) for a Python int q, method linear (buf is sorted in place) */
static float percentile_f32(float *buf, size_t n, int q)
{
    qsort(buf, n, sizeof *buf, cmp_f32);
    const double vi = (double)(n - 1) * ((double)q / 100.0);
    size_t i, j;
    if (vi >= (double)(n - 1)) {
        i = j = n - 1;
    } else {
        i = (size_t)floor(vi);
        j = i + 1;
    }
    const double g = vi - floor(vi);
    const float A = buf[i], B = buf[j], d = B - A;
    if (g >= 0.5) {
        const float dg = d * (float)(1.0 - g);
        return B - dg;
    }
    const float dg = d * (float)g;
    return A + dg;
}

/* np.arange(start, stop, step, dtype=float32) with Python floats: length ceil((stop - start) / step) in float64;
 * b[0] = (float)start, b[i] = b[0] + i * ((float)(start + step) - b[0]) in float32 */
static int arange32(double start, double stop, double step, float *out, int cap)
{
    const double len = ceil((stop - start) / step);
    const int n = len > 0 ? (int)len : 0;
    if (n > cap) return -1;
    const float b0 = (float)start, delta = (float)(start + step) - b0;
    for (int i = 0; i < n; i++) {
        const float id = (float)i * delta;
        out[i] = b0 + id;
    }
    return n;
}

/* the same with numpy float32 scalars as endpoints: the length from float32 arithmetic */
static int arange32f(float start, float stop, float step, float *out, int cap)
{
    const float span = stop - start;
    const float q = span / step;
    const double len = ceil((double)q);
    const int n = len > 0 ? (int)len : 0;
    if (n > cap) return -1;
    const float next = start + step, delta = next - start;
    for (int i = 0; i < n; i++) {
        const float id = (float)i * delta;
        out[i] = start + id;
    }
    return n;
}

/* ------------------------------------------------------------------ the CT: whole-box smoothing (the reference) */

size_t LabelSnap_smooth_scratch(int nz, int ny, int nx, double sigma)
{
    const size_t r = (size_t)(4.0 * sigma + 0.5);
    size_t m = (size_t)nz;
    if ((size_t)ny > m) m = (size_t)ny;
    if ((size_t)nx > m) m = (size_t)nx;
    return (m + 2 * r) * (size_t)nx + 64;      /* a line block: (length + halo) x nx doubles */
}

static long reflect_idx(long i, long n)
{
    if (n == 1) return 0;
    const long period = 2 * n;
    i %= period;
    if (i < 0) i += period;
    if (i >= n) i = period - 1 - i;
    return i;
}

/* scipy's _gaussian_kernel1d(sigma, 0, radius): exp(-0.5 / sigma^2 * x^2), divided by its (pairwise) sum */
static int gauss_weights(double sigma, double *w)
{
    const int r = (int)(4.0 * sigma + 0.5);
    double phi[MAXN];
    const double a = -0.5 / (sigma * sigma);
    for (int x = -r; x <= r; x++) phi[x + r] = exp(a * (double)((long)x * (long)x));
    const double s = psum_f64(phi, (size_t)(2 * r + 1));
    for (int x = 0; x <= 2 * r; x++) w[x] = phi[x] / s;
    return r;
}

/* NI_Correlate1D, symmetric kernel: out = x0 w0 + sum_{j = -r..-1} (x[j] + x[-j]) w[j], in double; c points at the
 * centre tap, step between taps */
static inline double corr_at(const double *c, long step, int r, const double *w)
{
    double acc = c[0] * w[r];
    for (int j = -r; j < 0; j++) {
        const double pair = c[j * step] + c[-j * step];
        const double term = pair * w[r + j];
        acc += term;
    }
    return acc;
}

static void corr_lines(const double *line, long n, long step, int r, const double *w, float *out, long ostep, long cnt)
{
    for (long i = 0; i < n; i++) {
        const double *c = line + (i + r) * step;
        float *o = out + i * ostep;
        for (long q = 0; q < cnt; q++) o[q] = (float)corr_at(c + q, step, r, w);
    }
}

void LabelSnap_smooth(const uint8_t *vox, int nz, int ny, int nx, double sigma, float *out, double *scratch)
{
    double w[MAXN];
    const int r = gauss_weights(sigma, w);
    const size_t plane = (size_t)ny * (size_t)nx;
    /* axis 0 (z): for each y, the (nz + 2r) x nx block of reflected lines from the uint8 input */
    for (long y = 0; y < ny; y++) {
        for (long z = -r; z < nz + r; z++) {
            const uint8_t *src = vox + (size_t)reflect_idx(z, nz) * plane + (size_t)y * (size_t)nx;
            double *dst = scratch + (size_t)(z + r) * (size_t)nx;
            for (long x = 0; x < nx; x++) dst[x] = (double)src[x];
        }
        corr_lines(scratch, nz, nx, r, w, out + (size_t)y * (size_t)nx, (long)plane, nx);
    }
    /* axis 1 (y): for each z, the (ny + 2r) x nx block from the first pass's float32 output */
    for (long z = 0; z < nz; z++) {
        float *p = out + (size_t)z * plane;
        for (long y = -r; y < ny + r; y++) {
            const float *src = p + (size_t)reflect_idx(y, ny) * (size_t)nx;
            double *dst = scratch + (size_t)(y + r) * (size_t)nx;
            for (long x = 0; x < nx; x++) dst[x] = (double)src[x];
        }
        corr_lines(scratch, ny, nx, r, w, p, nx, nx);
    }
    /* axis 2 (x): each row */
    for (size_t row = 0; row < (size_t)nz * (size_t)ny; row++) {
        float *p = out + row * (size_t)nx;
        for (long x = -r; x < nx + r; x++) scratch[x + r] = (double)p[reflect_idx(x, nx)];
        corr_lines(scratch, nx, 1, r, w, p, 1, 1);
    }
}

/* ------------------------------------------------------------------ the CT: lazy block smoothing */

/* The smoothed crop, computed BS^3 block by block where it is read. A block's z pass reads the raw voxels of its box
 * plus r on every side (reflected at the crop's faces), its y pass that z output plus r in y and x, its x pass that y
 * output plus r in x: every value is the whole-box pass's value at the same voxel, so each block is bit-identical to
 * LabelSnap_smooth of the crop. At most n_slots blocks are kept, the least recently used given back. */
typedef struct {
    const LabelSnapCrop *crop;
    int       dims[3], nb[3];
    double    w[MAXN];
    int       r;
    Arena_T   arena;
    int32_t  *slot_of;           /* per block: its slot, -1 */
    int32_t  *block_of;          /* per slot: its block */
    uint64_t *stamp;             /* per slot: last use */
    float   **data;              /* per slot: BS^3 floats (allocated on first use) */
    int       n_slots, used;
    uint64_t  clock;
    long     *zs, *ys, *xs;      /* a block's raw box, volume coordinates */
    uint8_t  *raw;
    float    *pz, *py;           /* its z and y passes */
    double   *col;               /* one column of taps */
    long      computed;
    int       failed;            /* a raw read failed: the tile reports it */
} Smooth;

static void sm_init(Smooth *S, Arena_T arena, const LabelSnapCrop *crop, int n_slots)
{
    memset(S, 0, sizeof *S);
    S->crop = crop;
    S->arena = arena;
    size_t nblk = 1;
    for (int d = 0; d < 3; d++) {
        S->dims[d] = crop->dims[d];
        S->nb[d] = (crop->dims[d] + BS - 1) >> BSH;
        nblk *= (size_t)S->nb[d];
    }
    S->r = gauss_weights(LSNAP_SIGMA_CT, S->w);
    S->slot_of = ARENA_ALLOC(arena, (nblk ? nblk : 1) * sizeof(int32_t));
    for (size_t b = 0; b < nblk; b++) S->slot_of[b] = -1;
    S->n_slots = (size_t)n_slots < nblk ? n_slots : (int)nblk;
    if (S->n_slots < 1) S->n_slots = 1;
    S->block_of = ARENA_ALLOC(arena, (size_t)S->n_slots * sizeof(int32_t));
    S->stamp = ARENA_CALLOC(arena, (size_t)S->n_slots, sizeof(uint64_t));
    S->data = ARENA_CALLOC(arena, (size_t)S->n_slots, sizeof(float *));
    const size_t e = (size_t)(BS + 2 * S->r);
    S->zs = ARENA_ALLOC(arena, e * sizeof(long));
    S->ys = ARENA_ALLOC(arena, e * sizeof(long));
    S->xs = ARENA_ALLOC(arena, e * sizeof(long));
    S->raw = ARENA_ALLOC(arena, e * e * e);
    S->pz = ARENA_ALLOC(arena, (size_t)BS * e * e * sizeof(float));
    S->py = ARENA_ALLOC(arena, (size_t)BS * (size_t)BS * e * sizeof(float));
    S->col = ARENA_ALLOC(arena, e * sizeof(double));
}

static void sm_compute(Smooth *S, size_t bi, float *out)
{
    const int r = S->r;
    const long bx = (long)(bi % (size_t)S->nb[2]), by = (long)((bi / (size_t)S->nb[2]) % (size_t)S->nb[1]);
    const long bz = (long)(bi / ((size_t)S->nb[2] * (size_t)S->nb[1]));
    const long z0 = bz << BSH, y0 = by << BSH, x0 = bx << BSH;
    const int nzo = (int)(S->dims[0] - z0 < BS ? S->dims[0] - z0 : BS);
    const int nyo = (int)(S->dims[1] - y0 < BS ? S->dims[1] - y0 : BS);
    const int nxo = (int)(S->dims[2] - x0 < BS ? S->dims[2] - x0 : BS);
    const int nzr = nzo + 2 * r, nyr = nyo + 2 * r, nxr = nxo + 2 * r;
    const long *lo = S->crop->lo;
    for (int a = 0; a < nzr; a++) S->zs[a] = lo[0] + reflect_idx(z0 - r + a, S->dims[0]);
    for (int b = 0; b < nyr; b++) S->ys[b] = lo[1] + reflect_idx(y0 - r + b, S->dims[1]);
    for (int c = 0; c < nxr; c++) S->xs[c] = lo[2] + reflect_idx(x0 - r + c, S->dims[2]);
    if (S->crop->raw(S->crop->ctx, S->zs, nzr, S->ys, nyr, S->xs, nxr, S->raw) != 0) {
        S->failed = 1;
        memset(out, 0, (size_t)BS * BS * BS * sizeof(float));
        return;
    }
    const double *w = S->w;
    /* z pass: pz[a][b][c] for a < nzo, all b, c of the box */
    const size_t pl = (size_t)nyr * (size_t)nxr;
    for (int a = 0; a < nzo; a++)
        for (size_t bc = 0; bc < pl; bc++) {
            for (int k = 0; k <= 2 * r; k++) S->col[k] = (double)S->raw[(size_t)(a + k) * pl + bc];
            S->pz[(size_t)a * pl + bc] = (float)corr_at(S->col + r, 1, r, w);
        }
    /* y pass: py[a][b][c] for b < nyo, all c */
    for (int a = 0; a < nzo; a++)
        for (int b = 0; b < nyo; b++)
            for (int c = 0; c < nxr; c++) {
                const float *src = S->pz + (size_t)a * pl + (size_t)b * (size_t)nxr + (size_t)c;
                for (int k = 0; k <= 2 * r; k++) S->col[k] = (double)src[(size_t)k * (size_t)nxr];
                S->py[((size_t)a * (size_t)nyo + (size_t)b) * (size_t)nxr + (size_t)c] = (float)corr_at(S->col + r, 1, r, w);
            }
    /* x pass into the block */
    for (int a = 0; a < nzo; a++)
        for (int b = 0; b < nyo; b++) {
            const float *src = S->py + ((size_t)a * (size_t)nyo + (size_t)b) * (size_t)nxr;
            float *dst = out + ((size_t)a << (2 * BSH)) + ((size_t)b << BSH);
            for (int c = 0; c < nxo; c++) {
                for (int k = 0; k <= 2 * r; k++) S->col[k] = (double)src[c + k];
                dst[c] = (float)corr_at(S->col + r, 1, r, w);
            }
        }
}

static const float *sm_block(Smooth *S, size_t bi)
{
    int32_t s = S->slot_of[bi];
    if (s >= 0) {
        S->stamp[s] = ++S->clock;
        return S->data[s];
    }
    if (S->used < S->n_slots) {
        s = S->used++;
        S->data[s] = ARENA_ALLOC(S->arena, (size_t)BS * BS * BS * sizeof(float));
    } else {
        s = 0;
        for (int k = 1; k < S->n_slots; k++)
            if (S->stamp[k] < S->stamp[s]) s = k;
        S->slot_of[S->block_of[s]] = -1;
    }
    sm_compute(S, bi, S->data[s]);
    S->computed++;
    S->slot_of[bi] = s;
    S->block_of[s] = (int32_t)bi;
    S->stamp[s] = ++S->clock;
    return S->data[s];
}

static inline size_t sm_index(const Smooth *S, long z, long y, long x)
{
    return ((size_t)(z >> BSH) * (size_t)S->nb[1] + (size_t)(y >> BSH)) * (size_t)S->nb[2] + (size_t)(x >> BSH);
}

static inline size_t sm_offset(long z, long y, long x)
{
    return ((size_t)(z & BMASK) << (2 * BSH)) | ((size_t)(y & BMASK) << BSH) | (size_t)(x & BMASK);
}

static float sm_at(Smooth *S, long z, long y, long x)
{
    return sm_block(S, sm_index(S, z, y, x))[sm_offset(z, y, x)];
}

/* scipy.ndimage.map_coordinates(ct_s, order=1, mode='nearest') at one point (crop coordinates) */
static float tri(Smooth *S, float fz, float fy, float fx)
{
    const double c[3] = {fz, fy, fx};
    long i0[3], i1[3];
    double wt[3][2];
    for (int d = 0; d < 3; d++) {
        double cc = c[d];
        const double hi = (double)(S->dims[d] - 1);
        if (cc < 0) cc = 0;
        else if (cc > hi) cc = hi;
        const double f = floor(cc);
        const double t = cc - f;
        i0[d] = (long)f;
        i1[d] = i0[d] + 1 < S->dims[d] ? i0[d] + 1 : S->dims[d] - 1;
        wt[d][0] = 1.0 - t;
        wt[d][1] = 1.0 - wt[d][0];
    }
    float v[8];
    const size_t b0 = sm_index(S, i0[0], i0[1], i0[2]);
    if (b0 == sm_index(S, i1[0], i1[1], i1[2])) {
        const float *blk = sm_block(S, b0);
        int k = 0;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int e = 0; e < 2; e++) v[k++] = blk[sm_offset(a ? i1[0] : i0[0], b ? i1[1] : i0[1], e ? i1[2] : i0[2])];
    } else {
        int k = 0;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int e = 0; e < 2; e++) v[k++] = sm_at(S, a ? i1[0] : i0[0], b ? i1[1] : i0[1], e ? i1[2] : i0[2]);
    }
    double sum = 0.0;
    int k = 0;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int e = 0; e < 2; e++) {
                double coeff = (double)v[k++];
                coeff *= wt[0][a];
                coeff *= wt[1][b];
                coeff *= wt[2][e];
                sum += coeff;
            }
    return (float)sum;
}

/* ------------------------------------------------------------------ rays (core._rays) */

/* profile columns sample(ct_s, pts + g * n), one per distinct offset g, kept. They are filled vertex by vertex for a
 * whole list of offsets at once (rays_fill), so the smoothed blocks a vertex's rays read stay in the cache. */
typedef struct {
    Smooth      *sm;
    const float *pts, *nrm;      /* N x 3 each, crop coordinates */
    size_t       n;
    float       *keys;
    float      **cols;
    int          n_cols, cap;
    Arena_T      arena;
} Rays;

static int ray_find(const Rays *R, float g)
{
    for (int i = 0; i < R->n_cols; i++)
        if (R->keys[i] == g) return i;
    return -1;
}

static void rays_fill(Rays *R, const float *gs, int ng)
{
    float fresh[5 * GMAX];
    int nf = 0;
    for (int k = 0; k < ng; k++) {
        if (ray_find(R, gs[k]) >= 0) continue;
        int dup = 0;
        for (int q = 0; q < nf && !dup; q++) dup = fresh[q] == gs[k];
        if (!dup && nf < 5 * GMAX) fresh[nf++] = gs[k];
    }
    if (!nf) return;
    if (R->n_cols + nf > R->cap) {
        const int cap = R->n_cols + nf + 64;
        float *k2 = ARENA_ALLOC(R->arena, (size_t)cap * sizeof *k2);
        float **c2 = ARENA_ALLOC(R->arena, (size_t)cap * sizeof *c2);
        if (R->n_cols) {
            memcpy(k2, R->keys, (size_t)R->n_cols * sizeof *k2);
            memcpy(c2, R->cols, (size_t)R->n_cols * sizeof *c2);
        }
        R->keys = k2;
        R->cols = c2;
        R->cap = cap;
    }
    float **col = R->cols + R->n_cols;
    for (int k = 0; k < nf; k++) {
        col[k] = ARENA_ALLOC(R->arena, (R->n ? R->n : 1) * sizeof(float));
        R->keys[R->n_cols + k] = fresh[k];
    }
    for (size_t p = 0; p < R->n; p++) {
        const float *q = R->pts + 3 * p, *nn = R->nrm + 3 * p;
        for (int k = 0; k < nf; k++) {
            const float g = fresh[k];
            const float gz = g * nn[0], gy = g * nn[1], gx = g * nn[2];
            const float z = q[0] + gz, y = q[1] + gy, x = q[2] + gx;
            col[k][p] = tri(R->sm, z, y, x);
        }
    }
    R->n_cols += nf;
}

static const float *ray(Rays *R, float g)
{
    int i = ray_find(R, g);
    if (i < 0) {
        rays_fill(R, &g, 1);
        i = R->n_cols - 1;
    }
    return R->cols[i];
}

/* ------------------------------------------------------------------ the offset grids (computed once, for the rays) */

static void minmax(const float *v, int n, float *lo, float *hi)
{
    *lo = *hi = v[0];
    for (int k = 1; k < n; k++) {
        if (v[k] < *lo) *lo = v[k];
        if (v[k] > *hi) *hi = v[k];
    }
}

/* edge_strength's grid for candidates tv: arange(lo_t + offs[0], hi_t + offs[-1] + 1e-6, 0.5) (numpy float32 scalars) */
static int es_grid(const float *tv, int nt, float *grid)
{
    float offs[MAXN], lo, hi;
    const int no = arange32(-LSNAP_EDGE_WIDE - LSNAP_EDGE_HALF, LSNAP_EDGE_WIDE + LSNAP_EDGE_HALF + 1e-6, 0.5, offs, MAXN);
    minmax(tv, nt, &lo, &hi);
    const float start = lo + offs[0];
    const float top = hi + offs[no - 1];
    const float stop = top + (float)1e-6;
    return arange32f(start, stop, 0.5f, grid, GMAX);
}

/* template_scores' grid: (t0 - half + step * arange(n_g)).astype(float32) */
static int tmpl_grid(const float *ts, int nt, float *grid)
{
    const double half = LSNAP_TEMPLATE_HALF, step = LSNAP_T_STEP;
    const double t0 = ts[0];
    const int n_g = (int)lround(((double)ts[nt - 1] - t0 + 2 * half) / step) + 1;
    for (int g = 0; g < n_g; g++) grid[g] = (float)(t0 - half + step * (double)g);
    return n_g;
}

/* inside_sheet's grid: arange(ts.min() + c_off - reach, ts.max() + c_off + reach + 1e-6, 0.5) (Python floats) */
static int inside_grid(const float *ts, int nt, double c_off, float *grid)
{
    const double reach = LSNAP_INSIDE_REACH;
    return arange32((double)ts[0] + c_off - reach, (double)ts[nt - 1] + c_off + reach + 1e-6, 0.5, grid, GMAX);
}

/* ------------------------------------------------------------------ scores */

/* at(x) of edge_strength: the profile column pair and weight for offset x on the grid */
static void at_index(float x, const float *grid, int G, int *i0, double *w)
{
    const float d = x - grid[0];
    const float f = d / 0.5f;
    long i = (long)floor((double)f);
    if (i < 0) i = 0;
    if (i > G - 2) i = G - 2;
    double ww = (double)f - (double)i;
    if (ww < 0) ww = 0;
    if (ww > 1) ww = 1;
    *i0 = (int)i;
    *w = ww;
}

static inline double at_val(const float *const *col, int i0, double w, size_t p)
{
    const double a = (double)col[i0][p] * (1.0 - w);
    const double b = (double)col[i0 + 1][p] * w;
    return a + b;
}

/* core.edge_strength for the samples idx[0..m) (NULL: all) along sign * n, candidates tv[0..nt): E[m x nt] float32 */
static void edge_strength(Rays *R, int sign, const size_t *idx, size_t m, const float *tv, int nt, float *E)
{
    const double h = LSNAP_EDGE_HALF, wide = LSNAP_EDGE_WIDE;
    float back[MAXN], front[MAXN], grid[GMAX];
    const int nb = arange32(-wide, -0.5 + 1e-6, 0.5, back, MAXN);
    const int nf = arange32(0.5, wide + 1e-6, 0.5, front, MAXN);
    const int G = es_grid(tv, nt, grid);
    const float *col[GMAX];
    for (int g = 0; g < G; g++) {
        const float key = sign > 0 ? grid[g] : -grid[g];
        col[g] = ray(R, key);
    }
    for (int k = 0; k < nt; k++) {
        const float t = tv[k];
        int in[2], ib[MAXN], ifr[MAXN];
        double wn[2], wb[MAXN], wf[MAXN];
        at_index(t - (float)h, grid, G, &in[0], &wn[0]);
        at_index(t + (float)h, grid, G, &in[1], &wn[1]);
        for (int s = 0; s < nb; s++) at_index(t + back[s], grid, G, &ib[s], &wb[s]);
        for (int s = 0; s < nf; s++) at_index(t + front[s], grid, G, &ifr[s], &wf[s]);
        for (size_t q = 0; q < m; q++) {
            const size_t p = idx ? idx[q] : q;
            const double narrow = at_val(col, in[0], wn[0], p) - at_val(col, in[1], wn[1], p);
            double bv[MAXN], fv[MAXN];
            for (int s = 0; s < nb; s++) bv[s] = at_val(col, ib[s], wb[s], p);
            for (int s = 0; s < nf; s++) fv[s] = at_val(col, ifr[s], wf[s], p);
            const double mb = psum_f64(bv, (size_t)nb) / (double)nb;
            const double mf = psum_f64(fv, (size_t)nf) / (double)nf;
            const double wide_step = mb - mf;
            E[q * (size_t)nt + (size_t)k] = (float)(narrow < wide_step ? narrow : wide_step);
        }
    }
}

/* core.estimate_convention over the samples idx[0..m) (NULL: all): (offset, scale) */
static void estimate_convention(Rays *R, const size_t *idx, size_t m, double *offset, double *scale)
{
    *offset = 0.0;
    *scale = 1.0;
    if (m == 0) return;
    Arena_Mark mk = Arena_save(R->arena);
    float tf[MAXN];
    const int ntf = arange32(-LSNAP_CONV_REACH, LSNAP_CONV_REACH + 0.001, LSNAP_CONV_STEP, tf, MAXN);
    float *E = ARENA_ALLOC(R->arena, m * (size_t)ntf * sizeof(float));
    float *peak = ARENA_ALLOC(R->arena, m * sizeof(float));
    float *buf = ARENA_ALLOC(R->arena, m * sizeof(float));
    float *best = ARENA_ALLOC(R->arena, m * sizeof(float));
    edge_strength(R, 1, idx, m, tf, ntf, E);
    for (size_t q = 0; q < m; q++) {
        float mx = E[q * (size_t)ntf];
        for (int k = 1; k < ntf; k++)
            if (E[q * (size_t)ntf + (size_t)k] > mx) mx = E[q * (size_t)ntf + (size_t)k];
        peak[q] = mx;
        buf[q] = mx;
    }
    const float thr = percentile_f32(buf, m, 50);
    size_t ns = 0;
    for (size_t q = 0; q < m; q++) {
        if (!(peak[q] > thr)) continue;
        int am = 0;
        for (int k = 1; k < ntf; k++)
            if (E[q * (size_t)ntf + (size_t)k] > E[q * (size_t)ntf + (size_t)am]) am = k;
        best[ns] = tf[am];
        buf[ns] = peak[q];
        ns++;
    }
    if (ns) {
        *offset = (double)median_f32(best, ns);
        *scale = (double)median_f32(buf, ns);
    }
    if (*scale < 1e-3) *scale = 1e-3;
    Arena_restore(R->arena, mk);
}

/* one normalised template window: W[u] = (prof[k + u] - mean) / (norm + 1e-6), float32 */
static void window_norm(const float *prof, int k, float *W)
{
    float v[MAXN], sq[MAXN];
    for (int u = 0; u < 17; u++) v[u] = prof[k + u];
    const float mean = psum_f32(v, 17, 1) / 17.0f;
    for (int u = 0; u < 17; u++) {
        v[u] = v[u] - mean;
        sq[u] = v[u] * v[u];
    }
    const float nrm = sqrtf(psum_f32(sq, 17, 1));
    const float den = nrm + (float)1e-6;
    for (int u = 0; u < 17; u++) W[u] = v[u] / den;
}

/* a 17-term dot product (numpy: OpenBLAS sgemv / sdot; their summation order is not reproduced) */
static float dot17(const float *a, const float *b)
{
    float s = 0.f;
    for (int u = 0; u < 17; u++) {
        const float t = a[u] * b[u];
        s += t;
    }
    return s;
}

/* core.template_scores with ref given (the profile learned here): S[N x NT]. 0, or -1. */
static int template_scores(Rays *R, const float *ts, int nt, int k0, const uint8_t *ref, float *S)
{
    const double half = LSNAP_TEMPLATE_HALF, step = LSNAP_T_STEP;
    if ((int)lround(2 * half / step) + 1 != 17) return -1;            /* the windows below are 17 wide */
    float grid[GMAX];
    const int n_g = tmpl_grid(ts, nt, grid);
    const float *col[GMAX];
    for (int g = 0; g < n_g; g++) col[g] = ray(R, grid[g]);
    const size_t N = R->n;
    size_t n_ref = 0;
    for (size_t p = 0; p < N; p++) n_ref += ref[p] != 0;
    if (n_ref == 0) return -1;
    Arena_Mark mk = Arena_save(R->arena);
    float *Wr = ARENA_ALLOC(R->arena, n_ref * (size_t)nt * 17 * sizeof(float));
    int32_t *best = ARENA_ALLOC(R->arena, n_ref * sizeof(int32_t));
    int32_t *sorted = ARENA_ALLOC(R->arena, n_ref * sizeof(int32_t));
    float prof[GMAX];
    size_t r = 0;
    for (size_t p = 0; p < N; p++) {
        if (!ref[p]) continue;
        for (int g = 0; g < n_g; g++) prof[g] = col[g][p];
        for (int k = 0; k < nt; k++) window_norm(prof, k, Wr + (r * (size_t)nt + (size_t)k) * 17);
        r++;
    }
    float tmpl[17];
    for (int u = 0; u < 17; u++) {                                  /* mean over axis 0: row after row */
        float acc = Wr[(size_t)k0 * 17 + (size_t)u];
        for (r = 1; r < n_ref; r++) acc += Wr[(r * (size_t)nt + (size_t)k0) * 17 + (size_t)u];
        tmpl[u] = acc / (float)n_ref;
    }
    float nrm = sqrtf(dot17(tmpl, tmpl)) + (float)1e-6;
    for (int u = 0; u < 17; u++) tmpl[u] /= nrm;
    for (r = 0; r < n_ref; r++) {
        int am = 0;
        float bv = dot17(Wr + (r * (size_t)nt) * 17, tmpl);
        for (int k = 1; k < nt; k++) {
            const float v = dot17(Wr + (r * (size_t)nt + (size_t)k) * 17, tmpl);
            if (v > bv) {
                bv = v;
                am = k;
            }
        }
        best[r] = am;
    }
    memcpy(sorted, best, n_ref * sizeof(int32_t));
    qsort(sorted, n_ref, sizeof(int32_t), cmp_i32);
    const double med = n_ref % 2 ? (double)sorted[n_ref / 2] : ((double)sorted[n_ref / 2 - 1] + (double)sorted[n_ref / 2]) / 2.0;
    const int med_i = (int)med;                                     /* Python int(): toward zero */
    for (int u = 0; u < 17; u++) {
        float acc = 0.f;
        for (r = 0; r < n_ref; r++) {
            int b = best[r] - med_i + k0;
            if (b < 0) b = 0;
            if (b > nt - 1) b = nt - 1;
            const float v = Wr[(r * (size_t)nt + (size_t)b) * 17 + (size_t)u];
            acc = r ? acc + v : v;
        }
        tmpl[u] = acc / (float)n_ref;
    }
    nrm = sqrtf(dot17(tmpl, tmpl)) + (float)1e-6;
    for (int u = 0; u < 17; u++) tmpl[u] /= nrm;
    Arena_restore(R->arena, mk);
    for (size_t p = 0; p < N; p++) {
        float W[17];
        for (int g = 0; g < n_g; g++) prof[g] = col[g][p];
        for (int k = 0; k < nt; k++) {
            window_norm(prof, k, W);
            S[p * (size_t)nt + (size_t)k] = dot17(W, tmpl);
        }
    }
    return 0;
}

/* core.inside_sheet: inside[N x NT]; *thr_out = its papyrus level */
static void inside_sheet(Rays *R, const float *ts, int nt, double c_off, uint8_t *inside, double *thr_out)
{
    const double reach = LSNAP_INSIDE_REACH;
    float grid[GMAX];
    const int G = inside_grid(ts, nt, c_off, grid);
    const float *col[GMAX];
    for (int g = 0; g < G; g++) col[g] = ray(R, grid[g]);
    const size_t N = R->n;
    memset(inside, 0, N * (size_t)nt);
    *thr_out = 0;
    if (N == 0) return;
    /* thr = median(near) + margin * (p90 - p10), near = prof[:, |grid - c_off| <= 3] */
    int nearc[GMAX], nn = 0;
    const float cf = (float)c_off;
    for (int g = 0; g < G; g++) {
        const float d = grid[g] - cf;
        if (fabsf(d) <= 3.0f) nearc[nn++] = g;
    }
    Arena_Mark mk = Arena_save(R->arena);
    float *buf = ARENA_ALLOC(R->arena, N * (size_t)(nn ? nn : 1) * sizeof(float));
    size_t q = 0;
    for (size_t p = 0; p < N; p++)
        for (int c = 0; c < nn; c++) buf[q++] = col[nearc[c]][p];
    const float med = median_f32(buf, q);
    const float p90 = percentile_f32(buf, q, 90), p10 = percentile_f32(buf, q, 10);
    Arena_restore(R->arena, mk);
    const float spread = p90 - p10;
    const double thr = (double)med + LSNAP_INSIDE_MARGIN * (double)spread;
    const float thr32 = (float)thr;                     /* a float32 array against a Python float: float32 */
    *thr_out = thr;
    float offs[MAXN];
    const int no = arange32(0.5, reach + 1e-6, 0.5, offs, MAXN);
    for (int k = 0; k < nt; k++) {
        if (ts[k] <= 0) continue;                       /* solve_surface: inside[:, ts <= 0] = False */
        const float e = ts[k] + cf;
        int kl[MAXN], kr[MAXN];
        for (int o = 0; o < no; o++) {
            const float xl = e - offs[o], xr = e + offs[o];
            const float fl = (xl - grid[0]) / 0.5f, fr = (xr - grid[0]) / 0.5f;
            const long a = (long)nearbyint((double)fl), b = (long)nearbyint((double)fr);   /* np.rint: half to even */
            kl[o] = (int)(a < 0 ? 0 : a > G - 1 ? G - 1 : a);
            kr[o] = (int)(b < 0 ? 0 : b > G - 1 ? G - 1 : b);
        }
        for (size_t p = 0; p < N; p++) {
            float vl[MAXN], vr[MAXN];
            for (int o = 0; o < no; o++) {
                vl[o] = col[kl[o]][p];
                vr[o] = col[kr[o]][p];
            }
            const float ml = psum_f32(vl, (size_t)no, 1) / (float)no, mr = psum_f32(vr, (size_t)no, 1) / (float)no;
            inside[p * (size_t)nt + (size_t)k] = (uint8_t)((ml > thr32) && (mr > thr32));
        }
    }
}

/* ------------------------------------------------------------------ the solve */

int LabelSnap_solve_shifts(Arena_T arena, const double *D, int32_t N, int32_t L, const int32_t *pi, const int32_t *pj,
                           int32_t n_pairs, double w, int32_t K, int32_t *labels)
{
    if (N <= 0) return 0;
    if (L < 2) {
        for (int32_t p = 0; p < N; p++) labels[p] = 0;
        return 0;
    }
    Arena_Mark mk = Arena_save(arena);
    const size_t NL = (size_t)N * (size_t)L;
    double *Dn = ARENA_ALLOC(arena, NL * sizeof(double));
    double *f = ARENA_ALLOC(arena, NL * sizeof(double));
    double dmax = 0;
    for (int32_t p = 0; p < N; p++) {
        const double *d = D + (size_t)p * (size_t)L;
        double mn = d[0];
        for (int32_t l = 1; l < L; l++)
            if (d[l] < mn) mn = d[l];
        double *dn = Dn + (size_t)p * (size_t)L, *ff = f + (size_t)p * (size_t)L;
        for (int32_t l = 0; l < L; l++) {
            dn[l] = d[l] - mn;
            if (dn[l] > dmax || (p == 0 && l == 0)) dmax = dn[l];
        }
        double run = dn[0];
        for (int32_t l = 0; l < L; l++) {                          /* min accumulated from the left */
            if (dn[l] < run) run = dn[l];
            ff[l] = run;
        }
        run = dn[L - 1];
        for (int32_t l = L - 1; l >= 0; l--) {                     /* and from the right; the V-shaped envelope */
            if (dn[l] < run) run = dn[l];
            if (run > ff[l]) ff[l] = run;
        }
    }
    const double big = dmax * (double)N + w * (double)n_pairs * (double)L + 1.0;
    const int hard = K >= 0 && K < L - 1;
    const size_t pairs_needed = (size_t)(L - 2) * (size_t)N + (size_t)n_pairs * (size_t)(L - 1) +
                                (hard ? 2 * (size_t)n_pairs * (size_t)(L - 1 - K) : 0);
    const int32_t nodes = N * (L - 1);
    BKFlow_T g = BKFlow_new(arena, nodes, pairs_needed);
    if (!g) {
        Arena_restore(arena, mk);
        return -1;
    }
    for (int32_t p = 0; p < N; p++) {
        const double *ff = f + (size_t)p * (size_t)L;
        for (int32_t l = 0; l < L - 1; l++) {
            const double df = ff[l + 1] - ff[l];
            BKFlow_add_tedge(g, p * (L - 1) + l, df < 0 ? -df : 0.0, df > 0 ? df : 0.0);
        }
    }
    for (int32_t p = 0; p < N && L > 2; p++) {
        const double *dn = Dn + (size_t)p * (size_t)L, *ff = f + (size_t)p * (size_t)L;
        for (int32_t l = 0; l < L - 2; l++)
            BKFlow_add_edge(g, p * (L - 1) + l, p * (L - 1) + l + 1, dn[l + 1] - ff[l + 1], big);
    }
    for (int32_t e = 0; e < n_pairs; e++)
        for (int32_t l = 0; l < L - 1; l++)
            BKFlow_add_edge(g, pi[e] * (L - 1) + l, pj[e] * (L - 1) + l, w, w);
    if (hard) {
        for (int32_t e = 0; e < n_pairs; e++)
            for (int32_t l = K; l < L - 1; l++)
                BKFlow_add_edge(g, pi[e] * (L - 1) + l, pj[e] * (L - 1) + l - K, big, 0.0);
        for (int32_t e = 0; e < n_pairs; e++)
            for (int32_t l = K; l < L - 1; l++)
                BKFlow_add_edge(g, pj[e] * (L - 1) + l, pi[e] * (L - 1) + l - K, big, 0.0);
    }
    BKFlow_maxflow(g);
    uint8_t *sink = ARENA_ALLOC(arena, (size_t)nodes);
    BKFlow_sink_side(g, sink);
    for (int32_t p = 0; p < N; p++) {
        int32_t c = 0;
        for (int32_t l = 0; l < L - 1; l++) c += !sink[p * (L - 1) + l];
        labels[p] = c;
    }
    Arena_restore(arena, mk);
    return 0;
}

/* ------------------------------------------------------------------ the window */

typedef struct {
    float   *pts, *nrm;          /* N x 3, crop coordinates, oriented normals (papyrus -> gap) */
    int32_t *where;              /* N: window index of each sample */
    size_t   n;
    int32_t *pi, *pj;
    int32_t  n_pairs;
    int32_t *comp;               /* N: sheet (4-connected component) */
    int32_t  n_comp;
} Prep;

/* mesh._grid_diff along axis (0 rows, 1 columns), float32 */
static void grid_diff(const float *P, const uint8_t *valid, int H, int W, int axis, float *d, uint8_t *okd)
{
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            const size_t i = (size_t)r * (size_t)W + (size_t)c;
            const int hasf = axis ? c + 1 < W : r + 1 < H, hasb = axis ? c > 0 : r > 0;
            const size_t fi = axis ? i + 1 : i + (size_t)W, bi = axis ? i - 1 : i - (size_t)W;
            const int fok = hasf && valid[i] && valid[fi], bok = hasb && valid[bi] && valid[i];
            const float cnt = (float)fok + (float)bok;
            for (int k = 0; k < 3; k++) {
                const float fwd = hasf ? P[fi * 3 + (size_t)k] - P[i * 3 + (size_t)k] : 0.f;
                const float bwd = hasb ? P[i * 3 + (size_t)k] - P[bi * 3 + (size_t)k] : 0.f;
                const float a = fwd * (float)fok, b = bwd * (float)bok;
                const float s = a + b;
                d[i * 3 + (size_t)k] = s / (cnt > 1.f ? cnt : 1.f);
            }
            okd[i] = (uint8_t)(cnt > 0);
        }
}

static int32_t uf_find(int32_t *par, int32_t a)
{
    while (par[a] != a) {
        par[a] = par[par[a]];
        a = par[a];
    }
    return a;
}

void LabelSnap_vertex_normals(Arena_T arena, const float *P, const uint8_t *valid, int H, int W, float *N, uint8_t *ok)
{
    const size_t HW = (size_t)H * (size_t)W;
    Arena_Mark mk = Arena_save(arena);
    float *dc = ARENA_ALLOC(arena, HW * 3 * sizeof(float)), *dr = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    uint8_t *okc = ARENA_ALLOC(arena, HW), *okr = ARENA_ALLOC(arena, HW);
    grid_diff(P, valid, H, W, 1, dc, okc);
    grid_diff(P, valid, H, W, 0, dr, okr);
    for (size_t i = 0; i < HW; i++) {
        /* np.cross(dc[::-1], dr[::-1]) in (x, y, z): a = (dcx, dcy, dcz), b = (drx, dry, drz) */
        const float a0 = dc[i * 3 + 2], a1 = dc[i * 3 + 1], a2 = dc[i * 3 + 0];
        const float b0 = dr[i * 3 + 2], b1 = dr[i * 3 + 1], b2 = dr[i * 3 + 0];
        const float p0 = a1 * b2, q0 = a2 * b1, p1 = a2 * b0, q1 = a0 * b2, p2 = a0 * b1, q2 = a1 * b0;
        const float c0 = p0 - q0, c1 = p1 - q1, c2 = p2 - q2;
        const float s0 = c0 * c0, s1 = c1 * c1, s2 = c2 * c2;
        const float norm = sqrtf((s0 + s1) + s2);
        const int o = valid[i] && okc[i] && okr[i] && norm > 1e-6f;
        const float m = norm > 1e-12f ? norm : 1e-12f;
        ok[i] = (uint8_t)o;
        N[i * 3 + 0] = o ? c2 / m : 0.f;
        N[i * 3 + 1] = o ? c1 / m : 0.f;
        N[i * 3 + 2] = o ? c0 / m : 0.f;
    }
    Arena_restore(arena, mk);
}

void LabelSnap_densify_normals(const float *N, const uint8_t *ok, size_t n, int normal_sign, float *Nd, uint8_t *vd)
{
    const float sg = (float)normal_sign;
    for (size_t i = 0; i < n; i++) {
        /* densify at factor 1: the same normals (times the sign first, as Nn = N * sign is what snap_segment densifies;
         * the product is exact), renormalised; a sample when the normal's norm > 0.5 */
        const float nz = N[i * 3 + 0] * sg, ny = N[i * 3 + 1] * sg, nx = N[i * 3 + 2] * sg;
        const float t0 = nz * nz, t1 = ny * ny, t2 = nx * nx;
        const float n2 = sqrtf((t0 + t1) + t2);
        const float m2 = n2 > 1e-12f ? n2 : 1e-12f;
        vd[i] = (uint8_t)(ok[i] && n2 > 0.5f);
        Nd[i * 3 + 0] = nz / m2;
        Nd[i * 3 + 1] = ny / m2;
        Nd[i * 3 + 2] = nx / m2;
    }
}

/* mesh.prepare_mesh at factor 1: vertex normals, densify's validity and renormalisation, the sign, grid_pairs */
static void prepare(Arena_T arena, const float *Pvol, const uint8_t *valid, int H, int W, const long *lo,
                    int normal_sign, Prep *pp)
{
    const size_t HW = (size_t)H * (size_t)W;
    float *Q = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    for (size_t i = 0; i < HW * 3; i++) Q[i] = (float)((double)Pvol[i] - (double)lo[i % 3]);
    float *N0 = ARENA_ALLOC(arena, HW * 3 * sizeof(float)), *N = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    uint8_t *ok = ARENA_ALLOC(arena, HW), *vd = ARENA_ALLOC(arena, HW);
    LabelSnap_vertex_normals(arena, Q, valid, H, W, N0, ok);
    /* prepare_mesh densifies the unsigned normals, then multiplies by the sign: (n / |n|) * s, the same floats as
     * (n * s) / |n * s| since the sign product is exact */
    LabelSnap_densify_normals(N0, ok, HW, normal_sign, N, vd);
    size_t n = 0;
    int32_t *sample_of = ARENA_ALLOC(arena, HW * sizeof(int32_t));
    for (size_t i = 0; i < HW; i++) sample_of[i] = vd[i] ? (int32_t)n++ : -1;
    pp->n = n;
    pp->pts = ARENA_ALLOC(arena, (n ? n : 1) * 3 * sizeof(float));
    pp->nrm = ARENA_ALLOC(arena, (n ? n : 1) * 3 * sizeof(float));
    pp->where = ARENA_ALLOC(arena, (n ? n : 1) * sizeof(int32_t));
    for (size_t i = 0; i < HW; i++) {
        const int32_t s = sample_of[i];
        if (s < 0) continue;
        for (int k = 0; k < 3; k++) {
            pp->pts[(size_t)s * 3 + (size_t)k] = Q[i * 3 + (size_t)k];
            pp->nrm[(size_t)s * 3 + (size_t)k] = N[i * 3 + (size_t)k];
        }
        pp->where[s] = (int32_t)i;
    }
    /* grid_pairs: horizontal pairs (row-major), then vertical */
    size_t np_ = 0;
    for (int r = 0; r < H; r++)
        for (int c = 0; c + 1 < W; c++) np_ += vd[(size_t)r * (size_t)W + (size_t)c] && vd[(size_t)r * (size_t)W + (size_t)c + 1];
    for (int r = 0; r + 1 < H; r++)
        for (int c = 0; c < W; c++) np_ += vd[(size_t)r * (size_t)W + (size_t)c] && vd[(size_t)(r + 1) * (size_t)W + (size_t)c];
    pp->pi = ARENA_ALLOC(arena, (np_ ? np_ : 1) * sizeof(int32_t));
    pp->pj = ARENA_ALLOC(arena, (np_ ? np_ : 1) * sizeof(int32_t));
    np_ = 0;
    for (int r = 0; r < H; r++)
        for (int c = 0; c + 1 < W; c++) {
            const size_t a = (size_t)r * (size_t)W + (size_t)c;
            if (vd[a] && vd[a + 1]) {
                pp->pi[np_] = sample_of[a];
                pp->pj[np_++] = sample_of[a + 1];
            }
        }
    for (int r = 0; r + 1 < H; r++)
        for (int c = 0; c < W; c++) {
            const size_t a = (size_t)r * (size_t)W + (size_t)c;
            if (vd[a] && vd[a + (size_t)W]) {
                pp->pi[np_] = sample_of[a];
                pp->pj[np_++] = sample_of[a + (size_t)W];
            }
        }
    pp->n_pairs = (int32_t)np_;
    /* sheets: 4-connected components of the samples (the cut is solved sheet by sheet) */
    int32_t *par = ARENA_ALLOC(arena, (n ? n : 1) * sizeof(int32_t));
    for (size_t s = 0; s < n; s++) par[s] = (int32_t)s;
    for (size_t e = 0; e < np_; e++) {
        const int32_t a = uf_find(par, pp->pi[e]), b = uf_find(par, pp->pj[e]);
        if (a != b) par[a < b ? b : a] = a < b ? a : b;
    }
    pp->comp = ARENA_ALLOC(arena, (n ? n : 1) * sizeof(int32_t));
    int32_t *rootid = ARENA_ALLOC(arena, (n ? n : 1) * sizeof(int32_t));
    for (size_t s = 0; s < n; s++) rootid[s] = -1;
    pp->n_comp = 0;
    for (size_t s = 0; s < n; s++) {
        const int32_t root = uf_find(par, (int32_t)s);
        if (rootid[root] < 0) rootid[root] = pp->n_comp++;
        pp->comp[s] = rootid[root];
    }
}

static int crop_ok(const LabelSnapCrop *crop)
{
    return crop && crop->raw && crop->dims[0] > 0 && crop->dims[1] > 0 && crop->dims[2] > 0;
}

int LabelSnap_tile_offset(Arena_T arena, const LabelSnapCrop *crop, const float *P, const uint8_t *valid,
                          int H, int W, int normal_sign, double *offset)
{
    *offset = 0.0;
    if (!crop_ok(crop) || H <= 0 || W <= 0) return -1;
    Arena_Mark mk = Arena_save(arena);
    Prep pp;
    prepare(arena, P, valid, H, W, crop->lo, normal_sign, &pp);
    if (pp.n == 0) {
        Arena_restore(arena, mk);
        return 1;
    }
    int inside_any = 0;
    for (size_t s = 0; s < pp.n && !inside_any; s++) {
        const float *q = pp.pts + 3 * s;
        int ok = 1;
        for (int d = 0; d < 3; d++) ok = ok && q[d] >= 0 && q[d] <= (float)(crop->dims[d] - 1);
        inside_any = ok;
    }
    if (!inside_any) {
        Arena_restore(arena, mk);
        return 1;
    }
    Smooth sm;
    sm_init(&sm, arena, crop, LSNAP_SMOOTH_CACHE_BLOCKS);
    Rays R;
    memset(&R, 0, sizeof R);
    R.sm = &sm;
    R.pts = pp.pts;
    R.nrm = pp.nrm;
    R.n = pp.n;
    R.arena = arena;
    float tf[MAXN], grid[GMAX];
    const int ntf = arange32(-LSNAP_CONV_REACH, LSNAP_CONV_REACH + 0.001, LSNAP_CONV_STEP, tf, MAXN);
    const int G = es_grid(tf, ntf, grid);
    rays_fill(&R, grid, G);
    double scale = 1.0;
    estimate_convention(&R, NULL, pp.n, offset, &scale);
    const int failed = sm.failed;
    Arena_restore(arena, mk);
    return failed ? -1 : 0;
}

int LabelSnap_tile(Arena_T arena, const LabelSnapCrop *crop, const float *P, const uint8_t *valid,
                   int H, int W, int normal_sign, double c_off, LabelSnapTile *out, LabelSnapDebug *dbg)
{
    const size_t HW = (size_t)H * (size_t)W;
    memset(out, 0, sizeof *out);
    if (dbg) memset(dbg, 0, sizeof *dbg);
    if (!crop_ok(crop) || H <= 0 || W <= 0) return -1;
    out->shift = ARENA_CALLOC(arena, HW, sizeof(float));
    out->conf = ARENA_CALLOC(arena, HW, sizeof(float));
    out->flag = ARENA_CALLOC(arena, HW, 1);
    out->limit = ARENA_CALLOC(arena, HW, 1);
    out->valid = ARENA_CALLOC(arena, HW, 1);
    out->scale = 1.0;
    Arena_Mark mk = Arena_save(arena);           /* everything below is scratch (kept when dbg asks for the tables) */
    Prep pp;
    prepare(arena, P, valid, H, W, crop->lo, normal_sign, &pp);
    const size_t N = pp.n;
    out->n_dense = (long)N;
    for (size_t s = 0; s < N; s++) out->valid[pp.where[s]] = 1;
    if (N == 0) {
        if (!dbg) Arena_restore(arena, mk);
        return 0;
    }
    float ts[MAXN];
    const int nt = arange32(-LSNAP_T_MAX, LSNAP_T_MAX + 1e-6, LSNAP_T_STEP, ts, MAXN);
    int k0 = 0;
    for (int k = 1; k < nt; k++)
        if (fabsf(ts[k]) < fabsf(ts[k0])) k0 = k;
    uint8_t *movable = ARENA_ALLOC(arena, N);
    size_t *mov_idx = ARENA_ALLOC(arena, N * sizeof(size_t));
    size_t n_mov = 0;
    for (size_t s = 0; s < N; s++) {
        const float *q = pp.pts + 3 * s;
        int ok = 1;
        for (int d = 0; d < 3; d++) ok = ok && q[d] >= (float)LSNAP_BORDER && q[d] <= (float)(crop->dims[d] - 1 - LSNAP_BORDER);
        movable[s] = (uint8_t)ok;
        if (ok) mov_idx[n_mov++] = s;
    }
    out->n_movable = (long)n_mov;
    out->no_movable = n_mov == 0;
    Smooth sm;
    sm_init(&sm, arena, crop, LSNAP_SMOOTH_CACHE_BLOCKS);
    Rays R;
    memset(&R, 0, sizeof R);
    R.sm = &sm;
    R.pts = pp.pts;
    R.nrm = pp.nrm;
    R.n = N;
    R.arena = arena;
    /* every offset the scores read, filled vertex by vertex up front */
    float tf[MAXN], tsc[MAXN], near_[MAXN];
    const int ntf = arange32(-LSNAP_CONV_REACH, LSNAP_CONV_REACH + 0.001, LSNAP_CONV_STEP, tf, MAXN);
    for (int k = 0; k < nt; k++) tsc[k] = ts[k] + (float)c_off;
    const int nnr = arange32(-1.5, 1.501, 0.5, near_, MAXN);
    for (int k = 0; k < nnr; k++) near_[k] = near_[k] + (float)c_off;
    {
        float all[5 * GMAX], g[GMAX];
        int na = 0, G;
        G = es_grid(tf, ntf, g);
        for (int k = 0; k < G; k++) all[na++] = g[k];
        G = es_grid(tsc, nt, g);
        for (int k = 0; k < G; k++) all[na++] = g[k];
        G = tmpl_grid(ts, nt, g);
        for (int k = 0; k < G; k++) all[na++] = g[k];
        G = es_grid(near_, nnr, g);
        for (int k = 0; k < G; k++) all[na++] = -g[k];
        G = inside_grid(ts, nt, c_off, g);
        for (int k = 0; k < G; k++) all[na++] = g[k];
        rays_fill(&R, all, na);
    }
    /* unary_costs: the movable samples' own convention (scale), the given offset, E = edge_strength / scale */
    double own = 0.0, scale = 1.0;
    estimate_convention(&R, mov_idx, n_mov, &own, &scale);
    out->own_offset = own;
    out->scale = scale;
    float *E = ARENA_ALLOC(arena, N * (size_t)nt * sizeof(float));
    edge_strength(&R, 1, NULL, N, tsc, nt, E);
    const float fscale = (float)scale;
    for (size_t i = 0; i < N * (size_t)nt; i++) E[i] = E[i] / fscale;
    float *Emax = ARENA_ALLOC(arena, N * sizeof(float));
    for (size_t s = 0; s < N; s++) {
        float mx = E[s * (size_t)nt];
        for (int k = 1; k < nt; k++)
            if (E[s * (size_t)nt + (size_t)k] > mx) mx = E[s * (size_t)nt + (size_t)k];
        Emax[s] = mx;
    }
    /* the learned profile (template_follows_offset off: no second pass) */
    const double template_w = LSNAP_TEMPLATE_W, inside_pen = LSNAP_INSIDE_PENALTY;
    float *S = ARENA_CALLOC(arena, N * (size_t)nt, sizeof(float));
    if (template_w > 0 && n_mov > (size_t)LSNAP_TEMPLATE_MIN) {
        float *buf = ARENA_ALLOC(arena, n_mov * sizeof(float));
        for (size_t q = 0; q < n_mov; q++) buf[q] = Emax[mov_idx[q]];
        const float pthr = percentile_f32(buf, n_mov, 50);
        uint8_t *ref = ARENA_ALLOC(arena, N);
        size_t n_ref = 0;
        for (size_t s = 0; s < N; s++) {
            ref[s] = (uint8_t)(movable[s] && Emax[s] >= pthr);
            n_ref += ref[s];
        }
        if (n_ref > (size_t)LSNAP_REF_MAX) {
            fprintf(stderr, "label_snap: %zu template reference samples > %d (numpy would sub-sample them)\n", n_ref, LSNAP_REF_MAX);
            Arena_restore(arena, mk);
            return -1;
        }
        if (template_scores(&R, ts, nt, k0, ref, S) != 0) {
            Arena_restore(arena, mk);
            return -1;
        }
    }
    /* reversed_faces: a face of the opposite polarity near the expected one, none of the expected polarity */
    float *Er = ARENA_ALLOC(arena, N * (size_t)nnr * sizeof(float));
    edge_strength(&R, -1, NULL, N, near_, nnr, Er);
    uint8_t *rev = ARENA_ALLOC(arena, N);
    size_t n_rev = 0;
    for (size_t s = 0; s < N; s++) {
        float mx = Er[s * (size_t)nnr];
        for (int k = 1; k < nnr; k++)
            if (Er[s * (size_t)nnr + (size_t)k] > mx) mx = Er[s * (size_t)nnr + (size_t)k];
        const float er = mx / fscale;
        rev[s] = (uint8_t)(movable[s] && er >= (float)LSNAP_REVERSE_MIN && Emax[s] < (float)LSNAP_FORWARD_MAX);
        n_rev += rev[s];
    }
    /* D = -(E + 2 S) + mu |t|, then the inside penalty (float64 from here), border samples pinned */
    uint8_t *inside = ARENA_ALLOC(arena, N * (size_t)nt);
    double thr = 0;
    if (inside_pen > 0) inside_sheet(&R, ts, nt, c_off, inside, &thr);
    else memset(inside, 0, N * (size_t)nt);
    double *D = ARENA_ALLOC(arena, N * (size_t)nt * sizeof(double));
    const float tw = (float)LSNAP_TEMPLATE_W, mu = (float)LSNAP_PRIOR_MU;
    for (size_t s = 0; s < N; s++)
        for (int k = 0; k < nt; k++) {
            const size_t i = s * (size_t)nt + (size_t)k;
            const float tS = tw * S[i];
            const float U = E[i] + tS;
            const float pr = mu * fabsf(ts[k]);
            const float d32 = -U + pr;
            double d = (double)d32 + (inside[i] ? inside_pen : 0.0);
            if (!movable[s]) d = k == k0 ? 0.0 : 1e3;
            D[i] = d;
        }
    /* solve_all: one graph per sheet */
    const double w_level = LSNAP_SMOOTH_W * LSNAP_T_STEP;
    const int32_t K = (int32_t)lround(LSNAP_MAX_STEP / LSNAP_T_STEP);
    int32_t *labels = ARENA_ALLOC(arena, N * sizeof(int32_t));
    const size_t nc1 = (size_t)pp.n_comp + 1;
    int32_t *count = ARENA_CALLOC(arena, nc1, sizeof(int32_t));
    for (size_t s = 0; s < N; s++) count[pp.comp[s] + 1]++;
    for (int32_t c = 0; c < pp.n_comp; c++) count[c + 1] += count[c];
    int32_t *order = ARENA_ALLOC(arena, N * sizeof(int32_t)), *pos = ARENA_ALLOC(arena, N * sizeof(int32_t));
    int32_t *fill = ARENA_ALLOC(arena, nc1 * sizeof(int32_t));
    memcpy(fill, count, nc1 * sizeof(int32_t));
    for (size_t s = 0; s < N; s++) {
        const int32_t c = pp.comp[s];
        pos[s] = fill[c] - count[c];
        order[fill[c]++] = (int32_t)s;
    }
    int32_t *pcount = ARENA_CALLOC(arena, nc1, sizeof(int32_t));
    for (int32_t e = 0; e < pp.n_pairs; e++) pcount[pp.comp[pp.pi[e]] + 1]++;
    for (int32_t c = 0; c < pp.n_comp; c++) pcount[c + 1] += pcount[c];
    int32_t *ci = ARENA_ALLOC(arena, ((size_t)pp.n_pairs + 1) * sizeof(int32_t));
    int32_t *cj = ARENA_ALLOC(arena, ((size_t)pp.n_pairs + 1) * sizeof(int32_t));
    int32_t *pfill = ARENA_ALLOC(arena, nc1 * sizeof(int32_t));
    memcpy(pfill, pcount, nc1 * sizeof(int32_t));
    for (int32_t e = 0; e < pp.n_pairs; e++) {
        const int32_t c = pp.comp[pp.pi[e]];
        ci[pfill[c]] = pos[pp.pi[e]];
        cj[pfill[c]++] = pos[pp.pj[e]];
    }
    for (int32_t c = 0; c < pp.n_comp; c++) {
        const int32_t n_c = count[c + 1] - count[c];
        Arena_Mark mc = Arena_save(arena);
        double *Dc = ARENA_ALLOC(arena, (size_t)n_c * (size_t)nt * sizeof(double));
        for (int32_t q = 0; q < n_c; q++)
            memcpy(Dc + (size_t)q * (size_t)nt, D + (size_t)order[count[c] + q] * (size_t)nt, (size_t)nt * sizeof(double));
        int32_t *lc = ARENA_ALLOC(arena, (size_t)n_c * sizeof(int32_t));
        if (LabelSnap_solve_shifts(arena, Dc, n_c, nt, ci + pcount[c], cj + pcount[c], pcount[c + 1] - pcount[c],
                                   w_level, K, lc) != 0) {
            Arena_restore(arena, mk);
            return -1;
        }
        for (int32_t q = 0; q < n_c; q++) labels[order[count[c] + q]] = lc[q];
        Arena_restore(arena, mc);
    }
    /* outputs */
    double sum_abs = 0;
    size_t n_lim = 0;
    for (size_t s = 0; s < N; s++) {
        const int32_t i = pp.where[s];
        const float sh = ts[labels[s]];
        out->shift[i] = sh;
        float cf = S[s * (size_t)nt + (size_t)labels[s]];
        if (!(template_w > 0)) cf = E[s * (size_t)nt + (size_t)labels[s]];
        out->conf[i] = cf < 0 ? 0.f : cf > 1 ? 1.f : cf;
        out->flag[i] = rev[s];
        out->limit[i] = (uint8_t)(fabsf(sh) >= (float)(LSNAP_T_MAX - 1e-6));
        n_lim += out->limit[i];
        if (movable[s]) sum_abs += fabsf(sh);
    }
    out->mean_abs_shift = n_mov ? sum_abs / (double)n_mov : 0.0;
    out->frac_at_limit = (double)n_lim / (double)N;
    out->frac_reversed = n_mov ? (double)n_rev / (double)n_mov : 0.0;
    out->blocks_smoothed = sm.computed;
    out->blocks_total = (long)sm.nb[0] * sm.nb[1] * sm.nb[2];
    const int failed = sm.failed;
    if (dbg) {
        dbg->n = (long)N;
        dbg->nt = nt;
        dbg->where = pp.where;
        dbg->E = E;
        dbg->S = S;
        dbg->inside = inside;
        dbg->movable = movable;
        dbg->rev = rev;
        dbg->D = D;
        dbg->labels = labels;
        dbg->thr = thr;
    } else {
        Arena_restore(arena, mk);
    }
    return failed ? -1 : 0;
}

/* ------------------------------------------------------------------ selftest */

static uint32_t lcg(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

/* the energy core.solve_shifts minimises (and the hard limit) */
static double energy(const double *D, int N, int L, const int32_t *pi, const int32_t *pj, int np_, double w, int K,
                     const int32_t *lab)
{
    double e = 0;
    for (int p = 0; p < N; p++) e += D[p * L + lab[p]];
    for (int k = 0; k < np_; k++) {
        const int d = abs(lab[pi[k]] - lab[pj[k]]);
        if (K >= 0 && d > K) return INFINITY;
        e += w * d;
    }
    return e;
}

typedef struct {
    const uint8_t *v;
    long dims[3];
    int calls;
} MemVol;

static int mem_box(void *ctx, const long *zs, int nz, const long *ys, int ny, const long *xs, int nx, uint8_t *out)
{
    MemVol *m = (MemVol *)ctx;
    m->calls++;
    for (int a = 0; a < nz; a++)
        for (int b = 0; b < ny; b++)
            for (int c = 0; c < nx; c++) {
                if (zs[a] < 0 || ys[b] < 0 || xs[c] < 0 || zs[a] >= m->dims[0] || ys[b] >= m->dims[1] || xs[c] >= m->dims[2])
                    return -1;
                out[((size_t)a * (size_t)ny + (size_t)b) * (size_t)nx + (size_t)c] =
                    m->v[((size_t)zs[a] * (size_t)m->dims[1] + (size_t)ys[b]) * (size_t)m->dims[2] + (size_t)xs[c]];
            }
    return 0;
}

int LabelSnap_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    /* 1. the Ishikawa solve = brute force (energy) on small chains and grids, with and without the hard limit */
    uint32_t seed = 7u;
    for (int trial = 0; trial < 300; trial++) {
        const int N = 1 + (int)(lcg(&seed) % 6), L = 2 + (int)(lcg(&seed) % 4);
        const int K = (int)(lcg(&seed) % 3) - 1;                  /* -1 none, 0, 1 */
        double D[64];
        for (int i = 0; i < N * L; i++) D[i] = (double)(lcg(&seed) % 64) / 8.0;
        int32_t pi[16], pj[16];
        int np_ = 0;
        for (int p = 0; p + 1 < N; p++) {
            pi[np_] = p;
            pj[np_++] = p + 1;
        }
        if (N > 3) {
            pi[np_] = 0;
            pj[np_++] = 3;
        }
        const double w = (double)(1 + lcg(&seed) % 4) / 8.0;
        int32_t lab[8];
        if (LabelSnap_solve_shifts(arena, D, N, L, pi, pj, np_, w, K, lab) != 0) {
            fails++;
            continue;
        }
        double best = INFINITY;
        int32_t cur[8] = {0};
        for (long code = 0;; code++) {
            long c = code;
            for (int p = 0; p < N; p++) {
                cur[p] = (int32_t)(c % L);
                c /= L;
            }
            if (c) break;
            const double e = energy(D, N, L, pi, pj, np_, w, K, cur);
            if (e < best) best = e;
        }
        const double got = energy(D, N, L, pi, pj, np_, w, K, lab);
        if (!(fabs(got - best) < 1e-9)) {
            if (fails < 5) fprintf(stderr, "label_snap: solve trial %d (N %d L %d K %d): energy %g, brute force %g\n",
                                   trial, N, L, K, got, best);
            fails++;
        }
    }
    /* 2. the whole-box smoothing = a direct separable convolution with reflected edges (to float32 rounding) */
    {
        const int nz = 7, ny = 9, nx = 11;
        uint8_t vox[7 * 9 * 11];
        for (int i = 0; i < nz * ny * nx; i++) vox[i] = (uint8_t)(lcg(&seed) % 256);
        float out[7 * 9 * 11];
        double *scr = (double *)malloc(LabelSnap_smooth_scratch(nz, ny, nx, 1.0) * sizeof(double));
        if (!scr) return 1;
        LabelSnap_smooth(vox, nz, ny, nx, 1.0, out, scr);
        free(scr);
        double w[MAXN];
        const int r = gauss_weights(1.0, w);
        double wsum = 0;
        for (int i = 0; i <= 2 * r; i++) wsum += w[i];
        float maxd = 0;
        for (int z = 0; z < nz; z++)
            for (int y = 0; y < ny; y++)
                for (int x = 0; x < nx; x++) {
                    double acc = 0;
                    for (int a = -r; a <= r; a++)
                        for (int b = -r; b <= r; b++)
                            for (int c = -r; c <= r; c++)
                                acc += w[a + r] * w[b + r] * w[c + r] *
                                       vox[(reflect_idx(z + a, nz) * ny + reflect_idx(y + b, ny)) * nx + reflect_idx(x + c, nx)];
                    const float d = fabsf((float)acc - out[(z * ny + y) * nx + x]);
                    if (d > maxd) maxd = d;
                }
        if (!(fabs(wsum - 1.0) < 1e-12) || maxd > 1e-3f) {
            fprintf(stderr, "label_snap: smoothing differs from the direct convolution by %g (weights sum %.15g)\n", maxd, wsum);
            fails++;
        }
    }
    /* 3. the lazy blocks = the whole box, bit for bit, on crop boxes inside a bigger volume, with a cache of 3 blocks
     *    (evictions and recomputation) and a box thinner than the filter */
    {
        const long vd[3] = {80, 75, 90};
        uint8_t *vol = (uint8_t *)malloc((size_t)vd[0] * vd[1] * vd[2]);
        if (!vol) return 1;
        for (size_t i = 0; i < (size_t)vd[0] * vd[1] * vd[2]; i++) vol[i] = (uint8_t)(lcg(&seed) % 256);
        MemVol mv = {vol, {vd[0], vd[1], vd[2]}, 0};
        const int boxes[3][6] = {{5, 7, 3, 70, 41, 66}, {0, 0, 0, 33, 32, 31}, {10, 20, 30, 3, 6, 40}};
        for (int bx = 0; bx < 3; bx++) {
            LabelSnapCrop crop = {mem_box, &mv, {boxes[bx][0], boxes[bx][1], boxes[bx][2]},
                                  {boxes[bx][3], boxes[bx][4], boxes[bx][5]}};
            const int nz = crop.dims[0], ny = crop.dims[1], nx = crop.dims[2];
            const size_t nv = (size_t)nz * ny * nx;
            uint8_t *box = (uint8_t *)malloc(nv);
            float *ref = (float *)malloc(nv * sizeof(float));
            double *scr = (double *)malloc(LabelSnap_smooth_scratch(nz, ny, nx, 1.0) * sizeof(double));
            if (!box || !ref || !scr) return 1;
            for (int z = 0; z < nz; z++)
                for (int y = 0; y < ny; y++)
                    for (int x = 0; x < nx; x++)
                        box[((size_t)z * ny + y) * nx + x] =
                            vol[(((size_t)crop.lo[0] + z) * vd[1] + (size_t)crop.lo[1] + y) * vd[2] + (size_t)crop.lo[2] + x];
            LabelSnap_smooth(box, nz, ny, nx, LSNAP_SIGMA_CT, ref, scr);
            Arena_Mark mk = Arena_save(arena);
            Smooth sm;
            sm_init(&sm, arena, &crop, 3);
            size_t bad = 0;
            for (int pass = 0; pass < 2; pass++)          /* the second pass reads evicted blocks again */
                for (int z = 0; z < nz; z++)
                    for (int y = 0; y < ny; y++)
                        for (int x = 0; x < nx; x++) {
                            const float v = sm_at(&sm, z, y, x);
                            bad += memcmp(&v, &ref[((size_t)z * ny + y) * nx + x], sizeof v) != 0;
                        }
            if (bad || sm.failed) {
                fprintf(stderr, "label_snap: lazy smoothing of box %d differs from the whole box at %zu voxels\n", bx, bad);
                fails++;
            }
            Arena_restore(arena, mk);
            free(box);
            free(ref);
            free(scr);
        }
        free(vol);
    }
    /* 4. numpy's sums and order statistics on fixed vectors (values from numpy 2.5.4), and arange's two lengths */
    {
        float a[20];
        for (int i = 0; i < 20; i++) a[i] = 0.1f * (float)(i + 1);
        const float s17 = psum_f32(a, 17, 1);
        float b[7] = {3.f, 1.f, 4.f, 1.f, 5.f, 9.f, 2.f};
        const float med = median_f32(b, 7);
        float c[6] = {3.f, 1.f, 4.f, 1.f, 5.f, 9.f};
        const float p90 = percentile_f32(c, 6, 90), p50 = percentile_f32(c, 6, 50);
        float g[GMAX];
        /* np.arange(np.float32(-9.5), np.float32(8.5) + 1e-6, 0.5, float32) has 36 values (the 1e-6 is lost in float32);
         * with Python floats it has 37 */
        const int n32 = arange32f(-9.5f, 8.5f + (float)1e-6, 0.5f, g, GMAX);
        const int n64 = arange32(-9.5, 8.5 + 1e-6, 0.5, g, GMAX);
        if (fabsf(s17 - 15.3f) > 1e-5f || med != 3.f || p90 != 7.f || p50 != 3.5f || n32 != 36 || n64 != 37) {
            fprintf(stderr, "label_snap: sums / medians / aranges %g %g %g %g %d %d\n", s17, med, p90, p50, n32, n64);
            fails++;
        }
    }
    /* 5. a synthetic sheet: papyrus (140) at volume z <= 34, gap (60) from z = 35, so the face is z = 34.5; the window
     *    lies on the face except a patch put 2 voxels into the papyrus; the normal +z is papyrus -> gap. With the face
     *    offset 0 the step edge and the learned profile (the majority's) agree: the patch moves out by 2, the rest
     *    stays. The crop is a box inside a bigger volume (lo != 0). */
    {
        const long vd[3] = {70, 80, 80};
        uint8_t *vox = (uint8_t *)malloc((size_t)vd[0] * vd[1] * vd[2]);
        if (!vox) return 1;
        for (long z = 0; z < vd[0]; z++)
            for (long y = 0; y < vd[1]; y++)
                for (long x = 0; x < vd[2]; x++)
                    vox[((size_t)z * vd[1] + y) * vd[2] + x] = (uint8_t)(z < 35 ? 140 + (lcg(&seed) % 9) : 60 + (lcg(&seed) % 9));
        MemVol mv = {vox, {vd[0], vd[1], vd[2]}, 0};
        const int H = 40, W = 40;
        float *P = (float *)malloc((size_t)H * W * 3 * sizeof(float));
        uint8_t *valid = (uint8_t *)malloc((size_t)H * W);
        if (!P || !valid) return 1;
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++) {
                const int patch = r >= 14 && r < 26 && c >= 14 && c < 26;
                const size_t i = (size_t)r * W + c;
                P[i * 3 + 0] = patch ? 32.5f : 34.5f;
                P[i * 3 + 1] = 20.f + (float)r;
                P[i * 3 + 2] = 18.f + (float)c;
                valid[i] = 1;
            }
        /* the grid normal cross(d/dcol, d/drow) in (x, y, z) = cross((1,0,0), (0,1,0)) = +z: papyrus -> gap */
        LabelSnapCrop crop = {mem_box, &mv, {5, 5, 3}, {60, 70, 72}};
        LabelSnapTile t;
        double own = 99;
        const int ro = LabelSnap_tile_offset(arena, &crop, P, valid, H, W, +1, &own);
        if (ro != 0 || fabs(own) > 0.26) {
            fprintf(stderr, "label_snap: synthetic tile offset %d %.3f (want 0)\n", ro, own);
            fails++;
        }
        if (LabelSnap_tile(arena, &crop, P, valid, H, W, +1, 0.0, &t, NULL) != 0) {
            fprintf(stderr, "label_snap: synthetic tile failed\n");
            fails++;
        } else {
            double in_patch = 0, outside = 0;
            int n_in = 0, n_out = 0;
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++) {
                    const size_t i = (size_t)r * W + c;
                    if (r >= 17 && r < 23 && c >= 17 && c < 23) {
                        in_patch += t.shift[i];
                        n_in++;
                    } else if ((r < 8 || r >= 32) && (c >= 10 && c < 30)) {
                        outside += fabsf(t.shift[i]);
                        n_out++;
                    }
                }
            in_patch /= n_in;
            outside /= n_out;
            if (fabs(in_patch - 2.0) > 0.26 || outside > 0.26 || t.blocks_smoothed <= 0 ||
                t.blocks_smoothed > t.blocks_total) {
                fprintf(stderr, "label_snap: synthetic sheet: patch moved %.3f (want 2), the face %.3f (want 0); "
                        "blocks %ld of %ld\n", in_patch, outside, t.blocks_smoothed, t.blocks_total);
                fails++;
            }
        }
        free(vox);
        free(P);
        free(valid);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "  label_snap selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}
