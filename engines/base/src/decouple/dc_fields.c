/* dc_fields.c -- see dc_fields.h. */
#include "dc_fields.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dc_clock.h"
#include "../common/edt3d.h"
#include "../common/eig3.h"
#include "../common/pipeline_constants.h"

#define IDX(z, y, x, H, W) ((size_t)(z) * (size_t)(H) * (size_t)(W) + (size_t)(y) * (size_t)(W) + (size_t)(x))

/* ---------------------------------------------------------------- medial voxels */

/* a foreground voxel on the EDT ridge: along some axis its d2 is >= both neighbours' and > at least one of them (a
 * maximum ACROSS the band; a tapering band's ridge is a slope along the band, so a maximum over all six
 * neighbours would miss it). d2 < DC_MEDIAL_MIN_D2 (the rim plateaus) is never medial. */
static int is_medial(const uint8_t *fg, const uint16_t *d2, int D, int H, int W, int z, int y, int x)
{
    size_t i = IDX(z, y, x, H, W), HW = (size_t)H * (size_t)W;
    if (!fg[i]) return 0;
    uint16_t v = d2[i];
    if (v < DC_MEDIAL_MIN_D2) return 0;
    uint16_t lo[3] = { z > 0 ? d2[i - HW] : 0, y > 0 ? d2[i - (size_t)W] : 0, x > 0 ? d2[i - 1] : 0 };
    uint16_t hi[3] = { z < D - 1 ? d2[i + HW] : 0, y < H - 1 ? d2[i + (size_t)W] : 0, x < W - 1 ? d2[i + 1] : 0 };
    int medial = 0;
    for (int a = 0; a < 3 && !medial; a++) medial = v >= lo[a] && v >= hi[a] && (v > lo[a] || v > hi[a]);
    return medial;
}

/* the medial voxels in raster order (out may be NULL: the count only); in parallel over z planes, each plane counted,
 * then filled from its prefix -- the serial list */
static size_t find_medial(const uint8_t *fg, const uint16_t *d2, int D, int H, int W, DcVox *out, size_t cap)
{
    size_t *pre = (size_t *)calloc((size_t)D + 1, sizeof *pre);
    int z = 0;
    if (!pre) {                                   /* serial */
        size_t n = 0;
        for (z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
            if (is_medial(fg, d2, D, H, W, z, y, x)) { if (n < cap) out[n] = (DcVox)IDX(z, y, x, H, W); n++; }
        return n;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (z = 0; z < D; z++) {
        size_t c = 0;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) c += (size_t)is_medial(fg, d2, D, H, W, z, y, x);
        pre[z + 1] = c;
    }
    for (z = 0; z < D; z++) pre[z + 1] += pre[z];
    size_t n = pre[D];
    if (out && cap > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
        for (z = 0; z < D; z++) {
            size_t c = pre[z];
            for (int y = 0; y < H; y++) for (int x = 0; x < W && c < cap; x++)
                if (is_medial(fg, d2, D, H, W, z, y, x)) out[c++] = (DcVox)IDX(z, y, x, H, W);
        }
    }
    free(pre);
    return n;
}

/* ---------------------------------------------------------------- local PCA at a medial voxel */

typedef struct { int dz, dy, dx; } Off;

static size_t ball_offsets(Arena_T arena, int r, Off **out)
{
    size_t cap = (size_t)(2 * r + 1) * (size_t)(2 * r + 1) * (size_t)(2 * r + 1), n = 0;
    Off *o = (Off *)ARENA_ALLOC(arena, cap * sizeof *o);
    for (int dz = -r; dz <= r; dz++) for (int dy = -r; dy <= r; dy++) for (int dx = -r; dx <= r; dx++)
        if (dz * dz + dy * dy + dx * dx <= r * r) { o[n].dz = dz; o[n].dy = dy; o[n].dx = dx; n++; }
    *out = o;
    return n;
}

/* the plane of cnt points from their sums (both walks below end here, so they share this arithmetic); 0 = ok */
static int pca_finish(int cnt, const double sx[3], const double sxx[6], float n_out[3], float *planarity)
{
    if (cnt < DC_NORMAL_MIN_PTS) return -1;
    double m0 = sx[0] / cnt, m1 = sx[1] / cnt, m2 = sx[2] / cnt;
    double a[3][3] = {{sxx[0] / cnt - m0 * m0, sxx[1] / cnt - m0 * m1, sxx[2] / cnt - m0 * m2},
                      {sxx[1] / cnt - m0 * m1, sxx[3] / cnt - m1 * m1, sxx[4] / cnt - m1 * m2},
                      {sxx[2] / cnt - m0 * m2, sxx[4] / cnt - m1 * m2, sxx[5] / cnt - m2 * m2}};
    double ev[3], vec[3][3];
    Eig3_sym(a, ev, vec);
    n_out[0] = (float)vec[0][0]; n_out[1] = (float)vec[1][0]; n_out[2] = (float)vec[2][0];
    *planarity = (float)(ev[1] > 1e-9 ? ev[0] / ev[1] : 1.0);
    return 0;
}

/* normal (unit) and planarity lambda_min/lambda_mid of the foreground CONNECTED to the centre within the ball
 * (a 6-connected walk inside the ball, so a neighbouring sheet across a gap is not sampled); 0 = ok.
 * scratch: (2r+1)^3 bytes of visited marks and as many int32 queue slots, per thread. */
static int local_pca(const uint8_t *fg, int D, int H, int W, int z, int y, int x, int r,
                     uint8_t *seen, int32_t *queue, float n_out[3], float *planarity, int *out_cnt)
{
    const int S = 2 * r + 1, SS = S * S, r2 = r * r;
    double sx[3] = {0, 0, 0}, sxx[6] = {0, 0, 0, 0, 0, 0};
    int cnt = 0;
    memset(seen, 0, (size_t)S * SS);
    int head = 0, tail = 0;
    queue[tail++] = (r * S + r) * S + r; seen[(r * S + r) * S + r] = 1;
    while (head < tail) {
        int c = queue[head++];
        int cz = c / SS - r, cy = (c % SS) / S - r, cx = c % S - r;
        double p0 = cz, p1 = cy, p2 = cx;
        sx[0] += p0; sx[1] += p1; sx[2] += p2;
        sxx[0] += p0 * p0; sxx[1] += p0 * p1; sxx[2] += p0 * p2; sxx[3] += p1 * p1; sxx[4] += p1 * p2; sxx[5] += p2 * p2;
        cnt++;
        static const int d6[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
        for (int q = 0; q < 6; q++) {
            int nz = cz + d6[q][0], ny = cy + d6[q][1], nx = cx + d6[q][2];
            if (nz * nz + ny * ny + nx * nx > r2) continue;
            int zz = z + nz, yy = y + ny, xx = x + nx;
            if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            int li = ((nz + r) * S + (ny + r)) * S + (nx + r);
            if (seen[li] || !fg[IDX(zz, yy, xx, H, W)]) continue;
            seen[li] = 1; queue[tail++] = li;
        }
    }
    *out_cnt = cnt;
    return pca_finish(cnt, sx, sxx, n_out, planarity);
}

/* local_pca's walk without its divisions and branches (2026-11-04; exact): the cells come from a padded cube of side
 * 2 r + 3 (a guard ring around the ball) whose template marks the ball's cells; a cell is tested once (a refusal is
 * final: the foreground never changes) and pushed branch-free. The walk reaches local_pca's cells, and every partial sum
 * there is a small integer (exact in double), so these integer sums give the very same doubles. Only for a centre at
 * least r + 1 from every face of the volume (the guard ring is read). */
typedef struct { int r, P; uint8_t *inb; int8_t *cz, *cy, *cx; } PcaBall;

static void pca_ball_init(Arena_T arena, int r, PcaBall *b)
{
    const int P = 2 * r + 3;
    const size_t n = (size_t)P * (size_t)P * (size_t)P;
    b->r = r; b->P = P;
    b->inb = (uint8_t *)ARENA_CALLOC(arena, n, 1);
    b->cz = (int8_t *)ARENA_CALLOC(arena, n, 1);
    b->cy = (int8_t *)ARENA_CALLOC(arena, n, 1);
    b->cx = (int8_t *)ARENA_CALLOC(arena, n, 1);
    for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) {
        const int dz = z - r - 1, dy = y - r - 1, dx = x - r - 1;
        const size_t l = ((size_t)z * (size_t)P + (size_t)y) * (size_t)P + (size_t)x;
        b->cz[l] = (int8_t)dz; b->cy[l] = (int8_t)dy; b->cx[l] = (int8_t)dx;
        b->inb[l] = (uint8_t)(dz * dz + dy * dy + dx * dx <= r * r);
    }
}

static inline size_t pca_ball_cells(const PcaBall *b) { return (size_t)b->P * (size_t)b->P * (size_t)b->P; }

/* the centre z, y, x is far enough from every face for local_pca_fast at this radius */
static inline int pca_fast_ok(int D, int H, int W, int z, int y, int x, int r)
{
    return z > r && z + r + 1 < D && y > r && y + r + 1 < H && x > r && x + r + 1 < W;
}

/* scratch: w [pca_ball_cells], ql [pca_ball_cells + 1] */
static int local_pca_fast(const uint8_t *fg, size_t HW, size_t W, size_t gi, const PcaBall *b, uint8_t *w,
                          int32_t *ql, float n_out[3], float *planarity, int *out_cnt)
{
    const int P = b->P, r = b->r;
    const int32_t PP = (int32_t)(P * P);
    memcpy(w, b->inb, pca_ball_cells(b));
    const int32_t dl[6] = { -PP, PP, -P, P, -1, 1 };
    const ptrdiff_t dg[6] = { -(ptrdiff_t)HW, (ptrdiff_t)HW, -(ptrdiff_t)W, (ptrdiff_t)W, -1, 1 };
    const ptrdiff_t sz = (ptrdiff_t)HW, sy = (ptrdiff_t)W;
    const uint8_t *fc = fg + gi;                /* the centre; a cell's voxel is fc[dz HW + dy W + dx] */
    const int32_t l0 = ((r + 1) * P + (r + 1)) * P + (r + 1);
    int head = 0, tail = 1;
    ql[0] = l0; w[l0] = 0;
    int s0 = 0, s1 = 0, s2 = 0, s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    while (head < tail) {
        const int32_t l = ql[head++];
        const int z = b->cz[l], y = b->cy[l], x = b->cx[l];
        s0 += z; s1 += y; s2 += x;
        s00 += z * z; s01 += z * y; s02 += z * x; s11 += y * y; s12 += y * x; s22 += x * x;
        const uint8_t *fv = fc + (z * sz + y * sy + x);
        for (int q = 0; q < 6; q++) {
            const int32_t m = l + dl[q];
            const int ok = w[m] & fv[dg[q]];
            w[m] = 0;
            ql[tail] = m; tail += ok;
        }
    }
    const int cnt = tail;
    *out_cnt = cnt;
    const double sx[3] = { (double)s0, (double)s1, (double)s2 };
    const double sxx[6] = { (double)s00, (double)s01, (double)s02, (double)s11, (double)s12, (double)s22 };
    return pca_finish(cnt, sx, sxx, n_out, planarity);
}

static inline void put_normal(int8_t *nrm, size_t i, const float n[3])
{
    nrm[3 * i] = (int8_t)lrintf(n[0] * 127.0f);
    nrm[3 * i + 1] = (int8_t)lrintf(n[1] * 127.0f);
    nrm[3 * i + 2] = (int8_t)lrintf(n[2] * 127.0f);
}

/* ---------------------------------------------------------------- propagation to the band */

/* multi-source BFS (6-conn) from the medial voxels through the foreground: every foreground voxel
 * takes the normal and thickness of the nearest medial voxel (by hops). queue: int32 [N]. */
static void propagate(const uint8_t *fg, int D, int H, int W, const DcVox *medial, size_t n_medial,
                      int8_t *nrm, uint8_t *thick, DcVox *queue)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    size_t head = 0, tail = 0;
    uint8_t *seen = thick;     /* thick != 0 marks a voxel already assigned (medial voxels carry thick >= 1) */
    for (size_t k = 0; k < n_medial; k++) queue[tail++] = medial[k];
    while (head < tail) {
        size_t i = (size_t)queue[head++];
        size_t z = (size_t)i / HW, r = (size_t)i % HW, y = r / (size_t)W, x = r % (size_t)W;
        size_t nb[6]; int nn = 0;
        if (x > 0) nb[nn++] = (size_t)i - 1;
        if (x + 1 < (size_t)W) nb[nn++] = (size_t)i + 1;
        if (y > 0) nb[nn++] = (size_t)i - (size_t)W;
        if (y + 1 < (size_t)H) nb[nn++] = (size_t)i + (size_t)W;
        if (z > 0) nb[nn++] = (size_t)i - HW;
        if (z + 1 < (size_t)D) nb[nn++] = (size_t)i + HW;
        for (int q = 0; q < nn; q++) {
            size_t j = nb[q];
            if (!fg[j] || seen[j]) continue;
            nrm[3 * j] = nrm[3 * (size_t)i]; nrm[3 * j + 1] = nrm[3 * (size_t)i + 1]; nrm[3 * j + 2] = nrm[3 * (size_t)i + 2];
            thick[j] = thick[(size_t)i];
            queue[tail++] = (DcVox)j;
        }
    }
    (void)N;
}

/* *a = min(*a, v), atomically */
static inline void atomic_min_u32(volatile uint32_t *a, uint32_t v)
{
#ifdef _WIN32
    LONG old = *(volatile LONG *)a;
    while ((uint32_t)old > v) {
        LONG prev = InterlockedCompareExchange((volatile LONG *)a, (LONG)v, old);
        if (prev == old) break;
        old = prev;
    }
#else
    uint32_t old = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (old > v && !__atomic_compare_exchange_n(a, &old, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

/* the six neighbours of voxel i (< 2^32: a DcVox) in the order -x +x -y +y -z +z, those inside the volume: bit d of the
 * result set and nb[d] filled (32-bit divisions: the voxel indices are DcVox) */
static inline int nb6_dirs(size_t i, int D, int H, int W, size_t nb[6])
{
    const uint32_t ii = (uint32_t)i, w = (uint32_t)W, hw = (uint32_t)H * w;
    const uint32_t z = ii / hw, r = ii - z * hw, y = r / w, x = r - y * w;
    const size_t HW = (size_t)hw;
    int m = 0;
    if (x > 0) { nb[0] = i - 1; m |= 1; }
    if (x + 1 < w) { nb[1] = i + 1; m |= 2; }
    if (y > 0) { nb[2] = i - (size_t)W; m |= 4; }
    if (y + 1 < (uint32_t)H) { nb[3] = i + (size_t)W; m |= 8; }
    if (z > 0) { nb[4] = i - HW; m |= 16; }
    if (z + 1 < (uint32_t)D) { nb[5] = i + HW; m |= 32; }
    return m;
}

/* propagate in parallel, the serial result: the FIFO queue is level by level, and the voxel a level-L voxel claims first
 * is the one whose EARLIEST level-L neighbour (by queue position) reaches it -- the serial claimant, since an earlier
 * neighbour claims it first.  Per level: (A) every unseen foreground neighbour j of the level takes the minimum position
 * of its level neighbours (an atomic min into claim[j]); (B) the level's positions in fixed chunks emit the voxels they
 * claim in their scan order (position, then neighbour direction: the serial append order), counted then written from
 * the chunk's prefix, each taking its claimant's normal and thickness.  claim: N entries of scratch; queue: room for
 * every foreground voxel.  0 ok, -1 when the queue would not fit (n_fg too small).
 * (2026-11-04, exact) the count (B1) keeps each position's claimed directions (cm, one byte per position), so the write
 * (B2) emits them without testing the neighbours again: the same voxels in the same order (position, then -x +x -y +y
 * -z +z, nb6_dirs' order). Nothing a level's B1 tests changes before its B2 (only B2 writes, and only its claims). */
#define PP_CHUNK 4096
static int propagate_par(const uint8_t *fg, int D, int H, int W, const DcVox *medial, size_t n_medial,
                         int8_t *nrm, uint8_t *thick, uint32_t *claim, DcVox *queue, size_t n_fg)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    long NN = (long)N, ii = 0;
    if (n_medial > n_fg || N > (size_t)UINT32_MAX) return -1;     /* DcVox indices (nb6_dirs divides in 32 bits) */
    size_t *pre = (size_t *)malloc(((n_fg + PP_CHUNK - 1) / PP_CHUNK + 2) * sizeof *pre);    /* every level's chunks: nothing fails later */
    uint8_t *cm = (uint8_t *)malloc(n_fg ? n_fg : 1);                                        /* a level is at most n_fg long */
    if (!pre || !cm) { free(pre); free(cm); return -1; }
    const ptrdiff_t doff[6] = { -1, 1, -(ptrdiff_t)W, (ptrdiff_t)W, -(ptrdiff_t)((size_t)H * (size_t)W), (ptrdiff_t)((size_t)H * (size_t)W) };
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (ii = 0; ii < NN; ii++) claim[ii] = UINT32_MAX;
    memcpy(queue, medial, n_medial * sizeof *queue);
    size_t l0 = 0, l1 = n_medial;
    while (l1 > l0) {
        size_t nl = l1 - l0;
        long np = (long)nl, p = 0, nch = (long)((nl + PP_CHUNK - 1) / PP_CHUNK), c = 0;
        /* (A) the claims */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, PP_CHUNK)
#endif
        for (p = 0; p < np; p++) {
            size_t i = (size_t)queue[l0 + (size_t)p], nb[6];
            int m = nb6_dirs(i, D, H, W, nb);
            for (int d = 0; d < 6; d++) {
                if (!(m & (1 << d))) continue;
                size_t j = nb[d];
                if (fg[j] && !thick[j]) atomic_min_u32(&claim[j], (uint32_t)p);
            }
        }
        /* (B1) how many each chunk claims, and which directions each position claims */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (c = 0; c < nch; c++) {
            size_t p0 = (size_t)c * PP_CHUNK, p1 = p0 + PP_CHUNK < nl ? p0 + PP_CHUNK : nl, k = 0;
            for (size_t pp = p0; pp < p1; pp++) {
                size_t i = (size_t)queue[l0 + pp], nb[6];
                int m = nb6_dirs(i, D, H, W, nb), got = 0;
                for (int d = 0; d < 6; d++) {
                    if (!(m & (1 << d))) continue;
                    size_t j = nb[d];
                    if (fg[j] && !thick[j] && claim[j] == (uint32_t)pp) { got |= 1 << d; k++; }
                }
                cm[pp] = (uint8_t)got;
            }
            pre[c + 1] = k;
        }
        pre[0] = 0;
        for (c = 0; c < nch; c++) pre[c + 1] += pre[c];
        assert(l1 + pre[nch] <= n_fg);              /* the queue holds each foreground voxel at most once */
        /* (B2) the next level in the serial order, with the claimants' normals and thicknesses */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (c = 0; c < nch; c++) {
            size_t p0 = (size_t)c * PP_CHUNK, p1 = p0 + PP_CHUNK < nl ? p0 + PP_CHUNK : nl, k = l1 + pre[c];
            for (size_t pp = p0; pp < p1; pp++) {
                const int got = cm[pp];
                if (!got) continue;
                size_t i = (size_t)queue[l0 + pp];
                for (int d = 0; d < 6; d++) {
                    if (!(got & (1 << d))) continue;
                    size_t j = (size_t)((ptrdiff_t)i + doff[d]);
                    nrm[3 * j] = nrm[3 * i]; nrm[3 * j + 1] = nrm[3 * i + 1]; nrm[3 * j + 2] = nrm[3 * i + 2];
                    thick[j] = thick[i];
                    queue[k++] = (DcVox)j;
                }
            }
        }
        l0 = l1; l1 += pre[nch];
    }
    free(pre); free(cm);
    return 0;
}

/* ---------------------------------------------------------------- run */

int DcFields_run(Arena_T arena, const uint8_t *pred, int D, int H, int W, DcFields *out)
{
    assert(arena && pred && out && D > 0 && H > 0 && W > 0);
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    memset(out, 0, sizeof *out);
    enum { FS_THRESHOLD, FS_EDT, FS_MEDIAL, FS_PCA, FS_FILL, FS_PROPAGATE, FS_BALLS, FS_N };
    double fw[FS_N] = {0}, fc[FS_N] = {0};
    DcClock fk; DcClock_start(&fk);
    out->fg = (uint8_t *)ARENA_ALLOC(arena, N);
    size_t n_fg = 0;
    long ii = 0, NN = (long)N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_fg)
#endif
    for (ii = 0; ii < NN; ii++) { uint8_t b = pred[ii] ? 1 : 0; out->fg[ii] = b; n_fg += b; }
    if (n_fg == 0) return -1;
    DcClock_lap(&fk, &fw[FS_THRESHOLD], &fc[FS_THRESHOLD]);
    out->d2 = (uint16_t *)ARENA_ALLOC(arena, N * sizeof *out->d2);
    Edt3D_sq_u16(arena, out->fg, D, H, W, out->d2);
    DcClock_lap(&fk, &fw[FS_EDT], &fc[FS_EDT]);

    /* medial voxels: two passes (count, fill) */
    size_t n_med = find_medial(out->fg, out->d2, D, H, W, NULL, 0);
    out->medial = (DcVox *)ARENA_ALLOC(arena, (n_med ? n_med : 1) * sizeof *out->medial);
    out->n_medial = find_medial(out->fg, out->d2, D, H, W, out->medial, n_med);
    DcClock_lap(&fk, &fw[FS_MEDIAL], &fc[FS_MEDIAL]);

    out->nrm = (int8_t *)ARENA_CALLOC(arena, 3 * N, 1);
    out->thick = (uint8_t *)ARENA_CALLOC(arena, N, 1);
    out->nonplanar = (uint8_t *)ARENA_CALLOC(arena, out->n_medial ? out->n_medial : 1, 1);

    /* normals and thickness at the medial voxels */
    size_t HW = (size_t)H * (size_t)W;
    long nm = (long)out->n_medial, k = 0;
    const int R = DC_NORMAL_RADIUS_VOX, R2 = DC_NORMAL_RADIUS_RIM_VOX, SB = (2 * R2 + 1) * (2 * R2 + 1) * (2 * R2 + 1);
    PcaBall ball1, ball2;                       /* the fast walk's templates at both radii (exact: local_pca_fast) */
    pca_ball_init(arena, R, &ball1);
    pca_ball_init(arena, R2, &ball2);
    const size_t FB = pca_ball_cells(&ball2) > pca_ball_cells(&ball1) ? pca_ball_cells(&ball2) : pca_ball_cells(&ball1);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        uint8_t *seen = (uint8_t *)malloc((size_t)SB), *w = (uint8_t *)malloc(FB);
        int32_t *queue = (int32_t *)malloc((size_t)SB * sizeof(int32_t)), *ql = (int32_t *)malloc((FB + 1) * sizeof(int32_t));
        if (seen && queue && w && ql) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4096)
#endif
            for (k = 0; k < nm; k++) {
                size_t i = (size_t)out->medial[k];
                int z = (int)(i / HW), y = (int)((i % HW) / (size_t)W), x = (int)(i % (size_t)W);
                float n[3], pl = 1.0f;
                int cnt = 0;
                double t = 2.0 * sqrt((double)out->d2[i]);
                int tq = (int)(t * 8.0 + 0.5);
                out->thick[i] = (uint8_t)(tq < 1 ? 1 : (tq > 255 ? 255 : tq));
                int ok = (pca_fast_ok(D, H, W, z, y, x, R)
                          ? local_pca_fast(out->fg, HW, (size_t)W, i, &ball1, w, ql, n, &pl, &cnt)
                          : local_pca(out->fg, D, H, W, z, y, x, R, seen, queue, n, &pl, &cnt)) == 0;
                int full = (double)cnt >= DC_NONPLANAR_MIN_FILL * 3.14159265 * R * R * t;
                if (ok && pl > (float)DC_JUNCTION_PLANARITY_MIN && full)
                    out->nonplanar[k] = 1;      /* a full ball that is not one plane: a fork or a crossing (a rim's cut ball is not) */
                if (!(ok && pl <= (float)DC_PLANARITY_MAX) && !full)      /* a rim: refit wider */
                    ok = (pca_fast_ok(D, H, W, z, y, x, R2)
                          ? local_pca_fast(out->fg, HW, (size_t)W, i, &ball2, w, ql, n, &pl, &cnt)
                          : local_pca(out->fg, D, H, W, z, y, x, R2, seen, queue, n, &pl, &cnt)) == 0;
                if (ok && pl <= (float)DC_PLANARITY_MAX) put_normal(out->nrm, i, n);
            }
        }
        free(seen); free(queue); free(w); free(ql);
    }
    DcClock_lap(&fk, &fw[FS_PCA], &fc[FS_PCA]);
    /* non-planar medial voxels borrow the mean normal of the planar ones within DC_NORMAL_FILL_RADIUS_VOX (band ends
     * and bends read non-planar in a cut ball; a fork has planar arms right beside it). The flag stays. */
    {
        Off *foff = NULL;
        size_t n_foff = ball_offsets(arena, DC_NORMAL_FILL_RADIUS_VOX, &foff);
        int8_t *filled = (int8_t *)ARENA_CALLOC(arena, 3 * (out->n_medial ? out->n_medial : 1), 1);
        long kk = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4096)
#endif
        for (kk = 0; kk < nm; kk++) {
            size_t i = (size_t)out->medial[kk];
            if (out->nrm[3 * i] || out->nrm[3 * i + 1] || out->nrm[3 * i + 2]) continue;
            int z = (int)(i / HW), y = (int)((i % HW) / (size_t)W), x = (int)(i % (size_t)W);
            double sn[3] = {0, 0, 0}; int cnt = 0;
            for (size_t q = 0; q < n_foff; q++) {
                int zz = z + foff[q].dz, yy = y + foff[q].dy, xx = x + foff[q].dx;
                if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                const int8_t *nv = out->nrm + 3 * IDX(zz, yy, xx, H, W);     /* only medial voxels carry normals at this point */
                if (!nv[0] && !nv[1] && !nv[2]) continue;
                double dot = nv[0] * sn[0] + nv[1] * sn[1] + nv[2] * sn[2];
                double sg = (cnt == 0 || dot >= 0.0) ? 1.0 : -1.0;
                sn[0] += sg * nv[0]; sn[1] += sg * nv[1]; sn[2] += sg * nv[2]; cnt++;
            }
            double nl = sqrt(sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2]);
            if (cnt && nl > 1e-9) { float n[3] = { (float)(sn[0] / nl), (float)(sn[1] / nl), (float)(sn[2] / nl) }; put_normal(filled, (size_t)kk, n); }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (kk = 0; kk < nm; kk++) {
            size_t i = (size_t)out->medial[kk];
            if (!out->nrm[3 * i] && !out->nrm[3 * i + 1] && !out->nrm[3 * i + 2]) memcpy(out->nrm + 3 * i, filled + 3 * kk, 3);
        }
    }
    DcClock_lap(&fk, &fw[FS_FILL], &fc[FS_FILL]);
    /* propagate to the rest of the band (the shared scratch is born here and handed down the stages) */
    out->scratch = (DcVox *)ARENA_ALLOC(arena, N * sizeof *out->scratch);
    {
        DcVox *pq = (DcVox *)malloc((n_fg ? n_fg : 1) * sizeof *pq);         /* the parallel queue; the scratch takes the claims */
        if (!pq || propagate_par(out->fg, D, H, W, out->medial, out->n_medial, out->nrm, out->thick, out->scratch, pq, n_fg))
            propagate(out->fg, D, H, W, out->medial, out->n_medial, out->nrm, out->thick, out->scratch);     /* serial: the same result */
        free(pq);
    }
    /* foreground not reached (isolated voxels): thickness 1 */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (ii = 0; ii < NN; ii++) if (out->fg[ii] && !out->thick[ii]) out->thick[ii] = 8;
    DcClock_lap(&fk, &fw[FS_PROPAGATE], &fc[FS_PROPAGATE]);
    /* local thickness (Hildebrand & Ruegsegger): every voxel takes the diameter of the largest inscribed ball that
     * covers it -- the balls are centred on the medial voxels with radius sqrt(d2). The hop propagation above gives a
     * thick band's faces the thickness of a thin band passing by; the balls give them the thick band's own. */
    {
        /* every voxel keeps the MAXIMUM over the balls covering it: no order matters, so the balls run in parallel by z
         * slabs of 2 RMAX + 2 planes, the even slabs together, then the odd ones -- a ball reaches RMAX planes beyond its
         * slab, so two slabs of one colour never write the same voxel */
        enum { RMAX = 15, BSLAB = 2 * RMAX + 2 };
        Off *balls[RMAX + 1]; size_t n_balls[RMAX + 1];
        for (int r = 0; r <= RMAX; r++) n_balls[r] = ball_offsets(arena, r, &balls[r]);
        int nsl = (D + BSLAB - 1) / BSLAB;
        size_t *mlo = (size_t *)malloc(((size_t)nsl + 1) * sizeof *mlo);      /* the medial list is in raster order */
        if (mlo) {
            size_t q0 = 0;
            for (int s = 0; s <= nsl; s++) {
                size_t zb = (size_t)s * BSLAB * HW;
                while (q0 < out->n_medial && (size_t)out->medial[q0] < zb) q0++;
                mlo[s] = s == nsl ? out->n_medial : q0;
            }
        }
        for (int colour = 0; colour < 2; colour++) {
            int s = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (s = colour; s < (mlo ? nsl : 1); s += 2) {
                size_t k0 = mlo ? mlo[s] : 0, k1 = mlo ? mlo[s + 1] : out->n_medial;
                if (!mlo && colour) k1 = 0;              /* no slab index: one serial pass */
                for (size_t kq = k0; kq < k1; kq++) {
                    size_t m = (size_t)out->medial[kq];
                    uint32_t r2 = out->d2[m];
                    int r = (int)sqrt((double)r2);
                    if (r > RMAX) { r = RMAX; r2 = (uint32_t)(RMAX * RMAX); }
                    int tqi = (int)(2.0 * sqrt((double)out->d2[m]) * 8.0 + 0.5);     /* the ball's OWN diameter, never a raised value */
                    uint8_t tq = (uint8_t)(tqi < 1 ? 1 : (tqi > 255 ? 255 : tqi));
                    int z = (int)(m / HW), y = (int)((m % HW) / (size_t)W), x = (int)(m % (size_t)W);
                    const Off *o = balls[r];
                    for (size_t q = 0; q < n_balls[r]; q++) {
                        if ((uint32_t)(o[q].dz * o[q].dz + o[q].dy * o[q].dy + o[q].dx * o[q].dx) > r2) continue;
                        int zz = z + o[q].dz, yy = y + o[q].dy, xx = x + o[q].dx;
                        if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                        size_t v = IDX(zz, yy, xx, H, W);
                        if (out->fg[v] && out->thick[v] < tq) out->thick[v] = tq;
                    }
                }
            }
        }
        free(mlo);
    }

    uint64_t hist[256]; memset(hist, 0, sizeof hist);
    DcFields_thickness_hist(out, hist);
    out->t_med = DcFields_median_from_hist(hist);
    DcClock_lap(&fk, &fw[FS_BALLS], &fc[FS_BALLS]);
    fprintf(stderr, "[decouple] fields steps (s / cores busy): threshold %.1f / %.1f, edt %.1f / %.1f, medial %.1f / %.1f, pca %.1f / %.1f, "
                    "fill %.1f / %.1f, propagate %.1f / %.1f, balls + hist %.1f / %.1f\n",
            fw[FS_THRESHOLD], DcClock_cores(fc[FS_THRESHOLD], fw[FS_THRESHOLD]), fw[FS_EDT], DcClock_cores(fc[FS_EDT], fw[FS_EDT]),
            fw[FS_MEDIAL], DcClock_cores(fc[FS_MEDIAL], fw[FS_MEDIAL]), fw[FS_PCA], DcClock_cores(fc[FS_PCA], fw[FS_PCA]),
            fw[FS_FILL], DcClock_cores(fc[FS_FILL], fw[FS_FILL]), fw[FS_PROPAGATE], DcClock_cores(fc[FS_PROPAGATE], fw[FS_PROPAGATE]),
            fw[FS_BALLS], DcClock_cores(fc[FS_BALLS], fw[FS_BALLS]));
    return 0;
}

void DcFields_thickness_hist(const DcFields *f, uint64_t hist[256])
{
    /* the medial voxels' OWN thickness 2 sqrt(d2) (the local-thickness maxima would count a thin band's medial
     * voxels under a thick band's balls as thick) */
    for (size_t k = 0; k < f->n_medial; k++) {
        int tq = (int)(2.0 * sqrt((double)f->d2[(size_t)f->medial[k]]) * 8.0 + 0.5);
        hist[tq < 1 ? 1 : (tq > 255 ? 255 : tq)]++;
    }
}

float DcFields_median_from_hist(const uint64_t hist[256])
{
    uint64_t total = 0, acc = 0;
    for (int b = 0; b < 256; b++) total += hist[b];
    if (!total) return 0.0f;
    for (int b = 0; b < 256; b++) { acc += hist[b]; if (2 * acc >= total) return (float)b / 8.0f; }
    return 255.0f / 8.0f;
}

/* ---------------------------------------------------------------- selftest */

static void fill_slab_z(uint8_t *v, int D, int H, int W, int z0, int z1)
{
    (void)D;
    for (int z = z0; z <= z1; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) v[IDX(z, y, x, H, W)] = 1;
}

int DcFields_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int D = 40, H = 40, W = 40;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    uint8_t *v = (uint8_t *)ARENA_CALLOC(arena, N, 1);
    DcFields f;

    /* (a) a flat slab 5 thick along z: thickness ~5 at the medial voxels, |n . e_z| > 0.99 */
    fill_slab_z(v, D, H, W, 18, 22);
    if (DcFields_run(arena, v, D, H, W, &f) != 0) { fails++; fprintf(stderr, "[selftest] dc_fields: slab run failed\n"); }
    else {
        size_t bad_t = 0, bad_n = 0, interior = 0;
        for (size_t k = 0; k < f.n_medial; k++) {
            size_t i = (size_t)f.medial[k];
            int z = (int)(i / ((size_t)H * W)), y = (int)((i / W) % H), x = (int)(i % W);
            if (y < 8 || y >= H - 8 || x < 8 || x >= W - 8) continue;      /* away from the open borders */
            interior++;
            if (z != 20) bad_t++;
            float t = f.thick[i] / 8.0f;
            if (fabsf(t - 6.0f) > 0.6f) bad_t++;          /* EDT at the centre row = 3 (to the first background plane) -> 2*3 = 6 */
            if (abs(f.nrm[3 * i]) < 125) bad_n++;
        }
        if (!interior || bad_t || bad_n) { fails++; fprintf(stderr, "[selftest] dc_fields: slab medial %zu interior, bad thick %zu, bad normal %zu\n", interior, bad_t, bad_n); }
        if (fabsf(f.t_med - 6.0f) > 0.6f) { fails++; fprintf(stderr, "[selftest] dc_fields: slab t_med %.2f\n", f.t_med); }
        /* every foreground voxel has a normal and a thickness */
        /* every foreground voxel has a normal and a thickness, except the four corner columns (a quarter ball) */
        size_t miss = 0, shown = 0;
        for (size_t i = 0; i < N; i++) if (f.fg[i] && (f.thick[i] == 0 || (f.nrm[3 * i] == 0 && f.nrm[3 * i + 1] == 0 && f.nrm[3 * i + 2] == 0))) {
            int y = (int)((i / W) % H), x = (int)(i % W);
            if ((y == 0 || y == H - 1) && (x == 0 || x == W - 1)) continue;
            if (shown++ < 4) fprintf(stderr, "           missing at z %d y %d x %d (thick %d)\n", (int)(i / ((size_t)H * W)), y, x, f.thick[i]);
            miss++;
        }
        if (miss) { fails++; fprintf(stderr, "[selftest] dc_fields: %zu foreground voxels without fields\n", miss); }
    }
    /* (b) a cylinder shell r=14, 4 thick, axis z: normals radial */
    memset(v, 0, N);
    for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        double r = sqrt((y - 19.5) * (y - 19.5) + (x - 19.5) * (x - 19.5));
        if (r >= 12.0 && r <= 16.0) v[IDX(z, y, x, H, W)] = 1;
    }
    if (DcFields_run(arena, v, D, H, W, &f) != 0) { fails++; fprintf(stderr, "[selftest] dc_fields: shell run failed\n"); }
    else {
        size_t bad = 0, n = 0;
        for (size_t k = 0; k < f.n_medial; k++) {
            size_t i = (size_t)f.medial[k];
            int z = (int)(i / ((size_t)H * W)), y = (int)((i / W) % H), x = (int)(i % W);
            if (z < 6 || z >= D - 6) continue;
            double ry = y - 19.5, rx = x - 19.5, rn = sqrt(ry * ry + rx * rx);
            double nz = f.nrm[3 * i] / 127.0, ny = f.nrm[3 * i + 1] / 127.0, nx = f.nrm[3 * i + 2] / 127.0;
            double dot = fabs((ny * ry + nx * rx) / rn);
            n++;
            if (dot < 0.9 || fabs(nz) > 0.3) bad++;
        }
        if (!n || bad > n / 20) { fails++; fprintf(stderr, "[selftest] dc_fields: shell normals: %zu of %zu not radial\n", bad, n); }
    }
    /* (c) empty volume */
    memset(v, 0, N);
    if (DcFields_run(arena, v, D, H, W, &f) != -1) { fails++; fprintf(stderr, "[selftest] dc_fields: empty volume did not return -1\n"); }
    Arena_dispose(&arena);
    /* (d) the parallel propagation is the serial FIFO one, voxel for voxel: random foreground, random sources with random
     * normals and thicknesses (ties everywhere: many sources reach a voxel at the same hop count) */
    {
        const int PD = 37, PH = 29, PW = 45;
        size_t PN = (size_t)PD * PH * PW, nf = 0, ns = 0;
        uint8_t *fg = (uint8_t *)calloc(PN, 1), *t1 = (uint8_t *)calloc(PN, 1), *t2 = (uint8_t *)calloc(PN, 1);
        int8_t *n1 = (int8_t *)calloc(3 * PN, 1), *n2 = (int8_t *)calloc(3 * PN, 1);
        DcVox *src = (DcVox *)malloc(PN * sizeof *src), *q1 = (DcVox *)malloc(PN * sizeof *q1), *q2 = (DcVox *)malloc(PN * sizeof *q2);
        uint32_t *cl = (uint32_t *)malloc(PN * sizeof *cl);
        if (!fg || !t1 || !t2 || !n1 || !n2 || !src || !q1 || !q2 || !cl) { fails++; fprintf(stderr, "[selftest] dc_fields: propagation: out of memory\n"); }
        else {
            uint32_t rng = 0xBEEFu;
            for (size_t i = 0; i < PN; i++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                fg[i] = (uint8_t)((rng & 3) != 0);
                if (fg[i]) nf++;
                if (fg[i] && ((rng >> 4) % 23) == 0) {                /* a source: thick >= 1, some normal */
                    src[ns++] = (DcVox)i;
                    t1[i] = t2[i] = (uint8_t)(1 + (rng >> 9) % 200);
                    for (int a = 0; a < 3; a++) n1[3 * i + a] = n2[3 * i + a] = (int8_t)((int)((rng >> (11 + 3 * a)) % 255) - 127);
                }
            }
            propagate(fg, PD, PH, PW, src, ns, n1, t1, q1);
            int rc = propagate_par(fg, PD, PH, PW, src, ns, n2, t2, cl, q2, nf);
            if (rc || memcmp(t1, t2, PN) || memcmp(n1, n2, 3 * PN)) {
                fails++; fprintf(stderr, "[selftest] dc_fields: parallel propagation (rc %d) differs from the serial one\n", rc);
            }
        }
        free(fg); free(t1); free(t2); free(n1); free(n2); free(src); free(q1); free(q2); free(cl);
    }
    /* (e) the fast PCA walk == local_pca, bit for bit (count, status, normal, planarity), at both radii, at every centre it
     * takes, over random foreground of three densities (sparse shapes near percolation, dense, slabs with holes) */
    {
        const int QD = 27, QH = 31, QW = 29;
        const size_t QN = (size_t)QD * QH * QW, QHW = (size_t)QH * QW;
        Arena_T qa = Arena_new();
        uint8_t *fg = (uint8_t *)ARENA_CALLOC(qa, QN, 1);
        PcaBall b1, b2;
        pca_ball_init(qa, DC_NORMAL_RADIUS_VOX, &b1);
        pca_ball_init(qa, DC_NORMAL_RADIUS_RIM_VOX, &b2);
        const size_t FB = pca_ball_cells(&b2), SB = (size_t)(2 * DC_NORMAL_RADIUS_RIM_VOX + 1) * (2 * DC_NORMAL_RADIUS_RIM_VOX + 1) * (2 * DC_NORMAL_RADIUS_RIM_VOX + 1);
        uint8_t *w = (uint8_t *)ARENA_ALLOC(qa, FB), *seen = (uint8_t *)ARENA_ALLOC(qa, SB);
        int32_t *ql = (int32_t *)ARENA_ALLOC(qa, (FB + 1) * sizeof *ql), *queue = (int32_t *)ARENA_ALLOC(qa, SB * sizeof *queue);
        size_t tested = 0, bad = 0, ok_fits = 0;
        uint32_t rng = 0x5EED0358u;
        for (int kind = 0; kind < 3; kind++) {
            for (int z = 0; z < QD; z++) for (int y = 0; y < QH; y++) for (int x = 0; x < QW; x++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                const uint32_t p = rng % 100;
                int on = kind == 0 ? p < 33 : kind == 1 ? p < 70 : ((z % 9) < 4 && p < 92) || ((x + z) % 13 == 0 && p < 60);
                fg[IDX(z, y, x, QH, QW)] = (uint8_t)on;
            }
            for (int pass = 0; pass < 2; pass++) {
                const PcaBall *b = pass ? &b2 : &b1;
                for (int z = 0; z < QD; z++) for (int y = 0; y < QH; y++) for (int x = 0; x < QW; x++) {
                    const size_t i = IDX(z, y, x, QH, QW);
                    if (!fg[i] || !pca_fast_ok(QD, QH, QW, z, y, x, b->r)) continue;
                    float n1[3] = {0, 0, 0}, n2[3] = {0, 0, 0}, p1 = -1.0f, p2 = -2.0f;
                    int c1 = -1, c2 = -2;
                    int r1 = local_pca(fg, QD, QH, QW, z, y, x, b->r, seen, queue, n1, &p1, &c1);
                    int r2 = local_pca_fast(fg, QHW, (size_t)QW, i, b, w, ql, n2, &p2, &c2);
                    tested++;
                    ok_fits += r1 == 0;
                    if (r1 != r2 || c1 != c2 || (r1 == 0 && (memcmp(n1, n2, sizeof n1) || memcmp(&p1, &p2, sizeof p1)))) {
                        if (bad++ < 4) fprintf(stderr, "[selftest] dc_fields: fast PCA differs at %d %d %d r %d (kind %d): rc %d/%d cnt %d/%d\n", z, y, x, b->r, kind, r1, r2, c1, c2);
                    }
                }
            }
        }
        if (!tested || !ok_fits || bad) { fails++; fprintf(stderr, "[selftest] dc_fields: fast PCA: %zu of %zu centres differ (%zu fits)\n", bad, tested, ok_fits); }
        Arena_dispose(&qa);
    }
    fprintf(stderr, "[selftest] dc_fields (slab thickness+normal, shell normals, empty, parallel propagation == serial, fast PCA walk == local_pca) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
