/* dc_tangle.c -- see dc_tangle.h. */
#include "dc_tangle.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dc_clock.h"
#include "dc_hash.h"
#include "../common/eig3.h"
#include "../common/pca.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

#define IDX(z, y, x, H, W) ((size_t)(z) * (size_t)(H) * (size_t)(W) + (size_t)(y) * (size_t)(W) + (size_t)(x))
#define TG_MERGED 1u
#define TG_JUNCTION 2u
#define TG_COLLAR 4u
#define TG_BRIDGE 16u
#define DC_PI 3.14159265358979323846

typedef struct { int dz, dy, dx; } Off;

/* whole-window scans in parallel, with the serial results: counts are sums; a collected index list is the serial raster
 * order (each chunk counted, then filled from its prefix) */
#define PS_CHUNK ((size_t)1 << 22)

static size_t par_count_bits(const uint8_t *a, size_t N, uint8_t bits)
{
    long nc = (long)((N + PS_CHUNK - 1) / PS_CHUNK), c = 0;
    size_t n = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:n)
#endif
    for (c = 0; c < nc; c++) {
        size_t i1 = ((size_t)c + 1) * PS_CHUNK < N ? ((size_t)c + 1) * PS_CHUNK : N;
        for (size_t i = (size_t)c * PS_CHUNK; i < i1; i++) n += (a[i] & bits) != 0;
    }
    return n;
}

/* the indices i with (a[i] & bits) != 0 in raster order into out (room for all of them); returns their count */
static size_t par_collect_bits(const uint8_t *a, size_t N, uint8_t bits, DcVox *out)
{
    long nc = (long)((N + PS_CHUNK - 1) / PS_CHUNK), c = 0;
    size_t *pre = (size_t *)calloc((size_t)nc + 1, sizeof *pre);
    if (!pre) {                               /* serial, the same list */
        size_t n = 0;
        for (size_t i = 0; i < N; i++) if (a[i] & bits) out[n++] = (DcVox)i;
        return n;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (c = 0; c < nc; c++) {
        size_t i1 = ((size_t)c + 1) * PS_CHUNK < N ? ((size_t)c + 1) * PS_CHUNK : N, k = 0;
        for (size_t i = (size_t)c * PS_CHUNK; i < i1; i++) k += (a[i] & bits) != 0;
        pre[c + 1] = k;
    }
    for (c = 0; c < nc; c++) pre[c + 1] += pre[c];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (c = 0; c < nc; c++) {
        size_t i1 = ((size_t)c + 1) * PS_CHUNK < N ? ((size_t)c + 1) * PS_CHUNK : N, k = pre[c];
        for (size_t i = (size_t)c * PS_CHUNK; i < i1; i++) if (a[i] & bits) out[k++] = (DcVox)i;
    }
    size_t n = pre[nc];
    free(pre);
    return n;
}

static size_t ball_offsets(Arena_T arena, int r, Off **out)
{
    size_t cap = (size_t)(2 * r + 1) * (size_t)(2 * r + 1) * (size_t)(2 * r + 1), n = 0;
    Off *o = (Off *)ARENA_ALLOC(arena, cap * sizeof *o);
    for (int dz = -r; dz <= r; dz++) for (int dy = -r; dy <= r; dy++) for (int dx = -r; dx <= r; dx++)
        if (dz * dz + dy * dy + dx * dx <= r * r) { o[n].dz = dz; o[n].dy = dy; o[n].dx = dx; n++; }
    *out = o;
    return n;
}

/* mark |= bit at every foreground voxel within the ball of radius r around every seed voxel (seeds: indices) */
static void dilate_seeds(const uint8_t *fg, int D, int H, int W, const DcVox *seeds, size_t n_seeds,
                         const Off *off, size_t n_off, uint8_t *mark, uint8_t bit)
{
    size_t HW = (size_t)H * (size_t)W;
    long ns = (long)n_seeds, k = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (k = 0; k < ns; k++) {
        size_t i = (size_t)seeds[k];
        int z = (int)(i / HW), y = (int)((i % HW) / (size_t)W), x = (int)(i % (size_t)W);
        for (size_t q = 0; q < n_off; q++) {
            int zz = z + off[q].dz, yy = y + off[q].dy, xx = x + off[q].dx;
            if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            size_t j = IDX(zz, yy, xx, H, W);
            if (fg[j]) mark[j] |= bit;      /* benign race: every writer ORs the same bit */
        }
    }
}

/* ---------------------------------------------------------------- 2-D thinning (Zhang-Suen), spur pruning, junctions
 * The same construction as src/fixup/slice_trace.c (st_thin/st_prune), on an n1 x n2 image. */

static const int zs_dy[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
static const int zs_dx[8] = { 0, 1, 1, 1, 0, -1, -1, -1};

static inline int px(const uint8_t *img, int n1, int n2, int a, int b)
{
    if (a < 0 || a >= n1 || b < 0 || b >= n2) return 0;
    return img[(size_t)a * (size_t)n2 + (size_t)b] ? 1 : 0;
}

static inline int zs_p(const uint8_t *img, int n1, int n2, int a, int b, int i) { return px(img, n1, n2, a + zs_dy[i], b + zs_dx[i]); }

static void thin2d(uint8_t *img, int n1, int n2, uint8_t *mark)
{
    size_t sz = (size_t)n1 * (size_t)n2;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int sub = 0; sub < 2; sub++) {
            memset(mark, 0, sz);
            for (int a = 1; a < n1 - 1; a++) for (int b = 1; b < n2 - 1; b++) {
                if (!img[(size_t)a * (size_t)n2 + (size_t)b]) continue;
                int B = 0, A = 0;
                for (int i = 0; i < 8; i++) {
                    int cur = zs_p(img, n1, n2, a, b, i), nxt = zs_p(img, n1, n2, a, b, (i + 1) % 8);
                    B += cur; if (!cur && nxt) A++;
                }
                if (B < 2 || B > 6 || A != 1) continue;
                int p2 = zs_p(img, n1, n2, a, b, 0), p4 = zs_p(img, n1, n2, a, b, 2), p6 = zs_p(img, n1, n2, a, b, 4), p8 = zs_p(img, n1, n2, a, b, 6);
                if (sub == 0) { if (p2 * p4 * p6 != 0 || p4 * p6 * p8 != 0) continue; }
                else          { if (p2 * p4 * p8 != 0 || p2 * p6 * p8 != 0) continue; }
                mark[(size_t)a * (size_t)n2 + (size_t)b] = 1;
            }
            for (size_t i = 0; i < sz; i++) if (mark[i]) { img[i] = 0; changed = 1; }
        }
    }
}

static inline int count_n8(const uint8_t *img, int n1, int n2, int a, int b)
{
    int c = 0;
    for (int i = 0; i < 8; i++) c += px(img, n1, n2, a + zs_dy[i], b + zs_dx[i]);
    return c;
}

static inline int crossing_number(const uint8_t *img, int n1, int n2, int a, int b)
{
    int v[8], cn = 0;
    for (int i = 0; i < 8; i++) v[i] = px(img, n1, n2, a + zs_dy[i], b + zs_dx[i]);
    for (int i = 0; i < 8; i++) if (v[i] == 0 && v[(i + 1) & 7] == 1) cn++;
    return cn;
}

static inline int is_endpoint(const uint8_t *img, int n1, int n2, int a, int b)
{
    return count_n8(img, n1, n2, a, b) >= 1 && crossing_number(img, n1, n2, a, b) == 1;
}

/* delete endpoint -> junction branches shorter than min_len; junction pixels themselves survive */
/* thin2d and prune2d over the FOREGROUND PIXEL LIST (raster order) instead of the whole slice (86% background): the
 * thinning's sub-iteration tests every listed pixel against the image as it was at the sub-iteration's start and deletes
 * afterwards (the full scan's mark-then-delete); the pruning walks the list in raster order and edits in place (the full
 * scan's order; pixels only ever leave the skeleton). The same skeleton, pixel for pixel (the selftest compares them).
 * list: the slice's foreground indices, n of them; del: room for n. On return list holds the skeleton.
 * (thin2d_list below: since 2026-11-04 each sub-iteration retests only the pixels next to a deletion.) */
/* Zhang-Suen's deletion test as a table over the 8-neighbourhood code (bit k = neighbour k of zs_dy/zs_dx: P2, P3, ..
 * P9 clockwise): del[sub][code] = 1 when the pixel goes in that sub-iteration -- thin2d's test, case for case */
static void zs_table(uint8_t del[2][256])
{
    for (int c = 0; c < 256; c++) {
        int B = 0, A = 0;
        for (int k = 0; k < 8; k++) {
            int cur = (c >> k) & 1, nxt = (c >> ((k + 1) & 7)) & 1;
            B += cur; if (!cur && nxt) A++;
        }
        int p2 = c & 1, p4 = (c >> 2) & 1, p6 = (c >> 4) & 1, p8 = (c >> 6) & 1;
        int base = B >= 2 && B <= 6 && A == 1;
        del[0][c] = (uint8_t)(base && p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0);
        del[1][c] = (uint8_t)(base && p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0);
    }
}

/* the 8-neighbourhood code of an interior pixel (row stride s) */
static inline int zs_code(const uint8_t *img, size_t i, ptrdiff_t s)
{
    const uint8_t *p = img + i;
    return (p[-s] != 0) | ((p[-s + 1] != 0) << 1) | ((p[1] != 0) << 2) | ((p[s + 1] != 0) << 3) |
           ((p[s] != 0) << 4) | ((p[s - 1] != 0) << 5) | ((p[-1] != 0) << 6) | ((p[-s - 1] != 0) << 7);
}

/* 2026-11-04 (exact): a sub-iteration tests only the pixels whose neighbourhood changed since their last test of the
 * same kind (a worklist per kind; flag bit 1 << sub = queued). A pixel's test reads its 8 neighbours only, so a pixel
 * not retested would get its last answer again -- kept -- and every sub-iteration deletes the very pixels the full
 * scan deletes (all tested against the image at its start, deleted afterwards). Wide blobs (a sheet lying in the
 * slice) took one full rescan per peeled layer.  flag: [n1 n2] zero on entry and on return; wl0, wl1: room for n. */
static size_t thin2d_list(uint8_t *img, int n1, int n2, uint32_t *list, size_t n, uint32_t *del,
                          uint8_t *flag, uint32_t *wl0, uint32_t *wl1)
{
    uint8_t zdel[2][256];
    zs_table(zdel);
    const ptrdiff_t s = (ptrdiff_t)n2;
    const size_t N2 = (size_t)n2;
    const ptrdiff_t off[8] = { -s, -s + 1, 1, s + 1, s, s - 1, -1, -s - 1 };
    uint32_t *wl[2] = { wl0, wl1 };
    size_t nw[2] = { 0, 0 };
    for (size_t t = 0; t < n; t++) {
        const size_t i = list[t];
        const int a = (int)(i / N2), b = (int)(i % N2);
        if (a < 1 || a >= n1 - 1 || b < 1 || b >= n2 - 1) continue;
        flag[i] = 3; wl0[nw[0]++] = (uint32_t)i; wl1[nw[1]++] = (uint32_t)i;
    }
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int sub = 0; sub < 2; sub++) {
            const uint8_t bit = (uint8_t)(1u << sub);
            const uint32_t *w = wl[sub];
            const size_t cnt = nw[sub];
            size_t nd = 0;
            for (size_t t = 0; t < cnt; t++) {
                const size_t i = w[t];
                flag[i] &= (uint8_t)~bit;
                if (img[i] && zdel[sub][zs_code(img, i, s)]) del[nd++] = (uint32_t)i;
            }
            nw[sub] = 0;
            if (!nd) continue;
            changed = 1;
            for (size_t t = 0; t < nd; t++) img[del[t]] = 0;
            for (size_t t = 0; t < nd; t++) {          /* the deleted pixels' neighbours: both kinds retest them */
                const size_t i = del[t];
                const int a = (int)(i / N2), b = (int)(i % N2);
                for (int k = 0; k < 8; k++) {
                    const int aa = a + zs_dy[k], bb = b + zs_dx[k];
                    const size_t j = (size_t)((ptrdiff_t)i + off[k]);
                    if (aa < 1 || aa >= n1 - 1 || bb < 1 || bb >= n2 - 1 || !img[j]) continue;
                    if (!(flag[j] & 1)) { flag[j] |= 1; wl0[nw[0]++] = (uint32_t)j; }
                    if (!(flag[j] & 2)) { flag[j] |= 2; wl1[nw[1]++] = (uint32_t)j; }
                }
            }
        }
    }
    size_t m = 0;
    for (size_t t = 0; t < n; t++) { flag[list[t]] = 0; if (img[list[t]]) list[m++] = list[t]; }
    return m;
}

static void prune2d_list(uint8_t *skel, int n1, int n2, int min_len, uint8_t *is_junc, uint32_t *list, size_t n)
{
    for (size_t t = 0; t < n; t++) {
        size_t i = list[t];
        int a = (int)(i / (size_t)n2), b = (int)(i % (size_t)n2);
        if (count_n8(skel, n1, n2, a, b) >= 3) is_junc[i] = 1;
    }
    int changed = 1;
    while (changed) {
        changed = 0;
        for (size_t t = 0; t < n; t++) {
            size_t i = list[t];
            int a = (int)(i / (size_t)n2), b = (int)(i % (size_t)n2);
            if (!skel[i] || is_junc[i] || !is_endpoint(skel, n1, n2, a, b)) continue;
            int pa[32], pb[32], len = 0, ca = a, cb = b, prev_a = -1, prev_b = -1, reached = 0;
            while (len < min_len + 2 && len < 30) {
                pa[len] = ca; pb[len] = cb; len++;
                if (is_junc[(size_t)ca * (size_t)n2 + (size_t)cb]) { reached = 1; break; }
                int nn = 0, na = -1, nb = -1;
                for (int k = 0; k < 8; k++) {
                    int ya = ca + zs_dy[k], yb = cb + zs_dx[k];
                    if (px(skel, n1, n2, ya, yb) && !(ya == prev_a && yb == prev_b)) { nn++; na = ya; nb = yb; }
                }
                if (nn == 0) break;
                if (nn >= 2) { reached = 1; break; }
                prev_a = ca; prev_b = cb; ca = na; cb = nb;
            }
            if (reached && len <= min_len) {
                for (int k = 0; k < len; k++) {
                    size_t j = (size_t)pa[k] * (size_t)n2 + (size_t)pb[k];
                    if (!is_junc[j]) skel[j] = 0;
                }
                changed = 1;
            }
        }
    }
}

static void prune2d(uint8_t *skel, int n1, int n2, int min_len, uint8_t *is_junc)
{
    size_t sz = (size_t)n1 * (size_t)n2;
    memset(is_junc, 0, sz);
    for (int a = 0; a < n1; a++) for (int b = 0; b < n2; b++)
        if (skel[(size_t)a * (size_t)n2 + (size_t)b] && count_n8(skel, n1, n2, a, b) >= 3) is_junc[(size_t)a * (size_t)n2 + (size_t)b] = 1;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int a = 0; a < n1; a++) for (int b = 0; b < n2; b++) {
            size_t i = (size_t)a * (size_t)n2 + (size_t)b;
            if (!skel[i] || is_junc[i] || !is_endpoint(skel, n1, n2, a, b)) continue;
            int pa[32], pb[32], len = 0, ca = a, cb = b, prev_a = -1, prev_b = -1, reached = 0;
            while (len < min_len + 2 && len < 30) {
                pa[len] = ca; pb[len] = cb; len++;
                if (is_junc[(size_t)ca * (size_t)n2 + (size_t)cb]) { reached = 1; break; }
                int nn = 0, na = -1, nb = -1;
                for (int k = 0; k < 8; k++) {
                    int ya = ca + zs_dy[k], yb = cb + zs_dx[k];
                    if (px(skel, n1, n2, ya, yb) && !(ya == prev_a && yb == prev_b)) { nn++; na = ya; nb = yb; }
                }
                if (nn == 0) break;
                if (nn >= 2) { reached = 1; break; }
                prev_a = ca; prev_b = cb; ca = na; cb = nb;
            }
            if (reached && len <= min_len) {
                for (int k = 0; k < len; k++) {
                    size_t j = (size_t)pa[k] * (size_t)n2 + (size_t)pb[k];
                    if (!is_junc[j]) skel[j] = 0;
                }
                changed = 1;
            }
        }
    }
}

/* voxel index of slice pixel (a, b) in direction d at slice k */
static inline size_t slice_vox(int d, int k, int a, int b, int H, int W)
{
    if (d == 0) return IDX(k, a, b, H, W);
    if (d == 1) return IDX(a, k, b, H, W);
    return IDX(a, b, k, H, W);
}

static void slice_dims(int d, int D, int H, int W, int *nk, int *n1, int *n2)
{
    if (d == 0) { *nk = D; *n1 = H; *n2 = W; }
    else if (d == 1) { *nk = H; *n1 = D; *n2 = W; }
    else { *nk = W; *n1 = D; *n2 = H; }
}

/* junction voxels of every slice of every direction -> j0 bits (1 << d); merged voxels and in-plane sheets excluded */
/* fgT[(x * D + z) * H + y] = fg[z][y][x]: the x slices (z, y images) contiguous -- gathered from fg directly, every pixel
 * of an x slice is W bytes from the next (a cache line and often a page each) */
static void transpose_x_major(const uint8_t *fg, int D, int H, int W, uint8_t *fgT)
{
    enum { TB = 64 };
    int z = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (z = 0; z < D; z++) {
        for (int y0 = 0; y0 < H; y0 += TB) for (int x0 = 0; x0 < W; x0 += TB) {
            int y1 = y0 + TB < H ? y0 + TB : H, x1 = x0 + TB < W ? x0 + TB : W;
            for (int x = x0; x < x1; x++) {
                uint8_t *dst = fgT + ((size_t)x * (size_t)D + (size_t)z) * (size_t)H;
                for (int y = y0; y < y1; y++) dst[y] = fg[IDX(z, y, x, H, W)];
            }
        }
    }
}

static void junction_seeds(const DcFields *f, const uint8_t *tangled, int D, int H, int W, uint8_t *j0)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    for (int d = 0; d < 3; d++) {
        int nk, n1, n2;
        slice_dims(d, D, H, W, &nk, &n1, &n2);
        size_t sz = (size_t)n1 * (size_t)n2;
        uint8_t *fgT = d == 2 ? (uint8_t *)malloc(N) : NULL;     /* the x slices from an x-major copy (the same pixels) */
        if (fgT) transpose_x_major(f->fg, D, H, W, fgT);
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            uint8_t *img = (uint8_t *)malloc(sz), *junc = (uint8_t *)calloc(sz, 1);       /* junc: zero between slices */
            uint8_t *flag = (uint8_t *)calloc(sz, 1);                                      /* flag: zero between slices */
            uint32_t *list = (uint32_t *)malloc(sz * sizeof *list), *del = (uint32_t *)malloc(sz * sizeof *del);
            uint32_t *wl0 = (uint32_t *)malloc(sz * sizeof *wl0), *wl1 = (uint32_t *)malloc(sz * sizeof *wl1);
            int k = 0;
            if (img && junc && flag && list && del && wl0 && wl1) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (k = 0; k < nk; k++) {
                    size_t nl = 0;
                    if (fgT) memcpy(img, fgT + (size_t)k * sz, sz);
                    else {
                        for (int a = 0; a < n1; a++) for (int b = 0; b < n2; b++)
                            img[(size_t)a * (size_t)n2 + (size_t)b] = f->fg[slice_vox(d, k, a, b, H, W)];
                    }
                    for (size_t i = 0; i < sz; i++) if (img[i]) list[nl++] = (uint32_t)i;
                    if (!nl) continue;
                    nl = thin2d_list(img, n1, n2, list, nl, del, flag, wl0, wl1);
                    prune2d_list(img, n1, n2, DC_JUNCTION_SPUR_PX, junc, list, nl);
                    for (size_t t = 0; t < nl; t++) junc[list[t]] = 0;      /* every mark was a listed pixel's */
                    for (size_t t = 0; t < nl; t++) {
                        size_t pi = list[t];
                        int a = (int)(pi / (size_t)n2), b = (int)(pi % (size_t)n2);
                        if (a < 1 || a >= n1 - 1 || b < 1 || b >= n2 - 1) continue;
                        /* a branch point: three or more distinct branches leave the pixel (the crossing number; a
                         * neighbour count of three is also any staircase step of a thinned diagonal) */
                        if (!img[pi] || crossing_number(img, n1, n2, a, b) < 3) continue;
                        size_t v = slice_vox(d, k, a, b, H, W);
                        if (tangled[v] & TG_MERGED) continue;
                        /* the sheets through this junction must cut the slice as lines, not lie in it: the mean
                         * |n . slice axis| of the trusted normals within 3 px (the junction's own voxels have no
                         * trusted normal; its arms do) */
                        double sum = 0.0; int cnt = 0;
                        for (int da = -3; da <= 3; da++) for (int db = -3; db <= 3; db++) {
                            int aa = a + da, bb = b + db;
                            if (aa < 0 || aa >= n1 || bb < 0 || bb >= n2) continue;
                            size_t u = slice_vox(d, k, aa, bb, H, W);
                            const int8_t *nu = f->nrm + 3 * u;
                            if (!f->fg[u] || (!nu[0] && !nu[1] && !nu[2])) continue;
                            sum += abs(nu[d]) / 127.0; cnt++;
                        }
                        if (cnt == 0 || sum / cnt > DC_JUNCTION_NORMAL_MAX) continue;
                        j0[v] |= (uint8_t)(1u << d);
                    }
                }
            }
            free(img); free(junc); free(flag); free(list); free(del); free(wl0); free(wl1);
        }
        free(fgT);
    }
}

static int junction_near(const uint8_t *j0, int d, int k, int a, int b, int D, int H, int W)
{
    int nk, n1, n2;
    slice_dims(d, D, H, W, &nk, &n1, &n2);
    if (k < 0 || k >= nk) return 0;
    for (int da = -DC_JUNCTION_SUPPORT_PX; da <= DC_JUNCTION_SUPPORT_PX; da++) for (int db = -DC_JUNCTION_SUPPORT_PX; db <= DC_JUNCTION_SUPPORT_PX; db++) {
        int aa = a + da, bb = b + db;
        if (aa < 0 || aa >= n1 || bb < 0 || bb >= n2) continue;
        if (j0[slice_vox(d, k, aa, bb, H, W)] & (1u << d)) return 1;
    }
    return 0;
}

/* method 1: medial voxels whose local PCA had no trusted normal (a fork, a crossing: the band is not one plane there),
 * outside the merged set, kept when >= DC_JUNCTION_MIN_CLUSTER such voxels lie within DC_JUNCTION_CLUSTER_RADIUS */
static size_t junction_seeds_planarity(const DcFields *f, const uint8_t *tangled, int D, int H, int W, uint8_t *j0,
                                       const Off *off, size_t n_off, DcVox *seeds, size_t cap)
{
    size_t HW = (size_t)H * (size_t)W, n = 0;
    for (size_t k = 0; k < f->n_medial; k++) {
        size_t v = (size_t)f->medial[k];
        if (!f->nonplanar[k] || (tangled[v] & TG_MERGED)) continue;
        j0[v] = 1;
    }
    for (size_t k = 0; k < f->n_medial; k++) {
        size_t v = (size_t)f->medial[k];
        if (!j0[v]) continue;
        int z = (int)(v / HW), y = (int)((v % HW) / (size_t)W), x = (int)(v % (size_t)W), cnt = 0;
        for (size_t q = 0; q < n_off && cnt < DC_JUNCTION_MIN_CLUSTER; q++) {
            int zz = z + off[q].dz, yy = y + off[q].dy, xx = x + off[q].dx;
            if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            cnt += j0[IDX(zz, yy, xx, H, W)];
        }
        if (cnt >= DC_JUNCTION_MIN_CLUSTER) { if (n < cap) seeds[n] = (DcVox)v; n++; }
    }
    return n;
}

/* ---------------------------------------------------------------- contact bridges
 * From every DC_BRIDGE_STRIDE-th medial voxel m (normal n), march +-n; the first foreground voxel after a gap, within
 * DC_BRIDGE_MAX_D_VOX, is another layer h at distance d. If h can be reached from m through the foreground within
 * DC_BRIDGE_PATH_FACTOR x d hops over voxels whose normals stay within DC_BRIDGE_NORMAL_COS of n, the two layers are in
 * CONTACT there (a merge, an oblique touch, a crossing): the shortest path is marked. A fold's limbs are also two layers
 * a short way apart, but its apex turns the normal by 90 degrees and the walk cannot pass. Per-thread local grids. */

#define BR_R (DC_BRIDGE_MAX_D_VOX * 3)
#define BR_L (2 * BR_R + 1)
#define BR_RATIO_BINS 8          /* the found paths' hop counts as a share of the reach, in eighths */

/* seen: per-thread over the local cube, all zero between walks: a walk clears only the cells it marked (every one is in its
 * queue), not the whole 97^3-cell cube (a memset per walk, paid ~1e7 times per window).
 * The search is cut EXACTLY: a pushed voxel is at level hops + 1 <= reach + 1 and needs at least `togo` more hops (the L1
 * distance to the hit box |. - h| <= 1 per axis), so a voxel with hops + togo > reach can never lead to the hit in time;
 * its successors cannot either (togo falls by at most one per hop). Every voxel that can still succeed keeps its BFS
 * parent and queue order, so the walk finds the same voxel by the same path as the uncut search -- it no longer floods
 * the whole ball of the sheet when there is no bridge (C4: contact bridges were 600 of the tangle's 641 s).
 * seen is a BITMAP over the local cube (114 KB: it stays in L2), and the BFS parent of the queue entry at position t is
 * pq[t], the parent's own queue position (written in order, never scattered); a neighbour's local mark is tested before
 * its global foreground byte.  None of this changes the order in which voxels are reached: the same hit, the same path. */
/* the walk's normal test |n . nv| >= DC_BRIDGE_NORMAL_COS (n = n8 / 127) in integers, |n8 . nv| against 127^2 cos: the float
 * expression errs by < 0.02 of an integer step, so away from the threshold the integer answer is the float one; within
 * a few steps of it the float expression itself decides */
#define BR_NCOS_I ((int)(DC_BRIDGE_NORMAL_COS * 16129.0))
static inline int br_normal_ok(const int8_t *n8, const float n[3], const int8_t *nv)
{
    int idot = n8[0] * nv[0] + n8[1] * nv[1] + n8[2] * nv[2];
    if (idot < 0) idot = -idot;
    if (idot <= BR_NCOS_I - 2) return 0;
    if (idot >= BR_NCOS_I + 3) return 1;
    float dot = fabsf((n[0] * nv[0] + n[1] * nv[1] + n[2] * nv[2]) / 127.0f);
    return !(dot < (float)DC_BRIDGE_NORMAL_COS);
}

/* Every test a walk applies to a voxel is PERMANENT within the walk (the cube, the grid, the ball, the foreground, the
 * normal; the level limit hops + togo > reach too, since hops only grows), so a voxel is tested once: its seen bit is set
 * whether it is pushed or refused. The bits are cleared at the end over the queued cells and their six neighbours (every
 * tested cell is a neighbour of a queued one). The same voxels are pushed in the same order: the same hit, the same path. */
static int bridge_walk(const DcFields *f, int D, int H, int W, size_t m, const float n[3], int side, int d, int hz, int hy, int hx,
                       uint64_t *seen, int32_t *pq, int32_t *queue, uint8_t *mark, size_t *visited, int *found_hops)
{
    size_t HW = (size_t)H * (size_t)W;
    int mz = (int)(m / HW), my = (int)((m % HW) / (size_t)W), mx = (int)(m % (size_t)W);
    const int LL = BR_L * BR_L;
    int reach = (int)(DC_BRIDGE_PATH_FACTOR * d + 0.5), r2 = reach * reach;
    const int8_t *n8 = f->nrm + 3 * m;
    (void)side;
    /* local index of (z, y, x) relative to m; the walk stays within the local cube */
#define LIDX(z, y, x) ((((z) - mz + BR_R) * BR_L + ((y) - my + BR_R)) * BR_L + ((x) - mx + BR_R))
    size_t head = 0, tail = 0;
    int c0 = LIDX(mz, my, mx);
    seen[c0 >> 6] |= 1ull << (c0 & 63); pq[tail] = -1; queue[tail++] = c0;
    long found = -1;
    static const int d6[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
    /* breadth-first by hops; the hop count is bounded by reach (the hop metric overestimates length by <= sqrt(3)) */
    size_t level_end = tail; int hops = 0;
    while (head < tail && found < 0) {
        if (head == level_end) { hops++; level_end = tail; if (hops > reach) break; }
        int32_t from = (int32_t)head;
        int c = queue[head++];
        int cz = c / LL - BR_R + mz, cy = (c % LL) / BR_L - BR_R + my, cx = c % BR_L - BR_R + mx;
        for (int q = 0; q < 6 && found < 0; q++) {
            int z = cz + d6[q][0], y = cy + d6[q][1], x = cx + d6[q][2];
            int dz = z - mz, dy = y - my, dx = x - mx;
            if (abs(dz) > BR_R || abs(dy) > BR_R || abs(dx) > BR_R) continue;    /* outside the local cube */
            int li = LIDX(z, y, x);
            uint64_t bit = 1ull << (li & 63);
            if (seen[li >> 6] & bit) continue;                 /* pushed, or refused for the rest of the walk */
            seen[li >> 6] |= bit;
            if (z < 0 || z >= D || y < 0 || y >= H || x < 0 || x >= W || dz * dz + dy * dy + dx * dx > r2) continue;
            int ez = abs(z - hz) - 1, ey = abs(y - hy) - 1, ex = abs(x - hx) - 1;
            int togo = (ez > 0 ? ez : 0) + (ey > 0 ? ey : 0) + (ex > 0 ? ex : 0);
            if (hops + togo > reach) continue;                 /* cannot reach the hit box within the level limit */
            size_t v = IDX(z, y, x, H, W);
            if (!f->fg[v]) continue;
            const int8_t *nv = f->nrm + 3 * v;
            if ((nv[0] || nv[1] || nv[2]) && !br_normal_ok(n8, n, nv)) continue;
            pq[tail] = from; queue[tail++] = li;
            if (togo == 0) { found = (long)tail - 1; *found_hops = hops + 1; }     /* |z - hz|, |y - hy|, |x - hx| all <= 1 */
        }
    }
    *visited += tail;
    {   /* clear the words of the queued cells and of their neighbours: every set bit is one of those */
        const int cells = BR_L * BR_L * BR_L, off[7] = { 0, -1, 1, -BR_L, BR_L, -LL, LL };
        for (size_t i = 0; i < tail; i++)
            for (int k = 0; k < 7; k++) { int cc = queue[i] + off[k]; if (cc >= 0 && cc < cells) seen[cc >> 6] = 0; }
    }
    if (found < 0) return 0;
    for (long t = found; t >= 0; t = pq[t]) {
        int c = queue[t];
        int cz = c / LL - BR_R + mz, cy = (c % LL) / BR_L - BR_R + my, cx = c % BR_L - BR_R + mx;
        mark[IDX(cz, cy, cx, H, W)] |= TG_BRIDGE;
    }
#undef LIDX
    return 1;
}

/* An EXACT cut for the walks that cannot succeed (on 0358 92% of the walks find nothing, each after ~2,950 voxels).
 * phi(v) = side n . (v - m) is 0 at m and at least phi(h) - |n|_1 in the whole hit box (|v - h| <= 1 per axis), and one
 * 6-step changes phi by at most mu = max |n_i|. So every path the walk can complete crosses the band |phi - l| <= mu / 2
 * of any level l with mu / 2 < l < phi(h) - |n|_1 - mu / 2, and every voxel of the path is one the walk pushes:
 * foreground, its normal passing the walk's own test, inside the grid, the ball and the local cube, and
 * L1(m, v) + togo(v) <= reach + 1 (pushed from hop L - 1: L1(m, v) <= L and (L - 1) + togo(v) <= reach). When the band
 * of the gap's middle level holds no such voxel, no path exists: the walk would end empty-handed and is skipped. Every
 * other probe walks as before (the same hit, the same path), so the marks are exactly those of walking every probe.
 * The bands are enumerated with a margin (more candidates, never fewer). Several levels are tried in one pass over the
 * lateral positions (a path crosses all of them: any empty band cuts); the lateral positions are only those whose
 * lateral part of L1(m, v) + togo(v) fits (convex per axis: an interval of db around its minimum for each da). */
#define BR_BAND_EPS 1e-4
#define BR_BAND_LEVELS 3          /* the levels tried, as shares of the gap from the column's last foreground step to the hit */
static const double br_band_frac[BR_BAND_LEVELS] = { 0.5, 0.25, 0.75 };

/* which 4^3-voxel blocks hold any foreground, one bit each (a 1280^3 window: 4 MB, against 2 GB of foreground bytes): the
 * bands lie mostly in empty gaps, so most of their voxels are refused by a bit that stays in cache. The bits of one block
 * plane start on a word boundary (zs words), so the planes are filled in parallel without sharing a word. */
typedef struct { uint64_t *w; size_t nby, nbx, zs; } BrOcc;
#define BR_OCC_SHIFT 2
static int br_occ_build(const uint8_t *fg, int D, int H, int W, BrOcc *o)
{
    const size_t B = (size_t)1 << BR_OCC_SHIFT, nbz = ((size_t)D + B - 1) / B;
    o->nby = ((size_t)H + B - 1) / B; o->nbx = ((size_t)W + B - 1) / B;
    o->zs = (o->nby * o->nbx + 63) / 64;
    o->w = (uint64_t *)calloc(nbz * o->zs ? nbz * o->zs : 1, sizeof *o->w);
    if (!o->w) return -1;
    long bz = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (bz = 0; bz < (long)nbz; bz++) {
        uint64_t *pw = o->w + (size_t)bz * o->zs;
        size_t z1 = ((size_t)bz + 1) * B < (size_t)D ? ((size_t)bz + 1) * B : (size_t)D;
        for (size_t z = (size_t)bz * B; z < z1; z++)
            for (size_t y = 0; y < (size_t)H; y++) {
                const uint8_t *row = fg + (z * (size_t)H + y) * (size_t)W;
                size_t base = (y >> BR_OCC_SHIFT) * o->nbx;
                for (size_t x = 0; x < (size_t)W; x++)
                    if (row[x]) { size_t k = base + (x >> BR_OCC_SHIFT); pw[k >> 6] |= 1ull << (k & 63); }
            }
    }
    return 0;
}
static inline int br_occ_has(const BrOcc *o, int z, int y, int x)
{
    size_t k = ((size_t)y >> BR_OCC_SHIFT) * o->nbx + ((size_t)x >> BR_OCC_SHIFT);
    return (int)((o->w[((size_t)z >> BR_OCC_SHIFT) * o->zs + (k >> 6)] >> (k & 63)) & 1u);
}

typedef struct {
    const DcFields *f; const BrOcc *occ; int H, W, dim[3], mc[3], hc[3], c, a0, a1, reach, r2; const float *n; const int8_t *n8;
} BandCtx;

/* 1 when v = m + (da, db, dc) on (a0, a1, c) is a voxel the walk could push */
static inline int band_vox(const BandCtx *b, int da, int db, int dc)
{
    if (abs(dc) > BR_R || da * da + db * db + dc * dc > b->r2) return 0;
    int v[3];
    v[b->a0] = b->mc[b->a0] + da; v[b->a1] = b->mc[b->a1] + db; v[b->c] = b->mc[b->c] + dc;
    if (v[0] < 0 || v[0] >= b->dim[0] || v[1] < 0 || v[1] >= b->dim[1] || v[2] < 0 || v[2] >= b->dim[2]) return 0;
    if (b->occ && !br_occ_has(b->occ, v[0], v[1], v[2])) return 0;          /* its block holds no foreground */
    int togo = 0;
    for (int a = 0; a < 3; a++) { int e = abs(v[a] - b->hc[a]) - 1; togo += e > 0 ? e : 0; }
    if (abs(da) + abs(db) + abs(dc) + togo > b->reach + 1) return 0;
    size_t vi = IDX(v[0], v[1], v[2], b->H, b->W);
    if (!b->f->fg[vi]) return 0;
    const int8_t *nv = b->f->nrm + 3 * vi;
    if ((nv[0] || nv[1] || nv[2]) && !br_normal_ok(b->n8, b->n, nv)) return 0;     /* the walk's own test */
    return 1;
}

/* returns 1 = some band is empty: no path can exist (skip the walk) */
static int bridge_band_cut(const DcFields *f, const BrOcc *occ, int D, int H, int W, size_t m, const float n[3], int side, double phit,
                           int d, int hz, int hy, int hx)
{
    const size_t HW = (size_t)H * (size_t)W;
    BandCtx b;
    b.f = f; b.occ = occ; b.H = H; b.W = W; b.dim[0] = D; b.dim[1] = H; b.dim[2] = W; b.n = n; b.n8 = f->nrm + 3 * m;
    b.mc[0] = (int)(m / HW); b.mc[1] = (int)((m % HW) / (size_t)W); b.mc[2] = (int)(m % (size_t)W);
    b.hc[0] = hz; b.hc[1] = hy; b.hc[2] = hx;
    b.reach = (int)(DC_BRIDGE_PATH_FACTOR * d + 0.5); b.r2 = b.reach * b.reach;
    double sn[3], an[3], phih = 0.0;
    for (int a = 0; a < 3; a++) { sn[a] = (double)side * (double)n[a]; an[a] = fabs((double)n[a]); phih += sn[a] * (double)(b.hc[a] - b.mc[a]); }
    b.c = (an[0] >= an[1] && an[0] >= an[2]) ? 0 : (an[1] >= an[2] ? 1 : 2);   /* the dominant axis */
    b.a0 = b.c == 0 ? 1 : 0; b.a1 = b.c == 2 ? 1 : 2;                           /* the two lateral axes */
    const double mu = an[b.c], half = 0.5 * mu, lmax = phih - (an[0] + an[1] + an[2]);
    if (mu <= 0.0) return 0;
    double lo[BR_BAND_LEVELS], hi[BR_BAND_LEVELS];
    unsigned live = 0;                                  /* the levels strictly inside and, so far, empty */
    for (int j = 0; j < BR_BAND_LEVELS; j++) {
        const double l = phit + br_band_frac[j] * (phih - phit);
        if (l - half <= BR_BAND_EPS || l + half >= lmax - BR_BAND_EPS) continue;
        lo[j] = l - half - BR_BAND_EPS; hi[j] = l + half + BR_BAND_EPS; live |= 1u << j;
    }
    if (!live) return 0;
    const double inv = 1.0 / sn[b.c], s0 = sn[b.a0], s1 = sn[b.a1];
    const int R = b.reach + 1 < BR_R ? b.reach + 1 : BR_R, Ha = b.hc[b.a0] - b.mc[b.a0], Hb = b.hc[b.a1] - b.mc[b.a1];
    /* L1(m, v) + togo(v) splits into one term per axis, |x| + max(|x - H| - 1, 0); the dominant axis' term is at least
     * max(|Hc| - 1, 0) wherever v lies, so the two lateral terms share what remains of reach + 1 */
    const int Hc = b.hc[b.c] - b.mc[b.c], gcmin = abs(Hc) - 1 > 0 ? abs(Hc) - 1 : 0;
    int ga[2 * BR_R + 1], gb[2 * BR_R + 1], bmin = 0;
    for (int x = -R; x <= R; x++) {
        int ta = abs(x - Ha) - 1, tb = abs(x - Hb) - 1;
        ga[x + BR_R] = abs(x) + (ta > 0 ? ta : 0); gb[x + BR_R] = abs(x) + (tb > 0 ? tb : 0);
        if (gb[x + BR_R] < gb[bmin + BR_R]) bmin = x;
    }
    /* one level at a time, the middle first: a cut needs one empty band, scanned whole; a band with a voxel stops there */
    for (int j = 0; j < BR_BAND_LEVELS; j++) {
        if (!(live & (1u << j))) continue;
        int hit = 0;
        for (int da = -R; da <= R && !hit; da++) {
            const int K = b.reach + 1 - gcmin - ga[da + BR_R];
            if (gb[bmin + BR_R] > K) continue;
            for (int pass = 0; pass < 2 && !hit; pass++) {
                const int step = pass ? -1 : 1;
                for (int db = pass ? bmin - 1 : bmin; db >= -R && db <= R && gb[db + BR_R] <= K; db += step) {
                    if (da * da + db * db > b.r2) continue;
                    const double rest = s0 * (double)da + s1 * (double)db;
                    double e0 = (lo[j] - rest) * inv, e1 = (hi[j] - rest) * inv;
                    if (e0 > e1) { double t = e0; e0 = e1; e1 = t; }
                    for (int dc = (int)ceil(e0), c1 = (int)floor(e1); dc <= c1 && !hit; dc++) hit = band_vox(&b, da, db, dc);
                    if (hit) break;
                }
            }
        }
        if (!hit) return 1;                     /* an empty band: no path can cross it */
    }
    return 0;                                   /* every level has a voxel a path could cross on: walk */
}

/* both probes of medial voxel m (along +-n): the march to the next layer, then the walk; returns the bridges found */
static int bridge_probe(const DcFields *f, const BrOcc *occ, int D, int H, int W, size_t m, uint8_t *tangled, uint64_t *seen, int32_t *pq, int32_t *queue,
                        size_t *walks, size_t *cut, size_t *visited, size_t *visited_found, uint32_t *ratio_hist, double *t_cut, double *t_walk)
{
    size_t HW = (size_t)H * (size_t)W;
    if (tangled[m] & TG_MERGED) return 0;
    const int8_t *n8 = f->nrm + 3 * m;
    if (!n8[0] && !n8[1] && !n8[2]) return 0;
    float n[3] = { n8[0] / 127.0f, n8[1] / 127.0f, n8[2] / 127.0f };
    float oz = (float)(m / HW), oy = (float)((m % HW) / (size_t)W), ox = (float)(m % (size_t)W);
    int found = 0;
    for (int side = -1; side <= 1; side += 2) {
        int gap = 0, hz = -1, hy = -1, hx = -1, d = 0, tz = (int)oz, ty = (int)oy, tx = (int)ox;
        for (int s = 1; s <= DC_BRIDGE_MAX_D_VOX; s++) {
            int z = (int)lrintf(oz + side * s * n[0]), y = (int)lrintf(oy + side * s * n[1]), x = (int)lrintf(ox + side * s * n[2]);
            if (z < 0 || z >= D || y < 0 || y >= H || x < 0 || x >= W) break;
            uint8_t fgv = f->fg[IDX(z, y, x, H, W)];
            if (!fgv) { gap = 1; continue; }
            if (gap) { hz = z; hy = y; hx = x; d = s; break; }
            tz = z; ty = y; tx = x;                  /* the column's last foreground step before the gap */
        }
        if (d < 3) continue;
        (*walks)++;
        const double phit = (double)side * ((double)n[0] * (tz - (int)oz) + (double)n[1] * (ty - (int)oy) + (double)n[2] * (tx - (int)ox));
        double tc0 = ves_clock_sec();
        int is_cut = bridge_band_cut(f, occ, D, H, W, m, n, side, phit, d, hz, hy, hx);
        double tc1 = ves_clock_sec();
        *t_cut += tc1 - tc0;
        if (is_cut) { (*cut)++; continue; }
        size_t vis = 0;
        int fh = -1;
        int ok = bridge_walk(f, D, H, W, m, n, side, d, hz, hy, hx, seen, pq, queue, tangled, &vis, &fh);
        if (ok && fh > 0) { int b = (int)(BR_RATIO_BINS * (double)fh / (DC_BRIDGE_PATH_FACTOR * d)); ratio_hist[b < BR_RATIO_BINS ? b : BR_RATIO_BINS - 1]++; }
        found += ok; *visited += vis; if (ok) *visited_found += vis;
        *t_walk += ves_clock_sec() - tc1;
    }
    return found;
}

/* the probes k = 0, inc, 2 inc, ... (< nm) in BRICK order: BR_ORDER_BLK^3-voxel bricks in raster order, k ascending inside
 * a brick. Neighbouring probes walk over the same voxels, so a run of them on one thread finds those voxels in its caches
 * (in medial order a thread's run of probes is a strip a whole window wide). The marks are ORed and the counters summed,
 * so the order changes nothing in the output. A counting sort; NULL when it cannot allocate (then medial order). */
#define BR_ORDER_BLK 16
#define BR_CHUNK 512
static int32_t *brick_order(const DcFields *f, long nm, long inc, int D, int H, int W, long *np_out)
{
    const size_t B = BR_ORDER_BLK, HW = (size_t)H * (size_t)W;
    const size_t nby = ((size_t)H + B - 1) / B, nbx = ((size_t)W + B - 1) / B, nb = (((size_t)D + B - 1) / B) * nby * nbx;
    long np = nm > 0 ? (nm + inc - 1) / inc : 0;
    *np_out = np;
    if (np <= 0 || nm >= (long)INT32_MAX) return NULL;
    uint32_t *start = (uint32_t *)calloc(nb + 1, sizeof *start);
    int32_t *order = (int32_t *)malloc((size_t)np * sizeof *order);
    if (!start || !order) { free(start); free(order); return NULL; }
    for (long k = 0; k < nm; k += inc) {
        size_t m = (size_t)f->medial[k], z = m / HW, y = (m % HW) / (size_t)W, x = m % (size_t)W;
        start[((z / B) * nby + y / B) * nbx + x / B + 1]++;
    }
    for (size_t b = 0; b < nb; b++) start[b + 1] += start[b];
    for (long k = 0; k < nm; k += inc) {
        size_t m = (size_t)f->medial[k], z = m / HW, y = (m % HW) / (size_t)W, x = m % (size_t)W;
        order[start[((z / B) * nby + y / B) * nbx + x / B]++] = (int32_t)k;
    }
    free(start);
    return order;
}

/* The probes run COARSE TO FINE (DC_BRIDGE_COARSE > 1): first every DC_BRIDGE_COARSE-th probe; then the other probes only
 * in the BR_BLK^3 blocks within DC_BRIDGE_REFINE_VOX of a coarse probe that found a bridge.  Probes never read each
 * other's marks, so when every probe that finds a bridge lies near a coarse one that does, the marks are exactly those
 * of probing everywhere (checked on real data, not assumed).  DC_BRIDGE_COARSE 1: every probe, one pass. */
#define BR_BLK 16
static size_t contact_bridges(const DcFields *f, uint8_t *tangled, int D, int H, int W, size_t *n_bridges)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    long nm = (long)f->n_medial;
    size_t found = 0, walks = 0, cut = 0, visited = 0, visited_found = 0, found_c = 0, walks_c = 0;
    double t_cut_all = 0.0, t_walk_all = 0.0;
    uint64_t ratio_all[BR_RATIO_BINS] = {0};
    const long step = (long)DC_BRIDGE_STRIDE, coarse = DC_BRIDGE_COARSE > 1 ? (long)DC_BRIDGE_COARSE : 1;
    const int nbz = (D + BR_BLK - 1) / BR_BLK, nby = (H + BR_BLK - 1) / BR_BLK, nbx = (W + BR_BLK - 1) / BR_BLK;
    size_t NB = (size_t)nbz * (size_t)nby * (size_t)nbx, HW = (size_t)H * (size_t)W;
    uint8_t *hit = coarse > 1 ? (uint8_t *)calloc(NB, 1) : NULL, *refine = coarse > 1 ? (uint8_t *)calloc(NB, 1) : NULL;
    const int use_coarse = coarse > 1 && hit && refine;
    BrOcc occ = { NULL, 0, 0, 0 };
    const BrOcc *occp = br_occ_build(f->fg, D, H, W, &occ) == 0 ? &occ : NULL;     /* NULL: every band voxel reads its byte */
    for (int pass = use_coarse ? 0 : 1; pass < 2; pass++) {
        /* pass 0: the coarse probes; pass 1: the rest (all of them without the coarse pass) */
        if (pass == 1 && use_coarse) {
            /* the refine mask: the blocks within DC_BRIDGE_REFINE_VOX (rounded up to blocks) of a coarse hit */
            const int rb = (DC_BRIDGE_REFINE_VOX + BR_BLK - 1) / BR_BLK;
            int bz = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (bz = 0; bz < nbz; bz++) for (int by = 0; by < nby; by++) for (int bx = 0; bx < nbx; bx++) {
                int on = 0;
                for (int dz = -rb; dz <= rb && !on; dz++) for (int dy = -rb; dy <= rb && !on; dy++) for (int dx = -rb; dx <= rb && !on; dx++) {
                    int z = bz + dz, y = by + dy, x = bx + dx;
                    if (z < 0 || z >= nbz || y < 0 || y >= nby || x < 0 || x >= nbx) continue;
                    on = hit[((size_t)z * (size_t)nby + (size_t)y) * (size_t)nbx + (size_t)x];
                }
                refine[((size_t)bz * (size_t)nby + (size_t)by) * (size_t)nbx + (size_t)bx] = (uint8_t)on;
            }
        }
        const long inc = (pass == 0) ? step * coarse : step;
        long np = 0, i = 0;
        int32_t *order = brick_order(f, nm, inc, D, H, W, &np);
        size_t pf = 0, pw = 0, pc = 0, pv = 0, pvf = 0;
        double tcut = 0.0, twalk = 0.0;
        uint32_t rh[BR_RATIO_BINS] = {0};
#ifdef _OPENMP
#pragma omp parallel reduction(+:pf, pw, pc, pv, pvf, tcut, twalk)
#endif
        {
            size_t cells = (size_t)BR_L * BR_L * BR_L;
            uint64_t *seen = (uint64_t *)calloc((cells + 63) / 64, sizeof(uint64_t));     /* zero; each walk clears what it marks */
            int32_t *parent = (int32_t *)malloc(cells * sizeof(int32_t)), *queue = (int32_t *)malloc(cells * sizeof(int32_t));
            uint32_t mh[BR_RATIO_BINS] = {0};
            if (seen && parent && queue) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, BR_CHUNK)
#endif
                for (i = 0; i < np; i++) {
                    const long k = order ? (long)order[i] : i * inc;
                    size_t m = (size_t)f->medial[k];
                    size_t blk = 0;
                    if (use_coarse) {
                        size_t z = m / HW, y = (m % HW) / (size_t)W, x = m % (size_t)W;
                        blk = ((z / BR_BLK) * (size_t)nby + y / BR_BLK) * (size_t)nbx + x / BR_BLK;
                        if (pass == 1 && (k % (step * coarse) == 0 || !refine[blk])) continue;   /* done in pass 0, or far from every hit */
                    }
                    int got = bridge_probe(f, occp, D, H, W, m, tangled, seen, parent, queue, &pw, &pc, &pv, &pvf, mh, &tcut, &twalk);
                    pf += (size_t)got;
                    if (got && pass == 0) hit[blk] = 1;
                }
            }
            free(seen); free(parent); free(queue);
#ifdef _OPENMP
#pragma omp critical
#endif
            for (int b = 0; b < BR_RATIO_BINS; b++) rh[b] += mh[b];
        }
        for (int b = 0; b < BR_RATIO_BINS; b++) ratio_all[b] += rh[b];
        found += pf; walks += pw; cut += pc; visited += pv; visited_found += pvf; t_cut_all += tcut; t_walk_all += twalk;
        if (pass == 0) { found_c = pf; walks_c = pw; }
        free(order);
    }
    free(hit); free(refine); free(occ.w);
    *n_bridges = found;
    fprintf(stderr, "[decouple] bridges: %zu probes from %zu medial voxels: %zu cut by the gap band, %zu walked, %zu found; voxels reached %zu "
            "(%.0f per walk; found %.0f, none %.0f)\n",
            walks, (size_t)nm, cut, walks - cut, found, visited, walks > cut ? (double)visited / (double)(walks - cut) : 0.0,
            found ? (double)visited_found / (double)found : 0.0,
            walks > cut + found ? (double)(visited - visited_found) / (double)(walks - cut - found) : 0.0);
    fprintf(stderr, "[decouple] bridges CPU s: gap bands %.1f (%.1f us per probe), walks %.1f (%.1f ns per voxel reached)\n",
            t_cut_all, walks ? 1e6 * t_cut_all / (double)walks : 0.0, t_walk_all, visited ? 1e9 * t_walk_all / (double)visited : 0.0);
    fprintf(stderr, "[decouple] bridges found by path hops / reach (eighths): %llu %llu %llu %llu %llu %llu %llu %llu\n",
            (unsigned long long)ratio_all[0], (unsigned long long)ratio_all[1], (unsigned long long)ratio_all[2], (unsigned long long)ratio_all[3],
            (unsigned long long)ratio_all[4], (unsigned long long)ratio_all[5], (unsigned long long)ratio_all[6], (unsigned long long)ratio_all[7]);
    if (use_coarse) fprintf(stderr, "[decouple] bridges coarse to fine: coarse every %ld-th probe: %zu walks, %zu found; refine within %d vox\n",
                            coarse, walks_c, found_c, DC_BRIDGE_REFINE_VOX);
    size_t marked = 0;
    marked = par_count_bits(tangled, N, TG_BRIDGE);
    return marked;
}

/* keep junction voxels supported in DC_JUNCTION_SUPPORT_SLICES consecutive slices; returns the seed list.  In parallel
 * over z planes: each plane's kept voxels in raster order, the planes in order (the serial list) */
static int junction_keep(const uint8_t *j0, int D, int H, int W, size_t i)
{
    size_t HW = (size_t)H * (size_t)W;
    int z = (int)(i / HW), y = (int)((i % HW) / (size_t)W), x = (int)(i % (size_t)W), keep = 0;
    for (int d = 0; d < 3 && !keep; d++) {
        if (!(j0[i] & (1u << d))) continue;
        int k = d == 0 ? z : d == 1 ? y : x, a = d == 0 ? y : z, b = d == 2 ? y : x;
        int m1 = junction_near(j0, d, k - 1, a, b, D, H, W), p1 = junction_near(j0, d, k + 1, a, b, D, H, W);
        int m2 = junction_near(j0, d, k - 2, a, b, D, H, W), p2 = junction_near(j0, d, k + 2, a, b, D, H, W);
        keep = (m1 && p1) || (p1 && p2) || (m1 && m2);
    }
    return keep;
}

static size_t junction_support(const uint8_t *j0, int D, int H, int W, DcVox *seeds, size_t cap)
{
    size_t HW = (size_t)H * (size_t)W;
    size_t *cnt = (size_t *)calloc((size_t)D + 1, sizeof *cnt);
    int z = 0;
    if (!cnt) return 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (z = 0; z < D; z++) {
        size_t c = 0;
        for (size_t i = (size_t)z * HW; i < (size_t)(z + 1) * HW; i++) if (j0[i] && junction_keep(j0, D, H, W, i)) c++;
        cnt[z + 1] = c;
    }
    for (z = 0; z < D; z++) cnt[z + 1] += cnt[z];
    size_t n = cnt[D];
    if (seeds && cap > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
        for (z = 0; z < D; z++) {
            size_t c = cnt[z];
            for (size_t i = (size_t)z * HW; i < (size_t)(z + 1) * HW && c < cap; i++) if (j0[i] && junction_keep(j0, D, H, W, i)) seeds[c++] = (DcVox)i;
        }
    }
    free(cnt);
    return n;
}

/* ---------------------------------------------------------------- components */

/* 6-connected components of the voxels with fg, (tangled != 0) == want_tangled and lab == 0, labelled sign * id with ids
 * first_id, first_id + 1, ... in the order of each component's FIRST voxel in raster order -- the serial scan's numbering
 * (label_bfs below) -- in parallel:
 *   1. z-slabs of LP_SLAB planes are labelled independently (a BFS that stays in the slab), with provisional labels
 *      LP_PROV + local id and each local component's first voxel (its seed: the slab is scanned in raster order);
 *   2. the local components are joined across the slab faces (union-find over all of them);
 *   3. every joined component is numbered by its smallest seed (= its first voxel in raster order);
 *   4. the provisional labels are rewritten in parallel.
 * queue: the N-voxel scratch; slab k's BFS uses the part of it at slab k's own voxels (it never holds more). */
#define LP_SLAB 16
#define LP_PROV (INT32_MIN + 1)       /* provisional labels LP_PROV + local id (local ids < 2^30): below any final label */

typedef struct { size_t *seed; size_t n, cap; } LpSlab;

static int32_t lp_find(int32_t *par, int32_t k) { while (par[k] != k) { par[k] = par[par[k]]; k = par[k]; } return k; }

typedef struct { size_t seed; int32_t root; } LpRoot;
static int lp_root_cmp(const void *a, const void *b)
{
    size_t x = ((const LpRoot *)a)->seed, y = ((const LpRoot *)b)->seed;
    return x < y ? -1 : (x > y);
}

static int32_t label_par(const uint8_t *fg, const uint8_t *tangled, uint8_t want_tangled, int D, int H, int W,
                         int32_t *lab, DcVox *queue, int32_t first_id, int sign)
{
    size_t HW = (size_t)H * (size_t)W;
    const int want = want_tangled != 0;
    int ns = (D + LP_SLAB - 1) / LP_SLAB, k = 0, failed = 0;
    LpSlab *sl = (LpSlab *)calloc((size_t)ns, sizeof *sl);
    if (!sl) return -1;
    /* 1. the slabs */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:failed)
#endif
    for (k = 0; k < ns; k++) {
        int z0 = k * LP_SLAB, z1 = z0 + LP_SLAB < D ? z0 + LP_SLAB : D;
        size_t s0 = (size_t)z0 * HW, s1 = (size_t)z1 * HW;
        DcVox *q = queue + s0;
        LpSlab *S = &sl[k];
        for (size_t s = s0; s < s1 && !failed; s++) {
            if (!fg[s] || lab[s] != 0 || ((tangled[s] != 0) != want)) continue;
            if (S->n == S->cap) {
                size_t nc = S->cap ? 2 * S->cap : 1024;
                size_t *g = (size_t *)realloc(S->seed, nc * sizeof *g);
                if (!g) { failed++; break; }
                S->seed = g; S->cap = nc;
            }
            S->seed[S->n++] = s;
            int32_t pl = LP_PROV + (int32_t)S->n;
            size_t head = 0, tail = 0;
            q[tail++] = (DcVox)s; lab[s] = pl;
            while (head < tail) {
                size_t i = (size_t)q[head++];
                size_t z = i / HW, r = i % HW, y = r / (size_t)W, x = r % (size_t)W;
                size_t nb[6]; int nn = 0;
                if (x > 0) nb[nn++] = i - 1;
                if (x + 1 < (size_t)W) nb[nn++] = i + 1;
                if (y > 0) nb[nn++] = i - (size_t)W;
                if (y + 1 < (size_t)H) nb[nn++] = i + (size_t)W;
                if (z > (size_t)z0) nb[nn++] = i - HW;
                if (z + 1 < (size_t)z1) nb[nn++] = i + HW;
                for (int qn = 0; qn < nn; qn++) {
                    size_t j = nb[qn];
                    if (!fg[j] || lab[j] != 0 || ((tangled[j] != 0) != want)) continue;
                    lab[j] = pl; q[tail++] = (DcVox)j;
                }
            }
        }
    }
    int32_t *base = (int32_t *)malloc(((size_t)ns + 1) * sizeof *base);
    size_t total = 0;
    for (k = 0; k < ns; k++) total += sl[k].n;
    if (failed || !base || total >= (size_t)INT32_MAX) {
        for (k = 0; k < ns; k++) free(sl[k].seed);
        free(sl); free(base); return -1;
    }
    base[0] = 0;
    for (k = 0; k < ns; k++) base[k + 1] = base[k] + (int32_t)sl[k].n;
    int32_t P = base[ns];
    int32_t *par = (int32_t *)malloc(((size_t)P + 1) * sizeof *par), *final_id = (int32_t *)malloc(((size_t)P + 1) * sizeof *final_id);
    LpRoot *roots = (LpRoot *)malloc(((size_t)P + 1) * sizeof *roots);
    if (!par || !final_id || !roots) {
        for (k = 0; k < ns; k++) free(sl[k].seed);
        free(sl); free(base); free(par); free(final_id); free(roots); return -1;
    }
    for (int32_t p = 0; p < P; p++) par[p] = p;
    /* 2. the slab faces: a labelled voxel on the last plane of slab k and its labelled neighbour on the first of slab k+1 */
    for (k = 0; k + 1 < ns; k++) {
        size_t a0 = (size_t)((k + 1) * LP_SLAB - 1) * HW, b0 = a0 + HW;
        for (size_t yx = 0; yx < HW; yx++) {
            int32_t la = lab[a0 + yx], lb = lab[b0 + yx];
            if (la < LP_PROV || la > LP_PROV + (1 << 30) || lb < LP_PROV || lb > LP_PROV + (1 << 30)) continue;
            if (la == LP_PROV || lb == LP_PROV) continue;
            int32_t pa = lp_find(par, base[k] + (la - LP_PROV) - 1), pb = lp_find(par, base[k + 1] + (lb - LP_PROV) - 1);
            if (pa != pb) { if (pa < pb) par[pb] = pa; else par[pa] = pb; }
        }
    }
    /* 3. each joined component by its first voxel: the smallest seed of its local parts */
    int32_t nr = 0;
    for (int32_t p = 0; p < P; p++) { final_id[p] = -1; }
    for (k = 0; k < ns; k++) {
        for (size_t c = 0; c < sl[k].n; c++) {
            int32_t p = base[k] + (int32_t)c, r = lp_find(par, p);
            size_t sd = sl[k].seed[c];
            if (final_id[r] < 0) { final_id[r] = nr; roots[nr].seed = sd; roots[nr].root = r; nr++; }
            else if (sd < roots[final_id[r]].seed) roots[final_id[r]].seed = sd;
        }
    }
    qsort(roots, (size_t)nr, sizeof *roots, lp_root_cmp);
    for (int32_t i = 0; i < nr; i++) final_id[roots[i].root] = first_id + i;
    for (int32_t p = 0; p < P; p++) final_id[p] = final_id[lp_find(par, p)];
    /* 4. the final labels */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (k = 0; k < ns; k++) {
        int z0 = k * LP_SLAB, z1 = z0 + LP_SLAB < D ? z0 + LP_SLAB : D;
        for (size_t i = (size_t)z0 * HW; i < (size_t)z1 * HW; i++) {
            int32_t l = lab[i];
            if (l <= LP_PROV || l > LP_PROV + (1 << 30)) continue;
            lab[i] = sign * final_id[base[k] + (l - LP_PROV) - 1];
        }
    }
    for (k = 0; k < ns; k++) free(sl[k].seed);
    free(sl); free(base); free(par); free(final_id); free(roots);
    return nr;
}

/* 6-connected BFS over voxels with take(i); labels from `next`; returns the count; sizes via callback-free second pass.
 * The serial reference of label_par (the selftest compares them). */
static int32_t label_bfs(const uint8_t *fg, const uint8_t *tangled, uint8_t want_tangled, int D, int H, int W,
                         int32_t *lab, DcVox *queue, int32_t first_id, int sign)
{
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    int32_t id = first_id;
    for (size_t s = 0; s < N; s++) {
        if (!fg[s] || lab[s] != 0) continue;
        if ((tangled[s] != 0) != (want_tangled != 0)) continue;
        size_t head = 0, tail = 0;
        queue[tail++] = (DcVox)s; lab[s] = sign * id;
        while (head < tail) {
            size_t i = (size_t)queue[head++];
            size_t z = i / HW, r = i % HW, y = r / (size_t)W, x = r % (size_t)W;
            size_t nb[6]; int nn = 0;
            if (x > 0) nb[nn++] = i - 1;
            if (x + 1 < (size_t)W) nb[nn++] = i + 1;
            if (y > 0) nb[nn++] = i - (size_t)W;
            if (y + 1 < (size_t)H) nb[nn++] = i + (size_t)W;
            if (z > 0) nb[nn++] = i - HW;
            if (z + 1 < (size_t)D) nb[nn++] = i + HW;
            for (int q = 0; q < nn; q++) {
                size_t j = nb[q];
                if (!fg[j] || lab[j] != 0) continue;
                if ((tangled[j] != 0) != (want_tangled != 0)) continue;
                lab[j] = sign * id; queue[tail++] = (DcVox)j;
            }
        }
        id++;
    }
    return id - first_id;
}

static void bbox_reset(int32_t b[6]) { b[0] = b[2] = b[4] = 0x7fffffff; b[1] = b[3] = b[5] = -1; }
static inline void bbox_add(int32_t b[6], int z, int y, int x)
{
    if (z < b[0]) b[0] = z; if (z > b[1]) b[1] = z;
    if (y < b[2]) b[2] = y; if (y > b[3]) b[3] = y;
    if (x < b[4]) b[4] = x; if (x > b[5]) b[5] = x;
}

static inline int cube_known(const DcWin *win, int z, int y, int x)
{
    if (!win->known_cube) return 1;
    int cz = z / DC_CUBE, cy = y / DC_CUBE, cx = x / DC_CUBE;
    return win->known_cube[((size_t)cz * (size_t)win->ncube[1] + (size_t)cy) * (size_t)win->ncube[2] + (size_t)cx] != 0;
}

/* ---------------------------------------------------------------- ports */

#define CT_SAMPLES 8
typedef struct { int32_t seg, region, n; double sc[3]; DcVox sample[CT_SAMPLES]; int n_sample; } Contact;

typedef struct { int32_t group; DcVox vox; } CPair;
static int lp_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int lp_me(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* the voxel count of every positive label 1..n (size[0..n]), in parallel: per-thread counts, summed */
static int par_label_sizes(const int32_t *lab, size_t N, int32_t n, int32_t *size)
{
    int nt = lp_threads();
    size_t stride = (size_t)n + 1;
    int32_t *part = (int32_t *)calloc((size_t)nt * stride, sizeof *part);
    if (!part) return -1;
    long NN = (long)N;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int32_t *p = part + (size_t)lp_me() * stride;
        long i = 0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (i = 0; i < NN; i++) { int32_t l = lab[i]; if (l > 0) p[l]++; }
    }
    for (int t = 0; t < nt; t++) for (size_t s = 0; s < stride; s++) size[s] += part[(size_t)t * stride + s];
    free(part);
    return 0;
}

/* the stats of every segment (label > 0) and region (label < 0): voxel counts, bounding boxes, the unknown-data flag and
 * the coordinate sums (the slots of csum: segments, then regions).  In parallel over z planes with per-thread partials;
 * the sums are integers (exact in int64 as they were in the serial double sums, < 2^53), so the centroids are the serial
 * ones bit for bit. */
typedef struct { int64_t s[3]; int32_t n, flag; int32_t bb[6]; } LpStat;

static int par_label_stats(const DcWin *win, const int32_t *lab, int D, int H, int W, int32_t n_segs, int32_t n_regions,
                           DcSegment *segs, DcRegion *regions, double *csum, int regions_only)
{
    int nt = lp_threads();
    size_t ns = (size_t)n_segs + (size_t)n_regions, HW = (size_t)H * (size_t)W;
    LpStat *part = (LpStat *)malloc((size_t)nt * (ns ? ns : 1) * sizeof *part);
    if (!part) return -1;
    for (size_t q = 0; q < (size_t)nt * ns; q++) { memset(&part[q], 0, sizeof part[q]); bbox_reset(part[q].bb); }
    int z = 0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        LpStat *P = part + (size_t)lp_me() * ns;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (z = 0; z < D; z++) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int32_t l = lab[(size_t)z * HW + (size_t)y * (size_t)W + (size_t)x];
                if (l == 0 || (regions_only && l > 0)) continue;
                LpStat *S = &P[l > 0 ? (size_t)(l - 1) : (size_t)n_segs + (size_t)(-l) - 1];
                S->s[0] += z; S->s[1] += y; S->s[2] += x; S->n++;
                bbox_add(S->bb, z, y, x);
                if (l > 0 && !S->flag && (z == 0 || y == 0 || x == 0 || z == D - 1 || y == H - 1 || x == W - 1 || !cube_known(win, z, y, x))) S->flag = 1;
            }
        }
    }
    for (size_t q = regions_only ? (size_t)n_segs : 0; q < ns; q++) {
        LpStat T; memset(&T, 0, sizeof T); bbox_reset(T.bb);
        for (int t = 0; t < nt; t++) {
            const LpStat *S = &part[(size_t)t * ns + q];
            if (!S->n) continue;
            for (int a = 0; a < 3; a++) T.s[a] += S->s[a];
            T.n += S->n; T.flag |= S->flag;
            for (int a = 0; a < 3; a++) {
                if (S->bb[2 * a] < T.bb[2 * a]) T.bb[2 * a] = S->bb[2 * a];
                if (S->bb[2 * a + 1] > T.bb[2 * a + 1]) T.bb[2 * a + 1] = S->bb[2 * a + 1];
            }
        }
        for (int a = 0; a < 3; a++) csum[3 * q + (size_t)a] = (double)T.s[a];
        if (q < (size_t)n_segs) {
            DcSegment *s = &segs[q];
            s->n_vox = T.n; memcpy(s->bbox, T.bb, sizeof T.bb); if (T.flag) s->touches_unknown = 1;
        } else {
            DcRegion *r = &regions[q - (size_t)n_segs];
            r->n_vox = T.n; memcpy(r->bbox, T.bb, sizeof T.bb);
        }
    }
    free(part);
    return 0;
}

/* the region voxels (lab < 0) bucketed by region, each region's in raster order: rv_off[r - 1] .. rv_off[r] is region r
 * (rv_off zeroed by the caller, n_regions + 2 entries); returns the malloc'd list, NULL when out of memory.  In parallel:
 * nt fixed chunks of the window count into their own rows, the rows are laid out in order inside every region, then each
 * chunk fills its places -- the serial lists. */
static DcVox *tg_bucket_regions(const int32_t *lab, size_t N, int32_t n_regions, size_t *rv_off)
{
    int nt = lp_threads(), t = 0;
    size_t stride = (size_t)n_regions + 2;
    size_t *cnt = (size_t *)calloc((size_t)nt * stride, sizeof *cnt);
    if (!cnt) return NULL;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (t = 0; t < nt; t++) {
        size_t i0 = N / (size_t)nt * (size_t)t, i1 = t == nt - 1 ? N : N / (size_t)nt * (size_t)(t + 1);
        size_t *c = cnt + (size_t)t * stride;
        for (size_t i = i0; i < i1; i++) if (lab[i] < 0) c[-lab[i]]++;
    }
    rv_off[0] = 0;
    for (int32_t r = 1; r <= n_regions; r++) {
        size_t run = rv_off[r - 1];
        for (t = 0; t < nt; t++) { size_t c = cnt[(size_t)t * stride + (size_t)r]; cnt[(size_t)t * stride + (size_t)r] = run; run += c; }
        rv_off[r] = run;
    }
    DcVox *rv = (DcVox *)malloc((rv_off[n_regions] + 1) * sizeof *rv);
    if (rv) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (t = 0; t < nt; t++) {
            size_t i0 = N / (size_t)nt * (size_t)t, i1 = t == nt - 1 ? N : N / (size_t)nt * (size_t)(t + 1);
            size_t *pos = cnt + (size_t)t * stride;
            for (size_t i = i0; i < i1; i++) if (lab[i] < 0) rv[pos[-lab[i]]++] = (DcVox)i;
        }
    }
    free(cnt);
    return rv;
}

static int cpair_cmp(const void *a, const void *b)
{
    const CPair *p = (const CPair *)a, *q = (const CPair *)b;
    if (p->group != q->group) return p->group < q->group ? -1 : 1;
    return p->vox < q->vox ? -1 : (p->vox > q->vox);
}
static int32_t uf_find(int32_t *parent, int32_t k) { while (parent[k] != k) { parent[k] = parent[parent[k]]; k = parent[k]; } return k; }

/* every contact COMPONENT, with its centroid on the SEGMENT side: the segment voxels 6-adjacent to a region, grouped by
 * (segment, region) and split into 26-connected components -- one port each.  Measured 2026-11-02 on C4: the clean segments
 * are networks (one held 34% of the foreground), so the arms of a fork are mostly ONE segment; per (segment, region) that
 * was one port and no decision at exactly the forks where the assembler's refused-stacked breaks sit.
 * stamp: uint16 [N] scratch (the EDT storage), idx: int32 [N] scratch (the shared queue); both only meaningful under the stamp. */
static size_t collect_contacts(const int32_t *lab, int D, int H, int W, Arena_T arena, DcHash *map, Contact **out,
                               uint16_t *stamp, DcVox *idx, const int8_t *nrm)
{
    /* two adjacent contact voxels join a component only when their normals agree: at a point-like touch (a blob's tip on
     * the side of a band) the region is a disc inside the band, whose contact is a RING joined to the tip's cross-section;
     * the ring and the tip differ in normal, so they become two ports (C4 regions 10015/15860/16116, 2026-11-02) */
    const int cos_split_x = (int)(cos(DC_CONTACT_SPLIT_DEG * DC_PI / 180.0) * 127.0 * 127.0);
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W, cap = 1024, n = 0;
    Contact *c = (Contact *)ARENA_ALLOC(arena, cap * sizeof *c);
    /* 1. the (group, segment voxel) pairs; a group = one (segment, region) key, numbered in the order of its first pair in
     *    raster order.  The window is scanned in parallel by z planes (each plane's (segment, region, voxel) triples in
     *    raster order); the groups are numbered in one pass over the planes in order: the serial numbering. */
    typedef struct { int32_t seg, region; DcVox vox; } LPair;
    typedef struct { LPair *p; size_t n, cap; } LPairVec;
    LPairVec *pv = (LPairVec *)calloc((size_t)D, sizeof *pv);
    if (!pv) { fprintf(stderr, "dc_tangle: out of memory collecting the contacts\n"); *out = c; return n; }
    int zp = 0, lfailed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) reduction(+:lfailed)
#endif
    for (zp = 0; zp < D; zp++) {
        LPairVec *V = &pv[zp];
        for (size_t j = (size_t)zp * HW; j < (size_t)(zp + 1) * HW && !lfailed; j++) {
            if (lab[j] <= 0) continue;
            int32_t seg = lab[j];
            size_t z = j / HW, r = j % HW, y = r / (size_t)W, x = r % (size_t)W;
            size_t nb[6]; int nn = 0;
            if (x > 0) nb[nn++] = j - 1;
            if (x + 1 < (size_t)W) nb[nn++] = j + 1;
            if (y > 0) nb[nn++] = j - (size_t)W;
            if (y + 1 < (size_t)H) nb[nn++] = j + (size_t)W;
            if (z > 0) nb[nn++] = j - HW;
            if (z + 1 < (size_t)D) nb[nn++] = j + HW;
            int32_t seen[6]; int ns = 0;
            for (int q = 0; q < nn; q++) {
                if (lab[nb[q]] >= 0) continue;
                int32_t region = -lab[nb[q]], dup = 0;
                for (int s = 0; s < ns; s++) if (seen[s] == region) dup = 1;
                if (dup) continue;
                seen[ns++] = region;
                if (V->n == V->cap) {
                    size_t nc = V->cap ? 2 * V->cap : 256;
                    LPair *g = (LPair *)realloc(V->p, nc * sizeof *g);
                    if (!g) { lfailed++; break; }
                    V->p = g; V->cap = nc;
                }
                V->p[V->n].seg = seg; V->p[V->n].region = region; V->p[V->n].vox = (DcVox)j; V->n++;
            }
        }
    }
    size_t np = 0, gcap = 256, ng = 0;
    for (zp = 0; zp < D; zp++) np += pv[zp].n;
    CPair *pairs = (CPair *)ARENA_ALLOC(arena, (np ? np : 1) * sizeof *pairs);
    int32_t *gkey = (int32_t *)ARENA_ALLOC(arena, gcap * 2 * sizeof *gkey);       /* seg, region per group */
    np = 0;
    for (zp = 0; zp < D && !lfailed; zp++) {
        for (size_t t = 0; t < pv[zp].n; t++) {
            const LPair *L = &pv[zp].p[t];
            uint64_t key = DcHash_key2((uint32_t)L->seg, (uint32_t)L->region);
            int32_t g = DcHash_get(map, key);
            if (g < 0) {
                if (ng == gcap) { int32_t *gg = (int32_t *)ARENA_ALLOC(arena, gcap * 4 * sizeof *gg); memcpy(gg, gkey, ng * 2 * sizeof *gg); gkey = gg; gcap *= 2; }
                g = (int32_t)ng;
                if (DcHash_put(map, key, g) < 0) {
                    fprintf(stderr, "dc_tangle: contact table full\n");
                    for (int zz = 0; zz < D; zz++) free(pv[zz].p);
                    free(pv); *out = c; return n;
                }
                gkey[2 * ng] = L->seg; gkey[2 * ng + 1] = L->region; ng++;
            }
            pairs[np].group = g; pairs[np].vox = L->vox; np++;
        }
    }
    for (zp = 0; zp < D; zp++) free(pv[zp].p);
    free(pv);
    if (lfailed) { fprintf(stderr, "dc_tangle: out of memory collecting the contacts\n"); *out = c; return n; }
    qsort(pairs, np, sizeof *pairs, cpair_cmp);
    /* 2. per group: the 26-connected components of its voxels (union-find under the stamp) -> one contact each */
    static const int off26[13][3] = {{0,0,1},{0,1,-1},{0,1,0},{0,1,1},{1,-1,-1},{1,-1,0},{1,-1,1},{1,0,-1},{1,0,0},{1,0,1},{1,1,-1},{1,1,0},{1,1,1}};
    size_t mmax = 1;
    for (size_t k = 0, run = 0; k < np; k++) { run = (k > 0 && pairs[k].group == pairs[k - 1].group) ? run + 1 : 1; if (run > mmax) mmax = run; }
    memset(stamp, 0, N * sizeof *stamp);        /* the EDT values it still holds would pass as stamps */
    int32_t *parent = (int32_t *)ARENA_ALLOC(arena, mmax * sizeof *parent);
    int32_t *cidx = (int32_t *)ARENA_ALLOC(arena, mmax * sizeof *cidx);
    uint16_t sv = 0;
    size_t g0 = 0;
    while (g0 < np) {
        size_t g1 = g0;
        while (g1 < np && pairs[g1].group == pairs[g0].group) g1++;
        if (++sv == 0) { memset(stamp, 0, N * sizeof *stamp); sv = 1; }
        size_t m = 0;
        for (size_t k = g0; k < g1; k++) {
            if (k > g0 && pairs[k].vox == pairs[k - 1].vox) continue;
            pairs[g0 + m].vox = pairs[k].vox; stamp[(size_t)pairs[k].vox] = sv; idx[(size_t)pairs[k].vox] = (DcVox)m; m++;
        }
        for (size_t k = 0; k < m; k++) parent[k] = (int32_t)k;
        for (size_t k = 0; k < m; k++) {
            size_t v = (size_t)pairs[g0 + k].vox, z = v / HW, r = v % HW, y = r / (size_t)W, x = r % (size_t)W;
            for (int q = 0; q < 13; q++) {
                int zz = (int)z + off26[q][0], yy = (int)y + off26[q][1], xx = (int)x + off26[q][2];
                if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                size_t u = IDX(zz, yy, xx, H, W);
                if (stamp[u] != sv) continue;
                if (nrm) {
                    const int8_t *na = nrm + 3 * v, *nb2 = nrm + 3 * u;
                    int dot = na[0] * nb2[0] + na[1] * nb2[1] + na[2] * nb2[2];
                    int has = (na[0] || na[1] || na[2]) && (nb2[0] || nb2[1] || nb2[2]);
                    if (has && (dot < 0 ? -dot : dot) < cos_split_x) continue;
                }
                int32_t ra = uf_find(parent, (int32_t)k), rb = uf_find(parent, (int32_t)idx[u]);
                if (ra != rb) parent[ra] = rb;
            }
        }
        for (size_t k = 0; k < m; k++) cidx[k] = -1;
        int32_t seg = gkey[2 * pairs[g0].group], region = gkey[2 * pairs[g0].group + 1];
        for (size_t k = 0; k < m; k++) {
            int32_t rt = uf_find(parent, (int32_t)k);
            if (cidx[rt] < 0) {
                if (n == cap) { Contact *g = (Contact *)ARENA_ALLOC(arena, cap * 2 * sizeof *g); memcpy(g, c, n * sizeof *g); c = g; cap *= 2; }
                cidx[rt] = (int32_t)n;
                c[n].seg = seg; c[n].region = region; c[n].n = 0; c[n].sc[0] = c[n].sc[1] = c[n].sc[2] = 0.0; c[n].n_sample = 0;
                n++;
            }
            Contact *ct = &c[cidx[rt]];
            size_t j = (size_t)pairs[g0 + k].vox, jz = j / HW, jr = j % HW, jy = jr / (size_t)W, jx = jr % (size_t)W;
            if (ct->n_sample < CT_SAMPLES && (ct->n % 61) == 0) ct->sample[ct->n_sample++] = (DcVox)j;
            ct->n++; ct->sc[0] += (double)jz; ct->sc[1] += (double)jy; ct->sc[2] += (double)jx;
        }
        g0 = g1;
    }
    *out = c;
    return n;
}

static float reach_of(const int32_t *sb, const int32_t *rb)
{
    float r = 0.0f;
    for (int a = 0; a < 3; a++) {
        float hi = (float)(sb[2 * a + 1] - rb[2 * a + 1]), lo = (float)(rb[2 * a] - sb[2 * a]);
        if (hi > r) r = hi;
        if (lo > r) r = lo;
    }
    return r;
}

/* ---------------------------------------------------------------- ports: the branches around a region
 *
 * The PORTS of a region are the branches of the sheet around it, counted on a shell (the standard junction count).
 * A breadth-first walk from the region's voxels into the segment voxels (6-connected, hop depth 1 .. DMAX); the
 * voxels at depth DC_PORT_SHELL_IN_VOX .. DC_PORT_SHELL_OUT_VOX fall into 26-connected pieces of one segment each:
 * the branches.  Every other walked voxel takes the branch of a 6-neighbour one hop further out (inward, down to the
 * contact voxels at depth 1) or one hop nearer (outward, to DMAX), the lowest branch id on a tie.  One port per branch
 * that keeps contact voxels: contact centroid and seed (the contact voxel nearest the centroid), normal (sign-aligned
 * mean over the branch's voxels out to the shell), outward tangent (contact centroid -> shell centroid, its normal part
 * removed), thickness, reach (the deepest hop of the branch), cut_by_unknown (the branch meets the window border or an
 * unknown cube within DMAX).  Measured 2026-11-02 on C4: contacts per (segment, region), and per 26-connected contact
 * component, gave the fork of one networked segment ONE port -- the arms' contact voxels touch around a small region,
 * and parallel arms share a normal -- so no decision was possible exactly where 68% of the assembler's refused-stacked
 * breaks sit. */
typedef struct { DcVox *vox; uint8_t *dep; int32_t *par; int32_t *br; size_t n, cap; } Shell;

static int shell_push(Shell *s, size_t v, uint8_t d)
{
    if (s->n == s->cap) {
        size_t nc = s->cap ? 2 * s->cap : 4096;
        DcVox *a = (DcVox *)realloc(s->vox, nc * sizeof *a);
        if (!a) return -1;
        s->vox = a;
        uint8_t *b = (uint8_t *)realloc(s->dep, nc);
        if (!b) return -1;
        s->dep = b;
        int32_t *c = (int32_t *)realloc(s->par, nc * sizeof *c);
        if (!c) return -1;
        s->par = c;
        int32_t *e = (int32_t *)realloc(s->br, nc * sizeof *e);
        if (!e) return -1;
        s->br = e;
        s->cap = nc;
    }
    s->vox[s->n] = (DcVox)v; s->dep[s->n] = d; s->par[s->n] = -1; s->br[s->n] = -1; s->n++;
    return 0;
}

static int32_t shell_find(int32_t *par, int32_t k) { while (par[k] != k) { par[k] = par[par[k]]; k = par[k]; } return k; }

static int nb6_of(size_t v, int D, int H, int W, size_t *nb)
{
    size_t HW = (size_t)H * (size_t)W, z = v / HW, r = v % HW, y = r / (size_t)W, x = r % (size_t)W;
    int n = 0;
    if (x > 0) nb[n++] = v - 1;
    if (x + 1 < (size_t)W) nb[n++] = v + 1;
    if (y > 0) nb[n++] = v - (size_t)W;
    if (y + 1 < (size_t)H) nb[n++] = v + (size_t)W;
    if (z > 0) nb[n++] = v - HW;
    if (z + 1 < (size_t)D) nb[n++] = v + HW;
    return n;
}

typedef struct { int32_t seg; size_t n_contact, n_shell, n_norm, n_thick; double cs[3], ss[3], ns[3], ts; int maxdep, cut; size_t c0; } Branch;

/* the ports of every region into out->ports (sorted by region), out->port_contact / port_contact0; regions' port0 /
 * n_ports.  stamp: uint16 [N] scratch (zeroed here); idx: [N] scratch, meaningful under the stamp.  -1: out of memory. */
static int shell_ports(Arena_T arena, const DcWin *win, const DcFields *f, DcTangle *out, uint16_t *stamp, DcVox *idx)
{
    const int D = win->D, H = win->H, W = win->W;
    const size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    const int SHELL_IN = DC_PORT_SHELL_IN_VOX, SHELL_OUT = DC_PORT_SHELL_OUT_VOX;
    const int DMAX = DC_PORT_MIN_REACH_VOX > SHELL_OUT ? DC_PORT_MIN_REACH_VOX : SHELL_OUT;
    const int32_t *lab = out->lab;
    const int32_t n_regions = out->n_regions;
    static const int o26[13][3] = {{0,0,1},{0,1,-1},{0,1,0},{0,1,1},{1,-1,-1},{1,-1,0},{1,-1,1},{1,0,-1},{1,0,0},{1,0,1},{1,1,-1},{1,1,0},{1,1,1}};
    int failed = 0;
    /* region voxels bucketed by region, each region's in raster order (scratch: malloc, released below) */
    size_t *rv_off = (size_t *)calloc((size_t)n_regions + 2, sizeof(size_t));
    if (!rv_off) return -1;
    DcVox *rvox = tg_bucket_regions(lab, N, n_regions, rv_off);
    size_t *rfill = (size_t *)calloc((size_t)n_regions + 2, sizeof(size_t));
    size_t pcap = 1024, np = 0, ccap = 4096, nc = 0, bcap = 64;
    DcPort *ports = (DcPort *)malloc(pcap * sizeof *ports);
    size_t *pc0 = (size_t *)malloc((pcap + 1) * sizeof *pc0);
    DcVox *cvox = (DcVox *)malloc(ccap * sizeof *cvox);
    Branch *brs = (Branch *)malloc(bcap * sizeof *brs);
    Shell s; memset(&s, 0, sizeof s);
    if (!rvox || !rfill || !ports || !pc0 || !cvox || !brs) failed = 1;
    memset(stamp, 0, N * sizeof *stamp);
    uint16_t sv = 0;
    for (int32_t r = 1; r <= n_regions && !failed; r++) {
        DcRegion *R = &out->regions[r - 1];
        R->port0 = (int32_t)np; R->n_ports = 0;
        if (++sv == 0) { memset(stamp, 0, N * sizeof *stamp); sv = 1; }
        s.n = 0;
        size_t nb[6];
        /* depth 1: the segment voxels 6-adjacent to the region */
        for (size_t k = rv_off[r - 1]; k < rv_off[r] && !failed; k++) {
            int nn = nb6_of((size_t)rvox[k], D, H, W, nb);
            for (int q = 0; q < nn; q++) {
                size_t u = nb[q];
                if (lab[u] <= 0 || stamp[u] == sv) continue;
                stamp[u] = sv; idx[u] = (DcVox)s.n;
                if (shell_push(&s, u, 1)) { failed = 1; break; }
            }
        }
        /* the walk out to DMAX hops through the segment */
        for (size_t k = 0; k < s.n && !failed; k++) {
            if (s.dep[k] >= DMAX) continue;
            size_t v = (size_t)s.vox[k];
            int nn = nb6_of(v, D, H, W, nb);
            for (int q = 0; q < nn; q++) {
                size_t u = nb[q];
                if (lab[u] != lab[v] || stamp[u] == sv) continue;
                stamp[u] = sv; idx[u] = (DcVox)s.n;
                if (shell_push(&s, u, (uint8_t)(s.dep[k] + 1))) { failed = 1; break; }
            }
        }
        if (failed) break;
        /* the branches: 26-connected pieces (of one segment) of the shell voxels */
        for (size_t k = 0; k < s.n; k++) if (s.dep[k] >= SHELL_IN && s.dep[k] <= SHELL_OUT) s.par[k] = (int32_t)k;
        for (size_t k = 0; k < s.n; k++) {
            if (s.dep[k] < SHELL_IN || s.dep[k] > SHELL_OUT) continue;
            size_t v = (size_t)s.vox[k], z = v / HW, rr = v % HW, y = rr / (size_t)W, x = rr % (size_t)W;
            for (int q = 0; q < 13; q++) {
                int zz = (int)z + o26[q][0], yy = (int)y + o26[q][1], xx = (int)x + o26[q][2];
                if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                size_t u = IDX(zz, yy, xx, H, W);
                if (stamp[u] != sv || lab[u] != lab[v]) continue;
                size_t j = (size_t)idx[u];
                if (s.dep[j] < SHELL_IN || s.dep[j] > SHELL_OUT) continue;
                int32_t a = shell_find(s.par, (int32_t)k), b = shell_find(s.par, (int32_t)j);
                if (a != b) { if (a < b) s.par[b] = a; else s.par[a] = b; }
            }
        }
        int32_t n_br = 0;
        for (size_t k = 0; k < s.n; k++) {
            if (s.dep[k] < SHELL_IN || s.dep[k] > SHELL_OUT) continue;
            int32_t root = shell_find(s.par, (int32_t)k);
            if (s.br[root] < 0) s.br[root] = n_br++;
            s.br[k] = s.br[root];
        }
        /* outward (BFS order: depth never decreases) and inward (reverse order) the branch of a neighbour one hop over */
        for (size_t k = 0; k < s.n; k++) {
            if (s.dep[k] <= SHELL_OUT) continue;
            int nn = nb6_of((size_t)s.vox[k], D, H, W, nb); int32_t best = -1;
            for (int q = 0; q < nn; q++) {
                if (stamp[nb[q]] != sv) continue;
                size_t j = (size_t)idx[nb[q]];
                if (s.dep[j] + 1 == s.dep[k] && s.br[j] >= 0 && (best < 0 || s.br[j] < best)) best = s.br[j];
            }
            s.br[k] = best;
        }
        for (size_t k = s.n; k-- > 0; ) {
            if (s.dep[k] >= SHELL_IN) continue;
            int nn = nb6_of((size_t)s.vox[k], D, H, W, nb); int32_t best = -1;
            for (int q = 0; q < nn; q++) {
                if (stamp[nb[q]] != sv) continue;
                size_t j = (size_t)idx[nb[q]];
                if (s.dep[j] == s.dep[k] + 1 && s.br[j] >= 0 && (best < 0 || s.br[j] < best)) best = s.br[j];
            }
            s.br[k] = best;
        }
        /* per branch: contact, shell, normal, thickness, reach, cut */
        if ((size_t)n_br > bcap) {
            Branch *g = (Branch *)realloc(brs, (size_t)n_br * 2 * sizeof *g);
            if (!g) { failed = 1; break; }
            brs = g; bcap = (size_t)n_br * 2;
        }
        memset(brs, 0, (size_t)n_br * sizeof *brs);
        for (size_t k = 0; k < s.n; k++) {
            int32_t b = s.br[k];
            if (b < 0) continue;
            Branch *B = &brs[b];
            size_t v = (size_t)s.vox[k];
            int z = (int)(v / HW), y = (int)((v % HW) / (size_t)W), x = (int)(v % (size_t)W);
            B->seg = lab[v];
            if (s.dep[k] > B->maxdep) B->maxdep = s.dep[k];
            if (z == 0 || y == 0 || x == 0 || z == D - 1 || y == H - 1 || x == W - 1 || !cube_known(win, z, y, x)) B->cut = 1;
            if (s.dep[k] == 1) { B->n_contact++; B->cs[0] += z; B->cs[1] += y; B->cs[2] += x; }
            if (s.dep[k] >= SHELL_IN && s.dep[k] <= SHELL_OUT) { B->n_shell++; B->ss[0] += z; B->ss[1] += y; B->ss[2] += x; }
            if (s.dep[k] <= SHELL_OUT) {
                const int8_t *nv = f->nrm + 3 * v;
                if (nv[0] || nv[1] || nv[2]) {
                    double dot = nv[0] * B->ns[0] + nv[1] * B->ns[1] + nv[2] * B->ns[2];
                    double sg = (B->n_norm == 0 || dot >= 0.0) ? 1.0 : -1.0;
                    B->ns[0] += sg * nv[0]; B->ns[1] += sg * nv[1]; B->ns[2] += sg * nv[2]; B->n_norm++;
                }
                B->ts += f->thick[v] / 8.0; B->n_thick++;
            }
        }
        /* the contact voxels of every branch, in walk order */
        size_t need = 0;
        for (int32_t b = 0; b < n_br; b++) { brs[b].c0 = nc + need; need += brs[b].n_contact; }
        if (nc + need > ccap) {
            size_t ncap = (nc + need) * 2;
            DcVox *g = (DcVox *)realloc(cvox, ncap * sizeof *g);
            if (!g) { failed = 1; break; }
            cvox = g; ccap = ncap;
        }
        {
            size_t *put = (size_t *)malloc(((size_t)n_br + 1) * sizeof *put);
            if (!put) { failed = 1; break; }
            for (int32_t b = 0; b < n_br; b++) put[b] = brs[b].c0;
            for (size_t k = 0; k < s.n; k++) if (s.dep[k] == 1 && s.br[k] >= 0) cvox[put[s.br[k]]++] = s.vox[k];
            free(put);
        }
        nc += need;
        /* one port per branch with contact voxels */
        for (int32_t b = 0; b < n_br; b++) {
            const Branch *B = &brs[b];
            if (B->n_contact == 0) continue;
            if (np + 1 >= pcap) {
                size_t ncap = pcap * 2;
                DcPort *g = (DcPort *)realloc(ports, ncap * sizeof *g);
                if (!g) { failed = 1; break; }
                ports = g;
                size_t *g2 = (size_t *)realloc(pc0, (ncap + 1) * sizeof *g2);
                if (!g2) { failed = 1; break; }
                pc0 = g2; pcap = ncap;
            }
            DcPort *p = &ports[np];
            memset(p, 0, sizeof *p);
            p->seg = B->seg; p->region = r; p->n_contact = (int32_t)B->n_contact;
            for (int a = 0; a < 3; a++) p->c[a] = (float)(B->cs[a] / (double)B->n_contact);
            float bestd = 1e30f;
            p->seed_vox = cvox[B->c0];
            for (size_t c = B->c0; c < B->c0 + B->n_contact; c++) {
                size_t v = (size_t)cvox[c];
                float dz = (float)(v / HW) - p->c[0], dy = (float)((v % HW) / (size_t)W) - p->c[1], dx = (float)(v % (size_t)W) - p->c[2];
                float d = dz * dz + dy * dy + dx * dx;
                if (d < bestd) { bestd = d; p->seed_vox = cvox[c]; }
            }
            double nl = sqrt(B->ns[0] * B->ns[0] + B->ns[1] * B->ns[1] + B->ns[2] * B->ns[2]);
            if (B->n_norm == 0 || nl < 1e-9) { p->oblique = 1; }
            else for (int a = 0; a < 3; a++) p->n[a] = (float)(B->ns[a] / nl);
            if (B->n_shell > 0) {
                double t[3], tn = 0.0, tl;
                for (int a = 0; a < 3; a++) t[a] = B->ss[a] / (double)B->n_shell - p->c[a];
                for (int a = 0; a < 3; a++) tn += t[a] * p->n[a];
                for (int a = 0; a < 3; a++) t[a] -= tn * p->n[a];
                tl = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
                if (tl > 1e-6) for (int a = 0; a < 3; a++) p->t[a] = (float)(t[a] / tl);
            }
            p->thick = B->n_thick ? (float)(B->ts / (double)B->n_thick) : out->t_med;
            p->reach = (float)B->maxdep;
            p->cut_by_unknown = (uint8_t)B->cut;
            p->valid = (uint8_t)(p->n_contact >= DC_PORT_MIN_CONTACT && B->maxdep >= DC_PORT_MIN_REACH_VOX);
            pc0[np] = B->c0;
            np++;
        }
        if (failed) break;
        size_t mine = np - (size_t)R->port0;
        R->n_ports = (int16_t)(mine > 32767 ? 32767 : mine);
    }
    if (!failed) {
        out->ports = (DcPort *)ARENA_ALLOC(arena, (np ? np : 1) * sizeof *out->ports);
        if (np) memcpy(out->ports, ports, np * sizeof *ports);
        out->n_ports = (int32_t)np;
        out->port_contact = (DcVox *)ARENA_ALLOC(arena, (nc ? nc : 1) * sizeof *out->port_contact);
        if (nc) memcpy(out->port_contact, cvox, nc * sizeof *cvox);
        out->port_contact0 = (size_t *)ARENA_ALLOC(arena, (np + 1) * sizeof *out->port_contact0);
        for (size_t k = 0; k < np; k++) out->port_contact0[k] = pc0[k];
        out->port_contact0[np] = nc;
    }
    free(rv_off); free(rvox); free(rfill); free(ports); free(pc0); free(cvox); free(brs);
    free(s.vox); free(s.dep); free(s.par); free(s.br);
    return failed ? -1 : 0;
}

/* ---------------------------------------------------------------- sides and ranks */

typedef struct { float theta; int32_t port; } Az;
static int az_cmp(const void *a, const void *b) { float x = ((const Az *)a)->theta, y = ((const Az *)b)->theta; return x < y ? -1 : x > y; }
typedef struct { float s; int32_t port; } Sv;
static int sv_cmp(const void *a, const void *b) { float x = ((const Sv *)a)->s, y = ((const Sv *)b)->s; return x < y ? -1 : x > y; }

static void region_sides(DcRegion *r, DcPort *ports, Arena_T scratch)
{
    Arena_Mark mark = Arena_save(scratch);
    DcPort *p = ports + r->port0;
    int n = r->n_ports;
    /* gauge normal: the largest valid port first, the others sign-aligned to the running sum */
    double sn[3] = {0, 0, 0};
    int best = -1;
    for (int i = 0; i < n; i++) if (p[i].valid && !(p[i].n[0] == 0.0f && p[i].n[1] == 0.0f && p[i].n[2] == 0.0f) && (best < 0 || p[i].n_contact > p[best].n_contact)) best = i;
    if (best >= 0) {
        sn[0] = p[best].n[0]; sn[1] = p[best].n[1]; sn[2] = p[best].n[2];
        const double cos_in = cos(DC_OBLIQUE_DEG * DC_PI / 180.0);
        for (int i = 0; i < n; i++) {
            if (i == best || !p[i].valid) continue;
            double dot = p[i].n[0] * sn[0] + p[i].n[1] * sn[1] + p[i].n[2] * sn[2];
            double len = sqrt(sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2]);
            if (len > 1e-9 && fabs(dot) / len < cos_in) continue;       /* an oblique port (a wall between layers) must not tilt the gauge */
            double sg = dot >= 0.0 ? 1.0 : -1.0;
            sn[0] += sg * p[i].n[0]; sn[1] += sg * p[i].n[1]; sn[2] += sg * p[i].n[2];
        }
    }
    double nl = sqrt(sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2]);
    if (nl < 1e-9) { r->n[0] = 1.0f; r->n[1] = r->n[2] = 0.0f; }
    else { r->n[0] = (float)(sn[0] / nl); r->n[1] = (float)(sn[1] / nl); r->n[2] = (float)(sn[2] / nl); }
    const float cos_obl = (float)cos(DC_OBLIQUE_DEG * DC_PI / 180.0);
    for (int i = 0; i < n; i++) {
        float dot = p[i].n[0] * r->n[0] + p[i].n[1] * r->n[1] + p[i].n[2] * r->n[2];
        if (dot < 0.0f) { p[i].n[0] = -p[i].n[0]; p[i].n[1] = -p[i].n[1]; p[i].n[2] = -p[i].n[2]; dot = -dot; }
        p[i].oblique = (uint8_t)(dot < cos_obl);
        p[i].s = (p[i].c[0] - r->c[0]) * r->n[0] + (p[i].c[1] - r->c[1]) * r->n[1] + (p[i].c[2] - r->c[2]) * r->n[2];
        p[i].side = -1; p[i].rank = -1;
    }
    float u[3], v[3];
    PCA_orthonormal_basis(r->n, u, v);
    Az *az = (Az *)ARENA_ALLOC(scratch, (size_t)(n ? n : 1) * sizeof *az);
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (!p[i].valid) continue;
        float dz = p[i].c[0] - r->c[0], dy = p[i].c[1] - r->c[1], dx = p[i].c[2] - r->c[2];
        float pu = dz * u[0] + dy * u[1] + dx * u[2], pv = dz * v[0] + dy * v[1] + dx * v[2];
        az[m].theta = (float)atan2((double)pv, (double)pu); az[m].port = i; m++;
    }
    r->n_sides = 0;
    if (m == 0) { Arena_restore(scratch, mark); return; }
    qsort(az, (size_t)m, sizeof *az, az_cmp);
    /* the largest circular gap starts the first side */
    const float gap_rad = (float)(DC_SIDE_GAP_DEG * DC_PI / 180.0);
    int start = 0; float biggest = -1.0f;
    for (int i = 0; i < m; i++) {
        float g = (i + 1 < m) ? az[i + 1].theta - az[i].theta : az[0].theta + (float)(2.0 * DC_PI) - az[i].theta;
        if (g > biggest) { biggest = g; start = (i + 1) % m; }
    }
    int side = 0;
    for (int k = 0; k < m; k++) {
        int i = (start + k) % m, prev = (start + k - 1 + m) % m;
        if (k > 0) {
            float g = az[i].theta - az[prev].theta;
            if (g < 0.0f) g += (float)(2.0 * DC_PI);
            if (g > gap_rad) side++;
        }
        p[az[i].port].side = (int16_t)side;
    }
    r->n_sides = (int16_t)(side + 1);
    /* ranks by s within each side */
    Sv *sv = (Sv *)ARENA_ALLOC(scratch, (size_t)m * sizeof *sv);
    for (int sd = 0; sd < r->n_sides; sd++) {
        int c = 0;
        for (int i = 0; i < n; i++) if (p[i].side == sd) { sv[c].s = p[i].s; sv[c].port = i; c++; }
        qsort(sv, (size_t)c, sizeof *sv, sv_cmp);
        for (int k = 0; k < c; k++) p[sv[k].port].rank = (int16_t)k;
    }
    Arena_restore(scratch, mark);
}

/* ---------------------------------------------------------------- run */

int DcTangle_run(Arena_T arena, const DcWin *win, const DcFields *f, DcTangle *out)
{
    assert(arena && win && f && out);
    const int D = win->D, H = win->H, W = win->W;
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    memset(out, 0, sizeof *out);
    out->t_med = f->t_med;
    float t_med = f->t_med > 1.0f ? f->t_med : 1.0f;
    out->tangled = (uint8_t *)ARENA_CALLOC(arena, N, 1);
    out->lab = (int32_t *)ARENA_CALLOC(arena, N, sizeof(int32_t));
    DcVox *queue = f->scratch;          /* the shared N-voxel scratch (dc_fields): queues of this stage only */
    out->n_fg = par_count_bits(f->fg, N, 0xffu);

    double tsec[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, csec[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    DcClock tclk; DcClock_start(&tclk);
    /* 1. MERGED: every foreground voxel whose band (the thickness propagated from its nearest medial voxel) is
     *    thicker than DC_MERGE_RATIO x t_med -- the edges of a merged band included, so a thin band passing
     *    along the merged one is cut from it everywhere. */
    {
        int thr = (int)(DC_MERGE_RATIO * t_med * 8.0);      /* thick is stored x8 */
        long ii = 0, NN = (long)N;
        size_t nm = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:nm)
#endif
        for (ii = 0; ii < NN; ii++) if (f->fg[ii] && (int)f->thick[ii] > thr) { out->tangled[ii] |= TG_MERGED; nm++; }
        out->n_merged += nm;
    }
    DcClock_lap(&tclk, &tsec[0], &csec[0]);
    /* 2. JUNCTION: forks and crossings, dilated -- method 1: clusters of non-planar medial voxels;
     *    method 0: 2-D skeleton junctions in three directions with slice support */
    {
        Arena_Mark jmark = Arena_save(arena);      /* j0, the seeds and offsets are this block's: released at its end (N bytes) */
        uint8_t *j0 = (uint8_t *)ARENA_CALLOC(arena, N, 1);
        size_t ns = 0;
        DcVox *seeds = NULL;
#if DC_JUNCTION_METHOD == 1
        {
            Off *coff = NULL;
            size_t n_coff = ball_offsets(arena, DC_JUNCTION_CLUSTER_RADIUS, &coff);
            ns = junction_seeds_planarity(f, out->tangled, D, H, W, j0, coff, n_coff, NULL, 0);
            seeds = (DcVox *)ARENA_ALLOC(arena, (ns ? ns : 1) * sizeof *seeds);
            memset(j0, 0, N);
            ns = junction_seeds_planarity(f, out->tangled, D, H, W, j0, coff, n_coff, seeds, ns);
        }
#else
        {
            junction_seeds(f, out->tangled, D, H, W, j0);
            ns = junction_support(j0, D, H, W, NULL, 0);
            seeds = (DcVox *)ARENA_ALLOC(arena, (ns ? ns : 1) * sizeof *seeds);
            ns = junction_support(j0, D, H, W, seeds, ns);
        }
#endif
        out->n_junction_seeds = ns;
        DcClock_lap(&tclk, &tsec[1], &csec[1]);
        /* contact bridges between layers, marked on the shortest paths; their voxels join the seeds */
        size_t n_bridge_vox = contact_bridges(f, out->tangled, D, H, W, &out->n_bridges);
        out->n_bridge_vox = n_bridge_vox;
        DcClock_lap(&tclk, &tsec[2], &csec[2]);
        DcVox *all = (DcVox *)ARENA_ALLOC(arena, (ns + n_bridge_vox + 1) * sizeof(DcVox));
        size_t na = 0;
        for (size_t q = 0; q < ns; q++) all[na++] = seeds[q];
        na += par_collect_bits(out->tangled, N, TG_BRIDGE, all + na);
        Off *off = NULL;
        size_t n_off = ball_offsets(arena, (int)lrint(t_med / 2.0) + DC_JUNCTION_DILATE_EXTRA, &off);
        dilate_seeds(f->fg, D, H, W, all, na, off, n_off, out->tangled, TG_JUNCTION);
        out->n_junction_vox += par_count_bits(out->tangled, N, TG_JUNCTION);
        Arena_restore(arena, jmark);
    }
    DcClock_lap(&tclk, &tsec[3], &csec[3]);
    /* 3. collar */
    {
        size_t nt = 0;
        nt = par_count_bits(out->tangled, N, TG_MERGED | TG_JUNCTION);
        DcVox *tv = (DcVox *)ARENA_ALLOC(arena, (nt ? nt : 1) * sizeof *tv);
        nt = 0;
        nt = par_collect_bits(out->tangled, N, TG_MERGED | TG_JUNCTION, tv);
        Off *off = NULL;
        size_t n_off = ball_offsets(arena, DC_TANGLE_DILATE_VOX, &off);
        dilate_seeds(f->fg, D, H, W, tv, nt, off, n_off, out->tangled, TG_COLLAR);
        long ii = 0, NN = (long)N;
        size_t ncl = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:ncl)
#endif
        for (ii = 0; ii < NN; ii++) if ((out->tangled[ii] & TG_COLLAR) && !(out->tangled[ii] & (TG_MERGED | TG_JUNCTION))) ncl++;
        out->n_collar += ncl;
    }
    DcClock_lap(&tclk, &tsec[4], &csec[4]);
    /* 4. clean segments, tiny ones returned; regions */
    int32_t n_segs = label_par(f->fg, out->tangled, 0, D, H, W, out->lab, queue, 1, +1);
    if (n_segs < 0) { fprintf(stderr, "dc_tangle: out of memory labelling the segments\n"); return -1; }
    {
        int32_t *size = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
        if (par_label_sizes(out->lab, N, n_segs, size)) { fprintf(stderr, "dc_tangle: out of memory sizing the segments\n"); return -1; }
        /* compact segment ids; the tiny ones go back to the tangled set */
        int32_t *remap = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
        int32_t k = 0;
        for (int32_t s = 1; s <= n_segs; s++) remap[s] = size[s] >= DC_SEG_MIN_VOX ? ++k : 0;
        long ii = 0, NN = (long)N;
        size_t tiny = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:tiny)
#endif
        for (ii = 0; ii < NN; ii++) {
            int32_t l = out->lab[ii];
            if (l <= 0) continue;
            if (size[l] < DC_SEG_MIN_VOX) { out->lab[ii] = 0; out->tangled[ii] |= TG_COLLAR; tiny++; }
            else out->lab[ii] = remap[l];
        }
        out->n_tiny_returned += tiny;
        n_segs = k;
    }
    int32_t n_regions = label_par(f->fg, out->tangled, 1, D, H, W, out->lab, queue, 1, -1);
    if (n_regions < 0) { fprintf(stderr, "dc_tangle: out of memory labelling the regions\n"); return -1; }
    out->n_segs = n_segs; out->n_regions = n_regions;
    out->segs = (DcSegment *)ARENA_CALLOC(arena, (size_t)(n_segs ? n_segs : 1), sizeof(DcSegment));
    out->regions = (DcRegion *)ARENA_CALLOC(arena, (size_t)(n_regions ? n_regions : 1), sizeof(DcRegion));

    /* 5. stats */
    double *csum = (double *)ARENA_CALLOC(arena, 3 * (size_t)(n_segs + n_regions + 1), sizeof(double));
    for (int32_t s = 0; s < n_segs; s++) { out->segs[s].id = s + 1; bbox_reset(out->segs[s].bbox); }
    for (int32_t r = 0; r < n_regions; r++) { out->regions[r].id = r + 1; bbox_reset(out->regions[r].bbox); }
    if (par_label_stats(win, out->lab, D, H, W, n_segs, n_regions, out->segs, out->regions, csum, 0)) {
        fprintf(stderr, "dc_tangle: out of memory in the segment stats\n"); return -1;
    }
    for (int32_t s = 0; s < n_segs; s++) for (int a = 0; a < 3; a++) out->segs[s].c[a] = (float)(csum[3 * s + a] / out->segs[s].n_vox);
    for (int32_t r = 0; r < n_regions; r++) for (int a = 0; a < 3; a++) out->regions[r].c[a] = (float)(csum[3 * (n_segs + r) + a] / out->regions[r].n_vox);

    DcClock_lap(&tclk, &tsec[5], &csec[5]);
    /* 6. ports, pass 1: skins */
    {
        Arena_Mark mark = Arena_save(arena);
        DcHash map; DcHash_init(arena, &map, (size_t)n_segs * 4 + 64);
        Contact *con = NULL;
        size_t nc = collect_contacts(out->lab, D, H, W, arena, &map, &con, (uint16_t *)f->d2, queue, f->nrm);
        float *max_reach = (float *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(float));
        int32_t *best_region = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
        int32_t *best_n = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
        for (size_t k = 0; k < nc; k++) {
            float rc = reach_of(out->segs[con[k].seg - 1].bbox, out->regions[con[k].region - 1].bbox);
            if (rc > max_reach[con[k].seg]) max_reach[con[k].seg] = rc;
            if (con[k].n > best_n[con[k].seg]) { best_n[con[k].seg] = con[k].n; best_region[con[k].seg] = con[k].region; }
        }
        int32_t *skin_to = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
        for (int32_t s = 1; s <= n_segs; s++)
            if (best_n[s] > 0 && out->segs[s - 1].n_vox < DC_SKIN_MAX_VOX && max_reach[s] < (float)DC_PORT_MIN_REACH_VOX) { skin_to[s] = best_region[s]; out->segs[s - 1].skin = 1; out->n_skins++; }
        if (out->n_skins) {
            long ii = 0, NN = (long)N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (ii = 0; ii < NN; ii++) if (out->lab[ii] > 0 && skin_to[out->lab[ii]]) { out->tangled[ii] |= TG_COLLAR; out->lab[ii] = -skin_to[out->lab[ii]]; }
            /* region stats again (segments keep their stale bbox; they are skins now and unused) */
            for (int32_t r = 0; r < n_regions; r++) { out->regions[r].n_vox = 0; bbox_reset(out->regions[r].bbox); csum[3 * (n_segs + r)] = csum[3 * (n_segs + r) + 1] = csum[3 * (n_segs + r) + 2] = 0.0; }
            if (par_label_stats(win, out->lab, D, H, W, n_segs, n_regions, out->segs, out->regions, csum, 1)) {
                fprintf(stderr, "dc_tangle: out of memory in the region stats\n"); Arena_restore(arena, mark); return -1;
            }
            for (int32_t r = 0; r < n_regions; r++) for (int a = 0; a < 3; a++) out->regions[r].c[a] = (float)(csum[3 * (n_segs + r) + a] / out->regions[r].n_vox);
        }
        Arena_restore(arena, mark);
    }
    DcClock_lap(&tclk, &tsec[6], &csec[6]);
    /* 7. medial voxels bucketed by label (segments, then regions) */
    {
        int32_t *cnt = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + (size_t)n_regions + 1, sizeof(int32_t));
        for (size_t k = 0; k < f->n_medial; k++) {
            int32_t l = out->lab[(size_t)f->medial[k]];
            if (l > 0) cnt[l - 1]++; else if (l < 0) cnt[n_segs + (-l) - 1]++;
        }
        int32_t acc = 0;
        for (int32_t s = 0; s < n_segs; s++) { out->segs[s].medial0 = acc; out->segs[s].n_medial = cnt[s]; acc += cnt[s]; }
        for (int32_t r = 0; r < n_regions; r++) { out->regions[r].medial0 = acc; out->regions[r].n_medial = cnt[n_segs + r]; acc += cnt[n_segs + r]; }
        out->medial_by_lab = (DcVox *)ARENA_ALLOC(arena, (size_t)(acc ? acc : 1) * sizeof(DcVox));
        memset(cnt, 0, ((size_t)n_segs + (size_t)n_regions + 1) * sizeof(int32_t));
        for (size_t k = 0; k < f->n_medial; k++) {
            int32_t l = out->lab[(size_t)f->medial[k]], slot;
            if (l == 0) continue;
            slot = l > 0 ? l - 1 : n_segs + (-l) - 1;
            int32_t base = l > 0 ? out->segs[l - 1].medial0 : out->regions[-l - 1].medial0;
            out->medial_by_lab[base + cnt[slot]++] = f->medial[k];
        }
        /* region kind: t90 of the medial thickness over the region */
        for (int32_t r = 0; r < n_regions; r++) {
            DcRegion *R = &out->regions[r];
            uint32_t hist[256]; memset(hist, 0, sizeof hist);
            for (int32_t k = 0; k < R->n_medial; k++) hist[f->thick[(size_t)out->medial_by_lab[R->medial0 + k]]]++;
            uint32_t total = (uint32_t)R->n_medial, a2 = 0; int b90 = 0;
            for (int b = 0; b < 256; b++) { a2 += hist[b]; if (total && 10 * a2 >= 9 * total) { b90 = b; break; } }
            R->t_ratio = total ? (float)b90 / 8.0f / t_med : 1.0f;
            int has_j = 0, has_m = 0;
            for (int32_t k = 0; k < R->n_medial && !(has_j && has_m); k++) {
                uint8_t tg = out->tangled[(size_t)out->medial_by_lab[R->medial0 + k]];
                has_j |= (tg & TG_JUNCTION) != 0; has_m |= (tg & TG_MERGED) != 0;
            }
            R->kind = (uint8_t)(R->t_ratio >= (float)DC_MERGE_RATIO ? DC_REGION_MERGED : (has_j ? DC_REGION_JUNCTION : DC_REGION_MIXED));
            R->capacity = (int16_t)(R->kind == DC_REGION_MERGED ? (int)lrintf(R->t_ratio) : 1);
            if (R->capacity < 1) R->capacity = 1;
            if (R->capacity > DC_MATCH_MAX_PAIRS) R->capacity = DC_MATCH_MAX_PAIRS;
            float dmin = 1e30f;
            for (int a = 0; a < 3; a++) {
                float lo = R->c[a] - (float)win->core_lo[a], hi = (float)win->core_hi[a] - R->c[a];
                if (lo < dmin) dmin = lo;
                if (hi < dmin) dmin = hi;
            }
            R->dist_to_core_edge = dmin;
            (void)has_m;
        }
    }
    DcClock_lap(&tclk, &tsec[7], &csec[7]);
    /* 8. ports, pass 2 (final labels): the branches around every region, then sides and ranks.  The stamp array reuses
     * the EDT storage (no longer read), the shared scratch maps a walked voxel to its place in the walk. */
    if (shell_ports(arena, win, f, out, (uint16_t *)f->d2, queue)) { fprintf(stderr, "dc_tangle: out of memory building the ports\n"); return -1; }
    {
        Arena_Mark mark = Arena_save(arena);
        for (int32_t r = 0; r < n_regions; r++) region_sides(&out->regions[r], out->ports, arena);
        Arena_restore(arena, mark);
    }
    DcClock_lap(&tclk, &tsec[8], &csec[8]);
    fprintf(stderr, "[decouple] tangle steps (s): merged %.1f, junction seeds %.1f, contact bridges %.1f, dilate %.1f, collar %.1f, "
                    "segments + regions + stats %.1f, skins %.1f, medial buckets + kinds %.1f, ports + sides %.1f\n",
            tsec[0], tsec[1], tsec[2], tsec[3], tsec[4], tsec[5], tsec[6], tsec[7], tsec[8]);
    fprintf(stderr, "[decouple] tangle steps (cores busy): merged %.1f, junction seeds %.1f, contact bridges %.1f, dilate %.1f, collar %.1f, "
                    "segments + regions + stats %.1f, skins %.1f, medial buckets + kinds %.1f, ports + sides %.1f\n",
            DcClock_cores(csec[0], tsec[0]), DcClock_cores(csec[1], tsec[1]), DcClock_cores(csec[2], tsec[2]), DcClock_cores(csec[3], tsec[3]),
            DcClock_cores(csec[4], tsec[4]), DcClock_cores(csec[5], tsec[5]), DcClock_cores(csec[6], tsec[6]), DcClock_cores(csec[7], tsec[7]),
            DcClock_cores(csec[8], tsec[8]));
    (void)HW;
    return 0;
}

/* ---------------------------------------------------------------- selftest */

static void box(uint8_t *v, int D, int H, int W, int z0, int z1, int y0, int y1, int x0, int x1)
{
    for (int z = z0; z <= z1; z++) for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++)
        if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W) v[IDX(z, y, x, H, W)] = 1;
}

static void win_init(DcWin *w, int D, int H, int W)
{
    memset(w, 0, sizeof *w);
    w->D = D; w->H = H; w->W = W;
    w->core_hi[0] = D; w->core_hi[1] = H; w->core_hi[2] = W;
    w->ncube[0] = w->ncube[1] = w->ncube[2] = 1;
}

/* two slabs 5 thick (z 20-24 and z 33-37), merged into one 18-thick band over x in [60, 100] */
static void fixture_merge(uint8_t *v, int D, int H, int W)
{
    memset(v, 0, (size_t)D * H * W);
    box(v, D, H, W, 20, 24, 4, H - 5, 4, 59);  box(v, D, H, W, 33, 37, 4, H - 5, 4, 59);
    box(v, D, H, W, 20, 24, 4, H - 5, 101, W - 5); box(v, D, H, W, 33, 37, 4, H - 5, 101, W - 5);
    /* the merge: the two bands converge linearly over x 52..60 and diverge over 100..108 would need slopes;
     * a plain block keeps the test crisp: one solid band z 20..37 over x 60..100 */
    box(v, D, H, W, 20, 37, 4, H - 5, 60, 100);
}

int DcTangle_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int D = 60, H = 48, W = 160;
    size_t N = (size_t)D * H * W;
    uint8_t *v = (uint8_t *)ARENA_CALLOC(arena, N, 1);
    DcWin win; win_init(&win, D, H, W);
    DcFields f; DcTangle t;

    /* (a) merge fixture: one MERGED region, four valid ports on two sides, A above B on both sides */
    fixture_merge(v, D, H, W);
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &t)) { fails++; fprintf(stderr, "[selftest] dc_tangle: merge run failed\n"); }
    else {
        int merged_regions = 0, big = -1;
        for (int32_t r = 0; r < t.n_regions; r++) if (t.regions[r].kind == DC_REGION_MERGED) { merged_regions++; if (big < 0 || t.regions[r].n_vox > t.regions[big].n_vox) big = r; }
        int ok = merged_regions == 1 && big >= 0;
        int valid = 0, sides_ok = 0;
        if (ok) {
            DcRegion *R = &t.regions[big];
            for (int k = 0; k < R->n_ports; k++) valid += t.ports[R->port0 + k].valid;
            sides_ok = R->n_sides == 2;
            /* on each side the two ports are ranked by s: the higher z slab (33-37) must have the higher rank
             * in the gauge where n points to +z, or the lower rank otherwise -- consistency: the same slab gets
             * the same rank on both sides */
            int rank_hi[2] = {-1, -1};
            for (int k = 0; k < R->n_ports; k++) {
                DcPort *p = &t.ports[R->port0 + k];
                if (!p->valid || p->side < 0 || p->side > 1) continue;
                if (p->c[0] > 28.0f) rank_hi[p->side] = p->rank;
            }
            if (!(rank_hi[0] >= 0 && rank_hi[0] == rank_hi[1])) sides_ok = 0;
            if (!(fabsf(R->t_ratio - 3.0f) < 1.0f) || R->capacity < 2) sides_ok = 0;
        }
        if (!ok || valid != 4 || !sides_ok) {
            fails++;
            fprintf(stderr, "[selftest] dc_tangle: merge fixture: merged regions %d (segs %d, regions %d), valid ports %d, sides ok %d\n", merged_regions, t.n_segs, t.n_regions, valid, sides_ok);
            fprintf(stderr, "           t_med %.2f, merged %zu, junction seeds %zu -> %zu, collar %zu, tiny %zu, skins %zu, ports %d\n", t.t_med, t.n_merged, t.n_junction_seeds, t.n_junction_vox, t.n_collar, t.n_tiny_returned, t.n_skins, t.n_ports);
            for (int32_t s = 0; s < t.n_segs && s < 8; s++) fprintf(stderr, "           seg %d: %d vox, bbox z %d-%d y %d-%d x %d-%d\n", t.segs[s].id, t.segs[s].n_vox, t.segs[s].bbox[0], t.segs[s].bbox[1], t.segs[s].bbox[2], t.segs[s].bbox[3], t.segs[s].bbox[4], t.segs[s].bbox[5]);
            for (int32_t r = 0; r < t.n_regions && r < 8; r++) fprintf(stderr, "           region %d: %d vox, kind %d, t_ratio %.2f, ports %d, sides %d, bbox x %d-%d\n", t.regions[r].id, t.regions[r].n_vox, t.regions[r].kind, t.regions[r].t_ratio, t.regions[r].n_ports, t.regions[r].n_sides, t.regions[r].bbox[4], t.regions[r].bbox[5]);
            for (int32_t k = 0; k < t.n_ports && k < 12; k++) fprintf(stderr, "           port seg %d region %d: contact %d reach %.1f valid %d side %d rank %d s %.1f\n", t.ports[k].seg, t.ports[k].region, t.ports[k].n_contact, t.ports[k].reach, t.ports[k].valid, t.ports[k].side, t.ports[k].rank, t.ports[k].s);
            size_t leak = 0, shown = 0;
            for (size_t i = 0; i < N; i++) {
                int x = (int)(i % W), y = (int)((i / W) % H), z = (int)(i / ((size_t)H * W));
                if (!f.fg[i] || t.tangled[i] || x < 60 || x > 100) continue;
                leak++;
                if (shown++ < 6) fprintf(stderr, "           clean voxel inside the block at z %d y %d x %d (thick %.1f)\n", z, y, x, f.thick[i] / 8.0);
            }
            fprintf(stderr, "           clean voxels inside the block's x-range: %zu\n", leak);
        }
    }
    /* (b) a hairpin: a slab z 20-24 over x 4..100, joined by a half-cylinder shell (r 10, 5 thick) at x ~100
     *     to a slab z 36-40 back to x 4 -- a U-turn: no region at all */
    memset(v, 0, N);
    box(v, D, H, W, 20, 24, 4, H - 5, 4, 100); box(v, D, H, W, 36, 40, 4, H - 5, 4, 100);
    for (int z = 20; z <= 40; z++) for (int y = 4; y < H - 4; y++) for (int x = 100; x < 118; x++) {
        double r = sqrt((z - 30.0) * (z - 30.0) + (x - 100.0) * (x - 100.0));
        if (r >= 5.5 && r <= 10.5 && x >= 100) v[IDX(z, y, x, H, W)] = 1;
    }
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &t)) { fails++; fprintf(stderr, "[selftest] dc_tangle: hairpin run failed\n"); }
    else {
        size_t tangled = t.n_merged + t.n_junction_vox;
        if (tangled > 0 || t.n_regions != 0) { fails++; fprintf(stderr, "[selftest] dc_tangle: hairpin: merged %zu, junction %zu, regions %d (must be 0)\n", t.n_merged, t.n_junction_vox, t.n_regions); }
    }
    /* (c) a Y-junction: a stem 5 thick (z 28-32) over x 4..61 forks at 45 degrees into two arms 5 thick (z 18-22 and
     *     z 38-42) over x 70..155 -- the fork line is non-planar: one region with a port on the stem side and two on
     *     the arm side */
    memset(v, 0, N);
    box(v, D, H, W, 28, 32, 4, H - 5, 4, 61);
    for (int x = 60; x <= 70; x++) {
        int zu = 30 - (x - 60), zl = 30 + (x - 60);
        box(v, D, H, W, zu - 2, zu + 2, 4, H - 5, x, x); box(v, D, H, W, zl - 2, zl + 2, 4, H - 5, x, x);
    }
    box(v, D, H, W, 18, 22, 4, H - 5, 70, W - 5); box(v, D, H, W, 38, 42, 4, H - 5, 70, W - 5);
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &t)) { fails++; fprintf(stderr, "[selftest] dc_tangle: Y run failed\n"); }
    else {
        int best = -1;
        for (int32_t r = 0; r < t.n_regions; r++) if (best < 0 || t.regions[r].n_vox > t.regions[best].n_vox) best = r;
        int valid = 0, sides = best >= 0 ? t.regions[best].n_sides : 0, cap = best >= 0 ? t.regions[best].capacity : 0;
        if (best >= 0) for (int k = 0; k < t.regions[best].n_ports; k++) valid += t.ports[t.regions[best].port0 + k].valid;
        if (best < 0 || valid != 3 || sides != 2) {
            fails++;
            fprintf(stderr, "[selftest] dc_tangle: Y fixture: regions %d, valid ports %d, sides %d, capacity %d\n", t.n_regions, valid, sides, cap);
            fprintf(stderr, "           t_med %.2f, merged %zu, junction seeds %zu -> %zu, collar %zu, tiny %zu, skins %zu, ports %d\n", t.t_med, t.n_merged, t.n_junction_seeds, t.n_junction_vox, t.n_collar, t.n_tiny_returned, t.n_skins, t.n_ports);
            {
                uint64_t hist[256]; memset(hist, 0, sizeof hist);
                DcFields_thickness_hist(&f, hist);
                fprintf(stderr, "           medial %zu; own-thickness bins:", f.n_medial);
                for (int b = 0; b < 256; b++) if (hist[b]) fprintf(stderr, " %.1f:%llu", b / 8.0, (unsigned long long)hist[b]);
                fprintf(stderr, "\n");
            }
            for (int32_t s = 0; s < t.n_segs && s < 8; s++) fprintf(stderr, "           seg %d: %d vox, bbox z %d-%d y %d-%d x %d-%d\n", t.segs[s].id, t.segs[s].n_vox, t.segs[s].bbox[0], t.segs[s].bbox[1], t.segs[s].bbox[2], t.segs[s].bbox[3], t.segs[s].bbox[4], t.segs[s].bbox[5]);
            for (int32_t r = 0; r < t.n_regions && r < 8; r++) fprintf(stderr, "           region %d: %d vox, kind %d, t_ratio %.2f, ports %d, sides %d, bbox z %d-%d x %d-%d, medial %d\n", t.regions[r].id, t.regions[r].n_vox, t.regions[r].kind, t.regions[r].t_ratio, t.regions[r].n_ports, t.regions[r].n_sides, t.regions[r].bbox[0], t.regions[r].bbox[1], t.regions[r].bbox[4], t.regions[r].bbox[5], t.regions[r].n_medial);
            for (int32_t k = 0; k < t.n_ports && k < 12; k++) fprintf(stderr, "           port seg %d region %d: contact %d reach %.1f valid %d side %d rank %d s %.1f\n", t.ports[k].seg, t.ports[k].region, t.ports[k].n_contact, t.ports[k].reach, t.ports[k].valid, t.ports[k].side, t.ports[k].rank, t.ports[k].s);
        }
    }
    /* (d) a fork whose arms are ONE clean segment (joined again far away): slab A (z 20-24) over the whole width, slab B
     *     (z 33-37) over x 4..75 joined to A by a wall at x 70..80 (the fork) and by a wall at x 4..8 (the far join) --
     *     the fork region must still get THREE ports (one per contact component), not one per segment */
    memset(v, 0, N);
    box(v, D, H, W, 20, 24, 4, H - 5, 16, W - 5); box(v, D, H, W, 45, 49, 4, H - 5, 16, 77);
    box(v, D, H, W, 25, 44, 4, H - 5, 73, 77);                 /* the wall from A up to B: a T at A, a corner at B */
    for (int z = 19; z <= 50; z++) for (int y = 4; y < H - 4; y++) for (int x = 1; x <= 16; x++) {     /* the far join: a hairpin, no tangle */
        double r = sqrt((z - 34.5) * (z - 34.5) + (x - 16.0) * (x - 16.0));
        if (r >= 10.0 && r <= 15.0) v[IDX(z, y, x, H, W)] = 1;
    }
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &t)) { fails++; fprintf(stderr, "[selftest] dc_tangle: one-segment fork run failed\n"); }
    else {
        int fork = -1;
        for (int32_t r = 0; r < t.n_regions; r++) {
            const DcRegion *R = &t.regions[r];
            if (R->c[2] > 60.0f && R->c[2] < 90.0f && R->c[0] < 36.0f && R->n_vox > 200 && (fork < 0 || R->n_vox > t.regions[fork].n_vox)) fork = r;
        }
        int valid = 0, same_seg_ports = 0;
        if (fork >= 0) {
            const DcRegion *R = &t.regions[fork];
            for (int k = 0; k < R->n_ports; k++) {
                const DcPort *p = &t.ports[R->port0 + k];
                if (!p->valid) continue;
                valid++;
                for (int j = 0; j < k; j++) if (t.ports[R->port0 + j].valid && t.ports[R->port0 + j].seg == p->seg) same_seg_ports = 1;
            }
        }
        /* A's right arm is cut off by the region and is its own segment; A's left arm and the wall (joined through B and
         * the hairpin) are one segment with TWO ports here */
        if (fork < 0 || valid < 3 || !same_seg_ports) {
            fails++;
            fprintf(stderr, "[selftest] dc_tangle: one-segment fork: region %d, valid ports %d (need >= 3, two of one segment: %d), regions %d, segs %d\n", fork, valid, same_seg_ports, t.n_regions, t.n_segs);
            for (int32_t r = 0; r < t.n_regions && r < 8; r++) fprintf(stderr, "           region %d: %d vox, kind %d, ports %d, sides %d, c x %.0f\n", t.regions[r].id, t.regions[r].n_vox, t.regions[r].kind, t.regions[r].n_ports, t.regions[r].n_sides, t.regions[r].c[2]);
            for (int32_t k = 0; k < t.n_ports && k < 12; k++) fprintf(stderr, "           port seg %d region %d: contact %d reach %.1f valid %d side %d s %.1f at x %.0f z %.0f\n", t.ports[k].seg, t.ports[k].region, t.ports[k].n_contact, t.ports[k].reach, t.ports[k].valid, t.ports[k].side, t.ports[k].s, t.ports[k].c[2], t.ports[k].c[0]);
        }
    }
    /* (e) a band's TIP touching the side of a PARALLEL band of the same segment (C4 regions 10015/15860/16116): band A
     *     (z 20-24) across the width, band B (z 30-34) parallel below it over x 16..80, its end bent up to touch A over
     *     x 75-80, both joined far away by a hairpin -- the touch must get three ports (A left, A right, B), two of one
     *     segment on one side: contacts per (segment, region) or per contact component gave it ONE */
    memset(v, 0, N);
    box(v, D, H, W, 20, 24, 4, H - 5, 16, W - 5); box(v, D, H, W, 30, 34, 4, H - 5, 16, 80);
    box(v, D, H, W, 25, 29, 4, H - 5, 75, 80);
    for (int z = 19; z <= 35; z++) for (int y = 4; y < H - 4; y++) for (int x = 1; x <= 16; x++) {
        double r = sqrt((z - 27.0) * (z - 27.0) + (x - 16.0) * (x - 16.0));
        if (r >= 3.0 && r <= 8.0) v[IDX(z, y, x, H, W)] = 1;
    }
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &t)) { fails++; fprintf(stderr, "[selftest] dc_tangle: tip-touch run failed\n"); }
    else {
        int touch = -1;
        for (int32_t r = 0; r < t.n_regions; r++) {
            const DcRegion *R = &t.regions[r];
            if (R->c[2] > 55.0f && R->c[2] < 95.0f && R->n_vox > 100 && (touch < 0 || R->n_vox > t.regions[touch].n_vox)) touch = r;
        }
        int valid = 0, same_seg_same_side = 0;
        if (touch >= 0) {
            const DcRegion *R = &t.regions[touch];
            for (int k = 0; k < R->n_ports; k++) {
                const DcPort *p = &t.ports[R->port0 + k];
                if (!p->valid) continue;
                valid++;
                for (int j = 0; j < k; j++) {
                    const DcPort *q = &t.ports[R->port0 + j];
                    if (q->valid && q->seg == p->seg && q->side == p->side) same_seg_same_side = 1;
                }
            }
        }
        if (touch < 0 || valid < 3 || !same_seg_same_side) {
            fails++;
            fprintf(stderr, "[selftest] dc_tangle: tip touch: region %d, valid ports %d (need >= 3), two of one segment on one side %d; regions %d, segs %d\n",
                    touch, valid, same_seg_same_side, t.n_regions, t.n_segs);
            for (int32_t r = 0; r < t.n_regions && r < 6; r++) fprintf(stderr, "           region %d: %d vox kind %d ports %d sides %d c x %.0f z %.0f\n", t.regions[r].id, t.regions[r].n_vox, t.regions[r].kind, t.regions[r].n_ports, t.regions[r].n_sides, t.regions[r].c[2], t.regions[r].c[0]);
            for (int32_t k = 0; k < t.n_ports && k < 12; k++) fprintf(stderr, "           port seg %d region %d: contact %d reach %.0f valid %d side %d s %.1f at x %.0f z %.0f\n", t.ports[k].seg, t.ports[k].region, t.ports[k].n_contact, t.ports[k].reach, t.ports[k].valid, t.ports[k].side, t.ports[k].s, t.ports[k].c[2], t.ports[k].c[0]);
        }
    }
    Arena_dispose(&arena);
    /* (f) the parallel labelling is the serial scan's, label for label: random foreground and tangle masks on a box that is
     * not a whole number of slabs, segments first (want 0, +ids) then regions (want 1, -ids) as the stage does it */
    {
        const int LD = 2 * LP_SLAB + 7, LH = 37, LW = 53;
        size_t LN = (size_t)LD * LH * LW;
        uint8_t *lf = (uint8_t *)calloc(LN, 1), *lt = (uint8_t *)calloc(LN, 1);
        int32_t *la = (int32_t *)calloc(LN, sizeof *la), *lb = (int32_t *)calloc(LN, sizeof *lb);
        DcVox *lq = (DcVox *)malloc(LN * sizeof *lq);
        if (!lf || !lt || !la || !lb || !lq) { fails++; fprintf(stderr, "[selftest] dc_tangle: labelling: out of memory\n"); }
        else {
            uint32_t rng = 0x12345u;
            for (size_t i = 0; i < LN; i++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                lf[i] = (uint8_t)((rng & 7) < 3);          /* ~38 % foreground: many components, many crossing a slab face */
                lt[i] = (uint8_t)(((rng >> 8) & 3) == 0);
            }
            int32_t s1 = label_bfs(lf, lt, 0, LD, LH, LW, la, lq, 1, +1), s2 = label_par(lf, lt, 0, LD, LH, LW, lb, lq, 1, +1);
            int32_t r1 = label_bfs(lf, lt, 1, LD, LH, LW, la, lq, 1, -1), r2 = label_par(lf, lt, 1, LD, LH, LW, lb, lq, 1, -1);
            size_t diff = 0;
            for (size_t i = 0; i < LN; i++) diff += la[i] != lb[i];
            if (s1 != s2 || r1 != r2 || diff || s1 < 50 || r1 < 50) {
                fails++; fprintf(stderr, "[selftest] dc_tangle: parallel labelling: segments %d vs %d, regions %d vs %d, %zu voxels differ\n", s1, s2, r1, r2, diff);
            }
            /* sizes and stats against a plain count */
            int32_t *sz = (int32_t *)calloc((size_t)s1 + 1, sizeof *sz), *sz0 = (int32_t *)calloc((size_t)s1 + 1, sizeof *sz0);
            if (sz && sz0 && !par_label_sizes(la, LN, s1, sz)) {
                for (size_t i = 0; i < LN; i++) if (la[i] > 0) sz0[la[i]]++;
                if (memcmp(sz, sz0, ((size_t)s1 + 1) * sizeof *sz)) { fails++; fprintf(stderr, "[selftest] dc_tangle: parallel segment sizes differ\n"); }
            } else { fails++; fprintf(stderr, "[selftest] dc_tangle: parallel segment sizes failed\n"); }
            free(sz); free(sz0);
        }
        free(lf); free(lt); free(la); free(lb); free(lq);
    }
    /* (g) the slice skeleton over the foreground list == the full-slice thinning and pruning, pixel for pixel: random
     * thick strokes (forks, crossings, spurs) on images of a few sizes, with wide blobs on some (filled discs, noisy
     * rectangles: many peeled layers, the worklist thinning's case) */
    {
        uint32_t rng = 0xA11CEu;
        for (int trial = 0; trial < 18 && !fails; trial++) {
            int n1 = 40 + 13 * (trial % 12), n2 = 57 + 7 * (trial % 12);
            size_t sz = (size_t)n1 * (size_t)n2;
            uint8_t *im1 = (uint8_t *)calloc(sz, 1), *im2 = (uint8_t *)malloc(sz), *mk = (uint8_t *)malloc(sz);
            uint8_t *jn1 = (uint8_t *)malloc(sz), *jn2 = (uint8_t *)calloc(sz, 1), *fl = (uint8_t *)calloc(sz, 1);
            uint32_t *li = (uint32_t *)malloc(sz * sizeof *li), *de = (uint32_t *)malloc(sz * sizeof *de);
            uint32_t *w0 = (uint32_t *)malloc(sz * sizeof *w0), *w1 = (uint32_t *)malloc(sz * sizeof *w1);
            if (!im1 || !im2 || !mk || !jn1 || !jn2 || !fl || !li || !de || !w0 || !w1) { fails++; fprintf(stderr, "[selftest] dc_tangle: skeleton: out of memory\n"); }
            else {
                for (int s = 0; s < (trial >= 6 ? 3 : 0); s++) {          /* blobs: a disc, a noisy rectangle */
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    int ca = (int)(rng % (uint32_t)n1), cb = (int)((rng >> 8) % (uint32_t)n2), rad = 5 + (int)((rng >> 20) % 16);
                    for (int a = 0; a < n1; a++) for (int b = 0; b < n2; b++) {
                        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                        int in = s % 2 == 0 ? (a - ca) * (a - ca) + (b - cb) * (b - cb) <= rad * rad
                                            : abs(a - ca) <= rad && abs(b - cb) <= 2 * rad && (rng % 100) < 85;
                        if (in) im1[(size_t)a * (size_t)n2 + (size_t)b] = 1;
                    }
                }
                for (int s = 0; s < 6 + trial; s++) {          /* strokes 2..5 px thick between random points */
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    double a0 = rng % (uint32_t)n1, b0 = (rng >> 8) % (uint32_t)n2;
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    double a1 = rng % (uint32_t)n1, b1 = (rng >> 8) % (uint32_t)n2, th = 1.0 + (double)((rng >> 16) % 4) / 2.0;
                    for (int a = 0; a < n1; a++) for (int b = 0; b < n2; b++) {
                        double ux = a1 - a0, uy = b1 - b0, l2 = ux * ux + uy * uy, tt = l2 > 0 ? ((a - a0) * ux + (b - b0) * uy) / l2 : 0.0;
                        if (tt < 0) tt = 0;
                        if (tt > 1) tt = 1;
                        double dx = a - (a0 + tt * ux), dy = b - (b0 + tt * uy);
                        if (dx * dx + dy * dy <= th * th) im1[(size_t)a * (size_t)n2 + (size_t)b] = 1;
                    }
                }
                memcpy(im2, im1, sz);
                thin2d(im1, n1, n2, mk);
                prune2d(im1, n1, n2, DC_JUNCTION_SPUR_PX, jn1);
                size_t nl = 0;
                for (size_t i = 0; i < sz; i++) if (im2[i]) li[nl++] = (uint32_t)i;
                nl = thin2d_list(im2, n1, n2, li, nl, de, fl, w0, w1);
                prune2d_list(im2, n1, n2, DC_JUNCTION_SPUR_PX, jn2, li, nl);
                if (memcmp(im1, im2, sz)) { fails++; fprintf(stderr, "[selftest] dc_tangle: list skeleton differs from the full-slice one (trial %d, %dx%d)\n", trial, n1, n2); }
                size_t dirty = 0;
                for (size_t i = 0; i < sz; i++) dirty += fl[i] != 0;
                if (dirty) { fails++; fprintf(stderr, "[selftest] dc_tangle: the thinning left %zu flags set (trial %d)\n", dirty, trial); }
            }
            free(im1); free(im2); free(mk); free(jn1); free(jn2); free(fl); free(li); free(de); free(w0); free(w1);
        }
    }
    fprintf(stderr, "[selftest] dc_tangle (merge, hairpin, Y-junction, one-segment fork -> three ports, a tip touching a parallel band -> three ports, parallel labelling == serial, list skeleton == full-slice skeleton) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
