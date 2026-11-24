/* label_snap_seg.c -- a whole segment through the C snapper (see label_snap_seg.h). Mirrors
 * vendor/scroll-label-snap/tools/snap_segment.py (main, tile_windows, read_crop, tile_convention, run_tile,
 * blend_weights) and scroll_label_snap/tifxyz.py by name. */

#include "label_snap_seg.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/except.h"
#include "../common/json_read.h"
#include "../common/npy_random.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"
#include "../common/zarr_u8.h"

#define BLEND_BAND 128           /* rows of float64 blend sums held at once (each pixel still sums in window order) */

static int seg_thread(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* ------------------------------------------------------------------ order statistics */

static int cmp_f32(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int cmp_f64(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* the k-th smallest of a[0..n) (a is reordered) */
static float select_f32(float *a, size_t n, size_t k)
{
    size_t lo = 0, hi = n - 1;
    while (hi > lo + 16) {
        const size_t mid = lo + (hi - lo) / 2;
        /* median of three as the pivot */
        float x = a[lo], y = a[mid], z = a[hi];
        float pv = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y));
        size_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pv) i++;
            while (a[j] > pv) j--;
            if (i <= j) {
                const float t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                if (j == 0) break;
                j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return a[k];
    }
    qsort(a + lo, hi - lo + 1, sizeof *a, cmp_f32);
    return a[k];
}

/* np.median of a float32 array: the middle value, or (x + y) / 2 in float32 */
static float median_sel_f32(float *a, size_t n)
{
    if (n % 2) return select_f32(a, n, n / 2);
    const float hi = select_f32(a, n, n / 2);
    float lo = -FLT_MAX;                           /* the largest of the lower half */
    for (size_t i = 0; i < n / 2; i++)
        if (a[i] > lo) lo = a[i];
    return (lo + hi) / 2.0f;
}

/* np.median of float64 values */
static double median_f64(double *a, size_t n)
{
    qsort(a, n, sizeof *a, cmp_f64);
    if (n % 2) return a[n / 2];
    return (a[n / 2 - 1] + a[n / 2]) / 2.0;
}

/* ------------------------------------------------------------------ snap_segment pieces */

/* mesh.mean_spacing(P, ok): the median distance between grid neighbours that both have a normal (float32 norms) */
static double mean_spacing(const float *P, const uint8_t *ok, int H, int W)
{
    size_t n = 0;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            const size_t i = (size_t)r * (size_t)W + (size_t)c;
            n += (r + 1 < H && ok[i] && ok[i + (size_t)W]) + (c + 1 < W && ok[i] && ok[i + 1]);
        }
    if (!n) return 1.0;
    float *d = (float *)malloc(n * sizeof(float));
    if (!d) return -1.0;
    size_t k = 0;
    for (int a = 0; a < 2; a++)
        for (int r = 0; r < H - (a == 0); r++)
            for (int c = 0; c < W - (a == 1); c++) {
                const size_t i = (size_t)r * (size_t)W + (size_t)c, j = a == 0 ? i + (size_t)W : i + 1;
                if (!ok[i] || !ok[j]) continue;
                const float dz = P[j * 3] - P[i * 3], dy = P[j * 3 + 1] - P[i * 3 + 1], dx = P[j * 3 + 2] - P[i * 3 + 2];
                const float s0 = dz * dz, s1 = dy * dy, s2 = dx * dx;
                d[k++] = sqrtf((s0 + s1) + s2);
            }
    const double m = (double)median_sel_f32(d, k);
    free(d);
    return m;
}

/* tile_windows(ok, tile, overlap): cores of tile - 2 overlap vertices with at least 4 vertices that have a normal */
static int tile_windows(const uint8_t *ok, int H, int W, LabelSnapWin *out, int cap)
{
    const int tile = LSNAP_TILE, ov = LSNAP_OVERLAP;
    const int core = tile - 2 * ov > 1 ? tile - 2 * ov : 1;
    int n = 0;
    for (int r = 0; r < H; r += core)
        for (int c = 0; c < W; c += core) {
            const int re = r + core < H ? r + core : H, ce = c + core < W ? c + core : W;
            long cnt = 0;
            for (int i = r; i < re && cnt < 4; i++)
                for (int j = c; j < ce; j++) cnt += ok[(size_t)i * (size_t)W + (size_t)j];
            if (cnt < 4) continue;
            if (out && n < cap) {
                LabelSnapWin *w = &out[n];
                memset(w, 0, sizeof *w);
                w->r0 = r - ov > 0 ? r - ov : 0;
                w->r1 = r + core + ov < H ? r + core + ov : H;
                w->c0 = c - ov > 0 ? c - ov : 0;
                w->c1 = c + core + ov < W ? c + core + ov : W;
                w->cr0 = r;
                w->cr1 = re;
                w->cc0 = c;
                w->cc1 = ce;
            }
            n++;
        }
    return n;
}

/* read_crop's box: the window's valid vertices' bbox, floor / ceil, +- margin (+1 at the top), inside the scan */
static int crop_box(const float *P, const uint8_t *valid, int W, const LabelSnapWin *w, const long *shape, long *lo,
                    int *dims)
{
    double mn[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, mx[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    int any = 0;
    for (int r = w->r0; r < w->r1; r++)
        for (int c = w->c0; c < w->c1; c++) {
            const size_t i = (size_t)r * (size_t)W + (size_t)c;
            if (!valid[i]) continue;
            any = 1;
            for (int d = 0; d < 3; d++) {
                const double v = (double)P[i * 3 + (size_t)d];
                if (v < mn[d]) mn[d] = v;
                if (v > mx[d]) mx[d] = v;
            }
        }
    if (!any) return -1;
    for (int d = 0; d < 3; d++) {
        long a = (long)floor(mn[d]) - LSNAP_MARGIN, b = (long)ceil(mx[d]) + LSNAP_MARGIN + 1;
        if (a < 0) a = 0;
        if (b > shape[d]) b = shape[d];
        lo[d] = a;
        dims[d] = (int)(b - a);
        if (b <= a) return -1;
    }
    return 0;
}

/* blend_weights(n, ov_lo, ov_hi, 1): 1 in the core, np.linspace ramps (float64, stored float32) across the overlaps */
static void blend_weights(int n, int ov_lo, int ov_hi, float *w)
{
    for (int i = 0; i < n; i++) w[i] = 1.0f;
    if (ov_lo) {
        const int num = ov_lo + 1;
        const double start = 1.0 / (double)num, stop = 1.0, step = (stop - start) / (double)(num - 1);
        for (int i = 0; i < num && i < n; i++) {
            const double y = (double)i * step;
            w[i] = (float)(i == num - 1 ? stop : y + start);
        }
    }
    if (ov_hi) {
        const int num = ov_hi + 1;
        const double start = 1.0, stop = 1.0 / (double)num, step = (stop - start) / (double)(num - 1);
        for (int i = 0; i < num; i++) {
            const int at = n - ov_hi - 1 + i;
            if (at < 0 || at >= n) continue;
            const double y = (double)i * step;
            w[at] = (float)(i == num - 1 ? stop : y + start);
        }
    }
}

/* ------------------------------------------------------------------ the run */

static void copy_window(const float *P, const uint8_t *valid, int W, const LabelSnapWin *w, float *Pw, uint8_t *vw)
{
    const int h = w->r1 - w->r0, wd = w->c1 - w->c0;
    for (int r = 0; r < h; r++) {
        const size_t src = (size_t)(w->r0 + r) * (size_t)W + (size_t)w->c0;
        memcpy(Pw + (size_t)r * (size_t)wd * 3, P + src * 3, (size_t)wd * 3 * sizeof(float));
        memcpy(vw + (size_t)r * (size_t)wd, valid + src, (size_t)wd);
    }
}

int LabelSnapSeg_run(Arena_T arena, LabelSnapSeg *S, const float *P, const uint8_t *valid, int H, int W,
                     int normal_sign, const LabelSnapVol *vol, int threads, FILE *log)
{
    memset(S, 0, sizeof *S);
    if (H <= 0 || W <= 0 || (normal_sign != 1 && normal_sign != -1) || !vol || vol->n_ctx < 1) return -1;
    if (threads < 1) threads = 1;
    if (threads > vol->n_ctx) threads = vol->n_ctx;
    S->H = H;
    S->W = W;
    S->normal_sign = normal_sign;
    S->threads = threads;
    const size_t HW = (size_t)H * (size_t)W;
    S->N = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    S->ok = ARENA_ALLOC(arena, HW);
    LabelSnap_vertex_normals(arena, P, valid, H, W, S->N, S->ok);
    size_t n_ok = 0;
    for (size_t i = 0; i < HW; i++) n_ok += S->ok[i];
    if (!n_ok) {
        fprintf(stderr, "label_snap: the segment has no vertices with a normal\n");
        return -1;
    }
    S->spacing = mean_spacing(P, S->ok, H, W);
    const double fq = nearbyint(S->spacing / 3.0);                 /* Python round(): half to even */
    const int factor = fq > 1 ? (int)fq : 1;
    if (factor != 1) {
        fprintf(stderr, "label_snap: vertices %.2f voxels apart give dense factor %d; only factor 1 (3-voxel samples) "
                "is ported\n", S->spacing, factor);
        return -1;
    }
    S->n_wins = tile_windows(S->ok, H, W, NULL, 0);
    if (!S->n_wins) {
        fprintf(stderr, "label_snap: the segment has no tile with enough valid vertices\n");
        return -1;
    }
    S->wins = ARENA_CALLOC(arena, (size_t)S->n_wins, sizeof(LabelSnapWin));
    tile_windows(S->ok, H, W, S->wins, S->n_wins);
    for (int k = 0; k < S->n_wins; k++) {
        LabelSnapWin *w = &S->wins[k];
        const size_t n = (size_t)(w->r1 - w->r0) * (size_t)(w->c1 - w->c0);
        w->shift = ARENA_CALLOC(arena, n, sizeof(float));
        w->conf = ARENA_CALLOC(arena, n, sizeof(float));
        w->flag = ARENA_CALLOC(arena, n, 1);
        w->limit = ARENA_CALLOC(arena, n, 1);
        w->valid = ARENA_CALLOC(arena, n, 1);
    }
    if (log) fprintf(log, "[label_snap] grid %d x %d, %.0f%% valid, vertices %.2f voxels apart; %d tiles of up to %d x %d "
                     "vertices; dense factor 1; %d threads\n", H, W, 100.0 * (double)n_ok / (double)HW, S->spacing,
                     S->n_wins, LSNAP_TILE, LSNAP_TILE, threads);

    /* the segment's face offset: the median of the own offsets of LSNAP_SAMPLE_TILES windows (default_rng(0)) */
    double t0 = ves_clock_sec();
    NpyRandom g;
    NpyRandom_default_rng(&g, LSNAP_SEED);
    S->n_pick = S->n_wins < LSNAP_SAMPLE_TILES ? S->n_wins : LSNAP_SAMPLE_TILES;
    if (NpyRandom_choice_set(&g, S->n_wins, S->n_pick, S->pick) != 0) {
        fprintf(stderr, "label_snap: %d windows: numpy's choice over more than 10000 is not reproduced\n", S->n_wins);
        return -1;
    }
    #pragma omp parallel num_threads(threads)
    {
        Arena_T ta = Arena_new();
        int q;
        #pragma omp for schedule(dynamic, 1)
        for (q = 0; q < S->n_pick; q++) {
            const LabelSnapWin *w = &S->wins[S->pick[q]];
            const int h = w->r1 - w->r0, wd = w->c1 - w->c0;
            Arena_Mark mk = Arena_save(ta);
            volatile int rc = -1;
            double off = 0;
            TRY
                float *Pw = ARENA_ALLOC(ta, (size_t)h * (size_t)wd * 3 * sizeof(float));
                uint8_t *vw = ARENA_ALLOC(ta, (size_t)h * (size_t)wd);
                copy_window(P, valid, W, w, Pw, vw);
                LabelSnapCrop crop;
                memset(&crop, 0, sizeof crop);
                crop.raw = vol->raw;
                crop.ctx = vol->ctx[seg_thread()];
                if (crop_box(P, valid, W, w, vol->shape, crop.lo, crop.dims) == 0)
                    rc = LabelSnap_tile_offset(ta, &crop, Pw, vw, h, wd, normal_sign, &off);
            EXCEPT(Arena_Failed)
                rc = -1;
            END_TRY;
            Arena_restore(ta, mk);
            S->pick_rc[q] = rc;
            S->pick_off[q] = off;
        }
        Arena_dispose(&ta);
    }
    double offs[LSNAP_SAMPLE_TILES];
    int n_off = 0, n_err = 0;
    for (int q = 0; q < S->n_pick; q++) {
        if (S->pick_rc[q] == 0) offs[n_off++] = S->pick_off[q];
        else n_err++;
    }
    int need = S->n_pick < 3 ? S->n_pick : 3;
    if (need < 1) need = 1;
    if ((S->n_pick + 1) / 2 > need) need = (S->n_pick + 1) / 2;
    if (n_off < need) {
        fprintf(stderr, "label_snap: too few sample tiles worked to set the offset (%d of %d)\n", n_off, S->n_pick);
        return -1;
    }
    double sorted[LSNAP_SAMPLE_TILES];
    memcpy(sorted, offs, (size_t)n_off * sizeof(double));
    S->c_off = median_f64(sorted, (size_t)n_off);
    S->seconds_offset = ves_clock_sec() - t0;
    if (log) {
        fprintf(log, "[label_snap] recto face at %+.2f voxels from the mesh (median of %d tiles, range %+.2f to %+.2f; "
                "%d of %d sample tiles failed) %.1f s\n", S->c_off, n_off, sorted[0], sorted[n_off - 1], n_err, S->n_pick,
                S->seconds_offset);
        if (fabs(S->c_off) >= LSNAP_CONV_REACH - 0.25)
            fprintf(log, "[label_snap] warning: the face sits at the edge of the search range; the recto side may be the "
                    "other one, or the mesh is far off the surface\n");
        fflush(log);
    }

    /* every window */
    t0 = ves_clock_sec();
    long done = 0;
    #pragma omp parallel num_threads(threads)
    {
        Arena_T ta = Arena_new();
        int k;
        #pragma omp for schedule(dynamic, 1)
        for (k = 0; k < S->n_wins; k++) {
            LabelSnapWin *w = &S->wins[k];
            const int h = w->r1 - w->r0, wd = w->c1 - w->c0;
            const size_t n = (size_t)h * (size_t)wd;
            const double ts0 = ves_clock_sec();
            Arena_Mark mk = Arena_save(ta);
            volatile int rc = -1;
            TRY
                float *Pw = ARENA_ALLOC(ta, n * 3 * sizeof(float));
                uint8_t *vw = ARENA_ALLOC(ta, n);
                copy_window(P, valid, W, w, Pw, vw);
                LabelSnapCrop crop;
                memset(&crop, 0, sizeof crop);
                crop.raw = vol->raw;
                crop.ctx = vol->ctx[seg_thread()];
                if (crop_box(P, valid, W, w, vol->shape, crop.lo, crop.dims) != 0) {
                    snprintf(w->error, sizeof w->error, "no crop inside the scan");
                } else {
                    memcpy(w->lo, crop.lo, sizeof w->lo);
                    memcpy(w->dims, crop.dims, sizeof w->dims);
                    LabelSnapTile t;
                    rc = LabelSnap_tile(ta, &crop, Pw, vw, h, wd, normal_sign, S->c_off, &t, NULL);
                    if (rc == 0) {
                        memcpy(w->shift, t.shift, n * sizeof(float));
                        memcpy(w->conf, t.conf, n * sizeof(float));
                        memcpy(w->flag, t.flag, n);
                        memcpy(w->limit, t.limit, n);
                        memcpy(w->valid, t.valid, n);
                        w->mean_abs_shift = t.mean_abs_shift;
                        w->frac_at_limit = t.frac_at_limit;
                        w->frac_flagged = t.frac_reversed;
                        w->own_offset = t.own_offset;
                        w->scale = t.scale;
                        w->n_dense = t.n_dense;
                        w->n_movable = t.n_movable;
                        w->blocks_smoothed = t.blocks_smoothed;
                        w->blocks_total = t.blocks_total;
                        if (t.n_dense && !t.n_movable) {
                            rc = 1;
                            snprintf(w->error, sizeof w->error, "no samples inside the scan, away from its edge");
                        }
                    } else {
                        snprintf(w->error, sizeof w->error, "the tile failed (bad input or a CT read error)");
                    }
                }
            EXCEPT(Arena_Failed)
                rc = -1;
                snprintf(w->error, sizeof w->error, "out of memory");
            END_TRY;
            Arena_restore(ta, mk);
            if (rc < 0) {                                  /* left as it is: zeros, no valid samples */
                memset(w->shift, 0, n * sizeof(float));
                memset(w->conf, 0, n * sizeof(float));
                memset(w->flag, 0, n);
                memset(w->limit, 0, n);
                memset(w->valid, 0, n);
            }
            w->status = rc < 0 ? -1 : rc;
            w->seconds = ves_clock_sec() - ts0;
            #pragma omp critical(label_snap_log)
            {
                done++;
                if (log && (done % 10 == 0 || done == S->n_wins)) {
                    fprintf(log, "[label_snap]   %ld/%d tiles, %.1f min; last: crop %d x %d x %d, %ld of %ld blocks "
                            "smoothed, %.1f s\n", done, S->n_wins, (ves_clock_sec() - t0) / 60.0, w->dims[0], w->dims[1],
                            w->dims[2], w->blocks_smoothed, w->blocks_total, w->seconds);
                    fflush(log);
                }
            }
        }
        Arena_dispose(&ta);
    }
    S->seconds_tiles = ves_clock_sec() - t0;
    for (int k = 0; k < S->n_wins; k++) {
        S->n_failed += S->wins[k].status < 0;
        S->n_no_movable += S->wins[k].status == 1;
    }
    if (S->n_failed == S->n_wins) {
        fprintf(stderr, "label_snap: all %d tiles failed, e.g. rows %d-%d, columns %d-%d: %s\n", S->n_wins, S->wins[0].r0,
                S->wins[0].r1, S->wins[0].c0, S->wins[0].c1, S->wins[0].error);
        return -1;
    }

    /* the blend: float32 weights, float64 sums in window order, a band of rows at a time */
    S->shift = ARENA_CALLOC(arena, HW, sizeof(float));
    S->conf = ARENA_CALLOC(arena, HW, sizeof(float));
    S->flag = ARENA_CALLOC(arena, HW, 1);
    S->limit = ARENA_CALLOC(arena, HW, 1);
    S->have = ARENA_CALLOC(arena, HW, 1);
    {
        Arena_Mark mk = Arena_save(arena);
        const size_t bn = (size_t)BLEND_BAND * (size_t)W;
        double *acc = ARENA_ALLOC(arena, bn * sizeof(double)), *wsum = ARENA_ALLOC(arena, bn * sizeof(double));
        double *cf = ARENA_ALLOC(arena, bn * sizeof(double)), *fl = ARENA_ALLOC(arena, bn * sizeof(double));
        double *lm = ARENA_ALLOC(arena, bn * sizeof(double));
        float *wr = ARENA_ALLOC(arena, (size_t)(LSNAP_TILE + 1) * sizeof(float));
        float *wc = ARENA_ALLOC(arena, (size_t)(LSNAP_TILE + 1) * sizeof(float));
        for (int a = 0; a < H; a += BLEND_BAND) {
            const int b = a + BLEND_BAND < H ? a + BLEND_BAND : H;
            const size_t m = (size_t)(b - a) * (size_t)W;
            memset(acc, 0, m * sizeof(double));
            memset(wsum, 0, m * sizeof(double));
            memset(cf, 0, m * sizeof(double));
            memset(fl, 0, m * sizeof(double));
            memset(lm, 0, m * sizeof(double));
            for (int k = 0; k < S->n_wins; k++) {
                const LabelSnapWin *w = &S->wins[k];
                if (w->r1 <= a || w->r0 >= b || w->status < 0) continue;
                const int h = w->r1 - w->r0, wd = w->c1 - w->c0;
                blend_weights(h, w->cr0 - w->r0, w->r1 - w->cr1, wr);
                blend_weights(wd, w->cc0 - w->c0, w->c1 - w->cc1, wc);
                const int ra = w->r0 > a ? w->r0 : a, rb = w->r1 < b ? w->r1 : b;
                for (int r = ra; r < rb; r++)
                    for (int c = w->c0; c < w->c1; c++) {
                        const size_t t = (size_t)(r - w->r0) * (size_t)wd + (size_t)(c - w->c0);
                        const size_t o = (size_t)(r - a) * (size_t)W + (size_t)c;
                        const float w2 = wr[r - w->r0] * wc[c - w->c0];
                        const float wt = w2 * (float)w->valid[t];
                        const float ps = wt * w->shift[t], pc = wt * w->conf[t];
                        const float pf = wt * (float)w->flag[t], pl = wt * (float)w->limit[t];
                        acc[o] += (double)ps;
                        cf[o] += (double)pc;
                        fl[o] += (double)pf;
                        lm[o] += (double)pl;
                        wsum[o] += (double)wt;
                    }
            }
            for (size_t o = 0; o < m; o++) {
                const size_t i = (size_t)a * (size_t)W + o;
                const int hv = wsum[o] > 0;
                const double den = wsum[o] > 1e-12 ? wsum[o] : 1e-12;
                S->have[i] = (uint8_t)hv;
                S->shift[i] = hv ? (float)(acc[o] / den) : 0.f;
                S->conf[i] = hv ? (float)(cf[o] / den) : 0.f;
                S->flag[i] = (uint8_t)(hv && fl[o] / den >= 0.5);
                S->limit[i] = (uint8_t)(hv && lm[o] / den >= 0.5);
            }
        }
        Arena_restore(arena, mk);
    }

    /* the dense surface: Pd + shift * Nd, Nd = densify(N * sign), vd = its validity and have */
    S->dense = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    S->vd = ARENA_ALLOC(arena, HW);
    {
        Arena_Mark mk = Arena_save(arena);
        float *Nd = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
        LabelSnap_densify_normals(S->N, S->ok, HW, normal_sign, Nd, S->vd);
        for (size_t i = 0; i < HW; i++) {
            S->vd[i] = (uint8_t)(S->vd[i] && S->have[i]);
            S->n_dense += S->vd[i];
            for (int k = 0; k < 3; k++) {
                const float sn = S->shift[i] * Nd[i * 3 + (size_t)k];
                S->dense[i * 3 + (size_t)k] = S->vd[i] ? P[i * 3 + (size_t)k] + sn : -1.f;
            }
        }
        Arena_restore(arena, mk);
    }
    return 0;
}

/* ------------------------------------------------------------------ tifxyz IO */

static char *read_text(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    if (s) s[n] = 0;
    fclose(f);
    return s;
}

int LabelSnapSeg_read_tifxyz(Arena_T arena, const char *dir, float **P_out, uint8_t **valid_out, int *H_out, int *W_out,
                             char **meta_text)
{
    char path[1200];
    float *ch[3] = {NULL, NULL, NULL};
    int Ws[3] = {0, 0, 0}, Hs[3] = {0, 0, 0};
    const char *names = "xyz";
    for (int k = 0; k < 3; k++) {
        snprintf(path, sizeof path, "%s/%c.tif", dir, names[k]);
        if (TiffIO_load_float2d(arena, path, &ch[k], &Ws[k], &Hs[k]) != 0) {
            fprintf(stderr, "label_snap: cannot read %s\n", path);
            return -1;
        }
    }
    if (Ws[0] != Ws[1] || Ws[0] != Ws[2] || Hs[0] != Hs[1] || Hs[0] != Hs[2]) {
        fprintf(stderr, "label_snap: %s: x/y/z.tif differ in size\n", dir);
        return -1;
    }
    const int H = Hs[0], W = Ws[0];
    const size_t HW = (size_t)H * (size_t)W;
    float *P = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    uint8_t *valid = ARENA_ALLOC(arena, HW);
    for (size_t i = 0; i < HW; i++) {
        const float x = ch[0][i], y = ch[1][i], z = ch[2][i];
        const int v = isfinite(x) && isfinite(y) && isfinite(z) && x != -1.f && y != -1.f && z != -1.f && z > 0;
        valid[i] = (uint8_t)v;
        P[i * 3 + 0] = v ? z : -1.f;
        P[i * 3 + 1] = v ? y : -1.f;
        P[i * 3 + 2] = v ? x : -1.f;
    }
    snprintf(path, sizeof path, "%s/mask.tif", dir);
    FILE *mf = fopen(path, "rb");
    if (mf) {
        fclose(mf);
        uint8_t *m = NULL;
        int D = 0, mh = 0, mw = 0;
        if (TiffIO_load(arena, path, &m, &D, &mh, &mw) != 0) {
            fprintf(stderr, "label_snap: cannot read %s\n", path);
            return -1;
        }
        /* mask_validity: page 0, the grid's size or a whole multiple; every covered value >= 255. Else ignored. */
        if (mh % H == 0 && mw % W == 0 && mh > 0 && mw > 0) {
            const int sy = mh / H, sx = mw / W;
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++) {
                    int keep = 1;
                    for (int a = 0; a < sy && keep; a++)
                        for (int b = 0; b < sx && keep; b++) keep = m[(size_t)(r * sy + a) * (size_t)mw + (size_t)(c * sx + b)] >= 255;
                    const size_t i = (size_t)r * (size_t)W + (size_t)c;
                    if (!keep && valid[i]) {
                        valid[i] = 0;
                        P[i * 3] = P[i * 3 + 1] = P[i * 3 + 2] = -1.f;
                    }
                }
        }
    }
    if (meta_text) {
        snprintf(path, sizeof path, "%s/meta.json", dir);
        *meta_text = read_text(path);
    }
    *P_out = P;
    *valid_out = valid;
    *H_out = H;
    *W_out = W;
    return 0;
}

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') fprintf(f, "\\%c", ch);
        else if (ch < 0x20) fprintf(f, "\\u%04x", ch);
        else fputc(ch, f);
    }
    fputc('"', f);
}

/* meta.json's "scale" of the input (densified_scale at factor 1: each component rounded to 6 decimals) */
static void meta_scale(const char *meta_text, double sc[2])
{
    sc[0] = sc[1] = 1.0;
    if (!meta_text) return;
    Arena_T a = Arena_new_sized(1 << 16);
    const char *err = NULL;
    const JsonValue *m = Json_parse(a, meta_text, &err);
    const JsonValue *s = m ? Json_object_get(m, "scale") : NULL;
    if (s && Json_type(s) == JSON_ARRAY && Json_array_len(s) >= 1) {
        sc[0] = Json_as_double(Json_array_get(s, 0), 1.0);
        sc[1] = Json_array_len(s) >= 2 ? Json_as_double(Json_array_get(s, 1), sc[0]) : sc[0];
    } else if (s && Json_type(s) == JSON_NUMBER) {
        sc[0] = sc[1] = Json_as_double(s, 1.0);
    }
    for (int k = 0; k < 2; k++) sc[k] = nearbyint(sc[k] * 1e6) / 1e6;
    Arena_dispose(&a);
}

int LabelSnapSeg_write_dense(const LabelSnapSeg *S, const char *out_dir, const char *name, const char *meta_text,
                             const char *provenance_json)
{
    char dir[1100], path[1200];
    snprintf(dir, sizeof dir, "%s/%s_snapped_dense.tifxyz", out_dir, name);
    ves_mkdir(out_dir);
    ves_mkdir(dir);
    const size_t HW = (size_t)S->H * (size_t)S->W;
    float *img = (float *)malloc(HW * sizeof(float));
    uint8_t *u8 = (uint8_t *)malloc(HW);
    if (!img || !u8) {
        free(img);
        free(u8);
        return -1;
    }
    int rc = 0;
    const char *names = "zyx";
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (int k = 0; k < 3 && !rc; k++) {
        for (size_t i = 0; i < HW; i++) {
            img[i] = S->vd[i] ? S->dense[i * 3 + (size_t)k] : -1.f;
            if (S->vd[i]) {
                if (img[i] < mn[k]) mn[k] = img[i];
                if (img[i] > mx[k]) mx[k] = img[i];
            }
        }
        snprintf(path, sizeof path, "%s/%c.tif", dir, names[k]);
        rc |= TiffIO_save_float2d(path, img, S->W, S->H);
    }
    snprintf(path, sizeof path, "%s/snap_shift.tif", dir);
    rc |= TiffIO_save_float2d(path, S->shift, S->W, S->H);
    for (size_t i = 0; i < HW; i++) {
        const float v = S->conf[i] * 255.0f;
        u8[i] = (uint8_t)v;                                           /* astype(uint8): toward zero */
    }
    snprintf(path, sizeof path, "%s/snap_confidence.tif", dir);
    rc |= TiffIO_save(path, u8, 1, S->H, S->W);
    for (size_t i = 0; i < HW; i++) u8[i] = S->flag[i] ? 255 : 0;
    snprintf(path, sizeof path, "%s/snap_flag.tif", dir);
    rc |= TiffIO_save(path, u8, 1, S->H, S->W);
    for (size_t i = 0; i < HW; i++) u8[i] = S->limit[i] ? 255 : 0;
    snprintf(path, sizeof path, "%s/snap_limit.tif", dir);
    rc |= TiffIO_save(path, u8, 1, S->H, S->W);
    free(img);
    free(u8);
    double sc[2];
    meta_scale(meta_text, sc);
    snprintf(path, sizeof path, "%s/meta.json", dir);
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    char uuid[300];
    snprintf(uuid, sizeof uuid, "%s_snapped_dense", name);
    fprintf(f, "{\n \"format\": \"tifxyz\",\n \"type\": \"seg\",\n \"uuid\": ");
    json_str(f, uuid);
    fprintf(f, ",\n \"scale\": [%.17g, %.17g],\n", sc[0], sc[1]);
    if (S->n_dense)
        fprintf(f, " \"bbox\": [[%.9g, %.9g, %.9g], [%.9g, %.9g, %.9g]],\n", (double)mn[2], (double)mn[1], (double)mn[0],
                (double)mx[2], (double)mx[1], (double)mx[0]);
    fprintf(f, " \"snapped_from\": ");
    json_str(f, name);
    fprintf(f, ",\n \"snap_convention_offset\": %.17g,\n \"label_snap\": %s,\n \"source_meta\": %s\n}\n", S->c_off,
            provenance_json ? provenance_json : "null", meta_text && meta_text[0] ? meta_text : "null");
    rc |= fclose(f) != 0;
    return rc ? -1 : 0;
}

/* ------------------------------------------------------------------ the zarr */

static int zarr_box(void *ctx, const long *zs, int nz, const long *ys, int ny, const long *xs, int nx, uint8_t *out)
{
    ZarrU8 *z = (ZarrU8 *)ctx;
    for (int a = 0; a < nz; a++)
        for (int b = 0; b < ny; b++) {
            uint8_t *o = out + ((size_t)a * (size_t)ny + (size_t)b) * (size_t)nx;
            for (int c = 0; c < nx; c++) o[c] = ZarrU8_get(z, zs[a], ys[b], xs[c]);
        }
    return 0;
}

int LabelSnapSeg_open_zarr(LabelSnapVol *vol, const char *root, int threads)
{
    memset(vol, 0, sizeof *vol);
    if (threads < 1) threads = 1;
    ZarrU8 *z = (ZarrU8 *)calloc((size_t)threads, sizeof(ZarrU8));
    vol->ctx = (void **)calloc((size_t)threads, sizeof(void *));
    if (!z || !vol->ctx) {
        free(z);
        free(vol->ctx);
        vol->ctx = NULL;
        return -1;
    }
    if (ZarrU8_open(&z[0], root) != 0) {
        fprintf(stderr, "label_snap: %s is not an uncompressed uint8 zarr v2 (<root>/0/.zarray)\n", root);
        free(z);
        free(vol->ctx);
        vol->ctx = NULL;
        return -1;
    }
    for (int t = 1; t < threads; t++)
        if (ZarrU8_clone(&z[t], &z[0]) != 0) {
            for (int u = 0; u < t; u++) ZarrU8_close(&z[u]);
            free(z);
            free(vol->ctx);
            vol->ctx = NULL;
            return -1;
        }
    for (int t = 0; t < threads; t++) vol->ctx[t] = &z[t];
    for (int d = 0; d < 3; d++) vol->shape[d] = z[0].shape[d];
    vol->raw = zarr_box;
    vol->n_ctx = threads;
    return 0;
}

void LabelSnapSeg_close_zarr(LabelSnapVol *vol)
{
    if (!vol->ctx) return;
    ZarrU8 *z = (ZarrU8 *)vol->ctx[0];
    for (int t = vol->n_ctx - 1; t >= 0; t--) ZarrU8_close((ZarrU8 *)vol->ctx[t]);
    free(z);
    free(vol->ctx);
    memset(vol, 0, sizeof *vol);
}

/* ------------------------------------------------------------------ selftest */

typedef struct {
    const uint8_t *v;
    long dims[3];
} SegMem;

static int seg_mem_box(void *ctx, const long *zs, int nz, const long *ys, int ny, const long *xs, int nx, uint8_t *out)
{
    const SegMem *m = (const SegMem *)ctx;
    for (int a = 0; a < nz; a++)
        for (int b = 0; b < ny; b++)
            for (int c = 0; c < nx; c++)
                out[((size_t)a * (size_t)ny + (size_t)b) * (size_t)nx + (size_t)c] =
                    m->v[((size_t)zs[a] * (size_t)m->dims[1] + (size_t)ys[b]) * (size_t)m->dims[2] + (size_t)xs[c]];
    return 0;
}

static uint32_t seg_lcg(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

int LabelSnapSeg_selftest(void)
{
    int fails = 0;
    /* 1. windows: snap_segment.tile_windows on a 300 x 250 grid, everything valid: cores 106, windows +-27 */
    {
        const int H = 300, W = 250;
        uint8_t *ok = (uint8_t *)malloc((size_t)H * W);
        if (!ok) return 1;
        memset(ok, 1, (size_t)H * W);
        LabelSnapWin w[16];
        const int n = tile_windows(ok, H, W, w, 16);
        /* rows 0, 106, 212 x columns 0, 106, 212 = 9 windows; the middle one is rows 79..239, columns 79..239 */
        if (n != 9 || w[4].r0 != 79 || w[4].r1 != 239 || w[4].c0 != 79 || w[4].c1 != 239 || w[8].r1 != 300 ||
            w[8].c1 != 250 || w[8].cr1 != 300 || w[0].r0 != 0 || w[0].r1 != 133) {
            fprintf(stderr, "label_snap_seg: windows %d (%d %d %d %d)\n", n, w[4].r0, w[4].r1, w[4].c0, w[4].c1);
            fails++;
        }
        /* a core with fewer than 4 vertices with a normal is skipped */
        memset(ok, 0, (size_t)H * W);
        ok[0] = ok[1] = ok[2] = 1;
        ok[(size_t)200 * W + 200] = ok[(size_t)200 * W + 201] = ok[(size_t)201 * W + 200] = ok[(size_t)201 * W + 201] = 1;
        if (tile_windows(ok, H, W, NULL, 0) != 1) {
            fprintf(stderr, "label_snap_seg: the window rule (>= 4 in the core)\n");
            fails++;
        }
        free(ok);
    }
    /* 2. blend ramps = np.linspace(1/28, 1, 28) / np.linspace(1, 1/28, 28) stored float32 */
    {
        float w[160];
        blend_weights(160, 27, 27, w);
        const float lo1 = (float)(1.0 / 28.0 + 1.0 * ((1.0 - 1.0 / 28.0) / 27.0));
        if (w[0] != (float)(1.0 / 28.0) || w[1] != lo1 || w[27] != 1.0f || w[80] != 1.0f || w[132] != 1.0f ||
            w[159] != (float)(1.0 / 28.0)) {
            fprintf(stderr, "label_snap_seg: blend ramp %g %g %g %g\n", w[0], w[1], w[27], w[159]);
            fails++;
        }
        float v[106];
        blend_weights(106, 0, 0, v);
        for (int i = 0; i < 106; i++)
            if (v[i] != 1.0f) {
                fails++;
                break;
            }
    }
    /* 3. a synthetic segment end to end: a flat sheet (papyrus z <= 39, gap above, so the face is z 39.5) under a
     *    180 x 170 grid at 3 voxels a vertex. The mesh sits 1.5 voxels inside the papyrus, a patch of it 3.5: the
     *    segment's face offset comes out +1.5 (the mesh keeps its own convention), the patch moves out by 2 to the
     *    rest's depth, the rest stays; the blend has no seams (the windows overlap across the patch) */
    {
        const int H = 180, W = 170;
        const long vd[3] = {80, (long)H * 3 + 60, (long)W * 3 + 60};
        uint8_t *vox = (uint8_t *)malloc((size_t)vd[0] * (size_t)vd[1] * (size_t)vd[2]);
        float *P = (float *)malloc((size_t)H * W * 3 * sizeof(float));
        uint8_t *valid = (uint8_t *)malloc((size_t)H * W);
        if (!vox || !P || !valid) return 1;
        uint32_t seed = 11u;
        for (long z = 0; z < vd[0]; z++)
            for (size_t yx = 0; yx < (size_t)vd[1] * (size_t)vd[2]; yx++)
                vox[(size_t)z * (size_t)vd[1] * (size_t)vd[2] + yx] = (uint8_t)(z < 40 ? 150 + seg_lcg(&seed) % 7 : 50 + seg_lcg(&seed) % 7);
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++) {
                const size_t i = (size_t)r * W + c;
                const int patch = r >= 90 && r < 130 && c >= 95 && c < 135;    /* across the windows' overlaps */
                P[i * 3 + 0] = patch ? 36.0f : 38.0f;
                P[i * 3 + 1] = 30.0f + 3.0f * (float)r;
                P[i * 3 + 2] = 30.0f + 3.0f * (float)c;
                valid[i] = 1;
            }
        SegMem mem = {vox, {vd[0], vd[1], vd[2]}};
        void *ctx[4] = {&mem, &mem, &mem, &mem};
        LabelSnapVol vol = {{vd[0], vd[1], vd[2]}, seg_mem_box, ctx, 4};
        Arena_T arena = Arena_new();
        LabelSnapSeg S;
        if (LabelSnapSeg_run(arena, &S, P, valid, H, W, +1, &vol, 4, NULL) != 0) {
            fprintf(stderr, "label_snap_seg: the synthetic segment failed\n");
            fails++;
        } else {
            double mx_dev = 0;
            long n = 0;
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++) {
                    const size_t i = (size_t)r * W + c;
                    if (!S.vd[i]) continue;
                    n++;
                    const int inner = r >= 96 && r < 124 && c >= 101 && c < 129;          /* 6 samples into the patch */
                    const int outer = r < 82 || r >= 138 || c < 87 || c >= 143;           /* 8 samples out of it */
                    if (!inner && !outer) continue;
                    const double dev = fabs((double)S.dense[i * 3] - 38.0);
                    if (dev > mx_dev) mx_dev = dev;
                }
            if (fabs(S.c_off - 1.5) > 0.26 || n < (long)H * W / 2 || mx_dev > 0.26 || S.n_failed || S.n_wins != 4) {
                fprintf(stderr, "label_snap_seg: synthetic segment: offset %.3f (want 1.5), %ld dense, max |z - 38| %.3f, "
                        "%ld failed, %d windows\n", S.c_off, n, mx_dev, S.n_failed, S.n_wins);
                fails++;
            }
            /* the tifxyz round trip under selftest/ */
            char dir[512];
            if (ves_selftest_dir(dir, sizeof dir, "label_snap_seg") == 0) {
                if (LabelSnapSeg_write_dense(&S, dir, "synthetic", "{\"scale\": [0.333333333, 0.333333333]}", NULL) != 0) {
                    fprintf(stderr, "label_snap_seg: writing the dense tifxyz failed\n");
                    fails++;
                } else {
                    char sub[700];
                    snprintf(sub, sizeof sub, "%s/synthetic_snapped_dense.tifxyz", dir);
                    float *P2 = NULL;
                    uint8_t *v2 = NULL;
                    int H2 = 0, W2 = 0;
                    char *meta = NULL;
                    if (LabelSnapSeg_read_tifxyz(arena, sub, &P2, &v2, &H2, &W2, &meta) != 0 || H2 != H || W2 != W ||
                        !meta || !strstr(meta, "0.333333")) {
                        fprintf(stderr, "label_snap_seg: the dense tifxyz does not read back\n");
                        fails++;
                    } else {
                        size_t bad = 0;
                        for (size_t i = 0; i < (size_t)H * W; i++) {
                            bad += v2[i] != S.vd[i];
                            if (v2[i] && memcmp(&P2[i * 3], &S.dense[i * 3], 3 * sizeof(float)) != 0) bad++;
                        }
                        if (bad) {
                            fprintf(stderr, "label_snap_seg: %zu samples differ after the round trip\n", bad);
                            fails++;
                        }
                    }
                    free(meta);
                }
                if (!fails) ves_selftest_clean(dir);
            }
        }
        Arena_dispose(&arena);
        free(vox);
        free(P);
        free(valid);
    }
    fprintf(stderr, "  label_snap_seg selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}
