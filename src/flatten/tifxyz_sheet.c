/* tifxyz_sheet.c -- see tifxyz_sheet.h. */
#include "tifxyz_sheet.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/tiff_io.h"
#include "../common/ves_platform.h"

#define TXS_N (2 * TXS_HALF_VOX + 1)                     /* depths of a profile */
#define TXS_PAD ((int)(TXS_CAP_VOX + 0.999))              /* the slab holds this many more either side: a moved
                                                          * surface still sees TXS_HALF_VOX each way */
#define TXS_NS (TXS_N + 2 * TXS_PAD)                      /* depths sampled once from the CT */
#define TXS_EPS_W 1e-4f                                   /* a window with less data than this share has no mean */

/* ------------------------------------------------------------ small tools */

static int txs_valid(const float *pos, size_t plane, size_t i)
{
    return pos[i] > -0.5f && pos[plane + i] > -0.5f && pos[2 * plane + i] > -0.5f;
}

/* A fixed-bin histogram for percentiles (values clamped into [lo, hi)). */
typedef struct TxsHist {
    double lo, hi, sum_abs, max_abs;
    size_t n, nb;
    size_t *bin;
} TxsHist;

static void txs_hist_init(Arena_T arena, TxsHist *h, double lo, double hi, size_t nb)
{
    memset(h, 0, sizeof *h);
    h->lo = lo;
    h->hi = hi;
    h->nb = nb;
    h->bin = (size_t *)ARENA_CALLOC(arena, nb, sizeof(size_t));
}

static void txs_hist_add(TxsHist *h, double v)
{
    double f = (v - h->lo) / (h->hi - h->lo) * (double)h->nb;
    size_t b = 0;
    if (f < 0.0) f = 0.0;
    b = (size_t)f;
    if (b >= h->nb) b = h->nb - 1;
    h->bin[b]++;
    h->n++;
    h->sum_abs += fabs(v);
    if (fabs(v) > h->max_abs) h->max_abs = fabs(v);
}

static double txs_hist_pct(const TxsHist *h, double p)
{
    const double want = p / 100.0 * (double)h->n;
    double acc = 0.0;
    size_t b = 0;
    if (h->n == 0) return 0.0;
    for (b = 0; b < h->nb; b++) {
        const double c = (double)h->bin[b];
        if (acc + c >= want && c > 0.0) {
            const double f = (want - acc) / c;
            return h->lo + ((double)b + f) * (h->hi - h->lo) / (double)h->nb;
        }
        acc += c;
    }
    return h->hi;
}

static double txs_hist_share_over(const TxsHist *h, double v)
{
    double f = (v - h->lo) / (h->hi - h->lo) * (double)h->nb;
    size_t b = 0, over = 0, k = 0;
    if (h->n == 0) return 0.0;
    if (f < 0.0) f = 0.0;
    b = (size_t)f;
    for (k = b + 1; k < h->nb; k++) over += h->bin[k];
    return (double)over / (double)h->n;
}

static void txs_hist_out(const TxsHist *h, TifxyzSheetPct *o)
{
    o->p01 = txs_hist_pct(h, 1.0);
    o->p05 = txs_hist_pct(h, 5.0);
    o->p25 = txs_hist_pct(h, 25.0);
    o->p50 = txs_hist_pct(h, 50.0);
    o->p75 = txs_hist_pct(h, 75.0);
    o->p95 = txs_hist_pct(h, 95.0);
    o->p99 = txs_hist_pct(h, 99.0);
}

/* A normalized Gaussian kernel of radius ceil(4 sigma) (at least 1): 2 * rad + 1 floats from the arena. */
static int txs_kernel(Arena_T arena, double sigma, float **kern)
{
    int rad = (int)ceil(4.0 * sigma), k = 0;
    double sum = 0.0;
    float *g = NULL;
    if (rad < 1) rad = 1;
    g = (float *)ARENA_ALLOC(arena, (size_t)(2 * rad + 1) * sizeof(float));
    for (k = -rad; k <= rad; k++) sum += exp(-0.5 * (double)k * (double)k / (sigma * sigma));
    for (k = -rad; k <= rad; k++) g[k + rad] = (float)(exp(-0.5 * (double)k * (double)k / (sigma * sigma)) / sum);
    *kern = g;
    return rad;
}

/* dst = src convolved with the separable kernel, zero outside the w x h image.  tmp: w * h floats; dst may be src. */
static void txs_blur(const float *src, float *dst, float *tmp, size_t w, size_t h, const float *kern, int rad)
{
    long yy = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (yy = 0; yy < (long)h; yy++) {
        const float *s = src + (size_t)yy * w;
        float *t = tmp + (size_t)yy * w;
        long d = 0;
        memset(t, 0, w * sizeof(float));
        for (d = -(long)rad; d <= (long)rad; d++) {
            const float k = kern[d + rad];
            const long x0 = d < 0 ? -d : 0, x1 = d > 0 ? (long)w - d : (long)w;
            long x = 0;
            for (x = x0; x < x1; x++) t[x] += k * s[x + d];
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (yy = 0; yy < (long)h; yy++) {
        float *o = dst + (size_t)yy * w;
        long a = yy - rad, b = yy + rad, d = 0;
        if (a < 0) a = 0;
        if (b > (long)h - 1) b = (long)h - 1;
        memset(o, 0, w * sizeof(float));
        for (d = a; d <= b; d++) {
            const float k = kern[d - yy + rad];
            const float *t = tmp + (size_t)d * w;
            size_t x = 0;
            for (x = 0; x < w; x++) o[x] += k * t[x];
        }
    }
}

/* The move's bound: x / (1 + (|x| / cap)^6)^(1/6), cap = TXS_CAP_VOX (the fine stage: TXS_FINE_CAP_VOX).  Continuous and odd; the identity to 2% up to
 * 3.5 vox (3 -> 2.98, 4 -> 3.85), 5.3 at 6 and under the cap everywhere.  (tanh shortened ordinary moves: 3 -> 2.69.) */
static double txs_bound_cap(double x, double cap)
{
    const double r = fabs(x) / cap, r2 = r * r;
    return x / pow(1.0 + r2 * r2 * r2, 1.0 / 6.0);
}

/* ------------------------------------------------------------ faces of a profile */

/* The faces of a profile a[0..n): depths k + 0.5 + sub-voxel offset (in samples from a[0]) where the step
 * g[k] = a[k + 1] - a[k] is a local minimum of at least min_step, with a crest (the maximum of a[k - reach .. k]) at
 * least min_prom above the trough (the minimum of a[k .. k + reach]).  Up to max_faces, outward first.  Returns
 * their number. */
static int txs_profile_faces(const float *a, int n, double min_step, double min_prom, int reach, float *face,
                             int max_faces)
{
    int k = 0, nf = 0;
    for (k = 1; k + 2 < n && nf < max_faces; k++) {
        const double g0 = (double)a[k] - (double)a[k - 1], g1 = (double)a[k + 1] - (double)a[k];
        const double g2 = (double)a[k + 2] - (double)a[k + 1];
        double crest = 0.0, trough = 0.0, den = 0.0, off = 0.0;
        int j = 0;
        if (!(g1 <= g0 && g1 < g2 && g1 <= -min_step)) continue;
        crest = (double)a[k];
        for (j = k - reach < 0 ? 0 : k - reach; j <= k; j++)
            if ((double)a[j] > crest) crest = (double)a[j];
        trough = (double)a[k];
        for (j = k; j <= k + reach && j < n; j++)
            if ((double)a[j] < trough) trough = (double)a[j];
        if (crest - trough < min_prom) continue;
        den = g0 - 2.0 * g1 + g2;
        off = fabs(den) > 1e-6 ? 0.5 * (g0 - g2) / den : 0.0;
        if (off < -0.5) off = -0.5;
        if (off > 0.5) off = 0.5;
        face[nf++] = (float)((double)k + 0.5 + off);
    }
    return nf;
}

/* ------------------------------------------------------------ the lattice */

typedef struct TxsLat {
    size_t w, h, n;
    int s;
    float *p[3];        /* the lattice nodes' positions (z, y, x); undefined where !valid */
    float *d[3];        /* inward unit direction of the smoothed positions; 0 where none */
    uint8_t *valid;     /* the grid node under the lattice node is valid */
    uint8_t *has_dir;
} TxsLat;

static void txs_lattice(Arena_T arena, const float *pos, size_t W, size_t H, int stride, TxsLat *L)
{
    const size_t plane = W * H;
    size_t i = 0, j = 0;
    int k = 0;
    memset(L, 0, sizeof *L);
    L->s = stride > 0 ? stride : 1;
    L->w = (W + (size_t)L->s - 1) / (size_t)L->s;
    L->h = (H + (size_t)L->s - 1) / (size_t)L->s;
    L->n = L->w * L->h;
    for (k = 0; k < 3; k++) {
        L->p[k] = (float *)ARENA_CALLOC(arena, L->n, sizeof(float));
        L->d[k] = (float *)ARENA_CALLOC(arena, L->n, sizeof(float));
    }
    L->valid = (uint8_t *)ARENA_CALLOC(arena, L->n, 1);
    L->has_dir = (uint8_t *)ARENA_CALLOC(arena, L->n, 1);
    for (i = 0; i < L->h; i++)
        for (j = 0; j < L->w; j++) {
            const size_t q = i * L->w + j, g = (i * (size_t)L->s) * W + j * (size_t)L->s;
            if (!txs_valid(pos, plane, g)) continue;
            L->valid[q] = 1;
            for (k = 0; k < 3; k++) L->p[k][q] = pos[(size_t)k * plane + g];
        }
}

/* The inward directions: normalize(dP/dcol x dP/drow) in (z, y, x) order of the positions smoothed over sigma_px
 * grid nodes (a Gaussian over the valid nodes), central differences, one-sided where a neighbour has no smoothed
 * position. */
static void txs_directions(Arena_T arena, TxsLat *L, double sigma_px)
{
    const Arena_Mark mark = Arena_save(arena);
    float *sp[3], *wsum = NULL, *tmp = NULL, *kern = NULL;
    const int rad = txs_kernel(arena, sigma_px / (double)L->s, &kern);
    size_t q = 0;
    long ii = 0;
    int k = 0;
    wsum = (float *)ARENA_ALLOC(arena, L->n * sizeof(float));
    tmp = (float *)ARENA_ALLOC(arena, L->n * sizeof(float));
    for (q = 0; q < L->n; q++) wsum[q] = L->valid[q] ? 1.0f : 0.0f;
    txs_blur(wsum, wsum, tmp, L->w, L->h, kern, rad);
    for (k = 0; k < 3; k++) {
        sp[k] = (float *)ARENA_ALLOC(arena, L->n * sizeof(float));
        for (q = 0; q < L->n; q++) sp[k][q] = L->valid[q] ? L->p[k][q] : 0.0f;
        txs_blur(sp[k], sp[k], tmp, L->w, L->h, kern, rad);
        for (q = 0; q < L->n; q++) sp[k][q] = wsum[q] > TXS_EPS_W ? sp[k][q] / wsum[q] : 0.0f;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (ii = 0; ii < (long)L->h; ii++) {
        const size_t i = (size_t)ii;
        size_t j = 0;
        for (j = 0; j < L->w; j++) {
            const size_t c = i * L->w + j;
            size_t a = c, b = c;
            double du[3], dv[3], n[3], len = 0.0;
            int m = 0;
            if (!(wsum[c] > TXS_EPS_W)) continue;
            a = (j > 0 && wsum[c - 1] > TXS_EPS_W) ? c - 1 : c;
            b = (j + 1 < L->w && wsum[c + 1] > TXS_EPS_W) ? c + 1 : c;
            if (a == b) continue;
            for (m = 0; m < 3; m++) du[m] = (double)sp[m][b] - (double)sp[m][a];
            a = (i > 0 && wsum[c - L->w] > TXS_EPS_W) ? c - L->w : c;
            b = (i + 1 < L->h && wsum[c + L->w] > TXS_EPS_W) ? c + L->w : c;
            if (a == b) continue;
            for (m = 0; m < 3; m++) dv[m] = (double)sp[m][b] - (double)sp[m][a];
            n[0] = du[1] * dv[2] - du[2] * dv[1];
            n[1] = du[2] * dv[0] - du[0] * dv[2];
            n[2] = du[0] * dv[1] - du[1] * dv[0];
            len = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (len < 1e-9) continue;
            for (m = 0; m < 3; m++) L->d[m][c] = (float)(n[m] / len);
            L->has_dir[c] = 1;
        }
    }
    Arena_restore(arena, mark);
}

/* ------------------------------------------------------------ one face per ray, by continuity */

/* The face of a ray (nf >= 1 offsets) nearest to `at`. */
static float txs_nearest_face(const float *face, int nf, float at)
{
    float best = face[0];
    int k = 0;
    for (k = 1; k < nf; k++)
        if (fabsf(face[k] - at) < fabsf(best - at)) best = face[k];
    return best;
}

/* A binary min-heap of lattice nodes by key[node]. */
typedef struct TxsHeap {
    uint32_t *node;
    size_t n;
    const float *key;
} TxsHeap;

static void txs_heap_push(TxsHeap *h, uint32_t q)
{
    size_t i = h->n++;
    while (i > 0) {
        const size_t p = (i - 1) / 2;
        if (h->key[h->node[p]] <= h->key[q]) break;
        h->node[i] = h->node[p];
        i = p;
    }
    h->node[i] = q;
}

static uint32_t txs_heap_pop(TxsHeap *h)
{
    const uint32_t top = h->node[0], last = h->node[--h->n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= h->n) break;
        if (c + 1 < h->n && h->key[h->node[c + 1]] < h->key[h->node[c]]) c++;
        if (h->key[last] <= h->key[h->node[c]]) break;
        h->node[i] = h->node[c];
        i = c;
    }
    if (h->n > 0) h->node[i] = last;
    return top;
}

/* chosen[q] = the offset of ray q's face on the sheet's OWN face, NaN where it has none.  The rays whose nearest
 * face lies within TXS_SEED_VOX of `start` (the surface's typical distance to its face) are taken first.  From the
 * taken rays, the nearest to the start first, a neighbouring ray's face is taken when it lies within TXS_LINK_VOX of
 * the taken one: the same face going on.  A bump of the surface off its sheet is reached that way, step by step,
 * however far it goes; another band's face behind a rim with no face, or a jump away, is never reached (measured on
 * candidate 2: 90% of neighbouring faces differ by less than 0.11 vox, 1.2% by more than 2, 0.2% lie between 0.6 and
 * 2).  Where the SURFACE itself changes bands, both bands' faces are taken, each on its side, and the neighbouring
 * rays that disagree there are the caller's count of seams.  Returns the number of rays chosen; *n_seed. */
static size_t txs_flood(Arena_T arena, const TxsLat *L, const float *face, const uint8_t *nface, double start,
                        float *chosen, size_t *n_seed)
{
    const Arena_Mark mark = Arena_save(arena);
    float *key = (float *)ARENA_ALLOC(arena, L->n * sizeof(float));
    TxsHeap h;
    size_t q = 0, n_chosen = 0;
    assert(L->n < 0xffffffffu);
    h.node = (uint32_t *)ARENA_ALLOC(arena, L->n * sizeof(uint32_t));
    h.n = 0;
    h.key = key;
    *n_seed = 0;
    for (q = 0; q < L->n; q++) {
        float e = 0.0f;
        chosen[q] = NAN;
        key[q] = 0.0f;
        if (nface[q] == 0) continue;
        e = txs_nearest_face(face + q * (size_t)TXS_MAX_FACES, (int)nface[q], (float)start);
        if (fabs((double)e - start) > TXS_SEED_VOX) continue;
        chosen[q] = e;
        key[q] = (float)fabs((double)e - start);
        txs_heap_push(&h, (uint32_t)q);
        (*n_seed)++;
    }
    while (h.n > 0) {
        const size_t c = (size_t)txs_heap_pop(&h), i = c / L->w, j = c % L->w;
        size_t nb[4];
        int k = 0, nn = 0;
        n_chosen++;
        if (j > 0) nb[nn++] = c - 1;
        if (j + 1 < L->w) nb[nn++] = c + 1;
        if (i > 0) nb[nn++] = c - L->w;
        if (i + 1 < L->h) nb[nn++] = c + L->w;
        for (k = 0; k < nn; k++) {
            const size_t b = nb[k];
            float f = 0.0f;
            if (nface[b] == 0 || !isnan(chosen[b])) continue;
            f = txs_nearest_face(face + b * (size_t)TXS_MAX_FACES, (int)nface[b], chosen[c]);
            if (fabsf(f - chosen[c]) > (float)TXS_LINK_VOX) continue;
            chosen[b] = f;
            key[b] = (float)fabs((double)f - start);
            txs_heap_push(&h, (uint32_t)b);
        }
    }
    Arena_restore(arena, mark);
    return n_chosen;
}

/* ------------------------------------------------------------ the run */

/* The profile value of lattice node q at depth index k (0..TXS_N) of a surface moved by mv vox along the ray:
 * the slab at t = k - TXS_HALF_VOX + mv, linear between its samples. */
static float txs_slab_at(const uint8_t *slab, size_t n, size_t q, int k, float mv)
{
    const float t = (float)(k + TXS_PAD) + mv;
    int k0 = (int)floorf(t);
    float f = 0.0f;
    if (k0 < 0) k0 = 0;
    if (k0 > TXS_NS - 2) k0 = TXS_NS - 2;
    f = t - (float)k0;
    if (f < 0.0f) f = 0.0f;
    if (f > 1.0f) f = 1.0f;
    return (1.0f - f) * (float)slab[(size_t)k0 * n + q] + f * (float)slab[(size_t)(k0 + 1) * n + q];
}

int TifxyzSheet_run(Arena_T arena, CubeTable *ct, const float *pos_in, float *pos_out, size_t W, size_t H,
                    const TifxyzSheetOpts *opts, TifxyzSheetStats *st, float *field_out, float *move_out)
{
    const size_t plane = W * H;
    const int verbose = opts != NULL ? opts->verbose : 0;
    const int fine = opts != NULL ? opts->fine : 0;
    /* the grid's node spacing: the sheet's scales are in vox (those of a 1-vox grid) */
    const double nvx = opts != NULL && opts->node_vox > 0.0 ? opts->node_vox : 1.0;
    const uint8_t *frozen = opts != NULL ? opts->frozen : NULL;
    const uint8_t *refm = opts != NULL && opts->reference != NULL ? opts->reference : frozen;
    const double ramp_vox = opts != NULL && opts->ramp_vox > 0.0 ? opts->ramp_vox : 0.0;
    const double sig_px = (fine ? TXS_FINE_SIGMA_PX : TXS_SIGMA_PX) / nvx;
    const double wide_px = (fine ? TXS_FINE_WIDE_SIGMA_PX : TXS_WIDE_SIGMA_PX) / nvx;
    const int stride = (int)lround((double)TXS_STRIDE / nvx) > 0 ? (int)lround((double)TXS_STRIDE / nvx) : 1;
    double inset = opts != NULL ? opts->inset_vox : 0.0;
    const double cap_vox = fine ? TXS_FINE_CAP_VOX : TXS_CAP_VOX;
    const double t_start = ves_clock_sec();
    TifxyzSheetStats local;
    TxsLat L;
    Arena_Mark mark;
    uint8_t *slab = NULL, *full = NULL, *nface = NULL;
    float *avg = NULL, *den = NULL, *tmp = NULL, *plane_src = NULL, *face = NULL, *field = NULL, *numer = NULL;
    float *denom = NULL, *kern = NULL, *acc = NULL, *mv = NULL, *chosen = NULL;
    TxsHist hres, hfield, hmove, hslope, hstart;
    double t0 = 0.0, start = 0.0;
    size_t i = 0, q = 0, n_valid = 0;
    long rr = 0;
    int k = 0, rad = 0;

    if (st == NULL) st = &local;
    memset(st, 0, sizeof *st);
    if (arena == NULL || ct == NULL || pos_in == NULL || pos_out == NULL) return -1;
    st->n_nodes = plane;
    if (pos_out != pos_in) memcpy(pos_out, pos_in, 3 * plane * sizeof(float));
    if (field_out != NULL)
        for (i = 0; i < plane; i++) field_out[i] = NAN;
    if (move_out != NULL)
        for (i = 0; i < plane; i++) move_out[i] = NAN;
    for (i = 0; i < plane; i++) n_valid += (size_t)txs_valid(pos_in, plane, i);
    st->n_valid = n_valid;
    st->inset_used = inset;
    if (frozen != NULL)
        for (i = 0; i < plane; i++) st->n_frozen += (size_t)(frozen[i] && txs_valid(pos_in, plane, i));
    if (W < 2 || H < 2 || n_valid == 0) return 0;                 /* nothing to read: the grid stays */

    mark = Arena_save(arena);
    txs_lattice(arena, pos_in, W, H, stride, &L);
    txs_directions(arena, &L, TXS_NORMAL_SIGMA_PX / nvx);
    st->lat_w = L.w;
    st->lat_h = L.h;

    /* 1. the slab, once: TXS_NS depths along every lattice ray */
    t0 = ves_clock_sec();
    slab = (uint8_t *)ARENA_CALLOC(arena, (size_t)TXS_NS * L.n, 1);
    full = (uint8_t *)ARENA_CALLOC(arena, L.n, 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (rr = 0; rr < (long)L.h; rr++) {
        size_t j = 0;
        for (j = 0; j < L.w; j++) {
            const size_t c = (size_t)rr * L.w + j;
            int kk = 0, ok = 1;
            if (!L.valid[c] || !L.has_dir[c]) continue;
            for (kk = 0; kk < TXS_NS; kk++) {
                const double t = (double)(kk - TXS_PAD - TXS_HALF_VOX);
                const double v = sample_trilinear(ct, (double)L.p[0][c] + t * (double)L.d[0][c],
                                                  (double)L.p[1][c] + t * (double)L.d[1][c],
                                                  (double)L.p[2][c] + t * (double)L.d[2][c]);
                if (v < 0.0) {
                    ok = 0;
                    break;
                }
                slab[(size_t)kk * L.n + c] = (uint8_t)(v + 0.5 > 255.0 ? 255.0 : v + 0.5);
            }
            full[c] = (uint8_t)ok;
        }
    }
    for (q = 0; q < L.n; q++) st->n_lattice += full[q];
    for (k = 0; k < TXS_N; k++) {
        double sum = 0.0;
        for (q = 0; q < L.n; q++)
            if (full[q]) sum += (double)slab[(size_t)(k + TXS_PAD) * L.n + q];
        st->mean_before[k] = st->n_lattice > 0 ? sum / (double)st->n_lattice : 0.0;
    }
    st->sec_slab = ves_clock_sec() - t0;
    if (verbose)
        fprintf(stderr, "[tifxyz_sheet] lattice %zu x %zu (every %d nodes): %zu rays with a complete profile of %zu valid "
                        "(%.1fs)\n", L.w, L.h, L.s, st->n_lattice, n_valid, st->sec_slab);
    if (st->n_lattice == 0) {
        Arena_restore(arena, mark);
        st->sec_total = ves_clock_sec() - t_start;
        return 0;                                                  /* no CT under the grid: it stays */
    }

    avg = (float *)ARENA_ALLOC(arena, (size_t)TXS_N * L.n * sizeof(float));
    den = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    tmp = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    plane_src = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    face = (float *)ARENA_ALLOC(arena, L.n * (size_t)TXS_MAX_FACES * sizeof(float));
    nface = (uint8_t *)ARENA_CALLOC(arena, L.n, 1);
    field = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    numer = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    denom = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    chosen = (float *)ARENA_ALLOC(arena, L.n * sizeof(float));
    acc = (float *)ARENA_CALLOC(arena, L.n, sizeof(float));       /* the move so far, before the bound */
    mv = (float *)ARENA_CALLOC(arena, L.n, sizeof(float));        /* the bounded move the surface stands at */

    /* the data weight of the averaging, once */
    rad = txs_kernel(arena, sig_px / (double)L.s, &kern);
    for (q = 0; q < L.n; q++) den[q] = full[q] ? 1.0f : 0.0f;
    txs_blur(den, den, tmp, L.w, L.h, kern, rad);

    for (st->passes = 0; st->passes < TXS_OUTER_ITERS; st->passes++) {
        const int pass = st->passes;
        double step_sum = 0.0;
        size_t step_n = 0;
        /* 2. every depth averaged along the sheet, at the surface's present place on each ray */
        t0 = ves_clock_sec();
        for (k = 0; k < TXS_N; k++) {
            float *a = avg + (size_t)k * L.n;
            long qq = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (qq = 0; qq < (long)L.n; qq++)
                plane_src[qq] = full[qq] ? txs_slab_at(slab, L.n, (size_t)qq, k, mv[qq]) : 0.0f;
            txs_blur(plane_src, a, tmp, L.w, L.h, kern, rad);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (qq = 0; qq < (long)L.n; qq++) a[qq] = den[qq] > TXS_EPS_W ? a[qq] / den[qq] : 0.0f;
        }
        st->sec_average += ves_clock_sec() - t0;

        /* 3. the faces of every ray's averaged profile (after 1/4, 1/2, 1/4 along the depth) */
        t0 = ves_clock_sec();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (rr = 0; rr < (long)L.h; rr++) {
            size_t j = 0;
            for (j = 0; j < L.w; j++) {
                const size_t c = (size_t)rr * L.w + j;
                float a[TXS_N], s[TXS_N];
                int kk = 0;
                nface[c] = 0;
                if (!full[c]) continue;
                for (kk = 0; kk < TXS_N; kk++) a[kk] = avg[(size_t)kk * L.n + c];
                s[0] = a[0];
                s[TXS_N - 1] = a[TXS_N - 1];
                for (kk = 1; kk + 1 < TXS_N; kk++) s[kk] = 0.25f * a[kk - 1] + 0.5f * a[kk] + 0.25f * a[kk + 1];
                nface[c] = (uint8_t)txs_profile_faces(s, TXS_N, TXS_MIN_STEP, TXS_MIN_PROM, TXS_CREST_REACH,
                                                      face + c * (size_t)TXS_MAX_FACES, TXS_MAX_FACES);
                for (kk = 0; kk < (int)nface[c]; kk++) face[c * (size_t)TXS_MAX_FACES + (size_t)kk] -= (float)TXS_HALF_VOX;
            }
        }
        st->sec_faces += ves_clock_sec() - t0;

        /* 4. one face per ray, by continuity from the faces nearest the surface's typical place */
        t0 = ves_clock_sec();
        {
            const Arena_Mark m2 = Arena_save(arena);
            float *wk = NULL, *fk = NULL;
            const int wrad = txs_kernel(arena, wide_px / (double)L.s, &wk);
            const int frad = txs_kernel(arena, sig_px / (double)L.s, &fk);
            size_t n_seed = 0, n_chosen = 0;
            long qq = 0;
            txs_hist_init(arena, &hstart, -TXS_START_REACH_VOX, TXS_START_REACH_VOX, 2400);
            /* with frozen nodes the start is THEIR typical distance to their nearest face: the flood seeds on the frozen
             * sheet and carries its face into the rest by continuity, and the rest is seated as the frozen nodes stand
             * (the inset); with none on a face, every ray's */
            for (k = refm != NULL ? 0 : 1; k < 2 && hstart.n == 0; k++)
                for (q = 0; q < L.n; q++) {
                    float e = 0.0f;
                    if (nface[q] == 0) continue;
                    if (k == 0) {
                        const size_t li = q / L.w, lj = q % L.w;
                        if (!refm[(li * (size_t)L.s) * W + lj * (size_t)L.s]) continue;
                    }
                    e = txs_nearest_face(face + q * (size_t)TXS_MAX_FACES, (int)nface[q], 0.0f);
                    if (fabs((double)e) < TXS_START_REACH_VOX) txs_hist_add(&hstart, (double)e);
                }
            start = hstart.n > 0 ? txs_hist_pct(&hstart, 50.0) : inset;   /* no face at all: no move */
            if (refm != NULL && pass == 0 && hstart.n > 0) {
                inset = start;
                st->inset_used = inset;
            }
            if (!fine) {
                n_chosen = txs_flood(arena, &L, face, nface, start, chosen, &n_seed);
            } else {
                /* the fine stage: the band is the sheet stage's; each ray takes its face nearest the start when that
                 * lies within TXS_FINE_REACH_VOX of it, and none otherwise (the field carries it) */
                for (q = 0; q < L.n; q++) {
                    float e = 0.0f;
                    chosen[q] = NAN;
                    if (nface[q] == 0) continue;
                    e = txs_nearest_face(face + q * (size_t)TXS_MAX_FACES, (int)nface[q], (float)start);
                    if (fabs((double)e - start) > TXS_FINE_REACH_VOX) continue;
                    chosen[q] = e;
                    n_chosen++;
                }
                n_seed = n_chosen;
            }
            /* the field: the chosen faces' Gaussian mean at the sheet's scale; where that window holds few or none, a
             * wider one's; where that holds none either, the start (TXS_PRIOR_W = the share of a full window at which
             * the two count alike: a continuous hand-over, no threshold) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (qq = 0; qq < (long)L.n; qq++) {
                const int have = !isnan(chosen[qq]);
                numer[qq] = have ? chosen[qq] : 0.0f;
                denom[qq] = have ? 1.0f : 0.0f;
            }
            txs_blur(numer, field, tmp, L.w, L.h, wk, wrad);
            txs_blur(denom, plane_src, tmp, L.w, L.h, wk, wrad);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (qq = 0; qq < (long)L.n; qq++)
                field[qq] = (field[qq] + (float)(TXS_PRIOR_W * start)) / (plane_src[qq] + (float)TXS_PRIOR_W);
            txs_blur(numer, numer, tmp, L.w, L.h, fk, frad);
            txs_blur(denom, denom, tmp, L.w, L.h, fk, frad);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (qq = 0; qq < (long)L.n; qq++)
                field[qq] = (numer[qq] + (float)TXS_PRIOR_W * field[qq]) / (denom[qq] + (float)TXS_PRIOR_W);
            if (pass == 0) {
                size_t with_face = 0;
                st->n_seed = n_seed;
                st->n_chosen = n_chosen;
                for (q = 0; q < L.n; q++) {
                    const size_t li = q / L.w, lj = q % L.w;
                    with_face += nface[q] > 0;
                    if (isnan(chosen[q])) continue;
                    st->n_seams += lj + 1 < L.w && !isnan(chosen[q + 1]) && fabsf(chosen[q + 1] - chosen[q]) > (float)TXS_LINK_VOX;
                    st->n_seams += li + 1 < L.h && !isnan(chosen[q + L.w]) && fabsf(chosen[q + L.w] - chosen[q]) > (float)TXS_LINK_VOX;
                }
                st->n_unreached = with_face - n_chosen;
            }
            Arena_restore(arena, m2);
        }
        st->sec_field += ves_clock_sec() - t0;
        if (pass == 0) {
            st->start_vox = start;
            for (q = 0; q < L.n; q++) {
                if (!full[q]) continue;
                st->faces_none += nface[q] == 0;
                st->faces_one += nface[q] == 1;
                st->faces_many += nface[q] > 1;
            }
        }
        /* 5. the surface moves by the field less the inset; the bound applies to the whole move */
        for (q = 0; q < L.n; q++) {
            const float before = mv[q];
            acc[q] += field[q] - (float)inset;
            mv[q] = (float)txs_bound_cap((double)acc[q], cap_vox);
            if (full[q]) {
                step_sum += fabs((double)mv[q] - (double)before);
                step_n++;
            }
        }
        st->pass_step[pass] = step_n > 0 ? step_sum / (double)step_n : 0.0;
        st->pass_start[pass] = start;
        if (verbose)
            fprintf(stderr, "[tifxyz_sheet] pass %d: the face %+.2f vox from the surface at the median; mean |step| %.3f "
                            "vox\n", pass + 1, start, st->pass_step[pass]);
        if (st->pass_step[pass] < TXS_STEP_TOL) {
            st->passes++;
            break;
        }
    }

    /* the chosen faces against the field (on the last pass's profiles): what the sheet scale leaves of them */
    {
        const Arena_Mark m2 = Arena_save(arena);
        txs_hist_init(arena, &hres, 0.0, 16.0, 3200);
        txs_hist_init(arena, &hfield, -16.0, 16.0, 6400);
        for (q = 0; q < L.n; q++) {
            if (!full[q]) continue;
            txs_hist_add(&hfield, (double)mv[q] + inset);          /* where the face lies from the INPUT surface */
            if (!isnan(chosen[q])) txs_hist_add(&hres, fabs((double)chosen[q] - (double)field[q]));
        }
        txs_hist_out(&hfield, &st->field);
        st->res_p50 = txs_hist_pct(&hres, 50.0);
        st->res_p90 = txs_hist_pct(&hres, 90.0);
        st->res_p99 = txs_hist_pct(&hres, 99.0);
        st->res_share_over_1p5 = txs_hist_share_over(&hres, 1.5);
        st->res_share_over_3 = txs_hist_share_over(&hres, 3.0);
        Arena_restore(arena, m2);
    }

    /* the move carried to every node (bilinear between the lattice rays) and applied along its inward direction;
     * frozen nodes stay, and with a ramp the move rises continuously with the distance from them */
    {
        const Arena_Mark m2 = Arena_save(arena);
        float *gm = (float *)ARENA_ALLOC(arena, plane * sizeof(float));
        float *dist = NULL;
        txs_hist_init(arena, &hmove, -16.0, 16.0, 6400);
        txs_hist_init(arena, &hslope, 0.0, 4.0, 4000);
        if (frozen != NULL && ramp_vox > 0.0) {
            /* the distance along the grid to the nearest frozen valid node, vox: a two-pass chamfer (1, sqrt 2) */
            const float a1 = (float)nvx, a2 = (float)(nvx * 1.41421356237);
            size_t r = 0, cc = 0;
            dist = (float *)ARENA_ALLOC(arena, plane * sizeof(float));
            for (i = 0; i < plane; i++) dist[i] = frozen[i] && txs_valid(pos_in, plane, i) ? 0.0f : 3.0e38f;
            for (r = 0; r < H; r++)
                for (cc = 0; cc < W; cc++) {
                    const size_t g = r * W + cc;
                    float d = dist[g];
                    if (cc > 0 && dist[g - 1] + a1 < d) d = dist[g - 1] + a1;
                    if (r > 0) {
                        if (dist[g - W] + a1 < d) d = dist[g - W] + a1;
                        if (cc > 0 && dist[g - W - 1] + a2 < d) d = dist[g - W - 1] + a2;
                        if (cc + 1 < W && dist[g - W + 1] + a2 < d) d = dist[g - W + 1] + a2;
                    }
                    dist[g] = d;
                }
            for (r = H; r-- > 0;)
                for (cc = W; cc-- > 0;) {
                    const size_t g = r * W + cc;
                    float d = dist[g];
                    if (cc + 1 < W && dist[g + 1] + a1 < d) d = dist[g + 1] + a1;
                    if (r + 1 < H) {
                        if (dist[g + W] + a1 < d) d = dist[g + W] + a1;
                        if (cc + 1 < W && dist[g + W + 1] + a2 < d) d = dist[g + W + 1] + a2;
                        if (cc > 0 && dist[g + W - 1] + a2 < d) d = dist[g + W - 1] + a2;
                    }
                    dist[g] = d;
                }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (rr = 0; rr < (long)H; rr++) {
            const size_t r = (size_t)rr;
            const double fi = (double)r / (double)L.s;
            size_t i0 = (size_t)fi, i1 = 0, c = 0;
            double ti = 0.0;
            if (i0 > L.h - 1) i0 = L.h - 1;
            i1 = i0 + 1 < L.h ? i0 + 1 : i0;
            ti = i1 > i0 ? fi - (double)i0 : 0.0;
            for (c = 0; c < W; c++) {
                const size_t g = r * W + c;
                const double fj = (double)c / (double)L.s;
                size_t j0 = (size_t)fj, j1 = 0, corner[4];
                double tj = 0.0, wgt[4], m = 0.0, n[3] = { 0.0, 0.0, 0.0 }, wn = 0.0, len = 0.0;
                int a = 0, b = 0;
                gm[g] = NAN;
                if (!txs_valid(pos_in, plane, g)) continue;
                if (frozen != NULL && frozen[g]) continue;                 /* it stays where it is */
                if (j0 > L.w - 1) j0 = L.w - 1;
                j1 = j0 + 1 < L.w ? j0 + 1 : j0;
                tj = j1 > j0 ? fj - (double)j0 : 0.0;
                corner[0] = i0 * L.w + j0;
                corner[1] = i0 * L.w + j1;
                corner[2] = i1 * L.w + j0;
                corner[3] = i1 * L.w + j1;
                wgt[0] = (1.0 - ti) * (1.0 - tj);
                wgt[1] = (1.0 - ti) * tj;
                wgt[2] = ti * (1.0 - tj);
                wgt[3] = ti * tj;
                for (a = 0; a < 4; a++) {
                    m += wgt[a] * (double)mv[corner[a]];
                    if (L.has_dir[corner[a]]) {
                        for (b = 0; b < 3; b++) n[b] += wgt[a] * (double)L.d[b][corner[a]];
                        wn += wgt[a];
                    }
                }
                len = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if (wn <= 0.0 || len < 1e-6) continue;             /* no direction near this node: it stays */
                if (dist != NULL) {                                /* the ramp: smoothstep of the distance from the frozen nodes */
                    const double t = (double)dist[g] / ramp_vox < 1.0 ? (double)dist[g] / ramp_vox : 1.0;
                    m *= t * t * (3.0 - 2.0 * t);
                }
                gm[g] = (float)m;
                for (b = 0; b < 3; b++)
                    pos_out[(size_t)b * plane + g] = (float)((double)pos_in[(size_t)b * plane + g] + m * n[b] / len);
            }
        }
        for (i = 0; i < plane; i++) {
            const size_t r = i / W, c = i % W;
            if (isnan(gm[i])) continue;
            txs_hist_add(&hmove, (double)gm[i]);
            if (move_out != NULL) move_out[i] = gm[i];
            if (field_out != NULL) field_out[i] = gm[i] + (float)inset;
            if (c + 1 < W && !isnan(gm[i + 1])) {
                const double s = fabs((double)gm[i] - (double)gm[i + 1]);
                txs_hist_add(&hslope, s);
                if (s > st->slope_max) st->slope_max = s;
            }
            if (r + 1 < H && !isnan(gm[i + W])) {
                const double s = fabs((double)gm[i] - (double)gm[i + W]);
                txs_hist_add(&hslope, s);
                if (s > st->slope_max) st->slope_max = s;
            }
        }
        txs_hist_out(&hmove, &st->move);
        st->move_abs_mean = hmove.n > 0 ? hmove.sum_abs / (double)hmove.n : 0.0;
        st->move_abs_max = hmove.max_abs;
        st->n_moved = hmove.n;
        st->slope_p50 = txs_hist_pct(&hslope, 50.0);
        st->slope_p90 = txs_hist_pct(&hslope, 90.0);
        st->slope_p99 = txs_hist_pct(&hslope, 99.0);
        Arena_restore(arena, m2);
    }
    Arena_restore(arena, mark);
    st->sec_total = ves_clock_sec() - t_start;
    if (verbose && frozen != NULL)
        fprintf(stderr, "[tifxyz_sheet] %zu frozen nodes stay; the others are seated %+.2f vox from their face, as the frozen ones "
                        "stand from theirs (median), the move ramped over %.1f vox from them\n", st->n_frozen, st->inset_used, ramp_vox);
    if (verbose)
        fprintf(stderr, "[tifxyz_sheet] %d pass%s: faces on %.1f%% of the rays (one %.1f%%, more %.1f%%); the sheet's own "
                        "face on %.1f%% (seeds %.1f%%; %.1f%% hold only faces it does not reach; %zu seams); the face %+.2f "
                        "vox from the input at the median (p05 %+.2f, p95 %+.2f); moved p50 %+.2f (p01 %+.2f, p99 %+.2f), "
                        "slope p90 %.3f p99 %.3f max %.3f vox per node (%.1fs)\n",
                st->passes, st->passes == 1 ? "" : "es",
                100.0 * (double)(st->faces_one + st->faces_many) / (double)st->n_lattice,
                100.0 * (double)st->faces_one / (double)st->n_lattice, 100.0 * (double)st->faces_many / (double)st->n_lattice,
                100.0 * (double)st->n_chosen / (double)st->n_lattice, 100.0 * (double)st->n_seed / (double)st->n_lattice,
                100.0 * (double)st->n_unreached / (double)st->n_lattice, st->n_seams,
                st->field.p50, st->field.p05, st->field.p95, st->move.p50, st->move.p01, st->move.p99, st->slope_p90,
                st->slope_p99, st->slope_max, st->sec_total);
    return 0;
}

/* ------------------------------------------------------------ turned-over quads */

/* 1 when the triangle (a, b, c) of grid nodes faces against d: its normal (b - a) x (c - a) in (z, y, x) order, as
 * txs_directions. */
static int txs_tri_against(const float *pos, size_t plane, size_t a, size_t b, size_t c, const float *d)
{
    double u[3], v[3], n[3];
    int m = 0;
    for (m = 0; m < 3; m++) {
        u[m] = (double)pos[(size_t)m * plane + b] - (double)pos[(size_t)m * plane + a];
        v[m] = (double)pos[(size_t)m * plane + c] - (double)pos[(size_t)m * plane + a];
    }
    n[0] = u[1] * v[2] - u[2] * v[1];
    n[1] = u[2] * v[0] - u[0] * v[2];
    n[2] = u[0] * v[1] - u[1] * v[0];
    return n[0] * (double)d[0] + n[1] * (double)d[1] + n[2] * (double)d[2] < 0.0;
}

int TifxyzSheet_turned(Arena_T arena, float *pos, size_t W, size_t H, int take_out, TifxyzSheetTurnStats *st)
{
    const size_t plane = W * H;
    TifxyzSheetTurnStats local;
    int pass = 0;
    /* (the lattice, its directions and the quad flags are scratch of each pass: Arena_save / Arena_restore) */

    if (st == NULL) st = &local;
    memset(st, 0, sizeof *st);
    if (arena == NULL || pos == NULL) return -1;
    if (W < 2 || H < 2) return 0;
    /* Taking a fold's nodes out changes the smoothed normal round it, and a quad beside it can then face against the
     * sheet (measured 2026-11-18: 3% as many again after one pass on candidates 1 and 2).  The pass repeats on what is
     * left until it finds none, TXS_TURN_PASSES times at most; the count of the last pass is in the stats. */
    for (pass = 0; pass < (take_out ? TXS_TURN_PASSES : 1); pass++) {
        const Arena_Mark mark = Arena_save(arena);
        TxsLat L;
        uint8_t *turned = NULL;
        size_t quads = 0, nturned = 0, dropped = 0;
        long rr = 0;
        txs_lattice(arena, pos, W, H, TXS_STRIDE, &L);
        txs_directions(arena, &L, TXS_TURN_SIGMA_PX);
        turned = (uint8_t *)ARENA_CALLOC(arena, plane, 1);          /* per quad, at its first node (r, c) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : quads, nturned)
#endif
        for (rr = 0; rr < (long)H - 1; rr++) {
            const size_t r = (size_t)rr;
            size_t c = 0;
            for (c = 0; c + 1 < W; c++) {
                const size_t g = r * W + c, q = (r / (size_t)L.s) * L.w + c / (size_t)L.s;
                float d[3];
                if (!L.has_dir[q] || !txs_valid(pos, plane, g) || !txs_valid(pos, plane, g + 1) ||
                    !txs_valid(pos, plane, g + W) || !txs_valid(pos, plane, g + W + 1)) continue;
                d[0] = L.d[0][q];
                d[1] = L.d[1][q];
                d[2] = L.d[2][q];
                quads++;
                /* its two triangles, both wound as dP/dcol x dP/drow */
                if (txs_tri_against(pos, plane, g, g + 1, g + W, d) ||
                    txs_tri_against(pos, plane, g + W + 1, g + W, g + 1, d)) {
                    turned[g] = 1;
                    nturned++;
                }
            }
        }
        /* a node of a turned quad is taken out: read from the up to four quads it belongs to, so no row writes another's */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : dropped)
#endif
        for (rr = 0; rr < (take_out ? (long)H : 0); rr++) {
            const size_t r = (size_t)rr;
            size_t c = 0;
            for (c = 0; c < W; c++) {
                const size_t g = r * W + c;
                int hit = turned[g] != 0;
                if (c > 0 && turned[g - 1]) hit = 1;
                if (r > 0 && turned[g - W]) hit = 1;
                if (r > 0 && c > 0 && turned[g - W - 1]) hit = 1;
                if (!hit) continue;
                pos[g] = pos[plane + g] = pos[2 * plane + g] = -1.0f;
                dropped++;
            }
        }
        Arena_restore(arena, mark);
        if (pass == 0) st->quads = quads;
        st->turned_quads += nturned;
        st->dropped_nodes += dropped;
        st->passes = pass + 1;
        st->last_pass_turned = nturned;
        if (nturned == 0) break;
    }
    return 0;
}

/* ------------------------------------------------------------ selftest */

#define TXS_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "  FAIL: %s (line %d)\n", (msg), __LINE__); \
            fails++; \
        } \
    } while (0)

enum { TXS_T_CHUNK = 128, TXS_T_SIDE = 104 };

/* the test's pockets: where the seam between the two plies is open */
static int txs_t_pocket(int z, int x)
{
    return (z >= 24 && z < 54 && x >= 66 && x < 78) || (z >= 74 && z < 86 && x >= 60 && x < 92) ||
           (z >= 30 && z < 38 && x >= 22 && x < 30) || (z >= 88 && z < 100 && x >= 24 && x < 36);
}

/* ... and the patch where the sheet and the next wrap inward are fused (no gap: no face) */
static int txs_t_fused(int z, int x)
{
    return z >= 58 && z < 80 && x >= 24 && x < 46;
}

/* A W x H grid with rows along +z and columns along +x (inward = +y) at y = base + amp * sin(pi r / H) *
 * cos(pi c / W): half a wave across the grid each way, a drift at the sheet's scale (a 208-node wave, of which one
 * pass corrects 79% and three 99%); nodes (10..12, 10..12) are a hole. */
static void txs_t_grid(float *pos, size_t W, size_t H, double base, double amp)
{
    const size_t plane = W * H;
    size_t r = 0, c = 0;
    for (r = 0; r < H; r++)
        for (c = 0; c < W; c++) {
            const size_t i = r * W + c;
            const double bump = amp * sin(3.14159265358979323846 * (double)r / (double)H) *
                                cos(3.14159265358979323846 * (double)c / (double)W);
            if (r >= 10 && r < 13 && c >= 10 && c < 13) {
                pos[i] = pos[plane + i] = pos[2 * plane + i] = -1.0f;
                continue;
            }
            pos[i] = (float)(8 + r);
            pos[plane + i] = (float)(base + bump);
            pos[2 * plane + i] = (float)(8 + c);
        }
}

int TifxyzSheet_selftest(void)
{
    char root[256], dir[300], path[512];
    const size_t W = TXS_T_SIDE, H = TXS_T_SIDE, n = W * H, plane = n;
    Arena_T arena = Arena_new();
    uint8_t *vol = (uint8_t *)malloc((size_t)TXS_T_CHUNK * TXS_T_CHUNK * TXS_T_CHUNK);
    float *pos = (float *)malloc(3 * n * sizeof(float)), *out = (float *)malloc(3 * n * sizeof(float));
    float *mv = (float *)malloc(n * sizeof(float)), *fld = (float *)malloc(n * sizeof(float));
    float corners[6] = { 8.0f, 2.0f, 8.0f, 8.0f + TXS_T_SIDE, 100.0f, 8.0f + TXS_T_SIDE };
    CubeTable ct;
    TifxyzSheetOpts o;
    TifxyzSheetStats st;
    size_t i = 0;
    int fails = 0, z = 0, y = 0, x = 0;

    fprintf(stderr, "[selftest] tifxyz_sheet\n");
    ves_selftest_dir(root, sizeof root, "tifxyz_sheet");
    snprintf(dir, sizeof dir, "%s/raw", root);
    if (vol == NULL || pos == NULL || out == NULL || mv == NULL || fld == NULL) {
        free(vol); free(pos); free(out); free(mv); free(fld);
        Arena_dispose(&arena);
        return 1;
    }
    /* Along +y (inward): the outer wrap y 8..14; a 3 vox gap; the sheet's verso ply y 18..21, its seam y 22..23 (bright
     * where the plies are bonded, dark 40 in the pockets), its recto ply y 24..27: the sheet's inward face at y 27.5;
     * a 3 vox gap y 28..30 (bright in the fused patch); the next wrap y 31..38.  A pocket's outer wall (the verso
     * ply's inward face, y 21.5) is a face of the same kind 6 vox outward of the true one. */
    for (z = 0; z < TXS_T_CHUNK; z++)
        for (y = 0; y < TXS_T_CHUNK; y++)
            for (x = 0; x < TXS_T_CHUNK; x++) {
                int v = 20;
                if (y >= 8 && y <= 14) v = 200;
                if (y >= 18 && y <= 27) v = (y == 22 || y == 23) && txs_t_pocket(z, x) ? 40 : 200;
                if (y >= 28 && y <= 30 && txs_t_fused(z, x)) v = 200;
                if (y >= 31 && y <= 38) v = 200;
                if (y >= 70 && y <= 112) v = 200;                  /* a solid block: papyrus with no face in it */
                vol[((size_t)z * TXS_T_CHUNK + (size_t)y) * TXS_T_CHUNK + (size_t)x] = (uint8_t)v;
            }
    snprintf(path, sizeof path, "%s/z00000_y00000_x00000.tif", dir);
    ves_ensure_parent_dir(path);
    TXS_CHECK(TiffIO_save(path, vol, TXS_T_CHUNK, TXS_T_CHUNK, TXS_T_CHUNK) == 0, "fixture write");
    free(vol);
    TXS_CHECK(cubetable_init(&ct, arena, dir, TXS_T_CHUNK, corners, 2, 30.0) == 0, "cubetable init");
    cubetable_prewarm_all(&ct);

    /* 0. the control: what a per-node nearest edge does here.  The grid drifts between y 23.8 and 25.0 (in the recto
     * ply and the seam's level); on its own unaveraged profile a node over a pocket has the pocket's wall nearer than
     * the sheet's face wherever it stands outward of y 24.5 */
    txs_t_grid(pos, W, H, 24.4, 0.6);
    {
        size_t jumped = 0, in_pocket = 0;
        for (i = 0; i < n; i++) {
            float a[TXS_N], f[TXS_MAX_FACES];
            int k = 0, nf = 0;
            if (pos[i] < -0.5f) continue;
            if (!txs_t_pocket((int)pos[i], (int)pos[2 * plane + i])) continue;
            in_pocket++;
            for (k = 0; k < TXS_N; k++)
                a[k] = (float)sample_trilinear(&ct, (double)pos[i], (double)pos[plane + i] + (double)(k - TXS_HALF_VOX),
                                               (double)pos[2 * plane + i]);
            nf = txs_profile_faces(a, TXS_N, TXS_MIN_STEP, TXS_MIN_PROM, TXS_CREST_REACH, f, TXS_MAX_FACES);
            if (nf > 0 && txs_nearest_face(f, nf, (float)TXS_HALF_VOX) - (float)TXS_HALF_VOX < -1.0f) jumped++;
        }
        fprintf(stderr, "  control: %zu of %zu nodes over a pocket have the pocket's wall as their nearest edge\n", jumped,
                in_pocket);
        TXS_CHECK(in_pocket > 500 && jumped * 5 > in_pocket, "a per-node nearest edge takes the pocket's wall (the fault)");
    }

    /* 0b. the continuity rule on a made-up lattice of faces (no CT): the sheet's own face 2 vox inward everywhere,
     * rising smoothly to 7 vox in a bump (the surface bulging off its sheet); a second face 9 vox outward on every ray
     * (the previous wrap's); a patch A where the own face is missing behind a rim with no face at all, and a patch B
     * where it is missing with the other face right beside (a jump).  The bump must be taken to its top; in A and B
     * nothing may be taken. */
    {
        enum { S = 80 };
        TxsLat TL;
        float *tf = (float *)malloc((size_t)S * S * TXS_MAX_FACES * sizeof(float));
        float *tc = (float *)malloc((size_t)S * S * sizeof(float));
        uint8_t *tn = (uint8_t *)calloc((size_t)S * S, 1);
        size_t seeds = 0, taken = 0, bump_ok = 0, bump_n = 0, wrong = 0, in_a = 0, in_b = 0;
        int r = 0, c = 0;
        memset(&TL, 0, sizeof TL);
        TL.w = TL.h = S;
        TL.n = (size_t)S * S;
        TL.s = TXS_STRIDE;
        if (tf != NULL && tc != NULL && tn != NULL) {
            for (r = 0; r < S; r++)
                for (c = 0; c < S; c++) {
                    const size_t q = (size_t)r * S + (size_t)c;
                    const double d2 = (double)((r - 20) * (r - 20) + (c - 55) * (c - 55));
                    const float own = (float)(2.0 + 5.0 * exp(-d2 / (2.0 * 8.0 * 8.0)));
                    const int a_core = r >= 52 && r < 66 && c >= 12 && c < 26;
                    const int a_rim = !a_core && r >= 49 && r < 69 && c >= 9 && c < 29;
                    const int b_core = r >= 50 && r < 64 && c >= 50 && c < 64;
                    int nf = 0;
                    if (a_rim) continue;                                  /* no face at all */
                    tf[q * TXS_MAX_FACES + (size_t)nf++] = -7.0f;         /* the other band's, outward first */
                    if (!a_core && !b_core) tf[q * TXS_MAX_FACES + (size_t)nf++] = own;
                    tn[q] = (uint8_t)nf;
                }
            taken = txs_flood(arena, &TL, tf, tn, 2.0, tc, &seeds);
            for (r = 0; r < S; r++)
                for (c = 0; c < S; c++) {
                    const size_t q = (size_t)r * S + (size_t)c;
                    const double d2 = (double)((r - 20) * (r - 20) + (c - 55) * (c - 55));
                    const int a_core = r >= 52 && r < 66 && c >= 12 && c < 26;
                    const int b_core = r >= 50 && r < 64 && c >= 50 && c < 64;
                    if (d2 < 64.0) {
                        bump_n++;
                        bump_ok += !isnan(tc[q]) && tc[q] > 4.0f;
                    }
                    if (!isnan(tc[q]) && tc[q] < 0.0f) wrong++;
                    in_a += a_core && !isnan(tc[q]);
                    in_b += b_core && !isnan(tc[q]);
                }
            fprintf(stderr, "  continuity: %zu seeds, %zu taken of %d; the bump's top %zu of %zu; other band's face taken %zu; "
                            "taken in the patch behind a faceless rim %zu, in the jump patch %zu\n", seeds, taken, S * S, bump_ok,
                    bump_n, wrong, in_a, in_b);
            TXS_CHECK(bump_n > 100 && bump_ok == bump_n, "a smooth bump is followed to its top");
            TXS_CHECK(wrong == 0 && in_a == 0 && in_b == 0, "another band's face is never taken");
            TXS_CHECK(seeds < taken && taken == (size_t)S * S - 400 - 196, "every ray with the own face is taken, no other");
        } else {
            TXS_CHECK(0, "continuity fixture allocation");
        }
        free(tf);
        free(tc);
        free(tn);
    }

    /* 1. the sheet's face minus the inset, through the pockets and over the fused patch; a smooth move */
    memset(&o, 0, sizeof o);
    o.inset_vox = TXS_INSET_VOX;
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, fld, mv) == 0, "run");
    {
        const double want = 27.5 - TXS_INSET_VOX;
        size_t nv = 0, off = 0, off_pocket = 0, npocket = 0, off_fused = 0, nfused = 0, holes = 0, bad_hole = 0;
        size_t nin = 0, off_in = 0, side = 0;
        double maxerr = 0.0, sum = 0.0, bias = 0.0, bias_in = 0.0, max_in = 0.0, max_side = 0.0;
        for (i = 0; i < n; i++) {
            const size_t r = i / W, c = i % W;
            const int inner = r >= 24 && r + 24 < H && c >= 24 && c + 24 < W;
            double e = 0.0, s = 0.0;
            if (pos[i] < -0.5f) {
                holes++;
                bad_hole += !(out[i] < -0.5f && out[plane + i] < -0.5f && out[2 * plane + i] < -0.5f);
                continue;
            }
            nv++;
            e = (double)out[plane + i] - want;
            bias += e;
            sum += fabs(e);
            if (fabs(e) > maxerr) maxerr = fabs(e);
            off += fabs(e) > 0.35;
            if (inner) {
                nin++;
                bias_in += e;
                off_in += fabs(e) > 0.35;
                if (fabs(e) > max_in) max_in = fabs(e);
            }
            if (txs_t_pocket((int)pos[i], (int)pos[2 * plane + i])) {
                npocket++;
                off_pocket += fabs(e) > 0.5;
            }
            if (txs_t_fused((int)pos[i], (int)pos[2 * plane + i])) {
                nfused++;
                off_fused += fabs(e) > 0.6;
            }
            /* the rays tilt with the surface (a slope of 0.04 here): a 3 vox move shifts a node by 0.1 vox along it */
            s = fabs((double)out[i] - (double)pos[i]) + fabs((double)out[2 * plane + i] - (double)pos[2 * plane + i]);
            if (s > max_side) max_side = s;
            side += s > 0.3;
        }
        fprintf(stderr, "  run: %d pass%s (first step %.3f), start %+.2f; y - %.1f: mean %+.3f, |.| mean %.3f max %.3f, over "
                        "0.35: %zu of %zu; away from the border: mean %+.3f, max %.3f, over 0.35: %zu of %zu; pockets over 0.5: "
                        "%zu of %zu; fused over 0.6: %zu of %zu; slope p99 %.3f max %.3f; sideways max %.3f; faces none %zu one "
                        "%zu more %zu; the sheet's own on %zu of %zu rays (%zu seeds, %zu unreached, %zu seams)\n", st.passes,
                st.passes == 1 ? "" : "es", st.pass_step[0], st.start_vox, want,
                bias / (double)nv, sum / (double)nv, maxerr, off, nv, bias_in / (double)nin, max_in, off_in, nin, off_pocket,
                npocket, off_fused, nfused, st.slope_p99, st.slope_max, max_side, st.faces_none, st.faces_one, st.faces_many,
                st.n_chosen, st.n_lattice, st.n_seed, st.n_unreached, st.n_seams);
        TXS_CHECK(holes == 9 && bad_hole == 0, "the hole is 9 nodes and stays invalid");
        TXS_CHECK(off_in * 50 < nin, "away from the border the surface lies on the face minus the inset (98% within 0.35 vox)");
        TXS_CHECK(off * 5 < nv && maxerr < 0.9, "at the border too (80% within 0.35 vox, none 0.9 off)");
        TXS_CHECK(off_pocket * 50 < npocket, "the nodes over a pocket stay on the sheet's face (no island)");
        TXS_CHECK(off_fused * 20 < nfused + 1, "the field carries across the fused patch");
        TXS_CHECK(st.slope_max < 0.12, "the move is smooth (no step between neighbours)");
        TXS_CHECK(side == 0, "a node moves along its ray");
        TXS_CHECK(st.n_valid == nv && st.n_moved == nv, "every valid node is counted and moved");
        TXS_CHECK(st.n_chosen * 10 > st.n_lattice * 9 && st.n_seams == 0, "the sheet's own face is taken on nearly every ray");
        TXS_CHECK(st.passes == 1 || st.pass_step[st.passes - 1] < st.pass_step[0], "the passes converge");
    }

    /* 2. on the face itself (inset 0), and idempotent there */
    o.inset_vox = 0.0;
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, NULL, NULL) == 0, "run, inset 0");
    {
        size_t nv = 0, off = 0, nin = 0, off_in = 0;
        double maxerr = 0.0;
        for (i = 0; i < n; i++) {
            const size_t r = i / W, c = i % W;
            const double e = fabs((double)out[plane + i] - 27.5);
            if (pos[i] < -0.5f) continue;
            nv++;
            off += e > 0.35;
            if (e > maxerr) maxerr = e;
            if (r >= 24 && r + 24 < H && c >= 24 && c + 24 < W) {
                nin++;
                off_in += e > 0.35;
            }
        }
        fprintf(stderr, "  inset 0: |y - 27.5| over 0.35: %zu of %zu, away from the border %zu of %zu; max %.3f\n", off, nv,
                off_in, nin, maxerr);
        TXS_CHECK(off_in * 50 < nin && off * 5 < nv && maxerr < 0.9, "inset 0 lands on the face");
        memcpy(pos, out, 3 * n * sizeof(float));
        TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, NULL, mv) == 0, "run again");
        fprintf(stderr, "  again: moved p50 %+.3f, mean |.| %.3f, |max| %.3f\n", st.move.p50, st.move_abs_mean, st.move_abs_max);
        /* a pass leaves what the sheet-scale window does not pass of the surface's own drift, most of it at the border
         * (its windows are one-sided): a second run goes on converging there, it does not start anything new */
        TXS_CHECK(st.move_abs_mean < 0.2 && st.move_abs_max < 0.6, "a second run barely moves the grid");
    }

    /* 3. a grid a wrap off keeps its own wrap: started on the NEXT wrap's level it takes that wrap's face (the snap
     * corrects where a sheet lies, it never changes the sheet) */
    txs_t_grid(pos, W, H, 36.5, 0.6);
    o.inset_vox = 0.0;
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, NULL, NULL) == 0, "run, next wrap");
    {
        size_t nv = 0, off = 0, nin = 0, off_in = 0;
        double maxerr = 0.0;
        for (i = 0; i < n; i++) {
            const size_t r = i / W, c = i % W;
            const double e = fabs((double)out[plane + i] - 38.5);
            if (pos[i] < -0.5f) continue;
            nv++;
            off += e > 0.35;
            if (e > maxerr) maxerr = e;
            if (r >= 24 && r + 24 < H && c >= 24 && c + 24 < W) {
                nin++;
                off_in += e > 0.35;
            }
        }
        fprintf(stderr, "  next wrap: |y - 38.5| over 0.35: %zu of %zu, away from the border %zu of %zu; max %.3f\n", off, nv,
                off_in, nin, maxerr);
        TXS_CHECK(off_in * 50 < nin && off * 5 < nv && maxerr < 0.9, "a grid on the next wrap takes the next wrap's face");
    }

    /* 4. a grid inside the solid block sees no face: it does not move, whatever the inset */
    txs_t_grid(pos, W, H, 91.0, 1.0);
    o.inset_vox = TXS_INSET_VOX;
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, NULL, mv) == 0, "run, no face");
    {
        double maxd = 0.0;
        for (i = 0; i < 3 * n; i++)
            if (fabs((double)out[i] - (double)pos[i]) > maxd) maxd = fabs((double)out[i] - (double)pos[i]);
        fprintf(stderr, "  no face: faces none %zu of %zu rays, moved |max| %.4f\n", st.faces_none, st.n_lattice, maxd);
        TXS_CHECK(st.n_lattice > 0 && st.faces_none == st.n_lattice, "the solid block shows no face");
        TXS_CHECK(maxd < 1e-3, "a grid with no face does not move");
    }

    /* 5. trivial inputs: all invalid, and a grid with no CT under it */
    for (i = 0; i < 3 * n; i++) pos[i] = -1.0f;
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, fld, mv) == 0 && st.n_valid == 0, "all invalid: a no-op");
    TXS_CHECK(out[0] < -0.5f && isnan(mv[0]), "all invalid: nothing written but the markers");
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, 0, 0, &o, &st, NULL, NULL) == 0, "empty grid: a no-op");
    txs_t_grid(pos, W, H, 24.4, 0.6);
    for (i = 0; i < n; i++)
        if (pos[i] > -0.5f) pos[i] += 4000.0f;                     /* z far outside the fixture */
    TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &o, &st, NULL, NULL) == 0 && st.n_lattice == 0, "no CT: a no-op");
    TXS_CHECK(memcmp(pos, out, 3 * n * sizeof(float)) == 0, "no CT: the grid stays");
    TXS_CHECK(TifxyzSheet_run(NULL, &ct, pos, out, W, H, &o, &st, NULL, NULL) == -1, "bad arguments are refused");

    /* 6. turned-over quads.  (a) the waved grid with its hole, and (b) a steep bump on it (6 vox over a Gaussian of 3
     * nodes: slopes to 50 degrees), lose nothing; (c) a 10 x 10 patch laid mirrored (its columns in reverse order: the
     * grid folds there, dP/dcol x dP/drow points outward) loses the nodes of its turned quads and no node beyond one
     * node of the patch; (d) trivial inputs */
    {
        TifxyzSheetTurnStats ts;
        size_t r = 0, c = 0, nv0 = 0, nv1 = 0, inside_left = 0, outside_lost = 0, far_changed = 0;
        txs_t_grid(pos, W, H, 24.4, 0.6);
        memcpy(out, pos, 3 * n * sizeof(float));
        TXS_CHECK(TifxyzSheet_turned(arena, out, W, H, 1, &ts) == 0, "turned, the waved grid");
        TXS_CHECK(ts.quads > (W - 1) * (H - 1) * 9 / 10 && ts.turned_quads == 0 && ts.dropped_nodes == 0 &&
                  memcmp(pos, out, 3 * n * sizeof(float)) == 0, "a sheet that does not fold loses nothing");
        for (r = 0; r < H; r++)
            for (c = 0; c < W; c++) {
                const size_t g = r * W + c;
                const double dr = (double)r - 70.0, dc = (double)c - 30.0;
                if (pos[g] > -0.5f) pos[plane + g] += (float)(6.0 * exp(-0.5 * (dr * dr + dc * dc) / 9.0));
            }
        memcpy(out, pos, 3 * n * sizeof(float));
        TXS_CHECK(TifxyzSheet_turned(arena, out, W, H, 1, &ts) == 0 && ts.turned_quads == 0 && ts.dropped_nodes == 0,
                  "a steep bump is not a fold");
        for (r = 40; r < 50; r++)
            for (c = 40; c < 45; c++) {
                const size_t a = r * W + c, b = r * W + (89 - c);
                int m = 0;
                for (m = 0; m < 3; m++) {
                    const float t = pos[(size_t)m * plane + a];
                    pos[(size_t)m * plane + a] = pos[(size_t)m * plane + b];
                    pos[(size_t)m * plane + b] = t;
                }
            }
        memcpy(out, pos, 3 * n * sizeof(float));
        TXS_CHECK(TifxyzSheet_turned(arena, out, W, H, 0, &ts) == 0 && ts.turned_quads >= 81 && ts.turned_quads <= 121 &&
                  ts.dropped_nodes == 0 && ts.passes == 1 && memcmp(pos, out, 3 * n * sizeof(float)) == 0,
                  "counting only: the mirrored patch's quads are counted and the grid is left as it is");
        TXS_CHECK(TifxyzSheet_turned(arena, out, W, H, 1, &ts) == 0, "turned, the mirrored patch, taken out");
        for (r = 0; r < H; r++)
            for (c = 0; c < W; c++) {
                const size_t g = r * W + c;
                const int was = pos[g] > -0.5f, is = out[g] > -0.5f;
                const int near_patch = r >= 39 && r <= 50 && c >= 39 && c <= 50;
                nv0 += (size_t)was;
                nv1 += (size_t)is;
                if (r >= 41 && r <= 48 && c >= 41 && c <= 48 && is) inside_left++;
                if (was && !is && !near_patch) outside_lost++;
                if (is && (out[g] != pos[g] || out[plane + g] != pos[plane + g] || out[2 * plane + g] != pos[2 * plane + g]))
                    far_changed++;
            }
        fprintf(stderr, "  turned: %zu of %zu quads, %zu nodes taken out (%zu valid before, %zu after); %zu left inside the "
                        "patch, %zu lost beyond it, %zu kept nodes changed\n", ts.turned_quads, ts.quads, ts.dropped_nodes, nv0,
                nv1, inside_left, outside_lost, far_changed);
        TXS_CHECK(ts.turned_quads >= 81 && ts.turned_quads <= 121, "the mirrored patch's quads are turned over");
        TXS_CHECK(nv0 - nv1 == ts.dropped_nodes && ts.dropped_nodes >= 100 && ts.dropped_nodes <= 144,
                  "their nodes are taken out, counted once");
        TXS_CHECK(ts.passes >= 2 && ts.passes <= TXS_TURN_PASSES && ts.last_pass_turned == 0,
                  "the passes end on a grid with no turned quad");
        TXS_CHECK(inside_left == 0 && outside_lost == 0 && far_changed == 0,
                  "nothing of the patch stays, nothing beyond it goes, no kept node moves");
        memcpy(pos, out, 3 * n * sizeof(float));
        TXS_CHECK(TifxyzSheet_turned(arena, out, W, H, 1, &ts) == 0 && ts.turned_quads == 0 && ts.dropped_nodes == 0,
                  "a second run finds nothing more");
        for (i = 0; i < 3 * n; i++) pos[i] = -1.0f;
        TXS_CHECK(TifxyzSheet_turned(arena, pos, W, H, 1, &ts) == 0 && ts.quads == 0 && ts.dropped_nodes == 0,
                  "all invalid: a no-op");
        TXS_CHECK(TifxyzSheet_turned(arena, pos, 1, 1, 1, &ts) == 0 && TifxyzSheet_turned(arena, pos, 0, 0, 0, NULL) == 0,
                  "trivial grids: a no-op");
        TXS_CHECK(TifxyzSheet_turned(NULL, pos, W, H, 1, &ts) == -1 && TifxyzSheet_turned(arena, NULL, W, H, 0, &ts) == -1,
                  "bad arguments are refused");
    }

    /* 7. the fine stage.  A grid the sheet stage has placed (y = 26.0: the face at 27.5 less the inset) but standing
     * in terraces of +-1.2 vox, 52 nodes a side (a laid patch's chart pieces): the sheet stage's field cannot follow
     * them; the fine stage takes out over half of that relief away from the border (it follows relief wider than about
     * six of its sigmas: a checkerboard of 26 nodes loses a third, measured here 2026-11-18), and never moves a node
     * past its bound */
    {
        TifxyzSheetOpts f;
        double before = 0.0, after = 0.0, coarse = 0.0;
        size_t nn = 0, r = 0, c = 0;
        txs_t_grid(pos, W, H, 26.0, 0.0);
        for (r = 0; r < H; r++)
            for (c = 0; c < W; c++) {
                const size_t g = r * W + c;
                if (pos[g] > -0.5f) pos[plane + g] += (((r / 52) + (c / 52)) & 1) ? 1.2f : -1.2f;
            }
        memset(&f, 0, sizeof f);
        f.inset_vox = TXS_INSET_VOX;
        TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &f, &st, NULL, NULL) == 0, "run, terraces, the sheet stage");
        for (r = 24; r + 24 < H; r++)
            for (c = 24; c + 24 < W; c++) {
                const size_t g = r * W + c;
                if (pos[g] > -0.5f && !txs_t_fused((int)(8 + r), (int)(8 + c))) coarse += fabs((double)out[plane + g] - 26.0);
            }
        f.fine = 1;
        TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W, H, &f, &st, NULL, mv) == 0, "run, terraces, the fine stage");
        for (r = 24; r + 24 < H; r++)
            for (c = 24; c + 24 < W; c++) {
                const size_t g = r * W + c;
                if (!(pos[g] > -0.5f) || txs_t_fused((int)(8 + r), (int)(8 + c))) continue;
                before += fabs((double)pos[plane + g] - 26.0);
                after += fabs((double)out[plane + g] - 26.0);
                nn++;
            }
        fprintf(stderr, "  fine stage: terraces of 1.2 vox: mean |y - 26.0| %.3f before, %.3f after the sheet stage alone, %.3f "
                        "after the fine stage (%zu nodes away from the border and the fused patch); a face in reach on %zu of "
                        "%zu rays; |move| max %.3f\n", nn ? before / (double)nn : 0.0, nn ? coarse / (double)nn : 0.0,
                nn ? after / (double)nn : 0.0, nn, st.n_chosen, st.n_lattice, st.move_abs_max);
        TXS_CHECK(nn > 1000 && coarse > 0.7 * before, "the sheet stage leaves a terraced grid's relief (the control)");
        TXS_CHECK(after < 0.5 * before, "the fine stage takes out over half of it");
        TXS_CHECK(st.move_abs_max <= TXS_FINE_CAP_VOX + 1e-3, "the fine stage's move stays under its bound");
    }

    /* 8. frozen nodes and the node spacing (SheetLay_seat, 2026-11-18).  The left quarter of the grid is frozen at y 26.0
     * (1.5 vox outward of the sheet's face at 27.5); the rest falls from y 26.0 at its border to y 23.5 (4 vox outward)
     * over 16 vox, continuously.  The frozen nodes do not move at all; the inset is theirs; 40 vox and more from them (out
     * of the field's sheet-scale transition) the others end where the frozen ones stand (y 26.0); and the seat makes no
     * step the input did not have.  The same on a grid of 2-vox nodes (node_vox 2: a close-up lay's canvas) */
    {
        int pass2 = 0;
        for (pass2 = 0; pass2 < 2; pass2++) {
            const size_t step = pass2 ? 2 : 1, W2 = W / step, H2 = H / step, n2 = W2 * H2, cut = W2 / 4;
            uint8_t *fz = (uint8_t *)calloc(n2, 1);
            double far_err = 0.0, max_frozen_move = 0.0, worse = 0.0;
            size_t nfar = 0, r = 0, c = 0;
            TifxyzSheetOpts f;
            TXS_CHECK(fz != NULL, "frozen mask");
            if (fz == NULL) break;
            for (r = 0; r < H2; r++)
                for (c = 0; c < W2; c++) {
                    const size_t g = r * W2 + c;
                    const double d = c < cut ? 0.0 : (double)(c - cut) * (double)step / 16.0, t = d < 1.0 ? d : 1.0;
                    pos[g] = (float)(8 + r * step);
                    pos[n2 + g] = (float)(26.0 - 2.5 * t * t * (3.0 - 2.0 * t));
                    pos[2 * n2 + g] = (float)(8 + c * step);
                    fz[g] = (uint8_t)(c < cut);
                }
            memset(&f, 0, sizeof f);
            f.node_vox = (double)step;
            f.frozen = fz;
            f.ramp_vox = 12.0;
            TXS_CHECK(TifxyzSheet_run(arena, &ct, pos, out, W2, H2, &f, &st, NULL, NULL) == 0, "run, frozen quarter");
            for (r = 0; r < H2; r++)
                for (c = 0; c < W2; c++) {
                    const size_t g = r * W2 + c;
                    const int zz = (int)(8 + r * step), xx = (int)(8 + c * step);
                    if (fz[g]) {
                        const double dm = fabs((double)out[n2 + g] - (double)pos[n2 + g]) + fabs((double)out[g] - (double)pos[g]) +
                                          fabs((double)out[2 * n2 + g] - (double)pos[2 * n2 + g]);
                        if (dm > max_frozen_move) max_frozen_move = dm;
                    } else if ((double)(c - cut) * (double)step >= 40.0 && r * step >= 16 && r * step + 16 <= H && c * step + 10 <= W &&
                               !txs_t_fused(zz, xx) && !txs_t_pocket(zz, xx)) {
                        far_err += fabs((double)out[n2 + g] - 26.0);
                        nfar++;
                    }
                    if (c + 1 < W2 && r * step >= 16 && r * step + 16 <= H) {
                        const double dout = fabs((double)out[n2 + g + 1] - (double)out[n2 + g]);
                        const double din = fabs((double)pos[n2 + g + 1] - (double)pos[n2 + g]);
                        if (dout - din > worse) worse = dout - din;
                    }
                }
            fprintf(stderr, "  frozen quarter (nodes %zu vox apart): the frozen nodes moved at most %.4f vox; the inset taken from them "
                            "%+.2f vox; 40 vox and more from them the others end |y - 26.0| %.3f in the mean (%zu nodes); the seat "
                            "steepens a step between row neighbours by at most %.3f vox\n", step, max_frozen_move, st.inset_used,
                    nfar ? far_err / (double)nfar : -1.0, nfar, worse);
            TXS_CHECK(max_frozen_move == 0.0, "frozen nodes do not move");
            TXS_CHECK(fabs(st.inset_used - 1.5) < 0.35, "the inset is the frozen nodes' distance to their face");
            TXS_CHECK(nfar > 100 && far_err / (double)nfar < 0.35, "the others are seated as the frozen ones are");
            TXS_CHECK(worse < 0.25 * (double)step, "the seat makes no step of its own");
            free(fz);
        }
    }

    free(pos); free(out); free(mv); free(fld);
    Arena_dispose(&arena);
    if (fails == 0) ves_selftest_clean(root);
    fprintf(stderr, "[selftest] tifxyz_sheet %s (%d failure%s)\n", fails == 0 ? "PASS" : "FAIL", fails, fails == 1 ? "" : "s");
    return fails;
}
