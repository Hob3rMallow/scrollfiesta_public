#include "asm_level.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/mesh_bin.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"
#include "../flatten/sparse_solve.h"

#define ALV_PI 3.14159265358979323846
#define ALV_BINS 20

void AsmLevel_defaults(AsmLevelOpts *o)
{
    memset(o, 0, sizeof *o);
    o->seam_vox = ASM_LEVEL_SEAM_VOX;
    o->closed_px = ASM_LEVEL_CLOSED_PX;
    o->smooth = ASM_LEVEL_SMOOTH;
    o->seam_sat = ASM_LEVEL_SEAM_SAT;
    o->sample = ASM_LEVEL_SAMPLE;
}

static int alv_cmp_i32(const void *x, const void *y)
{
    int32_t a = *(const int32_t *)x, b = *(const int32_t *)y;
    return (a > b) - (a < b);
}

static int alv_cmp_double(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

typedef struct AlvCell { uint64_t key; uint32_t v; } AlvCell;

static int alv_cmp_cell(const void *x, const void *y)
{
    const AlvCell *a = (const AlvCell *)x, *b = (const AlvCell *)y;
    if (a->key != b->key) return (a->key > b->key) - (a->key < b->key);
    return (a->v > b->v) - (a->v < b->v);
}

/* key = chart pair; lo / hi = their vertices; d0 = uv[lo] - uv[hi] in the input layout (the seam's certified offset,
 * kept, turned with the charts: two nearest vertices of two meshes need not coincide) */
typedef struct AlvPair { uint64_t key; uint32_t lo, hi; double du0, dv0; } AlvPair;

static int alv_cmp_pair(const void *x, const void *y)
{
    const AlvPair *a = (const AlvPair *)x, *b = (const AlvPair *)y;
    if (a->key != b->key) return (a->key > b->key) - (a->key < b->key);
    if (a->lo != b->lo) return (a->lo > b->lo) - (a->lo < b->lo);
    return (a->hi > b->hi) - (a->hi < b->hi);
}

static double alv_wrap(double x)
{
    while (x > ALV_PI) x -= 2.0 * ALV_PI;
    while (x <= -ALV_PI) x += 2.0 * ALV_PI;
    return x;
}

/* the q-quantile of x[n] (copied, sorted) */
static double alv_quantile(Arena_T arena, const double *x, size_t n, double q)
{
    if (!n) return 0.0;
    Arena_Mark mark = Arena_save(arena);
    double *y = ARENA_ALLOC(arena, n * sizeof *y);
    memcpy(y, x, n * sizeof *y);
    qsort(y, n, sizeof *y, alv_cmp_double);
    size_t k = (size_t)floor(q * (double)(n - 1) + 0.5);
    double r = y[k < n ? k : n - 1];
    Arena_restore(arena, mark);
    return r;
}

static int alv_cmp_u64(const void *x, const void *y)
{
    uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

/* Boundary vertices, one run of a chart's faces at a time: an edge used by one face of the run.  (A chart whose
 * faces were not contiguous would mark its run ends too; such marks only add search cells.) */
static size_t alv_boundary(Arena_T arena, const int32_t *faces, size_t nf, const int32_t *chart, size_t nv, uint8_t *is_b)
{
    memset(is_b, 0, nv);
    size_t maxrun = 0;
    for (size_t f = 0; f < nf;) {
        size_t g = f + 1;
        while (g < nf && chart[faces[3 * g]] == chart[faces[3 * f]]) g++;
        if (g - f > maxrun) maxrun = g - f;
        f = g;
    }
    Arena_Mark mark = Arena_save(arena);
    uint64_t *e = ARENA_ALLOC(arena, (maxrun ? 3 * maxrun : 1) * sizeof *e);
    for (size_t f = 0; f < nf;) {
        size_t g = f + 1, ne = 0;
        while (g < nf && chart[faces[3 * g]] == chart[faces[3 * f]]) g++;
        for (size_t t = f; t < g; t++) for (size_t k = 0; k < 3; k++) {
            uint32_t a = (uint32_t)faces[3 * t + k], b = (uint32_t)faces[3 * t + (k + 1) % 3];
            e[ne++] = a < b ? ((uint64_t)a << 32) | b : ((uint64_t)b << 32) | a;
        }
        qsort(e, ne, sizeof *e, alv_cmp_u64);
        for (size_t i = 0; i < ne;) {
            size_t j = i;
            while (j < ne && e[j] == e[i]) j++;
            if (j - i == 1) { is_b[e[i] >> 32] = 1; is_b[e[i] & 0xffffffffu] = 1; }
            i = j;
        }
        f = g;
    }
    Arena_restore(arena, mark);
    size_t nb = 0;
    for (size_t v = 0; v < nv; v++) nb += is_b[v];
    return nb;
}

static uint64_t alv_cell_key(int64_t iz, int64_t iy, int64_t ix)
{
    const int64_t off = (int64_t)1 << 20, mask = ((int64_t)1 << 21) - 1;
    return ((uint64_t)((iz + off) & mask) << 42) | ((uint64_t)((iy + off) & mask) << 21) | (uint64_t)((ix + off) & mask);
}

static size_t alv_lower(const AlvCell *cells, size_t n, uint64_t key)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (cells[mid].key < key) lo = mid + 1; else hi = mid; }
    return lo;
}

/* Per-chart accumulators: centroid over all vertices, axial-gradient sums over the sampled ones. */
typedef struct AlvChart {
    double n_all, mu, mv;                              /* centroid */
    double n, su, sv, ss, suu, suv, svv, sus, svs, sss; /* sampled: s ~ g . uv */
    double w, turn_fit, turn;                          /* fit weight (0 = none), fitted and smoothed turn */
    double tu, tv;                                     /* translation */
} AlvChart;

/* rms over u bins of the bin-mean residual of v against s (charts' centroids, weighted by vertices) */
static double alv_arch(const AlvChart *ch, size_t k, const double *cu, const double *cv)
{
    double sw = 0, ss = 0, sv = 0, sss = 0, ssv = 0, umin = INFINITY, umax = -INFINITY;
    for (size_t c = 0; c < k; c++) {
        if (ch[c].n < 1.0) continue;
        double w = ch[c].n, s = ch[c].ss / ch[c].n;
        sw += w; ss += w * s; sv += w * cv[c]; sss += w * s * s; ssv += w * s * cv[c];
        if (cu[c] < umin) umin = cu[c];
        if (cu[c] > umax) umax = cu[c];
    }
    if (sw <= 0.0 || !(umax > umin)) return 0.0;
    double var = sss - ss * ss / sw, beta = var > 1e-9 * sw ? (ssv - ss * sv / sw) / var : 0.0, alpha = (sv - beta * ss) / sw;
    double bw[ALV_BINS], br[ALV_BINS];
    memset(bw, 0, sizeof bw); memset(br, 0, sizeof br);
    for (size_t c = 0; c < k; c++) {
        if (ch[c].n < 1.0) continue;
        int b = (int)((cu[c] - umin) / (umax - umin) * ALV_BINS);
        if (b >= ALV_BINS) b = ALV_BINS - 1;
        if (b < 0) b = 0;
        double r = cv[c] - (alpha + beta * ch[c].ss / ch[c].n);
        bw[b] += ch[c].n; br[b] += ch[c].n * r;
    }
    double acc = 0; int used = 0;
    for (int b = 0; b < ALV_BINS; b++) if (bw[b] > 0) { double m = br[b] / bw[b]; acc += m * m; used++; }
    return used ? sqrt(acc / used) : 0.0;
}

/* Dense chart ids (dc[v], -1 = not moved) and every chart's centroid and axial-gradient fit: the turn that points
 * its axial gradient up the page, weighted by sampled vertices times the fit's r^2 (0 = no fit), normalized by the
 * median weight.  0 = success; *k_out = 0 for a piece without charts. */
static int alv_fit(Arena_T arena, const float *xyz, const double *uv, size_t nv, const int32_t *chart, const AsmAxis *axis,
                   const AsmLevelOpts *o, size_t *k_out, int32_t **dc_out, AlvChart **ch_out, size_t *fitted_out)
{
    *k_out = 0; *dc_out = NULL; *ch_out = NULL; *fitted_out = 0;
    int32_t *ids = ARENA_ALLOC(arena, (nv ? nv : 1) * sizeof *ids);
    size_t k = 0;
    for (size_t v = 0; v < nv; v++) if (chart[v] >= 0) ids[k++] = chart[v];
    qsort(ids, k, sizeof *ids, alv_cmp_i32);
    size_t nk = 0;
    for (size_t i = 0; i < k; i++) if (i == 0 || ids[i] != ids[i - 1]) ids[nk++] = ids[i];
    k = nk;
    if (!k) return 0;
    int32_t *dc = ARENA_ALLOC(arena, nv * sizeof *dc);
    for (size_t v = 0; v < nv; v++) {
        dc[v] = -1;
        if (chart[v] < 0) continue;
        const int32_t *hit = bsearch(chart + v, ids, k, sizeof *ids, alv_cmp_i32);
        dc[v] = hit ? (int32_t)(hit - ids) : -1;
    }
    AlvChart *ch = ARENA_CALLOC(arena, k, sizeof *ch);
    for (size_t v = 0; v < nv; v++) {
        if (dc[v] < 0) continue;
        AlvChart *c = ch + dc[v];
        double u = uv[2 * v], w = uv[2 * v + 1];
        c->n_all += 1.0; c->mu += u; c->mv += w;
        if (v % (size_t)o->sample) continue;
        double p[3] = { xyz[3 * v], xyz[3 * v + 1], xyz[3 * v + 2] }, f[3];
        AsmAxis_frame(axis, p, f);
        double s = f[0];
        c->n += 1.0; c->su += u; c->sv += w; c->ss += s;
        c->suu += u * u; c->suv += u * w; c->svv += w * w; c->sus += u * s; c->svs += w * s; c->sss += s * s;
    }
    double *wpos = ARENA_ALLOC(arena, k * sizeof *wpos);
    size_t nw = 0;
    for (size_t i = 0; i < k; i++) {
        AlvChart *c = ch + i;
        c->mu /= c->n_all; c->mv /= c->n_all;
        if (c->n < 6.0) continue;
        double cuu = c->suu - c->su * c->su / c->n, cuv = c->suv - c->su * c->sv / c->n, cvv = c->svv - c->sv * c->sv / c->n;
        double bu = c->sus - c->su * c->ss / c->n, bv = c->svs - c->sv * c->ss / c->n, css = c->sss - c->ss * c->ss / c->n;
        double det = cuu * cvv - cuv * cuv, tr = cuu + cvv;
        if (!(det > 1e-12 * tr * tr) || !(css > 0.0)) continue;
        double gu = (cvv * bu - cuv * bv) / det, gv = (cuu * bv - cuv * bu) / det;
        double r2 = (gu * bu + gv * bv) / css;
        if (!(r2 > 0.5) || hypot(gu, gv) < 0.05) continue;
        c->w = c->n * r2;
        c->turn_fit = alv_wrap(-0.5 * ALV_PI - atan2(gv, gu));
        wpos[nw++] = c->w;
    }
    if (nw) {
        double wmed = alv_quantile(arena, wpos, nw, 0.5);
        for (size_t i = 0; i < k; i++) ch[i].w = wmed > 0.0 ? ch[i].w / wmed : ch[i].w;
    }
    *k_out = k; *dc_out = dc; *ch_out = ch; *fitted_out = nw;
    return 0;
}

int AsmLevel_measure(Arena_T arena, const float *xyz, const double *uv, size_t nv, const int32_t *chart, const AsmAxis *axis,
                     const AsmLevelOpts *o, AsmLevelShape *shape)
{
    memset(shape, 0, sizeof *shape);
    if (!xyz || !uv || !chart || !axis || !o || nv >= (size_t)UINT32_MAX || o->sample < 1) return -1;
    if (!nv) return 0;
    Arena_Mark mark = Arena_save(arena);
    size_t k = 0, fitted = 0;
    int32_t *dc = NULL;
    AlvChart *ch = NULL;
    int rc = alv_fit(arena, xyz, uv, nv, chart, axis, o, &k, &dc, &ch, &fitted);
    shape->charts = k; shape->fitted = fitted;
    if (rc || !fitted) goto done;
    /* the weighted circular mean and spread of the fitted turns */
    double sc = 0.0, ss = 0.0, sw = 0.0;
    for (size_t c = 0; c < k; c++) if (ch[c].w > 0.0) { sc += ch[c].w * cos(ch[c].turn_fit); ss += ch[c].w * sin(ch[c].turn_fit); sw += ch[c].w; }
    double R = sw > 0.0 ? hypot(sc, ss) / sw : 0.0, mean = atan2(ss, sc);
    shape->spread_deg = (R > 1e-12 ? sqrt(fmax(0.0, -2.0 * log(R > 1.0 ? 1.0 : R))) : ALV_PI) * 180.0 / ALV_PI;
    /* centroids turned by the mean turn about the piece's centroid: arch and extent of the turned piece */
    double gu = 0.0, gv = 0.0, gn = 0.0;
    for (size_t c = 0; c < k; c++) { gu += ch[c].n_all * ch[c].mu; gv += ch[c].n_all * ch[c].mv; gn += ch[c].n_all; }
    gu /= gn; gv /= gn;
    double *cu = ARENA_ALLOC(arena, k * sizeof *cu), *cv = ARENA_ALLOC(arena, k * sizeof *cv), cs = cos(mean), sn = sin(mean);
    double umin = INFINITY, umax = -INFINITY;
    for (size_t c = 0; c < k; c++) {
        double du = ch[c].mu - gu, dv = ch[c].mv - gv;
        cu[c] = gu + cs * du - sn * dv; cv[c] = gv + sn * du + cs * dv;
        if (cu[c] < umin) umin = cu[c];
        if (cu[c] > umax) umax = cu[c];
    }
    shape->arch = alv_arch(ch, k, cu, cv);
    shape->extent = umax > umin ? umax - umin : 0.0;
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

int AsmLevel_piece(Arena_T arena, const float *xyz, double *uv, size_t nv, const int32_t *faces, size_t nf,
                   const int32_t *chart, const AsmAxis *axis, const AsmLevelOpts *o, AsmLevelStats *st)
{
    double t0 = ves_clock_sec();
    memset(st, 0, sizeof *st);
    if (!xyz || !uv || !chart || !axis || !o || nv >= (size_t)UINT32_MAX || o->seam_vox <= 0.0 || o->sample < 1) return -1;
    if (!nv || !nf) return 0;
    for (size_t f = 0; f < 3 * nf; f++) if (faces[f] < 0 || (size_t)faces[f] >= nv) return -1;
    Arena_Mark mark = Arena_save(arena);
    int rc = -1;

    /* dense chart ids, per-chart centroid and axial-gradient fit */
    size_t k = 0;
    int32_t *dc = NULL;
    AlvChart *ch = NULL;
    if (alv_fit(arena, xyz, uv, nv, chart, axis, o, &k, &dc, &ch, &st->fitted)) goto done;
    st->charts = k;
    if (!k || !st->fitted) { rc = 0; goto done; }

    /* seam correspondences on closed seams: each boundary vertex and its nearest boundary vertex of another chart */
    uint8_t *is_b = ARENA_ALLOC(arena, nv * sizeof *is_b);
    size_t nb = alv_boundary(arena, faces, nf, chart, nv, is_b);
    st->boundary = nb;
    AlvCell *cells = ARENA_ALLOC(arena, (nb ? nb : 1) * sizeof *cells);
    size_t nc = 0;
    double h = o->seam_vox, h2 = h * h, closed2 = o->closed_px * o->closed_px;
    for (size_t v = 0; v < nv; v++) {
        if (!is_b[v] || dc[v] < 0) continue;
        cells[nc].key = alv_cell_key((int64_t)floor(xyz[3 * v] / h), (int64_t)floor(xyz[3 * v + 1] / h), (int64_t)floor(xyz[3 * v + 2] / h));
        cells[nc].v = (uint32_t)v; nc++;
    }
    qsort(cells, nc, sizeof *cells, alv_cmp_cell);
    AlvPair *pairs = ARENA_ALLOC(arena, (nc ? nc : 1) * sizeof *pairs);
    size_t np = 0;
    double seam0 = 0.0;
    for (size_t i = 0; i < nc; i++) {
        uint32_t v = cells[i].v;
        int64_t iz = (int64_t)floor(xyz[3 * v] / h), iy = (int64_t)floor(xyz[3 * v + 1] / h), ix = (int64_t)floor(xyz[3 * v + 2] / h);
        double best = h2;
        uint32_t bj = UINT32_MAX;
        for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            uint64_t key = alv_cell_key(iz + dz, iy + dy, ix + dx);
            for (size_t m = alv_lower(cells, nc, key); m < nc && cells[m].key == key; m++) {
                uint32_t j = cells[m].v;
                if (dc[j] == dc[v]) continue;
                double ez = (double)xyz[3 * j] - xyz[3 * v], ey = (double)xyz[3 * j + 1] - xyz[3 * v + 1], ex = (double)xyz[3 * j + 2] - xyz[3 * v + 2];
                double d2 = ez * ez + ey * ey + ex * ex;
                if (d2 < best || (d2 == best && j < bj)) { best = d2; bj = j; }
            }
        }
        if (bj == UINT32_MAX) continue;
        double du = uv[2 * (size_t)bj] - uv[2 * (size_t)v], dv = uv[2 * (size_t)bj + 1] - uv[2 * (size_t)v + 1];
        if (du * du + dv * dv > closed2) continue;
        uint32_t lo = dc[v] < dc[bj] ? v : bj, hi = dc[v] < dc[bj] ? bj : v;
        pairs[np].key = ((uint64_t)(uint32_t)dc[lo] << 32) | (uint32_t)dc[hi];
        pairs[np].lo = lo; pairs[np].hi = hi;
        pairs[np].du0 = uv[2 * (size_t)lo] - uv[2 * (size_t)hi]; pairs[np].dv0 = uv[2 * (size_t)lo + 1] - uv[2 * (size_t)hi + 1];
        np++;
        seam0 += du * du + dv * dv;
    }
    st->pairs = np;
    if (!np) { rc = 0; goto done; }
    st->seam_before = sqrt(seam0 / (double)np);
    qsort(pairs, np, sizeof *pairs, alv_cmp_pair);
    size_t ne = 0;
    for (size_t i = 0; i < np; i++) if (i == 0 || pairs[i].key != pairs[i - 1].key) ne++;
    st->edges = ne;

    /* the turn field: min sum_c w_c (t_c - t^_c)^2 + smooth sum_e omega_e (t_a - t_b)^2, then robust passes: a chart
     * whose own fit disagrees with the field (a fold, a curled or weak fit) keeps a Cauchy weight, and its target is
     * unwrapped against the field so a fit near half a turn pulls nobody round */
    int *row = ARENA_ALLOC(arena, (k + ne) * sizeof *row), *col = ARENA_ALLOC(arena, (k + ne) * sizeof *col);
    double *val = ARENA_ALLOC(arena, (k + ne) * sizeof *val), *rhs = ARENA_ALLOC(arena, 2 * k * sizeof *rhs);
    double *sol = ARENA_CALLOC(arena, 2 * k, sizeof *sol), *weff = ARENA_ALLOC(arena, k * sizeof *weff), *target = ARENA_ALLOC(arena, k * sizeof *target);
    if (k > (size_t)2147483647 || k + ne > (size_t)2147483647) goto done;
    for (size_t c = 0; c < k; c++) { weff[c] = ch[c].w; target[c] = ch[c].turn_fit; sol[c] = ch[c].turn_fit; }
    size_t nt = k;
    const double robust = ASM_LEVEL_ROBUST_DEG * ALV_PI / 180.0;
    for (int it = 0; it <= ASM_LEVEL_ROBUST_ITERS; it++) {
        for (size_t c = 0; c < k; c++) { row[c] = col[c] = (int)c; val[c] = weff[c] + 1e-9; rhs[c] = weff[c] * target[c]; }
        nt = k;
        for (size_t i = 0; i < np;) {
            size_t j = i;
            while (j < np && pairs[j].key == pairs[i].key) j++;
            int a = (int)(pairs[i].key >> 32), b = (int)(pairs[i].key & 0xffffffffu);
            double om = o->smooth * fmin((double)(j - i), o->seam_sat) / o->seam_sat;
            val[a] += om; val[b] += om;
            row[nt] = b > a ? b : a; col[nt] = b > a ? a : b; val[nt] = -om; nt++;
            i = j;
        }
        if (Sparse_solve_sym((int)k, (int)nt, row, col, val, rhs, sol, SPARSE_SPD)) goto done;
        if (it == ASM_LEVEL_ROBUST_ITERS) break;
        for (size_t c = 0; c < k; c++) {
            if (!(ch[c].w > 0.0)) continue;
            double r = alv_wrap(ch[c].turn_fit - sol[c]);
            target[c] = sol[c] + r;
            weff[c] = ch[c].w / (1.0 + (r / robust) * (r / robust));
        }
    }
    double *turn_deg = ARENA_ALLOC(arena, k * sizeof *turn_deg);
    for (size_t c = 0; c < k; c++) { ch[c].turn = sol[c]; turn_deg[c] = fabs(sol[c]) * 180.0 / ALV_PI; }
    st->turn_p50 = alv_quantile(arena, turn_deg, k, 0.5);
    st->turn_p95 = alv_quantile(arena, turn_deg, k, 0.95);
    st->turn_max = alv_quantile(arena, turn_deg, k, 1.0);

    /* turn every chart about its centroid; the arch before uses the input layout */
    double *cu = ARENA_ALLOC(arena, k * sizeof *cu), *cv = ARENA_ALLOC(arena, k * sizeof *cv);
    for (size_t c = 0; c < k; c++) { cu[c] = ch[c].mu; cv[c] = ch[c].mv; }
    st->arch_before = alv_arch(ch, k, cu, cv);
    double gu0 = 0.0, gv0 = 0.0, gn = 0.0;
    for (size_t v = 0; v < nv; v++) {
        if (dc[v] < 0) continue;
        const AlvChart *c = ch + dc[v];
        double du = uv[2 * v] - c->mu, dv = uv[2 * v + 1] - c->mv, cs = cos(c->turn), sn = sin(c->turn);
        gu0 += uv[2 * v]; gv0 += uv[2 * v + 1]; gn += 1.0;
        uv[2 * v] = c->mu + cs * du - sn * dv;
        uv[2 * v + 1] = c->mv + sn * du + cs * dv;
    }

    /* translations: min sum_pairs |q_lo + t_a - q_hi - t_b - R(mean turn) d0|^2 (+ a gauge ridge), one factor for
     * u and v: every seam keeps its certified offset, turned with its charts */
    memset(rhs, 0, 2 * k * sizeof *rhs);
    nt = k;
    for (size_t c = 0; c < k; c++) { row[c] = col[c] = (int)c; val[c] = 0.0; }
    for (size_t i = 0; i < np;) {
        size_t j = i;
        double su = 0.0, sv = 0.0;
        int a = (int)(pairs[i].key >> 32), b = (int)(pairs[i].key & 0xffffffffu);
        double tm = 0.5 * (ch[a].turn + ch[b].turn), cs = cos(tm), sn = sin(tm);
        for (; j < np && pairs[j].key == pairs[i].key; j++) {
            su += uv[2 * (size_t)pairs[j].lo] - uv[2 * (size_t)pairs[j].hi] - (cs * pairs[j].du0 - sn * pairs[j].dv0);
            sv += uv[2 * (size_t)pairs[j].lo + 1] - uv[2 * (size_t)pairs[j].hi + 1] - (sn * pairs[j].du0 + cs * pairs[j].dv0);
        }
        double n = (double)(j - i);
        val[a] += n; val[b] += n;
        row[nt] = b; col[nt] = a; val[nt] = -n; nt++;      /* a < b: the lower triangle */
        rhs[a] -= su; rhs[a + k] -= sv; rhs[b] += su; rhs[b + k] += sv;
        i = j;
    }
    double dmean = 0.0;
    for (size_t c = 0; c < k; c++) dmean += val[c];
    dmean = dmean / (double)k;
    for (size_t c = 0; c < k; c++) val[c] += 1e-6 * (dmean > 1.0 ? dmean : 1.0);
    SparseFactor_T fac = NULL;
    if (Sparse_factor_spd((int)k, (int)nt, row, col, val, &fac)) goto done;
    int srv = Sparse_factor_solve_multi(fac, rhs, sol, 2);
    Sparse_factor_free(&fac);
    if (srv) goto done;
    for (size_t c = 0; c < k; c++) { ch[c].tu = sol[c]; ch[c].tv = sol[c + k]; }
    double gu1 = 0.0, gv1 = 0.0;
    for (size_t v = 0; v < nv; v++) {
        if (dc[v] < 0) continue;
        uv[2 * v] += ch[dc[v]].tu; uv[2 * v + 1] += ch[dc[v]].tv;
        gu1 += uv[2 * v]; gv1 += uv[2 * v + 1];
    }
    /* keep the piece's centroid */
    double shu = (gu0 - gu1) / gn, shv = (gv0 - gv1) / gn;
    for (size_t v = 0; v < nv; v++) if (dc[v] >= 0) { uv[2 * v] += shu; uv[2 * v + 1] += shv; }

    /* after: seams (raw closure, and the change against the turned certified offsets) and arch */
    double *res = ARENA_ALLOC(arena, np * sizeof *res), seam1 = 0.0, change = 0.0;
    for (size_t i = 0; i < np; i++) {
        double du = uv[2 * (size_t)pairs[i].lo] - uv[2 * (size_t)pairs[i].hi], dv = uv[2 * (size_t)pairs[i].lo + 1] - uv[2 * (size_t)pairs[i].hi + 1];
        res[i] = hypot(du, dv); seam1 += du * du + dv * dv;
        int a = (int)(pairs[i].key >> 32), b = (int)(pairs[i].key & 0xffffffffu);
        double tm = 0.5 * (ch[a].turn + ch[b].turn), cs = cos(tm), sn = sin(tm);
        double eu = du - (cs * pairs[i].du0 - sn * pairs[i].dv0), ev = dv - (sn * pairs[i].du0 + cs * pairs[i].dv0);
        change += eu * eu + ev * ev;
    }
    st->seam_after = sqrt(seam1 / (double)np);
    st->seam_after_p95 = alv_quantile(arena, res, np, 0.95);
    st->seam_change = sqrt(change / (double)np);
    for (size_t c = 0; c < k; c++) { cu[c] = 0.0; cv[c] = 0.0; }
    for (size_t v = 0; v < nv; v++) if (dc[v] >= 0) { cu[dc[v]] += uv[2 * v]; cv[dc[v]] += uv[2 * v + 1]; }
    for (size_t c = 0; c < k; c++) { cu[c] /= ch[c].n_all; cv[c] /= ch[c].n_all; }
    st->arch_after = alv_arch(ch, k, cu, cv);
    rc = 0;
done:
    Arena_restore(arena, mark);
    st->seconds = ves_clock_sec() - t0;
    return rc;
}

/* ---- the case: one piece of a finished run ---------------------------------------- */

#ifdef _WIN32
static int alv_seek(FILE *f, uint64_t off) { return _fseeki64(f, (__int64)off, SEEK_SET); }
#else
static int alv_seek(FILE *f, uint64_t off) { return fseeko(f, (off_t)off, SEEK_SET); }
#endif

/* The VMESH header (mesh_bin.c's layout, 64 bytes): magic VESMESH1, version 1, endian 0x01020304, flags (1 = uv,
 * 2 = uv64), header size, nv, nf, and the vertex, uv and face offsets; a little-endian host. */
typedef struct AlvVmesh { uint64_t nv, nf, vo, uo, fo; uint32_t flags; } AlvVmesh;

static int alv_vmesh_header(FILE *fp, AlvVmesh *h)
{
    unsigned char b[64];
    uint32_t u32[4];
    uint64_t u64[5];
    if (fread(b, 1, sizeof b, fp) != sizeof b || memcmp(b, "VESMESH1", 8)) return -1;
    memcpy(u32, b + 8, sizeof u32);
    memcpy(u64, b + 24, sizeof u64);
    if (u32[0] != 1u || u32[1] != 0x01020304u || u32[3] != 64u) return -1;
    h->flags = u32[2]; h->nv = u64[0]; h->nf = u64[1]; h->vo = u64[2]; h->uo = u64[3]; h->fo = u64[4];
    uint64_t uvb = (h->flags & 2u) ? 16u : 8u;
    if (!(h->flags & 1u) || (h->flags & ~3u) || h->vo != 64u || h->uo != 64u + 12u * h->nv || h->fo != h->uo + uvb * h->nv) return -1;
    return 0;
}

/* fread of exactly n items */
static int alv_read(void *buf, size_t size, size_t n, FILE *fp)
{
    return fread(buf, size, n, fp) == n ? 0 : -1;
}

static int alv_write_file(const char *path, const void *buf, size_t bytes)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t put = bytes ? fwrite(buf, 1, bytes, fp) : 0;
    return (fclose(fp) || put != bytes) ? -1 : 0;
}

/* charts of `region` in a region_pack.csv (chart,protected_region,...): member[chart] = 1 */
static int alv_region_members(Arena_T arena, const char *path, long region, uint8_t **member, size_t *n_member)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char line[4096];
    int rc = -1;
    size_t cap = 0;
    long max_chart = -1;
    if (!fgets(line, sizeof line, fp) || strncmp(line, "chart,protected_region", 22)) goto out;
    while (fgets(line, sizeof line, fp)) {
        long c = -1, r = -1;
        if (sscanf(line, "%ld,%ld", &c, &r) == 2 && c > max_chart) max_chart = c;
    }
    if (max_chart < 0) goto out;
    cap = (size_t)max_chart + 1;
    *member = ARENA_CALLOC(arena, cap, 1);
    *n_member = cap;
    rewind(fp);
    if (!fgets(line, sizeof line, fp)) goto out;
    while (fgets(line, sizeof line, fp)) {
        long c = -1, r = -1;
        if (sscanf(line, "%ld,%ld", &c, &r) == 2 && c >= 0 && (size_t)c < cap && r == region) (*member)[c] = 1;
    }
    rc = 0;
out:
    fclose(fp);
    return rc;
}

int AsmLevel_case(const char *vmesh, const char *region_pack, long region, const AsmAxis *axis, const char *out_dir)
{
    /* The piece is streamed out of the run's mesh: the whole mesh of a 21^3 box is ~7 GB, the piece a fraction.
     * `big` holds the full-length index map and the read buffers and goes before the solve. */
    Arena_T arena = Arena_new(), big = Arena_new();
    int rc = -1;
    FILE *fm = NULL, *fs = NULL;
    char path[2048];
    AlvVmesh h;
    memset(&h, 0, sizeof h);
    if (!vmesh || !region_pack || !axis || !out_dir) goto done;
    size_t stem = strlen(vmesh);
    if (stem < 6 || strcmp(vmesh + stem - 6, ".vmesh") || stem + 16 > sizeof path) goto done;
    fm = fopen(vmesh, "rb");
    if (!fm || alv_vmesh_header(fm, &h) || !h.nv || !h.nf || h.nv >= (uint64_t)UINT32_MAX || h.nf > (uint64_t)(SIZE_MAX / 12)) {
        fprintf(stderr, "[level] cannot read %s as a VMESH with a layout\n", vmesh);
        goto done;
    }
    snprintf(path, sizeof path, "%.*s_chart.i32", (int)(stem - 6), vmesh);
    fs = fopen(path, "rb");
    if (!fs) { fprintf(stderr, "[level] cannot open the chart sidecar %s\n", path); goto done; }
    uint8_t *member = NULL;
    size_t n_member = 0;
    if (alv_region_members(arena, region_pack, region, &member, &n_member)) {
        fprintf(stderr, "[level] cannot read %s\n", region_pack);
        goto done;
    }
    const size_t N = (size_t)h.nv, chunk = (size_t)1 << 22;
    uint32_t *map = ARENA_ALLOC(big, N * sizeof *map);
    int32_t *cbuf = ARENA_ALLOC(big, chunk * sizeof *cbuf);
    size_t nv = 0, nf = 0;
    for (size_t v0 = 0; v0 < N; v0 += chunk) {
        size_t n = N - v0 < chunk ? N - v0 : chunk;
        if (alv_read(cbuf, sizeof *cbuf, n, fs)) goto short_sidecar;
        for (size_t i = 0; i < n; i++) {
            int32_t c = cbuf[i];
            map[v0 + i] = (c >= 0 && (size_t)c < n_member && member[c]) ? (uint32_t)nv++ : UINT32_MAX;
        }
    }
    if (fgetc(fs) != EOF) goto short_sidecar;
    if (!nv) { fprintf(stderr, "[level] region %ld has no vertices in %s\n", region, vmesh); goto done; }
    int32_t *pc = ARENA_ALLOC(arena, nv * sizeof *pc);
    rewind(fs);
    for (size_t v0 = 0; v0 < N; v0 += chunk) {
        size_t n = N - v0 < chunk ? N - v0 : chunk;
        if (alv_read(cbuf, sizeof *cbuf, n, fs)) goto short_sidecar;
        for (size_t i = 0; i < n; i++) if (map[v0 + i] != UINT32_MAX) pc[map[v0 + i]] = cbuf[i];
    }
    float *xyz = ARENA_ALLOC(arena, nv * 3 * sizeof *xyz);
    double *uv = ARENA_ALLOC(arena, nv * 2 * sizeof *uv);
    float *fbuf = ARENA_ALLOC(big, chunk * 3 * sizeof *fbuf);
    if (alv_seek(fm, h.vo)) goto short_mesh;
    for (size_t v0 = 0; v0 < N; v0 += chunk) {
        size_t n = N - v0 < chunk ? N - v0 : chunk;
        if (alv_read(fbuf, 3 * sizeof *fbuf, n, fm)) goto short_mesh;
        for (size_t i = 0; i < n; i++) if (map[v0 + i] != UINT32_MAX) memcpy(xyz + 3 * (size_t)map[v0 + i], fbuf + 3 * i, 3 * sizeof *xyz);
    }
    if (alv_seek(fm, h.uo)) goto short_mesh;
    {
        int wide = (h.flags & 2u) != 0;
        double *dbuf = wide ? ARENA_ALLOC(big, chunk * 2 * sizeof *dbuf) : NULL;
        for (size_t v0 = 0; v0 < N; v0 += chunk) {
            size_t n = N - v0 < chunk ? N - v0 : chunk;
            if (wide ? alv_read(dbuf, 2 * sizeof *dbuf, n, fm) : alv_read(fbuf, 2 * sizeof *fbuf, n, fm)) goto short_mesh;
            for (size_t i = 0; i < n; i++) {
                if (map[v0 + i] == UINT32_MAX) continue;
                size_t w = map[v0 + i];
                uv[2 * w] = wide ? dbuf[2 * i] : (double)fbuf[2 * i];
                uv[2 * w + 1] = wide ? dbuf[2 * i + 1] : (double)fbuf[2 * i + 1];
            }
        }
    }
    /* faces: count, then fill */
    int32_t *ibuf = ARENA_ALLOC(big, chunk * 3 * sizeof *ibuf), *faces = NULL;
    const size_t F = (size_t)h.nf;
    for (int pass = 0; pass < 2; pass++) {
        if (alv_seek(fm, h.fo)) goto short_mesh;
        size_t f2 = 0;
        for (size_t f0 = 0; f0 < F; f0 += chunk) {
            size_t n = F - f0 < chunk ? F - f0 : chunk;
            if (alv_read(ibuf, 3 * sizeof *ibuf, n, fm)) goto short_mesh;
            for (size_t i = 0; i < n; i++) {
                int32_t a = ibuf[3 * i], b = ibuf[3 * i + 1], c = ibuf[3 * i + 2];
                if (a < 0 || b < 0 || c < 0 || (size_t)a >= N || (size_t)b >= N || (size_t)c >= N) goto short_mesh;
                uint32_t ma = map[a], mb = map[b], mc = map[c];
                if (ma == UINT32_MAX || mb == UINT32_MAX || mc == UINT32_MAX) continue;
                if (pass) { faces[3 * f2] = (int32_t)ma; faces[3 * f2 + 1] = (int32_t)mb; faces[3 * f2 + 2] = (int32_t)mc; }
                f2++;
            }
        }
        if (!pass) {
            nf = f2;
            if (!nf) { fprintf(stderr, "[level] region %ld has no faces in %s\n", region, vmesh); goto done; }
            faces = ARENA_ALLOC(arena, nf * 3 * sizeof *faces);
        }
    }
    fclose(fm); fm = NULL;
    fclose(fs); fs = NULL;
    Arena_dispose(&big);   /* the full-length map and the read buffers go before the solve */
    big = NULL;
    goto cut_done;
short_sidecar:
    fprintf(stderr, "[level] the chart sidecar %s does not hold %zu int32\n", path, N);
    goto done;
short_mesh:
    fprintf(stderr, "[level] %s is truncated or holds a face index out of range\n", vmesh);
    goto done;
cut_done:
    ves_mkdir(out_dir);
    snprintf(path, sizeof path, "%s/orig_r%ld.vmesh", out_dir, region);
    if (MeshBin_write_uv64(path, xyz, nv, faces, nf, uv)) goto done;
    snprintf(path, sizeof path, "%s/orig_r%ld_chart.i32", out_dir, region);
    if (alv_write_file(path, pc, nv * sizeof *pc)) goto done;
    AsmLevelOpts o;
    AsmLevel_defaults(&o);
    AsmLevelStats st;
    if (AsmLevel_piece(arena, xyz, uv, nv, faces, nf, pc, axis, &o, &st)) { fprintf(stderr, "[level] the solve failed\n"); goto done; }
    snprintf(path, sizeof path, "%s/level_r%ld.vmesh", out_dir, region);
    if (MeshBin_write_uv64(path, xyz, nv, faces, nf, uv)) goto done;
    snprintf(path, sizeof path, "%s/level_r%ld_chart.i32", out_dir, region);
    if (alv_write_file(path, pc, nv * sizeof *pc)) goto done;
    fprintf(stderr, "[level] region %ld: %zu vertices, %zu faces, %zu charts (%zu fitted); %zu boundary vertices, %zu seam "
            "correspondences over %zu chart pairs | turns |deg| p50 %.1f p95 %.1f max %.1f | seams rms %.2f -> %.2f px (p95 after "
            "%.2f, change %.2f) | arch %.0f -> %.0f px | %.1f s\n", region, nv, nf, st.charts, st.fitted, st.boundary, st.pairs, st.edges,
            st.turn_p50, st.turn_p95, st.turn_max, st.seam_before, st.seam_after, st.seam_after_p95, st.seam_change, st.arch_before,
            st.arch_after, st.seconds);
    snprintf(path, sizeof path, "%s/level_r%ld.json", out_dir, region);
    FILE *fp = fopen(path, "wb");
    if (!fp) goto done;
    int okay = fprintf(fp, "{\n  \"stage\": \"level\",\n  \"input\": \"%s\",\n  \"region\": %ld,\n  \"vertices\": %zu,\n  \"faces\": %zu,\n"
                       "  \"charts\": %zu,\n  \"fitted\": %zu,\n  \"boundary\": %zu,\n  \"pairs\": %zu,\n  \"edges\": %zu,\n"
                       "  \"turn_p50_deg\": %.3f,\n  \"turn_p95_deg\": %.3f,\n  \"turn_max_deg\": %.3f,\n  \"seam_rms_before\": %.4f,\n"
                       "  \"seam_rms_after\": %.4f,\n  \"seam_p95_after\": %.4f,\n  \"seam_change_rms\": %.4f,\n  \"arch_before\": %.2f,\n"
                       "  \"arch_after\": %.2f,\n  \"seam_vox\": %.3f,\n  \"closed_px\": %.3f,\n  \"smooth\": %.3f,\n  \"seam_sat\": %.3f,\n"
                       "  \"seconds\": %.3f\n}\n",
                       "(see the log)", region, nv, nf, st.charts, st.fitted, st.boundary, st.pairs, st.edges, st.turn_p50, st.turn_p95,
                       st.turn_max, st.seam_before, st.seam_after, st.seam_after_p95, st.seam_change, st.arch_before, st.arch_after,
                       o.seam_vox, o.closed_px, o.smooth, o.seam_sat, st.seconds) >= 0;
    if (fclose(fp) || !okay) goto done;
    rc = 0;
done:
    if (fm) fclose(fm);
    if (fs) fclose(fs);
    if (big) Arena_dispose(&big);
    Arena_dispose(&arena);
    return rc;
}

/* ---- selftest ---------------------------------------------------------------- */

/* A planar strip of `nch` charts (16 x 16 vox, 1-vox grid) in the x-z plane with the axis along z, laid out
 * straight (u = x, v = -z) or bent by the polar map of radius R0 (the strip turns by u / R0). */
static void alv_strip(Arena_T arena, int bend, int nch, float **xyz_out, double **uv_out, int32_t **faces_out,
                      int32_t **chart_out, size_t *nv_out, size_t *nf_out)
{
    const int G = 16, P = G + 1;
    size_t nv = (size_t)nch * (size_t)(P * P), nf = (size_t)nch * (size_t)(G * G) * 2;
    float *xyz = ARENA_ALLOC(arena, nv * 3 * sizeof *xyz);
    double *uv = ARENA_ALLOC(arena, nv * 2 * sizeof *uv);
    int32_t *faces = ARENA_ALLOC(arena, nf * 3 * sizeof *faces), *chart = ARENA_ALLOC(arena, nv * sizeof *chart);
    const double R0 = 200.0;
    size_t v = 0, f = 0;
    for (int c = 0; c < nch; c++) {
        size_t base = v;
        for (int i = 0; i <= G; i++) for (int j = 0; j <= G; j++) {
            double x = 16.0 * c + i, z = (double)j, u = x, w = -z;
            if (bend) { double phi = u / R0, r = R0 - w; u = r * sin(phi); w = R0 - r * cos(phi); }
            xyz[3 * v] = (float)z; xyz[3 * v + 1] = 0.0f; xyz[3 * v + 2] = (float)x;
            uv[2 * v] = u; uv[2 * v + 1] = w; chart[v] = 100 + c; v++;
        }
        for (int i = 0; i < G; i++) for (int j = 0; j < G; j++) {
            int32_t a = (int32_t)(base + (size_t)(i * P + j)), b = a + P, cc = a + 1, d = b + 1;
            faces[3 * f] = a; faces[3 * f + 1] = b; faces[3 * f + 2] = d; f++;
            faces[3 * f] = a; faces[3 * f + 1] = d; faces[3 * f + 2] = cc; f++;
        }
    }
    *xyz_out = xyz; *uv_out = uv; *faces_out = faces; *chart_out = chart; *nv_out = nv; *nf_out = nf;
}

int AsmLevel_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    double pt[3] = { 0.0, 1000.0, 0.0 }, dir[3] = { 1.0, 0.0, 0.0 };
    const AsmAxis *axis = AsmAxis_line(arena, pt, dir, -100.0, 100.0);
    for (int bend = 0; bend < 2; bend++) {
        float *xyz = NULL; double *uv = NULL; int32_t *faces = NULL, *chart = NULL; size_t nv = 0, nf = 0;
        alv_strip(arena, bend, 10, &xyz, &uv, &faces, &chart, &nv, &nf);
        double *uv0 = ARENA_ALLOC(arena, 2 * nv * sizeof *uv0);
        memcpy(uv0, uv, 2 * nv * sizeof *uv0);
        AsmLevelOpts o; AsmLevel_defaults(&o); o.smooth = 2.0; o.sample = 1;
        AsmLevelStats st;
        int rc = AsmLevel_piece(arena, xyz, uv, nv, faces, nf, chart, axis, &o, &st);
        double moved = 0.0;
        for (size_t v = 0; v < nv; v++) moved = fmax(moved, hypot(uv[2 * v] - uv0[2 * v], uv[2 * v + 1] - uv0[2 * v + 1]));
        int bad = rc != 0 || st.charts != 10 || st.fitted != 10 || st.edges != 9 || !st.pairs;
        if (bend) bad |= !(st.turn_max > 30.0) || !(st.arch_after < 0.3 * st.arch_before) || !(st.seam_change < 2.0);
        else bad |= !(st.turn_max < 0.5) || !(moved < 0.5) || !(st.seam_change < 0.01);
        if (bad) {
            fprintf(stderr, "  asm_level selftest FAIL: %s strip rc %d charts %zu fitted %zu edges %zu pairs %zu turn max %.2f arch %.2f -> %.2f "
                    "seams %.3f -> %.3f (change %.3f) moved %.2f\n", bend ? "bent" : "straight", rc, st.charts, st.fitted, st.edges, st.pairs,
                    st.turn_max, st.arch_before, st.arch_after, st.seam_before, st.seam_after, st.seam_change, moved);
            fails++;
        }
    }
    /* the shape: a straight strip reads straight however the whole piece is turned; the bent one reads bent, and
     * levelling it makes it read straight */
    for (int bend = 0; bend < 2; bend++) {
        float *xyz = NULL; double *uv = NULL; int32_t *faces = NULL, *chart = NULL; size_t nv = 0, nf = 0;
        alv_strip(arena, bend, 10, &xyz, &uv, &faces, &chart, &nv, &nf);
        AsmLevelOpts o; AsmLevel_defaults(&o); o.sample = 1;
        AsmLevelShape a, b, c;
        int bad = AsmLevel_measure(arena, xyz, uv, nv, chart, axis, &o, &a) != 0;
        const double t = 0.6, cs = cos(t), sn = sin(t);
        for (size_t v = 0; v < nv; v++) {
            double u = uv[2 * v], w = uv[2 * v + 1];
            uv[2 * v] = cs * u - sn * w + 37.0; uv[2 * v + 1] = sn * u + cs * w - 11.0;
        }
        bad |= AsmLevel_measure(arena, xyz, uv, nv, chart, axis, &o, &b) != 0;
        bad |= a.charts != 10 || a.fitted != 10 || fabs(a.spread_deg - b.spread_deg) > 0.01 || fabs(a.arch - b.arch) > 0.01 * (1.0 + a.arch) ||
               fabs(a.extent - b.extent) > 0.01 * (1.0 + a.extent) || !(a.extent > 100.0);
        if (bend) {
            AsmLevelStats st;
            o.smooth = 2.0;
            bad |= !(a.spread_deg > 8.0) || !(a.arch > 2.0) || AsmLevel_piece(arena, xyz, uv, nv, faces, nf, chart, axis, &o, &st) != 0;
            bad |= AsmLevel_measure(arena, xyz, uv, nv, chart, axis, &o, &c) != 0 || !(c.spread_deg < 0.25 * a.spread_deg) || !(c.arch < 0.5 * a.arch);
        } else {
            bad |= !(a.spread_deg < 0.5) || !(a.arch < 0.5);
            c = a;
        }
        if (bad) {
            fprintf(stderr, "  asm_level selftest FAIL: %s strip shape spread %.2f / %.2f deg arch %.2f / %.2f extent %.1f / %.1f; levelled spread %.2f arch %.2f\n",
                    bend ? "bent" : "straight", a.spread_deg, b.spread_deg, a.arch, b.arch, a.extent, b.extent, c.spread_deg, c.arch);
            fails++;
        }
    }
    /* the case: two regions in one run; region 5 (the bent strip) is cut out, written and levelled */
    {
        float *xyz = NULL; double *uv = NULL; int32_t *faces = NULL, *chart = NULL; size_t nv = 0, nf = 0;
        alv_strip(arena, 1, 6, &xyz, &uv, &faces, &chart, &nv, &nf);
        char dir_path[256], path[512];
        snprintf(dir_path, sizeof dir_path, VES_SELFTEST_DIR "/asm_level_selftest_%d", ves_getpid());
        ves_mkdir(VES_SELFTEST_DIR); ves_mkdir(dir_path);
        snprintf(path, sizeof path, "%s/run.vmesh", dir_path);
        int bad = MeshBin_write_uv64(path, xyz, nv, faces, nf, uv) != 0;
        snprintf(path, sizeof path, "%s/run_chart.i32", dir_path);
        bad |= alv_write_file(path, chart, nv * sizeof *chart) != 0;
        snprintf(path, sizeof path, "%s/region_pack.csv", dir_path);
        FILE *fp = fopen(path, "wb");
        if (fp) {
            fprintf(fp, "chart,protected_region,du,dv\n");
            for (int c = 0; c < 6; c++) fprintf(fp, "%d,%d,0,0\n", 100 + c, c < 4 ? 5 : 6);
            fclose(fp);
        } else bad = 1;
        char vm[512], rp[512], out[512];
        snprintf(vm, sizeof vm, "%s/run.vmesh", dir_path);
        snprintf(rp, sizeof rp, "%s/region_pack.csv", dir_path);
        snprintf(out, sizeof out, "%s/out", dir_path);
        bad |= AsmLevel_case(vm, rp, 5, axis, out) != 0;
        MeshBinData a, b;
        memset(&a, 0, sizeof a); memset(&b, 0, sizeof b);
        snprintf(path, sizeof path, "%s/orig_r5.vmesh", out);
        bad |= MeshBin_read_precise_arena(arena, path, &a) != 0 || a.nv != 4 * 17 * 17 || a.nf != 4 * 16 * 16 * 2;
        snprintf(path, sizeof path, "%s/level_r5.vmesh", out);
        bad |= MeshBin_read_precise_arena(arena, path, &b) != 0 || b.nv != a.nv || b.nf != a.nf;
        if (!bad) {
            double moved = 0.0;
            for (size_t v = 0; v < 2 * a.nv; v++) moved = fmax(moved, fabs(MeshBin_uv(&a, v) - MeshBin_uv(&b, v)));
            bad |= !(moved > 1.0);   /* levelled: the bent strip moved */
        }
        if (bad) { fprintf(stderr, "  asm_level selftest FAIL: the case (cut, write, level)\n"); fails++; }
        else ves_selftest_clean(dir_path);
    }
    Arena_dispose(&arena);
    if (!fails) fprintf(stderr, "  asm_level selftest: all passed\n");
    return fails;
}
