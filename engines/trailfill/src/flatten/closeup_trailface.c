/* closeup_trailface.c -- see closeup_trailface.h */
#include "closeup_trailface.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/pipeline_constants.h"
#include "../common/union_find.h"
#include "../common/ves_platform.h"
#include "label_snap.h"

enum {
    TV_REACH = 12,                       /* heights tried either side of the present surface, vox */
    TV_LABELS = 2 * TV_REACH + 1,
    TV_WINDOW = 6,                       /* the profile about a face, either side, vox */
    TV_OFFSET = 4,                       /* the face is looked for this near the measured surface, vox */
    TV_SIDE = TV_REACH + TV_WINDOW + TV_OFFSET + 1,
    TV_LEN = 2 * TV_SIDE + 1,            /* samples of a line about its present surface */
    TV_STRIDE = 2,                       /* nodes between two samples of the cut */
    TV_STEP = 2,                         /* neighbouring samples differ by at most this many vox */
    TV_BLUR = 6                          /* longest reach of the blur along the sheet, nodes */
};

/* How the measured sheet lies in the scan. */
typedef struct TvRule {
    double sense, offset, contrast;
    double mean[2 * TV_WINDOW + 1];      /* the profile about the face: mean 0, length 1 */
    size_t n;
} TvRule;

void TrailFaceOpts_default(TrailFaceOpts *o)
{
    memset(o, 0, sizeof *o);
    o->smooth = TRAILFACE_SMOOTH;
    o->profile = TRAILFACE_PROFILE;
    o->prior = TRAILFACE_PRIOR;
    o->clear_vox = TRAILFACE_CLEAR_VOX;
    o->sigma_nodes = TRAILFACE_SIGMA_NODES;
    o->mesh = TRAILFACE_MESH;
}

static int tv_cmp_float(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* The p-quantile of v[0, n); v is sorted on the way. */
static double tv_quantile(float *v, size_t n, double p)
{
    if (n == 0) return 0.0;
    qsort(v, n, sizeof *v, tv_cmp_float);
    return (double)v[(size_t)(p * (double)(n - 1) + 0.5)];
}

/* ------------------------------------------------------------- the scan about the present surface */

/* One pass of the blur along the sheet: every line becomes the weighted mean of the lines that follow each other without
 * a break on either side of it along the rows (step 1) or the columns (step ni). */
static void tv_blur(const TrailFaceLines *L, const uint8_t *ok, const double *w, int reach, int columns, const float *in, float *out)
{
    const long step = columns ? (long)L->ni : 1;
    int64_t l = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (l = 0; l < (int64_t)L->n; l++) {
        const long k = (long)L->node[l], i = k % (long)L->ni, j = k / (long)L->ni;
        const long here = columns ? j : i, end = columns ? (long)L->nj : (long)L->ni;
        double sum[TV_LEN], total = w[0];
        int way = 0, q = 0, s = 0;
        if (!ok[l]) { memset(&out[(size_t)l * TV_LEN], 0, TV_LEN * sizeof *out); continue; }
        for (s = 0; s < TV_LEN; s++) sum[s] = w[0] * (double)in[(size_t)l * TV_LEN + (size_t)s];
        for (way = -1; way <= 1; way += 2)
            for (q = 1; q <= reach && here + way * q >= 0 && here + way * q < end; q++) {
                const int32_t m = L->of[k + way * q * step];
                const float *v = NULL;
                if (m < 0 || !ok[m]) break;
                v = &in[(size_t)m * TV_LEN];
                for (s = 0; s < TV_LEN; s++) sum[s] += w[q] * (double)v[s];
                total += w[q];
            }
        for (s = 0; s < TV_LEN; s++) out[(size_t)l * TV_LEN + (size_t)s] = (float)(sum[s] / total);
    }
}

/* Grey levels in steps of a voxel about ref on every line, blurred a little along the line and by sigma nodes along the
 * sheet: prof[n * TV_LEN], sample TV_SIDE on the present surface.  ok[l] = 0 where the scan is not there. */
static void tv_profiles(Arena_T arena, const TrailFaceLines *L, const float *ref, double sigma, float *prof, uint8_t *ok)
{
    const Arena_Mark mark = Arena_save(arena);
    float *tmp = (float *)ARENA_ALLOC(arena, (L->n * TV_LEN + 1) * sizeof *tmp);
    double w[TV_BLUR + 1];
    const int reach = (int)fmin(ceil(2.5 * sigma), (double)TV_BLUR);
    int64_t l = 0;
    int q = 0;
    for (q = 0; q <= reach; q++) w[q] = sigma > 0.0 ? exp(-0.5 * (double)(q * q) / (sigma * sigma)) : (q == 0 ? 1.0 : 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (l = 0; l < (int64_t)L->n; l++) {
        const uint8_t *v = &L->grey[(size_t)l * L->ng];
        const double r = (double)ref[L->node[l]];
        float raw[TV_LEN], *p = &prof[(size_t)l * TV_LEN];
        int s = 0;
        ok[l] = 0;
        memset(p, 0, TV_LEN * sizeof *p);
        if (!isfinite(r)) continue;
        for (s = 0; s < TV_LEN; s++) {
            const double x = r + (double)(s - TV_SIDE) + L->half;
            size_t i = 0;
            if (!(x >= 0.0) || !(x <= (double)L->ng - 1.0)) break;
            i = (size_t)fmin(x, (double)L->ng - 1.001);
            if (v[i] == 0 || v[i + 1] == 0) break;
            raw[s] = (float)((double)v[i] + (x - (double)i) * ((double)v[i + 1] - (double)v[i]));
        }
        if (s < TV_LEN) continue;
        ok[l] = 1;
        p[0] = raw[0]; p[TV_LEN - 1] = raw[TV_LEN - 1];
        for (s = 1; s + 1 < TV_LEN; s++) p[s] = 0.25f * raw[s - 1] + 0.5f * raw[s] + 0.25f * raw[s + 1];
    }
    tv_blur(L, ok, w, reach, 0, prof, tmp);
    tv_blur(L, ok, w, reach, 1, tmp, prof);
    Arena_restore(arena, mark);
}

/* The step at sample c, grey levels: papyrus below it along the line and the gap above it (sense +1), the smaller of a
 * narrow and a wide difference, so that neither noise nor a slope alone counts. */
static double tv_step(const float *p, size_t c, double sense)
{
    const double narrow = 0.5 * ((double)p[c - 1] + (double)p[c - 2] - (double)p[c + 1] - (double)p[c + 2]);
    const double wide = ((double)p[c - 1] + (double)p[c - 2] + (double)p[c - 3] - (double)p[c + 1] - (double)p[c + 2] - (double)p[c + 3]) / 3.0;
    return fmin(sense * narrow, sense * wide);
}

/* The strongest step within reach samples of c: its place relative to c (parabola through its neighbours) and height. */
static double tv_peak(const float *p, size_t c, int reach, double sense, double *at)
{
    double best = -1e30, a = 0.0, b = 0.0, d = 0.0;
    int t = 0, q = 0;
    for (t = -reach; t <= reach; t++) {
        const double e = tv_step(p, (size_t)((long)c + t), sense);
        if (e > best) { best = e; q = t; }
    }
    a = tv_step(p, (size_t)((long)c + q - 1), sense); b = tv_step(p, (size_t)((long)c + q + 1), sense);
    d = a - 2.0 * best + b;
    *at = (double)q + (d < -1e-9 ? fmin(fmax(0.5 * (a - b) / d, -0.5), 0.5) : 0.0);
    return best;
}

/* A window about sample c: mean taken off, length returned. */
static double tv_window(const float *p, size_t c, double out[2 * TV_WINDOW + 1])
{
    double mean = 0.0, len = 0.0;
    int u = 0;
    for (u = 0; u <= 2 * TV_WINDOW; u++) mean += (double)p[c - TV_WINDOW + (size_t)u];
    mean /= 2.0 * TV_WINDOW + 1.0;
    for (u = 0; u <= 2 * TV_WINDOW; u++) { out[u] = (double)p[c - TV_WINDOW + (size_t)u] - mean; len += out[u] * out[u]; }
    return sqrt(len);
}

/* The rule, from the measured lines.  0 on success, 1 without any or without a face on them. */
static int tv_rule(Arena_T arena, const TrailFaceLines *L, const uint8_t *solve, const float *prof, const uint8_t *ok, int sense, TvRule *r)
{
    const Arena_Mark mark = Arena_save(arena);
    float *peak = (float *)ARENA_ALLOC(arena, (L->n + 1) * sizeof *peak), *at = (float *)ARENA_ALLOC(arena, (L->n + 1) * sizeof *at);
    float *v = (float *)ARENA_ALLOC(arena, (L->n + 1) * sizeof *v);
    double typical[2] = { 0.0, 0.0 }, len = 0.0;
    size_t l = 0, n = 0;
    int way = 0, u = 0, rc = 1;
    memset(r, 0, sizeof *r);
    for (way = 0; way < 2; way++) {
        for (l = 0, n = 0; l < L->n; l++) {
            double x = 0.0;
            if (ok[l] && !solve[L->node[l]]) v[n++] = (float)tv_peak(&prof[l * TV_LEN], TV_SIDE, TV_OFFSET, way ? -1.0 : 1.0, &x);
        }
        typical[way] = tv_quantile(v, n, 0.5);
    }
    r->n = n;
    r->sense = sense != 0 ? (sense > 0 ? 1.0 : -1.0) : (typical[1] > typical[0] ? -1.0 : 1.0);
    r->contrast = typical[r->sense < 0.0];
    if (n == 0 || !(r->contrast > TRAILFACE_LEAST_CONTRAST)) goto done;
    for (l = 0, n = 0; l < L->n; l++) {                                     /* the half with the clearer faces */
        double x = 0.0;
        if (!ok[l] || solve[L->node[l]]) continue;
        peak[n] = (float)tv_peak(&prof[l * TV_LEN], TV_SIDE, TV_OFFSET, r->sense, &x);
        if ((double)peak[n] < r->contrast) continue;
        at[n++] = (float)x;
        {
            double w[2 * TV_WINDOW + 1];
            const double k = tv_window(&prof[l * TV_LEN], (size_t)((long)TV_SIDE + lround(x)), w);
            for (u = 0; k > 1e-6 && u <= 2 * TV_WINDOW; u++) r->mean[u] += w[u] / k;
        }
    }
    r->offset = tv_quantile(at, n, 0.5);
    for (u = 0; u <= 2 * TV_WINDOW; u++) len += r->mean[u] * r->mean[u];
    if (!(len > 1e-12)) goto done;
    for (u = 0; u <= 2 * TV_WINDOW; u++) r->mean[u] /= sqrt(len);
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* ------------------------------------------------------------- the choice of heights */

/* How far a height h lies beyond the walls of its line, vox; without a next sheet the walls stand TRAILFACE_FREE_VOX off. */
static double tv_beyond(double h, double ref, double lo, double hi, double clear_vox)
{
    double a = isfinite(lo) ? lo + clear_vox : ref - TRAILFACE_FREE_VOX, b = isfinite(hi) ? hi - clear_vox : ref + TRAILFACE_FREE_VOX;
    if (a > b) a = b = 0.5 * (a + b);                                        /* sheets pressed together: their middle */
    return fmax(fmax(a - h, h - b), 0.0);
}

/* How near height h lies to the sheet's own mesh on line l: 1 on it, 0 from TRAILFACE_MESH_VOX on and without it. */
static double tv_mesh(const TrailFaceLines *L, size_t l, double h)
{
    const double y = L->mesh != NULL ? (double)L->mesh[L->node[l]] : NAN;
    return isfinite(y) ? fmax(1.0 - fabs(y - h) / TRAILFACE_MESH_VOX, 0.0) : 0.0;
}

/* cost[a] of the surface at ref + a - TV_REACH on line l; p NULL: the scan is not there. */
static void tv_cost(const TrailFaceLines *L, size_t l, const TvRule *r, const TrailFaceOpts *o, const float *p, double ref, double lo, double hi, double guess, double spread,
                    double cost[TV_LABELS])
{
    double e[TV_LABELS + 1], s[TV_LABELS + 1];
    const double x = (double)(TV_SIDE - TV_REACH) + r->offset, f = x - floor(x);
    const size_t c = (size_t)floor(x);
    int a = 0, u = 0;
    memset(e, 0, sizeof e); memset(s, 0, sizeof s);
    for (a = 0; p != NULL && a <= TV_LABELS; a++) {
        double w[2 * TV_WINDOW + 1];
        const double k = tv_window(p, c + (size_t)a, w) + r->contrast;       /* flat places are like nothing */
        e[a] = fmin(tv_step(p, c + (size_t)a, r->sense) / r->contrast, TRAILFACE_STEP_CAP);
        for (u = 0; u <= 2 * TV_WINDOW; u++) s[a] += w[u] * r->mean[u] / k;
    }
    for (a = 0; a < TV_LABELS; a++) {
        const double t = (double)(a - TV_REACH);
        cost[a] = o->prior * fabs(ref + t - guess) / spread + TRAILFACE_WALL * tv_beyond(ref + t, ref, lo, hi, o->clear_vox) -
                  ((1.0 - f) * e[a] + f * e[a + 1]) - o->profile * ((1.0 - f) * s[a] + f * s[a + 1]);
        cost[a] -= o->mesh * tv_mesh(L, l, ref + t);
    }
}

typedef struct TvPair { int32_t a, b; } TvPair;

/* One height per sample (every TV_STRIDE-th solved node): shift[ns], vox from the present surface.  One minimum cut per
 * connected gap; sid[nn] numbers the samples.  0 on success. */
static int tv_choose(Arena_T arena, const TrailFaceLines *L, const uint8_t *solve, const TvRule *r, const TrailFaceOpts *o, const float *ref,
                     const float *lo, const float *hi, const float *guess, const float *spread, const float *prof, const uint8_t *ok, int32_t *sid, float *shift, TrailFaceStats *st)
{
    const size_t nn = L->ni * L->nj;
    int32_t *node = (int32_t *)ARENA_ALLOC(arena, (nn / (TV_STRIDE * TV_STRIDE) + L->ni + L->nj + 1) * sizeof *node);
    int32_t *gap = NULL, *first = NULL, *order = NULL, *local = NULL, *pfirst = NULL, *rank = NULL;
    TvPair *pair = NULL, *sorted = NULL;
    double *cost = NULL;
    UnionFind uf;
    size_t k = 0, ns = 0, np = 0, ng = 0, s = 0;
    int64_t q = 0;
    int bad = 0;
    for (k = 0; k < nn; k++) {
        sid[k] = -1;
        if (!solve[k] || L->of[k] < 0 || (k % L->ni) % TV_STRIDE || (k / L->ni) % TV_STRIDE) continue;
        node[ns] = (int32_t)k;
        sid[k] = (int32_t)ns++;
    }
    if (ns == 0) return 0;
    cost = (double *)ARENA_ALLOC(arena, ns * TV_LABELS * sizeof *cost);
    pair = (TvPair *)ARENA_ALLOC(arena, (2 * ns + 1) * sizeof *pair); sorted = (TvPair *)ARENA_ALLOC(arena, (2 * ns + 1) * sizeof *sorted);
    gap = (int32_t *)ARENA_ALLOC(arena, ns * sizeof *gap); local = (int32_t *)ARENA_ALLOC(arena, ns * sizeof *local);
    order = (int32_t *)ARENA_ALLOC(arena, ns * sizeof *order);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (q = 0; q < (int64_t)ns; q++) {
        const size_t at = (size_t)node[q], l = (size_t)L->of[at], i = at % L->ni, j = at / L->ni;
        double *c = &cost[(size_t)q * TV_LABELS];
        int hold = 0, way = 0, a = 0;
        tv_cost(L, l, r, o, ok[l] ? &prof[l * TV_LEN] : NULL, (double)ref[at], (double)lo[at], (double)hi[at], (double)guess[at], (double)spread[at], c);
        for (way = 0; way < 4; way++) {                                     /* a measured node within a stride holds the sample */
            const long di = way == 0 ? -1 : (way == 1 ? 1 : 0), dj = way == 2 ? -1 : (way == 3 ? 1 : 0);
            int m = 0;
            for (m = 1; m <= TV_STRIDE; m++) {
                const long p = (long)i + m * di, v = (long)j + m * dj;
                size_t to = 0;
                if (p < 0 || v < 0 || p >= (long)L->ni || v >= (long)L->nj) break;
                to = (size_t)v * L->ni + (size_t)p;
                if (L->of[to] < 0) break;
                if (!solve[to]) { hold++; break; }
            }
        }
        for (a = 0; hold && a < TV_LABELS; a++) {
            const double t = fabs((double)(a - TV_REACH));
            c[a] += o->smooth * t * (double)hold + TRAILFACE_WALL * fmax(t - (double)TV_STEP, 0.0);
        }
    }
    uf = UF_new(arena, (int32_t)ns);
    for (s = 0; s < ns; s++) {
        const size_t at = (size_t)node[s];
        int way = 0;
        for (way = 0; way < 2; way++) {
            const size_t step = way ? L->ni : 1, to = at + TV_STRIDE * step;
            int m = 0, whole = 1;
            if (way ? to >= nn : at % L->ni + TV_STRIDE >= L->ni) continue;
            if (sid[to] < 0) continue;
            for (m = 1; m < TV_STRIDE; m++) whole = whole && L->of[at + (size_t)m * step] >= 0;
            if (!whole) continue;                                           /* a cut runs between them */
            pair[np].a = (int32_t)s; pair[np++].b = sid[to];
            uf_union(&uf, (int32_t)s, sid[to]);
        }
    }
    {   /* samples and pairs by gap */
        int32_t *root = (int32_t *)ARENA_ALLOC(arena, ns * sizeof *root);
        for (s = 0; s < ns; s++) root[s] = -1;
        for (s = 0; s < ns; s++) {
            const int32_t top = uf_find(&uf, (int32_t)s);
            if (root[top] < 0) root[top] = (int32_t)ng++;
            gap[s] = root[top];
        }
        first = (int32_t *)ARENA_CALLOC(arena, ng + 2, sizeof *first); pfirst = (int32_t *)ARENA_CALLOC(arena, ng + 2, sizeof *pfirst);
        for (s = 0; s < ns; s++) first[gap[s] + 2]++;
        for (s = 0; s < np; s++) pfirst[gap[pair[s].a] + 2]++;
        for (s = 2; s < ng + 2; s++) { first[s] += first[s - 1]; pfirst[s] += pfirst[s - 1]; }
        for (s = 0; s < ns; s++) order[first[gap[s] + 1]++] = (int32_t)s;
        for (s = 0; s < ns; s++) local[order[s]] = (int32_t)s - first[gap[order[s]]];
        for (s = 0; s < np; s++) sorted[pfirst[gap[pair[s].a] + 1]++] = pair[s];
        rank = (int32_t *)ARENA_ALLOC(arena, ng * sizeof *rank);            /* the largest gap first */
        for (s = 0; s < ng; s++) {
            rank[s] = (int32_t)s;
            if ((size_t)(first[s + 1] - first[s]) > st->largest) st->largest = (size_t)(first[s + 1] - first[s]);
        }
        for (s = 1; s < ng; s++)
            if (first[rank[s] + 1] - first[rank[s]] > first[rank[0] + 1] - first[rank[0]]) { const int32_t x = rank[0]; rank[0] = rank[s]; rank[s] = x; }
        st->gaps = ng;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
#endif
    for (q = 0; q < (int64_t)ng; q++) {
        const int32_t t = rank[q], n = first[t + 1] - first[t], m = pfirst[t + 1] - pfirst[t];
        Arena_T own = Arena_new_sized((size_t)1 << 20);
        double *d = (double *)ARENA_ALLOC(own, (size_t)n * TV_LABELS * sizeof *d);
        int32_t *pa = (int32_t *)ARENA_ALLOC(own, ((size_t)m + 1) * sizeof *pa), *pb = (int32_t *)ARENA_ALLOC(own, ((size_t)m + 1) * sizeof *pb);
        int32_t *label = (int32_t *)ARENA_ALLOC(own, (size_t)n * sizeof *label), e = 0;
        for (e = 0; e < n; e++) memcpy(&d[(size_t)e * TV_LABELS], &cost[(size_t)order[first[t] + e] * TV_LABELS], TV_LABELS * sizeof *d);
        for (e = 0; e < m; e++) { pa[e] = local[sorted[pfirst[t] + e].a]; pb[e] = local[sorted[pfirst[t] + e].b]; }
        if (LabelSnap_solve_shifts(own, d, n, TV_LABELS, pa, pb, m, o->smooth, TV_STEP, label) != 0) bad |= 1;
        else for (e = 0; e < n; e++) shift[order[first[t] + e]] = (float)(label[e] - TV_REACH);
        Arena_dispose(&own);
    }
    return bad ? -1 : 0;
}

int TrailFace_find(Arena_T arena, const TrailFaceLines *L, const uint8_t *solve, const float *ref, const float *lo,
                   const float *hi, const float *guess, const float *spread, const TrailFaceOpts *o, float *face, float *clear,
                   TrailFaceStats *st)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = L->ni * L->nj;
    const double t0 = ves_clock_sec();
    TrailFaceStats s0;
    TvRule rule;
    float *prof = NULL, *shift = NULL, *moved = NULL;
    uint8_t *ok = NULL;
    int32_t *sid = NULL;
    size_t k = 0, n = 0;
    int64_t q = 0;
    int rc = 1;
    if (st == NULL) st = &s0;
    memset(st, 0, sizeof *st);
    for (k = 0; k < nn; k++) { face[k] = NAN; clear[k] = 0.0f; }
    if (L->n == 0 || L->ng < 2) goto done;
    prof = (float *)ARENA_ALLOC(arena, L->n * TV_LEN * sizeof *prof); ok = (uint8_t *)ARENA_ALLOC(arena, L->n);
    tv_profiles(arena, L, ref, o->sigma_nodes, prof, ok);
    rc = tv_rule(arena, L, solve, prof, ok, o->sense, &rule);
    st->measured = rule.n; st->sense = rule.sense; st->offset = rule.offset; st->contrast = rule.contrast;
    if (rc != 0) goto done;
    sid = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *sid);
    shift = (float *)ARENA_CALLOC(arena, nn / (TV_STRIDE * TV_STRIDE) + L->ni + L->nj + 1, sizeof *shift);
    if (tv_choose(arena, L, solve, &rule, o, ref, lo, hi, guess, spread, prof, ok, sid, shift, st) != 0) {
        fprintf(stderr, "ERROR: trail face: a gap's minimum cut failed\n");
        rc = -1;
        goto done;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (q = 0; q < (int64_t)L->n; q++) {                                   /* every solved node: the chosen heights around it */
        const size_t at = (size_t)L->node[q], i = at % L->ni, j = at / L->ni;
        const size_t i0 = i - i % TV_STRIDE, j0 = j - j % TV_STRIDE;
        double sum = 0.0, w = 0.0, t = 0.0, e = 0.0, x = 0.0, c = 0.0;
        int a = 0, b = 0;
        if (!solve[at] || !ok[q]) continue;
        for (b = 0; b < 2; b++)
            for (a = 0; a < 2; a++) {
                const size_t p = i0 + (size_t)a * TV_STRIDE, v = j0 + (size_t)b * TV_STRIDE;
                const double fi = (double)(i - i0) / TV_STRIDE, fj = (double)(j - j0) / TV_STRIDE;
                const double y = (a ? fi : 1.0 - fi) * (b ? fj : 1.0 - fj);
                if (!(y > 0.0) || p >= L->ni || v >= L->nj || sid[v * L->ni + p] < 0) continue;
                sum += y * (double)shift[sid[v * L->ni + p]]; w += y;
            }
        if (!(w > 0.0)) continue;
        t = sum / w;
        e = tv_peak(&prof[(size_t)q * TV_LEN], (size_t)lround((double)TV_SIDE + t + rule.offset), 1, rule.sense, &x);
        x += (double)lround((double)TV_SIDE + t + rule.offset) - (double)TV_SIDE - rule.offset;
        c = fmin(fmax(e / rule.contrast, 0.0), 1.0) * w;
        c *= fmax(1.0 - tv_beyond((double)ref[at] + x, (double)ref[at], (double)lo[at], (double)hi[at], o->clear_vox), 0.0);
        if (o->mesh > 0.0 && tv_mesh(L, (size_t)q, (double)ref[at] + t) > 0.0) {   /* on its own mesh: that, by how near it is */
            const double m = fmin(2.0 * tv_mesh(L, (size_t)q, (double)ref[at] + t), 1.0);
            x = m * ((double)L->mesh[at] - (double)ref[at]) + (1.0 - m) * x;
            c = fmax(c, m);
        }
        face[at] = (float)((double)ref[at] + x);
        clear[at] = (float)c;
    }
    moved = (float *)ARENA_ALLOC(arena, (L->n + 1) * sizeof *moved);
    for (k = 0; k < L->n; k++) {
        const size_t at = (size_t)L->node[k];
        if (!solve[at]) continue;
        st->solved++;
        if (!(clear[at] > 0.5f)) continue;
        st->clear++;
        st->on_mesh += o->mesh > 0.0 && tv_mesh(L, k, (double)face[at]) > 0.5;
        moved[n++] = fabsf(face[at] - ref[at]);
    }
    st->moved_p50 = tv_quantile(moved, n, 0.5); st->moved_p90 = tv_quantile(moved, n, 0.9);
    rc = 0;
done:
    st->seconds = ves_clock_sec() - t0;
    Arena_restore(arena, mark);
    return rc;
}

/* ------------------------------------------------------------- tests */

#define TV_CHECK(cond, what) \
    do { if (!(cond)) { fprintf(stderr, "FAIL closeup_trailface: %s (%s:%d)\n", (what), __FILE__, __LINE__); fails++; } } while (0)

enum { TV_NI = 72, TV_NJ = 60, TV_HALF = 46, TV_NG = 2 * TV_HALF + 1 };

/* Where the hidden sheet lies on the line of node (i, j): on the plate at the gap's edge, up to 9 vox off it inside. */
static double tv_test_sheet(long i, long j)
{
    const double x = (double)(i - 36) / 14.0, y = (double)(j - 30) / 12.0;
    return 9.0 * exp(-(x * x + y * y)) + 0.8 * sin((double)i / 9.0) * cos((double)j / 7.0);
}

/* A stack of papyrus on every line: the sheet, whose face looks along sense and lies 1.5 vox ahead of the surface, and its
 * neighbours 12 vox apart. */
static void tv_test_grey(uint8_t *grey, const int32_t *node, size_t n, double sense, uint32_t *rng)
{
    size_t l = 0, s = 0;
    for (l = 0; l < n; l++) {
        const double at = tv_test_sheet((long)node[l] % TV_NI, (long)node[l] / TV_NI);
        for (s = 0; s < TV_NG; s++) {
            const double h = sense * ((double)s - TV_HALF - at) - 1.5;         /* ahead of the face > 0 */
            const double m = h - 12.0 * floor(h / 12.0);                    /* 0 .. 5: the gap ahead; 5 .. 12: the next one's papyrus */
            const double in = m < 5.0 ? 0.0 : 1.0;
            *rng = *rng * 1664525u + 1013904223u;
            grey[l * TV_NG + s] = (uint8_t)(60.0 + 60.0 * in + (double)(*rng >> 24) / 255.0 * 30.0 - 15.0);
        }
    }
}

static int tv_test_run(double sense, int walls, int told, int mesh)
{
    enum { NN = TV_NI * TV_NJ };
    Arena_T arena = Arena_new_sized((size_t)1 << 20);
    int32_t *of = (int32_t *)ARENA_ALLOC(arena, NN * sizeof *of), *node = (int32_t *)ARENA_ALLOC(arena, NN * sizeof *node);
    uint8_t *solve = (uint8_t *)ARENA_CALLOC(arena, NN, 1), *grey = (uint8_t *)ARENA_ALLOC(arena, (size_t)NN * TV_NG);
    float *ref = (float *)ARENA_ALLOC(arena, NN * sizeof *ref), *lo = (float *)ARENA_ALLOC(arena, NN * sizeof *lo);
    float *hi = (float *)ARENA_ALLOC(arena, NN * sizeof *hi), *face = (float *)ARENA_ALLOC(arena, NN * sizeof *face);
    float *clear = (float *)ARENA_ALLOC(arena, NN * sizeof *clear), *spread = (float *)ARENA_ALLOC(arena, NN * sizeof *spread);
    float *own = (float *)ARENA_ALLOC(arena, NN * sizeof *own);
    TrailFaceLines L;
    TrailFaceOpts o;
    TrailFaceStats st;
    size_t k = 0, n = 0, off = 0, found = 0;
    double worst = 0.0;
    uint32_t rng = 77u;
    int fails = 0;
    memset(&L, 0, sizeof L);
    for (k = 0; k < NN; k++) {
        const long i = (long)k % TV_NI, j = (long)k / TV_NI;
        const double x = (double)(i - 36) / 28.0, y = (double)(j - 30) / 24.0, t = tv_test_sheet(i, j);
        solve[k] = (uint8_t)(x * x + y * y < 1.0);
        of[k] = i == 36 && j < 30 ? -1 : (int32_t)n;                        /* a cut that ends in the middle */
        if (of[k] < 0) solve[k] = 0;
        else node[n++] = (int32_t)k;
        ref[k] = solve[k] ? 0.0f : (float)t;                                /* the plate goes straight across */
        spread[k] = (float)(1.0 + 7.0 * fmax(1.0 - sqrt(x * x + y * y), 0.0));
        lo[k] = walls ? (float)(t - 12.0) : NAN; hi[k] = walls ? (float)(t + 12.0) : NAN;
        own[k] = solve[k] && i < 36 ? (float)(t + 1.0) : NAN;               /* its mesh on the left half, a voxel off its face's place */
    }
    tv_test_grey(grey, node, n, sense, &rng);
    L.ni = TV_NI; L.nj = TV_NJ; L.n = n; L.ng = TV_NG; L.half = TV_HALF; L.of = of; L.node = node; L.grey = grey;
    if (mesh) L.mesh = own;
    TrailFaceOpts_default(&o);
    o.sense = told;
    TV_CHECK(TrailFace_find(arena, &L, solve, ref, lo, hi, ref, spread, &o, face, clear, &st) == 0, "the faces are found");
    if (told * sense < 0.0) {                                               /* the back of the sheet, 7 vox behind its front */
        TV_CHECK(st.sense * sense < 0.0, "the caller's side is kept");
        Arena_dispose(&arena);
        return fails;
    }
    for (k = 0; k < NN; k++) {
        const double e = fabs((double)face[k] - tv_test_sheet((long)k % TV_NI, (long)k / TV_NI));
        if (!solve[k]) { off += isfinite(face[k]) || clear[k] > 0.0f; continue; }
        if (!(clear[k] > 0.5f)) continue;
        found++;
        if (e > worst) worst = e;
    }
    fprintf(stderr, "  trail face: face %+.0f, %.2f vox ahead, contrast %.0f; %zu of %zu nodes clear, worst %.2f vox off; moved %.1f / %.1f; "
            "%zu gaps (%.2f s)\n", st.sense, st.offset, st.contrast, st.clear, st.solved, worst, st.moved_p50, st.moved_p90, st.gaps, st.seconds);
    if (mesh) {
        size_t on = 0, held = 0;
        for (k = 0; k < NN; k++) {
            if (!isfinite(own[k]) || !solve[k]) continue;
            on++;
            held += fabs((double)face[k] - (double)own[k]) < 0.05 && clear[k] > 0.95f;
        }
        TV_CHECK(on > 500 && (double)held > 0.95 * (double)on && st.on_mesh >= held, "the sheet's own mesh is taken where it is");
    } else {
        TV_CHECK(st.on_mesh == 0, "no mesh, none taken");
    }
    TV_CHECK(off == 0, "nothing is said on measured nodes");
    TV_CHECK(st.sense * sense > 0.0 && fabs(st.offset - sense * 1.5) < 0.6, "which way the face looks, and how far ahead");
    if (walls) {
        TV_CHECK((double)found > 0.9 * (double)st.solved && worst < 1.6, "the sheet is found again between the next ones");
    } else {
        TV_CHECK(st.moved_p90 <= TRAILFACE_FREE_VOX + 1.0, "without next sheets the search stays near");
    }
    Arena_dispose(&arena);
    return fails;
}

int TrailFace_selftest(void)
{
    int fails = tv_test_run(1.0, 1, 0, 0) + tv_test_run(-1.0, 1, -1, 0) + tv_test_run(-1.0, 0, 0, 0) + tv_test_run(1.0, 1, -1, 0) +
                tv_test_run(1.0, 1, 1, 1);
    {   /* no scan: no rule, nothing said */
        Arena_T arena = Arena_new_sized((size_t)1 << 20);
        int32_t of[64], node[64];
        uint8_t solve[64], grey[64 * 9];
        float ref[64], wall[64], one[64], face[64], clear[64];
        TrailFaceLines L;
        TrailFaceOpts o;
        int k = 0, said = 0;
        memset(grey, 0, sizeof grey); memset(&L, 0, sizeof L);
        for (k = 0; k < 64; k++) { of[k] = node[k] = k; solve[k] = (uint8_t)(k % 3 == 0); ref[k] = 0.0f; wall[k] = NAN; one[k] = 1.0f; }
        L.ni = L.nj = 8; L.n = 64; L.ng = 9; L.half = 4.0; L.of = of; L.node = node; L.grey = grey;
        TrailFaceOpts_default(&o);
        TV_CHECK(TrailFace_find(arena, &L, solve, ref, wall, wall, ref, one, &o, face, clear, NULL) == 1, "without a scan there is no rule");
        for (k = 0; k < 64; k++) said += isfinite(face[k]) || clear[k] > 0.0f;
        TV_CHECK(said == 0, "and nothing is said");
        L.n = 0;
        TV_CHECK(TrailFace_find(arena, &L, solve, ref, wall, wall, ref, one, &o, face, clear, NULL) == 1, "no lines at all");
        Arena_dispose(&arena);
    }
    fprintf(stderr, "closeup_trailface selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}
