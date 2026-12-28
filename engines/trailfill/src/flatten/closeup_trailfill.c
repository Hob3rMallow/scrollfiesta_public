/* closeup_trailfill.c -- see closeup_trailfill.h */
#include "closeup_trailfill.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/kdtree.h"
#include "../common/mesh_bin.h"
#include "../common/pipeline_constants.h"
#include "../common/raw_sample.h"
#include "sparse_solve.h"
#include "../common/union_find.h"
#include "../common/ves_platform.h"

enum {
    TF_CUBE = 128,                       /* edge of a mesh cube and of a scan chunk, vox */
    TF_CELL = 8,                         /* edge of a triangle cell, vox */
    TF_CELLS = TF_CUBE / TF_CELL + 2,    /* triangle cells along a cube, with one outside on either side */
    TF_STENCIL = 7,                      /* a node and the later nodes of the 13-point thin-plate stencil */
    TF_CUTS = 4,                         /* cubes that a line shorter than a cube can pass */
    TF_FIT = 7,                          /* reach of the tangent plane's window, nodes */
    TF_FRAME = 12,                       /* reach of the window that fits the sheet's frame beside a gap, nodes */
    TF_WINDOW = (2 * TF_FRAME + 1) * (2 * TF_FRAME + 1),
    TF_JOIN = 2,                         /* marks of a layer's step this near each other are one line, nodes */
    TF_TWICE_JOIN = 5,                   /* pieces of a place that lies over itself this near each other are one, half-lattice cells */
    TF_AT_EDGE = 8,                      /* a cut that ends this near an edge of the surface runs out to it, nodes */
    TF_MIN_SIDE = 8                      /* below this the stencil's offsets would coincide */
};

const double TrailFill_bin_vox[TRAILFILL_BINS + 1] = { 0.0, 8.0, 16.0, 32.0, 64.0, 1e9 };

void TrailFillOpts_default(TrailFillOpts *o)
{
    memset(o, 0, sizeof *o);
    o->reach_vox = TRAILFILL_REACH_VOX;
    o->line_vox = TRAILFILL_LINE_VOX;
    o->weld_vox = TRAILFILL_WELD_VOX;
    o->tension_nodes = TRAILFILL_TENSION_NODES;
    o->evidence = 1;
    o->cuts = 1;
    o->heal = 1;
    o->walls = 1;
    o->face_passes = TRAILFILL_FACE_PASSES;
    o->face_weld_vox = TRAILFILL_FACE_WELD_VOX;
    o->own_step_vox = TRAILFILL_OWN_STEP_VOX;
    TrailFaceOpts_default(&o->face);
}

static int tf_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int tf_thread(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

static int tf_cmp_float(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* The p-quantile of v[0, n); v is sorted on the way. */
static double tf_quantile(float *v, size_t n, double p)
{
    if (n == 0) return 0.0;
    qsort(v, n, sizeof *v, tf_cmp_float);
    return (double)v[(size_t)(p * (double)(n - 1) + 0.5)];
}

/* ------------------------------------------------------------- lattice masks */

/* Squared distance, in nodes, from every node to the nearest one with src set; INT64_MAX when there is none.  Columns
 * by two sweeps, rows by the lower envelope of parabolas (Meijster, Roerdink and Hesselink 2000). */
static void tf_distance2(Arena_T arena, const uint8_t *src, size_t ni, size_t nj, int64_t *out)
{
    const Arena_Mark mark = Arena_save(arena);
    const int32_t none = (int32_t)(ni + nj);
    int32_t *g = (int32_t *)ARENA_ALLOC(arena, ni * nj * sizeof *g);
    int32_t *work = (int32_t *)ARENA_ALLOC(arena, (size_t)tf_threads() * 2 * ni * sizeof *work);
    size_t k = 0;
    int64_t j = 0;
    for (k = 0; k < ni; k++) g[k] = src[k] ? 0 : none;
    for (k = ni; k < ni * nj; k++) g[k] = src[k] ? 0 : (g[k - ni] < none ? g[k - ni] + 1 : none);
    for (k = ni * (nj - 1); k-- > 0;)
        if (g[k + ni] + 1 < g[k]) g[k] = g[k + ni] + 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (j = 0; j < (int64_t)nj; j++) {
        const int32_t *h = &g[(size_t)j * ni];
        int32_t *s = &work[(size_t)tf_thread() * 2 * ni], *t = s + ni;
        int64_t *d = &out[(size_t)j * ni];
        int64_t q = 0, u = 0;
        s[0] = 0; t[0] = 0;
        for (u = 1; u < (int64_t)ni; u++) {
            const int64_t hu = h[u];
            while (q >= 0) {
                const int64_t a = t[q] - s[q], b = t[q] - u, hs = h[s[q]];
                if (a * a + hs * hs <= b * b + hu * hu) break;
                q--;
            }
            if (q < 0) {
                q = 0; s[0] = (int32_t)u;
            } else {
                const int64_t i = s[q], hs = h[i];
                const int64_t w = 1 + (u * u - i * i + hu * hu - hs * hs) / (2 * (u - i));
                if (w < (int64_t)ni) { q++; s[q] = (int32_t)u; t[q] = (int32_t)w; }
            }
        }
        for (u = (int64_t)ni - 1; u >= 0; u--) {
            const int64_t a = u - s[q], hs = h[s[q]];
            d[u] = hs >= none ? INT64_MAX : a * a + hs * hs;
            if (u == t[q]) q--;
        }
    }
    Arena_restore(arena, mark);
}

/* out: the closing of src by a disk of r nodes, i.e. every node that no disk of that size free of src covers. */
static void tf_closing(Arena_T arena, const uint8_t *src, size_t ni, size_t nj, double r, uint8_t *out)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t pad = (size_t)ceil(r) + 2, mi = ni + 2 * pad, mj = nj + 2 * pad;
    const double r2 = r * r;
    uint8_t *m = (uint8_t *)ARENA_CALLOC(arena, mi * mj, 1);
    int64_t *d = (int64_t *)ARENA_ALLOC(arena, mi * mj * sizeof *d);
    size_t j = 0, i = 0, k = 0;
    for (j = 0; j < nj; j++) memcpy(&m[(j + pad) * mi + pad], &src[j * ni], ni);
    tf_distance2(arena, m, mi, mj, d);
    for (k = 0; k < mi * mj; k++) m[k] = (uint8_t)((double)d[k] > r2);
    tf_distance2(arena, m, mi, mj, d);
    for (j = 0; j < nj; j++)
        for (i = 0; i < ni; i++)
            out[j * ni + i] = (uint8_t)(src[j * ni + i] || (double)d[(j + pad) * mi + pad + i] > r2);
    Arena_restore(arena, mark);
}

/* Labels the 4-connected (or 8-connected) places of mask from 0 in lattice order; -1 elsewhere.  Returns their number. */
static size_t tf_label(Arena_T arena, const uint8_t *mask, size_t ni, size_t nj, int eight, int32_t *label)
{
    static const int di[8] = { 1, -1, 0, 0, 1, 1, -1, -1 }, dj[8] = { 0, 0, 1, -1, 1, -1, 1, -1 };
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = ni * nj;
    int32_t *stack = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *stack);
    size_t k = 0, top = 0, count = 0;
    for (k = 0; k < nn; k++) label[k] = -1;
    for (k = 0; k < nn; k++) {
        if (!mask[k] || label[k] >= 0) continue;
        label[k] = (int32_t)count;
        stack[top++] = (int32_t)k;
        while (top > 0) {
            const size_t at = (size_t)stack[--top];
            const long i = (long)(at % ni), j = (long)(at / ni);
            int q = 0;
            for (q = 0; q < (eight ? 8 : 4); q++) {
                const long a = i + di[q], b = j + dj[q];
                size_t to = 0;
                if (a < 0 || b < 0 || a >= (long)ni || b >= (long)nj) continue;
                to = (size_t)b * ni + (size_t)a;
                if (!mask[to] || label[to] >= 0) continue;
                label[to] = (int32_t)count;
                stack[top++] = (int32_t)to;
            }
        }
        count++;
    }
    Arena_restore(arena, mark);
    return count;
}

/* Which labelled places touch the lattice's border: open[label] = 1. */
static void tf_open_labels(const int32_t *label, size_t ni, size_t nj, uint8_t *open)
{
    size_t i = 0, j = 0;
    for (i = 0; i < ni; i++) {
        if (label[i] >= 0) open[label[i]] = 1;
        if (label[(nj - 1) * ni + i] >= 0) open[label[(nj - 1) * ni + i]] = 1;
    }
    for (j = 0; j < nj; j++) {
        if (label[j * ni] >= 0) open[label[j * ni]] = 1;
        if (label[j * ni + ni - 1] >= 0) open[label[j * ni + ni - 1]] = 1;
    }
}

/* The number of enclosed empty places of `full` without a node of cut (nullable); those whose every node lies within r nodes
 * of it are filled when fill is set (full[k] = 1). */
static size_t tf_enclosed(Arena_T arena, uint8_t *full, const uint8_t *cut, size_t ni, size_t nj, double r, int fill)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = ni * nj;
    uint8_t *empty = (uint8_t *)ARENA_ALLOC(arena, nn), *open = NULL;
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label);
    int64_t *d = NULL;
    size_t k = 0, n = 0, enclosed = 0;
    for (k = 0; k < nn; k++) empty[k] = (uint8_t)!full[k];
    n = tf_label(arena, empty, ni, nj, 0, label);
    open = (uint8_t *)ARENA_CALLOC(arena, n ? n : 1, 1);
    tf_open_labels(label, ni, nj, open);
    for (k = 0; cut != NULL && k < nn; k++)
        if (label[k] >= 0 && cut[k]) open[label[k]] = 1;
    for (k = 0; k < n; k++) enclosed += !open[k];
    if (fill && enclosed > 0) {
        d = (int64_t *)ARENA_ALLOC(arena, nn * sizeof *d);
        tf_distance2(arena, full, ni, nj, d);
        for (k = 0; k < nn; k++)
            if (label[k] >= 0 && (double)d[k] > r * r) open[label[k]] = 1;       /* too wide: stays */
        for (k = 0; k < nn; k++)
            if (label[k] >= 0 && !open[label[k]]) full[k] = 1;
    }
    Arena_restore(arena, mark);
    return enclosed;
}

static int tf_neighbours(size_t ni, size_t nj, size_t at, size_t to[4])
{
    const size_t i = at % ni, j = at / ni;
    int m = 0;
    if (i > 0) to[m++] = at - 1;
    if (i + 1 < ni) to[m++] = at + 1;
    if (j > 0) to[m++] = at - ni;
    if (j + 1 < nj) to[m++] = at + ni;
    return m;
}

/* Whether the measured nodes a and b are neighbours in the scan as they are on the chart. */
static int tf_beside(const CloseupGrid *g, int32_t a, int32_t b)
{
    const long ni = (long)g->ni, di = (long)a % ni - (long)b % ni, dj = (long)a / ni - (long)b / ni;
    const float *p = &g->pos[(size_t)a * 3], *q = &g->pos[(size_t)b * 3];
    const double z = (double)p[0] - q[0], y = (double)p[1] - q[1], x = (double)p[2] - q[2];
    return sqrt(z * z + y * y + x * x) <= TRAILFILL_PART_STRETCH * g->h * hypot((double)di, (double)dj) + TRAILFILL_LINE_VOX;
}

/* Separate measured parts lie where they do on the chart because the sheet between them is missing, or because something packed
 * them there.  Every node of `full` is reached from a measured node; where two parts meet, their two measured nodes are compared:
 * neighbours in the scan as well at one meeting place, and the parts belong together.  A group of parts that meets one it does not
 * belong to is closed by itself, and nothing is left between the two.  Takes nodes from full; returns the number of such groups. */
static size_t tf_separate(Arena_T arena, const CloseupGrid *g, const uint8_t *data, double r, uint8_t *full)
{
    static const long di[4] = { 1, 0, 1, -1 }, dj[4] = { 0, 1, 1, 1 };
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    int32_t *part = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *part), *from = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *from);
    int32_t *queue = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *queue);
    const size_t parts = tf_label(arena, data, g->ni, g->nj, 1, part);
    uint8_t *apart = (uint8_t *)ARENA_CALLOC(arena, parts + 1, 1), *own = NULL, *mine = NULL;
    size_t k = 0, head = 0, tail = 0, count = 0;
    int look = 0, q = 0;
    UnionFind uf;
    if (parts < 2) { Arena_restore(arena, mark); return 0; }
    uf = UF_new(arena, (int32_t)parts);
    for (k = 0; k < nn; k++) {
        from[k] = data[k] ? (int32_t)k : -1;
        if (data[k]) queue[tail++] = (int32_t)k;
    }
    while (head < tail) {
        const size_t at = (size_t)queue[head++];
        size_t to[4];
        const int m = tf_neighbours(g->ni, g->nj, at, to);
        for (q = 0; q < m; q++) {
            if (!full[to[q]] || from[to[q]] >= 0) continue;
            from[to[q]] = from[at];
            queue[tail++] = (int32_t)to[q];
        }
    }
    for (look = 0; look < 3; look++) {                      /* who belongs together; who meets another; what lies between */
        for (k = 0; k < nn; k++) {
            for (q = 0; q < 4 && from[k] >= 0; q++) {
                const long i = (long)(k % g->ni) + di[q], j = (long)(k / g->ni) + dj[q];
                size_t to = 0;
                int32_t a = 0, b = 0;
                if (i < 0 || i >= (long)g->ni || j >= (long)g->nj) continue;
                to = (size_t)j * g->ni + (size_t)i;
                if (!full[k] || !full[to] || from[to] < 0) continue;
                a = part[from[k]]; b = part[from[to]];
                if (a == b) continue;
                if (look == 0) {
                    if (tf_beside(g, from[k], from[to])) uf_union(&uf, a, b);
                } else if (uf_find(&uf, a) != uf_find(&uf, b)) {
                    if (look == 1) apart[uf_find(&uf, a)] = apart[uf_find(&uf, b)] = 1;
                    else full[data[k] ? to : k] = 0;
                }
            }
        }
        if (look != 1) continue;
        for (k = 0; k < parts; k++) {
            size_t p = 0;
            if (!apart[k]) continue;
            count++;
            if (own == NULL) { own = (uint8_t *)ARENA_ALLOC(arena, nn); mine = (uint8_t *)ARENA_ALLOC(arena, nn); }
            for (p = 0; p < nn; p++) mine[p] = (uint8_t)(data[p] && uf_find(&uf, part[p]) == (int32_t)k);
            tf_closing(arena, mine, g->ni, g->nj, r, own);
            for (p = 0; p < nn; p++) {
                mine[p] = (uint8_t)(from[p] >= 0 && uf_find(&uf, part[from[p]]) == (int32_t)k);
                own[p] = (uint8_t)(own[p] || (mine[p] && g->state[p] != CLOSEUP_NODE_NONE));
            }
            (void)tf_enclosed(arena, own, NULL, g->ni, g->nj, r, 1);
            for (p = 0; p < nn; p++)
                if (mine[p] && !own[p]) full[p] = 0;
        }
        if (count == 0) break;
    }
    Arena_restore(arena, mark);
    return count;
}

/* The nodes to solve: solve[k] = 1 on every node that is not measured and lies in the closing of the measured ones, was
 * extrapolated before, or is enclosed by these; none that is cut, and only places that touch a measured node. */
static size_t tf_domain(Arena_T arena, const CloseupGrid *g, double reach_vox, const uint8_t *cut, uint8_t *solve,
                        TrailFillStats *st)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const double r = reach_vox / g->h;
    uint8_t *data = (uint8_t *)ARENA_ALLOC(arena, nn), *full = (uint8_t *)ARENA_ALLOC(arena, nn), *touch = NULL;
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label);
    size_t k = 0, n = 0, count = 0;
    st->measured = st->extrapolated = st->added = 0;
    for (k = 0; k < nn; k++) {
        data[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA);
        full[k] = (uint8_t)(g->state[k] != CLOSEUP_NODE_NONE);
        st->measured += data[k];
        st->extrapolated += (size_t)(full[k] && !data[k]);
    }
    st->holes_before = tf_enclosed(arena, full, NULL, g->ni, g->nj, r, 0);
    tf_closing(arena, data, g->ni, g->nj, r, solve);
    for (k = 0; k < nn; k++) full[k] = (uint8_t)(full[k] || solve[k]);
    (void)tf_enclosed(arena, full, NULL, g->ni, g->nj, r, 1);
    st->parts_apart = tf_separate(arena, g, data, r, full);
    for (k = 0; k < nn; k++) solve[k] = (uint8_t)(full[k] && !data[k] && !(cut != NULL && cut[k]));
    n = tf_label(arena, solve, g->ni, g->nj, 0, label);
    touch = (uint8_t *)ARENA_CALLOC(arena, n ? n : 1, 1);
    for (k = 0; k < nn; k++) {
        const size_t i = k % g->ni;
        if (label[k] < 0) continue;
        if ((i > 0 && data[k - 1]) || (i + 1 < g->ni && data[k + 1]) || (k >= g->ni && data[k - g->ni]) ||
            (k + g->ni < nn && data[k + g->ni]))
            touch[label[k]] = 1;
    }
    for (k = 0; k < nn; k++) {
        if (label[k] >= 0 && !touch[label[k]]) solve[k] = 0;
        count += solve[k];
        st->added += (size_t)(solve[k] && g->state[k] == CLOSEUP_NODE_NONE);
    }
    Arena_restore(arena, mark);
    return count;
}

/* v smoothed over the nodes where w is set: a Gaussian of sigma nodes divided by the weight it met; 0 where it met none. */
static void tf_blur(Arena_T arena, size_t ni, size_t nj, float *v, const uint8_t *w, double sigma)
{
    const Arena_Mark mark = Arena_save(arena);
    const long r = (long)ceil(3.0 * sigma);
    float *kernel = (float *)ARENA_ALLOC(arena, (size_t)(2 * r + 1) * sizeof *kernel);
    float *a = (float *)ARENA_ALLOC(arena, 2 * ni * nj * sizeof *a);     /* value and weight, blurred along the rows */
    int64_t j = 0;
    long q = 0;
    for (q = -r; q <= r; q++) kernel[q + r] = (float)exp(-0.5 * (double)(q * q) / (sigma * sigma));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (j = 0; j < (int64_t)nj; j++) {
        long i = 0;
        for (i = 0; i < (long)ni; i++) {
            const long lo = i - r < 0 ? 0 : i - r, hi = i + r > (long)ni - 1 ? (long)ni - 1 : i + r;
            float s = 0.0f, t = 0.0f;
            long p = 0;
            for (p = lo; p <= hi; p++) {
                const size_t k = (size_t)j * ni + (size_t)p;
                if (!w[k]) continue;
                s += kernel[p - i + r] * v[k];
                t += kernel[p - i + r];
            }
            a[2 * ((size_t)j * ni + (size_t)i)] = s;
            a[2 * ((size_t)j * ni + (size_t)i) + 1] = t;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (j = 0; j < (int64_t)nj; j++) {
        const long lo = (long)j - r < 0 ? 0 : (long)j - r, hi = (long)j + r > (long)nj - 1 ? (long)nj - 1 : (long)j + r;
        size_t i = 0;
        for (i = 0; i < ni; i++) {
            float s = 0.0f, t = 0.0f;
            long p = 0;
            for (p = lo; p <= hi; p++) {
                const float *b = &a[2 * ((size_t)p * ni + i)];
                s += kernel[p - (long)j + r] * b[0];
                t += kernel[p - (long)j + r] * b[1];
            }
            v[(size_t)j * ni + i] = t > 1e-6f ? s / t : 0.0f;
        }
    }
    Arena_restore(arena, mark);
}

/* ------------------------------------------------------------- the surface's frame at a node */

/* in[(j + reach) (2 reach + 1) + i + reach] = 1 on the nodes of the window around k that hang together with k inside it
 * (4-connected through use): what lies across a cut or a gap is not k's neighbourhood. */
static void tf_window(const uint8_t *use, size_t ni, size_t nj, size_t k, int reach, uint8_t *in)
{
    static const int di[4] = { 1, -1, 0, 0 }, dj[4] = { 0, 0, 1, -1 };
    const int side = 2 * reach + 1;
    const long i0 = (long)(k % ni) - reach, j0 = (long)(k / ni) - reach;
    int16_t stack[TF_WINDOW];
    int a = 0, b = 0, q = 0, top = 0, whole = 1;
    assert(reach <= TF_FRAME);
    for (b = 0; b < side; b++)
        for (a = 0; a < side; a++) {
            const long i = i0 + a, j = j0 + b;
            const int there = i >= 0 && j >= 0 && i < (long)ni && j < (long)nj && use[(size_t)j * ni + (size_t)i];
            in[b * side + a] = (uint8_t)there;
            whole = whole && there;
        }
    if (whole) return;
    for (q = 0; q < side * side; q++) in[q] = (uint8_t)(in[q] ? 2 : 0);
    if (in[reach * side + reach]) { in[reach * side + reach] = 1; stack[top++] = (int16_t)(reach * side + reach); }
    while (top > 0) {
        const int at = stack[--top];
        for (q = 0; q < 4; q++) {
            a = at % side + di[q]; b = at / side + dj[q];
            if (a < 0 || b < 0 || a >= side || b >= side || in[b * side + a] != 2) continue;
            in[b * side + a] = 1;
            stack[top++] = (int16_t)(b * side + a);
        }
    }
    for (q = 0; q < side * side; q++) in[q] = (uint8_t)(in[q] == 1);
}

/* The surface's frame at node k, f[0..2] = dX/du and f[3..5] = dX/dv, of the plane fitted to the nodes that hang together
 * with it (Gaussian weights of sigma nodes).  uv: the nodes' chart places (NULL: the lattice's, h apart).  -1 when they
 * spread by less than `spread` nodes squared in some direction. */
static int tf_frame(const uint8_t *use, const float *pos, const double *uv, double h, size_t ni, size_t nj, size_t k,
                    double sigma, int reach, double spread, double f[6])
{
    uint8_t in[TF_WINDOW];
    const int side = 2 * reach + 1;
    const long i0 = (long)(k % ni) - reach, j0 = (long)(k / ni) - reach;
    double w0 = 0.0, su = 0.0, sv = 0.0, suu = 0.0, suv = 0.0, svv = 0.0, det = 0.0;
    double x[3] = { 0.0, 0.0, 0.0 }, xu[3] = { 0.0, 0.0, 0.0 }, xv[3] = { 0.0, 0.0, 0.0 };
    int a = 0, b = 0, d = 0;
    tf_window(use, ni, nj, k, reach, in);
    for (b = 0; b < side; b++)
        for (a = 0; a < side; a++) {
            const double i = (double)(a - reach), j = (double)(b - reach);
            double w = 0.0, du = 0.0, dv = 0.0;
            size_t at = 0;
            if (!in[b * side + a]) continue;
            at = (size_t)(j0 + b) * ni + (size_t)(i0 + a);
            du = uv != NULL ? uv[at * 2] - uv[k * 2] : h * i;
            dv = uv != NULL ? uv[at * 2 + 1] - uv[k * 2 + 1] : h * j;
            if (!isfinite(du) || !isfinite(dv)) continue;
            w = exp(-0.5 * (i * i + j * j) / (sigma * sigma));
            w0 += w; su += w * du; sv += w * dv;
            suu += w * du * du; suv += w * du * dv; svv += w * dv * dv;
            for (d = 0; d < 3; d++) {
                const double y = (double)pos[at * 3 + (size_t)d];
                x[d] += w * y; xu[d] += w * du * y; xv[d] += w * dv * y;
            }
        }
    if (!(w0 > 0.0)) return -1;
    suu -= su * su / w0; suv -= su * sv / w0; svv -= sv * sv / w0;
    det = suu * svv - suv * suv;
    if (!(0.5 * (suu + svv) - sqrt(0.25 * (suu - svv) * (suu - svv) + suv * suv) > spread * h * h * w0)) return -1;
    for (d = 0; d < 3; d++) {
        const double p = xu[d] - su * x[d] / w0, q = xv[d] - sv * x[d] / w0;
        f[d] = (svv * p - suv * q) / det;
        f[3 + d] = (suu * q - suv * p) / det;
    }
    return 0;
}

/* The unit vector dX/dv x dX/du of a frame.  0 on success. */
static int tf_frame_normal(const double f[6], double out[3])
{
    double len = 0.0;
    int d = 0;
    out[0] = f[4] * f[2] - f[5] * f[1];
    out[1] = f[5] * f[0] - f[3] * f[2];
    out[2] = f[3] * f[1] - f[4] * f[0];
    len = sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
    if (!(len > 1e-9)) return -1;
    for (d = 0; d < 3; d++) out[d] /= len;
    return 0;
}

/* The unit normal of the surface at node k (TRAILFILL_FIT_SIGMA nodes around it).  0 on success. */
static int tf_normal(const uint8_t *use, const float *pos, size_t ni, size_t nj, size_t k, double out[3])
{
    double f[6];
    return tf_frame(use, pos, NULL, 1.0, ni, nj, k, TRAILFILL_FIT_SIGMA, TF_FIT, 1e-3, f) != 0 ? -1 : tf_frame_normal(f, out);
}

/* ------------------------------------------------------------- the plate's system */

typedef struct TfSystem {
    size_t n, ni;
    int32_t *id;                 /* [nn] unknown of a node, -1 for the others */
    int32_t *node;               /* [n] node of an unknown */
    double *plate;               /* [n * TF_STENCIL] the plate energy's lower triangle, by stencil slot */
    double *tense;               /* the same with the pull of the steps towards the sheet's own */
    int *colptr, *rowind;        /* the lower triangle as columns; rowind and val in slot order per column */
    double *val;
    SparseFactor_T factor;       /* one symbolic factor for every solve on this domain */
} TfSystem;

typedef struct TfTerm { int n, order; size_t node[4]; double c[4]; } TfTerm;       /* a difference of first or second order */

/* The slot of a later node in the stencil: +0 +1 +2, one row on -1 0 +1, two rows on. */
static size_t tf_slot(size_t ni, size_t off)
{
    if (off <= 2) return off;
    if (off <= ni + 1) return off + 4 - ni;
    assert(off == 2 * ni);
    return 6;
}

static size_t tf_slot_offset(size_t ni, size_t slot)
{
    if (slot <= 2) return slot;
    return slot == 6 ? 2 * ni : ni + slot - 4;
}

static double tf_step(const float *steps, size_t k)
{
    return steps != NULL ? (double)steps[k] : 1.0;
}

/* The energy terms anchored at node k: the second difference along the row and along the column, the mixed one, which
 * counts twice, and the two first differences.  hu, hv: the surface's own steps to the next node in the row and in the
 * column, in lattice steps (NULL: 1).  Terms that leave the lattice are not made. */
static int tf_terms(size_t ni, size_t nj, size_t k, const float *hu, const float *hv, TfTerm t[5])
{
    const size_t i = k % ni, j = k / ni;
    const double u1 = tf_step(hu, k), v1 = tf_step(hv, k);
    int n = 0;
    if (i > 0 && i + 1 < ni) {
        const double u0 = tf_step(hu, k - 1), s = sqrt(0.5 * (u0 + u1) * v1);
        const double a = 2.0 * s / (u0 * (u0 + u1)), b = 2.0 * s / (u1 * (u0 + u1));
        t[n].n = 3;
        t[n].order = 2;
        t[n].node[0] = k - 1; t[n].node[1] = k; t[n].node[2] = k + 1;
        t[n].c[0] = a; t[n].c[1] = -a - b; t[n].c[2] = b;
        n++;
    }
    if (j > 0 && j + 1 < nj) {
        const double v0 = tf_step(hv, k - ni), s = sqrt(0.5 * (v0 + v1) * u1);
        const double a = 2.0 * s / (v0 * (v0 + v1)), b = 2.0 * s / (v1 * (v0 + v1));
        t[n].n = 3;
        t[n].order = 2;
        t[n].node[0] = k - ni; t[n].node[1] = k; t[n].node[2] = k + ni;
        t[n].c[0] = a; t[n].c[1] = -a - b; t[n].c[2] = b;
        n++;
    }
    if (i + 1 < ni && j + 1 < nj) {
        const double c = sqrt(2.0 / (u1 * v1));
        t[n].n = 4;
        t[n].order = 2;
        t[n].node[0] = k; t[n].node[1] = k + 1; t[n].node[2] = k + ni; t[n].node[3] = k + ni + 1;
        t[n].c[0] = c; t[n].c[1] = -c; t[n].c[2] = -c; t[n].c[3] = c;
        n++;
    }
    if (i + 1 < ni) {
        t[n].n = 2; t[n].order = 1;
        t[n].node[0] = k; t[n].node[1] = k + 1;
        t[n].c[0] = -1.0; t[n].c[1] = 1.0;
        n++;
    }
    if (j + 1 < nj) {
        t[n].n = 2; t[n].order = 1;
        t[n].node[0] = k; t[n].node[1] = k + ni;
        t[n].c[0] = -1.0; t[n].c[1] = 1.0;
        n++;
    }
    return n;
}

/* The unknowns of solve and the pattern that every matrix on them shares. */
static void tf_system_init(Arena_T arena, size_t ni, size_t nn, const uint8_t *solve, size_t n, TfSystem *s)
{
    size_t k = 0, u = 0, nz = 0;
    memset(s, 0, sizeof *s);
    s->n = n; s->ni = ni;
    s->id = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *s->id);
    s->node = (int32_t *)ARENA_ALLOC(arena, n * sizeof *s->node);
    s->plate = (double *)ARENA_CALLOC(arena, n * TF_STENCIL, sizeof *s->plate);
    s->tense = (double *)ARENA_CALLOC(arena, n * TF_STENCIL, sizeof *s->tense);
    s->colptr = (int *)ARENA_ALLOC(arena, (n + 1) * sizeof *s->colptr);
    s->rowind = (int *)ARENA_ALLOC(arena, n * TF_STENCIL * sizeof *s->rowind);
    s->val = (double *)ARENA_ALLOC(arena, n * TF_STENCIL * sizeof *s->val);
    for (k = 0; k < nn; k++) {
        s->id[k] = -1;
        if (solve[k]) { s->id[k] = (int32_t)u; s->node[u++] = (int32_t)k; }
    }
    assert(u == n);
    for (u = 0; u < n; u++) {
        size_t slot = 0;
        s->colptr[u] = (int)nz;
        for (slot = 0; slot < TF_STENCIL; slot++) {
            const size_t to = (size_t)s->node[u] + tf_slot_offset(ni, slot);
            if (to >= nn || s->id[to] < 0) continue;
            s->rowind[nz++] = s->id[to];
        }
    }
    s->colptr[n] = (int)nz;
}

/* The step from node a to the next node b that the sheet's own frames give. */
static void tf_rest(const CloseupGrid *g, const double *uv, const float *frame, size_t a, size_t b, double r[3])
{
    const float *fa = &frame[a * 6], *fb = &frame[b * 6];
    const int ha = isfinite(fa[0]), hb = isfinite(fb[0]);
    double du = uv != NULL ? uv[b * 2] - uv[a * 2] : NAN, dv = uv != NULL ? uv[b * 2 + 1] - uv[a * 2 + 1] : NAN;
    int d = 0;
    if (!isfinite(du) || !isfinite(dv)) { du = b == a + 1 ? g->h : 0.0; dv = b == a + 1 ? 0.0 : g->h; }
    for (d = 0; d < 3; d++) {
        r[d] = ha ? (double)fa[d] * du + (double)fa[3 + d] * dv : 0.0;
        if (hb) r[d] += (double)fb[d] * du + (double)fb[3 + d] * dv;
        if (ha && hb) r[d] *= 0.5;
    }
}

/* The energies' lower triangles (terms whose nodes all have use set) and the right-hand sides b ([3n], one coordinate
 * after the other) that the known nodes' positions and the frames give for the surface itself (s->tense). */
static void tf_system_energy(const CloseupGrid *g, const uint8_t *use, const float *hu, const float *hv, const double *uv,
                             const float *frame, double tension, TfSystem *s, double *b)
{
    const size_t nn = g->ni * g->nj, ni = g->ni, n = s->n;
    const double pull = tension > 0.0 ? 1.0 / (tension * tension) : TRAILFILL_MEMBRANE;
    size_t k = 0;
    memset(b, 0, 3 * n * sizeof *b);
    for (k = 0; k < nn; k++) {
        TfTerm t[5];
        int nt = 0, q = 0, p = 0, r = 0, d = 0;
        if (!use[k]) continue;                               /* every term holds its anchor */
        nt = tf_terms(ni, g->nj, k, hu, hv, t);
        for (q = 0; q < nt; q++) {
            const double loose = t[q].order == 1 ? TRAILFILL_MEMBRANE : 1.0, tight = t[q].order == 1 ? pull : 1.0;
            double rest[3] = { 0.0, 0.0, 0.0 };
            int present = 1, unknown = 0;
            for (p = 0; p < t[q].n; p++) {
                present = present && use[t[q].node[p]];
                unknown = unknown || s->id[t[q].node[p]] >= 0;
            }
            if (!present || !unknown) continue;
            if (t[q].order == 1 && tension > 0.0) tf_rest(g, uv, frame, t[q].node[0], t[q].node[1], rest);
            for (p = 0; p < t[q].n; p++) {
                const int32_t row = s->id[t[q].node[p]];
                if (row < 0) continue;
                for (d = 0; d < 3; d++) b[(size_t)d * n + (size_t)row] += tight * t[q].c[p] * rest[d];
                for (r = 0; r < t[q].n; r++) {
                    const size_t to = t[q].node[r];
                    const double w = t[q].c[p] * t[q].c[r];
                    if (s->id[to] < 0) {
                        for (d = 0; d < 3; d++) b[(size_t)d * n + (size_t)row] -= tight * w * (double)g->pos[to * 3 + (size_t)d];
                    } else if (to >= t[q].node[p]) {
                        const size_t at = (size_t)row * TF_STENCIL + tf_slot(ni, to - t[q].node[p]);
                        s->plate[at] += loose * w;
                        s->tense[at] += tight * w;
                    }
                }
            }
        }
    }
}

/* Solves (by-slot lower triangle a, plus diag when given) x = b for nrhs columns. */
static int tf_system_solve(TfSystem *s, const double *a, const double *diag, const double *b, double *x, int nrhs)
{
    size_t u = 0, nz = 0;
    for (u = 0; u < s->n; u++) {
        size_t slot = 0;
        for (slot = 0; slot < TF_STENCIL && nz < (size_t)s->colptr[u + 1]; slot++) {
            const size_t to = (size_t)s->node[u] + tf_slot_offset(s->ni, slot);
            if ((size_t)s->node[s->rowind[nz]] != to) continue;
            s->val[nz++] = a[u * TF_STENCIL + slot] + (slot == 0 && diag != NULL ? diag[u] : 0.0);
        }
        assert(nz == (size_t)s->colptr[u + 1]);
    }
    if (s->factor == NULL) {
        if (Sparse_factor_spd_ccs((int)s->n, s->colptr, s->rowind, s->val, &s->factor) != 0) return -1;
    } else if (Sparse_factor_refactor_ccs(s->factor, s->val) != 0) {
        return -1;
    }
    return Sparse_factor_solve_multi(s->factor, b, x, nrhs);
}

/* The nearest orthonormal frame (the polar factor).  Where the edges look different ways a carried frame is short: it is
 * left so and says little. */
static void tf_polar(float *f)
{
    const double a = (double)f[0] * f[0] + (double)f[1] * f[1] + (double)f[2] * f[2];
    const double b = (double)f[0] * f[3] + (double)f[1] * f[4] + (double)f[2] * f[5];
    const double c = (double)f[3] * f[3] + (double)f[4] * f[4] + (double)f[5] * f[5], det = a * c - b * b;
    double s = 0.0, t = 0.0, e = 0.0;
    int d = 0;
    if (!(det > 0.04)) return;
    s = sqrt(det); t = sqrt(a + c + 2.0 * s); e = (a + s) * (c + s) - b * b;
    for (d = 0; d < 3; d++) {
        const double x = (double)f[d], y = (double)f[3 + d];
        f[d] = (float)(t * ((c + s) * x - b * y) / e);
        f[3 + d] = (float)(t * ((a + s) * y - b * x) / e);
    }
}

/* The sheet's frame dX/d(chart) on the solved nodes and on the measured ones beside them (frame[nn*6], NAN elsewhere):
 * fitted on the measured sheet, carried into the gaps harmonically and made orthonormal, papyrus keeping its lengths. */
static int tf_frames(Arena_T arena, const CloseupGrid *g, const uint8_t *solve, const uint8_t *use, const double *uv,
                     TfSystem *s, float *frame)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj, n = s->n;
    uint8_t *data = (uint8_t *)ARENA_ALLOC(arena, nn);
    int32_t *rim = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *rim);
    double *a = (double *)ARENA_CALLOC(arena, n * TF_STENCIL, sizeof *a);
    double *b = (double *)ARENA_CALLOC(arena, 6 * n, sizeof *b), *x = (double *)ARENA_CALLOC(arena, 6 * n, sizeof *x);
    size_t k = 0, u = 0, nr = 0, to[4];
    int64_t q = 0;
    int c = 0, m = 0, d = 0, rc = -1;
    for (k = 0; k < nn; k++) data[k] = (uint8_t)(use[k] && !solve[k]);
    for (k = 0; k < nn * 6; k++) frame[k] = NAN;
    for (k = 0; k < nn; k++) {
        int beside = 0;
        if (!data[k]) continue;
        m = tf_neighbours(g->ni, g->nj, k, to);
        for (c = 0; c < m; c++) beside = beside || solve[to[c]];
        if (beside) rim[nr++] = (int32_t)k;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (q = 0; q < (int64_t)nr; q++) {
        double f[6];
        int e = 0;
        if (tf_frame(data, g->pos, uv, g->h, g->ni, g->nj, (size_t)rim[q], TRAILFILL_FRAME_SIGMA, TF_FRAME, TRAILFILL_FRAME_SPREAD, f) != 0) continue;
        for (e = 0; e < 6; e++) frame[(size_t)rim[q] * 6 + (size_t)e] = (float)f[e];
    }
    for (u = 0; u < n; u++) {
        const size_t at = (size_t)s->node[u];
        a[u * TF_STENCIL] = 1e-7;                                           /* a place without any frame gets none */
        m = tf_neighbours(g->ni, g->nj, at, to);
        for (c = 0; c < m; c++) {
            const int known = s->id[to[c]] < 0;
            if (known && (!data[to[c]] || !isfinite(frame[to[c] * 6]))) continue;
            a[u * TF_STENCIL] += 1.0;
            for (d = 0; known && d < 6; d++) b[(size_t)d * n + u] += (double)frame[to[c] * 6 + (size_t)d];
            if (!known && to[c] > at) a[u * TF_STENCIL + tf_slot(g->ni, to[c] - at)] = -1.0;
        }
    }
    if (tf_system_solve(s, a, NULL, b, x, 6) != 0) goto done;
    for (u = 0; u < n; u++) {
        for (d = 0; d < 6; d++) frame[(size_t)s->node[u] * 6 + (size_t)d] = (float)x[(size_t)d * n + u];
        tf_polar(&frame[(size_t)s->node[u] * 6]);
    }
    for (k = 0; k < nr; k++)
        if (isfinite(frame[(size_t)rim[k] * 6])) tf_polar(&frame[(size_t)rim[k] * 6]);
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* ------------------------------------------------------------- lines through the stack */

typedef struct TfLines {
    size_t n;                    /* one line per solved node and per measured node beside a gap */
    double half;                 /* half length, vox */
    int32_t *node;               /* [n] lattice node */
    int32_t *of;                 /* [nn] line of a node, -1 */
    double *p, *d;               /* [n*3] point on the plate and unit normal; d = 0 where there is none */
    size_t *first;               /* [n+1] the line's surfaces: height[first[l] .. first[l] + count[l]) */
    int32_t *count;              /* [n] */
    float *height;               /* signed distance along d, ascending */
    size_t ng;                   /* grey levels along a line: every voxel from -half to half */
    uint8_t *grey;               /* [n*ng] 0: no scan */
} TfLines;

/* Lines at every solved node and at the measured nodes within TRAILFILL_BAND_NODES of one. */
static void tf_lines_init(Arena_T arena, const CloseupGrid *g, const uint8_t *solve, const uint8_t *use, double half,
                          TfLines *L)
{
    const size_t nn = g->ni * g->nj;
    int64_t *d = NULL;
    int64_t l = 0;
    size_t k = 0;
    memset(L, 0, sizeof *L);
    L->half = half;
    L->ng = 2 * (size_t)half + 1;
    L->of = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *L->of);
    L->node = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *L->node);
    {
        const Arena_Mark mark = Arena_save(arena);
        d = (int64_t *)ARENA_ALLOC(arena, nn * sizeof *d);
        tf_distance2(arena, solve, g->ni, g->nj, d);
        for (k = 0; k < nn; k++) {
            L->of[k] = -1;
            if (!use[k] || d[k] > (int64_t)TRAILFILL_BAND_NODES * TRAILFILL_BAND_NODES) continue;
            L->of[k] = (int32_t)L->n;
            L->node[L->n++] = (int32_t)k;
        }
        Arena_restore(arena, mark);
    }
    L->p = (double *)ARENA_ALLOC(arena, (L->n ? L->n : 1) * 3 * sizeof *L->p);
    L->d = (double *)ARENA_CALLOC(arena, (L->n ? L->n : 1) * 3, sizeof *L->d);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (l = 0; l < (int64_t)L->n; l++) {
        const size_t at = (size_t)L->node[l];
        double n[3] = { 0.0, 0.0, 0.0 };
        int a = 0;
        for (a = 0; a < 3; a++) L->p[(size_t)l * 3 + (size_t)a] = (double)g->pos[at * 3 + (size_t)a];
        if (tf_normal(use, g->pos, g->ni, g->nj, at, n) == 0)
            for (a = 0; a < 3; a++) L->d[(size_t)l * 3 + (size_t)a] = n[a];
    }
}

typedef struct TfPiece { int32_t line; float lo, hi; } TfPiece;       /* the part of a line inside one cube */
typedef struct TfHit { int32_t line; float height; } TfHit;
typedef struct TfHits { TfHit *v; size_t n, cap; int failed; } TfHits;

static void tf_hit(TfHits *h, int32_t line, double height)
{
    if (h->n == h->cap) {
        const size_t cap = h->cap ? 2 * h->cap : 4096;
        TfHit *v = (TfHit *)realloc(h->v, cap * sizeof *v);
        if (v == NULL) { h->failed = 1; return; }
        h->v = v; h->cap = cap;
    }
    h->v[h->n].line = line;
    h->v[h->n++].height = (float)height;
}

/* The cubes a line passes, with its part in each: at most TF_CUTS, a line being shorter than a cube. */
static int tf_line_cubes(const double p[3], const double d[3], double half, int32_t cube[TF_CUTS][3],
                         double span[TF_CUTS][2])
{
    double cut[TF_CUTS + 1];
    int nc = 1, n = 0, a = 0, q = 0;
    cut[0] = -half;
    for (a = 0; a < 3; a++) {
        const double c0 = floor((p[a] - half * d[a]) / TF_CUBE), c1 = floor((p[a] + half * d[a]) / TF_CUBE);
        double h = 0.0;
        if (!(fabs(c1 - c0) > 0.5)) continue;
        h = (fmax(c0, c1) * TF_CUBE - p[a]) / d[a];
        for (q = nc; q > 1 && cut[q - 1] > h; q--) cut[q] = cut[q - 1];
        cut[q] = h;
        nc++;
    }
    cut[nc] = half;
    for (q = 0; q < nc; q++) {
        const double m = 0.5 * (cut[q] + cut[q + 1]);
        if (!(cut[q + 1] - cut[q] > 1e-6)) continue;
        for (a = 0; a < 3; a++) cube[n][a] = (int32_t)floor((p[a] + m * d[a]) / TF_CUBE);
        span[n][0] = cut[q]; span[n][1] = cut[q + 1];
        n++;
    }
    return n;
}

/* The height at which the line p + h d meets the triangle, when it does within [lo, hi] (Moeller and Trumbore 1997). */
static int tf_meets(const double p[3], const double d[3], const float *a, const float *b, const float *c, double lo,
                    double hi, double *height)
{
    double e[3], f[3], t[3], q[3], r[3], det = 0.0, u = 0.0, v = 0.0, h = 0.0;
    int k = 0;
    for (k = 0; k < 3; k++) {
        e[k] = (double)b[k] - a[k]; f[k] = (double)c[k] - a[k]; t[k] = p[k] - (double)a[k];
    }
    q[0] = d[1] * f[2] - d[2] * f[1]; q[1] = d[2] * f[0] - d[0] * f[2]; q[2] = d[0] * f[1] - d[1] * f[0];
    det = e[0] * q[0] + e[1] * q[1] + e[2] * q[2];
    if (fabs(det) < 1e-9) return 0;
    u = (t[0] * q[0] + t[1] * q[1] + t[2] * q[2]) / det;
    if (u < -1e-6 || u > 1.0 + 1e-6) return 0;
    r[0] = t[1] * e[2] - t[2] * e[1]; r[1] = t[2] * e[0] - t[0] * e[2]; r[2] = t[0] * e[1] - t[1] * e[0];
    v = (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]) / det;
    if (v < -1e-6 || u + v > 1.0 + 1e-6) return 0;
    h = (f[0] * r[0] + f[1] * r[1] + f[2] * r[2]) / det;
    if (h < lo || h > hi) return 0;
    *height = h;
    return 1;
}

static int tf_cell(double local)
{
    const double c = floor(local / TF_CELL) + 1.0;
    return c < 0.0 ? 0 : (c > TF_CELLS - 1 ? TF_CELLS - 1 : (int)c);
}

/* Where the lines' parts in one cube meet its mesh: triangles by cell, each line walked cell by cell (Amanatides and Woo
 * 1987).  A triangle met in two cells gives two equal heights, merged later.  0 on success. */
static int tf_cube_hits(const TfLines *L, const int32_t cube[3], const TfPiece *piece, size_t np, const MeshBinData *m,
                        TfHits *out)
{
    const size_t nc = (size_t)TF_CELLS * TF_CELLS * TF_CELLS;
    const double org[3] = { (double)cube[0] * TF_CUBE, (double)cube[1] * TF_CUBE, (double)cube[2] * TF_CUBE };
    size_t *start = (size_t *)calloc(nc + 2, sizeof *start);
    int32_t *list = NULL;
    size_t f = 0, q = 0;
    int pass = 0;
    if (start == NULL) return -1;
    for (pass = 0; pass < 2; pass++) {                  /* count, then fill: start[c + 1] runs up to the cell's end */
        for (f = 0; f < m->nf; f++) {
            int lo[3], hi[3], a = 0, z = 0, y = 0, x = 0;
            for (a = 0; a < 3; a++) {
                const float p0 = m->verts[(size_t)m->faces[f * 3] * 3 + (size_t)a];
                const float p1 = m->verts[(size_t)m->faces[f * 3 + 1] * 3 + (size_t)a];
                const float p2 = m->verts[(size_t)m->faces[f * 3 + 2] * 3 + (size_t)a];
                lo[a] = tf_cell((double)fminf(p0, fminf(p1, p2)) - org[a]);
                hi[a] = tf_cell((double)fmaxf(p0, fmaxf(p1, p2)) - org[a]);
            }
            for (z = lo[0]; z <= hi[0]; z++)
                for (y = lo[1]; y <= hi[1]; y++)
                    for (x = lo[2]; x <= hi[2]; x++) {
                        const size_t c = ((size_t)z * TF_CELLS + (size_t)y) * TF_CELLS + (size_t)x;
                        if (pass == 0) start[c + 2]++;
                        else list[start[c + 1]++] = (int32_t)f;
                    }
        }
        if (pass == 0) {
            for (q = 2; q < nc + 2; q++) start[q] += start[q - 1];
            list = (int32_t *)malloc((start[nc + 1] ? start[nc + 1] : 1) * sizeof *list);
            if (list == NULL) { free(start); return -1; }
        }
    }
    for (q = 0; q < np; q++) {
        const double *p = &L->p[(size_t)piece[q].line * 3], *d = &L->d[(size_t)piece[q].line * 3];
        const double lo = fmax(-L->half, (double)piece[q].lo - 2.0), hi = fmin(L->half, (double)piece[q].hi + 2.0);
        double next[3], delta[3];
        int c[3], step[3], a = 0;
        for (a = 0; a < 3; a++) {
            const double s = p[a] + lo * d[a] - org[a];
            c[a] = tf_cell(s);
            step[a] = d[a] > 0.0 ? 1 : -1;
            next[a] = delta[a] = 1e30;
            if (fabs(d[a]) > 1e-12) {
                delta[a] = TF_CELL / fabs(d[a]);
                next[a] = lo + ((double)(c[a] - 1 + (step[a] > 0)) * TF_CELL - s) / d[a];
            }
        }
        for (;;) {
            const size_t at = ((size_t)c[0] * TF_CELLS + (size_t)c[1]) * TF_CELLS + (size_t)c[2];
            size_t e = 0;
            for (e = start[at]; e < start[at + 1]; e++) {
                const int32_t *t = &m->faces[(size_t)list[e] * 3];
                double h = 0.0;
                if (tf_meets(p, d, &m->verts[(size_t)t[0] * 3], &m->verts[(size_t)t[1] * 3], &m->verts[(size_t)t[2] * 3],
                             lo, hi, &h))
                    tf_hit(out, piece[q].line, h);
            }
            a = next[0] <= next[1] ? (next[0] <= next[2] ? 0 : 2) : (next[1] <= next[2] ? 1 : 2);
            if (next[a] > hi) break;
            c[a] += step[a];
            if (c[a] < 0 || c[a] >= TF_CELLS) break;
            next[a] += delta[a];
        }
    }
    free(start); free(list);
    return out->failed ? -1 : 0;
}

typedef struct TfCubes { size_t cap, n; uint64_t *key; int32_t *slot; int32_t *cube; } TfCubes;     /* open addressing */

static uint64_t tf_cube_key(const int32_t c[3])
{
    const uint64_t off = 1u << 20;
    return ((uint64_t)(c[0] + (int64_t)off) << 42) | ((uint64_t)(c[1] + (int64_t)off) << 21) |
           (uint64_t)(c[2] + (int64_t)off);
}

/* The number of cube c in the table, added when new. */
static int32_t tf_cube_number(TfCubes *t, const int32_t c[3])
{
    const uint64_t key = tf_cube_key(c);
    size_t h = (size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & (t->cap - 1);
    while (t->slot[h] >= 0 && t->key[h] != key) h = (h + 1) & (t->cap - 1);
    if (t->slot[h] < 0) {
        if (2 * (t->n + 1) > t->cap) return -1;
        t->key[h] = key;
        t->slot[h] = (int32_t)t->n;
        memcpy(&t->cube[t->n * 3], c, 3 * sizeof *c);
        t->n++;
    }
    return t->slot[h];
}

/* Every surface of the per-cube meshes on every line: L->first, count, height.  0 on success. */
static int tf_surfaces(Arena_T arena, const char *sheets, TfLines *L, TrailFillStats *st)
{
    enum { CUBES = 1 << 16 };
    const int nt = tf_threads();
    TfCubes t;
    TfPiece *piece = NULL;
    TfHits *hits = (TfHits *)ARENA_CALLOC(arena, (size_t)nt, sizeof *hits);
    size_t *first = NULL, l = 0, np = 0, total = 0;
    int64_t c = 0;
    long long read = 0, absent = 0;
    int pass = 0, rc = 0, failed = 0, q = 0;
    L->first = (size_t *)ARENA_CALLOC(arena, L->n + 2, sizeof *L->first);
    L->count = (int32_t *)ARENA_CALLOC(arena, L->n + 1, sizeof *L->count);
    {
        const Arena_Mark mark = Arena_save(arena);
        memset(&t, 0, sizeof t);
        t.cap = CUBES;
        t.key = (uint64_t *)ARENA_CALLOC(arena, CUBES, sizeof *t.key);
        t.slot = (int32_t *)ARENA_ALLOC(arena, CUBES * sizeof *t.slot);
        t.cube = (int32_t *)ARENA_ALLOC(arena, CUBES * 3 * sizeof *t.cube);
        for (l = 0; l < CUBES; l++) t.slot[l] = -1;
        first = (size_t *)ARENA_CALLOC(arena, CUBES + 2, sizeof *first);
        for (pass = 0; pass < 2; pass++) {              /* count the parts per cube, then lay them out */
            for (l = 0; l < L->n; l++) {
                int32_t cube[TF_CUTS][3];
                double span[TF_CUTS][2];
                int n = 0;
                const double *d = &L->d[l * 3];
                if (!(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.5)) continue;
                n = tf_line_cubes(&L->p[l * 3], d, L->half, cube, span);
                for (q = 0; q < n; q++) {
                    const int32_t at = tf_cube_number(&t, cube[q]);
                    if (at < 0) { fprintf(stderr, "ERROR: trail fill: more than %d cubes\n", CUBES / 2); return -1; }
                    if (pass == 0) { first[at + 2]++; np++; continue; }
                    piece[first[at + 1]].line = (int32_t)l;
                    piece[first[at + 1]].lo = (float)span[q][0];
                    piece[first[at + 1]++].hi = (float)span[q][1];
                }
            }
            if (pass == 0) {
                for (l = 2; l < t.n + 2; l++) first[l] += first[l - 1];
                piece = (TfPiece *)ARENA_ALLOC(arena, (np ? np : 1) * sizeof *piece);
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:read, absent, failed)
#endif
        for (c = 0; c < (int64_t)t.n; c++) {
            const int32_t *cube = &t.cube[c * 3];
            char name[64], path[2600];
            MeshBinData m;
            memset(&m, 0, sizeof m);
            if (cube[0] < 0 || cube[1] < 0 || cube[2] < 0) { absent++; continue; }
            snprintf(name, sizeof name, "z%05d_y%05d_x%05d", cube[0] * TF_CUBE, cube[1] * TF_CUBE, cube[2] * TF_CUBE);
            snprintf(path, sizeof path, "%s/%s/%s_step12_final/%s_step12_final_all.vmesh", sheets, name, name, name);
            if (!MeshBin_looks_complete(path) || MeshBin_read_malloc(path, &m) != 0) { absent++; continue; }
            read++;
            failed += tf_cube_hits(L, cube, &piece[first[c]], first[c + 1] - first[c], &m, &hits[tf_thread()]) != 0;
            MeshBin_dispose(&m);
        }
        Arena_restore(arena, mark);
    }
    if (failed) { fprintf(stderr, "ERROR: trail fill: no memory for the sheets\n"); rc = -1; goto done; }
    st->cubes = (size_t)read;
    st->cubes_absent = (size_t)absent;
    for (q = 0; q < nt; q++) {
        total += hits[q].n;
        for (l = 0; l < hits[q].n; l++) L->first[(size_t)hits[q].v[l].line + 2]++;
    }
    for (l = 2; l < L->n + 2; l++) L->first[l] += L->first[l - 1];
    L->height = (float *)ARENA_ALLOC(arena, (total ? total : 1) * sizeof *L->height);
    for (q = 0; q < nt; q++)
        for (l = 0; l < hits[q].n; l++) L->height[L->first[(size_t)hits[q].v[l].line + 1]++] = hits[q].v[l].height;
    for (l = 0; l < L->n; l++) {                        /* ascending; surfaces nearer than MERGE to the last one are it */
        float *h = &L->height[L->first[l]];
        const size_t n = L->first[l + 1] - L->first[l];
        size_t k = 0, out = 0;
        if (n > 1) qsort(h, n, sizeof *h, tf_cmp_float);
        while (k < n) {
            double s = 0.0;
            size_t e = k;
            while (e < n && (e == k || h[e] - h[e - 1] <= TRAILFILL_MERGE_VOX)) s += (double)h[e++];
            h[out++] = (float)(s / (double)(e - k));
            k = e;
        }
        L->count[l] = (int32_t)out;
    }
done:
    for (q = 0; q < nt; q++) free(hits[q].v);
    return rc;
}

/* Leaves out the mesh surfaces that are the hidden sheet of a known answer. */
static void tf_hide(const TfLines *L, const uint8_t *solve, const float *hide)
{
    int64_t l = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (l = 0; l < (int64_t)L->n; l++) {
        const size_t at = (size_t)L->node[l];
        const double *p = &L->p[l * 3], *d = &L->d[l * 3];
        float *x = &L->height[L->first[l]];
        double t = 0.0;
        int32_t q = 0, n = 0;
        int a = 0;
        if (!solve[at] || !isfinite(hide[at * 3])) continue;
        for (a = 0; a < 3; a++) t += ((double)hide[at * 3 + (size_t)a] - p[a]) * d[a];
        for (q = 0; q < L->count[l]; q++)
            if (fabs((double)x[q] - t) >= TRAILFILL_HIDE_VOX) x[n++] = x[q];
        L->count[l] = n;
    }
}

/* The scan's grey levels along every line.  0 on success. */
static int tf_scan(Arena_T arena, const char *raw, TfLines *L, TrailFillStats *st)
{
    enum { STATIONS = 5 };
    CubeTable ct;
    float *zyx = NULL;
    const double gap = 2.0 * L->half / (STATIONS - 1);
    const size_t np = L->n * STATIONS;
    size_t l = 0;
    int64_t q = 0;
    int loaded = 0;
    L->grey = (uint8_t *)ARENA_CALLOC(arena, L->n * L->ng + 1, 1);
    {
        const Arena_Mark mark = Arena_save(arena);
        float *all = NULL;
        zyx = (float *)ARENA_ALLOC(arena, np * 3 * sizeof *zyx);         /* three columns, for the chunk choice */
        all = (float *)ARENA_ALLOC(arena, np * 3 * sizeof *all);
        for (l = 0; l < np; l++) {
            const size_t line = l / STATIONS;
            const double h = -L->half + gap * (double)(l % STATIONS);
            int a = 0;
            for (a = 0; a < 3; a++) {
                const float x = (float)(L->p[line * 3 + (size_t)a] + h * L->d[line * 3 + (size_t)a]);
                zyx[(size_t)a * np + l] = x;
                all[l * 3 + (size_t)a] = x;
            }
        }
        if (cubetable_init(&ct, arena, raw, TF_CUBE, all, np, 2.0) != 0 ||
            (loaded = cubetable_prewarm_points(&ct, zyx, zyx + np, zyx + 2 * np, np, 0.5 * gap + 1.0)) < 0) {
            fprintf(stderr, "ERROR: trail fill: cannot read the scan %s\n", raw);
            Arena_restore(arena, mark);
            return -1;
        }
        st->chunks = (size_t)loaded;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
        for (q = 0; q < (int64_t)L->n; q++) {
            const double *p = &L->p[q * 3], *d = &L->d[q * 3];
            uint8_t *v = &L->grey[(size_t)q * L->ng];
            size_t s = 0;
            if (!(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.5)) continue;
            for (s = 0; s < L->ng; s++) {
                const double h = (double)s - L->half;
                const double g = sample_trilinear(&ct, p[0] + h * d[0], p[1] + h * d[1], p[2] + h * d[2]);
                v[s] = (uint8_t)(g < 0.0 ? 0.0 : fmax(g + 0.5, 1.0));       /* 0: no scan */
            }
        }
        Arena_restore(arena, mark);
    }
    return 0;
}

/* ------------------------------------------------------------- the next sheets, followed into the gap */

/* A sheet carried from the nodes that have its height h (ghost 0) node by node over the others with a line: a node takes the
 * surface nearest to its known neighbours' mean height when that is within step vox, and otherwise carries the
 * mean over, at most ghosts nodes in a row (ghost counts them; 255: not known).  Heights go along sg times the line; only the
 * surfaces between low[k] and high[k] are looked at (NULL: those over 1 vox). */
static void tf_run_on(Arena_T arena, const CloseupGrid *g, const TfLines *L, double sg, const float *low, const float *high,
                      double step, int ghosts, float *h, uint8_t *ghost)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const long ni = (long)g->ni, nj = (long)g->nj;
    float *next = (float *)ARENA_ALLOC(arena, nn * sizeof *next);
    uint8_t *newghost = (uint8_t *)ARENA_ALLOC(arena, nn), *listed = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    int32_t *cur = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *cur), *nxt = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *nxt);
    size_t l = 0, nc = 0, nx = 0, e = 0;
    for (l = 0; l < L->n; l++) {                                            /* line nodes without a height beside one with */
        const long at = (long)L->node[l], i = at % ni, j = at / ni;
        long p = 0, q = 0;
        int beside = 0;
        if (ghost[at] == 0) continue;
        for (q = j > 0 ? j - 1 : 0; q <= j + 1 && q < nj; q++)
            for (p = i > 0 ? i - 1 : 0; p <= i + 1 && p < ni; p++) beside = beside || ghost[q * ni + p] == 0;
        if (beside) { cur[nc++] = (int32_t)at; listed[at] = 1; }
    }
    while (nc > 0) {
        int64_t c = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc > 2048)
#endif
        for (c = 0; c < (int64_t)nc; c++) {                                 /* from the heights of the last round only */
            const long at = (long)cur[c], i = at % ni, j = at / ni;
            const size_t line = (size_t)L->of[at];
            const float *x = &L->height[L->first[line]];
            double mean = 0.0, best = 1e30, y = 0.0;
            long p = 0, q = 0;
            int m = 0, least = 255;
            int32_t s = 0;
            for (q = j > 0 ? j - 1 : 0; q <= j + 1 && q < nj; q++)
                for (p = i > 0 ? i - 1 : 0; p <= i + 1 && p < ni; p++) {
                    const long b = q * ni + p;
                    if (ghost[b] > ghosts) continue;
                    mean += (double)h[b]; m++;
                    if (ghost[b] < least) least = ghost[b];
                }
            mean /= (double)m;
            for (s = 0; s < L->count[line]; s++) {
                const double z = sg * (double)x[s];
                if (z > (low != NULL ? (double)low[at] : 1.0) && z < (high != NULL ? (double)high[at] : 1e30) && fabs(z - mean) < fabs(best - mean)) best = z;
            }
            y = fabs(best - mean) < step ? best : mean;
            next[c] = (float)y;
            newghost[c] = (uint8_t)(fabs(best - mean) < step ? 0 : least + 1);
        }
        for (e = 0; e < nc; e++) {
            listed[cur[e]] = 0;
            if (newghost[e] > ghosts) continue;              /* tried again when a neighbour is found later */
            h[cur[e]] = next[e];
            ghost[cur[e]] = newghost[e];
        }
        nx = 0;
        for (e = 0; e < nc; e++) {
            const long at = (long)cur[e], i = at % ni, j = at / ni;
            long p = 0, q = 0;
            if (ghost[at] > ghosts) continue;
            for (q = j > 0 ? j - 1 : 0; q <= j + 1 && q < nj; q++)
                for (p = i > 0 ? i - 1 : 0; p <= i + 1 && p < ni; p++) {
                    const long b = q * ni + p;
                    if (L->of[b] < 0 || ghost[b] <= ghosts || listed[b]) continue;
                    nxt[nx++] = (int32_t)b;
                    listed[b] = 1;
                }
        }
        { int32_t *t = cur; cur = nxt; nxt = t; }
        nc = nx;
    }
    Arena_restore(arena, mark);
}

/* The sheet's own mesh where it runs on into the gap: own[k] = its height on a solved node, NAN without it.  The measured nodes
 * hold the sheet at height 0; it keeps between the next sheets up and dn, which are followed before. */
static size_t tf_own(Arena_T arena, const CloseupGrid *g, const TfLines *L, const TrailFillOpts *o, const uint8_t *solve, const float *up, const float *dn,
                     float *own)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    uint8_t *ghost = (uint8_t *)ARENA_ALLOC(arena, nn);
    float *low = (float *)ARENA_ALLOC(arena, nn * sizeof *low), *high = (float *)ARENA_ALLOC(arena, nn * sizeof *high);
    size_t k = 0, n = 0;
    for (k = 0; k < nn; k++) {
        const int held = L->of[k] >= 0 && !solve[k];
        own[k] = held ? 0.0f : NAN;
        ghost[k] = held ? 0 : 255;
        low[k] = isfinite(dn[k]) ? (float)(TRAILFILL_MIN_PAIR_VOX - (double)dn[k]) : -1e30f;
        high[k] = isfinite(up[k]) ? (float)((double)up[k] - TRAILFILL_MIN_PAIR_VOX) : 1e30f;
    }
    tf_run_on(arena, g, L, 1.0, low, high, o->own_step_vox, TRAILFILL_OWN_GHOST_NODES, own, ghost);
    for (k = 0; k < nn; k++) {
        if (!solve[k] || ghost[k] != 0) own[k] = NAN;
        else n++;
    }
    Arena_restore(arena, mark);
    return n;
}

/* The next sheet on side sg (+1 outside, -1 inside) at every line node: h[node] = its distance (> 0) or NAN.
 *
 * On measured nodes it is the nearest surface past the sheet itself, kept where it agrees with the neighbourhood: where
 * the next sheet has a hole of its own the nearest surface is the one behind it, twice as far.  From there it is
 * followed node by node into the gap (tf_run_on).  rough: the heights before the last smoothing. */
static void tf_follow(Arena_T arena, const CloseupGrid *g, const TfLines *L, const uint8_t *solve, double sg, float *h, float *rough)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    float *a = (float *)ARENA_ALLOC(arena, nn * sizeof *a);
    uint8_t *w = (uint8_t *)ARENA_CALLOC(arena, nn, 1), *nearby = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    uint8_t *ghost = (uint8_t *)ARENA_ALLOC(arena, nn);                     /* 255: not known */
    size_t l = 0, k = 0;
    for (k = 0; k < nn; k++) { h[k] = NAN; a[k] = 0.0f; ghost[k] = 255; }
    for (l = 0; l < L->n; l++) {
        const size_t at = (size_t)L->node[l];
        const float *x = &L->height[L->first[l]];
        double best = 1e30;
        int32_t q = 0;
        if (solve[at]) continue;
        for (q = 0; q < L->count[l]; q++) {
            const double y = sg * (double)x[q];
            if (y > TRAILFILL_OWN_VOX && y < best) best = y;
        }
        if (best > 1e29) continue;
        h[at] = (float)best;
        a[at] = (float)best;
        w[at] = 1;
    }
    tf_blur(arena, g->ni, g->nj, a, w, TRAILFILL_LOCAL_SIGMA);              /* the mean, then the mean of what is not far past it */
    for (k = 0; k < nn; k++) nearby[k] = (uint8_t)(w[k] && (double)h[k] <= 1.15 * (double)a[k]);
    for (k = 0; k < nn; k++) a[k] = nearby[k] ? h[k] : 0.0f;
    tf_blur(arena, g->ni, g->nj, a, nearby, TRAILFILL_LOCAL_SIGMA);
    for (k = 0; k < nn; k++) {
        if (!w[k]) continue;
        if (fabs((double)h[k] - (double)a[k]) < fmax(4.0, 0.35 * (double)a[k])) ghost[k] = 0;
        else h[k] = NAN;
    }
    tf_run_on(arena, g, L, sg, NULL, NULL, TRAILFILL_FOLLOW_VOX, TRAILFILL_GHOST_NODES, h, ghost);
    for (k = 0; k < nn; k++) {
        w[k] = (uint8_t)(ghost[k] <= TRAILFILL_GHOST_NODES);
        a[k] = w[k] ? h[k] : 0.0f;
        rough[k] = w[k] ? h[k] : NAN;
    }
    tf_blur(arena, g->ni, g->nj, a, w, TRAILFILL_SMOOTH_SIGMA);
    for (k = 0; k < nn; k++) h[k] = w[k] ? a[k] : NAN;
    Arena_restore(arena, mark);
}

/* jump[k] on the solved nodes: by how much the next sheets on both sides step the same way from one neighbour of the node to
 * the opposite one, vox.  Where the sheets followed from two edges of a gap meet and are not the same ones, both step by
 * a layer; where only one steps, a next sheet has an end there and nothing is said about this one. */
static void tf_jumps(const CloseupGrid *g, const TfLines *L, const uint8_t *solve, const float *up, const float *dn, float *jump)
{
    const size_t nn = g->ni * g->nj;
    int64_t k = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (k = 0; k < (int64_t)nn; k++) {
        const size_t i = (size_t)k % g->ni, j = (size_t)k / g->ni;
        int way = 0;
        jump[k] = 0.0f;
        if (!solve[k] || i == 0 || j == 0 || i + 1 >= g->ni || j + 1 >= g->nj) continue;
        for (way = 0; way < 2; way++) {
            const size_t step = way ? g->ni : 1, a = (size_t)k - step, b = (size_t)k + step;
            const double *da = NULL, *db = NULL, *pa = NULL, *pb = NULL;
            double m[3], mm = 0.0, u = 0.0, w = 0.0;
            int d = 0;
            if (L->of[a] < 0 || L->of[b] < 0 || !isfinite(up[a]) || !isfinite(up[b]) || !isfinite(dn[a]) || !isfinite(dn[b])) continue;
            da = &L->d[(size_t)L->of[a] * 3]; db = &L->d[(size_t)L->of[b] * 3];
            pa = &L->p[(size_t)L->of[a] * 3]; pb = &L->p[(size_t)L->of[b] * 3];
            for (d = 0; d < 3; d++) { m[d] = da[d] + db[d]; mm += m[d] * m[d]; }
            if (!(mm > 1e-6)) continue;
            for (d = 0; d < 3; d++) {
                u += ((pb[d] + (double)up[b] * db[d]) - (pa[d] + (double)up[a] * da[d])) * m[d];
                w += ((pb[d] - (double)dn[b] * db[d]) - (pa[d] - (double)dn[a] * da[d])) * m[d];
            }
            u /= sqrt(mm); w /= sqrt(mm);
            if (u * w > 0.0) jump[k] = (float)fmax((double)jump[k], fmin(fabs(u), fabs(w)));
        }
    }
}

/* ------------------------------------------------------------- the papyrus sum */

typedef struct TfSum { double c[2 * 64 + 1]; size_t n; double half; } TfSum;       /* papyrus in vox from -half up to each voxel */

static void tf_sum(const TfLines *L, size_t line, double air, double papyrus, TfSum *s)
{
    const uint8_t *v = &L->grey[line * L->ng];
    const double k = 1.0 / (papyrus - air);
    double last = fmax((double)v[0] - air, 0.0) * k;
    size_t i = 0;
    s->n = L->ng; s->half = L->half;
    s->c[0] = 0.0;
    for (i = 1; i < s->n; i++) {
        const double x = fmax((double)v[i] - air, 0.0) * k;
        s->c[i] = s->c[i - 1] + 0.5 * (last + x);
        last = x;
    }
}

static double tf_sum_at(const TfSum *s, double h)
{
    const double x = fmin(fmax(h + s->half, 0.0), (double)s->n - 1.001);
    const size_t i = (size_t)x;
    return s->c[i] + (x - (double)i) * (s->c[i + 1] - s->c[i]);
}

/* 1 when the scan is there on all of a line from d0 to d1. */
static int tf_scanned(const TfLines *L, size_t line, double d0, double d1)
{
    const uint8_t *v = &L->grey[line * L->ng];
    const long a = lround(floor(L->half + d0)), b = lround(ceil(L->half + d1));
    long s = 0;
    for (s = a < 0 ? 0 : a; s <= b && s < (long)L->ng; s++)
        if (v[s] == 0) return 0;
    return 1;
}

/* The first height at which the sum reaches v. */
static double tf_sum_reach(const TfSum *s, double v)
{
    size_t lo = 0, hi = s->n - 1;                                           /* the sum never falls: bisection */
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (s->c[mid] < v) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return -s->half;
    {
        const double d = s->c[lo] - s->c[lo - 1];
        const double f = d > 1e-9 ? fmin(fmax((v - s->c[lo - 1]) / d, 0.0), 1.0) : 1.0;
        return (double)(lo - 1) + f - s->half;
    }
}

/* The grey levels of air and papyrus beside the gaps: over the measured lines, the medians of the darkest and of the
 * brightest voxel between the sheet and its next one outside or inside. */
static int tf_levels(Arena_T arena, const TfLines *L, const uint8_t *solve, const float *up, const float *dn, double *air,
                     double *papyrus)
{
    const Arena_Mark mark = Arena_save(arena);
    float *lo = (float *)ARENA_ALLOC(arena, (2 * L->n + 1) * sizeof *lo), *hi = (float *)ARENA_ALLOC(arena, (2 * L->n + 1) * sizeof *hi);
    size_t l = 0, n = 0;
    int side = 0;
    for (l = 0; l < L->n; l++) {
        const size_t at = (size_t)L->node[l];
        if (solve[at]) continue;
        for (side = 0; side < 2; side++) {
            const double reach = side == 0 ? (double)up[at] : -(double)dn[at];
            const long a = lround(L->half + fmin(reach, 0.0)), b = lround(L->half + fmax(reach, 0.0));
            int v0 = 256, v1 = -1;
            long s = 0;
            if (!isfinite(reach)) continue;
            for (s = a < 0 ? 0 : a; s <= b && s < (long)L->ng; s++) {
                const int v = L->grey[l * L->ng + (size_t)s];
                if (v == 0) continue;
                if (v < v0) v0 = v;
                if (v > v1) v1 = v;
            }
            if (v1 < 0) continue;
            lo[n] = (float)v0; hi[n++] = (float)v1;
        }
    }
    if (n > 0) { *air = tf_quantile(lo, n, 0.5); *papyrus = tf_quantile(hi, n, 0.5); }
    Arena_restore(arena, mark);
    return n > 0 && *papyrus > *air + 4.0 ? 0 : -1;
}

/* The heights at which the sheet may lie on a line whose share of the papyrus between the next sheets is `share`: from
 * *lo to *hi (TRAILFILL_SLACK_VOX of papyrus either way).  0 when the next sheets are too close to say. */
static int tf_span(const TfSum *s, double dn, double up, double share, double *lo, double *hi)
{
    double c0 = 0.0, c1 = 0.0, z = 0.0;
    if (!(up - dn > TRAILFILL_MIN_PAIR_VOX) || !(up - dn < 1.8 * s->half)) return 0;
    c0 = tf_sum_at(s, dn); c1 = tf_sum_at(s, up);
    z = c0 + share * (c1 - c0);
    *lo = tf_sum_reach(s, fmax(z - TRAILFILL_SLACK_VOX, 0.0));
    *hi = tf_sum_reach(s, z + TRAILFILL_SLACK_VOX);
    return 1;
}

/* The target height on a line: the span's middle, or the end of an air gap on the side where the measured sheet lies
 * (outer: the far end), kept clear of the next sheets. */
static double tf_aim(double lo, double hi, double dn, double up, int outer)
{
    const double t = hi - lo > TRAILFILL_AIR_SPAN_VOX ? (outer ? hi : lo) : 0.5 * (lo + hi);
    return fmin(fmax(t, dn + TRAILFILL_CLEAR_VOX), up - TRAILFILL_CLEAR_VOX);
}

/* ------------------------------------------------------------- the layers around the fill, and where it crosses them */

enum { TF_LAYER = 7 };           /* sum of w n n^T (zz yy xx zy zx yx) and of w, over mesh triangles of area a: w = a x Gaussian */

/* The layers of one cube's mesh around the nodes of piece: out[np * TF_LAYER].  0 on success. */
static int tf_cube_layers(const CloseupGrid *g, const TfSystem *s, const int32_t cube[3], const int32_t *piece, size_t np,
                          const MeshBinData *m, float *out)
{
    const size_t nc = (size_t)TF_CELLS * TF_CELLS * TF_CELLS;
    const double org[3] = { (double)cube[0] * TF_CUBE, (double)cube[1] * TF_CUBE, (double)cube[2] * TF_CUBE };
    const double r = TRAILFILL_LAYER_VOX, fall = -0.5 / (TRAILFILL_LAYER_SIGMA * TRAILFILL_LAYER_SIGMA);
    size_t *start = (size_t *)calloc(nc + 2, sizeof *start);
    float *tri = (float *)malloc((m->nf ? m->nf : 1) * TF_LAYER * sizeof *tri);     /* centre, unit normal, area; by cell */
    size_t f = 0, q = 0;
    int pass = 0;
    if (start == NULL || tri == NULL) { free(start); free(tri); return -1; }
    for (pass = 0; pass < 2; pass++) {
        for (f = 0; f < m->nf; f++) {
            const float *p0 = &m->verts[(size_t)m->faces[f * 3] * 3], *p1 = &m->verts[(size_t)m->faces[f * 3 + 1] * 3];
            const float *p2 = &m->verts[(size_t)m->faces[f * 3 + 2] * 3];
            double c[3], e[3], h[3], n[3], len = 0.0;
            size_t cell = 0;
            int d = 0;
            for (d = 0; d < 3; d++) {
                c[d] = ((double)p0[d] + p1[d] + p2[d]) / 3.0;
                e[d] = (double)p1[d] - p0[d]; h[d] = (double)p2[d] - p0[d];
            }
            cell = ((size_t)tf_cell(c[0] - org[0]) * TF_CELLS + (size_t)tf_cell(c[1] - org[1])) * TF_CELLS + (size_t)tf_cell(c[2] - org[2]);
            if (pass == 0) { start[cell + 2]++; continue; }
            n[0] = e[1] * h[2] - e[2] * h[1]; n[1] = e[2] * h[0] - e[0] * h[2]; n[2] = e[0] * h[1] - e[1] * h[0];
            len = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            {
                float *o = &tri[start[cell + 1]++ * TF_LAYER];
                for (d = 0; d < 3; d++) { o[d] = (float)c[d]; o[3 + d] = (float)(len > 1e-12 ? n[d] / len : 0.0); }
                o[6] = (float)(0.5 * len);
            }
        }
        for (q = 2; pass == 0 && q < nc + 2; q++) start[q] += start[q - 1];
    }
    for (q = 0; q < np; q++) {
        const float *p = &g->pos[(size_t)s->node[piece[q]] * 3];
        double sum[TF_LAYER] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        int lo[3], hi[3], z = 0, y = 0, x = 0, d = 0;
        for (d = 0; d < 3; d++) { lo[d] = tf_cell((double)p[d] - r - org[d]); hi[d] = tf_cell((double)p[d] + r - org[d]); }
        for (z = lo[0]; z <= hi[0]; z++)
            for (y = lo[1]; y <= hi[1]; y++)
                for (x = lo[2]; x <= hi[2]; x++) {
                    const size_t at = ((size_t)z * TF_CELLS + (size_t)y) * TF_CELLS + (size_t)x;
                    size_t e = 0;
                    for (e = start[at]; e < start[at + 1]; e++) {
                        const float *v = &tri[e * TF_LAYER];
                        const double a = (double)v[0] - p[0], b = (double)v[1] - p[1], c = (double)v[2] - p[2];
                        const double d2 = a * a + b * b + c * c;
                        double w = 0.0;
                        if (d2 > r * r) continue;
                        w = (double)v[6] * exp(fall * d2);
                        sum[0] += w * v[3] * v[3]; sum[1] += w * v[4] * v[4]; sum[2] += w * v[5] * v[5];
                        sum[3] += w * v[3] * v[4]; sum[4] += w * v[3] * v[5]; sum[5] += w * v[4] * v[5];
                        sum[6] += w;
                    }
                }
        for (d = 0; d < TF_LAYER; d++) out[q * TF_LAYER + (size_t)d] = (float)sum[d];
    }
    free(start); free(tri);
    return 0;
}

/* The layers of the per-cube meshes around every solved node: layer[n * TF_LAYER].  0 on success. */
static int tf_layers(Arena_T arena, const CloseupGrid *g, const char *sheets, const TfSystem *s, double *layer)
{
    enum { CUBES = 1 << 16 };
    const Arena_Mark mark = Arena_save(arena);
    TfCubes t;
    size_t *first = NULL, np = 0, u = 0, l = 0;
    int32_t *piece = NULL;
    float *out = NULL;
    int64_t c = 0;
    int pass = 0, failed = 0, d = 0, q = 0, rc = -1;
    memset(layer, 0, s->n * TF_LAYER * sizeof *layer);
    memset(&t, 0, sizeof t);
    t.cap = CUBES;
    t.key = (uint64_t *)ARENA_CALLOC(arena, CUBES, sizeof *t.key);
    t.slot = (int32_t *)ARENA_ALLOC(arena, CUBES * sizeof *t.slot);
    t.cube = (int32_t *)ARENA_ALLOC(arena, CUBES * 3 * sizeof *t.cube);
    for (l = 0; l < CUBES; l++) t.slot[l] = -1;
    first = (size_t *)ARENA_CALLOC(arena, CUBES + 2, sizeof *first);
    for (pass = 0; pass < 2; pass++) {                      /* the cubes that a node's ball touches: count, then lay out */
        for (u = 0; u < s->n; u++) {
            const float *p = &g->pos[(size_t)s->node[u] * 3];
            int32_t lo[3], hi[3];
            for (d = 0; d < 3; d++) {
                lo[d] = (int32_t)floor(((double)p[d] - TRAILFILL_LAYER_VOX) / TF_CUBE);
                hi[d] = (int32_t)floor(((double)p[d] + TRAILFILL_LAYER_VOX) / TF_CUBE);
            }
            for (q = 0; q < 8; q++) {
                const int32_t cube[3] = { q & 4 ? hi[0] : lo[0], q & 2 ? hi[1] : lo[1], q & 1 ? hi[2] : lo[2] };
                int32_t at = 0;
                if ((q & 4 && hi[0] == lo[0]) || (q & 2 && hi[1] == lo[1]) || (q & 1 && hi[2] == lo[2])) continue;
                at = tf_cube_number(&t, cube);
                if (at < 0) { fprintf(stderr, "ERROR: trail fill: more than %d cubes\n", CUBES / 2); goto done; }
                if (pass == 0) { first[at + 2]++; np++; }
                else piece[first[at + 1]++] = (int32_t)u;
            }
        }
        if (pass == 0) {
            for (l = 2; l < t.n + 2; l++) first[l] += first[l - 1];
            piece = (int32_t *)ARENA_ALLOC(arena, (np ? np : 1) * sizeof *piece);
            out = (float *)ARENA_CALLOC(arena, (np ? np : 1) * TF_LAYER, sizeof *out);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:failed)
#endif
    for (c = 0; c < (int64_t)t.n; c++) {
        const int32_t *cube = &t.cube[c * 3];
        char name[64], path[2600];
        MeshBinData m;
        memset(&m, 0, sizeof m);
        if (cube[0] < 0 || cube[1] < 0 || cube[2] < 0) continue;
        snprintf(name, sizeof name, "z%05d_y%05d_x%05d", cube[0] * TF_CUBE, cube[1] * TF_CUBE, cube[2] * TF_CUBE);
        snprintf(path, sizeof path, "%s/%s/%s_step12_final/%s_step12_final_all.vmesh", sheets, name, name, name);
        if (!MeshBin_looks_complete(path) || MeshBin_read_malloc(path, &m) != 0) continue;
        failed += tf_cube_layers(g, s, cube, &piece[first[c]], first[c + 1] - first[c], &m, &out[first[c] * TF_LAYER]) != 0;
        MeshBin_dispose(&m);
    }
    if (failed) { fprintf(stderr, "ERROR: trail fill: no memory for the layers\n"); goto done; }
    for (l = 0; l < np; l++)                                /* in the order of the pieces: the same sum on every run */
        for (d = 0; d < TF_LAYER; d++) layer[(size_t)piece[l] * TF_LAYER + (size_t)d] += (double)out[l * TF_LAYER + (size_t)d];
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* along[k] on the solved nodes with layers near them (seen[k] = 1): the cosine between the surface's normal and the
 * layers', root mean square over the layers, negative where the surface runs back against the sheet's frame; smoothed.
 * Measured sheet beside gaps is under 0.7 at 0.7 to 0.9% of its nodes and under 0.5 at 0.2 to 0.3%.  A long ramp from one
 * layer to the next hardly shows in it: -1 where the next sheets followed from the two sides are not the same (they jump by
 * more than `apart` vox). */
static int tf_along(Arena_T arena, const CloseupGrid *g, const char *sheets, const uint8_t *use, const TfSystem *s,
                    const float *frame, const float *jump, double apart, float *along, uint8_t *seen)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    double *layer = (double *)ARENA_ALLOC(arena, s->n * TF_LAYER * sizeof *layer);
    size_t k = 0;
    int64_t u = 0;
    int rc = -1;
    if (tf_layers(arena, g, sheets, s, layer) != 0) goto done;
    for (k = 0; k < nn; k++) { along[k] = 0.0f; seen[k] = 0; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (u = 0; u < (int64_t)s->n; u++) {
        const size_t at = (size_t)s->node[u];
        const double *l = &layer[u * TF_LAYER];
        double n[3], f[6], m[3], c = 0.0;
        int d = 0;
        if (!(l[6] > TRAILFILL_LAYER_LEAST) || tf_normal(use, g->pos, g->ni, g->nj, at, n) != 0) continue;
        c = (l[0] * n[0] * n[0] + l[1] * n[1] * n[1] + l[2] * n[2] * n[2] +
             2.0 * (l[3] * n[0] * n[1] + l[4] * n[0] * n[2] + l[5] * n[1] * n[2])) / l[6];
        c = sqrt(fmin(fmax(c, 0.0), 1.0));
        for (d = 0; d < 6; d++) f[d] = (double)frame[at * 6 + (size_t)d];
        if (isfinite(f[0]) && tf_frame_normal(f, m) == 0 && n[0] * m[0] + n[1] * m[1] + n[2] * m[2] < 0.0) c = -c;
        along[at] = (float)c;
        seen[at] = 1;
    }
    tf_blur(arena, g->ni, g->nj, along, seen, TRAILFILL_ACROSS_SIGMA);
    for (k = 0; k < nn; k++) {
        const long i = (long)(k % g->ni), j = (long)(k / g->ni);
        long a = 0, b = 0;
        if (!((double)jump[k] > apart)) continue;
        for (b = j - TF_JOIN; b <= j + TF_JOIN; b++)                        /* the nodes around it join the marks to one line */
            for (a = i - TF_JOIN; a <= i + TF_JOIN; a++) {
                const size_t at = a >= 0 && b >= 0 && a < (long)g->ni && b < (long)g->nj ? (size_t)b * g->ni + (size_t)a : nn;
                if (at == nn || s->id[at] < 0) continue;
                if (!seen[at]) along[at] = 1.0f;
                along[at] = (float)fmin((double)along[at], at == k ? -1.0 : (double)jump[at] > apart ? -1.0 : 0.0);
                seen[at] = 1;
            }
    }
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

typedef struct TfWay { float key; int32_t node; } TfWay;

static void tf_way_push(TfWay *h, size_t *n, float key, int32_t node)
{
    size_t i = (*n)++;
    while (i > 0 && h[(i - 1) / 2].key > key) { h[i] = h[(i - 1) / 2]; i = (i - 1) / 2; }
    h[i].key = key; h[i].node = node;
}

static TfWay tf_way_pop(TfWay *h, size_t *n)
{
    const TfWay top = h[0], last = h[--*n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && h[c + 1].key < h[c].key) c++;
        if (!(h[c].key < last.key)) break;
        h[i] = h[c]; i = c;
    }
    h[i] = last;
    return top;
}

/* Cheapest ways from a node to all of its place (Dijkstra 1959; 8 neighbours; a step costs its length times the mean of its
 * ends' cost, NULL: 1): dist and from on member[0, nm).  Returns the farthest node.  heap: room for 8 nm + 1. */
static int32_t tf_ways(const int32_t *label, size_t ni, size_t nj, const int32_t *member, size_t nm, const float *cost,
                       int32_t start, float *dist, int32_t *from, TfWay *heap)
{
    const int32_t id = label[start];
    int32_t last = start;
    size_t q = 0, nh = 0;
    for (q = 0; q < nm; q++) { dist[member[q]] = INFINITY; from[member[q]] = -1; }
    dist[start] = 0.0f;
    tf_way_push(heap, &nh, 0.0f, start);
    while (nh > 0) {
        const TfWay w = tf_way_pop(heap, &nh);
        const long i = (long)w.node % (long)ni, j = (long)w.node / (long)ni;
        long a = 0, b = 0;
        if (w.key > dist[w.node]) continue;
        last = w.node;
        for (b = j > 0 ? j - 1 : 0; b <= j + 1 && b < (long)nj; b++)
            for (a = i > 0 ? i - 1 : 0; a <= i + 1 && a < (long)ni; a++) {
                const int32_t to = (int32_t)(b * (long)ni + a);
                float d = 0.0f;
                if (to == w.node || label[to] != id) continue;
                d = (a != i && b != j ? 1.41421356f : 1.0f) * (cost != NULL ? 0.5f * (cost[w.node] + cost[to]) : 1.0f);
                if (!(w.key + d < dist[to])) continue;
                dist[to] = w.key + d;
                from[to] = w.node;
                tf_way_push(heap, &nh, dist[to], to);
            }
    }
    return last;
}

/* Marks the straight way from node k to the nearest place without surface within TF_AT_EDGE nodes, when only solved nodes
 * lie on it: a cut that stops just short of an edge would leave a bridge there. */
static void tf_run_out(const uint8_t *solve, const uint8_t *use, size_t ni, size_t nj, int32_t k, uint8_t *line)
{
    const long i = (long)k % (long)ni, j = (long)k / (long)ni;
    long a = 0, b = 0, ba = 0, bb = 0, best = LONG_MAX;
    long s = 0, steps = 0;
    for (b = -TF_AT_EDGE; b <= TF_AT_EDGE; b++)
        for (a = -TF_AT_EDGE; a <= TF_AT_EDGE; a++) {
            const long d2 = a * a + b * b;
            int clear = 1;
            if (d2 == 0 || d2 > TF_AT_EDGE * TF_AT_EDGE || d2 >= best) continue;
            if (i + a >= 0 && j + b >= 0 && i + a < (long)ni && j + b < (long)nj && use[(size_t)(j + b) * ni + (size_t)(i + a)]) continue;
            steps = labs(a) > labs(b) ? labs(a) : labs(b);
            for (s = 1; clear && s < steps; s++) {
                const long p = i + lround((double)(a * s) / (double)steps), q = j + lround((double)(b * s) / (double)steps);
                clear = p >= 0 && q >= 0 && p < (long)ni && q < (long)nj && solve[(size_t)q * ni + (size_t)p];
            }
            if (clear) { best = d2; ba = a; bb = b; }
        }
    if (best == LONG_MAX) return;
    steps = labs(ba) > labs(bb) ? labs(ba) : labs(bb);
    for (s = 1; s < steps; s++)
        line[(size_t)(j + lround((double)(bb * s) / (double)steps)) * ni + (size_t)(i + lround((double)(ba * s) / (double)steps))] = 1;
}

/* The measured node met first from k in lattice direction (di, dj), over solved nodes and earlier cuts, at most `reach`
 * nodes away; -1: none. */
static int64_t tf_shore(const CloseupGrid *g, const uint8_t *use, const uint8_t *cut, size_t k, double di, double dj, double reach)
{
    const double i = (double)(k % g->ni), j = (double)(k / g->ni);
    double s = 0.0;
    int q = 0;
    for (q = 1; (s = 0.5 * q) <= reach; q++) {
        const double a = floor(i + s * di + 0.5), b = floor(j + s * dj + 0.5);
        size_t at = 0;
        if (a < 0.0 || b < 0.0 || a >= (double)g->ni || b >= (double)g->nj) return -1;
        at = (size_t)b * g->ni + (size_t)a;
        if (g->state[at] == CLOSEUP_NODE_DATA) return (int64_t)at;
        if (!use[at] && !cut[at]) return -1;
    }
    return -1;
}

static int tf_cuts_add(TrailFillCuts *list, const TrailFillCut *c)
{
    if (list->n == list->cap) {
        const size_t cap = list->cap ? 2 * list->cap : 64;
        TrailFillCut *v = (TrailFillCut *)realloc(list->v, cap * sizeof *v);
        if (v == NULL) return -1;
        list->v = v; list->cap = cap;
    }
    list->v[list->n++] = *c;
    return 0;
}

/* The sheet that lies `h` vox along the line of measured node a, followed along the straight way over the lattice to
 * measured node b: from line to line the mesh surface nearest to where it was, within TRAILFILL_FOLLOW_VOX, carried over
 * without one for at most TRAILFILL_GHOST_NODES nodes in a row.  Its height on b's line; NAN when it was lost, is not seen
 * there, or was carried more often than seen: a sheet that is only carried runs along with the fill and proves nothing. */
static double tf_walk(const CloseupGrid *g, const TfLines *L, size_t a, size_t b, double h)
{
    const long i0 = (long)(a % g->ni), j0 = (long)(a / g->ni), di = (long)(b % g->ni) - i0, dj = (long)(b / g->ni) - j0;
    const long steps = labs(di) > labs(dj) ? labs(di) : labs(dj);
    double x[3];
    long s = 0, seen = 0;
    int d = 0, ghost = 0;
    if (L->of[a] < 0 || L->of[b] < 0) return NAN;
    for (d = 0; d < 3; d++) x[d] = L->p[(size_t)L->of[a] * 3 + (size_t)d] + h * L->d[(size_t)L->of[a] * 3 + (size_t)d];
    for (s = 1; s <= steps; s++) {
        const size_t at = (size_t)(j0 + lround((double)(dj * s) / (double)steps)) * g->ni + (size_t)(i0 + lround((double)(di * s) / (double)steps));
        const int32_t l = L->of[at];
        const double *p = l >= 0 ? &L->p[(size_t)l * 3] : NULL, *n = l >= 0 ? &L->d[(size_t)l * 3] : NULL;
        double best = 1e30;
        int32_t q = 0;
        if (ghost > TRAILFILL_GHOST_NODES) return NAN;
        ghost++;
        if (l < 0 || !(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 0.5)) continue;
        h = (x[0] - p[0]) * n[0] + (x[1] - p[1]) * n[1] + (x[2] - p[2]) * n[2];
        for (q = 0; q < L->count[l]; q++) {
            const double y = (double)L->height[L->first[l] + (size_t)q];
            if (fabs(y - h) < fabs(best - h)) best = y;
        }
        if (fabs(best - h) < TRAILFILL_FOLLOW_VOX) { h = best; ghost = 0; seen++; }
        for (d = 0; d < 3; d++) x[d] = p[d] + h * n[d];
    }
    return ghost == 0 && 2 * seen >= steps ? h : NAN;
}

/* The sheet of measured node a, its next one outside and its next one inside, followed straight across to measured node b:
 * each arrives as the same one of b (same) or as another (other), when it is not lost. */
static void tf_across(const CloseupGrid *g, const TfLines *L, const float *up, const float *dn, double layer, size_t a, size_t b,
                      size_t *same, size_t *other)
{
    const double from[3] = { 0.0, (double)up[a], -(double)dn[a] }, to[3] = { 0.0, (double)up[b], -(double)dn[b] };
    int q = 0;
    for (q = 0; q < 3; q++) {
        double h = 0.0;
        if (!isfinite(from[q]) || !isfinite(to[q])) continue;
        h = tf_walk(g, L, a, b, from[q]);
        if (!isfinite(h)) continue;
        if (fabs(h - to[q]) < TRAILFILL_CUT_APART * layer) (*same)++; else (*other)++;
    }
}

/* Whether the layer of the other side of a step, `height` vox over measured node a along its line, runs on there: 1 when a mesh
 * lies at that height, 0 when none does although one is seen farther on, -1 when nothing is seen.  Of two layers that a chart
 * joins one at least runs on beside the other (in packed papyrus the meshes miss many); the strands of one sheet do not. */
static int tf_runs_on(const TfLines *L, size_t a, double height, double layer)
{
    const int32_t l = L->of[a];
    const double tol = TRAILFILL_WALL_SAME * layer;
    int32_t q = 0;
    int beyond = 0;
    if (l < 0) return -1;
    for (q = 0; q < L->count[l]; q++) {
        const double y = (double)L->height[L->first[l] + (size_t)q];
        if (fabs(y - height) < tol) return 1;
        beyond |= height > 0.0 ? y > height : y < height;
    }
    return beyond ? 0 : -1;
}

/* What lies on the two sides of a way path[0, np) across the fill: how far apart the measured sheets lie across the layers,
 * how far one lies over the other (negative: papyrus missing between them), how wide the gap is on the chart and the cosine
 * between the sides, medians over the way's nodes that have measured sheet on both sides; and what the sheets followed
 * across say.  v: [4 np]. */
static void tf_cut_sides(const CloseupGrid *g, const uint8_t *use, const uint8_t *cut, const float *frame, const TfLines *L,
                         const float *up, const float *dn, double layer, const int32_t *path, size_t np, float *v, TrailFillCut *c)
{                                                                           /* c->measured is set: a wall */
    float *w = v + np, *x = v + 2 * np, *y = v + 3 * np;
    size_t q = 0, n = 0;
    long c_mid = 0;
    c->mid[0] = c->mid[1] = -1;
    for (q = 0; q < np; q++) {
        const size_t p0 = (size_t)path[q > 4 ? q - 4 : 0], p1 = (size_t)path[q + 4 < np ? q + 4 : np - 1];
        const double ti = (double)(p1 % g->ni) - (double)(p0 % g->ni), tj = (double)(p1 / g->ni) - (double)(p0 / g->ni);
        const double len = hypot(ti, tj);
        int64_t a = 0, b = 0;
        double m[3], e[3], along = 0.0, rise = 0.0, turn = 0.0, mm = 0.0, ee = 0.0;
        int k = 0;
        if (!(len > 0.0)) continue;
        a = tf_shore(g, use, cut, (size_t)path[q], -tj / len, ti / len, TRAILFILL_REACH_VOX / g->h);
        b = tf_shore(g, use, cut, (size_t)path[q], tj / len, -ti / len, TRAILFILL_REACH_VOX / g->h);
        if (a < 0 || b < 0 || !isfinite(frame[a * 6]) || !isfinite(frame[b * 6])) continue;
        if (c->measured == 0) {
            tf_across(g, L, up, dn, layer, (size_t)a, (size_t)b, &c->same, &c->other);
            tf_across(g, L, up, dn, layer, (size_t)b, (size_t)a, &c->same, &c->other);
        }
        for (k = 0; k < 3; k++) {
            m[k] = (double)g->nrm[a * 3 + k] + (double)g->nrm[b * 3 + k];
            e[k] = ((double)frame[a * 6 + k] + (double)frame[b * 6 + k]) * tj - ((double)frame[a * 6 + 3 + k] + (double)frame[b * 6 + 3 + k]) * ti;
            mm += m[k] * m[k]; ee += e[k] * e[k];                         /* e: along the sheet from side a to side b */
            turn += (double)g->nrm[a * 3 + k] * (double)g->nrm[b * 3 + k];
        }
        if (!(mm > 1e-6) || !(ee > 1e-6)) continue;
        for (k = 0; k < 3; k++) {
            const double d = (double)g->pos[b * 3 + k] - (double)g->pos[a * 3 + k];
            rise += d * m[k] / sqrt(mm); along += d * e[k] / sqrt(ee);
        }
        if (c->measured > 0) {
            double da = 0.0, db = 0.0;
            int on = 0, on_b = 0;
            for (k = 0; k < 3; k++) {
                da += L->of[a] >= 0 ? L->d[(size_t)L->of[a] * 3 + (size_t)k] * m[k] : 0.0;
                db += L->of[b] >= 0 ? L->d[(size_t)L->of[b] * 3 + (size_t)k] * m[k] : 0.0;
            }
            on = tf_runs_on(L, (size_t)a, da < 0.0 ? -rise : rise, layer);
            on_b = tf_runs_on(L, (size_t)b, db < 0.0 ? rise : -rise, layer);
            if (c->mid[0] < 0 || labs((long)q - (long)(np / 2)) < labs(c_mid - (long)(np / 2))) { c->mid[0] = (int32_t)a; c->mid[1] = (int32_t)b; c_mid = (long)q; }
            on = on_b > on ? on_b : on;
            c->other += on > 0; c->same += on == 0;
        }
        v[n] = (float)fabs(rise); w[n] = (float)-along; y[n] = (float)turn;
        x[n++] = (float)(g->h * hypot((double)(b % (int64_t)g->ni) - (double)(a % (int64_t)g->ni), (double)(b / (int64_t)g->ni) - (double)(a / (int64_t)g->ni)));
    }
    c->sides = n;
    c->height = tf_quantile(v, n, 0.5); c->overlap = tf_quantile(w, n, 0.5); c->width = tf_quantile(x, n, 0.5);
    c->turn = tf_quantile(y, n, 0.5);
}

/* The way from measured node a to measured node b over the measured sheet, px (steps to the 8 neighbours); infinite when
 * there is none of at most `most` px.  Two layers never run into one another: sides that the sheet joins behind the end of a
 * step are one sheet, and the step is a fault of the mesh or a split of that sheet. */
static double tf_around(Arena_T arena, const CloseupGrid *g, int32_t a, int32_t b, double most)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const long ni = (long)g->ni, nj = (long)g->nj;
    int32_t *step = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *step), *queue = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *queue);
    size_t k = 0, head = 0, tail = 0;
    double out = INFINITY;
    for (k = 0; k < nn; k++) step[k] = -1;
    if (a >= 0 && b >= 0) { step[a] = 0; queue[tail++] = a; }
    while (head < tail && step[b] < 0 && g->h * (double)step[queue[head]] < most) {
        const int32_t at = queue[head++];
        const long i = at % ni, j = at / ni;
        long di = 0, dj = 0;
        for (dj = -1; dj <= 1; dj++)
            for (di = -1; di <= 1; di++) {
                const long p = i + di, q = j + dj;
                size_t t = 0;
                if (p < 0 || q < 0 || p >= ni || q >= nj) continue;
                t = (size_t)q * g->ni + (size_t)p;
                if (step[t] >= 0 || g->state[t] != CLOSEUP_NODE_DATA) continue;
                step[t] = step[at] + 1;
                queue[tail++] = (int32_t)t;
            }
    }
    if (a >= 0 && b >= 0 && step[b] >= 0) out = g->h * (double)step[b];
    Arena_restore(arena, mark);
    return out;
}

/* Whether a place is a tear, by what lies on its two sides: they run the same way (a tight fold turns between them and is
 * one sheet), lie on different layers or one over the other, and go on so for longer than the gap is wide and than a sheet
 * needs to climb from the one to the other.  Everything else is a rough spot in a fill, better left closed.  apart: vox. */
static int tf_cut_needed(const TrailFillCut *c, double apart)
{
    const int over = c->overlap > ASM_MATERIAL_CONTACT_TOLERANCE_VOX;       /* the sides lie over each other: no climb */
    if (c->measured > 0 && !((double)c->other > TRAILFILL_WALL_OTHER * (double)(c->other + c->same)))
        return 0;                                                           /* no layer clearly runs on beside the step: one sheet's own */
    if (c->measured > 0 && isfinite(c->around)) return 0;                   /* the sheet closes behind it */
    return c->sides > 0 && c->turn > TRAILFILL_CUT_TURN && c->length > c->width &&
           (over || (c->height > apart && c->length > TRAILFILL_CUT_CLIMB * c->height));
}

/* Cuts the solved surface where it runs across the layers or back between two sides that are not one sheet: every place
 * under TRAILFILL_ACROSS_EDGE with a node under TRAILFILL_ACROSS_SEED is listed, and cut once, end to end along its worst
 * nodes, when tf_cut_needed says so.  Marks cut[] and in owner[] the place in the list; returns the number of cuts, or -1. */
static int tf_cut(Arena_T arena, const CloseupGrid *g, const uint8_t *solve, const uint8_t *use, const float *frame,
                  const TfLines *L, const float *up, const float *dn, const float *along, const uint8_t *seen, int pass,
                  double layer, const float *wall, uint8_t *cut, int32_t *owner, TrailFillCuts *list)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj, ni = g->ni;
    uint8_t *mask = (uint8_t *)ARENA_ALLOC(arena, nn), *line = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label), *from = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *from);
    float *dist = (float *)ARENA_ALLOC(arena, nn * sizeof *dist), *cost = (float *)ARENA_CALLOC(arena, nn, sizeof *cost);
    int32_t *member = NULL, *worst = NULL, *path = NULL;
    size_t *first = NULL, k = 0, places = 0, p = 0, nm = 0;
    int made = 0;
    for (k = 0; k < nn; k++) mask[k] = (uint8_t)(solve[k] && seen[k] && (double)along[k] < TRAILFILL_ACROSS_EDGE);
    places = tf_label(arena, mask, ni, g->nj, 1, label);
    first = (size_t *)ARENA_CALLOC(arena, places + 2, sizeof *first);
    worst = (int32_t *)ARENA_ALLOC(arena, (places + 1) * sizeof *worst);
    for (p = 0; p < places; p++) worst[p] = -1;
    for (k = 0; k < nn; k++) {
        if (label[k] < 0) continue;
        nm++;
        first[label[k] + 2]++;
        if (worst[label[k]] < 0 || along[k] < along[worst[label[k]]]) worst[label[k]] = (int32_t)k;
    }
    for (p = 2; p < places + 2; p++) first[p] += first[p - 1];
    member = (int32_t *)ARENA_ALLOC(arena, (nm + 1) * sizeof *member);
    for (k = 0; k < nn; k++)
        if (label[k] >= 0) member[first[label[k] + 1]++] = (int32_t)k;
    path = (int32_t *)ARENA_ALLOC(arena, (nm + 1) * sizeof *path);
    for (p = 0; p < places; p++) {
        const Arena_Mark at = Arena_save(arena);
        const int32_t *of = &member[first[p]];
        const size_t n = first[p + 1] - first[p];
        const double least = (double)along[worst[p]];
        TfWay *heap = NULL;
        TrailFillCut c;
        int32_t a = 0, b = 0;
        size_t np = 0, q = 0;
        if (!(least < TRAILFILL_ACROSS_SEED)) continue;
        heap = (TfWay *)ARENA_ALLOC(arena, (8 * n + 1) * sizeof *heap);
        for (q = 0; q < n; q++) cost[of[q]] = (float)(0.05 + ((double)along[of[q]] - least) / (TRAILFILL_ACROSS_EDGE - least));
        a = tf_ways(label, ni, g->nj, of, n, NULL, worst[p], dist, from, heap);
        b = tf_ways(label, ni, g->nj, of, n, NULL, a, dist, from, heap);
        (void)tf_ways(label, ni, g->nj, of, n, cost, a, dist, from, heap);
        memset(&c, 0, sizeof c);
        for (;; b = from[b]) {
            path[np++] = b;
            if (from[b] < 0) break;
            c.length += g->h * (labs((long)b - (long)from[b]) == 1 || labs((long)b - (long)from[b]) == (long)ni ? 1.0 : sqrt(2.0));
        }
        for (q = 0; wall != NULL && q < np; q++) c.measured += wall[path[q]] > 0.0f;
        if (2 * c.measured < np) c.measured = 0;                            /* a gap's place that runs along a wall for a bit */
        tf_cut_sides(g, use, cut, frame, L, up, dn, layer, path, np, (float *)ARENA_ALLOC(arena, (4 * np + 1) * sizeof(float)), &c);
        c.node = path[np / 2]; c.end[0] = path[0]; c.end[1] = path[np - 1];
        if (c.measured > 0) c.around = tf_around(arena, g, c.mid[0], c.mid[1], TRAILFILL_WALL_AROUND * c.length);
        c.nodes = n;
        c.least = least;
        c.pass = pass;
        c.made = tf_cut_needed(&c, TRAILFILL_CUT_APART * layer);
        for (q = 0; q < 3; q++) c.centre[q] = g->pos[(size_t)c.node * 3 + q];
        if (c.made) {
            for (q = 0; q < np; q++) {
                line[path[q]] = 1;
                if (owner[path[q]] < 0) owner[path[q]] = (int32_t)list->n;
            }
            tf_run_out(solve, use, ni, g->nj, path[0], line);
            tf_run_out(solve, use, ni, g->nj, path[np - 1], line);
            made++;
        }
        if (tf_cuts_add(list, &c) != 0) { made = -1; break; }
        Arena_restore(arena, at);
    }
    for (k = 0; made > 0 && k < nn; k++) {                  /* a diagonal step takes one node more: nothing passes between */
        if (!line[k]) continue;
        cut[k] = 1;
        if (k / ni + 1 >= g->nj) continue;
        if (k % ni + 1 < ni && line[k + ni + 1] && !line[k + 1] && !line[k + ni]) cut[solve[k + 1] ? k + 1 : k + ni] = 1;
        if (k % ni > 0 && line[k + ni - 1] && !line[k - 1] && !line[k + ni]) cut[solve[k - 1] ? k - 1 : k + ni] = 1;
    }
    for (k = 0; made > 0 && k < nn; k++) cut[k] = (uint8_t)(cut[k] && g->state[k] != CLOSEUP_NODE_DATA);
    Arena_restore(arena, mark);
    return made;
}

/* What the two sides of cut node k say about it: each side's nearest node (of the 8 around k, not hanging together with the
 * other one inside the window) carried on to k by the plane fitted to its side.  at: the mean of the two places, or the one
 * side's.  Returns 2 with the sides' distance across the sheet and along it (negative: one lies over the other), 1 with one
 * side only, 0 without any.  Sides that run against each other are infinitely far apart. */
static int tf_heal_node(const CloseupGrid *g, const uint8_t *use, size_t k, float at[3], double *rise, double *along)
{
    static const int di[8] = { 1, -1, 0, 0, 1, -1, 1, -1 }, dj[8] = { 0, 0, 1, -1, 1, 1, -1, -1 };
    enum { REACH = 5, SIDE = 2 * REACH + 1 };
    uint8_t in[TF_WINDOW];
    double f[2][6], x[2][3], n[2][3], e[2] = { 0.0, 0.0 }, m[3], t[3], mm = 0.0, tt = 0.0, turn = 0.0;
    long at_i[2] = { 0, 0 }, at_j[2] = { 0, 0 };
    const long i = (long)(k % g->ni), j = (long)(k / g->ni);
    int q = 0, d = 0, sides = 0;
    *rise = *along = 0.0;
    for (q = 0; q < 8 && sides < 2; q++) {
        const long p = i + di[q], r = j + dj[q];
        size_t b = 0;
        if (p < 0 || r < 0 || p >= (long)g->ni || r >= (long)g->nj || !use[b = (size_t)r * g->ni + (size_t)p]) continue;
        if (sides == 1) {                                                   /* in: what hangs together with the first side */
            const long wi = p - at_i[0] + REACH, wj = r - at_j[0] + REACH;
            if (wi >= 0 && wj >= 0 && wi < SIDE && wj < SIDE && in[wj * SIDE + wi]) continue;
        }
        if (tf_frame(use, g->pos, NULL, g->h, g->ni, g->nj, b, TRAILFILL_HEAL_SIGMA, REACH, 0.1, f[sides]) != 0 || tf_frame_normal(f[sides], n[sides]) != 0) continue;
        for (d = 0; d < 3; d++)
            x[sides][d] = (double)g->pos[b * 3 + (size_t)d] - g->h * (f[sides][d] * (double)di[q] + f[sides][3 + d] * (double)dj[q]);
        at_i[sides] = p; at_j[sides] = r;
        if (sides == 0) tf_window(use, g->ni, g->nj, b, REACH, in);
        sides++;
    }
    if (sides == 0) return 0;
    for (d = 0; d < 3; d++) at[d] = (float)(sides == 2 ? 0.5 * (x[0][d] + x[1][d]) : x[0][d]);
    if (sides == 1) return 1;
    e[0] = (double)(at_i[1] - at_i[0]); e[1] = (double)(at_j[1] - at_j[0]);
    for (d = 0; d < 3; d++) {
        m[d] = n[0][d] + n[1][d]; mm += m[d] * m[d];
        t[d] = (f[0][d] + f[1][d]) * e[0] + (f[0][3 + d] + f[1][3 + d]) * e[1]; tt += t[d] * t[d];
        turn += n[0][d] * n[1][d];
    }
    if (!(turn > TRAILFILL_CUT_TURN) || !(mm > 1e-9) || !(tt > 1e-9)) { *rise = INFINITY; return 2; }
    for (d = 0; d < 3; d++) { *rise += (x[1][d] - x[0][d]) * m[d] / sqrt(mm); *along += (x[1][d] - x[0][d]) * t[d] / sqrt(tt); }
    *rise = fabs(*rise);
    return 2;
}

/* Closes the cuts again where their two sides end on one layer (TRAILFILL_HEAL_*).  A stretch stays cut from where the sides
 * are clearly apart, or one lies over the other, or papyrus is missing for more than weld_vox between them, on to where they
 * have met.  Closed nodes get the place that both sides agree on, leave cut[] and join solve[] and use[].  Returns their number. */
static size_t tf_heal(Arena_T arena, CloseupGrid *g, double layer, double weld_vox, uint8_t *cut, uint8_t *solve, uint8_t *use)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    float *at = (float *)ARENA_ALLOC(arena, nn * 3 * sizeof *at);
    uint8_t *apart = (uint8_t *)ARENA_CALLOC(arena, nn, 1), *closed = (uint8_t *)ARENA_ALLOC(arena, nn), *beside = NULL;   /* apart: 0 met, 1 nearly, 2 clearly */
    int32_t *queue = (int32_t *)ARENA_ALLOC(arena, (nn + 1) * sizeof *queue), *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label);
    size_t *size = NULL, k = 0, parts = 0, healed = 0, head = 0, tail = 0;
    int64_t q = 0;
    int a = 0, b = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (q = 0; q < (int64_t)nn; q++) {
        double rise = 0.0, along = 0.0;
        int sides = 0;
        if (!cut[q]) continue;
        sides = tf_heal_node(g, use, (size_t)q, &at[q * 3], &rise, &along);
        if (sides == 0) apart[q] = 2;
        else if (sides == 1) apart[q] = 1;                                  /* a tip, or a scrap: goes with its neighbours */
        else if (rise > TRAILFILL_HEAL_START * layer || -along > ASM_MATERIAL_CONTACT_TOLERANCE_VOX || along > weld_vox) apart[q] = 2;
        else if (rise > TRAILFILL_HEAL_JOIN * layer || -along > 0.5 * ASM_MATERIAL_CONTACT_TOLERANCE_VOX) apart[q] = 1;
    }
    for (k = 0; k < nn; k++)
        if (cut[k] && apart[k] == 2) queue[tail++] = (int32_t)k;
    while (head < tail) {                                                   /* on along the cut while the sides are not together */
        const long i = (long)queue[head] % (long)g->ni, j = (long)queue[head] / (long)g->ni;
        head++;
        for (b = -1; b <= 1; b++)
            for (a = -1; a <= 1; a++) {
                const size_t to = (size_t)(j + b) * g->ni + (size_t)(i + a);
                if (i + a < 0 || j + b < 0 || i + a >= (long)g->ni || j + b >= (long)g->nj || !cut[to] || apart[to] != 1) continue;
                apart[to] = 2;
                queue[tail++] = (int32_t)to;
            }
    }
    for (k = 0; k < nn; k++) closed[k] = (uint8_t)(cut[k] && apart[k] != 2);
    parts = tf_label(arena, closed, g->ni, g->nj, 1, label);
    size = (size_t *)ARENA_CALLOC(arena, parts + 1, sizeof *size); beside = (uint8_t *)ARENA_CALLOC(arena, parts + 1, 1);
    for (k = 0; k < nn; k++) {
        const long i = (long)(k % g->ni), j = (long)(k / g->ni);
        if (label[k] < 0) continue;
        size[label[k]]++;
        for (b = -1; b <= 1; b++)
            for (a = -1; a <= 1; a++) {
                const size_t to = (size_t)(j + b) * g->ni + (size_t)(i + a);
                if (i + a >= 0 && j + b >= 0 && i + a < (long)g->ni && j + b < (long)g->nj && cut[to] && !closed[to]) beside[label[k]] = 1;
            }
    }
    for (k = 0; k < nn; k++) {
        if (label[k] < 0 || (beside[label[k]] && size[label[k]] < TRAILFILL_HEAL_LEAST)) continue;
        for (a = 0; a < 3; a++) g->pos[k * 3 + (size_t)a] = at[k * 3 + (size_t)a];
        cut[k] = 0; solve[k] = use[k] = 1;
        healed++;
    }
    Arena_restore(arena, mark);
    return healed;
}

/* ------------------------------------------------------------- one run */

/* The share of the papyrus between the next sheets on every node: measured beside the gaps, smoothed, carried into them
 * harmonically.  0 on success, 1 when no measured node has both next sheets. */
static int tf_share(Arena_T arena, const CloseupGrid *g, const TfLines *L, const uint8_t *solve, const float *up,
                    const float *dn, double air, double papyrus, TfSystem *s, float *share, int *outer)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    uint8_t *w = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    double *a = (double *)ARENA_CALLOC(arena, s->n * TF_STENCIL, sizeof *a);
    double *b = (double *)ARENA_CALLOC(arena, s->n, sizeof *b), *x = (double *)ARENA_CALLOC(arena, s->n, sizeof *x);
    double mean = 0.0;
    size_t l = 0, k = 0, u = 0, n = 0;
    long votes = 0;
    int rc = 1;
    for (k = 0; k < nn; k++) share[k] = 0.0f;
    for (l = 0; l < L->n; l++) {
        const size_t at = (size_t)L->node[l];
        double lo = 0.0, hi = 0.0, c0 = 0.0, c1 = 0.0;
        TfSum sum;
        if (solve[at] || !isfinite(up[at]) || !isfinite(dn[at]) || !tf_scanned(L, l, -(double)dn[at], (double)up[at])) continue;
        tf_sum(L, l, air, papyrus, &sum);
        c0 = tf_sum_at(&sum, -(double)dn[at]); c1 = tf_sum_at(&sum, (double)up[at]);
        if (!(c1 - c0 > 1e-3) || !tf_span(&sum, -(double)dn[at], (double)up[at], 0.5, &lo, &hi)) continue;
        share[at] = (float)fmin(fmax((tf_sum_at(&sum, 0.0) - c0) / (c1 - c0), 0.0), 1.0);
        w[at] = 1;
        mean += (double)share[at]; n++;
        /* which end of an air gap the measured sheet lies at */
        if (tf_span(&sum, -(double)dn[at], (double)up[at], (double)share[at], &lo, &hi) && hi - lo > TRAILFILL_AIR_SPAN_VOX)
            votes += fabs(hi) < fabs(lo) ? 1 : -1;
    }
    if (n == 0) goto done;
    *outer = votes >= 0;
    mean /= (double)n;
    tf_blur(arena, g->ni, g->nj, share, w, TRAILFILL_SHARE_SIGMA);
    for (u = 0; u < s->n; u++) {                                            /* the graph Laplacian over solved and known nodes */
        const size_t at = (size_t)s->node[u];
        size_t to[4];
        const int m = tf_neighbours(g->ni, g->nj, at, to);
        int q = 0;
        a[u * TF_STENCIL] = 1e-7;                                           /* a place that no known share touches: the mean */
        b[u] = 1e-7 * mean;
        for (q = 0; q < m; q++) {
            if (s->id[to[q]] < 0 && !w[to[q]]) continue;
            a[u * TF_STENCIL] += 1.0;
            if (s->id[to[q]] < 0) b[u] += (double)share[to[q]];
            else if (to[q] > at) a[u * TF_STENCIL + tf_slot(g->ni, to[q] - at)] = -1.0;
        }
    }
    if (tf_system_solve(s, a, NULL, b, x, 1) != 0) { rc = -1; goto done; }
    for (u = 0; u < s->n; u++) share[s->node[u]] = (float)fmin(fmax(x[u], 0.0), 1.0);
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* The distance of two layers beside the gaps: half the way from the next sheet inside to the next one outside, median over
 * the measured nodes that have both; 0 without any. */
static double tf_layer_distance(Arena_T arena, const TfLines *L, const uint8_t *solve, const float *up, const float *dn)
{
    const Arena_Mark mark = Arena_save(arena);
    float *v = (float *)ARENA_ALLOC(arena, (L->n + 1) * sizeof *v);
    size_t l = 0, n = 0;
    double d = 0.0;
    for (l = 0; l < L->n; l++) {
        const size_t at = (size_t)L->node[l];
        if (!solve[at] && isfinite(up[at]) && isfinite(dn[at])) v[n++] = 0.5f * (up[at] + dn[at]);
    }
    d = n > 0 ? tf_quantile(v, n, 0.5) : 0.0;
    Arena_restore(arena, mark);
    return d;
}

static double tf_normal_sense(const CloseupGrid *g, const TfLines *L, const uint8_t *solve);

/* The offsets z once more, on the sheet's own face where the scan shows it (diag, b: the targets' pull, which holds where it does not).
 * 0 on success, also when the scan shows no face at all. */
static int tf_faces(Arena_T arena, const CloseupGrid *g, const TrailFillOpts *o, const uint8_t *solve, const TfLines *L, TfSystem *s,
                    const float *own, const float *up, const float *dn, const double *diag, const double *b, double *z, TrailFillStats *st,
                    TrailFillTrace *trace)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const double weld = o->face_weld_vox / g->h, weight = 1.0 / (weld * weld * weld * weld);
    float *ref = (float *)ARENA_CALLOC(arena, nn, sizeof *ref), *lo = (float *)ARENA_ALLOC(arena, nn * sizeof *lo);
    float *face = (float *)ARENA_ALLOC(arena, nn * sizeof *face), *clear = (float *)ARENA_ALLOC(arena, nn * sizeof *clear);
    float *guess = (float *)ARENA_CALLOC(arena, nn, sizeof *guess), *spread = (float *)ARENA_ALLOC(arena, nn * sizeof *spread);
    double *d1 = (double *)ARENA_ALLOC(arena, s->n * sizeof *d1), *b1 = (double *)ARENA_ALLOC(arena, s->n * sizeof *b1);
    TrailFaceLines lines;
    TrailFaceOpts opts = o->face;
    size_t u = 0, k = 0;
    int pass = 0, rc = 0;
    memset(&lines, 0, sizeof lines);
    lines.ni = g->ni; lines.nj = g->nj; lines.n = L->n; lines.ng = L->ng; lines.half = L->half;
    lines.of = L->of; lines.node = L->node; lines.grey = L->grey;
    lines.mesh = own;
    opts.sense = o->recto == 0 ? 0 : (o->recto > 0) == (tf_normal_sense(g, L, solve) > 0.0) ? 1 : -1;
    {   /* how far the surface may be off: by the distance to the measured sheet */
        const Arena_Mark inner = Arena_save(arena);
        uint8_t *held = (uint8_t *)ARENA_ALLOC(arena, nn);
        int64_t *d2 = (int64_t *)ARENA_ALLOC(arena, nn * sizeof *d2);
        for (k = 0; k < nn; k++) held[k] = (uint8_t)(L->of[k] >= 0 && !solve[k]);
        tf_distance2(arena, held, g->ni, g->nj, d2);
        for (k = 0; k < nn; k++)
            spread[k] = (float)fmax(TRAILFILL_FACE_SPREAD * g->h * sqrt((double)d2[k]), TRAILFILL_FACE_SPREAD_VOX);
        Arena_restore(arena, inner);
    }
    for (u = 0; u < s->n; u++) guess[s->node[u]] = (float)z[u];
    for (k = 0; k < nn; k++) lo[k] = -dn[k];
    for (pass = 0; pass < o->face_passes && rc == 0; pass++) {
        for (u = 0; u < s->n; u++) ref[s->node[u]] = (float)z[u];
        rc = TrailFace_find(arena, &lines, solve, ref, lo, up, guess, spread, &opts, face, clear, &st->face);
        if (rc != 0) break;
        for (u = 0; u < s->n; u++) {
            const size_t at = (size_t)s->node[u];
            const double c = (double)clear[at];
            d1[u] = (1.0 - c) * diag[u] + c * weight;
            b1[u] = (1.0 - c) * b[u] + (c > 0.0 ? c * weight * (double)face[at] : 0.0);
        }
        rc = tf_system_solve(s, s->plate, d1, b1, z, 1);
    }
    for (k = 0; k < nn; k++) {
        if (trace != NULL && trace->face != NULL) trace->face[k] = face[k];
        if (trace != NULL && trace->clear != NULL) trace->clear[k] = clear[k];
    }
    Arena_restore(arena, mark);
    return rc < 0 ? -1 : 0;
}

/* The offsets along the lines that put the solved nodes on their targets as far as the plate's energy allows: z[n].
 * 0 on success, 1 when there is no evidence at all. */
static int tf_offsets(Arena_T arena, const CloseupGrid *g, const TrailFillOpts *o, const uint8_t *solve, const TfLines *L,
                      TfSystem *s, float *up, float *dn, double *z, float *jump, uint8_t *kind, TrailFillStats *st,
                      TrailFillTrace *trace)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    float *share = (float *)ARENA_ALLOC(arena, nn * sizeof *share);
    float *up0 = (float *)ARENA_ALLOC(arena, nn * sizeof *up0), *dn0 = (float *)ARENA_ALLOC(arena, nn * sizeof *dn0);
    float *own = o->face_passes > 0 && o->face.mesh > 0.0 ? (float *)ARENA_ALLOC(arena, nn * sizeof *own) : NULL;
    double *diag = (double *)ARENA_CALLOC(arena, s->n, sizeof *diag), *b = (double *)ARENA_CALLOC(arena, s->n, sizeof *b);
    const double weld = o->weld_vox / g->h, weight = 1.0 / (weld * weld * weld * weld);
    float *miss = (float *)ARENA_ALLOC(arena, (s->n + 1) * sizeof *miss);
    size_t u = 0, nm = 0;
    int outer = 1, rc = -1;
    st->air = o->air; st->papyrus = o->papyrus;
    tf_follow(arena, g, L, solve, 1.0, up, up0);
    tf_follow(arena, g, L, solve, -1.0, dn, dn0);
    st->own = own != NULL ? tf_own(arena, g, L, o, solve, up, dn, own) : 0;
    if (trace != NULL && trace->own_mesh != NULL && own != NULL)
        memcpy(trace->own_mesh, own, g->ni * g->nj * sizeof(float));
    tf_jumps(g, L, solve, up0, dn0, jump);
    st->layer = tf_layer_distance(arena, L, solve, up, dn);
    if (!(st->papyrus > st->air) && tf_levels(arena, L, solve, up, dn, &st->air, &st->papyrus) != 0) { rc = 1; goto done; }
    if (trace != NULL && trace->material != NULL) {
        size_t l = 0;
        for (l = 0; l < L->n; l++) {
            const size_t k = (size_t)L->node[l];
            TfSum t;
            if (!isfinite(up[k]) || !isfinite(dn[k]) ||
                !tf_scanned(L,l,-(double)dn[k],(double)up[k])) continue;
            tf_sum(L,l,st->air,st->papyrus,&t);
            trace->material[k] = (float)(tf_sum_at(&t,(double)up[k])-tf_sum_at(&t,-(double)dn[k]));
        }
    }
    rc = tf_share(arena, g, L, solve, up, dn, st->air, st->papyrus, s, share, &outer);
    if (rc != 0) goto done;
    for (u = 0; u < s->n; u++) {
        const size_t at = (size_t)s->node[u], line = (size_t)L->of[at];
        double lo = 0.0, hi = 0.0, t = 0.0, d0 = 0.0, d1 = 0.0;
        TfSum sum;
        int32_t q = 0, inside = 0;
        if (kind != NULL) kind[at] = TRAILFILL_PLATE;
        if (trace != NULL && trace->up != NULL) trace->up[at] = up[at];
        if (trace != NULL && trace->dn != NULL) trace->dn[at] = -dn[at];
        if (!isfinite(up[at]) || !isfinite(dn[at])) continue;
        d0 = -(double)dn[at]; d1 = (double)up[at];
        if (!tf_scanned(L, line, d0, d1)) continue;
        tf_sum(L, line, st->air, st->papyrus, &sum);
        if (!tf_span(&sum, d0, d1, (double)share[at], &lo, &hi)) continue;
        t = tf_aim(lo, hi, d0, d1, outer);
        diag[u] = weight; b[u] = weight * t;
        if (trace != NULL && trace->target != NULL) trace->target[at] = (float)t;
        st->between++;
        if (kind != NULL) kind[at] = TRAILFILL_BETWEEN;
        {   /* a control: a mesh surface between the two next sheets can only be this sheet; the target does not know it */
            double x = 0.0;
            for (q = 0; q < L->count[line]; q++) {
                const double y = (double)L->height[L->first[line] + (size_t)q];
                if (y > d0 + TRAILFILL_FOLLOW_VOX && y < d1 - TRAILFILL_FOLLOW_VOX) { x = y; inside++; }
            }
            if (inside == 1) miss[nm++] = (float)fabs(x - t);
        }
    }
    st->single = nm;
    st->single_p50 = tf_quantile(miss, nm, 0.5); st->single_p90 = tf_quantile(miss, nm, 0.9);
    rc = st->between == 0 ? 1 : tf_system_solve(s, s->plate, diag, b, z, 1);
    if (rc == 0 && o->face_passes > 0) {
        const double t0 = ves_clock_sec();
        rc = tf_faces(arena, g, o, solve, L, s, own, up, dn, diag, b, z, st, trace);
        st->face_seconds += ves_clock_sec() - t0;
    }
    for (u = 0, st->single_on = 0; rc == 0 && u < s->n; u++) {
        const size_t at = (size_t)s->node[u], line = (size_t)L->of[at];
        double x = 0.0;
        int32_t q = 0, inside = 0;
        if (!isfinite(up[at]) || !isfinite(dn[at])) continue;
        for (q = 0; q < L->count[line]; q++) {
            const double y = (double)L->height[L->first[line] + (size_t)q];
            if (y > TRAILFILL_FOLLOW_VOX - (double)dn[at] && y < (double)up[at] - TRAILFILL_FOLLOW_VOX) { x = y; inside++; }
        }
        st->single_on += inside == 1 && fabs(x - z[u]) < TRAILFACE_MESH_VOX;
    }
done:
    Arena_restore(arena, mark);
    return rc;
}

/* The surface's own steps to the next node in the row and the column from a flattening, in lattice steps, bounded to a
 * factor of 4; 1 where the flattening has no node. */
static void tf_steps(const CloseupGrid *g, const double *uv, float *hu, float *hv)
{
    const size_t nn = g->ni * g->nj;
    size_t k = 0;
    for (k = 0; k < nn; k++) {
        hu[k] = hv[k] = 1.0f;
        if (k % g->ni + 1 < g->ni) {
            const double d = hypot(uv[k * 2 + 2] - uv[k * 2], uv[k * 2 + 3] - uv[k * 2 + 1]) / g->h;
            if (isfinite(d)) hu[k] = (float)fmin(fmax(d, 0.25), 4.0);
        }
        if (k + g->ni < nn) {
            const size_t q = k + g->ni;
            const double d = hypot(uv[q * 2] - uv[k * 2], uv[q * 2 + 1] - uv[k * 2 + 1]) / g->h;
            if (isfinite(d)) hv[k] = (float)fmin(fmax(d, 0.25), 4.0);
        }
    }
}

/* Whether the stored normals look along dX/dv x dX/du (+1) or against it (-1), by vote of the measured nodes. */
static double tf_normal_sense(const CloseupGrid *g, const TfLines *L, const uint8_t *solve)
{
    size_t l = 0;
    long votes = 0;
    for (l = 0; l < L->n; l++) {
        const float *m = &g->nrm[(size_t)L->node[l] * 3];
        const double *d = &L->d[l * 3];
        if (solve[L->node[l]]) continue;
        votes += (double)m[0] * d[0] + (double)m[1] * d[1] + (double)m[2] * d[2] >= 0.0 ? 1 : -1;
    }
    return votes >= 0 ? 1.0 : -1.0;
}

/* Connected valid nodes share one component, so the fill's faces exist.  Returns how many measured parts were joined. */
static size_t tf_components(Arena_T arena, CloseupGrid *g)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    uint8_t *m = (uint8_t *)ARENA_ALLOC(arena, nn);
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label);
    size_t k = 0, before = 0, after = 0;
    uint8_t *has = NULL;
    for (k = 0; k < nn; k++) m[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA);
    before = tf_label(arena, m, g->ni, g->nj, 1, label);
    for (k = 0; k < nn; k++) m[k] = (uint8_t)(g->state[k] != CLOSEUP_NODE_NONE);
    k = tf_label(arena, m, g->ni, g->nj, 1, label);
    has = (uint8_t *)ARENA_CALLOC(arena, k ? k : 1, 1);
    for (k = 0; k < nn; k++) {
        g->component[k] = label[k];
        if (g->state[k] != CLOSEUP_NODE_DATA || has[label[k]]) continue;
        has[label[k]] = 1;
        after++;
    }
    Arena_restore(arena, mark);
    return before - after;
}

void TrailFillCuts_free(TrailFillCuts *c)
{
    if (c == NULL) return;
    free(c->v);
    memset(c, 0, sizeof *c);
}

/* ------------------------------------------------------------- walls in the measured sheet */

/* The measured sheet's course on one side of node k: the line through the nodes WALL_NEAR to WALL_FAR off k in steps of
 * `stride` (`room` of them are on the lattice), as its height over k along n where it reaches k.  1 when enough of them are
 * measured. */
static int tf_course(const CloseupGrid *g, size_t k, long stride, long room, const float *n, double *height)
{
    double s = 0.0, sq = 0.0, sqq = 0.0, sh = 0.0, sqh = 0.0, det = 0.0;
    long q = 0;
    for (q = TRAILFILL_WALL_NEAR; q <= TRAILFILL_WALL_FAR && q <= room; q++) {
        const size_t at = (size_t)((long)k + q * stride);
        double h = 0.0;
        int d = 0;
        if (g->state[at] != CLOSEUP_NODE_DATA) continue;
        for (d = 0; d < 3; d++) h += ((double)g->pos[at * 3 + (size_t)d] - (double)g->pos[k * 3 + (size_t)d]) * (double)n[d];
        s += 1.0; sq += (double)q; sqq += (double)(q * q); sh += h; sqh += (double)q * h;
    }
    det = s * sqq - sq * sq;
    if (s < TRAILFILL_WALL_LEAST || !(det > 0.0)) return 0;
    *height = (sh * sqq - sqh * sq) / det;
    return 1;
}

/* normal[k * 3] on the nodes with look[k]: from the sheet's own unit normal there to that of the layers around it, the main
 * direction of the per-cube meshes' normals; it stays where no layers are seen.  0 on success. */
static int tf_layer_normals(Arena_T arena, const CloseupGrid *g, const char *sheets, const uint8_t *look, float *normal)
{
    enum { TURNS = 24 };
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    TfSystem s;
    double *layer = NULL;
    size_t k = 0;
    int64_t u = 0;
    int rc = -1;
    memset(&s, 0, sizeof s);
    for (k = 0; k < nn; k++) s.n += look[k];
    s.node = (int32_t *)ARENA_ALLOC(arena, (s.n + 1) * sizeof *s.node);
    for (k = 0, s.n = 0; k < nn; k++) if (look[k]) s.node[s.n++] = (int32_t)k;
    layer = (double *)ARENA_ALLOC(arena, (s.n + 1) * TF_LAYER * sizeof *layer);
    if (s.n > 0 && tf_layers(arena, g, sheets, &s, layer) != 0) goto done;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (u = 0; u < (int64_t)s.n; u++) {
        const double *l = &layer[u * TF_LAYER];
        float *n = &normal[(size_t)s.node[u] * 3];
        double a[3] = { (double)n[0], (double)n[1], (double)n[2] };
        int q = 0;
        if (!(l[6] > TRAILFILL_LAYER_LEAST)) continue;
        for (q = 0; q < TURNS; q++) {                                       /* the largest direction, from the sheet's own on */
            const double b[3] = { l[0] * a[0] + l[3] * a[1] + l[4] * a[2], l[3] * a[0] + l[1] * a[1] + l[5] * a[2], l[4] * a[0] + l[5] * a[1] + l[2] * a[2] };
            const double len = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            if (!(len > 1e-9)) break;
            a[0] = b[0] / len; a[1] = b[1] / len; a[2] = b[2] / len;
        }
        n[0] = (float)a[0]; n[1] = (float)a[1]; n[2] = (float)a[2];
    }
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* How far the measured sheet climbs across the layers from node p to node q. */
static double tf_climb(const CloseupGrid *g, const float *normal, size_t p, size_t q)
{
    double c = 0.0;
    int d = 0;
    for (d = 0; d < 3; d++)
        c += ((double)g->pos[q * 3 + (size_t)d] - (double)g->pos[p * 3 + (size_t)d]) * 0.5 * ((double)normal[p * 3 + (size_t)d] + (double)normal[q * 3 + (size_t)d]);
    return c;
}

/* The walls of the measured sheet: where, along a row or a column, it climbs across the layers around it by WALL_VOX and more
 * within WALL_REACH nodes on either side.  A crease that the layers make together is none, nor is a strip of one sheet that is
 * squeezed on the chart.  wall[k] in (0, 1]: how steeply node k climbs; 0 off the walls.  Marks near each other are one wall;
 * one shorter than a sheet needs to climb is none.  *count: the walls.  0 on success. */
static int tf_walls(Arena_T arena, const CloseupGrid *g, const char *sheets, float *wall, size_t *count)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    uint8_t *data = (uint8_t *)ARENA_ALLOC(arena, nn), *look = (uint8_t *)ARENA_CALLOC(arena, nn, 1), *joined = (uint8_t *)ARENA_ALLOC(arena, nn);
    float *normal = (float *)ARENA_ALLOC(arena, nn * 3 * sizeof *normal), *high = (float *)ARENA_CALLOC(arena, nn, sizeof *high);
    float *v = (float *)ARENA_ALLOC(arena, nn * sizeof *v);
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label), *box = NULL;
    double *sum = NULL;
    size_t k = 0, places = 0, p = 0;
    int pass = 0, d = 0, rc = -1;
    *count = 0;
    for (k = 0; k < nn; k++) { data[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA && isfinite(g->pos[k * 3])); wall[k] = 0.0f; }
    for (d = 0; d < 3; d++) {
        for (k = 0; k < nn; k++) v[k] = data[k] && isfinite(g->nrm[k * 3 + (size_t)d]) ? g->nrm[k * 3 + (size_t)d] : 0.0f;
        tf_blur(arena, g->ni, g->nj, v, data, TRAILFILL_WALL_SIGMA);
        for (k = 0; k < nn; k++) normal[k * 3 + (size_t)d] = v[k];
    }
    for (k = 0; k < nn; k++) {
        const double len = sqrt((double)normal[k * 3] * normal[k * 3] + (double)normal[k * 3 + 1] * normal[k * 3 + 1] + (double)normal[k * 3 + 2] * normal[k * 3 + 2]);
        if (data[k] && len > 1e-3) for (d = 0; d < 3; d++) normal[k * 3 + (size_t)d] = (float)(normal[k * 3 + (size_t)d] / len);
        else data[k] = 0;
    }
    for (pass = 0; pass < 4; pass++) {                                      /* both axes: where to look; then the climb there */
        const int across = pass & 1;
        const long stride = across ? (long)g->ni : 1, len = (long)(across ? g->nj : g->ni);
        const int64_t lines = (int64_t)(across ? g->ni : g->nj);
        int64_t l = 0;
        if (pass == 2 && tf_layer_normals(arena, g, sheets, look, normal) != 0) goto done;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (l = 0; l < lines; l++) {                                       /* a line writes its own nodes only */
            const size_t base = across ? (size_t)l : (size_t)l * g->ni;
            long t = 0, q = 0;
            for (t = 0; t < len; t++) {
                const size_t at = base + (size_t)(t * stride);
                double h[2] = { 0.0, 0.0 }, climb = 0.0, own = 0.0, way = 0.0;
                size_t end[2] = { at, at };
                int side = 0, c = 0;
                if (!data[at]) continue;
                if (pass < 2) {
                    if (!tf_course(g, at, -stride, t, &normal[at * 3], &h[0]) || !tf_course(g, at, stride, len - 1 - t, &normal[at * 3], &h[1])) continue;
                    if (!(fabs(h[1] - h[0]) > TRAILFILL_WALL_LOOK * TRAILFILL_WALL_VOX)) continue;
                    for (q = -TRAILFILL_WALL_REACH; q <= TRAILFILL_WALL_REACH; q++) {
                        const size_t to = base + (size_t)((t + q) * stride);
                        if (t + q >= 0 && t + q < len && data[to]) look[to] = 1;
                    }
                    continue;
                }
                if (!look[at]) continue;
                for (side = 0; side < 2; side++) {                          /* on along the measured nodes on either side */
                    size_t last = at;
                    long from = 0;
                    for (q = 1; q <= TRAILFILL_WALL_REACH && q - from <= TRAILFILL_WALL_GAP; q++) {
                        const long to = side ? t + q : t - q;
                        const size_t a = base + (size_t)(to * stride);
                        if (to < 0 || to >= len) break;
                        if (!look[a]) continue;
                        climb += side ? tf_climb(g, normal, last, a) : tf_climb(g, normal, a, last);
                        if (last == at && q == 1) end[side] = a;
                        last = a; from = q;
                    }
                }
                if (end[0] == end[1] || !(fabs(climb) > TRAILFILL_WALL_VOX)) continue;
                for (c = 0; c < 3; c++) {
                    const double e = (double)g->pos[end[1] * 3 + (size_t)c] - (double)g->pos[end[0] * 3 + (size_t)c];
                    way += e * e; own += e * (double)normal[at * 3 + (size_t)c];
                }
                own = way > 0.0 ? own / sqrt(way) * (climb > 0.0 ? 1.0 : -1.0) : 0.0;
                if (!(own > TRAILFILL_WALL_SLOPE)) continue;
                wall[at] = (float)fmax((double)wall[at], fmin(own, 1.0));
                high[at] = (float)fmax((double)high[at], fabs(climb));
            }
        }
    }
    for (k = 0; k < nn; k++) data[k] = (uint8_t)(wall[k] > 0.0f);
    tf_closing(arena, data, g->ni, g->nj, TRAILFILL_WALL_JOIN, joined);
    places = tf_label(arena, joined, g->ni, g->nj, 1, label);
    box = (int32_t *)ARENA_ALLOC(arena, (places + 1) * 4 * sizeof *box);
    sum = (double *)ARENA_CALLOC(arena, places + 1, 2 * sizeof *sum);
    for (p = 0; p < places; p++) { box[p * 4] = box[p * 4 + 1] = INT32_MAX; box[p * 4 + 2] = box[p * 4 + 3] = -1; }
    for (k = 0; k < nn; k++) {
        const int32_t i = (int32_t)(k % g->ni), j = (int32_t)(k / g->ni);
        int32_t *b = NULL;
        if (label[k] < 0 || !data[k]) continue;
        b = &box[(size_t)label[k] * 4];
        if (i < b[0]) b[0] = i;
        if (j < b[1]) b[1] = j;
        if (i > b[2]) b[2] = i;
        if (j > b[3]) b[3] = j;
        sum[(size_t)label[k] * 2] += (double)high[k]; sum[(size_t)label[k] * 2 + 1] += 1.0;
    }
    for (p = 0; p < places; p++) {                                          /* sum[2 p + 1]: 1 for a wall, 0 for none */
        const double length = g->h * hypot((double)box[p * 4 + 2] - (double)box[p * 4], (double)box[p * 4 + 3] - (double)box[p * 4 + 1]);
        sum[p * 2 + 1] = sum[p * 2 + 1] > 0.0 && length > TRAILFILL_CUT_CLIMB * sum[p * 2] / sum[p * 2 + 1] ? 1.0 : 0.0;
        *count += sum[p * 2 + 1] > 0.0;
    }
    for (k = 0; k < nn; k++) {
        if (label[k] < 0 || !(sum[(size_t)label[k] * 2 + 1] > 0.0)) wall[k] = 0.0f;
        else if (!(wall[k] > 0.0f)) wall[k] = 0.1f;                         /* between the marks of one wall */
    }
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* Whether a node taken by a cut lies within r nodes of k. */
static int tf_cut_near(const uint8_t *cut, size_t ni, size_t nj, size_t k, long r)
{
    const long i = (long)(k % ni), j = (long)(k / ni);
    long a = 0, b = 0;
    for (b = j - r < 0 ? 0 : j - r; b <= j + r && b < (long)nj; b++)
        for (a = i - r < 0 ? 0 : i - r; a <= i + r && a < (long)ni; a++)
            if (cut[(size_t)b * ni + (size_t)a]) return 1;
    return 0;
}

/* The measured nodes of the walls node[0, n) without a cut near them are measured again, where they were (pos); node[] keeps the
 * others.  Returns how many went back. */
static size_t tf_walls_back(CloseupGrid *g, const uint8_t *cut, int32_t *node, float *pos, size_t *n)
{
    size_t q = 0, left = 0;
    const size_t all = *n;
    for (q = 0; q < all; q++) {
        const size_t k = (size_t)node[q];
        if (tf_cut_near(cut, g->ni, g->nj, k, TRAILFILL_WALL_KEEP)) {
            node[left] = node[q];
            memmove(&pos[left * 3], &pos[q * 3], 3 * sizeof *pos);
            left++;
            continue;
        }
        memcpy(&g->pos[k * 3], &pos[q * 3], 3 * sizeof *pos);
        g->state[k] = CLOSEUP_NODE_DATA;
    }
    *n = left;
    return all - left;
}

/* The solved nodes of one domain put in place: the plate held by the measured nodes and the sheet's own steps, then its
 * offset to the evidence.  s, L, frame ([nn*6]), the next sheets up and dn and jump ([nn] each) stay for the caller, who
 * frees s->factor.  0 on success. */
static int tf_solve(Arena_T arena, CloseupGrid *g, const double *uv, const char *raw, const char *sheets, const TrailFillOpts *o,
                    const uint8_t *solve, const uint8_t *use, size_t n, TfSystem *s, TfLines *L, float *frame, float *up,
                    float *dn, float *jump, uint8_t *kind, TrailFillStats *st, TrailFillTrace *trace)
{
    const size_t nn = g->ni * g->nj;
    float *hu = NULL, *hv = NULL, *off = NULL;
    double *b = NULL, *x = NULL, *z = NULL, t1 = 0.0;
    size_t u = 0, k = 0;
    int seen = 1;
    if (uv != NULL) {
        hu = (float *)ARENA_ALLOC(arena, nn * sizeof *hu); hv = (float *)ARENA_ALLOC(arena, nn * sizeof *hv);
        tf_steps(g, uv, hu, hv);
    }
    b = (double *)ARENA_ALLOC(arena, 3 * n * sizeof *b); x = (double *)ARENA_ALLOC(arena, 3 * n * sizeof *x);
    tf_system_init(arena, g->ni, nn, solve, n, s);
    t1 = ves_clock_sec();
    if (tf_frames(arena, g, solve, use, uv, s, frame) != 0) { fprintf(stderr, "ERROR: trail fill: the frames have no solution\n"); return -1; }
    tf_system_energy(g, use, hu, hv, uv, frame, o->tension_nodes, s, b);
    if (tf_system_solve(s, s->tense, NULL, b, x, 3) != 0) { fprintf(stderr, "ERROR: trail fill: the plate has no solution\n"); return -1; }
    st->solve_seconds += ves_clock_sec() - t1;
    for (u = 0; u < n; u++)
        for (k = 0; k < 3; k++) g->pos[(size_t)s->node[u] * 3 + k] = (float)x[k * n + u];
    tf_lines_init(arena, g, solve, use, floor(o->line_vox), L);
    z = (double *)ARENA_CALLOC(arena, n, sizeof *z);
    st->between = 0;
    for (k = 0; k < nn; k++) { jump[k] = 0.0f; up[k] = dn[k] = NAN; }
    if (o->evidence && raw != NULL && sheets != NULL) {
        t1 = ves_clock_sec();
        if (tf_surfaces(arena, sheets, L, st) != 0) return -1;
        if (o->hide != NULL) tf_hide(L, solve, o->hide);
        st->mesh_seconds += ves_clock_sec() - t1; t1 = ves_clock_sec();
        if (tf_scan(arena, raw, L, st) != 0) return -1;
        st->scan_seconds += ves_clock_sec() - t1;
        seen = tf_offsets(arena, g, o, solve, L, s, up, dn, z, jump, kind, st, trace);
        if (seen < 0) return -1;
        if (seen > 0) memset(z, 0, n * sizeof *z);
    }
    off = (float *)ARENA_ALLOC(arena, n * sizeof *off);
    for (u = 0; u < n; u++) {
        const size_t at = (size_t)s->node[u];
        const double *d = &L->d[(size_t)L->of[at] * 3];
        if (kind != NULL && kind[at] == TRAILFILL_NONE) kind[at] = TRAILFILL_PLATE;
        for (k = 0; k < 3; k++) g->pos[at * 3 + k] = (float)((double)g->pos[at * 3 + k] + z[u] * d[k]);
        off[u] = (float)fabs(z[u]);
        if (trace != NULL && trace->offset != NULL) trace->offset[at] = (float)z[u];
        for (k = 0; trace != NULL && trace->normal != NULL && k < 3; k++) trace->normal[at * 3 + k] = (float)d[k];
    }
    st->offset_p50 = tf_quantile(off, n, 0.5); st->offset_p90 = tf_quantile(off, n, 0.9);
    return 0;
}

/* The solved nodes become part of the surface: state, normals in the sense of the stored ones, distance to the measured
 * sheet, components.  What was extrapolated before and is not solved now leaves it. */
static void tf_keep(Arena_T arena, CloseupGrid *g, const uint8_t *solve, const uint8_t *use, const uint8_t *cut,
                    const TfLines *L, TrailFillStats *st)
{
    const size_t nn = g->ni * g->nj;
    const double sense = tf_normal_sense(g, L, solve);
    uint8_t *m = (uint8_t *)ARENA_ALLOC(arena, nn);
    int64_t q = 0, *d2 = (int64_t *)ARENA_ALLOC(arena, nn * sizeof *d2);
    size_t k = 0;
    for (k = 0; k < nn; k++) {
        m[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA);
        if (g->state[k] == CLOSEUP_NODE_DATA || solve[k]) continue;
        g->state[k] = CLOSEUP_NODE_NONE;
        g->pos[k * 3] = g->pos[k * 3 + 1] = g->pos[k * 3 + 2] = NAN;
        g->chart[k] = -1;
        g->component[k] = -1;
    }
    tf_distance2(arena, m, g->ni, g->nj, d2);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (q = 0; q < (int64_t)nn; q++) {
        const size_t at = (size_t)q;
        double v[3] = { 0.0, 0.0, 0.0 };
        int a = 0;
        if (!solve[at] || m[at]) continue;
        if (tf_normal(use, g->pos, g->ni, g->nj, at, v) != 0 && L->of[at] >= 0) memcpy(v, &L->d[(size_t)L->of[at] * 3], sizeof v);
        for (a = 0; a < 3; a++) g->nrm[at * 3 + (size_t)a] = (float)(sense * v[a]);
        g->dist[at] = (float)(g->h * sqrt((double)d2[at]));
        g->state[at] = CLOSEUP_NODE_FILL;
        g->chart[at] = -1;
        if (g->support != NULL) g->support[at] = 0.0f;
    }
    st->parts_joined = tf_components(arena, g);
    for (k = 0; k < nn; k++) m[k] = (uint8_t)(g->state[k] != CLOSEUP_NODE_NONE);
    st->holes_after = tf_enclosed(arena, m, cut, g->ni, g->nj, 0.0, 0);
}

static int tf_grid_copy(const CloseupGrid *g, CloseupGrid *t)
{
    const size_t nn = g->ni * g->nj;
    memset(t, 0, sizeof *t);
    if (CloseupGrid_alloc(t, g->u0, g->u0 + g->h * ((double)g->ni - 1.0), g->v0, g->v0 + g->h * ((double)g->nj - 1.0), g->h) != 0)
        return -1;
    if (t->ni != g->ni || t->nj != g->nj) { CloseupGrid_free(t); return -1; }
    memcpy(t->pos, g->pos, nn * 3 * sizeof *t->pos);
    memcpy(t->nrm, g->nrm, nn * 3 * sizeof *t->nrm);
    memcpy(t->chart, g->chart, nn * sizeof *t->chart);
    memcpy(t->component, g->component, nn * sizeof *t->component);
    memcpy(t->state, g->state, nn);
    return 0;
}

/* TrailFill_run without the first look at the steps of the measured sheet.  only (nullable, [nn]): the nodes of steps that are
 * released, the others stay measured.  through (nullable, [nn]): nothing but that first look; all steps are released, and
 * through is 1 on their nodes beside a cut made through them.  st->wall_nodes is then the nodes of all steps, and g is of no
 * further use. */
static int tf_run(Arena_T arena, CloseupGrid *g, const double *uv_nodes, const char *raw, const char *sheets,
                  const TrailFillOpts *o, uint8_t *kind, uint8_t *cut_out, TrailFillCuts *cuts, TrailFillStats *st,
                  TrailFillTrace *trace, const uint8_t *only, uint8_t *through)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const double t0 = ves_clock_sec();
    const int cutting = o->cuts && o->evidence && sheets != NULL;
    TrailFillStats s0, again;
    TrailFillCuts list;
    TfSystem s;
    TfLines L;
    uint8_t *solve = NULL, *use = NULL, *cut = NULL, *seen = NULL;
    int32_t *owner = NULL;
    float *frame = NULL, *along = NULL, *jump = NULL, *up = NULL, *dn = NULL, *wall = NULL, *wall_pos = NULL;
    int32_t *wall_node = NULL;
    double t1 = 0.0, apart = 0.0;
    size_t k = 0, n = 0, walls = 0;
    int rc = -1, pass = 0;
    memset(&list, 0, sizeof list);
    if (st == NULL) st = &s0;
    memset(st, 0, sizeof *st); memset(&s, 0, sizeof s); memset(&L, 0, sizeof L); memset(&again, 0, sizeof again);
    if (cut_out != NULL) memset(cut_out, 0, nn);
    if (through != NULL) memset(through, 0, nn);
    if (!(o->reach_vox > 0.0) || !(o->line_vox >= 1.0) || !(o->line_vox < 64.0) || !(o->weld_vox > 0.0) || !(o->tension_nodes >= 0.0)) return -1;
    if (kind != NULL)
        for (k = 0; k < nn; k++) kind[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA ? TRAILFILL_MEASURED : TRAILFILL_NONE);
    if (trace != NULL) {
        float *out[6];
        int a = 0;
        if (trace->own_mesh != NULL) for (k=0; k<nn; k++) trace->own_mesh[k] = NAN;
        if (trace->material != NULL) for (k=0; k<nn; k++) trace->material[k] = NAN;
        if (trace->along != NULL) for (k=0; k<nn; k++) trace->along[k] = NAN;
        out[0] = trace->up; out[1] = trace->dn; out[2] = trace->target; out[3] = trace->offset; out[4] = trace->face; out[5] = trace->clear;
        for (a = 0; a < 6; a++)
            for (k = 0; out[a] != NULL && k < nn; k++) out[a][k] = NAN;
        for (k = 0; trace->normal != NULL && k < nn * 3; k++) trace->normal[k] = NAN;
    }
    if (g->ni < TF_MIN_SIDE || g->nj < TF_MIN_SIDE) return 0;
    solve = (uint8_t *)ARENA_ALLOC(arena, nn);
    use = (uint8_t *)ARENA_ALLOC(arena, nn);
    cut = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    owner = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *owner);
    for (k = 0; k < nn; k++) owner[k] = -1;
    frame = (float *)ARENA_ALLOC(arena, nn * 6 * sizeof *frame);
    along = (float *)ARENA_ALLOC(arena, nn * sizeof *along); seen = (uint8_t *)ARENA_ALLOC(arena, nn);
    jump = (float *)ARENA_ALLOC(arena, nn * sizeof *jump);
    up = (float *)ARENA_ALLOC(arena, nn * sizeof *up); dn = (float *)ARENA_ALLOC(arena, nn * sizeof *dn);
    if (cutting && o->walls) {                                              /* what only climbs between two layers is no measured sheet */
        wall = (float *)ARENA_ALLOC(arena, nn * sizeof *wall);
        if (tf_walls(arena, g, sheets, wall, &st->walls) != 0) goto done;
        for (k = 0; only != NULL && k < nn; k++)
            if (!only[k]) wall[k] = 0.0f;
        for (k = 0; k < nn; k++) walls += wall[k] > 0.0f && g->state[k] == CLOSEUP_NODE_DATA;
        wall_node = (int32_t *)ARENA_ALLOC(arena, (walls + 1) * sizeof *wall_node);
        wall_pos = (float *)ARENA_ALLOC(arena, (walls + 1) * 3 * sizeof *wall_pos);
        for (k = 0, walls = 0; k < nn; k++) {
            if (!(wall[k] > 0.0f) || g->state[k] != CLOSEUP_NODE_DATA) continue;
            wall_node[walls] = (int32_t)k;
            memcpy(&wall_pos[walls++ * 3], &g->pos[k * 3], 3 * sizeof *wall_pos);
            g->state[k] = CLOSEUP_NODE_FILL;
        }
        if (through != NULL) st->wall_nodes = walls;
    }
    if (through != NULL && walls == 0) { rc = 0; goto done; }
    for (pass = 0;; pass++) {                                               /* solve, look, cut, until nothing crosses the layers */
        const Arena_Mark at = Arena_save(arena);
        int made = 0;
        n = tf_domain(arena, g, o->reach_vox, cut, solve, pass == 0 ? st : &again);
        if (pass == 0) {
            st->solved = n;
            for (k = 0; k < nn; k++) st->loose += g->state[k] == CLOSEUP_NODE_FILL && !solve[k];
        }
        if (n == 0) {                                                       /* islands of guesses alone: they leave */
            if (walls > 0) st->wall_back += tf_walls_back(g, cut, wall_node, wall_pos, &walls);
            st->measured += st->wall_back; st->extrapolated -= st->wall_back; st->solved -= st->wall_back;
            st->passes = pass;
            for (k = 0; k < nn; k++) {
                if (kind != NULL) kind[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA ? TRAILFILL_MEASURED : TRAILFILL_NONE);
                if (g->state[k] != CLOSEUP_NODE_FILL) continue;
                g->state[k] = CLOSEUP_NODE_NONE;
                g->pos[k * 3] = g->pos[k * 3 + 1] = g->pos[k * 3 + 2] = NAN;
                g->chart[k] = -1;
                g->component[k] = -1;
            }
            rc = 0;
            goto done;
        }
        for (k = 0; k < nn; k++) {
            use[k] = (uint8_t)(solve[k] || g->state[k] == CLOSEUP_NODE_DATA);
            if (kind != NULL) kind[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA ? TRAILFILL_MEASURED : TRAILFILL_NONE);
        }
        if (tf_solve(arena, g, uv_nodes, raw, sheets, o, solve, use, n, &s, &L, frame, up, dn, jump, kind, st, trace) != 0) goto done;
        if (!cutting) break;
        t1 = ves_clock_sec();
        apart = TRAILFILL_CUT_APART * st->layer;
        if (!(apart > 0.0)) break;                                          /* no layers seen: nothing to judge by */
        if (tf_along(arena, g, sheets, use, &s, frame, jump, apart, along, seen) != 0) goto done;
        st->layer_seconds += ves_clock_sec() - t1;
        for (k = 0; k < nn; k++) {                                          /* a wall, or a cut of the round before, is a place to look at, however gentle the fill is there */
            const double w = fmax(walls > 0 ? (double)wall[k] : 0.0, o->cut_before != NULL && o->cut_before[k] ? 0.9 : 0.0);
            if (!(w > 0.0) || !solve[k] || tf_cut_near(cut, g->ni, g->nj, k, TRAILFILL_WALL_KEEP)) continue;
            along[k] = (float)fmin(seen[k] ? (double)along[k] : 1.0, 0.45 - w);
            seen[k] = 1;
        }
        for (k = 0, st->crossing = 0, st->judged = 0; k < nn; k++) {
            st->judged += solve[k] && seen[k];
            st->crossing += solve[k] && seen[k] && (double)along[k] < TRAILFILL_ACROSS_EDGE;
        }
        if (pass == 0) st->crossing_first = st->crossing;
        if (trace != NULL && trace->along != NULL)
            for (k = 0; k < nn; k++) trace->along[k] = solve[k] && seen[k] ? along[k] : NAN;
        if (pass == TRAILFILL_CUT_PASSES) { st->unsettled = 1; break; }
        made = tf_cut(arena, g, solve, use, frame, &L, up, dn, along, seen, pass, st->layer, walls > 0 ? wall : NULL, cut, owner, &list);
        if (made < 0) { fprintf(stderr, "ERROR: trail fill: no memory for the cuts\n"); goto done; }
        if (through != NULL) {                                              /* which steps are cut: that was the question */
            for (k = 0; k < nn; k++) seen[k] = (uint8_t)(cut[k] && owner[k] >= 0 && list.v[owner[k]].measured > 0);
            for (k = 0; k < walls; k++) through[wall_node[k]] = (uint8_t)tf_cut_near(seen, g->ni, g->nj, (size_t)wall_node[k], TRAILFILL_WALL_KEEP);
            rc = 0;
            goto done;
        }
        if (made == 0) {                                                    /* walls that are one sheet after all: solved again with them */
            const size_t back = walls > 0 ? tf_walls_back(g, cut, wall_node, wall_pos, &walls) : 0;
            st->wall_back += back;
            if (back == 0) break;
            for (k = 0; k < nn; k++) wall[k] = 0.0f;
        }
        Sparse_factor_free(&s.factor);
        Arena_restore(arena, at);
    }
    st->passes = pass + 1;
    for (k = 0; k < nn; k++)
        if (owner[k] >= 0 && cut[k]) list.v[owner[k]].took++;
    if (o->heal && list.n > 0) st->healed = tf_heal(arena, g, st->layer, o->weld_vox, cut, solve, use);
    if (walls > 0) {                                                        /* a wall whose cut was closed again */
        st->wall_back += tf_walls_back(g, cut, wall_node, wall_pos, &walls);
        for (k = 0; k < nn; k++) {
            if (g->state[k] != CLOSEUP_NODE_DATA || !solve[k]) continue;
            solve[k] = 0; use[k] = 1;
            if (kind != NULL) kind[k] = TRAILFILL_MEASURED;
        }
        st->wall_nodes = walls;
    }
    st->measured += st->wall_back; st->extrapolated -= st->wall_back; st->solved -= st->wall_back;
    for (k = 0; k < nn; k++) {
        if (owner[k] >= 0 && cut[k]) list.v[owner[k]].open++;
        if (kind != NULL && solve[k] && kind[k] == TRAILFILL_NONE) kind[k] = TRAILFILL_PLATE;
        st->cut_nodes += cut[k];
        if (cut_out != NULL) cut_out[k] = cut[k];
        if (kind != NULL && !use[k]) kind[k] = TRAILFILL_NONE;
    }
    for (k = 0; k < list.n; k++) {                                          /* every cut, and what the last solution left closed */
        const TrailFillCut *c = &list.v[k];
        st->cuts += c->made && c->open > 0;
        st->cuts_closed += c->made && c->open == 0;
        if (cuts != NULL && (c->made || c->pass == pass) && tf_cuts_add(cuts, c) != 0) goto done;
    }
    tf_keep(arena, g, solve, use, cut, &L, st);
    rc = 0;
done:
    TrailFillCuts_free(&list);
    Sparse_factor_free(&s.factor);
    st->seconds = ves_clock_sec() - t0;
    Arena_restore(arena, mark);
    return rc;
}

int TrailFill_run(Arena_T arena, CloseupGrid *g, const double *uv_nodes, const char *raw, const char *sheets,
                  const TrailFillOpts *o, uint8_t *kind, uint8_t *cut_out, TrailFillCuts *cuts, TrailFillStats *st,
                  TrailFillTrace *trace)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const double t0 = ves_clock_sec();
    TrailFillOpts then = *o;
    TrailFillStats look, s0;
    CloseupGrid copy;
    uint8_t *through = NULL;
    size_t k = 0, n = 0;
    int rc = 0;
    if (st == NULL) st = &s0;
    if (!o->cuts || !o->evidence || !o->walls || sheets == NULL)
        return tf_run(arena, g, uv_nodes, raw, sheets, o, kind, cut_out, cuts, st, trace, NULL, NULL);
    if (tf_grid_copy(g, &copy) != 0) return -1;
    through = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    rc = tf_run(arena, &copy, uv_nodes, raw, sheets, o, NULL, NULL, NULL, &look, NULL, NULL, through);
    CloseupGrid_free(&copy);
    for (k = 0; k < nn; k++) n += through[k];
    then.walls = n > 0;                                                     /* where nothing is cut through it, the measured sheet takes part as it is */
    if (rc == 0) rc = tf_run(arena, g, uv_nodes, raw, sheets, &then, kind, cut_out, cuts, st, trace, through, NULL);
    st->walls = look.walls;
    st->wall_back = look.wall_nodes - st->wall_nodes;
    st->seconds = ves_clock_sec() - t0;
    Arena_restore(arena, mark);
    return rc;
}

/* ------------------------------------------------------------- a known answer on a real chart */

static uint32_t tf_random(uint32_t *s)
{
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
    return *s;
}

size_t TrailFill_banks(const CloseupGrid *g, const uint8_t *cut, uint8_t *bank)
{
    const long ni = (long)g->ni, nj = (long)g->nj;
    size_t n = 0;
    long i = 0, j = 0, a = 0, b = 0;
    for (j = 0; j < nj; j++)
        for (i = 0; i < ni; i++) {
            const size_t k = (size_t)j * g->ni + (size_t)i;
            bank[k] = 0;
            if (g->state[k] == CLOSEUP_NODE_NONE) continue;
            for (b = -1; b <= 1; b++)
                for (a = -1; a <= 1; a++)
                    if (i + a >= 0 && j + b >= 0 && i + a < ni && j + b < nj && cut[(size_t)(j + b) * g->ni + (size_t)(i + a)]) bank[k] = 1;
            n += bank[k];
        }
    return n;
}

int TrailFill_known_answer(Arena_T arena, const CloseupGrid *g, const char *raw, const char *sheets,
                           const TrailFillOpts *o, uint32_t seed, double share, TrailFillCheck *out, CloseupGrid *solved,
                           TrailFillTrace *trace)
{
    enum { MOVES = 400 };
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = g->ni * g->nj;
    const long ni = (long)g->ni, nj = (long)g->nj;
    uint8_t *solve = NULL, *hidden = NULL, *data = NULL, *cut = NULL;
    int64_t *d2 = NULL;
    float *v[TRAILFILL_BINS];
    TrailFillStats st;
    CloseupGrid t;
    TrailFillOpts opts = *o;
    float *hide = NULL;
    size_t k = 0, n = 0;
    uint32_t rng = seed ? seed : 1u;
    int rc = -1, found = 0, move = 0, q = 0;
    memset(out, 0, sizeof *out);
    memset(&st, 0, sizeof st);
    if (tf_grid_copy(g, &t) != 0) return -1;
    if (ni < TF_MIN_SIDE || nj < TF_MIN_SIDE) { rc = 1; goto done; }
    solve = (uint8_t *)ARENA_ALLOC(arena, nn); hidden = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    n = tf_domain(arena, g, o->reach_vox, NULL, solve, &st);
    for (move = 0; n > 0 && move < MOVES && !found; move++) {
        const long di = (long)(tf_random(&rng) % (uint32_t)(2 * ni)) - ni, dj = (long)(tf_random(&rng) % (uint32_t)(2 * nj)) - nj;
        size_t hit = 0;
        for (k = 0; k < nn; k++) {
            const long i = (long)k % ni + di, j = (long)k / ni + dj;
            if (solve[k] && i >= 0 && j >= 0 && i < ni && j < nj) hit += g->state[j * ni + i] == CLOSEUP_NODE_DATA;
        }
        if ((double)hit < share * (double)n) continue;
        found = 1;
        for (k = 0; k < nn; k++) {
            const long i = (long)k % ni + di, j = (long)k / ni + dj;
            if (solve[k] && i >= 0 && j >= 0 && i < ni && j < nj && g->state[j * ni + i] == CLOSEUP_NODE_DATA) hidden[j * ni + i] = 1;
        }
    }
    if (!found) { rc = 1; goto done; }
    data = (uint8_t *)ARENA_ALLOC(arena, nn); cut = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    for (k = 0; k < nn; k++) {
        if (hidden[k]) { t.state[k] = CLOSEUP_NODE_NONE; t.chart[k] = -1; t.component[k] = -1; t.pos[k * 3] = t.pos[k * 3 + 1] = t.pos[k * 3 + 2] = NAN; }
        data[k] = (uint8_t)(t.state[k] == CLOSEUP_NODE_DATA);
    }
    d2 = (int64_t *)ARENA_ALLOC(arena, nn * sizeof *d2);
    tf_distance2(arena, data, g->ni, g->nj, d2);
    hide = (float *)ARENA_ALLOC(arena, nn * 3 * sizeof *hide);
    for (k = 0; k < nn * 3; k++) hide[k] = hidden[k / 3] ? g->pos[k] : NAN;
    opts.hide = o->show_hidden ? NULL : hide;
    opts.walls = 0;                                                         /* what is solved is the hidden sheet and nothing else */
    if (TrailFill_run(arena, &t, NULL, raw, sheets, &opts, NULL, cut, NULL, &st, trace) != 0) goto done;
    for (q = 0; q < TRAILFILL_BINS; q++) v[q] = (float *)ARENA_ALLOC(arena, (nn + 1) * sizeof *v[q]);
    for (k = 0; k < nn; k++) {
        double e = 0.0, reach = 0.0;
        int a = 0;
        out->hidden += hidden[k];
        out->cut += hidden[k] && cut[k];
        if (!hidden[k] || t.state[k] != CLOSEUP_NODE_FILL) continue;
        for (a = 0; a < 3; a++) e += ((double)t.pos[k * 3 + (size_t)a] - (double)g->pos[k * 3 + (size_t)a]) * (double)g->nrm[k * 3 + (size_t)a];
        reach = g->h * sqrt((double)d2[k]);
        for (q = 0; q < TRAILFILL_BINS - 1 && reach >= TrailFill_bin_vox[q + 1]; q++) {}
        v[q][out->n[q]++] = (float)fabs(e);
        if (fabs(e) > 5.0) out->over5[q] += 1.0;
    }
    for (q = 0; q < TRAILFILL_BINS; q++) {
        if (out->n[q] == 0) continue;
        out->over5[q] /= (double)out->n[q];
        out->p50[q] = tf_quantile(v[q], out->n[q], 0.5);
        out->p90[q] = tf_quantile(v[q], out->n[q], 0.9);
    }
    if (solved != NULL) { *solved = t; memset(&t, 0, sizeof t); }
    out->face = st.face; out->face_seconds = st.face_seconds;
    rc = 0;
done:
    CloseupGrid_free(&t);
    Arena_restore(arena, mark);
    return rc;
}

/* ------------------------------------------------------------- a surface that lies over itself */

void TrailFillTwices_free(TrailFillTwices *c)
{
    if (c == NULL) return;
    free(c->v);
    memset(c, 0, sizeof *c);
}

static int tf_twice_cmp(const void *a, const void *b)
{
    const TrailFillTwice *x = (const TrailFillTwice *)a, *y = (const TrailFillTwice *)b;
    if (x->nodes != y->nodes) return x->nodes < y->nodes ? 1 : -1;
    return (x->node > y->node) - (x->node < y->node);
}

/* The nearest other part of the surface over or under node k, the same way round: its cell, or -1. */
static int32_t tf_twice_at(const CloseupGrid *g, const KDTree_T kd, const int32_t *cell, size_t ci, size_t k, float *height, float *away)
{
    const float *p = &g->pos[k * 3], *n = &g->nrm[k * 3];
    double best = TRAILFILL_TWICE_FAR;
    int32_t found = -1;
    int step = 0, side = 0, a = 0;
    for (step = 0; TRAILFILL_TWICE_NEAR + TRAILFILL_TWICE_STEP * step < TRAILFILL_TWICE_FAR; step++)
        for (side = -1; side <= 1; side += 2) {
            const double h = side * (TRAILFILL_TWICE_NEAR + TRAILFILL_TWICE_STEP * step);
            float at[3], d2 = 0.0f;
            size_t hit = 0, m = 0;
            double up = 0.0, turn = 0.0, chart = 0.0;
            for (a = 0; a < 3; a++) at[a] = (float)((double)p[a] + h * n[a]);
            hit = KDTree_nearest_bounded(kd, at, 9.0f, &d2);
            if (hit == (size_t)-1) continue;
            m = 2 * ((size_t)cell[hit] / ci) * g->ni + 2 * ((size_t)cell[hit] % ci);
            for (a = 0; a < 3; a++) {
                up += ((double)g->pos[m * 3 + (size_t)a] - p[a]) * n[a];
                turn += (double)g->nrm[m * 3 + (size_t)a] * n[a];
            }
            up = fabs(up);
            chart = g->h * hypot((double)(m % g->ni) - (double)(k % g->ni), (double)(m / g->ni) - (double)(k / g->ni));
            if (up < TRAILFILL_TWICE_NEAR - 1.0 || !(up < best) || turn < 0.5) continue;
            if (chart <= TRAILFILL_TWICE_CLIMB * up + TRAILFILL_TWICE_SLACK_PX || chart >= TRAILFILL_TWICE_CHART_PX) continue;
            best = up; found = cell[hit]; *height = (float)up; *away = (float)chart;
        }
    return found;
}

int TrailFill_twice(Arena_T arena, const CloseupGrid *g, TrailFillTwices *out)
{
    const Arena_Mark mark = Arena_save(arena);
    const size_t ci = (g->ni + 1) / 2, nn = ci * ((g->nj + 1) / 2);         /* every second node either way: a cell */
    float *pts = (float *)ARENA_ALLOC(arena, nn * 3 * sizeof *pts), *height = (float *)ARENA_ALLOC(arena, nn * sizeof *height);
    float *away = (float *)ARENA_ALLOC(arena, nn * sizeof *away), *v = NULL;
    int32_t *cell = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *cell), *other = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *other);
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *label), *partner = NULL, *member = NULL, *vote = NULL;
    uint8_t *m = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    int64_t *d = (int64_t *)ARENA_ALLOC(arena, nn * sizeof *d), u = 0;
    size_t *first = NULL, k = 0, n = 0, places = 0, p = 0;
    KDTree_T kd = NULL;
    int rc = -1;
    TrailFillTwices_free(out);
    for (k = 0; k < nn; k++) {
        const size_t at = 2 * (k / ci) * g->ni + 2 * (k % ci);
        other[k] = -1; height[k] = away[k] = 0.0f;
        if (g->state[at] == CLOSEUP_NODE_NONE || !isfinite(g->pos[at * 3])) continue;
        memcpy(&pts[n * 3], &g->pos[at * 3], 3 * sizeof *pts);
        cell[n++] = (int32_t)k;
    }
    if (n < 2) { Arena_restore(arena, mark); return 0; }
    kd = KDTree_new(arena, pts, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (u = 0; u < (int64_t)n; u++) {
        const size_t c = (size_t)cell[u];
        other[c] = tf_twice_at(g, kd, cell, ci, 2 * (c / ci) * g->ni + 2 * (c % ci), &height[c], &away[c]);
    }
    for (k = 0; k < nn; k++) { m[k] = (uint8_t)(other[k] >= 0); out->nodes += 4 * (size_t)m[k]; }
    tf_distance2(arena, m, ci, nn / ci, d);
    for (k = 0; k < nn; k++) m[k] = (uint8_t)(d[k] <= TF_TWICE_JOIN * TF_TWICE_JOIN);
    places = tf_label(arena, m, ci, nn / ci, 0, label);
    first = (size_t *)ARENA_CALLOC(arena, places + 2, sizeof *first);
    partner = (int32_t *)ARENA_ALLOC(arena, (places + 1) * sizeof *partner); vote = (int32_t *)ARENA_CALLOC(arena, places + 1, sizeof *vote);
    member = (int32_t *)ARENA_ALLOC(arena, (n + 1) * sizeof *member); v = (float *)ARENA_ALLOC(arena, (n + 1) * sizeof *v);
    for (k = 0; k < nn; k++)
        if (other[k] >= 0) first[label[k] + 2]++;
    for (p = 2; p < places + 2; p++) first[p] += first[p - 1];
    for (k = 0; k < nn; k++)
        if (other[k] >= 0) member[first[label[k] + 1]++] = (int32_t)k;
    for (p = 0; p < places; p++) {                          /* the place that most of its partners are in */
        size_t q = 0;
        partner[p] = -1;
        for (q = first[p]; q < first[p + 1]; q++) {
            const int32_t to = label[other[member[q]]];
            if (to >= 0 && ++vote[to] > (partner[p] >= 0 ? vote[partner[p]] : 0)) partner[p] = to;
        }
        for (q = first[p]; q < first[p + 1]; q++)
            if (label[other[member[q]]] >= 0) vote[label[other[member[q]]]] = 0;
    }
    for (p = 0; p < places; p++) {
        const size_t size = first[p + 1] - first[p];
        double ci0 = 0.0, cj0 = 0.0, near2 = 1e30;
        TrailFillTwice t;
        size_t q = 0;
        if ((double)size * 4.0 * g->h * g->h < TRAILFILL_TWICE_AREA_PX2) continue;
        if (partner[p] >= 0 && (size_t)partner[p] != p && partner[partner[p]] == (int32_t)p) {      /* its other layer has it */
            const size_t with = first[partner[p] + 1] - first[partner[p]];
            if (with > size || (with == size && (size_t)partner[p] < p)) continue;
        }
        memset(&t, 0, sizeof t);
        for (q = first[p]; q < first[p + 1]; q++) { ci0 += (double)((size_t)member[q] % ci); cj0 += (double)((size_t)member[q] / ci); }
        ci0 /= (double)size; cj0 /= (double)size;
        for (q = first[p]; q < first[p + 1]; q++) {
            const size_t c = (size_t)member[q], o = (size_t)other[c];
            const size_t a = 2 * (c / ci) * g->ni + 2 * (c % ci), b = 2 * (o / ci) * g->ni + 2 * (o % ci);
            const double x = (double)(c % ci) - ci0, y = (double)(c / ci) - cj0;
            t.measured += 4 * (size_t)(g->state[a] == CLOSEUP_NODE_DATA && g->state[b] == CLOSEUP_NODE_DATA);
            if (x * x + y * y < near2) { near2 = x * x + y * y; t.node = (int32_t)a; t.other = (int32_t)b; }
            v[q - first[p]] = height[c];
        }
        t.nodes = 4 * size;
        t.height = tf_quantile(v, size, 0.5);
        for (q = first[p]; q < first[p + 1]; q++) v[q - first[p]] = away[member[q]];
        t.away = tf_quantile(v, size, 0.5);
        if (out->n == out->cap) {
            const size_t cap = out->cap ? 2 * out->cap : 16;
            TrailFillTwice *w = (TrailFillTwice *)realloc(out->v, cap * sizeof *w);
            if (w == NULL) goto done;
            out->v = w; out->cap = cap;
        }
        out->v[out->n++] = t;
    }
    if (out->n > 1) qsort(out->v, out->n, sizeof *out->v, tf_twice_cmp);
    rc = 0;
done:
    Arena_restore(arena, mark);
    return rc;
}

/* ------------------------------------------------------------- selftest */

#define TF_CHECK(cond, what) \
    do { if (!(cond)) { fprintf(stderr, "FAIL closeup_trailfill: %s (%s:%d)\n", (what), __FILE__, __LINE__); fails++; } } while (0)

enum { TT_SIDE = 109, TT_SPACING = 14, TT_PAPYRUS = 6 };

/* The height of sheet m over (y, x): a smooth stack with a bump over the middle of the closed hole that no edge shows. */
static double tt_height(int m, double y, double x)
{
    const double dy = y - 104.0, dx = x - 96.0;
    return 62.0 + TT_SPACING * m + 4.0 * sin(y / 40.0) + 3.0 * cos(x / 33.0) + 12.0 * exp(-(dy * dy + dx * dx) / (2.0 * 24.0 * 24.0));
}

static double tt_grey(double z, double y, double x)
{
    double best = 0.0;
    int m = 0;
    for (m = -5; m <= 5; m++) {                         /* papyrus lies just above the surface that the meshes follow */
        const double a = z - tt_height(m, y, x);
        const double in = 0.5 * (tanh(a / 0.7) - tanh((a - TT_PAPYRUS) / 0.7));
        if (in > best) best = in;
    }
    return 40.0 + 80.0 * best;
}

static int tt_write(const char *path, const void *v, size_t n)
{
    FILE *f = NULL;
    size_t put = 0;
    ves_ensure_parent_dir(path);
    f = fopen(path, "wb");
    if (f == NULL) return -1;
    put = fwrite(v, 1, n, f);
    return fclose(f) == 0 && put == n ? 0 : -1;
}

/* The stack as a raw zarr of 128 x 256 x 256 voxels and as per-cube meshes of the sheets -3 .. 3. */
static int tt_files(const char *dir)
{
    static const char meta[] = "{\"chunks\": [128, 128, 128], \"compressor\": null, \"dtype\": \"|u1\", \"fill_value\": 0, "
                               "\"filters\": null, \"order\": \"C\", \"shape\": [128, 256, 256], \"zarr_format\": 2}";
    enum { STEP = 4, SIDE = TF_CUBE / STEP + 2, SHEETS = 7 };
    uint8_t *v = (uint8_t *)malloc((size_t)TF_CUBE * TF_CUBE * TF_CUBE);
    float *p = (float *)malloc((size_t)SHEETS * SIDE * SIDE * 3 * sizeof *p);
    int32_t *f = (int32_t *)malloc((size_t)SHEETS * (SIDE - 1) * (SIDE - 1) * 6 * sizeof *f);
    char path[1024];
    int cy = 0, cx = 0, rc = -1;
    if (v == NULL || p == NULL || f == NULL) goto done;
    snprintf(path, sizeof path, "%s/raw/0/.zarray", dir);
    if (tt_write(path, meta, sizeof meta - 1) != 0) goto done;
    for (cy = 0; cy < 2; cy++)
        for (cx = 0; cx < 2; cx++) {
            char name[64];
            int64_t q = 0;
            size_t nv = 0, nf = 0;
            int m = 0, i = 0, j = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (q = 0; q < (int64_t)TF_CUBE * TF_CUBE * TF_CUBE; q++) {
                const double z = (double)(q / (TF_CUBE * TF_CUBE)), y = (double)(cy * TF_CUBE + (q / TF_CUBE) % TF_CUBE);
                v[q] = (uint8_t)(tt_grey(z, y, (double)(cx * TF_CUBE + q % TF_CUBE)) + 0.5);
            }
            snprintf(path, sizeof path, "%s/raw/0/0/%d/%d", dir, cy, cx);
            if (tt_write(path, v, (size_t)TF_CUBE * TF_CUBE * TF_CUBE) != 0) goto done;
            for (m = -3; m <= 3; m++) {
                const int32_t base = (int32_t)nv;
                for (j = 0; j < SIDE; j++)
                    for (i = 0; i < SIDE; i++) {
                        const double y = cy * TF_CUBE + STEP * j - 1.0, x = cx * TF_CUBE + STEP * i - 1.0;
                        p[nv * 3] = (float)tt_height(m, y, x); p[nv * 3 + 1] = (float)y; p[nv * 3 + 2] = (float)x;
                        nv++;
                    }
                for (j = 0; j + 1 < SIDE; j++)
                    for (i = 0; i + 1 < SIDE; i++) {
                        const int32_t a = base + j * SIDE + i, b = a + 1, c = a + SIDE, d = c + 1;
                        f[nf * 3] = a; f[nf * 3 + 1] = b; f[nf * 3 + 2] = d; nf++;
                        f[nf * 3] = a; f[nf * 3 + 1] = d; f[nf * 3 + 2] = c; nf++;
                    }
            }
            snprintf(name, sizeof name, "z%05d_y%05d_x%05d", 0, cy * TF_CUBE, cx * TF_CUBE);
            snprintf(path, sizeof path, "%s/mesh/%s/%s_step12_final/%s_step12_final_all.vmesh", dir, name, name, name);
            ves_ensure_parent_dir(path);
            if (MeshBin_write(path, p, nv, f, nf, NULL) != 0) goto done;
        }
    rc = 0;
done:
    free(v); free(p); free(f);
    return rc;
}

/* A chart on sheet 0 with a closed hole over the bump, an open trail and, in both, old extrapolation 12 vox off. */
static int tt_chart(CloseupGrid *g)
{
    size_t i = 0, j = 0;
    memset(g, 0, sizeof *g);
    if (CloseupGrid_alloc(g, 20.0, 20.0 + 2.0 * (TT_SIDE - 1), 20.0, 20.0 + 2.0 * (TT_SIDE - 1), 2.0) != 0) return -1;
    for (j = 0; j < g->nj; j++)
        for (i = 0; i < g->ni; i++) {
            const size_t k = j * g->ni + i;
            const double y = 20.0 + 2.0 * (double)j, x = 20.0 + 2.0 * (double)i, r = hypot(y - 104.0, x - 96.0);
            const double trail = fabs(x - (190.0 + 14.0 * sin(y / 25.0)));
            const int gap = r < 44.0 || (trail < 16.0 && y > 60.0);
            const int guess = gap && (r < 44.0 ? r > 30.0 : trail > 10.0);
            g->pos[k * 3] = (float)(tt_height(0, y, x) + (guess ? 12.0 : 0.0));
            g->pos[k * 3 + 1] = (float)y; g->pos[k * 3 + 2] = (float)x;
            g->nrm[k * 3] = 1.0f; g->nrm[k * 3 + 1] = g->nrm[k * 3 + 2] = 0.0f;
            g->state[k] = (uint8_t)(!gap ? CLOSEUP_NODE_DATA : (guess ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_NONE));
            g->chart[k] = gap ? -1 : 7;
            g->component[k] = gap && !guess ? -1 : 0;
            if (gap && !guess) g->pos[k * 3] = g->pos[k * 3 + 1] = g->pos[k * 3 + 2] = NAN;
        }
    return 0;
}

/* The worst and the 99th percentile distance of the solved nodes from sheet 0, vox. */
static double tt_error(const CloseupGrid *g, float *v, double *p99)
{
    size_t k = 0, n = 0;
    for (k = 0; k < g->ni * g->nj; k++) {
        const double y = (double)g->pos[k * 3 + 1], x = (double)g->pos[k * 3 + 2];
        if (g->state[k] != CLOSEUP_NODE_FILL) continue;
        v[n++] = (float)fabs((double)g->pos[k * 3] - tt_height(0, y, x));
    }
    *p99 = tf_quantile(v, n, 0.99);
    return n > 0 ? (double)v[n - 1] : 1e9;
}

/* A measured chart that follows sheet 0 of the stack and its layers, bump included, but for a step of `top` vox that climbs over
 * `wide` nodes from node 50 on, whole in the rows from..to and down to nothing `fade` rows off these; `aside` moves the far side on along the sheet, `turned` swaps rows and columns.  The number of walls; *marked: their nodes; *astray: those of them outside
 * the climb. */
static size_t tt_wall_case(Arena_T arena, const char *mesh, double top, int wide, double from, double to, double fade, double aside, int turned, size_t *marked, size_t *astray)
{
    enum { NI = 101, NJ = 101 };
    const Arena_Mark mark = Arena_save(arena);
    float *wall = (float *)ARENA_ALLOC(arena, (size_t)NI * NJ * sizeof *wall);
    CloseupGrid g;
    size_t k = 0, found = 0;
    memset(&g, 0, sizeof g);
    *marked = *astray = 0;
    if (CloseupGrid_alloc(&g, 0.0, 2.0 * (NI - 1), 0.0, 2.0 * (NJ - 1), 2.0) != 0) return 999;
    for (k = 0; k < g.ni * g.nj; k++) {
        const size_t i = turned ? k / g.ni : k % g.ni, j = turned ? k % g.ni : k / g.ni;
        const double off = fmax(fmax(from - (double)j, (double)j - to), 0.0) / fade;
        const double s = fmin(fmax(((double)i - 50.0) / wide, 0.0), 1.0) * fmax(1.0 - off, 0.0), a = 12.0 + 2.0 * (double)i + aside * s, b = 12.0 + 2.0 * (double)j;
        const double y = turned ? a : b, x = turned ? b : a;
        const double dy = tt_height(0, y + 0.5, x) - tt_height(0, y - 0.5, x), dx = tt_height(0, y, x + 0.5) - tt_height(0, y, x - 0.5), len = sqrt(1.0 + dy * dy + dx * dx);
        g.pos[k * 3] = (float)(tt_height(0, y, x) + top * s);
        g.pos[k * 3 + 1] = (float)y; g.pos[k * 3 + 2] = (float)x;
        g.nrm[k * 3] = (float)(1.0 / len); g.nrm[k * 3 + 1] = (float)(-dy / len); g.nrm[k * 3 + 2] = (float)(-dx / len);
        g.state[k] = CLOSEUP_NODE_DATA;
    }
    if (tf_walls(arena, &g, mesh, wall, &found) != 0) found = 999;
    for (k = 0; k < g.ni * g.nj; k++) {
        const long i = (long)(turned ? k / g.ni : k % g.ni);
        const double j = (double)(turned ? k % g.ni : k / g.ni);
        if (!(wall[k] > 0.0f)) continue;
        ++*marked;
        *astray += i < 48 || i > 52 + wide || j < from - 0.7 * fade || j > to + 0.7 * fade;
    }
    CloseupGrid_free(&g);
    Arena_restore(arena, mark);
    return found;
}

static int tt_walls(Arena_T arena, const char *mesh)
{
    size_t n = 0, off = 0;
    int fails = 0;
    TF_CHECK(tt_wall_case(arena, mesh, 14.0, 4, 0.0, 200.0, 1.0, 0.0, 0, &n, &off) == 1 && off == 0 && n >= 3 * 101 && n <= 7 * 101, "a sheet that climbs a layer within 8 vox: a wall, and its climb alone");
    TF_CHECK(tt_wall_case(arena, mesh, 14.0, 4, 0.0, 200.0, 1.0, 0.0, 1, &n, &off) == 1 && off == 0 && n >= 3 * 101 && n <= 7 * 101, "the same along the other axis");
    TF_CHECK(tt_wall_case(arena, mesh, 14.0, 1, 0.0, 50.0, 50.0, 0.0, 0, &n, &off) == 1 && off == 0 && n > 100, "a step from one node to the next that ends in the sheet");
    TF_CHECK(tt_wall_case(arena, mesh, 14.0, 12, 0.0, 200.0, 1.0, 0.0, 0, &n, &off) == 1 && off == 0 && n >= 9 * 101, "a gentle climb to the next layer is one too");
    TF_CHECK(tt_wall_case(arena, mesh, 4.0, 2, 0.0, 200.0, 1.0, 0.0, 0, &n, &off) == 0 && n == 0, "a step under a sheet's thickness is none");
    TF_CHECK(tt_wall_case(arena, mesh, 0.0, 4, 0.0, 200.0, 1.0, 0.0, 0, &n, &off) == 0 && n == 0, "a sheet that goes over a bump with its layers has none");
    TF_CHECK(tt_wall_case(arena, mesh, 0.0, 4, 0.0, 200.0, 1.0, 40.0, 0, &n, &off) == 0 && n == 0, "a strip of one sheet squeezed on the chart is none");
    return fails;
}

static int tt_masks(void)
{
    enum { NI = 41, NJ = 33 };
    uint8_t m[NI * NJ], c[NI * NJ];
    int64_t d[NI * NJ];
    Arena_T arena = Arena_new_sized((size_t)1 << 20);
    uint32_t rng = 5u;
    int fails = 0, wrong = 0, open = 0, a = 0, b = 0, k = 0;
    for (k = 0; k < NI * NJ; k++) m[k] = (uint8_t)(tf_random(&rng) % 37u == 0u);
    tf_distance2(arena, m, NI, NJ, d);
    for (a = 0; a < NI * NJ; a++) {
        int64_t best = INT64_MAX;
        for (b = 0; b < NI * NJ; b++) {
            const int64_t x = a % NI - b % NI, y = a / NI - b / NI;
            if (m[b] && x * x + y * y < best) best = x * x + y * y;
        }
        wrong += best != d[a];
    }
    TF_CHECK(wrong == 0, "distances agree with the search over all pairs");
    memset(m, 0, sizeof m);
    tf_distance2(arena, m, NI, NJ, d);
    TF_CHECK(d[0] == INT64_MAX && d[NI * NJ - 1] == INT64_MAX, "an empty mask has no distance");
    for (k = 0; k < NI * NJ; k++) m[k] = (uint8_t)(k % NI < 15 || k % NI > 22);      /* two halves, 8 nodes between them */
    tf_closing(arena, m, NI, NJ, 5.0, c);
    for (k = NI * 10, open = 0; k < NI * 20; k++) open += !c[k];
    TF_CHECK(open == 0, "a gap narrower than the disk is closed");
    tf_closing(arena, m, NI, NJ, 3.0, c);
    for (k = NI * 10, open = 0; k < NI * 20; k++) open += !c[k];
    TF_CHECK(open == 0 || open > 60, "a gap wider than the disk stays open");
    Arena_dispose(&arena);
    return fails;
}

/* A gap from edge to edge of a chart whose left side is sheet 0 and whose right side is sheet 1: the fill is cut once along the
 * gap, and either side goes on along its own sheet. */
static int tt_two_sheets(Arena_T arena, const char *raw, const char *mesh, const TrailFillOpts *o0, uint8_t *kind, uint8_t *cut)
{
    enum { GAP0 = 40, GAP1 = 62 };
    TrailFillOpts o = *o0;
    TrailFillStats st;
    TrailFillCuts cuts;
    CloseupGrid g, before;
    size_t k = 0, off = 0, moved = 0, taken = 0, filled = 0, across = 0;
    double worst = 0.0;
    int fails = 0;
    memset(&g, 0, sizeof g); memset(&before, 0, sizeof before); memset(&cuts, 0, sizeof cuts);
    TF_CHECK(CloseupGrid_alloc(&g, 20.0, 20.0 + 2.0 * (TT_SIDE - 1), 20.0, 20.0 + 2.0 * (TT_SIDE - 1), 2.0) == 0, "a chart on two sheets");
    if (fails) return fails;
    for (k = 0; k < g.ni * g.nj; k++) {
        const size_t i = k % g.ni;
        const double y = 20.0 + 2.0 * (double)(k / g.ni), x = 20.0 + 2.0 * (double)i;
        const int gap = i >= GAP0 && i < GAP1;
        g.pos[k * 3] = gap ? NAN : (float)tt_height(i < GAP0 ? 0 : 1, y, x);
        g.pos[k * 3 + 1] = gap ? NAN : (float)y; g.pos[k * 3 + 2] = gap ? NAN : (float)x;
        g.nrm[k * 3] = 1.0f; g.nrm[k * 3 + 1] = g.nrm[k * 3 + 2] = 0.0f;
        g.state[k] = (uint8_t)(gap ? CLOSEUP_NODE_NONE : CLOSEUP_NODE_DATA);
        g.chart[k] = gap ? -1 : 7;
        g.component[k] = gap ? -1 : 0;
    }
    TF_CHECK(tf_grid_copy(&g, &before) == 0, "its copy");
    TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, &o, kind, cut, &cuts, &st, NULL) == 0, "the run");
    for (k = 0; k < g.ni * g.nj; k++) {
        const size_t i = k % g.ni;
        if (before.state[k] == CLOSEUP_NODE_DATA) { moved += memcmp(&before.pos[k * 3], &g.pos[k * 3], 3 * sizeof(float)) != 0; continue; }
        taken += cut[k];
        filled += g.state[k] == CLOSEUP_NODE_FILL;
        off += (g.state[k] == CLOSEUP_NODE_NONE) != (kind[k] == TRAILFILL_NONE) || (cut[k] && g.state[k] != CLOSEUP_NODE_NONE);
        if (g.state[k] == CLOSEUP_NODE_FILL) {
            const int right = g.component[k] == g.component[g.ni - 1];
            const double e = fabs((double)g.pos[k * 3] - tt_height(right, (double)g.pos[k * 3 + 1], (double)g.pos[k * 3 + 2]));
            worst = e > worst ? e : worst;
            across += i < GAP0 + 3 ? right : i >= GAP1 - 3 && !right;
        }
    }
    fprintf(stderr, "  trail fill: two sheets %d vox apart: %zu cuts, %zu of %zu nodes, %d solutions; %zu crossing nodes -> %zu; layers %.1f vox apart, "
            "sides %.1f; %zu sheets followed across arrive as the same one, %zu as another; worst %.2f vox off its own sheet\n",
            (int)TT_SPACING, st.cuts, taken, st.solved, st.passes, st.crossing_first, st.crossing, st.layer,
            cuts.n ? cuts.v[0].height : 0.0, cuts.n ? cuts.v[0].same : 0, cuts.n ? cuts.v[0].other : 0, worst);
    TF_CHECK(st.cuts == 1 && !st.unsettled && cuts.n >= 1 && cuts.v[0].made, "one cut");
    TF_CHECK(st.healed == 0 && st.cuts_closed == 0 && cuts.v[0].open == cuts.v[0].took && cuts.v[0].took > 0, "two layers: nothing of it is closed again");
    TF_CHECK(taken == st.cut_nodes && taken >= g.nj && taken < 6 * g.nj, "it is narrow and runs from edge to edge");
    TF_CHECK(moved == 0 && off == 0 && taken + filled == st.solved, "measured nodes stay, cut nodes leave, the others are filled");
    TF_CHECK(g.component[0] != g.component[g.ni - 1] && st.parts_joined == 0 && across == 0, "the sides are two parts");
    TF_CHECK(worst < 3.5, "either side follows its own sheet");
    TF_CHECK(fabs(st.layer - TT_SPACING) < 1.0 && fabs(cuts.v[0].height - TT_SPACING) < 2.0, "the layers' distance, and the sides'");
    TF_CHECK(cuts.v[0].other > 20 * cuts.v[0].same && cuts.v[0].other > g.nj, "sheets followed across arrive as other ones");
    {
        const size_t banks = TrailFill_banks(&g, cut, kind);
        size_t both = 0, astray = 0, seen = 0, lines = 0, j = 0;
        for (j = 0; j < g.nj; j++) {                                        /* a bank on either side of it, but at the rim, where the
                                                                             * fill ends beside it */
            int side[2] = { 0, 0 }, cuts_it = 0;
            size_t i = 0;
            for (i = 0; i < g.ni; i++) {
                k = j * g.ni + i;
                seen += kind[k];
                astray += kind[k] && g.state[k] == CLOSEUP_NODE_NONE;
                cuts_it |= cut[k];
                if (kind[k]) side[g.component[k] == g.component[g.ni - 1]] = 1;
            }
            lines += cuts_it != 0;
            both += cuts_it && side[0] && side[1];
        }
        TF_CHECK(banks == seen && astray == 0 && both + 4 >= lines && both + 8 > g.nj && banks < 8 * g.nj, "the cut has a bank on either side of every line");
        memset(cut, 0, g.ni * g.nj);
        TF_CHECK(TrailFill_banks(&g, cut, kind) == 0, "no cut, no bank");
    }
    TrailFillCuts_free(&cuts); CloseupGrid_free(&g);
    TF_CHECK(tf_grid_copy(&before, &g) == 0, "the chart again");
    o.cuts = 0;
    TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, &o, kind, cut, &cuts, &st, NULL) == 0 && st.cuts == 0 && cuts.n == 0 && st.parts_joined == 1,
             "without cuts the fill joins them");
    TrailFillCuts_free(&cuts); CloseupGrid_free(&g); CloseupGrid_free(&before);
    return fails;
}

/* The measured sheet itself steps from sheet 0 by `rise` vox within a few nodes: to sheet 1 (a whole layer), or by less than half
 * of one (a joint of the sheet); or it has a round dent a layer high.  The first is cut along the step and its climb is gone, the
 * others stay as they were.  On the calm part of the stack beside the bump, with the sheet's own normals.  A second run on what the
 * first one made, as a later round is, cuts it in the same place. */
static int tt_wall_run(Arena_T arena, const char *raw, const char *mesh, const TrailFillOpts *o, uint8_t *kind, uint8_t *cut)
{
    enum { NI = 55, NJ = 45, LONG = 101, AT = 27, Y0 = 160, X0 = 142 };
    uint8_t *before_cut = (uint8_t *)ARENA_ALLOC(arena, (size_t)NI * LONG);
    int fails = 0, joint = 0;
    for (joint = 0; joint < 4; joint++) {                                   /* 0 a layer, 1 a joint, 2 a dent, 3 a layer, but the step ends in the sheet */
        const size_t rows = joint == 3 ? LONG : NJ;
        const double y0 = joint == 3 ? 40.0 : (double)Y0;
        const double rise = joint == 1 ? 5.6 : (double)TT_SPACING;
        const size_t wide = joint ? 2 : 4;
        TrailFillStats st;
        TrailFillCuts cuts;
        CloseupGrid g, before;
        size_t k = 0, moved = 0, changed = 0, off = 0, taken = 0, filled = 0, astray = 0;
        double worst = 0.0;
        memset(&g, 0, sizeof g); memset(&before, 0, sizeof before); memset(&cuts, 0, sizeof cuts);
        TF_CHECK(CloseupGrid_alloc(&g, X0, X0 + 2.0 * (NI - 1), y0, y0 + 2.0 * ((double)rows - 1.0), 2.0) == 0 && g.ni == NI && g.nj == rows, "a chart with a step");
        if (fails) return fails;
        for (k = 0; k < g.ni * g.nj; k++) {
            const double i = (double)(k % g.ni), y = y0 + 2.0 * (double)(k / g.ni), x = X0 + 2.0 * i;
            const double fade = joint == 3 ? fmin(fmax((100.0 - (double)(k / g.ni)) / 50.0, 0.0), 1.0) : 1.0;
            const double dy = tt_height(0, y + 0.5, x) - tt_height(0, y - 0.5, x), dx = tt_height(0, y, x + 0.5) - tt_height(0, y, x - 0.5), len = sqrt(1.0 + dy * dy + dx * dx);
            const double dj = (double)(k / g.ni) - 0.5 * NJ, dent = exp(-((i - AT) * (i - AT) + dj * dj) / (2.0 * 3.0 * 3.0));
            g.pos[k * 3] = (float)(tt_height(0, y, x) + rise * fade * (joint == 2 ? dent : fmin(fmax((i - AT) / (double)wide, 0.0), 1.0)));
            g.pos[k * 3 + 1] = (float)y; g.pos[k * 3 + 2] = (float)x;
            g.nrm[k * 3] = (float)(1.0 / len); g.nrm[k * 3 + 1] = (float)(-dy / len); g.nrm[k * 3 + 2] = (float)(-dx / len);
            g.state[k] = CLOSEUP_NODE_DATA; g.chart[k] = 7; g.component[k] = 0;
        }
        TF_CHECK(tf_grid_copy(&g, &before) == 0, "its copy");
        TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, o, kind, cut, &cuts, &st, NULL) == 0, "the run");
        for (k = 0; k < g.ni * g.nj; k++) {
            const size_t i = k % g.ni;
            const int same = memcmp(&before.pos[k * 3], &g.pos[k * 3], 3 * sizeof(float)) == 0;
            moved += g.state[k] == CLOSEUP_NODE_DATA && (!same || g.chart[k] != 7 || kind[k] != TRAILFILL_MEASURED);
            changed += g.state[k] != CLOSEUP_NODE_DATA;
            off += g.state[k] != CLOSEUP_NODE_DATA && (i + 4 < AT || i > AT + wide + 4);
            taken += cut[k];
            filled += g.state[k] == CLOSEUP_NODE_FILL;
            astray += (g.state[k] == CLOSEUP_NODE_NONE) != (kind[k] == TRAILFILL_NONE) || (cut[k] && g.state[k] != CLOSEUP_NODE_NONE);
            if (g.state[k] == CLOSEUP_NODE_FILL) {
                const double e = fabs((double)g.pos[k * 3] - tt_height(g.component[k] == g.component[g.ni - 1], (double)g.pos[k * 3 + 1], (double)g.pos[k * 3 + 2]));
                worst = e > worst ? e : worst;
            }
        }
        fprintf(stderr, "  trail fill: a step of %.1f vox in the measured sheet: %zu walls, %zu nodes of them solved again, %zu put back; %zu cuts, sides %.1f vox apart; "
                "%zu nodes cut, %zu filled, worst %.2f vox off its own sheet; %d solutions\n", rise, st.walls, st.wall_nodes, st.wall_back, st.cuts,
                cuts.n ? cuts.v[0].height : 0.0, taken, filled, worst, st.passes);
        TF_CHECK((st.walls == 1 || joint == 2) && moved == 0 && astray == 0, "a wall, and measured nodes stay bit for bit");
        TF_CHECK(st.measured + changed == g.ni * g.nj && st.solved == changed && taken + filled == st.solved, "the counts");
        if (joint) TF_CHECK(st.cuts == 0 && changed == 0 && st.wall_nodes == 0 && (st.wall_back > (joint == 3 ? g.nj : 2 * g.nj) || joint == 2) && g.component[0] == g.component[g.ni - 1], "a joint, a dent and a step that ends in the sheet stay as they are");
        else {
            TF_CHECK(st.cuts == 1 && !st.unsettled && cuts.v[0].made && cuts.v[0].open == cuts.v[0].took, "two layers: one cut");
            TF_CHECK(fabs(cuts.v[0].height - rise) < 2.0 && changed == st.wall_nodes && off == 0 && taken >= g.nj && taken < 3 * g.nj, "along the step and there alone");
            TF_CHECK(g.component[0] != g.component[g.ni - 1] && worst < 2.0, "the sides are two parts, each on its own sheet");
            {
                TrailFillOpts again = *o;
                memcpy(before_cut, cut, (size_t)NI * NJ);
                again.cut_before = before_cut;
                TrailFillCuts_free(&cuts);
                TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, &again, kind, cut, &cuts, &st, NULL) == 0, "the next round");
                for (k = 0, astray = 0; k < g.ni * g.nj; k++) astray += cut[k] && !before_cut[k];
                TF_CHECK(st.cuts == 1 && st.walls == 0 && g.component[0] != g.component[g.ni - 1] && 10 * astray < 3 * st.cut_nodes, "it is cut there again");
            }
        }
        TrailFillCuts_free(&cuts); CloseupGrid_free(&g); CloseupGrid_free(&before);
    }
    return fails;
}

/* Three measured parts beside each other on the chart, 10 nodes between them: the second goes on where the first ends, the third
 * is a thousand voxels away.  The first two are joined, the third is closed by itself. */
static int tt_parts(Arena_T arena)
{
    enum { NI = 100, NJ = 60, SIDE = 20, GAP = 10 };
    const Arena_Mark mark = Arena_save(arena);
    CloseupGrid g;
    TrailFillStats st;
    uint8_t *solve = (uint8_t *)ARENA_ALLOC(arena, (size_t)NI * NJ), *full = (uint8_t *)ARENA_ALLOC(arena, (size_t)NI * NJ);
    int32_t *label = (int32_t *)ARENA_ALLOC(arena, (size_t)NI * NJ * sizeof *label);
    size_t k = 0, n = 0, notch = 0, gap = 0, between = 0;
    int fails = 0;
    memset(&g, 0, sizeof g); memset(&st, 0, sizeof st);
    if (CloseupGrid_alloc(&g, 0.0, 2.0 * (NI - 1), 0.0, 2.0 * (NJ - 1), 2.0) != 0) return 1;
    for (k = 0; k < g.ni * g.nj; k++) {
        const size_t i = k % g.ni, j = k / g.ni, p = i / (SIDE + GAP);
        const int in = p < 3 && i % (SIDE + GAP) < SIDE && j >= 20 && j < 40 && !(p == 2 && i > 66 && i < 70 && j > 25);
        g.pos[k * 3] = in && p == 2 ? 1000.0f : 0.0f;
        g.pos[k * 3 + 1] = 2.0f * (float)j; g.pos[k * 3 + 2] = 2.0f * (float)i;
        g.state[k] = (uint8_t)(in ? CLOSEUP_NODE_DATA : CLOSEUP_NODE_NONE);
    }
    n = tf_domain(arena, &g, 90.0, NULL, solve, &st);
    for (k = 0; k < g.ni * g.nj; k++) {
        const size_t i = k % g.ni, j = k / g.ni;
        full[k] = (uint8_t)(solve[k] || g.state[k] == CLOSEUP_NODE_DATA);
        gap += solve[k] && i >= SIDE && i < SIDE + GAP && j >= 21 && j < 39;     /* the disk dips into the outermost row */
        notch += solve[k] && i > 66 && i < 70 && j > 25 && j < 39;
        between += solve[k] && i >= 2 * SIDE + GAP + 2 && i < 2 * SIDE + 2 * GAP - 2;
    }
    TF_CHECK(st.parts_apart == 2 && tf_label(arena, full, g.ni, g.nj, 1, label) == 2, "parts that are apart in the scan stay apart");
    TF_CHECK(gap == (SIDE - 2) * GAP && notch == 3 * 13 && between == 0 && n > 0, "parts that belong together are joined, and a notch is closed");
    for (k = 0; k < g.ni * g.nj; k++) g.pos[k * 3] = 0.0f;
    (void)tf_domain(arena, &g, 90.0, NULL, solve, &st);
    for (k = 0, between = 0; k < g.ni * g.nj; k++) between += solve[k] && k % g.ni >= 50 && k % g.ni < 60 && k / g.ni >= 21 && k / g.ni < 39;
    TF_CHECK(st.parts_apart == 0 && between == (SIDE - 2) * GAP, "the same chart with the third part in its place is filled through");
    CloseupGrid_free(&g);
    Arena_restore(arena, mark);
    return fails;
}

/* A chart whose right part lies 14 vox over its left part, and once more turned over: the first is found, once, the second not. */
static int tt_twice(Arena_T arena)
{
    enum { NI = 160, NJ = 60, SIDE = 60, AWAY = 90 };
    const Arena_Mark mark = Arena_save(arena);
    TrailFillTwices tw;
    CloseupGrid g;
    size_t k = 0;
    int fails = 0, turned = 0;
    memset(&g, 0, sizeof g); memset(&tw, 0, sizeof tw);
    if (CloseupGrid_alloc(&g, 0.0, 2.0 * (NI - 1), 0.0, 2.0 * (NJ - 1), 2.0) != 0) return 1;
    for (turned = 0; turned < 2; turned++) {
        for (k = 0; k < g.ni * g.nj; k++) {
            const size_t i = k % g.ni, j = k / g.ni;
            const int right = i >= AWAY;
            g.state[k] = (uint8_t)(i < SIDE || (right && i < AWAY + SIDE) ? CLOSEUP_NODE_DATA : CLOSEUP_NODE_NONE);
            g.pos[k * 3] = right ? 14.0f : 0.0f; g.pos[k * 3 + 1] = 2.0f * (float)j;
            g.pos[k * 3 + 2] = 2.0f * (float)(right ? (turned ? AWAY + SIDE - 1 - i : i - AWAY) : i);
            g.nrm[k * 3] = right && turned ? -1.0f : 1.0f; g.nrm[k * 3 + 1] = g.nrm[k * 3 + 2] = 0.0f;
        }
        TF_CHECK(TrailFill_twice(arena, &g, &tw) == 0, "a surface over itself");
        if (turned) TF_CHECK(tw.n == 0 && tw.nodes == 0, "a part the other way round is a fold, not a second sheet");
        else TF_CHECK(tw.n == 1 && fabs(tw.v[0].height - 14.0) < 1.0 && fabs(tw.v[0].away - 2.0 * AWAY) < 5.0 && tw.nodes > (size_t)(1.9 * SIDE * NJ) &&
                      tw.v[0].measured == tw.v[0].nodes, "one place, with both its layers");
    }
    TrailFillTwices_free(&tw);
    CloseupGrid_free(&g);
    Arena_restore(arena, mark);
    return fails;
}

/* The way around a step: a sheet of 60 x 40 nodes with a line of missing nodes along column 30, from edge to edge or with one
 * end inside the sheet. */
static int tt_around(Arena_T arena)
{
    CloseupGrid g;
    size_t k = 0;
    int fails = 0;
    double open = 0.0, shut = 0.0, capped = 0.0;
    memset(&g, 0, sizeof g);
    TF_CHECK(CloseupGrid_alloc(&g, 0.0, 118.0, 0.0, 78.0, 2.0) == 0 && g.ni == 60 && g.nj == 40, "a chart");
    if (fails) return fails;
    for (k = 0; k < g.ni * g.nj; k++) g.state[k] = (uint8_t)(k % g.ni == 30 ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_DATA);
    open = tf_around(arena, &g, 5 * 60 + 29, 5 * 60 + 31, 1e9);
    for (k = 30; k < 40; k++) g.state[k * g.ni + 30] = CLOSEUP_NODE_DATA;    /* the line ends at row 29 */
    shut = tf_around(arena, &g, 5 * 60 + 29, 5 * 60 + 31, 1e9);
    capped = tf_around(arena, &g, 5 * 60 + 29, 5 * 60 + 31, 60.0);
    TF_CHECK(!isfinite(open), "no way around a line from edge to edge");
    TF_CHECK(fabs(shut - 100.0) < 0.5, "around the end of a line: 25 rows down and up again");
    TF_CHECK(!isfinite(capped), "and none that is short enough");
    TF_CHECK(!isfinite(tf_around(arena, &g, -1, 5, 1e9)), "nor without a side");
    CloseupGrid_free(&g);
    return fails;
}

/* The rule that makes a crossing a cut: what lies on the two sides decides, not how the fill looks between them. */
static int tt_cut_rule(void)
{
    const double apart = 5.0;
    TrailFillCut c;
    int fails = 0;
    memset(&c, 0, sizeof c);
    c.sides = 20; c.turn = 0.95; c.width = 20.0; c.length = 200.0; c.height = 12.0; c.overlap = -3.0; c.around = INFINITY;
    TF_CHECK(tf_cut_needed(&c, apart) == 1, "a long step of a layer is a tear");
    c.measured = 100; c.same = 40; c.other = 5;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "a step in measured sheet with no layer beside it is that sheet's own");
    c.same = 5; c.other = 40;
    TF_CHECK(tf_cut_needed(&c, apart) == 1, "where both layers run on it is a tear");
    c.around = 260.0;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "unless the measured sheet closes behind it");
    c.around = INFINITY;
    c.same = 43; c.other = 57;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "on thin evidence the measured sheet stays");
    c.same = c.other = 0;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "and on none");
    c.measured = c.same = c.other = 0;
    c.height = 4.0;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "sides at one height are one sheet");
    c.height = 12.0; c.length = TRAILFILL_CUT_CLIMB * 12.0 - 1.0;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "a sheet climbs a layer within a short place");
    c.overlap = ASM_MATERIAL_CONTACT_TOLERANCE_VOX + 1.0;
    TF_CHECK(tf_cut_needed(&c, apart) == 1, "unless the sides lie one over the other");
    c.length = 15.0;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "a place shorter than the gap is wide stays closed");
    c.length = 200.0; c.turn = 0.2;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "a fold turns between its sides and is one sheet");
    c.turn = 0.95; c.sides = 0;
    TF_CHECK(tf_cut_needed(&c, apart) == 0, "nothing is cut without measured sides");
    return fails;
}

/* A flat sheet, cut along column 30 from edge to edge; its right part lies height(j) over the left one and `shift` vox to the
 * right.  Closes the cut where that is due; open: the nodes that stay cut, off: how far the closed ones lie from half way. */
static int tt_heal_case(Arena_T arena, double top, double from, double to, double shift, size_t *open, long *last, double *off)
{
    enum { NI = 61, NJ = 80, AT = 30 };
    const size_t nn = (size_t)NI * NJ;
    CloseupGrid g;
    uint8_t *cut = (uint8_t *)ARENA_CALLOC(arena, nn, 1), *solve = (uint8_t *)ARENA_CALLOC(arena, nn, 1), *use = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    size_t k = 0, healed = 0, left = 0;
    memset(&g, 0, sizeof g);
    if (CloseupGrid_alloc(&g, 0.0, 2.0 * (NI - 1), 0.0, 2.0 * (NJ - 1), 2.0) != 0 || g.ni != NI || g.nj != NJ) return -1;
    for (k = 0; k < nn; k++) {                                              /* top as far as row `from`, down to 0 at row `to` */
        const size_t i = k % NI, j = k / NI;
        const double s = top * fmin(fmax((to - (double)j) / (to - from), 0.0), 1.0);
        cut[k] = i == AT;
        use[k] = (uint8_t)!cut[k];
        g.pos[k * 3] = i == AT ? NAN : (float)(i > AT ? s : 0.0);
        g.pos[k * 3 + 1] = (float)(2.0 * (double)j);
        g.pos[k * 3 + 2] = (float)(2.0 * (double)i + (i > AT ? shift : 0.0));
        g.state[k] = CLOSEUP_NODE_FILL;
    }
    healed = tf_heal(arena, &g, 12.0, 14.0, cut, solve, use);
    *open = 0; *last = -1; *off = 0.0;
    for (k = AT; k < nn; k += NI) {
        const long j = (long)(k / NI);
        const double s = top * fmin(fmax((to - (double)j) / (to - from), 0.0), 1.0);
        if (cut[k]) { *last = j; ++*open; left += use[k] || solve[k]; continue; }
        *off = fmax(*off, fabs((double)g.pos[k * 3] - 0.5 * s) + fabs((double)g.pos[k * 3 + 2] - 2.0 * AT - 0.5 * shift));
        left += !use[k] || !solve[k];
    }
    CloseupGrid_free(&g);
    return left == 0 && healed + *open == NJ ? 0 : -1;
}

/* A cut stays from where its sides are clearly apart on to where they have met; it is closed on one layer, and stays where one
 * side lies over the other or papyrus is missing between them. */
static int tt_heal(Arena_T arena)
{
    const Arena_Mark mark = Arena_save(arena);
    size_t open = 0;
    long last = 0;
    double off = 0.0;
    int fails = 0;
    TF_CHECK(tt_heal_case(arena, 0.0, 20.0, 60.0, 0.0, &open, &last, &off) == 0 && open == 0 && off < 0.01, "one sheet: the whole cut is closed, in its plane");
    TF_CHECK(tt_heal_case(arena, 12.0, 70.0, 79.0, 0.0, &open, &last, &off) == 0 && open == 80, "a layer apart almost to the end: the few nodes there stay open with it");
    TF_CHECK(tt_heal_case(arena, 12.0, 20.0, 60.0, 0.0, &open, &last, &off) == 0 && last >= 45 && last <= 48 && open == (size_t)last + 1 && off < 0.3,
             "a tear that ends in the sheet: open to where the sides have come within a third of a layer");
    TF_CHECK(tt_heal_case(arena, 6.0, 20.0, 60.0, 0.0, &open, &last, &off) == 0 && open == 0, "half a layer apart at most: closed");
    TF_CHECK(tt_heal_case(arena, 0.0, 20.0, 60.0, -10.0, &open, &last, &off) == 0 && open == 80, "one side over the other: open");
    TF_CHECK(tt_heal_case(arena, 0.0, 20.0, 60.0, 8.0, &open, &last, &off) == 0 && open == 0 && off < 0.01, "a little papyrus missing: closed half way");
    TF_CHECK(tt_heal_case(arena, 0.0, 20.0, 60.0, 20.0, &open, &last, &off) == 0 && open == 80, "more missing than the fill bridges: open");
    Arena_restore(arena, mark);
    return fails;
}

/* A gap of 30 nodes between two next sheets 12 vox away.  The sheet's own mesh runs across it over a bump, with a hole of two nodes, and
 * another piece hangs 5 vox over it: the own mesh is followed and nothing else.  Without it the gap stays empty, also where the
 * next sheet comes within 5 vox of the edge. */
static int tt_own(Arena_T arena)
{
    enum { NI = 60, NJ = 30, FROM = 15, TO = 45, HOLE = 30, PIECE = 24, MOST = 4 };
    const Arena_Mark mark = Arena_save(arena);
    const size_t nn = (size_t)NI * NJ;
    CloseupGrid g;
    TfLines L;
    TrailFillOpts o;
    uint8_t *solve = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    float *up = (float *)ARENA_ALLOC(arena, nn * sizeof *up), *dn = (float *)ARENA_ALLOC(arena, nn * sizeof *dn);
    float *rough = (float *)ARENA_ALLOC(arena, nn * sizeof *rough), *own = (float *)ARENA_ALLOC(arena, nn * sizeof *own);
    int hidden = 0, fails = 0;
    memset(&g, 0, sizeof g); memset(&L, 0, sizeof L);
    TrailFillOpts_default(&o);
    g.ni = NI; g.nj = NJ; g.h = 2.0;
    L.n = nn;
    L.of = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *L.of); L.node = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *L.node);
    L.first = (size_t *)ARENA_ALLOC(arena, (nn + 1) * sizeof *L.first); L.count = (int32_t *)ARENA_ALLOC(arena, nn * sizeof *L.count);
    L.height = (float *)ARENA_ALLOC(arena, nn * MOST * sizeof *L.height);
    for (hidden = 0; hidden < 2; hidden++) {
        size_t k = 0, n = 0, found = 0, wrong = 0, asked = 0;
        for (k = 0; k < nn; k++) {
            const int i = (int)(k % NI), in = i >= FROM && i < TO;
            const float y = in ? 0.4f * (float)(i - FROM < TO - 1 - i ? i - FROM + 1 : TO - i) : 0.0f;
            const float low = hidden && i < FROM + 4 ? -5.0f : -12.0f;
            float *x = &L.height[k * MOST];
            int c = 0;
            solve[k] = (uint8_t)in;
            L.of[k] = L.node[k] = (int32_t)k;
            L.first[k] = k * MOST;
            x[c++] = (in ? y : 0.0f) + low;
            if (!in) x[c++] = 0.0f;
            else if (!hidden && i != HOLE && i != HOLE + 1) x[c++] = y;
            if (in && !hidden && i > PIECE && i < PIECE + 12) x[c++] = y + 5.0f;
            x[c++] = (in ? y : 0.0f) + 12.0f;
            L.count[k] = c;
        }
        tf_follow(arena, &g, &L, solve, 1.0, up, rough);
        tf_follow(arena, &g, &L, solve, -1.0, dn, rough);
        n = tf_own(arena, &g, &L, &o, solve, up, dn, own);
        for (k = 0; k < nn; k++) {
            asked += solve[k];
            if (!isfinite(own[k])) continue;
            found++;
            {
                const int i = (int)(k % NI), e = i - FROM < TO - 1 - i ? i - FROM + 1 : TO - i;
                wrong += !solve[k] || fabs((double)own[k] - 0.4 * (double)e) > 1e-4;
            }
        }
        TF_CHECK(found == n && wrong == 0, "only the sheet's own mesh is followed");
        if (hidden) TF_CHECK(n == 0, "no neighbour is taken for it");
        else TF_CHECK(n == asked - 2 * (size_t)NJ, "it is followed across, past its hole");
    }
    Arena_restore(arena, mark);
    return fails;
}

int TrailFill_selftest(void)
{
    char dir[600], raw[700], mesh[700];
    Arena_T arena = Arena_new_sized((size_t)4 << 20);
    CloseupGrid g, before;
    TrailFillOpts o;
    TrailFillStats st;
    TrailFillCuts cuts;
    uint8_t *kind = (uint8_t *)malloc((size_t)TT_SIDE * TT_SIDE), *cut = (uint8_t *)malloc((size_t)TT_SIDE * TT_SIDE);
    float *v = (float *)malloc((size_t)TT_SIDE * TT_SIDE * sizeof *v);
    double *uv = (double *)malloc((size_t)TT_SIDE * TT_SIDE * 2 * sizeof *uv);
    double worst = 0.0, p99 = 0.0, found = 0.0;
    size_t k = 0, moved = 0, wrong = 0;
    int fails = tt_masks();
    memset(&g, 0, sizeof g); memset(&before, 0, sizeof before); memset(&cuts, 0, sizeof cuts);
    TrailFillOpts_default(&o);
    fails += tt_parts(arena) + tt_twice(arena) + tt_cut_rule() + tt_around(arena) + tt_own(arena) + tt_heal(arena);
    if (kind == NULL || cut == NULL || v == NULL || uv == NULL || ves_selftest_dir(dir, sizeof dir, "closeup_trailfill") != 0) { fails++; goto done; }
    snprintf(raw, sizeof raw, "%s/raw", dir); snprintf(mesh, sizeof mesh, "%s/mesh", dir);
    TF_CHECK(tt_files(dir) == 0, "scratch files");
    fails += tt_walls(arena, mesh);
    TF_CHECK(tt_chart(&g) == 0 && tf_grid_copy(&g, &before) == 0, "the chart");
    if (fails) goto done;

    TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, &o, kind, cut, &cuts, &st, NULL) == 0, "run with evidence");
    worst = tt_error(&g, v, &p99);
    fprintf(stderr, "  trail fill: %zu measured, %zu guessed before, %zu solved (%zu new), next sheets on both sides at %zu; levels "
            "%.0f %.0f; off the sheet p99 %.2f, worst %.2f vox; holes %zu -> %zu; %zu cubes, %zu chunks (%.2f s)\n", st.measured,
            st.extrapolated, st.solved, st.added, st.between, st.air, st.papyrus, p99, worst, st.holes_before, st.holes_after,
            st.cubes, st.chunks, st.seconds);
    found = worst;
    TF_CHECK(st.holes_before == 1 && st.holes_after == 0, "the closed hole is closed and no other is made");
    TF_CHECK(st.cuts == 0 && st.cut_nodes == 0 && st.passes == 1, "one sheet is not cut");
    TF_CHECK(st.solved > st.added && st.added > 0 && (double)st.between > 0.95 * (double)st.solved, "next sheets are followed across");
    TF_CHECK(st.single > st.solved / 2 && st.single_p50 < 1.0, "the control surface agrees with the target");
    TF_CHECK(st.own > st.solved / 2 && (double)st.single_on > 0.98 * (double)st.single, "the sheet's own mesh is followed and the surface lies on it");
    TF_CHECK(fabs(st.air - 40.0) < 6.0 && fabs(st.papyrus - 120.0) < 6.0, "the grey levels are measured");
    for (k = 0; k < g.ni * g.nj; k++) {
        if (before.state[k] == CLOSEUP_NODE_DATA) {
            moved += memcmp(&before.pos[k * 3], &g.pos[k * 3], 3 * sizeof(float)) != 0 || g.state[k] != CLOSEUP_NODE_DATA || g.chart[k] != 7;
            wrong += kind[k] != TRAILFILL_MEASURED;
        } else if (g.state[k] == CLOSEUP_NODE_FILL) {
            wrong += kind[k] != TRAILFILL_BETWEEN && kind[k] != TRAILFILL_PLATE;
            wrong += !(g.nrm[k * 3] > 0.5f) || g.component[k] != g.component[0] || !(g.dist[k] > 0.0f);
        }
    }
    TF_CHECK(moved == 0, "measured nodes stay bit for bit");
    TF_CHECK(wrong == 0, "kinds, normals, components and distances of the solved nodes");

    for (k = 0; k < g.ni * g.nj; k++) { uv[k * 2] = g.u0 + g.h * (double)(k % g.ni); uv[k * 2 + 1] = g.v0 + g.h * (double)(k / g.ni); }
    memcpy(before.pos, g.pos, g.ni * g.nj * 3 * sizeof *g.pos);
    TF_CHECK(TrailFill_run(arena, &g, uv, raw, mesh, &o, NULL, NULL, NULL, &st, NULL) == 0, "a second run in a flattening");
    for (k = 0, moved = 0; k < g.ni * g.nj; k++) moved += g.state[k] != 0 && fabs((double)(g.pos[k * 3] - before.pos[k * 3])) > 0.05;
    TF_CHECK(moved == 0, "the same lengths give the same surface");
    CloseupGrid_free(&g);

    TF_CHECK(tt_chart(&g) == 0, "the chart again");
    TF_CHECK(TrailFill_run(arena, &g, NULL, NULL, NULL, &o, kind, NULL, NULL, &st, NULL) == 0, "the plate alone");
    worst = tt_error(&g, v, &p99);
    fprintf(stderr, "  trail fill: the plate alone is off by p99 %.2f, worst %.2f vox\n", p99, worst);
    TF_CHECK(worst > 4.0 && worst < 14.0 && st.between == 0, "the plate alone misses the bump and still replaces the guesses");
    TF_CHECK(found < 0.5 * worst && found < 3.5, "the evidence finds the sheet under the hole, bump included");
    TF_CHECK(st.holes_after == 0, "the plate alone closes the hole");
    CloseupGrid_free(&g);

    fails += tt_two_sheets(arena, raw, mesh, &o, kind, cut) + tt_wall_run(arena, raw, mesh, &o, kind, cut);
    TF_CHECK(tt_chart(&g) == 0, "the chart for the empty cases");
    for (k = 0; k < g.ni * g.nj; k++) {
        const double y = 20.0 + 2.0 * (double)(k / g.ni), x = 20.0 + 2.0 * (double)(k % g.ni);
        g.pos[k * 3] = (float)tt_height(0, y, x); g.pos[k * 3 + 1] = (float)y; g.pos[k * 3 + 2] = (float)x;
        g.state[k] = CLOSEUP_NODE_DATA;
    }
    TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, &o, NULL, NULL, NULL, &st, NULL) == 0 && st.solved == 0 && st.walls == 0, "a whole sheet: nothing to do");
    for (k = 0; k < g.ni * g.nj; k++) g.state[k] = CLOSEUP_NODE_NONE;
    TF_CHECK(TrailFill_run(arena, &g, NULL, raw, mesh, &o, NULL, NULL, NULL, &st, NULL) == 0 && st.solved == 0, "an empty chart: nothing to do");
done:
    CloseupGrid_free(&g); CloseupGrid_free(&before);
    TrailFillCuts_free(&cuts);
    Arena_dispose(&arena);
    free(kind); free(cut); free(v); free(uv);
    if (fails == 0) (void)ves_selftest_clean(dir);
    fprintf(stderr, "closeup_trailfill selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}
