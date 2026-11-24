/* sheet_lay.c -- see sheet_lay.h */
#include "sheet_lay.h"
#include "sparse_solve.h"
#include "tifxyz_sheet.h"
#include "../common/arena.h"
#include "../common/tiff_io.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define LAY_NONE UINT32_MAX
#define LAY_ANCHOR_CELLS 32      /* a mouth's end looks this many cells round for the known cell it hangs on */
#define LAY_WALL_VOX 14.0        /* the free patches this near an opening's curve are pinned beside its line */
#define LAY_ANCHOR_PX 24.0       /* the pinned patches within this of that cell start (end) the way across the mouth */
#define LAY_RIM_CELLS 8          /* the known cells this near a rim patch's canvas place are under it (a patch is 8 to 12 vox across) */
#define LAY_GUIDE_SCALE 1.5      /* guided: a rim patch gives a direction when the sheet's map round it carries a voxel to within this of a px */
#define LAY_GUIDE_SKEW 0.5       /* ... and its two axes stand within this cosine of a right angle */
#define LAY_GUIDE_AGREE_PX 8.0   /* guided: the least papyrus a misfit is measured against (a patch) */
#define LAY_GUIDE_CUT 1e-3       /* guided: a triangle whose factor is under this ties nothing: it is left out */
#define LAY_BEHIND_BIN 32.0      /* guided: the patches' bins for the search along a patch's normal */
#define LAY_BEHIND_NEAR 12.0     /* ... a patch this near the line lies on it (patches are 8 to 12 voxels apart) */
#define LAY_BEHIND_STEP 12.0     /* ... the line's samples */
#define LAY_BEHIND_FIRST 16.0    /* ... from this far out (the patch's own neighbours lie beside it, not on its normal) */
#define LAY_BEHIND_FACING -0.3   /* ... and it faces against the patch: the cosine of the two normals under this */
#define LAY_GUIDE_UNDER 0.05     /* guided: a triangle lies turned over in the harmonic lay with more than this of its own area */
#define LAY_GEOM_BIN 8.0         /* voxels: the bins of the measured geometry's triangles */
#define LAY_HITS 6               /* the measured faces kept on a laid cell's normal (the nearest the cut first) */
#define LAY_SAME 0.25            /* ... one per surface: a face within this of a kept one is the same surface met in a second triangle */
#define LAY_CELL_BIN 4.0         /* ... of the known cells */

void SheetLayOpts_default(SheetLayOpts *o)
{
    o->on_vox = SHEET_LAY_ON_VOX; o->on_share = SHEET_LAY_ON_SHARE; o->spread_px = SHEET_LAY_SPREAD_PX;
    o->mouth_cells = SHEET_LAY_MOUTH_CELLS; o->thin = SHEET_LAY_THIN; o->reach_vox = SHEET_LAY_REACH_VOX;
    o->near_vox = SHEET_LAY_NEAR_VOX; o->conformal = SHEET_LAY_CONFORMAL; o->fat = SHEET_LAY_FAT; o->turned = SHEET_LAY_TURNED;
    o->snap_vox = SHEET_LAY_SNAP_VOX;
    o->mouth_shore = SHEET_LAY_MOUTH_SHORE_CELLS; o->mouth_way_max = SHEET_LAY_MOUTH_WAY_MAX; o->mouth_rim_px = SHEET_LAY_MOUTH_RIM_PX;
    o->mouth_rim_reach = SHEET_LAY_MOUTH_RIM_REACH;
    o->mouth_depth = SHEET_LAY_MOUTH_DEPTH;
    o->guided = SHEET_LAY_GUIDED;
    o->guide_tear = SHEET_LAY_GUIDE_TEAR;
    o->guide_behind = SHEET_LAY_GUIDE_BEHIND;
    o->guide_under = SHEET_LAY_GUIDE_UNDER;
    o->continuity = SHEET_LAY_CONTINUITY; o->link_vox = SHEET_LAY_LINK_VOX; o->seed_vox = SHEET_LAY_SEED_VOX;
    o->cont_reach_vox = SHEET_LAY_CONT_REACH_VOX;
}

/* May a triangle of the cut lay cells, and how far from its own size is it laid?  canvas: its area on the canvas (px^2);
 * a3: its own (vox^2).  0: yes, *score = |log(canvas / a3)| (+ 100 when turned over, so that any other triangle wins the
 * cell); 1: laid under `thin` of its size (or degenerate); 2: over `fat` times its size; 3: turned over and such
 * triangles lay nothing (o->turned == 0). */
static int lay_triangle_score(double canvas, double a3, int flipped, const SheetLayOpts *o, float *score)
{
    *score = 0.0f;
    if (!(canvas >= o->thin * a3) || !(canvas > 0.0)) return 1;
    if (canvas > o->fat * a3 || !(a3 > 0.0)) return 2;
    if (flipped && !o->turned) return 3;
    *score = (float)(fabs(log(canvas / a3)) + (flipped ? 100.0 : 0.0));
    return 0;
}

/* ---- items in 3-D bins (a hash of the occupied bins) ---------------------------------------------------------------- */
typedef struct LayBins {
    double size;
    size_t cap;               /* slots, a power of two */
    uint64_t *key;            /* the packed bin + 1; 0: empty */
    uint32_t *first, *count;  /* a bin's items: item[first] .. item[first + count - 1] */
    uint32_t *item;
} LayBins;

typedef struct LayPair { uint64_t key; uint32_t item; } LayPair;

static int lay_pair_cmp(const void *a, const void *b)
{
    const LayPair *p = (const LayPair *)a, *q = (const LayPair *)b;
    if (p->key != q->key) return p->key < q->key ? -1 : 1;
    return p->item < q->item ? -1 : p->item > q->item;
}

static inline uint64_t lay_pack(long z, long y, long x)
{
    return (((uint64_t)z & 0x1FFFFFu) << 42) | (((uint64_t)y & 0x1FFFFFu) << 21) | ((uint64_t)x & 0x1FFFFFu);
}

static inline size_t lay_slot(uint64_t k, size_t cap) { return (size_t)((k * 0x9E3779B97F4A7C15ull) >> 24) & (cap - 1); }

static void lay_bins_free(LayBins *b) { free(b->key); free(b->first); free(b->count); free(b->item); memset(b, 0, sizeof *b); }

/* pairs (a packed bin, an item) in any order; sorted here.  0 or -1 */
static int lay_bins_build(LayBins *b, double size, LayPair *pairs, size_t n)
{
    size_t k = 0, bins = 0;
    memset(b, 0, sizeof *b);
    b->size = size;
    if (n) qsort(pairs, n, sizeof *pairs, lay_pair_cmp);
    for (k = 0; k < n; k++) bins += k == 0 || pairs[k].key != pairs[k - 1].key;
    b->cap = 16;
    while (b->cap < 2 * bins + 16) b->cap <<= 1;
    b->key = (uint64_t *)calloc(b->cap, sizeof *b->key); b->first = (uint32_t *)malloc(b->cap * sizeof *b->first);
    b->count = (uint32_t *)malloc(b->cap * sizeof *b->count); b->item = (uint32_t *)malloc((n ? n : 1) * sizeof *b->item);
    if (!b->key || !b->first || !b->count || !b->item) { lay_bins_free(b); return -1; }
    for (k = 0; k < n;) {
        size_t k2 = k, s = lay_slot(pairs[k].key, b->cap);
        while (k2 < n && pairs[k2].key == pairs[k].key) { b->item[k2] = pairs[k2].item; k2++; }
        while (b->key[s]) s = (s + 1) & (b->cap - 1);
        b->key[s] = pairs[k].key + 1; b->first[s] = (uint32_t)k; b->count[s] = (uint32_t)(k2 - k);
        k = k2;
    }
    return 0;
}

static inline int lay_bins_find(const LayBins *b, long z, long y, long x, uint32_t *first, uint32_t *count)
{
    const uint64_t key = lay_pack(z, y, x);
    size_t s = lay_slot(key, b->cap);
    while (b->key[s]) {
        if (b->key[s] == key + 1) { *first = b->first[s]; *count = b->count[s]; return 1; }
        s = (s + 1) & (b->cap - 1);
    }
    return 0;
}

/* ---- small geometry ------------------------------------------------------------------------------------------------- */
static inline void lay_sub(const double a[3], const double b[3], double r[3]) { r[0] = a[0] - b[0]; r[1] = a[1] - b[1]; r[2] = a[2] - b[2]; }
static inline double lay_dot(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void lay_cross(const double a[3], const double b[3], double r[3])
{
    r[0] = a[1] * b[2] - a[2] * b[1]; r[1] = a[2] * b[0] - a[0] * b[2]; r[2] = a[0] * b[1] - a[1] * b[0];
}

/* the line p + t n against triangle (a, b, c): 1 and *t when it passes through it */
static int lay_ray(const double p[3], const double n[3], const double a[3], const double b[3], const double c[3], double *t)
{
    double e1[3], e2[3], h[3], s[3], q[3], det = 0.0, u = 0.0, v = 0.0;
    lay_sub(b, a, e1); lay_sub(c, a, e2);
    lay_cross(n, e2, h);
    det = lay_dot(e1, h);
    if (fabs(det) < 1e-12) return 0;
    lay_sub(p, a, s);
    u = lay_dot(s, h) / det;
    if (u < -1e-6 || u > 1.0 + 1e-6) return 0;
    lay_cross(s, e1, q);
    v = lay_dot(n, q) / det;
    if (v < -1e-6 || u + v > 1.0 + 1e-6) return 0;
    *t = lay_dot(e2, q) / det;
    return 1;
}

/* the point of triangle (a, b, c) nearest p (Ericson, Real-Time Collision Detection 5.1.5) */
static void lay_nearest(const double p[3], const double a[3], const double b[3], const double c[3], double r[3])
{
    double ab[3], ac[3], ap[3], bp[3], cp[3], d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, va = 0, vb = 0, vc = 0, v = 0, w = 0, den = 0;
    int k = 0;
    lay_sub(b, a, ab); lay_sub(c, a, ac); lay_sub(p, a, ap);
    d1 = lay_dot(ab, ap); d2 = lay_dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { memcpy(r, a, 3 * sizeof *r); return; }
    lay_sub(p, b, bp);
    d3 = lay_dot(ab, bp); d4 = lay_dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { memcpy(r, b, 3 * sizeof *r); return; }
    vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { v = d1 / (d1 - d3); for (k = 0; k < 3; k++) r[k] = a[k] + v * ab[k]; return; }
    lay_sub(p, c, cp);
    d5 = lay_dot(ab, cp); d6 = lay_dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { memcpy(r, c, 3 * sizeof *r); return; }
    vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { w = d2 / (d2 - d6); for (k = 0; k < 3; k++) r[k] = a[k] + w * ac[k]; return; }
    va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        for (k = 0; k < 3; k++) r[k] = b[k] + w * (c[k] - b[k]);
        return;
    }
    den = 1.0 / (va + vb + vc); v = vb * den; w = vc * den;
    for (k = 0; k < 3; k++) r[k] = a[k] + ab[k] * v + ac[k] * w;
}

/* ---- the mesh's edges ----------------------------------------------------------------------------------------------- */
typedef struct LayEdge { int32_t lo, hi; double w, len, area; } LayEdge;   /* area: the triangles that run lo -> hi less those
                                                                           * that run hi -> lo, each with its own weight factor
                                                                           * (0 inside a clean mesh, +-1 on its border) */

static int lay_edge_cmp(const void *a, const void *b)
{
    const LayEdge *p = (const LayEdge *)a, *q = (const LayEdge *)b;
    if (p->lo != q->lo) return p->lo < q->lo ? -1 : 1;
    return p->hi < q->hi ? -1 : p->hi > q->hi;
}

typedef struct LayMesh {
    size_t np, ne;
    LayEdge *edge;            /* [ne] each edge once (lo < hi), its cotangent weight and length */
    uint32_t *afirst;         /* [np + 1] */
    int32_t *ato;             /* [2 ne] */
    uint32_t *aedge;          /* [2 ne] the edge of that neighbour */
} LayMesh;

static void lay_mesh_free(LayMesh *m) { free(m->edge); free(m->afirst); free(m->ato); free(m->aedge); memset(m, 0, sizeof *m); }

/* Triangle k's weights for its three edges, wgt[j] for the edge opposite corner j: half the corner's cotangent; a needle's
 * three weights are scaled together by *scale (each triangle's stiffness stays positive semi-definite).  P: its corners. */
static void lay_triangle_weights(const CutSurface *cs, size_t k, double P[3][3], double wgt[3], double *scale)
{
    const int32_t *T = &cs->tri[3 * k];
    double cot[3], big = 0.0;
    int j = 0, c = 0;
    for (j = 0; j < 3; j++) for (c = 0; c < 3; c++) P[j][c] = cs->pv[3 * (size_t)T[j] + (size_t)c];
    for (j = 0; j < 3; j++) {      /* the corner's cotangent */
        const int a = (j + 1) % 3, b = (j + 2) % 3;
        double ea[3], eb[3], cr[3], cl = 0.0;
        lay_sub(P[a], P[j], ea); lay_sub(P[b], P[j], eb); lay_cross(ea, eb, cr);
        cl = sqrt(lay_dot(cr, cr));
        cot[j] = cl > 1e-12 ? lay_dot(ea, eb) / cl : 0.0;
        if (fabs(cot[j]) > big) big = fabs(cot[j]);
    }
    *scale = big > 50.0 ? 50.0 / big : 1.0;
    for (j = 0; j < 3; j++) wgt[j] = 0.5 * cot[j] * (big > 50.0 ? 50.0 / big : 1.0);
}

static int lay_mesh_build(const CutSurface *cs, LayMesh *m)
{
    LayEdge *e = NULL;
    uint32_t *at = NULL;
    size_t k = 0, w = 0;
    memset(m, 0, sizeof *m);
    m->np = cs->np;
    e = (LayEdge *)malloc((cs->nt ? cs->nt : 1) * 3 * sizeof *e);
    if (!e) return -1;
    for (k = 0; k < cs->nt; k++) {
        const int32_t *T = &cs->tri[3 * k];
        double P[3][3], wgt[3], scale = 1.0;
        int j = 0;
        lay_triangle_weights(cs, k, P, wgt, &scale);
        for (j = 0; j < 3; j++) {          /* the edge opposite corner j */
            const int a = (j + 1) % 3, b = (j + 2) % 3;
            double ab[3];
            LayEdge *E = &e[3 * k + (size_t)j];
            lay_sub(P[a], P[b], ab);
            E->lo = T[a] < T[b] ? T[a] : T[b]; E->hi = T[a] < T[b] ? T[b] : T[a];
            E->w = wgt[j]; E->len = sqrt(lay_dot(ab, ab));
            E->area = scale * (T[a] < T[b] ? 1.0 : -1.0);   /* the triangle runs a -> b here */
        }
    }
    if (cs->nt) qsort(e, cs->nt * 3, sizeof *e, lay_edge_cmp);
    for (k = 0; k < cs->nt * 3; k++) {
        if (w && e[w - 1].lo == e[k].lo && e[w - 1].hi == e[k].hi) { e[w - 1].w += e[k].w; e[w - 1].area += e[k].area; }
        else e[w++] = e[k];
    }
    m->ne = w; m->edge = e;
    m->afirst = (uint32_t *)calloc(m->np + 1, sizeof *m->afirst); m->ato = (int32_t *)malloc((w ? w : 1) * 2 * sizeof *m->ato);
    m->aedge = (uint32_t *)malloc((w ? w : 1) * 2 * sizeof *m->aedge); at = (uint32_t *)malloc((m->np ? m->np : 1) * sizeof *at);
    if (!m->afirst || !m->ato || !m->aedge || !at) { free(at); lay_mesh_free(m); return -1; }
    for (k = 0; k < w; k++) { m->afirst[e[k].lo + 1]++; m->afirst[e[k].hi + 1]++; }
    for (k = 0; k < m->np; k++) m->afirst[k + 1] += m->afirst[k];
    memcpy(at, m->afirst, m->np * sizeof *at);
    for (k = 0; k < w; k++) {
        m->ato[at[e[k].lo]] = e[k].hi; m->aedge[at[e[k].lo]++] = (uint32_t)k;
        m->ato[at[e[k].hi]] = e[k].lo; m->aedge[at[e[k].hi]++] = (uint32_t)k;
    }
    free(at);
    return 0;
}

/* ---- a binary heap of (distance, vertex) ---------------------------------------------------------------------------- */
typedef struct LayHeapItem { double d; int32_t v; } LayHeapItem;
typedef struct LayHeap { LayHeapItem *a; size_t n, cap; } LayHeap;

static int lay_heap_push(LayHeap *h, double d, int32_t v)
{
    size_t i = 0;
    if (h->n == h->cap) {
        const size_t nc = h->cap ? h->cap * 2 : 1024;
        LayHeapItem *na = (LayHeapItem *)realloc(h->a, nc * sizeof *na);
        if (!na) return -1;
        h->a = na; h->cap = nc;
    }
    i = h->n++;
    while (i > 0 && h->a[(i - 1) / 2].d > d) { h->a[i] = h->a[(i - 1) / 2]; i = (i - 1) / 2; }
    h->a[i].d = d; h->a[i].v = v;
    return 0;
}

static LayHeapItem lay_heap_pop(LayHeap *h)
{
    const LayHeapItem top = h->a[0], last = h->a[--h->n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= h->n) break;
        if (c + 1 < h->n && h->a[c + 1].d < h->a[c].d) c++;
        if (h->a[c].d >= last.d) break;
        h->a[i] = h->a[c]; i = c;
    }
    if (h->n) h->a[i] = last;
    return top;
}

/* ---- the openings of the target onto the empty canvas --------------------------------------------------------------- */
typedef struct LayWork {
    const CutSurface *cs;
    const CloseupRidgegrowGrid *g;
    const SheetLayOpts *o;
    LayMesh mesh;
    uint8_t *fix;             /* [np] 0 free, 1 pinned to the sheet, 2 pinned to an opening's line */
    uint8_t *used;            /* [np] in a triangle */
    double *cu, *cv;          /* [np] the canvas position (px) of pinned and solved patches */
    uint8_t *have;            /* [np] cu, cv are set */
    double turn;              /* +1 / -1: the canvas direction (-dv, du) is the surface direction n x t, or its opposite */
    double sense;             /* +1 / -1: the canvas's turning sense against the mesh's triangles' */
} LayWork;

static inline void lay_cell_uv(const CloseupRidgegrowGrid *g, size_t k, double *u, double *v)
{
    *u = g->u0 + ((double)(k % g->W) + 0.5) * g->cell; *v = g->v0 + ((double)(k / g->W) + 0.5) * g->cell;
}

/* the canvas position of point c beside known cell k: the cell's own, moved by the point's offset along the lattice's two
 * directions there (the lattice steps to the cell's known neighbours) */
static void lay_face_uv(const CloseupRidgegrowGrid *g, size_t k, const double c[3], float *u, float *v)
{
    const size_t i = k % g->W, j = k / g->W;
    const float *P = &g->pos[3 * k];
    const int l = i > 0 && g->state[k - 1] == 1, r = i + 1 < g->W && g->state[k + 1] == 1;
    const int dn = j > 0 && g->state[k - g->W] == 1, up = j + 1 < g->H && g->state[k + g->W] == 1;
    double d[3], tu[3] = { 0, 0, 0 }, tv[3] = { 0, 0, 0 }, cu = 0.0, cv = 0.0, a = 0.0, b = 0.0, e = 0.0, f1 = 0.0, f2 = 0.0, det = 0.0, di = 0.0, dj = 0.0;
    int q = 0;
    lay_cell_uv(g, k, &cu, &cv);
    for (q = 0; q < 3; q++) {
        d[q] = c[q] - P[q];
        if (l || r) tu[q] = ((double)(r ? g->pos[3 * (k + 1) + (size_t)q] : P[q]) - (double)(l ? g->pos[3 * (k - 1) + (size_t)q] : P[q])) / (double)(l + r);
        if (dn || up) tv[q] = ((double)(up ? g->pos[3 * (k + g->W) + (size_t)q] : P[q]) - (double)(dn ? g->pos[3 * (k - g->W) + (size_t)q] : P[q])) / (double)(dn + up);
    }
    a = lay_dot(tu, tu); b = lay_dot(tu, tv); e = lay_dot(tv, tv); f1 = lay_dot(d, tu); f2 = lay_dot(d, tv);
    det = a * e - b * b;
    if (a > 1e-6 && e > 1e-6 && det > 1e-3 * a * e) { di = (f1 * e - f2 * b) / det; dj = (f2 * a - f1 * b) / det; }
    else if (a > 1e-6) di = f1 / a;
    else if (e > 1e-6) dj = f2 / e;
    if (di > 1.5) di = 1.5;
    if (di < -1.5) di = -1.5;
    if (dj > 1.5) dj = 1.5;
    if (dj < -1.5) dj = -1.5;
    *u = (float)(cu + di * g->cell); *v = (float)(cv + dj * g->cell);
}

/* m x = b for a symmetric 3x3 m = (zz, zy, zx, yy, yx, xx); 0 when m is singular */
static int lay_solve3(const double m[6], const double b[3], double x[3])
{
    const double c00 = m[3] * m[5] - m[4] * m[4], c01 = m[2] * m[4] - m[1] * m[5], c02 = m[1] * m[4] - m[2] * m[3];
    const double c11 = m[0] * m[5] - m[2] * m[2], c12 = m[1] * m[2] - m[0] * m[4], c22 = m[0] * m[3] - m[1] * m[1];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (fabs(det) < 1e-300) return 0;
    x[0] = (c00 * b[0] + c01 * b[1] + c02 * b[2]) / det;
    x[1] = (c01 * b[0] + c11 * b[1] + c12 * b[2]) / det;
    x[2] = (c02 * b[0] + c12 * b[1] + c22 * b[2]) / det;
    return 1;
}

static inline int lay_open(const CloseupRidgegrowGrid *g, size_t k) { return g->target[k] && g->state[k] != 1; }

/* breadth first over the cells marked `in` == id from `from` (8-connected); parent (grid-sized, -1 outside the walk) is
 * filled; returns the last cell reached */
static size_t lay_walk(const CloseupRidgegrowGrid *g, const int32_t *in, int32_t id, size_t from, int32_t *parent, uint32_t *queue)
{
    size_t head = 0, tail = 0, last = from;
    queue[tail++] = (uint32_t)from; parent[from] = (int32_t)from;
    while (head < tail) {
        const size_t k = queue[head++];
        const long i = (long)(k % g->W), j = (long)(k / g->W);
        long di = 0, dj = 0;
        last = k;
        for (dj = -1; dj <= 1; dj++) for (di = -1; di <= 1; di++) {
            const long ni = i + di, nj = j + dj;
            size_t n = 0;
            if ((!di && !dj) || ni < 0 || nj < 0 || (size_t)ni >= g->W || (size_t)nj >= g->H) continue;
            n = (size_t)nj * g->W + (size_t)ni;
            if (in[n] != id || parent[n] >= 0) continue;
            parent[n] = (int32_t)k; queue[tail++] = (uint32_t)n;
        }
    }
    return last;
}

/* the known cell nearest cell k within LAY_ANCHOR_CELLS; SIZE_MAX: none */
static size_t lay_anchor(const CloseupRidgegrowGrid *g, size_t k)
{
    const long i = (long)(k % g->W), j = (long)(k / g->W);
    long di = 0, dj = 0, best = -1, bd = 0;
    for (dj = -LAY_ANCHOR_CELLS; dj <= LAY_ANCHOR_CELLS; dj++) for (di = -LAY_ANCHOR_CELLS; di <= LAY_ANCHOR_CELLS; di++) {
        const long ni = i + di, nj = j + dj, d = di * di + dj * dj;
        if (ni < 0 || nj < 0 || (size_t)ni >= g->W || (size_t)nj >= g->H) continue;
        if (g->state[(size_t)nj * g->W + (size_t)ni] != 1) continue;
        if (best < 0 || d < bd) { best = nj * (long)g->W + ni; bd = d; }
    }
    return best < 0 ? SIZE_MAX : (size_t)best;
}

/* the patch at a known cell: the meshed patch whose centre lies nearest the cell's position; -1: none */
static int32_t lay_patch_at(const LayWork *w, size_t cell)
{
    const float *P = &w->g->pos[3 * cell];
    double best = DBL_MAX;
    int32_t at = -1;
    size_t c = 0;
    for (c = 0; c < w->cs->np; c++) {
        const float *Q = &w->cs->pv[3 * c];
        const double d = ((double)Q[0] - P[0]) * ((double)Q[0] - P[0]) + ((double)Q[1] - P[1]) * ((double)Q[1] - P[1]) + ((double)Q[2] - P[2]) * ((double)Q[2] - P[2]);
        if (!w->used[c] || d >= best) continue;
        best = d; at = (int32_t)c;
    }
    return at;
}

/* The sheet's rim for an opening's two ends: where the free surface meets the sheet.  A rim patch is pinned to the sheet
 * and has a free patch beside it on the mesh; the two chosen -- *pa for (u1, v1), *pb for (u2, v2) -- border ONE piece of
 * free surface (free patches joined through free patches): of all pieces, the pair whose two distances from the two
 * points add up to the least, and to no more than `reach` canvas px.  Then a way over free surface joins them.  (A piece
 * need not come up to both ends: the free papyrus of a bay may meet one shore only farther in, see
 * SHEET_LAY_MOUTH_RIM_REACH; the opening is then closed from the one tip to where the papyrus does meet the other shore.)
 * (The known cell nearest an opening's end is on the canvas's edge of the sheet, not
 * always on such a rim.  Measured 2026-11-11, PHerc0358 bc1467, round 2 of run bayK11: the sheet is a ring round the
 * scroll's core, cut open on the canvas, and beside the left lobe's tip the papyrus is the sheet's own far side, pinned
 * 6,000 px away; the bay's free surface, 167,017 patches, came no nearer than 62 voxels, and the free patches at the tip
 * were another piece, behind the way of the opening next to it.  The bay's mouth of 2,870 px stayed open.)
 * The two rims of a pair lie at least half the points' distance apart on the canvas: a piece's rim nearest BOTH points
 * can be one spot (the papyrus begins farther up the far shore than the opening is wide: the selftest's bay), and then
 * the rim nearest each point among those that far from the other's is taken (far1, alt1; far2, alt2).
 * piece, queue [np]; near1, near2, far1, far2 [np] (squared px, per piece); at1, at2, alt1, alt2 [np]: work arrays.
 * 0 found; 1 no rim within `reach` of the first point, 2 of the second, 3 of neither, 4 the rims in reach border no common
 * piece of free surface */
static int lay_rim_pair(const LayWork *w, double u1, double v1, double u2, double v2, double reach, int by_reach, int32_t *piece, int32_t *queue,
                        double *near1, double *near2, int32_t *at1, int32_t *at2, double *far1, double *far2, int32_t *alt1, int32_t *alt2,
                        int32_t *pa, int32_t *pb)
{
    /* by_reach 0: the rule of 2026-11-11 afternoon, as it was -- each rim within `reach` px of its own point, the pair with
     * the least sum of squared distances; 1: the two rims together within `reach`, taken apart from each other */
    const size_t np = w->cs->np;
    const double r2 = reach * reach;
    const double apart2 = 0.25 * ((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2));
    size_t c = 0, npiece = 0, p = 0;
    double best = DBL_MAX;
    int any1 = 0, any2 = 0;
    *pa = *pb = -1;
    for (c = 0; c < np; c++) piece[c] = -1;
    for (c = 0; c < np; c++) {
        size_t head = 0, tail = 0;
        if (w->fix[c] != 0 || !w->used[c] || piece[c] >= 0) continue;
        piece[c] = (int32_t)npiece; queue[tail++] = (int32_t)c;
        while (head < tail) {
            const int32_t v = queue[head++];
            uint32_t e = 0;
            for (e = w->mesh.afirst[v]; e < w->mesh.afirst[v + 1]; e++) {
                const int32_t t = w->mesh.ato[e];
                if (w->fix[t] != 0 || !w->used[t] || piece[t] >= 0) continue;
                piece[t] = (int32_t)npiece; queue[tail++] = t;
            }
        }
        npiece++;
    }
    for (p = 0; p < npiece; p++) { near1[p] = near2[p] = DBL_MAX; at1[p] = at2[p] = -1; }
    for (c = 0; c < np; c++) {
        const double d1 = (w->cu[c] - u1) * (w->cu[c] - u1) + (w->cv[c] - v1) * (w->cv[c] - v1);
        const double d2 = (w->cu[c] - u2) * (w->cu[c] - u2) + (w->cv[c] - v2) * (w->cv[c] - v2);
        uint32_t e = 0;
        if (w->fix[c] != 1 || !w->used[c]) continue;
        for (e = w->mesh.afirst[c]; e < w->mesh.afirst[c + 1]; e++) {
            const int32_t q = piece[w->mesh.ato[e]];
            if (q < 0) continue;
            if (d1 <= r2) any1 = 1;
            if (d2 <= r2) any2 = 1;
            if ((by_reach || d1 <= r2) && d1 < near1[q]) { near1[q] = d1; at1[q] = (int32_t)c; }
            if ((by_reach || d2 <= r2) && d2 < near2[q]) { near2[q] = d2; at2[q] = (int32_t)c; }
        }
    }
    if (!by_reach) {
        for (p = 0; p < npiece; p++) {
            if (at1[p] < 0 || at2[p] < 0 || at1[p] == at2[p] || near1[p] + near2[p] >= best) continue;
            best = near1[p] + near2[p]; *pa = at1[p]; *pb = at2[p];
        }
        if (*pa >= 0) return 0;
        return !any1 && !any2 ? 3 : !any1 ? 1 : !any2 ? 2 : 4;
    }
    /* a piece's rim nearest each point among its rims at least `apart` from its rim nearest the other point */
    for (p = 0; p < npiece; p++) { far1[p] = far2[p] = DBL_MAX; alt1[p] = alt2[p] = -1; }
    for (c = 0; c < np; c++) {
        const double d1 = (w->cu[c] - u1) * (w->cu[c] - u1) + (w->cv[c] - v1) * (w->cv[c] - v1);
        const double d2 = (w->cu[c] - u2) * (w->cu[c] - u2) + (w->cv[c] - v2) * (w->cv[c] - v2);
        uint32_t e = 0;
        if (w->fix[c] != 1 || !w->used[c]) continue;
        for (e = w->mesh.afirst[c]; e < w->mesh.afirst[c + 1]; e++) {
            const int32_t q = piece[w->mesh.ato[e]];
            if (q < 0) continue;
            if (d1 < far1[q]) {
                const int32_t o = at2[q];
                if ((w->cu[c] - w->cu[o]) * (w->cu[c] - w->cu[o]) + (w->cv[c] - w->cv[o]) * (w->cv[c] - w->cv[o]) >= apart2) { far1[q] = d1; alt1[q] = (int32_t)c; }
            }
            if (d2 < far2[q]) {
                const int32_t o = at1[q];
                if ((w->cu[c] - w->cu[o]) * (w->cu[c] - w->cu[o]) + (w->cv[c] - w->cv[o]) * (w->cv[c] - w->cv[o]) >= apart2) { far2[q] = d2; alt2[q] = (int32_t)c; }
            }
        }
    }
    for (p = 0; p < npiece; p++) {
        /* the two pairs: (the rim nearest the first point, the rim nearest the second apart from it) and the other way
         * round; where the two nearest rims are themselves apart, both pairs are that one */
        double sum = 0.0;
        if (at1[p] < 0 || at2[p] < 0) continue;
        if (alt2[p] >= 0) {
            sum = sqrt(near1[p]) + sqrt(far2[p]);
            if (sum <= reach && sum < best) { best = sum; *pa = at1[p]; *pb = alt2[p]; }
        }
        if (alt1[p] >= 0) {
            sum = sqrt(far1[p]) + sqrt(near2[p]);
            if (sum <= reach && sum < best) { best = sum; *pa = alt1[p]; *pb = at2[p]; }
        }
    }
    if (*pa >= 0) return 0;
    return !any1 && !any2 ? 3 : !any1 ? 1 : !any2 ? 2 : 4;
}

/* After lay_rim_pair found no pair: the pieces of free surface that meet the sheet, those whose rims lie nearest the two
 * ends first (at most LAY_RIM_REPORT of them), one line to stderr -- how large each is and how far its rim lies from each
 * end.  count [np]: work array (lay_rim_pair's queue will do). */
#define LAY_RIM_REPORT 6
static void lay_rim_report(const LayWork *w, const int32_t *piece, int32_t *count, const double *near1, const double *near2,
                           const int32_t *at1, const int32_t *at2)
{
    const size_t np = w->cs->np;
    size_t c = 0, npiece = 0, shown = 0, with_rim = 0;
    for (c = 0; c < np; c++) if (piece[c] >= 0 && (size_t)piece[c] + 1 > npiece) npiece = (size_t)piece[c] + 1;
    for (c = 0; c < npiece; c++) count[c] = 0;
    for (c = 0; c < np; c++) if (piece[c] >= 0) count[piece[c]]++;
    for (c = 0; c < npiece; c++) if (at1[c] >= 0 && at2[c] >= 0) with_rim++;
    fprintf(stderr, "[sheet_lay]   free surface in %zu pieces, %zu of them meet the sheet; nearest the two ends:", npiece, with_rim);
    for (shown = 0; shown < LAY_RIM_REPORT; shown++) {
        size_t best = SIZE_MAX;
        double bs = DBL_MAX;
        for (c = 0; c < npiece; c++) {
            const double s = at1[c] >= 0 && at2[c] >= 0 && count[c] >= 0 ? sqrt(near1[c]) + sqrt(near2[c]) : DBL_MAX;
            if (s < bs) { bs = s; best = c; }
        }
        if (best == SIZE_MAX) break;
        fprintf(stderr, " [%d patches: %.0f px from the first end, %.0f px from the second%s]", (int)count[best], sqrt(near1[best]),
                sqrt(near2[best]), at1[best] == at2[best] ? ", at one patch" : "");
        count[best] = -1;                                  /* shown */
    }
    fprintf(stderr, "\n");
}

/* the known cell an opening's line ends on, under a rim patch at the canvas place (u, v): of the known cells within
 * LAY_RIM_CELLS of that place, the one nearest the opening's end cell `end` when the end lies within that window (the rim
 * is at the opening's end: the line ends at the sheet's canvas edge there); else the cell of the sheet's edge (a known
 * cell beside one that is not) nearest the patch's own place -- the rim is where the free surface meets the sheet farther
 * along the shore, and a cell nearer the opening's end would lie up to the window's 16 px away from the papyrus the way
 * starts on (the selftest's bay whose papyrus begins 120 px up the far shore: cells laid up to 10 voxels off).
 * SIZE_MAX: none (the line then ends at the patch's own place) */
static size_t lay_rim_cell(const CloseupRidgegrowGrid *g, double u, double v, size_t end, int by_reach)
{
    const long ci = (long)floor((u - g->u0) / g->cell), cj = (long)floor((v - g->v0) / g->cell);
    const long ei = (long)(end % g->W), ej = (long)(end / g->W);
    const int at_end = !by_reach || (labs(ei - ci) <= LAY_RIM_CELLS && labs(ej - cj) <= LAY_RIM_CELLS);   /* by radius: as it was */
    long di = 0, dj = 0, best = -1, bd = 0;
    for (dj = -LAY_RIM_CELLS; dj <= LAY_RIM_CELLS; dj++) for (di = -LAY_RIM_CELLS; di <= LAY_RIM_CELLS; di++) {
        const long ni = ci + di, nj = cj + dj;
        const long d = at_end ? (ni - ei) * (ni - ei) + (nj - ej) * (nj - ej) : di * di + dj * dj;
        size_t n = 0;
        if (ni < 0 || nj < 0 || (size_t)ni >= g->W || (size_t)nj >= g->H) continue;
        n = (size_t)nj * g->W + (size_t)ni;
        if (g->state[n] != 1) continue;
        if (!at_end) {                                   /* a cell of the sheet's edge only */
            const int edge = ni == 0 || nj == 0 || (size_t)ni + 1 == g->W || (size_t)nj + 1 == g->H ||
                             g->state[n - 1] != 1 || g->state[n + 1] != 1 || g->state[n - g->W] != 1 || g->state[n + g->W] != 1;
            if (!edge) continue;
        }
        if (best < 0 || d < bd) { best = (long)n; bd = d; }
    }
    return best < 0 ? SIZE_MAX : (size_t)best;
}

/* Does the canvas place (u0, v0) of a patch of the sheet see the point (u1, v1) of an opening's line across the opening's
 * own bay?  The straight line between them leaves the sheet once: after at most LAY_SEE_LEAD cells that are not target
 * cells (the patch lies a few voxels in from the sheet's edge) it runs over target cells to its end, but for a tenth of
 * them at most (a speck of sheet in the bay) and its last LAY_SEE_END cells (the opening's line runs along the target's
 * border).  It does not cross the sheet, nor canvas outside the target.  The sheet wraps round the scroll, and a free
 * patch's nearest patch of the sheet over the free surface may be pinned on the far side of the canvas; such a patch does
 * not see the line. */
#define LAY_SEE_LEAD 12
#define LAY_SEE_END 2
static int lay_sees(const CloseupRidgegrowGrid *g, double u0, double v0, double u1, double v1)
{
    const double len = hypot(u1 - u0, v1 - v0);
    const long n = (long)ceil(len / g->cell);
    long s = 0, lead = 0, off = 0, rest = 0;
    int out = 0;
    for (s = 0; s + LAY_SEE_END <= n; s++) {
        const double f = n > 0 ? (double)s / (double)n : 0.0, u = u0 + f * (u1 - u0), v = v0 + f * (v1 - v0);
        const double fi = floor((u - g->u0) / g->cell), fj = floor((v - g->v0) / g->cell);
        const int target = fi >= 0.0 && fj >= 0.0 && fi < (double)g->W && fj < (double)g->H && g->target[(size_t)fj * g->W + (size_t)fi] != 0;
        if (!out) {
            if (target) out = 1;
            else if (++lead > LAY_SEE_LEAD) return 0;
            continue;
        }
        rest++;
        off += !target;
    }
    return off * 10 <= rest;
}

/* The sheet's own map from the scroll to the canvas round a pinned patch r: the 2 x 3 matrix that carries a step in the
 * scroll (z, y, x) to a step on the canvas, fitted by least squares to the pinned patches within three steps of r; a step
 * along the patch's normal moves nothing (which also keeps the fit of full rank on a flat piece of sheet).  1 and fr[6]
 * (u's row, then v's); 0 with fewer than three such patches beside r, or when they lie on one line. */
static int lay_rim_frame(const LayWork *w, int32_t r, double fr[6])
{
    enum { LAY_FRAME_MAX = 96 };
    int32_t ring[LAY_FRAME_MAX];
    size_t n = 0, head = 0, k = 0, level_end = 0;
    int level = 0, q = 0;
    double m[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, bu[3] = { 0.0, 0.0, 0.0 }, bv[3] = { 0.0, 0.0, 0.0 }, scale = 0.0, nrm[3], nl = 0.0;
    ring[n++] = r;
    for (level = 0; level < 3; level++) {
        level_end = n;
        for (; head < level_end; head++) {
            uint32_t e = 0;
            for (e = w->mesh.afirst[ring[head]]; e < w->mesh.afirst[ring[head] + 1] && n < LAY_FRAME_MAX; e++) {
                const int32_t t = w->mesh.ato[e];
                int seen = 0;
                if (w->fix[t] != 1 || !w->used[t]) continue;
                for (k = 0; k < n; k++) if (ring[k] == t) { seen = 1; break; }
                if (!seen) ring[n++] = t;
            }
        }
    }
    if (n < 4) return 0;
    for (k = 1; k < n; k++) {
        const float *P = &w->cs->pv[3 * (size_t)ring[k]], *R = &w->cs->pv[3 * (size_t)r];
        const double x[3] = { (double)P[0] - R[0], (double)P[1] - R[1], (double)P[2] - R[2] };
        const double du = w->cu[ring[k]] - w->cu[r], dv = w->cv[ring[k]] - w->cv[r];
        m[0] += x[0] * x[0]; m[1] += x[0] * x[1]; m[2] += x[0] * x[2]; m[3] += x[1] * x[1]; m[4] += x[1] * x[2]; m[5] += x[2] * x[2];
        for (q = 0; q < 3; q++) { bu[q] += x[q] * du; bv[q] += x[q] * dv; }
        scale += x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    }
    for (q = 0; q < 3; q++) nrm[q] = (double)w->cs->pn[3 * (size_t)r + (size_t)q];
    nl = sqrt(lay_dot(nrm, nrm));
    if (!(nl > 1e-9) || !(scale > 0.0)) return 0;
    for (q = 0; q < 3; q++) nrm[q] /= nl;
    m[0] += scale * nrm[0] * nrm[0]; m[1] += scale * nrm[0] * nrm[1]; m[2] += scale * nrm[0] * nrm[2];
    m[3] += scale * nrm[1] * nrm[1]; m[4] += scale * nrm[1] * nrm[2]; m[5] += scale * nrm[2] * nrm[2];
    return lay_solve3(m, bu, fr) && lay_solve3(m, bv, fr + 3);
}

/* Closes every opening of at least o->mouth_cells cells: the shortest way over the free patches between the sheet's rim
 * at its two ends is pinned to the straight line between the known cells there, by arc length -- or, with o->mouth_depth,
 * to the line that follows the papyrus where the papyrus does not reach the straight one.  0 or -1 (memory) */
static int lay_mouths(LayWork *w, SheetLayStats *st)
{
    const CloseupRidgegrowGrid *g = w->g;
    const size_t nn = g->W * g->H, np = w->cs->np;
    int32_t *in = (int32_t *)malloc((nn ? nn : 1) * sizeof *in), *parent = (int32_t *)malloc((nn ? nn : 1) * sizeof *parent);
    uint32_t *queue = NULL;
    double *dist = (double *)malloc((np ? np : 1) * sizeof *dist);
    int32_t *prev = (int32_t *)malloc((np ? np : 1) * sizeof *prev);
    uint8_t *role = (uint8_t *)calloc(np ? np : 1, 1);
    int32_t *cand = (int32_t *)malloc((np ? np : 1) * sizeof *cand);
    int32_t *piece = NULL, *pq = NULL, *at1 = NULL, *at2 = NULL, *alt1 = NULL, *alt2 = NULL;   /* lay_rim_pair's work arrays (a rim radius only) */
    double *near1 = NULL, *near2 = NULL, *far1 = NULL, *far2 = NULL;
    double *rimd = NULL;                             /* mouth_depth: a free patch's distance over the free surface from the sheet */
    int32_t *rims = NULL;                            /* ... and the sheet's patch it is measured from */
    LayHeap heap;
    size_t k = 0, nm = 0;
    int32_t ncomp = 0, id = 0;
    int rc = -1;
    memset(&heap, 0, sizeof heap);
    if (!in || !parent || !dist || !prev || !role || !cand) goto out;
    if (w->o->mouth_depth) {
        rimd = (double *)malloc((np ? np : 1) * sizeof *rimd); rims = (int32_t *)malloc((np ? np : 1) * sizeof *rims);
        if (!rimd || !rims) goto out;
    }
    if (w->o->mouth_rim_px > 0.0) {
        piece = (int32_t *)malloc((np ? np : 1) * sizeof *piece); pq = (int32_t *)malloc((np ? np : 1) * sizeof *pq);
        at1 = (int32_t *)malloc((np ? np : 1) * sizeof *at1); at2 = (int32_t *)malloc((np ? np : 1) * sizeof *at2);
        near1 = (double *)malloc((np ? np : 1) * sizeof *near1); near2 = (double *)malloc((np ? np : 1) * sizeof *near2);
        alt1 = (int32_t *)malloc((np ? np : 1) * sizeof *alt1); alt2 = (int32_t *)malloc((np ? np : 1) * sizeof *alt2);
        far1 = (double *)malloc((np ? np : 1) * sizeof *far1); far2 = (double *)malloc((np ? np : 1) * sizeof *far2);
        if (!piece || !pq || !at1 || !at2 || !near1 || !near2 || !alt1 || !alt2 || !far1 || !far2) goto out;
    }
    for (k = 0; k < nn; k++) {
        const size_t i = k % g->W, j = k / g->W;
        int m = 0;
        in[k] = -1; parent[k] = -1;
        if (!lay_open(g, k)) continue;
        if (i == 0 || j == 0 || i + 1 == g->W || j + 1 == g->H) m = 1;
        else {
            const size_t nb[4] = { k - 1, k + 1, k - g->W, k + g->W };
            int q = 0;
            for (q = 0; q < 4; q++) if (!g->target[nb[q]] && g->state[nb[q]] != 1) m = 1;
        }
        if (m && w->o->mouth_shore > 0) {            /* at the sheet the opening ends: a mouth cell beside a known cell is shore */
            const long r = w->o->mouth_shore;
            long di = 0, dj = 0;
            for (dj = -r; dj <= r && m; dj++) for (di = -r; di <= r; di++) {
                const long ni = (long)i + di, nj = (long)j + dj;
                if (ni < 0 || nj < 0 || (size_t)ni >= g->W || (size_t)nj >= g->H) continue;
                if (g->state[(size_t)nj * g->W + (size_t)ni] == 1) { m = 0; break; }
            }
        }
        if (m) { in[k] = -2; nm++; }                 /* a mouth cell, not yet in a component */
    }
    queue = (uint32_t *)malloc((nm ? nm : 1) * sizeof *queue);
    if (!queue) goto out;
    for (k = 0; k < nn; k++) {                       /* components: relabel -2 -> id */
        size_t head = 0, tail = 0;
        if (in[k] != -2) continue;
        id = ncomp++;
        in[k] = id; queue[tail++] = (uint32_t)k;
        while (head < tail) {
            const size_t c = queue[head++];
            const long i = (long)(c % g->W), j = (long)(c / g->W);
            long di = 0, dj = 0;
            for (dj = -1; dj <= 1; dj++) for (di = -1; di <= 1; di++) {
                const long ni = i + di, nj = j + dj;
                size_t n = 0;
                if (ni < 0 || nj < 0 || (size_t)ni >= g->W || (size_t)nj >= g->H) continue;
                n = (size_t)nj * g->W + (size_t)ni;
                if (in[n] != -2) continue;
                in[n] = id; queue[tail++] = (uint32_t)n;
            }
        }
        if (tail < (size_t)w->o->mouth_cells) continue;
        st->mouths++;
        {   /* its two ends, the line between them, the known cells they hang on */
            size_t e1 = 0, e2 = 0, A = 0, B = 0, c = 0, npath = 0, q = 0, visited = tail;
            double au = 0, av = 0, bu = 0, bv = 0, total = 0.0, found_d = 0.0;
            double end_a[3] = { 0.0, 0.0, 0.0 }, end_b[3] = { 0.0, 0.0, 0.0 };   /* the two ends' places in the scroll */
            double *line = NULL, *cum = NULL;
            int32_t found = -1, pa = -1, pb = -1, rim_a = -1, rim_b = -1;
            e1 = lay_walk(g, in, id, k, parent, queue);
            for (q = 0; q < visited; q++) parent[queue[q]] = -1;
            e2 = lay_walk(g, in, id, e1, parent, queue);
            for (c = e2; ; c = (size_t)parent[c]) { npath++; if ((size_t)parent[c] == c) break; }
            line = (double *)malloc((npath + 2) * 2 * sizeof *line); cum = (double *)malloc((npath + 2) * sizeof *cum);
            if (!line || !cum) { free(line); free(cum); goto out; }
            q = npath;                                   /* the line runs e1 .. e2: the parents lead from e2 back to e1 */
            for (c = e2; ; c = (size_t)parent[c]) { lay_cell_uv(g, c, &line[2 * q], &line[2 * q + 1]); q--; if ((size_t)parent[c] == c) break; }
            for (q = 0; q < visited; q++) parent[queue[q]] = -1;
            npath = 0;                                   /* the opening's line: straight between its two ends' anchors (its mouth cells may wander) */
            /* the ends of the way: with a rim radius, the sheet's rim nearest the opening's two end cells (the line then runs
             * between those patches' own canvas places); without, the patches at the known cells nearest them */
            if (w->o->mouth_rim_px > 0.0) {
                static const char *const why_not[5] = { "", "no free surface meets the sheet in reach of its first end", "no free surface meets the "
                                                        "sheet in reach of its second end", "no free surface meets the sheet in reach of either end",
                                                        "the free surface at its two ends is not one piece" };
                const int by_reach = w->o->mouth_rim_reach > 0.0;
                double reach = w->o->mouth_rim_px;       /* by radius: each rim within mouth_rim_px of its end */
                int why = 0;
                lay_cell_uv(g, e1, &au, &av); lay_cell_uv(g, e2, &bu, &bv);
                if (by_reach) {   /* the two rims together: twice the px floor, or the opening's own width times mouth_rim_reach */
                    reach = 2.0 * w->o->mouth_rim_px;
                    if (w->o->mouth_rim_reach * hypot(au - bu, av - bv) > reach) reach = w->o->mouth_rim_reach * hypot(au - bu, av - bv);
                }
                why = lay_rim_pair(w, au, av, bu, bv, reach, by_reach, piece, pq, near1, near2, at1, at2, far1, far2, alt1, alt2, &rim_a, &rim_b);
                if (why == 0 && 2.0 * hypot(w->cu[rim_a] - w->cu[rim_b], w->cv[rim_a] - w->cv[rim_b]) < hypot(au - bu, av - bv))
                    why = 4;      /* the common piece meets the sheet at one spot between the ends, not at them: no line of this opening */
                if (why != 0) {
                    st->mouths_no_rim++;
                    fprintf(stderr, "[sheet_lay] opening %zu: %zu cells from (%.0f, %.0f) to (%.0f, %.0f): %s (%s within %.0f px); left open\n",
                            st->mouths, tail, au, av, bu, bv, why_not[why], by_reach ? "the two rims together" : "each rim", reach);
                    lay_rim_report(w, piece, pq, near1, near2, at1, at2);
                    free(line); free(cum); continue;
                }
                pa = rim_a; pb = rim_b;
                /* the line's ends: under each rim patch, the known cell nearest the opening's end (the sheet's canvas edge
                 * there); a patch with no known cell under it gives its own place */
                A = lay_rim_cell(g, w->cu[pa], w->cv[pa], e1, by_reach); B = lay_rim_cell(g, w->cu[pb], w->cv[pb], e2, by_reach);
                if (A != SIZE_MAX && B != SIZE_MAX && A != B) {
                    lay_cell_uv(g, A, &au, &av); lay_cell_uv(g, B, &bu, &bv);
                    for (q = 0; q < 3; q++) { end_a[q] = g->pos[3 * A + q]; end_b[q] = g->pos[3 * B + q]; }
                    pa = lay_patch_at(w, A); pb = lay_patch_at(w, B);      /* the way from the patches at those cells: the rim's
                                                                            * own patches lie a few voxels in from the edge */
                } else {
                    au = w->cu[pa]; av = w->cv[pa]; bu = w->cu[pb]; bv = w->cv[pb];
                    for (q = 0; q < 3; q++) { end_a[q] = w->cs->pv[3 * (size_t)pa + q]; end_b[q] = w->cs->pv[3 * (size_t)pb + q]; }
                }
            } else {
                A = lay_anchor(g, e1); B = lay_anchor(g, e2);
                if (A == SIZE_MAX || B == SIZE_MAX || A == B) { free(line); free(cum); continue; }
                lay_cell_uv(g, A, &au, &av); lay_cell_uv(g, B, &bu, &bv);
                pa = lay_patch_at(w, A); pb = lay_patch_at(w, B);
                for (q = 0; q < 3; q++) { end_a[q] = g->pos[3 * A + q]; end_b[q] = g->pos[3 * B + q]; }
            }
            line[0] = au; line[1] = av; line[2 * (npath + 1)] = bu; line[2 * (npath + 1) + 1] = bv;
            cum[0] = 0.0;
            for (q = 1; q < npath + 2; q++) cum[q] = cum[q - 1] + hypot(line[2 * q] - line[2 * q - 2], line[2 * q + 1] - line[2 * q - 1]);
            /* the shortest way over the surface between them: over free patches, and over the sheet's own pinned patches near
             * either end (the ends lie on the sheet's rim) */
            heap.n = 0;
            for (c = 0; c < np; c++) {
                dist[c] = DBL_MAX; prev[c] = -1;
                role[c] = (uint8_t)(w->fix[c] == 1 && w->used[c] && (hypot(w->cu[c] - au, w->cv[c] - av) <= LAY_ANCHOR_PX ||
                                                                   hypot(w->cu[c] - bu, w->cv[c] - bv) <= LAY_ANCHOR_PX));
            }
            if (rim_a >= 0) role[rim_a] = 1;             /* the rim patches themselves: the way to the free surface they border */
            if (rim_b >= 0) role[rim_b] = 1;
            if (pa >= 0 && pb >= 0 && pa != pb) {
                dist[pa] = 0.0;
                if (lay_heap_push(&heap, 0.0, pa) != 0) { free(line); free(cum); goto out; }
            }
            while (heap.n) {
                const LayHeapItem it = lay_heap_pop(&heap);
                uint32_t a = 0;
                if (it.d > dist[it.v]) continue;
                if (it.v == pb) { found = it.v; found_d = it.d; break; }
                for (a = w->mesh.afirst[it.v]; a < w->mesh.afirst[it.v + 1]; a++) {
                    const int32_t t = w->mesh.ato[a];
                    const double d = it.d + w->mesh.edge[w->mesh.aedge[a]].len;
                    if (!(w->fix[t] == 0 || role[t] || t == pb) || d >= dist[t]) continue;
                    dist[t] = d; prev[t] = it.v;
                    if (lay_heap_push(&heap, d, t) != 0) { free(line); free(cum); goto out; }
                }
            }
            if (found >= 0 && found_d > 0.0 && w->o->mouth_way_max > 0.0 && cum[npath + 1] > 0.0 &&
                (found_d > w->o->mouth_way_max * cum[npath + 1] || found_d * w->o->mouth_way_max < cum[npath + 1])) {
                st->mouths_refused++;
                fprintf(stderr, "[sheet_lay] opening %zu: %zu cells from (%.0f, %.0f) to (%.0f, %.0f), %.0f px; the way over the surface %.0f "
                                "vox (%.2f x): out of %.1f x either way; left open\n", st->mouths, tail, au, av, bu, bv, cum[npath + 1], found_d,
                        found_d / cum[npath + 1], w->o->mouth_way_max);
            } else if (found >= 0 && found_d > 0.0) {
                /* the patches of the way, from A to B; their centres zigzag about the straight way, so each is pinned at
                 * its own distance beside the opening's line: its offset, in the surface, from the smoothed way */
                size_t m = 0, i = 0, pinned = 0, moved = 0;
                int32_t p = found, *way = NULL;
                double *pt = NULL, *sm = NULL, *arc = NULL, *adj = NULL, moved_px = 0.0;
                int pass = 0;
                for (p = found; p >= 0; p = prev[p]) m++;
                way = (int32_t *)malloc(m * sizeof *way); pt = (double *)malloc(m * 3 * sizeof *pt); sm = (double *)malloc(m * 3 * sizeof *sm);
                arc = (double *)malloc(m * sizeof *arc);
                if (!way || !pt || !sm || !arc) { free(way); free(pt); free(sm); free(arc); free(line); free(cum); goto out; }
                for (p = found, i = m; p >= 0; p = prev[p]) way[--i] = p;
                for (i = 0; i < m; i++) for (q = 0; q < 3; q++) sm[3 * i + q] = w->cs->pv[3 * (size_t)way[i] + q];
                for (pass = 0; pass < 2; pass++) {             /* the mean over three patches either way, the ends kept */
                    memcpy(pt, sm, m * 3 * sizeof *pt);
                    for (i = 0; i < m; i++) {
                        const size_t r = i < 3 ? i : m - 1 - i < 3 ? m - 1 - i : 3;
                        size_t i2 = 0;
                        for (q = 0; q < 3; q++) sm[3 * i + q] = 0.0;
                        for (i2 = i - r; i2 <= i + r; i2++) for (q = 0; q < 3; q++) sm[3 * i + q] += pt[3 * i2 + q] / (double)(2 * r + 1);
                    }
                }
                /* the curve the opening's line stands for: the smoothed way, carried onto the two known cells (into pt) */
                arc[0] = 0.0;
                for (i = 1; i < m; i++)
                    arc[i] = arc[i - 1] + sqrt((sm[3 * i] - sm[3 * i - 3]) * (sm[3 * i] - sm[3 * i - 3]) + (sm[3 * i + 1] - sm[3 * i - 2]) * (sm[3 * i + 1] - sm[3 * i - 2]) +
                                               (sm[3 * i + 2] - sm[3 * i - 1]) * (sm[3 * i + 2] - sm[3 * i - 1]));
                for (i = 0; i < m; i++) for (q = 0; q < 3; q++) {
                    const double fa = arc[m - 1] > 0.0 ? 1.0 - arc[i] / arc[m - 1] : 1.0;
                    pt[3 * i + q] = sm[3 * i + q] + fa * (end_a[q] - sm[q]) + (1.0 - fa) * (end_b[q] - sm[3 * (m - 1) + q]);
                }
                for (i = 1; i < m; i++)
                    arc[i] = arc[i - 1] + sqrt((pt[3 * i] - pt[3 * i - 3]) * (pt[3 * i] - pt[3 * i - 3]) + (pt[3 * i + 1] - pt[3 * i - 2]) * (pt[3 * i + 1] - pt[3 * i - 2]) +
                                               (pt[3 * i + 2] - pt[3 * i - 1]) * (pt[3 * i + 2] - pt[3 * i - 1]));
                total = cum[npath + 1];
                if (rimd && arc[m - 1] > 0.0 && total > 0.0) {
                    /* every free patch's distance over the free surface from THIS OPENING'S SHORE: from the sheet's rim
                     * patches (a free patch beside them) whose canvas places lie within the line's own length of the line
                     * and see it across the bay's open cells (lay_sees), over the patches' graph as the way itself (up to
                     * 1.41 x a geodesic).  The sheet wraps round the scroll: a free patch at an opening on the canvas's left
                     * edge has its nearest patch of the sheet pinned at the far right */
                    const double abu = bu - au, abv = bv - av, ab2 = abu * abu + abv * abv;
                    heap.n = 0;
                    for (c = 0; c < np; c++) {
                        double t0 = 0.0, qu = 0.0, qv = 0.0;
                        rimd[c] = DBL_MAX; rims[c] = -1;
                        if (w->fix[c] != 1 || !w->used[c]) continue;
                        t0 = ab2 > 0.0 ? ((w->cu[c] - au) * abu + (w->cv[c] - av) * abv) / ab2 : 0.0;
                        t0 = t0 < 0.0 ? 0.0 : t0 > 1.0 ? 1.0 : t0;
                        qu = w->cu[c] - (au + t0 * abu); qv = w->cv[c] - (av + t0 * abv);
                        if (qu * qu + qv * qv > total * total) continue;
                        {
                            uint32_t e = 0;
                            int rim = 0;
                            for (e = w->mesh.afirst[c]; e < w->mesh.afirst[c + 1] && !rim; e++) rim = w->fix[w->mesh.ato[e]] == 0;
                            if (!rim || !lay_sees(g, w->cu[c], w->cv[c], au + t0 * abu, av + t0 * abv)) continue;
                        }
                        rimd[c] = 0.0; rims[c] = (int32_t)c;
                        if (lay_heap_push(&heap, 0.0, (int32_t)c) != 0) { free(way); free(pt); free(sm); free(arc); free(line); free(cum); goto out; }
                    }
                    while (heap.n) {
                        const LayHeapItem it = lay_heap_pop(&heap);
                        uint32_t a = 0;
                        if (it.d > rimd[it.v]) continue;
                        for (a = w->mesh.afirst[it.v]; a < w->mesh.afirst[it.v + 1]; a++) {
                            const int32_t t = w->mesh.ato[a];
                            const double d = it.d + w->mesh.edge[w->mesh.aedge[a]].len;
                            if (w->fix[t] != 0 || d >= rimd[t]) continue;
                            rimd[t] = d; rims[t] = rims[it.v];
                            if (lay_heap_push(&heap, d, t) != 0) { free(way); free(pt); free(sm); free(arc); free(line); free(cum); goto out; }
                        }
                    }
                }
                if (rimd && arc[m - 1] > 0.0 && total > 0.0) {
                    /* mouth_depth: the line follows the papyrus.  Each point of the way has its place on the straight line.
                     * How deep it lies against that line: s = its distance over the free surface from the sheet's nearest
                     * patch, in px of this line, over the canvas distance from that patch to its place on the line (1 or
                     * more: the way is as deep as its line, and stays on it).  Under 1 it is drawn toward its own place by
                     * the sheet's map continued from that patch (lay_rim_frame), by 1 - s^4 of the way: all of it where
                     * the papyrus lies along the shore, none where it spans the opening.  Then the mean over three points
                     * either way (the nearest patch changes from point to point) */
                    const double kappa = arc[m - 1] / total;          /* the way's voxels per px of its line */
                    double *tmp = NULL;
                    adj = (double *)malloc(m * 2 * sizeof *adj); tmp = (double *)malloc(m * 2 * sizeof *tmp);
                    if (!adj || !tmp) { free(adj); free(tmp); free(way); free(pt); free(sm); free(arc); free(line); free(cum); goto out; }
                    for (i = 0; i < m; i++) {
                        const double fl = arc[i] / arc[m - 1], lu0 = au + fl * (bu - au), lv0 = av + fl * (bv - av);
                        const int32_t r = w->fix[way[i]] == 0 ? rims[way[i]] : -1;
                        adj[2 * i] = lu0; adj[2 * i + 1] = lv0;
                        if (r >= 0 && rimd[way[i]] < DBL_MAX) {
                            const double du = lu0 - w->cu[r], dv = lv0 - w->cv[r], len = hypot(du, dv), want = rimd[way[i]] / kappa;
                            if (len > 1e-9 && want < len) {
                                const double sdep = want / len, wgt = 1.0 - sdep * sdep * sdep * sdep;
                                double fr[6], eu = w->cu[r] + du * sdep, ev = w->cv[r] + dv * sdep, go = 0.0;
                                int framed = lay_rim_frame(w, r, fr);
                                if (framed) {
                                    const float *Pw = &w->cs->pv[3 * (size_t)way[i]], *Pr = &w->cs->pv[3 * (size_t)r];
                                    const double x[3] = { (double)Pw[0] - Pr[0], (double)Pw[1] - Pr[1], (double)Pw[2] - Pr[2] };
                                    const double ju = fr[0] * x[0] + fr[1] * x[1] + fr[2] * x[2], jv = fr[3] * x[0] + fr[4] * x[1] + fr[5] * x[2];
                                    /* a continued map that carries the patch over twice its distance over the surface is no
                                     * map of this sheet (the sheet's patches round r do not lie as one piece on the canvas) */
                                    if (hypot(ju, jv) > 2.0 * rimd[way[i]] + 2.0 * LAY_WALL_VOX) framed = 0;
                                    else { eu = w->cu[r] + ju; ev = w->cv[r] + jv; }
                                }
                                {
                                    /* its place at its depth along the direction to the line (su, sv), and, as far as the two
                                     * agree, its place by the continued map: all of the map's within half the depth of it,
                                     * none past one and a half (a map continued from one patch says nothing a thousand
                                     * voxels out) */
                                    const double su = w->cu[r] + du * sdep, sv = w->cv[r] + dv * sdep;
                                    double rho = 0.0;
                                    if (framed && want > 1e-9) {
                                        rho = 1.5 - hypot(eu - su, ev - sv) / want;
                                        rho = rho < 0.0 ? 0.0 : rho > 1.0 ? 1.0 : rho;
                                    }
                                    eu = su + rho * (eu - su); ev = sv + rho * (ev - sv);
                                    adj[2 * i] = lu0 + wgt * (eu - lu0); adj[2 * i + 1] = lv0 + wgt * (ev - lv0);
                                }
                                go = hypot(adj[2 * i] - lu0, adj[2 * i + 1] - lv0);
                                moved++;
                                if (go > moved_px) moved_px = go;
                            }
                        }
                    }
                    for (pass = 0; pass < 2 && moved; pass++) {
                        memcpy(tmp, adj, m * 2 * sizeof *tmp);
                        for (i = 0; i < m; i++) {
                            const size_t r = i < 3 ? i : m - 1 - i < 3 ? m - 1 - i : 3;
                            size_t i2 = 0;
                            adj[2 * i] = adj[2 * i + 1] = 0.0;
                            for (i2 = i - r; i2 <= i + r; i2++) { adj[2 * i] += tmp[2 * i2] / (double)(2 * r + 1); adj[2 * i + 1] += tmp[2 * i2 + 1] / (double)(2 * r + 1); }
                        }
                    }
                    free(tmp);
                    if (!moved) { free(adj); adj = NULL; }           /* the way spans its opening: the straight line, as without */
                }
                /* the free patches of the way and those up to two steps from it: each within LAY_WALL_VOX of the curve is
                 * pinned at its place along the line and its own distance beside it */
                {
                    size_t ncand = 0, at_cand = 0, ring_end = 0;
                    int ring = 0;
                    for (i = 0; i < m; i++) { cand[ncand++] = way[i]; role[way[i]] |= 4u; }
                    for (ring = 0; ring < 2; ring++) {
                        ring_end = ncand;
                        for (; at_cand < ring_end; at_cand++) {
                            uint32_t e = 0;
                            for (e = w->mesh.afirst[cand[at_cand]]; e < w->mesh.afirst[cand[at_cand] + 1]; e++) {
                                const int32_t t2 = w->mesh.ato[e];
                                if (w->fix[t2] != 0 || (role[t2] & 4u)) continue;
                                role[t2] |= 4u; cand[ncand++] = t2;
                            }
                        }
                    }
                    for (at_cand = 0; at_cand < ncand && arc[m - 1] > 0.0; at_cand++) {
                        double best = DBL_MAX, t[3], n[3], side[3], d[3], tl = 0.0, sl = 0.0, off = 0.0, along = 0.0, sc = 0.0, f = 0.0, lu = 0.0, lv = 0.0, ll = 0.0;
                        size_t at = 0, i0 = 0, i1 = 0, seg = 1;
                        p = cand[at_cand];
                        if (w->fix[p] != 0) continue;
                        for (i = 0; i < m; i++) {
                            const double dd = (w->cs->pv[3 * (size_t)p] - pt[3 * i]) * (w->cs->pv[3 * (size_t)p] - pt[3 * i]) +
                                              (w->cs->pv[3 * (size_t)p + 1] - pt[3 * i + 1]) * (w->cs->pv[3 * (size_t)p + 1] - pt[3 * i + 1]) +
                                              (w->cs->pv[3 * (size_t)p + 2] - pt[3 * i + 2]) * (w->cs->pv[3 * (size_t)p + 2] - pt[3 * i + 2]);
                            if (dd < best) { best = dd; at = i; }
                        }
                        if (best > LAY_WALL_VOX * LAY_WALL_VOX) continue;
                        i0 = at > 0 ? at - 1 : at; i1 = at + 1 < m ? at + 1 : at;
                        for (q = 0; q < 3; q++) { t[q] = pt[3 * i1 + q] - pt[3 * i0 + q]; n[q] = w->cs->pn[3 * (size_t)p + q]; d[q] = w->cs->pv[3 * (size_t)p + q] - pt[3 * at + q]; }
                        tl = sqrt(lay_dot(t, t));
                        lay_cross(n, t, side);
                        sl = sqrt(lay_dot(side, side));
                        if (!(tl > 1e-9) || !(sl > 1e-9)) continue;
                        along = lay_dot(d, t) / tl; off = lay_dot(d, side) / sl;
                        sc = (arc[at] + along) / arc[m - 1] * total;
                        if (sc < 0.0 || sc > total) continue;                 /* beside the curve's ends: the sheet's own rim */
                        while (seg < npath + 1 && cum[seg] < sc) seg++;
                        f = cum[seg] > cum[seg - 1] ? (sc - cum[seg - 1]) / (cum[seg] - cum[seg - 1]) : 0.0;
                        lu = line[2 * seg] - line[2 * seg - 2]; lv = line[2 * seg + 1] - line[2 * seg - 1]; ll = hypot(lu, lv);
                        if (!(ll > 1e-9)) continue;
                        w->cu[p] = line[2 * seg - 2] + f * lu + w->turn * off * (-lv / ll);
                        w->cv[p] = line[2 * seg - 1] + f * lv + w->turn * off * (lu / ll);
                        if (adj) {      /* mouth_depth: its place along the line that follows the papyrus, and beside it */
                            const double s3 = arc[at] + along;
                            size_t j0 = along < 0.0 && at > 0 ? at - 1 : at;
                            double f2 = 0.0, au2 = 0.0, av2 = 0.0, al2 = 0.0;
                            while (j0 > 0 && arc[j0] > s3) j0--;
                            while (j0 + 2 < m && arc[j0 + 1] < s3) j0++;
                            if (j0 + 1 >= m) j0 = m - 2;
                            f2 = arc[j0 + 1] > arc[j0] ? (s3 - arc[j0]) / (arc[j0 + 1] - arc[j0]) : 0.0;
                            f2 = f2 < 0.0 ? 0.0 : f2 > 1.0 ? 1.0 : f2;
                            au2 = adj[2 * j0 + 2] - adj[2 * j0]; av2 = adj[2 * j0 + 3] - adj[2 * j0 + 1]; al2 = hypot(au2, av2);
                            if (!(al2 > 1e-9)) { au2 = lu; av2 = lv; al2 = ll; }      /* two points of the line on one spot: the straight line's direction */
                            w->cu[p] = adj[2 * j0] + f2 * (adj[2 * j0 + 2] - adj[2 * j0]) + w->turn * off * (-av2 / al2);
                            w->cv[p] = adj[2 * j0 + 1] + f2 * (adj[2 * j0 + 3] - adj[2 * j0 + 1]) + w->turn * off * (au2 / al2);
                        }
                        w->fix[p] = 2; w->have[p] = 1; pinned++;
                    }
                }
                free(way); free(pt); free(sm); free(arc); free(adj);
                st->mouths_closed++; st->mouth_vertices += pinned;
                st->mouth_moved += moved;
                if (moved_px > st->mouth_moved_px) st->mouth_moved_px = moved_px;
                fprintf(stderr, "[sheet_lay] opening %zu: %zu cells from (%.0f, %.0f) to (%.0f, %.0f), %.0f px; the way over the surface %.0f "
                                "vox (%.2f x), %zu patches pinned to it", st->mouths, tail, au, av, bu, bv, total, found_d,
                        total > 0.0 ? found_d / total : 0.0, pinned);
                if (moved) fprintf(stderr, "; the line follows the papyrus at %zu of the way's %zu points (up to %.0f px in from the straight line)", moved, m, moved_px);
                fprintf(stderr, "\n");
            } else {
                /* how far the search came (which end is walled in, and by what) */
                static const char *const kind[3] = { "free", "on the sheet", "on another opening's way" };
                size_t reached = 0;
                double nearest = DBL_MAX;
                for (c = 0; c < np && pb >= 0; c++) {
                    const float *P = &w->cs->pv[3 * c], *Q = &w->cs->pv[3 * (size_t)pb];
                    double d2 = 0.0;
                    if (!(dist[c] < DBL_MAX)) continue;
                    reached++;
                    d2 = ((double)P[0] - Q[0]) * ((double)P[0] - Q[0]) + ((double)P[1] - Q[1]) * ((double)P[1] - Q[1]) + ((double)P[2] - Q[2]) * ((double)P[2] - Q[2]);
                    if (d2 < nearest) nearest = d2;
                }
                fprintf(stderr, "[sheet_lay] opening %zu: %zu cells from (%.0f, %.0f) to (%.0f, %.0f), %.0f px: no way over the free surface "
                                "between its ends (from the first end's patch, %s, the search reached %zu patches, the nearest %.0f vox from the "
                                "far end's patch, %s); left open\n", st->mouths, tail, au, av, bu, bv, cum[npath + 1],
                        pa >= 0 ? kind[w->fix[pa] <= 2 ? w->fix[pa] : 2] : "none", reached, reached ? sqrt(nearest) : -1.0,
                        pb >= 0 ? kind[w->fix[pb] <= 2 ? w->fix[pb] : 2] : "none");
                if (getenv("SHEET_LAY_MOUTH_DUMP") && pb >= 0) {   /* diagnosis: the patches round the far end, one a line */
                    FILE *df = fopen(getenv("SHEET_LAY_MOUTH_DUMP"), "a");
                    for (c = 0; df && c < np; c++) {
                        const float *P = &w->cs->pv[3 * c], *Q = &w->cs->pv[3 * (size_t)pb];
                        const double d2 = ((double)P[0] - Q[0]) * ((double)P[0] - Q[0]) + ((double)P[1] - Q[1]) * ((double)P[1] - Q[1]) + ((double)P[2] - Q[2]) * ((double)P[2] - Q[2]);
                        if (d2 > 250.0 * 250.0 || !w->used[c]) continue;
                        fprintf(df, "%zu %zu %.1f %.1f %.1f %d %d %.1f %.1f %d\n", st->mouths, c, (double)P[0], (double)P[1], (double)P[2], (int)w->fix[c],
                                dist[c] < DBL_MAX ? 1 : 0, w->cu[c], w->cv[c], (int)(c == (size_t)pb));
                    }
                    if (df) fclose(df);
                }
            }
            free(line); free(cum);
        }
    }
    rc = 0;
out:
    free(in); free(parent); free(queue); free(dist); free(prev); free(role); free(cand); free(heap.a); free(rimd); free(rims);
    free(piece); free(pq); free(at1); free(at2); free(near1); free(near2); free(alt1); free(alt2); free(far1); free(far2);
    return rc;
}

/* ---- the sheet's direction field (o->guided) ------------------------------------------------------------------------ */
/* A direction a in the plane of unit normal n1, carried into the plane of unit normal n2 by the smallest rotation that
 * takes n1 to n2.  Its length and its angle to any direction carried the same way are kept -- unlike laying a into the
 * second plane, which shortens what lies across the fold and keeps what lies along it, and so turns the direction a little
 * further at every step (measured in the selftest: 29 degrees over a bay 14 patches wide). */
static void lay_carry(const double n1[3], const double n2[3], const double a[3], double out[3])
{
    const double c = lay_dot(n1, n2);
    double v[3], va[3], k = 0.0;
    int q = 0;
    if (c < -0.9) { for (q = 0; q < 3; q++) out[q] = a[q]; return; }     /* opposed normals have no smallest rotation */
    lay_cross(n1, n2, v); lay_cross(v, a, va);
    k = lay_dot(v, a) / (1.0 + c);
    for (q = 0; q < 3; q++) out[q] = c * a[q] + va[q] + k * v[q];
}

/* sn [np * 3]: the patches' unit normals evened over the mesh: SHEET_LAY_GUIDE_NORMAL_ROUNDS times each takes the mean of
 * its own and its neighbours' (a patch of the cut is a few dozen voxel faces; its own mean normal stands up to 30 degrees
 * off the surface's).  A patch with no normal keeps (0, 0, 0).  0 or -1 (memory) */
static int lay_guide_normals(const LayWork *w, double *sn)
{
    const size_t np = w->cs->np;
    double *next = (double *)malloc((np ? np : 1) * 3 * sizeof *next);
    size_t k = 0;
    int round = 0, q = 0;
    if (!next) return -1;
    for (k = 0; k < np; k++) {
        const float *N = &w->cs->pn[3 * k];
        const double l = sqrt((double)N[0] * N[0] + (double)N[1] * N[1] + (double)N[2] * N[2]);
        for (q = 0; q < 3; q++) sn[3 * k + (size_t)q] = l > 1e-9 ? (double)N[q] / l : 0.0;
    }
    for (round = 0; round < SHEET_LAY_GUIDE_NORMAL_ROUNDS; round++) {
        long kk = 0;
#pragma omp parallel for schedule(static)
        for (kk = 0; kk < (long)np; kk++) {
            double s[3] = { sn[3 * kk], sn[3 * kk + 1], sn[3 * kk + 2] }, l = 0.0;
            uint32_t a = 0;
            int c = 0;
            for (a = w->mesh.afirst[kk]; a < w->mesh.afirst[kk + 1]; a++) {
                const size_t nb = (size_t)w->mesh.ato[a];
                for (c = 0; c < 3; c++) s[c] += sn[3 * nb + (size_t)c];
            }
            l = sqrt(lay_dot(s, s));
            for (c = 0; c < 3; c++) next[3 * kk + c] = l > 1e-9 ? s[c] / l : sn[3 * kk + c];
        }
        memcpy(sn, next, np * 3 * sizeof *sn);
    }
    free(next);
    return 0;
}

/* A free patch's first direction: the mean of its neighbours' that have one, each carried to the patch.  1 set; 0: the
 * patch has no normal, no neighbour has a direction, or theirs cancel. */
static int lay_guide_from(const LayWork *w, const double *sn, float *dir, const uint8_t *ok, int32_t t)
{
    const double *n2 = &sn[3 * (size_t)t];
    double e[3] = { 0.0, 0.0, 0.0 }, d = 0.0, el = 0.0;
    uint32_t a = 0;
    int q = 0;
    if (!(lay_dot(n2, n2) > 0.5)) return 0;
    for (a = w->mesh.afirst[t]; a < w->mesh.afirst[t + 1]; a++) {
        const size_t nb = (size_t)w->mesh.ato[a];
        double from[3], c[3];
        if (!ok[nb]) continue;
        for (q = 0; q < 3; q++) from[q] = (double)dir[6 * nb + (size_t)q];
        lay_carry(&sn[3 * nb], n2, from, c);
        for (q = 0; q < 3; q++) e[q] += c[q];
    }
    d = lay_dot(e, n2);
    for (q = 0; q < 3; q++) e[q] -= d * n2[q];
    el = sqrt(lay_dot(e, e));
    if (!(el > 1e-6)) return 0;
    for (q = 0; q < 3; q++) dir[6 * (size_t)t + (size_t)q] = (float)(e[q] / el);
    return 1;
}

/* The turn from patch lo to patch hi: the angle about hi's normal from hi's direction to lo's direction carried to hi.
 * (From hi to lo it is the opposite angle: the two rotations undo each other.) */
static double lay_guide_turn(const double *sn, const float *dir, size_t lo, size_t hi)
{
    const double *n1 = &sn[3 * lo], *n2 = &sn[3 * hi];
    double a1[3], a2[3], c[3], b2[3];
    int q = 0;
    for (q = 0; q < 3; q++) { a1[q] = (double)dir[6 * lo + (size_t)q]; a2[q] = (double)dir[6 * hi + (size_t)q]; }
    lay_carry(n1, n2, a1, c);
    lay_cross(n2, a2, b2);
    return atan2(lay_dot(c, b2), lay_dot(c, a2));
}

/* The canvas step the sheet's directions give the mesh's step from patch a to patch b: along the two patches' directions,
 * the mean of the two (or the one's that has them).  0: neither has directions. */
static int lay_guide_step(const CutSurface *cs, const float *dir, const uint8_t *ok, size_t a, size_t b, double *gu, double *gv)
{
    const float *A = &cs->pv[3 * a], *B = &cs->pv[3 * b];
    const double x[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] };
    double su = 0.0, sv = 0.0, cnt = 0.0;
    int end = 0, q = 0;
    for (end = 0; end < 2; end++) {
        const size_t p = end ? b : a;
        if (!ok[p]) continue;
        for (q = 0; q < 3; q++) { su += (double)dir[6 * p + (size_t)q] * x[q]; sv += (double)dir[6 * p + 3 + (size_t)q] * x[q]; }
        cnt += 1.0;
    }
    if (cnt <= 0.0) return 0;
    *gu = su / cnt; *gv = sv / cnt;
    return 1;
}

/* [W * H]: 1 at the cells within r cells (a square) of an open target cell.  NULL: no memory */
static uint8_t *lay_near_target(const CloseupRidgegrowGrid *g, size_t r)
{
    const size_t W = g->W, H = g->H, m = W > H ? W : H;
    uint8_t *row = (uint8_t *)calloc(W * H ? W * H : 1, 1), *out = (uint8_t *)calloc(W * H ? W * H : 1, 1);
    uint32_t *pre = (uint32_t *)malloc((m + 1) * sizeof *pre);
    size_t i = 0, j = 0;
    if (!row || !out || !pre) { free(row); free(out); free(pre); return NULL; }
    for (j = 0; j < H; j++) {
        pre[0] = 0;
        for (i = 0; i < W; i++) pre[i + 1] = pre[i] + (uint32_t)lay_open(g, j * W + i);
        for (i = 0; i < W; i++) row[j * W + i] = pre[i + r + 1 < W ? i + r + 1 : W] > pre[i > r ? i - r : 0];
    }
    for (i = 0; i < W; i++) {
        pre[0] = 0;
        for (j = 0; j < H; j++) pre[j + 1] = pre[j] + row[j * W + i];
        for (j = 0; j < H; j++) out[j * W + i] = pre[j + r + 1 < H ? j + r + 1 : H] > pre[j > r ? j - r : 0];
    }
    free(row); free(pre);
    return out;
}

/* Does free patch t lie under or over what is laid out already, facing the other way?  On the line through its centre
 * along its normal, within SHEET_LAY_GUIDE_BEHIND_VOX either way: a patch with placed[] set (the sheet's own, or free
 * papyrus developed before it) within LAY_BEHIND_NEAR of the line whose normal stands against t's.
 * The cut is the border of a slab seeded behind and before the sheet.  Where the sheet ends at an open bay or at its
 * outline the cut goes on along the wrap for a while, then folds round the slab's edge, across the wraps, and runs back
 * along other wraps: its closing.  Developed outward from the sheet's border the closing would be laid into the bay as
 * the sheet's continuation -- another wrap's surface.  (The harmonic lay maps it back under the sheet, turned over, and
 * lays nothing from it.)  A sheet folded flat on itself is refused the same way: its far limb is not told from a closing. */
static int lay_guide_behind(const LayWork *w, const LayBins *bins, const double *sn, const uint8_t *placed, int32_t t)
{
    const double *nt = &sn[3 * (size_t)t];
    const float *C = &w->cs->pv[3 * (size_t)t];
    int way = 0;
    for (way = -1; way <= 1; way += 2) {
        double s = 0.0;
        for (s = LAY_BEHIND_FIRST; s <= SHEET_LAY_GUIDE_BEHIND_VOX; s += LAY_BEHIND_STEP) {
            const double p[3] = { (double)C[0] + (double)way * s * nt[0], (double)C[1] + (double)way * s * nt[1], (double)C[2] + (double)way * s * nt[2] };
            long lo[3], hi[3], bz = 0, by = 0, bx = 0;
            int q = 0;
            for (q = 0; q < 3; q++) { lo[q] = (long)floor((p[q] - LAY_BEHIND_NEAR) / LAY_BEHIND_BIN); hi[q] = (long)floor((p[q] + LAY_BEHIND_NEAR) / LAY_BEHIND_BIN); }
            for (bz = lo[0]; bz <= hi[0]; bz++) for (by = lo[1]; by <= hi[1]; by++) for (bx = lo[2]; bx <= hi[2]; bx++) {
                uint32_t first = 0, count = 0, i = 0;
                if (!lay_bins_find(bins, bz, by, bx, &first, &count)) continue;
                for (i = first; i < first + count; i++) {
                    const size_t k = (size_t)bins->item[i];
                    const float *Q = &w->cs->pv[3 * k];
                    const double d[3] = { (double)Q[0] - p[0], (double)Q[1] - p[1], (double)Q[2] - p[2] };
                    if (placed[k] == 1 && lay_dot(d, d) <= LAY_BEHIND_NEAR * LAY_BEHIND_NEAR && lay_dot(&sn[3 * k], nt) < LAY_BEHIND_FACING) return 1;
                }
            }
        }
    }
    return 0;
}

/* The cut's closing among the free patches: a patch that lies under or over other laid-out surface, facing the other
 * way (stack[], lay_guide_behind), and that the harmonic lay does not put down the right way up.  One harmonic solve over
 * the patches that take part (index, n2; the lay's own matrix with the edges' weights gw, the sheet's places as the only
 * right-hand side); a triangle lies the right way up there when it keeps its sense with more than LAY_GUIDE_UNDER of its
 * own area; a stacked patch with fewer than half its triangles so has ok[] cleared.  *count: the patches cleared.
 * (Measured 2026-11-12, PHerc0358 546d8c, cells 16 to 64 px beyond the sheet that face against it: no rule 10.4%; "every
 * triangle turned over" 7.4% -- where two turns of the sheet touch, the tears cut the closing's hold on the outline and
 * it collapses onto the rim instead of turning over; stacked alone 0.13%, but that refuses papyrus folded flat on itself
 * as well, 939,778 of 3.70 M cells on bc1467.)
 * The cut is the border of a slab seeded behind and before the sheet.  Beyond the sheet's border it folds round the
 * slab's edge and runs back along other wraps: its closing, which hangs on the sheet's whole outline.  A harmonic map
 * puts a surface that hangs on a closed line inside that line; the closing is the far side of the lens the sheet and it
 * form, so it lands under the sheet turned over, while papyrus that spans a hole or a bay lands in the hole the right way
 * up -- also where it lies folded flat on itself, which the search along a patch's normal (lay_guide_behind) cannot tell
 * from a closing.  Developed outward from the sheet's border, as the guided lay develops free surface, the closing would
 * be laid into the bays as the sheet's continuation.  Papyrus that goes on beyond an open shore to where the cut folds
 * back is given up with it (sheet_cut folds at the sheet's border).  0, -1 (memory) or -3 (the solve). */
static int lay_guide_under(const LayWork *w, const int32_t *index, size_t n2, const double *gw, const uint8_t *stack, uint8_t *ok, size_t *count)
{
    const CutSurface *cs = w->cs;
    const size_t np = cs->np;
    int *rows = NULL, *cols = NULL;
    double *vals = NULL, *rhs = NULL, *sol = NULL;       /* [2 n2]: u's right-hand side and solution, then v's */
    uint32_t *all = NULL, *rev = NULL;                   /* [np] a patch's triangles; those laid the right way up */
    SparseFactor_T factor = NULL;
    size_t e = 0, cap = n2, nt = 0, k = 0, found = 0;
    int rc = -1;
    *count = 0;
    if (!n2) return 0;
    for (e = 0; e < w->mesh.ne; e++) cap += index[w->mesh.edge[e].lo] >= 0 && index[w->mesh.edge[e].hi] >= 0;
    rows = (int *)malloc(cap * sizeof *rows); cols = (int *)malloc(cap * sizeof *cols); vals = (double *)malloc(cap * sizeof *vals);
    rhs = (double *)calloc(2 * n2, sizeof *rhs); sol = (double *)calloc(2 * n2, sizeof *sol);
    all = (uint32_t *)calloc(np ? np : 1, sizeof *all); rev = (uint32_t *)calloc(np ? np : 1, sizeof *rev);
    if (!rows || !cols || !vals || !rhs || !sol || !all || !rev) goto out;
    for (k = 0; k < n2; k++) { rows[k] = cols[k] = (int)k; vals[k] = 1e-9; }
    nt = n2;
    for (e = 0; e < w->mesh.ne; e++) {
        const LayEdge *E = &w->mesh.edge[e];
        const int32_t ia = index[E->lo], ib = index[E->hi];
        const double ew = gw[e];
        if (ew == 0.0) continue;
        if (ia >= 0 && ib >= 0) {
            rows[nt] = ia > ib ? ia : ib; cols[nt] = ia > ib ? ib : ia; vals[nt++] = -ew;
            vals[ia] += ew; vals[ib] += ew;
        } else if (ia >= 0 && w->fix[E->hi]) {
            vals[ia] += ew; rhs[ia] += ew * w->cu[E->hi]; rhs[n2 + (size_t)ia] += ew * w->cv[E->hi];
        } else if (ib >= 0 && w->fix[E->lo]) {
            vals[ib] += ew; rhs[ib] += ew * w->cu[E->lo]; rhs[n2 + (size_t)ib] += ew * w->cv[E->lo];
        }
    }
    if (n2 > (size_t)INT32_MAX / 2 || nt > (size_t)INT32_MAX / 2 || Sparse_factor_spd((int)n2, (int)nt, rows, cols, vals, &factor) != 0 ||
        Sparse_factor_solve(factor, rhs, sol) != 0 || Sparse_factor_solve(factor, rhs + n2, sol + n2) != 0) {
        fprintf(stderr, "[sheet_lay] guided: the harmonic solve that finds the cut's closing failed (%zu patches)\n", n2);
        rc = -3; goto out;
    }
    for (k = 0; k < cs->nt; k++) {
        const int32_t *T = &cs->tri[3 * k];
        double x[3], y[3], P[3][3], e1[3], e2[3], cr[3], det = 0.0;
        int q = 0, c = 0, free_n = 0, right = 0;
        if (!(w->fix[T[0]] || index[T[0]] >= 0) || !(w->fix[T[1]] || index[T[1]] >= 0) || !(w->fix[T[2]] || index[T[2]] >= 0)) continue;
        for (q = 0; q < 3; q++) {
            const int32_t i = index[T[q]];
            x[q] = i >= 0 ? sol[i] : w->cu[T[q]]; y[q] = i >= 0 ? sol[n2 + (size_t)i] : w->cv[T[q]];
            free_n += i >= 0;
            for (c = 0; c < 3; c++) P[q][c] = cs->pv[3 * (size_t)T[q] + (size_t)c];
        }
        if (!free_n) continue;
        det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        lay_sub(P[1], P[0], e1); lay_sub(P[2], P[0], e2); lay_cross(e1, e2, cr);
        right = det * w->sense > LAY_GUIDE_UNDER * sqrt(lay_dot(cr, cr));
        for (q = 0; q < 3; q++) if (index[T[q]] >= 0) { all[T[q]]++; rev[T[q]] += (uint32_t)right; }
    }
    for (k = 0; k < np; k++) if (index[k] >= 0 && all[k] && stack[k] && 2 * rev[k] < all[k]) { ok[k] = 0; found++; }
    *count = found;
    rc = 0;
out:
    Sparse_factor_free(&factor);
    free(rows); free(cols); free(vals); free(rhs); free(sol); free(all); free(rev);
    return rc;
}

/* The sheet's directions over the free patches, and which of them the lay solves.
 * dir [np * 6]: at a patch, the unit vectors in the scroll (z, y, x) that one px along the canvas's u and one px along its
 * v stand for; ok [np]: the patch has them.  index [np]: on entry the unknown's number of every free patch that hangs on
 * the sheet (-1 else); on return of the free patches the lay solves, *nu of them.
 * The sheet's rim (a pinned patch with a free patch beside it): from the sheet's own map round the patch (lay_rim_frame),
 * u's direction laid into the patch's plane, v's at a right angle to it on the side the map has it.
 * The free patches: outward from the rim patch by patch, each the mean of its neighbours' directions carried to it
 * (lay_carry), and a first place on the canvas: its placed neighbours' places plus the steps the directions give.
 * Solved are the patches whose first place lies within SHEET_LAY_GUIDE_MARGIN_PX of an open target cell and that hang on
 * the sheet through such patches.  The cut's free surface runs on beyond the target, round the scroll's wrap to the sheet's
 * far border and out to the run box; what does not fit out there would be spread over all of it in one least-squares
 * solve and reach into a bay as far as its mouth is wide.  Left out, the papyrus's border toward it is free.
 * Where two shores' canvas frames differ, the directions carried from each meet at an angle; that turn is spread evenly:
 * each solved patch turns its direction by an angle, the sum over the mesh's edges of (the turn left across the edge)^2
 * is the least, the rim's directions held -- one linear solve (the graph's Laplacian, TAUCS), not sweeps.
 * 0, -1 (memory) or -3 (the solve); st->guide_*. */
static int lay_guide(const LayWork *w, int32_t *index, size_t *nu, float *dir, uint8_t *ok, double *gw, SheetLayStats *st)
{
    const CloseupRidgegrowGrid *g = w->g;
    const size_t np = w->cs->np;
    int32_t *queue = (int32_t *)malloc((np ? np : 1) * sizeof *queue), *order = (int32_t *)malloc((np ? np : 1) * sizeof *order);
    double *sn = (double *)malloc((np ? np : 1) * 3 * sizeof *sn), *pu = (double *)malloc((np ? np : 1) * sizeof *pu);
    double *pq = (double *)malloc((np ? np : 1) * sizeof *pq), *depth = (double *)calloc(np ? np : 1, sizeof *depth);
    float *tie = (float *)calloc(w->mesh.ne ? w->mesh.ne : 1, sizeof *tie);      /* [ne] the largest factor of the edge's triangles */
    uint8_t *placed = (uint8_t *)calloc(np ? np : 1, 1), *nearby = NULL, *live = (uint8_t *)calloc(w->mesh.ne ? w->mesh.ne : 1, 1);
    const double tear = w->o->guide_tear;
    size_t torn = 0, cut = 0, behind = 0, under = 0;
    int pass = 0;
    LayBins bins;                        /* every patch of the mesh, for lay_guide_behind */
    uint8_t *stack = NULL;               /* [np] a free patch lies under or over other laid-out surface, facing the other way */
    LayPair *pairs = NULL;
    int *rows = NULL, *cols = NULL;
    double *vals = NULL, *rhs = NULL, *sol = NULL;
    SparseFactor_T factor = NULL;
    size_t head = 0, tail = 0, k = 0, nrim = 0, first_free = 0, refused = 0, dropped = 0, n2 = 0, s = 0;
    long kk = 0;
    double side = 0.0;
    int rc = -1;
    memset(&bins, 0, sizeof bins);
    if (!queue || !order || !sn || !pu || !pq || !depth || !tie || !placed || !live || lay_guide_normals(w, sn) != 0) goto out;
    memset(ok, 0, np);
    if (w->o->guide_behind || w->o->guide_under) {
        size_t n = 0;
        pairs = (LayPair *)malloc((np ? np : 1) * sizeof *pairs);
        if (!pairs) goto out;
        for (k = 0; k < np; k++) {
            const float *P = &w->cs->pv[3 * k];
            if (!w->used[k]) continue;
            pairs[n].key = lay_pack((long)floor((double)P[0] / LAY_BEHIND_BIN), (long)floor((double)P[1] / LAY_BEHIND_BIN), (long)floor((double)P[2] / LAY_BEHIND_BIN));
            pairs[n++].item = (uint32_t)k;
        }
        if (lay_bins_build(&bins, LAY_BEHIND_BIN, pairs, n) != 0) goto out;
    }
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : side, refused)
    for (kk = 0; kk < (long)np; kk++) {
        const double *n = &sn[3 * kk];
        double fr[6], e[3], f[3], b[3], bt[3], el = 0.0, bl = 0.0, d = 0.0, db = 0.0;
        uint32_t a = 0;
        int at_rim = 0, q = 0;
        if (w->fix[kk] != 1 || !w->used[kk] || !(lay_dot(n, n) > 0.5)) continue;
        for (a = w->mesh.afirst[kk]; a < w->mesh.afirst[kk + 1] && !at_rim; a++) at_rim = index[w->mesh.ato[a]] >= 0;
        if (!at_rim) continue;
        if (!lay_rim_frame(w, (int32_t)kk, fr)) { refused++; continue; }
        d = fr[0] * n[0] + fr[1] * n[1] + fr[2] * n[2];
        db = fr[3] * n[0] + fr[4] * n[1] + fr[5] * n[2];
        for (q = 0; q < 3; q++) { e[q] = fr[q] - d * n[q]; b[q] = fr[3 + q]; bt[q] = b[q] - db * n[q]; }
        el = sqrt(lay_dot(e, e)); bl = sqrt(lay_dot(bt, bt));
        /* the map round the patch must be a map of a sheet: a voxel is a px along both axes within LAY_GUIDE_SCALE, the
         * axes within LAY_GUIDE_SKEW of a right angle.  A patch whose map is not takes no part: the free patches beside
         * it take their directions from the rest of the rim */
        if (!(el >= 1.0 / LAY_GUIDE_SCALE && el <= LAY_GUIDE_SCALE && bl >= 1.0 / LAY_GUIDE_SCALE && bl <= LAY_GUIDE_SCALE) ||
            fabs(lay_dot(e, bt)) > LAY_GUIDE_SKEW * el * bl) { refused++; continue; }
        for (q = 0; q < 3; q++) e[q] /= el;
        lay_cross(n, e, f);
        side += lay_dot(f, b);
        for (q = 0; q < 3; q++) { dir[6 * (size_t)kk + (size_t)q] = (float)e[q]; dir[6 * (size_t)kk + 3 + (size_t)q] = (float)f[q]; }
        ok[kk] = 1;
    }
    /* v's side of u: the one the sheet's map has it on (one sense over the whole sheet) */
    for (k = 0; k < np; k++) {
        if (w->fix[k] == 1) { pu[k] = w->cu[k]; pq[k] = w->cv[k]; placed[k] = 1; }
        if (!ok[k]) continue;
        if (side < 0.0) { dir[6 * k + 3] = -dir[6 * k + 3]; dir[6 * k + 4] = -dir[6 * k + 4]; dir[6 * k + 5] = -dir[6 * k + 5]; }
        queue[tail++] = (int32_t)k; nrim++;
    }
    first_free = tail;
    while (head < tail) {                       /* outward from the rim: a patch takes its direction and its first place when a
                                                 * neighbour reaches it */
        const int32_t v = queue[head++];
        uint32_t a = 0;
        for (a = w->mesh.afirst[v]; a < w->mesh.afirst[v + 1]; a++) {
            const int32_t t = w->mesh.ato[a];
            double e[3], f[3], su = 0.0, sv = 0.0, cnt = 0.0, bu = 0.0, bv = 0.0, bd = DBL_MAX;
            uint32_t a2 = 0;
            int q = 0;
            if (index[t] < 0 || ok[t] || placed[t] == 2) continue;           /* 2: found stacked on what is laid out */
            if (w->o->guide_behind && lay_guide_behind(w, &bins, sn, placed, t)) { placed[t] = 2; behind++; continue; }
            if (!lay_guide_from(w, sn, dir, ok, t)) continue;
            for (q = 0; q < 3; q++) e[q] = (double)dir[6 * (size_t)t + (size_t)q];
            lay_cross(&sn[3 * (size_t)t], e, f);
            for (q = 0; q < 3; q++) dir[6 * (size_t)t + 3 + (size_t)q] = (float)(side < 0.0 ? -f[q] : f[q]);
            ok[t] = 1;
            /* the first place: the answer of the placed neighbour nearest the rim (its place plus the step the directions
             * give), and with it the neighbours whose answers agree with it within half the papyrus between their rims.  A
             * neighbour that hangs on another turn of the sheet answers thousands of px off; in the mean of all it would
             * carry that misfit on to every patch placed after */
            for (a2 = w->mesh.afirst[t]; a2 < w->mesh.afirst[t + 1]; a2++) {
                const size_t nb = (size_t)w->mesh.ato[a2];
                double gu = 0.0, gv = 0.0, d = 0.0;
                if (placed[nb] != 1 || !lay_guide_step(w->cs, dir, ok, nb, (size_t)t, &gu, &gv)) continue;
                d = depth[nb] + hypot(gu, gv);
                if (d < bd) { bd = d; bu = pu[nb] + gu; bv = pq[nb] + gv; }
            }
            if (bd == DBL_MAX) { ok[t] = 0; continue; }
            for (a2 = w->mesh.afirst[t]; a2 < w->mesh.afirst[t + 1]; a2++) {
                const size_t nb = (size_t)w->mesh.ato[a2];
                double gu = 0.0, gv = 0.0, lim = 0.0;
                if (placed[nb] != 1 || !lay_guide_step(w->cs, dir, ok, nb, (size_t)t, &gu, &gv)) continue;
                lim = 0.5 * tear * (depth[nb] + hypot(gu, gv) + bd);
                if (tear > 0.0 && hypot(pu[nb] + gu - bu, pq[nb] + gv - bv) > (lim > LAY_GUIDE_AGREE_PX ? lim : LAY_GUIDE_AGREE_PX)) continue;
                su += pu[nb] + gu; sv += pq[nb] + gv; cnt += 1.0;
            }
            pu[t] = su / cnt; pq[t] = sv / cnt; depth[t] = bd; placed[t] = 1;
            queue[tail++] = t;
        }
    }
    nearby = lay_near_target(g, (size_t)ceil(SHEET_LAY_GUIDE_MARGIN_PX / g->cell));
    if (!nearby) goto out;
    if (w->o->guide_under) {             /* which free patches lie stacked on other laid-out surface, now that every patch has its place */
        stack = (uint8_t *)calloc(np ? np : 1, 1);
        if (!stack) goto out;
#pragma omp parallel for schedule(dynamic, 256)
        for (kk = (long)first_free; kk < (long)tail; kk++) {
            const int32_t t = queue[kk];
            if (ok[t]) stack[t] = (uint8_t)lay_guide_behind(w, &bins, sn, placed, t);
        }
    }
    /* Pass 0 (with o->guide_under): every free patch that took a place; the cut's closing is found among them and left out
     * (it must be looked for before anything else is left out: it is known by hanging on the sheet's whole outline).
     * Pass 1: the patches the lay solves -- of those left, the ones with a first place near the target and a way to the
     * sheet through such patches */
    for (pass = w->o->guide_under ? 0 : 1; pass < 2; pass++) {
        if (pass == 1) {
            for (s = first_free; s < tail; s++) {
                const size_t p = (size_t)queue[s];
                const double fi = floor((pu[p] - g->u0) / g->cell), fj = floor((pq[p] - g->v0) / g->cell);
                if (ok[p] && !(fi >= 0.0 && fj >= 0.0 && fi < (double)g->W && fj < (double)g->H && nearby[(size_t)fj * g->W + (size_t)fi])) {
                    ok[p] = 0; dropped++;
                }
            }
        }
        /* gw: the mesh's edges with the weights of the triangles whose three patches all take part (pinned, or free with a first
         * place near the target).  A triangle with a patch left out is left out whole: the lay's matrix is the sum of the
         * triangles' stiffnesses, each positive semi-definite, while one triangle's part of an edge's weight alone may be
         * negative (measured 2026-11-11, PHerc0358 546d8c: with the edges' full weights the factorization failed).  The
         * papyrus's border toward what is left out is free */
        for (k = 0; k < w->mesh.ne; k++) { gw[k] = 0.0; tie[k] = 0.0f; live[k] = 0; }
        torn = cut = n2 = 0;
        for (k = 0; k < w->cs->nt; k++) {
            const int32_t *T = &w->cs->tri[3 * k];
            double P[3][3], wgt[3], scale = 1.0, fac = 1.0;
            int j = 0;
            if (!(w->fix[T[0]] || ok[T[0]]) || !(w->fix[T[1]] || ok[T[1]]) || !(w->fix[T[2]] || ok[T[2]])) continue;
            lay_triangle_weights(w->cs, k, P, wgt, &scale);
            if (wgt[0] == 0.0 && wgt[1] == 0.0 && wgt[2] == 0.0) continue;      /* no area: it ties nothing */
            if (tear > 0.0) {
                /* how well the canvas can hold the triangle: on each edge the misfit between the step the directions ask and
                 * the difference of the two patches' first places (each carried outward from its own rim; the sheet's own
                 * places for pinned patches), against the papyrus between the two rims through the edge.  A misfit under about
                 * half of it is within the close-up engine's gate when spread evenly, and the triangle keeps its weight; one
                 * of more than twice the papyrus (a bridge between two turns of the sheet) leaves it none.  (With the 4th power
                 * a triangle 3 x misfit kept 1% of its weight, and in the selftest that pulled the papyrus either side of the
                 * tear 16 px off its place.) */
                double strain = 0.0, r = 0.0;
                for (j = 0; j < 3; j++) {
                    const size_t a = (size_t)T[(j + 1) % 3], b = (size_t)T[(j + 2) % 3];
                    double gu = 0.0, gv = 0.0, len = 0.0;
                    if ((w->fix[a] && w->fix[b]) || !lay_guide_step(w->cs, dir, ok, a, b, &gu, &gv)) continue;
                    len = depth[a] + depth[b] + hypot(gu, gv);
                    if (len < LAY_GUIDE_AGREE_PX) len = LAY_GUIDE_AGREE_PX;
                    r = hypot(pu[b] - pu[a] - gu, pq[b] - pq[a] - gv) / len;
                    if (r > strain) strain = r;
                }
                r = strain / tear;
                r = r * r * r * r;
                fac = 1.0 / (1.0 + r * r);          /* (misfit / tear)^8: 99.6% at half, half at 1, 4% at 1.5, under LAY_GUIDE_CUT from 2.4 */
                torn += fac < 0.5;
                if (fac < LAY_GUIDE_CUT) { cut++; continue; }
            }
            for (j = 0; j < 3; j++) {
                const int32_t a = T[(j + 1) % 3], b = T[(j + 2) % 3], lo = a < b ? a : b, hi = a < b ? b : a;
                uint32_t x = 0;
                for (x = w->mesh.afirst[lo]; x < w->mesh.afirst[lo + 1]; x++)
                    if (w->mesh.ato[x] == hi) {
                        const uint32_t eid = w->mesh.aedge[x];
                        gw[eid] += fac * wgt[j]; live[eid] = 1;
                        if ((float)fac > tie[eid]) tie[eid] = (float)fac;
                        break;
                    }
            }
        }
        {
            size_t h2 = 0, t2 = 0;
            for (k = 0; k < np; k++) { index[k] = -1; if (w->fix[k] && w->used[k]) order[t2++] = (int32_t)k; }
            while (h2 < t2) {
                const int32_t v = order[h2++];
                uint32_t a = 0;
                for (a = w->mesh.afirst[v]; a < w->mesh.afirst[v + 1]; a++) {
                    const int32_t t = w->mesh.ato[a];
                    if (w->fix[t] || index[t] >= 0 || !ok[t] || !live[w->mesh.aedge[a]]) continue;
                    index[t] = (int32_t)n2++; order[t2++] = t;
                }
            }
            for (s = first_free; s < tail; s++) {
                const size_t p = (size_t)queue[s];
                if (ok[p] && index[p] < 0) { ok[p] = 0; dropped++; }
            }
        }
        if (pass == 0) {
            const int q = lay_guide_under(w, index, n2, gw, stack, ok, &under);
            if (q != 0) { rc = q; goto out; }
        }
    }
    *nu = n2;
    st->guide_rim = nrim; st->guide_rim_refused = refused; st->guide_free = n2; st->guide_dropped = dropped;
    st->guide_torn = torn; st->guide_cut = cut; st->guide_behind = behind; st->guide_under = under;
    if (n2) {                                   /* the turn between the shores, spread evenly */
        size_t e = 0, cap = n2, nt = 0;
        double sum = 0.0, top = 0.0;
        for (e = 0; e < w->mesh.ne; e++) cap += index[w->mesh.edge[e].lo] >= 0 && index[w->mesh.edge[e].hi] >= 0;
        rows = (int *)malloc(cap * sizeof *rows); cols = (int *)malloc(cap * sizeof *cols); vals = (double *)malloc(cap * sizeof *vals);
        rhs = (double *)calloc(n2, sizeof *rhs); sol = (double *)calloc(n2, sizeof *sol);
        if (!rows || !cols || !vals || !rhs || !sol) goto out;
        for (s = 0; s < n2; s++) { rows[s] = cols[s] = (int)s; vals[s] = 1e-6; }      /* patches that hang on no rim patch with a
                                                                                        * direction keep theirs as carried */
        nt = n2;
        for (e = 0; e < w->mesh.ne; e++) {
            const size_t lo = (size_t)w->mesh.edge[e].lo, hi = (size_t)w->mesh.edge[e].hi;
            const int32_t a = index[lo], b = index[hi];
            double rho = 0.0;
            const double tw = (double)tie[e];               /* the edge ties two directions as far as its triangles tie two places */
            if (!ok[lo] || !ok[hi] || (a < 0 && b < 0) || !(tw > 0.0)) continue;
            rho = lay_guide_turn(sn, dir, lo, hi);          /* tw (turn_hi - turn_lo - rho)^2 */
            if (a >= 0 && b >= 0) {
                rows[nt] = a > b ? a : b; cols[nt] = a > b ? b : a; vals[nt++] = -tw;
                vals[a] += tw; vals[b] += tw; rhs[b] += tw * rho; rhs[a] -= tw * rho;
            } else if (b >= 0) { vals[b] += tw; rhs[b] += tw * rho; }
            else { vals[a] += tw; rhs[a] -= tw * rho; }
        }
        if (n2 > (size_t)INT32_MAX / 2 || nt > (size_t)INT32_MAX / 2 || Sparse_factor_spd((int)n2, (int)nt, rows, cols, vals, &factor) != 0 ||
            Sparse_factor_solve(factor, rhs, sol) != 0) {
            fprintf(stderr, "[sheet_lay] guided: the solve for the directions' turn failed (%zu patches)\n", n2);
            rc = -3; goto out;
        }
        for (k = 0; k < np; k++) {
            const double *n = &sn[3 * k];
            double a[3], b[3], f[3], e2[3], cs = 0.0, sv = 0.0;
            int q = 0;
            if (index[k] < 0) continue;
            cs = cos(sol[index[k]]); sv = sin(sol[index[k]]);
            for (q = 0; q < 3; q++) a[q] = (double)dir[6 * k + (size_t)q];
            lay_cross(n, a, b);
            for (q = 0; q < 3; q++) e2[q] = cs * a[q] + sv * b[q];
            lay_cross(n, e2, f);
            for (q = 0; q < 3; q++) { dir[6 * k + (size_t)q] = (float)e2[q]; dir[6 * k + 3 + (size_t)q] = (float)(side < 0.0 ? -f[q] : f[q]); }
            sum += fabs(sol[index[k]]);
            if (fabs(sol[index[k]]) > top) top = fabs(sol[index[k]]);
        }
        st->guide_turn_mean = sum / (double)n2 * (180.0 / 3.14159265358979323846);
        st->guide_turn_max = top * (180.0 / 3.14159265358979323846);
    }
    if (getenv("SHEET_LAY_GUIDE_DUMP")) {       /* diagnosis: the rim patches with the map round each, the free patches' directions
                                                 * and first places */
        FILE *df = fopen(getenv("SHEET_LAY_GUIDE_DUMP"), "a");
        if (df) {
            fprintf(df, "run %zu\n", np);
            for (s = 0; s < tail; s++) {
                const size_t p = (size_t)queue[s];
                const float *P = &w->cs->pv[3 * p], *D = &dir[6 * p];
                double fr[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
                if (s < first_free) (void)lay_rim_frame(w, (int32_t)p, fr);
                fprintf(df, "%s %zu %.2f %.2f %.2f %.4f %.4f %.4f %.4f %.4f %.4f %.3f %.3f %.3f %.4f %.4f %.4f %.4f %.4f %.4f %.2f %.2f %d %.2f\n",
                        s < first_free ? "rim" : "free", p, (double)P[0], (double)P[1], (double)P[2], (double)D[0], (double)D[1], (double)D[2], (double)D[3],
                        (double)D[4], (double)D[5], sn[3 * p], sn[3 * p + 1], sn[3 * p + 2], fr[0], fr[1], fr[2], fr[3], fr[4], fr[5], pu[p], pq[p],
                        (int)index[p], sol && index[p] >= 0 ? sol[index[p]] * (180.0 / 3.14159265358979323846) : 0.0);
            }
            fclose(df);
        }
    }
    rc = 0;
out:
    Sparse_factor_free(&factor);
    lay_bins_free(&bins); free(pairs); free(stack);
    free(queue); free(order); free(sn); free(pu); free(pq); free(depth); free(tie); free(placed); free(nearby); free(live); free(rows); free(cols);
    free(vals); free(rhs); free(sol);
    return rc;
}

/* ---- the run -------------------------------------------------------------------------------------------------------- */
/* ---- the laid cells seated on the CT ------------------------------------------------------------------------------------ */

int SheetLay_seat(CubeTable *ct, CloseupRidgegrowGrid *g, int inward, int passes, double ramp_vox, int late, SheetLaySeatStats *st)
{
    const size_t W = g ? g->W : 0, H = g ? g->H : 0, n = W * H;
    const double t0 = ves_clock_sec();
    Arena_T arena = NULL;
    float *pos = NULL, *out = NULL;
    uint8_t *fz = NULL, *rf = NULL;
    TifxyzSheetOpts o;
    TifxyzSheetStats s1, s2;
    size_t i = 0, j = 0;
    int rc = -1;
    if (st) memset(st, 0, sizeof *st);
    if (!ct || !g || !st) return -1;
    if (n == 0) return 0;
    pos = (float *)malloc(3 * n * sizeof *pos); out = (float *)malloc(3 * n * sizeof *out); fz = (uint8_t *)calloc(n, 1);
    rf = (uint8_t *)calloc(n, 1);
    if (!pos || !out || !fz || !rf) goto done;
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            const size_t k = j * W + i, q = j * W + (inward < 0 ? W - 1 - i : i);   /* the node of cell k */
            const uint8_t s = g->state[k];
            int m = 0;
            for (m = 0; m < 3; m++) pos[(size_t)m * n + q] = s ? g->pos[3 * k + (size_t)m] : -1.0f;
            fz[q] = (uint8_t)(late ? (s != 0 && s != 2) : (s == 1 || s == 3 || s == 5));
            rf[q] = (uint8_t)(s == 1 || s == 5 || (!late && s == 3));
        }
    arena = Arena_new();
    memset(&o, 0, sizeof o); memset(&s1, 0, sizeof s1); memset(&s2, 0, sizeof s2);
    o.node_vox = g->cell > 0.0 ? g->cell : 1.0;
    o.frozen = fz;
    o.reference = rf;
    o.ramp_vox = ramp_vox;
    /* the FINE stage, passes times, each on the grid the last one moved (its profiles read again there).  Not the sheet
     * stage: its continuity flood seeds on the accepted cells and stops where their profiles, averaged along the sheet,
     * meet the laid cells' -- a laid patch standing apart from the accepted sheet makes the averaged profile's face jump
     * by that offset there (measured on the selftest's canvas: the flood took no ray past its seeds) */
    o.fine = 1;
    if (passes < 1) passes = 2;
    for (i = 0; i < (size_t)passes; i++) {
        if (TifxyzSheet_run(arena, ct, i == 0 ? pos : out, out, W, H, &o, i == 0 ? &s1 : &s2, NULL, NULL) != 0) goto done;
        if (i == 0) memcpy(&s2, &s1, sizeof s2);
    }
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            const size_t k = j * W + i, q = j * W + (inward < 0 ? W - 1 - i : i);
            int m = 0, moved = 0;
            if (g->state[k] != 2 && (late || g->state[k] != 4)) continue;
            for (m = 0; m < 3; m++) {
                const float v = out[(size_t)m * n + q];
                moved |= v != g->pos[3 * k + (size_t)m];
                g->pos[3 * k + (size_t)m] = v;
            }
            st->moved += (size_t)moved;
        }
    st->frozen = s1.n_frozen;
    st->inset = s1.inset_used;
    st->move_p01 = s1.move.p01; st->move_p50 = s1.move.p50; st->move_p99 = s1.move.p99; st->move_abs_mean = s1.move_abs_mean;
    st->fine_move_abs_mean = s2.move_abs_mean;          /* the last pass's */
    st->rays = s1.n_lattice; st->rays_face = s1.n_chosen;
    st->seconds = ves_clock_sec() - t0;
    rc = 0;
done:
    if (arena) Arena_dispose(&arena);
    free(pos); free(out); free(fz); free(rf);
    return rc;
}

/* ---- which measured face a laid cell takes: by continuity along the sheet ---------------------------------------------- */

typedef struct LayCItem { float key; uint32_t c; } LayCItem;
typedef struct LayCHeap { LayCItem *a; size_t n, cap; } LayCHeap;

static int lay_cheap_push(LayCHeap *h, float key, uint32_t c)
{
    size_t i = 0;
    if (h->n == h->cap) {
        const size_t cap = h->cap ? 2 * h->cap : 4096;
        LayCItem *a = (LayCItem *)realloc(h->a, cap * sizeof *a);
        if (!a) return -1;
        h->a = a; h->cap = cap;
    }
    i = h->n++;
    while (i > 0) {
        const size_t up = (i - 1) / 2;
        if (h->a[up].key <= key) break;
        h->a[i] = h->a[up];
        i = up;
    }
    h->a[i].key = key; h->a[i].c = c;
    return 0;
}

static LayCItem lay_cheap_pop(LayCHeap *h)
{
    const LayCItem top = h->a[0], last = h->a[--h->n];
    size_t i = 0;
    for (;;) {
        size_t k = 2 * i + 1;
        if (k >= h->n) break;
        if (k + 1 < h->n && h->a[k + 1].key < h->a[k].key) k++;
        if (last.key <= h->a[k].key) break;
        h->a[i] = h->a[k];
        i = k;
    }
    if (h->n) h->a[i] = last;
    return top;
}

/* a (W x H) smoothed in place: three passes of a box of half-width r each way (close to a Gaussian of sqrt(r (r + 1))
 * cells), zero outside the raster and divided by the full box.  tmp: W * H floats.  0 or -1 (memory) */
static int lay_blur(float *a, float *tmp, size_t W, size_t H, int r)
{
    const size_t m = (W > H ? W : H) + 1;
    const double norm = 1.0 / (double)(2 * r + 1);
    double *rows = NULL;
    int pass = 0, nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    rows = (double *)malloc((size_t)nth * m * sizeof *rows);
    if (!rows) return -1;
    for (pass = 0; pass < 3; pass++) {
        long jj = 0, ii = 0;
#pragma omp parallel for schedule(static)
        for (jj = 0; jj < (long)H; jj++) {
            double *row = rows;
            const float *src = a + (size_t)jj * W;
            float *dst = tmp + (size_t)jj * W;
            size_t i = 0;
#ifdef _OPENMP
            row = rows + (size_t)omp_get_thread_num() * m;
#endif
            row[0] = 0.0;
            for (i = 0; i < W; i++) row[i + 1] = row[i] + (double)src[i];
            for (i = 0; i < W; i++) {
                const size_t lo = i > (size_t)r ? i - (size_t)r : 0, hi = i + (size_t)r + 1 < W ? i + (size_t)r + 1 : W;
                dst[i] = (float)((row[hi] - row[lo]) * norm);
            }
        }
#pragma omp parallel for schedule(static)
        for (ii = 0; ii < (long)W; ii++) {
            double *row = rows;
            size_t j = 0;
#ifdef _OPENMP
            row = rows + (size_t)omp_get_thread_num() * m;
#endif
            row[0] = 0.0;
            for (j = 0; j < H; j++) row[j + 1] = row[j] + (double)tmp[j * W + (size_t)ii];
            for (j = 0; j < H; j++) {
                const size_t lo = j > (size_t)r ? j - (size_t)r : 0, hi = j + (size_t)r + 1 < H ? j + (size_t)r + 1 : H;
                a[j * W + (size_t)ii] = (float)((row[hi] - row[lo]) * norm);
            }
        }
    }
    free(rows);
    return 0;
}

typedef struct LayCont {
    const CloseupRidgegrowGrid *g;
    const int32_t *lidx;          /* [nn] a laid cell's number, -1 */
    const uint32_t *lcell;        /* [nl] its canvas cell */
    const double *lp, *lnrm;      /* [nl*3] its point on the cut; the cut's unit normal there */
    const double *lhit, *lnear;   /* [nl*LAY_HITS] its faces' offsets on that normal; [nl*4] the point beside it and its offset */
    const uint8_t *lnh;
    double *chosen, *tp;          /* [nl] the offset taken; [nl*3] the point taken */
    uint8_t *how;
    double link, step;            /* link_vox along the normal; the bound on the 3-D step from the taken point */
    LayCHeap heap;
} LayCont;

/* Of laid cell e's candidates -- its faces on the normal or, with none, the point beside it -- the one that CONTINUES the
 * sheet from the point R with the normal n: the least |(A - R) . n| within w->link, with |A - R| within w->step.  1 and
 * *t, *beside, *cost; 0: none does. */
static int lay_cont_pick(const LayCont *w, size_t e, const double R[3], const double n[3], double *t, int *beside, double *cost)
{
    double best = DBL_MAX, d[3];
    int q = 0, m = 0, got = 0;
    *beside = 0;
    for (q = 0; q < (int)w->lnh[e]; q++) {
        const double tq = (double)w->lhit[LAY_HITS * e + (size_t)q];
        double along = 0.0;
        for (m = 0; m < 3; m++) d[m] = (double)w->lp[3 * e + (size_t)m] + tq * (double)w->lnrm[3 * e + (size_t)m] - R[m];
        along = fabs(lay_dot(d, n));
        if (along <= w->link && sqrt(lay_dot(d, d)) <= w->step && along < best) { best = along; *t = tq; got = 1; }
    }
    if (w->lnh[e] == 0 && !isnan(w->lnear[4 * e + 3])) {
        double along = 0.0;
        for (m = 0; m < 3; m++) d[m] = (double)w->lnear[4 * e + (size_t)m] - R[m];
        along = fabs(lay_dot(d, n));
        if (along <= w->link && sqrt(lay_dot(d, d)) <= w->step) { best = along; *t = (double)w->lnear[4 * e + 3]; *beside = 1; got = 1; }
    }
    *cost = best;
    return got;
}

/* Of laid cell c's candidates, the one whose offset is nearest `to` (offsets along the cell's own normal from its own
 * point on the cut).  1 and *t, *beside; 0: the cell has none. */
static int lay_cand(const LayCont *w, size_t c, double to, double *t, int *beside)
{
    double best = DBL_MAX;
    int q = 0;
    *beside = 0;
    for (q = 0; q < (int)w->lnh[c]; q++) {
        const double d = fabs((double)w->lhit[LAY_HITS * c + (size_t)q] - to);
        if (d < best) { best = d; *t = (double)w->lhit[LAY_HITS * c + (size_t)q]; }
    }
    if (w->lnh[c] != 0) return 1;
    if (isnan(w->lnear[4 * c + 3])) return 0;
    *t = (double)w->lnear[4 * c + 3]; *beside = 1;
    return 1;
}

static int lay_cont_take(LayCont *w, size_t e, double t, int beside, int how, double cost)
{
    int m = 0;
    w->chosen[e] = t; w->how[e] = (uint8_t)(how | (beside ? 16 : 0));
    for (m = 0; m < 3; m++)
        w->tp[3 * e + (size_t)m] = beside ? w->lnear[4 * e + (size_t)m] : w->lp[3 * e + (size_t)m] + t * w->lnrm[3 * e + (size_t)m];
    return lay_cheap_push(&w->heap, (float)cost, (uint32_t)e);
}

/* From the cells on the heap: a 4-neighbour with no face yet takes its face that continues the taken one (lay_cont_pick
 * against the taken point and its normal), the smoothest continuation first.  The number taken; SIZE_MAX: no memory. */
static size_t lay_cont_flood(LayCont *w)
{
    const size_t W = w->g->W, H = w->g->H;
    size_t taken = 0;
    while (w->heap.n) {
        const LayCItem it = lay_cheap_pop(&w->heap);
        const size_t c = it.c, K = w->lcell[c], i = K % W, j = K / W;
        double R[3], n[3];
        int d = 0, m = 0;
        for (m = 0; m < 3; m++) { R[m] = (double)w->tp[3 * c + (size_t)m]; n[m] = (double)w->lnrm[3 * c + (size_t)m]; }
        for (d = 0; d < 4; d++) {
            size_t N = K;
            int32_t e = -1;
            double t = 0.0, cost = 0.0;
            int beside = 0;
            if (d == 0) { if (i == 0) continue; N = K - 1; }
            else if (d == 1) { if (i + 1 >= W) continue; N = K + 1; }
            else if (d == 2) { if (j == 0) continue; N = K - W; }
            else { if (j + 1 >= H) continue; N = K + W; }
            e = w->lidx[N];
            if (e < 0 || w->how[e]) continue;
            if (!lay_cont_pick(w, (size_t)e, R, n, &t, &beside, &cost)) continue;
            if (lay_cont_take(w, (size_t)e, t, beside, 2, cost) != 0) return SIZE_MAX;
            taken++;
        }
    }
    return taken;
}

/* Which measured face each laid cell takes, by continuity (2026-11-18; pipeline_constants.h, SHEET_LAY_CONTINUITY).
 *   1. A laid cell beside the accepted sheet (a known 4-neighbour) takes the face that continues the sheet from its known
 *      neighbours (lay_cont_pick against their mean point, along the cell's normal).
 *   2. From the taken cells a neighbour takes the face that continues the taken one, compared in 3-D: along the taken
 *      cell's normal within link_vox and within SHEET_LAY_CONT_STEP_CELLS cells + link_vox of it (lay_cont_flood).  A jump
 *      of the cut between two cells is a jump of their points, so it is not continued either.
 *   3. What that does not reach starts from the FIELD of the offsets known so far (the faces taken and, at the sheet's rim,
 *      the sheet's own offset; offsets along each cell's normal from its point on the cut; a box-smoothed mean over
 *      SHEET_LAY_CONT_NARROW_CELLS handing over to SHEET_LAY_CONT_WIDE_CELLS and then to the median, where it holds few
 *      or none): a face within the tolerance of the field starts a stretch, and step 2 runs from it.  The tolerance goes
 *      from seed_vox to link_vox over SHEET_LAY_CONT_ROUNDS rounds, the field made anew each round.
 * Out: w->chosen / w->tp / w->how for the cells that took a face (how 1 beside the sheet, 2 a neighbour's, 3 from the
 * field; + 16 the point beside the normal); field[c] the field at the end (NaN: no offset known anywhere).  A cell that
 * takes none is the caller's membrane at the field's offset: no measured papyrus there, and never another surface's.
 * 0 or -1 (memory). */
static int lay_continuity(LayCont *w, const SheetLayOpts *o, size_t nl, double *field, SheetLayStats *S)
{
    enum { NB = 640 };                              /* the median's bins: 0.05 vox over -16 .. 16 */
    const CloseupRidgegrowGrid *g = w->g;
    const size_t W = g->W, H = g->H;
    double *ref = NULL;
    float *num = NULL, *den = NULL, *wnum = NULL, *wden = NULL, *tmp = NULL;
    size_t c = 0, i0 = SIZE_MAX, i1 = 0, j0 = SIZE_MAX, j1 = 0, BW = 0, BH = 0, nb = 0;
    size_t n_rim = 0, n_link = 0, n_field = 0, n_refused = 0, n_bare = 0, taken = 0;
    double gap = 0.0;
    int round = 0, rc = -1;
    for (c = 0; c < nl; c++) {
        const size_t K = w->lcell[c], i = K % W, j = K / W;
        w->chosen[c] = NAN; w->how[c] = 0; field[c] = NAN;
        if (i < i0) i0 = i;
        if (i > i1) i1 = i;
        if (j < j0) j0 = j;
        if (j > j1) j1 = j;
    }
    if (nl == 0) return 0;
    BW = i1 - i0 + 1; BH = j1 - j0 + 1; nb = BW * BH;          /* the field on the laid cells' bounding box */
    ref = (double *)malloc(nl * sizeof *ref);
    num = (float *)malloc(nb * sizeof *num); den = (float *)malloc(nb * sizeof *den);
    wnum = (float *)malloc(nb * sizeof *wnum); wden = (float *)malloc(nb * sizeof *wden); tmp = (float *)malloc(nb * sizeof *tmp);
    if (!ref || !num || !den || !wnum || !wden || !tmp) goto out;

    /* 1. beside the accepted sheet: the face that continues it (and, for the field, the sheet's own offset there) */
    for (c = 0; c < nl; c++) {
        const size_t K = w->lcell[c], i = K % W, j = K / W;
        double R[3] = { 0, 0, 0 }, n[3], t = 0.0, cost = 0.0, off = 0.0;
        int cnt = 0, d = 0, m = 0, beside = 0;
        ref[c] = NAN;
        for (d = 0; d < 4; d++) {
            size_t N = K;
            if (d == 0) { if (i == 0) continue; N = K - 1; }
            else if (d == 1) { if (i + 1 >= W) continue; N = K + 1; }
            else if (d == 2) { if (j == 0) continue; N = K - W; }
            else { if (j + 1 >= H) continue; N = K + W; }
            if (w->lidx[N] >= 0 || !(g->state[N] == 1 || g->state[N] == 5)) continue;
            for (m = 0; m < 3; m++) R[m] += (double)g->pos[3 * N + (size_t)m];
            cnt++;
        }
        if (!cnt) continue;
        for (m = 0; m < 3; m++) { R[m] /= (double)cnt; n[m] = (double)w->lnrm[3 * c + (size_t)m]; off += (R[m] - (double)w->lp[3 * c + (size_t)m]) * n[m]; }
        ref[c] = off;
        if (!lay_cont_pick(w, c, R, n, &t, &beside, &cost)) continue;
        if (lay_cont_take(w, c, t, beside, 1, cost) != 0) goto out;
        n_rim++;
    }
    /* 2. their neighbours, neighbour by neighbour */
    taken = lay_cont_flood(w);
    if (taken == SIZE_MAX) goto out;
    n_link += taken;

    /* 3. what that did not reach: started from the field of the offsets known so far */
    for (round = 0; round <= SHEET_LAY_CONT_ROUNDS; round++) {
        const double tol = SHEET_LAY_CONT_ROUNDS > 1 ? o->seed_vox + (o->link_vox - o->seed_vox) * (double)round / (double)(SHEET_LAY_CONT_ROUNDS - 1)
                                                      : o->link_vox;
        size_t hist[NB], ns = 0, started = 0, cum = 0;
        double prior = 0.0;
        int b = 0, fallback = 0;
        memset(hist, 0, sizeof hist);
        memset(num, 0, nb * sizeof *num); memset(den, 0, nb * sizeof *den);
        for (c = 0; c < nl; c++) {
            const size_t K = w->lcell[c], at = (K / W - j0) * BW + (K % W - i0);
            const double v = w->how[c] ? w->chosen[c] : ref[c];
            if (isnan(v)) continue;
            num[at] = (float)v; den[at] = 1.0f; ns++;
            b = (int)floor(((double)v + 16.0) / 0.05);
            hist[b < 0 ? 0 : b >= NB ? NB - 1 : b]++;
        }
        if (ns == 0) {      /* no offset known anywhere (no accepted cell beside a laid one): the typical face nearest the cut */
            for (c = 0; c < nl; c++) {
                double t = 0.0;
                int beside = 0;
                if (!lay_cand(w, c, 0.0, &t, &beside)) continue;
                b = (int)floor((t + 16.0) / 0.05);
                hist[b < 0 ? 0 : b >= NB ? NB - 1 : b]++; ns++;
            }
            if (ns == 0) break;                       /* no face at all: every cell is the caller's membrane on the cut */
            fallback = 1;
        }
        for (b = 0; b < NB; b++) { cum += hist[b]; if (2 * cum >= ns) break; }
        prior = -16.0 + ((double)(b < NB ? b : NB - 1) + 0.5) * 0.05;
        if (fallback) {
            for (c = 0; c < nl; c++) field[c] = prior;
        } else {
            memcpy(wnum, num, nb * sizeof *num); memcpy(wden, den, nb * sizeof *den);
            if (lay_blur(num, tmp, BW, BH, SHEET_LAY_CONT_NARROW_CELLS) != 0 || lay_blur(den, tmp, BW, BH, SHEET_LAY_CONT_NARROW_CELLS) != 0 ||
                lay_blur(wnum, tmp, BW, BH, SHEET_LAY_CONT_WIDE_CELLS) != 0 || lay_blur(wden, tmp, BW, BH, SHEET_LAY_CONT_WIDE_CELLS) != 0) goto out;
            for (c = 0; c < nl; c++) {
                const size_t K = w->lcell[c], at = (K / W - j0) * BW + (K % W - i0);
                const double fw = ((double)wnum[at] + SHEET_LAY_CONT_PRIOR_W * prior) / ((double)wden[at] + SHEET_LAY_CONT_PRIOR_W);
                field[c] = ((double)num[at] + SHEET_LAY_CONT_PRIOR_W * fw) / ((double)den[at] + SHEET_LAY_CONT_PRIOR_W);
            }
        }
        if (round == SHEET_LAY_CONT_ROUNDS) break;    /* the last field is for the cells that took no face */
        for (c = 0; c < nl; c++) {
            double t = 0.0;
            int beside = 0;
            if (w->how[c] || !lay_cand(w, c, (double)field[c], &t, &beside) || fabs(t - (double)field[c]) > tol) continue;
            if (lay_cont_take(w, c, t, beside, 3, fabs(t - (double)field[c])) != 0) goto out;
            started++;
        }
        n_field += started;
        taken = lay_cont_flood(w);
        if (taken == SIZE_MAX) goto out;
        n_link += taken;
    }
    for (c = 0; c < nl; c++) {
        double t = 0.0;
        int beside = 0;
        if (w->how[c]) continue;
        if (!lay_cand(w, c, isnan(field[c]) ? 0.0 : (double)field[c], &t, &beside)) { n_bare++; continue; }
        n_refused++;
        if (!isnan(field[c])) gap += fabs(t - (double)field[c]);
    }
    S->cont = 1; S->cont_rim = n_rim; S->cont_linked = n_link; S->cont_field = n_field; S->cont_refused = n_refused; S->cont_bare = n_bare;
    S->cont_refused_gap = n_refused ? gap / (double)n_refused : 0.0;
    rc = 0;
out:
    free(ref); free(num); free(den); free(wnum); free(wden); free(tmp);
    return rc;
}

int SheetLay_run(const CutSurface *cs, CloseupRidgegrowGrid *g, const SheetLayGeometry *geom, const SheetLayOpts *o,
                 SheetLayStats *st)
{
    const double t0 = ves_clock_sec();
    const size_t nn = g->W * g->H, np = cs->np;
    LayWork w;
    LayBins cells, gbins;
    SheetLayStats S;
    LayPair *pairs = NULL;
    float *fuv = NULL;                   /* [nf*2] the canvas position of a face on the sheet; -FLT_MAX: not on it */
    double *acc = NULL;                  /* [np*19] the patches' sums over their faces on the sheet */
    int32_t *index = NULL, *ctri = NULL; /* [np] the unknown's number; [nn] the triangle a target cell falls in */
    float *cl = NULL, *cscore = NULL;    /* [nn*2] its barycentric coordinates there; [nn] how far from its own size it is laid */
    uint8_t *cflip = NULL;
    int *rows = NULL, *cols = NULL;
    double *vals = NULL, *rhs = NULL, *sol = NULL;
    float *gdir = NULL;                  /* guided: [np*6] the sheet's directions at the patches (lay_guide) */
    double *gw = NULL;                   /* guided: [ne] the edges' weights over the triangles that take part whole */
    uint8_t *gok = NULL;
    int32_t *lidx = NULL;                /* step 5: [nn] a laid cell's number (-1: not laid in this run) */
    uint32_t *lcell = NULL;              /* ... [nl] its canvas cell */
    double *lp = NULL, *lnrm = NULL;     /* ... [nl*3] its point on the cut; the cut's unit normal there */
    double *lhit = NULL, *lnear = NULL;  /* ... [nl*LAY_HITS] the measured faces on that normal; [nl*4] the point beside it, its offset */
    double *lmemb = NULL, *lchosen = NULL, *lfield = NULL, *ltp = NULL;  /* ... [nl] the cut's own face; the face taken; the
                                                                          * offsets' field; [nl*3] the point taken */
    uint8_t *lnh = NULL, *lhow = NULL;
    SparseFactor_T factor = NULL;
    size_t k = 0, nknown = 0, nu = 0, nt = 0;
    long kk = 0;
    double sense = 0.0;
    int rc = -1, fail = 0;
    memset(&w, 0, sizeof w); memset(&cells, 0, sizeof cells); memset(&gbins, 0, sizeof gbins); memset(&S, 0, sizeof S);
    if (st) memset(st, 0, sizeof *st);
    w.cs = cs; w.g = g; w.o = o;
    for (k = 0; k < nn; k++) { nknown += g->state[k] == 1; S.target += lay_open(g, k); }
    S.known = nknown;
    if (S.target == 0) { if (st) *st = S; return 0; }
    if (nknown == 0 || np == 0) return -2;

    /* 1. the faces of the cut on the accepted sheet, and the patches pinned by them */
    pairs = (LayPair *)malloc(nknown * sizeof *pairs);
    fuv = (float *)malloc((cs->nf ? cs->nf : 1) * 2 * sizeof *fuv);
    acc = (double *)calloc(np * 19, sizeof *acc);
    w.fix = (uint8_t *)calloc(np, 1); w.used = (uint8_t *)calloc(np, 1); w.have = (uint8_t *)calloc(np, 1);
    w.cu = (double *)calloc(np, sizeof *w.cu); w.cv = (double *)calloc(np, sizeof *w.cv);
    if (!pairs || !fuv || !acc || !w.fix || !w.used || !w.have || !w.cu || !w.cv) goto out;
    {
        size_t at = 0;
        for (k = 0; k < nn; k++) {
            const float *P = &g->pos[3 * k];
            if (g->state[k] != 1) continue;
            pairs[at].key = lay_pack((long)floor(P[0] / LAY_CELL_BIN), (long)floor(P[1] / LAY_CELL_BIN), (long)floor(P[2] / LAY_CELL_BIN));
            pairs[at++].item = (uint32_t)k;
        }
        if (lay_bins_build(&cells, LAY_CELL_BIN, pairs, nknown) != 0) goto out;
        free(pairs); pairs = NULL;
    }
#pragma omp parallel for schedule(static)
    for (kk = 0; kk < (long)cs->nf; kk++) {
        double c[3], best = o->on_vox * o->on_vox;
        long lo[3], hi[3], bz = 0, by = 0, bx = 0;
        uint32_t hit = LAY_NONE;
        int q = 0;
        CutSurface_centre(cs, (size_t)kk, c);
        for (q = 0; q < 3; q++) { lo[q] = (long)floor((c[q] - o->on_vox) / LAY_CELL_BIN); hi[q] = (long)floor((c[q] + o->on_vox) / LAY_CELL_BIN); }
        for (bz = lo[0]; bz <= hi[0]; bz++) for (by = lo[1]; by <= hi[1]; by++) for (bx = lo[2]; bx <= hi[2]; bx++) {
            uint32_t first = 0, count = 0, i = 0;
            if (!lay_bins_find(&cells, bz, by, bx, &first, &count)) continue;
            for (i = first; i < first + count; i++) {
                const float *P = &g->pos[3 * (size_t)cells.item[i]];
                const double d = (P[0] - c[0]) * (P[0] - c[0]) + (P[1] - c[1]) * (P[1] - c[1]) + (P[2] - c[2]) * (P[2] - c[2]);
                if (d <= best) { best = d; hit = cells.item[i]; }
            }
        }
        if (hit == LAY_NONE) fuv[2 * kk] = fuv[2 * kk + 1] = -FLT_MAX;
        else lay_face_uv(g, hit, c, &fuv[2 * kk], &fuv[2 * kk + 1]);
    }
    lay_bins_free(&cells);
    /* per patch: [0] faces on the sheet, [1..2] their canvas sum, [3..5] their centres' sum; then [6] the farthest canvas
     * deviation, [7..12] the centres' covariance (zz zy zx yy yx xx), [13..15] and [16..18] its products with u and v */
    for (k = 0; k < cs->nf; k++) {
        double *A = &acc[19 * (size_t)cs->fpatch[k]], c[3];
        if (fuv[2 * k] == -FLT_MAX) continue;
        CutSurface_centre(cs, k, c);
        A[0] += 1.0; A[1] += fuv[2 * k]; A[2] += fuv[2 * k + 1]; A[3] += c[0]; A[4] += c[1]; A[5] += c[2];
        S.faces_on++;
    }
    for (k = 0; k < cs->nf; k++) {
        double *A = &acc[19 * (size_t)cs->fpatch[k]], c[3], du = 0.0, dv = 0.0, dev = 0.0;
        if (fuv[2 * k] == -FLT_MAX) continue;
        CutSurface_centre(cs, k, c);
        c[0] -= A[3] / A[0]; c[1] -= A[4] / A[0]; c[2] -= A[5] / A[0];
        du = fuv[2 * k] - A[1] / A[0]; dv = fuv[2 * k + 1] - A[2] / A[0];
        dev = hypot(du, dv);
        if (dev > A[6]) A[6] = dev;
        A[7] += c[0] * c[0]; A[8] += c[0] * c[1]; A[9] += c[0] * c[2]; A[10] += c[1] * c[1]; A[11] += c[1] * c[2]; A[12] += c[2] * c[2];
        A[13] += c[0] * du; A[14] += c[1] * du; A[15] += c[2] * du; A[16] += c[0] * dv; A[17] += c[1] * dv; A[18] += c[2] * dv;
    }
    free(fuv); fuv = NULL;
    for (k = 0; k < cs->nt * 3; k++) w.used[cs->tri[k]] = 1;
    for (k = 0; k < np; k++) {
        const double *A = &acc[19 * k];
        const double nfp = (double)(cs->pfirst[k + 1] - cs->pfirst[k]);
        double m[6], off[3], y[3], du = 0.0, dv = 0.0;
        if (A[0] <= 0.0 || A[0] < o->on_share * nfp) continue;
        if (A[6] > o->spread_px) { S.pinned_twice++; continue; }
        /* the canvas position of the patch's centre: the faces on the sheet give a linear map, carried from their own
         * centre to the centre of all the patch's faces (the same for a patch wholly on the sheet).  One voxel^2 a face is
         * added to the covariance: it holds the map still across the sheet, where the faces spread a fraction of a voxel */
        off[0] = cs->pv[3 * k] - A[3] / A[0]; off[1] = cs->pv[3 * k + 1] - A[4] / A[0]; off[2] = cs->pv[3 * k + 2] - A[5] / A[0];
        memcpy(m, &A[7], sizeof m);
        m[0] += A[0]; m[3] += A[0]; m[5] += A[0];
        if (lay_solve3(m, off, y)) {
            du = A[13] * y[0] + A[14] * y[1] + A[15] * y[2]; dv = A[16] * y[0] + A[17] * y[1] + A[18] * y[2];
            if (hypot(du, dv) > 16.0) du = dv = 0.0;
        }
        w.fix[k] = 1; w.have[k] = 1; w.cu[k] = A[1] / A[0] + du; w.cv[k] = A[2] / A[0] + dv;
        S.pinned++;
    }
    free(acc); acc = NULL;
    if (S.pinned == 0) { rc = -2; goto out; }
    if (lay_mesh_build(cs, &w.mesh) != 0) goto out;

    /* the canvas's turning sense against the mesh's and against the patches' normals (from the triangles pinned whole) */
    {
        double sum2 = 0.0, sumn = 0.0;
        for (k = 0; k < cs->nt; k++) {
            const int32_t *T = &cs->tri[3 * k];
            double P[3][3], e1[3], e2[3], cr[3], nm[3];
            int q = 0, c = 0;
            if (w.fix[T[0]] != 1 || w.fix[T[1]] != 1 || w.fix[T[2]] != 1) continue;
            for (q = 0; q < 3; q++) for (c = 0; c < 3; c++) P[q][c] = cs->pv[3 * (size_t)T[q] + (size_t)c];
            for (c = 0; c < 3; c++) nm[c] = (double)cs->pn[3 * (size_t)T[0] + (size_t)c] + cs->pn[3 * (size_t)T[1] + (size_t)c] + cs->pn[3 * (size_t)T[2] + (size_t)c];
            lay_sub(P[1], P[0], e1); lay_sub(P[2], P[0], e2); lay_cross(e1, e2, cr);
            sum2 += (w.cu[T[1]] - w.cu[T[0]]) * (w.cv[T[2]] - w.cv[T[0]]) - (w.cu[T[2]] - w.cu[T[0]]) * (w.cv[T[1]] - w.cv[T[0]]);
            sumn += lay_dot(cr, nm);
        }
        sense = sum2 < 0.0 ? -1.0 : 1.0;
        w.turn = sense * (sumn < 0.0 ? -1.0 : 1.0);
        w.sense = sense;
    }

    /* 2. the openings (the guided lay pins none: its free border lies where the sheet's directions put it) */
    if (o->mouth_cells > 0 && !o->guided && lay_mouths(&w, &S) != 0) goto out;

    /* 3. the free patches that hang on a pinned one, and the solve */
    index = (int32_t *)malloc(np * sizeof *index);
    if (!index) goto out;
    {
        int32_t *queue = (int32_t *)malloc(np * sizeof *queue);
        size_t head = 0, tail = 0;
        if (!queue) goto out;
        for (k = 0; k < np; k++) { index[k] = -1; if (w.fix[k] && w.used[k]) queue[tail++] = (int32_t)k; }
        while (head < tail) {
            const int32_t v = queue[head++];
            uint32_t a = 0;
            for (a = w.mesh.afirst[v]; a < w.mesh.afirst[v + 1]; a++) {
                const int32_t t = w.mesh.ato[a];
                if (w.fix[t] || index[t] >= 0) continue;
                index[t] = (int32_t)nu++; queue[tail++] = t;
            }
        }
        free(queue);
        for (k = 0; k < np; k++) S.adrift += w.used[k] && !w.fix[k] && index[k] < 0;
    }
    if (o->guided && nu) {         /* the sheet's directions over the free patches; only the papyrus near the target is solved */
        gdir = (float *)malloc(np * 6 * sizeof *gdir); gok = (uint8_t *)malloc(np);
        gw = (double *)malloc((w.mesh.ne ? w.mesh.ne : 1) * sizeof *gw);
        if (!gdir || !gok || !gw) goto out;
        fail = lay_guide(&w, index, &nu, gdir, gok, gw, &S);
        if (fail != 0) { rc = fail; goto out; }
    }
    S.solved = nu;
    if (nu) {
        /* The conformal energy: the two coordinates' Dirichlet energies less the signed canvas area, triangle by triangle
         * (each triangle's own energy is non-negative, whatever the mesh's defects).  A triangle's area is the sum of
         * (u_i v_j - u_j v_i) / 2 over its edges i -> j; inside a clean mesh the two triangles of an edge cancel, so u and
         * v are coupled along the border only.  Unknown k's u is number k, its v number nu + k. */
        size_t e = 0, border = 0, cap = 0;
        for (e = 0; e < w.mesh.ne; e++) border += fabs(w.mesh.edge[e].area) > 1e-12;
        cap = 2 * (w.mesh.ne + nu) + 2 * border;
        rows = (int *)malloc(cap * sizeof *rows); cols = (int *)malloc(cap * sizeof *cols);
        vals = (double *)malloc(cap * sizeof *vals); rhs = (double *)calloc(nu * 2, sizeof *rhs);
        sol = (double *)calloc(nu * 2, sizeof *sol);
        if (!rows || !cols || !vals || !rhs || !sol) goto out;
        for (k = 0; k < 2 * nu; k++) { rows[k] = cols[k] = (int)k; vals[k] = 1e-9; }   /* a flap that hangs on one pinned patch may turn
                                                                                          * about it for nothing: this holds it */
        nt = 2 * nu;
        for (e = 0; e < w.mesh.ne; e++) {
            const LayEdge *E = &w.mesh.edge[e];
            const int32_t ia = index[E->lo], ib = index[E->hi];
            const double ew = gw ? gw[e] : E->w;        /* guided: over the triangles that take part whole */
            if (ia >= 0 && ib >= 0) {
                rows[nt] = ia > ib ? ia : ib; cols[nt] = ia > ib ? ib : ia; vals[nt++] = -ew;
                rows[nt] = (int)nu + (ia > ib ? ia : ib); cols[nt] = (int)nu + (ia > ib ? ib : ia); vals[nt++] = -ew;
                vals[ia] += ew; vals[ib] += ew; vals[nu + (size_t)ia] += ew; vals[nu + (size_t)ib] += ew;
            } else if (ia >= 0 && w.fix[E->hi]) {
                vals[ia] += ew; vals[nu + (size_t)ia] += ew;
                rhs[ia] += ew * w.cu[E->hi]; rhs[nu + (size_t)ia] += ew * w.cv[E->hi];
            } else if (ib >= 0 && w.fix[E->lo]) {
                vals[ib] += ew; vals[nu + (size_t)ib] += ew;
                rhs[ib] += ew * w.cu[E->lo]; rhs[nu + (size_t)ib] += ew * w.cv[E->lo];
            }
            if (gdir && ((ia >= 0 && (ib >= 0 || w.fix[E->hi])) || (ib >= 0 && w.fix[E->lo]))) {
                /* guided: the edge's two patches lie as far apart on the canvas as the sheet's directions put the mesh's
                 * step between them: w |x_hi - x_lo - g|^2 */
                double gu = 0.0, gv = 0.0;
                if (lay_guide_step(cs, gdir, gok, (size_t)E->lo, (size_t)E->hi, &gu, &gv)) {
                    if (ia >= 0) { rhs[ia] -= ew * gu; rhs[nu + (size_t)ia] -= ew * gv; }
                    if (ib >= 0) { rhs[ib] += ew * gu; rhs[nu + (size_t)ib] += ew * gv; }
                }
            }
            if (fabs(E->area) > 1e-12 && o->conformal) {       /* the triangles' areas do not cancel here: the mesh's border */
                const int32_t vi = E->lo, vj = E->hi;
                const int32_t ii = index[vi], ij = index[vj];
                const double h = 0.5 * sense * E->area;
                /* energy term -h (u_i v_j - u_j v_i): the matrix entries (u_i, v_j) = -h and (u_j, v_i) = +h */
                if (ii >= 0 && ij >= 0) {
                    rows[nt] = (int)nu + ij; cols[nt] = ii; vals[nt++] = -h;
                    rows[nt] = (int)nu + ii; cols[nt] = ij; vals[nt++] = h;
                } else if (ii >= 0 && w.fix[vj]) {     /* j pinned: u_i's row holds -h v_j, v_i's row +h u_j */
                    rhs[ii] += h * w.cv[vj]; rhs[nu + (size_t)ii] -= h * w.cu[vj];
                } else if (ij >= 0 && w.fix[vi]) {     /* i pinned: v_j's row holds -h u_i, u_j's row +h v_i */
                    rhs[nu + (size_t)ij] += h * w.cu[vi]; rhs[ij] -= h * w.cv[vi];
                }
            }
        }
        if (2 * nu > (size_t)INT32_MAX / 2 || nt > (size_t)INT32_MAX / 2 || Sparse_factor_spd((int)(2 * nu), (int)nt, rows, cols, vals, &factor) != 0 ||
            Sparse_factor_solve(factor, rhs, sol) != 0) { rc = -3; goto out; }
        for (k = 0; k < np; k++) if (index[k] >= 0) { w.cu[k] = sol[index[k]]; w.cv[k] = sol[nu + (size_t)index[k]]; w.have[k] = 1; }
        if (gdir && getenv("SHEET_LAY_GUIDE_DUMP")) {       /* diagnosis: the solved patches' places, and the mesh's edges among them
                                                             * with the step the directions ask and the step the solve gave */
            FILE *df = fopen(getenv("SHEET_LAY_GUIDE_DUMP"), "a");
            if (df) {
                for (k = 0; k < np; k++) if (index[k] >= 0) fprintf(df, "solved %zu %.2f %.2f\n", k, w.cu[k], w.cv[k]);
                for (e = 0; e < w.mesh.ne; e++) {
                    const LayEdge *E = &w.mesh.edge[e];
                    double gu = 0.0, gv = 0.0;
                    if ((index[E->lo] < 0 && index[E->hi] < 0) || !w.have[E->lo] || !w.have[E->hi] || gw[e] == 0.0) continue;
                    if (!lay_guide_step(cs, gdir, gok, (size_t)E->lo, (size_t)E->hi, &gu, &gv)) continue;
                    fprintf(df, "edge %d %d %.4f %.3f %.3f %.3f %.3f\n", (int)E->lo, (int)E->hi, gw[e], gu, gv, w.cu[E->hi] - w.cu[E->lo],
                            w.cv[E->hi] - w.cv[E->lo]);
                }
                fclose(df);
            }
        }
        Sparse_factor_free(&factor);
        free(rows); free(cols); free(vals); free(rhs); free(sol);
        rows = cols = NULL; vals = rhs = sol = NULL;
    }

    if (getenv("SHEET_LAY_DEBUG_BOX")) {      /* diagnosis only: what the map does with the cut's patches in a 3-D box "z0,z1,y0,y1,x0,x1" */
        double bx[6] = { 0, 0, 0, 0, 0, 0 }, umin = 1e300, umax = -1e300, vmin = 1e300, vmax = -1e300, ratio = 0.0;
        size_t inb = 0, used = 0, fixed = 0, placed = 0, tri_in = 0, t_thin = 0, t_fat = 0, t_turn = 0, t_ok = 0, t_unplaced = 0;
        if (sscanf(getenv("SHEET_LAY_DEBUG_BOX"), "%lf,%lf,%lf,%lf,%lf,%lf", &bx[0], &bx[1], &bx[2], &bx[3], &bx[4], &bx[5]) == 6) {
            FILE *dump = getenv("SHEET_LAY_DEBUG_DUMP") ? fopen(getenv("SHEET_LAY_DEBUG_DUMP"), "w") : NULL;
            if (dump) fprintf(dump, "patch,z,y,x,u,v,pinned,placed\n");
            for (k = 0; k < np; k++) {
                const float *c = &cs->pv[3 * k];
                if (c[0] < bx[0] || c[0] >= bx[1] || c[1] < bx[2] || c[1] >= bx[3] || c[2] < bx[4] || c[2] >= bx[5]) continue;
                if (dump) fprintf(dump, "%zu,%.2f,%.2f,%.2f,%.3f,%.3f,%d,%d\n", k, (double)c[0], (double)c[1], (double)c[2], w.cu[k], w.cv[k], (int)w.fix[k], (int)w.have[k]);
                inb++; used += w.used[k]; fixed += w.fix[k]; placed += w.have[k];
                if (w.have[k]) {
                    if (w.cu[k] < umin) umin = w.cu[k];
                    if (w.cu[k] > umax) umax = w.cu[k];
                    if (w.cv[k] < vmin) vmin = w.cv[k];
                    if (w.cv[k] > vmax) vmax = w.cv[k];
                }
            }
            if (dump) { fprintf(dump, "triangles\n"); }
            for (k = 0; k < cs->nt; k++) {
                const int32_t *T = &cs->tri[3 * k];
                double x[3], y[3], P[3][3], e1[3], e2[3], cr[3], det = 0.0, a3 = 0.0;
                float score = 0.0f;
                int q = 0, c = 0, in = 0;
                for (q = 0; q < 3; q++) {
                    const float *pc = &cs->pv[3 * (size_t)T[q]];
                    in += pc[0] >= bx[0] && pc[0] < bx[1] && pc[1] >= bx[2] && pc[1] < bx[3] && pc[2] >= bx[4] && pc[2] < bx[5];
                }
                if (dump && in > 0) fprintf(dump, "%d,%d,%d\n", (int)T[0], (int)T[1], (int)T[2]);
                if (in != 3) continue;
                tri_in++;
                if (!w.have[T[0]] || !w.have[T[1]] || !w.have[T[2]]) { t_unplaced++; continue; }
                for (q = 0; q < 3; q++) {
                    x[q] = w.cu[T[q]]; y[q] = w.cv[T[q]];
                    for (c = 0; c < 3; c++) P[q][c] = cs->pv[3 * (size_t)T[q] + (size_t)c];
                }
                det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
                lay_sub(P[1], P[0], e1); lay_sub(P[2], P[0], e2); lay_cross(e1, e2, cr);
                a3 = 0.5 * sqrt(lay_dot(cr, cr));
                q = lay_triangle_score(fabs(det) * 0.5, a3, det * sense < 0.0, o, &score);
                t_thin += q == 1; t_fat += q == 2; t_turn += q == 3 || (q == 0 && det * sense < 0.0); t_ok += q == 0 && !(det * sense < 0.0);
                if (a3 > 0.0) ratio += fabs(det) * 0.5 / a3;
            }
            fprintf(stderr, "[sheet_lay] debug box z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f: %zu patches (%zu in the mesh, %zu pinned, %zu placed); their canvas "
                            "u %.0f..%.0f v %.0f..%.0f; %zu triangles: %zu with a patch unplaced, %zu too small, %zu too large, %zu turned over, %zu good; "
                            "mean canvas / own area %.2f\n", bx[0], bx[1], bx[2], bx[3], bx[4], bx[5], inb, used, fixed, placed, umin, umax, vmin, vmax, tri_in,
                    t_unplaced, t_thin, t_fat, t_turn, t_ok, tri_in > t_unplaced ? ratio / (double)(tri_in - t_unplaced) : 0.0);
            if (dump) fclose(dump);
        }
    }

    /* 4. each target cell: the triangle its centre falls in */
    ctri = (int32_t *)malloc(nn * sizeof *ctri); cl = (float *)malloc(nn * 2 * sizeof *cl); cflip = (uint8_t *)calloc(nn, 1);
    cscore = (float *)malloc(nn * sizeof *cscore);
    if (!ctri || !cl || !cflip || !cscore) goto out;
    for (k = 0; k < nn; k++) ctri[k] = -1;
    for (k = 0; k < cs->nt; k++) {
        const int32_t *T = &cs->tri[3 * k];
        double x[3], y[3], P[3][3], e1[3], e2[3], cr[3], det = 0.0, a3 = 0.0;
        float score = 0.0f;
        long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
        int q = 0, c = 0, flipped = 0;
        if (!w.have[T[0]] || !w.have[T[1]] || !w.have[T[2]]) continue;
        S.triangles++;
        for (q = 0; q < 3; q++) {
            x[q] = (w.cu[T[q]] - g->u0) / g->cell - 0.5; y[q] = (w.cv[T[q]] - g->v0) / g->cell - 0.5;
            for (c = 0; c < 3; c++) P[q][c] = cs->pv[3 * (size_t)T[q] + (size_t)c];
        }
        det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        lay_sub(P[1], P[0], e1); lay_sub(P[2], P[0], e2); lay_cross(e1, e2, cr);
        a3 = 0.5 * sqrt(lay_dot(cr, cr));
        flipped = det * sense < 0.0;
        q = fabs(det) < 1e-12 ? 1 : lay_triangle_score(fabs(det) * 0.5 * g->cell * g->cell, a3, flipped, o, &score);
        if (q == 1) { S.thin++; continue; }
        if (q == 2) { S.fat++; continue; }
        S.flipped += (size_t)flipped;
        if (q == 3) continue;
        i0 = (long)ceil(fmin(x[0], fmin(x[1], x[2])) - 1e-9); i1 = (long)floor(fmax(x[0], fmax(x[1], x[2])) + 1e-9);
        j0 = (long)ceil(fmin(y[0], fmin(y[1], y[2])) - 1e-9); j1 = (long)floor(fmax(y[0], fmax(y[1], y[2])) + 1e-9);
        if (i0 < 0) i0 = 0;
        if (j0 < 0) j0 = 0;
        if (i1 >= (long)g->W) i1 = (long)g->W - 1;
        if (j1 >= (long)g->H) j1 = (long)g->H - 1;
        for (j = j0; j <= j1; j++) for (i = i0; i <= i1; i++) {
            const size_t K = (size_t)j * g->W + (size_t)i;
            const double l1 = (((double)i - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * ((double)j - y[0])) / det;
            const double l2 = ((x[1] - x[0]) * ((double)j - y[0]) - ((double)i - x[0]) * (y[1] - y[0])) / det;
            if (!lay_open(g, K) || l1 < -1e-9 || l2 < -1e-9 || l1 + l2 > 1.0 + 1e-9) continue;
            if (ctri[K] >= 0 && cscore[K] <= score) continue;            /* the triangle laid nearest its own size; a turned-over
                                                                          * one only where no other reaches */
            ctri[K] = (int32_t)k; cl[2 * K] = (float)l1; cl[2 * K + 1] = (float)l2; cflip[K] = (uint8_t)flipped; cscore[K] = score;
        }
    }

    /* 5. its position: the triangle's point, moved along the normal onto the measured geometry -- the face that CONTINUES
     * the sheet (o->continuity: lay_continuity), not the nearest face of each cell on its own */
    if (geom && geom->nf) {
        size_t np2 = 0, at = 0;
        for (k = 0; k < geom->nf; k++) {
            const int32_t *F = &geom->faces[3 * k];
            long lo[3], hi[3];
            int c = 0;
            for (c = 0; c < 3; c++) {
                const double a = geom->verts[3 * (size_t)F[0] + (size_t)c], b = geom->verts[3 * (size_t)F[1] + (size_t)c], d = geom->verts[3 * (size_t)F[2] + (size_t)c];
                lo[c] = (long)floor(fmin(a, fmin(b, d)) / LAY_GEOM_BIN); hi[c] = (long)floor(fmax(a, fmax(b, d)) / LAY_GEOM_BIN);
            }
            np2 += (size_t)((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1));
        }
        pairs = (LayPair *)malloc((np2 ? np2 : 1) * sizeof *pairs);
        if (!pairs) goto out;
        for (k = 0; k < geom->nf; k++) {
            const int32_t *F = &geom->faces[3 * k];
            long lo[3], hi[3], bz = 0, by = 0, bx = 0;
            int c = 0;
            for (c = 0; c < 3; c++) {
                const double a = geom->verts[3 * (size_t)F[0] + (size_t)c], b = geom->verts[3 * (size_t)F[1] + (size_t)c], d = geom->verts[3 * (size_t)F[2] + (size_t)c];
                lo[c] = (long)floor(fmin(a, fmin(b, d)) / LAY_GEOM_BIN); hi[c] = (long)floor(fmax(a, fmax(b, d)) / LAY_GEOM_BIN);
            }
            for (bz = lo[0]; bz <= hi[0]; bz++) for (by = lo[1]; by <= hi[1]; by++) for (bx = lo[2]; bx <= hi[2]; bx++) {
                pairs[at].key = lay_pack(bz, by, bx); pairs[at++].item = (uint32_t)k;
            }
        }
        if (lay_bins_build(&gbins, LAY_GEOM_BIN, pairs, np2) != 0) goto out;
        free(pairs); pairs = NULL;
    }
    {
        size_t laid = 0, measured = 0, membrane = 0, lflip = 0, by_ray = 0, by_near = 0, nlaid = 0;
        const int use_cont = o->continuity && gbins.cap != 0;
        const double reach = use_cont ? fmax(o->cont_reach_vox, o->reach_vox) : o->reach_vox;
        for (k = 0; k < nn; k++) nlaid += ctri[k] >= 0;
        lidx = (int32_t *)malloc((nn ? nn : 1) * sizeof *lidx); lcell = (uint32_t *)malloc((nlaid ? nlaid : 1) * sizeof *lcell);
        lp = (double *)malloc((nlaid ? nlaid : 1) * 3 * sizeof *lp); lnrm = (double *)malloc((nlaid ? nlaid : 1) * 3 * sizeof *lnrm);
        lhit = (double *)malloc((nlaid ? nlaid : 1) * LAY_HITS * sizeof *lhit); lnear = (double *)malloc((nlaid ? nlaid : 1) * 4 * sizeof *lnear);
        lmemb = (double *)malloc((nlaid ? nlaid : 1) * sizeof *lmemb); lchosen = (double *)malloc((nlaid ? nlaid : 1) * sizeof *lchosen);
        lfield = (double *)malloc((nlaid ? nlaid : 1) * sizeof *lfield); ltp = (double *)malloc((nlaid ? nlaid : 1) * 3 * sizeof *ltp);
        lnh = (uint8_t *)calloc(nlaid ? nlaid : 1, 1); lhow = (uint8_t *)calloc(nlaid ? nlaid : 1, 1);
        if (!lidx || !lcell || !lp || !lnrm || !lhit || !lnear || !lmemb || !lchosen || !lfield || !ltp || !lnh || !lhow) goto out;
        nlaid = 0;
        for (k = 0; k < nn; k++) {
            lidx[k] = -1;
            if (ctri[k] >= 0) { lidx[k] = (int32_t)nlaid; lcell[nlaid++] = (uint32_t)k; }
        }

        /* a. each laid cell: its point on the cut and the cut's normal there; the measured faces on that normal within
         * `reach` (the LAY_HITS nearest the cut, one per surface) or, with none, the measured point nearest beside it
         * within near_vox; and the cut's own nearest face along the normal */
#pragma omp parallel for schedule(dynamic, 4096)
        for (kk = 0; kk < (long)nlaid; kk++) {
            const size_t c = (size_t)kk, K = lcell[c];
            const int32_t *T = &cs->tri[3 * (size_t)ctri[K]];
            double p0[3] = { 0, 0, 0 }, n0[3] = { 0, 0, 0 }, l[3], nlen = 0.0, hits[LAY_HITS];
            int q = 0, m = 0, nh = 0;
            l[1] = cl[2 * K]; l[2] = cl[2 * K + 1]; l[0] = 1.0 - l[1] - l[2];
            for (q = 0; q < 3; q++) for (m = 0; m < 3; m++) {
                p0[m] += l[q] * cs->pv[3 * (size_t)T[q] + (size_t)m]; n0[m] += l[q] * cs->pn[3 * (size_t)T[q] + (size_t)m];
            }
            nlen = sqrt(lay_dot(n0, n0));
            if (nlen > 1e-9) for (m = 0; m < 3; m++) n0[m] /= nlen;
            else n0[0] = n0[1] = n0[2] = 0.0;
            lnear[4 * c + 3] = NAN;
            if (gbins.cap && nlen > 1e-9) {
                const double R = fmax(reach, o->near_vox);
                double best_d = o->near_vox * o->near_vox, near_p[3] = { 0, 0, 0 };
                long lo[3], hi[3], bz = 0, by = 0, bx = 0;
                int near_ok = 0;
                for (m = 0; m < 3; m++) { lo[m] = (long)floor((p0[m] - R) / LAY_GEOM_BIN); hi[m] = (long)floor((p0[m] + R) / LAY_GEOM_BIN); }
                for (bz = lo[0]; bz <= hi[0]; bz++) for (by = lo[1]; by <= hi[1]; by++) for (bx = lo[2]; bx <= hi[2]; bx++) {
                    uint32_t first = 0, count = 0, i = 0;
                    if (!lay_bins_find(&gbins, bz, by, bx, &first, &count)) continue;
                    for (i = first; i < first + count; i++) {
                        const int32_t *F = &geom->faces[3 * (size_t)gbins.item[i]];
                        double A[3], B[3], C[3], t = 0.0, r[3], d = 0.0;
                        for (m = 0; m < 3; m++) {
                            A[m] = geom->verts[3 * (size_t)F[0] + (size_t)m]; B[m] = geom->verts[3 * (size_t)F[1] + (size_t)m];
                            C[m] = geom->verts[3 * (size_t)F[2] + (size_t)m];
                        }
                        if (lay_ray(p0, n0, A, B, C, &t) && fabs(t) <= reach) {
                            int at = 0, same = 0;
                            for (at = 0; at < nh; at++) if (fabs(hits[at] - t) < LAY_SAME) { same = 1; break; }
                            if (same && fabs(t) < fabs(hits[at])) hits[at] = t;      /* the same surface: its point nearest the cut */
                            if (!same) {
                                if (nh < LAY_HITS) hits[nh++] = t;
                                else {
                                    int fq = 0;
                                    for (at = 1; at < nh; at++) if (fabs(hits[at]) > fabs(hits[fq])) fq = at;
                                    if (fabs(t) < fabs(hits[fq])) hits[fq] = t;
                                }
                            }
                        }
                        if (nh == 0) {
                            lay_nearest(p0, A, B, C, r);
                            d = (r[0] - p0[0]) * (r[0] - p0[0]) + (r[1] - p0[1]) * (r[1] - p0[1]) + (r[2] - p0[2]) * (r[2] - p0[2]);
                            if (d <= best_d) { best_d = d; memcpy(near_p, r, sizeof near_p); near_ok = 1; }
                        }
                    }
                }
                if (nh == 0 && near_ok) {
                    double dv[3];
                    lay_sub(near_p, p0, dv);
                    for (m = 0; m < 3; m++) lnear[4 * c + (size_t)m] = near_p[m];
                    lnear[4 * c + 3] = lay_dot(dv, n0);
                }
            }
            for (q = 1; q < nh; q++) {                  /* the nearest the cut first */
                const double v = hits[q];
                m = q - 1;
                while (m >= 0 && fabs(hits[m]) > fabs(v)) { hits[m + 1] = hits[m]; m--; }
                hits[m + 1] = v;
            }
            for (q = 0; q < LAY_HITS; q++) lhit[LAY_HITS * c + (size_t)q] = q < nh ? hits[q] : NAN;
            lnh[c] = (uint8_t)nh;
            {   /* the cut's own nearest face along the normal: where a cell with no measured geometry lies */
                double best = DBL_MAX, off = 0.0, fc[3], d[3], base[3];
                memcpy(base, p0, sizeof base);
                for (q = 0; q < 3; q++) {
                    uint32_t i = 0;
                    for (i = cs->pfirst[T[q]]; i < cs->pfirst[T[q] + 1]; i++) {
                        double dd = 0.0;
                        CutSurface_centre(cs, cs->pface[i], fc);
                        lay_sub(fc, p0, d);
                        dd = lay_dot(d, d);
                        if (dd < best) { best = dd; off = nlen > 1e-9 ? lay_dot(d, n0) : 0.0; if (!(nlen > 1e-9)) memcpy(base, fc, sizeof base); }
                    }
                }
                lmemb[c] = off;
                for (m = 0; m < 3; m++) { lp[3 * c + (size_t)m] = base[m]; lnrm[3 * c + (size_t)m] = n0[m]; }
            }
        }

        /* b. which measured face: the one that continues the sheet (lay_continuity), or the nearest to the cut on its own
         * (the rule before 2026-11-18, o->continuity == 0) */
        for (k = 0; k < nlaid; k++) { lchosen[k] = NAN; lhow[k] = 0; lfield[k] = NAN; }
        if (use_cont) {
            LayCont cw;
            memset(&cw, 0, sizeof cw);
            cw.g = g; cw.lidx = lidx; cw.lcell = lcell; cw.lp = lp; cw.lnrm = lnrm; cw.lhit = lhit; cw.lnear = lnear; cw.lnh = lnh;
            cw.chosen = lchosen; cw.tp = ltp; cw.how = lhow; cw.link = o->link_vox; cw.step = SHEET_LAY_CONT_STEP_CELLS * g->cell + o->link_vox;
            fail = lay_continuity(&cw, o, nlaid, lfield, &S);
            free(cw.heap.a);
            if (fail) goto out;
        } else {
            for (k = 0; k < nlaid; k++) {
                if (lnh[k]) { lchosen[k] = lhit[LAY_HITS * k]; lhow[k] = 1; }
                else if (!isnan(lnear[4 * k + 3])) { lchosen[k] = lnear[4 * k + 3]; lhow[k] = 1 | 16; }
            }
        }

        /* c. the cells: on the face taken; with none, a membrane at the sheet's own offset from the cut (the field), or on
         * the cut's own face where no offset is known (or the nearest-face rule runs) */
#pragma omp parallel for schedule(static) reduction(+ : laid, measured, membrane, lflip, by_ray, by_near)
        for (kk = 0; kk < (long)nlaid; kk++) {
            const size_t c = (size_t)kk, K = lcell[c];
            double pos[3];
            int m = 0, got = 0;
            if (lhow[c] & 16) {
                for (m = 0; m < 3; m++) pos[m] = lnear[4 * c + (size_t)m];
                got = 1; by_near++;
            } else if (lhow[c]) {
                for (m = 0; m < 3; m++) pos[m] = lp[3 * c + (size_t)m] + lchosen[c] * lnrm[3 * c + (size_t)m];
                got = 1; by_ray++;
            } else {
                const double off = use_cont && !isnan(lfield[c]) ? lfield[c] : lmemb[c];
                for (m = 0; m < 3; m++) pos[m] = lp[3 * c + (size_t)m] + off * lnrm[3 * c + (size_t)m];
            }
            for (m = 0; m < 3; m++) g->pos[3 * K + (size_t)m] = (float)pos[m];
            g->state[K] = (uint8_t)(got || !geom ? 2 : 4);
            if (g->ring) g->ring[K] = cflip[K] ? 1 : 0;      /* 1: laid from a turned-over triangle (the canvas folds there) */
            laid++; measured += got || !geom; membrane += !(got || !geom); lflip += cflip[K];
        }
        S.laid = laid; S.laid_measured = measured; S.laid_membrane = membrane; S.laid_flipped = lflip; S.by_ray = by_ray; S.by_near = by_near;
    }
    S.left = S.target - S.laid;

    /* 6. how far the fill's cells lie apart */
    {
        enum { NB = 400 };
        size_t hist[NB], total = 0, low = 0, high = 0, cum = 0;
        int b = 0, got01 = 0, got50 = 0;
        memset(hist, 0, sizeof hist);
        for (k = 0; k < nn; k++) {
            const size_t i = k % g->W, j = k / g->W;
            int d = 0;
            if (ctri[k] < 0) continue;
            for (d = 0; d < 2; d++) {
                const size_t n = d == 0 ? k + 1 : k + g->W;
                double s = 0.0;
                if ((d == 0 && i + 1 >= g->W) || (d == 1 && j + 1 >= g->H) || !(ctri[n] >= 0 || g->state[n] == 1)) continue;
                s = sqrt(((double)g->pos[3 * k] - g->pos[3 * n]) * ((double)g->pos[3 * k] - g->pos[3 * n]) +
                         ((double)g->pos[3 * k + 1] - g->pos[3 * n + 1]) * ((double)g->pos[3 * k + 1] - g->pos[3 * n + 1]) +
                         ((double)g->pos[3 * k + 2] - g->pos[3 * n + 2]) * ((double)g->pos[3 * k + 2] - g->pos[3 * n + 2])) / g->cell;
                b = (int)(s * 100.0);
                hist[b < NB ? b : NB - 1]++; total++; low += s < 0.5; high += s > 2.0;
            }
        }
        for (b = 0; b < NB && total; b++) {
            cum += hist[b];
            if (!got01 && cum * 100 >= total) { S.stretch_p01 = ((double)b + 0.5) / 100.0; got01 = 1; }
            if (!got50 && cum * 2 >= total) { S.stretch_p50 = ((double)b + 0.5) / 100.0; got50 = 1; }
            if (cum * 100 >= total * 99) { S.stretch_p99 = ((double)b + 0.5) / 100.0; break; }
        }
        S.stretch_low = total ? (double)low / (double)total : 0.0; S.stretch_high = total ? (double)high / (double)total : 0.0;
    }
    S.seconds = ves_clock_sec() - t0;
    if (st) *st = S;
    rc = 0;
    (void)fail;
out:
    free(gdir); free(gok); free(gw);
    free(pairs); free(fuv); free(acc); free(index); free(ctri); free(cl); free(cscore); free(cflip); free(rows); free(cols); free(vals); free(rhs);
    free(sol);
    free(lidx); free(lcell); free(lp); free(lnrm); free(lhit); free(lnear); free(lmemb); free(lchosen); free(lfield); free(ltp); free(lnh);
    free(lhow);
    if (factor) Sparse_factor_free(&factor);
    lay_bins_free(&cells); lay_bins_free(&gbins); lay_mesh_free(&w.mesh);
    free(w.fix); free(w.used); free(w.have); free(w.cu); free(w.cv);
    return rc;
}

/* ---- a membrane onto the cut ------------------------------------------------------------------------------------------ */

/* triangles (verts [.. * 3] world (z, y, x), faces [nf * 3]) into bins of `size` voxels.  0 or -1 */
static int lay_tri_bins(const float *verts, const int32_t *faces, size_t nf, double size, LayBins *b)
{
    LayPair *pairs = NULL;
    size_t np2 = 0, at = 0, k = 0;
    int pass = 0, rc = -1;
    for (pass = 0; pass < 2; pass++) {
        for (k = 0; k < nf; k++) {
            const int32_t *F = &faces[3 * k];
            long lo[3], hi[3], bz = 0, by = 0, bx = 0;
            int c = 0;
            for (c = 0; c < 3; c++) {
                const double a = verts[3 * (size_t)F[0] + (size_t)c], d = verts[3 * (size_t)F[1] + (size_t)c], e = verts[3 * (size_t)F[2] + (size_t)c];
                lo[c] = (long)floor(fmin(a, fmin(d, e)) / size); hi[c] = (long)floor(fmax(a, fmax(d, e)) / size);
            }
            if (pass == 0) { np2 += (size_t)((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)); continue; }
            for (bz = lo[0]; bz <= hi[0]; bz++) for (by = lo[1]; by <= hi[1]; by++) for (bx = lo[2]; bx <= hi[2]; bx++) {
                pairs[at].key = lay_pack(bz, by, bx); pairs[at++].item = (uint32_t)k;
            }
        }
        if (pass == 0) {
            pairs = (LayPair *)malloc((np2 ? np2 : 1) * sizeof *pairs);
            if (!pairs) return -1;
        }
    }
    rc = lay_bins_build(b, size, pairs, np2);
    free(pairs);
    return rc;
}

/* The binned triangles' point for p: where the line p + t n crosses them nearest p (|t| <= reach); failing that, their
 * nearest point within `near` (0: none).  1 and out[3], *tri; 0: neither. */
static int lay_onto(const float *verts, const int32_t *faces, const LayBins *b, const double p[3], const double n[3], double reach, double beside,
                    double out[3], int32_t *tri)
{
    const double R = fmax(reach, beside);
    double best_t = DBL_MAX, best_d = beside * beside, near_p[3] = { 0, 0, 0 };
    long lo[3], hi[3], bz = 0, by = 0, bx = 0;
    int32_t ray_tri = -1, near_tri = -1;
    int c = 0;
    for (c = 0; c < 3; c++) { lo[c] = (long)floor((p[c] - R) / b->size); hi[c] = (long)floor((p[c] + R) / b->size); }
    for (bz = lo[0]; bz <= hi[0]; bz++) for (by = lo[1]; by <= hi[1]; by++) for (bx = lo[2]; bx <= hi[2]; bx++) {
        uint32_t first = 0, count = 0, i = 0;
        if (!lay_bins_find(b, bz, by, bx, &first, &count)) continue;
        for (i = first; i < first + count; i++) {
            const int32_t *F = &faces[3 * (size_t)b->item[i]];
            double A[3], B[3], C[3], t = 0.0, r[3], d = 0.0;
            for (c = 0; c < 3; c++) {
                A[c] = verts[3 * (size_t)F[0] + (size_t)c]; B[c] = verts[3 * (size_t)F[1] + (size_t)c]; C[c] = verts[3 * (size_t)F[2] + (size_t)c];
            }
            if (lay_ray(p, n, A, B, C, &t) && fabs(t) <= reach && fabs(t) < fabs(best_t)) { best_t = t; ray_tri = (int32_t)b->item[i]; }
            if (best_t == DBL_MAX && beside > 0.0) {
                lay_nearest(p, A, B, C, r);
                d = (r[0] - p[0]) * (r[0] - p[0]) + (r[1] - p[1]) * (r[1] - p[1]) + (r[2] - p[2]) * (r[2] - p[2]);
                if (d <= best_d) { best_d = d; memcpy(near_p, r, sizeof near_p); near_tri = (int32_t)b->item[i]; }
            }
        }
    }
    if (best_t != DBL_MAX) { for (c = 0; c < 3; c++) out[c] = p[c] + best_t * n[c]; *tri = ray_tri; return 1; }
    if (near_tri >= 0) { memcpy(out, near_p, 3 * sizeof *out); *tri = near_tri; return 1; }
    return 0;
}

static int lay_dbl_cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int SheetLay_snap(const CutSurface *cs, CloseupRidgegrowGrid *g, const SheetLayGeometry *geom, const uint8_t *mask, const SheetLayOpts *o,
                  SheetLaySnapStats *st)
{
    const size_t W = g->W, H = g->H, nn = W * H;
    SheetLaySnapStats S;
    LayBins cb, gb;
    uint32_t *idx = NULL;
    float *npos = NULL;
    uint8_t *nstate = NULL;
    double *moves = NULL;
    size_t k = 0, m = 0, nm = 0;
    long q = 0;
    int rc = -1;
    memset(&S, 0, sizeof S); memset(&cb, 0, sizeof cb); memset(&gb, 0, sizeof gb);
    assert(cs && g && mask && o);
    for (k = 0; k < nn; k++) m += mask[k] && g->state[k] != 0;
    S.cells = m;
    if (m == 0) { if (st) *st = S; return 0; }
    idx = (uint32_t *)malloc(m * sizeof *idx); npos = (float *)malloc(m * 3 * sizeof *npos); nstate = (uint8_t *)calloc(m, 1);
    moves = (double *)malloc(m * sizeof *moves);
    if (!idx || !npos || !nstate || !moves) goto out;
    for (k = 0, m = 0; k < nn; k++) if (mask[k] && g->state[k] != 0) idx[m++] = (uint32_t)k;
    if (lay_tri_bins(cs->pv, cs->tri, cs->nt, LAY_GEOM_BIN, &cb) != 0) goto out;
    if (geom && geom->nf && lay_tri_bins(geom->verts, geom->faces, geom->nf, LAY_GEOM_BIN, &gb) != 0) goto out;
#pragma omp parallel for schedule(dynamic, 256)
    for (q = 0; q < (long)m; q++) {
        const size_t c = idx[q], i = c % W, j = c / W;
        const size_t l = i > 0 && g->state[c - 1] ? c - 1 : c, r = i + 1 < W && g->state[c + 1] ? c + 1 : c;
        const size_t u = j > 0 && g->state[c - W] ? c - W : c, d = j + 1 < H && g->state[c + W] ? c + W : c;
        double p[3], tu[3], tv[3], n[3], hit[3], n0[3], A[3], B[3], C[3], e1[3], e2[3], pos2[3], nl = 0.0;
        int32_t tri = -1, t2 = -1;
        int x = 0, got = 0;
        nstate[q] = 0;                       /* 0: left as it is */
        if (l == r || u == d) continue;      /* no neighbours to take a normal from */
        for (x = 0; x < 3; x++) {
            p[x] = g->pos[3 * c + (size_t)x];
            tu[x] = (double)g->pos[3 * r + (size_t)x] - g->pos[3 * l + (size_t)x]; tv[x] = (double)g->pos[3 * d + (size_t)x] - g->pos[3 * u + (size_t)x];
        }
        lay_cross(tu, tv, n);
        nl = sqrt(lay_dot(n, n));
        if (!(nl > 1e-9)) continue;
        for (x = 0; x < 3; x++) n[x] /= nl;
        if (!lay_onto(cs->pv, cs->tri, &cb, p, n, o->snap_vox, o->snap_vox, hit, &tri)) { nstate[q] = 1; continue; }     /* 1: the cut is not near */
        for (x = 0; x < 3; x++) {
            A[x] = cs->pv[3 * (size_t)cs->tri[3 * (size_t)tri] + (size_t)x]; B[x] = cs->pv[3 * (size_t)cs->tri[3 * (size_t)tri + 1] + (size_t)x];
            C[x] = cs->pv[3 * (size_t)cs->tri[3 * (size_t)tri + 2] + (size_t)x];
        }
        lay_sub(B, A, e1); lay_sub(C, A, e2); lay_cross(e1, e2, n0);
        nl = sqrt(lay_dot(n0, n0));
        if (nl > 1e-9) { for (x = 0; x < 3; x++) n0[x] /= nl; } else memcpy(n0, n, sizeof n0);
        if (gb.cap) got = lay_onto(geom->verts, geom->faces, &gb, hit, n0, o->reach_vox, o->near_vox, pos2, &t2);
        for (x = 0; x < 3; x++) npos[3 * (size_t)q + (size_t)x] = (float)(got ? pos2[x] : hit[x]);
        nstate[q] = (uint8_t)(got || !geom ? 2 : 4);
        moves[q] = sqrt((npos[3 * (size_t)q] - p[0]) * (npos[3 * (size_t)q] - p[0]) + (npos[3 * (size_t)q + 1] - p[1]) * (npos[3 * (size_t)q + 1] - p[1]) +
                        (npos[3 * (size_t)q + 2] - p[2]) * (npos[3 * (size_t)q + 2] - p[2]));
    }
    for (k = 0; k < m; k++) {                /* the normals came from the membrane as it was: the cells move only now */
        const size_t c = idx[k];
        if (nstate[k] == 0) { S.no_normal++; continue; }
        if (nstate[k] == 1) { S.no_cut++; continue; }
        memcpy(&g->pos[3 * c], &npos[3 * k], 3 * sizeof *npos);
        g->state[c] = nstate[k];
        if (g->ring) g->ring[c] = 3;         /* 3: a membrane cell moved onto the cut */
        if (nstate[k] == 2) S.measured++; else S.on_cut++;
        moves[nm++] = moves[k];
    }
    if (nm) {
        qsort(moves, nm, sizeof *moves, lay_dbl_cmp);
        S.move_p50 = moves[nm / 2]; S.move_p99 = moves[(size_t)(0.99 * (double)(nm - 1))]; S.move_max = moves[nm - 1];
    }
    if (st) *st = S;
    rc = 0;
out:
    lay_bins_free(&cb); lay_bins_free(&gb);
    free(idx); free(npos); free(nstate); free(moves);
    return rc;
}

#include "sheet_lay_test.inc"
