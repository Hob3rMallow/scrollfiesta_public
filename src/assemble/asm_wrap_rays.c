/* asm_wrap_rays.c -- local layer counting by ray batches.  See asm_wrap_rays.h. */
#include "asm_wrap_rays.h"
#include "asm_types.h"
#include "asm_store.h"
#include "asm_axis.h"
#include "../common/arena.h"
#include "../common/l1sync.h"
#include "../common/mesh_pile.h"
#include "../common/ves_platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WR_PI 3.14159265358979323846
#define WR_BLOCK 4096

void AsmWrapRays_default_opts(AsmWrapRaysOpts *o)
{
    o->dz = 8.0; o->dtheta_deg = 1.0; o->window = 3; o->dup_fraction = 0.35; o->seam_weight = 3.0; o->near_gaps = 2.0;
    /* dup_fraction 0.35: a double-meshed surface lies within 3-4 vox of itself; pressed sheets are 6 vox apart and more
     * (the 7-vox inter-wrap clearance), so a fold's two legs count as two layers */
    o->eyes_every = 8; o->normal_rays = 0;
}

/* ---- phase 1: crossings ------------------------------------------------------------------------------------- */

typedef struct WrCross { float r; int32_t chart; int32_t ray; int8_t sign; } WrCross;   /* ray = slice * nb + bin */

typedef struct WrSlices {
    size_t n;            /* planes z0 + k dz, k < n */
    double z0, dz;
    double *ay, *ax;     /* the axis point (y, x) of each plane */
    int nb;              /* theta bins per turn */
    double w;            /* 2 pi / nb */
} WrSlices;

typedef struct WrBlock { struct WrBlock *next; size_t n; WrCross c[WR_BLOCK]; } WrBlock;
typedef struct WrBuf { Arena_T arena; WrBlock *head, *tail; size_t total; } WrBuf;

static void wr_push(WrBuf *b, WrCross c)
{
    if (!b->tail || b->tail->n == WR_BLOCK) {
        WrBlock *k = ARENA_ALLOC(b->arena, sizeof *k);
        k->next = NULL; k->n = 0;
        if (b->tail) b->tail->next = k; else b->head = k;
        b->tail = k;
    }
    b->tail->c[b->tail->n++] = c;
    b->total++;
}

/* Every crossing of the chart with the rays of the planes it spans. */
static void wr_slice_chart(const AsmChart *ch, const WrSlices *S, WrBuf *buf)
{
    if (!ch->xyz || !ch->faces || !ch->nf) return;
    for (size_t f = 0; f < ch->nf; f++) {
        const int32_t *t = ch->faces + 3 * f;
        if (t[0] < 0 || t[1] < 0 || t[2] < 0 || (size_t)t[0] >= ch->nv || (size_t)t[1] >= ch->nv || (size_t)t[2] >= ch->nv) continue;
        const float *v[3] = { ch->xyz + 3 * t[0], ch->xyz + 3 * t[1], ch->xyz + 3 * t[2] };
        double zlo = fmin((double)v[0][0], fmin((double)v[1][0], (double)v[2][0]));
        double zhi = fmax((double)v[0][0], fmax((double)v[1][0], (double)v[2][0]));
        long klo = (long)ceil((zlo - S->z0) / S->dz), khi = (long)floor((zhi - S->z0) / S->dz);
        if (klo < 0) klo = 0;
        if (khi >= (long)S->n) khi = (long)S->n - 1;
        if (klo > khi) continue;
        double ny = 0.0, nx = 0.0;
        if (ch->nrm) for (int i = 0; i < 3; i++) { ny += ch->nrm[3 * t[i] + 1]; nx += ch->nrm[3 * t[i] + 2]; }
        else {
            /* the face normal from the winding, (z, y, x) as a right-handed triple */
            double e1[3] = { (double)v[1][0] - v[0][0], (double)v[1][1] - v[0][1], (double)v[1][2] - v[0][2] };
            double e2[3] = { (double)v[2][0] - v[0][0], (double)v[2][1] - v[0][1], (double)v[2][2] - v[0][2] };
            ny = e1[2] * e2[0] - e1[0] * e2[2];
            nx = e1[0] * e2[1] - e1[1] * e2[0];
        }
        for (long k = klo; k <= khi; k++) {
            double zk = S->z0 + (double)k * S->dz;
            double p[2][2]; int np = 0;
            for (int e = 0; e < 3 && np < 2; e++) {
                const float *a = v[e], *b = v[(e + 1) % 3];
                double za = a[0], zb = b[0];
                if ((za <= zk && zk < zb) || (zb <= zk && zk < za)) {
                    double s = (zk - za) / (zb - za);
                    p[np][0] = a[1] + s * ((double)b[1] - a[1]);
                    p[np][1] = a[2] + s * ((double)b[2] - a[2]);
                    np++;
                }
            }
            if (np != 2) continue;
            double ay = S->ay[k], ax = S->ax[k];
            double py0 = p[0][0] - ay, px0 = p[0][1] - ax, py1 = p[1][0] - ay, px1 = p[1][1] - ax;
            double th0 = atan2(px0, py0), th1 = atan2(px1, py1);
            double d = th1 - th0;
            while (d > WR_PI) d -= 2.0 * WR_PI;
            while (d < -WR_PI) d += 2.0 * WR_PI;
            if (fabs(d) > WR_PI / 2.0) continue;          /* seen under more than a quarter turn: it passes the axis */
            double lo = d >= 0.0 ? th0 : th1, hi = lo + fabs(d);
            long blo = (long)ceil((lo + WR_PI) / S->w - 0.5), bhi = (long)floor((hi + WR_PI) / S->w - 0.5);
            double ey = py1 - py0, ex = px1 - px0;
            for (long b = blo; b <= bhi; b++) {
                double thb = -WR_PI + ((double)b + 0.5) * S->w;
                double dy = cos(thb), dx = sin(thb);
                double det = -dy * ex + ey * dx;
                if (fabs(det) < 1e-9) continue;
                double tt = (-py0 * ex + px0 * ey) / det;
                double ss = (dy * px0 - dx * py0) / det;
                if (!(tt > 0.0) || ss < -1e-6 || ss > 1.0 + 1e-6) continue;
                WrCross c;
                c.r = (float)tt;
                c.chart = ch->id;
                c.ray = (int32_t)(k * S->nb + (((b % S->nb) + S->nb) % S->nb));
                c.sign = (int8_t)((ny * dy + nx * dx) >= 0.0 ? 1 : -1);
                wr_push(buf, c);
            }
        }
    }
}

static int wr_cross_order(const void *a, const void *b)
{
    const WrCross *x = a, *y = b;
    if (x->ray != y->ray) return x->ray < y->ray ? -1 : 1;
    if (x->r != y->r) return x->r < y->r ? -1 : 1;
    return x->chart < y->chart ? -1 : x->chart > y->chart;
}

/* The chart loader of phase 1: the case reads the indexed store, the selftest hands out charts in memory. */
typedef int (*WrChartReader)(void *context, size_t chart, Arena_T arena, AsmChart *out);

typedef struct WrCrossings { WrCross *c; size_t n; size_t *first; size_t rays; } WrCrossings;   /* first: [rays + 1] */

static int wr_phase1(Arena_T arena, const AsmRun *run, const WrSlices *S, WrChartReader reader, void *context,
                     WrCrossings *out, size_t *charts_read)
{
    WrBuf buf; memset(&buf, 0, sizeof buf); buf.arena = arena;
    Arena_T scratch = Arena_new();
    *charts_read = 0;
    for (size_t c = 0; c < run->n_charts; c++) {
        Arena_Mark mark = Arena_save(scratch);
        AsmChart ch;
        if (reader(context, c, scratch, &ch)) { Arena_dispose(&scratch); return -1; }
        wr_slice_chart(&ch, S, &buf);
        (*charts_read)++;
        Arena_restore(scratch, mark);
    }
    Arena_dispose(&scratch);
    WrCross *all = ARENA_ALLOC(arena, (buf.total ? buf.total : 1) * sizeof *all);
    size_t n = 0;
    for (WrBlock *k = buf.head; k; k = k->next) { memcpy(all + n, k->c, k->n * sizeof *all); n += k->n; }
    qsort(all, n, sizeof *all, wr_cross_order);
    /* the same chart twice on one ray within a voxel: one edge shared by two faces */
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (m && all[m - 1].ray == all[i].ray && all[m - 1].chart == all[i].chart && (double)all[i].r - all[m - 1].r < 1.0) continue;
        all[m++] = all[i];
    }
    size_t rays = S->n * (size_t)S->nb;
    size_t *first = ARENA_CALLOC(arena, rays + 1, sizeof *first);
    for (size_t i = 0; i < m; i++) first[(size_t)all[i].ray + 1]++;
    for (size_t r = 0; r < rays; r++) first[r + 1] += first[r];
    out->c = all; out->n = m; out->first = first; out->rays = rays;
    return 0;
}

/* ---- phase 2: one window ------------------------------------------------------------------------------------ */

typedef struct WrPairKey { int32_t a, b; } WrPairKey;
/* n0: one surface; n1_ab: chart b lies one layer OUTSIDE chart a (b farther from the axis); n1_ba: a outside b */
typedef struct WrPairVote { WrPairKey k; int32_t n0, n1_ab, n1_ba, sign_same, sign_diff; double gap; int used; } WrPairVote;

typedef struct WrHash { WrPairVote *slot; size_t cap, n; } WrHash;

static WrPairVote *wr_vote(WrHash *h, int32_t a, int32_t b)
{
    if (a > b) { int32_t t = a; a = b; b = t; }
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint64_t x = key * 0x9E3779B97F4A7C15ull;
    size_t i = (size_t)(x >> 20) & (h->cap - 1);
    for (;;) {
        WrPairVote *v = h->slot + i;
        if (!v->used) { memset(v, 0, sizeof *v); v->used = 1; v->k.a = a; v->k.b = b; h->n++; return v; }
        if (v->k.a == a && v->k.b == b) return v;
        i = (i + 1) & (h->cap - 1);
    }
}

typedef struct WrSeam { int32_t a, b; int kept; } WrSeam;

typedef struct WrWindowOut {
    size_t charts;             /* labelled charts (window members with any relation or crossing) */
    int32_t *chart, *label, *comp;
    int32_t *rays;             /* crossings of the chart on the window's rays */
    double *viol, *tot;        /* violated and total relation weight touching the chart */
    size_t relations, violated, components;
    double median_gap, violated_weight, total_weight;
    size_t ray_votes, seam_votes;
} WrWindowOut;

static int wr_cmp_double(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

/* Labels the charts whose cube lies in the window (member[chart] = local id or -1).  cz0..cz1 = the window's z
 * extent.  Rays whose plane lies in it are read whole (every theta bin): the box's crossings are few. */
static int wr_window(Arena_T arena, const AsmRun *run, const WrCrossings *X, size_t r0, size_t r1, const int32_t *member,
                     size_t n_member, const WrSeam *seams, size_t n_seams, const AsmWrapRaysOpts *o, WrWindowOut *out)
{
    memset(out, 0, sizeof *out);
    if (!n_member) return 0;
    if (r1 > X->rays) r1 = X->rays;
    if (r0 > r1) r0 = r1;
    int32_t *rays_of = ARENA_CALLOC(arena, n_member, sizeof *rays_of);
    /* pass 1: the median gap between consecutive member crossings */
    size_t n_gaps = 0;
    for (size_t ray = r0; ray < r1; ray++) {
        for (size_t i = X->first[ray]; i + 1 < X->first[ray + 1]; i++) if (member[X->c[i].chart] >= 0) {
            for (size_t j = i + 1; j < X->first[ray + 1]; j++) if (member[X->c[j].chart] >= 0) { n_gaps++; break; }
        }
    }
    double *gaps = ARENA_ALLOC(arena, (n_gaps ? n_gaps : 1) * sizeof *gaps);
    size_t g = 0;
    for (size_t ray = r0; ray < r1; ray++) {
        int32_t prev = -1; double rprev = 0.0;
        for (size_t i = X->first[ray]; i < X->first[ray + 1]; i++) {
            const WrCross *c = X->c + i;
            if (member[c->chart] < 0) continue;
            rays_of[member[c->chart]]++;
            if (prev >= 0) gaps[g++] = (double)c->r - rprev;
            prev = c->chart; rprev = c->r;
        }
    }
    qsort(gaps, g, sizeof *gaps, wr_cmp_double);
    double median = g ? gaps[g / 2] : 0.0;
    out->median_gap = median;
    double dup = fmax(3.0, o->dup_fraction * median);
    /* pass 2: the votes */
    WrHash h; h.cap = 1u << 16; h.n = 0;
    size_t want = n_gaps + n_seams;
    while (h.cap < 4 * (want ? want : 1)) h.cap <<= 1;
    h.slot = ARENA_CALLOC(arena, h.cap, sizeof *h.slot);
    for (size_t ray = r0; ray < r1; ray++) {
        const WrCross *prev = NULL;
        for (size_t i = X->first[ray]; i < X->first[ray + 1]; i++) {
            const WrCross *c = X->c + i;
            if (member[c->chart] < 0) continue;
            if (prev && prev->chart != c->chart) {
                WrPairVote *v = wr_vote(&h, prev->chart, c->chart);   /* prev is the inner crossing, c the outer */
                double gap = (double)c->r - prev->r;
                if (gap < dup) v->n0++; else if (prev->chart < c->chart) v->n1_ab++; else v->n1_ba++;
                v->gap += gap;
                if (prev->sign == c->sign) v->sign_same++; else v->sign_diff++;
                out->ray_votes++;
            }
            prev = c;
        }
    }
    for (size_t s = 0; s < n_seams; s++) {
        if (seams[s].kept != 1 || seams[s].a == seams[s].b) continue;
        if (member[seams[s].a] < 0 || member[seams[s].b] < 0) continue;
        WrPairVote *v = wr_vote(&h, seams[s].a, seams[s].b);
        v->n0 += (int32_t)lround(o->seam_weight);
        out->seam_votes++;
    }
    /* the relation list: target = the majority, weight = the majority's votes; sites = members */
    size_t m = 0;
    for (size_t i = 0; i < h.cap; i++) if (h.slot[i].used) m++;
    int32_t *ra = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *ra), *rb = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *rb);
    int32_t *rt = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *rt);
    double *rw = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *rw);
    size_t q = 0;
    for (size_t i = 0; i < h.cap; i++) if (h.slot[i].used) {
        const WrPairVote *v = h.slot + i;
        int32_t target = 0, maj = v->n0;
        if (v->n1_ab > maj) { maj = v->n1_ab; target = 1; }
        if (v->n1_ba > maj) { maj = v->n1_ba; target = -1; }
        ra[q] = member[v->k.a]; rb[q] = member[v->k.b]; rt[q] = target; rw[q] = (double)maj;   /* label_b - label_a = target */
        q++;
    }
    /* a deterministic relation order (the hash walk depends on the capacity only, but sort anyway) */
    {
        size_t *idx = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *idx);
        for (size_t i = 0; i < m; i++) idx[i] = i;
        /* insertion sort by (a, b): m is thousands at most per window */
        for (size_t i = 1; i < m; i++) {
            size_t v = idx[i]; size_t j = i;
            while (j > 0 && (ra[idx[j - 1]] > ra[v] || (ra[idx[j - 1]] == ra[v] && rb[idx[j - 1]] > rb[v]))) { idx[j] = idx[j - 1]; j--; }
            idx[j] = v;
        }
        int32_t *a2 = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *a2), *b2 = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *b2), *t2 = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *t2);
        double *w2 = ARENA_ALLOC(arena, (m ? m : 1) * sizeof *w2);
        for (size_t i = 0; i < m; i++) { a2[i] = ra[idx[i]]; b2[i] = rb[idx[i]]; t2[i] = rt[idx[i]]; w2[i] = rw[idx[i]]; }
        ra = a2; rb = b2; rt = t2; rw = w2;
    }
    int32_t *x = ARENA_CALLOC(arena, n_member, sizeof *x);
    L1SyncStats st; memset(&st, 0, sizeof st);
    if (m && L1Sync_solve((int32_t)n_member, (int32_t)m, ra, rb, rt, rw, 1.0, x, NULL, &st)) return -1;
    /* components over the relations (the gauge of each is its own) */
    int32_t *parent = ARENA_ALLOC(arena, n_member * sizeof *parent);
    for (size_t i = 0; i < n_member; i++) parent[i] = (int32_t)i;
    for (size_t i = 0; i < m; i++) {
        int32_t pa = ra[i], pb = rb[i];
        while (parent[pa] != pa) pa = parent[pa];
        while (parent[pb] != pb) pb = parent[pb];
        if (pa != pb) parent[pa > pb ? pa : pb] = pa < pb ? pa : pb;
    }
    out->chart = ARENA_ALLOC(arena, n_member * sizeof *out->chart);
    out->label = ARENA_ALLOC(arena, n_member * sizeof *out->label);
    out->comp = ARENA_ALLOC(arena, n_member * sizeof *out->comp);
    out->rays = ARENA_ALLOC(arena, n_member * sizeof *out->rays);
    out->viol = ARENA_CALLOC(arena, n_member, sizeof *out->viol);
    out->tot = ARENA_CALLOC(arena, n_member, sizeof *out->tot);
    for (size_t c = 0; c < run->n_charts; c++) if (member[c] >= 0) out->chart[member[c]] = (int32_t)c;
    for (size_t i = 0; i < n_member; i++) {
        int32_t p = (int32_t)i;
        while (parent[p] != p) p = parent[p];
        out->label[i] = x[i]; out->comp[i] = p; out->rays[i] = rays_of[i];
    }
    for (size_t i = 0; i < m; i++) {
        int32_t res = x[rb[i]] - x[ra[i]] - rt[i];
        out->tot[ra[i]] += rw[i]; out->tot[rb[i]] += rw[i]; out->total_weight += rw[i];
        if (res) { out->viol[ra[i]] += rw[i]; out->viol[rb[i]] += rw[i]; out->violated++; out->violated_weight += rw[i]; }
    }
    size_t comps = 0;
    for (size_t i = 0; i < n_member; i++) if (parent[i] == (int32_t)i) comps++;
    out->charts = n_member; out->relations = m; out->components = comps;
    return 0;
}


/* ---- the normal-ray mode ------------------------------------------------------------------------------------ */

/* one cube's charts with their geometry, loaded once and evicted when the sweep has passed it */
typedef struct WrCubeGeom { Arena_T arena; size_t n; AsmChart *ch; int loaded; } WrCubeGeom;
typedef struct WrLattice { double umin, vmin, step, e1[3], e2[3], n[3], centre[3]; size_t nu, nv; } WrLattice;   /* a window's rays */

static int wr_cube_load(const AsmRun *run, const size_t *cube_first, const size_t *cube_chart, size_t cube,
                        WrChartReader reader, void *context, WrCubeGeom *g)
{
    if (g->loaded) return 0;
    g->arena = Arena_new();
    g->n = cube_first[cube + 1] - cube_first[cube];
    g->ch = ARENA_ALLOC(g->arena, (g->n ? g->n : 1) * sizeof *g->ch);
    for (size_t i = 0; i < g->n; i++) {
        size_t c = cube_chart[cube_first[cube] + i];
        if (reader(context, c, g->arena, g->ch + i)) return -1;
        g->ch[i].id = (int32_t)c;
    }
    g->loaded = 1;
    (void)run;
    return 0;
}

static void wr_cube_free(WrCubeGeom *g)
{
    if (g->loaded && g->arena) Arena_dispose(&g->arena);
    g->loaded = 0; g->n = 0; g->ch = NULL; g->arena = NULL;
}

static void wr_unit(double v[3]) { double n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); if (n > 1e-12) { v[0] /= n; v[1] /= n; v[2] /= n; } }
static void wr_cross3(const double a[3], const double b[3], double o[3])   /* (z, y, x) as a right-handed triple */
{
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
static double wr_dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

/* The rays of one window along its mean sheet normal: parallel lines every `step` vox on a lattice across the
 * normal, through the whole window; a crossing = a line's intersection with a member chart's triangle, r = the
 * position along the normal.  The mean normal is the area-weighted sum of the member charts' face normals, each
 * chart's sign chosen to point away from the axis (the mesher's orientation is arbitrary per chart); where that
 * sum vanishes the radial direction at the window centre stands in.  Returns 0; nrm_out = the direction used. */
static int wr_normal_rays(Arena_T arena, const AsmRun *run, const AsmAxis *axis, const int32_t *member, const uint8_t *cube_in,
                          WrCubeGeom *geom, const double centre[3], double step, WrCrossings *out, double nrm_out[3], size_t *lattice_out, WrLattice *lat)
{
    memset(out, 0, sizeof *out);
    double N[3] = { 0.0, 0.0, 0.0 };
    size_t n_faces = 0;
    for (size_t cu = 0; cu < run->n_cubes; cu++) {
        if (!cube_in[cu] || !geom[cu].loaded) continue;
        for (size_t i = 0; i < geom[cu].n; i++) {
            const AsmChart *ch = geom[cu].ch + i;
            if (ch->id < 0 || (size_t)ch->id >= run->n_charts || member[ch->id] < 0 || !ch->xyz || !ch->faces) continue;
            double m[3] = { 0.0, 0.0, 0.0 }, cen[3] = { 0.0, 0.0, 0.0 };
            for (size_t v = 0; v < ch->nv; v++) for (int q = 0; q < 3; q++) cen[q] += ch->xyz[3 * v + q];
            if (ch->nv) for (int q = 0; q < 3; q++) cen[q] /= (double)ch->nv;
            for (size_t f = 0; f < ch->nf; f++) {
                const int32_t *t = ch->faces + 3 * f;
                const float *a = ch->xyz + 3 * t[0], *b = ch->xyz + 3 * t[1], *c = ch->xyz + 3 * t[2];
                double e1[3] = { (double)b[0] - a[0], (double)b[1] - a[1], (double)b[2] - a[2] }, e2[3] = { (double)c[0] - a[0], (double)c[1] - a[1], (double)c[2] - a[2] }, nf[3];
                wr_cross3(e1, e2, nf);
                for (int q = 0; q < 3; q++) m[q] += nf[q];
                n_faces++;
            }
            double foot[3] = { 0.0, 0.0, 0.0 };
            AsmAxis_project(axis, cen, NULL, NULL, NULL, foot);
            double o[3] = { 0.0, cen[1] - foot[1], cen[2] - foot[2] };   /* outward from the axis, in the plane */
            if (wr_dot3(m, o) < 0.0) for (int q = 0; q < 3; q++) m[q] = -m[q];
            for (int q = 0; q < 3; q++) N[q] += m[q];
        }
    }
    double n[3] = { N[0], N[1], N[2] };
    if (sqrt(wr_dot3(n, n)) < 1e-6) {
        double foot[3] = { 0.0, 0.0, 0.0 };
        AsmAxis_project(axis, centre, NULL, NULL, NULL, foot);
        n[0] = 0.0; n[1] = centre[1] - foot[1]; n[2] = centre[2] - foot[2];
        if (sqrt(wr_dot3(n, n)) < 1e-6) { n[1] = 1.0; n[2] = 0.0; }
    }
    wr_unit(n);
    nrm_out[0] = n[0]; nrm_out[1] = n[1]; nrm_out[2] = n[2];
    /* the lattice basis across the normal */
    double zhat[3] = { 1.0, 0.0, 0.0 }, e1[3], e2[3];
    if (fabs(wr_dot3(n, zhat)) > 0.9) { zhat[0] = 0.0; zhat[1] = 1.0; }
    wr_cross3(n, zhat, e1); wr_unit(e1); wr_cross3(n, e1, e2); wr_unit(e2);
    /* extents of the member vertices on the lattice */
    double umin = 1e30, umax = -1e30, vmin = 1e30, vmax = -1e30;
    for (size_t cu = 0; cu < run->n_cubes; cu++) {
        if (!cube_in[cu] || !geom[cu].loaded) continue;
        for (size_t i = 0; i < geom[cu].n; i++) {
            const AsmChart *ch = geom[cu].ch + i;
            if (ch->id < 0 || (size_t)ch->id >= run->n_charts || member[ch->id] < 0 || !ch->xyz) continue;
            for (size_t v = 0; v < ch->nv; v++) {
                double p[3] = { (double)ch->xyz[3 * v] - centre[0], (double)ch->xyz[3 * v + 1] - centre[1], (double)ch->xyz[3 * v + 2] - centre[2] };
                double u = wr_dot3(p, e1), w = wr_dot3(p, e2);
                if (u < umin) umin = u; if (u > umax) umax = u; if (w < vmin) vmin = w; if (w > vmax) vmax = w;
            }
        }
    }
    if (!(umax >= umin) || !(vmax >= vmin)) return 0;
    size_t nu = (size_t)floor((umax - umin) / step) + 1, nv = (size_t)floor((vmax - vmin) / step) + 1;
    if (nu > 4096 || nv > 4096) return -1;
    size_t rays = nu * nv;
    *lattice_out = rays;
    if (lat) { lat->umin = umin; lat->vmin = vmin; lat->step = step; lat->nu = nu; lat->nv = nv;
               for (int q = 0; q < 3; q++) { lat->e1[q] = e1[q]; lat->e2[q] = e2[q]; lat->n[q] = n[q]; lat->centre[q] = centre[q]; } }
    WrBuf buf; memset(&buf, 0, sizeof buf); buf.arena = arena;
    for (size_t cu = 0; cu < run->n_cubes; cu++) {
        if (!cube_in[cu] || !geom[cu].loaded) continue;
        for (size_t i = 0; i < geom[cu].n; i++) {
            const AsmChart *ch = geom[cu].ch + i;
            if (ch->id < 0 || (size_t)ch->id >= run->n_charts || member[ch->id] < 0 || !ch->xyz || !ch->faces) continue;
            for (size_t f = 0; f < ch->nf; f++) {
                const int32_t *t = ch->faces + 3 * f;
                if (t[0] < 0 || t[1] < 0 || t[2] < 0 || (size_t)t[0] >= ch->nv || (size_t)t[1] >= ch->nv || (size_t)t[2] >= ch->nv) continue;
                double P[3][3], U[3], V[3];
                for (int k = 0; k < 3; k++) {
                    for (int q = 0; q < 3; q++) P[k][q] = (double)ch->xyz[3 * t[k] + q] - centre[q];
                    U[k] = wr_dot3(P[k], e1); V[k] = wr_dot3(P[k], e2);
                }
                double d1[3] = { P[1][0] - P[0][0], P[1][1] - P[0][1], P[1][2] - P[0][2] }, d2[3] = { P[2][0] - P[0][0], P[2][1] - P[0][1], P[2][2] - P[0][2] }, nf[3];
                wr_cross3(d1, d2, nf);
                double denom = wr_dot3(nf, n);
                if (fabs(denom) < 1e-9) continue;   /* the triangle lies along the rays */
                long iu0 = (long)floor((fmin(U[0], fmin(U[1], U[2])) - umin) / step), iu1 = (long)floor((fmax(U[0], fmax(U[1], U[2])) - umin) / step);
                long iv0 = (long)floor((fmin(V[0], fmin(V[1], V[2])) - vmin) / step), iv1 = (long)floor((fmax(V[0], fmax(V[1], V[2])) - vmin) / step);
                if (iu0 < 0) iu0 = 0; if (iv0 < 0) iv0 = 0; if (iu1 >= (long)nu) iu1 = (long)nu - 1; if (iv1 >= (long)nv) iv1 = (long)nv - 1;
                for (long iu = iu0; iu <= iu1; iu++) for (long iv = iv0; iv <= iv1; iv++) {
                    double lu = umin + ((double)iu + 0.5) * step, lv = vmin + ((double)iv + 0.5) * step;
                    double q[3] = { lu * e1[0] + lv * e2[0], lu * e1[1] + lv * e2[1], lu * e1[2] + lv * e2[2] };   /* a point of the line, relative to the centre */
                    /* the intersection with the plane, then the barycentric test in the lattice plane (the projection is affine) */
                    double w0[3] = { P[0][0] - q[0], P[0][1] - q[1], P[0][2] - q[2] };
                    double tt = wr_dot3(nf, w0) / denom;
                    double a0 = U[0] - lu, b0 = V[0] - lv, a1 = U[1] - lu, b1 = V[1] - lv, a2 = U[2] - lu, b2 = V[2] - lv;
                    double c0 = a0 * b1 - a1 * b0, c1 = a1 * b2 - a2 * b1, c2 = a2 * b0 - a0 * b2;
                    if (!((c0 >= -1e-9 && c1 >= -1e-9 && c2 >= -1e-9) || (c0 <= 1e-9 && c1 <= 1e-9 && c2 <= 1e-9))) continue;
                    WrCross cr;
                    cr.r = (float)tt; cr.chart = ch->id; cr.ray = (int32_t)((size_t)iu * nv + (size_t)iv); cr.sign = (int8_t)(denom >= 0.0 ? 1 : -1);
                    wr_push(&buf, cr);
                }
            }
        }
    }
    WrCross *all = ARENA_ALLOC(arena, (buf.total ? buf.total : 1) * sizeof *all);
    size_t nn = 0;
    for (WrBlock *k = buf.head; k; k = k->next) { memcpy(all + nn, k->c, k->n * sizeof *all); nn += k->n; }
    qsort(all, nn, sizeof *all, wr_cross_order);
    size_t m = 0;
    for (size_t i = 0; i < nn; i++) {
        if (m && all[m - 1].ray == all[i].ray && all[m - 1].chart == all[i].chart && (double)all[i].r - all[m - 1].r < 1.0) continue;
        all[m++] = all[i];
    }
    size_t *first = ARENA_CALLOC(arena, rays + 1, sizeof *first);
    for (size_t i = 0; i < m; i++) first[(size_t)all[i].ray + 1]++;
    for (size_t r = 0; r < rays; r++) first[r + 1] += first[r];
    out->c = all; out->n = m; out->first = first; out->rays = rays;
    (void)n_faces;
    return 0;
}

/* ---- the case ----------------------------------------------------------------------------------------------- */

typedef struct WrIndexReader { const AsmStoreIndex *index; } WrIndexReader;
static int wr_index_reader(void *context, size_t chart, Arena_T arena, AsmChart *out)
{
    const WrIndexReader *r = context;
    return AsmStore_index_chart(r->index, chart, arena, out);
}

static size_t wr_read_seams(Arena_T arena, const char *inventory_dir, WrSeam **out)
{
    char path[2048]; snprintf(path, sizeof path, "%s/stage2_pairs.csv", inventory_dir);
    FILE *f = fopen(path, "rb");
    *out = NULL;
    if (!f) return 0;
    char line[4096];
    if (!fgets(line, sizeof line, f)) { fclose(f); return 0; }
    /* columns by name: chart_a, chart_b, kept */
    int ia = -1, ib = -1, ik = -1, col = 0;
    for (char *p = strtok(line, ",\r\n"); p; p = strtok(NULL, ",\r\n"), col++) {
        if (!strcmp(p, "chart_a")) ia = col; else if (!strcmp(p, "chart_b")) ib = col; else if (!strcmp(p, "kept")) ik = col;
    }
    if (ia < 0 || ib < 0 || ik < 0) { fclose(f); return 0; }
    size_t cap = 1024, n = 0;
    WrSeam *s = ARENA_ALLOC(arena, cap * sizeof *s);
    while (fgets(line, sizeof line, f)) {
        long a = -1, b = -1, k = -1; col = 0;
        for (char *p = strtok(line, ",\r\n"); p; p = strtok(NULL, ",\r\n"), col++) {
            if (col == ia) a = strtol(p, NULL, 10); else if (col == ib) b = strtol(p, NULL, 10); else if (col == ik) k = strtol(p, NULL, 10);
        }
        if (a < 0 || b < 0) continue;
        if (n == cap) { WrSeam *t = ARENA_ALLOC(arena, 2 * cap * sizeof *t); memcpy(t, s, n * sizeof *t); s = t; cap *= 2; }
        s[n].a = (int32_t)a; s[n].b = (int32_t)b; s[n].kept = (int)k; n++;
    }
    fclose(f);
    *out = s;
    return n;
}

static void wr_slices_init(Arena_T arena, const AsmAxis *axis, double zmin, double zmax, double ymid, double xmid,
                           const AsmWrapRaysOpts *o, WrSlices *S)
{
    S->dz = o->dz; S->z0 = zmin + 0.5 * o->dz;
    S->n = (size_t)fmax(1.0, floor((zmax - S->z0) / o->dz) + 1.0);
    S->nb = (int)lround(360.0 / o->dtheta_deg);
    if (S->nb < 8) S->nb = 8;
    S->w = 2.0 * WR_PI / (double)S->nb;
    S->ay = ARENA_ALLOC(arena, S->n * sizeof *S->ay); S->ax = ARENA_ALLOC(arena, S->n * sizeof *S->ax);
    for (size_t k = 0; k < S->n; k++) {
        double p[3] = { S->z0 + (double)k * o->dz, ymid, xmid }, foot[3];
        AsmAxis_project(axis, p, NULL, NULL, NULL, foot);
        S->ay[k] = foot[1]; S->ax[k] = foot[2];
    }
}

int AsmWrapRays_case(const char *inventory_asr, const char *axis_csv, const char *out_dir, const AsmWrapRaysOpts *o)
{
    if (!inventory_asr || !axis_csv || !out_dir || !o) return -1;
    double t0 = ves_clock_sec();
    Arena_T arena = Arena_new();
    int rc = -1;
    FILE *fl = NULL, *fp = NULL, *fw = NULL, *fe = NULL, *fj = NULL;
    char path[2048], inv[2048];
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena;
    /* the inventory directory */
    strncpy(inv, inventory_asr, sizeof inv - 1); inv[sizeof inv - 1] = 0;
    { char *cut = NULL; for (char *p = inv; *p; p++) if (*p == '/' || *p == '\\') cut = p; if (cut) *cut = 0; else strcpy(inv, "."); }
    ves_mkdir(out_dir);
    snprintf(path, sizeof path, "%s/inventory.asx", out_dir);
    if (AsmStore_index_only(inventory_asr, path, &run, NULL)) { fprintf(stderr, "[wrap rays] cannot index %s\n", inventory_asr); goto done; }
    const AsmStoreIndex *index = AsmStore_open_index(arena, inventory_asr, path);
    if (!index) { fprintf(stderr, "[wrap rays] cannot open the index %s\n", path); goto done; }
    AsmAxis *axis = AsmAxis_load(arena, axis_csv);
    if (!axis) { fprintf(stderr, "[wrap rays] cannot read the axis %s\n", axis_csv); goto done; }
    if (!run.n_cubes || !run.pile) { fprintf(stderr, "[wrap rays] the inventory has no pile\n"); goto done; }
    double cube = run.cube_size > 0.0 ? run.cube_size : 128.0;
    double zmin = 1e30, zmax = -1e30, ymin = 1e30, ymax = -1e30, xmin = 1e30, xmax = -1e30;
    for (size_t i = 0; i < run.n_cubes; i++) {
        const MeshPileEntry *e = run.pile + i;
        zmin = fmin(zmin, (double)e->oz); zmax = fmax(zmax, (double)e->oz + cube);
        ymin = fmin(ymin, (double)e->oy); ymax = fmax(ymax, (double)e->oy + cube);
        xmin = fmin(xmin, (double)e->ox); xmax = fmax(xmax, (double)e->ox + cube);
    }
    WrSlices S; wr_slices_init(arena, axis, zmin, zmax, 0.5 * (ymin + ymax), 0.5 * (xmin + xmax), o, &S);
    fprintf(stderr, "[wrap rays] %zu charts in %zu cubes, box z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f; %zu planes every %.0f vox, %d rays per turn\n",
            run.n_charts, run.n_cubes, zmin, zmax, ymin, ymax, xmin, xmax, S.n, o->dz, S.nb);
    WrIndexReader reader = { index };
    WrCrossings X; memset(&X, 0, sizeof X); size_t charts_read = 0;
    if (!o->normal_rays && wr_phase1(arena, &run, &S, wr_index_reader, &reader, &X, &charts_read)) { fprintf(stderr, "[wrap rays] phase 1 failed\n"); goto done; }
    double t1 = ves_clock_sec();
    if (!o->normal_rays) fprintf(stderr, "[wrap rays] phase 1: %zu crossings on %zu rays in %.1f s\n", X.n, X.rays, t1 - t0);
    else fprintf(stderr, "[wrap rays] normal-ray mode: each window shoots its own lattice of rays along its mean sheet normal (every %.0f vox)\n", o->dz);
    /* the per-cube chart lists and the rolling geometry cache of the normal-ray mode */
    size_t *cube_first = ARENA_CALLOC(arena, run.n_cubes + 1, sizeof *cube_first), *cube_chart = ARENA_ALLOC(arena, (run.n_charts ? run.n_charts : 1) * sizeof *cube_chart);
    for (size_t c = 0; c < run.n_charts; c++) if (run.charts[c].cube >= 0 && (size_t)run.charts[c].cube < run.n_cubes) cube_first[(size_t)run.charts[c].cube + 1]++;
    for (size_t i = 0; i < run.n_cubes; i++) cube_first[i + 1] += cube_first[i];
    { size_t *fill = ARENA_CALLOC(arena, run.n_cubes ? run.n_cubes : 1, sizeof *fill);
      for (size_t c = 0; c < run.n_charts; c++) if (run.charts[c].cube >= 0 && (size_t)run.charts[c].cube < run.n_cubes) { size_t cu = (size_t)run.charts[c].cube; cube_chart[cube_first[cu] + fill[cu]++] = c; } }
    WrCubeGeom *geom = ARENA_CALLOC(arena, run.n_cubes ? run.n_cubes : 1, sizeof *geom);
    size_t normal_crossings = 0, normal_rays_total = 0;
    /* the lateral votes: the inventory's own relations (joins and source seams = one layer; weak / short reported as
     * class 2, contacts and dropped as 0); relate's stage2_pairs.csv only when the store carries no relations */
    WrSeam *seams = NULL; size_t n_seams = 0;
    if (run.n_rels && run.rels) {
        seams = ARENA_ALLOC(arena, run.n_rels * sizeof *seams);
        for (size_t i = 0; i < run.n_rels; i++) {
            const AsmRelation *r = run.rels + i;
            if (r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= run.n_charts || (size_t)r->b >= run.n_charts) continue;
            int cls = (r->flags & (ASM_REL_CONTACT | ASM_REL_DROPPED)) ? 0 : (AsmRel_is_join(r) && !(r->flags & (ASM_REL_TORN | ASM_REL_CROSSWRAP))) ? 1 : 2;
            seams[n_seams].a = r->a; seams[n_seams].b = r->b; seams[n_seams].kept = cls; n_seams++;
        }
    } else n_seams = wr_read_seams(arena, inv, &seams);
    size_t kept_seams = 0; for (size_t s = 0; s < n_seams; s++) kept_seams += seams[s].kept == 1;
    fprintf(stderr, "[wrap rays] %zu relate pairs (%zu kept seams) from %s\n", n_seams, kept_seams, inv);
    /* the eyes: every eyes_every-th plane's crossings */
    if (o->eyes_every > 0 && o->normal_rays) {
        snprintf(path, sizeof path, "%s/wrap_rays_eyes.csv", out_dir); fe = fopen(path, "wb");
        if (fe) fputs("slice,z,bin,theta_deg,r,y,x,chart,sign\n", fe);   /* slice = the window index, filled per window */
    }
    if (o->eyes_every > 0 && !o->normal_rays) {
        snprintf(path, sizeof path, "%s/wrap_rays_eyes.csv", out_dir); fe = fopen(path, "wb");
        if (fe) {
            fputs("slice,z,bin,theta_deg,r,y,x,chart,sign\n", fe);
            for (size_t i = 0; i < X.n; i++) {
                size_t k = (size_t)X.c[i].ray / (size_t)S.nb, b = (size_t)X.c[i].ray % (size_t)S.nb;
                if (k % (size_t)o->eyes_every) continue;
                double th = -WR_PI + ((double)b + 0.5) * S.w, z = S.z0 + (double)k * S.dz;
                fprintf(fe, "%zu,%.1f,%zu,%.2f,%.2f,%.2f,%.2f,%d,%d\n", k, z, b, th * 180.0 / WR_PI, (double)X.c[i].r,
                        S.ay[k] + X.c[i].r * cos(th), S.ax[k] + X.c[i].r * sin(th), X.c[i].chart, X.c[i].sign);
            }
            fclose(fe); fe = NULL;
        }
    }
    /* phase 2: every window centred on a cube */
    snprintf(path, sizeof path, "%s/wrap_rays_labels.csv", out_dir); fl = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/wrap_rays_pairs.csv", out_dir); fp = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/wrap_rays_windows.csv", out_dir); fw = fopen(path, "wb");
    if (!fl || !fp || !fw) goto done;
    fputs("window,chart,label,rays,violated,total,component\n", fl);
    fputs("window,chart_a,chart_b,delta,kept,rays_a,rays_b,same_component,conf_a,conf_b,window_violated\n", fp);
    fputs("window,cubes,charts,rays_votes,seam_votes,relations,violated,violated_weight,total_weight,components,median_gap\n", fw);
    int half = o->window / 2;
    int32_t *member = ARENA_ALLOC(arena, (run.n_charts ? run.n_charts : 1) * sizeof *member);
    Arena_T wa = Arena_new();
    size_t windows = 0, labelled = 0, pair_rows = 0;
    double sum_viol = 0.0, sum_tot = 0.0;
    /* seam lookup for the pair rows: pairs sorted by (a, b) */
    for (size_t w = 0; w < run.n_cubes; w++) {
        const MeshPileEntry *cw = run.pile + w;
        for (size_t c = 0; c < run.n_charts; c++) member[c] = -1;
        size_t n_member = 0, cubes_in = 0;
        uint8_t *cube_in = ARENA_CALLOC(wa, run.n_cubes ? run.n_cubes : 1, 1);
        for (size_t i = 0; i < run.n_cubes; i++) {
            const MeshPileEntry *e = run.pile + i;
            if (labs(e->oz - cw->oz) <= (long)(half * cube + 0.5) && labs(e->oy - cw->oy) <= (long)(half * cube + 0.5) && labs(e->ox - cw->ox) <= (long)(half * cube + 0.5)) { cube_in[i] = 1; cubes_in++; }
        }
        for (size_t c = 0; c < run.n_charts; c++) {
            int32_t cu = run.charts[c].cube;
            if (cu >= 0 && (size_t)cu < run.n_cubes && cube_in[cu]) member[c] = (int32_t)n_member++;
        }
        double cz0 = (double)cw->oz - half * cube, cz1 = (double)cw->oz + (half + 1) * cube;
        WrWindowOut W;
        if (o->normal_rays) {
            /* the rolling cache: cubes below this window's z are never needed again (the pile is in (z, y, x) order) */
            for (size_t i = 0; i < run.n_cubes; i++) if (geom[i].loaded && (double)run.pile[i].oz < cz0 - 0.5) wr_cube_free(geom + i);
            for (size_t i = 0; i < run.n_cubes; i++) if (cube_in[i] && !geom[i].loaded && wr_cube_load(&run, cube_first, cube_chart, i, wr_index_reader, &reader, geom + i)) { fprintf(stderr, "[wrap rays] cannot load cube %zu\n", i); Arena_dispose(&wa); goto done; }
            double centre[3] = { (double)cw->oz + 0.5 * cube, (double)cw->oy + 0.5 * cube, (double)cw->ox + 0.5 * cube }, nrm[3] = { 0.0, 0.0, 0.0 };
            WrCrossings Xw; size_t lattice = 0; WrLattice lat; memset(&lat, 0, sizeof lat);
            if (wr_normal_rays(wa, &run, axis, member, cube_in, geom, centre, o->dz, &Xw, nrm, &lattice, &lat)) { fprintf(stderr, "[wrap rays] window %zu: the lattice is too large\n", w); Arena_dispose(&wa); goto done; }
            normal_crossings += Xw.n; normal_rays_total += lattice;
            if (fe && o->eyes_every > 0 && (w % (size_t)o->eyes_every) == 0 && lat.nv) {
                for (size_t i = 0; i < Xw.n; i++) {
                    size_t iu = (size_t)Xw.c[i].ray / lat.nv, iv = (size_t)Xw.c[i].ray % lat.nv;
                    double lu = lat.umin + ((double)iu + 0.5) * lat.step, lv = lat.vmin + ((double)iv + 0.5) * lat.step, pt[3];
                    for (int q = 0; q < 3; q++) pt[q] = lat.centre[q] + lu * lat.e1[q] + lv * lat.e2[q] + (double)Xw.c[i].r * lat.n[q];
                    fprintf(fe, "%zu,%.1f,%d,%.1f,%.2f,%.2f,%.2f,%d,%d\n", w, pt[0], Xw.c[i].ray, 0.0, (double)Xw.c[i].r, pt[1], pt[2], Xw.c[i].chart, Xw.c[i].sign);
                }
            }
            if (wr_window(wa, &run, &Xw, 0, Xw.rays, member, n_member, seams, n_seams, o, &W)) { fprintf(stderr, "[wrap rays] window %zu failed\n", w); Arena_dispose(&wa); goto done; }
            W.median_gap = W.median_gap;   /* reported as measured along the window's normal */
            (void)nrm;
        }
        else {
            long klo = (long)ceil((cz0 - S.z0) / S.dz), khi = (long)floor((cz1 - S.z0) / S.dz);
            if (klo < 0) klo = 0;
            if (khi >= (long)S.n) khi = (long)S.n - 1;
            size_t r0 = klo <= khi ? (size_t)klo * (size_t)S.nb : X.rays, r1 = klo <= khi ? ((size_t)khi + 1) * (size_t)S.nb : X.rays;
            if (wr_window(wa, &run, &X, r0, r1, member, n_member, seams, n_seams, o, &W)) { fprintf(stderr, "[wrap rays] window %zu failed\n", w); Arena_dispose(&wa); goto done; }
        }
        const char *wid = cw->cube_id[0] ? cw->cube_id : "cube";
        for (size_t i = 0; i < W.charts; i++) {
            if (!W.rays[i] && !(W.tot[i] > 0.0)) continue;   /* a member no ray and no seam touched */
            fprintf(fl, "%s,%d,%d,%d,%.0f,%.0f,%d\n", wid, W.chart[i], W.label[i], W.rays[i], W.viol[i], W.tot[i], W.comp[i]);
            labelled++;
        }
        fprintf(fw, "%s,%zu,%zu,%zu,%zu,%zu,%zu,%.0f,%.0f,%zu,%.2f\n", wid, cubes_in, W.charts, W.ray_votes, W.seam_votes, W.relations, W.violated,
                W.violated_weight, W.total_weight, W.components, W.median_gap);
        sum_viol += W.violated_weight; sum_tot += W.total_weight;
        /* pair rows from this window: every relate pair and every close pair whose chart_a lives in the centre cube */
        for (size_t c = 0; c < run.n_charts; c++) {
            if (run.charts[c].cube != (int32_t)w || member[c] < 0) continue;
            size_t ia = (size_t)member[c];
            for (size_t d = 0; d < run.n_charts; d++) {
                if (d == c || member[d] < 0) continue;
                size_t ib = (size_t)member[d];
                int kept = -1;
                for (size_t s = 0; s < n_seams; s++) if ((seams[s].a == (int32_t)c && seams[s].b == (int32_t)d) || (seams[s].a == (int32_t)d && seams[s].b == (int32_t)c)) { kept = seams[s].kept; break; }
                int close = 0;
                if (kept < 0) {
                    const AsmChart *A = run.charts + c, *B = run.charts + d; double dist = 0.0;
                    for (int q = 0; q < 3; q++) {
                        double gap = fmax(0.0, fmax((double)A->bbox_lo[q] - B->bbox_hi[q], (double)B->bbox_lo[q] - A->bbox_hi[q]));
                        dist += gap * gap;
                    }
                    close = sqrt(dist) <= o->near_gaps * fmax(W.median_gap, 6.0);
                }
                if (kept < 0 && !close) continue;
                if (!W.rays[ia] && !(W.tot[ia] > 0.0)) continue;
                if (!W.rays[ib] && !(W.tot[ib] > 0.0)) continue;
                int same = W.comp[ia] == W.comp[ib];
                fprintf(fp, "%s,%zu,%zu,%d,%d,%d,%d,%d,%.3f,%.3f,%.4f\n", wid, c, d, same ? W.label[ib] - W.label[ia] : 0, kept, W.rays[ia], W.rays[ib], same,
                        W.tot[ia] > 0.0 ? 1.0 - W.viol[ia] / W.tot[ia] : 0.0, W.tot[ib] > 0.0 ? 1.0 - W.viol[ib] / W.tot[ib] : 0.0,
                        W.total_weight > 0.0 ? W.violated_weight / W.total_weight : 0.0);
                pair_rows++;
            }
        }
        windows++;
        Arena_dispose(&wa); wa = Arena_new();
    }
    Arena_dispose(&wa);
    for (size_t i = 0; i < run.n_cubes; i++) wr_cube_free(geom + i);
    if (o->normal_rays) { X.n = normal_crossings; X.rays = normal_rays_total; }
    if (fe) { fclose(fe); fe = NULL; }
    fclose(fl); fl = NULL; fclose(fp); fp = NULL; fclose(fw); fw = NULL;
    double t2 = ves_clock_sec();
    snprintf(path, sizeof path, "%s/wrap_rays.json", out_dir); fj = fopen(path, "wb");
    if (fj) {
        /* JSON strings: the paths with forward slashes (a backslash is an escape) */
        char jinv[2048], jaxis[2048];
        strncpy(jinv, inventory_asr, sizeof jinv - 1); jinv[sizeof jinv - 1] = 0;
        strncpy(jaxis, axis_csv, sizeof jaxis - 1); jaxis[sizeof jaxis - 1] = 0;
        for (char *p = jinv; *p; p++) if (*p == '\\') *p = '/';
        for (char *p = jaxis; *p; p++) if (*p == '\\') *p = '/';
        inventory_asr = jinv; axis_csv = jaxis;
        fprintf(fj, "{\"inventory\":\"%s\",\"axis\":\"%s\",\"dz\":%.1f,\"dtheta_deg\":%.3f,\"window\":%d,\"dup_fraction\":%.2f,\"seam_weight\":%.1f,"
                    "\"rays\":\"%s\",\"charts\":%zu,\"cubes\":%zu,\"planes\":%zu,\"rays_per_turn\":%d,\"crossings\":%zu,\"relate_pairs\":%zu,\"kept_seams\":%zu,"
                    "\"windows\":%zu,\"labelled_rows\":%zu,\"pair_rows\":%zu,\"violated_weight\":%.0f,\"total_weight\":%.0f,"
                    "\"seconds_phase1\":%.1f,\"seconds_total\":%.1f}\n",
                inventory_asr, axis_csv, o->dz, o->dtheta_deg, o->window, o->dup_fraction, o->seam_weight, o->normal_rays ? "normal" : "axis", run.n_charts, run.n_cubes, S.n, S.nb,
                X.n, n_seams, kept_seams, windows, labelled, pair_rows, sum_viol, sum_tot, t1 - t0, t2 - t0);
        fclose(fj); fj = NULL;
    }
    fprintf(stderr, "[wrap rays] phase 2: %zu windows, %zu label rows, %zu pair rows, violated weight %.0f of %.0f (%.1f%%), %.1f s\n",
            windows, labelled, pair_rows, sum_viol, sum_tot, sum_tot > 0 ? 100.0 * sum_viol / sum_tot : 0.0, t2 - t1);
    rc = 0;
done:
    if (fl) fclose(fl);
    if (fp) fclose(fp);
    if (fw) fclose(fw);
    if (fe) fclose(fe);
    if (fj) fclose(fj);
    Arena_dispose(&arena);
    return rc;
}

/* ---- selftest ----------------------------------------------------------------------------------------------- */

/* A chart on the spiral r = r0 + pitch theta / 2 pi about (y0, x0): angles th0..th1 in na columns, z from zlo in
 * nz rows of step dz; the normal points outward (sign +1) or inward. */
static void wr_test_chart(Arena_T a, AsmChart *ch, int id, double th0, double th1, double r0, double pitch, double y0,
                          double x0, double zlo, double dzrow, int nz, double sign)
{
    const int na = 6;
    memset(ch, 0, sizeof *ch);
    ch->id = id; ch->cube = 0;
    ch->nv = (size_t)(na * nz); ch->nf = (size_t)(2 * (na - 1) * (nz - 1));
    ch->xyz = ARENA_ALLOC(a, 3 * ch->nv * sizeof(float));
    ch->nrm = ARENA_ALLOC(a, 3 * ch->nv * sizeof(float));
    ch->faces = ARENA_ALLOC(a, 3 * ch->nf * sizeof(int32_t));
    for (int q = 0; q < 3; q++) { ch->bbox_lo[q] = 1e30f; ch->bbox_hi[q] = -1e30f; }
    for (int j = 0; j < nz; j++) for (int i = 0; i < na; i++) {
        size_t v = (size_t)(j * na + i);
        double th = th0 + (th1 - th0) * i / (na - 1), r = r0 + pitch * th / (2.0 * WR_PI);
        ch->xyz[3 * v] = (float)(zlo + dzrow * j);
        ch->xyz[3 * v + 1] = (float)(y0 + r * cos(th));
        ch->xyz[3 * v + 2] = (float)(x0 + r * sin(th));
        ch->nrm[3 * v] = 0.0f; ch->nrm[3 * v + 1] = (float)(sign * cos(th)); ch->nrm[3 * v + 2] = (float)(sign * sin(th));
        for (int q = 0; q < 3; q++) { if (ch->xyz[3 * v + q] < ch->bbox_lo[q]) ch->bbox_lo[q] = ch->xyz[3 * v + q]; if (ch->xyz[3 * v + q] > ch->bbox_hi[q]) ch->bbox_hi[q] = ch->xyz[3 * v + q]; }
    }
    size_t t = 0;
    for (int j = 0; j + 1 < nz; j++) for (int i = 0; i + 1 < na; i++) {
        int32_t v00 = j * na + i, v01 = v00 + 1, v10 = v00 + na, v11 = v10 + 1;
        int32_t f[6] = { v00, v01, v11, v00, v11, v10 };
        memcpy(ch->faces + 3 * t, f, sizeof f); t += 2;
    }
}

typedef struct WrTestReader { const AsmRun *run; } WrTestReader;
static int wr_test_reader(void *context, size_t c, Arena_T arena, AsmChart *out)
{
    (void)arena; const WrTestReader *r = context;
    if (c >= r->run->n_charts) return -1;
    *out = r->run->charts[c]; return 0;
}

int AsmWrapRays_selftest(void)
{
    int fails = 0;
    Arena_T a = Arena_new();
    AsmWrapRaysOpts o; AsmWrapRays_default_opts(&o);
    o.dz = 4.0; o.dtheta_deg = 2.0;
    /* (1) a spiral of 3 turns, 8 charts a turn (pitch 15, r0 100, z 0..40), charts joined by kept seams along each
     * turn; a duplicated surface 3 vox outside chart 0; a fold leg: chart 24 = a copy of chart 3 stacked 6 vox inside
     * with the opposite normal, joined to chart 3 by nothing.  Expected labels: turn k = k (per component gauge),
     * the duplicate = chart 0's label, the fold leg = chart 3's label - 1 with opposed signs. */
    enum { NT = 3, NA = 8, NS = NT * NA, EXTRA = 2, NC = NS + EXTRA };
    AsmChart ch[NC]; MeshPileEntry pile[1]; memset(pile, 0, sizeof pile);
    strcpy(pile[0].cube_id, "z00000_y00000_x00000"); pile[0].oz = -200; pile[0].oy = -200; pile[0].ox = -200; pile[0].has_id = 1;
    const double d = 2.0 * WR_PI / NA;
    for (int k = 0; k < NS; k++) wr_test_chart(a, ch + k, k, k * d, (k + 1) * d, 100.0, 15.0, 0.0, 0.0, 0.0, 10.0, 5, 1.0);
    wr_test_chart(a, ch + NS, NS, 0.0, d, 103.0, 15.0, 0.0, 0.0, 0.0, 10.0, 5, 1.0);                       /* the duplicate of chart 0 */
    wr_test_chart(a, ch + NS + 1, NS + 1, 3 * d, 4 * d, 100.0 - 6.0, 15.0, 0.0, 0.0, 0.0, 10.0, 5, -1.0);  /* the fold leg under chart 3 */
    AsmRun run; memset(&run, 0, sizeof run);
    run.arena = a; run.charts = ch; run.n_charts = NC; run.pile = pile; run.n_cubes = 1; run.cube_size = 400.0;
    double point[3] = { 0.0, 0.0, 0.0 }, dir[3] = { 1.0, 0.0, 0.0 };
    AsmAxis *axis = AsmAxis_line(a, point, dir, -10.0, 60.0);
    WrSlices S; wr_slices_init(a, axis, 0.0, 40.0, 0.0, 0.0, &o, &S);
    WrTestReader tr = { &run }; WrCrossings X; size_t read = 0;
    if (wr_phase1(a, &run, &S, wr_test_reader, &tr, &X, &read) || read != NC) { fprintf(stderr, "  asm_wrap_rays FAIL: phase 1\n"); fails++; }
    else {
        /* every ray that crosses turn 0 crosses turns 1 and 2 at +15 and +30 vox */
        size_t rays_three = 0, rays_any = 0;
        for (size_t r = 0; r < X.rays; r++) {
            size_t n = X.first[r + 1] - X.first[r];
            if (n) rays_any++;
            int seen = 0;
            for (size_t i = X.first[r]; i < X.first[r + 1]; i++) if (X.c[i].chart < NS) seen++;
            if (seen == NT) rays_three++;
        }
        if (!rays_any || rays_three < rays_any / 2) { fprintf(stderr, "  asm_wrap_rays FAIL: rays with the three turns %zu of %zu\n", rays_three, rays_any); fails++; }
        WrSeam seams[NS];
        size_t ns = 0;
        for (int k = 0; k < NS; k++) if ((k + 1) % NA) { seams[ns].a = k; seams[ns].b = k + 1; seams[ns].kept = 1; ns++; }
        int32_t member[NC]; for (int c = 0; c < NC; c++) member[c] = c;
        WrWindowOut W;
        if (wr_window(a, &run, &X, 0, X.rays, member, NC, seams, ns, &o, &W)) { fprintf(stderr, "  asm_wrap_rays FAIL: window\n"); fails++; }
        else {
            int ok = W.charts == NC && W.components == 1;
            for (int k = 0; k < NS && ok; k++) ok = W.label[k] - W.label[0] == k / NA;
            if (ok) ok = W.label[NS] == W.label[0] && W.label[NS + 1] == W.label[3] - 1;
            if (!ok) {
                fprintf(stderr, "  asm_wrap_rays FAIL: labels");
                for (int k = 0; k < NC; k++) fprintf(stderr, " %d", W.label[k]);
                fprintf(stderr, " (components %zu, violated %zu of %zu, median gap %.1f)\n", W.components, W.violated, W.relations, W.median_gap);
                fails++;
            }
            if (fabs(W.median_gap - 15.0) > 2.0) { fprintf(stderr, "  asm_wrap_rays FAIL: median gap %.1f\n", W.median_gap); fails++; }
        }
    }
    Arena_dispose(&a);
    /* (2) the normal-ray mode: five flat sheets 15 vox apart (y 100..160, x 0..200, z 0..40), each in two charts
     * joined by a kept seam, plus a duplicate 3 vox over the first: the window's mean normal is +y and the labels
     * count the sheets; the axis far below so the outward sign is +y */
    {
        Arena_T b = Arena_new();
        enum { NSH = 5, NC2 = 2 * NSH + 1 };
        AsmChart ch[NC2]; MeshPileEntry pile[1]; memset(pile, 0, sizeof pile);
        strcpy(pile[0].cube_id, "z00000_y00000_x00000"); pile[0].oz = -100; pile[0].oy = 0; pile[0].ox = -100; pile[0].has_id = 1;
        for (int k = 0; k < NSH; k++) for (int hlf = 0; hlf < 2; hlf++) {
            AsmChart *c = ch + 2 * k + hlf; memset(c, 0, sizeof *c); c->id = 2 * k + hlf; c->cube = 0;
            const int na = 6, nz = 5; c->nv = (size_t)(na * nz); c->nf = (size_t)(2 * (na - 1) * (nz - 1));
            c->xyz = ARENA_ALLOC(b, 3 * c->nv * sizeof(float)); c->faces = ARENA_ALLOC(b, 3 * c->nf * sizeof(int32_t));
            for (int j = 0; j < nz; j++) for (int i = 0; i < na; i++) {
                size_t v = (size_t)(j * na + i);
                c->xyz[3 * v] = (float)(10.0 * j); c->xyz[3 * v + 1] = (float)(100.0 + 15.0 * k); c->xyz[3 * v + 2] = (float)(hlf * 100.0 + 20.0 * i);
            }
            size_t t = 0;
            for (int j = 0; j + 1 < nz; j++) for (int i = 0; i + 1 < na; i++) {
                int32_t v00 = j * na + i, v01 = v00 + 1, v10 = v00 + na, v11 = v10 + 1; int32_t f[6] = { v00, v01, v11, v00, v11, v10 };
                memcpy(c->faces + 3 * t, f, sizeof f); t += 2;
            }
        }
        ch[NC2 - 1] = ch[0]; ch[NC2 - 1].id = NC2 - 1; ch[NC2 - 1].xyz = ARENA_ALLOC(b, 3 * ch[0].nv * sizeof(float));
        for (size_t v = 0; v < ch[0].nv; v++) { ch[NC2 - 1].xyz[3 * v] = ch[0].xyz[3 * v]; ch[NC2 - 1].xyz[3 * v + 1] = ch[0].xyz[3 * v + 1] + 3.0f; ch[NC2 - 1].xyz[3 * v + 2] = ch[0].xyz[3 * v + 2]; }
        AsmRun run2; memset(&run2, 0, sizeof run2); run2.arena = b; run2.charts = ch; run2.n_charts = NC2; run2.pile = pile; run2.n_cubes = 1; run2.cube_size = 400.0;
        double point[3] = { 0.0, -1000.0, 100.0 }, dir[3] = { 1.0, 0.0, 0.0 };
        AsmAxis *axis2 = AsmAxis_line(b, point, dir, -10.0, 60.0);
        WrCubeGeom geom[1]; memset(geom, 0, sizeof geom); geom[0].loaded = 1; geom[0].n = NC2; geom[0].ch = ch;
        int32_t member[NC2]; for (int c = 0; c < NC2; c++) member[c] = c;
        uint8_t cube_in[1] = { 1 };
        double centre[3] = { 20.0, 130.0, 100.0 }, nrm[3] = { 0.0, 0.0, 0.0 }; size_t lattice = 0;
        WrCrossings Xw; AsmWrapRaysOpts o2; AsmWrapRays_default_opts(&o2); o2.dz = 4.0;
        if (wr_normal_rays(b, &run2, axis2, member, cube_in, geom, centre, o2.dz, &Xw, nrm, &lattice, NULL) || fabs(nrm[1]) < 0.99) {
            fprintf(stderr, "  asm_wrap_rays FAIL: normal rays (normal %.2f %.2f %.2f, crossings %zu)\n", nrm[0], nrm[1], nrm[2], Xw.n); fails++;
        }
        else {
            WrSeam seams2[NSH]; for (int k = 0; k < NSH; k++) { seams2[k].a = 2 * k; seams2[k].b = 2 * k + 1; seams2[k].kept = 1; }
            WrWindowOut W2;
            if (wr_window(b, &run2, &Xw, 0, Xw.rays, member, NC2, seams2, NSH, &o2, &W2)) { fprintf(stderr, "  asm_wrap_rays FAIL: normal window\n"); fails++; }
            else {
                int ok = W2.components == 1;
                for (int k = 0; k < NSH && ok; k++) ok = W2.label[2 * k] - W2.label[0] == k && W2.label[2 * k + 1] == W2.label[2 * k];
                if (ok) ok = W2.label[NC2 - 1] == W2.label[0] && fabs(W2.median_gap - 15.0) < 2.0;
                if (!ok) {
                    fprintf(stderr, "  asm_wrap_rays FAIL: normal-mode labels");
                    for (int c = 0; c < NC2; c++) fprintf(stderr, " %d", W2.label[c]);
                    fprintf(stderr, " (components %zu, violated %zu of %zu, median gap %.1f, crossings %zu on %zu rays)\n", W2.components, W2.violated, W2.relations, W2.median_gap, Xw.n, Xw.rays);
                    fails++;
                }
            }
        }
        Arena_dispose(&b);
    }
    if (!fails) fprintf(stderr, "  asm_wrap_rays: ok\n");
    return fails;
}
