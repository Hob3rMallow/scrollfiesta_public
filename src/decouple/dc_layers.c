/* dc_layers.c -- the clean segments cut into layers: greedy additive edge contraction over the patch graph (dc_layers.h). */
#include "dc_layers.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dc_hash.h"
#include "../common/pipeline_constants.h"

typedef struct { int32_t u, v; double w; int32_t ver; uint8_t alive; } LEdge;
typedef struct { double w; int32_t e, ver; } HItem;
typedef struct { int32_t *a; int32_t n, cap; } List;

/* max-heap by weight, ties by the smaller edge index */
static int h_before(const HItem *x, const HItem *y)
{
    if (x->w > y->w) return 1;
    if (x->w < y->w) return 0;
    return x->e < y->e;
}

static int h_push(HItem **heap, size_t *n, size_t *cap, HItem it)
{
    if (*n == *cap) {
        size_t nc = *cap ? 2 * *cap : 1024;
        HItem *g = (HItem *)realloc(*heap, nc * sizeof *g);
        if (!g) return -1;
        *heap = g; *cap = nc;
    }
    size_t i = (*n)++;
    (*heap)[i] = it;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!h_before(&(*heap)[i], &(*heap)[p])) break;
        HItem t = (*heap)[i]; (*heap)[i] = (*heap)[p]; (*heap)[p] = t; i = p;
    }
    return 0;
}

static HItem h_pop(HItem *heap, size_t *n)
{
    HItem top = heap[0];
    heap[0] = heap[--(*n)];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, b = i;
        if (l < *n && h_before(&heap[l], &heap[b])) b = l;
        if (r < *n && h_before(&heap[r], &heap[b])) b = r;
        if (b == i) break;
        HItem t = heap[i]; heap[i] = heap[b]; heap[b] = t; i = b;
    }
    return top;
}

static int l_push(List *l, int32_t x)
{
    if (l->n == l->cap) {
        int32_t nc = l->cap ? 2 * l->cap : 4;
        int32_t *g = (int32_t *)realloc(l->a, (size_t)nc * sizeof *g);
        if (!g) return -1;
        l->a = g; l->cap = nc;
    }
    l->a[l->n++] = x;
    return 0;
}

typedef struct {
    LEdge *e; size_t ne, cap;
    DcHash map;
    List *adj;
} Graph;

/* the edge (u, v) (any order): its index, or -1 */
static int32_t g_find(const Graph *g, int32_t u, int32_t v)
{
    int32_t lo = u < v ? u : v, hi = u < v ? v : u;
    return DcHash_get(&g->map, DcHash_key2((uint32_t)lo, (uint32_t)hi));
}

/* add w to the edge (u, v), creating (or reviving) it; returns its index, -1 out of memory */
static int32_t g_add(Graph *g, int32_t u, int32_t v, double w, int *created)
{
    int32_t lo = u < v ? u : v, hi = u < v ? v : u;
    int32_t k = DcHash_get(&g->map, DcHash_key2((uint32_t)lo, (uint32_t)hi));
    *created = 0;
    if (k >= 0 && g->e[k].alive) { g->e[k].w += w; g->e[k].ver++; return k; }
    if (k >= 0) {                                       /* a dead entry for the same pair: revive it */
        g->e[k].u = lo; g->e[k].v = hi; g->e[k].w = w; g->e[k].ver++; g->e[k].alive = 1; *created = 1;
        return k;
    }
    if (g->ne == g->cap) return -1;                     /* sized for the worst case below */
    k = (int32_t)g->ne++;
    g->e[k].u = lo; g->e[k].v = hi; g->e[k].w = w; g->e[k].ver = 0; g->e[k].alive = 1;
    if (DcHash_put(&g->map, DcHash_key2((uint32_t)lo, (uint32_t)hi), k) != k) return -1;
    *created = 1;
    return k;
}

static int32_t rep_find(int32_t *rep, int32_t x)
{
    while (rep[x] != x) { rep[x] = rep[rep[x]]; x = rep[x]; }
    return x;
}

int32_t DcLayers_gaec(int32_t n, const int32_t *intra_e, const double *intra_w, size_t n_intra,
                      const int32_t *rep_e, const double *rep_w, size_t n_rep, int32_t *out_cluster, int32_t *out_merges)
{
    if (n <= 0) { if (out_merges) *out_merges = 0; return 0; }
    Arena_T arena = Arena_new();
    Graph g; memset(&g, 0, sizeof g);
    /* every contraction kills at least one edge and creates at most deg(v) new ones that replace killed ones: the live
     * edge count never exceeds the initial count, and revived entries reuse their slots -- 2x leaves room for both */
    g.cap = 2 * (n_intra + n_rep) + 16;
    g.e = (LEdge *)malloc(g.cap * sizeof *g.e);
    g.adj = (List *)calloc((size_t)n, sizeof *g.adj);
    int32_t *rep = (int32_t *)malloc((size_t)n * sizeof *rep);
    HItem *heap = NULL; size_t hn = 0, hcap = 0;
    int32_t merges = 0, result = -1;
    if (!g.e || !g.adj || !rep) goto done;
    DcHash_init(arena, &g.map, g.cap);
    for (int32_t i = 0; i < n; i++) rep[i] = i;
    for (size_t k = 0; k < n_intra + n_rep; k++) {
        const int32_t *e = k < n_intra ? &intra_e[2 * k] : &rep_e[2 * (k - n_intra)];
        double w = k < n_intra ? (double)DC_LAYERS_W_INTRA * intra_w[k] : -(double)DC_LAYERS_REPULSE * rep_w[k - n_intra];
        if (e[0] == e[1] || e[0] < 0 || e[1] < 0 || e[0] >= n || e[1] >= n) continue;
        int created = 0;
        int32_t idx = g_add(&g, e[0], e[1], w, &created);
        if (idx < 0) goto done;
        if (created && (l_push(&g.adj[e[0]], e[1]) || l_push(&g.adj[e[1]], e[0]))) goto done;
    }
    for (size_t k = 0; k < g.ne; k++)
        if (g.e[k].w > 0.0 && h_push(&heap, &hn, &hcap, (HItem){ g.e[k].w, (int32_t)k, g.e[k].ver })) goto done;
    while (hn > 0) {
        HItem it = h_pop(heap, &hn);
        LEdge *E = &g.e[it.e];
        if (!E->alive || E->ver != it.ver || !(E->w > 0.0)) continue;
        int32_t u = E->u, v = E->v;
        if (g.adj[u].n < g.adj[v].n) { int32_t t = u; u = v; v = t; }      /* v (the smaller list) goes into u */
        E->alive = 0;
        rep[v] = u; merges++;
        for (int32_t q = 0; q < g.adj[v].n; q++) {
            int32_t x = g.adj[v].a[q];
            if (x == u) continue;
            int32_t kvx = g_find(&g, v, x);
            if (kvx < 0 || !g.e[kvx].alive) continue;           /* a stale entry: x merged away earlier */
            double w = g.e[kvx].w;
            g.e[kvx].alive = 0;
            int created = 0;
            int32_t kux = g_add(&g, u, x, w, &created);
            if (kux < 0) goto done;
            if (created && (l_push(&g.adj[u], x) || l_push(&g.adj[x], u))) goto done;
            if (g.e[kux].w > 0.0 && h_push(&heap, &hn, &hcap, (HItem){ g.e[kux].w, kux, g.e[kux].ver })) goto done;
        }
        free(g.adj[v].a); g.adj[v].a = NULL; g.adj[v].n = g.adj[v].cap = 0;
    }
    /* compact cluster ids in the order of the patches */
    {
        int32_t *id = (int32_t *)malloc((size_t)n * sizeof *id);
        if (!id) goto done;
        for (int32_t i = 0; i < n; i++) id[i] = -1;
        int32_t nc = 0;
        for (int32_t i = 0; i < n; i++) {
            int32_t r = rep_find(rep, i);
            if (id[r] < 0) id[r] = nc++;
            out_cluster[i] = id[r];
        }
        free(id);
        result = nc;
    }
done:
    if (out_merges) *out_merges = merges;
    if (g.adj) for (int32_t i = 0; i < n; i++) free(g.adj[i].a);
    free(g.adj); free(g.e); free(rep); free(heap);
    Arena_dispose(&arena);
    return result;
}

int DcLayers_run(Arena_T arena, const DcStack *st, DcLayers *out)
{
    assert(arena && st && out);
    memset(out, 0, sizeof *out);
    int32_t n = st->n_patches;
    out->cluster_of_patch = (int32_t *)ARENA_ALLOC(arena, (size_t)(n ? n : 1) * sizeof(int32_t));
    if (n == 0) return 0;
    Arena_Mark mark = Arena_save(arena);
    double *iw = (double *)ARENA_ALLOC(arena, (size_t)(st->n_intra ? st->n_intra : 1) * sizeof(double));
    for (int32_t k = 0; k < st->n_intra; k++) iw[k] = (double)st->intra_w[k];
    int32_t *re = (int32_t *)ARENA_ALLOC(arena, (size_t)(st->n_pairs ? st->n_pairs : 1) * 2 * sizeof(int32_t));
    double *rw = (double *)ARENA_ALLOC(arena, (size_t)(st->n_pairs ? st->n_pairs : 1) * sizeof(double));
    size_t nr = 0;
    for (int32_t k = 0; k < st->n_pairs; k++) {
        const DcStackPair *p = &st->pairs[k];
        if (!p->hard) continue;
        re[2 * nr] = p->a; re[2 * nr + 1] = p->b; rw[nr] = (double)p->hits; nr++;
    }
    int32_t nc = DcLayers_gaec(n, st->intra_e, iw, (size_t)st->n_intra, re, rw, nr, out->cluster_of_patch, &out->n_merges);
    Arena_restore(arena, mark);
    if (nc < 0) return -1;
    out->n_clusters = nc;
    for (int32_t k = 0; k < st->n_intra; k++)
        if (out->cluster_of_patch[st->intra_e[2 * k]] != out->cluster_of_patch[st->intra_e[2 * k + 1]]) out->n_intra_cut++;
    for (int32_t k = 0; k < st->n_pairs; k++) {
        const DcStackPair *p = &st->pairs[k];
        if (!p->hard) continue;
        if (out->cluster_of_patch[p->a] == out->cluster_of_patch[p->b]) out->n_stack_inside++;
        if (st->patches[p->a].seg == st->patches[p->b].seg) out->n_stack_inside_seg++;
    }
    return 0;
}

/* ---------------------------------------------------------------- selftest */

int DcLayers_selftest(void)
{
    int fails = 0;
    /* (a) two parallel wraps of four patches each (A 0..3, B 4..7), continuity along each (strong), one weak BRIDGE A3-B3,
     *     B stacked on A at 0-4, 1-5, 2-6: the bridge is cut, two clusters {0..3} {4..7} */
    {
        int32_t ie[] = { 0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7, 3, 7 };
        double iw[] = { 100, 100, 100, 100, 100, 100, 20 };
        int32_t se[] = { 0, 4, 1, 5, 2, 6 };
        double sw[] = { 10, 10, 10 };
        int32_t cl[8]; int32_t m = 0;
        int32_t nc = DcLayers_gaec(8, ie, iw, 7, se, sw, 3, cl, &m);
        int ok = nc == 2;
        for (int i = 1; i < 4; i++) ok &= cl[i] == cl[0];
        for (int i = 5; i < 8; i++) ok &= cl[i] == cl[4];
        ok &= cl[0] != cl[4];
        if (!ok) { fails++; fprintf(stderr, "[selftest] dc_layers: bridged wraps: %d clusters, cl = %d %d %d %d | %d %d %d %d\n", nc, cl[0], cl[1], cl[2], cl[3], cl[4], cl[5], cl[6], cl[7]); }
    }
    /* (b) no repulsion: one cluster; (c) repulsion between unconnected patches: two clusters; (d) empty graph */
    {
        int32_t ie[] = { 0, 1, 1, 2 }; double iw[] = { 5, 5 }; int32_t cl[3]; int32_t m = 0;
        if (DcLayers_gaec(3, ie, iw, 2, NULL, NULL, 0, cl, &m) != 1 || m != 2) { fails++; fprintf(stderr, "[selftest] dc_layers: a plain chain is not one cluster\n"); }
        int32_t se[] = { 0, 2 }; double sw[] = { 1 };
        int32_t c2 = DcLayers_gaec(3, ie, iw, 0, se, sw, 1, cl, &m);
        if (c2 != 3) { fails++; fprintf(stderr, "[selftest] dc_layers: unconnected patches gave %d clusters\n", c2); }
        if (DcLayers_gaec(0, NULL, NULL, 0, NULL, NULL, 0, cl, &m) != 0) { fails++; fprintf(stderr, "[selftest] dc_layers: empty graph\n"); }
    }
    /* (e) determinism and the cluster-level sum: a strong stack between two clusters that each have strong continuity
     *     stays cut even with several weak cross edges (their sum stays below the repulsion) */
    {
        int32_t ie[] = { 0, 1, 2, 3, 0, 2, 1, 3 };
        double iw[] = { 100, 100, 3, 3 };
        int32_t se[] = { 0, 2, 1, 3 }; double sw[] = { 10, 10 };
        int32_t c1[4], c2[4]; int32_t m = 0;
        int32_t n1 = DcLayers_gaec(4, ie, iw, 4, se, sw, 2, c1, &m), n2 = DcLayers_gaec(4, ie, iw, 4, se, sw, 2, c2, &m);
        if (n1 != 2 || n2 != 2 || memcmp(c1, c2, sizeof c1) || c1[0] != c1[1] || c1[2] != c1[3] || c1[0] == c1[2]) {
            fails++; fprintf(stderr, "[selftest] dc_layers: cluster sums / determinism: %d %d clusters\n", n1, n2);
        }
    }
    fprintf(stderr, "[selftest] dc_layers (bridged wraps cut, plain chain one cluster, unconnected stay apart, empty, cluster sums, determinism) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
