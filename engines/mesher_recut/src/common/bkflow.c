/* bkflow.c -- Boykov-Kolmogorov max-flow with double capacities (see bkflow.h). Structure after the authors'
 * maxflow-v3.04 (two search trees grown from the terminals, a FIFO of active nodes, the TS/DIST origin heuristics,
 * orphan adoption); orphans are processed from one deque (augment pushes them to the front, adoption appends the
 * neighbours it orphans) -- any order adopts every orphan, and the residual sink set read back afterwards does not
 * depend on it. */

#include "bkflow.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define P_TERMINAL (-1)
#define P_ORPHAN (-2)
#define P_FREE (-3)
#define Q_NONE (-1)             /* not queued */
#define Q_CURRENT (-2)          /* the node being grown from (counts as active; BK's "i->next = i" flag) */
#define INF_D 1000000000

typedef struct {
    int32_t head;               /* the node this arc points to */
    int32_t next;               /* the next arc out of the same tail, -1 = last */
    double  r_cap;              /* residual capacity; the reverse arc is index ^ 1 */
} Arc;

typedef struct {
    int32_t first;              /* first arc out of the node, -1 = none */
    int32_t parent;             /* the arc from this node to its parent in its tree, or P_TERMINAL / P_ORPHAN / P_FREE */
    int32_t next_active;        /* FIFO link; the last queued node links to itself; Q_NONE / Q_CURRENT */
    int32_t ts, dist;           /* time stamp and distance to the terminal (origin heuristics) */
    uint8_t is_sink;
    double  tr_cap;             /* > 0: residual source -> node; < 0: residual node -> sink */
} Node;

struct BKFlow_T {
    Node    *nodes;
    int32_t  n;
    Arc     *arcs;
    size_t   n_arcs, max_arcs;
    double   flow;
    int32_t  q_first, q_last;
    int32_t *orph;              /* circular deque of orphans, capacity n + 1 */
    size_t   o_cap, o_head, o_count;
    int32_t  time;
};

BKFlow_T BKFlow_new(Arena_T arena, int32_t n, size_t arc_pairs)
{
    if (n <= 0 || arc_pairs > (size_t)INT32_MAX / 2) return NULL;
    BKFlow_T g = ARENA_ALLOC(arena, sizeof *g);
    memset(g, 0, sizeof *g);
    g->n = n;
    g->nodes = ARENA_ALLOC(arena, (size_t)n * sizeof(Node));
    for (int32_t i = 0; i < n; i++) {
        g->nodes[i].first = -1;
        g->nodes[i].parent = P_FREE;
        g->nodes[i].next_active = Q_NONE;
        g->nodes[i].ts = 0;
        g->nodes[i].dist = 0;
        g->nodes[i].is_sink = 0;
        g->nodes[i].tr_cap = 0.0;
    }
    g->max_arcs = 2 * arc_pairs;
    g->arcs = g->max_arcs ? ARENA_ALLOC(arena, g->max_arcs * sizeof(Arc)) : NULL;
    g->o_cap = (size_t)n + 1;
    g->orph = ARENA_ALLOC(arena, g->o_cap * sizeof(int32_t));
    g->q_first = g->q_last = -1;
    return g;
}

int BKFlow_add_edge(BKFlow_T g, int32_t u, int32_t v, double cap, double rcap)
{
    if (u < 0 || v < 0 || u >= g->n || v >= g->n || u == v || g->n_arcs + 2 > g->max_arcs) return -1;
    const int32_t a = (int32_t)g->n_arcs;
    g->arcs[a].head = v;
    g->arcs[a].r_cap = cap;
    g->arcs[a].next = g->nodes[u].first;
    g->nodes[u].first = a;
    g->arcs[a + 1].head = u;
    g->arcs[a + 1].r_cap = rcap;
    g->arcs[a + 1].next = g->nodes[v].first;
    g->nodes[v].first = a + 1;
    g->n_arcs += 2;
    return 0;
}

void BKFlow_add_tedge(BKFlow_T g, int32_t v, double cap_s, double cap_t)
{
    /* PyMaxflow / BK add_tweights: the part both terminals share is flow already */
    double delta = g->nodes[v].tr_cap;
    if (delta > 0) cap_s += delta;
    else cap_t -= delta;
    g->flow += cap_s < cap_t ? cap_s : cap_t;
    g->nodes[v].tr_cap = cap_s - cap_t;
}

/* ---- the active FIFO ---- */

static void set_active(BKFlow_T g, int32_t i)
{
    Node *v = &g->nodes[i];
    if (v->next_active != Q_NONE) return;        /* queued, or the current node */
    if (g->q_last >= 0) g->nodes[g->q_last].next_active = i;
    else g->q_first = i;
    g->q_last = i;
    v->next_active = i;
}

static int32_t next_active(BKFlow_T g)
{
    while (g->q_first >= 0) {
        const int32_t i = g->q_first;
        Node *v = &g->nodes[i];
        g->q_first = v->next_active == i ? -1 : v->next_active;
        if (g->q_first < 0) g->q_last = -1;
        v->next_active = Q_NONE;
        if (v->parent != P_FREE) return i;         /* still in a tree */
    }
    return -1;
}

/* ---- orphans ---- */

static void orphan_front(BKFlow_T g, int32_t i)
{
    g->nodes[i].parent = P_ORPHAN;
    g->o_head = (g->o_head + g->o_cap - 1) % g->o_cap;
    g->orph[g->o_head] = i;
    g->o_count++;
}

static void orphan_rear(BKFlow_T g, int32_t i)
{
    g->nodes[i].parent = P_ORPHAN;
    g->orph[(g->o_head + g->o_count) % g->o_cap] = i;
    g->o_count++;
}

static int32_t orphan_pop(BKFlow_T g)
{
    if (!g->o_count) return -1;
    const int32_t i = g->orph[g->o_head];
    g->o_head = (g->o_head + 1) % g->o_cap;
    g->o_count--;
    return i;
}

/* ---- augmentation along s -> ... -> tail(middle) -> head(middle) -> ... -> t ---- */

static void augment(BKFlow_T g, int32_t middle)
{
    Arc *A = g->arcs;
    Node *N = g->nodes;
    double bottleneck = A[middle].r_cap;
    int32_t i, a;
    for (i = A[middle ^ 1].head;; i = A[a].head) {                 /* source tree: tail of middle up to s */
        a = N[i].parent;
        if (a == P_TERMINAL) break;
        if (bottleneck > A[a ^ 1].r_cap) bottleneck = A[a ^ 1].r_cap;
    }
    if (bottleneck > N[i].tr_cap) bottleneck = N[i].tr_cap;
    for (i = A[middle].head;; i = A[a].head) {                     /* sink tree: head of middle down to t */
        a = N[i].parent;
        if (a == P_TERMINAL) break;
        if (bottleneck > A[a].r_cap) bottleneck = A[a].r_cap;
    }
    if (bottleneck > -N[i].tr_cap) bottleneck = -N[i].tr_cap;

    A[middle ^ 1].r_cap += bottleneck;
    A[middle].r_cap -= bottleneck;
    for (i = A[middle ^ 1].head;; i = A[a].head) {
        a = N[i].parent;
        if (a == P_TERMINAL) break;
        A[a].r_cap += bottleneck;
        A[a ^ 1].r_cap -= bottleneck;
        if (A[a ^ 1].r_cap == 0) orphan_front(g, i);
    }
    N[i].tr_cap -= bottleneck;
    if (N[i].tr_cap == 0) orphan_front(g, i);
    for (i = A[middle].head;; i = A[a].head) {
        a = N[i].parent;
        if (a == P_TERMINAL) break;
        A[a ^ 1].r_cap += bottleneck;
        A[a].r_cap -= bottleneck;
        if (A[a].r_cap == 0) orphan_front(g, i);
    }
    N[i].tr_cap += bottleneck;
    if (N[i].tr_cap == 0) orphan_front(g, i);
    g->flow += bottleneck;
}

/* ---- adoption ---- */

static void process_orphan(BKFlow_T g, int32_t i, int sink)
{
    Arc *A = g->arcs;
    Node *N = g->nodes;
    int32_t a0_min = -1, d_min = INF_D;
    for (int32_t a0 = N[i].first; a0 >= 0; a0 = A[a0].next) {
        /* a neighbour j that could be i's parent: residual j -> i (source tree) or i -> j (sink tree) */
        if ((sink ? A[a0].r_cap : A[a0 ^ 1].r_cap) == 0) continue;
        int32_t j = A[a0].head;
        if (N[j].is_sink != sink || N[j].parent == P_FREE) continue;
        /* the origin of j: a terminal, or an orphan (then j does not count) */
        int32_t d = 0;
        for (;;) {
            if (N[j].ts == g->time) {
                d += N[j].dist;
                break;
            }
            const int32_t a = N[j].parent;
            d++;
            if (a == P_TERMINAL) {
                N[j].ts = g->time;
                N[j].dist = 1;
                break;
            }
            if (a == P_ORPHAN || a == P_FREE) {
                d = INF_D;
                break;
            }
            j = A[a].head;
        }
        if (d < INF_D) {
            if (d < d_min) {
                a0_min = a0;
                d_min = d;
            }
            for (j = A[a0].head; N[j].ts != g->time; j = A[N[j].parent].head) {     /* mark the path */
                N[j].ts = g->time;
                N[j].dist = d--;
            }
        }
    }
    if (a0_min >= 0) {
        N[i].parent = a0_min;
        N[i].ts = g->time;
        N[i].dist = d_min + 1;
        return;
    }
    N[i].parent = P_FREE;                                        /* no parent: i becomes free */
    for (int32_t a0 = N[i].first; a0 >= 0; a0 = A[a0].next) {
        const int32_t j = A[a0].head;
        if (N[j].is_sink != sink || N[j].parent == P_FREE) continue;
        const int32_t a = N[j].parent;
        if (sink ? A[a0].r_cap != 0 : A[a0 ^ 1].r_cap != 0) set_active(g, j);
        if (a >= 0 && A[a].head == i) orphan_rear(g, j);       /* j hung from i */
    }
}

double BKFlow_maxflow(BKFlow_T g)
{
    Arc *A = g->arcs;
    Node *N = g->nodes;
    g->q_first = g->q_last = -1;
    g->o_head = g->o_count = 0;
    g->time = 0;
    for (int32_t i = 0; i < g->n; i++) {
        N[i].next_active = Q_NONE;
        N[i].ts = 0;
        if (N[i].tr_cap > 0) {
            N[i].is_sink = 0;
            N[i].parent = P_TERMINAL;
            N[i].dist = 1;
            set_active(g, i);
        } else if (N[i].tr_cap < 0) {
            N[i].is_sink = 1;
            N[i].parent = P_TERMINAL;
            N[i].dist = 1;
            set_active(g, i);
        } else {
            N[i].parent = P_FREE;
        }
    }
    int32_t cur = -1;
    for (;;) {
        int32_t i = cur;
        if (i >= 0) {
            if (N[i].next_active == Q_CURRENT) N[i].next_active = Q_NONE;
            if (N[i].parent == P_FREE) i = -1;
        }
        if (i < 0 && (i = next_active(g)) < 0) break;
        int32_t found = -1;
        if (!N[i].is_sink) {                                       /* grow the source tree */
            for (int32_t a = N[i].first; a >= 0; a = A[a].next) {
                if (A[a].r_cap == 0) continue;
                const int32_t j = A[a].head;
                if (N[j].parent == P_FREE) {
                    N[j].is_sink = 0;
                    N[j].parent = a ^ 1;
                    N[j].ts = N[i].ts;
                    N[j].dist = N[i].dist + 1;
                    set_active(g, j);
                } else if (N[j].is_sink) {
                    found = a;
                    break;
                } else if (N[j].ts <= N[i].ts && N[j].dist > N[i].dist) {
                    N[j].parent = a ^ 1;
                    N[j].ts = N[i].ts;
                    N[j].dist = N[i].dist + 1;
                }
            }
        } else {                                                   /* grow the sink tree */
            for (int32_t a = N[i].first; a >= 0; a = A[a].next) {
                if (A[a ^ 1].r_cap == 0) continue;
                const int32_t j = A[a].head;
                if (N[j].parent == P_FREE) {
                    N[j].is_sink = 1;
                    N[j].parent = a ^ 1;
                    N[j].ts = N[i].ts;
                    N[j].dist = N[i].dist + 1;
                    set_active(g, j);
                } else if (!N[j].is_sink) {
                    found = a ^ 1;
                    break;
                } else if (N[j].ts <= N[i].ts && N[j].dist > N[i].dist) {
                    N[j].parent = a ^ 1;
                    N[j].ts = N[i].ts;
                    N[j].dist = N[i].dist + 1;
                }
            }
        }
        g->time++;
        if (found >= 0) {
            N[i].next_active = Q_CURRENT;                          /* grow from i again next round */
            cur = i;
            augment(g, found);
            int32_t o;
            while ((o = orphan_pop(g)) >= 0)
                process_orphan(g, o, N[o].is_sink);
        } else {
            cur = -1;
        }
    }
    return g->flow;
}

int32_t BKFlow_sink_side(BKFlow_T g, uint8_t *sink_side)
{
    /* breadth-first from the nodes with residual capacity to the sink, backwards along residual arcs */
    const Arc *A = g->arcs;
    const Node *N = g->nodes;
    memset(sink_side, 0, (size_t)g->n);
    int32_t *queue = (int32_t *)malloc((size_t)g->n * sizeof(int32_t));
    if (!queue) return -1;
    int32_t qh = 0, qt = 0;
    for (int32_t i = 0; i < g->n; i++)
        if (N[i].tr_cap < 0) {
            sink_side[i] = 1;
            queue[qt++] = i;
        }
    while (qh < qt) {
        const int32_t v = queue[qh++];
        for (int32_t a = N[v].first; a >= 0; a = A[a].next) {
            const int32_t w = A[a].head;                           /* residual w -> v is the reverse arc's */
            if (!sink_side[w] && A[a ^ 1].r_cap > 0) {
                sink_side[w] = 1;
                queue[qt++] = w;
            }
        }
    }
    free(queue);
    return qt;
}

/* ---------------------------------------------------------------- selftest */

typedef struct {
    int n, m;
    int u[64], v[64];
    double c[64], rc[64], cs[16], ct[16];
} TestGraph;

static double cut_value(const TestGraph *t, unsigned src_mask)
{
    double c = 0;
    for (int i = 0; i < t->n; i++) {
        const int in_s = (src_mask >> i) & 1;
        if (in_s) c += t->ct[i];
        else c += t->cs[i];
    }
    for (int e = 0; e < t->m; e++) {
        const int su = (src_mask >> t->u[e]) & 1, sv = (src_mask >> t->v[e]) & 1;
        if (su && !sv) c += t->c[e];
        if (sv && !su) c += t->rc[e];
    }
    return c;
}

/* An independent max flow (shortest augmenting paths on a dense matrix with terminals as nodes n, n+1), its residual
 * sink set, for the comparison. */
static double ek_flow(const TestGraph *t, uint8_t *sink_side)
{
    const int n = t->n + 2, S = t->n, T = t->n + 1;
    double cap[18][18];
    memset(cap, 0, sizeof cap);
    for (int i = 0; i < t->n; i++) {
        cap[S][i] += t->cs[i];
        cap[i][T] += t->ct[i];
    }
    for (int e = 0; e < t->m; e++) {
        cap[t->u[e]][t->v[e]] += t->c[e];
        cap[t->v[e]][t->u[e]] += t->rc[e];
    }
    double flow = 0;
    for (;;) {
        int prev[18], q[18], qh = 0, qt = 0;
        for (int i = 0; i < n; i++) prev[i] = -1;
        prev[S] = S;
        q[qt++] = S;
        while (qh < qt && prev[T] < 0) {
            const int x = q[qh++];
            for (int y = 0; y < n; y++)
                if (prev[y] < 0 && cap[x][y] > 0) {
                    prev[y] = x;
                    q[qt++] = y;
                }
        }
        if (prev[T] < 0) break;
        double b = INFINITY;
        for (int y = T; y != S; y = prev[y])
            if (cap[prev[y]][y] < b) b = cap[prev[y]][y];
        for (int y = T; y != S; y = prev[y]) {
            cap[prev[y]][y] -= b;
            cap[y][prev[y]] += b;
        }
        flow += b;
    }
    uint8_t reach[18];
    memset(reach, 0, sizeof reach);
    reach[T] = 1;
    for (int changed = 1; changed;) {
        changed = 0;
        for (int x = 0; x < n; x++)
            if (!reach[x])
                for (int y = 0; y < n; y++)
                    if (reach[y] && cap[x][y] > 0) {
                        reach[x] = 1;
                        changed = 1;
                        break;
                    }
    }
    for (int i = 0; i < t->n; i++) sink_side[i] = reach[i];
    return flow;
}

static uint32_t lcg(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

int BKFlow_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    /* 1. a hand-built cut: s->a 3, s->b 2, a->b 1, a->t 2, b->t 3 => flow 5 */
    {
        BKFlow_T g = BKFlow_new(arena, 2, 1);
        BKFlow_add_tedge(g, 0, 3, 2);
        BKFlow_add_tedge(g, 1, 2, 3);
        BKFlow_add_edge(g, 0, 1, 1, 0);
        const double f = BKFlow_maxflow(g);
        if (fabs(f - 5.0) > 1e-12) {
            fprintf(stderr, "bkflow: hand cut flow %g, want 5\n", f);
            fails++;
        }
    }
    /* 2. random graphs (capacities in 1/8 steps: exact in double): value = brute-force min cut; residual sink set =
     *    the augmenting-path flow's; and that set is itself a minimum cut */
    uint32_t seed = 12345u;
    for (int trial = 0; trial < 400; trial++) {
        TestGraph t;
        memset(&t, 0, sizeof t);
        t.n = 2 + (int)(lcg(&seed) % 11);
        t.m = (int)(lcg(&seed) % (unsigned)(3 * t.n + 1));
        for (int i = 0; i < t.n; i++) {
            t.cs[i] = (lcg(&seed) % 3 == 0) ? (double)(lcg(&seed) % 40) / 8.0 : 0.0;
            t.ct[i] = (lcg(&seed) % 3 == 0) ? (double)(lcg(&seed) % 40) / 8.0 : 0.0;
        }
        int m = 0;
        for (int e = 0; e < t.m; e++) {
            const int u = (int)(lcg(&seed) % (unsigned)t.n), v = (int)(lcg(&seed) % (unsigned)t.n);
            if (u == v) continue;
            t.u[m] = u;
            t.v[m] = v;
            t.c[m] = (double)(lcg(&seed) % 40) / 8.0;
            t.rc[m] = (lcg(&seed) % 2) ? (double)(lcg(&seed) % 40) / 8.0 : 0.0;
            m++;
        }
        t.m = m;
        Arena_Mark mk = Arena_save(arena);
        BKFlow_T g = BKFlow_new(arena, t.n, (size_t)t.m);
        for (int i = 0; i < t.n; i++) BKFlow_add_tedge(g, i, t.cs[i], t.ct[i]);
        for (int e = 0; e < t.m; e++) BKFlow_add_edge(g, t.u[e], t.v[e], t.c[e], t.rc[e]);
        const double f = BKFlow_maxflow(g);
        double best = INFINITY;
        for (unsigned mask = 0; mask < (1u << t.n); mask++) {
            const double c = cut_value(&t, mask);
            if (c < best) best = c;
        }
        uint8_t side[16], ek_side[16];
        BKFlow_sink_side(g, side);
        const double fe = ek_flow(&t, ek_side);
        unsigned src = 0;
        for (int i = 0; i < t.n; i++) src |= side[i] ? 0u : (1u << i);
        const int same_side = memcmp(side, ek_side, (size_t)t.n) == 0;
        if (fabs(f - best) > 1e-9 || fabs(fe - best) > 1e-9 || !same_side || fabs(cut_value(&t, src) - best) > 1e-9) {
            if (fails < 5)
                fprintf(stderr, "bkflow: random graph %d (n %d, m %d): flow %g, brute %g, ek %g, same sink set %d\n",
                        trial, t.n, t.m, f, best, fe, same_side);
            fails++;
        }
        Arena_restore(arena, mk);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "  bkflow selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}
