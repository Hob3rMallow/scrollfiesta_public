/* dc_match.c -- see dc_match.h. */
#include "dc_match.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/pipeline_constants.h"

float DcMatch_edge_score(const DcPort *p, const DcPort *q)
{
    float tang = -(p->t[0] * q->t[0] + p->t[1] * q->t[1] + p->t[2] * q->t[2]);          /* outward tangents oppose across a region */
    float nrm = fabsf(p->n[0] * q->n[0] + p->n[1] * q->n[1] + p->n[2] * q->n[2]);
    float ds = (p->s - q->s) / (float)DC_SCORE_OFFSET_SIGMA_VOX;
    float off = expf(-ds * ds);
    float th = (p->thick + q->thick) > 0.0f ? 1.0f - fabsf(p->thick - q->thick) / (p->thick + q->thick) : 0.0f;
    return (float)DC_SCORE_W_TANGENT * tang + (float)DC_SCORE_W_NORMAL * nrm + (float)DC_SCORE_W_OFFSET * off + (float)DC_SCORE_W_THICK * th;
}

/* p, q: port indices local to the region (what DcMatching stores); ip, iq: their places among the decidable ports
 * (0 .. n_dec - 1), which index the small used/matched arrays -- indexing those by p, q overran them on the 10^3 box
 * (a region's valid ports can sit past index DC_REGION_MAX_PORTS; job 28861, 0xC0000409, 2026-11-02) */
typedef struct { int16_t p, q; int8_t ip, iq; float score; } Edge;

/* two pairs cross when, on a side they share, their ranks are ordered differently than on the other shared side */
static int crosses(const DcPort *ports, const Edge *e, const Edge *g)
{
    const DcPort *a = &ports[e->p], *b = &ports[e->q], *c = &ports[g->p], *d = &ports[g->q];
    /* orient g so that its ports are compared side by side with e */
    const DcPort *c1 = c, *d1 = d;
    if (c->side != a->side) { c1 = d; d1 = c; }
    if (c1->side != a->side || d1->side != b->side) return 0;       /* fewer than two shared sides: no order constraint */
    int o1 = a->rank < c1->rank ? -1 : (a->rank > c1->rank ? 1 : 0);
    int o2 = b->rank < d1->rank ? -1 : (b->rank > d1->rank ? 1 : 0);
    return o1 != 0 && o2 != 0 && o1 != o2;
}

typedef struct {
    const DcPort *ports; const Edge *edges; int n_edges; int capacity;
    int8_t used[DC_REGION_MAX_PORTS + 1];
    Edge chosen[DC_MATCH_MAX_PAIRS]; int n_chosen;
    DcMatching *out; int n_out, cap_out; int overflow;
} Enum;

static void emit(Enum *E)
{
    if (E->n_out >= E->cap_out) { E->overflow = 1; return; }
    DcMatching *m = &E->out[E->n_out++];
    memset(m, 0, sizeof *m);
    m->n_pairs = (int8_t)E->n_chosen;
    for (int k = 0; k < E->n_chosen; k++) { m->pair[k][0] = E->chosen[k].p; m->pair[k][1] = E->chosen[k].q; }
}

static void enumerate(Enum *E, int from)
{
    if (E->overflow) return;
    emit(E);                                   /* the current set is a matching (the empty one first) */
    if (E->n_chosen >= E->capacity) return;
    for (int i = from; i < E->n_edges && !E->overflow; i++) {
        const Edge *e = &E->edges[i];
        if (E->used[e->ip] || E->used[e->iq]) continue;
        int ok = 1;
        for (int k = 0; k < E->n_chosen && ok; k++) if (crosses(E->ports, e, &E->chosen[k])) ok = 0;
        if (!ok) continue;
        E->used[e->ip] = E->used[e->iq] = 1; E->chosen[E->n_chosen++] = *e;
        enumerate(E, i + 1);
        E->n_chosen--; E->used[e->ip] = E->used[e->iq] = 0;
    }
}

static int edge_cmp(const void *x, const void *y) { float a = ((const Edge *)x)->score, b = ((const Edge *)y)->score; return a > b ? -1 : (a < b); }

static float local_score(const DcPort *ports, int n_dec, const int16_t *dec, const DcMatching *m, const Edge *edges, int n_edges)
{
    float s = 0.0f;
    int8_t matched[DC_REGION_MAX_PORTS + 1]; memset(matched, 0, sizeof matched);     /* by place among the decidable ports */
    for (int k = 0; k < m->n_pairs; k++) {
        for (int i = 0; i < n_dec; i++) if (dec[i] == m->pair[k][0] || dec[i] == m->pair[k][1]) matched[i] = 1;
        for (int e = 0; e < n_edges; e++) if (edges[e].p == m->pair[k][0] && edges[e].q == m->pair[k][1]) { s += edges[e].score; break; }
    }
    for (int i = 0; i < n_dec; i++) if (!matched[i] && !ports[dec[i]].cut_by_unknown) s -= (float)DC_END_PENALTY;
    return s;
}

int DcMatch_run(Arena_T arena, DcTangle *tg, DcMatch *out)
{
    assert(arena && tg && out);
    memset(out, 0, sizeof *out);
    size_t cap = 1024, n = 0;
    DcMatching *pool = (DcMatching *)ARENA_ALLOC(arena, cap * sizeof *pool);
    DcMatching local[DC_REGION_MAX_MATCHINGS + 2];
    for (int32_t r = 0; r < tg->n_regions; r++) {
        DcRegion *R = &tg->regions[r];
        const DcPort *ports = tg->ports + R->port0;
        int16_t dec[DC_REGION_MAX_PORTS + 1]; int n_dec = 0, too_many = 0;
        for (int k = 0; k < R->n_ports; k++) {
            if (!ports[k].valid || ports[k].side < 0) continue;
            if (n_dec >= DC_REGION_MAX_PORTS) { too_many = 1; break; }
            dec[n_dec++] = (int16_t)k;
        }
        R->cand0 = (int32_t)n; R->n_cand = 0; R->greedy = 0; R->chosen = 0; R->too_complex = (uint8_t)too_many;
        /* edges between decidable ports of different sides */
        Edge edges[DC_REGION_MAX_PORTS * DC_REGION_MAX_PORTS]; int n_edges = 0;
        for (int i = 0; i < n_dec; i++) for (int j = i + 1; j < n_dec; j++) {
            const DcPort *p = &ports[dec[i]], *q = &ports[dec[j]];
            if (p->side == q->side) continue;
            float sc = DcMatch_edge_score(p, q);
            if (sc < (float)DC_SCORE_MIN) continue;
            edges[n_edges].p = dec[i]; edges[n_edges].q = dec[j]; edges[n_edges].ip = (int8_t)i; edges[n_edges].iq = (int8_t)j;
            edges[n_edges].score = sc; n_edges++;
        }
        qsort(edges, (size_t)n_edges, sizeof *edges, edge_cmp);
        Enum E; memset(&E, 0, sizeof E);
        E.ports = ports; E.edges = edges; E.n_edges = n_edges; E.capacity = R->capacity; E.out = local; E.cap_out = DC_REGION_MAX_MATCHINGS;
        if (!too_many) enumerate(&E, 0);
        int n_loc = E.n_out;
        if (too_many || E.overflow) {
            /* the empty matching and the greedy one (best edges first, compatible) */
            R->too_complex = 1;
            memset(&local[0], 0, sizeof local[0]);
            DcMatching g; memset(&g, 0, sizeof g);
            int8_t used[DC_REGION_MAX_PORTS + 1]; memset(used, 0, sizeof used);
            Edge ch[DC_MATCH_MAX_PAIRS]; int nc = 0;
            for (int e = 0; e < n_edges && nc < R->capacity; e++) {
                if (used[edges[e].ip] || used[edges[e].iq]) continue;
                int ok = 1;
                for (int k = 0; k < nc && ok; k++) if (crosses(ports, &edges[e], &ch[k])) ok = 0;
                if (!ok) continue;
                used[edges[e].ip] = used[edges[e].iq] = 1; ch[nc++] = edges[e];
                g.pair[g.n_pairs][0] = edges[e].p; g.pair[g.n_pairs][1] = edges[e].q; g.n_pairs++;
            }
            local[1] = g; n_loc = g.n_pairs ? 2 : 1;
        }
        if (n_dec > 0) out->n_decidable++;
        if (R->too_complex) out->n_too_complex++;
        if (n + (size_t)n_loc > cap) {
            while (n + (size_t)n_loc > cap) cap *= 2;
            DcMatching *g = (DcMatching *)ARENA_ALLOC(arena, cap * sizeof *g);
            memcpy(g, pool, n * sizeof *g); pool = g;
        }
        float best = -1e30f; int best_i = 0;
        for (int i = 0; i < n_loc; i++) {
            local[i].local_score = local_score(ports, n_dec, dec, &local[i], edges, n_edges);
            if (local[i].local_score > best) { best = local[i].local_score; best_i = i; }
            pool[n++] = local[i];
        }
        R->n_cand = n_loc; R->greedy = best_i; R->chosen = best_i;
    }
    out->cand = pool; out->n_cand = (int32_t)n;
    return 0;
}

/* ---------------------------------------------------------------- selftest */

static void port_init(DcPort *p, int seg, int side, int rank, float s, float tz, float nx)
{
    memset(p, 0, sizeof *p);
    p->seg = seg; p->region = 1; p->n_contact = 10; p->valid = 1; p->side = (int16_t)side; p->rank = (int16_t)rank; p->s = s;
    p->t[0] = 0.0f; p->t[1] = 0.0f; p->t[2] = tz; p->n[0] = nx; p->n[1] = 0.0f; p->n[2] = 0.0f; p->thick = 4.5f; p->reach = 20.0f; p->gsign = 1;
}

int DcMatch_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    DcTangle tg; memset(&tg, 0, sizeof tg);
    DcRegion R; memset(&R, 0, sizeof R);
    DcPort ports[6];
    tg.regions = &R; tg.n_regions = 1; tg.ports = ports; tg.n_segs = 6;
    DcMatch mt;
    /* (a) 2 + 2 ports, capacity 2: matchings = empty, 4 singles, 1 straight double (the crossed double is excluded) = 6 */
    port_init(&ports[0], 1, 0, 0, 0.0f, -1.0f, 1.0f); port_init(&ports[1], 2, 0, 1, 10.0f, -1.0f, 1.0f);
    port_init(&ports[2], 3, 1, 0, 0.0f, 1.0f, 1.0f);  port_init(&ports[3], 4, 1, 1, 10.0f, 1.0f, 1.0f);
    R.id = 1; R.port0 = 0; R.n_ports = 4; R.n_sides = 2; R.capacity = 2;
    DcMatch_run(arena, &tg, &mt);
    int straight = -1;
    for (int i = 0; i < R.n_cand; i++) {
        const DcMatching *m = &mt.cand[R.cand0 + i];
        if (m->n_pairs == 2) {
            int a = m->pair[0][0], b = m->pair[0][1], c = m->pair[1][0], d = m->pair[1][1];
            int s1 = (a == 0 && b == 2) || (a == 1 && b == 3), s2 = (c == 0 && d == 2) || (c == 1 && d == 3);
            if (s1 && s2) straight = i; else { fails++; fprintf(stderr, "[selftest] dc_match: a crossed double was enumerated\n"); }
        }
    }
    if (R.n_cand != 6 || straight < 0 || R.greedy != straight) { fails++; fprintf(stderr, "[selftest] dc_match: 2+2 gave %d matchings, straight %d, greedy %d\n", R.n_cand, straight, R.greedy); }
    /* (b) capacity 1: empty + 4 singles = 5 */
    R.capacity = 1;
    DcMatch_run(arena, &tg, &mt);
    if (R.n_cand != 5) { fails++; fprintf(stderr, "[selftest] dc_match: capacity 1 gave %d matchings\n", R.n_cand); }
    /* (c) 3 + 3, capacity 3: sum_k C(3,k)^2 k! restricted to monotone = C(6,3) = 20 */
    port_init(&ports[0], 1, 0, 0, 0.0f, -1.0f, 1.0f); port_init(&ports[1], 2, 0, 1, 10.0f, -1.0f, 1.0f); port_init(&ports[2], 3, 0, 2, 20.0f, -1.0f, 1.0f);
    port_init(&ports[3], 4, 1, 0, 0.0f, 1.0f, 1.0f);  port_init(&ports[4], 5, 1, 1, 10.0f, 1.0f, 1.0f);  port_init(&ports[5], 6, 1, 2, 20.0f, 1.0f, 1.0f);
    R.n_ports = 6; R.capacity = 3;
    DcMatch_run(arena, &tg, &mt);
    if (R.n_cand != 20) { fails++; fprintf(stderr, "[selftest] dc_match: 3+3 gave %d matchings (want 20)\n", R.n_cand); }
    /* (d) one side only: the empty matching alone */
    for (int i = 0; i < 6; i++) ports[i].side = 0;
    DcMatch_run(arena, &tg, &mt);
    if (R.n_cand != 1 || mt.cand[R.cand0].n_pairs != 0) { fails++; fprintf(stderr, "[selftest] dc_match: one side gave %d matchings\n", R.n_cand); }
    /* (e) the 10^3 crash (job 28861): 200 ports, the four valid ones at local indices 140, 150, 160, 199 (behind invalid
     *     branches) -- the same 2 + 2 answer as (a), and the pairs carry the true local indices */
    {
        DcPort *many = (DcPort *)ARENA_CALLOC(arena, 200, sizeof(DcPort));
        for (int i = 0; i < 200; i++) { port_init(&many[i], 7, 0, 0, 0.0f, -1.0f, 1.0f); many[i].valid = 0; }
        port_init(&many[140], 1, 0, 0, 0.0f, -1.0f, 1.0f); port_init(&many[150], 2, 0, 1, 10.0f, -1.0f, 1.0f);
        port_init(&many[160], 3, 1, 0, 0.0f, 1.0f, 1.0f);  port_init(&many[199], 4, 1, 1, 10.0f, 1.0f, 1.0f);
        tg.ports = many; R.port0 = 0; R.n_ports = 200; R.capacity = 2;
        DcMatch_run(arena, &tg, &mt);
        const DcMatching *g = &mt.cand[R.cand0 + R.greedy];
        int straight = g->n_pairs == 2 && ((g->pair[0][0] == 140 && g->pair[0][1] == 160) || (g->pair[0][0] == 150 && g->pair[0][1] == 199)) &&
                       ((g->pair[1][0] == 140 && g->pair[1][1] == 160) || (g->pair[1][0] == 150 && g->pair[1][1] == 199));
        if (R.n_cand != 6 || !straight) { fails++; fprintf(stderr, "[selftest] dc_match: ports past index 127: %d matchings, greedy straight %d\n", R.n_cand, straight); }
        tg.ports = ports;
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[selftest] dc_match (2+2 counts and crossing, capacity, 3+3 = 20, one side, valid ports past index 127) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
