/* dc_solve.c -- see dc_solve.h. The evidence graph's nodes are the PATCHES of dc_stack (0-based). */
#include "dc_solve.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/pipeline_constants.h"

/* ---------------------------------------------------------------- the working state */

typedef struct {
    DcTangle *tg; const DcStack *st; const DcMatch *mt;
    int32_t n_nodes, n_regions;
    /* patch -> its valid ports (global port indices) */
    int32_t *inc_off, *inc;
    int32_t *chosen;            /* per region: candidate index within the region */
    int32_t *vcache;            /* per region: violations under the current state */
    /* walk scratch over patches */
    int32_t *stamp, *queue; int8_t *sigma; int16_t *phi; float *len; uint8_t *conflicted; uint8_t *seed_of;
    int32_t cur_stamp;
    /* neighbourhoods: regions whose walks touch each other */
    int32_t *nbr_off, *nbr;
    /* the region whose candidate is being tried, and that candidate */
    int32_t try_region, try_cand;
    /* conflict classes of the last walk */
    int32_t c_sign, c_1, c_2;
    int32_t evidence_pair;
    uint64_t rng;
} Solver;

static uint32_t rnd(Solver *S) { S->rng ^= S->rng << 13; S->rng ^= S->rng >> 7; S->rng ^= S->rng << 17; return (uint32_t)(S->rng >> 11); }
static double rnd01(Solver *S) { return (rnd(S) & 0xffffff) / 16777216.0; }

static const DcMatching *cand_of(const Solver *S, int32_t r, int32_t c)
{
    const DcRegion *R = &S->tg->regions[r];
    return &S->mt->cand[R->cand0 + c];
}

/* the matching currently in force for region r (the trial one for the region under test) */
static const DcMatching *active(const Solver *S, int32_t r)
{
    int32_t c = (r == S->try_region) ? S->try_cand : S->chosen[r];
    return cand_of(S, r, c);
}

/* the partner of port `gp` (global index) in its region's active matching, or -1 */
static int32_t partner(const Solver *S, int32_t gp)
{
    const DcPort *p = &S->tg->ports[gp];
    const DcRegion *R = &S->tg->regions[p->region - 1];
    const DcMatching *m = active(S, p->region - 1);
    int local = (int)(gp - R->port0);
    for (int k = 0; k < m->n_pairs; k++) {
        if (m->pair[k][0] == local) return R->port0 + m->pair[k][1];
        if (m->pair[k][1] == local) return R->port0 + m->pair[k][0];
    }
    return -1;
}

static inline float dist3(const float *a, const float *b)
{
    float dz = a[0] - b[0], dy = a[1] - b[1], dx = a[2] - b[2];
    return sqrtf(dz * dz + dy * dy + dx * dx);
}

/* arrive at node v with (sg, ph, ln) from seed `seed` (0 = the pair's first port, 1 = its second); returns 1 on a
 * new conflict at v. Only a disagreement between the two SEEDS counts: a disagreement between two paths from the
 * same seed is a flaw of the graph that no pairing can mend, and it must not bias the choice toward ending. */
static int arrive(Solver *S, int32_t v, int sg, int ph, float ln, size_t *tail, int32_t via_pair, int seed)
{
    if (S->stamp[v] == S->cur_stamp) {
        if ((S->sigma[v] != sg || S->phi[v] != ph) && S->seed_of[v] != (uint8_t)seed) {
            if (!S->conflicted[v]) {
                S->conflicted[v] = 1;
                int d = abs(S->phi[v] - ph);
                if (S->sigma[v] != sg && d == 0) S->c_sign++; else if (d == 1) S->c_1++; else S->c_2++;
                if (S->evidence_pair < 0 && via_pair >= 0) S->evidence_pair = via_pair;
                return 1;
            }
        }
        return 0;
    }
    S->stamp[v] = S->cur_stamp; S->sigma[v] = (int8_t)sg; S->phi[v] = (int16_t)ph; S->len[v] = ln; S->conflicted[v] = 0; S->seed_of[v] = (uint8_t)seed;
    if (ln <= (float)DC_EVIDENCE_REACH_VOX) S->queue[(*tail)++] = v;
    return 0;
}

/* one bounded walk seeded by a pair of ports (global indices); returns the conflicts; records touched regions */
static int walk_pair(Solver *S, int32_t gp, int32_t gq, int32_t *touched, int32_t *n_touched, int32_t cap_touched)
{
    const DcPort *p = &S->tg->ports[gp], *q = &S->tg->ports[gq];
    int32_t np = S->st->port_patch[gp], nq = S->st->port_patch[gq];
    if (np < 0 || nq < 0) return 0;
    S->cur_stamp++;
    if (S->cur_stamp == 0x7fffffff) { memset(S->stamp, 0, ((size_t)S->n_nodes + 1) * sizeof *S->stamp); S->cur_stamp = 1; }
    size_t head = 0, tail = 0;
    int conflicts = 0;
    conflicts += arrive(S, np, p->gsign, 0, 0.0f, &tail, -1, 0);
    conflicts += arrive(S, nq, q->gsign, 0, 0.0f, &tail, -1, 1);
    while (head < tail) {
        int32_t u = S->queue[head++];
        int su = S->sigma[u], pu = S->phi[u], seed = S->seed_of[u]; float lu = S->len[u];
        const DcPatch *U = &S->st->patches[u];
        /* intra edges: the sheet continues into the neighbouring patches of the same segment */
        for (int32_t e = S->st->intra_off[u]; e < S->st->intra_off[u + 1]; e++) {
            int32_t v = S->st->intra_adj[e];
            conflicts += arrive(S, v, su, pu, lu + dist3(U->c, S->st->patches[v].c), &tail, -1, seed);
        }
        /* stack edges */
        for (int32_t e = S->st->adj_off[u]; e < S->st->adj_off[u + 1]; e++) {
            const DcStackPair *P = &S->st->pairs[S->st->adj[e]];
            if (!P->hard) continue;
            int32_t v = (P->a == u) ? P->b : P->a;
            int rho, k; DcStack_label(P, u, &rho, &k);
            conflicts += arrive(S, v, su * rho, pu + su * k, lu + P->d_median, &tail, S->st->adj[e], seed);
        }
        /* match edges through the regions this patch has ports in */
        for (int32_t e = S->inc_off[u]; e < S->inc_off[u + 1]; e++) {
            int32_t g = S->inc[e];
            const DcPort *a = &S->tg->ports[g];
            if (*n_touched < cap_touched) {
                int seen = 0;
                for (int32_t t = 0; t < *n_touched && !seen; t++) seen = touched[t] == a->region - 1;
                if (!seen) touched[(*n_touched)++] = a->region - 1;
            }
            int32_t gb = partner(S, g);
            if (gb < 0) continue;
            int32_t nb = S->st->port_patch[gb];
            if (nb < 0) continue;
            const DcPort *b = &S->tg->ports[gb];
            int rho = a->gsign * b->gsign;
            conflicts += arrive(S, nb, su * rho, pu, lu + dist3(a->c, b->c), &tail, -1, seed);
        }
    }
    return conflicts;
}

/* violations of region r under candidate c (with every other region as it stands) */
static int32_t violations(Solver *S, int32_t r, int32_t c, int32_t *touched, int32_t *n_touched, int32_t cap_touched)
{
    const DcRegion *R = &S->tg->regions[r];
    const DcMatching *m = cand_of(S, r, c);
    S->try_region = r; S->try_cand = c;
    S->c_sign = S->c_1 = S->c_2 = 0; S->evidence_pair = -1;
    int32_t v = 0;
    for (int k = 0; k < m->n_pairs; k++) v += walk_pair(S, R->port0 + m->pair[k][0], R->port0 + m->pair[k][1], touched, n_touched, cap_touched);
    S->try_region = -1;
    return v;
}

static float local_of(const Solver *S, int32_t r, int32_t c) { return cand_of(S, r, c)->local_score; }

/* J contribution of the regions in list (locals + penalties), evaluating their violations now */
static double score_set(Solver *S, const int32_t *list, int32_t n, int32_t *touched)
{
    double J = 0.0;
    for (int32_t i = 0; i < n; i++) {
        int32_t r = list[i], dummy_n = 0;
        S->vcache[r] = violations(S, r, S->chosen[r], touched, &dummy_n, 0);
        J += local_of(S, r, S->chosen[r]) - DC_VIOLATION_PENALTY * S->vcache[r];
    }
    return J;
}

/* ---------------------------------------------------------------- run */

int DcSolve_run(Arena_T arena, DcTangle *tg, const DcStack *st, const DcMatch *mt, DcSolve *out)
{
    assert(arena && tg && st && mt && out);
    memset(out, 0, sizeof *out);
    Solver S; memset(&S, 0, sizeof S);
    S.tg = tg; S.st = st; S.mt = mt; S.n_nodes = st->n_patches; S.n_regions = tg->n_regions; S.try_region = -1;
    S.rng = DC_SEED ^ 0x9E3779B97F4A7C15ULL;
    size_t nn = (size_t)S.n_nodes + 2;
    S.inc_off = (int32_t *)ARENA_CALLOC(arena, nn, sizeof(int32_t));
    for (int32_t g = 0; g < tg->n_ports; g++) if (tg->ports[g].valid && st->port_patch[g] >= 0) S.inc_off[st->port_patch[g] + 1]++;
    for (size_t s = 1; s < nn; s++) S.inc_off[s] += S.inc_off[s - 1];
    S.inc = (int32_t *)ARENA_ALLOC(arena, (size_t)(tg->n_ports + 1) * sizeof(int32_t));
    {
        int32_t *fill = (int32_t *)ARENA_CALLOC(arena, nn, sizeof(int32_t));
        for (int32_t g = 0; g < tg->n_ports; g++) if (tg->ports[g].valid && st->port_patch[g] >= 0) { int32_t s = st->port_patch[g]; S.inc[S.inc_off[s] + fill[s]++] = g; }
    }
    S.chosen = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 1, sizeof(int32_t));
    S.vcache = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 1, sizeof(int32_t));
    S.stamp = (int32_t *)ARENA_CALLOC(arena, nn, sizeof(int32_t));
    S.queue = (int32_t *)ARENA_ALLOC(arena, nn * sizeof(int32_t));
    S.sigma = (int8_t *)ARENA_CALLOC(arena, nn, 1);
    S.phi = (int16_t *)ARENA_CALLOC(arena, nn, sizeof(int16_t));
    S.len = (float *)ARENA_CALLOC(arena, nn, sizeof(float));
    S.conflicted = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    S.seed_of = (uint8_t *)ARENA_CALLOC(arena, nn, 1);
    out->evidence_pair = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions ? S.n_regions : 1) * sizeof(int32_t));
    for (int32_t r = 0; r < S.n_regions; r++) out->evidence_pair[r] = -1;

    /* 1. greedy */
    for (int32_t r = 0; r < S.n_regions; r++) S.chosen[r] = tg->regions[r].greedy;
    /* neighbourhoods from the greedy state's walks */
    const int32_t CAPT = 256;
    int32_t *touched = (int32_t *)ARENA_ALLOC(arena, (size_t)CAPT * sizeof(int32_t));
    int32_t *nbr_cnt = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 2, sizeof(int32_t));
    size_t n_edges = 0, cap_edges = 4096;
    int32_t *edges = (int32_t *)ARENA_ALLOC(arena, cap_edges * 2 * sizeof(int32_t));
    for (int32_t r = 0; r < S.n_regions; r++) {
        int32_t nt = 0;
        S.vcache[r] = violations(&S, r, S.chosen[r], touched, &nt, CAPT);
        out->v_greedy_total += S.vcache[r];
        for (int32_t t = 0; t < nt; t++) {
            if (touched[t] == r) continue;
            if (n_edges == cap_edges) { int32_t *g = (int32_t *)ARENA_ALLOC(arena, cap_edges * 4 * sizeof(int32_t)); memcpy(g, edges, n_edges * 2 * sizeof(int32_t)); edges = g; cap_edges *= 2; }
            edges[2 * n_edges] = r; edges[2 * n_edges + 1] = touched[t]; n_edges++;
            nbr_cnt[r + 1]++; nbr_cnt[touched[t] + 1]++;
        }
    }
    S.nbr_off = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 2, sizeof(int32_t));
    for (int32_t r = 0; r <= S.n_regions; r++) S.nbr_off[r + 1] = S.nbr_off[r] + nbr_cnt[r + 1];
    S.nbr = (int32_t *)ARENA_ALLOC(arena, (size_t)(2 * n_edges + 1) * sizeof(int32_t));
    {
        int32_t *fill = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 2, sizeof(int32_t));
        for (size_t e = 0; e < n_edges; e++) {
            int32_t a = edges[2 * e], b = edges[2 * e + 1];
            S.nbr[S.nbr_off[a] + fill[a]++] = b; S.nbr[S.nbr_off[b] + fill[b]++] = a;
        }
    }
    /* the set a move at r re-evaluates: r and its neighbours */
    int32_t *set = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
    int32_t *mark = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 1, sizeof(int32_t));
    int32_t mark_stamp = 0;
#define EVAL_SET(r, nset) do { nset = 0; mark_stamp++; set[nset++] = (r); mark[r] = mark_stamp; \
        for (int32_t e_ = S.nbr_off[r]; e_ < S.nbr_off[(r) + 1]; e_++) { int32_t q_ = S.nbr[e_]; if (mark[q_] != mark_stamp) { mark[q_] = mark_stamp; set[nset++] = q_; } } } while (0)

    /* 2. exact clusters: regions whose ports share a patch, product of candidates <= DC_EXACT_MAX_STATES */
    {
        int32_t *root = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        for (int32_t r = 0; r < S.n_regions; r++) root[r] = r;
        for (int32_t s = 0; s < S.n_nodes; s++) {
            for (int32_t e = S.inc_off[s]; e + 1 < S.inc_off[s + 1]; e++) {
                int32_t a = tg->ports[S.inc[e]].region - 1, b = tg->ports[S.inc[e + 1]].region - 1;
                int32_t ra = a, rb = b;
                while (root[ra] != ra) ra = root[ra] = root[root[ra]];
                while (root[rb] != rb) rb = root[rb] = root[root[rb]];
                if (ra != rb) root[ra] = rb;
            }
        }
        int32_t *order = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        int32_t *cnt = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 2, sizeof(int32_t));
        for (int32_t r = 0; r < S.n_regions; r++) { int32_t x = r; while (root[x] != x) x = root[x]; root[r] = x; cnt[x + 1]++; }
        for (int32_t r = 0; r < S.n_regions; r++) cnt[r + 1] += cnt[r];
        int32_t *fill = (int32_t *)ARENA_CALLOC(arena, (size_t)S.n_regions + 2, sizeof(int32_t));
        for (int32_t r = 0; r < S.n_regions; r++) order[cnt[root[r]] + fill[root[r]]++] = r;
        int32_t *members = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        int32_t *eval = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        for (int32_t x = 0; x < S.n_regions; x++) {
            int32_t m0 = cnt[x], m1 = cnt[x + 1], nm = m1 - m0;
            if (nm == 0 || nm > 64) continue;
            double states = 1.0; int any = 0;
            for (int32_t i = m0; i < m1; i++) { members[i - m0] = order[i]; states *= tg->regions[order[i]].n_cand; if (tg->regions[order[i]].n_cand > 1) any = 1; }
            if (!any || states > (double)DC_EXACT_MAX_STATES) continue;
            int32_t ne = 0; mark_stamp++;
            for (int32_t i = 0; i < nm; i++) {
                int32_t r = members[i];
                if (mark[r] != mark_stamp) { mark[r] = mark_stamp; eval[ne++] = r; }
                for (int32_t e = S.nbr_off[r]; e < S.nbr_off[r + 1]; e++) { int32_t q = S.nbr[e]; if (mark[q] != mark_stamp) { mark[q] = mark_stamp; eval[ne++] = q; } }
            }
            int32_t best_state[64], cur[64]; double best = -1e300;
            for (int32_t i = 0; i < nm; i++) cur[i] = 0;
            for (;;) {
                for (int32_t i = 0; i < nm; i++) S.chosen[members[i]] = cur[i];
                double J = score_set(&S, eval, ne, touched);
                if (J > best + 1e-9) { best = J; memcpy(best_state, cur, (size_t)nm * sizeof(int32_t)); }
                int32_t i = 0;
                while (i < nm) { if (++cur[i] < tg->regions[members[i]].n_cand) break; cur[i] = 0; i++; }
                if (i == nm) break;
            }
            for (int32_t i = 0; i < nm; i++) S.chosen[members[i]] = best_state[i];
            score_set(&S, eval, ne, touched);
            out->n_exact_clusters++;
        }
    }
    /* 3. annealing over regions with alternatives */
    {
        int32_t n_free = 0;
        int32_t *freelist = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        for (int32_t r = 0; r < S.n_regions; r++) if (tg->regions[r].n_cand > 1) freelist[n_free++] = r;
        out->n_annealed = n_free;
        int32_t *best_chosen = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        double J = 0.0;
        for (int32_t r = 0; r < S.n_regions; r++) J += local_of(&S, r, S.chosen[r]) - DC_VIOLATION_PENALTY * S.vcache[r];
        double bestJ = J; memcpy(best_chosen, S.chosen, (size_t)S.n_regions * sizeof(int32_t));
        int32_t *saved_v = (int32_t *)ARENA_ALLOC(arena, (size_t)(S.n_regions + 1) * sizeof(int32_t));
        if (n_free) for (int restart = 0; restart < DC_SLS_RESTARTS; restart++) {
            S.rng = (DC_SEED ^ 0x9E3779B97F4A7C15ULL) + (uint64_t)restart * 0x2545F4914F6CDD1DULL;
            long moves = (long)DC_SLS_MOVES_PER_REGION * n_free;
            for (long mv = 0; mv < moves; mv++) {
                double T = DC_SLS_T0 * pow(DC_SLS_T1 / DC_SLS_T0, (double)mv / (double)(moves > 1 ? moves - 1 : 1));
                int32_t r = freelist[rnd(&S) % (uint32_t)n_free];
                int32_t nc = tg->regions[r].n_cand, old = S.chosen[r];
                int32_t c = (int32_t)(rnd(&S) % (uint32_t)nc);
                if (c == old) continue;
                int32_t nset; EVAL_SET(r, nset);
                double before = 0.0;
                for (int32_t i = 0; i < nset; i++) { saved_v[set[i]] = S.vcache[set[i]]; before += local_of(&S, set[i], S.chosen[set[i]]) - DC_VIOLATION_PENALTY * S.vcache[set[i]]; }
                S.chosen[r] = c;
                double after = score_set(&S, set, nset, touched);
                double dJ = after - before;
                if (dJ >= 0.0 || rnd01(&S) < exp(dJ / (T > 1e-12 ? T : 1e-12))) {
                    J += dJ;
                    if (J > bestJ + 1e-9) { bestJ = J; memcpy(best_chosen, S.chosen, (size_t)S.n_regions * sizeof(int32_t)); }
                } else {
                    S.chosen[r] = old;
                    for (int32_t i = 0; i < nset; i++) S.vcache[set[i]] = saved_v[set[i]];
                }
            }
            memcpy(S.chosen, best_chosen, (size_t)S.n_regions * sizeof(int32_t));
            for (int32_t r = 0; r < S.n_regions; r++) { int32_t nt = 0; S.vcache[r] = violations(&S, r, S.chosen[r], touched, &nt, 0); }
            J = 0.0;
            for (int32_t r = 0; r < S.n_regions; r++) J += local_of(&S, r, S.chosen[r]) - DC_VIOLATION_PENALTY * S.vcache[r];
            bestJ = J;
        }
        /* 4. polish: first improvement until stable */
        int improved = 1, rounds = 0;
        while (improved && rounds < 20) {
            improved = 0; rounds++;
            for (int32_t fi = 0; fi < n_free; fi++) {
                int32_t r = freelist[fi], nc = tg->regions[r].n_cand, old = S.chosen[r];
                int32_t nset; EVAL_SET(r, nset);
                double before = 0.0;
                for (int32_t i = 0; i < nset; i++) { saved_v[set[i]] = S.vcache[set[i]]; before += local_of(&S, set[i], S.chosen[set[i]]) - DC_VIOLATION_PENALTY * S.vcache[set[i]]; }
                int32_t best_c = old; double best_d = 0.0;
                for (int32_t c = 0; c < nc; c++) {
                    if (c == old) continue;
                    S.chosen[r] = c;
                    double d = score_set(&S, set, nset, touched) - before;
                    if (d > best_d + 1e-9) { best_d = d; best_c = c; }
                }
                S.chosen[r] = best_c;
                if (best_c != old) { improved = 1; out->n_polish_moves++; score_set(&S, set, nset, touched); }
                else for (int32_t i = 0; i < nset; i++) S.vcache[set[i]] = saved_v[set[i]];
            }
        }
    }
    /* 5. records */
    S.try_region = -1;
    out->v_final_total = 0;
    for (int32_t r = 0; r < S.n_regions; r++) {
        DcRegion *R = &tg->regions[r];
        int32_t nt = 0;
        int32_t vc = violations(&S, r, S.chosen[r], touched, &nt, 0);
        out->conflicts_sign += S.c_sign; out->conflicts_1 += S.c_1; out->conflicts_2plus += S.c_2;
        out->v_final_total += vc;
        R->chosen = S.chosen[r]; R->v_chosen = vc;
        R->chosen_score = local_of(&S, r, S.chosen[r]) - (float)DC_VIOLATION_PENALTY * vc;
        int32_t vg = (R->greedy == S.chosen[r]) ? vc : violations(&S, r, R->greedy, touched, &nt, 0);
        if (R->greedy != S.chosen[r]) out->evidence_pair[r] = S.evidence_pair;
        R->v_greedy = vg;
        R->decided_by_evidence = (uint8_t)(R->greedy != S.chosen[r] && vg > vc);
        if (R->decided_by_evidence) out->n_decided_by_evidence++;
        R->runner_up = -1; R->runner_score = -1e30f;
        for (int32_t c = 0; c < R->n_cand; c++) {
            if (c == S.chosen[r]) continue;
            float sc = local_of(&S, r, c) - (float)DC_VIOLATION_PENALTY * violations(&S, r, c, touched, &nt, 0);
            if (sc > R->runner_score) { R->runner_score = sc; R->runner_up = c; }
        }
    }
#undef EVAL_SET
    return 0;
}

/* ---------------------------------------------------------------- selftest: hand-built graphs (one patch per segment) */

typedef struct { DcTangle tg; DcStack st; DcMatch mt; DcRegion regions[4]; DcPort ports[16]; DcSegment segs[16]; DcPatch patches[16];
                 int32_t port_patch[16], intra_off[20]; DcStackPair pairs[16]; int32_t adj_off[20], adj[32]; DcMatching cand[64]; } Fix;

static void fix_init(Fix *F, int n_segs)
{
    memset(F, 0, sizeof *F);
    F->tg.regions = F->regions; F->tg.ports = F->ports; F->tg.segs = F->segs; F->tg.n_segs = n_segs;
    for (int s = 0; s < n_segs; s++) { F->segs[s].id = s + 1; F->patches[s].seg = s + 1; F->patches[s].c[2] = 50.0f; }
    F->st.patches = F->patches; F->st.n_patches = n_segs; F->st.port_patch = F->port_patch;
    F->st.intra_off = F->intra_off;                /* all zero: no intra edges */
    F->st.pairs = F->pairs; F->st.adj_off = F->adj_off; F->st.adj = F->adj;
    F->mt.cand = F->cand;
}

static void fix_port(Fix *F, int gp, int region, int seg, int side, int rank, float s, float tz)
{
    DcPort *p = &F->ports[gp];
    memset(p, 0, sizeof *p);
    p->region = region; p->seg = seg; p->valid = 1; p->side = (int16_t)side; p->rank = (int16_t)rank; p->s = s; p->gsign = 1;
    p->t[2] = tz; p->n[0] = 1.0f; p->thick = 4.5f; p->n_contact = 10; p->reach = 20.0f;
    p->c[2] = tz < 0 ? 40.0f : 60.0f; p->c[0] = s;
    F->port_patch[gp] = seg - 1;
}

static void fix_pair(Fix *F, int i, int a_seg, int b_seg, int k, int rho)
{
    DcStackPair *p = &F->pairs[i];
    memset(p, 0, sizeof *p);
    p->a = a_seg - 1; p->b = b_seg - 1; p->k = (int8_t)k; p->rho = (int8_t)rho; p->hits = 20; p->d_median = 11.0f; p->hard = 1;
    if (i + 1 > F->st.n_pairs) { F->st.n_pairs = i + 1; F->st.n_hard = i + 1; }
}

static void fix_adjacency(Fix *F)
{
    int n = F->st.n_patches;
    memset(F->adj_off, 0, sizeof F->adj_off);
    for (int i = 0; i < F->st.n_pairs; i++) { F->adj_off[F->pairs[i].a + 1]++; F->adj_off[F->pairs[i].b + 1]++; }
    for (int s = 1; s <= n + 1; s++) F->adj_off[s] += F->adj_off[s - 1];
    int fill[20] = {0};
    for (int i = 0; i < F->st.n_pairs; i++) { int a = F->pairs[i].a, b = F->pairs[i].b; F->adj[F->adj_off[a] + fill[a]++] = i; F->adj[F->adj_off[b] + fill[b]++] = i; }
}

int DcSolve_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    Fix *F = (Fix *)ARENA_CALLOC(arena, 1, sizeof *F);
    /* (a) a merge: A_L (seg 1), B_L (2) on the left; A_R (3), B_R (4) on the right; A above B on both sides
     *     (stack pairs 1-2 and 3-4 with k = -1): the straight matching has 0 violations */
    fix_init(F, 4);
    F->regions[0].id = 1; F->regions[0].port0 = 0; F->regions[0].n_ports = 4; F->regions[0].capacity = 2; F->regions[0].n_sides = 2;
    fix_port(F, 0, 1, 1, 0, 1, 10.0f, -1.0f); fix_port(F, 1, 1, 2, 0, 0, 0.0f, -1.0f);
    fix_port(F, 2, 1, 3, 1, 1, 10.0f, 1.0f);  fix_port(F, 3, 1, 4, 1, 0, 0.0f, 1.0f);
    fix_pair(F, 0, 1, 2, -1, 1); fix_pair(F, 1, 3, 4, -1, 1);
    fix_adjacency(F);
    F->tg.n_regions = 1;
    DcMatch_run(arena, &F->tg, &F->mt);
    DcSolve sv;
    DcSolve_run(arena, &F->tg, &F->st, &F->mt, &sv);
    {
        const DcMatching *m = &F->mt.cand[F->regions[0].cand0 + F->regions[0].chosen];
        int straight = m->n_pairs == 2 && ((m->pair[0][0] == 0 && m->pair[0][1] == 2) || (m->pair[0][0] == 1 && m->pair[0][1] == 3)) &&
                       ((m->pair[1][0] == 0 && m->pair[1][1] == 2) || (m->pair[1][0] == 1 && m->pair[1][1] == 3));
        if (!straight || F->regions[0].v_chosen != 0) { fails++; fprintf(stderr, "[selftest] dc_solve: merge: straight %d, violations %d\n", straight, F->regions[0].v_chosen); }
    }
    /* (b) evidence elsewhere: a Y with the stem (seg 1, left) facing arms U (2, upper) and L (3, lower), symmetric
     *     local scores. A slab C (seg 4) lies one layer BELOW the lower arm (pair 3-4, k = -1) and one layer below
     *     the stem (pair 1-4, k = -1): the stem is the LOWER arm's sheet; U lies over L (pair 2-3, k = -1). */
    fix_init(F, 4);
    F->regions[0].id = 1; F->regions[0].port0 = 0; F->regions[0].n_ports = 3; F->regions[0].capacity = 1; F->regions[0].n_sides = 2;
    fix_port(F, 0, 1, 1, 0, 0, 0.0f, -1.0f);
    fix_port(F, 1, 1, 2, 1, 1, 6.0f, 1.0f);
    fix_port(F, 2, 1, 3, 1, 0, -6.0f, 1.0f);
    fix_pair(F, 0, 3, 4, -1, 1); fix_pair(F, 1, 1, 4, -1, 1); fix_pair(F, 2, 2, 3, -1, 1);
    fix_adjacency(F);
    F->tg.n_regions = 1;
    DcMatch_run(arena, &F->tg, &F->mt);
    DcSolve_run(arena, &F->tg, &F->st, &F->mt, &sv);
    {
        const DcRegion *R = &F->regions[0];
        const DcMatching *m = &F->mt.cand[R->cand0 + R->chosen];
        int to_lower = m->n_pairs == 1 && ((m->pair[0][0] == 0 && m->pair[0][1] == 2) || (m->pair[0][0] == 2 && m->pair[0][1] == 0));
        if (!to_lower || R->v_chosen != 0) { fails++; fprintf(stderr, "[selftest] dc_solve: evidence: to lower %d, violations %d (greedy %d chosen %d, v_greedy %d)\n", to_lower, R->v_chosen, R->greedy, R->chosen, R->v_greedy); }
        /* mirrored: C below the UPPER arm and below the stem -> stem = upper */
        fix_pair(F, 0, 2, 4, -1, 1);
        fix_adjacency(F);
        DcMatch_run(arena, &F->tg, &F->mt);
        DcSolve_run(arena, &F->tg, &F->st, &F->mt, &sv);
        m = &F->mt.cand[R->cand0 + R->chosen];
        int to_upper = m->n_pairs == 1 && ((m->pair[0][0] == 0 && m->pair[0][1] == 1) || (m->pair[0][0] == 1 && m->pair[0][1] == 0));
        if (!to_upper || R->v_chosen != 0) { fails++; fprintf(stderr, "[selftest] dc_solve: mirrored evidence: to upper %d, violations %d\n", to_upper, R->v_chosen); }
    }
    /* (c) determinism */
    {
        int32_t c1 = F->regions[0].chosen;
        DcSolve_run(arena, &F->tg, &F->st, &F->mt, &sv);
        if (F->regions[0].chosen != c1) { fails++; fprintf(stderr, "[selftest] dc_solve: not deterministic\n"); }
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[selftest] dc_solve (merge straight, evidence elsewhere both ways, determinism) -> %s\n", fails ? "FAIL" : "ok");
    return fails;
}
