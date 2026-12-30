/* turn_fit.c -- whole turns per body of sheet by exact minimum cuts (see turn_fit.h). */

#include "turn_fit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../common/bkflow.h"

enum { PROGRESS_SECONDS = 5 };

/* n[q] - n[p]; the reference TURN_FIXED stands at 0. */
static int32_t apart(const TurnTie *t, const int32_t *turn) { return turn[t->q] - (t->p < 0 ? 0 : turn[t->p]); }

static double tie_cost(const TurnTie *t, int32_t d)
{
    return d > t->m ? (double)t->up * (double)(d - t->m) : (double)t->down * (double)(t->m - d);
}

/* What a tie costs in the end: weight * log2(1 + turns off). */
static double end_cost(const TurnTie *t, int32_t d)
{
    const int32_t off = d - t->m;
    if (off == 0) return t->at > 0.0f ? (double)t->at : 0.0;
    return (t->at < 0.0f ? -(double)t->at : 0.0) + (double)(off > 0 ? t->up : t->down) * log2(1.0 + (double)abs(off));
}

static double final_cost(const TurnTie *ties, size_t n_ties, const int32_t *turn, size_t *broken)
{
    double sum = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < n_ties; i++)
        if (!TurnTie_holds(&ties[i], turn)) {
            sum += end_cost(&ties[i], apart(&ties[i], turn));
            bad++;
        }
    if (broken) *broken = bad;
    return sum;
}

/* The convex cost of one round: every tie times its trust. */
static double round_cost(const TurnTie *ties, size_t n_ties, const float *trust, const int32_t *turn)
{
    double sum = 0.0;
    for (size_t i = 0; i < n_ties; i++) sum += (double)trust[i] * tie_cost(&ties[i], apart(&ties[i], turn));
    return sum;
}

/* Two bodies and what it costs more when only the one, only the other or both of them move; p < 0: only q can. */
typedef struct Pair { int32_t p, q; double only_p, only_q, both; } Pair;

/* Move the smallest best group of bodies to the values `to`.  Returns 1 when any body went.
 * A moving body is on the sink side: p pays only_p, q pays both - only_p, and the arc p -> q holds
 * only_p + only_q - both >= 0 for q moving alone. */
static int move_group(Arena_T arena, int32_t n, const Pair *pair, size_t n_pairs, const int32_t *to, int32_t *turn)
{
    const Arena_Mark mark = Arena_save(arena);
    double *pay = ARENA_CALLOC(arena, n, sizeof *pay);
    size_t arcs = 0;
    int moved = 0;
    for (size_t i = 0; i < n_pairs; i++) {
        const Pair *t = &pair[i];
        if (t->p < 0) {
            pay[t->q] += t->only_q;
            continue;
        }
        pay[t->p] += t->only_p;
        pay[t->q] += t->both - t->only_p;
        arcs += t->only_p + t->only_q - t->both > 0.0;
    }
    BKFlow_T g = BKFlow_new(arena, n, arcs);
    if (g != NULL) {
        for (int32_t v = 0; v < n; v++)
            if (pay[v] > 0.0) BKFlow_add_tedge(g, v, pay[v], 0.0);
            else if (pay[v] < 0.0) BKFlow_add_tedge(g, v, 0.0, -pay[v]);
        for (size_t i = 0; i < n_pairs; i++) {
            const Pair *t = &pair[i];
            const double cap = t->only_p + t->only_q - t->both;
            if (t->p >= 0 && cap > 0.0) (void)BKFlow_add_edge(g, t->p, t->q, cap, 0.0);
        }
        (void)BKFlow_maxflow(g);
        uint8_t *moving = ARENA_CALLOC(arena, n, 1);
        moved = BKFlow_sink_side(g, moving) > 0;
        for (int32_t v = 0; v < n && moved; v++) turn[v] = moving[v] ? to[v] : turn[v];
    }
    Arena_restore(arena, mark);
    return moved;
}

/* One group move at the convex cost of a round.  Returns 1 when the cost went down. */
static int move_in_round(Arena_T arena, int32_t n, const TurnTie *ties, size_t n_ties, const float *trust, int32_t step,
                         int32_t *turn, double *cost)
{
    const Arena_Mark mark = Arena_save(arena);
    Pair *pair = ARENA_ALLOC(arena, n_ties * sizeof *pair);
    int32_t *before = ARENA_ALLOC(arena, (size_t)n * sizeof *before), *to = ARENA_ALLOC(arena, (size_t)n * sizeof *to);
    int better = 0;
    memcpy(before, turn, (size_t)n * sizeof *before);
    for (int32_t v = 0; v < n; v++) to[v] = turn[v] + step;
    for (size_t i = 0; i < n_ties; i++) {
        const TurnTie *t = &ties[i];
        const int32_t d = apart(t, turn);
        const double w = trust[i], now = w * tie_cost(t, d);
        pair[i] = (Pair){t->p, t->q, w * tie_cost(t, d - step) - now, w * tie_cost(t, d + step) - now, 0.0};
    }
    if (move_group(arena, n, pair, n_ties, to, turn)) {
        const double now = round_cost(ties, n_ties, trust, turn);
        better = now < *cost - 1e-9 * (1.0 + fabs(*cost));
        if (better) *cost = now;
        else memcpy(turn, before, (size_t)n * sizeof *before);
    }
    Arena_restore(arena, mark);
    return better;
}

/* Global minimum of one round.  Coarse steps first (a long roll drifts by many turns), halved down to single turns;
 * only the single-turn stage decides, so the result does not depend on the first step. */
static void solve_round(Arena_T arena, int32_t n, const TurnTie *ties, size_t n_ties, const float *trust, int32_t first_step,
                        int32_t max_moves, FILE *log, time_t *told, int32_t *turn, TurnFitReport *rep)
{
    double cost = round_cost(ties, n_ties, trust, turn);
    for (int32_t size = first_step; size >= 1; size /= 2) {
        int still = 0;                              /* directions in a row that found nothing */
        for (int32_t step = size; still < 2; step = -step) {
            int any = 0;
            while (rep->moves < max_moves && move_in_round(arena, n, ties, n_ties, trust, step, turn, &cost)) {
                rep->moves++;
                any = 1;
                if (log && difftime(time(NULL), *told) >= PROGRESS_SECONDS) {
                    fprintf(log, "[orch] status turn fit: round %d, step %d, %d moves, cost %.0f\n", rep->rounds, step, rep->moves,
                            cost);
                    fflush(log);
                    *told = time(NULL);
                }
            }
            if (rep->moves >= max_moves) {
                rep->stopped_early = 1;
                return;
            }
            still = any ? 1 : still + 1;            /* this direction is done; the other one must agree */
        }
        if (log) {
            fprintf(log, "[orch] status turn fit: round %d, step %d done after %d moves, cost %.0f\n", rep->rounds, size,
                    rep->moves, cost);
            fflush(log);
        }
    }
}

static int ties_ok(int32_t n, const TurnTie *ties, size_t n_ties)
{
    for (size_t i = 0; i < n_ties; i++) {
        const TurnTie *t = &ties[i];
        if (t->p < TURN_FIXED || t->q < 0 || t->p >= n || t->q >= n || t->p == t->q || !(t->up >= 0.0f) || !(t->down >= 0.0f) ||
            !isfinite(t->up) || !isfinite(t->down) || !isfinite(t->at))
            return 0;
    }
    return 1;
}

int TurnFit_solve(Arena_T arena, int32_t n, const TurnTie *ties, size_t n_ties, int32_t first_step, int32_t max_rounds,
                  int32_t max_moves, FILE *log, int32_t *turn, TurnFitReport *report)
{
    TurnFitReport rep;
    memset(&rep, 0, sizeof rep);
    if (first_step < 1 || !ties_ok(n, ties, n_ties)) return -1;
    if (n > 0 && n_ties > 0) {
        const Arena_Mark mark = Arena_save(arena);
        float *trust = ARENA_ALLOC(arena, n_ties * sizeof *trust);
        int32_t *best = ARENA_ALLOC(arena, (size_t)n * sizeof *best);
        time_t told = time(NULL);
        for (size_t i = 0; i < n_ties; i++) trust[i] = 1.0f;
        rep.cost_start = final_cost(ties, n_ties, turn, NULL);
        solve_round(arena, n, ties, n_ties, trust, first_step, max_moves, log, &told, turn, &rep);
        rep.cost_convex = rep.cost = final_cost(ties, n_ties, turn, NULL);
        memcpy(best, turn, (size_t)n * sizeof *best);
        while (rep.rounds < max_rounds && !rep.stopped_early) {
            for (size_t i = 0; i < n_ties; i++) {
                const int32_t off = TurnTie_holds(&ties[i], turn) ? 0 : apart(&ties[i], turn) - ties[i].m;
                trust[i] = (float)(1.0 / (1.0 + (double)abs(off)));
            }
            solve_round(arena, n, ties, n_ties, trust, 1, max_moves, log, &told, turn, &rep);
            const double now = final_cost(ties, n_ties, turn, NULL);
            if (now >= rep.cost - 1e-9 * (1.0 + rep.cost)) break;
            rep.cost = now;
            rep.rounds++;
            memcpy(best, turn, (size_t)n * sizeof *best);
        }
        memcpy(turn, best, (size_t)n * sizeof *best);
        (void)final_cost(ties, n_ties, turn, &rep.broken);
        Arena_restore(arena, mark);
    }
    if (report) *report = rep;
    return 0;
}

/* ---------------------------------------------------------------- selftest */

/* What it costs to give one of two bodies, or both, its value in `to`, for every run of ties between the same two.  Where the
 * two moves alone cost less than both together a cut cannot hold it: there each is priced up by half the difference, so a move
 * costs at most what the cut says.  alone[v]: what it costs in truth to move body v and nothing else. */
static size_t true_pairs(int32_t n, const TurnTie *ties, size_t n_ties, const int32_t *turn, const int32_t *to, Pair *out, double *alone)
{
    size_t k = 0;
    memset(alone, 0, (size_t)n * sizeof *alone);
    for (size_t i = 0; i < n_ties;) {
        const int32_t p = ties[i].p, q = ties[i].q, p0 = p < 0 ? 0 : turn[p], p1 = p < 0 ? 0 : to[p];
        Pair a = {p, q, 0.0, 0.0, 0.0};
        for (; i < n_ties && ties[i].p == p && ties[i].q == q; i++) {
            const double now = end_cost(&ties[i], turn[q] - p0);
            a.only_p += end_cost(&ties[i], turn[q] - p1) - now;
            a.only_q += end_cost(&ties[i], to[q] - p0) - now;
            a.both += end_cost(&ties[i], to[q] - p1) - now;
        }
        const double low = a.only_p + a.only_q - a.both;
        if (p >= 0) alone[p] += a.only_p;
        alone[q] += a.only_q;
        if (p >= 0 && low < 0.0) {
            a.only_p -= 0.5 * low;
            a.only_q -= 0.5 * low;
        }
        out[k++] = a;
    }
    return k;
}

int TurnFit_improve(Arena_T arena, int32_t n, const TurnTie *ties, size_t n_ties, const int32_t *other, int32_t max_moves, FILE *log,
                    int32_t *turn, TurnFitReport *report)
{
    TurnFitReport rep;
    memset(&rep, 0, sizeof rep);
    if (!ties_ok(n, ties, n_ties)) return -1;
    if (n > 0 && n_ties > 0) {
        const Arena_Mark mark = Arena_save(arena);
        /* one turn out, one in, two, three; then the other values one turn less, as they are, one more */
        enum { STEPS = 6 };
        const int kinds = other ? STEPS + 3 : STEPS;
        Pair *pair = ARENA_ALLOC(arena, n_ties * sizeof *pair);
        int32_t *best = ARENA_ALLOC(arena, (size_t)n * sizeof *best), *to = ARENA_ALLOC(arena, (size_t)n * sizeof *to);
        double *alone = ARENA_ALLOC(arena, (size_t)n * sizeof *alone);
        rep.cost_start = rep.cost_convex = rep.cost = final_cost(ties, n_ties, turn, NULL);
        memcpy(best, turn, (size_t)n * sizeof *best);
        for (int kind = 0, still = 0; still < kinds && !rep.stopped_early; kind = (kind + 1) % kinds) {
            const double tiny = 1e-9 * (1.0 + rep.cost);
            int any = 0;
            while (rep.moves < max_moves) {
                for (int32_t v = 0; v < n; v++) to[v] = kind < STEPS ? turn[v] + (1 + kind / 2) * (1 - 2 * (kind % 2)) : other[v] + kind - STEPS - 1;
                const size_t k = true_pairs(n, ties, n_ties, turn, to, pair, alone);
                double now = move_group(arena, n, pair, k, to, turn) ? final_cost(ties, n_ties, turn, NULL) : rep.cost;
                if (now >= rep.cost - tiny) {           /* no group: the body that gains most alone */
                    int32_t v = 0;
                    memcpy(turn, best, (size_t)n * sizeof *best);
                    for (int32_t i = 1; i < n; i++) if (alone[i] < alone[v]) v = i;
                    if (alone[v] >= -tiny) break;
                    turn[v] = to[v];
                    now = final_cost(ties, n_ties, turn, NULL);
                    if (now >= rep.cost) break;
                }
                rep.cost = now;
                rep.moves++;
                memcpy(best, turn, (size_t)n * sizeof *best);
                any = 1;
            }
            memcpy(turn, best, (size_t)n * sizeof *best);
            rep.stopped_early = rep.moves >= max_moves;
            still = any ? 1 : still + 1;
        }
        (void)final_cost(ties, n_ties, turn, &rep.broken);
        if (log) {
            fprintf(log, "[orch] status turn fit: improved by %d moves, cost %.0f -> %.0f\n", rep.moves, rep.cost_start, rep.cost);
            fflush(log);
        }
        Arena_restore(arena, mark);
    }
    if (report) *report = rep;
    return 0;
}

static uint32_t rnd(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

enum { ST_N = 5, ST_T = 9, ST_SPAN = 9 };

/* every assignment with body 0 at 0 and the others in -4..4 */
static double brute(const TurnTie *ties, int n_ties)
{
    int32_t v[ST_N] = {0};
    double best = INFINITY;
    int total = 1;
    int from = 1;                               /* without a tie to the reference one body may stand still */
    for (int i = 0; i < n_ties; i++) if (ties[i].p == TURN_FIXED) from = 0;
    for (int i = from; i < ST_N; i++) total *= ST_SPAN;
    for (int code = 0; code < total; code++) {
        int c = code;
        double cost = 0.0;
        for (int i = from; i < ST_N; i++) {
            v[i] = c % ST_SPAN - ST_SPAN / 2;
            c /= ST_SPAN;
        }
        for (int i = 0; i < n_ties; i++) cost += tie_cost(&ties[i], apart(&ties[i], v));
        if (cost < best) best = cost;
    }
    return best;
}

static int test_brute(Arena_T arena)
{
    uint32_t s = 20261229u;
    int bad = 0, gained = 0, mixed = 0, lost = 0;
    for (int trial = 0; trial < 200; trial++) {
        TurnTie t[ST_T];
        int32_t turn[ST_N], mix[ST_N];
        const float full[ST_T] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        TurnFitReport r, r2, r3;
        for (int i = 0; i < ST_T; i++) {
            t[i].p = (int32_t)(rnd(&s) % ST_N);
            t[i].q = (int32_t)((uint32_t)t[i].p + 1u + rnd(&s) % (ST_N - 1)) % ST_N;
            if (trial % 2 && rnd(&s) % 4u == 0) t[i].p = TURN_FIXED;
            t[i].m = (int32_t)(rnd(&s) % 5u) - 2;
            t[i].up = rnd(&s) % 3u ? (float)(rnd(&s) % 9u) : 0.0f;
            t[i].down = (float)(rnd(&s) % 9u);
            t[i].at = trial % 4 > 1 && rnd(&s) % 3u == 0 ? (float)(rnd(&s) % 17u) - 8.0f : 0.0f;
        }
        for (int i = 0; i < ST_N; i++) turn[i] = (int32_t)(rnd(&s) % 7u) - 3;
        if (TurnFit_solve(arena, ST_N, t, ST_T, 16, 0, 1000, NULL, turn, &r) != 0 || r.stopped_early) bad++;
        const double convex = round_cost(t, ST_T, full, turn);
        if (convex > brute(t, ST_T) + 1e-6) bad++;
        if (TurnFit_solve(arena, ST_N, t, ST_T, 16, 20, 1000, NULL, turn, &r) != 0 || r.cost > r.cost_convex + 1e-6) bad++;
        const double before = r.cost;
        if (TurnFit_improve(arena, ST_N, t, ST_T, NULL, 1000, NULL, turn, &r) != 0 || r.stopped_early || r.cost > before + 1e-6) bad++;
        if (fabs(final_cost(t, ST_T, turn, NULL) - r.cost) > 1e-6) bad++;
        gained += r.cost < before - 1e-6;
        /* with another try at hand the result is as good as the better of the two */
        int32_t try2[ST_N];
        for (int i = 0; i < ST_N; i++) try2[i] = (int32_t)(rnd(&s) % 7u) - 3;
        if (TurnFit_improve(arena, ST_N, t, ST_T, NULL, 1000, NULL, try2, &r2) != 0) bad++;
        memcpy(mix, turn, sizeof mix);
        if (TurnFit_improve(arena, ST_N, t, ST_T, try2, 1000, NULL, mix, &r3) != 0 || r3.cost > r.cost + 1e-6) bad++;
        mixed += r3.cost < r.cost - 1e-6;
        lost += r3.cost > r2.cost + 1e-5;
        /* nobody gains by a turn of its own */
        for (int i = 0; i < 2 * ST_N; i++) {
            turn[i / 2] += i % 2 ? 1 : -1;
            bad += final_cost(t, ST_T, turn, NULL) < r.cost - 1e-5;
            turn[i / 2] -= i % 2 ? 1 : -1;
        }
    }
    if (gained == 0 || mixed == 0 || lost > 2) {        /* the rounds do get stuck now and then; a priced-up mix may miss one */
        fprintf(stderr, "  turn_fit: improved %d, mixed %d, missed the better try %d of 200\n", gained, mixed, lost);
        bad++;
    }
    return bad;
}

/* Votes against a turn: the next best one is taken, also when another turn that is voted down lies on the way to it.  A flat vote
 * for a turn wins where it weighs more than the ties that pull away, and does not pull from afar. */
static int test_against(Arena_T arena)
{
    const TurnTie beside[2] = {{TURN_FIXED, 0, 0, 9.0f, 9.0f, 0.0f}, {0, 1, 2, 1.0f, 1.5f, 3.0f}};
    const TurnTie beyond[3] = {{TURN_FIXED, 0, 0, 90.0f, 90.0f, 0.0f}, {0, 1, 5, 2.0f, 2.0f, 0.0f}, {0, 1, 4, 0.0f, 0.0f, 10.0f}};
    int32_t turn[2] = {0, 2};
    TurnFitReport r;
    int bad = TurnFit_improve(arena, 2, beside, 2, NULL, 100, NULL, turn, &r) != 0 || turn[0] != 0 || turn[1] != 3 || r.broken != 1;
    turn[1] = 3;
    bad += TurnFit_improve(arena, 2, beyond, 3, NULL, 100, NULL, turn, &r) != 0 || turn[0] != 0 || turn[1] != 5 || r.broken != 0;
    for (int far = 0; far < 2; far++) {
        const TurnTie flat[3] = {{TURN_FIXED, 0, 0, 90.0f, 90.0f, 0.0f}, {0, 1, 5, 1.0f, 1.0f, 0.0f}, {0, 1, far ? 20 : 4, 0.0f, 0.0f, -3.0f}};
        turn[1] = 5;
        bad += TurnFit_improve(arena, 2, flat, 3, NULL, 100, NULL, turn, &r) != 0 || turn[1] != (far ? 5 : 4) || r.broken != 1;
    }
    return bad;
}

/* A roll of 40 turns, 6 bodies per turn: joins to the next body (one in ten wrong by a turn), order and count to the
 * body one turn further in.  The start is all zero; the true turns must come back up to one common shift. */
static int test_roll(Arena_T arena)
{
    enum { TURNS = 40, PER = 6, N = TURNS * PER };
    const Arena_Mark mark = Arena_save(arena);
    TurnTie *t = ARENA_CALLOC(arena, 4 * N, sizeof *t);
    int32_t *turn = ARENA_CALLOC(arena, N, sizeof *turn);
    TurnFitReport r;
    size_t k = 0, wrong = 0;
    uint32_t s = 7u;
    int bad = 0;
    for (int32_t i = 0; i < N; i++) {
        /* body i covers sixth i % PER of turn i / PER; its followed angle starts at (i % PER) / PER */
        if (i + 1 < N) {
            const int32_t m = (i + 1) / PER - i / PER;
            const int off = rnd(&s) % 10u == 0;
            t[k++] = (TurnTie){i, i + 1, m + (off ? 1 : 0), 2.0f, 2.0f};
            wrong += (size_t)off;
        }
        if (i + PER < N) {
            t[k++] = (TurnTie){i, i + PER, 1, 0.0f, 3.0f};
            t[k++] = (TurnTie){i, i + PER, 1, 0.5f, 0.5f};
        }
    }
    if (TurnFit_solve(arena, N, t, k, 16, 20, 100000, NULL, turn, &r) != 0 || r.stopped_early) bad++;
    for (int32_t i = 0; i < N; i++) bad += turn[i] - turn[0] != i / PER;
    if (wrong == 0 || r.broken != wrong) bad++;
    Arena_restore(arena, mark);
    return bad;
}

int TurnFit_selftest(void)
{
    Arena_T arena = Arena_new();
    int bad = 0;
    int32_t turn[2] = {3, 4};
    TurnFitReport r;
    TurnTie t = {0, 1, 5, 1.0f, 1.0f};
    bad += TurnFit_solve(arena, 0, NULL, 0, 16, 5, 10, NULL, NULL, &r) != 0;
    bad += TurnFit_solve(arena, 2, NULL, 0, 16, 5, 10, NULL, turn, &r) != 0 || turn[0] != 3 || turn[1] != 4;
    bad += TurnFit_solve(arena, 2, &t, 1, 16, 5, 100, NULL, turn, &r) != 0 || turn[1] - turn[0] != 5 || r.broken != 0;
    t.q = 2;
    bad += TurnFit_solve(arena, 2, &t, 1, 16, 5, 100, NULL, turn, &r) != -1;
    t.q = 1;
    t.up = -1.0f;
    bad += TurnFit_solve(arena, 2, &t, 1, 16, 5, 100, NULL, turn, &r) != -1;
    t.up = 1.0f;
    t.at = NAN;
    bad += TurnFit_solve(arena, 2, &t, 1, 16, 5, 100, NULL, turn, &r) != -1;
    const int b = test_brute(arena), c = test_roll(arena), a = test_against(arena);
    bad += b + c + a;
    Arena_dispose(&arena);
    fprintf(stderr, "  turn_fit selftest: %s (brute force %d, roll %d, votes against %d)\n", bad ? "FAILED" : "ok", b, c, a);
    return bad ? 1 : 0;
}
