/* roll_turns.c -- turn numbers of the pieces of a wound sheet (see roll_turns.h). */

#include "roll_turns.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/pipeline_constants.h"
#include "../common/union_find.h"

/* ---------------------------------------------------------------- cells */

typedef struct Key { int32_t piece, angle, height, patch; } Key;

static int by_key(const void *pa, const void *pb)
{
    const Key *a = pa, *b = pb;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    if (a->angle != b->angle) return a->angle < b->angle ? -1 : 1;
    if (a->height != b->height) return a->height < b->height ? -1 : 1;
    return a->patch < b->patch ? -1 : a->patch > b->patch;
}

/* cell[patch] and piece_of[cell].  Returns the number of cells. */
static int32_t make_cells(Arena_T arena, const RollPatch *patch, int32_t n, int32_t *cell, int32_t *piece_of)
{
    const Arena_Mark mark = Arena_save(arena);
    Key *c = ARENA_ALLOC(arena, (size_t)n * sizeof *c);
    int32_t count = 0;
    for (int32_t i = 0; i < n; i++)
        c[i] = (Key){patch[i].piece, (int32_t)floor(patch[i].psi * ROLL_TURNS_CELLS), (int32_t)floor(patch[i].z / ROLL_TURNS_CELL_VOX), i};
    qsort(c, (size_t)n, sizeof *c, by_key);
    for (int32_t i = 0; i < n; i++) {
        if (i == 0 || c[i].piece != c[i - 1].piece || c[i].angle != c[i - 1].angle || c[i].height != c[i - 1].height)
            piece_of[count++] = c[i].piece;
        cell[c[i].patch] = count - 1;
    }
    Arena_restore(arena, mark);
    return count;
}

/* ---------------------------------------------------------------- votes by area */

typedef struct Vote { int32_t piece, turn; double area; } Vote;

static int by_vote(const void *pa, const void *pb)
{
    const Vote *a = pa, *b = pb;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    if (a->turn != b->turn) return a->turn < b->turn ? -1 : 1;
    return a->area < b->area ? -1 : a->area > b->area;
}

/* The number with most area for every piece that has votes; the others stay as they are. */
static void most_area(Vote *v, size_t n, int32_t *turn)
{
    double best = -1.0;
    qsort(v, n, sizeof *v, by_vote);
    for (size_t i = 0; i < n;) {
        const Vote one = v[i];
        double sum = 0.0;
        if (i == 0 || v[i - 1].piece != one.piece) best = -1.0;
        for (; i < n && v[i].piece == one.piece && v[i].turn == one.turn; i++) sum += v[i].area;
        if (sum <= best) continue;
        best = sum;
        turn[one.piece] = one.turn;
    }
}

/* brought[piece]: the number of most of its area, or ROLL_NO_TURN; keeps[piece]: 1 when it stays.  Returns how many keep theirs. */
static int32_t numbers_brought(Arena_T arena, const RollPatch *patch, int32_t n, int32_t n_pieces, double hold_area, int32_t *brought,
                               uint8_t *keeps)
{
    const Arena_Mark mark = Arena_save(arena);
    Vote *v = ARENA_ALLOC(arena, (size_t)n * sizeof *v);
    double *area = ARENA_CALLOC(arena, n_pieces, sizeof *area);
    size_t k = 0;
    int32_t held = 0, largest = -1;
    for (int32_t i = 0; i < n; i++) {
        area[patch[i].piece] += patch[i].area;
        if (patch[i].own != ROLL_NO_TURN) v[k++] = (Vote){patch[i].piece, patch[i].own, patch[i].area};
    }
    for (int32_t i = 0; i < n_pieces; i++) brought[i] = ROLL_NO_TURN;
    most_area(v, k, brought);
    for (int32_t i = 0; i < n_pieces; i++) {
        keeps[i] = brought[i] != ROLL_NO_TURN && area[i] >= hold_area;
        held += keeps[i];
        if (brought[i] != ROLL_NO_TURN && (largest < 0 || area[i] > area[largest])) largest = i;
    }
    if (held == 0 && largest >= 0) held = keeps[largest] = 1;
    Arena_restore(arena, mark);
    return held;
}

/* ---------------------------------------------------------------- ties */

static int by_tie(const void *pa, const void *pb)
{
    const TurnTie *a = pa, *b = pb;
    if (a->p != b->p) return a->p < b->p ? -1 : 1;
    if (a->q != b->q) return a->q < b->q ? -1 : 1;
    if (a->m != b->m) return a->m < b->m ? -1 : 1;
    if (a->up != b->up) return a->up < b->up ? -1 : 1;      /* a fixed order, so sums do not depend on the sort */
    return a->down < b->down ? -1 : a->down > b->down;
}

/* Order the ends of the ties between cells, add up equal ones (p, q, m), and let none cost more than cap. */
static size_t gather(TurnTie *t, size_t n, double cap)
{
    size_t out = 0;
    for (size_t i = 0; i < n; i++)
        if (t[i].p > t[i].q) t[i] = (TurnTie){t[i].q, t[i].p, -t[i].m, t[i].down, t[i].up};
    qsort(t, n, sizeof *t, by_tie);
    for (size_t i = 0; i < n; i++) {
        TurnTie *o = &t[out ? out - 1 : 0];
        if (out == 0 || o->p != t[i].p || o->q != t[i].q || o->m != t[i].m) {
            t[out++] = t[i];
            continue;
        }
        o->up += t[i].up;
        o->down += t[i].down;
    }
    for (size_t i = 0; i < out; i++) {
        const double most = t[i].up > t[i].down ? t[i].up : t[i].down, s = most > cap ? cap / most : 1.0;
        t[i].up = (float)(t[i].up * s);
        t[i].down = (float)(t[i].down * s);
    }
    return out;
}

/* ---------------------------------------------------------------- pieces that face each other */

enum { AROUND = (int)ROLL_TURNS_CELLS };

/* Two pieces, a < b, that are next layers or next but one in one window of the roll.  Layers need turns: number[b] - number[a]
 * must be at least `least` if a lies outside, at most -least if b does. */
typedef struct Facing { int32_t a, b, angle, height, b_outside, least; double rays; } Facing;

static int by_window(const void *pa, const void *pb)
{
    const Facing *a = pa, *b = pb;
    if (a->a != b->a) return a->a < b->a ? -1 : 1;
    if (a->b != b->b) return a->b < b->b ? -1 : 1;
    if (a->angle != b->angle) return a->angle < b->angle ? -1 : 1;
    return a->height < b->height ? -1 : a->height > b->height;
}

static int by_window_and_side(const void *pa, const void *pb)
{
    const Facing *a = pa, *b = pb;
    const int c = by_window(pa, pb);
    if (c) return c;
    if (a->b_outside != b->b_outside) return a->b_outside < b->b_outside ? -1 : 1;
    return a->least < b->least ? -1 : a->least > b->least;
}

static Facing window_of(const RollPatch *p, int32_t a, int32_t b)
{
    const int32_t t = (int32_t)floor(p->psi * AROUND) % AROUND;
    return (Facing){a < b ? a : b, a < b ? b : a, t < 0 ? t + AROUND : t, (int32_t)floor(p->z / ROLL_TURNS_CELL_VOX), a > b, 0, 0.0};
}

static size_t find_facing(const RollPatch *patch, const RollLayer *layer, size_t n, Facing *out)
{
    size_t k = 0, m = 0;
    for (size_t i = 0; i < n; i++) {
        const int32_t a = patch[layer[i].p].piece, b = patch[layer[i].q].piece;
        if (a == b || layer[i].hit > 2) continue;
        out[k] = window_of(&patch[layer[i].p], a, b);
        out[k].least = layer[i].hit - layer[i].step;
        out[k++].rays = layer[i].rays;
    }
    qsort(out, k, sizeof *out, by_window_and_side);
    for (size_t i = 0; i < k; i++) {
        if (m > 0 && by_window_and_side(&out[m - 1], &out[i]) == 0) out[m - 1].rays += out[i].rays;
        else out[m++] = out[i];
    }
    return m;
}

/* Rays around a join, in whole cells, on which it would put its two pieces fewer turns apart than there are layers. */
static double against(const Facing *f, size_t n, const RollPatch *patch, const RollJoin *j)
{
    const int32_t a = patch[j->a].piece, b = patch[j->b].piece, step = a < b ? j->m : -j->m;    /* number[larger] - number[smaller] */
    const Facing at = window_of(&patch[j->a], a, b);
    double sum = 0.0;
    for (int32_t t = -1; t <= 1; t++)
        for (int32_t h = -1; h <= 1; h++) {
            Facing k = at;
            size_t lo = 0, hi = n;
            k.angle = (at.angle + t + AROUND) % AROUND;
            k.height += h;
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (by_window(&f[mid], &k) < 0) lo = mid + 1;
                else hi = mid;
            }
            for (; lo < n && by_window(&f[lo], &k) == 0; lo++) if ((f[lo].b_outside ? -step : step) < f[lo].least) sum += f[lo].rays;
        }
    return sum / ROLL_TURNS_CELL_RAYS;
}

/* Open joins, capped for every two cells; then each fades with the rays that speak against it. */
static size_t join_ties(const RollPatch *patch, const int32_t *cell, const RollJoin *join, size_t n, const Facing *facing,
                        size_t n_facing, TurnTie *out)
{
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        const RollJoin *j = &join[i];
        if (j->closed || patch[j->a].piece == patch[j->b].piece || !(j->weight > 0.0f)) continue;
        const double no = against(facing, n_facing, patch, j) / ROLL_TURNS_FACING;
        const float w = j->weight, left = (float)(w / (1.0 + no * no));     /* up: the whole weight, down: what is left of it */
        const int32_t a = cell[j->a], b = cell[j->b];
        out[k++] = a < b ? (TurnTie){a, b, j->m, w, left} : (TurnTie){b, a, -j->m, w, left};
    }
    k = gather(out, k, ROLL_TURNS_JOIN_CAP);                                 /* the whole weight decides about the cap */
    for (size_t i = 0; i < k; i++) out[i].up = out[i].down;
    return k;
}

/* ---------------------------------------------------------------- facing layers */

enum { COLUMNS = ROLL_LAYER_TURNS + 2, STEPS = 4 };     /* column t + 1: t turns, from -1 on */

/* What it costs to put t turns between the two layers.  A cell may lie one layer off its piece's number. */
static void turn_costs(const RollLayer *f, double *cost)
{
    double sum = 0.0, least = INFINITY;
    for (int c = 0; c < COLUMNS; c++) {
        const int t = c - 1;
        const double at = t >= 0 && t < ROLL_LAYER_TURNS ? f->chance[t] : 0.0, below = t >= 1 ? f->chance[t - 1] : 0.0;
        const double above = t + 1 < ROLL_LAYER_TURNS ? f->chance[t + 1] : 0.0;
        cost[c] = (1.0 - ROLL_TURNS_WRONG) * at + 0.5 * ROLL_TURNS_WRONG * (below + above) + ROLL_TURNS_NEVER;
        sum += cost[c];
    }
    for (int c = 0; c < COLUMNS; c++) {
        cost[c] = -log(cost[c] / sum);
        if (cost[c] < least) least = cost[c];
    }
    for (int c = 0; c < COLUMNS; c++) cost[c] -= least;
}

/* Next layers only: layers further in repeat what the gaps on the way say.  Ties that together cost what turn_costs says, rising on
 * both sides of its lowest place: each brings what those nearer to it do not yet cost there.  At most 2 * STEPS a contact. */
static size_t layer_ties(const int32_t *cell, const RollLayer *layer, size_t n, TurnTie *out)
{
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        const RollLayer *f = &layer[i];
        const double w = f->rays < ROLL_TURNS_CELL_RAYS ? f->rays / ROLL_TURNS_CELL_RAYS : 1.0;
        double cost[COLUMNS];
        int best = 0;
        if (f->hit != 1 || cell[f->p] == cell[f->q]) continue;
        turn_costs(f, cost);
        for (int c = 1; c < COLUMNS; c++) if (cost[c] < cost[best]) best = c;
        for (int side = 1; side >= -1; side -= 2) {
            double part[STEPS];
            for (int j = 0; j < STEPS; j++) {
                const int c0 = best + side * j, c1 = c0 + side;
                part[j] = c1 >= 0 && c1 < COLUMNS ? cost[c1] - cost[c0] : 0.0;
                for (int e = 0; e < j; e++) part[j] -= part[e] * (log2(j - e + 2.0) - log2(j - e + 1.0));
                if (part[j] < 0.0) part[j] = 0.0;
                if (!(part[j] > ROLL_TURNS_LEAST) || c1 < 0 || c1 >= COLUMNS) continue;
                out[k++] = (TurnTie){cell[f->p], cell[f->q], c0 - 1 - f->step, side > 0 ? (float)(w * part[j]) : 0.0f,
                                     side < 0 ? (float)(w * part[j]) : 0.0f};
            }
        }
    }
    return gather(out, k, INFINITY);
}

/* From ties between cells to ties between their pieces. */
static size_t piece_ties(const int32_t *piece_of, TurnTie *tie, size_t n)
{
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        const int32_t a = piece_of[tie[i].p], b = piece_of[tie[i].q];
        if (a != b) tie[k++] = (TurnTie){a, b, tie[i].m, tie[i].up, tie[i].down};
    }
    return gather(tie, k, INFINITY);
}

/* The pieces that ties connect to one that keeps its number. */
static void reached(Arena_T arena, const TurnTie *tie, size_t n, int32_t n_pieces, const uint8_t *keeps, uint8_t *told)
{
    const Arena_Mark mark = Arena_save(arena);
    UnionFind uf = UF_new(arena, n_pieces);
    uint8_t *known = ARENA_CALLOC(arena, n_pieces, 1);
    for (size_t i = 0; i < n; i++)
        if (tie[i].up > 0.0f || tie[i].down > 0.0f) uf_union(&uf, tie[i].p, tie[i].q);
    for (int32_t i = 0; i < n_pieces; i++) if (keeps[i]) known[uf_find(&uf, i)] = 1;
    for (int32_t i = 0; i < n_pieces; i++) told[i] = known[uf_find(&uf, i)];
    Arena_restore(arena, mark);
}

/* ---------------------------------------------------------------- the numbers */

static int input_ok(int32_t n_pieces, const RollPatch *patch, int32_t n, const RollJoin *join, size_t nj,
                    const RollLayer *layer, size_t nl)
{
    if (n < 0 || n_pieces < 0) return 0;
    for (int32_t i = 0; i < n; i++)
        if (patch[i].piece < 0 || patch[i].piece >= n_pieces || !isfinite(patch[i].psi) || !isfinite(patch[i].z) ||
            !(patch[i].area >= 0.0f) || !isfinite(patch[i].area))
            return 0;
    for (size_t i = 0; i < nj; i++)
        if (join[i].a < 0 || join[i].b < 0 || join[i].a >= n || join[i].b >= n || !(join[i].weight >= 0.0f) ||
            !isfinite(join[i].weight) || !(join[i].length >= 0.0f) || !isfinite(join[i].length))
            return 0;
    for (size_t i = 0; i < nl; i++) {
        if (layer[i].p < 0 || layer[i].q < 0 || layer[i].p >= n || layer[i].q >= n || !(layer[i].rays >= 0.0f)) return 0;
        for (int t = 0; t < ROLL_LAYER_TURNS; t++) if (!(layer[i].chance[t] >= 0.0f) || !(layer[i].chance[t] <= 1.001f)) return 0;
    }
    return 1;
}

static void measure(const RollPatch *patch, const RollJoin *join, size_t n_joins, const RollLayer *layer, size_t n_layers,
                    const int32_t *turn, RollTurnsReport *rep)
{
    double all = 0.0, kept = 0.0, rays = 0.0;
    for (size_t i = 0; i < n_joins; i++) {
        const int32_t a = patch[join[i].a].piece, b = patch[join[i].b].piece;
        if (a == b) continue;
        all += join[i].weight;
        kept += turn[b] - turn[a] == join[i].m ? join[i].weight : 0.0f;
    }
    for (size_t i = 0; i < n_layers; i++) {
        const RollLayer *f = &layer[i];
        const int32_t p = patch[f->p].piece, q = patch[f->q].piece, apart = turn[q] - turn[p] + f->step;
        if (p == q || f->hit != 1 || f->rays < ROLL_TURNS_WIDE_RAYS || f->chance[1] < ROLL_TURNS_SURE) continue;
        rays += f->rays;
        rep->layers[apart == 1 ? 0 : apart < 1 ? 1 : apart == 2 ? 2 : 3] += f->rays;
    }
    for (int k = 0; k < 4 && rays > 0.0; k++) rep->layers[k] /= rays;
    rep->joins_kept = all > 0.0 ? kept / all : 1.0;
}

int RollTurns_solve(Arena_T arena, int32_t n_pieces, const RollPatch *patch, int32_t n_patches, const RollJoin *join,
                    size_t n_joins, const RollLayer *layer, size_t n_layers, double hold_area, FILE *log, int32_t *piece_turn,
                    uint8_t *told, RollTurnsReport *report)
{
    RollTurnsReport rep;
    memset(&rep, 0, sizeof rep);
    if (report) *report = rep;
    if (!input_ok(n_pieces, patch, n_patches, join, n_joins, layer, n_layers)) return -1;
    if (n_pieces == 0) return 0;
    memset(piece_turn, 0, (size_t)n_pieces * sizeof *piece_turn);
    if (told) memset(told, 0, (size_t)n_pieces);
    if (n_patches == 0) return 0;

    const Arena_Mark mark = Arena_save(arena);
    const size_t np = (size_t)n_patches, bytes = (size_t)n_pieces * sizeof *piece_turn;
    int32_t *cell = ARENA_ALLOC(arena, np * sizeof *cell), *piece_of = ARENA_ALLOC(arena, np * sizeof *piece_of);
    int32_t *brought = ARENA_ALLOC(arena, bytes);
    uint8_t *keeps = ARENA_ALLOC(arena, (size_t)n_pieces);
    rep.cells = make_cells(arena, patch, n_patches, cell, piece_of);
    rep.held = numbers_brought(arena, patch, n_patches, n_pieces, hold_area, brought, keeps);
    TurnTie *tie = ARENA_ALLOC(arena, (n_joins + 2 * STEPS * n_layers + (size_t)n_pieces) * sizeof *tie);
    Facing *facing = ARENA_ALLOC(arena, (n_layers + 1) * sizeof *facing);
    const size_t n_facing = find_facing(patch, layer, n_layers, facing);
    size_t n = join_ties(patch, cell, join, n_joins, facing, n_facing, tie);
    n += layer_ties(cell, layer, n_layers, tie + n);
    n = piece_ties(piece_of, tie, n);
    if (told) reached(arena, tie, n, n_pieces, keeps, told);
    for (int32_t i = 0; i < n_pieces; i++) {
        if (!keeps[i]) continue;
        piece_turn[i] = brought[i];
        tie[n++] = (TurnTie){TURN_FIXED, i, brought[i], ROLL_TURNS_HOLD, ROLL_TURNS_HOLD};
    }
    rep.ties = n;
    /* two tries, one from nothing and one from the numbers the pieces bring, and the best mix of them */
    int status = TurnFit_solve(arena, n_pieces, tie, n, ROLL_TURNS_FIRST_STEP, ROLL_TURNS_ROUNDS, ROLL_TURNS_CUTS_MAX, log, piece_turn, &rep.fresh);
    for (int32_t i = 0; i < n_pieces; i++) if (brought[i] == ROLL_NO_TURN) brought[i] = piece_turn[i];
    if (status == 0) status = TurnFit_improve(arena, n_pieces, tie, n, NULL, ROLL_TURNS_CUTS_MAX, log, brought, &rep.brought);
    if (status == 0) status = TurnFit_improve(arena, n_pieces, tie, n, brought, ROLL_TURNS_CUTS_MAX, log, piece_turn, &rep.best);
    if (rep.fresh.stopped_early || rep.brought.stopped_early || rep.best.stopped_early) status = -1;
    if (status == 0) measure(patch, join, n_joins, layer, n_layers, piece_turn, &rep);
    Arena_restore(arena, mark);
    if (report) *report = rep;
    return status;
}

/* ---------------------------------------------------------------- selftest */

static uint32_t rnd(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

/* A sheet of 12 turns, 16 columns of patches a turn and 4 down, in pieces of 24 columns.  Open joins at the pieces' ends
 * (every fourth points to the wrong turn).  Every patch meets the one a turn further in; one layer in nine is missing, then
 * it meets the next but one; in one of three such cases that sheet lacks in the scan too.  An island: all
 * joins around the middle of piece 4 say that it goes on as piece 5, the layer under it.  Piece SLIP changes layer after two
 * thirds: the rest of it lies where piece SLIP + 1 would, and leaves a hole.  Only the last piece is large enough to keep its
 * number; the others bring useless ones. */
static int test_roll(Arena_T arena)
{
    enum { TURNS = 12, AROUND = 16, DOWN = 4, WIDE = 24, COLS = TURNS * AROUND, N = COLS * DOWN, PIECES = COLS / WIDE, SHIFT = 7,
           SLIP = 2, FROM = 16 };
    const Arena_Mark mark = Arena_save(arena);
    RollPatch *p = ARENA_CALLOC(arena, N, sizeof *p);
    RollJoin *j = ARENA_CALLOC(arena, 4 * N, sizeof *j);
    RollLayer *f = ARENA_CALLOC(arena, N, sizeof *f);
    uint8_t told[PIECES + 1];                               /* one more piece, of which nothing is known */
    int32_t *at = ARENA_ALLOC(arena, N * sizeof *at), truth[PIECES], turn[PIECES + 1];   /* at: the number of a patch's own layer */
    int32_t *on = ARENA_ALLOC(arena, N * sizeof *on);       /* the patch that lies on a place of the sheet, or -1 */
    size_t nj = 0, nf = 0;
    uint32_t s = 7u;
    int bad = 0;
    RollTurnsReport r;
    for (int32_t k = 0; k < PIECES; k++) truth[k] = (int32_t)floor((double)(k * WIDE) / AROUND) + SHIFT;
    for (int32_t i = 0; i < N; i++) on[i] = i;
    for (int32_t i = 0; i < N; i++) {
        const int32_t c = i / DOWN, k = c / WIDE, slip = k == SLIP && c % WIDE >= FROM;
        at[i] = truth[k] + slip;
        p[i] = (RollPatch){k, k == PIECES - 1 ? truth[k] : 100 + k, (float)((c + 0.5) / AROUND - (truth[k] - SHIFT)),
                           (float)(i % DOWN * 300 + 100), k == PIECES - 1 ? 2e6f : 60000.0f};
        if (slip) {
            on[i + AROUND * DOWN] = i;
            on[i] = -1;
        }
    }
    for (int32_t i = 0; i < N; i++) {
        const int32_t c = i / DOWN, k = c / WIDE;
        if (i % DOWN) j[nj++] = (RollJoin){i - 1, i, 0, 1, 4.0f, 250.0f};
        if (c > 0 && c % WIDE) j[nj++] = (RollJoin){i - DOWN, i, 0, 1, 4.0f, 250.0f};
        if (c > 0 && c % WIDE == 0 && k != SLIP + 1)
            j[nj++] = (RollJoin){i - DOWN, i, truth[k] - truth[k - 1] + (rnd(&s) % 4u == 0), 0, 2.0f, 60.0f};
        if (k == 4 && c % WIDE >= 8 && c % WIDE < 14)       /* its angle here is that of piece 5's first columns, a turn less */
            j[nj++] = (RollJoin){i, i + AROUND * DOWN, truth[5] - truth[4] - 1, 0, 1.4f, 60.0f};
        if (on[i] < 0) continue;
        int32_t turns = rnd(&s) % 9u == 0 ? 2 : 1;
        while (i + AROUND * DOWN * turns < N && on[i + AROUND * DOWN * turns] < 0) turns++;
        if (i + AROUND * DOWN * turns >= N) continue;
        const int32_t in = on[i + AROUND * DOWN * turns], seen = turns > 1 && rnd(&s) % 3u == 0 ? turns - 1 : turns;
        f[nf] = (RollLayer){on[i], in, turns - at[in] + at[on[i]], 1, 900.0f, {0.0f}};
        f[nf].chance[seen] = turns > 1 ? 0.7f : 0.95f;
        f[nf++].chance[seen + 1] = turns > 1 ? 0.3f : 0.05f;
    }
    /* the layers speak against the joins of the island and against no other */
    Facing *facing = ARENA_ALLOC(arena, (nf + 1) * sizeof *facing);
    const size_t n_facing = find_facing(p, f, nf, facing);
    int32_t island = 0, unfair = 0;
    for (size_t i = 0; i < nj; i++) {
        const double no = j[i].closed ? 0.0 : against(facing, n_facing, p, &j[i]);
        if (j[i].weight == 1.4f) island += no > 4.0 * ROLL_TURNS_FACING;
        else unfair += no > 0.0;
    }
    if (island != 6 * DOWN || unfair != 0) {
        fprintf(stderr, "  roll_turns: layers against %d of %d joins of an island and %d others\n", (int)island, 6 * DOWN, (int)unfair);
        bad++;
    }
    if (RollTurns_solve(arena, PIECES + 1, p, N, j, nj, f, nf, 1e8, NULL, turn, told, &r) != 0) bad++;
    int32_t wrong = 0;
    for (int32_t k = 0; k < PIECES; k++) wrong += turn[k] != truth[k] || told[k] != 1;
    bad += wrong != 0 || told[PIECES] != 0 || r.held != 1 || r.layers[0] < 0.8 || r.joins_kept <= 0.0 || r.joins_kept >= 1.0;
    const int held = r.held;
    const double right = r.layers[0], joins = r.joins_kept;
    p[0].piece = PIECES;
    bad += RollTurns_solve(arena, PIECES, p, N, j, nj, f, nf, 1e8, NULL, turn, told, &r) != -1;
    bad += RollTurns_solve(arena, 0, NULL, 0, NULL, 0, NULL, 0, 1e8, NULL, NULL, NULL, &r) != 0;
    fprintf(stderr, "  roll_turns: %d of %d pieces wrong, held %d, contacts right %.3f, joins %.3f\n", (int)wrong,
            (int)PIECES, held, right, joins);
    Arena_restore(arena, mark);
    return bad;
}

int RollTurns_selftest(void)
{
    Arena_T arena = Arena_new();
    const int bad = test_roll(arena);
    Arena_dispose(&arena);
    fprintf(stderr, "  roll_turns selftest: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
