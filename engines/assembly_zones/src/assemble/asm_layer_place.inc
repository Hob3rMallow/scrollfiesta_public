



































#include "../common/l1sync.h"

#define ALA_PLACE_UNITS 1000.0      /* of the solver a unit of log odds */
#define ALA_PLACE_SURE_SIDE 0.2     /* the least mean |normal . direction from the axis| that tells the outer side */
#define ALA_PLACE_LEAST_PRICE .01   /* log odds (NET): a join that agrees is worth this much at least, so a patch on joins of no price stays where nothing speaks against it */
#define ALA_PLACE_REACH 2.0         /* pitches: how far apart two patches with nothing between them count as neighbours (u) */

/* VESUVIUS_LAYER_SECOND (asm_layer_second.inc) */
#define ALA_SECOND_MOST 40          /* rounds at most; they end when no price grows any more */
#define ALA_SECOND_ROUNDS 40        /* the same, unless given */
#define ALA_SECOND_HALF 3.0         /* log odds of refused joins at which a place speaks with half its weight, unless given */
#define ALA_SECOND_TOP 9.2          /* the largest log odds a table gives */
#define ALA_SECOND_LEAST .01        /* log odds: less is no change of price */
typedef struct AlaSecond { size_t pairs, places, dearer, refused, moved; } AlaSecond;   /* a round: contradicted pairs in one piece, their places, pairs that got dearer; then joins not in force, patches with another number */

#define ALA_ZONE_MOST 20            /* VESUVIUS_LAYER_ZONES (asm_layer_zones.inc): rounds at most; they end when the numbers have settled */
#define ALA_ZONE_ROUNDS 6           /* the same, unless given */
#define ALA_ZONE_TURNS 3.0          /* turns from one centre to the next, unless given */
#define ALA_ZONE_HEIGHT 1792.0      /* vox, the same along the height: 14 cubes */
#define ALA_ZONE_LEAN 1000.0        /* pairs at the box's own rate added to every place, unless given */
#define ALA_ZONE_NEAR 1.0           /* pitches: neighbours from here ... */
#define ALA_ZONE_FAR 2.5            /* ... to here tell how rare a second turn is */
#define ALA_ZONE_RAYS 5             /* rays that must have seen them */
#define ALA_ZONE_STILL 1e-3         /* of the area: the numbers have settled when patches with no more than this change theirs */
typedef struct AlaZone { size_t one, two, moved, refused; double least, mean, most, share; } AlaZone;   /* a round: neighbours one turn apart, two apart; patches with another number, joins not in force; the prices; the moved patches' share of the area */

typedef struct AlaPlace {
    double stack, beyond, least, reach, attach; /* VESUVIUS_LAYER_PLACE; reach 0: ALA_PLACE_REACH */
    size_t weak, weak_class[6]; int32_t weak_rounds, left[2], attached;               /* joins of weak ties opened; what the flow solver had to do; small groups tied on again */
    size_t links, opened, opened_class[6], witless;       /* joins asked; opened; without a witness (left as they are) */
    size_t against;                                       /* no candidates: more likely wrong than right by the table (ODDS) */
    const char *ask; size_t nameless;                     /* where the questions go for one numbering of several boxes (asm_layer_names.inc), or NULL; patches without a name, left out there */
    size_t pairs, twice, unsure, sideless, short_of;      /* pairs with an order; one sheet found twice; no odds; no side; still too close */
    int64_t cost[2]; int turn; double pitch, seconds;
    int net; size_t net_cut, net_class[6];                /* VESUVIUS_LAYER_NET; joins opened because the joins alone would number their patches otherwise */
    double second, second_half; int second_rounds, second_done; AlaSecond second_at[ALA_SECOND_MOST];   /* VESUVIUS_LAYER_SECOND: x, q, n; rounds looked at */
    double zone, zone_turns, zone_height, zone_lean; int zone_rounds, zone_done, zone_settled; AlaZone zone_at[ALA_ZONE_MOST]; const char *zone_table;   /* VESUVIUS_LAYER_ZONES: k, the centres' distances, lean, rounds; rounds made, whether they settled; where the centres go, or NULL */
} AlaPlace;

/* "s", "s,u", "s,u,t", "s,u,t,r" or "s,u,t,r,m": 0 < s <= 1000, 0 <= u <= 10, 0 <= t <= 1000, 1 <= r <= 10, 0 <= m <= 1e12; 0 and nothing written for anything else */
static int ala_place_read(const char *env, double *stack, double *beyond, double *least, double *reach, double *attach)
{
    char *end = NULL; if (!env || !*env) return 0;
    double s = strtod(env, &end), u = 0, t = 0, r = ALA_PLACE_REACH, m = 0;
    if (end == env || !(s > 0) || s > 1000) return 0;
    if (*end == ',') { const char *next = end+1; u = strtod(next, &end); if (end == next || !(u >= 0) || u > 10) return 0; }
    if (*end == ',') { const char *next = end+1; t = strtod(next, &end); if (end == next || !(t >= 0) || t > 1000) return 0; }
    if (*end == ',') { const char *next = end+1; r = strtod(next, &end); if (end == next || !(r >= 1) || r > 10) return 0; }
    if (*end == ',') { const char *next = end+1; m = strtod(next, &end); if (end == next || !(m >= 0) || m > 1e12) return 0; }
    if (*end) return 0;
    *stack = s; *beyond = u; *least = t; *reach = r; *attach = m; return 1;
}

/* The logarithm of the odds that two patches `gap` pitches apart are different sheets, the outer one further out.  Below 0 they
 * are more likely one sheet found twice.  `order` counts the surfaces met on the way (1: nothing between), `hits` the rays. */
static double ala_place_pair_odds(double gap, int order, int hits)
{
    static const double at[7] = {.38, .54, .69, .85, 1., 1.2, 1.5}, z[7] = {-.9, .1, 1.3, 2.4, 2.9, 3.2, 3.5};
    double q = gap < .31 ? -2.4 : z[6]; if (!(gap >= 0)) return 0;
    if (gap >= .31 && gap < at[0]) q = z[0];
    for (int k = 0; k < 6; k++) if (gap >= at[k] && gap < at[k+1]) q = z[k]+(z[k+1]-z[k])*(gap-at[k])/(at[k+1]-at[k]);
    if (order > 1) q = gap < 1 ? fmax(q, 0) : 4;
    return hits < 5 ? fmin(q, 2.3) : q;
}

/* The weights the box set itself (asm_layer_self.inc), by distance in pitches and number of rays that hit: above 0 the logarithm of the odds that the outer
 * patch is further out, below 0 that both are one sheet found twice, 0 when neither is likelier than not. */
enum { ALA_SELF_ROWS = 17, ALA_SELF_HITS = 6 };
static const double ala_self_distance[ALA_SELF_ROWS] = {0, .2, .31, .38, .46, .54, .61, .7, .78, .87, .96, 1.04, 1.22, 1.48, 1.83, 2.35, 3.13};
static const int ala_self_hits[ALA_SELF_HITS] = {0, 3, 6, 12, 25, 60};
static struct { int on; double z[ALA_SELF_ROWS][ALA_SELF_HITS]; } ala_self_pairs;

static void ala_self_cell(double gap, int hits, int *row, int *col)
{
    *row = *col = 0;
    while (*row+1 < ALA_SELF_ROWS && gap >= ala_self_distance[*row+1]) (*row)++;
    while (*col+1 < ALA_SELF_HITS && hits >= ala_self_hits[*col+1]) (*col)++;
}

/* the odds of a pair, by the box's own weights when it has set them */
static double ala_place_weight(const AsmLayerPair *l, double pitch)
{
    double gap = l->d_median/pitch; int row = 0, col = 0; if (!ala_self_pairs.on) return ala_place_pair_odds(gap, l->k, l->count);
    if (!(gap >= 0)) return 0;
    ala_self_cell(gap, l->count, &row, &col); return ala_self_pairs.z[row][col];
}

/* out[c]: how squarely chart c's normals point away from the axis, -1..1 (every fourth vertex) */
static void ala_place_outward(const AsmRun *run, const AlaAxis *ax, double *out, int workers)
{
    int total = (int)run->n_charts, ci = 0;
#pragma omp parallel for schedule(dynamic,256) num_threads(workers)
    for (ci = 0; ci < total; ci++) {
        const AsmChart *C = run->charts+ci; double sum = 0; size_t n = 0; out[ci] = 0;
        if (!C->xyz || !C->nrm) continue;
        for (size_t v = 0; v < C->nv; v += 4) {
            double cy = 0, cx = 0, y = C->xyz[3*v+1], x = C->xyz[3*v+2]; ala_axis_at(ax, C->xyz[3*v], &cy, &cx); y -= cy; x -= cx;
            double r = hypot(y, x); if (r > 1e-6) { sum += (C->nrm[3*v+1]*y+C->nrm[3*v+2]*x)/r; n++; }
        }
        if (n) out[ci] = sum/(double)n;
    }
}

/* the angle of one place of chart c about the axis, in turns, continuous over the chart (its mean angle theta in radians) */
static double ala_place_turns(const AlaAxis *ax, double theta, double z, double y, double x)
{
    double cy = 0, cx = 0; ala_axis_at(ax, z, &cy, &cx);
    return (theta+ala_wrap_angle(atan2(y-cy, x-cx)-theta))/(2*ALA_PI);
}

#include "asm_layer_outward.inc"

static int ala_place_double_order(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return a < b ? -1 : a > b; }

/* What the one solve is asked, before anything has a price: the joins offered and the pairs of patches measured over each other. */
typedef struct AlaPlaceAsk {
    size_t links, pairs, witless;   /* joins asked; pairs; joins without a witness (left as they are) */
    size_t *link, *pair;            /* their relation; their layer pair */
    int32_t *turns;                 /* links+pairs of them: turns about the axis from the first patch to the second, by the angle alone */
    double *side;                   /* pairs: above 0 the second patch is the outer one; its size says how surely */
    double pitch;                   /* vox: the median distance of patches with nothing between them */
int bad; /* the outer sides could not be solved for */ } AlaPlaceAsk;

/* the joins of allowed[] between charts of mask[], and every pair of such charts over each other */
static void ala_place_gather(Arena_T arena, const AsmRun *run, const uint8_t *mask, const AlaAxis *ax, int workers, const uint8_t *allowed, AlaPlaceAsk *q)
{
    size_t nc = run->n_charts, nr = run->n_rels, nl = run->n_layers, nd = 0; memset(q, 0, sizeof *q);
    q->link = ARENA_ALLOC(arena, (nr+1)*sizeof *q->link); q->pair = ARENA_ALLOC(arena, (nl+1)*sizeof *q->pair);
    q->turns = ARENA_ALLOC(arena, (nr+nl+1)*sizeof *q->turns); q->side = ARENA_ALLOC(arena, (nl+1)*sizeof *q->side);
    Arena_Mark mark = Arena_save(arena);
    double *theta = ARENA_ALLOC(arena, nc*sizeof *theta), *out = ARENA_ALLOC(arena, nc*sizeof *out); uint8_t *have = ARENA_ALLOC(arena, nc);
    ala_chart_angles(run, ax, theta, have, workers); ala_place_outward(run, ax, out, workers);
    if (ala_outward.u > 0 && ala_outward_hand_on(arena, run, mask, allowed, workers, out)) q->bad = 1;   /* VESUVIUS_LAYER_OUTWARD */
    /* the pitch: patches with nothing between them */
    double *d = ARENA_ALLOC(arena, (nl ? nl : 1)*sizeof *d);
    for (size_t i = 0; i < nl; i++) { const AsmLayerPair *l = run->layers+i; if (l->k <= 1 && l->count >= 5 && ala_stack_pair(run, l, mask) && isfinite(l->d_median)) d[nd++] = l->d_median; }
    if (nd) qsort(d, nd, sizeof *d, ala_place_double_order);
    q->pitch = nd ? d[nd/2] : 1;
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i; if (!allowed[i] || ala_class(run, r, mask) < 0) continue;
        const AsmChart *A = run->charts+r->a, *B = run->charts+r->b; const AsmCorr *c = run->corr+r->corr_first; double sum = 0; int n = 0;
        for (int32_t k = 0; k < r->corr_count; k += (r->corr_count+7)/8) {
            if (c[k].va < 0 || c[k].vb < 0 || (size_t)c[k].va >= A->nv || (size_t)c[k].vb >= B->nv || !A->xyz || !B->xyz) continue;
            const float *u = A->xyz+3*c[k].va, *v = B->xyz+3*c[k].vb;
            sum += ala_place_turns(ax, theta[r->b], v[0], v[1], v[2])-ala_place_turns(ax, theta[r->a], u[0], u[1], u[2]); n++;
        }
        if (!n) { q->witless++; continue; }
        q->turns[q->links] = have[r->a] && have[r->b] ? (int32_t)lround(sum/n) : 0; q->link[q->links++] = i;
    }
    for (size_t i = 0; i < nl; i++) {
        const AsmLayerPair *l = run->layers+i; if (!ala_stack_pair(run, l, mask)) continue;
        int32_t a = l->a, b = l->b, w = 0; const AsmChart *A = run->charts+a, *B = run->charts+b;
        if (have[a] && have[b] && l->hit_count > 0 && l->hit_first >= 0 && (size_t)l->hit_first+(size_t)l->hit_count <= run->n_layer_hits) {
            const AsmLayerHit *h = run->layer_hits+l->hit_first+l->hit_count/2;
            if (h->a == a && h->b == b && h->va >= 0 && (size_t)h->va < A->nv && h->fb >= 0 && (size_t)h->fb < B->nf && A->xyz && B->xyz) {
                const float *u = A->xyz+3*h->va, *v = B->xyz+3*B->faces[3*h->fb];
                w = (int32_t)lround(ala_place_turns(ax, theta[b], v[0], v[1], v[2])-ala_place_turns(ax, theta[a], u[0], u[1], u[2]));
            }
        }
        q->side[q->pairs] = l->side*(l->nsign ? (out[a]+(l->nsign < 0 ? -1 : 1)*out[b])/2 : out[a]);
        q->turns[q->links+q->pairs] = w; q->pair[q->pairs++] = i;
    }
    Arena_restore(arena, mark);
}

/* The sum the solve makes least: relation e says number[b]-number[a] = step - sense*turns; every number above costs up, every one below dn.
 * nigh: what a pair is to the zones (ala_zone_near); turn, height: where each patch lies, its mean angle in turns and its mean height, or NULL (no zones). */
typedef struct AlaPlaceSum { size_t m; int32_t *a, *b, *turns; int8_t *step; double *up, *dn; uint8_t *nigh; const double *turn, *height; } AlaPlaceSum;

static void ala_place_sum_make(Arena_T arena, size_t most, AlaPlaceSum *s)
{
    size_t n = most+1; memset(s, 0, sizeof *s); s->a = ARENA_ALLOC(arena, n*sizeof *s->a); s->b = ARENA_ALLOC(arena, n*sizeof *s->b); s->turns = ARENA_ALLOC(arena, n*sizeof *s->turns);
    s->step = ARENA_ALLOC(arena, n); s->up = ARENA_ALLOC(arena, n*sizeof *s->up); s->dn = ARENA_ALLOC(arena, n*sizeof *s->dn); s->nigh = ARENA_CALLOC(arena, n, 1);
}

/* join k says that its two patches have one number */
static void ala_place_add_join(const AsmRun *run, const AlaPlaceAsk *q, size_t k, double price, AlaPlaceSum *s)
{
    const AsmRelation *r = run->rels+q->link[k]; size_t m = s->m++;
    s->a[m] = r->a; s->b[m] = r->b; s->step[m] = 0; s->turns[m] = q->turns[k]; s->up[m] = s->dn[m] = price; s->nigh[m] = 0;
}

/* pair k, z > 0: the outer patch is at least one number higher (every number beyond one costs `beyond`); z < 0: both have one number */
static void ala_place_add_pair(const AsmRun *run, const AlaPlaceAsk *q, size_t k, double z, double beyond, AlaPlaceSum *s)
{
    const AsmLayerPair *l = run->layers+q->pair[k]; int32_t w = q->turns[q->links+k]; int swap = z > 0 && q->side[k] < 0; size_t m = s->m++;
    s->a[m] = swap ? l->b : l->a; s->b[m] = swap ? l->a : l->b; s->turns[m] = swap ? -w : w; s->step[m] = z > 0; s->dn[m] = fabs(z); s->up[m] = z > 0 ? beyond : -z; s->nigh[m] = 0;
}

/* what a number beyond one costs a pair (PLACE's u): only when nothing was seen between the two and they lie near each other */
static double ala_place_beyond(const AlaPlace *st, const AsmLayerPair *l, double pitch)
{ return l->k <= 1 && l->d_median <= (st->reach > 0 ? st->reach : ALA_PLACE_REACH)*pitch ? st->beyond*st->stack*2.1 : 0; }

static int32_t ala_place_target(const AlaPlaceSum *s, size_t e, int sense) { return s->step[e]-(sense < 0 ? -s->turns[e] : s->turns[e]); }

/* x[0..nc): the numbers that cost least.  sense 1: a turn along the sheet leads one sheet out, -1: one sheet in.  0, or -1 */
static int ala_place_solve(Arena_T arena, size_t nc, const AlaPlaceSum *s, int sense, int32_t *x, L1SyncStats *ls, int32_t left[2])
{
    if (s->m > INT32_MAX/2 || nc > INT32_MAX/2) return -1;
    Arena_Mark mark = Arena_save(arena); int32_t *t = ARENA_ALLOC(arena, (s->m+1)*sizeof *t); for (size_t e = 0; e < s->m; e++) t[e] = ala_place_target(s, e, sense);
    int rc = L1Sync_solve_large((int32_t)nc, (int32_t)s->m, s->a, s->b, t, s->up, s->dn, ALA_PLACE_UNITS, -1, x, ls, left); Arena_restore(arena, mark); return rc ? -1 : 0;
}

/* One solve of the sum: number[] of every patch, and of its first `links` relations, the joins, keep[]: 1 stays, 0 its patches got different numbers, 2 a weak tie
 * (st->least), 3 the joins alone would number them otherwise (st->net).  size[]: the patches' areas, for st->attach, or NULL.  only: 0, or the one way round to solve for
 * (st->cost stays, st->short_of is counted anew).  0, or -1 when a solver failed. */
static int ala_place_numbers(Arena_T arena, size_t nc, const AlaPlaceSum *s, size_t links, const double *size, AlaPlace *st, int only, int32_t *number, uint8_t *keep)
{
    Arena_Mark mark = Arena_save(arena); int rc = 0; int32_t *x[2] = {ARENA_ALLOC(arena, (nc+1)*sizeof **x), ARENA_ALLOC(arena, (nc+1)*sizeof **x)}; L1SyncStats ls[2]; memset(ls, 0, sizeof ls);
    for (int d = 0; d < 2 && !rc; d++) { if (only && (only < 0) != d) continue; rc = ala_place_solve(arena, nc, s, d ? -1 : 1, x[d], ls+d, st->left); if (!only) st->cost[d] = ls[d].objective; }
    if (!rc) {
        int d = only ? only < 0 : ls[1].objective < ls[0].objective; st->turn = d ? -1 : 1; memcpy(number, x[d], nc*sizeof *number); if (only) st->short_of = 0;
        for (size_t e = 0; e < s->m; e++) {
            int32_t want = ala_place_target(s, e, st->turn), got = number[s->b[e]]-number[s->a[e]];
            if (e < links) keep[e] = got == want; else st->short_of += s->step[e] && got < want;
        }
    }
    if (!rc && st->net && links) {   /* the numbers the joins alone would give */
        int32_t *alone = ARENA_ALLOC(arena, (nc+1)*sizeof *alone), *want = ARENA_ALLOC(arena, (links+1)*sizeof *want); double *w = ARENA_ALLOC(arena, (links+1)*sizeof *w); L1SyncStats ns;
        for (size_t e = 0; e < links; e++) { want[e] = ala_place_target(s, e, st->turn); w[e] = keep[e] ? fmax(s->up[e], ALA_PLACE_LEAST_PRICE) : s->up[e]; }
        if (L1Sync_solve_large((int32_t)nc, (int32_t)links, s->a, s->b, want, w, w, ALA_PLACE_UNITS, -1, alone, &ns, NULL)) rc = -1;
        for (size_t e = 0; !rc && e < links; e++) if (keep[e] && alone[s->b[e]]-alone[s->a[e]] != want[e]) keep[e] = 3;
    }
    if (!rc && st->least > 0) {   /* the groups these joins make: those that hang on less than `least` come apart there */
        int32_t *label = ARENA_ALLOC(arena, (nc+1)*sizeof *label), *a = ARENA_ALLOC(arena, (links+1)*sizeof *a), *b = ARENA_ALLOC(arena, (links+1)*sizeof *b);
        double *up = ARENA_ALLOC(arena, (links+1)*sizeof *up); size_t kept = 0;
        for (size_t e = 0; e < links; e++) if (keep[e] == 1) { a[kept] = s->a[e]; b[kept] = s->b[e]; up[kept++] = s->up[e]; }
        if (L1Sync_tied((int32_t)nc, (int32_t)kept, a, b, up, ALA_PLACE_UNITS, st->least, label, &st->weak_rounds)) rc = -1;
        if (!rc && st->attach > 0 && size && L1Sync_attach((int32_t)nc, (int32_t)kept, a, b, up, ALA_PLACE_UNITS, size, st->attach, label, &st->attached)) rc = -1;
        for (size_t e = 0; !rc && e < links; e++) if (keep[e] == 1 && label[s->a[e]] != label[s->b[e]]) keep[e] = 2;
    }
    Arena_restore(arena, mark); return rc;
}

#include "asm_layer_second.inc"
#include "asm_layer_zones.inc"

/* What the sum decides, as ala_place_numbers leaves it, after the further rounds of VESUVIUS_LAYER_ZONES and VESUVIUS_LAYER_SECOND if any are asked for.  0, or -1 when a solver failed. */
static int ala_place_decide(Arena_T arena, size_t nc, const AlaPlaceSum *s, size_t links, const double *size, AlaPlace *st, int32_t *number, uint8_t *keep)
{
    if (ala_place_numbers(arena, nc, s, links, size, st, 0, number, keep)) return -1;
    Arena_Mark mark = Arena_save(arena); AlaPlaceSum own = *s; int rc = 0;                   /* the caller's sum stays as it was asked */
    if (st->zone > 0 && st->stack > 0 && s->turn && s->height) { own.up = ARENA_ALLOC(arena, (s->m+1)*sizeof *own.up); memcpy(own.up, s->up, s->m*sizeof *own.up); rc = ala_zone_rounds(arena, nc, &own, links, size, st, number, keep); }
    if (!rc && st->second > 0 && st->stack > 0) rc = ala_second_rounds(arena, nc, &own, links, size, st, number, keep);
    Arena_restore(arena, mark); return rc;
}

static int ala_ask_write(const char *path, const AsmRun *run, const uint8_t *mask, const AlaPlaceSum *s, size_t links, const AlaPlace *st, size_t *nameless);   /* asm_layer_names.inc */

/* number[] of every chart of mask[], and in allowed[] (which holds the candidates on entry) only the joins whose two charts agree.
 * cost of a join: ala_odds with `price`.  0, or -1 when a solver failed or st->ask could not be written (the case ends then). */
static int ala_place_cuts(Arena_T arena, const AsmRun *run, const uint8_t *mask, const AlaAxis *ax, const double price[ALA_ODDS],
                          int workers, uint8_t *allowed, int32_t *number, AlaPlace *st)
{
    double started = ves_clock_sec(); size_t nc = run->n_charts, nr = run->n_rels; Arena_Mark mark = Arena_save(arena); if (!nc) return 0;
    for (size_t i = 0; i < nr; i++) if (allowed[i] && ala_class(run, run->rels+i, mask) >= 0 && ala_given_at(run, run->rels+i) < 0) { allowed[i] = 0; st->against++; }
    AlaPlaceAsk q; ala_place_gather(arena, run, mask, ax, workers, allowed, &q); if (q.bad) { Arena_restore(arena, mark); return -1; }
    st->pitch = q.pitch; st->witless += q.witless; st->links = q.links;
    AlaPlaceSum s; ala_place_sum_make(arena, q.links+q.pairs, &s);
    double saved[ALA_ODDS]; memcpy(saved, ala_odds_table, sizeof saved); memcpy(ala_odds_table, price, sizeof saved);
    for (size_t k = 0; k < q.links; k++) { const AsmRelation *r = run->rels+q.link[k]; ala_place_add_join(run, &q, k, ala_odds(run, r, ala_class(run, r, mask)), &s); }
    memcpy(ala_odds_table, saved, sizeof saved);
    for (size_t k = 0; k < q.pairs; k++) {
        const AsmLayerPair *l = run->layers+q.pair[k]; double z = ala_place_weight(l, q.pitch)*st->stack;
        if (fabs(z) < .05*st->stack) { st->unsure++; continue; }
        if (z > 0 && !(fabs(q.side[k]) >= ALA_PLACE_SURE_SIDE)) { st->sideless++; continue; }
        if (z < 0) st->twice++; else st->pairs++;
        ala_place_add_pair(run, &q, k, z, ala_place_beyond(st, l, q.pitch), &s); if (z > 0 && st->zone > 0) s.nigh[s.m-1] = ala_zone_near(st, l, q.pitch);
    }
    if (st->zone > 0) {   /* where every patch lies */
        double *turn = ARENA_ALLOC(arena, nc*sizeof *turn), *height = ARENA_ALLOC(arena, nc*sizeof *height); uint8_t *have = ARENA_ALLOC(arena, nc); ala_chart_angles(run, ax, turn, have, workers); ala_zone_heights(run, height, workers);
        for (size_t c = 0; c < nc; c++) turn[c] /= 2*ALA_PI;
        s.turn = turn; s.height = height;
    }
    double *size = NULL; if (st->attach > 0 || st->zone > 0) { size = ARENA_ALLOC(arena, nc*sizeof *size); for (size_t c = 0; c < nc; c++) size[c] = mask[c] ? run->charts[c].area3d : 0; }
    uint8_t *keep = ARENA_ALLOC(arena, q.links+1); int rc = ala_place_decide(arena, nc, &s, q.links, size, st, number, keep);
    for (size_t e = 0; !rc && e < q.links; e++) if (keep[e] != 1) {
        int cls = ala_class(run, run->rels+q.link[e], mask); if (cls < 0 || cls > 5) cls = 1;
        allowed[q.link[e]] = 0; if (keep[e] == 3) { st->net_cut++; st->net_class[cls]++; } else if (keep[e]) { st->weak++; st->weak_class[cls]++; } else { st->opened++; st->opened_class[cls]++; }
    }
    if (!rc && st->ask) rc = ala_ask_write(st->ask, run, mask, &s, q.links, st, &st->nameless);
    Arena_restore(arena, mark); st->seconds = ves_clock_sec()-started; return rc;
}

/* <dir>/layer_place.csv: chart,number,area.  0 when written. */
static int ala_place_write(const char *dir, const AsmRun *run, const uint8_t *mask, const int32_t *number)
{
    char path[2048]; snprintf(path, sizeof path, "%s/layer_place.csv", dir); FILE *fp = fopen(path, "wb"); if (!fp) return -1;
    int io = fputs("chart,number,area\n", fp) >= 0;
    for (size_t c = 0; c < run->n_charts; c++) if (mask[c]) io &= fprintf(fp, "%zu,%d,%.9g\n", c, (int)number[c], run->charts[c].area3d) >= 0;
    if (fclose(fp)) io = 0; return io ? 0 : -1;
}
