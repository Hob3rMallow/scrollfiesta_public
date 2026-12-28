






















enum { ALA_SELF_FOLDS = 5, ALA_SELF_ROUNDS = 10, ALA_SELF_BLOCK = 4096, ALA_SELF_FIRM = 64, ALA_SELF_UNREST = 32, ALA_SELF_STATES = ALA_SELF_FIRM*ALA_SELF_UNREST, ALA_SELF_TURNS = 1000 };
#define ALA_SELF_LABEL 2.0          /* log odds: the least that must hold a patch before a label counts */
#define ALA_SELF_LEAST 4.0          /* patches tied by so much move as one group */
#define ALA_SELF_START_JOIN 3.0     /* log odds of every join before anything is known */
#define ALA_SELF_START_PAIR 2.0     /* and of every pair from ALA_SELF_START_GAP pitches up */
#define ALA_SELF_START_GAP .61
#define ALA_SELF_CASES 20.0         /* so many cases of the row's average are added to every cell, of its neighbour's to every row */
#define ALA_SELF_SPREAD 2.0         /* the regression expects a standard deviation of a measure to change the log odds by about this much */
#define ALA_SELF_CLEAR_GAP .78        /* pitches: pairs from here up are different sheets nearly always; they tell where the rest is disturbed */
#define ALA_SELF_FEW 10             /* labels: with fewer right or wrong ones every join gets one price */

typedef struct AlaSelf {
    int rounds; double least;                                                           /* VESUVIUS_LAYER_SELF */
    size_t joins, pairs, told[ALA_SELF_ROUNDS], wrong[ALA_SELF_ROUNDS], pairs_told[ALA_SELF_ROUNDS], pairs_wrong[ALA_SELF_ROUNDS], against;
    int steps[ALA_SELF_ROUNDS], turn; double moved[ALA_SELF_ROUNDS], seconds;          /* turns of ala_self_doubt; mean change of a join's price */
    double miss[3], pairs_miss[3];                                                      /* how often the rest is mistaken about a join, about a pair (ala_self_miss) */
} AlaSelf;

/* "n" or "n,t": 1 <= n <= 10, 0 < t <= 1000; 0 and nothing written for anything else */
static int ala_self_read(const char *env, int *rounds, double *least)
{
    char *end = NULL; if (!env || !*env) return 0;
    long n = strtol(env, &end, 10); double t = ALA_SELF_LABEL; if (end == env || n < 1 || n > ALA_SELF_ROUNDS) return 0;
    if (*end == ',') { const char *next = end+1; t = strtod(next, &end); if (end == next || !(t > 0) || t > 1000) return 0; }
    if (*end) return 0;
    *rounds = (int)n; *least = t; return 1;
}

static void ala_self_drop(void)
{ memset(&ala_self_price, 0, sizeof ala_self_price); memset(&ala_self_pairs, 0, sizeof ala_self_pairs); free(ala_climbs.two); ala_climbs.two = NULL; ala_climbs.n = 0; }

/* the fold join or pair k is left out in */
static uint8_t ala_self_fold(int round, int pair, size_t k)
{
    uint64_t h = ((uint64_t)k+1)*0x9E3779B97F4A7C15ull+(uint64_t)round*0xD1B54A32D192ED03ull+(uint64_t)pair*0x8CB92BA72F3D8DD7ull;
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27; h *= 0x94D049BB133111EBull; h ^= h >> 31; return (uint8_t)(h%ALA_SELF_FOLDS);
}

/* What a fold's solve says of what was left out: how many numbers beyond its own word its second patch lies (a pair's word: the outer one is one
 * higher), and what holds the two patches: the cheaper of moving either alone, and of moving either's whole group (HUGE_VAL: one group). */
typedef struct AlaSelfSays { int32_t *off; double *alone, *group; } AlaSelfSays;

static double ala_self_cost(double up, double dn, int32_t r) { return r > 0 ? up*r : -dn*r; }

/* join[], pair[]: the prices, 0 = not offered; fold[] of links+pairs.  sense: which way a turn leads.  0, or -1 */
static int ala_self_ask(const AsmRun *run, const AlaPlaceAsk *q, const AlaPlace *place, const double *join, const double *pair, const uint8_t *fold, int f, int sense, const AlaSelfSays *says)
{
    size_t nc = run->n_charts, links = q->links, all = links+q->pairs, joins = 0, kept = 0; Arena_T arena = Arena_new(); AlaPlaceSum s, one; L1SyncStats ls; int32_t left[2] = {0, 0};
    memset(&ls, 0, sizeof ls); ala_place_sum_make(arena, all, &s); ala_place_sum_make(arena, 1, &one);
    for (size_t k = 0; k < links; k++) if (fold[k] != f && join[k] > 0) ala_place_add_join(run, q, k, join[k], &s);
    joins = s.m;
    for (size_t k = 0; k < q->pairs; k++) if (fold[links+k] != f && fabs(pair[k]) > 0) ala_place_add_pair(run, q, k, pair[k], ala_place_beyond(place, run->layers+q->pair[k], q->pitch), &s);
    int32_t *x = ARENA_ALLOC(arena, nc*sizeof *x), *label = ARENA_ALLOC(arena, nc*sizeof *label), *ta = ARENA_ALLOC(arena, (joins+1)*sizeof *ta), *tb = ARENA_ALLOC(arena, (joins+1)*sizeof *tb);
    double *tw = ARENA_ALLOC(arena, (joins+1)*sizeof *tw), *push[4]; for (int k = 0; k < 4; k++) push[k] = ARENA_CALLOC(arena, nc, sizeof *push[k]);   /* a patch up, down; its group up, down */
    int rc = ala_place_solve(arena, nc, &s, sense, x, &ls, left);
    for (size_t e = 0; !rc && e < joins; e++) if (x[s.b[e]]-x[s.a[e]] == ala_place_target(&s, e, sense)) { ta[kept] = s.a[e]; tb[kept] = s.b[e]; tw[kept++] = s.up[e]; }
    if (!rc && L1Sync_tied((int32_t)nc, (int32_t)kept, ta, tb, tw, ALA_PLACE_UNITS, ALA_SELF_LEAST, label, NULL)) rc = -1;
    for (size_t e = 0; !rc && e < s.m; e++) {
        int32_t a = s.a[e], b = s.b[e], r = x[b]-x[a]-ala_place_target(&s, e, sense), ga = label[a], gb = label[b];
        double now = ala_self_cost(s.up[e], s.dn[e], r), more = ala_self_cost(s.up[e], s.dn[e], r+1)-now, less = ala_self_cost(s.up[e], s.dn[e], r-1)-now;
        push[0][b] += more; push[1][b] += less; push[0][a] += less; push[1][a] += more;
        if (ga != gb) { push[2][gb] += more; push[3][gb] += less; push[2][ga] += less; push[3][ga] += more; }
    }
    for (size_t k = 0; !rc && k < all; k++) if (fold[k] == f) {
        one.m = 0; if (k < links) ala_place_add_join(run, q, k, 1, &one); else ala_place_add_pair(run, q, k-links, 1, 0, &one);
        int32_t a = one.a[0], b = one.b[0], ga = label[a], gb = label[b]; says->off[k] = x[b]-x[a]-ala_place_target(&one, 0, sense);
        says->alone[k] = fmin(fmin(push[0][a], push[1][a]), fmin(push[0][b], push[1][b]));
        says->group[k] = ga == gb ? HUGE_VAL : fmin(fmin(push[2][ga], push[3][ga]), fmin(push[2][gb], push[3][gb]));
    }
    Arena_dispose(&arena); return rc;
}

/* ---- the regression ------------------------------------------------------------------ */

/* The labels' surprise at c, plus what holds c: sum of many[i] (log(1+exp(z))-wrong[i]*z), z = c.row, plus half of hold[k] c[k]^2.  wrong[]: the chance that the row's
 * label is "wrong", 0 to 1; below 0 the row does not count.  many: how often each row counts (NULL: once).  K measures a row, at most ALA_SELF_TERMS.
 * grad and hess (lower triangle by rows) when not NULL.  part: 1+K+K(K+1)/2 numbers a block of rows. */
static double ala_self_surprise(const float *row, int K, const float *wrong, const double *many, size_t n, int workers, const double *c, const double *hold, double *part, double *grad, double *hess)
{
    int blocks = (int)((n+ALA_SELF_BLOCK-1)/ALA_SELF_BLOCK), b = 0; const size_t P = (size_t)(1+K+K*(K+1)/2); double sum = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic,1)
    for (b = 0; b < blocks; b++) {
        double *p = part+(size_t)b*P; memset(p, 0, P*sizeof *p); size_t from = (size_t)b*ALA_SELF_BLOCK, to = from+ALA_SELF_BLOCK < n ? from+ALA_SELF_BLOCK : n;
        for (size_t i = from; i < to; i++) {
            const float *v = row+i*(size_t)K; double z = 0, y = (double)wrong[i], m = many ? many[i] : 1; if (y < 0) continue;
            for (int k = 0; k < K; k++) z += c[k]*(double)v[k];
            p[0] += m*((z > 0 ? z+log1p(exp(-z)) : log1p(exp(z)))-y*z); if (!grad) continue;
            double q = z > 0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z)), g = m*(q-y), w = m*q*(1-q); double *h = p+1+K;
            for (int k = 0; k < K; k++) { double u = (double)v[k], wu = w*u; p[1+k] += g*u; for (int j = 0; j <= k; j++) *h++ += wu*(double)v[j]; }
        }
    }
    if (grad) { memset(grad, 0, (size_t)K*sizeof *grad); memset(hess, 0, (size_t)(K*(K+1)/2)*sizeof *hess); }
    for (b = 0; b < blocks; b++) {
        const double *p = part+(size_t)b*P; sum += p[0]; if (!grad) continue;
        for (int k = 0; k < K; k++) grad[k] += p[1+k];
        for (int k = 0; k < K*(K+1)/2; k++) hess[k] += p[1+K+k];
    }
    for (int k = 0; k < K; k++) { sum += .5*hold[k]*c[k]*c[k]; if (grad) { grad[k] += hold[k]*c[k]; hess[k*(k+1)/2+k] += hold[k]; } }
    return sum;
}

/* c[]: the coefficients that make the labels likeliest, P(wrong) = 1/(1+exp(-c.row)); a measure is held to about `spread` a standard deviation (0: only as much
 * as makes the answer unique), the constant is free.  Newton's method from c as given, the step halved until the sum falls; done when a full step
 * promises less than a billionth of it.  steps: optional.  0, or -1: it did not get there. */
static int ala_self_fit(const float *row, int K, const float *wrong, const double *many, size_t n, int workers, double spread, double *c, int *steps)
{
    enum { T = ALA_SELF_TERMS, H = ALA_SELF_TERMS*(ALA_SELF_TERMS+1)/2 }; double hold[T], mean[T] = {0}, square[T] = {0}, grad[T], hess[H], val[H], rhs[T], d[T], s[T], next[T], m = 0; int r[H], col[H], rc = -1;
    for (size_t i = 0; i < n; i++) if (wrong[i] >= 0) { double w = many ? many[i] : 1; m += w; for (int k = 0; k < K; k++) { double v = (double)row[i*(size_t)K+(size_t)k]; mean[k] += w*v; square[k] += w*v*v; } }
    if (steps) *steps = 0;
    if (!(m > 0) || n > (size_t)INT_MAX/2 || K < 1 || K > T) return -1;
    for (int k = 0; k < K; k++) {
        double u = mean[k]/m, var = square[k]/m-u*u; hold[k] = k == 0 ? 0 : !(var > 1e-12*(1+u*u)) ? 1 : spread > 0 ? var/(spread*spread) : 1e-9*var;   /* one that never changes: its number stays 0 */
    }
    double *part = malloc(((n+ALA_SELF_BLOCK-1)/ALA_SELF_BLOCK+1)*(size_t)(1+K+K*(K+1)/2)*sizeof *part); if (!part) return -1;
    double now = ala_self_surprise(row, K, wrong, many, n, workers, c, hold, part, grad, hess);
    for (int step = 0; step < 200; step++) {
        size_t e = 0; double promise = 0, t = 1; for (int k = 0; k < K; k++) { double h = hess[k*(k+1)/2+k]; s[k] = h > 0 ? 1/sqrt(h) : 1; }
        for (int k = 0; k < K; k++) { rhs[k] = -grad[k]*s[k]; for (int j = 0; j <= k; j++) { r[e] = k; col[e] = j; val[e] = hess[k*(k+1)/2+j]*s[k]*s[j]+(j == k ? 1e-12 : 0); e++; } }
        if (Sparse_solve_sym(K, (int)e, r, col, val, rhs, d, SPARSE_SPD)) break;
        for (int k = 0; k < K; k++) { d[k] *= s[k]; promise -= grad[k]*d[k]; }
        if (steps) *steps = step;
        if (!(promise > 2e-9*(1+fabs(now)))) { rc = promise > -1e-6*(1+fabs(now)) ? 0 : -1; break; }
        double then = now; int fell = 0;
        for (int half = 0; half < 40 && !fell; half++, t *= .5) {
            for (int k = 0; k < K; k++) next[k] = c[k]+t*d[k];
            then = ala_self_surprise(row, K, wrong, many, n, workers, next, hold, part, NULL, NULL); fell = then <= now-1e-4*t*promise;
        }
        if (!fell) break;
        memcpy(c, next, (size_t)K*sizeof *c); now = ala_self_surprise(row, K, wrong, many, n, workers, c, hold, part, grad, hess);
    }
    free(part); return rc;
}

/* ---- how often the rest is mistaken --------------------------------------------------------
 *
 * What the rest says of a join is itself wrong now and then, and nearly always in one way: whole stretches of the rest lie one number off, and every right join
 * across their edge is called wrong.  By the key of two boxes of PHerc0139 that happens to 8 of 100 right joins where 4 to 5 holds the two patches, to 3 where 6 to
 * 8 does, to 1 where 10 to 15 does.  A regression that takes the labels at their word cannot give any join better odds than that: all its prices ended below 3.9
 * where the public numbering says up to 8, and the one solve then let the pairs overrule right joins (PHerc0139 at 42 cubes: 26% of the area on a wrong sheet).
 * So both are asked at once: the rest is mistaken with the chance e = 1/(1+exp(-(p[0]+p[1] sqrt(h)+p[2] sqrt(u)))), h = what holds the two patches in it, u = the part
 * of the other evidence at the worse of the two patches that the rest contradicts as well; and then a join is called wrong with the chance e+(1-2e)s, s its own chance
 * to be wrong.  u is needed because the mistakes come in clusters: at 42 cubes the rest contradicts 0.5 of 100 pairs about one pitch apart where it contradicts
 * nothing else at their patches, 34 where it contradicts a quarter to a half; without u the weights of all pairs came out a third too low there, which made
 * the rest worse, and so on.  The likeliest p and s are found in turns: how likely each join is wrong, and the rest mistaken about it, given what was said;
 * then the two regressions on these chances.  Every turn makes what was said likelier; done when one adds less than a ten-millionth. */

/* what holds two patches, in steps of an eighth of its root; the last step is everything from 62 up */
static int ala_self_firm(double held) { double s = 8*sqrt(held > 0 ? held : 0); return s < ALA_SELF_FIRM-1 ? (int)s : ALA_SELF_FIRM-1; }

/* the part of the other evidence that is contradicted, in steps of a 32nd of its root */
static int ala_self_unrest(double part) { double s = ALA_SELF_UNREST*sqrt(part > 0 ? part : 0); return s < ALA_SELF_UNREST-1 ? (int)s : ALA_SELF_UNREST-1; }

static double ala_self_chance(double z) { return z > 0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z)); }

/* the chance that the rest is mistaken in a state: firmness x ALA_SELF_UNREST + unrest */
static double ala_self_miss(const double p[3], int state) { return ala_self_chance(p[0]+p[1]*(state/ALA_SELF_UNREST+.5)/8+p[2]*(state%ALA_SELF_UNREST+.5)/ALA_SELF_UNREST); }
static double ala_self_miss_at(const double p[3], double held, double part) { return ala_self_miss(p, ala_self_firm(held)*ALA_SELF_UNREST+ala_self_unrest(part)); }

typedef struct AlaSelfMiss { double told[ALA_SELF_STATES], miss[ALA_SELF_STATES], chance[ALA_SELF_STATES]; float row[3*ALA_SELF_STATES], part[ALA_SELF_STATES]; } AlaSelfMiss;   /* by state: how often the rest spoke, was mistaken */

/* p[] from how often it was mistaken (m->miss) of how many times it spoke (m->told) */
static int ala_self_mistaken(AlaSelfMiss *m, double p[3])
{
    for (int s = 0; s < ALA_SELF_STATES; s++) {
        float *v = m->row+3*s; v[0] = 1; v[1] = (float)((s/ALA_SELF_UNREST+.5)/8); v[2] = (float)((s%ALA_SELF_UNREST+.5)/ALA_SELF_UNREST); m->part[s] = m->told[s] > 0 ? (float)(m->miss[s]/m->told[s]) : -1;
    }
    int rc = ala_self_fit(m->row, 3, m->part, m->told, ALA_SELF_STATES, 1, 20, p, NULL); p[1] = fmin(p[1], 0); p[2] = fmax(p[2], 0); return rc;      /* firmer is never worse, more unrest never better */
}

/* c[] and p[] from where they are: said[i] = 1 the rest calls join i wrong, 0 right, below 0 it does not say; state[i] as above.  turns: how many it took, below 0 when
 * ALA_SELF_TURNS were not enough.  0, or -1 */
static int ala_self_doubt(const float *row, const int8_t *said, const uint16_t *state, size_t n, int workers, double spread, double c[ALA_SELF_TERMS], double p[3], int *turns)
{
    const int K = ALA_SELF_TERMS; int blocks = (int)((n+ALA_SELF_BLOCK-1)/ALA_SELF_BLOCK), rc = -1, b = 0; double last = 0; *turns = 0; if (n > (size_t)INT_MAX/2) return -1;
    float *wrong = malloc((n+1)*sizeof *wrong); double *part = malloc(((size_t)blocks+1)*(1+ALA_SELF_STATES)*sizeof *part); AlaSelfMiss *m = calloc(1, sizeof *m);
    for (size_t i = 0; m && i < n; i++) if (said[i] >= 0) m->told[state[i]] += 1;
    for (int turn = 0; wrong && part && m; turn++) {
        double now = 0; for (int s = 0; s < ALA_SELF_STATES; s++) m->chance[s] = ala_self_miss(p, s);
#pragma omp parallel for num_threads(workers) schedule(dynamic,1)
        for (b = 0; b < blocks; b++) {
            double *q = part+(size_t)b*(1+ALA_SELF_STATES); memset(q, 0, (1+ALA_SELF_STATES)*sizeof *q); size_t from = (size_t)b*ALA_SELF_BLOCK, to = from+ALA_SELF_BLOCK < n ? from+ALA_SELF_BLOCK : n;
            for (size_t i = from; i < to; i++) {
                const float *v = row+i*(size_t)K; double z = 0; wrong[i] = -1; if (said[i] < 0) continue;
                for (int k = 0; k < K; k++) z += c[k]*(double)v[k];
                double own = ala_self_chance(z), e = m->chance[state[i]], is = said[i] ? own*(1-e) : own*e, not = said[i] ? (1-own)*e : (1-own)*(1-e), all = fmax(is+not, 1e-300);   /* the join is wrong, is right, and this was said */
                wrong[i] = (float)(is/all); q[0] -= log(all); q[1+state[i]] += (said[i] ? not : is)/all;
            }
        }
        memset(m->miss, 0, sizeof m->miss); for (b = 0; b < blocks; b++) { const double *q = part+(size_t)b*(1+ALA_SELF_STATES); now += q[0]; for (int s = 0; s < ALA_SELF_STATES; s++) m->miss[s] += q[1+s]; }
        *turns = turn; if (turn && !(last-now > 1e-7*fabs(now))) { rc = 0; break; }
        if (turn == ALA_SELF_TURNS) { *turns = -turn; rc = 0; break; }
        last = now; if (ala_self_fit(row, K, wrong, NULL, n, workers, spread, c, NULL) || ala_self_mistaken(m, p)) break;
    }
    free(wrong); free(part); free(m); return rc;
}

/* state[links+pairs]: what holds the two patches, and how much of the other evidence at the worse of them the rest contradicts.  Evidence are the joins of class 1 and up and the
 * pairs from ALA_SELF_CLEAR_GAP pitches up whose patches at least `least` holds; an item's own word is taken out, and a little calm is added (1 case, a 50th of it contradicted). */
static void ala_self_states(Arena_T arena, const AsmRun *run, const AlaPlaceAsk *q, const AlaSelfSays *says, const int8_t *cls, double least, uint16_t *state)
{
    size_t links = q->links, all = links+q->pairs; Arena_Mark mark = Arena_save(arena); double *of = ARENA_CALLOC(arena, 2*run->n_charts+2, sizeof *of);   /* a patch: how much was contradicted, how much there was */
    for (int pass = 0; pass < 2; pass++) for (size_t k = 0; k < all; k++) {
        const AsmRelation *r = k < links ? run->rels+q->link[k] : NULL; const AsmLayerPair *l = k < links ? NULL : run->layers+q->pair[k-links]; int32_t end[2] = {r ? r->a : l->a, r ? r->b : l->b}; double held = fmin(says->alone[k], says->group[k]);
        int counts = held >= least && (r ? cls[k] >= 1 : l->d_median >= ALA_SELF_CLEAR_GAP*q->pitch && fabs(q->side[k-links]) >= ALA_PLACE_SURE_SIDE), no = r ? says->off[k] != 0 : says->off[k] < 0;
        if (!pass) { for (int e = 0; e < 2 && counts; e++) { of[2*end[e]] += no; of[2*end[e]+1] += 1; } continue; }
        double worse = 0; for (int e = 0; e < 2; e++) worse = fmax(worse, (of[2*end[e]]-(counts && no)+.02)/(of[2*end[e]+1]-counts+1));
        state[k] = (uint16_t)(ala_self_firm(held)*ALA_SELF_UNREST+ala_self_unrest(worse));
    }
    Arena_restore(arena, mark);
}

/* ---- the weights of the pairs ----------------------------------------------------------- */

/* by distance and hits: the pairs the rest speaks about, those it puts in the order, those it gives one number; and how many of them are not in the order, its mistakes taken out */
typedef struct AlaSelfCells { size_t told[ALA_SELF_ROWS][ALA_SELF_HITS], order[ALA_SELF_ROWS][ALA_SELF_HITS], same[ALA_SELF_ROWS][ALA_SELF_HITS]; double wrong[ALA_SELF_ROWS][ALA_SELF_HITS]; } AlaSelfCells;

/* n->wrong and p[] as ala_self_doubt finds c and p, with one chance a cell instead of the regression.  said: how often the rest put a pair of cell r, h in the order [0] or not [1] in each state */
typedef struct AlaSelfSaid { uint32_t of[ALA_SELF_ROWS][ALA_SELF_HITS][ALA_SELF_STATES][2]; } AlaSelfSaid;
static int ala_self_doubt_pairs(const AlaSelfSaid *said, AlaSelfCells *n, double p[3], int *turns)
{
    double chance[ALA_SELF_ROWS][ALA_SELF_HITS], last = 0; int rc = -1; AlaSelfMiss *m = calloc(1, sizeof *m); *turns = 0; if (!m) return -1;
    for (int r = 0; r < ALA_SELF_ROWS; r++) for (int h = 0; h < ALA_SELF_HITS; h++) { chance[r][h] = .1; for (int s = 0; s < ALA_SELF_STATES; s++) m->told[s] += (double)said->of[r][h][s][0]+(double)said->of[r][h][s][1]; }
    for (int turn = 0;; turn++) {
        double now = 0; memset(m->miss, 0, sizeof m->miss); memset(n->wrong, 0, sizeof n->wrong); for (int s = 0; s < ALA_SELF_STATES; s++) m->chance[s] = ala_self_miss(p, s);
        for (int r = 0; r < ALA_SELF_ROWS; r++) for (int h = 0; h < ALA_SELF_HITS; h++) for (int s = 0; s < ALA_SELF_STATES; s++) for (int k = 0; k < 2; k++) {
            double many = (double)said->of[r][h][s][k], own = chance[r][h], e = m->chance[s]; if (!(many > 0)) continue;
            double is = k ? own*(1-e) : own*e, not = k ? (1-own)*e : (1-own)*(1-e), all = fmax(is+not, 1e-300); n->wrong[r][h] += many*is/all; m->miss[s] += many*(k ? not : is)/all; now -= many*log(all);
        }
        *turns = turn; if ((turn && !(last-now > 1e-7*fabs(now))) || !(now > 0)) { rc = 0; break; }
        if (turn == ALA_SELF_TURNS) { *turns = -turn; rc = 0; break; }
        last = now; if (ala_self_mistaken(m, p)) break;
        for (int r = 0; r < ALA_SELF_ROWS; r++) for (int h = 0; h < ALA_SELF_HITS; h++) chance[r][h] = fmin(fmax((n->wrong[r][h]+.5)/((double)n->told[r][h]+1), 1e-6), 1-1e-6);
    }
    free(m); return rc;
}

/* z[][] from told and wrong: every cell leans on its row, every row on its neighbour towards ALA_SELF_START_GAP, that one on the average of all beyond it.  So a row
 * nothing was told about says what its neighbour says; but it hands that on with half the weight, for the closer two patches lie the likelier they are one sheet. */
static void ala_self_weigh(const AlaSelfCells *n, double z[ALA_SELF_ROWS][ALA_SELF_HITS])
{
    double lean[ALA_SELF_ROWS][2], known[ALA_SELF_ROWS], all[3] = {0, 0, 0}; int start = 0; while (start+1 < ALA_SELF_ROWS && ala_self_distance[start] < ALA_SELF_START_GAP) start++;
    for (int r = start; r < ALA_SELF_ROWS; r++) for (int h = 0; h < ALA_SELF_HITS; h++) { all[0] += (double)n->told[r][h]; all[1] += (double)n->told[r][h]-n->wrong[r][h]; all[2] += n->wrong[r][h]; }
    for (int k = 0; k < ALA_SELF_ROWS; k++) {                                                 /* start, start+1, .. the last; then start-1, .. 0 */
        int r = start+k < ALA_SELF_ROWS ? start+k : ALA_SELF_ROWS-1-k, next = r > start ? r-1 : r+1; double line[3] = {0, 0, 0}, cases = r == start ? ALA_SELF_CASES : fmin(ALA_SELF_CASES, known[next]);
        for (int h = 0; h < ALA_SELF_HITS; h++) { line[0] += (double)n->told[r][h]; line[1] += (double)n->told[r][h]-n->wrong[r][h]; line[2] += n->wrong[r][h]; }
        for (int c = 0; c < 2; c++) lean[r][c] = (line[1+c]+cases*(r == start ? (all[1+c]+1)/(all[0]+2) : lean[next][c]))/(line[0]+cases);
        known[r] = line[0]+.5*cases;
        for (int h = 0; h < ALA_SELF_HITS; h++) {
            double told = (double)n->told[r][h]+ALA_SELF_CASES, order = ((double)n->told[r][h]-n->wrong[r][h]+ALA_SELF_CASES*lean[r][0])/told, same = (n->wrong[r][h]+ALA_SELF_CASES*lean[r][1])/told;
            double up = log(order/fmax(1-order, 1e-12)), one = log(same/fmax(1-same, 1e-12)); z[r][h] = up > 0 ? fmin(up, 9.2) : one > 0 ? -fmin(one, 9.2) : 0;
        }
    }
}

/* ---- the rounds ------------------------------------------------------------------------ */

static double ala_self_median(double *v, size_t n)
{ if (!n) return 0; qsort(v, n, sizeof *v, ala_climb_double_order); return n%2 ? v[n/2] : .5*(v[n/2-1]+v[n/2]); }

/* The rounds: the prices join[q->links] and pair[q->pairs], ala_self_price and ala_self_pairs, from the joins' classes cls[], their levels, far and own step
 * measure[3 links] (NAN: not known) and the pairs.  says, n: what the last round said of every join and pair, and what it counted.  0, or -1 */
static int ala_self_rounds(Arena_T arena, const AsmRun *run, const AlaPlaceAsk *q, const int8_t *cls, const double *measure, const AlaPlace *place, int workers,
                           double *join, double *pair, const AlaSelfSays *says, AlaSelfCells *n, AlaSelf *st)
{
    size_t nc = run->n_charts, links = q->links, pairs = q->pairs, all = links+pairs; Arena_Mark mark = Arena_save(arena); const int K = ALA_SELF_TERMS; int bad = 0, i = 0, joins = (int)links;
    float *row = ARENA_ALLOC(arena, (links+1)*(size_t)K*sizeof *row); int8_t *said = ARENA_ALLOC(arena, links+1); uint8_t *fold = ARENA_ALLOC(arena, all+1); uint16_t *state = ARENA_ALLOC(arena, (all+1)*sizeof *state); AlaSelfSaid *of = ARENA_ALLOC(arena, sizeof *of); double *some = ARENA_ALLOC(arena, (links+1)*sizeof *some);
    for (int m = 0; m < 3; m++) {
        size_t have = 0; static const double most[3] = {9, 9, 5};
        for (size_t k = 0; k < links; k++) if (isfinite(measure[3*k+(size_t)m])) some[have++] = fmin(m == 1 ? fabs(measure[3*k+(size_t)m]) : measure[3*k+(size_t)m], most[m]);
        ala_self_price.median[m] = ala_self_median(some, have);
    }
#pragma omp parallel for num_threads(workers) schedule(dynamic,256)
    for (i = 0; i < joins; i++) {
        double v[ALA_SELF_TERMS]; ala_self_row(run, run->rels+q->link[i], cls[i], measure[3*(size_t)i], measure[3*(size_t)i+1], measure[3*(size_t)i+2], ala_self_price.median, v);
        for (int k = 0; k < K; k++) row[(size_t)i*(size_t)K+(size_t)k] = (float)v[k];
    }
    for (size_t k = 0; k < links; k++) join[k] = cls[k] == 0 ? 9.2 : ALA_SELF_START_JOIN;
    memset(ala_self_price.c, 0, sizeof ala_self_price.c); ala_self_price.c[0] = -ALA_SELF_START_JOIN; st->miss[0] = st->pairs_miss[0] = st->miss[2] = st->pairs_miss[2] = 0; st->miss[1] = st->pairs_miss[1] = -1;   /* 12 of 100 where 4 holds, 2 where 16 does; only where the search starts */
    for (size_t k = 0; k < pairs; k++) pair[k] = run->layers[q->pair[k]].d_median >= ALA_SELF_START_GAP*q->pitch && fabs(q->side[k]) >= ALA_PLACE_SURE_SIDE ? ALA_SELF_START_PAIR*place->stack : 0;
    memset(fold, 0, all+1); L1SyncStats ls[2]; memset(ls, 0, sizeof ls);
#pragma omp parallel for num_threads(workers < 2 ? workers : 2) schedule(static,1) reduction(|:bad)
    for (i = 0; i < 2; i++) {                                                             /* which way a turn leads: the cheaper of the two with everything in */
        Arena_T own = Arena_new(); AlaPlaceSum s; ala_place_sum_make(own, all, &s); int32_t *x = ARENA_ALLOC(own, nc*sizeof *x), left[2] = {0, 0};
        for (size_t k = 0; k < links; k++) ala_place_add_join(run, q, k, join[k], &s);
        for (size_t k = 0; k < pairs; k++) if (pair[k] > 0) ala_place_add_pair(run, q, k, pair[k], ala_place_beyond(place, run->layers+q->pair[k], q->pitch), &s);
        bad |= ala_place_solve(own, nc, &s, i ? -1 : 1, x, ls+i, left) != 0; Arena_dispose(&own);
    }
    st->turn = ls[1].objective < ls[0].objective ? -1 : 1;
    for (int round = 0; round < st->rounds && !bad; round++) {
        for (size_t k = 0; k < all; k++) fold[k] = ala_self_fold(round, k >= links, k < links ? k : k-links);
#pragma omp parallel for num_threads(workers < ALA_SELF_FOLDS ? workers : ALA_SELF_FOLDS) schedule(dynamic,1) reduction(|:bad)
        for (i = 0; i < ALA_SELF_FOLDS; i++) bad |= ala_self_ask(run, q, place, join, pair, fold, i, st->turn, says) != 0;
        if (bad) break;
        size_t right = 0, off = 0; double moved = 0; int turns = 0; memset(n, 0, sizeof *n); memset(of, 0, sizeof *of); ala_self_states(arena, run, q, says, cls, st->least, state);
        for (size_t k = 0; k < links; k++) {
            double held = fmin(says->alone[k], says->group[k]); said[k] = (int8_t)(cls[k] < 1 || held < st->least ? -1 : says->off[k] != 0); right += said[k] == 0; off += said[k] == 1;
        }
        st->told[round] = right+off; st->wrong[round] = off;
        if (right < ALA_SELF_FEW || off < ALA_SELF_FEW) {                                     /* nothing to tell them apart by */
            memset(ala_self_price.c, 0, sizeof ala_self_price.c); ala_self_price.c[0] = right+off ? log(((double)off+.5)/((double)right+.5)) : -ALA_SELF_START_JOIN;
        } else if (ala_self_doubt(row, said, state, links, workers, ALA_SELF_SPREAD, ala_self_price.c, st->miss, st->steps+round)) { bad = 1; break; }
        for (size_t k = 0; k < links; k++) if (cls[k] >= 1) {
            double z = 0; for (int t = 0; t < K; t++) z -= ala_self_price.c[t]*(double)row[k*(size_t)K+(size_t)t];
            z = fmin(fmax(z, 0), 9.2); moved += fabs(z-join[k]); join[k] = z;
        }
        st->moved[round] = links ? moved/(double)links : 0;
        for (size_t k = 0; k < pairs; k++) {
            double held = fmin(says->alone[links+k], says->group[links+k]); if (held < st->least || !(fabs(q->side[k]) >= ALA_PLACE_SURE_SIDE)) continue;
            const AsmLayerPair *l = run->layers+q->pair[k]; int r = 0, h = 0; if (!(l->d_median >= 0)) continue;
            ala_self_cell(l->d_median/q->pitch, l->count, &r, &h); n->told[r][h]++; n->order[r][h] += says->off[links+k] >= 0; n->same[r][h] += says->off[links+k] == -1; of->of[r][h][state[links+k]][says->off[links+k] < 0]++;
            st->pairs_told[round]++; st->pairs_wrong[round] += l->d_median >= ALA_SELF_START_GAP*q->pitch && says->off[links+k] < 0;
        }
        if (ala_self_doubt_pairs(of, n, st->pairs_miss, &turns)) { bad = 1; break; }
        ala_self_weigh(n, ala_self_pairs.z); ala_self_pairs.on = 1;
        for (size_t k = 0; k < pairs; k++) {
            double z = ala_place_weight(run->layers+q->pair[k], q->pitch); pair[k] = z > 0 && !(fabs(q->side[k]) >= ALA_PLACE_SURE_SIDE) ? 0 : z*place->stack;
        }
    }
    Arena_restore(arena, mark); return bad ? -1 : 0;
}

/* Sets ala_self_price, ala_self_pairs and, for every join of class 1 to 5 between charts of mask[], ala_given.  allowed[]: the joins that may be used (nothing in it changes).
 * place: PLACE's settings.  dir: optional, for the two tables.  0, or -1 (the case ends then). */
static int ala_self_measure(Arena_T arena, const AsmRun *run, const uint8_t *mask, const AlaAxis *ax, const AlaPlace *place, int workers, const uint8_t *allowed, const char *dir, AlaSelf *st)
{
    double started = ves_clock_sec(); size_t nr = run->n_rels, nc = run->n_charts; Arena_Mark mark = Arena_save(arena); int bad = 0, i = 0;
    ala_given_drop(); memset(&ala_self_price, 0, sizeof ala_self_price); memset(&ala_self_pairs, 0, sizeof ala_self_pairs); if (!nc || nr > (size_t)INT_MAX/2) return -1;
    AlaPlaceAsk q; ala_place_gather(arena, run, mask, ax, workers, allowed, &q); if (q.bad) { Arena_restore(arena, mark); return -1; }
    size_t links = q.links, pairs = q.pairs, all = links+pairs; st->joins = links; st->pairs = pairs;
    int8_t *cls = ARENA_ALLOC(arena, links+1); double *measure = ARENA_ALLOC(arena, 3*(links+1)*sizeof *measure), *join = ARENA_ALLOC(arena, (links+1)*sizeof *join), *pair = ARENA_ALLOC(arena, (pairs+1)*sizeof *pair);
    AlaSelfSays says = {ARENA_CALLOC(arena, all+1, sizeof *says.off), ARENA_CALLOC(arena, all+1, sizeof *says.alone), ARENA_CALLOC(arena, all+1, sizeof *says.group)}; AlaSelfCells n; memset(&n, 0, sizeof n);
    int joins = (int)links;
#pragma omp parallel for num_threads(workers) schedule(dynamic,256)
    for (i = 0; i < joins; i++) {
        size_t at = q.link[i]; const AsmRelation *r = run->rels+at; double *v = measure+3*(size_t)i; cls[i] = (int8_t)ala_class(run, r, mask);
        v[0] = at < ala_climbs.n ? (double)ala_climbs.two[2*at] : NAN; v[1] = at < ala_climbs.n ? (double)ala_climbs.two[2*at+1] : NAN; v[2] = ala_step(run, r);
        if (at < ala_steps.n && ala_steps.ends[2*at] == r->a && ala_steps.ends[2*at+1] == r->b) v[2] = (double)ala_steps.step[at];   /* NAN: too few border vertices, the median then */
    }
    bad = ala_self_rounds(arena, run, &q, cls, measure, place, workers, join, pair, &says, &n, st) != 0;
    if (!bad) {
        ala_self_price.on = 1; ala_given.ends = malloc(2*(nr+1)*sizeof *ala_given.ends); ala_given.odds = malloc((nr+1)*sizeof *ala_given.odds); bad = !ala_given.ends || !ala_given.odds;
        for (size_t k = 0; !bad && k < nr; k++) {
            const AsmRelation *r = run->rels+k; int c = ala_class(run, r, mask); ala_given.ends[2*k] = r->a; ala_given.ends[2*k+1] = r->b; ala_given.odds[k] = NAN; if (c < 1) continue;
            int known = k < ala_climbs.n; double step = k < ala_steps.n && ala_steps.ends[2*k] == r->a && ala_steps.ends[2*k+1] == r->b ? (double)ala_steps.step[k] : NAN;
            ala_given.odds[k] = (float)ala_self_odds(run, r, c, known ? (double)ala_climbs.two[2*k] : NAN, known ? (double)ala_climbs.two[2*k+1] : NAN, step); ala_given.known++; ala_given.against += ala_given.odds[k] < 0;
        }
        ala_given.n = nr; ala_given.rows = ala_given.known; st->against = ala_given.against;
    }
    if (!bad && dir) {
        char path[2048]; snprintf(path, sizeof path, "%s/layer_self.csv", dir); FILE *fp = fopen(path, "wb"); bad = !fp;
        if (fp) {   /* alone, group: what holds the two patches without this join, in the last round; off: by how many numbers the rest contradicts it */
            bad |= fputs("relation,a,b,class,levels,far_climb,own_step,off,alone,group,odds\n", fp) < 0;
            for (size_t k = 0; k < links; k++) {
                const AsmRelation *r = run->rels+q.link[k]; bad |= fprintf(fp, "%zu,%d,%d,%d", q.link[k], (int)r->a, (int)r->b, (int)cls[k]) < 0;
                for (int c = 0; c < 3; c++) bad |= (isfinite(measure[3*k+(size_t)c]) ? fprintf(fp, ",%.4f", measure[3*k+(size_t)c]) : fputs(",", fp)) < 0;
                bad |= fprintf(fp, ",%d,%.3f,%.3f,%.4f\n", (int)says.off[k], says.alone[k], fmin(says.group[k], 999), cls[k] < 1 ? 9.2 : (double)ala_given.odds[q.link[k]]) < 0;
            }
            bad |= fclose(fp) != 0;
        }
        snprintf(path, sizeof path, "%s/layer_self_pairs.csv", dir); fp = fopen(path, "wb"); bad |= !fp;
        if (fp) {
            bad |= fputs("pitches_from,hits_from,told,outer_further_out,one_number,not_in_order,weight\n", fp) < 0;
            for (int r = 0; r < ALA_SELF_ROWS; r++) for (int h = 0; h < ALA_SELF_HITS; h++)
                bad |= fprintf(fp, "%g,%d,%zu,%zu,%zu,%.2f,%.4f\n", ala_self_distance[r], ala_self_hits[h], n.told[r][h], n.order[r][h], n.same[r][h], n.wrong[r][h], ala_self_pairs.z[r][h]) < 0;
            bad |= fclose(fp) != 0;
        }
    }
    if (bad) { ala_given_drop(); memset(&ala_self_price, 0, sizeof ala_self_price); memset(&ala_self_pairs, 0, sizeof ala_self_pairs); }
    Arena_restore(arena, mark); st->seconds = ves_clock_sec()-started; return bad ? -1 : 0;
}
