/* asm_layer_rejoin.inc -- (2026-12-26, vesuvius-c-a0; EXPERIMENT, off by default) joins that the rounds cut are closed again where the finished sheets allow it.
 *
 * Why: the rounds open a join when two charts of a group lie on each other, and they never close one again (the full PHerc0139 box: 96,243 changes after the
 * first grouping, every one a cut).  Such a cut is chosen while the group still holds papyrus of several turns.  Once that has left, many of the cut joins fit
 * after all.  The two largest sheets of that box, 533 and 267 cm^2, are neighbouring stretches of one spiral: joins of the first grouping between them ask for one
 * and the same rigid motion, to under a vox, and the sheets laid together by it do not cover each other anywhere.
 *
 * VESUVIUS_LAYER_REJOIN=e[,s[,p]] (0 or unset = off; s = ASM_LAYER_REJOIN_SHARE, p = 1): when the rounds are over, p times:
 *   1. every join the first grouping was allowed to use that is open now between two sheets (the groups along joins as they stand) is taken by its witness rows.
 *   2. Between two sheets such joins ask for different motions: where the papyrus goes on, and where the next turn lies on it.  They are told apart by the rigid motion
 *      they ask for (no mirror): a join belongs when its misfit is under ALA_REJOIN_NEAR, or ALA_REJOIN_SLOPE times its distance from the middle of the rest.
 *   3. A group of joins counts when their odds (ala_odds) add up to e or more and the sheets, laid together by its motion, do not lie on each other: under the share s
 *      of the smaller one.  First the two sheets alone, then what each has been merged with so far: many joins that agree are no evidence for the same turn, since
 *      the next turn agrees with itself just as well.  The largest pairs come first.  A group between two sheets that are in one already closes a loop: it counts when it asks
 *      for the place the sheet has given it, within ALA_REJOIN_LOOP.
 *   4. The smaller sheet moves onto the larger one, the joins of the group are joins again, and the rounds go on for the merged sheets alone (ASM_LAYER_REJOIN_ROUNDS more, the
 *      last of them as the last rounds ever): one solve for the whole sheet, its overlaps judged and cut as before.
 *   5. After them the parts that a merged sheet has come to are held against the sheets it was made of: when the sum of their squared areas is no larger, all of these sheets get their old
 *      layout and their old joins again (ala_rejoin_settle).
 * So the step never leaves the sheets smaller, weighted by area, than it found them.  Nothing here uses a winding number to make a join: the numbers only withhold joins (the first grouping). */

#define ALA_REJOIN_SQUARE 8.0     /* vox: the sheets are compared on squares of this side */
#define ALA_REJOIN_NEAR 8.0       /* vox: joins that agree on a motion */
#define ALA_REJOIN_SLOPE .05      /* the same, for a join far from the others: a sheet is no rigid body */
#define ALA_REJOIN_LOOP 50.0      /* vox: a loop that closes, before the solve */
enum { ALA_REJOIN_ROWS = 6, ALA_REJOIN_INNER = 8, ALA_REJOIN_PARTS = 6, ALA_REJOIN_SEEDS = 10, ALA_REJOIN_TURNS = 12, ALA_REJOIN_PAIR_SQUARES = 6000, ALA_REJOIN_SHEET_SQUARES = 12000 };

static double ala_rejoin_least = 0, ala_rejoin_share = ASM_LAYER_REJOIN_SHARE; static int ala_rejoin_passes = 0;   /* read once per case; least 0 = off */

/* "e[,s[,p]]": the least odds, the share, the passes.  Anything else is off. */
static void ala_rejoin_read(const char *env)
{
    double e = 0, s = ASM_LAYER_REJOIN_SHARE; int p = 1, a = 0, b = 0, c = 0; ala_rejoin_least = 0; ala_rejoin_share = ASM_LAYER_REJOIN_SHARE; ala_rejoin_passes = 0;
    if (!env || sscanf(env, "%lf%n", &e, &a) != 1) return;
    if (env[a] == ',') { if (sscanf(env+a+1, "%lf%n", &s, &b) != 1) return; a += 1+b; if (env[a] == ',') { if (sscanf(env+a+1, "%d%n", &p, &c) != 1) return; a += 1+c; } }
    if (env[a] || !(e > 0) || !isfinite(e) || !(s > 0 && s <= 1) || p < 1 || p > 9) return;
    ala_rejoin_least = e; ala_rejoin_share = s; ala_rejoin_passes = p;
}

typedef struct AlaRejoinMove { double co, si, t[2]; } AlaRejoinMove;   /* x -> R x + t */
static const AlaRejoinMove ala_rejoin_still = {1, 0, {0, 0}};
static void ala_rejoin_go(const AlaRejoinMove *m, const double x[2], double y[2])
{ double u = x[0], v = x[1]; y[0] = m->co*u-m->si*v+m->t[0]; y[1] = m->si*u+m->co*v+m->t[1]; }
static AlaRejoinMove ala_rejoin_then(const AlaRejoinMove *f, const AlaRejoinMove *g)   /* first f, then g */
{ AlaRejoinMove m = {g->co*f->co-g->si*f->si, g->si*f->co+g->co*f->si, {0, 0}}; ala_rejoin_go(g, f->t, m.t); return m; }
static AlaRejoinMove ala_rejoin_back(const AlaRejoinMove *f)
{ AlaRejoinMove m = {f->co, -f->si, {-(f->co*f->t[0]+f->si*f->t[1]), f->si*f->t[0]-f->co*f->t[1]}}; return m; }

/* ---- 1, 2: the joins between two sheets, by the motion they ask for ---- */

typedef struct AlaRejoinSeam { size_t rel, rows; double odds; AlaPoseSeam s; } AlaRejoinSeam;   /* s.a < s.b: the sheets; s.p lies on a, s.q on b */
enum { ALA_REJOIN_THIN, ALA_REJOIN_PAIR, ALA_REJOIN_SHEETS, ALA_REJOIN_CLOSED, ALA_REJOIN_LOOP_CLOSED, ALA_REJOIN_LOOP_APART };
static const char *const ala_rejoin_says[] = {"too_little", "sheets_cover_each_other", "merged_sheets_cover_each_other", "closed", "loop_closed", "loop_open"};
typedef struct AlaRejoinLink {      /* joins of one pair of sheets that ask for one motion: seam[first .. first+count) */
    size_t a, b, first, count, rows, rel; double odds, misfit, share[2], gap; AlaPoseSeam sum; int outcome;
} AlaRejoinLink;

static int ala_rejoin_seam_order(const void *x, const void *y)
{
    const AlaRejoinSeam *a = x, *b = y;
    if (a->s.a != b->s.a) return a->s.a < b->s.a ? -1 : 1;
    if (a->s.b != b->s.b) return a->s.b < b->s.b ? -1 : 1;
    return (a->rel > b->rel)-(a->rel < b->rel);
}

/* the sums of two sets of point pairs together (AlaPoseSeam); an empty *t becomes *s */
static void ala_rejoin_add(AlaPoseSeam *t, const AlaPoseSeam *s)
{
    if (!(t->w > 0)) { *t = *s; return; }
    double w = t->w+s->w, k = t->w*s->w/w, p[2], q[2];
    for (int d = 0; d < 2; d++) { p[d] = s->p[d]-t->p[d]; q[d] = s->q[d]-t->q[d]; }
    t->vp += s->vp+k*(p[0]*p[0]+p[1]*p[1]); t->vq += s->vq+k*(q[0]*q[0]+q[1]*q[1]); t->dot += s->dot+k*(p[0]*q[0]+p[1]*q[1]); t->cross += s->cross+k*(p[0]*q[1]-p[1]*q[0]);
    for (int d = 0; d < 2; d++) { t->p[d] += s->w/w*p[d]; t->q[d] += s->w/w*q[d]; }
    t->w = w;
}
static void ala_rejoin_swap(AlaPoseSeam *s)   /* the other side first */
{
    size_t a = s->a; s->a = s->b; s->b = a; double v = s->vp; s->vp = s->vq; s->vq = v; s->cross = -s->cross;
    for (int d = 0; d < 2; d++) { v = s->p[d]; s->p[d] = s->q[d]; s->q[d] = v; }
}

/* the rigid motion that lays b's points on a's, and how far apart (rms) they stay under a motion */
static AlaRejoinMove ala_rejoin_fit(const AlaPoseSeam *s)
{
    AlaRejoinMove m = ala_rejoin_still; double len = hypot(s->dot, s->cross); if (len > 0) { m.co = s->dot/len; m.si = -s->cross/len; }
    double x[2]; ala_rejoin_go(&m, s->q, x); m.t[0] = s->p[0]-x[0]; m.t[1] = s->p[1]-x[1]; return m;
}
static double ala_rejoin_gap(const AlaPoseSeam *s, const AlaRejoinMove *m)
{
    double x[2]; ala_rejoin_go(m, s->q, x); double dx = s->p[0]-x[0], dy = s->p[1]-x[1], e = dx*dx+dy*dy+(s->vp+s->vq-2*(m->co*s->dot-m->si*s->cross))/s->w;
    return e > 0 ? sqrt(e) : 0;
}

/* The joins of one pair of sheets sorted into groups, each asking for one motion: group[] 1, 2, ... in the order found (0 = in none).  From each of the ten heaviest
 * joins left the set grows to what agrees with it; the heaviest set is a group.  work: 2 n.  Returns the groups. */
static int ala_rejoin_groups(const AlaRejoinSeam *seam, size_t n, int *group, uint8_t *work)
{
    uint8_t *set = work, *best = work+n; int found = 0; memset(group, 0, n*sizeof *group); memset(work, 0, 2*n);
    while (found < ALA_REJOIN_PARTS) {
        double most = 0, last = INFINITY; size_t last_at = 0;
        for (int k = 0; k < ALA_REJOIN_SEEDS; k++) {   /* the next heaviest: by weight, then by place */
            size_t at = SIZE_MAX;
            for (size_t i = 0; i < n; i++) if (!group[i] && (seam[i].s.w < last || (!(seam[i].s.w > last) && i > last_at)) && (at == SIZE_MAX || seam[i].s.w > seam[at].s.w)) at = i;
            if (at == SIZE_MAX) break;
            last = seam[at].s.w; last_at = at; memset(set, 0, n); set[at] = 1;
            for (int turn = 0; turn < ALA_REJOIN_TURNS; turn++) {
                AlaPoseSeam sum; memset(&sum, 0, sizeof sum); size_t any = 0, changed = 0; for (size_t i = 0; i < n; i++) if (set[i]) ala_rejoin_add(&sum, &seam[i].s);
                AlaRejoinMove m = ala_rejoin_fit(&sum);
                for (size_t i = 0; i < n; i++) {
                    if (group[i]) continue;
                    const AlaPoseSeam *s = &seam[i].s; double dx = s->p[0]-sum.p[0], dy = s->p[1]-sum.p[1], far_off = sqrt(dx*dx+dy*dy+s->vp/s->w);
                    best[i] = (uint8_t)((best[i] & 1) | (ala_rejoin_gap(s, &m) < fmax(ALA_REJOIN_NEAR, ALA_REJOIN_SLOPE*far_off) ? 2 : 0));   /* bit 0: the best set so far; bit 1: this one's next */
                    any += best[i] >> 1;
                }
                if (!any) break;
                for (size_t i = 0; i < n; i++) if (!group[i]) { uint8_t now = best[i] >> 1; changed += now != set[i]; set[i] = now; }
                if (!changed) break;
            }
            double w = 0; for (size_t i = 0; i < n; i++) if (set[i]) w += seam[i].s.w;
            if (w > most) { most = w; for (size_t i = 0; i < n; i++) best[i] = set[i]; }
        }
        if (!(most > 0)) break;
        found++; for (size_t i = 0; i < n; i++) { if (best[i] & 1) group[i] = found; best[i] = 0; }
    }
    return found;
}

/* ---- 3: do two sheets lie on each other ---- */

typedef struct AlaRejoinSheet { uint64_t *square; size_t n; double lo[2], hi[2], area; } AlaRejoinSheet;   /* the squares a sheet covers in its own frame, ascending */

static uint64_t ala_rejoin_key(double u, double v)
{
    double x = floor(u/ALA_REJOIN_SQUARE)+2147483648., y = floor(v/ALA_REJOIN_SQUARE)+2147483648.;
    return (uint64_t)fmin(fmax(x, 1), 4294967294.) << 32 | (uint64_t)fmin(fmax(y, 1), 4294967294.);   /* a NaN goes to the edge */
}
static void ala_rejoin_middle(uint64_t key, double x[2])
{ x[0] = ((double)(key >> 32)-2147483648.+.5)*ALA_REJOIN_SQUARE; x[1] = ((double)(key & 0xffffffffu)-2147483648.+.5)*ALA_REJOIN_SQUARE; }
static int ala_rejoin_key_order(const void *x, const void *y) { uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y; return (a > b)-(a < b); }
static size_t ala_rejoin_unique(uint64_t *key, size_t n)
{ size_t m = 0; qsort(key, n, sizeof *key, ala_rejoin_key_order); for (size_t i = 0; i < n; i++) if (!m || key[i] != key[m-1]) key[m++] = key[i]; return m; }

/* The squares under the vertices and the middles of the faces of charts chart[0..count).  0, or -1 out of memory. */
static int ala_rejoin_squares(const AsmRun *run, const size_t *chart, size_t count, AlaRejoinSheet *out)
{
    size_t cap = 0, n = 0, most = 0; uint64_t *all = NULL, *one = NULL; memset(out, 0, sizeof *out); for (int d = 0; d < 2; d++) { out->lo[d] = INFINITY; out->hi[d] = -INFINITY; }
    for (size_t k = 0; k < count; k++) { size_t m = run->charts[chart[k]].nv+run->charts[chart[k]].nf; if (m > most) most = m; }
    if (!(one = malloc((most ? most : 1)*sizeof *one))) return -1;
    for (size_t k = 0; k < count; k++) {
        const AsmChart *c = run->charts+chart[k]; const double *uv = c->placed_uv; size_t m = 0; out->area += c->area3d; if (!uv) continue;
        for (size_t v = 0; v < c->nv; v++) one[m++] = ala_rejoin_key(uv[2*v], uv[2*v+1]);
        for (size_t t = 0; t < c->nf; t++) {
            const int32_t *f = c->faces+3*t; double x[2] = {0, 0}; for (int q = 0; q < 3; q++) for (int d = 0; d < 2; d++) x[d] += uv[2*(size_t)f[q]+(size_t)d]/3;
            one[m++] = ala_rejoin_key(x[0], x[1]);
        }
        m = ala_rejoin_unique(one, m);
        if (n+m > cap) { size_t more = 2*cap > n+m ? 2*cap : n+m; uint64_t *grown = realloc(all, more*sizeof *grown); if (!grown) { free(all); free(one); return -1; } all = grown; cap = more; }
        memcpy(all+n, one, m*sizeof *one); n += m;
    }
    free(one); out->n = n ? ala_rejoin_unique(all, n) : 0; out->square = all;
    for (size_t i = 0; i < out->n; i++) { double x[2]; ala_rejoin_middle(all[i], x); for (int d = 0; d < 2; d++) { out->lo[d] = fmin(out->lo[d], x[d]); out->hi[d] = fmax(out->hi[d], x[d]); } }
    return 0;
}
static int ala_rejoin_has(const AlaRejoinSheet *s, uint64_t key)
{ size_t lo = 0, hi = s->n; while (lo < hi) { size_t m = lo+(hi-lo)/2; if (s->square[m] < key) lo = m+1; else hi = m; } return lo < s->n && s->square[lo] == key; }

typedef struct AlaRejoinSpot { double x[2], u[2]; } AlaRejoinSpot;   /* the middle of a square and the step to the next one along its first side, both in the frame of the other sheet */
typedef struct AlaRejoinSide { size_t sheet; AlaRejoinMove back; } AlaRejoinSide;
static int ala_rejoin_on(const AlaRejoinSheet *sheet, const AlaRejoinSide *side, size_t n, double u, double v)   /* does the point lie on one of the sheets side[0..n) */
{
    const double at[2] = {u, v};
    for (size_t k = 0; k < n; k++) {
        const AlaRejoinSheet *s = sheet+side[k].sheet; double x[2]; ala_rejoin_go(&side[k].back, at, x); const double r = ALA_REJOIN_SQUARE;
        if (x[0] >= s->lo[0]-r && x[0] <= s->hi[0]+r && x[1] >= s->lo[1]-r && x[1] <= s->hi[1]+r && ala_rejoin_has(s, ala_rejoin_key(x[0], x[1]))) return 1;
    }
    return 0;
}

/* The share of sheet `small` that lies on sheet `big` when m takes the one's frame to the other's.  A sheet is what hangs on it by next[] (SIZE_MAX ends it), each part
 * placed by move[]; both NULL: itself alone.  n: the squares of the small sheet in all; at most `sample` of them are looked at, evenly spread.  A square counts with its four neighbours: they are all in its own
 * part and all on the other sheet, so a rim of a square's width covers nothing.  -1: too few such squares in the small sheet to say; -2 out of memory. */
static double ala_rejoin_cover(const AlaRejoinSheet *sheet, size_t sheets, const size_t *next, const AlaRejoinMove *move, size_t big, size_t small, const AlaRejoinMove *m, size_t n, size_t sample)
{
    size_t take = n < sample ? n : sample, base = 0, g = small, kept = 0, on = 0, ns = 0; double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
    if (!take) return -1;
    AlaRejoinSpot *spot = malloc(take*sizeof *spot); AlaRejoinSide *side = malloc((next ? sheets : 1)*sizeof *side); if (!spot || !side) { free(spot); free(side); return -2; }
    AlaRejoinMove to = move ? ala_rejoin_then(move+g, m) : *m;
    for (size_t j = 0; j < take; j++) {
        size_t want = (size_t)((uint64_t)j*(uint64_t)n/(uint64_t)take);
        while (want >= base+sheet[g].n) { base += sheet[g].n; g = next ? next[g] : SIZE_MAX; assert(g != SIZE_MAX); to = move ? ala_rejoin_then(move+g, m) : *m; }
        uint64_t key = sheet[g].square[want-base], row = (uint64_t)1 << 32;
        if (!ala_rejoin_has(sheet+g, key+1) || !ala_rejoin_has(sheet+g, key-1) || !ala_rejoin_has(sheet+g, key+row) || !ala_rejoin_has(sheet+g, key-row)) continue;
        double x[2]; ala_rejoin_middle(key, x); AlaRejoinSpot *s = spot+kept++; ala_rejoin_go(&to, x, s->x); s->u[0] = to.co*ALA_REJOIN_SQUARE; s->u[1] = to.si*ALA_REJOIN_SQUARE;
        for (int d = 0; d < 2; d++) { lo[d] = fmin(lo[d], s->x[d]); hi[d] = fmax(hi[d], s->x[d]); }
    }
    for (size_t q = big; q != SIZE_MAX && kept >= ALA_REJOIN_INNER; q = next ? next[q] : SIZE_MAX) {   /* the parts of the big sheet near these squares */
        double a[2] = {INFINITY, INFINITY}, b[2] = {-INFINITY, -INFINITY}; const AlaRejoinMove *f = move ? move+q : &ala_rejoin_still; const double r = 2*ALA_REJOIN_SQUARE;
        for (int c = 0; c < 4; c++) {
            double x[2] = {c & 1 ? sheet[q].hi[0]+r : sheet[q].lo[0]-r, c & 2 ? sheet[q].hi[1]+r : sheet[q].lo[1]-r}, y[2]; ala_rejoin_go(f, x, y);
            for (int d = 0; d < 2; d++) { a[d] = fmin(a[d], y[d]); b[d] = fmax(b[d], y[d]); }
        }
        if (sheet[q].n && a[0] <= hi[0]+r && b[0] >= lo[0]-r && a[1] <= hi[1]+r && b[1] >= lo[1]-r) { side[ns].sheet = q; side[ns++].back = ala_rejoin_back(f); }
    }
    for (size_t k = 0; k < kept && ns; k++) {
        const double *x = spot[k].x, *u = spot[k].u;
        on += ala_rejoin_on(sheet, side, ns, x[0], x[1]) && ala_rejoin_on(sheet, side, ns, x[0]+u[0], x[1]+u[1]) && ala_rejoin_on(sheet, side, ns, x[0]-u[0], x[1]-u[1]) &&
              ala_rejoin_on(sheet, side, ns, x[0]-u[1], x[1]+u[0]) && ala_rejoin_on(sheet, side, ns, x[0]+u[1], x[1]-u[0]);
    }
    free(spot); free(side); return kept < ALA_REJOIN_INNER ? -1 : (double)on/(double)take;
}

typedef struct AlaRejoinOrder { double size; size_t rel, link; } AlaRejoinOrder;
static int ala_rejoin_link_order(const void *x, const void *y)
{ const AlaRejoinOrder *a = x, *b = y; return a->size > b->size ? -1 : a->size < b->size ? 1 : (a->rel > b->rel)-(a->rel < b->rel); }

/* Which of the links close, and where every sheet goes: link[].outcome, share and gap; root[g] = the sheet that g is merged into (its largest), move[g]: g's frame to that
 * one's.  The links are taken by the product of their sheets' areas, the largest first.  Returns the links that merge two sheets, or -1 out of memory. */
static long ala_rejoin_merge(Arena_T arena, const AlaRejoinSheet *sheet, size_t ns, AlaRejoinLink *link, size_t nl, double least, double share, int workers, size_t *root, AlaRejoinMove *move)
{
    Arena_Mark mark = Arena_save(arena); size_t *next = ARENA_ALLOC(arena, (ns ? ns : 1)*sizeof *next), *tail = ARENA_ALLOC(arena, (ns ? ns : 1)*sizeof *tail), *all = ARENA_ALLOC(arena, (ns ? ns : 1)*sizeof *all), no = 0;
    double *area = ARENA_ALLOC(arena, (ns ? ns : 1)*sizeof *area); AlaRejoinOrder *order = ARENA_ALLOC(arena, (nl ? nl : 1)*sizeof *order); long merged = 0; int bad = 0, nn = 0, i = 0;
    for (size_t g = 0; g < ns; g++) { root[g] = g; move[g] = ala_rejoin_still; next[g] = SIZE_MAX; tail[g] = g; all[g] = sheet[g].n; area[g] = sheet[g].area; }
    for (size_t k = 0; k < nl; k++) {
        link[k].outcome = ALA_REJOIN_THIN; link[k].share[0] = link[k].share[1] = link[k].gap = NAN; if (!(link[k].odds >= least) || link[k].rows < ALA_REJOIN_ROWS) continue;
        order[no++] = (AlaRejoinOrder){sheet[link[k].a].area*sheet[link[k].b].area, link[k].rel, k};
    }
    qsort(order, no, sizeof *order, ala_rejoin_link_order); nn = (int)no;
#pragma omp parallel for schedule(dynamic,4) num_threads(workers > 1 ? workers : 1)
    for (i = 0; i < nn; i++) {   /* the two sheets alone */
        AlaRejoinLink *L = link+order[i].link; int turn = sheet[L->a].area < sheet[L->b].area; AlaRejoinMove m = ala_rejoin_fit(&L->sum); if (turn) m = ala_rejoin_back(&m);
        size_t small = turn ? L->a : L->b; L->share[0] = ala_rejoin_cover(sheet, ns, NULL, NULL, turn ? L->b : L->a, small, &m, sheet[small].n, ALA_REJOIN_PAIR_SQUARES);
    }
    for (size_t k = 0; k < no && !bad; k++) {
        AlaRejoinLink *L = link+order[k].link; size_t a = L->a, b = L->b, ra = root[a], rb = root[b]; if (L->share[0] < -1.5) { bad = 1; break; }
        if (L->share[0] < 0) continue;
        if (!(L->share[0] < share)) { L->outcome = ALA_REJOIN_PAIR; continue; }
        AlaRejoinMove ask = ala_rejoin_fit(&L->sum), out_a = ala_rejoin_back(move+a), out_b = ala_rejoin_back(move+b);
        if (ra == rb) {   /* b's frame to a's by way of the sheet, against what the joins ask */
            AlaRejoinMove m = ala_rejoin_then(move+b, &out_a); L->gap = ala_rejoin_gap(&L->sum, &m); L->outcome = L->gap <= ALA_REJOIN_LOOP ? ALA_REJOIN_LOOP_CLOSED : ALA_REJOIN_LOOP_APART; continue;
        }
        AlaRejoinMove m = ala_rejoin_then(&out_b, &ask); m = ala_rejoin_then(&m, move+a);   /* the frame of b's sheet to that of a's */
        if (area[ra] < area[rb]) { m = ala_rejoin_back(&m); size_t swap = ra; ra = rb; rb = swap; }
        L->share[1] = ala_rejoin_cover(sheet, ns, next, move, ra, rb, &m, all[rb], ALA_REJOIN_SHEET_SQUARES); if (L->share[1] < -1.5) { bad = 1; break; }
        if (L->share[1] < 0) continue;
        if (!(L->share[1] < share)) { L->outcome = ALA_REJOIN_SHEETS; continue; }
        for (size_t g = rb; g != SIZE_MAX; g = next[g]) { move[g] = ala_rejoin_then(move+g, &m); root[g] = ra; }
        next[tail[ra]] = rb; tail[ra] = tail[rb]; all[ra] += all[rb]; area[ra] += area[rb]; L->outcome = ALA_REJOIN_CLOSED; merged++;
    }
    Arena_restore(arena, mark); return bad ? -1 : merged;
}

/* ---- 4, 5: into the rounds and out of them ---- */

typedef struct AlaRejoinCase {      /* the arrays of the assembly that the step reads and writes */
    AsmRun *run; const AlaTouch *touch; const uint8_t *leaf, *allowed; uint8_t *join, *in_play, *needs_polish, *metric_bad; double *fix_w10, *fix_w25; size_t *carry_last;
    int64_t **ov_key; double **ov_area; size_t *n_ov, *cap_ov; int64_t *extra; size_t *n_extra; AlaAside *aside; int workers;
} AlaRejoinCase;
typedef struct AlaRejoinShut { size_t rel, a, b; } AlaRejoinShut;          /* a join closed again, between the kept sheets a and b */
typedef struct AlaRejoinListed { size_t sheet; int64_t key; double area; } AlaRejoinListed;
typedef struct AlaRejoin {
    int pass, from, open; size_t candidates, links, enough, pair, sheets, merged, loops, loops_open, joins, stayed, undone, undone_joins, cut; double seconds, solve_from; uint8_t *tried; FILE *csv; int io;
    Arena_T keep; size_t ns, *first, *chart, *join_first, *rel; double **uv, *w; uint8_t *mark; AlaRejoinShut *shut; size_t n_shut; AlaRejoinListed *listed; size_t n_listed;   /* the sheets merged by this pass, as they were */
} AlaRejoin;

static double ala_rejoin_length(const AsmRelation *r) { return isfinite(r->seam_len) && r->seam_len > 1 ? r->seam_len : 1; }

/* The open joins the step may close, with their witness rows; *n of them, sorted by their pair of sheets (sheet[c] of a chart).  NULL when there are none, or, with *n = SIZE_MAX, when
 * their field could not be built. */
static AlaRejoinSeam *ala_rejoin_open(Arena_T arena, const AsmRun *run, const uint8_t *leaf, const uint8_t *allowed, const uint8_t *join, const uint8_t *tried, const size_t *sheet, size_t *n)
{
    size_t nr = run->n_rels, m = 0, at = 0; size_t *id = NULL; *n = 0;
    #define ALA_REJOIN_OPEN(i) (!join[i] && !tried[i] && (!allowed || allowed[i]) && ala_class(run, run->rels+(i), leaf) >= 0 && sheet[run->rels[i].a] != sheet[run->rels[i].b])
    for (size_t i = 0; i < nr; i++) m += ALA_REJOIN_OPEN(i) != 0;
    if (!m) return NULL;
    AsmRelation *rel = ARENA_ALLOC(arena, m*sizeof *rel); id = ARENA_ALLOC(arena, m*sizeof *id); uint8_t *member = ARENA_CALLOC(arena, run->n_charts, 1); AlaRejoinSeam *out = ARENA_ALLOC(arena, m*sizeof *out);
    for (size_t i = 0; i < nr; i++) if (ALA_REJOIN_OPEN(i)) { rel[at] = run->rels[i]; id[at++] = i; member[run->rels[i].a] = member[run->rels[i].b] = 1; }
    #undef ALA_REJOIN_OPEN
    AsmRun only = *run; only.rels = rel; only.n_rels = m;   /* the same charts, these joins alone */
    AsmField *f = AsmField_new_local_seams(arena, &only, member); if (!f) { *n = SIZE_MAX; return NULL; }
    for (size_t s = 0; s < f->n_seams; s++) {
        const AsmFieldSeam *q = f->seams+s; AlaRejoinSeam *o = out+*n; if (!q->complete || !q->parity || !ala_pose_seam(f, s, &o->s)) continue;
        o->rel = id[q->relation]; o->rows = 0; for (size_t k = 0; k < q->count; k++) o->rows += f->witness[q->first+k].valid ? 2 : 0;
        const AsmRelation *r = run->rels+o->rel; o->odds = ala_odds(run, r, ala_class(run, r, leaf)); o->s.a = sheet[r->a]; o->s.b = sheet[r->b]; if (o->s.a > o->s.b) ala_rejoin_swap(&o->s);
        (*n)++;
    }
    qsort(out, *n, sizeof *out, ala_rejoin_seam_order); return out;
}

/* The links of all pairs of sheets; seam[] is put in their order.  Returns how many. */
static size_t ala_rejoin_links(Arena_T arena, AlaRejoinSeam *seam, size_t n, AlaRejoinLink **out)
{
    size_t nl = 0, cap = 0, most = 0; for (size_t lo = 0, hi = 0; lo < n; lo = hi) { for (hi = lo; hi < n && seam[hi].s.a == seam[lo].s.a && seam[hi].s.b == seam[lo].s.b; hi++) {} if (hi-lo > most) most = hi-lo; cap += hi-lo < ALA_REJOIN_PARTS ? hi-lo : ALA_REJOIN_PARTS; }
    AlaRejoinLink *link = *out = ARENA_CALLOC(arena, cap ? cap : 1, sizeof *link); int *group = ARENA_ALLOC(arena, (most ? most : 1)*sizeof *group); uint8_t *work = ARENA_CALLOC(arena, 2*most+1, 1); AlaRejoinSeam *was = ARENA_ALLOC(arena, (most ? most : 1)*sizeof *was);
    for (size_t lo = 0, hi = 0; lo < n; lo = hi) {
        for (hi = lo; hi < n && seam[hi].s.a == seam[lo].s.a && seam[hi].s.b == seam[lo].s.b; hi++) {}
        int found = ala_rejoin_groups(seam+lo, hi-lo, group, work); size_t at = lo; memcpy(was, seam+lo, (hi-lo)*sizeof *was);
        for (int g = 1; g <= found+1; g++) {   /* those in no group last */
            AlaRejoinLink *L = g <= found ? link+nl++ : NULL; if (L) { memset(L, 0, sizeof *L); L->a = was[0].s.a; L->b = was[0].s.b; L->first = at; L->rel = SIZE_MAX; }
            for (size_t i = 0; i < hi-lo; i++) if (group[i] == (L ? g : 0)) {
                seam[at++] = was[i]; if (!L) continue;
                ala_rejoin_add(&L->sum, &was[i].s); L->count++; L->rows += was[i].rows; L->odds += was[i].odds; if (was[i].rel < L->rel) L->rel = was[i].rel;
            }
            if (L) { AlaRejoinMove m = ala_rejoin_fit(&L->sum); L->misfit = ala_rejoin_gap(&L->sum, &m); }
        }
    }
    return nl;
}

/* One pass: the joins that close are joins again, their sheets lie in one frame and are in play; what they were is kept for ala_rejoin_settle.  Returns the joins closed, 0
 * when nothing fits, -1 when the pass could not run (nothing has changed then). */
static long ala_rejoin_pass(Arena_T scratch, const AlaRejoinCase *k, AlaRejoin *r, int round)
{
    double begin = ves_clock_sec(); AsmRun *run = k->run; size_t nc = run->n_charts, nr = run->n_rels, n = 0; Arena_Mark mark = Arena_save(scratch); long closed = 0; int bad = 0; r->pass++;
    size_t *order = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *order), *starts = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *starts), *counts = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *counts), *of = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *of);
    size_t ns = ala_components(scratch, run, k->join, k->leaf, order, starts, counts); for (size_t c = 0; c < nc; c++) of[c] = SIZE_MAX; for (size_t g = 0; g < ns; g++) for (size_t q = 0; q < counts[g]; q++) of[order[starts[g]+q]] = g;
    AlaRejoinSeam *seam = ala_rejoin_open(scratch, run, k->leaf, k->allowed, k->join, r->tried, of, &n);
    if (n == SIZE_MAX) { fprintf(stderr, "[layer rejoin] pass %d: the witness rows of the open joins could not be read, nothing has changed\n", r->pass); Arena_restore(scratch, mark); return -1; }
    if (!seam || !n) { fprintf(stderr, "[layer rejoin] pass %d: no open join between two sheets\n", r->pass); Arena_restore(scratch, mark); return 0; }
    AlaRejoinLink *link = NULL; size_t nl = ala_rejoin_links(scratch, seam, n, &link);
    AlaRejoinSheet *sheet = ARENA_CALLOC(scratch, ns, sizeof *sheet); uint8_t *asked = ARENA_CALLOC(scratch, ns, 1); size_t *root = ARENA_ALLOC(scratch, ns*sizeof *root), *merged_into = ARENA_CALLOC(scratch, ns, sizeof *merged_into); AlaRejoinMove *move = ARENA_ALLOC(scratch, ns*sizeof *move);
    for (size_t l = 0; l < nl; l++) if (link[l].odds >= ala_rejoin_least && link[l].rows >= ALA_REJOIN_ROWS) asked[link[l].a] = asked[link[l].b] = 1;
    size_t *big = ARENA_ALLOC(scratch, ns*sizeof *big), nb = 0; for (size_t g = 0; g < ns; g++) { for (size_t q = 0; q < counts[g]; q++) sheet[g].area += run->charts[order[starts[g]+q]].area3d; if (asked[g]) big[nb++] = g; }
    int total = (int)nb, i = 0;
#pragma omp parallel for schedule(dynamic,1) num_threads(k->workers > 1 ? k->workers : 1) reduction(|:bad)
    for (i = 0; i < total; i++) { size_t g = big[i]; bad |= ala_rejoin_squares(run, order+starts[g], counts[g], sheet+g); }
    long merged = bad ? -1 : ala_rejoin_merge(scratch, sheet, ns, link, nl, ala_rejoin_least, ala_rejoin_share, k->workers, root, move);
    double before = 0, after = 0; for (size_t g = 0; g < ns; g++) before = fmax(before, sheet[g].area);
    if (merged >= 0) {
        double *sum = ARENA_CALLOC(scratch, ns, sizeof *sum); for (size_t g = 0; g < ns; g++) sum[root[g]] += sheet[g].area; for (size_t g = 0; g < ns; g++) after = fmax(after, sum[g]);
        for (size_t l = 0; l < nl; l++) {
            const AlaRejoinLink *L = link+l; const AsmRelation *e = run->rels+L->rel; r->enough += L->odds >= ala_rejoin_least && L->rows >= ALA_REJOIN_ROWS; r->pair += L->outcome == ALA_REJOIN_PAIR; r->sheets += L->outcome == ALA_REJOIN_SHEETS;
            r->loops += L->outcome == ALA_REJOIN_LOOP_CLOSED; r->loops_open += L->outcome == ALA_REJOIN_LOOP_APART;
            if (r->csv) r->io &= fprintf(r->csv, "%d,%zu,%zu,%zu,%d,%d,%.6g,%.6g,%zu,%zu,%.4f,%.4f,%.6f,%.6f,%.3f,%s\n", r->pass, order[starts[L->a]], order[starts[L->b]], L->rel, e->a, e->b, sheet[L->a].area, sheet[L->b].area, L->count, L->rows,
                                         L->odds, L->misfit, L->share[0], L->share[1], L->gap, ala_rejoin_says[L->outcome]) >= 0;
        }
        r->candidates += n; r->links += nl;
    }
    for (size_t g = 0; g < ns; g++) free(sheet[g].square);
    if (merged <= 0) {
        r->seconds += ves_clock_sec()-begin;
        fprintf(stderr, "[layer rejoin] pass %d: %zu open joins between %zu sheets ask for %zu motions; %s (largest sheet %.0f vox^2, %.1f s)\n", r->pass, n, nb, nl, merged ? "out of memory, nothing has changed" : "none of them lets two sheets merge", before, ves_clock_sec()-begin);
        Arena_restore(scratch, mark); return merged;
    }
    /* what the merged sheets are now */
    for (size_t g = 0; g < ns; g++) merged_into[root[g]]++;
    r->keep = Arena_new(); size_t kc = 0, kr = 0, kl = 0, *slot = ARENA_ALLOC(scratch, ns*sizeof *slot); r->ns = r->n_shut = r->n_listed = 0; r->mark = ARENA_CALLOC(r->keep, nc, 1);
    for (size_t g = 0; g < ns; g++) { slot[g] = SIZE_MAX; if (merged_into[root[g]] < 2) continue; slot[g] = r->ns++; kc += counts[g]; for (size_t q = 0; q < counts[g]; q++) r->mark[order[starts[g]+q]] = 1; }
    for (size_t j = 0; j < nr; j++) kr += k->join[j] && r->mark[run->rels[j].a] && r->mark[run->rels[j].b];
    for (size_t j = 0; j < *k->n_ov; j++) kl += r->mark[(size_t)((*k->ov_key)[j] >> 32)] || r->mark[(size_t)((*k->ov_key)[j] & 0xffffffff)];
    r->first = ARENA_ALLOC(r->keep, (r->ns+1)*sizeof *r->first); r->join_first = ARENA_CALLOC(r->keep, r->ns+2, sizeof *r->join_first); r->chart = ARENA_ALLOC(r->keep, kc*sizeof *r->chart); r->uv = ARENA_ALLOC(r->keep, kc*sizeof *r->uv);
    r->w = ARENA_ALLOC(r->keep, 4*kc*sizeof *r->w); r->rel = ARENA_ALLOC(r->keep, (kr ? kr : 1)*sizeof *r->rel); r->listed = ARENA_ALLOC(r->keep, (kl ? kl : 1)*sizeof *r->listed); r->first[0] = 0;
    for (size_t g = 0, at = 0; g < ns; g++) {
        if (slot[g] == SIZE_MAX) continue;
        for (size_t q = 0; q < counts[g]; q++, at++) {
            size_t c = order[starts[g]+q], nv = run->charts[c].nv; r->chart[at] = c; r->uv[at] = ARENA_ALLOC(r->keep, 2*(nv ? nv : 1)*sizeof **r->uv); memcpy(r->uv[at], run->charts[c].placed_uv, 2*nv*sizeof **r->uv);
            double *w = r->w+4*at; w[0] = k->fix_w10[c]; w[1] = k->fix_w25[c]; w[2] = k->needs_polish[c]; w[3] = k->metric_bad[c];
        }
        r->first[slot[g]+1] = at;
    }
    for (size_t j = 0; j < nr; j++) if (k->join[j] && r->mark[run->rels[j].a] && r->mark[run->rels[j].b]) r->join_first[slot[of[run->rels[j].a]]+2]++;
    for (size_t g = 0; g < r->ns; g++) r->join_first[g+2] += r->join_first[g+1];
    for (size_t j = 0; j < nr; j++) if (k->join[j] && r->mark[run->rels[j].a] && r->mark[run->rels[j].b]) r->rel[r->join_first[slot[of[run->rels[j].a]]+1]++] = j;   /* a join lies in one sheet */
    for (size_t j = 0; j < *k->n_ov; j++) {
        int64_t key = (*k->ov_key)[j]; size_t a = (size_t)(key >> 32), b = (size_t)(key & 0xffffffff); if (!r->mark[a] && !r->mark[b]) continue;
        r->listed[r->n_listed++] = (AlaRejoinListed){slot[of[r->mark[a] ? a : b]], key, (*k->ov_area)[j]};
    }
    /* and what they become */
    size_t ms = 0; for (size_t l = 0; l < nl; l++) if (link[l].outcome == ALA_REJOIN_CLOSED || link[l].outcome == ALA_REJOIN_LOOP_CLOSED) ms += link[l].count;
    r->shut = ARENA_ALLOC(r->keep, (ms ? ms : 1)*sizeof *r->shut);
    for (size_t l = 0; l < nl; l++) if (link[l].outcome == ALA_REJOIN_CLOSED || link[l].outcome == ALA_REJOIN_LOOP_CLOSED) for (size_t q = 0; q < link[l].count; q++) {
        size_t j = seam[link[l].first+q].rel; k->join[j] = r->tried[j] = 1; r->shut[r->n_shut++] = (AlaRejoinShut){j, slot[link[l].a], slot[link[l].b]}; closed++;
    }
    ala_ov_drop(*k->ov_key, *k->ov_area, k->n_ov, r->mark, nc);   /* measured again with the merged sheet */
    size_t kept = 0; for (size_t j = 0; j < *k->n_extra; j++) {   /* the sheets do not cover each other: no pair between them is a pair apart any longer */
        size_t a = (size_t)(k->extra[j] >> 32), b = (size_t)(k->extra[j] & 0xffffffff); if (a < nc && b < nc && r->mark[a] && r->mark[b] && root[of[a]] == root[of[b]]) continue;
        k->extra[kept++] = k->extra[j];
    }
    *k->n_extra = kept; total = (int)kc;
#pragma omp parallel for schedule(dynamic,64) num_threads(k->workers > 1 ? k->workers : 1)
    for (i = 0; i < total; i++) {
        size_t c = r->chart[i], g = of[c]; double *uv = run->charts[c].placed_uv; k->in_play[c] = 1; k->carry_last[c] = 0; k->metric_bad[c] = 0; k->fix_w10[c] = k->fix_w25[c] = 1;
        if (root[g] != g) for (size_t v = 0; v < run->charts[c].nv; v++) ala_rejoin_go(move+g, uv+2*v, uv+2*v);
    }
    r->open = 1; r->from = round+1; r->merged += (size_t)merged; r->joins += (size_t)closed; r->solve_from = ves_clock_sec(); r->seconds += r->solve_from-begin;
    fprintf(stderr, "[layer rejoin] pass %d: %zu open joins between %zu sheets ask for %zu motions; %zu sheets merge into %zu by %ld of them, %ld joins closed again; largest sheet %.0f -> %.0f vox^2 (%.1f s)\n", r->pass, n, nb, nl,
            r->ns, r->ns-(size_t)merged, merged, closed, before, after, r->solve_from-begin);
    Arena_restore(scratch, mark); return closed;
}

/* After the rounds that followed a pass: the sheets that were merged into one are held against what their charts make now, by the sum of the squared areas (the mean size weighted by area,
 * for the same papyrus).  When that has not grown, all of them are put back as they were (their layout, joins, listed overlaps, marks).  0, or -1 out of memory.
 * Until 2026-12-26 a sheet went back when the joins it lost were as long as those it won.  That grows with the sheet, the joins it wins only with its edge: on the full PHerc0139 box the
 * sheet of 529 cm^2 won 37 joins of 2,063 vox, lost 56 of 3,899 by 18 patches of .04 cm^2 set aside where the sheets meet, went back and took four more with it, so 1,094 cm^2 stayed five
 * sheets.  Three published numberings call 4,179 merges of that pass right (552 cm^2 of smaller sheets) and 195 wrong (4 cm^2); the papyrus a merge had lost did not tell them apart. */
static int ala_rejoin_settle(const AlaRejoinCase *k, AlaRejoin *r)
{
    if (!r->open) return 0;
    AsmRun *run = k->run; size_t nc = run->n_charts, ns = r->ns, back = 0, joins_back = 0, cut = 0, stay = 0; double lost_all = 0, won_all = 0;
    double *lost = ARENA_CALLOC(r->keep, ns, sizeof *lost), *was = ARENA_CALLOC(r->keep, ns, sizeof *was), *is = ARENA_CALLOC(r->keep, ns, sizeof *is); uint8_t *gone = ARENA_CALLOC(r->keep, ns, 1);
    size_t *into = ARENA_ALLOC(r->keep, ns*sizeof *into), *of = ARENA_ALLOC(r->keep, (nc ? nc : 1)*sizeof *of), *order = ARENA_ALLOC(r->keep, (nc ? nc : 1)*sizeof *order), *starts = ARENA_ALLOC(r->keep, (nc ? nc : 1)*sizeof *starts), *counts = ARENA_ALLOC(r->keep, (nc ? nc : 1)*sizeof *counts);
    for (size_t g = 0; g < ns; g++) for (size_t q = r->join_first[g]; q < r->join_first[g+1]; q++) if (!k->join[r->rel[q]]) lost[g] += ala_rejoin_length(run->rels+r->rel[q]);
    for (size_t g = 0; g < ns; g++) into[g] = g;                                      /* the sheets that the pass laid together, whatever has become of the joins between them */
    for (size_t s = 0; s < r->n_shut; s++) { size_t a = apr_root(into, r->shut[s].a), b = apr_root(into, r->shut[s].b); if (a != b) into[a > b ? a : b] = a < b ? a : b; }
    for (size_t c = 0; c < nc; c++) of[c] = SIZE_MAX;
    for (size_t g = 0; g < ns; g++) {
        double sum = 0; for (size_t q = r->first[g]; q < r->first[g+1]; q++) { of[r->chart[q]] = g; sum += run->charts[r->chart[q]].area3d; }
        was[apr_root(into, g)] += sum*sum;
    }
    size_t parts = ala_components(r->keep, run, k->join, k->leaf, order, starts, counts);
    for (size_t p = 0; p < parts; p++) {
        size_t g = SIZE_MAX; double sum = 0; for (size_t q = 0; q < counts[p]; q++) { size_t c = order[starts[p]+q]; if (of[c] == SIZE_MAX) continue; g = of[c]; sum += run->charts[c].area3d; }
        if (g != SIZE_MAX) is[apr_root(into, g)] += sum*sum;                          /* a part lies in one merged sheet: the rounds close no join */
    }
    for (size_t g = 0; g < ns; g++) { size_t m = apr_root(into, g); gone[g] = !(is[m] > was[m]*(1+1e-9)); }
    for (size_t s = 0; s < r->n_shut; s++) if (gone[r->shut[s].a]) k->join[r->shut[s].rel] = 0;
    uint8_t *mark = r->mark; memset(mark, 0, nc);
    for (size_t g = 0; g < ns; g++) {
        if (!gone[g]) { stay++; lost_all += lost[g]; for (size_t q = r->join_first[g]; q < r->join_first[g+1]; q++) cut += !k->join[r->rel[q]]; continue; }
        back++;
        for (size_t q = r->first[g]; q < r->first[g+1]; q++) {
            size_t c = r->chart[q]; const double *w = r->w+4*q; mark[c] = 1; memcpy(run->charts[c].placed_uv, r->uv[q], 2*run->charts[c].nv*sizeof(double));
            k->fix_w10[c] = w[0]; k->fix_w25[c] = w[1]; k->needs_polish[c] = w[2] > .5; k->metric_bad[c] = w[3] > .5; k->in_play[c] = 0; k->carry_last[c] = 0;
        }
        for (size_t q = r->join_first[g]; q < r->join_first[g+1]; q++) { joins_back += !k->join[r->rel[q]]; k->join[r->rel[q]] = 1; }
    }
    for (size_t s = 0; s < r->n_shut; s++) if (k->join[r->shut[s].rel]) { r->stayed++; won_all += ala_rejoin_length(run->rels+r->shut[s].rel); }
    if (back) {
        ala_ov_drop(*k->ov_key, *k->ov_area, k->n_ov, mark, nc); size_t need = *k->n_ov; for (size_t q = 0; q < r->n_listed; q++) need += gone[r->listed[q].sheet];
        if (need > *k->cap_ov) {
            int64_t *key = realloc(*k->ov_key, need*sizeof *key); if (key) *k->ov_key = key;
            double *area = realloc(*k->ov_area, need*sizeof *area); if (area) *k->ov_area = area;
            if (!key || !area) return -1;
            *k->cap_ov = need;
        }
        for (size_t q = 0; q < r->n_listed; q++) if (gone[r->listed[q].sheet]) { (*k->ov_key)[*k->n_ov] = r->listed[q].key; (*k->ov_area)[(*k->n_ov)++] = r->listed[q].area; }
        size_t rows = 0; for (size_t q = 0; k->aside && q < k->aside->n_row; q++) { const AlaAsideRow *w = k->aside->row+q; if (w->round >= r->from && w->round < 100 && mark[w->chart]) continue; k->aside->row[rows++] = *w; }
        if (k->aside) k->aside->n_row = rows;
    }
    r->undone += back; r->undone_joins += joins_back; r->cut += cut; r->open = 0;
    fprintf(stderr, "[layer rejoin] pass %d, after its rounds: %zu sheets stay merged, %zu are back as they were; the merged ones hold %zu joins closed again, %.0f vox, and lost %zu joins, %.0f vox (%.1f s in the rounds)\n", r->pass, stay, back, r->stayed, won_all, cut,
            lost_all, ves_clock_sec()-r->solve_from);
    Arena_dispose(&r->keep); return 0;
}

/* The rounds are over, whichever way they ended (nothing failed, the last one reached, or only single charts left: PHerc1203's box ended the last way and the step was passed by): puts back what the last pass did harm to and,
 * while passes are left, closes joins again.  1: closed some, more rounds are needed; 0: done; -1: a table could not be written. */
static int ala_rejoin_over(Arena_T scratch, AlaRejoinCase *k, AlaRejoin *r, AlaJoinTrace *trace, int64_t *extra, int round)
{
    if (!(ala_rejoin_least > 0)) return 0;
    k->extra = extra; if (ala_join_trace(trace, k->join, "alone", round) || ala_rejoin_settle(k, r) || ala_join_trace(trace, k->join, "rejoin_undone", round)) return -1;
    if (r->pass >= ala_rejoin_passes) return 0;
    long closed = ala_rejoin_pass(scratch, k, r, round); if (closed < 0) fprintf(stderr, "[layer rejoin] pass %d could not run; the layout stays as it is\n", r->pass);
    if (closed <= 0) return 0;
    return ala_join_trace(trace, k->join, "rejoin", round) ? -1 : 1;
}
