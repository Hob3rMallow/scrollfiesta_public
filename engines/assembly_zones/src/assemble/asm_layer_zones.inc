/* asm_layer_zones.inc -- (2026-12-26, vesuvius-c-a0; EXPERIMENT, off by default) what a second turn costs, learned where the two patches lie; part of asm_layer_place.inc.
 *
 * Two patches one over the other with nothing seen between them are one turn apart, or a sheet is missing between them and they are two apart.  VESUVIUS_LAYER_PLACE's u charges
 * every number beyond one the same everywhere, u*s*2.1.  In PHerc0139's 42^3 cubes that one price is wrong both ways.  At u 1 a turn is lost near the 51st from the middle
 * (hand-traced fibres and the glued joints of the papyrus sheets both say so); at u .85 it comes back, and a turn that is not there appears near the core, where the sheets are
 * complete and a second turn is rare.
 *
 * VESUVIUS_LAYER_ZONES="k[,turns[,height[,lean[,rounds]]]]" keeps u for the first solve only.  Its numbers then say how often neighbours are two turns apart round about, and that
 * is the price of the next solve:
 *   - what tells: pairs with nothing between, 1 to 2.5 pitches apart, seen by 5 rays or more, one turn apart (N1) or two (N2);
 *   - where: along the papyrus' own count of turns from the axis (number and angle together, so nothing jumps where the angle starts again) and along the height.  A pair counts
 *     for the four centres round it by a tent, centres `turns` (3) and `height` (1792 vox) apart, and a price is read off between the centres the same way: there is no border;
 *   - the price: k*s*log(N1/N2), with `lean` (1000) pairs at the whole box's rate added, so a zone without pairs has the box's price; never below 0;
 *   - again from the new numbers, until patches with less than a thousandth of the area change theirs (there are always a few that two answers cost the same) or `rounds` (6) are over.
 * The start matters: numbers that already hold a turn too many teach that second turns are common there.  So u belongs on the dear side, 1, which loses turns but makes none up. */

/* "k", "k,turns", ... "k,turns,height,lean,rounds": 0 < k <= 10, .5 <= turns <= 1000, 1 <= height <= 1e6, 0 <= lean <= 1e9, 1 <= rounds <= ALA_ZONE_MOST; "0" or nothing: off.  0, or -1 (and off) for anything else */
static int ala_zone_read(const char *env, AlaPlace *st)
{
    static const double low[5] = {0, .5, 1, 0, 1}, high[5] = {10, 1000, 1e6, 1e9, ALA_ZONE_MOST}; double v[5] = {0, ALA_ZONE_TURNS, ALA_ZONE_HEIGHT, ALA_ZONE_LEAN, ALA_ZONE_ROUNDS}; const char *at = env; int n = 0;
    st->zone = 0; if (!env || !*env) return 0;
    for (; n < 5; n++) {
        char *end = NULL; v[n] = strtod(at, &end); if (end == at || !(v[n] >= low[n]) || v[n] > high[n]) return -1;
        at = end; if (*at != ',') break;
        at++;
    }
    if (*at || n == 5) return -1;
    st->zone = v[0]; st->zone_turns = v[1]; st->zone_height = v[2]; st->zone_lean = v[3]; st->zone_rounds = (int)v[4]; return 0;
}

/* what a pair is to the zones: 1, a number beyond one has a price; 2, it tells how rare a second turn is */
static uint8_t ala_zone_near(const AlaPlace *st, const AsmLayerPair *l, double pitch)
{
    if (l->k > 1 || !(l->d_median >= 0) || !(pitch > 0)) return 0;
    double gap = l->d_median/pitch; return (uint8_t)((gap <= (st->reach > 0 ? st->reach : ALA_PLACE_REACH) ? 1 : 0)|(gap >= ALA_ZONE_NEAR && gap <= ALA_ZONE_FAR && l->count >= ALA_ZONE_RAYS ? 2 : 0));
}

/* the mean height of every patch (every fourth vertex, as ala_chart_angles) */
static void ala_zone_heights(const AsmRun *run, double *height, int workers)
{
    int total = (int)run->n_charts, ci = 0;
#pragma omp parallel for schedule(dynamic,256) num_threads(workers)
    for (ci = 0; ci < total; ci++) {
        const AsmChart *C = run->charts+ci; double sum = 0; size_t n = 0; height[ci] = 0; if (!C->xyz) continue;
        for (size_t v = 0; v < C->nv; v += 4) { sum += (double)C->xyz[3*v]; n++; }
        if (n) height[ci] = sum/(double)n;
    }
}

/* the centres: number (i, j) stands at turn lo+i*turns and height low+j*height */
typedef struct AlaZoneGrid { double lo, low, turns, height; size_t nt, nh; } AlaZoneGrid;

/* the four centres round a place, and their shares of it, which add up to 1 */
static void ala_zone_round(const AlaZoneGrid *g, double turn, double height, size_t at[4], double share[4])
{
    double u = fmin(fmax((turn-g->lo)/g->turns, 0), (double)(g->nt-1)), v = fmin(fmax((height-g->low)/g->height, 0), (double)(g->nh-1)); size_t i = (size_t)u, j = (size_t)v;
    if (i > g->nt-2) i = g->nt-2;
    if (j > g->nh-2) j = g->nh-2;
    double p = u-(double)i, q = v-(double)j; at[0] = i*g->nh+j; at[1] = at[0]+1; at[2] = at[0]+g->nh; at[3] = at[2]+1;
    share[0] = (1-p)*(1-q); share[1] = (1-p)*q; share[2] = p*(1-q); share[3] = p*q;
}

/* where pair e lies: its turn from the axis by the papyrus' own count, and its height */
static double ala_zone_turn(const AlaPlaceSum *s, size_t e, int sense, const int32_t *number)
{ int32_t a = s->a[e], b = s->b[e]; return (number[a]+sense*s->turn[a]+number[b]+sense*s->turn[b])/2; }
static double ala_zone_height(const AlaPlaceSum *s, size_t e) { return (s->height[s->a[e]]+s->height[s->b[e]])/2; }

/* s->up of every pair that has a price, from number[].  0, or -1 when the numbers lie too far apart to be turns of a scroll.  fp: optional, the centres as a table. */
static int ala_zone_prices(Arena_T arena, AlaPlaceSum *s, size_t links, const AlaPlace *st, const int32_t *number, AlaZone *seen, FILE *fp)
{
    double lo = HUGE_VAL, hi = -HUGE_VAL, low = HUGE_VAL, high = -HUGE_VAL, mean = 0, total = 0; size_t n = 0, priced = 0; memset(seen, 0, sizeof *seen);
    for (size_t e = links; e < s->m; e++) if (s->nigh[e] & 2) {
        int32_t more = number[s->b[e]]-number[s->a[e]]-ala_place_target(s, e, st->turn); if (more < 0 || more > 1) continue;
        double t = ala_zone_turn(s, e, st->turn, number), h = ala_zone_height(s, e); lo = fmin(lo, t); hi = fmax(hi, t); low = fmin(low, h); high = fmax(high, h); mean += t; n++; if (more) seen->two++; else seen->one++;
    }
    /* the box's own rate, of which 100 pairs at 8 to 1 are the start; then the centres, one of them at the mean turn and one in the middle of the height, so that a constant added to all numbers changes nothing */
    double rate = ((double)seen->two+100./9)/((double)n+100); AlaZoneGrid g = {0, 0, st->zone_turns, st->zone_height, 2, 2};
    if (n) {
        mean /= (double)n; double under = ceil((mean-lo)/g.turns), over = ceil((hi-mean)/g.turns), half = ceil((high-low)/2/g.height); if (under+over > 1e6 || half > 1e6) return -1;
        g.lo = mean-under*g.turns; g.low = (low+high)/2-half*g.height; g.nt = (size_t)(under+over)+2; g.nh = 2*(size_t)half+2;
    }
    size_t cells = g.nt*g.nh, at[4]; double share[4]; if (cells > (size_t)1 << 26) return -1;
    Arena_Mark mark = Arena_save(arena); double *many = ARENA_CALLOC(arena, 2*cells, sizeof *many);                             /* one turn apart, two turns apart */
    for (size_t e = links; e < s->m; e++) if (s->nigh[e] & 2) {
        int32_t more = number[s->b[e]]-number[s->a[e]]-ala_place_target(s, e, st->turn); if (more < 0 || more > 1) continue;
        ala_zone_round(&g, ala_zone_turn(s, e, st->turn, number), ala_zone_height(s, e), at, share); for (int c = 0; c < 4; c++) many[2*at[c]+(size_t)more] += share[c];
    }
    seen->least = HUGE_VAL;
    for (size_t e = links; e < s->m; e++) if (s->nigh[e] & 1) {
        double one = 0, two = 0; ala_zone_round(&g, ala_zone_turn(s, e, st->turn, number), ala_zone_height(s, e), at, share); for (int c = 0; c < 4; c++) { one += share[c]*many[2*at[c]]; two += share[c]*many[2*at[c]+1]; }
        double lean = fmax(st->zone_lean, 1e-3), price = st->zone*st->stack*fmax(log((one+lean*(1-rate))/(two+lean*rate)), 0);
        s->up[e] = price; total += price; priced++; seen->least = fmin(seen->least, price); seen->most = fmax(seen->most, price);
    }
    seen->mean = priced ? total/(double)priced : 0; if (!priced) seen->least = 0;
    if (fp) for (size_t c = 0; c < cells; c++) if (many[2*c]+many[2*c+1] > 0) fprintf(fp, "%.6g,%.6g,%.6g,%.6g,%.6g\n", g.lo+(double)(c/g.nh)*g.turns, g.low+(double)(c%g.nh)*g.height, many[2*c], many[2*c+1],
        st->zone*st->stack*fmax(log((many[2*c]+fmax(st->zone_lean, 1e-3)*(1-rate))/(many[2*c+1]+fmax(st->zone_lean, 1e-3)*rate)), 0));
    Arena_restore(arena, mark); return 0;
}

/* the share of the area whose patches have another number, but for the one constant that all of them may have in common (the change that most of the area made).  size[]: areas, or NULL: every patch counts the same */
static double ala_zone_moved(Arena_T arena, size_t nc, const int32_t *was, const int32_t *is, const double *size)
{
    int64_t lo = INT64_MAX, hi = INT64_MIN; double all = 0, most = 0; if (!nc) return 0;
    for (size_t c = 0; c < nc; c++) { int64_t d = (int64_t)is[c]-was[c]; if (d < lo) lo = d; if (d > hi) hi = d; all += size ? size[c] : 1; }
    if (hi-lo >= (int64_t)1 << 20) return 1;
    Arena_Mark mark = Arena_save(arena); double *much = ARENA_CALLOC(arena, (size_t)(hi-lo)+1, sizeof *much);
    for (size_t c = 0; c < nc; c++) much[(int64_t)is[c]-was[c]-lo] += size ? size[c] : 1;
    for (int64_t d = lo; d <= hi; d++) most = fmax(most, much[d-lo]);
    Arena_restore(arena, mark); return all > 0 ? 1-most/all : 0;
}

/* The rounds after the first solve: number[] and keep[] as ala_place_numbers left them, and leaves them; s->up is the caller's to change.  0, or -1 when a solver failed. */
static int ala_zone_rounds(Arena_T arena, size_t nc, AlaPlaceSum *s, size_t links, const double *size, AlaPlace *st, int32_t *number, uint8_t *keep)
{
    Arena_Mark mark = Arena_save(arena); int rc = 0; int32_t *next = ARENA_ALLOC(arena, (nc+1)*sizeof *next); st->zone_done = st->zone_settled = 0;
    for (int k = 0; k < st->zone_rounds && k < ALA_ZONE_MOST && !rc && !st->zone_settled; k++) {
        AlaZone *r = st->zone_at+k; FILE *fp = st->zone_table ? fopen(st->zone_table, "wb") : NULL; if (fp) fprintf(fp, "turn,height,one_turn_apart,two_turns_apart,price\n");
        rc = ala_zone_prices(arena, s, links, st, number, r, fp); if (fp) fclose(fp);
        if (!rc) rc = ala_place_numbers(arena, nc, s, links, size, st, st->turn, next, keep);
        if (!rc) { st->zone_done = k+1; r->moved = ala_second_moved(arena, nc, number, next); r->share = ala_zone_moved(arena, nc, number, next, size); st->zone_settled = !(r->share > ALA_ZONE_STILL); memcpy(number, next, nc*sizeof *number); for (size_t e = 0; e < links; e++) r->refused += keep[e] != 1; }
    }
    Arena_restore(arena, mark); return rc;
}

/* a round in words */
static void ala_zone_tell(const char *who, const AlaPlace *st, int k)
{
    const AlaZone *r = st->zone_at+k;
    fprintf(stderr, "%s a second turn priced where the patches lie (VESUVIUS_LAYER_ZONES=%g,%g,%g,%g,%d), round %d: %zu neighbours one turn apart and %zu two turns apart; price %.3f to %.3f, %.3f on average; %zu patches with %.3f%% of the area got another number, %zu joins are not in force%s\n",
        who, st->zone, st->zone_turns, st->zone_height, st->zone_lean, st->zone_rounds, k+1, r->one, r->two, r->least, r->most, r->mean, r->moved, 100*r->share, r->refused, k+1 < st->zone_done ? "" : st->zone_settled ? "; settled" : "; not settled when the rounds were over");
}
